"""Offline two-phase evaluation for explicitly handed-off B/C Batch9 projections."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "outputs/experiments/next-stage-20261118-reviewed"
SDK = ROOT / "platform_sdk"
sys.path[:0] = [str(SDK), str(SDK / "sdk")]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(record, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def projection(path, phase, task):
    raw = path.read_bytes()
    payload = json.loads(raw)
    if set(payload) != {"batch", "task", "phase", "rows"} or (
            payload["batch"], payload["task"], payload["phase"]) != (9, task, phase):
        raise ValueError("projection is not the designated B/C Batch9 phase")
    required = {"id", "inputs"} if phase == "features" else {"id", "answer", "group", "domain"}
    data = payload["rows"]
    if not isinstance(data, list) or not data:
        raise ValueError("nonempty rows required")
    seen = set()
    for row in data:
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("unexpected projection row fields")
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("missing or duplicate row ID")
        seen.add(identifier)
    return sha(raw), data


def frozen(task):
    manifest = FROZEN / f"freeze-{task}.json"
    snapshot = FROZEN / f"checkpoint-{task}.npz"
    seal = json.loads((FROZEN / f"seal-{task}.json").read_bytes())
    for path in (manifest, snapshot):
        if sha(path.read_bytes()) != seal[path.name]:
            raise ValueError(f"frozen artifact mismatch: {path.name}")
    for location, digest in json.loads(manifest.read_bytes())["code_sha256"].items():
        if sha((ROOT / location).read_bytes()) != digest:
            raise ValueError(f"frozen source mismatch: {location}")
    return snapshot, seal


def prediction(args):
    import os
    from contest_harness.predict import Sample
    from contest_submission import predict

    snapshot, freeze_seal = frozen(args.task)
    args.output.mkdir(exist_ok=False)
    save(args.output / "predict.started.json", {"batch": 9, "task": args.task, "scope": args.scope})
    digest, data = projection(args.projection, "features", args.task)
    os.environ["CONTEST_ARTIFACT_PATH"] = snapshot.name
    context = {"dataset_key": args.task, "artifact_id": "frozen-local-baseline"}
    values = [{"id": row["id"],
               "value": predict(Sample("regression", row["inputs"], context), snapshot.parent)["value"]}
              for row in data]
    if any(not math.isfinite(row["value"]) or row["value"] < 0 for row in values):
        raise ValueError("invalid SDK outputs")
    predictions = args.output / "predictions.json"
    save(predictions, {"task": args.task, "batch": 9, "scope": args.scope,
                       "features_sha256": digest, "freeze": freeze_seal,
                       "runner_sha256": sha(Path(__file__).read_bytes()), "rows": values})
    save(args.output / "prediction.seal.json", {"sha256": sha(predictions.read_bytes())})


def metrics(pairs):
    targets = [target for target, _ in pairs]
    errors = [value - target for target, value in pairs]
    positive = sorted(error for error in errors if error > 0)
    return {"count": len(errors), "rmse": math.sqrt(math.fsum(error ** 2 for error in errors) / len(errors)),
            "target_min": min(targets), "target_max": max(targets), "target_mean": math.fsum(targets) / len(targets),
            "overestimate_rate": len(positive) / len(errors),
            "underestimate_rate": sum(error < 0 for error in errors) / len(errors),
            "positive_error_p95_nearest_rank": positive[math.ceil(.95 * len(positive)) - 1] if positive else None}


def score(args):
    from collections import defaultdict

    _, freeze_seal = frozen(args.task)
    raw = (args.output / "predictions.json").read_bytes()
    prediction_sha = sha(raw)
    seal = json.loads((args.output / "prediction.seal.json").read_bytes())
    if seal["sha256"] != prediction_sha:
        raise ValueError("prediction seal mismatch")
    predictions = json.loads(raw)
    if (predictions["task"], predictions["batch"], predictions["scope"], predictions["freeze"],
            predictions["runner_sha256"]) != (
            args.task, 9, args.scope, freeze_seal, sha(Path(__file__).read_bytes())):
        raise ValueError("sealed run identity mismatch")
    save(args.output / "score.started.json", {"prediction_sha256": prediction_sha})
    digest, labels = projection(args.projection, "labels", args.task)
    by_id = {record["id"]: record for record in labels}
    if set(by_id) != {record["id"] for record in predictions["rows"]}:
        raise ValueError("prediction and label IDs differ")
    results = []
    groups = defaultdict(list)
    domains = defaultdict(list)
    stages = defaultdict(list)
    for predicted in predictions["rows"]:
        label = by_id[predicted["id"]]
        answer = label["answer"]
        if isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer) or answer < 0:
            raise ValueError("invalid target")
        group, domain = label["group"], label["domain"]
        if any(not isinstance(key, str) or not key for key in (group, domain)):
            raise ValueError("explicit group and domain required")
        pair = (answer, predicted["value"])
        groups[(domain, group)].append(pair)
        domains[domain].append(pair)
        if args.task == "C":
            stages["<30" if answer < 30 else "30–<100" if answer < 100 else ">=100"].append(pair)
        results.append({**label, "prediction": predicted["value"], "error": predicted["value"] - answer})
    evaluation = args.output / "evaluation.json"
    save(evaluation, {"batch": 9, "task": args.task, "scope": args.scope,
                      "unit": "minutes" if args.task == "B" else "cycles",
                      "predictions_sha256": prediction_sha, "labels_sha256": digest,
                      "overall": metrics([(row["answer"], row["prediction"]) for row in results]),
                      "domains": {key: metrics(pairs) for key, pairs in domains.items()},
                      "groups": [{"domain": domain, "group": group, **metrics(pairs)}
                                 for (domain, group), pairs in sorted(groups.items())],
                      "rul_stages": {key: metrics(pairs) for key, pairs in stages.items()}, "rows": results})
    save(args.output / "evaluation.seal.json", {"sha256": sha(evaluation.read_bytes())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("--task", choices=("B", "C"), required=True)
    parser.add_argument("--scope", choices=("synthetic", "team-internal"), required=True)
    parser.add_argument("--projection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (prediction if args.phase == "predict" else score)(args)


if __name__ == "__main__":
    main()
