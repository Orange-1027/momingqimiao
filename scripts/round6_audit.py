"""Independently score round-six predictions and verify temporal evidence."""

import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from round4_verify import verify_run
from run_round6 import DEFAULT_OUT, ROOT, read_json, sha, write_json


def score(prediction, truth, task):
    if task == "A":
        labels = range(1, 7)
        predicted = Counter(prediction)
        actual = Counter(truth)
        matched = Counter(y for p, y in zip(prediction, truth, strict=True) if p == y)
        return mean(2 * matched[label] / (predicted[label] + actual[label])
                    if predicted[label] + actual[label] else 0 for label in labels)
    return sqrt(mean((p - y) ** 2 for p, y in zip(prediction, truth, strict=True)))


def load_seal(directory, arm, event):
    paths = list((directory / "seals" / arm).glob(f"seal-{event}-{arm}-*.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one seal for {event}, {arm}")
    return read_json(paths[0])


def examine(directory):
    result = read_json(directory / "result.json")
    task = result["task_key"]
    events = result["per_event"]
    arrival = {event["event_id"]: event["arrival_order"] for event in events}
    candidates = result["candidates"]
    for candidate in candidates.values():
        fitted = candidate["fit_summary"]["fit_event_ids"]
        produced = arrival[candidate["trained_after_event"]]
        assert all(name == "init_fit" or arrival[name] <= produced for name in fitted)
        assert all(name == "init_fit" or next(row for row in events
                   if row["event_id"] == name)["role"] == "dev_stream" for name in fitted)
        assert arrival[candidate["gate_target_event_id"]] > produced

    by_sha = {candidate["sha256"]: candidate for candidate in candidates.values()}
    scored = []
    for event in events:
        name = event["event_id"]
        # Dev labels are available only as sealed release records. Gate metrics
        # are taken from the frozen scorer when the harness omits row feedback.
        release_path = directory / "work/released" / (name + ".json")
        truth = read_json(release_path) if release_path.is_file() else None
        row = {"event": name, "role": event["role"], "n": event["n_samples"],
               "independent_rescore": bool(truth), "decision": event.get("decision"),
               "decision_reason": event.get("reason_code")}
        for arm in ("E0", "E2"):
            primary = event[f"{arm}_primary"]
            if truth:
                seal = load_seal(directory, arm, name)
                assert seal["sample_ids"] == truth["sample_ids"]
                assert not seal["label_available"]
                actual = score(seal["values"], truth["labels"], task)
                assert abs(actual - primary) <= 1e-6, (name, arm, actual, primary)
                if task == "A" and arm == "E2":
                    pairs = Counter(zip(truth["labels"], seal["values"], strict=True))
                    row["class4_confusion"] = [pairs[4, label] for label in range(1, 7)]
            row[arm] = primary
        champion = by_sha.get(event["E2_model_sha256"])
        if champion:
            promoted = next(item for item in result["promotions"]
                            if item["candidate_id"] == champion["candidate_id"])
            assert arrival[promoted["decided_event_id"]] < event["arrival_order"]
        if task != "A":
            row["relative_rmse"] = row["E2"] / row["E0"] - 1
            row["overestimate_delta"] = (event["E2_display"]["overestimate_rate"] -
                                        event["static_display"]["overestimate_rate"])
            old_p95 = event["static_display"]["overestimate_p95"]
            row["overestimate_p95_relative"] = (event["E2_display"]["overestimate_p95"] /
                                                old_p95 - 1) if old_p95 else None
        scored.append(row)
    evidence = verify_run(directory)
    assert evidence["status"] == "PASS", evidence["failed"]
    assert result["budget"]["used"]["candidates"] == len(candidates)
    report = {"task": task, "verdict": result["verdict"]["status"],
              "checks": evidence["checks"], "events": scored,
              "budget": result["budget"]["used"], "cost": result["resources"],
              "digest": result["semantic_digest"],
              "E0_mean": mean(event["E0"] for event in scored),
              "E2_mean": mean(event["E2"] for event in scored)}
    if task != "A":
        dev = [event for event in scored if event["role"] == "dev_stream"]
        report["dev_pooled"] = {arm: sqrt(sum(event["n"] * event[arm] ** 2 for event in dev) /
                                          sum(event["n"] for event in dev)) for arm in ("E0", "E2")}
        report["worst_relative_event"] = max(scored, key=lambda event: event["relative_rmse"])
    return report


def engine_prefix_probe(directory):
    from zhixun_engine.tasks.engine_rul import round4, round5

    result = read_json(directory / "result.json")
    candidate = next(iter(result["candidates"].values()))
    event = "rul-dev-07"
    released = read_json(directory / "work/released" / (event + ".json"))
    payload = round4.load_artifact(Path(candidate["artifact_path"]))
    ids = released["sample_ids"]
    features = np.asarray(released["features"])
    prefixes = [index for index, name in enumerate(ids)
                if int(name.rsplit("c", 1)[1]) <= 30]
    def predict(x, sample_ids):
        values = round5.predict_payload(payload, x, sample_ids)
        if "official_anchor" in payload:
            anchor = float(payload["official_anchor"][0])
            values = (1 - anchor) * values + anchor * round4.mlp_predict_from_arrays(payload, x)
        return values
    full = predict(features, ids)
    prefix = predict(features[prefixes], [ids[index] for index in prefixes])
    diff = float(np.max(np.abs(full[prefixes] - prefix)))
    assert diff <= 1e-8
    return {"event": event, "prefix_rows": len(prefixes), "max_abs_delta": diff}


def gas_class4_diagnostic(directory):
    event = "gas-mlp-dev-05"
    truth = read_json(directory / "work/released" / (event + ".json"))
    incumbent = load_seal(directory, "E2", event)
    candidate_path, = (directory / "seals/candidates").glob(f"seal-{event}-*.json")
    shadow = read_json(candidate_path)
    assert incumbent["sample_ids"] == shadow["sample_ids"] == truth["sample_ids"]
    rows = np.asarray(truth["labels"]) == 4
    result = {}
    for name, seal in (("incumbent", incumbent), ("forward_shadow", shadow)):
        probs = np.asarray(seal["probabilities"])[rows]
        others = probs[:, [0, 1, 2, 4, 5]].max(axis=1)
        margins = probs[:, 3] - others
        predicted = np.asarray(seal["values"])
        counts = Counter(predicted[rows].tolist())
        result[name] = {"class4_support": int(rows.sum()), "confusion": dict(counts),
                        "class4_recall": float(np.mean(predicted[rows] == 4)),
                        "class4_precision": float(rows[predicted == 4].mean()) if np.any(predicted == 4) else 0.0,
                        "class4_margin_quantiles": np.quantile(margins, [.1, .5, .9]).tolist()}
    return result


def engine_dev07_diagnostic(directory):
    event = "rul-dev-07"
    released = read_json(directory / "work/released" / (event + ".json"))
    static = load_seal(directory, "E0", event)
    histgb = load_seal(directory, "E2", event)
    assert static["sample_ids"] == histgb["sample_ids"] == released["sample_ids"]
    e0 = np.asarray(static["values"])
    e2 = np.asarray(histgb["values"])
    truth = np.asarray(released["labels"])
    cycles = np.asarray([int(name.rsplit("c", 1)[1]) for name in released["sample_ids"]])
    by_stage = {"cycles_1_to_30": cycles <= 30,
                "cycles_31_to_100": (cycles > 30) & (cycles <= 100),
                "cycles_over_100": cycles > 100}
    return {name: {"n": int(rows.sum()), "E0_rmse": score(e0[rows], truth[rows], "C"),
                   "HistGB_rmse": score(e2[rows], truth[rows], "C"),
                   "HistGB_minus_E0_sse": float(np.sum((e2[rows] - truth[rows]) ** 2 -
                                                       (e0[rows] - truth[rows]) ** 2))}
            for name, rows in by_stage.items()}


def frozen_compatibility(runs_dir):
    original = ROOT / "outputs/experiments"
    frozen = {
        "gas-r5": "d5r5-gas/gas-r5-20261112T181651Z",
        "bearing-r5": "d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z",
        "engine-r5": "d5r5-engine/engine-r5-main-20261113T023345",
        "engine-conservative": "d5r5-engine/engine-r5-conservative-20261113T023525",
    }
    compatibility = {}
    for name, path in frozen.items():
        baseline = read_json(original / path / "result.json")
        rerun_dir = runs_dir / (name + "-postfix")
        if not (rerun_dir / "result.json").is_file():
            rerun_dir = runs_dir / name
        rerun = read_json(rerun_dir / "result.json")
        max_delta = max(abs(old[arm] - new[arm])
                        for old, new in zip(baseline["per_event"], rerun["per_event"], strict=True)
                        for arm in ("E0_primary", "E2_primary"))
        assert max_delta <= 1e-8 and baseline["verdict"] == rerun["verdict"]
        assert baseline["config_sha256"] == rerun["config_sha256"]
        compatibility[name] = {"run": rerun_dir.name, "max_metric_delta": max_delta,
                               "digest_equal": baseline["semantic_digest"] == rerun["semantic_digest"]}
    return compatibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    runs_dir = args.out / "runs"
    runs = {}
    for directory in sorted(runs_dir.iterdir()):
        if (directory / "result.json").is_file():
            result = read_json(directory / "result.json")
            if result["status"] == "COMPLETED":
                runs[directory.name] = examine(directory)
    pairs = {}
    for name, rerun in runs.items():
        if not name.endswith("-repro"):
            continue
        first = runs[name.removesuffix("-repro")]
        assert [row["decision"] for row in first["events"]] == [row["decision"] for row in rerun["events"]]
        max_delta = max(abs(a["E2"] - b["E2"]) for a, b in
                        zip(first["events"], rerun["events"], strict=True))
        assert max_delta <= 1e-8 and first["verdict"] == rerun["verdict"]
        assert first["budget"] == rerun["budget"]
        pairs[name] = {"max_metric_delta": max_delta, "digest_equal": first["digest"] == rerun["digest"]}
    prefix = {name: engine_prefix_probe(runs_dir / name)
              for name in ("engine-r5", "engine-anchor") if name in runs}
    compatibility = frozen_compatibility(runs_dir)
    diagnostic = gas_class4_diagnostic(runs_dir / "gas-adaptive")
    write_json(args.out / "independent-audit.json", {
        "runs": runs, "reruns": pairs, "frozen_compatibility": compatibility,
        "engine_prefix_probes": prefix, "gas_batch7_diagnostic": diagnostic,
        "engine_dev07_diagnostic": engine_dev07_diagnostic(runs_dir / "engine-r5"),
        "audit_code_sha256": sha(Path(__file__)),
        "promotion_guard_code_sha256": sha(ROOT / "src/zhixun_engine/harness/live_stages.py"),
    })
    print(json.dumps({"audited": list(runs), "reruns": pairs, "prefix": prefix,
                      "frozen_compatibility": compatibility, "gas_batch7": diagnostic}))


if __name__ == "__main__":
    main()
