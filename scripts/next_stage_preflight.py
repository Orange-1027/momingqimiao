import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "platform_sdk"
sys.path[:0] = [str(SDK), str(SDK / "sdk"), str(ROOT / "scripts"), str(ROOT / "src")]
from baselines.model import Model
from contest_harness.predict import Sample
from contest_submission import predict
from baselines.history import row_digest
from r5_batch9_incremental import SUBDIR, summary
from zhixun_engine.tasks.gas.dataset import load_unit


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def identify(path):
    model = Model.load(path)
    groups = {"parameters": model.params, "adam_first": model.first, "adam_second": model.second,
              "normalization": {"mean": model.mean, "scale": model.scale}}
    hashes = {group: {key: hashlib.sha256(val.tobytes()).hexdigest() for key, val in arrays.items()}
              for group, arrays in groups.items()}
    return model, {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size,
                   "metadata": model.meta.copy(), "tensor_sha256": hashes}


def sdk_predict(path, key, task, inputs):
    os.environ["CONTEST_ARTIFACT_PATH"] = path.name
    return predict(Sample(task, inputs, {"dataset_key": key, "artifact_id": "local-audit"}), path.parent)


def freeze(output, package, key, group, unit, code):
    path = package / "checkpoint.npz"
    _, record = identify(path)
    projections = {}
    for split in ("train", "validation"):
        source = package / "public" / (split + ".jsonl")
        data = rows(source)
        projections[split] = {"sha256": sha(source), "rows": len(data),
                              "groups": dict(Counter(str(row["meta"][group]) for row in data))}
        if split == "validation":
            values = [sdk_predict(path, key, "regression", row["inputs"])["value"] for row in data[:16]]
            assert all(np.isfinite(value) and value >= 0 for value in values)
    snapshot = output / f"checkpoint-{key}.npz"
    with snapshot.open("xb") as handle:
        handle.write(path.read_bytes())
    assert sha(snapshot) == record["sha256"]
    manifest = output / f"freeze-{key}.json"
    development = {"B": {"rmse": 370.81, "scope": "R13 in-domain equal-device static baseline"},
                   "C": {"rmse": 54.4495, "scope": "R13 pooled development stream static baseline"}}
    save(manifest, {"scope": "A_SIMULATED / PREAUTHORIZATION", "dataset_key": key, "metric": "RMSE",
                    "unit": unit, "reference": record, "frozen_checkpoint": snapshot.name,
                    "authorization": "NOT_GRANTED", "batch9_access": "NOT_ATTEMPTED",
                    "batch10_access": "NOT_ATTEMPTED", "host_active_checkpoint_sha256": "UNKNOWN",
                    "sdk_feature_only_smoke_rows": 16, "published_package_projections": projections,
                    "code_sha256": code, "development_reference": development[key]})
    save(output / f"seal-{key}.json", {manifest.name: sha(manifest), snapshot.name: sha(snapshot)})


def gas(experiments, package, data_root):
    r5 = experiments / "r5-batch9-incremental"
    independent = experiments / "batch9-independent-20261118"
    seal = read(independent / "evidence-manifest.json")
    assert all(sha(independent / name) == digest for name, digest in seal["artifact_sha256"].items())
    assert read(independent / "evaluation.json")["verdict"] == "FAIL"
    lineage = read(r5 / "parent-lineage.json")
    _, original = identify(ROOT / lineage["original_checkpoint"])
    bridge_path = r5 / "parent-calibration-bound.npz"
    bridge, bridge_record = identify(bridge_path)
    assert original["sha256"] == lineage["original_sha256"]
    assert bridge_record["sha256"] == lineage["calibration_bound_checkpoint_sha256"]
    assert original["tensor_sha256"] == bridge_record["tensor_sha256"]
    assert original["metadata"].get("predict_calibration") is None
    assert bridge.meta["predict_calibration"] == lineage["calibration"]
    pool = r5 / "frontier-7-holdout/local-state/gas_history/pool.npz"
    manifest = read(pool.with_name("manifest.json"))
    assert sha(pool) == manifest["npz_sha256"].removeprefix("sha256:")
    order = read(r5 / "E2_holdout/actual-fit-order.json")
    split = read(r5 / "batch9-dev-split.json")
    with np.load(pool, allow_pickle=False) as archive:
        ids, features, labels, row_hashes = (archive[key] for key in ("ids", "x", "y", "row_sha256"))
    ids = ids.tolist()
    assert ids == order["canonical_ids"] and set(ids) == set(order["optimization_ids"])
    assert len(ids) == len(set(ids)) == len(set(row_hashes)) == 9850
    assert {key for key in ids if key.startswith("gas.batch9#")} == set(split["fit_ids"])
    assert not set(ids).intersection(split["holdout_ids"])
    raw = {batch: load_unit(data_root, SUBDIR, f"gas.batch{batch}") for batch in range(1, 10)}
    assert raw[9].file_sha256 == seal["source_sha256"]
    all_features, feature_conflicts, labeled = {}, set(), set()
    for unit in raw.values():
        for values, label in zip(unit.features, unit.labels):
            feature_key = row_digest(0, values)
            label = int(label)
            if all_features.setdefault(feature_key, label) != label:
                feature_conflicts.add(feature_key)
            labeled.add((feature_key, label))
    assert not feature_conflicts and len(labeled) == sum(len(unit.labels) for unit in raw.values())
    for key, values, label, digest in zip(ids, features, labels, row_hashes):
        prefix, index = key.split("#row")
        unit = raw[int(prefix.removeprefix("gas.batch"))]
        assert np.array_equal(values, unit.features[int(index)]) and label + 1 == unit.labels[int(index)]
        assert row_digest(label, values) == digest
    fit_hashes = set(row_hashes)
    public = {}
    for batch, role in ((1, "train"), (2, "validation")):
        path = package / "public" / (role + ".jsonl")
        data = rows(path)
        raw_hashes = {row_digest(label - 1, values) for values, label in zip(raw[batch].features, raw[batch].labels)}
        digests = [row_digest(bridge.meta["classes"].index(row["answer"]), row["inputs"]["features"]) for row in data]
        assert set(digests) == raw_hashes
        intersection = sum(digest in fit_hashes for digest in digests)
        public[role] = {"sha256": sha(path), "rows": len(data), "fit_intersection": intersection}
    assert [public[role]["fit_intersection"] for role in ("train", "validation")] == [355, 994]
    older = rows(r5 / "old-domain-validation.jsonl")
    archived = read(r5 / "development-evaluation.json")
    assert not {row["id"] for row in older}.intersection(ids)
    return {"judgment": "GAS_E2_BLOCKED", "original_independent_verdict": "FAIL",
            "original_independent_evaluation_sha256": sha(independent / "evaluation.json"),
            "pool_manifest": manifest, "fit_by_batch": dict(Counter(key.split("#")[0] for key in ids)),
            "official_package": public, "batch2_team_initial_fit_authorized": True,
            "official_initial_checkpoint": identify(package / "checkpoint.npz")[1],
            "source_sha256_by_batch": {batch: unit.file_sha256 for batch, unit in raw.items()},
            "cross_id_duplicates": 0, "conflicting_feature_labels": 0,
            "batch2_formal_projection_first_release": "UNKNOWN", "original_r6": original,
            "results": old_domain(r5, bridge, bridge_record, older, archived),
            "class_order": bridge.meta["classes"], "archived_development_groups": archived["groups"]}


def old_domain(r5, bridge, bridge_record, older, archived):
    old_x = np.array([row["inputs"]["features"] for row in older])
    old_y = np.array([bridge.meta["classes"].index(row["answer"]) + 1 for row in older])
    masks = {f"batch{batch}": np.array([row["id"].startswith(f"gas.batch{batch}#") for row in older]) for batch in (1, 2)}
    masks["aggregate"] = np.ones(len(older), dtype=bool)
    results = {}
    for name in ("R6", "E1", "E2_holdout", "E4_holdout", "E2_holdout-matched-step", "E4_holdout-matched-step"):
        matched = name.endswith("-matched-step")
        path = r5 / ("parent-calibration-bound.npz" if name == "R6" else name + (".npz" if matched else "/checkpoint.npz"))
        model, record = identify(path)
        assert record["tensor_sha256"]["normalization"] == bridge_record["tensor_sha256"]["normalization"]
        if matched:
            model.meta["predict_calibration"] = bridge.meta["predict_calibration"]
        probabilities = model.predict(old_x)
        metrics = {group: summary(old_y[mask], probabilities[mask]) for group, mask in masks.items()}
        group = "old_domain_audit_matched_steps" if matched else "old_domain_audit"
        column = "common_parent_calibration" if matched else "native"
        historical_name = "E0" if name == "R6" else name.removesuffix("-matched-step")
        assert metrics["aggregate"] == archived["groups"][group][historical_name][column]
        if not matched:
            scores = np.array([[item["score"] for item in sdk_predict(path, "A", "classification", row["inputs"])] for row in older])
            delta = float(np.max(np.abs(scores - probabilities)))
            assert delta < 1e-12 and np.array_equal(scores.argmax(1), probabilities.argmax(1))
            training = read(path.with_name("training.json")) if name != "R6" else None
            if training is not None:
                assert training["checkpoint_sha256"].removeprefix("sha256:") == record["sha256"]
                assert training["parent_checkpoint_sha256"].removeprefix("sha256:") == bridge_record["sha256"]
            record.update(sdk_rows=len(older), max_sdk_delta=delta, training=training)
        results[name] = {**record, "old_domain_metrics": metrics}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not args.run_name.startswith("next-stage-") or not args.run_name.replace("-", "").isalnum():
        parser.error("invalid next-stage run name")
    experiments = ROOT / "outputs/experiments"
    output = experiments / args.run_name
    output.mkdir()
    sources = [Path(__file__).resolve(), ROOT / "scripts/r5_batch9_incremental.py", ROOT / "scripts/r3_batch9.py",
               *sorted(SDK.rglob("*.py")), *sorted((SDK / "baselines/configs").glob("*.json")), SDK / "delivery-identity.json"]
    code = {path.relative_to(ROOT).as_posix(): sha(path) for path in sources}
    for key, name, group, unit in (("B", "cpu-b-rul-20261110-v1", "bearing", "minutes"),
                                   ("C", "cpu-c-guide-20261110-v1", "source_subset", "cycles")):
        freeze(output, args.baseline_root / name, key, group, unit, code)
    save(output / "gas-audit.json", gas(experiments, args.baseline_root / "cpu-a-guide-20261110-v1", args.data_root))
    save(output / "code-sha256.json", code)


if __name__ == "__main__":
    main()
