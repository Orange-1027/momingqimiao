"""Two-role, single-use forward evaluation. No training or platform imports."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "configs/r3/batch9.json"
sys.path.insert(0, str(ROOT / "platform_sdk"))
import numpy as np
from baselines.data import json_value
from baselines.model import Model


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"expected regular file ≤16 MiB: {path}")
    return path.read_bytes()


def write_once(path, value):
    with Path(path).open("xb") as file:
        file.write(encoded(value))
        file.flush()
        os.fsync(file.fileno())


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": sys.platform, "machine": platform.machine()}


def load_freeze(expected):
    raw = read(FREEZE)
    if sha(raw) != expected:
        raise ValueError("preregistration digest mismatch")
    config = json_value(raw)
    if config["environment"] != environment():
        raise ValueError("frozen evaluator environment mismatch")
    for name, digest in config["files"].items():
        if sha(read(ROOT / name)) != digest:
            raise ValueError(f"frozen file drift: {name}")
    return config


def models(config):
    result = {}
    for arm, spec in config["models"].items():
        model = Model.load(ROOT / spec["checkpoint"])
        if model.meta["classes"] != config["class_order"] or model.meta["paths"] != config["feature_paths"]:
            raise ValueError("checkpoint feature or class contract mismatch")
        if model.meta["steps"] != spec["steps"]:
            raise ValueError("checkpoint step mismatch")
        embedded = model.meta.get("predict_calibration")
        if spec["calibration_location"] == "external":
            if embedded is not None:
                raise ValueError("external calibration would be applied twice")
            model.meta["predict_calibration"] = spec["calibration"]
        elif embedded != spec["calibration"]:
            raise ValueError("unexpected embedded calibration")
        model.validate()
        result[arm] = model
    return result


def rows(raw, column):
    result = {}
    for line in raw.decode("utf-8").splitlines():
        row = json_value(line)
        if not isinstance(row, dict) or set(row) != {"id", column}:
            raise ValueError(f"expected exactly id and {column}")
        key = row["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("invalid or repeated sample ID")
        result[key] = row[column]
    return result


def predict(config, raw):
    inputs = rows(raw, "features")
    if len(inputs) != config["expected_rows"]:
        raise ValueError("feature row count differs from preregistration")
    if any(not isinstance(row, list) or len(row) != len(config["feature_paths"])
           or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
           for row in inputs.values()):
        raise ValueError("invalid dense feature vector")
    # Use the same batch-shaped numerical path as the research seal.
    x = np.asarray(list(inputs.values()), dtype=np.float64)
    predictions = {}
    for arm, model in models(config).items():
        p = model.predict(x)
        if not np.isfinite(p).all():
            raise ValueError("nonfinite predictions")
        predictions[arm] = {"classes": (p.argmax(axis=1) + 1).tolist(),
                            "probabilities": p.tolist()}
    return {"ids": list(inputs), "arms": predictions}


def metrics(y, p):
    cm = np.bincount((y - 1) * 6 + p - 1, minlength=36).reshape(6, 6)
    tp = cm.diagonal()
    actual, predicted = cm.sum(axis=1), cm.sum(axis=0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(6), where=actual + predicted > 0)
    return {"fixed6_macro_f1": float(f1.mean()), "accuracy": float(tp.sum() / len(y)),
            "worst_class_f1": float(f1.min()), "class_f1": f1.tolist(),
            "precision": [float(t / n) if n else 0.0 for t, n in zip(tp, predicted)],
            "recall": [float(t / n) if n else None for t, n in zip(tp, actual)],
            "actual_support": actual.tolist(), "predicted_support": predicted.tolist(),
            "confusion": cm.tolist(), "class6_to_class4": int(cm[5, 3]),
            "class4_to_class1": int(cm[3, 0])}


def score(config, seal, raw):
    labels = rows(raw, "label")
    ids = seal["ids"]
    if len(ids) != config["expected_rows"] or len(set(ids)) != len(ids) or set(ids) != set(labels):
        raise ValueError("feature and label IDs must match one-to-one")
    if any(type(v) is not int or v not in range(1, 7) for v in labels.values()):
        raise ValueError("invalid label, expected a class integer 1..6")
    y = np.array([labels[id_] for id_ in ids])
    if set(seal["arms"]) != set(config["models"]):
        raise ValueError("invalid sealed arm set")
    predictions = {arm: np.asarray(value["classes"]) for arm, value in seal["arms"].items()}
    if any(p.shape != y.shape or p.dtype.kind not in "iu" or not np.isin(p, range(1, 7)).all()
           for p in predictions.values()):
        raise ValueError("invalid sealed class values")
    measured = {arm: metrics(y, p) for arm, p in predictions.items()}
    r6 = measured["R6"]
    rule = config["decision"]
    truth_support = r6["actual_support"]
    lack_truth = len(y) < rule["min_total"] or any(
        n < minimum for n, minimum in zip(truth_support, rule["min_true_support"]))
    lack_precision = any(0 < r6["predicted_support"][c - 1] < rule["min_r6_predicted_support"]
                         for c in (4, 6))
    rng = np.random.Generator(np.random.PCG64(rule["bootstrap_seed"]))
    strata = [np.flatnonzero(y == c) for c in range(1, 7) if c in y]
    comparisons = {}
    statistics = np.empty((rule["bootstrap_draws"], 2, 2))
    for draw in statistics:
        ix = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        r = metrics(y[ix], predictions["R6"][ix])
        for index, arm in enumerate(("H1", "A0")):
            m = metrics(y[ix], predictions[arm][ix])
            draw[index] = [r[k] - m[k] for k in ("fixed6_macro_f1", "accuracy")]
    guards = {}
    for index, arm in enumerate(("H1", "A0")):
        m = measured[arm]
        contrasts = {}
        for j, key in enumerate(("fixed6_macro_f1", "accuracy")):
            interval = np.quantile(statistics[:, index, j], [0.025, 0.975], method="linear")
            contrasts[key] = {"delta": r6[key] - m[key], "percentile_95": interval.tolist()}
        comparisons[arm] = contrasts
        if not lack_truth:
            guards[arm] = {
                "accuracy": r6["accuracy"] >= m["accuracy"] - rule["max_accuracy_drop"],
                "recall_1": r6["recall"][0] >= m["recall"][0] - rule["max_recall_1_drop"],
                "recall_4": r6["recall"][3] >= m["recall"][3] - rule["max_recall_4_drop"],
                "precision_4": r6["precision"][3] >= max(rule["min_precision_4"],
                                    m["precision"][3] - rule["max_precision_4_drop"]),
                "precision_6": r6["precision"][5] >= max(rule["min_precision_6"],
                                    m["precision"][5] - rule["max_precision_6_drop"]),
                "worst_class_f1": r6["worst_class_f1"] >= m["worst_class_f1"] - rule["max_worst_f1_drop"],
            }
    primary = comparisons["H1"]["fixed6_macro_f1"]
    primary_pass = primary["delta"] >= rule["min_delta_h1"] and primary["percentile_95"][0] > 0
    no_positive_predictions = any(r6["predicted_support"][c - 1] == 0 for c in (4, 6))
    if lack_truth:
        verdict = "INCONCLUSIVE_TRUE_SUPPORT"
    elif no_positive_predictions:
        verdict = "FAIL"
    elif lack_precision:
        verdict = "INCONCLUSIVE_PREDICTED_SUPPORT"
    else:
        verdict = "PASS" if primary_pass and all(all(g.values()) for g in guards.values()) else "FAIL"
    return {"verdict": verdict, "arms": measured, "contrasts": comparisons,
            "primary_pass": primary_pass, "risk_guards": guards,
            "zero_r6_predictions_for_key_class": no_positive_predictions,
            "iid_assumption": "row resampling conditional on observed class counts",
            "scope": "one batch, descriptive under within-batch dependence"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "predict", "score"))
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    config = load_freeze(args.freeze_sha)
    if args.phase == "verify":
        models(config)
        print("Verified frozen evaluator and models; no evaluation file opened.")
        return
    if not all((args.run_dir, args.grant, args.input)):
        parser.error("predict and score require --run-dir, --grant and --input")
    grant_raw = read(args.grant)
    grant = json_value(grant_raw)
    if (grant.get("batch") != "Batch9" or grant.get("phase") != args.phase
            or grant.get("freeze_sha256") != args.freeze_sha
            or grant.get("run_id") != config["run_id"] or not grant.get("approval_ref")
            or grant.get("approval_ref") == "PENDING"
            or not isinstance(grant.get("input_sha256"), str)
            or len(grant["input_sha256"]) != 64):
        raise ValueError("matching custodian grant required")
    seal_path = args.run_dir / "predictions.json"
    if args.phase == "score":
        seal_raw = read(seal_path)
        prediction_start = json_value(read(args.run_dir / "predict.started.json"))
        if (sha(seal_raw) != grant.get("prediction_sha256")
                or prediction_start["freeze_sha256"] != args.freeze_sha
                or prediction_start["run_id"] != config["run_id"]):
            raise ValueError("label release must cite the previously escrowed seal")
        seal = json_value(seal_raw)
        if (seal["freeze_sha256"] != args.freeze_sha or seal["run_id"] != config["run_id"]
                or seal["feature_sha256"] != prediction_start["input_sha256"]):
            raise ValueError("prediction seal identity mismatch")
    # The custodian controls the one canonical append-only directory. A failure
    # after this marker consumes the phase and must be preserved for audit.
    write_once(args.run_dir / f"{args.phase}.started.json", {
        "grant_sha256": sha(grant_raw), "freeze_sha256": args.freeze_sha,
        "run_id": config["run_id"], "input_sha256": grant["input_sha256"]})
    raw = read(args.input)
    if sha(raw) != grant["input_sha256"]:
        raise ValueError("custodian input digest mismatch")
    if args.phase == "predict":
        write_once(seal_path, {**predict(config, raw), "feature_sha256": sha(raw),
                               "freeze_sha256": args.freeze_sha, "run_id": config["run_id"]})
        print(sha(read(seal_path)))
    else:
        write_once(args.run_dir / "evaluation.json", {
            **score(config, seal, raw), "label_sha256": sha(raw),
            "prediction_sha256": sha(seal_raw), "freeze_sha256": args.freeze_sha,
            "run_id": config["run_id"]})


if __name__ == "__main__":
    main()
