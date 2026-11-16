"""Whole-bearing diagnostic using frozen official predictions and public rows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from run_round6 import DEFAULT_OUT, ROOT, write_json

LOO = ROOT / "outputs/experiments/d5r5-bearing/loo-r5-20261112T181809Z-9ea80c"
S1 = {"Bearing1_1", "Bearing1_2", "Bearing2_1"}
SOURCE_TRAIN = S1 | {"Bearing1_3", "Bearing2_2", "Bearing2_3",
                    "Bearing3_1", "Bearing3_2", "Bearing3_3"}
SOURCE_VALID = {"Bearing1_4", "Bearing3_4"}


def measures(prediction, truth):
    error = prediction - truth
    positive = error[error > 0]
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "overestimate_rate": float(np.mean(error > 0)),
            "positive_error_p95": float(np.quantile(positive, .95)) if len(positive) else 0.0}


def evaluate(out):
    package = Path(os.environ["BASELINE_ROOT"]) / "cpu-b-rul-20261110-v1/public"
    predictions = LOO / "work/predict-control/predictions.raw.jsonl"
    inputs = [package / "train.jsonl", package / "validation.jsonl", predictions]
    write_json(out / "protocol.json", {
        "scope": "OFFLINE_DIAGNOSTIC / A_SIMULATED",
        "fit_devices": sorted(S1), "public_train": sorted(SOURCE_TRAIN),
        "public_validation": sorted(SOURCE_VALID),
        "policies": {"official": "identity", "affine": "S1 scale",
                     "condition_fallback": "S1 scale in 35/37.5Hz; identity in 40Hz",
                     "condition_capped": "S1 scale in 35/37.5Hz; at most 10 minutes of correction in 40Hz"},
        "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in inputs},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    truth_by_device = {}
    with predictions.open(encoding="utf-8") as frozen:
        for path, allowed in zip(inputs[:2], (SOURCE_TRAIN, SOURCE_VALID), strict=True):
            with path.open(encoding="utf-8") as public:
                for line in public:
                    row = json.loads(line)
                    device = row["meta"]["bearing"]
                    if device not in allowed:
                        if device == "Bearing2_4" and path.name == "validation.jsonl":
                            continue
                        raise ValueError("Unexpected device in frozen public input")
                    p = float(json.loads(next(frozen))["outputs"]["value"])
                    truth_by_device.setdefault(device, []).append(
                        (int(row["meta"]["snapshot"]), p, float(row["answer"])))
        if next(frozen, None) is not None:
            raise ValueError("Public row and prediction counts differ")
    pool = np.asarray([row for device in sorted(S1) for row in truth_by_device[device]])
    scale = float(pool[:, 1] @ pool[:, 2] / (pool[:, 1] @ pool[:, 1]))
    original = json.loads((LOO / "result.json").read_text(encoding="utf-8"))
    original_scale = original["candidates"]["affine-scale-calib-v1"]["affine_scale"]
    if not np.isclose(scale, original_scale, rtol=0, atol=1e-12):
        raise ValueError("Frozen scale cannot be reproduced")
    devices = {}
    for device, rows in sorted(truth_by_device.items()):
        if device in S1:
            continue
        samples = np.asarray(sorted(rows))
        p, y = samples[:, 1], samples[:, 2]
        domain = "heldout_40hz" if device.startswith("Bearing3_") else "covered"
        correction = (scale - 1) * p
        values = {"official": p, "affine": p + correction,
                  "condition_fallback": p if domain == "heldout_40hz" else p + correction,
                  "condition_capped": (p + np.clip(correction, -10, 10)
                                       if domain == "heldout_40hz" else p + correction)}
        control = measures(p, y)
        metrics = {}
        for name, prediction in values.items():
            metric = measures(prediction, y)
            metric["relative_rmse"] = metric["rmse"] / control["rmse"] - 1
            metric["overestimate_delta_pp"] = 100 * (metric["overestimate_rate"] -
                                                     control["overestimate_rate"])
            metric["positive_error_p95_relative"] = (metric["positive_error_p95"] /
                                                      control["positive_error_p95"] - 1)
            metrics[name] = metric
        devices[device] = {"domain": domain, "n_samples": len(y), "metrics": metrics,
                           "diagnostic_oracle_scale": float(p @ y / (p @ p))}
    groups = {}
    for domain in ("covered", "heldout_40hz"):
        group = [row["metrics"] for row in devices.values() if row["domain"] == domain]
        groups[domain] = {name: {
            "mean_relative_rmse": mean(device[name]["relative_rmse"] for device in group),
            "worst_relative_rmse": max(device[name]["relative_rmse"] for device in group),
            "max_positive_error_p95_relative": max(device[name]["positive_error_p95_relative"]
                                                    for device in group),
            "mean_overestimate_delta_pp": mean(device[name]["overestimate_delta_pp"] for device in group),
        } for name in values}
    write_json(out / "result.json", {"scale": scale, "devices": devices, "groups": groups})
    print(json.dumps(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "bearing-domain")
    evaluate(parser.parse_args().out)
