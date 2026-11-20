"""Evaluate causal vibration trends and log RUL in device-held-out folds."""

import argparse
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from round6_bearing import LOO, measures
from round7_bearing import AMPLITUDE, load
from run_round8 import OUT, sha, write_json

ARMS = ("absolute", "trend", "log_target", "trend_log_target")
PARAMS = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
              l2_regularization=2.0, early_stopping=False, random_state=42)


def with_trend(x):
    magnitude = np.log1p(np.abs(x[:, AMPLITUDE]))
    fast, slow = magnitude[0].copy(), magnitude[0].copy()
    trend = np.empty_like(magnitude)
    for index, row in enumerate(magnitude):
        fast += (row - fast) * (2 / 9)
        slow += (row - slow) * (2 / 33)
        trend[index] = fast - slow
    return np.column_stack((x, trend))


def evaluate(out):
    public = Path(os.environ["BASELINE_ROOT"]) / "cpu-b-rul-20261110-v1/public"
    sealed = LOO / "work/predict-control/predictions.raw.jsonl"
    write_json(out / "protocol.json", {
        "scope": "A_SIMULATED / OFFLINE_DIAGNOSTIC", "arms": ARMS, "params": PARAMS,
        "inputs": {p.name: sha(p) for p in (public / "train.jsonl", public / "validation.jsonl", sealed)},
        "code_sha256": sha(Path(__file__)),
        "hypothesis": "Local amplitude trends preserve absolute severity and capture transient degradation. Log-RUL reduces long-life target leverage.",
        "acceptance": "Reduce 40 Hz mean RMSE, no whole-condition mean or worst-device deterioration above 2%, report leave-one-device-out and high-tail risk.",
        "weights": "Each fit device has equal total weight; no validation device rows in fit.",
    })
    data = load(public, sealed)
    features = {}
    for name, (representations, _, _) in data.items():
        x = representations["absolute"]
        features[name] = x, with_trend(x)
        np.testing.assert_array_equal(features[name][1][:19], with_trend(x[:19]))
    groups = {f"condition-{group}": [n for n in data if n[7] == group] for group in "123"}
    groups.update({f"device-{name}": [name] for name in data})
    folds = {}
    for fold, test in groups.items():
        train = [name for name in data if name not in test]
        lengths = [len(data[name][1]) for name in train]
        weights = np.repeat(1 / np.asarray(lengths), lengths)
        weights /= weights.mean()
        truth = np.concatenate([data[name][1] for name in train])
        fits = {}
        for arm in ARMS:
            trend, log_target = int("trend" in arm), "log_target" in arm
            x = np.concatenate([features[name][trend] for name in train])
            started = perf_counter()
            model = HistGradientBoostingRegressor(**PARAMS).fit(
                x, np.log1p(truth) if log_target else truth, sample_weight=weights)
            fit_time = perf_counter() - started
            per_device, predict_time = {}, 0.0
            for name in test:
                _, actual, official = data[name]
                started = perf_counter()
                y = model.predict(features[name][trend])
                y = np.maximum(0, np.expm1(y) if log_target else y)
                predict_time += perf_counter() - started
                per_device[name] = measures(y, actual)
                if arm == "absolute":
                    per_device[name]["official"] = measures(official, actual)
                write_json(out / "predictions" / fold / f"{name}-{arm}.json",
                           {"truth": actual.tolist(), "prediction": y.tolist()})
            fits[arm] = {"devices": per_device, "fit_seconds": fit_time,
                         "predict_seconds": predict_time,
                         "mean_rmse": mean(row["rmse"] for row in per_device.values())}
        folds[fold] = {"fit_devices": train, "held_devices": test, "arms": fits}
    write_json(out / "result.json", {"folds": folds, "prefix_invariance": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "bearing")
    evaluate(parser.parse_args().out)
