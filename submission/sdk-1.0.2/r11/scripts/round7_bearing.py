"""Whole-device and whole-condition probes, without the official fitted weights."""

import json
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from round6_bearing import LOO, SOURCE_TRAIN, SOURCE_VALID, measures
from run_round7 import OUT, sha, write_json

FIELDS = ("rms", "peak", "peak_to_peak", "mean_abs", "kurtosis", "skewness",
          "crest_factor", "shape_factor", "impulse_factor", "margin_factor",
          "spectral_centroid", "spectral_rms", "spectral_kurtosis", "dominant_freq",
          "band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")
AMPLITUDE = (0, 1, 2, 3, 14, 15, 16, 17, 18, 19, 20, 31, 32, 33)
ARMS = ("absolute", "relative_amplitude", "absolute_plus_relative")


def causal_amplitude(features):
    amplitude = np.log1p(np.abs(features[:, AMPLITUDE]))
    count = np.minimum(np.arange(1, len(amplitude) + 1), 10)
    reference = np.cumsum(amplitude[:10], axis=0)[count - 1] / count[:, None]
    return amplitude - reference


def load(public, predictions):
    grouped = {}
    with predictions.open(encoding="utf-8") as sealed:
        for split, allowed in (("train", SOURCE_TRAIN), ("validation", SOURCE_VALID)):
            with (public / f"{split}.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    device = row["meta"]["bearing"]
                    if device == "Bearing2_4" and split == "validation":
                        continue
                    if device not in allowed:
                        raise ValueError(f"Unexpected bearing: {device}")
                    signal = row["inputs"]["features"]
                    x = [float(signal[channel][field])
                         for channel in ("horizontal", "vertical") for field in FIELDS]
                    official = json.loads(next(sealed))["outputs"]["value"]
                    grouped.setdefault(device, []).append((row["meta"]["snapshot"], x,
                                                           row["answer"], official))
        if next(sealed, None) is not None or set(grouped) != SOURCE_TRAIN | SOURCE_VALID:
            raise ValueError("Frozen prediction alignment failed")
    output = {}
    for device, rows in sorted(grouped.items()):
        index, x, truth, official = zip(*sorted(rows), strict=True)
        if list(map(int, index)) != list(range(1, len(rows) + 1)):
            raise ValueError(f"Snapshot order is incomplete for {device}")
        x = np.asarray(x)
        relative = causal_amplitude(x)
        np.testing.assert_array_equal(relative[:7], causal_amplitude(x[:7]))
        output[device] = ({"absolute": x, "relative_amplitude": relative,
                           "absolute_plus_relative": np.column_stack((x, relative))},
                          np.asarray(truth, dtype=float), np.asarray(official, dtype=float))
    return output


def evaluate(out):
    public = Path(os.environ["BASELINE_ROOT"]) / "cpu-b-rul-20261110-v1/public"
    predictions = LOO / "work/predict-control/predictions.raw.jsonl"
    params = {"max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 30,
              "l2_regularization": 2.0, "early_stopping": False, "random_state": 42}
    write_json(out / "protocol.json", {
        "scope": "A_SIMULATED / OFFLINE_DIAGNOSTIC",
        "inputs": {path.name: sha(path) for path in
                   (public / "train.jsonl", public / "validation.jsonl", predictions)},
        "code_sha256": sha(Path(__file__)), "included": sorted(SOURCE_TRAIN | SOURCE_VALID),
        "arms": ARMS, "params": params,
        "hypothesis": "Sensor amplitudes relative to the causal first-ten reference improve transfer without known speed, load, elapsed time as a feature, or fault mode.",
        "primary": "All three LOCO groups reported; worst 40 Hz RMSE at most +2% against clean absolute arm; report positive-tail and overestimate changes.",
        "scope_limit": "The official comparison is contaminated on its own training devices and is not a clean training control.",
    })
    data = load(public, predictions)
    folds = {}
    for group in ("1", "2", "3"):
        train = [name for name in data if name[7] != group]
        test = [name for name in data if name[7] == group]
        folds[group] = {"train": train, "test": test, "arms": {}}
        for arm in ARMS:
            started = time.perf_counter()
            x = np.concatenate([data[name][0][arm] for name in train])
            y = np.concatenate([data[name][1] for name in train])
            weights = np.repeat([1 / len(data[name][1]) for name in train],
                                [len(data[name][1]) for name in train])
            model = HistGradientBoostingRegressor(**params).fit(
                x, y, sample_weight=weights / weights.mean())
            elapsed = time.perf_counter() - started
            stats = {}
            for name in test:
                features, truth, official = data[name]
                prediction = np.maximum(0, model.predict(features[arm]))
                metric = measures(prediction, truth)
                metric["relative_to_official"] = metric["rmse"] / measures(official, truth)["rmse"] - 1
                stats[name] = metric
                write_json(out / "predictions" / f"{name}-{arm}.json",
                           {"prediction": prediction.tolist(), "truth": truth.tolist(),
                            "official": official.tolist()})
            folds[group]["arms"][arm] = {"fit_seconds": elapsed, "devices": stats,
                                          "mean_rmse": mean(row["rmse"] for row in stats.values())}
        absolute = folds[group]["arms"]["absolute"]["devices"]
        for stats in folds[group]["arms"].values():
            for name, row in stats["devices"].items():
                row["relative_to_clean_absolute"] = row["rmse"] / absolute[name]["rmse"] - 1
                row["overestimate_delta_pp"] = 100 * (row["overestimate_rate"] -
                                                       absolute[name]["overestimate_rate"])
    write_json(out / "result.json", {"folds": folds, "prefix_invariance": True})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "bearing-loco")
    evaluate(parser.parse_args().out)
