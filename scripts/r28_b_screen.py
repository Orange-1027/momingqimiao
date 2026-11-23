"""R28-B phase 2 stage A: offline candidate screening (sklearn probe).

Trains candidate nested-family models on the frozen R20 B FIT projection of a
round, evaluates them on (a) that round's public validation rows with the *exact*
frozen coarse-weight + risk-constraint selection (``r27_aux._select_weight``) and
(b) the frozen 1679-row full-length audit union with the exact
``scripts/run_r25_benchmark.py::score_data`` scoring.

This is an offline capability probe only: it never touches the locked terminal
set and never claims official numbers.  The deployable families must be
registered through ``platform_sdk/r28_bearing_family.py`` (or engine-hgb's HGB
backend) -- the screening rows record which backend each candidate maps to.

Writes outputs/experiments/r28-b/screening/{candidates.json, CANDIDATES.md}.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk" / "sdk"), str(ROOT / "scripts")]

import r27_aux  # noqa: E402
import run_r25_benchmark  # noqa: E402
from r28_b_diagnose import VectorModel, load_projection  # noqa: E402

OUT = ROOT / "outputs/experiments/r28-b/screening"
E2 = ROOT / "outputs/experiments/r27-final-20261123/E2-B"
SEED = 20261123
WEIGHTS = (0.10, 0.15, 0.25, 0.50, 0.75, 1.00)

# R27 E2-B final baseline on the frozen 1679-row audit union (protect these).
R27_BASELINE = {
    "rmse": 636.5991808182206, "mae": 518.8331854347128,
    "severe_overestimate_rate": 0.2537224538415724,
    "device_equal_mean_rmse": 416.80869225841815,
    "Bearing1_4": 251.7508695901771, "Bearing2_4": 334.6575049696731,
    "Bearing3_4": 664.0177022154041,
    "(0,100]": 275.4942856396578, "(100,200]": 359.9191633345716,
}


# ---------------------------------------------------------------------------
# candidate family trainers
# ---------------------------------------------------------------------------
def train_candidate(name, x, y, task="regression"):
    """Return (predict_fn, meta) for one offline candidate family."""
    from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    started = time.monotonic()
    if name == "numpy_et_r27":
        import numpy_family
        model = numpy_family.train_family("extra_trees", task, x, y, seed=SEED + 20261124,
                                          params={"n_estimators": 40, "max_depth": 8})
        predict = lambda matrix: numpy_family.predict_family(model, np.asarray(matrix, np.float64))  # noqa: E731
        meta = {"mapping": "engine-hgb HGB? no -> numpy_family families (r27 family seam)",
                "kind": "pure_numpy_et"}
    elif name.startswith("et"):
        params = {"n_estimators": 100, "n_jobs": 1, "random_state": SEED}
        target = "raw"
        if name == "et_default":
            pass
        elif name == "et_leaf5":
            params["min_samples_leaf"] = 5
        elif name == "et_deep":
            params.update(max_depth=16, min_samples_leaf=2)
        estimator = ExtraTreesRegressor(**params)
        estimator.fit(x, y)
        predict = lambda matrix, est=estimator: est.predict(np.asarray(matrix, np.float64))  # noqa: E731
        meta = {"mapping": "custom r28_bearing_family backend (sklearn ET payload)", "kind": "sklearn_et"}
    elif name.startswith("rf"):
        estimator = RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=SEED,
                                          min_samples_leaf=2)
        estimator.fit(x, y)
        predict = lambda matrix, est=estimator: est.predict(np.asarray(matrix, np.float64))  # noqa: E731
        meta = {"mapping": "custom r28_bearing_family backend (sklearn RF payload)", "kind": "sklearn_rf"}
    elif name == "knn25":
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        z = (x - center) / scale

        def predict(matrix):
            query = (np.asarray(matrix, np.float64) - center) / scale
            distances = ((query[:, None, :] - z[None, :, :]) ** 2).sum(axis=2)
            nearest = np.argpartition(distances, 25, axis=1)[:, :25]
            return y[nearest].mean(axis=1)
        meta = {"mapping": "custom r28_bearing_family backend (pure-NumPy kNN payload)", "kind": "knn"}
    elif name.startswith("hgb"):
        target = "sqrt" if "sqrt" in name else "raw"
        weight_mode = None
        if "longweight" in name:
            weight_mode = "long_life"
        elif "shortweight" in name:
            weight_mode = "short_life"
        params = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31,
                  "early_stopping": False, "random_state": SEED}
        if "_smallleaf" in name:
            params["min_samples_leaf"] = 5
        fit_y = np.sqrt(np.maximum(y, 0.0)) if target == "sqrt" else y
        weights = None
        if weight_mode == "long_life":
            median = float(np.median(y))
            weights = 1.0 + 2.0 * (y >= median).astype(np.float64)
        elif weight_mode == "short_life":
            weights = 1.0 + 2.0 * (y <= 100).astype(np.float64) + 2.0 * (y <= 25).astype(np.float64)
        estimator = HistGradientBoostingRegressor(**params)
        estimator.fit(x, fit_y, sample_weight=weights)
        if target == "sqrt":
            predict = lambda matrix, est=estimator: np.square(np.maximum(est.predict(np.asarray(matrix, np.float64)), 0.0))  # noqa: E731
        else:
            predict = lambda matrix, est=estimator: est.predict(np.asarray(matrix, np.float64))  # noqa: E731
        meta = {"mapping": ("engine-hgb HGB backend" if weight_mode is None
                            else "custom r28_bearing_family backend (sklearn HGB payload)"),
                "kind": "sklearn_hgb", "target_transform": target, "sample_weight": weight_mode}
    elif name.startswith("mlp"):
        hidden = {"mlp64": (64,), "mlp64x32": (64, 32), "mlp32x16": (32, 16)}.get(name.split("_")[0], (64, 32))
        target = "sqrt" if "sqrt" in name else "raw"
        scaler = StandardScaler().fit(x)
        xs = scaler.transform(x)
        fit_y = np.sqrt(np.maximum(y, 0.0)) if target == "sqrt" else y
        target_mean, target_scale = float(fit_y.mean()), float(fit_y.std() or 1.0)
        estimator = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", solver="adam",
                                 learning_rate_init=0.001, batch_size=128, max_iter=300,
                                 early_stopping=True, validation_fraction=0.1,
                                 n_iter_no_change=15, random_state=SEED)
        estimator.fit(xs, (fit_y - target_mean) / target_scale)

        def predict(matrix):
            raw = estimator.predict(scaler.transform(np.asarray(matrix, np.float64)))
            raw = raw * target_scale + target_mean
            return np.square(np.maximum(raw, 0.0)) if target == "sqrt" else raw
        meta = {"mapping": "custom r28_bearing_family backend (pure-NumPy MLP payload)",
                "kind": "sklearn_mlp", "hidden": list(hidden), "target_transform": target}
    else:
        raise ValueError("unknown candidate %r" % (name,))
    meta["fit_seconds"] = time.monotonic() - started
    return predict, meta


CANDIDATE_NAMES = (
    "numpy_et_r27",
    "et_default", "et_leaf5", "et_deep",
    "rf_leaf2",
    "knn25",
    "hgb_raw", "hgb_sqrt", "hgb_sqrt_longweight", "hgb_raw_longweight", "hgb_sqrt_shortweight",
    "mlp64_raw", "mlp64x32_raw", "mlp64_sqrt", "mlp64x32_sqrt",
)


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------
def union_metrics(task, prediction, union, label):
    model = VectorModel("regression", union["paths"], union["x"], prediction)
    metrics = run_r25_benchmark.score_data("B", model, union)
    baseline = R27_BASELINE
    safety = {
        "rmse": metrics["rmse"], "rmse_gain": baseline["rmse"] - metrics["rmse"],
        "rmse_relative": metrics["rmse"] / baseline["rmse"] - 1.0,
        "mae": metrics["mae"], "severe_overestimate_rate": metrics["severe_overestimate_rate"],
        "severe_delta": metrics["severe_overestimate_rate"] - baseline["severe_overestimate_rate"],
        "device_equal_mean_rmse": metrics["device_equal_mean_rmse"],
        "Bearing1_4_rmse": metrics["strata"]["Bearing1_4"]["rmse"],
        "Bearing2_4_rmse": metrics["strata"]["Bearing2_4"]["rmse"],
        "Bearing3_4_rmse": metrics["strata"]["Bearing3_4"]["rmse"],
        "(0,100]_rmse": metrics["rul_bins"]["(0,100]"]["rmse"],
        "(100,200]_rmse": metrics["rul_bins"]["(100,200]"]["rmse"],
        "(1000,inf]_rmse": metrics["rul_bins"]["(1000,inf]"]["rmse"],
    }
    checks = {
        "net_gain_1pct": safety["rmse_gain"] >= 0.01 * baseline["rmse"],
        "B1_4_within_5pct": safety["Bearing1_4_rmse"] <= baseline["Bearing1_4"] * 1.05,
        "B2_4_within_5pct": safety["Bearing2_4_rmse"] <= baseline["Bearing2_4"] * 1.05,
        "short_bins_not_worse": (safety["(0,100]_rmse"] <= baseline["(0,100]"]
                                 and safety["(100,200]_rmse"] <= baseline["(100,200]"]),
        "severe_not_worse": safety["severe_delta"] <= 1e-12,
        "B3_4_within_10pct": safety["Bearing3_4_rmse"] <= baseline["Bearing3_4"] * 1.10,
    }
    safety["checks"] = checks
    safety["all_safety"] = all(checks[key] for key in (
        "B1_4_within_5pct", "B2_4_within_5pct", "short_bins_not_worse",
        "severe_not_worse", "B3_4_within_10pct"))
    safety["win"] = bool(checks["net_gain_1pct"] and safety["all_safety"])
    return {"label": label, "metrics": metrics, "safety": safety}


def simulate_selection(dataset, main_predictions, family_predictions, expected, groups, classes,
                       parent_predictions, blend_space="raw"):
    """Run the frozen coarse-weight + risk-constraint selection verbatim."""
    return r27_aux._select_weight(dataset, main_predictions, family_predictions, expected, groups,
                                  classes, parent_predictions=parent_predictions,
                                  blend_space=blend_space)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    union = load_projection("val_r1")
    rounds = {}
    for number in (1, 5, 10):
        fit = load_projection(f"train_r{number:02d}")
        public = load_projection(f"validation_r{number:02d}")
        rounds[number] = {"fit": fit, "public": public}

    from baselines.model import Model
    main_mlp = {}
    for number, candidate in ((1, "r25-E2-B-candidate-r01"), (5, "r25-E2-B-candidate-r05")):
        main_mlp[number] = Model.load(E2 / "artifacts" / candidate / "checkpoint.npz")
    parent_mlp = {5: Model.load(E2 / "artifacts/r25-E2-B-candidate-r02/checkpoint.npz")}
    # R1 parent is the frozen R20 initial checkpoint.
    from run_r20_replay import Protocol
    cfg = json.loads((E2 / "frozen-config.json").read_text(encoding="utf-8"))
    baseline_dir = Path(cfg["invocation"][cfg["invocation"].index("--baseline") + 1])
    data_dir = Path(cfg["invocation"][cfg["invocation"].index("--data") + 1])
    protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization",
                        "B", baseline_dir, data_dir)
    parent_mlp[1] = protocol.model

    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED,
               "candidates": {}, "r27_baseline": R27_BASELINE,
               "selection_rounds": list(rounds)}
    for round_number in (1, 5):
        fit, public = rounds[round_number]["fit"], rounds[round_number]["public"]
        x_fit, y_fit = fit["x"], fit["y"]
        public_groups = public["bearing"]
        main_predictions = main_mlp[round_number].predict(public["x"])
        parent_predictions = parent_mlp[round_number].predict(public["x"])
        payload["candidates"][str(round_number)] = {}
        for candidate in CANDIDATE_NAMES:
            entry = {"candidate": candidate}
            try:
                predict, meta = train_candidate(candidate, x_fit, y_fit)
                entry["meta"] = meta
                family_public = np.asarray(predict(public["x"]), dtype=np.float64)
                selection = simulate_selection(
                    "B", main_predictions, family_public, public["y"], public_groups, [],
                    parent_predictions)
                entry["selection"] = {key: selection.get(key) for key in
                                      ("selected_weight", "main", "family", "selected_metrics")}
                weight = float(selection["selected_weight"])
                entry["attached"] = weight > 0
                # Blended predictor on the frozen audit union (deployment semantics:
                # main = this round's trained candidate MLP).
                family_union = np.asarray(predict(union["x"]), dtype=np.float64)
                main_union = main_mlp[round_number].predict(union["x"])
                blend_union = (1.0 - weight) * main_union + weight * family_union
                entry["union"] = {
                    "weight": weight,
                    "selected_blend": union_metrics("B", blend_union, union,
                                                    "%s@w%.2f" % (candidate, weight)),
                    "family_alone": union_metrics("B", family_union, union,
                                                  "%s@w1.00" % candidate),
                }
                weights = {}
                for grid_weight in WEIGHTS:
                    blended = (1.0 - grid_weight) * main_union + grid_weight * family_union
                    weights["%.2f" % grid_weight] = union_metrics(
                        "B", blended, union, "%s@w%.2f" % (candidate, grid_weight))
                entry["union"]["weight_grid"] = weights
                summary = entry["union"]["selected_blend"]["safety"]
                print("[screen] R%d %-22s w=%.2f union rmse %.2f (%+.2f%%) B1_4 %.1f B2_4 %.1f "
                      "long1k %.1f sev %.4f win=%s safe=%s (%.1fs)" % (
                          round_number, candidate, weight, summary["rmse"],
                          100 * summary["rmse_relative"], summary["Bearing1_4_rmse"],
                          summary["Bearing2_4_rmse"], summary["(1000,inf]_rmse"],
                          summary["severe_overestimate_rate"], summary["win"],
                          summary["all_safety"], meta["fit_seconds"]), flush=True)
            except Exception as exc:  # noqa: BLE001
                entry["error"] = "%s: %s" % (type(exc).__name__, exc)
                entry["traceback"] = traceback.format_exc()[-1500:]
                print("[screen] R%d %-22s FAILED %s" % (round_number, candidate, entry["error"]),
                      flush=True)
            payload["candidates"][str(round_number)][candidate] = entry
            (OUT / "candidates.json").write_text(json.dumps(payload, ensure_ascii=False),
                                                 encoding="utf-8")
    (OUT / "candidates.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("[screen] wrote %s" % (OUT / "candidates.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="")
    main(parser.parse_args())
