"""Verify the screening winner (wide single-hidden-layer MLP, sqrt target) before
pre-registering it as an R28 arm.

Checks:
* independent re-training with several seeds -> stability of the -2% gain;
* hidden-row split: the 421 frozen union rows NOT in the R5 public validation set
  (the rows the frozen weight selection never saw at R5) must improve too;
* per-bearing / per-RUL-bin detail and prediction sanity (finite, nonnegative);
* a pure-NumPy forward pass of the same sklearn MLP weights must reproduce the
  sklearn prediction (portability of the deployable payload);
* the same family trained on the R10 FIT (7423 rows) -> union, as later rounds see.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk" / "sdk"), str(ROOT / "scripts")]
import run_r25_benchmark  # noqa: E402
import r27_aux  # noqa: E402
from r28_b_diagnose import VectorModel, load_projection  # noqa: E402

OUT = ROOT / "outputs/experiments/r28-b/screening"
E2 = ROOT / "outputs/experiments/r27-final-20261123/E2-B"
HIDDEN = (64,)


def train_mlp_sqrt(x, y, seed):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    fit_y = np.sqrt(np.maximum(y, 0.0))
    target_mean, target_scale = float(fit_y.mean()), float(fit_y.std() or 1.0)
    estimator = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="tanh", solver="adam",
                             learning_rate_init=0.001, batch_size=128, max_iter=300,
                             early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=15, random_state=seed)
    estimator.fit(scaler.transform(x), (fit_y - target_mean) / target_scale)
    return scaler, estimator, target_mean, target_scale


def predict_mlp(model, x):
    scaler, estimator, target_mean, target_scale = model
    raw = estimator.predict(scaler.transform(np.asarray(x, dtype=np.float64)))
    raw = raw * target_scale + target_mean
    return np.square(np.maximum(raw, 0.0))


def numpy_forward(model, x):
    """Pure-numpy first-order forward of the sklearn MLP (deployable payload)."""
    scaler, estimator, target_mean, target_scale = model
    z = (np.asarray(x, dtype=np.float64) - scaler.mean_) / scaler.scale_
    hidden = np.tanh(z @ estimator.coefs_[0] + estimator.intercepts_[0])
    out = hidden @ estimator.coefs_[1] + estimator.intercepts_[1]
    raw = out[:, 0] * target_scale + target_mean
    return np.square(np.maximum(raw, 0.0))


def metrics(prediction, union):
    model = VectorModel("regression", union["paths"], union["x"], prediction)
    return run_r25_benchmark.score_data("B", model, union)


def line(tag, result, baseline=None):
    bins = result.get("rul_bins") or {}
    def get(name):
        return bins.get(name, {}).get("rmse", float("nan"))
    text = ("%-30s rmse %8.2f mae %8.2f B1 %7.1f B2 %7.1f B3 %7.1f sev %.4f "
            "bin0 %7.1f bin1 %7.1f long1k %7.1f") % (
        tag, result["rmse"], result["mae"], result["strata"]["Bearing1_4"]["rmse"],
        result["strata"]["Bearing2_4"]["rmse"], result["strata"]["Bearing3_4"]["rmse"],
        result["severe_overestimate_rate"], get("(0,100]"), get("(100,200]"),
        get("(1000,inf]"))
    if baseline is not None:
        text += " rel %+.2f%%" % (100 * (result["rmse"] / baseline - 1.0))
    return text


def main():
    union = load_projection("val_r1")
    fit5 = load_projection("train_r05")
    fit10 = load_projection("train_r10")
    public5 = load_projection("validation_r05")
    from baselines.model import Model
    r05_mlp = Model.load(E2 / "artifacts/r25-E2-B-candidate-r05/checkpoint.npz")
    r02_mlp = Model.load(E2 / "artifacts/r25-E2-B-candidate-r02/checkpoint.npz")
    mlp5 = r05_mlp.predict(union["x"])
    parent5 = r02_mlp.predict(union["x"])

    report = {"baseline_union_rmse": 636.5991808182206}
    # The frozen aux mechanism passes seed = engine.meta["seed"] (42) + AUX_SEED_SALT
    # (20261124) => 20261166, identical every round.  Three-member ensembles use
    # seed, seed+1, seed+2 (still deterministic, deployable as an averaged payload).
    engine_seed = 42 + 20261124
    seeds = (engine_seed, engine_seed + 1, engine_seed + 2, engine_seed + 3,
             engine_seed + 4)
    models = {}
    predictions = {}
    for seed in seeds:
        model = train_mlp_sqrt(fit5["x"], fit5["y"], seed)
        prediction = predict_mlp(model, union["x"])
        result = metrics(prediction, union)
        models[seed] = (model, prediction, result)
        predictions[seed] = prediction
        print(line("mlp64_sqrt seed=%d" % seed, result, 636.5991808182206), flush=True)
        report["seed_%d" % seed] = {"rmse": result["rmse"]}
    for size in (3, 5):
        ensemble = np.mean([predictions[seed] for seed in seeds[:size]], axis=0)
        result = metrics(ensemble, union)
        print(line("mlp64_sqrt ensemble%d" % size, result, 636.5991808182206), flush=True)
        report["ensemble_%d" % size] = {
            "rmse": result["rmse"],
            "severe": result["severe_overestimate_rate"],
            "B1_4": result["strata"]["Bearing1_4"]["rmse"],
            "B2_4": result["strata"]["Bearing2_4"]["rmse"],
            "(0,100]": result["rul_bins"]["(0,100]"]["rmse"],
            "(100,200]": result["rul_bins"]["(100,200]"]["rmse"]}
    prediction = predictions[engine_seed]
    model = models[engine_seed][0]
    portable = numpy_forward(model, union["x"])
    print("pure-numpy forward max |diff| vs sklearn: %.3e" % np.max(np.abs(portable - prediction)))
    report["numpy_forward_max_abs_diff"] = float(np.max(np.abs(portable - prediction)))

    # hidden-row split (R5): union rows NOT released as R5 public validation
    public_ids = set(public5["ids"])
    hidden = np.array([identity not in public_ids for identity in union["ids"]])
    print("hidden rows at R5:", int(hidden.sum()), "of", len(union["ids"]))
    e2_predictor = None
    hidden_metrics = {}
    for tag, arm_prediction in (("mlp64_sqrt", prediction), ("main_mlp_r05", mlp5),
                                ("parent_mlp_r02", parent5)):
        subset = {"ids": [i for i, flag in zip(union["ids"], hidden) if flag],
                  "x": union["x"][hidden], "y": union["y"][hidden],
                  "meta": [m for m, flag in zip(union["meta"], hidden) if flag],
                  "bearing": union["bearing"][hidden], "groups": None, "paths": union["paths"]}
        model_svc = VectorModel("regression", union["paths"], subset["x"],
                                arm_prediction[hidden])
        result = run_r25_benchmark.score_data("B", model_svc, subset)
        hidden_metrics[tag] = result
        print(line("hidden427 " + tag, result), flush=True)
    report["hidden_rows"] = int(hidden.sum())
    report["hidden_metrics"] = {key: {"rmse": value["rmse"],
                                      "strata": {k: v["rmse"] for k, v in value["strata"].items()}}
                                for key, value in hidden_metrics.items()}

    # family trained on the R10 FIT
    model10 = train_mlp_sqrt(fit10["x"], fit10["y"], seeds[0])
    prediction10 = predict_mlp(model10, union["x"])
    result10 = metrics(prediction10, union)
    print(line("mlp64_sqrt r10fit", result10, 636.5991808182206), flush=True)
    report["r10_fit"] = {"rmse": result10["rmse"]}

    # expected full-run behaviour at R5: frozen selection weight on R5 public rows.
    public_prediction = predict_mlp(model, public5["x"])
    selection = r27_aux._select_weight(
        "B", r05_mlp.predict(public5["x"]), public_prediction, public5["y"],
        list(public5["bearing"]), [], parent_predictions=r02_mlp.predict(public5["x"]))
    weight = float(selection["selected_weight"])
    blended = (1.0 - weight) * mlp5 + weight * prediction
    result_blend = metrics(blended, union)
    print(line("R5 selected blend w=%.2f" % weight, result_blend, 636.5991808182206), flush=True)
    report["r5_selection_weight"] = weight
    report["r5_blend_union"] = {"rmse": result_blend["rmse"]}
    # R1 selection (public validation == full union at R1)
    model1 = train_mlp_sqrt(load_projection("train_r01")["x"], load_projection("train_r01")["y"],
                            seeds[0])
    prediction1 = predict_mlp(model1, union["x"])
    from run_r20_replay import Protocol
    cfg = json.loads((E2 / "frozen-config.json").read_text(encoding="utf-8"))
    baseline_dir = Path(cfg["invocation"][cfg["invocation"].index("--baseline") + 1])
    data_dir = Path(cfg["invocation"][cfg["invocation"].index("--data") + 1])
    protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization",
                        "B", baseline_dir, data_dir)
    initial = protocol.model
    main1 = Model.load(E2 / "artifacts/r25-E2-B-candidate-r01/checkpoint.npz")
    selection1 = r27_aux._select_weight(
        "B", main1.predict(union["x"]), prediction1, union["y"], list(union["bearing"]), [],
        parent_predictions=initial.predict(union["x"]))
    weight1 = float(selection1["selected_weight"])
    blended1 = (1.0 - weight1) * main1.predict(union["x"]) + weight1 * prediction1
    result1 = metrics(blended1, union)
    print(line("R1 selected blend w=%.2f" % weight1, result1, 636.5991808182206), flush=True)
    report["r1_selection_weight"] = weight1
    report["r1_blend_union"] = {"rmse": result1["rmse"],
                                "severe": result1["severe_overestimate_rate"]}
    (OUT / "verify_mlp64_sqrt.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print("wrote", OUT / "verify_mlp64_sqrt.json", flush=True)


if __name__ == "__main__":
    main()
