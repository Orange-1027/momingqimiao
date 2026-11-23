"""R28-B stage 1: quantitative diagnosis of the B (XJTU-SY RUL) long-life error.

Everything is read-only over the frozen R20 protocol / R27 artifacts.  Nothing
here is a deployable model: the script only measures, decomposes and explains the
error of the R27 E2-B final selected predictor (main MLP + nested pure-NumPy
ExtraTrees, blend weight 0.15) on the frozen 1679-row full-length B validation
union and the per-round public validation / clean-audit sets.

Stages
------
``projections``
    Replays the frozen R20 ``high_utilization`` B stream round by round and saves
    the exact row sets used by the score (never terminal rows):
      * ``val_r1``   -- official R1 validation projection (1679 rows = audit union)
      * ``valid_rN`` -- that round's newly released public validation rows
      * ``fit_rN``   -- that round's cumulative FIT rows (with meta)
``predict``
    Loads the R27 E2-B / E1-B / E1f-B artifacts, scores main MLP alone, nested
    family alone and the blended deployable predictor, exports the per-row CSV and
    the bearing x RUL-bin x sign decomposition.
``probe``
    Device-generalisation / capacity probes on the same frozen rows: condition-3
    transfer, in-domain blocked CV, nearest-neighbour RUL ambiguity, feature drift.

Usage (PowerShell):
  $env:PYTHONUTF8='1'; $env:PYTHONPATH='src;platform_sdk;platform_sdk/sdk;scripts'
  .venv\\Scripts\\python.exe scripts/r28_b_diagnose.py --stage projections
  .venv\\Scripts\\python.exe scripts/r28_b_diagnose.py --stage predict
  .venv\\Scripts\\python.exe scripts/r28_b_diagnose.py --stage probe
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk"/"sdk"), str(ROOT / "scripts")]

from run_r20_replay import Protocol  # noqa: E402
from run_r25_benchmark import load_scoring_data  # noqa: E402

R27 = ROOT / "outputs/experiments/r27-final-20261123"
OUT = ROOT / "outputs/experiments/r28-b/diagnosis"
META_KEYS = ("bearing", "snapshot", "source_batch", "source_subset", "unit", "cycle")
RUL_EDGES = (0.0, 100.0, 200.0, 300.0, 500.0, 1000.0, float("inf"))


# ---------------------------------------------------------------------------
# stage 1: frozen projections
# ---------------------------------------------------------------------------
def frozen_invocation(task="B"):
    cfg = json.loads((R27 / f"E2-{task}" / "frozen-config.json").read_text(encoding="utf-8"))
    inv = cfg["invocation"]
    return (ROOT / inv[inv.index("--protocol-dir") + 1],
            Path(inv[inv.index("--baseline") + 1]),
            Path(inv[inv.index("--data") + 1]))


def save_projection(tag, data, directory):
    meta = [{key: row.get(key) for key in META_KEYS if row.get(key) is not None}
            for row in data["meta"]]
    np.savez_compressed(directory / f"{tag}.npz", x=data["x"], y=data["y"], ids=np.array(data["ids"], dtype=object))
    (directory / f"{tag}.json").write_text(json.dumps(
        {"tag": tag, "rows": len(data["ids"]), "feature_paths": data["paths"],
         "meta": meta, "ids": data["ids"]}, ensure_ascii=False), encoding="utf-8")
    print("[projections] saved %-10s rows=%d" % (tag, len(data["ids"])), flush=True)


def stage_projections(args):
    protocol_dir, baseline, data_dir = frozen_invocation()
    OUT.mkdir(parents=True, exist_ok=True)
    directory = OUT / "projections"
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir()
    work = OUT / "work"
    work.mkdir(exist_ok=True)
    protocol = Protocol(protocol_dir, "high_utilization", "B", baseline, data_dir)
    reference = protocol.model
    rounds = {}
    for number in range(1, 11):
        target = work / f"r{number:02d}"
        if target.exists():
            shutil.rmtree(target)
        paths, evidence = protocol.project(number, target)
        rounds[number] = {"evidence": evidence, "paths": {key: str(value) for key, value in paths.items()}}
        if number in args.rounds:
            for role, path in paths.items():
                data = load_scoring_data(path, reference)
                save_projection(f"{role}_r{number:02d}", data, directory)
    official = load_scoring_data(protocol.official["validation"], reference)
    save_projection("val_r1", official, directory)
    # Cross-check: the official 1679-row validation projection is exactly the
    # frozen audit union used by every R26/R27 score.
    audit_ids = set(official["ids"])
    assert audit_ids == protocol.original_ids["validation"], "audit union mismatch"
    assert not audit_ids & protocol.terminal, "terminal row in audit union"
    (directory / "rounds.json").write_text(json.dumps(
        {"rounds": rounds, "validation_union_rows": len(audit_ids),
         "fit_rows_by_round": {n: rounds[n]["evidence"]["cumulative_fit_rows"] for n in rounds},
         "valid_rows_by_round": {n: rounds[n]["evidence"]["validation_rows"] for n in rounds},
         "terminal_rows_exposed": 0}, ensure_ascii=False, indent=1), encoding="utf-8")
    for path in work.iterdir():
        shutil.rmtree(path)
    work.rmdir()
    print("[projections] done: val_r1 rows=%d fit rows r05=%d r10=%d" % (
        len(audit_ids), rounds[5]["evidence"]["cumulative_fit_rows"],
        rounds[10]["evidence"]["cumulative_fit_rows"]), flush=True)


# ---------------------------------------------------------------------------
# data / predictor loaders
# ---------------------------------------------------------------------------
def load_projection(tag):
    directory = OUT / "projections"
    arrays = np.load(directory / f"{tag}.npz", allow_pickle=True)
    record = json.loads((directory / f"{tag}.json").read_text(encoding="utf-8"))
    ids = [str(item) for item in arrays["ids"]]
    meta = record["meta"]
    bearing = np.array([row.get("bearing") for row in meta])
    snapshot = np.array([row.get("snapshot", -1) for row in meta])
    groups = bearing
    return {"ids": ids, "x": arrays["x"], "y": arrays["y"], "meta": meta,
            "bearing": bearing, "snapshot": snapshot, "groups": None,
            "paths": record["feature_paths"]}


def rul_bin(values):
    """Diagnostic RUL bands.  Unlike ``score_data`` (strict ``low < y``) the first
    band also holds the 3 rows with RUL exactly 0 so the decomposition covers
    every frozen row; the difference is noted in the report."""
    values = np.asarray(values, dtype=np.float64)
    names = np.empty(len(values), dtype=object)
    edges = (-1.0,) + RUL_EDGES[1:]
    labels = ["(0,100]"] + ["(%g,%g]" % (low, high)
                            for low, high in zip(RUL_EDGES[1:-1], RUL_EDGES[2:])]
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        names[(values > low) & (values <= high)] = labels[index]
    assert all(name is not None for name in names), "unbinned RUL value"
    return names


def mse_parts(error, mask):
    count = int(mask.sum())
    if not count:
        return None
    return {"rows": count,
            "rmse": float(np.sqrt(np.mean(error[mask] ** 2))),
            "mae": float(np.mean(np.abs(error[mask]))),
            "bias": float(np.mean(error[mask])),
            "mean_abs_bias": abs(float(np.mean(error[mask]))),
            "severe_overestimate_rate": float(np.mean(error[mask] > 120)),
            "underestimate_rate": float(np.mean(error[mask] < -120)),
            "mse": float(np.mean(error[mask] ** 2)),
            "mse_share": float(count * np.mean(error[mask] ** 2) / len(error) / np.mean(error ** 2))}


class VectorModel:
    """Pre-computed prediction vector behind the frozen scoring interface.

    ``score_data`` scores per-group / per-bin subsets, so the adapter resolves
    every subset row back to its frozen-row prediction by exact row identity.
    """

    def __init__(self, task, paths, x_all, prediction):
        self.meta = {"task": task, "classes": [], "paths": list(paths)}
        self._prediction = np.asarray(prediction, dtype=np.float64)
        self._lookup = {np.asarray(row, dtype=np.float64).tobytes(): float(value)
                        for row, value in zip(np.asarray(x_all, dtype=np.float64), self._prediction)}

    def predict(self, x):
        values = []
        for row in np.asarray(x, dtype=np.float64):
            key = row.tobytes()
            if key not in self._lookup:
                raise ValueError("adapter got a row outside the frozen row set")
            values.append(self._lookup[key])
        return np.asarray(values, dtype=np.float64)


class LegacyBlendPredictor:
    """R27 semantics: raw-scale convex blend of main MLP and pure-NumPy family.

    Loaded straight from the frozen artifact (``checkpoint.npz`` + ``aux_r27.*``)
    instead of the in-flight R27/R28 loader seam, so the R27 baseline numbers are
    reproduced bit-for-bit independently of concurrent harness changes.
    """

    def __init__(self, main, family_model, weight, declaration):
        self._main = main
        self._family = family_model
        self._weight = float(weight)
        self.declaration = dict(declaration)
        self.meta = dict(main.meta)
        self.meta["r27_aux"] = {"family": declaration.get("family"),
                                "blend_weight": self._weight, "attached": True}

    def predict(self, x):
        import numpy_family
        x = np.asarray(x, dtype=np.float64)
        main = np.asarray(self._main.predict(x), dtype=np.float64)
        if self._weight <= 0:
            return main
        family = np.asarray(numpy_family.predict_family(self._family, x), dtype=np.float64)
        transform = self.declaration.get("target_transform", "identity")
        if transform == "sqrt":
            family = np.square(np.maximum(family, 0.0))
        elif transform == "log1p":
            family = np.expm1(np.maximum(family, 0.0))
        blend_space = self.declaration.get("blend_space", "raw")
        if blend_space == "sqrt":
            blended = np.square(np.maximum(
                (1.0 - self._weight) * np.sqrt(np.maximum(main, 0.0))
                + self._weight * np.sqrt(np.maximum(family, 0.0)), 0.0))
        else:
            blended = (1.0 - self._weight) * main + self._weight * family
        return blended


def load_legacy_blend(artifact_dir):
    """Return (main MLP predictor, family predictor, LegacyBlendPredictor)."""
    import numpy_family
    from baselines.model import Model

    artifact_dir = Path(artifact_dir)
    main = Model.load(artifact_dir / "checkpoint.npz")
    declaration = json.loads((artifact_dir / "aux_r27.json").read_text(encoding="utf-8"))
    family = numpy_family.load_family(artifact_dir / "aux_r27.npz")
    blended = LegacyBlendPredictor(main, family, declaration["blend_weight"], declaration)
    return main, family, blended


def load_arm_predictions(task="B"):
    """Every predictor that matters for the R27 B story, on the same frozen rows."""
    arms = {}

    def add(name, predictor, kind, source):
        arms[name] = {"predictor": predictor, "kind": kind, "source": source}

    import r27_aux
    import numpy_family
    from baselines.model import Model

    def loaded(path):
        return r27_aux.load_checkpoint_predictor(Path(path))

    e2 = R27 / f"E2-{task}"
    e1 = R27 / f"E1-{task}"
    e1f = R27 / f"E1f-{task}"
    # The run-root selected.npz only copies the checkpoint; the deployable
    # predictor (with sibling aux_r27.*) is the selected artifact directory, the
    # same path the runner scored.  E2-B final = r05 (weight 0.15), E1-B = r02,
    # E1f-B = r03 (weight 0.25).  Legacy artifacts are loaded with the explicit
    # R27 raw-blend semantics (LegacyBlendPredictor), independent of the R28
    # harness seam.
    e2_r05_dir = e2 / "artifacts/r25-E2-B-candidate-r05"
    e1_r02 = e1 / "artifacts/r25-E1-B-candidate-r02/checkpoint.npz"
    e1f_r03_dir = e1f / "artifacts/r25-E1f-B-candidate-r03"
    if (e2_r05_dir / "aux_r27.json").is_file():
        main, family, blended = load_legacy_blend(e2_r05_dir)
        add("E2_final", blended, "blended_final", str(e2_r05_dir))
        add("E2_r05_mlp", main, "mlp", str(e2_r05_dir / "checkpoint.npz"))
        add("E2_r05_family", _FamilyPredictor(family), "family_native", str(e2_r05_dir / "aux_r27.npz"))
        add("E2_r05_family_inverse", _FamilyPredictor(family), "family_inverse_identity",
            str(e2_r05_dir / "aux_r27.npz"))
        if "E2_r05_family_inverse" in arms:
            arms["E2_r05_family_inverse"]["family_model"] = family
    if (e1f_r03_dir / "aux_r27.json").is_file():
        _, _, blended_fixed = load_legacy_blend(e1f_r03_dir)
        add("E1f_final", blended_fixed, "blended_fixed", str(e1f_r03_dir))
    if (e2_r05_dir / "checkpoint.npz").is_file():
        add("E2_r05_harness", loaded(e2_r05_dir / "checkpoint.npz"), "blended_via_harness",
            str(e2_r05_dir / "checkpoint.npz"))
    for name, path in (("E2_r01_mlp", e2 / "artifacts/r25-E2-B-candidate-r01/checkpoint.npz"),
                       ("E2_r02_mlp", e2 / "artifacts/r25-E2-B-candidate-r02/checkpoint.npz"),
                       ("E2_r06_mlp", e2 / "artifacts/r25-E2-B-candidate-r06/checkpoint.npz"),
                       ("E2_r08_mlp", e2 / "artifacts/r25-E2-B-candidate-r08/checkpoint.npz")):
        if path.is_file():
            add(name, Model.load(path), "mlp", str(path))
    if e1_r02.is_file():
        add("E1_final", loaded(e1_r02), "mlp", str(e1_r02))
    # Initial platform checkpoint (R20 R1 parent chain root).
    try:
        protocol_dir, baseline, data_dir = frozen_invocation()
        from run_r20_replay import Protocol
        probe = Protocol(protocol_dir, "high_utilization", task, baseline, data_dir)
        add("R20_initial", probe.model, "mlp", "configs/data_protocols/r20-frozen-v2")
    except Exception as exc:  # noqa: BLE001
        print("[predict] initial checkpoint skipped: %s" % exc, flush=True)
    return arms


class _FamilyPredictor:
    def __init__(self, model):
        self._model = model
        self.meta = {"task": model.get("meta", {}).get("task", "regression"), "classes": []}

    def predict(self, x):
        import numpy_family
        return numpy_family.predict_family(self._model, np.asarray(x, dtype=np.float64))


def score_arms(arms, data, tags=("val_union",)):
    import run_r25_benchmark
    results = {}
    for name, arm in arms.items():
        predictor = arm["predictor"]
        if hasattr(predictor, "predict") and predictor.meta.get("classes") == []:
            predictor = VectorModel("regression", data["paths"], predictor.predict(data["x"]))
        elif not hasattr(predictor, "meta"):
            predictor = VectorModel("regression", data["paths"], predictor.predict(data["x"]))
        else:
            predictor = predictor
        results[name] = {"kind": arm["kind"], "source": arm["source"],
                         "metrics": run_r25_benchmark.score_data("B", predictor, data)}
    return results


# ---------------------------------------------------------------------------
# stage 2: predict / decompose
# ---------------------------------------------------------------------------
def stage_predict(args):
    data = load_projection("val_r1")
    x, y = data["x"], data["y"]
    arms = load_arm_predictions("B")
    predictions = {}
    for name, arm in arms.items():
        predictions[name] = np.asarray(arm["predictor"].predict(x), dtype=np.float64)
    actual = np.asarray(y, dtype=np.float64)
    bins = rul_bin(actual)
    outcome = {"rows": int(len(y)),
               "id_sha256": "sha256:" + __import__("hashlib").sha256(
                   "\n".join(sorted(data["ids"])).encode()).hexdigest(),
               "arms": {}, "decomposition": {}, "bin_oracle_floor": {}, "blend_weights": {}}

    import run_r25_benchmark
    for name, prediction in predictions.items():
        model = VectorModel("regression", data["paths"], x, prediction)
        metrics = run_r25_benchmark.score_data("B", model, data)
        error = prediction - actual
        outcome["arms"][name] = {
            "kind": arms[name]["kind"], "source": arms[name]["source"],
            "metrics": metrics, "prediction_stats": {
                "min": float(prediction.min()), "max": float(prediction.max()),
                "mean": float(prediction.mean()), "std": float(prediction.std())}}
        decomposition = {}
        for bearing in sorted(set(data["bearing"])):
            bearing_mask = data["bearing"] == bearing
            decomposition[bearing] = {}
            for name_bin in sorted(set(bins)):
                mask = bearing_mask & (bins == name_bin)
                part = mse_parts(error, mask)
                if part:
                    decomposition[bearing][name_bin] = part
            decomposition[bearing]["ALL"] = mse_parts(error, bearing_mask)
        decomposition["ALL"] = {}
        for name_bin in sorted(set(bins)):
            decomposition["ALL"][name_bin] = mse_parts(error, bins == name_bin)
        outcome["decomposition"][name] = decomposition

    # RUL-order diagnostics per device: does the predictor order rows by true RUL?
    from scipy.stats import spearmanr
    order = {}
    for bearing in sorted(set(data["bearing"])):
        mask = data["bearing"] == bearing
        order[bearing] = {"rows": int(mask.sum())}
        for name, prediction in predictions.items():
            order[bearing][name] = {
                "spearman": float(spearmanr(prediction[mask], actual[mask]).correlation)}
    outcome["order"] = order

    # Oracle floor: knowing only the true RUL bin, best constant prediction.
    floor = {}
    total_mse_floor = 0.0
    for name_bin in sorted(set(bins)):
        mask = bins == name_bin
        values = actual[mask]
        constant = float(np.mean(values))
        total_mse_floor += float(np.sum((values - constant) ** 2))
        floor[name_bin] = {"rows": int(mask.sum()), "y_mean": constant,
                           "y_std": float(np.std(values)),
                           "oracle_constant_rmse": float(np.sqrt(np.mean((values - constant) ** 2))),
                           "y_min": float(values.min()), "y_max": float(values.max())}
    floor["ALL"] = {"rows": int(len(y)), "oracle_bin_constant_rmse": float(
        np.sqrt(total_mse_floor / len(y)))}
    outcome["bin_oracle_floor"] = floor

    # Blend-weight sensitivity on the frozen union (diagnosis only, not selection).
    family = predictions.get("E2_r05_family")
    mlp = predictions.get("E2_r05_mlp")
    if family is not None and mlp is not None:
        blend = {}
        for weight in (0.0, 0.10, 0.15, 0.25, 0.50, 0.75, 1.00):
            prediction = (1.0 - weight) * mlp + weight * family
            error = prediction - actual
            model = VectorModel("regression", data["paths"], x, prediction)
            metrics = run_r25_benchmark.score_data("B", model, data)
            blend["%.2f" % weight] = {
                "weight": weight, "rmse": metrics["rmse"], "mae": metrics["mae"],
                "device_equal_mean_rmse": metrics["device_equal_mean_rmse"],
                "severe_overestimate_rate": metrics["severe_overestimate_rate"],
                "rul_bins": {key: row["rmse"] for key, row in metrics["rul_bins"].items()},
                "strata": {key: row["rmse"] for key, row in metrics["strata"].items()}}
        outcome["blend_weights"] = blend

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predict_metrics.json").write_text(
        json.dumps(outcome, ensure_ascii=False, indent=1), encoding="utf-8")

    # Per-row CSV for the main three arms (deployable final, MLP alone, family alone).
    import csv
    columns = ["id", "bearing", "snapshot", "rul_true", "rul_bin",
               "pred_E2_final", "pred_E2_r05_mlp", "pred_E2_r05_family",
               "pred_E1_final", "pred_R20_initial",
               "res_E2_final", "res_E2_r05_mlp", "res_E2_r05_family"]
    with (OUT / "rows_val_union.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(len(y)):
            row = [data["ids"][index], data["bearing"][index], int(data["snapshot"][index]),
                   float(actual[index]), bins[index]]
            for name in ("E2_final", "E2_r05_mlp", "E2_r05_family", "E1_final", "R20_initial"):
                value = predictions.get(name)
                row.append("" if value is None else float(value[index]))
            for name in ("E2_final", "E2_r05_mlp", "E2_r05_family"):
                row.append(float(predictions[name][index] - actual[index]))
            writer.writerow(row)
    print("[predict] wrote predict_metrics.json + rows_val_union.csv (%d rows)" % len(y), flush=True)
    for name in ("E2_final", "E2_r05_mlp", "E2_r05_family", "E1_final", "R20_initial"):
        if name in outcome["arms"]:
            metrics = outcome["arms"][name]["metrics"]
            print("[predict] %-14s rmse=%7.2f devEq=%7.2f B1_4=%7.2f B2_4=%7.2f B3_4=%7.2f "
                  "sev=%.4f long1k=%7.2f" % (
                      name, metrics["rmse"], metrics["device_equal_mean_rmse"],
                      metrics["strata"].get("Bearing1_4", {}).get("rmse", float("nan")),
                      metrics["strata"].get("Bearing2_4", {}).get("rmse", float("nan")),
                      metrics["strata"].get("Bearing3_4", {}).get("rmse", float("nan")),
                      metrics["severe_overestimate_rate"],
                      metrics["rul_bins"].get("(1000,inf]", {}).get("rmse", float("nan"))), flush=True)


# ---------------------------------------------------------------------------
# stage 3: probe -- floors, conditional-RUL ceiling, device transfer
# ---------------------------------------------------------------------------
def _feature_stats(x_fit, y_fit):
    center = np.median(x_fit, axis=0)
    scale = np.percentile(x_fit, 75, axis=0) - np.percentile(x_fit, 25, axis=0)
    scale[scale < 1e-9] = 1.0
    return center, scale


def _knn_predictions(z_fit, y_fit, z_query, k):
    out = np.empty(len(z_query))
    for start in range(0, len(z_query), 200):
        block = z_query[start:start + 200]
        distances = ((block[:, None, :] - z_fit[None, :, :]) ** 2).sum(axis=2)
        nearest = np.argpartition(distances, k, axis=1)[:, :k]
        out[start:start + block.shape[0]] = y_fit[nearest].mean(axis=1)
    return out


def stage_probe(args):
    import run_r25_benchmark
    from baselines.model import Model

    union = load_projection("val_r1")
    fit = load_projection("train_r10")
    xv, yv, bv = union["x"], union["y"], union["bearing"]
    xf, yf, bf = fit["x"], fit["y"], fit["bearing"]
    bins = rul_bin(yv)
    out = {"rows": int(len(yv))}

    # ---- (i) floors: constant predictor per device / per true RUL bin -------
    floors = {"per_device": {}, "per_true_bin": {}}
    mse_device = 0.0
    for bearing in sorted(set(bv)):
        mask = bv == bearing
        constant = float(np.mean(yv[mask]))
        mse = float(np.mean((yv[mask] - constant) ** 2))
        mse_device += float(np.sum((yv[mask] - constant) ** 2))
        floors["per_device"][bearing] = {
            "rows": int(mask.sum()), "mean": constant, "constant_rmse": float(np.sqrt(mse))}
    floors["per_device"]["ALL_rmse"] = float(np.sqrt(mse_device / len(yv)))
    mse_bin = 0.0
    for name_bin in sorted(set(bins)):
        mask = bins == name_bin
        values = yv[mask]
        constant = float(np.mean(values))
        mse_bin += float(np.sum((values - constant) ** 2))
        floors["per_true_bin"][name_bin] = {
            "rows": int(mask.sum()), "mean": constant,
            "constant_rmse": float(np.sqrt(np.mean((values - constant) ** 2)))}
    floors["per_true_bin"]["ALL_rmse"] = float(np.sqrt(mse_bin / len(yv)))
    out["floors"] = floors

    # ---- (ii) hypothetical B3_4 RMSE -> overall RMSE -----------------------
    b1 = float(R27_E2["Bearing1_4"])
    b2 = float(R27_E2["Bearing2_4"])
    fixed = 122 * b1 ** 2 + 42 * b2 ** 2
    total = len(yv)
    sensitivity = {}
    for value in (664.02, 657.25, 640.0, 620.0, 600.0, 550.0, 500.0, 450.0, 400.0):
        overall = float(np.sqrt((fixed + 1515 * value ** 2) / total))
        sensitivity["%.2f" % value] = {"overall_rmse": overall,
                                       "delta": overall - R27_E2["rmse"]}
    out["b3_4_sensitivity"] = sensitivity
    out["b3_4_needed_for_1pct_gain"] = float(np.sqrt(
        ((R27_E2["rmse"] * 0.99) ** 2 * total - fixed) / 1515))

    # ---- (iii) feature-conditional mean ceiling via kNN on FIT -------------
    center, scale = _feature_stats(xf, yf)
    zf = (xf - center) / scale
    zv = (xv - center) / scale
    knn = {}
    for k in (5, 25, 100):
        prediction = _knn_predictions(zf, yf, zv, k)
        metrics = run_r25_benchmark.score_data(
            "B", VectorModel("regression", union["paths"], xv, prediction), union)
        knn["k=%d" % k] = {
            "rmse": metrics["rmse"], "mae": metrics["mae"],
            "device_equal_mean_rmse": metrics["device_equal_mean_rmse"],
            "rul_bins": {key: row["rmse"] for key, row in metrics["rul_bins"].items()},
            "strata": {key: row["rmse"] for key, row in metrics["strata"].items()}}
    # neighbour composition + label spread for B3_4 healthy rows
    healthy = (bv == "Bearing3_4") & (yv > 1000)
    distances = ((zv[healthy][:, None, :] - zf[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argpartition(distances, 25, axis=1)[:, :25]
    neighbors = bf[nearest]
    composition = {bearing: float(np.mean(neighbors == bearing))
                   for bearing in sorted(set(bf)) if np.any(neighbors == bearing)}
    knn["b3_4_healthy_neighbour_composition_k25"] = composition
    knn["b3_4_healthy_neighbour_rul_quartiles"] = [
        float(value) for value in np.percentile(yf[nearest], [10, 25, 50, 75, 90])]
    knn["b3_4_healthy_rows"] = int(healthy.sum())
    knn["b3_4_healthy_true_mean"] = float(yv[healthy].mean())
    out["knn_ceiling"] = knn

    # ---- (iv) feature drift: B3_4 healthy vs FIT healthy -------------------
    shift = (zv[healthy].mean(axis=0) - zf[yf > 1000].mean(axis=0))
    names = [path.split('"')[-2] for path in union["paths"]]
    channels = []
    for path in union["paths"]:
        parts = __import__("json").loads(path)
        channels.append("/".join(item[1] for item in parts if item[0] == "key"))
    out["feature_drift"] = {
        "b3_4_healthy_vs_fit_healthy_z_shift": {
            "%d:%s" % (index, channels[index]): float(value)
            for index, value in enumerate(shift)},
        "largest_abs_shift": [
            {"feature": "%d:%s" % (index, channels[index]), "z_shift": float(shift[index])}
            for index in sorted(range(len(shift)), key=lambda i: -abs(shift[i]))[:8]]}

    # ---- (v) device transfer: condition-restricted and in-domain models -----
    from sklearn.ensemble import ExtraTreesRegressor

    condition_fit = np.array([bearing.split("_")[0] for bearing in bf])
    transfer = {}
    for scope in ("all", "Bearing1", "Bearing2", "Bearing3"):
        mask = np.ones(len(yf), bool) if scope == "all" else condition_fit == scope
        estimator = ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123)
        estimator.fit(xf[mask], yf[mask])
        prediction = estimator.predict(xv)
        metrics = run_r25_benchmark.score_data(
            "B", VectorModel("regression", union["paths"], xv, prediction), union)
        transfer[scope] = {"fit_rows": int(mask.sum()), "rmse": metrics["rmse"],
                           "strata": {key: row["rmse"] for key, row in metrics["strata"].items()},
                           "rul_bins": {key: row["rmse"] for key, row in metrics["rul_bins"].items()}}
    out["condition_transfer_et100"] = transfer

    # ---- (vi) in-domain capability: blocked CV inside B3_4 ------------------
    b3 = bv == "Bearing3_4"
    order = np.argsort(union["snapshot"][b3])
    xb, yb = xv[b3][order], yv[b3][order]
    folds = 5
    block = len(yb) // folds
    cv_rmse = []
    for fold in range(folds):
        test = np.zeros(len(yb), bool)
        test[fold * block:(fold + 1) * block if fold < folds - 1 else len(yb)] = True
        estimator = ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123,
                                        min_samples_leaf=2)
        estimator.fit(xb[~test], yb[~test])
        prediction = estimator.predict(xb[test])
        cv_rmse.append(float(np.sqrt(np.mean((prediction - yb[test]) ** 2))))
    # time-forward split: train first 80%, predict last 20%
    split = int(0.8 * len(yb))
    estimator = ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123,
                                    min_samples_leaf=2)
    estimator.fit(xb[:split], yb[:split])
    forward = estimator.predict(xb[split:])
    out["in_domain_b3_4"] = {
        "blocked_cv_folds_rmse": cv_rmse, "blocked_cv_mean_rmse": float(np.mean(cv_rmse)),
        "time_forward_rmse": float(np.sqrt(np.mean((forward - yb[split:]) ** 2))),
        "time_forward_rows": int(len(yb) - split)}
    (OUT / "probe_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print("[probe] floors: per-device ALL %.2f, per-bin ALL %.2f" % (
        floors["per_device"]["ALL_rmse"], floors["per_true_bin"]["ALL_rmse"]), flush=True)
    print("[probe] kNN ceiling k=25 rmse %.2f" % knn["k=25"]["rmse"], flush=True)
    print("[probe] B3_4 healthy neighbours:", ", ".join(
        "%s %.1f%%" % (key, 100 * value) for key, value in
        sorted(composition.items(), key=lambda item: -item[1])), flush=True)
    print("[probe] transfer ET100 cond3->B3_4 long1k %.1f | all->B3_4 long1k %.1f" % (
        transfer["Bearing3"]["rul_bins"].get("(1000,inf]", float("nan")),
        transfer["all"]["rul_bins"].get("(1000,inf]", float("nan"))), flush=True)
    print("[probe] in-domain B3_4 blocked-CV rmse %.2f time-forward %.2f" % (
        float(np.mean(cv_rmse)), out["in_domain_b3_4"]["time_forward_rmse"]), flush=True)


# R27 E2-B final audit reference (frozen, reproduced bit-exact by --stage predict).
R27_E2 = {
    "rmse": 636.5991808182206, "mae": 518.8331854347128,
    "severe_overestimate_rate": 0.2537224538415724,
    "device_equal_mean_rmse": 416.80869225841815,
    "Bearing1_4": 251.7508695901771, "Bearing2_4": 334.6575049696731,
    "Bearing3_4": 664.0177022154041,
    "(0,100]": 275.4942856396578, "(100,200]": 359.9191633345716,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("projections", "predict", "probe", "all"))
    parser.add_argument("--rounds", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()
    if args.stage in ("projections", "all"):
        stage_projections(args)
    if args.stage in ("predict", "all"):
        stage_predict(args)
    if args.stage in ("probe", "all"):
        stage_probe(args)
