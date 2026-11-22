"""R27 nested multi-model auxiliary: a pure-NumPy family candidate next to the MLP.

Contract boundary (verified from ``platform_sdk/sdk/HARNESS_SDK.md`` and the
organiser clarification recorded in ``aux_models.py``):

* the platform candidate directory may contain up to 64 ordinary files / 64 MiB
  and must declare at least one checkpoint file plus extra declared files;
* the platform executes the declared ``predict_argv`` with ``model_dir`` = the
  mounted artifact root, so co-located auxiliary files are reachable at predict
  time and travel with the artifact through KEEP/PROMOTE/ROLLBACK;
* the main checkpoint must still be a real continuation of the platform parent
  every round -- the nested family may only *add* a bounded blended prediction,
  never replace the parent identity or bypass the deterministic risk gates.

This module therefore never trains the main model.  It trains one pure-NumPy
family from the same already-authorized FIT rows as the round, selects a coarse
blend weight on the same current-round public validation rows the candidate
gates already use, and records the full declaration in the decision record.
Every failure path falls back to the plain MLP prediction.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

MODE_ENV = "CONTEST_R27_MODE"
FAMILY_ENV = "CONTEST_R27_FAMILY"
MODES = ("off", "fixed", "auto", "default")
# Final-ten-round choice: only B showed a net win for the nested family; A/C
# keep the R26 MLP baseline (their ten-round chains lost or broke promotions).
DEFAULT_MODES = {"A": "off", "B": "auto", "C": "off"}
FAMILIES = ("extra_trees", "random_forest", "ridge")
AUX_NPZ = "aux_r27.npz"
AUX_JSON = "aux_r27.json"
DECLARATION_FORMAT = "zhixun.r27-nested-family/1"
BLEND_WEIGHTS = (0.10, 0.15, 0.25, 0.50, 0.75, 1.00)
MIN_GAIN = {"A": 0.002, "B": 0.003, "C": 0.002}
DEFAULT_FAMILIES = {"A": "random_forest", "B": "extra_trees", "C": "random_forest"}
AUX_SEED_SALT = 20261124


def mode():
    raw = os.environ.get(MODE_ENV)
    value = "default" if raw is None else raw
    if value not in MODES:
        raise ValueError("unknown R27 mode: %s" % value)
    return {"r27_mode": value, "r27_mode_source": "default" if raw is None else "env"}


def dataset_mode(dataset):
    """Effective per-dataset switch: an explicit env value overrides the defaults."""
    selected = mode()
    if selected["r27_mode"] == "default":
        value = DEFAULT_MODES[dataset]
        return {"r27_mode": value, "r27_mode_source": "registered_default"}
    return selected


def family(task):
    raw = os.environ.get(FAMILY_ENV)
    value = DEFAULT_FAMILIES[task] if raw is None else raw
    if value not in FAMILIES:
        raise ValueError("unknown R27 family: %s" % value)
    return {"r27_family": value, "r27_family_source": "default" if raw is None else "env"}


# ---------------------------------------------------------------------------
# deterministic auto-switch plan
# ---------------------------------------------------------------------------
def _prior_aux(entry):
    record = entry.get("r27") if isinstance(entry, dict) else None
    if isinstance(record, dict):
        return record
    experiment = entry.get("experiment") if isinstance(entry, dict) else None
    if isinstance(experiment, dict) and isinstance(experiment.get("r27"), dict):
        return experiment["r27"]
    return None


def round_plan(dataset, prior_records):
    """Decide whether this round tries the nested family, deterministically.

    ``fixed`` always enables it; ``auto`` is an explainable switch:
    * first round: enabled (capability test on the earliest legal window);
    * keep the previous state unless evidence says otherwise;
    * after two consecutive enabled rounds that were not promoted -> switch off
      for one round (fall back to the plain MLP chain);
    * after two consecutive disabled rounds that were not promoted -> switch on
      again (retry the family with the newer cumulative FIT).
    """
    selected = dataset_mode(dataset)
    chosen_family = family(dataset)
    if selected["r27_mode"] == "off":
        return {"enabled": False, "family": None, "reason": "mode_off", **selected, **chosen_family}
    if selected["r27_mode"] == "fixed":
        return {"enabled": True, "family": chosen_family["r27_family"], "reason": "mode_fixed",
                "switch": "fixed", **selected, **chosen_family}
    history = []
    for entry in (prior_records or [])[-2:]:
        record = _prior_aux(entry)
        if record is None:
            continue
        history.append({"round": entry.get("round") if isinstance(entry, dict) else None,
                        "enabled": bool(record.get("enabled")),
                        "attached": bool(record.get("attached")),
                        "promoted": bool(record.get("promoted"))})
    if not history:
        return {"enabled": True, "family": chosen_family["r27_family"],
                "reason": "first_round_capability_test", "switch": "on",
                "history": history, **selected, **chosen_family}
    enabled_streak = 0
    for item in reversed(history):
        if item["enabled"] and not item["promoted"]:
            enabled_streak += 1
        else:
            break
    disabled_streak = 0
    for item in reversed(history):
        if not item["enabled"] and not item["promoted"]:
            disabled_streak += 1
        else:
            break
    if len(history) >= 2 and enabled_streak >= 2:
        return {"enabled": False, "family": chosen_family["r27_family"],
                "reason": "family_failed_twice_switch_back", "switch": "off",
                "history": history, **selected, **chosen_family}
    if len(history) >= 2 and disabled_streak >= 2:
        return {"enabled": True, "family": chosen_family["r27_family"],
                "reason": "plain_failed_twice_retry_family", "switch": "on",
                "history": history, **selected, **chosen_family}
    previous = history[-1]["enabled"]
    return {"enabled": previous, "family": chosen_family["r27_family"],
            "reason": "keep_previous_family_state", "switch": "keep",
            "history": history, **selected, **chosen_family}


# ---------------------------------------------------------------------------
# pure-numpy family training wrapper
# ---------------------------------------------------------------------------
def _family_module():
    try:
        import numpy_family  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import numpy_family  # noqa: F401
    return numpy_family


def _ids_sha256(ids):
    return "sha256:" + hashlib.sha256("\n".join(sorted(str(item) for item in ids)).encode()).hexdigest()


def _predict_main(model, x):
    return np.asarray(model.predict(x), dtype=np.float64)


def _select_weight(dataset, main_predictions, family_predictions, expected, groups, classes,
                   *, parent_predictions=None):
    """Pick the coarse blend weight on the current public validation rows."""
    from baselines.train import metrics

    def score(prediction):
        if dataset == "A":
            labels = np.argmax(prediction, axis=1)
            f1 = []
            recalled = []
            for label in range(len(classes)):
                true_positive = np.sum((labels == label) & (expected == label))
                denominator = 2 * true_positive + np.sum((labels == label) & (expected != label)) + np.sum((labels != label) & (expected == label))
                f1.append(2 * true_positive / denominator if denominator else 0.0)
                support = np.sum(expected == label)
                if support >= 20:
                    recalled.append(true_positive / support)
            return {"macro_f1_fixed6": float(np.mean(f1)),
                    "accuracy": float(np.mean(labels == expected)),
                    "min_class_recall": float(min(recalled)) if recalled else None}
        error = np.asarray(prediction, dtype=np.float64) - expected
        result = {"rmse": float(np.sqrt(np.mean(error ** 2))),
                  "mae": float(np.mean(np.abs(error)))}
        if dataset == "C":
            with np.errstate(over="ignore"):
                score_value = float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())
            result["nasa_score"] = score_value if np.isfinite(score_value) else None
            result["severe_overestimate_rate"] = float(np.mean(error > 25))
        else:
            result["severe_overestimate_rate"] = float(np.mean(error > 120))
        return result

    def per_device(prediction, kind="rmse"):
        error = np.asarray(prediction, dtype=np.float64) - expected
        out = {}
        for name in sorted({str(group) for group in groups if group is not None}):
            mask = np.asarray([str(group) == name for group in groups])
            if mask.sum() < 30:
                continue
            out[name] = (float(np.sqrt(np.mean(error[mask] ** 2))) if kind == "rmse"
                         else float(np.mean(np.abs(error[mask]))))
        return out

    stage_edges = ((0.0, 100.0), (100.0, 300.0), (300.0, float("inf")))

    def per_stage(prediction, kind="rmse"):
        error = np.asarray(prediction, dtype=np.float64) - expected
        out = {}
        for low, high in stage_edges:
            mask = (expected > low) & (expected <= high)
            if mask.sum() < 50:
                continue
            label = "(%g,%g]" % (low, high if high != float("inf") else -1)
            out[label] = (float(np.sqrt(np.mean(error[mask] ** 2))) if kind == "rmse"
                          else float(np.mean(np.abs(error[mask]))))
        return out

    reference_predictions = parent_predictions if parent_predictions is not None else main_predictions
    main_score = score(main_predictions)
    family_score = score(family_predictions)
    reference_score = score(reference_predictions)
    candidates = []
    for weight in (0.0,) + BLEND_WEIGHTS:
        if dataset == "A":
            blended = (1.0 - weight) * main_predictions + weight * family_predictions
            result = score(blended)
        else:
            blended = (1.0 - weight) * main_predictions + weight * family_predictions
            result = score(blended)
        result["weight"] = weight
        candidates.append(result)
    primary = "macro_f1_fixed6" if dataset == "A" else "rmse"
    if dataset == "A":
        feasible = [row for row in candidates if row["weight"] > 0
                    and row["macro_f1_fixed6"] >= reference_score["macro_f1_fixed6"] + MIN_GAIN["A"]
                    and row["accuracy"] >= reference_score["accuracy"] - 0.002
                    and (reference_score["min_class_recall"] is None
                         or (row["min_class_recall"] is not None
                             and row["min_class_recall"] >= reference_score["min_class_recall"] - 0.02))]
        best = max(feasible, key=lambda row: row["macro_f1_fixed6"]) if feasible else None
    else:
        main_devices = per_device(reference_predictions)
        main_device_mae = per_device(reference_predictions, kind="mae")
        main_stage = per_stage(reference_predictions)
        main_stage_mae = per_stage(reference_predictions, kind="mae")
        feasible = []
        for row in candidates:
            if row["weight"] <= 0:
                continue
            blended = (1.0 - row["weight"]) * main_predictions + row["weight"] * family_predictions
            devices = per_device(blended)
            device_ok = all(value <= main_devices[name] * 1.10 + 1e-9
                            for name, value in devices.items() if name in main_devices)
            device_mae = per_device(blended, kind="mae")
            device_ok = device_ok and all(
                value <= main_device_mae[name] * 1.10 + 1e-9
                for name, value in device_mae.items() if name in main_device_mae)
            stages = per_stage(blended)
            stages_mae = per_stage(blended, kind="mae")
            stage_ok = all(value <= main_stage[name] * 1.15 + 1e-9
                           for name, value in stages.items() if name in main_stage)
            stage_ok = stage_ok and all(value <= main_stage_mae[name] * 1.15 + 1e-9
                                        for name, value in stages_mae.items() if name in main_stage_mae)
            risk_ok = row["severe_overestimate_rate"] <= reference_score["severe_overestimate_rate"] + 0.05
            gain_ok = row["rmse"] <= reference_score["rmse"] * (1.0 - MIN_GAIN[dataset])
            if dataset == "C":
                risk_ok = risk_ok and row["mae"] <= reference_score["mae"] + 0.30
                if row.get("nasa_score") is not None and reference_score.get("nasa_score"):
                    risk_ok = risk_ok and row["nasa_score"] <= reference_score["nasa_score"] * 1.05
            if device_ok and stage_ok and risk_ok and gain_ok:
                feasible.append({**row, "devices": devices, "stages": stages})
        best = min(feasible, key=lambda row: row["rmse"]) if feasible else None
    record = {"main": main_score, "family": family_score,
              "candidates": [{key: value for key, value in row.items() if key != "devices"}
                             for row in candidates],
              "selected_weight": (best["weight"] if best else 0.0),
              "selected_metrics": best, "primary": primary,
              "selection_note": ("coarse weight grid on the same current-round public "
                                 "validation rows the existing candidate gates use; a "
                                 "minimum gain and the frozen risk constraints are required")
              }
    return record


def build_candidate(dataset, task, train_data, validation_data, main_model, *, family_name,
                    seed, round_index, plan, parent_model=None):
    """Train one family on the authorized FIT rows and return the blend decision."""
    family = _family_module()
    x = np.asarray(train_data["x"], dtype=np.float64)
    y = np.asarray(train_data["y"])
    params = ({"alpha": 1.0, "fit_intercept": True, "standardize": True}
              if family_name == "ridge" else {"n_estimators": 40, "max_depth": 8})
    target_transform = "sqrt" if (dataset == "C" and task == "regression") else "identity"
    fit_y = np.sqrt(y) if target_transform == "sqrt" else y
    model = family.train_family(family_name, task, x, fit_y,
                                seed=int(seed) + AUX_SEED_SALT, params=params)
    validation_x = np.asarray(validation_data["x"], dtype=np.float64)
    family_predictions = family.predict_family(model, validation_x)
    if target_transform == "sqrt":
        family_predictions = np.square(np.maximum(family_predictions, 0.0))
    main_predictions = _predict_main(main_model, validation_x)
    parent_predictions = (_predict_main(parent_model, validation_x)
                          if parent_model is not None else main_predictions)
    expected = np.asarray(validation_data["y"])
    groups = validation_data.get("groups") or [None] * len(expected)
    classes = main_model.meta.get("classes") or []
    selection = _select_weight(dataset, main_predictions, family_predictions, expected, groups,
                               classes, parent_predictions=parent_predictions)
    weight = float(selection["selected_weight"])
    declaration = {
        "format": DECLARATION_FORMAT, "enabled": bool(plan.get("enabled")),
        "attached": weight > 0, "family": family_name, "task": task, "dataset": dataset,
        "round": round_index, "seed": int(seed) + AUX_SEED_SALT,
        "blend_weight": weight, "target_transform": target_transform, "plan": {key: plan.get(key) for key in
                                          ("r27_mode", "r27_family", "reason", "switch")},
        "train_rows": int(len(y)), "train_ids_sha256": _ids_sha256(train_data["ids"]),
        "validation_rows": int(len(expected)),
        "validation_sha256": validation_data.get("sha256"),
        "selection": selection,
        "selection_reference": "parent checkpoint (same reference as the production gates)",
        "causal_note": ("family is fitted only on this round's authorized cumulative FIT "
                        "rows; the blend weight uses only the current public validation rows "
                        "already used for candidate selection; no terminal rows are read"),
    }
    wrapped = AuxBlendedModel(main_model, model, weight, declaration) if weight > 0 else main_model
    return {"attached": weight > 0, "weight": weight, "model": wrapped,
            "family_model": model, "declaration": declaration,
            "selection": selection, "reason": None if weight > 0 else "no_feasible_blend_gain"}


# ---------------------------------------------------------------------------
# serialization / prediction
# ---------------------------------------------------------------------------
def save_aux(directory, r27):
    directory = Path(directory)
    family = _family_module()
    family.save_family(directory / AUX_NPZ, r27["family_model"])
    (directory / AUX_JSON).write_text(
        json.dumps(r27["declaration"], ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    return [AUX_NPZ, AUX_JSON]


def _file_sha256(path):
    import hashlib
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


class AuxBlendedModel:
    """Main MLP + nested pure-NumPy family with a frozen blend weight."""

    def __init__(self, main, family_model, weight, declaration):
        self._main = main
        self._family = family_model
        self._weight = float(weight)
        self._declaration = declaration
        self.meta = dict(main.meta)
        self.meta["r27_aux"] = {"family": declaration["family"],
                                "blend_weight": self._weight,
                                "attached": True}

    def __getattr__(self, name):
        return getattr(self._main, name)

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        main = np.asarray(self._main.predict(x), dtype=np.float64)
        if self._weight <= 0:
            return main
        family = np.asarray(_family_module().predict_family(self._family, x), dtype=np.float64)
        if family.shape != main.shape:
            return main
        return (1.0 - self._weight) * main + self._weight * family

    def validate(self):
        return self._main.validate()

    def predict_one(self, values):
        return self.predict(np.asarray([values], dtype=np.float64))[0]


def load_checkpoint_predictor(checkpoint_path):
    """Load the deployable predictor for one checkpoint path (with sibling aux)."""
    checkpoint_path = Path(checkpoint_path)
    main = __import__("baselines.model", fromlist=["Model"]).Model.load(checkpoint_path)
    directory = checkpoint_path.parent
    aux_json = directory / AUX_JSON
    aux_npz = directory / AUX_NPZ
    if not (aux_json.is_file() and aux_npz.is_file()):
        return main
    try:
        declaration = json.loads(aux_json.read_bytes())
        if declaration.get("format") != DECLARATION_FORMAT or not declaration.get("attached"):
            return main
        family = _family_module()
        family_model = family.load_family(aux_npz)
        if family_model.get("meta", {}).get("task") != main.meta.get("task"):
            return main
        if int(family_model.get("meta", {}).get("feature_count", -1)) != len(main.meta["paths"]):
            return main
        weight = float(declaration.get("blend_weight") or 0.0)
        if not 0 < weight <= 1:
            return main
        return AuxBlendedModel(main, family_model, weight, declaration)
    except (OSError, ValueError, KeyError, TypeError):
        return main


def aux_inventory(directory):
    """Bounded identity of the aux files that travel with one artifact."""
    directory = Path(directory)
    files = {}
    for name in (AUX_NPZ, AUX_JSON):
        path = directory / name
        if path.is_file():
            files[name] = {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
    return files
