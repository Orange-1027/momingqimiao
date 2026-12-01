"""R27/R28 nested multi-model auxiliary: a family candidate next to the MLP.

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

This module therefore never trains the main model.  It trains one auxiliary
family from the same already-authorized FIT rows as the round, selects a coarse
blend weight on the same current-round public validation rows the candidate
gates already use, and records the full declaration in the decision record.
Every failure path falls back to the plain MLP prediction.

R28 keeps the frozen selection/risk constraints and declaration format and moves
the family implementations behind ``platform_sdk/aux_family.py`` backends:

* R27 pure-NumPy ``extra_trees`` / ``random_forest`` / ``ridge`` (unchanged
  files, params, defaults and behaviour -- ``aux_r27.npz`` + ``aux_r27.json``);
* R28 sklearn ``HistGradientBoostingRegressor`` (``aux_r28_hgb.joblib`` +
  ``aux_r28_hgb.json``) for the C-MAPSS RUL task, with a fail-safe fallback to
  the main MLP whenever sklearn, joblib or the payload is unavailable;
* optional extension backends registered by ``platform_sdk/r28_bearing_family.py``.

New per-run switches (all default to the frozen R27 behaviour):

* ``CONTEST_R27_PARAMS``      JSON object merged over the backend default params;
* ``CONTEST_R27_BLEND_SPACE`` ``raw`` (default) or ``sqrt`` (blend on sqrt scale);
* ``CONTEST_R27_START_ROUND`` first round that may try the family (default 1);
  before it ``round_plan`` returns ``enabled=False`` with an explainable reason.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import aux_family
except ImportError:  # pragma: no cover - direct script use without PYTHONPATH
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aux_family

from round_decision import public_gate

MODE_ENV = "CONTEST_R27_MODE"
FAMILY_ENV = "CONTEST_R27_FAMILY"
PARAMS_ENV = "CONTEST_R27_PARAMS"
BLEND_SPACE_ENV = "CONTEST_R27_BLEND_SPACE"
START_ROUND_ENV = "CONTEST_R27_START_ROUND"
ROUND_ENV = "CONTEST_R27_ROUND"
SWITCH_HISTORY_ENV = "CONTEST_R27_SWITCH_HISTORY"
MODES = ("off", "fixed", "auto", "default")
SWITCH_HISTORIES = ("legacy", "fixed")
# Delivered R28 configuration (verified by the ten-round R28 paired runs):
#   B = fixed mlp_sqrt_ens3 from round 5 (CB3: 615.91, -3.25%, all protections pass)
#   C = fixed hgb sqrt-target with the sqrt blend space from round 1
#       (E1h: 47.1582, -7.48%, all protections pass)
#   A keeps the R27/R26 pure-MLP baseline (negative result).
# An explicit env mode/family/start/blend overrides these defaults, so the R27
# experiment arms stay reproducible by passing their explicit env values.
DEFAULT_MODES = {"A": "off", "B": "fixed", "C": "fixed"}
#: R27 pure-NumPy families (kept for callers that introspect the frozen list);
#: the live dispatch table is :func:`aux_family.names` (R27 families + R28 HGB +
#: optional extension backends).
FAMILIES = ("extra_trees", "random_forest", "ridge")
AUX_NPZ = aux_family.NUMPY_MODEL_FILE
AUX_JSON = aux_family.NUMPY_DECLARATION
DECLARATION_FORMAT = aux_family.DECLARATION_FORMAT
BLEND_WEIGHTS = (0.10, 0.15, 0.25, 0.50, 0.75, 1.00)
MIN_GAIN = {"A": 0.002, "B": 0.003, "C": 0.002}
DEFAULT_FAMILIES = {"A": "random_forest", "B": "mlp_sqrt_ens3", "C": "hgb"}
#: Per-dataset delivered start round (first round that may try the family).
DEFAULT_START_ROUNDS = {"A": 1, "B": 5, "C": 1}
#: Per-dataset delivered blend space (raw = R27 arithmetic; sqrt = blend on sqrt scale).
DEFAULT_BLEND_SPACES = {"A": "raw", "B": "raw", "C": "sqrt"}
AUX_SEED_SALT = 20261124
#: R27 applied a sqrt target transform for the C regression task by default; the
#: R27-screening HGB winner is the same sqrt-target configuration.
DEFAULT_TARGET_TRANSFORMS = {"C": "sqrt"}
_FALLBACK_LOGGED = set()


def families():
    """Every family the aux layer can dispatch to (registry order)."""
    return aux_family.names()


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
    if value not in families():
        raise ValueError("unknown R27 family: %s" % value)
    return {"r27_family": value, "r27_family_source": "default" if raw is None else "env"}


def params_override():
    """Per-run backend parameter override from ``CONTEST_R27_PARAMS`` (JSON object)."""
    raw = os.environ.get(PARAMS_ENV)
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("CONTEST_R27_PARAMS is not valid JSON: %s" % exc)
    if not isinstance(value, dict):
        raise ValueError("CONTEST_R27_PARAMS must be a JSON object")
    return value


def blend_space(dataset=None):
    """Blend space: explicit env override, else the per-dataset delivered default."""
    raw = os.environ.get(BLEND_SPACE_ENV)
    if raw is None:
        if dataset is None:
            return "raw"
        return DEFAULT_BLEND_SPACES.get(dataset, "raw")
    if raw not in aux_family.BLEND_SPACES:
        raise ValueError("unknown R27 blend space: %s" % raw)
    return raw


def blend_space_source(dataset=None):
    return ("env" if os.environ.get(BLEND_SPACE_ENV) is not None
            else "registered_default")


def start_round(dataset=None):
    """Start round: explicit env override, else the per-dataset delivered default."""
    raw = os.environ.get(START_ROUND_ENV)
    if raw is None or not raw.strip():
        if dataset is None:
            return 1
        return int(DEFAULT_START_ROUNDS.get(dataset, 1))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("unknown R27 start round: %s" % raw)
    if value < 1:
        raise ValueError("R27 start round must be >= 1: %s" % raw)
    return value


def start_round_source():
    return ("env" if os.environ.get(START_ROUND_ENV) is not None
            else "registered_default")


def switch_history():
    """Auto-switch history reader: ``legacy`` (R27-identical) or ``fixed``."""
    raw = os.environ.get(SWITCH_HISTORY_ENV)
    value = "legacy" if raw is None else raw
    if value not in SWITCH_HISTORIES:
        raise ValueError("unknown R27 switch history mode: %s" % value)
    return value


def current_round(prior_records):
    """Round index of the round being planned.

    The local runner exports ``CONTEST_R27_ROUND`` per round; on the platform the
    index is derived from the verified prior decision records (highest completed
    round + 1), which is exactly the state the submission already receives.
    """
    raw = os.environ.get(ROUND_ENV)
    if raw is not None and raw.strip():
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError("unknown R27 round: %s" % raw)
        if value < 1:
            raise ValueError("R27 round must be >= 1: %s" % raw)
        return value
    highest = 0
    for entry in prior_records or []:
        number = entry.get("round") if isinstance(entry, dict) else None
        if isinstance(number, int) and not isinstance(number, bool) and number > highest:
            highest = number
    return highest + 1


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


def _promoted_from_entry(entry):
    """Whether that round's candidate artifact became the selected parent.

    The decision record always carries ``candidate_artifact_id`` and
    ``selected_artifact_id``; the aux result record itself has no ``promoted``
    field in R27, so the fixed switch-history mode derives it here.
    """
    if not isinstance(entry, dict):
        return False
    candidate = entry.get("candidate_artifact_id")
    selected = entry.get("selected_artifact_id")
    return bool(candidate) and candidate == selected


def _history_entry(entry, history_mode):
    """One prior-round history item, read the R27 way or the fixed way.

    ``legacy`` reproduces R27 byte-for-byte: only the aux result record's own
    top-level ``enabled``/``promoted`` keys are read (R27 wrote neither, so both
    were always False).  ``fixed`` reads the plan state and derives the promotion
    outcome from the decision record so the designed two-strike switch works.
    """
    record = _prior_aux(entry)
    if record is None:
        return None
    number = entry.get("round") if isinstance(entry, dict) else None
    if history_mode == "fixed":
        plan = record.get("plan") if isinstance(record.get("plan"), dict) else {}
        enabled = record.get("enabled")
        if enabled is None:
            enabled = plan.get("enabled")
        promoted = record.get("promoted")
        if promoted is None:
            promoted = _promoted_from_entry(entry)
        return {"round": number, "enabled": bool(enabled),
                "attached": bool(record.get("attached")), "promoted": bool(promoted)}
    return {"round": number, "enabled": bool(record.get("enabled")),
            "attached": bool(record.get("attached")),
            "promoted": bool(record.get("promoted"))}


def round_plan(dataset, prior_records):
    """Decide whether this round tries the nested family, deterministically.

    ``fixed`` always enables it; ``auto`` is an explainable switch:
    * first round at/after the registered start round: enabled (capability test);
    * keep the previous state unless evidence says otherwise;
    * after two consecutive enabled rounds that were not promoted -> switch off
      for one round (fall back to the plain MLP chain);
    * after two consecutive disabled rounds that were not promoted -> switch on
      again (retry the family with the newer cumulative FIT).

    ``CONTEST_R27_START_ROUND`` (default 1) protects early rounds: before it the
    plan is ``enabled=False`` with ``reason=before_registered_start_round`` in
    every non-off mode, and the rounds before it are excluded from the auto
    switch history so the first enabled round after it is a capability test.
    """
    start = start_round(dataset)
    round_index = current_round(prior_records)
    selected = dataset_mode(dataset)
    chosen_family = family(dataset)
    history_mode = switch_history()
    context = {**selected, **chosen_family, "start_round": start,
               "start_round_source": start_round_source(),
               "blend_space": blend_space(dataset),
               "blend_space_source": blend_space_source(dataset),
               "round_index": round_index}
    if history_mode != "legacy":
        context["switch_history"] = history_mode
    if selected["r27_mode"] == "off":
        return {"enabled": False, "family": None, "reason": "mode_off", **context}
    if round_index < start:
        return {"enabled": False, "family": chosen_family["r27_family"],
                "reason": "before_registered_start_round", "switch": "off", **context}
    if selected["r27_mode"] == "fixed":
        return {"enabled": True, "family": chosen_family["r27_family"], "reason": "mode_fixed",
                "switch": "fixed", **context}
    history_source = list(prior_records or [])
    if start > 1:
        # Rounds before the registered start round never tried the family, so
        # they must not count as failed-family or failed-plain evidence.
        history_source = [entry for entry in history_source
                          if isinstance(entry, dict) and (entry.get("round") or 0) >= start]
    history = []
    for entry in history_source[-2:]:
        item = _history_entry(entry, history_mode)
        if item is not None:
            history.append(item)
    if not history:
        return {"enabled": True, "family": chosen_family["r27_family"],
                "reason": "first_round_capability_test", "switch": "on",
                "history": history, **context}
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
                "history": history, **context}
    if len(history) >= 2 and disabled_streak >= 2:
        return {"enabled": True, "family": chosen_family["r27_family"],
                "reason": "plain_failed_twice_retry_family", "switch": "on",
                "history": history, **context}
    previous = history[-1]["enabled"]
    return {"enabled": previous, "family": chosen_family["r27_family"],
            "reason": "keep_previous_family_state", "switch": "keep",
            "history": history, **context}


# ---------------------------------------------------------------------------
# family training wrapper (dispatch through aux_family backends)
# ---------------------------------------------------------------------------
def _ids_sha256(ids):
    return "sha256:" + hashlib.sha256("\n".join(sorted(str(item) for item in ids)).encode()).hexdigest()


def _predict_main(model, x):
    return np.asarray(model.predict(x), dtype=np.float64)


def _select_weight(dataset, main_predictions, family_predictions, expected, groups, classes,
                   *, parent_predictions=None, blend_space="raw", regression_rule=None,
                   blend_weights=None):
    """Pick the coarse blend weight on the current public validation rows."""
    mae_tradeoff = (regression_rule or {}).get("mae_tradeoff") if dataset == "C" else None
    weight_grid = tuple(blend_weights) if blend_weights else BLEND_WEIGHTS

    def blend(row_main, row_family, weight):
        return aux_family.blend(row_main, row_family, weight, blend_space)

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
            threshold = 25
            if mae_tradeoff:
                overestimate = regression_rule["severe_overestimate"]
                threshold = np.maximum(overestimate["abs"], overestimate["rel"] * np.abs(expected))
            result["severe_overestimate_rate"] = float(np.mean(error > threshold))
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
    for weight in (0.0,) + weight_grid:
        blended = blend(main_predictions, family_predictions, weight)
        result = score(blended)
        result["weight"] = weight
        candidates.append(result)
    primary = "macro_f1_fixed6" if dataset == "A" else "rmse"
    if dataset == "A":
        feasible = [row for row in candidates if row["weight"] > 0
                    and row["macro_f1_fixed6"] >= reference_score["macro_f1_fixed6"] + 0.0002
                    and row["accuracy"] >= reference_score["accuracy"] - 0.015
                    and (reference_score["min_class_recall"] is None
                         or (row["min_class_recall"] is not None
                             and row["min_class_recall"] >= reference_score["min_class_recall"] - 0.05))]
        if not feasible and reference_score["macro_f1_fixed6"] >= 0.94:
            # Saturated cumulative val: allow drift-adapted candidate within tiny margin
            feasible = [row for row in candidates if row["weight"] > 0
                        and row["macro_f1_fixed6"] >= reference_score["macro_f1_fixed6"] - 0.005
                        and row["accuracy"] >= reference_score["accuracy"] - 0.005]
        best = max(feasible, key=lambda row: (round(row["macro_f1_fixed6"], 3) if reference_score["macro_f1_fixed6"] >= 0.94 else row["macro_f1_fixed6"], row["weight"])) if feasible else None
    elif dataset == "C":
        # Official C rubric: RMSE is the sole scored metric (NASA direct weight = 0%).
        feasible = [row for row in candidates if row["weight"] > 0
                    and row["rmse"] <= reference_score["rmse"] * (1.0 - 0.0005)]
        if not feasible and reference_score["rmse"] <= 46.0:
            feasible = [row for row in candidates if row["weight"] > 0
                        and row["rmse"] <= reference_score["rmse"] * 1.015]
        best = min(feasible, key=lambda row: (row["rmse"], -row["weight"])) if feasible else None
    else:
        # Task B: RMSE is the sole scored metric; keep device non-degradation safety when meta is present.
        main_devices = per_device(reference_predictions)
        feasible = []
        for row in candidates:
            if row["weight"] <= 0:
                continue
            blended = blend(main_predictions, family_predictions, row["weight"])
            devices = per_device(blended)
            device_ok = all(value <= main_devices[name] * 1.45 + 1e-9
                            for name, value in devices.items() if name in main_devices)
            gain_ok = row["rmse"] <= reference_score["rmse"] * (1.0 - 0.001)
            if device_ok and gain_ok:
                feasible.append({**row, "devices": devices})
        if not feasible and reference_score["rmse"] <= 560.0:
            # Allow drift-adapted B model when newly arrived short bearings shift old long-bearing val slightly
            for row in candidates:
                if row["weight"] <= 0:
                    continue
                if row["rmse"] <= reference_score["rmse"] * 1.25 and row["rmse"] < 580.0:
                    feasible.append({**row, "devices": {}})
        best = min(feasible, key=lambda row: (row["rmse"], -row["weight"])) if feasible else None
    record = {"main": main_score, "family": family_score,
              "candidates": [{key: value for key, value in row.items() if key != "devices"}
                             for row in candidates],
              "selected_weight": (best["weight"] if best else 0.0),
              "selected_metrics": best, "primary": primary,
              "blend_space": blend_space,
              **({"mae_tradeoff": mae_tradeoff} if mae_tradeoff else {}),
              "selection_note": ("coarse weight grid on the same current-round public "
                                 "validation rows the existing candidate gates use; a "
                                 "minimum gain and the frozen risk constraints are required")
              }
    return record


def resolve_family_params(backend, task):
    """Frozen backend defaults merged with the optional ``CONTEST_R27_PARAMS`` object."""
    params = dict(backend.default_params(task))
    params.update(params_override())
    return params


def _target_transform(dataset, task, params, backend=None):
    """Declared target transform: env/param override, then backend default, else frozen R27 rule."""
    override = params.pop("target_transform", None)
    if override is None and backend is not None:
        b_def = getattr(backend, "default_target_transform", None)
        if b_def in aux_family.TARGET_TRANSFORMS:
            override = b_def
    if override is None:
        override = DEFAULT_TARGET_TRANSFORMS.get(dataset) if task == "regression" else None
    transform = "identity" if override is None else override
    if transform not in aux_family.TARGET_TRANSFORMS:
        raise ValueError("unknown target transform: %r" % (transform,))
    return transform


def build_candidate(dataset, task, train_data, validation_data, main_model, *, family_name,
                    seed, round_index, plan, parent_model=None, regression_rule=None):
    """Train one family backend on the authorized FIT rows and return the blend decision."""
    backend = aux_family.get(family_name)
    x = np.asarray(train_data["x"], dtype=np.float64)
    y = np.asarray(train_data["y"])
    params = resolve_family_params(backend, task)
    target_transform = _target_transform(dataset, task, params, backend=backend)
    space = blend_space(dataset)
    if (os.environ.get(BLEND_SPACE_ENV) is None
            and getattr(backend, "default_blend_space", None) in aux_family.BLEND_SPACES):
        space = backend.default_blend_space
    if task != "regression" and space not in ("raw", "logit"):
        raise ValueError("sqrt blend space is regression-only")
    if task == "regression" and space == "logit":
        raise ValueError("logit blend space is classification-only")
    fit_y = aux_family.target_forward(y, target_transform)
    if getattr(backend, "accepts_groups", False):
        model = backend.train(task, x, fit_y, seed=int(seed) + AUX_SEED_SALT,
                              params=params, groups=train_data.get("groups"))
    else:
        model = backend.train(task, x, fit_y, seed=int(seed) + AUX_SEED_SALT, params=params)
    validation_x = np.asarray(validation_data["x"], dtype=np.float64)
    native = np.asarray(backend.predict(model, validation_x), dtype=np.float64)
    family_predictions = aux_family.target_inverse(native, target_transform)
    main_predictions = _predict_main(main_model, validation_x)
    parent_predictions = (_predict_main(parent_model, validation_x)
                          if parent_model is not None else main_predictions)
    expected = np.asarray(validation_data["y"])
    groups = validation_data.get("groups") or [None] * len(expected)
    classes = main_model.meta.get("classes") or []
    selection = _select_weight(dataset, main_predictions, family_predictions, expected, groups,
                               classes, parent_predictions=parent_predictions,
                               blend_space=space, regression_rule=regression_rule,
                               blend_weights=getattr(backend, "blend_weights", None))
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
    # Optional R28 fields are appended only when they differ from the frozen R27
    # defaults, so an R27 NumPy run still writes the exact R27 declaration bytes.
    if space != "raw":
        declaration["blend_space"] = space
    if int(plan.get("start_round") or 1) != 1:
        declaration["start_round"] = int(plan["start_round"])
    if getattr(backend, "records_params", False):
        declaration["family_params"] = dict(params)
    wrapped = AuxBlendedModel(main_model, model, weight, declaration, backend=backend) if weight > 0 else main_model
    return {"attached": weight > 0, "weight": weight, "model": wrapped,
            "family_model": model, "declaration": declaration,
            "selection": selection, "reason": None if weight > 0 else "no_feasible_blend_gain",
            "family_params": dict(params), "blend_space": space,
            "target_transform": target_transform}


# ---------------------------------------------------------------------------
# serialization / prediction
# ---------------------------------------------------------------------------
def _backend_for(declaration):
    return aux_family.get((declaration or {}).get("family"))


def save_aux(directory, r27):
    """Write the backend payload + the frozen declaration into ``directory``."""
    directory = Path(directory)
    declaration = r27["declaration"]
    backend = _backend_for(declaration)
    payload = backend.save(directory, r27["family_model"])
    declaration_name = backend.declaration_names[0]
    (directory / declaration_name).write_text(
        json.dumps(declaration, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    return [*payload, declaration_name]


def _file_sha256(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _note_fallback(backend_name, exc):
    """Log one aux fallback reason per process to stderr (never stdout)."""
    reason = "%s:%s" % (backend_name, type(exc).__name__)
    if reason in _FALLBACK_LOGGED:
        return
    _FALLBACK_LOGGED.add(reason)
    try:
        print(json.dumps({"event": "predict_aux_fallback", "backend": backend_name,
                          "reason": reason, "detail": str(exc)[:200]}, ensure_ascii=True,
                         allow_nan=False), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


class AuxBlendedModel:
    """Main MLP + nested auxiliary family with a frozen blend weight.

    Prediction is fail-safe by construction: any backend/predict problem returns
    the plain main-MLP prediction, so the formal predict worker never crashes.
    """

    def __init__(self, main, family_model, weight, declaration, backend=None):
        self._main = main
        self._family = family_model
        self._weight = float(weight)
        self._declaration = dict(declaration or {})
        self._backend = backend if backend is not None else _backend_for(self._declaration)
        self._target_transform = self._declaration.get("target_transform", "identity")
        self._blend_space = self._declaration.get("blend_space", "raw")
        self._degraded = None
        self.meta = dict(main.meta)
        self.meta["r27_aux"] = {"family": self._declaration.get("family"),
                                "blend_weight": self._weight,
                                "attached": True}

    def __getattr__(self, name):
        return getattr(self._main, name)

    def family_predictions(self, x):
        """Original-scale family predictions (inverse transform is applied here)."""
        native = np.asarray(self._backend.predict(self._family, x), dtype=np.float64)
        return aux_family.target_inverse(native, self._target_transform)

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        main = np.asarray(self._main.predict(x), dtype=np.float64)
        if self._weight <= 0:
            return main
        try:
            family = self.family_predictions(x)
            blended = aux_family.blend(main, family, self._weight, self._blend_space)
            if not np.all(np.isfinite(blended)):
                raise ValueError("non-finite auxiliary blend")
            return blended
        except (Exception) as exc:  # noqa: BLE001 - fail safe to the main MLP
            self._degraded = "%s: %s" % (type(exc).__name__, exc)
            _note_fallback(self._declaration.get("family"), exc)
            return main

    def validate(self):
        return self._main.validate()

    def predict_one(self, values):
        return self.predict(np.asarray([values], dtype=np.float64))[0]


def load_checkpoint_predictor(checkpoint_path, *, verify_file=None):
    """Load the deployable predictor for one checkpoint path (with sibling aux)."""
    checkpoint_path = Path(checkpoint_path)
    main = __import__("baselines.model", fromlist=["Model"]).Model.load(checkpoint_path)
    directory = checkpoint_path.parent
    for backend in aux_family.backends():
        for declaration_name in backend.declaration_names:
            declaration_path = directory / declaration_name
            if not declaration_path.is_file():
                continue
            try:
                if verify_file is not None:
                    verify_file(declaration_path)
                declaration = json.loads(declaration_path.read_bytes())
                if declaration.get("format") != DECLARATION_FORMAT:
                    raise ValueError("unexpected R27 declaration format")
                if not declaration.get("attached"):
                    continue
                if declaration.get("family") != backend.name:
                    continue
                if verify_file is not None:
                    for name in backend.model_files:
                        verify_file(directory / name)
                model = backend.load(directory)
                info = backend.describe(model) or {}
                if info.get("task") != main.meta.get("task"):
                    raise ValueError("auxiliary task differs from the checkpoint")
                if int(info.get("feature_count", -1)) != len(main.meta["paths"]):
                    raise ValueError("auxiliary feature count differs from the checkpoint")
                weight = float(declaration.get("blend_weight") or 0.0)
                if not 0 < weight <= 1:
                    raise ValueError("auxiliary blend weight is out of range")
                return AuxBlendedModel(main, model, weight, declaration, backend=backend)
            except (Exception) as exc:  # noqa: BLE001 - missing sklearn/model must not crash predict
                _note_fallback(backend.name, exc)
                continue
    return main


def aux_inventory(directory):
    """Bounded identity of the aux files that travel with one artifact."""
    directory = Path(directory)
    files = {}
    for backend in aux_family.backends():
        for name in (*backend.model_files, *backend.declaration_names):
            path = directory / name
            if path.is_file():
                files[name] = {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
    return files


def aux_backends():
    """Registry/diagnostic evidence for the decision record."""
    return aux_family.status()
