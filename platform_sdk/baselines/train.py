"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import (CALIBRATION_FORMAT, CALIBRATION_KIND, Model,
                        checkpoint_digest, validate_calibration, _THREADS)
    from .data import read_dataset, sha256
    from . import history as gas_history
except ImportError:
    from model import (CALIBRATION_FORMAT, CALIBRATION_KIND, Model,
                       checkpoint_digest, validate_calibration, _THREADS)
    from data import read_dataset, sha256
    import history as gas_history
import numpy as np

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Gas training recipes (round-2 migration of the research R6 recipe).
#
# The recipe is a *frozen* object stored in ``baselines/configs/A.json`` under
# ``training_recipes``.  Only mechanisms that the formal platform contract can
# legally honour are migrated:
#
# * boundary-hard resample of the current FIT pool using the current parent's
#   own (optionally calibrated) probabilities and the FIT-pool labels;
# * inverse-sqrt class weights and label smoothing on the same fixed pool;
# * a fixed prior-boost prediction calibration whose prior comes from the same
#   FIT-pool labels (no history file, no labels from evaluation/test data);
# * the frozen training budget (epochs / learning rate / batch size / seed).
#
# Nothing here reads validation or test labels: they are only scored afterwards.
# ---------------------------------------------------------------------------
RECIPE_FORMAT = "contest.gas-recipe.v1"
GAS_CLASS_COUNT = 6
REPLAY_POLICIES = ("class46_heavy",)
BOUNDARY_SEED = (42, 20261114)
QUOTA_SEED = (42, 20261112)
QUOTA_POLICY_SHARE = 0.34


def _canonical_sha256(value):
    return "sha256:" + hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def _require_finite(condition, message):
    if not condition:
        raise ValueError(message)


def select_recipe(config, recipe_id):
    """Return one validated, frozen gas recipe from the profile config.

    Raises ``ValueError`` for unknown ids or malformed mechanisms instead of
    falling back silently: a recipe mismatch must never train the wrong thing.
    """
    if not isinstance(recipe_id, str) or not recipe_id:
        raise ValueError("recipe id must be a nonempty string")
    recipes = config.get("training_recipes")
    if not isinstance(recipes, dict) or not recipes:
        raise ValueError("profile has no frozen training recipes")
    recipe = recipes.get(recipe_id)
    if not isinstance(recipe, dict):
        raise ValueError("unknown training recipe: %s" % recipe_id)
    if recipe.get("format") != RECIPE_FORMAT:
        raise ValueError("unsupported recipe format")
    if recipe.get("recipe_id") != recipe_id:
        raise ValueError("recipe id does not match its frozen key")
    budget = recipe.get("budget")
    if not isinstance(budget, dict):
        raise ValueError("recipe budget missing")
    if type(budget.get("epochs")) is not int or not 1 <= budget["epochs"] <= 50:
        raise ValueError("recipe epochs must be an integer in 1..50")
    _require_finite(isinstance(budget.get("learning_rate"), (int, float))
                    and not isinstance(budget.get("learning_rate"), bool)
                    and np.isfinite(budget["learning_rate"])
                    and 0 < budget["learning_rate"] <= 1,
                    "recipe learning rate is invalid")
    if type(budget.get("batch_size")) is not int or not 1 <= budget["batch_size"] <= 65536:
        raise ValueError("recipe batch size is invalid")
    if type(budget.get("seed")) is not int or not 0 <= budget["seed"] < 2 ** 32:
        raise ValueError("recipe seed is invalid")
    parent = recipe.get("parent_contract")
    if not isinstance(parent, dict):
        raise ValueError("recipe parent contract missing")
    if parent.get("feature_count") != 128 or parent.get("hidden") != 32:
        raise ValueError("recipe parent contract is not the official gas MLP")
    if parent.get("class_count") != GAS_CLASS_COUNT or parent.get("batch_size") != budget["batch_size"] or parent.get("seed") != budget["seed"]:
        raise ValueError("recipe parent contract does not match its own budget")
    mechanisms = recipe.get("mechanisms")
    if not isinstance(mechanisms, dict):
        raise ValueError("recipe mechanisms missing")
    boundary = mechanisms.get("boundary_hard")
    if not isinstance(boundary, dict) or not boundary.get("enabled"):
        raise ValueError("migrated recipe must keep boundary-hard sampling enabled")
    _require_finite(isinstance(boundary.get("temperature"), (int, float))
                    and not isinstance(boundary.get("temperature"), bool)
                    and np.isfinite(boundary["temperature"])
                    and 0 < boundary["temperature"] <= 10,
                    "recipe boundary temperature is invalid")
    if boundary.get("quota_policy") not in REPLAY_POLICIES:
        raise ValueError("unsupported recipe quota policy")
    if boundary.get("sample_count_unchanged") is not True:
        raise ValueError("recipe must preserve the frozen sample count")
    weights = mechanisms.get("class_weights")
    if not isinstance(weights, dict) or not weights.get("enabled") or weights.get("formula") != "inverse_sqrt":
        raise ValueError("migrated recipe must keep inverse-sqrt class weights")
    smoothing = mechanisms.get("label_smoothing")
    if not isinstance(smoothing, dict) or not smoothing.get("enabled"):
        raise ValueError("migrated recipe must keep label smoothing enabled")
    _require_finite(isinstance(smoothing.get("value"), (int, float))
                    and not isinstance(smoothing.get("value"), bool)
                    and 0 <= smoothing["value"] < 1,
                    "recipe label smoothing is invalid")
    calibration = mechanisms.get("calibration")
    if calibration is not None:
        if not isinstance(calibration, dict) or not calibration.get("enabled"):
            raise ValueError("recipe calibration block is malformed")
        if calibration.get("kind") != CALIBRATION_KIND:
            raise ValueError("unsupported recipe calibration kind")
        _require_finite(isinstance(calibration.get("tau"), (int, float))
                        and not isinstance(calibration.get("tau"), bool)
                        and np.isfinite(calibration["tau"])
                        and 0 <= calibration["tau"] <= 2,
                        "recipe calibration tau is invalid")
        for key in ("per_class_tau", "extra_boost"):
            spec = calibration.get(key) or {}
            if not isinstance(spec, dict):
                raise ValueError("recipe calibration %s must be an object" % key)
            for item_key, item_value in spec.items():
                if not str(item_key).isdigit() or not 1 <= int(item_key) <= GAS_CLASS_COUNT:
                    raise ValueError("recipe calibration class keys must be 1..6")
                _require_finite(isinstance(item_value, (int, float))
                                and not isinstance(item_value, bool)
                                and np.isfinite(item_value) and item_value > 0,
                                "recipe calibration %s values must be finite and positive" % key)
        if not isinstance(calibration.get("causal_note"), str):
            raise ValueError("recipe calibration needs a causal note")
    provenance = recipe.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("research_config_sha256"), str) or not isinstance(provenance.get("research_evidence_sha256"), str):
        raise ValueError("recipe provenance identity missing")
    return copy.deepcopy(recipe)


def recipe_identity(recipe):
    """Bounded, machine-checkable identity of a frozen recipe (no timestamps)."""
    budget = recipe["budget"]
    mechanisms = recipe["mechanisms"]
    calibration = mechanisms.get("calibration")
    return {
        "recipe_id": recipe["recipe_id"],
        "format": recipe["format"],
        "recipe_sha256": _canonical_sha256(recipe),
        "budget": {"epochs": budget["epochs"],
                   "learning_rate": float(budget["learning_rate"]),
                   "batch_size": budget["batch_size"],
                   "seed": budget["seed"]},
        "mechanisms": {
            "boundary_hard": {"enabled": True,
                              "temperature": float(mechanisms["boundary_hard"]["temperature"]),
                              "quota_policy": mechanisms["boundary_hard"]["quota_policy"],
                              "sample_count_unchanged": True},
            "class_weights": {"enabled": True,
                              "formula": mechanisms["class_weights"]["formula"]},
            "label_smoothing": {"enabled": True,
                                "value": float(mechanisms["label_smoothing"]["value"])},
            "calibration": (None if calibration is None else {
                "enabled": True, "kind": calibration["kind"],
                "tau": float(calibration["tau"]),
                "per_class_tau": {str(k): float(v) for k, v in (calibration.get("per_class_tau") or {}).items()},
                "extra_boost": {str(k): float(v) for k, v in (calibration.get("extra_boost") or {}).items()},
            }),
        },
        "provenance": {
            "research_config": recipe["provenance"].get("research_config"),
            "research_config_sha256": recipe["provenance"]["research_config_sha256"],
            "research_evidence": recipe["provenance"].get("research_evidence"),
            "research_evidence_sha256": recipe["provenance"]["research_evidence_sha256"],
        },
    }


def replay_fit_indices(by_class, policy):
    """Exact port of the research class-quota resample (``class46_heavy``).

    ``by_class`` maps the 0-based SDK class index to the FIT-row indices of that
    class (in file order).  Returns a same-total-length index list; the frozen
    quota is computed from this candidate's own FIT-pool labels only.
    """
    if policy not in REPLAY_POLICIES:
        raise ValueError("unknown quota policy: %s" % policy)
    by_class = {label: list(by_class.get(label) or []) for label in range(GAS_CLASS_COUNT)}
    total = sum(len(rows) for rows in by_class.values())
    counts = {label: len(by_class[label]) for label in range(GAS_CLASS_COUNT)}
    if total <= 0:
        raise ValueError("empty fit pool cannot be resampled")
    rng = np.random.default_rng(np.random.SeedSequence(list(QUOTA_SEED)))
    target = dict(counts)
    if policy == "class46_heavy":
        if counts[5] == 0:
            order = []
            for label in range(GAS_CLASS_COUNT):
                order.extend(by_class[label])
            return order[:total]
        want46 = int(round(QUOTA_POLICY_SHARE * total))
        half = want46 // 2
        target[3] = max(counts[3], half)          # research class4 = acetaldehyde
        target[5] = max(counts[5], want46 - target[3])  # research class6 = toluene
        pool = [label for label in range(GAS_CLASS_COUNT) if label not in (3, 5)]
        pool_total = sum(counts[label] for label in pool)
        keep = total - target[3] - target[5]
        for label in pool:
            target[label] = max(1, int(round(keep * counts[label] / pool_total))) if pool_total else 1
        diff = total - sum(target.values())
        target[1] = max(1, target[1] + diff)
    out = []
    for label in range(GAS_CLASS_COUNT):
        rows = by_class[label]
        if not rows:
            continue
        need = target[label]
        while need > 0:
            if need >= len(rows):
                out.extend(rows)
                need -= len(rows)
            else:
                order = rng.permutation(len(rows))[:need]
                out.extend(rows[int(index)] for index in order)
                need = 0
    return out[:total]


def boundary_hard_fit_indices(model, x, y, boundary):
    """Boundary-hard resample of the FIT pool (same total sample count).

    Margin definition (frozen research recipe): ``p_true - max_other`` where the
    probabilities come from the *current parent* checkpoint, i.e. the incumbent
    of this round.  Lower margin (harder example) gets a larger weight
    ``exp(-clip(margin,-8,8)/temperature)`` inside its class quota.  Only FIT
    features and FIT labels are read; no validation/test labels are touched.
    """
    if len(x) != len(y) or not len(x):
        raise ValueError("fit pool shapes are invalid")
    probabilities = np.asarray(model.predict(x), dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if probabilities.shape != (len(labels), GAS_CLASS_COUNT):
        raise ValueError("parent probabilities have the wrong shape")
    rows = np.arange(len(labels))
    p_true = probabilities[rows, labels]
    masked = probabilities.copy()
    masked[rows, labels] = -np.inf
    p_other = masked.max(axis=1)
    margin = p_true - p_other
    temperature = float(boundary["temperature"])
    weights = np.exp(-np.clip(margin, -8.0, 8.0) / temperature)
    by_class = {label: [] for label in range(GAS_CLASS_COUNT)}
    for index, label in enumerate(labels.tolist()):
        by_class[int(label)].append(index)
    quota_rows = replay_fit_indices(by_class, boundary["quota_policy"])
    quotas = Counter(int(labels[index]) for index in quota_rows)
    rng = np.random.default_rng(np.random.SeedSequence(list(BOUNDARY_SEED)))
    selected = []
    for label in range(GAS_CLASS_COUNT):
        indices = by_class[label]
        need = int(quotas.get(label, 0))
        if not indices or need <= 0:
            continue
        probability = weights[indices]
        probability = probability / probability.sum()
        picks = rng.choice(indices, size=need, replace=need > len(indices), p=probability)
        selected.extend(int(index) for index in picks)
    if len(selected) != len(y):
        raise RuntimeError("boundary resample changed the frozen sample count")
    record = {
        "kind": "boundary_hard_v1",
        "temperature": temperature,
        "margin_definition": "p_true - max_other(parent probabilities)",
        "n_before": int(len(y)),
        "n_after": int(len(selected)),
        "class_quotas": {str(label + 1): int(quotas.get(label, 0)) for label in range(GAS_CLASS_COUNT)},
        "class_counts_after": {str(label + 1): int(Counter(int(labels[index]) for index in selected)[label])
                               for label in range(GAS_CLASS_COUNT)},
        "sample_count_unchanged": True,
        "margin_stats": {"mean": float(margin.mean()), "min": float(margin.min()),
                         "max": float(margin.max()),
                         "mean_weight": float(weights.mean())},
        "seed": list(BOUNDARY_SEED),
        "causal_note": ("margin uses only the current official parent and this round's authorized "
                        "FIT pool; no future/test labels"),
    }
    return selected, record


def class_weight_vector(labels, weights_spec):
    """Inverse-sqrt class weights, normalized by the mean of present classes.

    Matches the research definition ``w_c=(N/(6*n_c))**0.5`` normalised by the
    mean over present classes; the training record keeps the rounded vector,
    which is also the vector the research trainer used.
    """
    if weights_spec.get("formula") != "inverse_sqrt":
        raise ValueError("unsupported class-weight formula")
    counts = [0] * GAS_CLASS_COUNT
    for label in labels:
        counts[int(label)] += 1
    total = int(sum(counts))
    if total <= 0:
        raise ValueError("empty fit pool cannot compute class weights")
    raw = [math.sqrt(total / (GAS_CLASS_COUNT * count)) if count > 0 else None
           for count in counts]
    present = [value for value in raw if value is not None]
    mean_raw = float(sum(present) / len(present))
    vector = [round(float(value) / mean_raw, 12) if value is not None else 1.0
              for value in raw]
    return vector, {
        "formula": "inverse_sqrt",
        "class_counts": {str(index + 1): int(counts[index]) for index in range(GAS_CLASS_COUNT)},
        "normalized_vector": list(vector),
        "mean_normalized": 1.0,
        "n_samples": total,
        "causal_note": "weights are computed from this round's authorized FIT labels only",
    }


def prior_boost_vector(calibration, prior):
    """Frozen prior-boost gains ``g_c = prior_c^{-tau_c}`` (+ optional class boost)."""
    tau = float(calibration.get("tau", 1.0))
    boost = []
    overrides = calibration.get("per_class_tau") or {}
    for index, value in enumerate(prior):
        exponent = tau
        for key, override in overrides.items():
            if int(key) == index + 1:
                exponent = float(override)
        boost.append(float(np.power(max(float(value), 1e-12), -exponent)))
    for key, value in (calibration.get("extra_boost") or {}).items():
        boost[int(key) - 1] *= float(value)
    return boost


def build_calibration(labels, calibration):
    """Frozen prediction calibration record derived from current FIT labels."""
    if calibration is None:
        return None
    counts = [0] * GAS_CLASS_COUNT
    for label in labels:
        counts[int(label)] += 1
    total = max(1, int(sum(counts)))
    prior = [counts[index] / total for index in range(GAS_CLASS_COUNT)]
    boost = prior_boost_vector(calibration, prior)
    record = {
        "format": CALIBRATION_FORMAT,
        "kind": CALIBRATION_KIND,
        "tau": float(calibration.get("tau", 1.0)),
        "per_class_tau": {str(k): float(v) for k, v in (calibration.get("per_class_tau") or {}).items()},
        "extra_boost": {str(k): float(v) for k, v in (calibration.get("extra_boost") or {}).items()},
        "fit_prior": [round(value, 12) for value in prior],
        "boost": [round(value, 12) for value in boost],
        "causal_note": calibration.get("causal_note"),
    }
    validate_calibration({"predict_calibration": record}, [str(index) for index in range(GAS_CLASS_COUNT)])
    return record


def calibration_boost_sha256(calibration):
    if calibration is None:
        return None
    return "sha256:" + hashlib.sha256(
        json.dumps([float(v) for v in calibration["boost"]],
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def classification_detail(model, data):
    """Per-class precision/recall/F1, confusion and gas key-class risk detail.

    Used by the round-2 paired experiment and its acceptance tests; the
    official scoring contract itself (``metrics``) is unchanged.
    """
    predicted = model.predict(data["x"]).argmax(axis=1)
    expected = np.asarray(data["y"], dtype=np.int64)
    classes = model.meta["classes"]
    detail = {}
    for index, name in enumerate(classes):
        true_positive = int(np.sum((predicted == index) & (expected == index)))
        predicted_support = int(np.sum(predicted == index))
        support = int(np.sum(expected == index))
        precision = true_positive / predicted_support if predicted_support else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2 * true_positive / (predicted_support + support)) if (predicted_support + support) else 0.0
        detail[name] = {"support": support, "predicted_support": predicted_support,
                        "true_positive": true_positive,
                        "precision": precision, "recall": recall, "f1": f1}
    confusion = [[int(np.sum((expected == row) & (predicted == column)))
                  for column in range(len(classes))] for row in range(len(classes))]
    names = {name: index for index, name in enumerate(classes)}
    acetaldehyde, ethanol, toluene, ammonia, acetone = (
        names.get("Acetaldehyde"), names.get("Ethanol"), names.get("Toluene"),
        names.get("Ammonia"), names.get("Acetone"))
    total = int(len(expected))
    result = {"classes": detail, "confusion_matrix": confusion,
              "confusion_labels": list(classes),
              "n_samples": total,
              "accuracy": float(np.mean(predicted == expected)),
              "macro_f1_fixed6": float(np.mean([detail[name]["f1"] for name in classes])) if classes else None}
    if None not in (acetaldehyde, ethanol, toluene):
        true4 = detail[classes[acetaldehyde]]
        false_alarm = ((true4["predicted_support"] - true4["true_positive"]) /
                       (total - true4["support"])) if total > true4["support"] else None
        result["gas_risk"] = {
            "acetaldehyde_class4": {"support": true4["support"],
                                    "precision": true4["precision"],
                                    "recall": true4["recall"],
                                    "false_alarm_rate": false_alarm,
                                    "predicted_as_ethanol": confusion[acetaldehyde][ethanol],
                                    "predicted_as_acetone": (confusion[acetaldehyde][acetone]
                                                             if acetone is not None else None),
                                    "predicted_as_ammonia": (confusion[acetaldehyde][ammonia]
                                                             if ammonia is not None else None)},
            "toluene_class6": {"support": detail[classes[toluene]]["support"],
                               "precision": detail[classes[toluene]]["precision"],
                               "recall": detail[classes[toluene]]["recall"],
                               "predicted_as_acetaldehyde": confusion[toluene][acetaldehyde]},
            "ethanol_class1": {"support": detail[classes[ethanol]]["support"],
                               "precision": detail[classes[ethanol]]["precision"],
                               "recall": detail[classes[ethanol]]["recall"]},
            "acetaldehyde_as_ethanol": confusion[acetaldehyde][ethanol],
            "acetaldehyde_as_acetone": (confusion[acetaldehyde][acetone]
                                        if acetone is not None else None),
            "toluene_as_acetaldehyde": confusion[toluene][acetaldehyde],
        }
    return result


def _fit_ids_sha256(ids):
    return "sha256:" + hashlib.sha256(
        json.dumps(list(ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()



def metrics(model, data):
    """Public-validation metrics for the official CPU baselines.

    Classification reports two Macro-F1 definitions side by side and never
    silently substitutes one for the other:

    * ``macro_f1``       observed-class mean: labels are the union of true and
                         predicted classes that appeared (historical SDK key).
    * ``macro_f1_fixed6`` fixed declared-class mean: every declared class
                         contributes, a class with no true or predicted support
                         contributes 0 (research gas-fixed6-r2 definition).

    ``macro_f1_definition`` names the official host key so a scorer that reports
    only one number can be matched to the right local definition.
    """
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        classes = model.meta["classes"]
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        fixed6 = []
        for label in range(len(classes)):
            true_positive = np.sum((labels == label) & (expected == label))
            denominator = 2 * true_positive + np.sum((labels == label) & (expected != label)) + np.sum((labels != label) & (expected == label))
            fixed6.append(2 * true_positive / denominator if denominator else 0.0)
        result = {"accuracy": float(np.mean(labels == expected)),
                  "macro_f1": float(np.mean(f1)),
                  "macro_f1_fixed6": float(np.mean(fixed6)) if classes else None,
                  "macro_f1_fixed6_labels": list(range(len(classes))),
                  "macro_f1_definition": "observed_class_union"}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    result = {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}
    if model.meta.get("profile") == "C":
        # Error is prediction minus target. Overestimating remaining life is costlier.
        with np.errstate(over="ignore"):
            score = float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())
        result["nasa_score"] = score if np.isfinite(score) else None
    return result


def continuation_options(profile, arm):
    """Frozen A-package comparison recipes, with native parent continuation."""
    if profile == "A":
        arm = {"historical_f1": "historical", "teammate_f1": "teammate",
               "teammate_matched_f1": "teammate_matched"}.get(arm, arm)
    if arm in ("current", "guarded_current"):
        count, rate = {"A": (1, .0003), "B": (1, .0003), "C": (1, .0002)}[profile]
        return {"epochs": count, "learning_rate": rate}
    if profile == "B" and arm == "teammate_rmse":
        arm = "teammate_matched"
    if arm.startswith("teammate"):
        count, rate = {"A": (4, .0005), "B": (2, .0002), "C": (2, .0005)}[profile]
        sampling = {"teammate": "duplicate", "teammate_matched": "matched",
                    "teammate_uniform": "uniform", "teammate_guarded": "matched"}[arm]
        return {"epochs": count, "learning_rate": rate, "sampling": sampling}
    if arm == "historical_global" and profile == "B":
        return {"epochs": 1, "learning_rate": .0003,
                "regression_calibration": "round_fit_through_origin"}
    if arm in ("historical", "historical_strict"):
        if profile == "A":
            return {"recipe_id": "r6_boundary_hard_nocalib"}
        return {"epochs": 1 if profile == "B" else 10,
                "learning_rate": .0003 if profile == "B" else .0002,
                "regression_calibration": "r18_temper_prior" if profile == "B" else "round_fit_through_origin"}
    if arm == "opportunity":
        if profile == "A":
            return {"epochs": 5, "learning_rate": .002}
        if profile == "B":
            return {"epochs": 2, "learning_rate": .0002, "sampling": "matched"}
        return {"epochs": 5, "learning_rate": .0002, "overestimate_weight": 1.5}
    raise ValueError("unknown continuation arm")


def continuation_sample(profile, model, targets, sampling):
    """Port the teammate's duplication with an optional fixed-update ablation."""
    if sampling not in ("duplicate", "matched", "uniform"):
        raise ValueError("unknown continuation sampling")
    if profile == "A":
        chosen = targets == model.meta["classes"].index("Acetaldehyde")
        repeats = 1
    elif profile == "B":
        chosen = targets > 300.0
        repeats = 12
    elif profile == "C":
        chosen = targets > 80.0
        repeats = 1
    else:
        raise ValueError("unknown sampling profile")
    original = np.arange(len(targets))
    repeated = np.tile(original[chosen], repeats)
    expanded = np.concatenate((original, repeated))
    if sampling == "matched":
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"], 19]))
        expanded = expanded[rng.choice(len(expanded), len(original), replace=False)]
    elif sampling == "uniform" and len(repeated):
        expanded[len(original):] = np.resize(original, len(repeated))
    return expanded, {"mode": sampling, "base_rows": len(original),
                      "effective_rows": len(expanded), "matched_rows": int(chosen.sum()),
                      "extra_copies": repeats}


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline",
              label_provenance=None, recipe_id=None, history_pool=None, canonical_history=None,
              prepared=None, sampling=None, final_validation_only=False,
              overestimate_weight=1.0, regression_calibration=None):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    history_config = None
    if canonical_history is not None:
        if history_pool is not None or not resume:
            raise ValueError("canonical history requires a parent and a single FIT source")
        history_pool = canonical_history["pool"]
    if history_pool is not None:
        # The cross-round replay pool is opt-in and registered for dataset A only;
        # it never replaces the legacy default and is validated before any training.
        if config["profile"] != "A" or config["task"] != "classification":
            raise ValueError("history replay is only registered for profile A classification")
        history_config = gas_history.pool_config(config)
        gas_history.validate_pool(history_pool)
    recipe = None
    if recipe_id is not None:
        # A frozen gas recipe is opt-in and never replaces the legacy default.
        recipe = select_recipe(config, recipe_id)
        if config["profile"] != "A" or config["task"] != "classification":
            raise ValueError("gas recipes are only registered for profile A classification")
        if not resume:
            raise ValueError("a gas recipe must continue from the platform parent checkpoint")
        budget = recipe["budget"]
        if epochs is not None and epochs != budget["epochs"]:
            raise ValueError("recipe epochs are frozen; do not override them")
        if learning_rate is not None and learning_rate != budget["learning_rate"]:
            raise ValueError("recipe learning rate is frozen; do not override it")
        if batch_size is not None and batch_size != budget["batch_size"]:
            raise ValueError("recipe batch size is frozen; do not override it")
        if seed is not None and seed != budget["seed"]:
            raise ValueError("recipe seed is frozen; do not override it")
    provenance = None
    bearing_rul = config["profile"] == "B" and config["task"] == "regression"
    if bearing_rul and config.get("target_unit") != "minutes":
        raise ValueError("B RUL requires target_unit=minutes")
    if config["profile"] == "B" and config["task"] == "classification":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    if prepared is None:
        train = (canonical_history["projection"] if canonical_history is not None
                 else read_dataset(train_path, config["task"], classes))
        validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    else:
        if canonical_history is not None or history_pool is not None or not resume:
            raise ValueError("prepared projections require a parent and one FIT source")
        train, validation = prepared
        if validation["paths"] != train["paths"]:
            raise ValueError("prepared validation schema differs from FIT")
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if bearing_rul and resume and model.meta.get("target_unit") != "minutes":
        raise ValueError("B RUL checkpoint must use minutes")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    if recipe is not None:
        # The recipe continues the *official* parent in place: same MLP shape,
        # same input scaling, same class order, same Adam moments, same step
        # counter.  Only the training budget/loss/sampling and the frozen
        # prediction calibration differ, and every difference is recorded.
        parent_contract = recipe["parent_contract"]
        budget = recipe["budget"]
        if model.meta.get("profile") not in ("A", None):
            raise ValueError("recipe parent contract requires an A profile checkpoint")
        if model.meta["hidden"] != parent_contract["hidden"]:
            raise ValueError("recipe parent hidden width does not match the official MLP")
        if len(model.meta["paths"]) != parent_contract["feature_count"]:
            raise ValueError("recipe parent feature schema does not match the official MLP")
        if len(model.meta["classes"]) != parent_contract["class_count"]:
            raise ValueError("recipe parent class list does not match the official gas classes")
        if model.meta["batch_size"] != budget["batch_size"]:
            raise ValueError("recipe must preserve the parent batch size")
        if model.meta["seed"] != budget["seed"]:
            raise ValueError("recipe must preserve the parent random seed")
    model.meta["profile"] = config["profile"]
    if bearing_rul:
        model.meta["target_unit"] = "minutes"
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    if recipe is not None:
        model.meta["learning_rate"] = recipe["budget"]["learning_rate"]
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if recipe is not None:
        count = recipe["budget"]["epochs"]
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    recipe_record = None
    fit_x, fit_y = train["x"], train["y"]
    fit_ids = list(train["ids"])
    history_fit = None
    if history_pool is not None:
        if canonical_history is None:
            # Compatibility for archived direct R2B experiments.
            merged_rows = gas_history.fit_rows(history_pool, train["x"], train["y"], train["ids"])
        else:
            admitted = int(history_pool.record["round_index"])
            n_current = int(np.sum(history_pool.source_round == admitted))
            merged_rows = {"x": history_pool.x, "y": history_pool.y,
                           "ids": history_pool.ids_list(), "n_current": n_current,
                           "n_history": len(history_pool) - n_current, "n_merged": len(history_pool)}
        fit_x, fit_y, fit_ids = merged_rows["x"], merged_rows["y"], merged_rows["ids"]
        if not isinstance(getattr(history_pool, "record", None), dict):
            raise ValueError("history pool is missing its merge record")
        manifest = gas_history.pool_manifest(history_pool, history_pool.record,
                                             history_config)
        class_counts = {str(index + 1): int(np.sum(fit_y == index))
                        for index in range(len(model.meta["classes"]))}
        history_fit = {
            "format": gas_history.FORMAT,
            "round_index": history_pool.record.get("round_index"),
            "row_order": history_pool.record.get("row_order", gas_history.ROW_ORDER),
            "n_current": int(merged_rows["n_current"]),
            "n_history": int(merged_rows["n_history"]),
            "n_merged": int(merged_rows["n_merged"]),
            "pool_source": getattr(history_pool, "source", "provided"),
            "manifest_sha256": gas_history.manifest_digest(manifest),
            "merged_ids_sha256": _fit_ids_sha256(merged_rows["ids"]),
            "class_counts": class_counts,
            "source_rounds": dict(history_pool.record.get("source_rounds") or {}),
            "eligibility_rule": history_config["eligibility"],
            "dedupe": dict(history_pool.record.get("dedupe") or {}),
            "pruned": dict(history_pool.record.get("pruned") or {}),
            "capacity": {
                "max_samples": history_config["max_samples"],
                "per_class_cap": history_config["per_class_cap"],
                "max_state_bytes": history_config["max_state_bytes"],
                "caps_note": history_config["caps_note"],
                "state_bytes": int(manifest["npz_bytes"]),
                "manifest_bytes": len(gas_history.render_manifest(manifest).encode("utf-8")),
                "npz_sha256": manifest["npz_sha256"],
                "pool_fingerprint": manifest["pool_fingerprint"],
            },
            "causal_note": history_config["causal_note"],
        }
    weight_vector = None
    calibration = None
    if recipe is not None:
        parent_calibrated = model.meta.get("predict_calibration") is not None
        base_x, base_y = fit_x, fit_y
        selected, resample_record = boundary_hard_fit_indices(
            model, base_x, base_y, recipe["mechanisms"]["boundary_hard"])
        fit_x = base_x[selected]
        fit_y = base_y[selected]
        fit_ids = [fit_ids[index] for index in selected]
        weight_vector, weights_record = class_weight_vector(
            fit_y, recipe["mechanisms"]["class_weights"])
        calibration = build_calibration(fit_y, recipe["mechanisms"].get("calibration"))
        recipe_record = {
            "identity": recipe_identity(recipe),
            "parent_calibration_present": parent_calibrated,
            "fit": {
                "n_samples": int(len(fit_y)),
                "sample_count_unchanged": bool(len(fit_y) == len(base_y)),
                "class_counts": {str(index + 1): int(np.sum(fit_y == index))
                                 for index in range(GAS_CLASS_COUNT)},
                "fit_ids_sha256": _fit_ids_sha256(fit_ids),
                "resample": resample_record,
                "class_weights": weights_record,
                **({} if history_fit is None else {
                    "history_replay": {
                        "n_history": history_fit["n_history"],
                        "n_current": history_fit["n_current"],
                        "n_merged": history_fit["n_merged"],
                    }}),
            },
            "calibration": calibration,
            "calibration_boost_sha256": calibration_boost_sha256(calibration),
            "causal_note": ("recipe uses only this round's authorized FIT pool and the current "
                            "official parent; validation/test labels are never read for fitting"),
        }
        validation_detail_before = classification_detail(model, validation)
    else:
        validation_detail_before = None
    sampling_record = None
    if sampling is not None:
        if recipe is not None or not resume:
            raise ValueError("sampling requires plain continuation from a parent")
        selected, sampling_record = continuation_sample(config["profile"], model, fit_y, sampling)
        fit_x, fit_y = fit_x[selected], fit_y[selected]
    started = time.monotonic()
    records = []
    if final_validation_only and recipe is None:
        losses = model.fit(fit_x, fit_y, count, overestimate_weight=overestimate_weight)
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"],
                        "loss": losses[-1], "validation": metrics(model, validation)})
    for _ in range(0 if records else count):
        if recipe is None:
            loss = model.fit(fit_x, fit_y, 1, overestimate_weight=overestimate_weight)[0]
        else:
            loss = model.fit_recipe(fit_x, fit_y, 1, class_weights=weight_vector,
                                    label_smoothing=float(recipe["mechanisms"]["label_smoothing"]["value"])
                                    )["epoch_losses"][0]
        entry = {"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                 "validation": metrics(model, validation)}
        if recipe is not None:
            entry["recipe_step"] = True
        records.append(entry)
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    validation_after = records[-1]["validation"]
    if recipe is not None:
        # The frozen prior-boost calibration is part of the candidate artifact:
        # it is stored in checkpoint metadata and applied by the formal predict
        # entry (and by every local metric after this point), never by a
        # separate research-side predictor.
        if calibration is not None:
            model.meta["predict_calibration"] = copy.deepcopy(calibration)
            model.validate()
        else:
            # A recipe without calibration must not inherit the parent's
            # calibration block: the frozen recipe defines the candidate's
            # prediction contract exactly.
            model.meta.pop("predict_calibration", None)
            model.validate()
        validation_after = metrics(model, validation)
        validation_detail_after = classification_detail(model, validation)
    else:
        validation_detail_after = None
    calibration_record = None
    if regression_calibration is not None:
        if model.meta["task"] != "regression" or not resume:
            raise ValueError("regression calibration requires a regression parent")
        model.meta.pop("predict_calibration", None)
        if regression_calibration == "r18_temper_prior" and config["profile"] == "B":
            scale = .995
        elif regression_calibration == "round_fit_through_origin":
            predicted = model.predict(fit_x)
            denominator = predicted @ predicted
            scale = float(np.clip((predicted @ fit_y) / denominator, .75, 1.30)) if denominator > 0 else 1.0
        else:
            raise ValueError("unknown regression calibration")
        calibration_record = {"method": regression_calibration, "scale": scale,
                              "fit_ids_sha256": _fit_ids_sha256(fit_ids)
                              if regression_calibration == "round_fit_through_origin" else None}
        model.meta["predict_calibration"] = {"format": "contest.affine-calib.v1", "kind": "affine",
                                             "scale": scale, "offset": 0.0}
        model.validate()
        validation_after = metrics(model, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": train["rows"] if canonical_history is not None else len(train["ids"]),
                  "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": validation_after,
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if calibration_record is not None:
            report["calibration"] = calibration_record
        if sampling_record is not None:
            report["sampling"] = sampling_record
        if overestimate_weight != 1.0:
            report["overestimate_weight"] = overestimate_weight
        if final_validation_only:
            report["validation_schedule"] = "last_epoch" if recipe is None else "each_epoch"
        if recipe is not None:
            report["training_recipe"] = recipe_record
            report["validation_detail_before"] = validation_detail_before
            report["validation_detail_after"] = validation_detail_after
        if history_fit is not None:
            # Cross-round replay evidence: this block is absent on the legacy path
            # and on every profile without an explicit history pool, so the
            # round-1/round-2 accepted reports stay byte-identical there.
            report["history_fit"] = history_fit
            report["source_sha256"]["history.py"] = sha256(
                (ROOT / "history.py").read_bytes())
        if bearing_rul:
            report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                payload = {"stage_id": stage_id, "seed": model.meta["seed"], **record}
                if recipe is not None:
                    payload["recipe_id"] = recipe["recipe_id"]
                stream.write(json.dumps(payload, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required only for historical B classification profiles: JSON with status and method")
    parser.add_argument("--recipe", help="Optional frozen gas training recipe id from the profile config (A only)")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance, recipe_id=args.recipe)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
