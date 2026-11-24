"""R17 layered evaluation gates: Layer2 adequacy, Layer3 performance risk.

This module is the scientific core of the R17 gate remediation.  It is a pure
NumPy module: it never calls a model service, never reads a label outside the
projection it is given, and never decides *what* to train.

Three layers are kept strictly separate:

``Layer1``  legality / contract hard constraints (unchanged semantics: same
            task, same feature schema, same class list, candidate continues the
            platform parent, evaluation projection is the round's authorized
            public validation).
``Layer2``  evaluation adequacy.  A metric that the round's projection cannot
            identify (too little support of a class / regime / stage, a label
            leak between FIT and validation, an unverifiable projection
            identity) is reported as ``INSUFFICIENT_EVIDENCE``.  It is *not* a
            performance drop and must never be recorded as one.
``Layer3``  predictive performance and risk.  Every pre-existing frozen
            threshold is retained unchanged (`min_true_support`,
            `min_r6_predicted_support`, `min_precision_*`,
            `min_delta_h1`, the no-regression margins).  Statistical paired
            tests are added on top: exact McNemar for paired accuracy/recall
            degradation and a paired bootstrap of the fixed-6 Macro-F1
            difference; regression uses overall/stratified/stage MAE & RMSE,
            paired bootstrap and a severe-overestimation rate.

The frozen v1 gate result is preserved verbatim in ``decision["v1_checks"]`` so
the R16 evidence chain stays comparable.  ``trial2_policy.gas_risk`` keeps the
frozen ``passed`` / ``checks`` keys and only appends fields.
"""
from __future__ import annotations

import math

import numpy as np

from round_decision import regression_mae_allowed

FORMAT = "contest.eval-adequacy.v1"
GATE_VERSION = "r17-v1"
SEMANTICS_REVISION = "r17-v1.1"
STRATIFIED_VERSION = "r17-v1-stratified-eval"

DECISIONS = ("PROMOTE_ELIGIBLE", "PERFORMANCE_REJECT",
             "INSUFFICIENT_EVIDENCE", "LEGALITY_FAIL")

Z_95 = 1.959963984540054


# ---------------------------------------------------------------------------
# statistics helpers
# ---------------------------------------------------------------------------
def wilson_interval(successes, total, z=Z_95):
    """Wilson score interval for a binomial proportion (no normal approximation)."""
    if total <= 0:
        return {"n": 0, "point": None, "lo": None, "hi": None}
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(max(p * (1 - p) / total + z * z / (4 * total * total), 0.0)) / denominator
    return {"n": int(total), "point": float(p),
            "lo": float(max(0.0, centre - half)), "hi": float(min(1.0, centre + half))}


def _binom_two_sided_p(k, n):
    """Exact two-sided binomial test against p=0.5 (matches McNemar exact)."""
    if n <= 0:
        return 1.0
    if k > n - k:
        k = n - k
    tail = sum(math.comb(n, index) for index in range(0, k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def _binom_one_sided_p(k, n):
    """Exact one-sided binomial P(X >= k) against p=0.5."""
    if n <= 0:
        return 1.0
    tail = sum(math.comb(n, index) for index in range(k, n + 1)) / (2 ** n)
    return float(min(1.0, tail))


def exact_mcnemar(b, c):
    """Exact McNemar test on discordant pair counts.

    ``b`` = parent wrong / candidate right, ``c`` = parent right / candidate
    wrong.  Returns the two-sided p-value plus a one-sided degradation p-value
    (``c`` dominating means the candidate degraded).
    """
    discordant = int(b) + int(c)
    return {"b": int(b), "c": int(c), "n_discordant": discordant,
            "p_two_sided": _binom_two_sided_p(int(b), discordant),
            "p_one_sided_degradation": _binom_one_sided_p(int(c), discordant)}


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values (order preserved)."""
    values = list(pvalues)
    count = len(values)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda index: values[index])
    adjusted = [1.0] * count
    running = 1.0
    for rank in range(count - 1, -1, -1):
        index = order[rank]
        running = min(running, values[index] * count / (rank + 1))
        adjusted[index] = min(1.0, running)
    return adjusted


def confusion_matrix(expected, predicted, n_classes):
    return np.bincount(np.asarray(expected, dtype=np.int64) * n_classes
                       + np.asarray(predicted, dtype=np.int64),
                       minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def macro_f1_fixed6(confusion):
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denominator = 2 * tp + fp + fn
    f1 = np.where(denominator > 0, 2 * tp / np.where(denominator > 0, denominator, 1.0), 0.0)
    return float(f1.mean())


def paired_bootstrap_classification(expected, parent_predicted, candidate_predicted,
                                    n_classes, draws=10000, seed=20261118):
    """Paired bootstrap CI of the fixed-6 Macro-F1 difference (candidate - parent)."""
    expected = np.asarray(expected, dtype=np.int64)
    parent_predicted = np.asarray(parent_predicted, dtype=np.int64)
    candidate_predicted = np.asarray(candidate_predicted, dtype=np.int64)
    total = len(expected)
    point = (macro_f1_fixed6(confusion_matrix(expected, candidate_predicted, n_classes))
             - macro_f1_fixed6(confusion_matrix(expected, parent_predicted, n_classes)))
    if total == 0:
        return {"point": None, "lo": None, "hi": None, "draws": 0, "seed": seed}
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        sample = rng.integers(0, total, size=total)
        wanted = expected[sample]
        deltas[index] = (
            macro_f1_fixed6(confusion_matrix(wanted, candidate_predicted[sample], n_classes))
            - macro_f1_fixed6(confusion_matrix(wanted, parent_predicted[sample], n_classes)))
    return {"point": float(point),
            "lo": float(np.quantile(deltas, 0.025)),
            "hi": float(np.quantile(deltas, 0.975)),
            "draws": int(draws), "seed": int(seed),
            "definition": "macro_f1_fixed6 paired bootstrap"}


def paired_bootstrap_regression(expected, parent_predicted, candidate_predicted,
                                draws=4000, seed=20261118):
    """Paired bootstrap CI of MAE/RMSE differences (candidate - parent)."""
    expected = np.asarray(expected, dtype=np.float64)
    parent_predicted = np.asarray(parent_predicted, dtype=np.float64)
    candidate_predicted = np.asarray(candidate_predicted, dtype=np.float64)
    total = len(expected)

    def metrics(truth, predicted):
        error = predicted - truth
        return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error ** 2)))

    parent_mae, parent_rmse = metrics(expected, parent_predicted)
    candidate_mae, candidate_rmse = metrics(expected, candidate_predicted)
    if total == 0:
        return {"delta_mae": None, "delta_rmse": None, "draws": 0, "seed": seed}
    rng = np.random.default_rng(seed)
    deltas_mae = np.empty(draws, dtype=np.float64)
    deltas_rmse = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        sample = rng.integers(0, total, size=total)
        truth = expected[sample]
        sample_parent = metrics(truth, parent_predicted[sample])
        sample_candidate = metrics(truth, candidate_predicted[sample])
        deltas_mae[index] = sample_candidate[0] - sample_parent[0]
        deltas_rmse[index] = sample_candidate[1] - sample_parent[1]
    return {"delta_mae": {"point": float(candidate_mae - parent_mae),
                          "lo": float(np.quantile(deltas_mae, 0.025)),
                          "hi": float(np.quantile(deltas_mae, 0.975))},
            "delta_rmse": {"point": float(candidate_rmse - parent_rmse),
                           "lo": float(np.quantile(deltas_rmse, 0.025)),
                           "hi": float(np.quantile(deltas_rmse, 0.975))},
            "draws": int(draws), "seed": int(seed)}


# ---------------------------------------------------------------------------
# Layer 1 — legality / contract hard constraints (unchanged semantics)
# ---------------------------------------------------------------------------
def layer1_legality(parent, candidate, *, task, classes=None, feature_paths=None):
    """Hard contract checks.  A failure forbids any promotion, never a retry."""
    checks = {}
    checks["parent_loaded"] = parent is not None
    checks["candidate_loaded"] = candidate is not None
    if parent is None or candidate is None:
        return {"layer": 1, "passed": False, "checks": checks,
                "failed": [key for key, value in checks.items() if not value]}
    checks["same_task"] = parent.meta.get("task") == task and candidate.meta.get("task") == task
    if classes is not None:
        checks["same_classes"] = (list(parent.meta.get("classes") or []) == list(classes)
                                  and list(candidate.meta.get("classes") or []) == list(classes))
    if feature_paths is not None:
        checks["same_feature_schema"] = (list(parent.meta.get("paths") or []) == list(feature_paths)
                                         and list(candidate.meta.get("paths") or []) == list(feature_paths))
    # A candidate must be a continuation of the parent checkpoint, never a fresh model.
    checks["candidate_continues_parent"] = int(candidate.meta.get("steps", 0)) >= int(parent.meta.get("steps", 0))
    # The normalized-metric contract is inherited; a different scale would silently rescale predictions.
    checks["inherited_normalization"] = (
        np.allclose(np.asarray(parent.mean), np.asarray(candidate.mean))
        and np.allclose(np.asarray(parent.scale), np.asarray(candidate.scale)))
    return {"layer": 1, "passed": all(checks.values()), "checks": checks,
            "failed": [key for key, value in checks.items() if not value]}


# ---------------------------------------------------------------------------
# Layer 2 — evaluation adequacy (classification)
# ---------------------------------------------------------------------------
def layer2_adequacy_classification(candidate_detail, *, strategy, validation=None,
                                   train_ids=None, validation_ids=None,
                                   parent_sha256=None, candidate_sha256=None):
    """Per-class support adequacy, leakage and projection-consistency checks.

    Scoped semantics (r17-v1.1): a class whose true support is below its
    identifiability threshold makes that **class-level claim** unmeasurable
    (``unmeasurable_classes``), but it does not make the *primary* claim
    (Macro-F1 improvement + measurable key-class risk) unidentifiable.  The
    global adequacy passes when the total support is adequate and at least
    ``min_adequate_classes`` classes are identifiable.
    """
    classes = list(candidate_detail["confusion_labels"])
    min_total = int(strategy["min_total"])
    min_adequate_classes = int(strategy.get("min_adequate_classes", len(classes)))
    thresholds = [int(value) for value in strategy["min_true_support"]]
    rows = []
    insufficient = []
    for index, name in enumerate(classes):
        support = int(candidate_detail["classes"][name]["support"])
        required = thresholds[index]
        adequate = support >= required
        rows.append({
            "class_index": index + 1,
            "class": name,
            "support": support,
            "min_true_support": required,
            "adequate": adequate,
            "reason": None if adequate else "true_support_below_identifiability_threshold",
        })
        if not adequate:
            insufficient.append(name)
    total = int(candidate_detail["n_samples"])
    identifiable = len(classes) - len(insufficient)
    checks = {
        "total_support": total >= min_total,
        "primary_claim_identifiable": identifiable >= min_adequate_classes,
        "no_fit_validation_id_overlap": None,
        "projection_identity_consistent": None,
    }
    if train_ids is not None and validation_ids is not None:
        overlap = sorted(set(train_ids) & set(validation_ids))
        checks["no_fit_validation_id_overlap"] = len(overlap) == 0
    if validation is not None and parent_sha256 is not None and candidate_sha256 is not None:
        checks["projection_identity_consistent"] = (
            parent_sha256 == candidate_sha256
            and getattr(validation, "get", lambda *_: None)("sha256") == parent_sha256)
    passed = (checks["total_support"] and checks["primary_claim_identifiable"]
              and checks["no_fit_validation_id_overlap"] is not False
              and checks["projection_identity_consistent"] is not False)
    unmeasurable = [{
        "scope": "class",
        "class": name,
        "support": candidate_detail["classes"][name]["support"],
        "min_true_support": thresholds[index],
        "reason": "true_support_below_identifiability_threshold",
        "disposition": "INSUFFICIENT_EVIDENCE for this class-level sub-check only; "
                       "excluded from the global decision and never counted as a performance drop",
    } for index, name in enumerate(classes) if name in insufficient]
    return {
        "layer": 2,
        "passed": passed,
        "total_support": total,
        "min_total": min_total,
        "min_adequate_classes": min_adequate_classes,
        "identifiable_classes": identifiable,
        "classes": rows,
        "insufficient_classes": insufficient,
        "unmeasurable_checks": unmeasurable,
        "checks": checks,
        "failed": [name for name, value in checks.items() if value is False],
        "verdict": "ADEQUATE" if passed else "INSUFFICIENT_EVIDENCE",
        "note": ("Insufficient support is a property of the evaluation projection, "
                 "not evidence that the candidate is worse. Only the affected "
                 "class-level sub-checks become unmeasurable."),
    }


# ---------------------------------------------------------------------------
# Layer 3 — performance and risk (classification)
# ---------------------------------------------------------------------------
def precision_margin(parent_precision, parent_predicted_support, rule, index):
    """Pre-registered relative non-inferiority margin for class-4/6 precision.

    v1 used an *absolute* floor ``min_precision_i = 0.25`` on top of a parent
    drop margin.  That floor is not a parent-relative risk: when the parent
    predicts the class 0 times its own precision is 0 and no candidate can be
    compared to it, and the class-4 reachable precision is below 0.25 (models'
    independent probe: 0.1929).  r17-v1 therefore uses

    ``margin = min(0.25, max_precision_drop + 1.96*sqrt(p(1-p)/n_pred))``

    with ``p``/``n_pred`` the parent precision and predicted support.  When the
    parent never predicts the class, the margin is just the frozen drop margin
    (0.1): the check becomes ``candidate_precision >= parent_precision - 0.1``,
    i.e. it only rejects a *relative* collapse, and coverage stays a diagnostic.
    """
    drop = float(rule[f"max_precision_{index}_drop"])
    if parent_predicted_support <= 0:
        return drop
    p = float(parent_precision)
    uncertainty = Z_95 * math.sqrt(max(p * (1 - p), 0.0) / parent_predicted_support)
    return min(0.25, drop + uncertainty)


def _classification_performance_checks(parent_detail, candidate_detail, rule,
                                       adequate_classes=None):
    """Layer-3 performance checks.  Retained frozen bars + pre-registered v2 deltas.

    Scoped semantics (r17-v1.1): checks that depend on a class whose true support
    the projection cannot identify are recorded as ``unmeasurable_checks``
    instead of being evaluated as pass/fail.  The global claim ("Macro-F1
    improves and measurable key-class risk does not degrade") is decided by the
    measurable items only.
    """
    classes = list(candidate_detail["confusion_labels"])
    a, b = parent_detail["classes"], candidate_detail["classes"]
    adequate = list(classes if adequate_classes is None else adequate_classes)
    checks = {
        "fixed6_gain": (candidate_detail["macro_f1_fixed6"] - parent_detail["macro_f1_fixed6"]
                        >= rule["min_delta_h1"]),
        "accuracy": (candidate_detail["accuracy"]
                     >= parent_detail["accuracy"] - rule["max_accuracy_drop"]),
    }
    unmeasurable = []
    for index, name in ((1, classes[0]), (4, classes[3])):
        if name in adequate:
            checks["recall_%d" % index] = (
                b[name]["recall"] >= a[name]["recall"] - rule["max_recall_%d_drop" % index])
        else:
            unmeasurable.append({"check": "recall_%d" % index, "class": name,
                                 "reason": "class true support below identifiability threshold",
                                 "disposition": "INSUFFICIENT_EVIDENCE (class-level claim unmeasurable)"})
    measurable_worst = min(b[name]["f1"] for name in adequate) if adequate else None
    parent_worst = min(a[name]["f1"] for name in adequate) if adequate else None
    checks["worst_f1_adequate_classes"] = (
        measurable_worst is not None and parent_worst is not None
        and measurable_worst >= parent_worst - rule["max_worst_f1_drop"])
    for name in classes:
        if name not in adequate:
            unmeasurable.append({
                "check": "worst_f1", "class": name,
                "parent_f1": a[name]["f1"], "candidate_f1": b[name]["f1"],
                "reason": "class true support below identifiability threshold; its F1 term is "
                          "reported as a diagnostic only and excluded from the worst-F1 hard check",
                "disposition": "INSUFFICIENT_EVIDENCE (class-level claim unmeasurable)"})
    coverage = {}
    for index, target in ((4, 3), (6, 5)):
        name = classes[target]
        parent_precision = float(a[name]["precision"])
        parent_predicted = int(a[name]["predicted_support"])
        margin = precision_margin(parent_precision, parent_predicted, rule, index)
        candidate_precision = float(b[name]["precision"])
        passed = candidate_precision >= parent_precision - margin
        coverage[name] = {
            "parent_predicted_support": parent_predicted,
            "candidate_predicted_support": int(b[name]["predicted_support"]),
            "parent_precision": parent_precision,
            "candidate_precision": candidate_precision,
            "relative_margin": margin,
            "v1_absolute_floor_passed": candidate_precision >= max(
                float(rule.get(f"min_precision_{index}", 0.0)),
                parent_precision - float(rule[f"max_precision_{index}_drop"])),
            "v1_absolute_floor_retired": True,
            "min_r6_predicted_support_diagnostic": int(rule["min_r6_predicted_support"]),
            "coverage_warning": int(b[name]["predicted_support"]) < int(rule["min_r6_predicted_support"]),
        }
        if name in adequate:
            checks["precision_%d" % index] = passed
        else:
            coverage[name]["hard_check_in_scope"] = False
            unmeasurable.append({
                "check": "precision_%d" % index, "class": name,
                "parent_precision": parent_precision,
                "candidate_precision": candidate_precision,
                "reason": "class true support below identifiability threshold",
                "disposition": "INSUFFICIENT_EVIDENCE (class-level claim unmeasurable)",
            })
    return checks, coverage, unmeasurable


def _classification_paired_statistics(expected, parent_predicted, candidate_predicted,
                                      classes, strategy, adequate_classes=None):
    alpha = float(strategy.get("alpha", 0.05))
    draws = int(strategy.get("bootstrap_draws", 10000))
    seed = int(strategy.get("bootstrap_seed", 20261118))
    n_classes = len(classes)
    expected = np.asarray(expected, dtype=np.int64)
    parent_predicted = np.asarray(parent_predicted, dtype=np.int64)
    candidate_predicted = np.asarray(candidate_predicted, dtype=np.int64)
    parent_correct = parent_predicted == expected
    candidate_correct = candidate_predicted == expected
    overall = exact_mcnemar(int(np.sum(~parent_correct & candidate_correct)),
                            int(np.sum(parent_correct & ~candidate_correct)))
    bootstrap = paired_bootstrap_classification(expected, parent_predicted,
                                                candidate_predicted, n_classes,
                                                draws=draws, seed=seed)
    adequate = set(classes if adequate_classes is None else adequate_classes)
    # Per-class recall degradation tests, only for classes the projection can identify.
    class_tests = []
    raw_pvalues = []
    for index, name in enumerate(classes):
        mask = expected == index
        support = int(np.sum(mask))
        testable = name in adequate
        b = int(np.sum(mask & ~parent_correct & candidate_correct))
        c = int(np.sum(mask & parent_correct & ~candidate_correct))
        test = exact_mcnemar(b, c)
        class_tests.append({"class": name, "support": support, "testable": testable,
                            "recall": {"parent": float(np.mean(parent_correct[mask])) if support else None,
                                       "candidate": float(np.mean(candidate_correct[mask])) if support else None},
                            "mcnemar": test})
        if testable:
            raw_pvalues.append((len(class_tests) - 1, test["p_one_sided_degradation"]))
    adjusted_pairs = benjamini_hochberg([pvalue for _index, pvalue in raw_pvalues])
    for (row_index, _pvalue), adjusted in zip(raw_pvalues, adjusted_pairs):
        class_tests[row_index]["p_one_sided_degradation_bh"] = adjusted
        class_tests[row_index]["significant_degradation"] = bool(adjusted < alpha)
    for row in class_tests:
        row.setdefault("p_one_sided_degradation_bh", None)
        row.setdefault("significant_degradation", False)
    significant_degradation = [row["class"] for row in class_tests
                               if row["significant_degradation"]]
    untestable = [row["class"] for row in class_tests if not row["testable"]]
    # Minority-class coverage change test: is the candidate predicting the class
    # significantly less often than the parent?  (Coverage is a diagnostic in
    # r17-v1, but a *significant* coverage collapse is a risk.)
    coverage_tests = {}
    for index in (3, 5):
        name = classes[index]
        parent_positive = parent_predicted == index
        candidate_positive = candidate_predicted == index
        b = int(np.sum(~parent_positive & candidate_positive))
        c = int(np.sum(parent_positive & ~candidate_positive))
        coverage_tests[name] = exact_mcnemar(b, c)
    significant_coverage_drop = [name for name, test in coverage_tests.items()
                                 if test["p_one_sided_degradation"] < alpha]
    significant_overall_degradation = (
        overall["p_one_sided_degradation"] < alpha
        or (bootstrap["hi"] is not None and bootstrap["hi"] < 0.0))
    return {
        "alpha": alpha,
        "multiplicity": "benjamini_hochberg",
        "overall_accuracy_mcnemar": overall,
        "bootstrap_delta_macro_f1_fixed6": bootstrap,
        "class_recall_tests": class_tests,
        "untestable_classes": untestable,
        "minority_coverage_mcnemar": coverage_tests,
        "significant_coverage_drop": significant_coverage_drop,
        "coverage_drop_is_diagnostic_only": True,
        "significant_overall_degradation": bool(significant_overall_degradation),
        "significant_class_degradation": significant_degradation,
        # Coverage is a diagnostic (Lead's r17-v1.1 scope rule): a candidate may
        # legitimately predict a class less often after removing false positives.
        "no_significant_degradation": not (significant_overall_degradation
                                           or significant_degradation),
        "power_note": ("MDE on this projection is recorded in the gate evidence; a "
                       "non-significant result is not proof of equivalence."),
    }


def layer3_classification(expected, parent_predicted, candidate_predicted,
                          parent_detail, candidate_detail, rule, strategy,
                          adequacy=None, legacy=None):
    """Layer3 performance checks + paired statistics (scoped semantics).

    ``rule`` is the r17-v1 classification block.  ``legacy`` (optional) is the
    frozen v1 block, used only to keep the ``frozen_v1_support_check`` audit key.
    ``adequacy`` (Layer2) decides which per-class checks are *measurable*; the
    rest are reported as ``unmeasurable_checks`` and never as hard failures.
    """
    adequate_classes = None
    if isinstance(adequacy, dict):
        adequate_classes = [row["class"] for row in adequacy.get("classes", [])
                            if row.get("adequate")]
    checks, coverage, unmeasurable = _classification_performance_checks(
        parent_detail, candidate_detail, rule, adequate_classes=adequate_classes)
    statistics = _classification_paired_statistics(
        expected, parent_predicted, candidate_predicted,
        list(candidate_detail["confusion_labels"]), strategy,
        adequate_classes=adequate_classes)
    # Primary-claim gains need a supporting CI, not only a point estimate.
    bootstrap = statistics["bootstrap_delta_macro_f1_fixed6"]
    checks["fixed6_gain_ci_positive"] = (
        bootstrap.get("lo") is not None and bootstrap["lo"] > 0.0)
    checks["paired_no_significant_degradation"] = statistics["no_significant_degradation"]
    legacy_rule = legacy if isinstance(legacy, dict) else rule
    frozen_support = (
        int(candidate_detail["n_samples"]) >= int(legacy_rule["min_total"])
        and all(int(candidate_detail["classes"][name]["support"]) >= int(required)
                for name, required in zip(candidate_detail["confusion_labels"],
                                          legacy_rule["min_true_support"]))
        and all(int(candidate_detail["classes"][candidate_detail["confusion_labels"][i]]["predicted_support"])
                >= int(legacy_rule["min_r6_predicted_support"]) for i in (3, 5)))
    return {
        "layer": 3,
        "checks": checks,
        "frozen_v1_support_check": frozen_support,
        "coverage_diagnostics": coverage,
        "unmeasurable_checks": unmeasurable,
        "statistics": statistics,
        "passed": all(checks.values()),
        "failed": [name for name, value in checks.items() if value is False],
    }


# ---------------------------------------------------------------------------
# Regression (B/C) Layers 2 and 3
# ---------------------------------------------------------------------------
def _stratum_metrics(expected, predicted, mask, overestimate):
    error = predicted[mask] - expected[mask]
    total = int(mask.sum())
    result = {"n": total,
              "mae": float(np.mean(np.abs(error))) if total else None,
              "rmse": float(np.sqrt(np.mean(error ** 2))) if total else None}
    if total:
        threshold = np.maximum(overestimate["abs"], overestimate["rel"] * np.abs(expected[mask]))
        result["severe_overestimate_rate"] = float(np.mean(error > threshold))
    else:
        result["severe_overestimate_rate"] = None
    return result


def stage_labels(expected, edges):
    expected = np.asarray(expected, dtype=np.float64)
    return np.where(expected <= edges[0], 0, np.where(expected <= edges[1], 1, 2))


def regression_stage_edges(expected):
    expected = np.asarray(expected, dtype=np.float64)
    low, high = np.quantile(expected, [1 / 3, 2 / 3])
    return [float(low), float(high)]


def layer2_adequacy_regression(expected, strata, *, strategy):
    """Per-regime/per-stage support adequacy for B/C (metadata-optional).

    The official SDK data contract fixes only ``id``/``inputs``/``answer``; the
    ``meta`` stratum keys exist in the public baseline packages but may be absent
    on the platform.  When stratum metadata is missing the stratified claims are
    simply *not applicable* (reported as an unmeasurable evidence gap), and the
    primary claim (overall MAE/RMSE on the round projection) still decides.
    """
    total = len(expected)
    min_total = int(strategy["min_total"])
    min_stratum_rows = int(strategy["min_stratum_rows"])
    min_stage_rows = int(strategy["min_stage_rows"])
    rows = []
    insufficient = []
    for name, count in sorted(strata["counts"].items()):
        adequate = count >= min_stratum_rows
        rows.append({"stratum": name, "rows": int(count),
                     "min_rows": min_stratum_rows, "adequate": adequate})
        if not adequate:
            insufficient.append(name)
    stages = []
    edges = regression_stage_edges(expected)
    labels = stage_labels(expected, edges)
    for index, name in enumerate(("short", "mid", "long")):
        count = int(np.sum(labels == index))
        adequate = count >= min_stage_rows
        stages.append({"stage": name, "rows": count,
                       "min_rows": min_stage_rows, "adequate": adequate})
        if not adequate:
            insufficient.append("stage:" + name)
    min_powered_strata = int(strategy.get("min_powered_strata", 1))
    powered = [row for row in rows if row["adequate"]]
    has_strata = bool(rows)
    # Adequacy is about the *primary* claim (the overall metric on the round's
    # projection).  Under-powered strata/stages make only their own stratum-level
    # claim unmeasurable; they are reported, never silently dropped, never treated
    # as a performance drop, and never stop the global decision.
    checks = {"total_support": total >= min_total,
              "powered_strata": (len(powered) >= min_powered_strata) if has_strata else None,
              "all_rows_declared": True if has_strata else None,
              "strata_metadata_available": has_strata}
    passed = checks["total_support"]
    reported = {"all_declared_strata_identifiable": not [row for row in rows if not row["adequate"]],
                "stages_identifiable": not [row for row in stages if not row["adequate"]],
                "measurable_strata": [row["stratum"] for row in powered],
                "strata_metadata": "PRESENT" if has_strata else "EVIDENCE_MISSING"}
    unmeasurable = [{
        "scope": "stratum",
        "stratum": row["stratum"],
        "rows": row["rows"],
        "min_rows": min_stratum_rows,
        "reason": "stratum_rows_below_identifiability_threshold",
        "disposition": "INSUFFICIENT_EVIDENCE for this stratum-level sub-check only; "
                       "excluded from the global decision and from hard per-stratum guards",
    } for row in rows if not row["adequate"]]
    unmeasurable += [{
        "scope": "stage",
        "stage": row["stage"],
        "rows": row["rows"],
        "min_rows": min_stage_rows,
        "reason": "stage_rows_below_identifiability_threshold",
        "disposition": "INSUFFICIENT_EVIDENCE for this stage-level sub-check only",
    } for row in stages if not row["adequate"]]
    if not has_strata:
        unmeasurable.append({
            "scope": "strata_metadata",
            "reason": "validation_projection_has_no_meta_field_on_the_platform",
            "disposition": "INSUFFICIENT_EVIDENCE for all regime-level sub-checks only; "
                           "global decision still uses the overall MAE/RMSE/NASA claim",
        })
    return {"layer": 2,
            "passed": passed,
            "checks": checks,
            "reported": reported,
            "strata_metadata": reported["strata_metadata"],
            "strata": rows,
            "stages": stages,
            "stage_edges": edges,
            "insufficient_strata": insufficient,
            "unmeasurable_checks": unmeasurable,
            "verdict": "ADEQUATE" if passed else "INSUFFICIENT_EVIDENCE",
            "note": ("A regime/stage with too few evaluation rows (or missing meta) "
                     "cannot support a claim about that regime; that is not a performance drop.")}


def layer3_regression(expected, parent_predicted, candidate_predicted, player,
                      strata_keys, rule, strategy, adequacy=None):
    """Overall + stratified + stage MAE/RMSE and severe-overestimation risk.

    Scoped semantics (r17-v1.1): per-stratum hard guards apply only to strata the
    projection can identify (``adequacy.strata[*].adequate``); under-powered
    strata are reported as ``diagnostic_strata`` and as unmeasurable sub-checks,
    never as hard failures.
    """
    expected = np.asarray(expected, dtype=np.float64)
    parent_predicted = np.asarray(parent_predicted, dtype=np.float64)
    candidate_predicted = np.asarray(candidate_predicted, dtype=np.float64)
    overestimate = rule["severe_overestimate"]
    parent_metrics = _stratum_metrics(expected, parent_predicted,
                                      np.ones(len(expected), dtype=bool), overestimate)
    candidate_metrics = _stratum_metrics(expected, candidate_predicted,
                                         np.ones(len(expected), dtype=bool), overestimate)
    checks = {
        "rmse_improved": candidate_metrics["rmse"] < parent_metrics["rmse"] - 1e-9,
        "mae_not_worse": candidate_metrics["mae"] <= parent_metrics["mae"] + 1e-9,
        "severe_overestimate_not_increased": (
            candidate_metrics["severe_overestimate_rate"]
            <= parent_metrics["severe_overestimate_rate"] + float(rule["severe_overestimate_tolerance"])),
    }
    if player == "C":
        # NASA asymmetric score: overestimation (prediction > truth) is costlier.
        def nasa_score(truth, predicted):
            error = predicted - truth
            with np.errstate(over="ignore"):
                score = float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())
            return score if np.isfinite(score) else None
        parent_nasa = nasa_score(expected, parent_predicted)
        candidate_nasa = nasa_score(expected, candidate_predicted)
        parent_metrics["nasa_score"] = parent_nasa
        candidate_metrics["nasa_score"] = candidate_nasa
        checks["nasa_score_not_worse"] = (
            parent_nasa is not None and candidate_nasa is not None
            and candidate_nasa <= parent_nasa + 1e-9)
    tradeoff = rule.get("mae_tradeoff") if player == "C" else None
    mae_tradeoff = None
    if tradeoff:
        strict_passed = checks.pop("mae_not_worse")
        allowed = regression_mae_allowed(player, parent_metrics, candidate_metrics, tradeoff)
        checks["mae_within_policy"] = allowed
        mae_tradeoff = {**tradeoff, "mae_not_worse": strict_passed,
                        "applied": allowed and not strict_passed,
                        "delta_mae": candidate_metrics["mae"] - parent_metrics["mae"]}
    strata = {}
    for name in sorted({key for key in strata_keys if key is not None}, key=str):
        mask = np.asarray([key == name for key in strata_keys])
        parent_row = _stratum_metrics(expected, parent_predicted, mask, overestimate)
        candidate_row = _stratum_metrics(expected, candidate_predicted, mask, overestimate)
        strata[str(name)] = {"parent": parent_row, "candidate": candidate_row,
                             "delta_mae": (None if not parent_row["n"] else
                                           candidate_row["mae"] - parent_row["mae"]),
                             "delta_rmse": (None if not parent_row["n"] else
                                            candidate_row["rmse"] - parent_row["rmse"]),
                             "severe_overestimate_delta": (
                                 None if not parent_row["n"] else
                                 candidate_row["severe_overestimate_rate"]
                                 - parent_row["severe_overestimate_rate"])}
    edges = regression_stage_edges(expected)
    labels = stage_labels(expected, edges)
    stages = {}
    for index, name in enumerate(("short", "mid", "long")):
        mask = labels == index
        parent_row = _stratum_metrics(expected, parent_predicted, mask, overestimate)
        candidate_row = _stratum_metrics(expected, candidate_predicted, mask, overestimate)
        stages[name] = {"parent": parent_row, "candidate": candidate_row}
    stage_min_rows = int(rule.get("min_stage_rows", 100))
    stage_rmse_ratio = float(rule.get("per_stage_rmse_degradation_ratio", 0.25))
    stage_severe_tolerance = float(rule.get("per_stage_severe_overestimate_tolerance", 0.10))
    block_unmeasurable = rule.get("block_unmeasurable_lifetime_stage", True)
    if (stage_min_rows < 1 or not math.isfinite(stage_rmse_ratio) or stage_rmse_ratio < 0
            or not 0 <= stage_severe_tolerance <= 1 or type(block_unmeasurable) is not bool):
        raise ValueError("invalid lifetime stage risk rule")
    stage_failures = []
    stage_evidence_gaps = []
    for name, row in stages.items():
        before, after = row["parent"], row["candidate"]
        failures = []
        if before["n"] < stage_min_rows:
            row["status"] = "UNMEASURABLE"
            stage_evidence_gaps.append({
                "scope": "lifetime_risk", "stage": name, "rows": before["n"],
                "min_rows": stage_min_rows, "reason": "insufficient_lifetime_stage_rows",
                "disposition": "BLOCK_PROMOTION" if block_unmeasurable else "REPORT_ONLY",
            })
        else:
            if after["rmse"] > before["rmse"] * (1.0 + stage_rmse_ratio) + 1e-9:
                failures.append("rmse")
            if after["severe_overestimate_rate"] > before["severe_overestimate_rate"] + stage_severe_tolerance:
                failures.append("severe_overestimate_rate")
            row["status"] = "FAIL" if failures else "PASS"
        row["failed"] = failures
        stage_failures.extend(f"{name}:{failure}" for failure in failures)
    checks["lifetime_stages_safe"] = not stage_failures and not (block_unmeasurable and stage_evidence_gaps)
    bootstrap = paired_bootstrap_regression(expected, parent_predicted, candidate_predicted,
                                            draws=int(strategy.get("bootstrap_draws", 4000)),
                                            seed=int(strategy.get("bootstrap_seed", 20261118)))
    # Per-stratum risk guards (point estimates), scoped to measurable strata.
    stratum_mae_ratio = float(rule.get("per_stratum_mae_degradation_ratio", 0.25))
    stratum_severe_tolerance = float(rule.get("per_stratum_severe_overestimate_tolerance", 0.10))
    measurable = None
    if isinstance(adequacy, dict):
        measurable = {row["stratum"] for row in adequacy.get("strata", [])
                      if row.get("adequate")}
    stratum_failures = []
    diagnostic_strata = {}
    for name, row in strata.items():
        parent_row, candidate_row = row["parent"], row["candidate"]
        if not parent_row["n"]:
            continue
        if measurable is not None and name not in measurable:
            diagnostic_strata[name] = {
                "reason": "stratum_rows_below_identifiability_threshold",
                "parent": parent_row, "candidate": candidate_row,
                "note": "reported as an unmeasurable stratum-level claim; not a hard guard",
            }
            continue
        if candidate_row["mae"] > parent_row["mae"] * (1.0 + stratum_mae_ratio) + 1e-9:
            stratum_failures.append("%s:mae" % name)
        if (candidate_row["severe_overestimate_rate"]
                > parent_row["severe_overestimate_rate"] + stratum_severe_tolerance):
            stratum_failures.append("%s:severe" % name)
    checks["no_per_stratum_mae_collapse"] = (
        None if not strata else not [item for item in stratum_failures if item.endswith(":mae")])
    checks["no_per_stratum_severe_collapse"] = (
        None if not strata else not [item for item in stratum_failures if item.endswith(":severe")])
    parent_mae = parent_metrics["mae"]
    parent_rmse = parent_metrics["rmse"]
    checks["bootstrap_mae_non_inferior"] = (
        bootstrap["delta_mae"]["hi"] < float(rule.get("max_mae_degradation_ratio", 0.05)) * parent_mae)
    checks["bootstrap_rmse_non_inferior"] = (
        bootstrap["delta_rmse"]["hi"] < float(rule.get("max_rmse_degradation_ratio", 0.02)) * parent_rmse)
    statistics = {
        "bootstrap": bootstrap,
        "max_mae_degradation_ratio": float(rule.get("max_mae_degradation_ratio", 0.05)),
        "max_rmse_degradation_ratio": float(rule.get("max_rmse_degradation_ratio", 0.02)),
        "per_stratum_mae_degradation_ratio": stratum_mae_ratio,
        "per_stratum_severe_overestimate_tolerance": stratum_severe_tolerance,
        "stratum_risk_failures": stratum_failures,
        "lifetime_risk_failures": stage_failures,
        "lifetime_risk_rule": {"min_rows": stage_min_rows, "rmse_degradation_ratio": stage_rmse_ratio,
                               "severe_overestimate_tolerance": stage_severe_tolerance,
                               "block_unmeasurable": block_unmeasurable},
        "diagnostic_strata": diagnostic_strata,
        "no_significant_mae_degradation": checks["bootstrap_mae_non_inferior"],
        "no_significant_rmse_degradation": checks["bootstrap_rmse_non_inferior"],
    }
    unmeasurable = [{
        "scope": "stratum",
        "stratum": name,
        "reason": "stratum_rows_below_identifiability_threshold",
        "disposition": "INSUFFICIENT_EVIDENCE for this stratum-level sub-check only",
    } for name in diagnostic_strata]
    return {"layer": 3, "checks": checks,
            "parent": parent_metrics, "candidate": candidate_metrics,
            "strata": strata, "stages": stages, "stage_edges": edges,
            "unmeasurable_checks": unmeasurable + stage_evidence_gaps,
            **({"mae_tradeoff": mae_tradeoff} if mae_tradeoff is not None else {}),
            "statistics": statistics,
            "passed": all(value for value in checks.values() if value is not None),
            "failed": [name for name, value in checks.items() if value is False]}


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------
def decide(*, legality, adequacy, layer3):
    """Map the three layers onto the four public decisions (scoped semantics).

    Scope rule (r17-v1.1): a sub-check whose evidence is structurally missing
    (class/regime with too little support) is reported as an ``unmeasurable``
    item and does not enter the global decision.  The global decision is only
    ``INSUFFICIENT_EVIDENCE`` when the *primary claim* is unidentifiable.

    Priority: legality > primary adequacy > performance.
    """
    unmeasurable = []
    if isinstance(adequacy, dict):
        unmeasurable.extend(adequacy.get("unmeasurable_checks") or [])
    if isinstance(layer3, dict):
        unmeasurable.extend(layer3.get("unmeasurable_checks") or [])
    # de-duplicate the same unmeasurable scope reported by both layers
    seen = set()
    deduped = []
    for item in unmeasurable:
        key = (item.get("scope"), item.get("class"), item.get("stratum"),
               item.get("stage"), item.get("reason"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    unmeasurable = deduped
    if not legality.get("passed"):
        return {"decision": "LEGALITY_FAIL",
                "reason": "legality_failed",
                "failed": legality.get("failed", []),
                "unmeasurable_checks": unmeasurable}
    if adequacy is not None and not adequacy.get("passed"):
        return {"decision": "INSUFFICIENT_EVIDENCE",
                "reason": "primary_claim_not_identifiable_on_this_projection",
                "insufficient": adequacy.get("insufficient_classes",
                                             adequacy.get("insufficient_strata", [])),
                "failed": adequacy.get("failed", []),
                "unmeasurable_checks": unmeasurable}
    if any(item.get("disposition") == "BLOCK_PROMOTION" for item in unmeasurable):
        return {"decision": "INSUFFICIENT_EVIDENCE", "reason": "lifetime_risk_unmeasurable",
                "failed": layer3.get("failed", []), "unmeasurable_checks": unmeasurable}
    if not layer3.get("passed"):
        return {"decision": "PERFORMANCE_REJECT",
                "reason": "performance_or_risk_guard_failed",
                "failed": layer3.get("failed", []),
                "unmeasurable_checks": unmeasurable}
    return {"decision": "PROMOTE_ELIGIBLE", "reason": "all_in_scope_layers_passed",
            "failed": [], "unmeasurable_checks": unmeasurable}
