"""On-demand continuation: verify the parent first, then decide whether to train.

``CONTEST_ON_DEMAND`` (default ``off``) merges the three independently verified
R29 experiments (A/B "prior normal rejection", C "stable parent") into one
production switch.  The round no longer trains unconditionally: it scores the
current parent on this round's own public validation projection and skips the
continuation only when the *exact same* continuation was already measured by
this submission and that measurement still holds.

Two policy families, both deterministic and record-driven (never keyed on the
round number):

``prior_normal_rejection`` (A, B)
    Skip only when the latest candidate-producing round
    * trained from this same complete parent artifact (files + checkpoint sha),
    * used the identical FIT projection, validation projection and effective
      recipe (including whether the R27 auxiliary model was enabled),
    * produced a candidate that the deterministic guard rejected for a measured
      performance reason (never for insufficient evidence),
    * and the rounds after it were clean WAITs, and
    * the current parent still measures the same or better on the same public
      validation projection (A also compares every class recall) with no drift
      signal.
    A parent change, a recipe change, an abnormal previous round, new data or a
    worse score all fall back to training.

``stable_parent`` (C)
    Reproduces the verified R29 C strategy: skip when the previous completed
    round selected the current parent, used the identical FIT and validation
    projections and recipe, and the parent's own measured public metrics have
    not degraded.

Only pure functions live here; the caller supplies the drift snapshot, the
prior decision records, the lineage inheritance result and the parent evidence.
Nothing in this module calls the host, trains a model or writes a file.
"""
import math
import os

ENV = "CONTEST_ON_DEMAND"
TRUE_VALUES = ("1", "on", "true", "yes")
FALSE_VALUES = ("0", "off", "false", "no")
#: Which pre-training rule each task uses (see the module docstring).
POLICIES = {"A": "prior_normal_rejection", "B": "prior_normal_rejection",
            "C": "stable_parent"}
#: Metrics compared before and after, per task.  A is higher-is-better.
METRICS = {"A": ("macro_f1", "macro_f1_fixed6", "accuracy"),
           "B": ("rmse", "mae", "severe_overestimate_rate"),
           "C": ("rmse", "mae", "nasa_score", "severe_overestimate_rate")}
HIGHER_IS_BETTER = {"A": True, "B": False, "C": False}
#: Deterministic-gate rejection reasons that mean "a real candidate was measured
#: and performed worse".  Evidence-insufficiency and legality failures are
#: deliberately excluded: they do not prove that another attempt is useless.
NORMAL_REJECTION = {
    "A": frozenset({"public_guard_rejected", "gas_performance_risk",
                    "gas_key_class_risk"}),
    "B": frozenset({"public_guard_rejected", "regression_performance_risk",
                    "per_device_degradation"}),
    "C": frozenset({"public_guard_rejected", "regression_performance_risk",
                    "per_device_degradation"}),
}
WAIT_REASONS = {"A": "stable_parent_prior_normal_rejection",
                "B": "stable_parent_prior_normal_rejection",
                "C": "stable_parent_unchanged_data"}
WAIT_TEXT = {
    "A": "父模型的公开 Macro-F1、准确率和各类召回稳定。同一父模型按相同数据与配方训练过，"
         "候选已被门控按实测性能正常拒绝。",
    "B": "父模型的公开 RMSE、MAE 与严重高估率稳定。同一父模型按相同数据与配方训练过，"
         "候选已被门控按实测性能正常拒绝。",
    "C": "父模型已在相同的训练集与验证集上测量，公开指标稳定且没有新增可用数据。",
}
TOLERANCE = 1e-10


def switch():
    """Read ``CONTEST_ON_DEMAND`` once, strictly, and echo its effective value."""
    raw = os.environ.get(ENV)
    if raw is None:
        return {"on_demand": False, "on_demand_source": "default", "on_demand_raw": None}
    text = str(raw).strip().lower()
    if text in TRUE_VALUES:
        value = True
    elif text in FALSE_VALUES:
        value = False
    else:
        raise ValueError("unknown on-demand switch value")
    return {"on_demand": value, "on_demand_source": "env", "on_demand_raw": str(raw)}


def policy_for(dataset):
    return POLICIES.get(dataset, "prior_normal_rejection")


def plan(dataset, policy, r25, arm, history_plan):
    """Decide whether this round may skip training; never decides the action."""
    state = switch()
    result = {**state, "on_demand_policy": policy_for(dataset)}
    if not result["on_demand"]:
        return {**result, "applicable": False, "reason": "switch_off"}
    checks = ((policy.get("training_policy") == "legacy", "training_policy_not_legacy"),
              (policy.get("r25_mode") == "fixed", "r25_mode_not_fixed"),
              (bool(r25.get("r25_applied")), "continuation_arm_not_frozen_default"),
              (arm not in (None, "static"), "no_frozen_continuation_arm"),
              (history_plan is None, "history_replay_active"))
    for passed, reason in checks:
        if not passed:
            return {**result, "applicable": False, "reason": reason}
    return {**result, "applicable": True, "reason": "enabled"}


def recipe_for(dataset, arm, policy, aux_plan=None):
    """Effective continuation recipe of this round, used as the skip key.

    A different arm, sampling/epoch budget, gas recipe, R25 mode, training-step
    preset, history mode or auxiliary-model plan all change the fingerprint, so
    a changed recipe always re-trains.
    """
    from baselines.train import continuation_options
    policy = policy or {}
    result = {"arm": arm, "options": dict(continuation_options(dataset, arm)),
              "final_validation_only": True,
              "gas_recipe": policy.get("gas_recipe"),
              "r25_mode": policy.get("r25_mode"),
              "training_steps": policy.get("training_steps"),
              "history": policy.get("gas_history")}
    if isinstance(aux_plan, dict):
        result.update({"r27_mode": aux_plan.get("r27_mode"),
                       "aux_enabled": bool(aux_plan.get("enabled")),
                       "aux_family": aux_plan.get("family"),
                       "aux_space": aux_plan.get("blend_space")})
    return result


def severe_overestimate_rate(dataset, model, validation, *, rule=None):
    """The B/C gate's severe-overestimate rate for one model, or ``None``."""
    import numpy as np

    import trial2_policy
    try:
        rule = trial2_policy.load_rule() if rule is None else rule
        bounds = trial2_policy.regression_rule_for(dataset, rule)["severe_overestimate"]
        predicted = np.asarray(model.predict(validation["x"]), dtype=np.float64).reshape(-1)
        expected = np.asarray(validation["y"], dtype=np.float64).reshape(-1)
        if not len(expected) or predicted.shape != expected.shape:
            return None
        threshold = np.maximum(bounds["abs"], bounds["rel"] * np.abs(expected))
        return float(np.mean(predicted - expected > threshold))
    except (KeyError, TypeError, ValueError, OSError, IndexError):
        return None


def parent_evidence(dataset, model, validation, *, rule=None):
    """Score the current parent before any training decision is made.

    Returns ``(metrics, classes)``.  ``metrics`` is the public summary used by
    the comparison plus the B/C severe-overestimate rate; ``classes`` is the
    per-class detail for A (``None`` for B/C).
    """
    from baselines.train import classification_detail, metrics
    from round_decision import summary_metrics
    scores = summary_metrics(metrics(model, validation))
    detail = None
    if dataset == "A":
        detail = classification_detail(model, validation).get("classes")
    elif dataset in ("B", "C"):
        rate = severe_overestimate_rate(dataset, model, validation, rule=rule)
        if rate is not None:
            scores["severe_overestimate_rate"] = rate
    return scores, detail


def wait_prompt(dataset, assessment):
    """Short, factual WAIT prompt; the round's real call id is kept for finish."""
    reference = assessment.get("reference_round")
    return ("本轮先复评当前父模型，再决定是否续训。%s 相同组合的最近一次测量在第 %s 轮，"
            "原因是 %s。请确认保留父模型。只回复一个 JSON 对象 {\"action\":\"WAIT\"}，无需解释。"
            % (WAIT_TEXT[dataset], reference, assessment.get("reason")))


def _bare(value):
    from lineage import bare_sha256
    return bare_sha256(value)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _equal(left, right):
    return math.isclose(left, right, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def _metrics_available(dataset, metrics):
    if not isinstance(metrics, dict):
        return False
    keys = METRICS[dataset]
    if not all(_number(metrics.get(key)) for key in keys):
        return False
    bounded = keys if dataset == "A" else ("severe_overestimate_rate",)
    return all(float(metrics[key]) <= 1 for key in bounded if key in metrics)


def _degraded(dataset, current, reference):
    """First metric that is measurably worse than the reference, else ``None``."""
    higher = HIGHER_IS_BETTER[dataset]
    for key in METRICS[dataset]:
        before, after = reference[key], current[key]
        worse = after < before if higher else after > before
        if worse and not _equal(after, before):
            return key
    return None


def _class_degraded(current, reference):
    """A's per-class protection: same supports, no recall regression."""
    if not isinstance(current, dict) or not isinstance(reference, dict) or not current:
        return "parent_classes_unavailable"
    if set(current) != set(reference):
        return "class_set_changed"
    for name in sorted(current):
        row, before = current[name], reference[name]
        if not isinstance(row, dict) or not isinstance(before, dict):
            return "class_row_invalid:" + str(name)
        if row.get("support") != before.get("support"):
            return "class_support_changed:" + str(name)
        after, prior = row.get("recall"), before.get("recall")
        if not (_number(after) and _number(prior)) or after > 1 or prior > 1:
            return "class_recall_unavailable:" + str(name)
        if after < prior and not _equal(after, prior):
            return "class_recall_degraded:" + str(name)
    return None


def normal_rejection(dataset, record):
    """True when the record shows a *measured* performance rejection."""
    if not isinstance(record, dict) or not record.get("candidate_artifact_id"):
        return False
    if record.get("selected_artifact_id") != record.get("parent_artifact_id"):
        return False
    experiment = record.get("experiment") or {}
    if experiment.get("training_action") != "TRAIN":
        return False
    if experiment.get("selection_action") != "KEEP":
        return False
    if record.get("deterministic_guard_passed") is not False:
        return False
    if record.get("candidate_guard_reason") not in NORMAL_REJECTION[dataset]:
        return False
    risk = record.get("gas_key_class_risk" if dataset == "A" else "regression_layer_risk")
    if isinstance(risk, dict) and risk.get("decision") not in (None, "PERFORMANCE_REJECT"):
        return False
    return True


def _clean_wait(record, parent_sha256):
    """A round this policy itself skipped, keeping the current parent intact.

    The *process* matters, not only the outcome: a round that fell back to the
    parent after an aborted training attempt, a degraded-history safety wait or
    an unreadable assessment also ends with "parent retained", but it is not
    evidence that another identical continuation is useless.  Only a round whose
    own on-demand assessment decided WAIT (and that had no training attempt)
    qualifies.
    """
    if not isinstance(record, dict) or not record.get("wait_no_candidate"):
        return False
    if record.get("candidate_artifact_id") is not None:
        return False
    experiment = record.get("experiment") or {}
    if experiment.get("training_action") != "WAIT" or experiment.get("training_attempt"):
        return False
    if record.get("selected_artifact_id") != record.get("parent_artifact_id"):
        return False
    if _bare(record.get("parent_checkpoint_sha256")) != parent_sha256:
        return False
    return _assessment(record).get("action") == "WAIT"


def _wait_problem(record, parent_sha256):
    """Why a no-candidate round must not authorize another skip (None when clean)."""
    if _clean_wait(record, parent_sha256):
        return None
    experiment = (record or {}).get("experiment") or {}
    if experiment.get("training_action") == "TRAIN_ABORTED" or experiment.get("training_attempt"):
        return "previous_round_training_aborted"
    return "previous_round_not_clean_wait"


def _assessment(record):
    assessment = record.get("on_demand")
    return assessment if isinstance(assessment, dict) and assessment else {}


def _rejection_reference(dataset, records, parent_sha256, parent_files):
    """A/B: the latest candidate-producing round, if it is a usable rejection."""
    numbers = [index for index, record in enumerate(records)
               if record.get("candidate_artifact_id")]
    if not numbers:
        return None, "no_prior_training_record"
    index = numbers[-1]
    reference = records[index]
    for record in records[index + 1:]:
        problem = _wait_problem(record, parent_sha256)
        if problem is not None:
            return None, problem
    if not normal_rejection(dataset, reference):
        return None, "no_prior_normal_rejection"
    if _bare(reference.get("parent_checkpoint_sha256")) != parent_sha256:
        return None, "parent_changed"
    assessment = _assessment(reference)
    if not assessment:
        return None, "reference_assessment_missing"
    if assessment.get("parent_files") != parent_files:
        return None, "parent_changed"
    return ({"record": reference, "trained_record": reference, "promoted": False,
             "metrics": assessment.get("parent_metrics") or {},
             "classes": assessment.get("parent_classes"),
             "fit": assessment.get("fit_sha256"),
             "validation": assessment.get("validation_sha256"),
             "recipe": assessment.get("recipe"),
             "source": "prior_rejection_parent"}), None


def _stable_parent_reference(dataset, records, parent_sha256):
    """C: the measured artifact of the previous round must be the current parent."""
    reference = records[-1]
    promoted = (reference.get("candidate_artifact_id") is not None
                and reference.get("selected_artifact_id") == reference.get("candidate_artifact_id"))
    if not promoted and reference.get("candidate_artifact_id") is None:
        # The previous round kept the parent.  Only this policy's own WAIT (or an
        # unreadable assessment) can be reused; an aborted attempt, a degraded
        # safety wait or any other abnormal fallback must be re-tried instead.
        problem = _wait_problem(reference, parent_sha256)
        if problem is not None:
            return None, problem
    assessment = _assessment(reference)
    if not assessment:
        return None, "reference_assessment_missing"
    if promoted:
        # The current parent is exactly the artifact that round trained.
        if _bare(reference.get("checkpoint_sha256")) != parent_sha256:
            return None, "parent_changed"
        layer = (reference.get("regression_layer_risk") or {}).get("layer3_performance") or {}
        metrics, source = layer.get("candidate"), "previous_promoted_candidate"
    else:
        if _bare(reference.get("parent_checkpoint_sha256")) != parent_sha256:
            return None, "parent_changed"
        metrics = assessment.get("parent_metrics")
        source = "previous_round_parent"
        if not metrics:
            layer = (reference.get("regression_layer_risk") or {}).get("layer3_performance") or {}
            metrics, source = layer.get("parent"), "previous_round_gate_parent"
    # The auxiliary-model evidence belongs to the latest round that actually
    # trained; a WAIT round keeps the parent and produces no aux record.
    trained = next((record for record in reversed(records)
                    if record.get("candidate_artifact_id")), None)
    return ({"record": reference, "trained_record": trained, "promoted": promoted,
             "metrics": metrics or {}, "classes": None,
             "fit": assessment.get("fit_sha256"),
             "validation": assessment.get("validation_sha256"),
             "recipe": assessment.get("recipe"), "source": source}), None


def assess(*, dataset, observation, prior_records, inheritance, fit_sha256,
           validation_sha256, parent_sha256, parent_files, parent_metrics,
           parent_classes, recipe):
    """Decide ``TRAIN`` or ``WAIT`` for this round from records and data only."""
    result = {"action": "TRAIN", "policy": policy_for(dataset),
              "fit_sha256": fit_sha256, "validation_sha256": validation_sha256,
              "parent_sha256": _bare(parent_sha256),
              "parent_files": dict(parent_files or {}),
              "parent_metrics": dict(parent_metrics or {}),
              "parent_classes": parent_classes, "recipe": recipe,
              "reference_round": None, "reference_metrics": {},
              "reference_classes": None, "reference_source": None,
              "reference_promoted": None}

    def verdict(reason, action="TRAIN"):
        return {**result, "action": action, "reason": reason}

    records = [record for record in (prior_records or []) if isinstance(record, dict)]
    if not records:
        return verdict("first_round")
    inheritance = inheritance or {}
    if inheritance.get("status") != "MATCH" or not inheritance.get("optimizer_verified"):
        return verdict("parent_identity_unverified")
    if result["policy"] == "stable_parent":
        reference, problem = _stable_parent_reference(dataset, records, result["parent_sha256"])
    else:
        reference, problem = _rejection_reference(dataset, records, result["parent_sha256"],
                                                  result["parent_files"])
    if problem is not None:
        return verdict(problem)
    result.update({"reference_round": reference["record"].get("round"),
                   "reference_metrics": dict(reference.get("metrics") or {}),
                   "reference_classes": reference.get("classes"),
                   "reference_source": reference.get("source"),
                   "reference_promoted": reference.get("promoted")})
    if (not fit_sha256 or not reference.get("fit")
            or not validation_sha256 or not reference.get("validation")):
        return verdict("public_projection_unverified")
    if fit_sha256 != reference["fit"]:
        return verdict("training_projection_changed")
    if validation_sha256 != reference["validation"]:
        return verdict("validation_projection_changed")
    if recipe != reference.get("recipe"):
        return verdict("effective_recipe_changed")
    if (recipe or {}).get("aux_enabled"):
        # Only a round that actually trained can prove the auxiliary family ran
        # under this plan; a WAIT round keeps the parent and writes no aux record.
        trained_record = reference.get("trained_record") or {}
        r27 = trained_record.get("r27") or {}
        plan_block = r27.get("plan") or {}
        if (not r27 or not plan_block.get("enabled")
                or str(r27.get("reason") or "").startswith("aux_build_failed:")):
            return verdict("previous_aux_training_not_verified")
    current, prior = result["parent_metrics"], result["reference_metrics"]
    if (observation or {}).get("status") != "OBSERVED":
        return verdict("parent_validation_insufficient")
    if not _metrics_available(dataset, current) or not _metrics_available(dataset, prior):
        return verdict("parent_validation_insufficient")
    degraded = _degraded(dataset, current, prior)
    if degraded is None and dataset == "A":
        degraded = _class_degraded(result["parent_classes"], result["reference_classes"])
    if degraded is not None:
        result["degraded"] = degraded
        return verdict("parent_performance_degraded")
    if (observation or {}).get("signals") != ["NO_CLEAR_SHIFT"]:
        return verdict("drift_or_insufficient_comparison")
    return verdict(WAIT_REASONS[dataset], "WAIT")
