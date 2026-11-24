"""R25 deterministic training policy: frozen recipe defaults, rule-gated TRAIN/WAIT.

The R25 policy has three strictly separated pieces:

* ``DEFAULT_ARMS`` - the frozen per-dataset continuation recipe used by the
  submitted Harness when no experimental arm is injected.  These are numbers /
  sampling modes only; the parent checkpoint, Adam state, normalization and
  prediction interface are never changed.
* ``rule_recommendation`` - an explainable deterministic rule that replaces the
  model call on the WAIT/TRAIN boundary.  It returns the same five-field answer
  the production ``training_strategy.strategy_response`` validates, so the
  existing legality/gate/promotion chain is untouched.  Qwen is *not* used here.
* ``resolve_arm`` - the single place where an experiment arm or the frozen
  default is chosen.  An explicitly injected ``CONTEST_R19_ARM_*`` always wins,
  which keeps every frozen R24 arm reproducible.

Everything is a pure function of already-authorized round inputs; no validation
or terminal label is read for a decision.
"""
import json
import os
from pathlib import Path

import training_strategy

ROOT = Path(__file__).resolve().parent
MODE_ENV = "CONTEST_R25_MODE"
MODES = ("off", "fixed", "rule")
# Frozen defaults used by the submitted Harness (no experimental env injected).
# Selected by the paired R25 ten-round ablations against the frozen R24 E0/E1/E2
# anchors; the value here is recorded in every decision as ``r25_default_arm``.
DEFAULT_ARMS = {"A": "r25_a_hist_limited", "B": "r25_b_rul_stratified", "C": "r25_c_ep5"}
# Frozen recipe menu for the rule-gated arm.  The first entry is the default;
# a later entry may only be selected through ``select_recipe``'s explainable
# fallback rule, never by an external model.  Every entry is a frozen arm with
# its own measured R25/R26 ablation result.
RULE_RECIPE_MENUS = {
    "A": ["r25_a_hist_limited", "r25_a_quota_mild"],
    # R26: after two gainless ep5 rounds the rule may try the R25-measured ep2
    # budget (phase budget) instead of a weaker recipe; both were ten-round tested.
    "B": ["r25_b_rul_stratified", "r25_b_matched_r2"],
    "C": ["r25_c_ep5", "r25_c_ep2"],
}
RULE_VERSION = "r25-rule-v1"
IMPROVEMENT_EPSILON = 1e-9


def mode():
    """Read the R25 policy switch once, strictly."""
    raw = os.environ.get(MODE_ENV)
    value = "off" if raw is None else raw
    if value not in MODES:
        raise ValueError("unknown R25 mode: %s" % value)
    return {"r25_mode": value, "r25_mode_source": "default" if raw is None else "env"}


def resolve_arm(dataset, injected_arm):
    """Return the effective continuation arm and where it came from."""
    r25 = mode()
    if injected_arm is not None:
        return {"arm": injected_arm, "source": "injected_r19_arm", "r25_applied": False, **r25}
    if r25["r25_mode"] == "off":
        return {"arm": None, "source": "legacy_default", "r25_applied": False, **r25}
    return {"arm": DEFAULT_ARMS[dataset], "source": "r25_default", "r25_applied": True, **r25}


def _score(entry, role, primary):
    block = entry.get(role) if isinstance(entry, dict) else None
    if not isinstance(block, dict):
        return None
    value = block.get(primary)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def improved(entry, primary):
    """True when the completed round's candidate beat its own parent on ``primary``."""
    parent = _score(entry, "public_parent", primary)
    candidate = _score(entry, "public_candidate", primary)
    if parent is None or candidate is None:
        return None
    delta = candidate - parent if primary == "macro_f1" else parent - candidate
    return delta > IMPROVEMENT_EPSILON


def select_recipe(dataset, recent_outcomes):
    """Explainable recipe choice from this task's own completed-round evidence.

    The default is used until two consecutive attempts of it failed to improve
    the primary metric and were not promoted; the frozen fallback is used for at
    most one attempt, after which the default is retried.  No other arm's result
    and no external model output can enter this function.
    """
    menu = RULE_RECIPE_MENUS[dataset]
    if len(menu) == 1:
        return menu[0], {"reason": "only_registered_recipe", "menu": menu, "attempts": {}}
    primary = "macro_f1" if dataset == "A" else "rmse"
    attempts = {name: {"trained": 0, "improved": 0, "promoted": 0, "streak_fail": 0}
                for name in menu}
    recent = []
    default_streak = 0
    fallback_used_recently = False
    for entry in recent_outcomes or ():
        recipe = entry.get("recipe") if isinstance(entry, dict) else None
        if recipe not in attempts:
            continue
        row = attempts[recipe]
        row["trained"] += 1
        gain = improved(entry, primary)
        if gain:
            row["improved"] += 1
            row["streak_fail"] = 0
        else:
            row["streak_fail"] += 1
        if entry.get("promoted"):
            row["promoted"] += 1
        recent.append({"round": entry.get("round"), "recipe": recipe,
                       "improved": bool(gain), "promoted": bool(entry.get("promoted"))})
    for entry in reversed(recent):
        if entry["recipe"] == menu[0] and not entry["improved"] and not entry["promoted"]:
            default_streak += 1
        else:
            break
    for entry in recent[-1:]:
        fallback_used_recently = entry["recipe"] == (menu[1] if len(menu) > 1 else None)
    chosen = menu[0]
    reason = "default_recipe"
    if default_streak >= 2 and not fallback_used_recently:
        chosen = menu[1]
        reason = "default_failed_twice_without_promotion"
    return chosen, {"reason": reason, "menu": menu, "attempts": attempts, "recent": recent,
                    "default_failed_streak": default_streak,
                    "fallback_used_recently": fallback_used_recently}


def _wait_number(entry):
    try:
        return int(entry.get("round"))
    except (TypeError, ValueError):
        return None


def rule_decision(dataset, round_index, evidence, allowed, recent_outcomes, *,
                  learning_rate, allowed_recipes):
    """Deterministic WAIT/TRAIN decision + explainable reason (no model call)."""
    comparison = evidence.get("comparison") or {}
    coverage = evidence.get("fit_coverage") or {}
    observations = list(recent_outcomes or ())
    primary = "macro_f1" if dataset == "A" else "rmse"
    new_rows = coverage.get("new_rows")
    last = observations[-1] if observations else None
    last_gain = improved(last, primary) if last else None
    last_promoted = bool(last.get("promoted")) if last else False
    last_action = (last or {}).get("training_action")
    identical = comparison.get("identical_projection")

    if last is None:
        action, code = "TRAIN", "first_round_authorized_fit"
        reason = "首轮按固定配方从平台父检查点续训，训练后仍须通过公开验证与风险门控。"
    elif identical is True and last_action == "TRAIN" and not last_gain and not last_promoted:
        action, code = "WAIT", "duplicate_ineffective_training"
        reason = "父检查点、训练投影和验证投影与上轮相同且上轮续训无收益，不重复无效训练。"
    elif new_rows == 0 and len(observations) >= 2:
        failures = [improved(entry, primary) for entry in observations[-2:]]
        if not any(failures) and not any(entry.get("promoted") for entry in observations[-2:]):
            action, code = "WAIT", "two_gainless_rounds_without_new_fit"
            reason = "最近两轮均未改善主指标且本轮没有新增授权 FIT，等待新数据或新证据。"
        else:
            action, code = "TRAIN", "authorized_continuation"
            reason = "本轮无新增 FIT，但最近轮次仍有收益/晋升记录，继续低成本续训并接受门控。"
    elif isinstance(new_rows, int) and new_rows > 0:
        action, code = "TRAIN", "new_authorized_fit"
        reason = f"本轮新增 {new_rows} 条授权 FIT，即使公开验证漂移信号不明显也重新触发续训。"
    elif any(entry in ("MIXED_SHIFT", "FEATURE_SHIFT", "LABEL_SHIFT", "PERFORMANCE_DROP")
             for entry in allowed):
        action, code = "TRAIN", "public_drift_signal"
        reason = "公开证据显示漂移或性能下降，尝试续训并由既有门控决定是否采用候选。"
    elif last_gain:
        action, code = "TRAIN", "parent_changed_by_promotion"
        reason = "上轮候选已晋升、父检查点已变化，继续从新的父模型低成本续训。"
    else:
        action, code = "WAIT", "no_new_evidence"
        reason = "没有新增授权数据、没有漂移信号且上轮无收益，本轮等待。"
    last_round_age = None
    if last is not None and _wait_number(last) is not None:
        last_round_age = round_index - _wait_number(last)
    reason_code = {
        "version": RULE_VERSION, "code": code, "action": action,
        "primary_metric": primary, "new_fit_rows": new_rows,
        "identical_projection": identical, "last_gain": last_gain,
        "last_promoted": last_promoted, "last_action": last_action,
        "last_round_age": last_round_age,
        "evidence_used": sorted({key for key in (evidence or {}) if isinstance(key, str)}),
    }
    return action, reason, reason_code


def _drift_for(allowed, evidence):
    if evidence.get("features", {}).get("signal") and evidence.get("labels", {}).get("signal"):
        preference = "MIXED_SHIFT"
    elif evidence.get("performance", {}).get("relative_deterioration") is not None:
        preference = "PERFORMANCE_DROP"
    elif evidence.get("features", {}).get("signal"):
        preference = "FEATURE_SHIFT"
    elif evidence.get("labels", {}).get("signal"):
        preference = "LABEL_SHIFT"
    else:
        preference = "NO_CLEAR_SHIFT"
    if preference in allowed:
        return preference
    return allowed[-1] if allowed else "INSUFFICIENT_EVIDENCE"


def rule_recommendation(rnd, parent_path, previous, learning_rate, *, recent_outcomes=(),
                        fit_summary=None, allowed_recipes=None, parent_model=None, validation=None):
    """Same return shape as ``training_strategy.recommend_training`` (no model call)."""
    evidence, allowed, snapshot, seed = training_strategy.public_evidence(
        rnd, parent_path, previous, **({"parent_model": parent_model, "validation": validation}
                                      if parent_model is not None or validation is not None else {}))
    if recent_outcomes:
        evidence["history"] = {"observations": list(recent_outcomes), "paired_counterfactual": False}
    if fit_summary is not None:
        evidence["fit_coverage"] = fit_summary
    dataset = rnd.dataset_key
    menu = list(allowed_recipes or RULE_RECIPE_MENUS[dataset])
    action, reason, reason_code = rule_decision(
        dataset, rnd.round_index, evidence, allowed, recent_outcomes,
        learning_rate=learning_rate, allowed_recipes=menu)
    recipe, recipe_reason = select_recipe(dataset, recent_outcomes)
    if recipe not in menu:
        recipe, recipe_reason = menu[0], {**recipe_reason, "reason": "selected_recipe_not_in_menu"}
    drift = _drift_for(allowed, evidence)
    required = sorted(training_strategy.DRIFT_TYPES[drift])
    answer = {
        "drift_type": drift,
        "evidence_ids": required,
        "comparisons": {
            "WAIT": "保留当前父产物，不产生训练与候选成本。" if action == "WAIT"
            else "保留父产物会错过本轮已获准的更新机会。",
            "TRAIN": "从合法父检查点按冻结配方续训，候选仍须通过公开验证与风险门控。" if action == "TRAIN"
            else "当前证据不支持再训练，重复相同投影只会产生无效候选。",
        },
        "action": action,
        "reason": reason,
    }
    validated, error = training_strategy.strategy_response(
        json.dumps(answer, ensure_ascii=False), evidence, allowed)
    if error is not None or validated != answer:
        raise ValueError("R25 rule answer rejected by the production validator: %s" % error)
    call_id = "local-r25-rule-%s-r%02d" % (dataset, rnd.round_index)
    receipt = {"call_id": call_id, "model_call_id": call_id,
               "backend": "LOCAL_DETERMINISTIC_RULE_R25",
               "output_tokens": 0, "finish_reason": "local",
               "fields": {"hypothesis_intent": "pre_registered_plan_recalled_locally",
                          "change_summary": "derived_from_real_round_record",
                          "selection_rationale": "rule_reason_code_attached"}}
    decision = {**answer, "origin": "deterministic_rule_r25", "evidence": evidence,
                "rule": reason_code, "r25_recipe": recipe, "r25_recipe_reason": recipe_reason,
                "r25_default_arm": DEFAULT_ARMS[dataset], "receipt": receipt}
    return decision, snapshot, seed
