"""Build public drift evidence and validate the training decision before fitting."""
import json
import hashlib
import math
import os

from baselines.model import Model
from baselines.data import read_dataset
from baselines.train import metrics
from round_decision import parse_object, receipt_diagnostic, summary_metrics
import numpy as np

MIN_VALIDATION_ROWS = 32
INPUT_MEAN_SHIFT = 0.5
INPUT_HISTOGRAM_SHIFT = 0.20
FEATURE_BINS = (-3.0, -1.0, -.5, 0.0, .5, 1.0, 3.0)
LABEL_SHARE_SHIFT = 0.10
PERFORMANCE_DROP = 0.05
TRAINING_ACTIONS = ("WAIT", "TRAIN")
THINKING_ENV = "CONTEST_STRATEGY_THINKING"
DRIFT_TYPES = {
    "FEATURE_SHIFT": {"features"}, "LABEL_SHIFT": {"labels"},
    "MIXED_SHIFT": {"features", "labels"}, "PERFORMANCE_DROP": {"performance"},
    "NO_CLEAR_SHIFT": {"comparison"}, "INSUFFICIENT_EVIDENCE": {"support"},
}


def strategy_thinking():
    """Parse the analysis-call thinking switch strictly.

    Accepted values are the unset variable (source ``default``, requested
    ``False``), ``"0"`` and ``"1"``. Anything else is a configuration error and
    must fail loudly instead of silently requesting the wrong thinking mode.
    Returns ``(requested, env_raw, source)``.
    """
    raw = os.environ.get(THINKING_ENV)
    if raw is None:
        return False, None, "default"
    if raw not in ("0", "1"):
        raise ValueError(f"{THINKING_ENV} must be 0 or 1")
    return raw == "1", raw, "env"



def feature_histograms(normalized):
    return np.column_stack([
        np.bincount(np.searchsorted(FEATURE_BINS, column, side="right"), minlength=len(FEATURE_BINS) + 1)
        for column in normalized.T
    ])


def feature_evidence(paths, current, previous, comparable):
    if not comparable:
        return {"comparable_normalization": False, "signal": None}
    delta = np.abs(np.subtract(current["feature_means"], previous["feature_means"]))
    top_means = np.argsort(delta, kind="stable")[-3:][::-1]
    result = {"comparable_normalization": True, "signal": bool(delta.max() >= INPUT_MEAN_SHIFT),
              "mean_threshold": INPUT_MEAN_SHIFT,
              "top_normalized_mean_change": [[paths[i], round(float(delta[i]), 4)] for i in top_means]}
    # Older state contains only means. Shapes become comparable after both rounds store bin counts.
    prior_bins = np.asarray(previous.get("feature_bin_counts"))
    current_bins = np.asarray(current["feature_bin_counts"])
    if prior_bins.shape == current_bins.shape:
        difference = (current_bins / current["validation_rows"]) - (prior_bins / previous["validation_rows"])
        distance = np.abs(difference).sum(axis=0) / 2
        top_shapes = np.argsort(distance, kind="stable")[-3:][::-1]
        result.update(shape_threshold=INPUT_HISTOGRAM_SHIFT,
                      top_total_variation=[[paths[i], round(float(distance[i]), 4)] for i in top_shapes],
                      signal=result["signal"] or bool(distance.max() >= INPUT_HISTOGRAM_SHIFT))
    return result


def previous_score(previous, parent_sha, primary):
    parent_sha = parent_sha.removeprefix("sha256:")
    references = (
        ("previous_selected", previous.get("selected_checkpoint_sha256"), previous.get("selected_metrics") or {}),
        ("previous_parent", previous["parent_checkpoint_sha256"], previous["parent_metrics"]),
    )
    for source, digest, scores in references:
        if digest and digest.removeprefix("sha256:") == parent_sha and primary in scores:
            return scores[primary], source
    return None, None


def public_evidence(rnd, parent_path, previous):
    model = Model.load(parent_path)
    task, classes = model.meta["task"], model.meta["classes"]
    validation = read_dataset(rnd.data.validation_path, task, classes, model.meta["paths"])
    normalized = model.normalized(validation["x"])
    feature_means = normalized.mean(axis=0)
    feature_scale = hashlib.sha256(np.asarray([model.mean, model.scale], dtype="<f8").tobytes()).hexdigest()
    target = validation["y"]
    if classes:
        validation_support = np.bincount(target, minlength=len(classes))
        label_summary = (validation_support / len(target)).tolist()
        support = {"validation_by_class": dict(zip(classes, validation_support.tolist()))}
    else:
        label_summary = np.quantile(target, [.1, .5, .9]).tolist()
        support = {"validation_rul_p10_p50_p90": label_summary}
    scores = summary_metrics(metrics(model, validation))
    snapshot = {
        "round": rnd.round_index, "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
        "projection_sha256": validation["sha256"], "validation_rows": len(target),
        "feature_means": feature_means.tolist(), "label_summary": label_summary, "parent_metrics": scores,
        "feature_scale_sha256": feature_scale, "feature_bin_counts": feature_histograms(normalized).tolist(),
        "selected_checkpoint_sha256": rnd.parent.checkpoint_sha256, "selected_metrics": scores,
    }
    evidence = {"support": {**support, "validation_rows": len(target),
                            "current_parent_metrics": scores}}
    allowed = ["INSUFFICIENT_EVIDENCE"]
    if (not previous or min(len(target), previous["validation_rows"]) < MIN_VALIDATION_ROWS
            or len(previous["feature_means"]) != len(feature_means)
            or len(previous["label_summary"]) != len(label_summary)):
        evidence["support"]["temporal_comparison"] = "insufficient_prior_public_projection"
        return evidence, allowed, snapshot, model.meta["seed"]
    evidence["comparison"] = {"previous_round": previous["round"],
                              "identical_projection": previous["projection_sha256"] == validation["sha256"]}
    prior_scale = previous.get("feature_scale_sha256")
    same_normalization = (prior_scale == feature_scale if prior_scale else
                          previous["parent_checkpoint_sha256"] == rnd.parent.checkpoint_sha256)
    evidence["features"] = feature_evidence(model.meta["paths"], snapshot, previous, same_normalization)
    feature_shift = evidence["features"]["signal"]
    label_difference = np.abs(np.subtract(label_summary, previous["label_summary"]))
    label_shift_value = (float(label_difference.sum() / 2) if classes
                         else float(label_difference.max() / model.meta["target_scale"]))
    label_shift = label_shift_value >= LABEL_SHARE_SHIFT
    evidence["labels"] = {"signal": label_shift, "marginal_shift": round(label_shift_value, 4),
                          "threshold": LABEL_SHARE_SHIFT}
    primary = "macro_f1" if classes else "rmse"
    prior_score, previous_source = previous_score(previous, rnd.parent.checkpoint_sha256, primary)
    current_score = scores.get(primary)
    comparable = prior_score is not None and prior_score > 0 and current_score is not None
    deterioration = ((prior_score - current_score if classes else current_score - prior_score) / prior_score
                     if comparable else None)
    if deterioration is not None and not math.isfinite(deterioration):
        comparable, deterioration = False, None
    evidence["performance"] = {"comparable_parent": comparable, "primary": primary,
                               "previous_source": previous_source, "previous_score": prior_score,
                               "current_score": current_score,
                               "relative_deterioration": deterioration, "threshold": PERFORMANCE_DROP}
    if feature_shift and label_shift:
        allowed.append("MIXED_SHIFT")
    if feature_shift:
        allowed.append("FEATURE_SHIFT")
    if label_shift:
        allowed.append("LABEL_SHIFT")
    if deterioration is not None and deterioration >= PERFORMANCE_DROP:
        allowed.append("PERFORMANCE_DROP")
    if len(allowed) == 1 and same_normalization:
        allowed.append("NO_CLEAR_SHIFT")
    return evidence, allowed, snapshot, model.meta["seed"]


def strategy_response(text, evidence, allowed):
    answer, error = parse_object(text, 2048)
    if error:
        return None, error
    if set(answer) != {"drift_type", "evidence_ids", "comparisons", "action", "reason"}:
        return None, "strategy_schema_mismatch"
    drift, action, ids = answer["drift_type"], answer["action"], answer["evidence_ids"]
    if drift not in allowed or action not in TRAINING_ACTIONS:
        return None, "unsupported_drift_or_strategy"
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 4
            or any(not isinstance(key, str) or key not in evidence for key in ids)
            or len(set(ids)) != len(ids) or not DRIFT_TYPES[drift].issubset(ids)):
        return None, "invalid_evidence_references"
    comparisons = answer["comparisons"]
    if not isinstance(comparisons, dict) or set(comparisons) != set(TRAINING_ACTIONS):
        return None, "strategy_comparison_required"
    for explanation in [answer["reason"], *comparisons.values()]:
        if (not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 160
                or not explanation.isprintable()):
            return None, "invalid_strategy_reason"
    return answer, None


def recommend_training(rnd, parent_path, previous, learning_rate, *, recent_outcomes=(), fit_summary=None):
    evidence, allowed, snapshot, seed = public_evidence(rnd, parent_path, previous)
    if recent_outcomes:
        evidence["history"] = {"observations": list(recent_outcomes), "paired_counterfactual": False}
    if fit_summary is not None:
        evidence["fit_coverage"] = fit_summary
    limit = min(1024, rnd.max_output_tokens)
    thinking, thinking_raw, thinking_source = strategy_thinking()
    options = {"max_tokens": limit, "temperature": 0, "enable_thinking": thinking}
    # What we asked the SDK for, kept separately from what the gateway returned.
    request = {**options, "response_format": None}
    fit_source = "经核验的历史和当轮公开FIT池" if fit_summary is not None else "当前公开训练集"
    menu = {"WAIT": "沿用父产物，等待下一轮可判证据，无训练开销",
            "TRAIN": f"用{fit_source}从父检查点单轮续训，学习率 {learning_rate:g}，再经公开评估守卫"}
    payload = {"dataset": rnd.dataset_key, "round": rnd.round_index, "evidence": evidence,
               "allowed_drift_types": allowed, "strategies": menu}
    receipt = rnd.model([{"role": "user", "content": (
        "你正在做训练前的漂移诊断。结合公开证据判断漂移类别，比较等待与续训的收益和风险，"
        "再建议是否训练。只给简短结论，严禁将边际变化直接归因为概念漂移，"
        "历史轮次仅是观察记录，不能推断未执行策略的收益。"
        "返回一个 JSON，字段为 drift_type、evidence_ids（引用 evidence 的键）、"
        "comparisons（WAIT 和 TRAIN 各一句）、action（WAIT 或 TRAIN）、reason（一句）。\n"
        + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )}], **options)
    diagnostic = receipt_diagnostic(
        receipt, limit, parser=lambda text: strategy_response(text, evidence, allowed),
        request=request,
    )
    answer = diagnostic.pop("parsed_action")
    if answer is None:
        answer = {"drift_type": allowed[-1], "evidence_ids": sorted(DRIFT_TYPES[allowed[-1]]),
                  "comparisons": None, "action": "WAIT",
                  "reason": f"训练分析回执无有效结论，安全等待 [{diagnostic['parse_error']}]"}
    decision = {**answer, "origin": "rules_fallback" if diagnostic["parse_error"] else "model",
                "thinking_requested": thinking, "thinking_env_raw": thinking_raw,
                "thinking_source": thinking_source, "request": request,
                "receipt": diagnostic, "evidence": evidence}
    return decision, snapshot, seed
