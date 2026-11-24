"""Build public drift evidence and validate the training decision before fitting."""
import json
import hashlib
import math
import os
import re

from baselines.model import Model
from baselines.data import read_dataset
from baselines.train import metrics
import r17_budget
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
# R16 fix: one decision may cite 1-4 evidence blocks; the model is now told this
# in the prompt instead of having to infer it from a rejected answer.
EVIDENCE_ID_LIMIT = 4
ANSWER_FIELDS = frozenset({"drift_type", "evidence_ids", "comparisons", "action", "reason"})
# Forms the Gateway models actually emit when they see a nested evidence payload:
# "evidence.features", "evidence['features']", "features.signal" and so on.
EVIDENCE_BRACKET_ID = re.compile(r"(?i)^evidence\s*[\[\(]\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*[\]\)]\s*$")
EVIDENCE_PREFIX = re.compile(r"(?i)^evidence\s*(?:\.|/|::|:)\s*")
QUOTE_CHARS = "\"'` \t\r\n"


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


def public_evidence(rnd, parent_path, previous, *, parent_model=None, validation=None):
    model = Model.load(parent_path) if parent_model is None else parent_model
    if validation is None:
        validation = read_dataset(rnd.data.validation_path, model.meta["task"],
                                  model.meta["classes"], model.meta["paths"])
    classes = model.meta["classes"]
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


def evidence_catalog(evidence, allowed):
    """Derive the machine-generated catalogue of legal citations for this round.

    The validator accepts exactly the current top-level ``evidence`` keys, and
    every drift type in ``DRIFT_TYPES`` additionally requires its own keys to be
    cited.  Neither fact used to be visible to the model, so R16 replies cited
    real-but-unlisted shapes and failed at training_strategy.py:163-166.  This
    catalogue is a pure function of the actual evidence dict and the allowed
    drift list: it cannot advertise an id that the validator would reject.
    """
    available = [key for key in evidence if isinstance(key, str)]
    required = {drift: sorted(DRIFT_TYPES[drift]) for drift in allowed
                if drift in DRIFT_TYPES and DRIFT_TYPES[drift].issubset(available)}
    return {
        "available_ids": available,
        "required_ids_by_drift_type": required,
        "id_summaries": {key: _evidence_id_summary(key, evidence[key]) for key in available},
        "rules": ("evidence_ids 只能取 available_ids 中的块 ID 本身，1 到 4 个且不得重复；"
                  "所选 drift_type 必须包含 required_ids_by_drift_type 中对应的全部 ID。"
                  "不要写嵌套路径、字段名、轮次号或自造 ID，也不要把不存在的证据补进列表。"),
        "valid_examples": [{"drift_type": drift, "evidence_ids": required[drift][:EVIDENCE_ID_LIMIT]}
                           for drift in required],
        "invalid_examples": [
            {"evidence_ids": ["round_5_experiment"], "why": "轮次/实验编号不是证据块 ID"},
            {"evidence_ids": ["made_up"], "why": "不存在的 ID 会被拒绝"},
            {"evidence_ids": [], "why": "至少引用 1 个证据块"},
        ],
    }


def _evidence_id_summary(key, value):
    """One bounded, deterministic line describing a legal evidence block."""
    if not isinstance(value, dict):
        return f"{key}: {type(value).__name__}"
    fields = ", ".join(f"{name}={_value_hint(item)}" for name, item in list(value.items())[:8])
    return f"{key}: {fields}" if fields else f"{key}: empty"


def _value_hint(value):
    if isinstance(value, str):
        return json.dumps(value[:32], ensure_ascii=False)
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if type(value) in (int, float):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]"
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    return type(value).__name__


def _contains_field(value, field, depth):
    """True when ``field`` appears as a nested name inside one evidence block."""
    if depth > 4:
        return False
    if isinstance(value, dict):
        return any(name == field or _contains_field(item, field, depth + 1)
                   for name, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_field(item, field, depth + 1) for item in value)
    return False


def _canonical_block(value, evidence):
    text = value.strip().strip(QUOTE_CHARS)
    if not text:
        return None
    if text in evidence:
        return text
    lowered = text.lower()
    matches = [key for key in evidence if isinstance(key, str) and key.lower() == lowered]
    if len(matches) == 1:
        return matches[0]
    if "." in text:
        head = text.split(".", 1)[0].strip().strip(QUOTE_CHARS)
        if head in evidence:
            return head
        head_matches = [key for key in evidence if isinstance(key, str) and key.lower() == head.lower()]
        if len(head_matches) == 1:
            return head_matches[0]
    field = text.rsplit(".", 1)[-1].strip().strip(QUOTE_CHARS)
    owners = [key for key in evidence if isinstance(key, str) and _contains_field(evidence[key], field, 1)]
    if len(owners) == 1:
        return owners[0]
    return None


def canonical_evidence_id(value, evidence):
    """Map one cited value onto a real evidence block id, or return ``None``.

    Only deterministic normalisations are attempted: an ``evidence.`` prefix, a
    bracketed path, a dotted path whose root is a real id, and a uniquely owned
    nested field name.  An id that cannot be mapped to a block that exists in
    this round is rejected; nothing is invented and nothing is filled in.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().strip(QUOTE_CHARS)
    if not text:
        return None
    bracket = EVIDENCE_BRACKET_ID.fullmatch(text)
    if bracket:
        return _canonical_block(bracket.group(1), evidence)
    prefix = EVIDENCE_PREFIX.match(text)
    if prefix:
        mapped = _canonical_block(text[prefix.end():], evidence)
        if mapped is not None:
            return mapped
    return _canonical_block(text, evidence)


def canonical_evidence_ids(ids, evidence, required=()):
    """Normalise and bound the citation list; reject missing or unknown ids."""
    if not isinstance(ids, list) or not ids:
        return None
    canonical = []
    for value in ids:
        key = canonical_evidence_id(value, evidence)
        if key is None:
            return None
        if key not in canonical:
            canonical.append(key)
    required_set = set(required)
    if not required_set.issubset(canonical):
        return None
    if len(canonical) > EVIDENCE_ID_LIMIT:
        # Keep the drift's mandatory ids first; trimming never adds a citation.
        ordered = [key for key in canonical if key in required_set]
        ordered.extend(key for key in canonical if key not in required_set)
        canonical = ordered[:EVIDENCE_ID_LIMIT]
    return canonical


def canonical_drift_type(value, allowed):
    if not isinstance(value, str):
        return None
    text = value.strip()
    for form in (text, text.upper(), text.replace(" ", "_").replace("-", "_").upper()):
        if form in allowed:
            return form
    return None


def canonical_action(value):
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    return text if text in TRAINING_ACTIONS else None


def canonical_comparisons(value):
    if not isinstance(value, dict):
        return None
    comparisons = {}
    for key, explanation in value.items():
        if not isinstance(key, str):
            return None
        name = key.strip().upper()
        if name not in TRAINING_ACTIONS or name in comparisons:
            return None
        comparisons[name] = explanation
    return comparisons if set(comparisons) == set(TRAINING_ACTIONS) else None


def valid_explanation(value):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= 160
            and value.isprintable())


def strategy_prompt(payload):
    """Build the analysis prompt with the machine-generated evidence catalogue.

    The layout is ``one instruction line + "\\n" + payload JSON``.  Both the
    acceptance host and the gateway stub isolate the payload with
    ``content.split("\\n", 1)[1]`` (platform_sdk/offline_smoke.py:702), so the
    instruction text must never contain a newline or the acceptance chain breaks.
    """
    catalog = payload["evidence_catalog"]
    ids = json.dumps(catalog["available_ids"], ensure_ascii=False)
    instruction = " ".join([
        "你正在做训练前的漂移诊断。结合公开证据判断漂移类别，比较等待与续训的收益和风险，再建议是否训练。",
        "只给简短结论，严禁将边际变化直接归因为概念漂移，历史轮次仅是观察记录，不能推断未执行策略的收益。",
        f"本次唯一合法的 evidence_ids 是 {ids}；只能写这些证据块 ID 本身，选 1 到 4 个且不得重复，"
        "并且必须包含 evidence_catalog.required_ids_by_drift_type 中你所选 drift_type 对应的全部 ID。",
        "不要引用嵌套路径、字段名、轮次或实验编号、检查点，也不要把不存在的证据补进来；"
        "引用不存在的证据 ID 会让整条回答被拒绝。",
        "返回一个 JSON（只能有 drift_type、evidence_ids、comparisons、action、reason 五个字段，"
        "不要 Markdown、不要额外字段、不要输出解释文字）：drift_type 必须是 allowed_drift_types 之一；"
        "evidence_ids 是证据块 ID 列表；comparisons 的 WAIT 和 TRAIN 各一句；"
        "action 只能是 WAIT 或 TRAIN；reason 一句。所有句子不超过 160 字。",
    ])
    return instruction + "\n" + json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                            separators=(",", ":"))


def strategy_response(text, evidence, allowed):
    answer, error = parse_object(text, 2048)
    if error:
        return None, error
    if set(answer) != ANSWER_FIELDS:
        return None, "strategy_schema_mismatch"
    drift = canonical_drift_type(answer["drift_type"], allowed)
    action = canonical_action(answer["action"])
    if drift is None or action is None:
        return None, "unsupported_drift_or_strategy"
    ids = canonical_evidence_ids(answer["evidence_ids"], evidence, DRIFT_TYPES[drift])
    if ids is None:
        return None, "invalid_evidence_references"
    comparisons = canonical_comparisons(answer["comparisons"])
    if comparisons is None:
        return None, "strategy_comparison_required"
    for explanation in [answer["reason"], *comparisons.values()]:
        if not valid_explanation(explanation):
            return None, "invalid_strategy_reason"
    return {"drift_type": drift, "evidence_ids": ids, "comparisons": comparisons,
            "action": action, "reason": answer["reason"]}, None


def analysis_observations(recent_outcomes):
    """Token observations fed back to the shared adaptive output budget.

    The round history rows are the only out-of-band feedback available here, so
    they are read defensively: an entry contributes only when it carries a real
    integer token count.  Callers may add ``analysis_output_tokens`` /
    ``analysis_max_tokens`` / ``analysis_finish_reason`` to a history row (see
    ``qwen/contest_submission-token-patch.md``); until then the shared budget
    simply starts from its model ceiling.
    """
    rows = []
    for item in recent_outcomes or ():
        if not isinstance(item, dict):
            continue
        output = item.get("analysis_output_tokens", item.get("output_tokens"))
        requested = item.get("analysis_max_tokens", item.get("max_output_tokens_requested"))
        finish = item.get("analysis_finish_reason", item.get("finish_reason"))
        if isinstance(output, bool) or not isinstance(output, int) or output < 0:
            continue
        rows.append({
            "requested": (requested if isinstance(requested, int)
                          and not isinstance(requested, bool) and requested > 0 else None),
            "output_tokens": output,
            "finish_reason": finish,
        })
    return rows


def strategy_model_name(rnd):
    """The host-reported model name, used to pick the 4B/27B budget profile."""
    name = getattr(rnd, "model_name", "")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return str(os.environ.get("CONTEST_STRATEGY_MODEL") or "")


def recommend_training(rnd, parent_path, previous, learning_rate, *, recent_outcomes=(), fit_summary=None,
                       parent_model=None, validation=None):
    evidence, allowed, snapshot, seed = public_evidence(
        rnd, parent_path, previous, **({"parent_model": parent_model, "validation": validation}
                                      if parent_model is not None or validation is not None else {}))
    if recent_outcomes:
        evidence["history"] = {"observations": list(recent_outcomes), "paired_counterfactual": False}
    if fit_summary is not None:
        evidence["fit_coverage"] = fit_summary
    thinking, thinking_raw, thinking_source = strategy_thinking()
    fit_source = "经核验的历史和当轮公开FIT池" if fit_summary is not None else "当前公开训练集"
    menu = {"WAIT": "沿用父产物，等待下一轮可判证据，无训练开销",
            "TRAIN": f"用{fit_source}从父检查点单轮续训，学习率 {learning_rate:g}，再经公开评估守卫"}
    # The catalogue tells the model the exact ids this round accepts; the frozen
    # version only said "evidence_ids（引用 evidence 的键）" and left the rest to luck.
    payload = {"dataset": rnd.dataset_key, "round": rnd.round_index, "evidence": evidence,
               "allowed_drift_types": allowed,
               "evidence_catalog": evidence_catalog(evidence, allowed), "strategies": menu}
    prompt = strategy_prompt(payload)
    # R17: the analysis output cap is now the shared adaptive budget, not the
    # frozen min(1024, rnd.max_output_tokens).  r17_budget obeys the host
    # authorisation as a hard limit and keeps 27B's ceiling high enough to finish.
    token_budget = r17_budget.analysis_limit(
        rnd, model_name=strategy_model_name(rnd),
        previous=analysis_observations(recent_outcomes))
    limit = int(token_budget["requested"])
    options = {"max_tokens": limit, "temperature": 0, "enable_thinking": thinking}
    # What we asked the SDK for, kept separately from what the gateway returned.
    request = {**options, "response_format": None}
    receipt = rnd.model([{"role": "user", "content": prompt}], **options)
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
                "thinking_source": thinking_source, "token_budget": token_budget,
                "request": request, "receipt": diagnostic, "evidence": evidence}
    return decision, snapshot, seed
