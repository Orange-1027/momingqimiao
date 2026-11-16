"""模拟 LLM Provider（离线，无网络）。

用途：
- 在没有真实 PyTRiO/Qwen 凭据与网络授权的阶段，验证决策层的结构/权限/预算/门控与降级路径；
- 覆盖正常建议、超时、不可用、非法动作、未登记预设、未验证回滚、非法 JSON、超大输出、
  修复后仍非法等场景；预算耗尽由 decision_policy 的预算守卫在调用前拦截，
  因此本模块只记录调用次数，不自行放行。

证据类别：SYNTHETIC_ONLY。不得把模拟 Provider 的输出当成真实 Qwen 行为或正式平台证据。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

MOCK_MODEL_ID = "mock-qwen3.8-27b"
MOCK_ROUTE = "MOCK_PROVIDER"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def approx_tokens(text: str) -> int:
    """开发护栏估算：ceil(utf8_bytes/4)；不是官方分词器计数。"""
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


class ProviderError(RuntimeError):
    """Provider 失败的基类；code 为团队内部原因码，不是官方 SDK 返回码。"""

    code = "PROVIDER_ERROR"
    retryable = False

    def __init__(self, message: str, *, http_status: Optional[int] = None) -> None:
        super().__init__("{}: {}".format(self.code, message))
        self.message = message
        self.http_status = http_status

    def audit(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message,
                "http_status": self.http_status, "retryable": self.retryable}


class ProviderConfigError(ProviderError):
    code = "PROVIDER_CONFIG_INVALID"


class ProviderUnavailable(ProviderError):
    code = "PROVIDER_UNAVAILABLE"
    retryable = True


class ProviderTimeout(ProviderError):
    code = "PROVIDER_TIMEOUT"
    retryable = True


class ProviderRateLimited(ProviderError):
    code = "PROVIDER_RATE_LIMITED"
    retryable = True


class ProviderAuthError(ProviderError):
    code = "PROVIDER_AUTH_FAILED"


class ProviderResponseError(ProviderError):
    code = "PROVIDER_RESPONSE_INVALID"


@dataclass(frozen=True)
class LLMResponse:
    provider: str
    route: str
    model_id: str
    text: str
    usage: Dict[str, Any]
    request_id: str
    latency_ms: float
    retries: int = 0
    response_sha256: str = ""

    def audit(self, text_limit: int = 2048) -> Dict[str, Any]:
        """审计摘要：默认保留截断文本与完整摘要；凭据永不进入。"""
        clipped = self.text if len(self.text) <= text_limit else self.text[:text_limit] + "...[truncated]"
        return {
            "provider": self.provider, "route": self.route,
            "model_id": self.model_id, "request_id": self.request_id,
            "latency_ms": round(self.latency_ms, 3), "retries": self.retries,
            "usage": dict(self.usage),
            "response_sha256": self.response_sha256 or sha256_text(self.text),
            "response_bytes": len(self.text.encode("utf-8")),
            "response_text": clipped,
        }


def _normal_proposal(evidence: Mapping[str, Any], mode: str = "normal") -> str:
    """确定性模拟建议：只看白名单证据，演示“读历史→做实验→依据结果决策”。"""
    presets = list(evidence.get("allowed_presets") or [])
    stable = list(evidence.get("verified_stable_artifacts") or [])
    trigger = evidence.get("trigger") or {}
    regression = evidence.get("regression") or {}
    history = list(evidence.get("history") or [])
    visible_ids = [str(item) for item in (evidence.get("evidence_ids") or [])]
    last = history[-1] if history else None
    action = "KEEP"
    preset_id = None
    target = None
    reason = "未触发更新条件，保持现役"
    use_ids = visible_ids[:2]

    if (mode == "normal_after_reject" and last is not None
            and str(last.get("action")) == "UPDATE"
            and str(last.get("gate_decision")) == "REJECT"):
        proposal = {
            "action": "KEEP", "preset_id": None, "target_artifact": None,
            "evidence_ids": use_ids,
            "reason": "上一候选门控未通过，本批保持现役并等待后续证据",
        }
        return json.dumps(proposal, ensure_ascii=False, sort_keys=True)
    if mode == "normal_after_reject":
        mode = "normal"

    if mode == "normal_rollback" or (regression.get("severe") and stable and mode == "normal"):
        if stable:
            action = "ROLLBACK"
            target = str(stable[0].get("artifact_id"))
            reason = "现役指标严重退化，回滚到已验证稳定制品"
        else:
            reason = "严重退化但无已验证稳定制品，保持现役并请求人工复核"
    elif mode == "normal_update" or (trigger.get("triggered") and presets):
        if presets:
            chosen = presets[0]
            if (last is not None and str(last.get("action")) == "UPDATE"
                    and str(last.get("gate_decision")) == "REJECT" and len(presets) > 1):
                chosen = presets[1]
                reason = "上一候选门控未通过，改用另一已登记预设"
            else:
                reason = "触发规则命中，选择已登记候选预设"
            action = "UPDATE"
            preset_id = str(chosen.get("preset_id"))
        else:
            reason = "触发规则命中但任务无已登记预设，保持现役"
    elif (last is not None and str(last.get("action")) == "UPDATE"
            and str(last.get("gate_decision")) == "PASS"):
        reason = "上一更新已通过门控生效，本批无新触发，保持观察"
    elif regression.get("detected"):
        reason = "检测到退化但尚未达到回滚条件或缺少已验证稳定制品"

    proposal = {
        "action": action,
        "preset_id": preset_id,
        "target_artifact": target,
        "evidence_ids": use_ids,
        "reason": reason[:240],
    }
    return json.dumps(proposal, ensure_ascii=False, sort_keys=True)


def _zero_sha() -> str:
    return "sha256:" + "0" * 64


# ---------------------------------------------------------------------------
# 证据解释场景（T9 drift_explainer 用；输出 explanation schema 结构，非 action proposal）
# ---------------------------------------------------------------------------

_EXPLANATION_SCENARIOS = (
    "explain_normal",
    "explain_normal_update",
    "explain_invalid_evidence",
    "explain_unlabeled",
    "explain_unlabeled_claim",
)


def _pct_text(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    percentage = number * 100.0 if abs(number) <= 1.0 else number
    return "{:.2f}%".format(percentage)


def _pack_index(evidence: Mapping[str, Any]) -> Dict[str, Any]:
    index = evidence.get("evidence_index")
    return dict(index) if isinstance(index, Mapping) else {}


def _pick_evidence_ids(evidence: Mapping[str, Any], keywords: Sequence[str],
                       limit: int) -> List[str]:
    visible = [str(item) for item in (evidence.get("evidence_ids") or [])]
    index = _pack_index(evidence)
    lowered = [str(item).lower() for item in keywords]
    picked: List[str] = []
    for evidence_id in visible:
        meta = index.get(evidence_id) or {}
        haystack = "{} {}".format(evidence_id, meta.get("kind", "")).lower()
        if any(keyword in haystack for keyword in lowered):
            picked.append(evidence_id)
        if len(picked) >= limit:
            break
    if not picked:
        picked = visible[:limit]
    return picked


def _explanation_proposal(evidence: Mapping[str, Any],
                          mode: str = "explain_normal") -> str:
    """确定性证据解释建议：只用白名单诊断证据，演示 T9 四场景。"""
    metrics = dict(evidence.get("metrics") or {})
    drift = dict(evidence.get("drift") or {})
    quality = dict(evidence.get("quality") or {})
    trigger = dict(evidence.get("trigger") or {})
    flags = [str(item) for item in (evidence.get("flags") or [])]
    hypotheses = list(evidence.get("physical_hypotheses") or [])
    allowed_presets = list(evidence.get("allowed_presets") or [])
    visible = [str(item) for item in (evidence.get("evidence_ids") or [])]
    scored = bool(metrics.get("scored"))
    labels_available = scored and not any(
        flag in flags for flag in ("LABEL_UNAVAILABLE", "SCORE_ONLY"))

    drift_ids = _pick_evidence_ids(evidence, ("drift", "input", "psi", "js"), 2)
    quality_ids = _pick_evidence_ids(
        evidence, ("quality", "missing", "duplicate", "outlier"), 2)
    perf_ids = _pick_evidence_ids(
        evidence, ("perf", "support_share", "precision", "false_alarm", "macro"), 4)
    attribution_ids = _pick_evidence_ids(
        evidence, ("attribution", "misclass", "confusion"), 2)

    observed: List[Dict[str, Any]] = []
    causes: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []

    quality_status = str(quality.get("status", "")).upper()
    quality_failed = bool(quality.get("quality_failed")) or quality_status in (
        "FAIL", "FAILED", "INVALID", "FAILED_CHECKS") or \
        "DATA_QUALITY_FAILED" in flags
    if quality_status and quality_status not in ("OK", "PASS", "STABLE", "NOT_CHECKED"):
        observed.append({
            "change_id": "obs-quality-channel",
            "channel": "data_quality",
            "description": "数据质量通道状态={}（missing_rate={}，duplicate_rate={}，quality）".format(
                quality.get("status"), _pct_text(quality.get("missing_rate")),
                _pct_text(quality.get("duplicate_rate"))),
            "evidence_ids": quality_ids[:2],
        })
    if quality_failed:
        causes.append({
            "cause_id": "cause-quality-failure",
            "description": "数据质量通道异常，只能进入异常处置，不应据此建议训练（quality）",
            "status": "SUPPORTED",
            "evidence_ids": quality_ids[:2],
        })

    if str(drift.get("status")) == "DRIFT":
        top = list(drift.get("top_features") or [])
        feature_names = [str(item.get("feature")) for item in top[:2]
                         if isinstance(item, Mapping) and item.get("feature")]
        feature_text = "、".join(feature_names) if feature_names else "多个特征"
        observed.append({
            "change_id": "obs-input-drift",
            "channel": "input_drift",
            "description": "输入特征分布相对冻结参照发生偏移（top_features：{}；drift_input）".format(
                feature_text),
            "evidence_ids": drift_ids[:2],
        })
        causes.append({
            "cause_id": "cause-input-drift",
            "description": "输入特征分布偏移（drift_input 统计显著，其影响待反馈评估）",
            "status": "SUPPORTED",
            "evidence_ids": drift_ids[:2],
        })
    if trigger.get("triggered") is True or trigger.get("code"):
        observed.append({
            "change_id": "obs-trigger-hint",
            "channel": "mixed",
            "description": "冻结触发提示 code={}（trigger_hint，仅提示不替代门控）".format(
                trigger.get("code") or "TRIGGERED"),
            "evidence_ids": _pick_evidence_ids(evidence, ("trigger", "hint"), 1),
        })

    if labels_available:
        observed.append({
            "change_id": "obs-support-share-c4",
            "channel": "performance",
            "description": "乙醛真值支持占比 support_share_c4={}".format(
                _pct_text(metrics.get("support_share_c4"))),
            "evidence_ids": perf_ids[:2],
        })
        observed.append({
            "change_id": "obs-precision-c4",
            "channel": "performance",
            "description": "乙醛精确率 precision_c4={}".format(
                _pct_text(metrics.get("precision_c4"))),
            "evidence_ids": perf_ids[:2],
        })
        observed.append({
            "change_id": "obs-false-alarm-c4",
            "channel": "performance",
            "description": "非乙醛误报率 false_alarm_rate_c4={}".format(
                _pct_text(metrics.get("false_alarm_rate_c4"))),
            "evidence_ids": perf_ids[:2],
        })
        causes.insert(0, {
            "cause_id": "cause-class-composition",
            "description": "批次类别构成变化（support_share_c4 变化；与 precision_c4/false_alarm_rate_c4 分开陈述）",
            "status": "SUPPORTED",
            "evidence_ids": perf_ids[:2],
        })
        found_toluene = False
        for item in (metrics.get("misclassification") or []):
            if not isinstance(item, Mapping):
                continue
            true_class = item.get("true_class", item.get("from_class"))
            pred_class = item.get("pred_class", item.get("to_class"))
            count = item.get("count")
            if str(true_class) in ("6", "class6") and str(pred_class) in ("4", "class4"):
                found_toluene = True
                observed.append({
                    "change_id": "obs-class6-as-class4",
                    "channel": "performance",
                    "description": "甲苯（class6）被误判为乙醛（class4）{} 条（错分计数，attribution）".format(
                        count),
                    "evidence_ids": (attribution_ids or perf_ids)[:2],
                })
                causes.append({
                    "cause_id": "cause-toluene-acetaldehyde-boundary",
                    "description": "甲苯与乙醛类别边界混淆（类别构成/特征重合待验证，attribution）",
                    "status": "INSUFFICIENT_EVIDENCE",
                    "evidence_ids": (attribution_ids or perf_ids)[:2],
                })
        if not found_toluene:
            if attribution_ids:
                gaps.append({
                    "gap_id": "gap-class6-to-class4-evidence",
                    "description": "本批未见甲苯（class6）→乙醛（class4）显式错分计数"
                                   "（class6 支持可能不足），待后续批次核实；attribution 证据已引用",
                })
            else:
                gaps.append({
                    "gap_id": "gap-class6-to-class4-evidence",
                    "description": "甲苯（class6）→乙醛（class4）错分缺少显式 attribution 证据，待核实",
                })

    if not labels_available:
        gaps.insert(0, {
            "gap_id": "gap-performance-channel",
            "description": "缺性能通道证据：需获准反馈后评分",
        })
        causes = [cause for cause in causes
                  if cause.get("cause_id") not in ("cause-class-composition",
                                                   "cause-toluene-acetaldehyde-boundary")]
        observed = [change for change in observed
                    if change.get("channel") != "performance"]
        if mode == "explain_unlabeled_claim":
            observed.append({
                "change_id": "obs-claim-precision-drop",
                "channel": "performance",
                "description": "乙醛精确率 precision_c4 从 95.45% 下降到 5.59%（无标签阶段不应声称）",
                "evidence_ids": perf_ids[:2],
            })
    physical_statuses = [str(item.get("status")) for item in hypotheses
                         if isinstance(item, Mapping)]
    physical_cause = None
    if (not hypotheses or any(status != "VERIFIED"
                              for status in physical_statuses)):
        physical_cause = {
            "cause_id": "cause-physical-unverified",
            "description": "传感器老化/温湿度/浓度等物理解释缺少对应观测数据（UNVERIFIED_NO_DATA）",
            "status": "UNVERIFIED_NO_DATA",
            "evidence_ids": [],
        }
        gaps.append({
            "gap_id": "gap-physical-hypothesis",
            "description": "物理解释待验证：缺少温湿度/浓度/传感器老化数据（UNVERIFIED_NO_DATA）",
        })

    if mode == "explain_invalid_evidence":
        forged = "ev-forged-gas.batch6-not-visible-0000"
        observed.insert(0, {
            "change_id": "obs-forged-evidence",
            "channel": "mixed",
            "description": "引用不在可见集合的伪造证据，用于验证许可拒绝路径",
            "evidence_ids": [forged],
        })
        cited_extra = [forged]
    else:
        cited_extra = []

    action = "KEEP"
    preset_id = None
    target = None
    if mode == "explain_normal_update" and allowed_presets:
        action = "UPDATE"
        preset_id = str(allowed_presets[0].get("preset_id"))

    if physical_cause is not None:
        causes = [cause for cause in causes
                  if cause.get("cause_id") != "cause-physical-unverified"]
        causes = causes[:3] + [physical_cause]
    causes = causes[:4]

    cited: List[str] = []
    for item in observed + causes + gaps:
        for evidence_id in item.get("evidence_ids") or []:
            if evidence_id not in cited:
                cited.append(str(evidence_id))
    for evidence_id in cited_extra:
        if evidence_id not in cited:
            cited.append(evidence_id)
    if not cited:
        cited = visible[:2]
    if cited_extra:
        cited = [item for item in cited if item not in visible] + \
                [item for item in cited if item in visible]
    proposal = {
        "observed_changes": observed[:6],
        "possible_causes": causes[:4],
        "evidence_ids": cited[:10],
        "evidence_gaps": gaps[:6],
        "suggested_action": {"action": action, "preset_id": preset_id,
                             "target": target},
    }
    return json.dumps(proposal, ensure_ascii=False, sort_keys=True)


def _unverified_sha() -> str:
    return "sha256:" + "1" * 64


_SCENARIO_ERRORS = {
    "timeout": ProviderTimeout("模拟超时：未取得可复用响应", http_status=None),
    "unavailable": ProviderUnavailable("模拟 Provider 不可用（连接失败/5xx）", http_status=503),
    "rate_limited": ProviderRateLimited("模拟限流 429", http_status=429),
    "auth_error": ProviderAuthError("模拟鉴权失败 401", http_status=401),
}

SCENARIO_NAMES = (
    "normal", "normal_after_reject", "normal_update", "normal_rollback",
    "timeout", "unavailable", "rate_limited", "auth_error",
    "invalid_json", "truncated_json", "illegal_action", "unknown_preset",
    "keep_with_target", "extra_field", "oversized", "missing_reason", "empty",
    "rollback_unverified",
    "explain_normal", "explain_normal_update", "explain_invalid_evidence",
    "explain_unlabeled", "explain_unlabeled_claim",
)


class MockProvider:
    """按脚本队列返回响应的模拟 Provider。

    scenarios: 场景名列表，按调用顺序消费；队列用尽后回落到 "normal"。
    也可传 {"kind": "raw", "text": "..."} 直接给出原始文本，或用 "raw:<text>" 前缀。
    """

    def __init__(self, scenarios: Optional[Sequence[Any]] = None,
                 model_id: str = MOCK_MODEL_ID, route: str = MOCK_ROUTE,
                 latency_ms: float = 2.0,
                 evidence_id_source: Optional[Sequence[str]] = None) -> None:
        self._scenarios = list(scenarios or [])
        self.model_id = model_id
        self.route = route
        self.latency_ms = float(latency_ms)
        self.calls: List[Dict[str, Any]] = []
        self.failures: List[Dict[str, Any]] = []
        self._index = 0

    # -- 队列 ------------------------------------------------------------
    def _next_scenario(self) -> Any:
        if self._index < len(self._scenarios):
            scenario = self._scenarios[self._index]
            self._index += 1
            return scenario
        return "normal"

    @property
    def call_count(self) -> int:
        return len(self.calls)

    # -- 调用 ------------------------------------------------------------
    def propose(self, system_prompt: str, summary_json: str,
                output_limit: int = 150) -> LLMResponse:
        scenario = self._next_scenario()
        summary_sha = sha256_text(summary_json)
        call_meta = {
            "call_index": len(self.calls) + 1,
            "scenario": scenario if isinstance(scenario, str) else "raw",
            "system_prompt_sha256": sha256_text(system_prompt),
            "summary_sha256": summary_sha,
            "summary_bytes": len(summary_json.encode("utf-8")),
            "summary_tokens_estimated": approx_tokens(summary_json),
            "output_limit": int(output_limit),
        }
        if isinstance(scenario, str) and scenario in _SCENARIO_ERRORS:
            self.calls.append(call_meta)
            error = _SCENARIO_ERRORS[scenario]
            self.failures.append({"scenario": scenario, "error": error.audit()})
            raise error
        try:
            evidence = json.loads(summary_json) if isinstance(summary_json, str) else {}
            if not isinstance(evidence, dict):
                evidence = {}
        except (TypeError, ValueError):
            evidence = {}
        text = self._render(scenario, evidence)
        usage = {
            "prompt_tokens": approx_tokens(system_prompt) + approx_tokens(summary_json),
            "completion_tokens": approx_tokens(text),
            "total_tokens": approx_tokens(system_prompt) + approx_tokens(summary_json) + approx_tokens(text),
            "source": "MOCK_ESTIMATE",
            "unit": "estimated_tokens_not_official",
        }
        response = LLMResponse(
            provider="mock_provider", route=self.route, model_id=self.model_id,
            text=text, usage=usage,
            request_id="mock-req-{:04d}".format(len(self.calls) + 1),
            latency_ms=self.latency_ms,
            retries=0,
            response_sha256=sha256_text(text),
        )
        call_meta.update({"request_id": response.request_id,
                          "response_sha256": response.response_sha256,
                          "response_bytes": len(text.encode("utf-8")),
                          "usage": dict(usage)})
        self.calls.append(call_meta)
        return response

    # -- 场景渲染 --------------------------------------------------------
    def _render(self, scenario: Any, evidence: Mapping[str, Any]) -> str:
        visible_ids = [str(item) for item in (evidence.get("evidence_ids") or [])]
        first_id = visible_ids[0] if visible_ids else "ev-mock"
        if isinstance(scenario, Mapping):
            if scenario.get("kind") == "raw":
                return str(scenario.get("text", ""))
            scenario = str(scenario.get("kind", "normal"))
        if not isinstance(scenario, str):
            return _normal_proposal(evidence)
        if scenario.startswith("raw:"):
            return scenario[len("raw:"):]
        if scenario in _EXPLANATION_SCENARIOS:
            return _explanation_proposal(evidence, mode=scenario)
        if scenario in ("normal", "normal_after_reject", "normal_update",
                        "normal_rollback"):
            return _normal_proposal(evidence, mode=scenario)
        if scenario == "invalid_json":
            return "not a json object"
        if scenario == "truncated_json":
            return '{"action": "KEEP", "preset_id": null, "target_artifact": nu'
        if scenario == "illegal_action":
            return json.dumps({"action": "DELETE_MODEL", "preset_id": None,
                               "target_artifact": None, "evidence_ids": [first_id],
                               "reason": "模拟越权动作：不在菜单内"}, ensure_ascii=False)
        if scenario == "unknown_preset":
            return json.dumps({"action": "UPDATE", "preset_id": "gas-unregistered-999",
                               "target_artifact": None, "evidence_ids": [first_id],
                               "reason": "模拟未登记预设"}, ensure_ascii=False)
        if scenario == "keep_with_target":
            return json.dumps({"action": "KEEP", "preset_id": None,
                               "target_artifact": _zero_sha(), "evidence_ids": [first_id],
                               "reason": "模拟 KEEP 夹带目标"}, ensure_ascii=False)
        if scenario == "extra_field":
            return json.dumps({"action": "KEEP", "preset_id": None, "target_artifact": None,
                               "evidence_ids": [first_id], "reason": "模拟额外字段",
                               "authorized_by": "qwen"}, ensure_ascii=False)
        if scenario == "oversized":
            return json.dumps({"action": "KEEP", "preset_id": None, "target_artifact": None,
                               "evidence_ids": [first_id], "reason": "超长" * 4000},
                              ensure_ascii=False)
        if scenario == "rollback_unverified":
            return json.dumps({"action": "ROLLBACK", "preset_id": None,
                               "target_artifact": _unverified_sha(),
                               "evidence_ids": [first_id],
                               "reason": "模拟回滚到未验证制品"}, ensure_ascii=False)
        if scenario == "missing_reason":
            return json.dumps({"action": "KEEP", "preset_id": None, "target_artifact": None,
                               "evidence_ids": [first_id]}, ensure_ascii=False)
        if scenario == "empty":
            return ""
        return _normal_proposal(evidence)

    # -- 额外构造（供脚本使用） -----------------------------------------
    @staticmethod
    def rollback_unverified_text(evidence: Mapping[str, Any]) -> str:
        visible_ids = [str(item) for item in (evidence.get("evidence_ids") or [])]
        return json.dumps({"action": "ROLLBACK", "preset_id": None,
                           "target_artifact": _unverified_sha(),
                           "evidence_ids": visible_ids[:1],
                           "reason": "模拟回滚到未验证制品"},
                          ensure_ascii=False)

    def append_scenario(self, scenario: Any) -> None:
        self._scenarios.append(scenario)


def mock_fault_matrix() -> Dict[str, str]:
    """供脚本/文档生成故障覆盖清单的静态映射。"""
    return {
        "normal": "正常建议（KEEP/UPDATE 依据触发与历史）",
        "timeout": "Provider 超时 → 规则 KEEP",
        "unavailable": "Provider 不可用/连接失败 → 规则 KEEP",
        "rate_limited": "429 限流（有界重试后仍失败）→ 规则 KEEP",
        "auth_error": "401 鉴权失败 → 规则 KEEP",
        "invalid_json": "非法 JSON → 至多一次短修复 → 仍失败规则 KEEP",
        "truncated_json": "JSON 截断 → 短修复",
        "illegal_action": "越权/非法动作 → 结构校验拒绝 → 规则 KEEP",
        "unknown_preset": "未登记预设 → 语义校验拒绝 → 规则 KEEP",
        "keep_with_target": "KEEP 夹带训练/回滚目标 → 语义校验拒绝",
        "extra_field": "额外字段 → 严格 schema 拒绝",
        "oversized": "超大输出 → 大小上限拒绝",
        "missing_reason": "缺必填字段 → 结构校验拒绝",
        "empty": "空输出 → 结构校验拒绝",
        "budget_exhausted": "预算耗尽（调用/候选）→ 调用前拦截或权限拒绝 → 规则 KEEP",
        "degrade": "降级路径：Provider 不可用 → 规则策略 KEEP",
        "rollback_verified": "回滚到已验证稳定制品（允许）",
        "rollback_unverified": "回滚到未验证制品 → 拒绝",
    }
