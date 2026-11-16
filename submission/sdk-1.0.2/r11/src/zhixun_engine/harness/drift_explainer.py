"""漂移归因证据解释器（T9）。

职责边界（与 T4 decision_policy 的区别）：
- T4 决策层：输入 metrics/drift/trigger/regression + 有限菜单，产出**动作提案**并经许可/预算/门控校验；
- 本模块：输入 T8 `diagnosis.json` 的**聚合诊断事实**，产出**解释**（观察到的变化、可能原因、引用证据、
  证据缺口、下一步验证/动作建议），动作建议只作 advisory，不执行、不晋升；
- 候选晋升只能由独立门控（T1/T2/T13 的既有门控逻辑）决定；解释器记录 `promotion_performed=false`。

校验流水线：
diagnosis 契约/白名单 → 白名单证据包（metrics/drift/quality/trigger/evidence_ids…，F10）
→ Provider 调用（Mock；真实 Qwen 仅运行时注入）→ 输出严格 JSON schema 校验
→ 语义校验（指标命名冻结、缺标签不得声称性能退化、物理原因 UNVERIFIED_NO_DATA、质量通道失败不得建议训练、
   动作语义）→ 证据 ID 可见性/许可（触发/门控/预算/数据范围）
→ 失败/超时/非法建议回落规则解释并留痕；成功则输出 explanation 记录。

证据类别：诊断输入 `A_SIMULATED`（T8 真实运行）或 `SYNTHETIC_ONLY`（合成夹具）；
Provider 为 `MOCK_PROVIDER`（零网络），平台回执为 `MOCK_PLATFORM`。不产生 `PLATFORM` 证据。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.adapters.llm.mock_provider import (
    ProviderError,
    approx_tokens,
    sha256_text,
)
from zhixun_engine.harness.authority import canonical_json, utc_now
from zhixun_engine.harness.decision_policy import (
    DecisionAuditLog,
    DecisionBudget,
    DecisionBundle,
    DecisionConfigError,
    EvidenceWhitelist,
    JsonSchemaValidator,
    MenuRegistry,
    PermissionGuard,
    PlatformReceiptValidator,
    load_decision_bundle,
)

EXPLANATION_RECORD_SCHEMA = "zxe-drift-explanation/1.0"
EXPLANATION_EVIDENCE_SCHEMA = "zxe-llm-explanation-evidence/1.0"
EXPLANATION_CONTRACT_ID = "zxe-llm-explanation/2026-11-12-r1"
DIAGNOSIS_SCHEMA_ID = "zxe-gas-diagnosis/1.0"

# 团队内部原因码（不是官方 SDK 返回码）
CODE_OK = "OK"
CODE_INVALID_DIAGNOSIS = "INVALID_DIAGNOSIS"
CODE_EVIDENCE_SCHEMA_INVALID = "EVIDENCE_SCHEMA_INVALID"
CODE_EVIDENCE_TOO_LARGE = "EVIDENCE_TOO_LARGE"
CODE_EXPLANATION_TOO_LARGE = "EXPLANATION_TOO_LARGE"
CODE_EXPLANATION_NOT_JSON = "EXPLANATION_NOT_JSON"
CODE_EXPLANATION_NOT_OBJECT = "EXPLANATION_NOT_OBJECT"
CODE_INVALID_PROVIDER_OUTPUT = "INVALID_PROVIDER_OUTPUT"
CODE_PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
CODE_PROVIDER_DEGRADED = "PROVIDER_DEGRADED"
CODE_BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
CODE_INVALID_EVIDENCE = "INVALID_EVIDENCE"
CODE_UNKNOWN_PRESET = "UNKNOWN_PRESET"
CODE_PRESET_DISABLED = "PRESET_DISABLED"
CODE_PRESET_TASK_MISMATCH = "PRESET_TASK_MISMATCH"
CODE_KEEP_WITH_TARGET = "KEEP_WITH_TARGET"
CODE_UPDATE_WITH_TARGET = "UPDATE_WITH_TARGET"
CODE_ROLLBACK_WITH_PRESET = "ROLLBACK_WITH_PRESET"
CODE_ROLLBACK_TARGET_UNVERIFIED = "ROLLBACK_TARGET_UNVERIFIED"
CODE_ROLLBACK_WITHOUT_EVIDENCE = "ROLLBACK_WITHOUT_EVIDENCE"
CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS = "PERFORMANCE_CLAIM_WITHOUT_LABELS"
CODE_MISSING_LABELS_GAP = "MISSING_LABELS_EVIDENCE_GAP"
CODE_MISSING_PHYSICAL_GAP = "MISSING_PHYSICAL_HYPOTHESIS_GAP"
CODE_PHYSICAL_CAUSE_UNVERIFIED = "PHYSICAL_CAUSE_UNVERIFIED"
CODE_METRIC_NAMING_INCONSISTENT = "METRIC_NAMING_INCONSISTENT"
CODE_QUALITY_BLOCK_TRAINING = "QUALITY_CHANNEL_BLOCK_TRAINING"
CODE_NO_GATE_CONTEXT = "NO_GATE_CONTEXT"
CODE_EMPTY_EVIDENCE = "EMPTY_EVIDENCE"
CODE_INVALID_EXPLANATION = "INVALID_EXPLANATION"

ALLOWED_DIAGNOSIS_SCHEMAS = (DIAGNOSIS_SCHEMA_ID, "zxe-gas-diagnosis/1.0",
                             "zxe-gas-diagnosis")
QUALITY_FAIL_STATUSES = {"FAIL", "FAILED", "INVALID", "FAILED_CHECKS"}
LABEL_FLAGS = {"LABEL_UNAVAILABLE", "SCORE_ONLY"}
PERFORMANCE_STATUSES = {"DEGRADED", "STABLE", "INSUFFICIENT"}
EVIDENCE_ID_PATTERN = re.compile(r"^ev-[A-Za-z0-9._/-]{1,72}$")


class ExplanationError(RuntimeError):
    def __init__(self, code: str, message: str,
                 detail: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message
        self.detail = dict(detail or {})


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 解释契约加载与一致性校验
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExplanationBundle:
    repo_root: Path
    decision_bundle: DecisionBundle
    schema: Mapping[str, Any]
    config: Mapping[str, Any]
    system_prompt: str
    raw_texts: Mapping[str, str] = field(default_factory=dict)


def _read_mapping(path: Path) -> Mapping[str, Any]:
    data = _read_json_file(path)
    if not isinstance(data, Mapping):
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "配置必须是 JSON 对象: {}".format(path))
    return data


def load_explanation_bundle(repo_root: Optional[Path] = None) -> ExplanationBundle:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    try:
        decision_bundle = load_decision_bundle(root)
    except DecisionConfigError as exc:
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "基础决策契约加载失败: {}".format(exc))
    llm_dir = root / "configs" / "llm"
    schema = _read_mapping(llm_dir / "explanation_schema.json")
    config = _read_mapping(llm_dir / "explanation_config.json")
    prompt_path = root / str(config.get("system_prompt", "configs/llm/explanation_prompt.txt"))
    if not prompt_path.is_file():
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "缺少解释系统 Prompt: {}".format(prompt_path))
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ExplanationError(CODE_INVALID_DIAGNOSIS, "解释系统 Prompt 为空")
    raw_texts = {
        "explanation_schema": (llm_dir / "explanation_schema.json").read_text(encoding="utf-8"),
        "explanation_config": (llm_dir / "explanation_config.json").read_text(encoding="utf-8"),
        "explanation_prompt": system_prompt,
    }
    return ExplanationBundle(repo_root=root, decision_bundle=decision_bundle,
                             schema=schema, config=config,
                             system_prompt=system_prompt, raw_texts=raw_texts)


def validate_explanation_bundle(bundle: ExplanationBundle) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str,
            evidence: Optional[Mapping[str, Any]] = None) -> None:
        checks.append({"check_id": check_id, "ok": bool(ok), "detail": detail,
                       "evidence": dict(evidence or {})})

    schema = bundle.schema
    config = bundle.config
    limits = config.get("limits") or {}
    props = schema.get("properties") or {}
    add("explanation_schema_strict",
        schema.get("additionalProperties") is False
        and set(schema.get("required") or []) == set(props)
        and int(schema.get("x-max-bytes", -1)) == int(limits.get("max_bytes", -2)),
        "解释输出 schema 严格（禁止额外字段、全必填、大小上限与配置一致）",
        {"limits": limits})
    add("metric_names_frozen",
        set((config.get("metric_names_frozen") or {}).keys())
        >= {"support_share_c4", "precision_c4", "false_alarm_rate_c4"}
        and len(config.get("metric_naming_rules") or []) >= 3,
        "c4 指标命名冻结为 support_share_c4/precision_c4/false_alarm_rate_c4",
        {"frozen": config.get("metric_names_frozen")})
    action_policy = config.get("action_policy") or {}
    add("explanation_actions_registered",
        action_policy.get("allowed_actions") == ["KEEP", "UPDATE", "ROLLBACK"]
        and bool(action_policy.get("no_promotion"))
        and bool(action_policy.get("no_execution")),
        "动作仅 KEEP/UPDATE/ROLLBACK；不执行、不晋升",
        {"action_policy": action_policy})
    whitelist = bundle.decision_bundle.whitelist
    add("diagnosis_whitelist_present",
        isinstance(whitelist.get("diagnosis_summary_schema"), Mapping)
        and bool(whitelist.get("diagnosis_raw_allowed_fields"))
        and bool(whitelist.get("diagnosis_extra_forbidden_field_names")),
        "白名单含 diagnosis_summary_schema 与额外禁用字段",
        {"raw_allowed": whitelist.get("diagnosis_raw_allowed_fields")})
    required_gaps = config.get("required_gaps") or {}
    add("required_gaps_configured",
        str((required_gaps.get("labels_unavailable") or {}).get("required_phrase"))
        .startswith("缺性能通道证据")
        and "物理解释待验证" in str(
            (required_gaps.get("physical_unverified") or {}).get("required_phrase")),
        "缺标签/物理解释缺口短语已配置",
        {"required_gaps": required_gaps})
    add("t8_interface_configured",
        bool((config.get("t8_interface") or {}).get("run_root"))
        and bool((config.get("t8_interface") or {}).get("target_batches")),
        "T8 接口路径与目标批次已配置",
        {"t8_interface": config.get("t8_interface")})
    whitelist_config = whitelist
    forbidden = set(whitelist_config.get("forbidden_field_names") or [])
    add("explanation_f10_forbidden",
        {"labels", "per_sample", "raw_features", "hidden_test", "locked_final"}
        <= forbidden,
        "F10 禁用字段集合保留", {"forbidden_count": len(forbidden)})
    credentials = find_credentials(bundle.raw_texts)
    add("explanation_no_credentials", not credentials,
        "解释配置/Prompt 中无可疑真实凭据", {"findings": credentials})
    return checks


_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{20,}"),
)


def find_credentials(texts: Mapping[str, str]) -> List[Dict[str, str]]:
    findings: List[Dict[str, str]] = []
    for key, text in texts.items():
        for pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                findings.append({"config": key, "kind": "credential_pattern",
                                 "match_prefix": match.group(0)[:6] + "..."})
    return findings


# ---------------------------------------------------------------------------
# T8 diagnosis 契约校验与归一化
# ---------------------------------------------------------------------------

_DIAGNOSIS_REQUIRED_TOP = (
    "schema", "batch", "evidence_class", "quality", "reference", "input",
    "performance", "support", "trigger_hint", "evidence_registry", "flags",
    "physical_hypotheses",
)
_LEGACY_TOP = {"data_quality": "quality", "input_drift": "input"}


def validate_diagnosis_contract(diagnosis: Mapping[str, Any]) -> Dict[str, Any]:
    errors: List[Dict[str, str]] = []
    if not isinstance(diagnosis, Mapping):
        raise ExplanationError(CODE_INVALID_DIAGNOSIS, "diagnosis 必须是 JSON 对象")
    schema_id = str(diagnosis.get("schema", ""))
    if schema_id not in ALLOWED_DIAGNOSIS_SCHEMAS:
        errors.append({"code": "DIAGNOSIS_SCHEMA_UNSUPPORTED", "path": "$.schema",
                       "message": "不支持的 diagnosis schema: {}".format(schema_id)})
    normalized: Dict[str, Any] = dict(diagnosis)
    legacy_used: List[str] = []
    for legacy, canonical in _LEGACY_TOP.items():
        if legacy in normalized and canonical not in normalized:
            normalized[canonical] = normalized[legacy]
            legacy_used.append(legacy)
    missing = [key for key in _DIAGNOSIS_REQUIRED_TOP if key not in normalized]
    if missing:
        errors.append({"code": "DIAGNOSIS_MISSING_FIELDS", "path": "$",
                       "message": "缺少字段: {}".format(missing)})
    batch = normalized.get("batch")
    if not isinstance(batch, Mapping):
        errors.append({"code": "DIAGNOSIS_BATCH_INVALID", "path": "$.batch",
                       "message": "batch 必须是对象"})
    else:
        for key in ("event_id", "unit_id", "arrival_order"):
            if key not in batch:
                errors.append({"code": "DIAGNOSIS_BATCH_MISSING", "path": "$.batch." + key,
                               "message": "缺少 batch.{}".format(key)})
    for key in ("quality", "input", "performance"):
        if not isinstance(normalized.get(key), Mapping):
            errors.append({"code": "DIAGNOSIS_CHANNEL_INVALID",
                           "path": "$." + key,
                           "message": "{} 必须是对象".format(key)})
    registry = normalized.get("evidence_registry")
    if not isinstance(registry, Mapping):
        errors.append({"code": "DIAGNOSIS_REGISTRY_INVALID",
                       "path": "$.evidence_registry",
                       "message": "evidence_registry 必须是对象"})
    else:
        for evidence_id in list(registry.keys())[:200]:
            if not EVIDENCE_ID_PATTERN.match(str(evidence_id)):
                errors.append({"code": "DIAGNOSIS_EVIDENCE_ID_INVALID",
                               "path": "$.evidence_registry." + str(evidence_id),
                               "message": "证据 ID 不符合 ev- 规则"})
                break
    for key in ("flags", "physical_hypotheses"):
        if not isinstance(normalized.get(key), list):
            errors.append({"code": "DIAGNOSIS_LIST_INVALID", "path": "$." + key,
                           "message": "{} 必须是数组".format(key)})
    if errors:
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "diagnosis 契约校验失败", {"errors": errors[:10],
                                                          "legacy_used": legacy_used})
    return {"diagnosis": normalized, "legacy_used": legacy_used,
            "errors": errors}


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for key in keys:
        if key in mapping and mapping.get(key) is not None:
            return mapping[key]
    return None


def normalise_performance(performance: Mapping[str, Any],
                          flags: Sequence[str],
                          support_hint: Optional[int] = None
                          ) -> Tuple[Dict[str, Any], List[str]]:
    """把 T8 performance 归一化为冻结三口径指标；标签不可用时只保留 scored/support_total。"""
    notes: List[str] = []
    flag_set = {str(item) for item in flags}
    scored_value = performance.get("scored")
    if scored_value is None:
        status = str(performance.get("status", ""))
        scored = status in ("DEGRADED", "STABLE") and not (
            flag_set & LABEL_FLAGS)
        notes.append("scored 由 status/flags 推导")
    else:
        scored = bool(scored_value)
    support_total = _as_int(_first_present(
        performance, ("support_total", "support", "n_samples")))
    if support_total is None:
        support_total = _as_int(support_hint)
    metrics: Dict[str, Any] = {"scored": scored, "support_total": support_total}
    if not scored:
        return metrics, notes

    per_class_raw = performance.get("per_class")
    per_class: Dict[str, Dict[str, Any]] = {}
    support_total_for_share = None
    if isinstance(per_class_raw, Mapping):
        for label, item in list(per_class_raw.items())[:6]:
            if not isinstance(item, Mapping):
                continue
            record = {"support": _as_int(item.get("support")),
                      "recall": _as_float(item.get("recall")),
                      "precision": _as_float(item.get("precision"))}
            per_class[str(label)] = record
        for key in ("4", "class4", "class/4"):
            if key in per_class:
                support_total_for_share = per_class[key].get("support")
                break
    for label_key, label in (("class1", "1"), ("class4", "4")):
        block = performance.get(label_key)
        if isinstance(block, Mapping) and label not in per_class:
            per_class[label] = {
                "support": _as_int(block.get("support")),
                "recall": _as_float(block.get("recall")),
                "precision": _as_float(block.get("precision")),
            }
    if per_class:
        metrics["per_class"] = per_class

    support_c4 = _as_int(_first_present(
        performance, ("support_c4", "class4_support", "support_class4")))
    if support_c4 is None:
        support_c4 = support_total_for_share
    if support_c4 is None and isinstance(per_class.get("4"), Mapping):
        support_c4 = per_class["4"].get("support")
    support_share = _as_float(_first_present(
        performance, ("support_share_c4", "support_share_class4",
                      "class4_support_share")))
    if support_share is None and support_c4 is not None and support_total:
        support_share = support_c4 / float(support_total)
        notes.append("support_share_c4 由 support_c4/support_total 复算")
    precision = _as_float(_first_present(
        performance, ("precision_c4", "class4_precision", "precision_class4")))
    false_alarm = _as_float(_first_present(
        performance, ("false_alarm_rate_c4", "class4_false_alarm_rate",
                      "false_alarm_rate_class4")))
    class1_recall = _as_float(_first_present(
        performance, ("class1_recall", "recall_class1")))
    macro_f1 = _as_float(_first_present(
        performance, ("macro_f1", "macro_f1_fixed6", "eval/current/macro_f1")))
    for key, value in (("support_share_c4", support_share),
                       ("precision_c4", precision),
                       ("false_alarm_rate_c4", false_alarm),
                       ("class1_recall", class1_recall),
                       ("macro_f1", macro_f1)):
        if value is not None:
            metrics[key] = round(value, 6)

    misclassification_raw = _first_present(
        performance, ("misclassification", "misclassifications",
                      "error_sources", "confusion_top"))
    if isinstance(misclassification_raw, list):
        items: List[Dict[str, Any]] = []
        for item in misclassification_raw[:8]:
            if not isinstance(item, Mapping):
                continue
            record: Dict[str, Any] = {}
            for key in ("true_class", "pred_class", "from_class", "to_class"):
                if item.get(key) is not None:
                    record[key] = item.get(key)
            if item.get("count") is not None:
                record["count"] = _as_int(item.get("count"))
            if item.get("rate") is not None:
                record["rate"] = _as_float(item.get("rate"))
            if record:
                items.append(record)
        if items:
            metrics["misclassification"] = items
    return metrics, notes


def _normalise_quality(quality: Mapping[str, Any], flags: Sequence[str]
                       ) -> Dict[str, Any]:
    flag_set = {str(item) for item in flags}
    status = str(quality.get("status", "NOT_CHECKED"))
    checks_raw = quality.get("checks")
    checks: List[Dict[str, Any]] = []
    extracted: Dict[str, float] = {}
    if isinstance(checks_raw, list):
        for item in checks_raw[:12]:
            if not isinstance(item, Mapping):
                if isinstance(item, str):
                    checks.append({"check_id": item[:64], "status": "UNKNOWN"})
                continue
            check_id = str(item.get("check_id") or item.get("id") or "")[:64]
            check_status = str(item.get("status", ""))[:24]
            checks.append({"check_id": check_id, "status": check_status})
            value = item.get("value")
            lowered = check_id.lower()
            if isinstance(value, Mapping):
                if "missing" in lowered:
                    number = _as_float(value.get("missing_rate"))
                    if number is None:
                        number = _as_float(value.get("value"))
                    if number is not None:
                        extracted.setdefault("missing_rate", number)
                if "duplicate" in lowered:
                    number = _as_float(value.get("duplicate_rate"))
                    if number is None:
                        number = _as_float(value.get("value"))
                    if number is not None:
                        extracted.setdefault("duplicate_rate", number)
                if "outlier" in lowered:
                    number = _as_float(value.get("outlier_row_rate"))
                    if number is None:
                        number = _as_float(value.get("outlier_rate"))
                    if number is not None:
                        extracted.setdefault("outlier_rate", number)
            elif isinstance(value, (int, float)) and "missing" in lowered:
                extracted.setdefault("missing_rate", float(value))
    block: Dict[str, Any] = {
        "status": status[:32],
        "quality_failed": bool(quality.get("quality_failed"))
        or status.upper() in QUALITY_FAIL_STATUSES
        or "DATA_QUALITY_FAILED" in flag_set,
    }
    for source_key, target_key in (
            ("missing_rate", "missing_rate"),
            ("duplicate_rate", "duplicate_rate"),
            ("outlier_rate", "outlier_rate")):
        value = _as_float(_first_present(quality, (source_key,)))
        if value is None and isinstance(quality.get("rates"), Mapping):
            value = _as_float((quality.get("rates") or {}).get(source_key))
        if value is None:
            value = extracted.get(source_key)
        if value is not None:
            block[target_key] = round(value, 6)
    if not block.get("missing_rate") and isinstance(quality.get("outliers"),
                                                   Mapping):
        count = _as_int((quality.get("outliers") or {}).get("count"))
        if count is not None:
            block["outlier_rate"] = round(min(1.0, max(0.0, float(count))), 6)
    if checks:
        block["checks"] = checks
    return block


def _normalise_input(input_block: Mapping[str, Any],
                     reference: Mapping[str, Any]) -> Dict[str, Any]:
    status = str(input_block.get("status", "INSUFFICIENT")).upper()
    if status not in ("DRIFT", "STABLE", "INSUFFICIENT"):
        status = "INSUFFICIENT"
    block: Dict[str, Any] = {
        "status": status,
        "method": str(input_block.get("method", ""))[:64],
    }
    reference_version = input_block.get("reference_version") or \
        reference.get("version") or reference.get("reference_version") or \
        reference.get("ref_id")
    if reference_version:
        block["reference_version"] = str(reference_version)[:80]
    top_raw = input_block.get("top_features")
    if not isinstance(top_raw, list):
        top_raw = input_block.get("per_feature")
    top: List[Dict[str, Any]] = []
    if isinstance(top_raw, list):
        for item in top_raw[:5]:
            if not isinstance(item, Mapping):
                continue
            record: Dict[str, Any] = {}
            feature = (item.get("feature") or item.get("name")
                       or item.get("feature_name"))
            if feature is not None:
                record["feature"] = str(feature)[:48]
            delta = _first_present(item, ("delta", "value", "mean_shift_iqr",
                                          "stat", "stat_value"))
            if delta is not None:
                record["delta"] = round(_as_float(delta) or 0.0, 6)
            psi = _as_float(item.get("psi"))
            if psi is None:
                psi = _as_float(item.get("stat_cross"))
            if psi is not None:
                record["psi"] = round(psi, 6)
            if item.get("direction") is not None:
                record["direction"] = str(item.get("direction"))[:24]
            if record:
                top.append(record)
    if top:
        block["top_features"] = top
    aggregate_raw = input_block.get("aggregate")
    aggregate: Dict[str, Any] = {}
    if isinstance(aggregate_raw, Mapping):
        for key in ("psi_max", "mean_shift_max"):
            value = _as_float(aggregate_raw.get(key))
            if value is not None:
                aggregate[key] = round(value, 6)
        n_drifted = _as_int(aggregate_raw.get("n_features_drifted"))
        if n_drifted is None:
            n_drifted = _as_int(aggregate_raw.get("score"))
        if n_drifted is not None:
            aggregate["n_features_drifted"] = n_drifted
    if "psi_max" not in aggregate or "n_features_drifted" not in aggregate:
        psi_values = [item["psi"] for item in top if "psi" in item]
        if psi_values and "psi_max" not in aggregate:
            aggregate["psi_max"] = round(max(psi_values), 6)
        if "n_features_drifted" not in aggregate and status == "DRIFT":
            aggregate["n_features_drifted"] = len(top)
    if aggregate:
        block["aggregate"] = aggregate
    return block


def _normalise_trigger(trigger_hint: Any) -> Dict[str, Any]:
    block: Dict[str, Any] = {}
    if isinstance(trigger_hint, Mapping):
        if trigger_hint.get("triggered") is not None:
            block["triggered"] = bool(trigger_hint.get("triggered"))
        if trigger_hint.get("code") is not None:
            block["code"] = str(trigger_hint.get("code"))[:48]
        if trigger_hint.get("reason") is not None:
            block["reason"] = str(trigger_hint.get("reason"))[:240]
    elif isinstance(trigger_hint, str) and trigger_hint:
        block["code"] = trigger_hint[:48]
    return block


def _normalise_physical(hypotheses: Sequence[Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for item in list(hypotheses)[:4]:
        if not isinstance(item, Mapping):
            continue
        status = str(item.get("status", "UNVERIFIED_NO_DATA"))
        if status not in ("VERIFIED", "UNVERIFIED_NO_DATA", "INSUFFICIENT_EVIDENCE"):
            status = "UNVERIFIED_NO_DATA"
        items.append({"text": str(item.get("text", ""))[:160], "status": status})
    return items


def _normalise_registry_entry(entry: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, Mapping):
        return None
    block: Dict[str, Any] = {}
    if entry.get("kind") is not None:
        block["kind"] = str(entry.get("kind"))[:64]
    if entry.get("batch") is not None:
        block["batch"] = str(entry.get("batch"))[:64]
    support = _as_int(entry.get("support"))
    if support is not None:
        block["support"] = support
    value = entry.get("value")
    if isinstance(value, (int, float, bool, str)) or value is None:
        if isinstance(value, str):
            block["value"] = value[:80]
        else:
            block["value"] = value
    reference_version = entry.get("reference_version")
    if reference_version is not None:
        block["reference_version"] = str(reference_version)[:80]
    flags = entry.get("flags")
    if isinstance(flags, list):
        block["flags"] = [str(item)[:40] for item in flags[:6]]
    return block


def _is_forbidden_key(name: str, forbidden_names: set,
                      forbidden_contains: Sequence[str]) -> bool:
    lowered = str(name).lower()
    if lowered in forbidden_names:
        return True
    return any(part in lowered for part in forbidden_contains)


def _scan_forbidden(node: Any, forbidden_names: set,
                    forbidden_contains: Sequence[str],
                    path: str = "$", removed: Optional[List[str]] = None) -> None:
    if removed is None:
        removed = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = "{}.{}".format(path, key)
            if _is_forbidden_key(str(key), forbidden_names, forbidden_contains):
                removed.append(child)
                continue
            _scan_forbidden(value, forbidden_names, forbidden_contains, child, removed)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _scan_forbidden(item, forbidden_names, forbidden_contains,
                            "{}[{}]".format(path, index), removed)


# ---------------------------------------------------------------------------
# 白名单证据包构建
# ---------------------------------------------------------------------------

class DiagnosisEvidenceBuilder:
    """把 T8 diagnosis.json 转成模型可见白名单证据包（不含 labels / 逐样本 / 门控标签）。"""

    def __init__(self, bundle: ExplanationBundle) -> None:
        self.bundle = bundle
        whitelist_config = bundle.decision_bundle.whitelist
        self.whitelist_config = whitelist_config
        self.schema = (whitelist_config.get("diagnosis_summary_schema")
                       or {})
        self.validator = JsonSchemaValidator(self.schema)
        self.forbidden_names = set(whitelist_config.get("forbidden_field_names") or [])
        self.forbidden_names |= set(
            whitelist_config.get("diagnosis_extra_forbidden_field_names") or [])
        self.forbidden_contains = [str(item).lower() for item in
                                   (whitelist_config.get("forbidden_field_name_contains")
                                    or [])]
        self.max_bytes = int(whitelist_config.get("max_summary_bytes", 16384))
        self.round_floats = int(whitelist_config.get("round_floats", 6))
        limits = bundle.config.get("limits") or {}
        self.max_evidence_ids = int(limits.get("max_evidence_ids", 10))
        self.max_history_evidence = int(limits.get("max_history_evidence", 4))

    def _round(self, node: Any) -> Any:
        if isinstance(node, bool):
            return node
        if isinstance(node, float):
            return round(node, self.round_floats)
        if isinstance(node, Mapping):
            return {key: self._round(value) for key, value in node.items()}
        if isinstance(node, list):
            return [self._round(value) for value in node]
        return node

    def build(self, diagnosis: Mapping[str, Any], *, task: str = "gas",
              context: Optional[Mapping[str, Any]] = None,
              history_evidence: Optional[Mapping[str, Any]] = None
              ) -> Tuple[Dict[str, Any], List[str], Dict[str, Any]]:
        report: Dict[str, Any] = {"legacy_used": [], "forbidden_removed": [],
                                  "suppressed_evidence": 0, "notes": []}
        removed: List[str] = []
        _scan_forbidden(diagnosis, self.forbidden_names,
                        self.forbidden_contains, removed=removed)
        report["forbidden_removed"] = removed
        validated = validate_diagnosis_contract(diagnosis)
        report["legacy_used"] = validated["legacy_used"]
        diag = validated["diagnosis"]

        batch = diag.get("batch") or {}
        reference = diag.get("reference") or {}
        flags = [str(item) for item in (diag.get("flags") or [])[:12]]
        performance = diag.get("performance") or {}
        support_hint = _as_int(diag.get("support"))
        metrics, metric_notes = normalise_performance(
            performance, flags, support_hint)
        report["notes"].extend(metric_notes)
        quality = _normalise_quality(diag.get("quality") or {}, flags)
        drift = _normalise_input(diag.get("input") or {}, reference)
        trigger = _normalise_trigger(diag.get("trigger_hint"))
        physical = _normalise_physical(diag.get("physical_hypotheses") or [])

        scored = bool(metrics.get("scored"))
        registry_raw = diag.get("evidence_registry") or {}
        visible_ids: List[str] = []
        evidence_index: Dict[str, Any] = {}
        for evidence_id, entry in list(registry_raw.items()):
            evidence_key = str(evidence_id)
            if not EVIDENCE_ID_PATTERN.match(evidence_key):
                report["suppressed_evidence"] += 1
                continue
            normalised = _normalise_registry_entry(entry)
            if normalised is None:
                continue
            entry_flags = set(str(item) for item in (normalised.get("flags") or []))
            kind = str(normalised.get("kind", "")).lower()
            label_derived = kind.startswith("perf") or kind.startswith("attribution")
            if entry_flags & LABEL_FLAGS and not scored:
                report["suppressed_evidence"] += 1
                continue
            if label_derived and not scored:
                report["suppressed_evidence"] += 1
                continue
            evidence_index[evidence_key] = normalised
            visible_ids.append(evidence_key)
        if isinstance(history_evidence, Mapping):
            history_count = 0
            for evidence_id, entry in history_evidence.items():
                evidence_key = str(evidence_id)
                if history_count >= self.max_history_evidence:
                    break
                if evidence_key in evidence_index:
                    continue
                if not EVIDENCE_ID_PATTERN.match(evidence_key):
                    continue
                normalised = _normalise_registry_entry(entry)
                if normalised is None:
                    continue
                history_count += 1
                evidence_index[evidence_key] = normalised
                visible_ids.append(evidence_key)

        # 证据包本体：metrics/drift/quality/trigger/regression + 服务端控制字段
        pack: Dict[str, Any] = {
            "schema": EXPLANATION_EVIDENCE_SCHEMA,
            "task": str(task),
            "batch": {
                "event_id": str(batch.get("event_id", ""))[:64],
                "unit_id": str(batch.get("unit_id", ""))[:64],
                "arrival_order": _as_int(batch.get("arrival_order")) or 0,
                "evidence_class": str(diag.get("evidence_class", ""))[:48],
            },
            "metrics": metrics,
            "drift": drift,
            "quality": quality,
            "trigger": trigger,
            "evidence_ids": visible_ids,
            "evidence_index": evidence_index,
            "flags": flags,
            "physical_hypotheses": physical,
            "allowed_actions": list(self.bundle.decision_bundle.menu.get("actions") or []),
        }
        if batch.get("model_sha256") is not None:
            pack["batch"]["model_sha256"] = str(batch.get("model_sha256"))[:80]
        reference_version = batch.get("reference_version") or \
            reference.get("version") or reference.get("reference_version")
        if reference_version:
            pack["batch"]["reference_version"] = str(reference_version)[:80]
        if not scored:
            pack["policy_note"] = "反馈缺失/score_only：只可做无标签与质量/输入通道解释；不得声称性能退化"
        menu = MenuRegistry(self.bundle.decision_bundle.menu)
        presets = menu.enabled_presets(task)
        pack["allowed_presets"] = [menu.preset_view(item) for item in presets]
        stable = [dict(item) for item in (menu.static_stable_artifacts or [])
                  if isinstance(item, Mapping)]
        if isinstance(context, Mapping):
            stable.extend([dict(item) for item in
                           (context.get("verified_stable_artifacts") or [])
                           if isinstance(item, Mapping)])
        pack["verified_stable_artifacts"] = [
            {"artifact_id": str(item.get("artifact_id"))[:128],
             "reason": str(item.get("reason", ""))[:120]} for item in stable[:4]]
        if isinstance(context, Mapping):
            sanitized_context = self._sanitise_context(context)
            if sanitized_context:
                pack["context"] = sanitized_context
        pack["evidence_class"] = str(diag.get("evidence_class", ""))[:48]
        pack = self._round(pack)
        errors = self.validator.validate(pack)
        if errors:
            raise ExplanationError(CODE_EVIDENCE_SCHEMA_INVALID,
                                   "白名单证据包不满足 diagnosis_summary_schema",
                                   {"errors": errors[:10], "report": report})
        text = canonical_json(pack)
        if len(text.encode("utf-8")) > self.max_bytes:
            # 先裁历史证据，再裁 evidence_index 的尾部条目
            while history_evidence and len(text.encode("utf-8")) > self.max_bytes:
                removed_id = visible_ids.pop() if visible_ids else None
                if removed_id:
                    evidence_index.pop(removed_id, None)
                    report["suppressed_evidence"] += 1
                text = canonical_json(pack)
                break
            if len(text.encode("utf-8")) > self.max_bytes:
                for evidence_id in list(pack["evidence_index"].keys())[-4:]:
                    pack["evidence_index"].pop(evidence_id, None)
                if pack["evidence_ids"]:
                    pack["evidence_ids"] = pack["evidence_ids"][:8]
                text = canonical_json(pack)
            if len(text.encode("utf-8")) > self.max_bytes:
                raise ExplanationError(CODE_EVIDENCE_TOO_LARGE,
                                       "证据包超出大小上限",
                                       {"bytes": len(text.encode("utf-8")),
                                        "max_bytes": self.max_bytes})
        report["pack_bytes"] = len(text.encode("utf-8"))
        report["pack_sha256"] = sha256_text(text)
        report["visible_evidence_count"] = len(pack["evidence_ids"])
        report["scored"] = scored
        return pack, list(pack["evidence_ids"]), report

    @staticmethod
    def _sanitise_context(context: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        trigger = context.get("trigger")
        if isinstance(trigger, Mapping):
            item: Dict[str, Any] = {}
            if trigger.get("triggered") is not None:
                item["triggered"] = bool(trigger.get("triggered"))
            for key in ("rule_id", "code"):
                if trigger.get(key) is not None:
                    item[key] = str(trigger.get(key))[:64]
            if trigger.get("reason") is not None:
                item["reason"] = str(trigger.get("reason"))[:240]
            if item:
                out["trigger"] = item
        gate = context.get("gate")
        if isinstance(gate, Mapping):
            item = {}
            if gate.get("independent_validation_available") is not None:
                item["independent_validation_available"] = bool(
                    gate.get("independent_validation_available"))
            if gate.get("gate_block_available") is not None:
                item["gate_block_available"] = bool(gate.get("gate_block_available"))
            if gate.get("gate_used_count") is not None:
                item["gate_used_count"] = _as_int(gate.get("gate_used_count")) or 0
            if gate.get("last_gate_decision") is not None:
                item["last_gate_decision"] = str(gate.get("last_gate_decision"))[:16]
            if item:
                out["gate"] = item
        cooldown = context.get("cooldown")
        if isinstance(cooldown, Mapping) and cooldown.get("remaining_events") is not None:
            out["cooldown"] = {"remaining_events": _as_int(
                cooldown.get("remaining_events")) or 0}
        data_scope = context.get("data_scope")
        if isinstance(data_scope, Mapping):
            item = {}
            for key in ("fit_eligible_events", "forbidden_accesses", "roles_allowed"):
                values = data_scope.get(key)
                if isinstance(values, list):
                    item[key] = [str(value)[:64] for value in values[:12]]
            if item:
                out["data_scope"] = item
        budget = context.get("budget")
        if isinstance(budget, Mapping):
            item = {}
            for key in ("provider_calls_remaining", "candidates_remaining",
                        "promotions_remaining", "rollbacks_remaining",
                        "tokens_remaining"):
                value = _as_int(budget.get(key))
                if value is not None:
                    item[key] = value
            if item:
                out["budget"] = item
        return out


# ---------------------------------------------------------------------------
# 解释输出解析 / 语义校验
# ---------------------------------------------------------------------------

def _reject_constant(value: str) -> None:
    raise ValueError("非法 JSON 常量: {}".format(value))


def parse_explanation(raw_text: str, validator: JsonSchemaValidator,
                      max_bytes: int) -> Tuple[Optional[Dict[str, Any]],
                                               List[Dict[str, Any]]]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, [{"code": "EXPLANATION_EMPTY", "path": "$",
                       "message": "模型输出为空"}]
    size = len(raw_text.encode("utf-8"))
    if size > max_bytes:
        return None, [{"code": CODE_EXPLANATION_TOO_LARGE, "path": "$",
                       "message": "输出 {} 字节 > 上限 {}".format(size, max_bytes)}]
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_constant)
    except (TypeError, ValueError) as exc:
        return None, [{"code": CODE_EXPLANATION_NOT_JSON, "path": "$",
                       "message": "不是合法 JSON: {}".format(type(exc).__name__)}]
    if not isinstance(parsed, dict):
        return None, [{"code": CODE_EXPLANATION_NOT_OBJECT, "path": "$",
                       "message": "输出必须是 JSON 对象"}]
    errors = validator.validate(parsed)
    if errors:
        return None, errors
    return parsed, []


def _explanation_texts(explanation: Mapping[str, Any]) -> List[str]:
    texts: List[str] = []
    for item in explanation.get("observed_changes") or []:
        texts.append(str((item or {}).get("description", "")))
    for item in explanation.get("possible_causes") or []:
        texts.append(str((item or {}).get("description", "")))
    for item in explanation.get("evidence_gaps") or []:
        texts.append(str((item or {}).get("description", "")))
    return texts


def _visible_evidence_ids(pack: Mapping[str, Any]) -> set:
    return {str(item) for item in (pack.get("evidence_ids") or [])}


def _labels_unavailable(pack: Mapping[str, Any]) -> bool:
    metrics = pack.get("metrics") or {}
    flags = {str(item) for item in (pack.get("flags") or [])}
    return metrics.get("scored") is not True or bool(flags & LABEL_FLAGS)


def _find_phrase(explanation: Mapping[str, Any], phrase: str) -> bool:
    return any(phrase in text for text in _explanation_texts(explanation))


def check_metric_naming(texts: Iterable[str],
                        rules: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    for text in texts:
        for rule in rules:
            token = str(rule.get("token", ""))
            alias = str(rule.get("required_alias", ""))
            if token and token in text and alias and alias not in text:
                errors.append({
                    "code": CODE_METRIC_NAMING_INCONSISTENT,
                    "path": "$.text",
                    "message": "文本提到「{}」但未使用冻结指标名 {}: {}".format(
                        token, alias, text[:80]),
                })
    return errors


def validate_explanation_semantics(explanation: Mapping[str, Any],
                                   pack: Mapping[str, Any],
                                   menu: MenuRegistry,
                                   config: Mapping[str, Any],
                                   *, require_evidence: bool = True
                                   ) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    visible = _visible_evidence_ids(pack)
    labels_unavailable = _labels_unavailable(pack)
    claim_tokens = [str(item) for item in
                    (config.get("performance_claim_tokens") or [])]
    physical_tokens = [str(item) for item in
                       (config.get("physical_cause_tokens") or [])]
    required_gaps = config.get("required_gaps") or {}
    quality = pack.get("quality") or {}
    physical = list(pack.get("physical_hypotheses") or [])
    quality_rules = config.get("channel_rules") or {}

    # 1) 证据 ID 可见性与引用一致性
    cited_ids: List[str] = []
    for evidence_id in explanation.get("evidence_ids") or []:
        if evidence_id not in visible:
            errors.append({"code": CODE_INVALID_EVIDENCE, "path": "$.evidence_ids",
                           "message": "证据 ID 不在可见集合: {}".format(evidence_id)})
        else:
            cited_ids.append(str(evidence_id))
    if require_evidence and not cited_ids:
        errors.append({"code": CODE_EMPTY_EVIDENCE, "path": "$.evidence_ids",
                       "message": "解释必须至少引用一个可见证据 ID"})
    for bucket in ("observed_changes", "possible_causes"):
        for index, item in enumerate(explanation.get(bucket) or []):
            if not isinstance(item, Mapping):
                continue
            for evidence_id in item.get("evidence_ids") or []:
                if evidence_id not in visible:
                    errors.append({
                        "code": CODE_INVALID_EVIDENCE,
                        "path": "${}[{}].evidence_ids".format(bucket, index),
                        "message": "引用不可见证据: {}".format(evidence_id)})
                elif require_evidence and str(evidence_id) not in cited_ids:
                    errors.append({
                        "code": "CITED_NOT_DECLARED",
                        "path": "${}[{}].evidence_ids".format(bucket, index),
                        "message": "引用的证据未出现在顶层 evidence_ids: {}".format(
                            evidence_id)})

    # 2) 指标命名冻结
    metric_rules = config.get("metric_naming_rules") or []
    texts = _explanation_texts(explanation)
    errors.extend(check_metric_naming(texts, metric_rules))

    # 3) 反馈缺失：不得声称性能退化
    if labels_unavailable:
        for bucket in ("observed_changes", "possible_causes"):
            for index, item in enumerate(explanation.get(bucket) or []):
                if not isinstance(item, Mapping):
                    continue
                description = str(item.get("description", ""))
                channel = str(item.get("channel", ""))
                claimed = [token for token in claim_tokens if token in description]
                if channel == "performance" or claimed:
                    errors.append({
                        "code": CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS,
                        "path": "${}[{}]".format(bucket, index),
                        "message": "反馈缺失时不得声称性能退化/指标下降（命中 {}）".format(
                            claimed or ["channel=performance"])})
        gap_rule = required_gaps.get("labels_unavailable") or {}
        phrase = str(gap_rule.get("required_phrase", "缺性能通道证据"))
        if not _find_phrase(explanation, phrase):
            errors.append({"code": CODE_MISSING_LABELS_GAP,
                           "path": "$.evidence_gaps",
                           "message": "缺性能通道证据缺口未列出: {}".format(phrase)})

    # 4) 物理原因：无数据不得 SUPPORTED，必须写物理解释待验证缺口
    physical_unverified = (not physical) or any(
        str(item.get("status")) != "VERIFIED" for item in physical
        if isinstance(item, Mapping))
    if physical_unverified:
        for index, item in enumerate(explanation.get("possible_causes") or []):
            if not isinstance(item, Mapping):
                continue
            description = str(item.get("description", ""))
            if any(token in description for token in physical_tokens) and \
                    str(item.get("status")) == "SUPPORTED":
                errors.append({
                    "code": CODE_PHYSICAL_CAUSE_UNVERIFIED,
                    "path": "$.possible_causes[{}]".format(index),
                    "message": "无温湿度/浓度/传感器老化数据时物理解释不得标 SUPPORTED"})
        gap_phrase = str((required_gaps.get("physical_unverified") or {}).get(
            "required_phrase", "物理解释待验证"))
        if not _find_phrase(explanation, gap_phrase):
            errors.append({"code": CODE_MISSING_PHYSICAL_GAP,
                           "path": "$.evidence_gaps",
                           "message": "物理解释待验证缺口未列出: {}".format(gap_phrase)})

    # 5) 质量通道失败：不得建议训练/回滚
    if bool(quality.get("quality_failed")):
        action = str((explanation.get("suggested_action") or {}).get("action"))
        blocked = set(quality_rules.get("quality_failure_blocks_actions")
                      or ["UPDATE", "ROLLBACK"])
        if action in blocked:
            errors.append({
                "code": str(quality_rules.get("quality_failure_reason",
                                              CODE_QUALITY_BLOCK_TRAINING)),
                "path": "$.suggested_action.action",
                "message": "质量通道失败只能异常处置，不得建议 {} 训练/回滚".format(action)})

    # 6) 动作语义
    action = str((explanation.get("suggested_action") or {}).get("action"))
    preset_id = (explanation.get("suggested_action") or {}).get("preset_id")
    target = (explanation.get("suggested_action") or {}).get("target")
    if action == "KEEP":
        if preset_id is not None or target is not None:
            errors.append({"code": CODE_KEEP_WITH_TARGET, "path": "$.suggested_action",
                           "message": "KEEP 不得带 preset_id/target"})
    elif action == "UPDATE":
        if preset_id is None:
            errors.append({"code": "MISSING_PRESET", "path": "$.suggested_action",
                           "message": "UPDATE 必须给 preset_id"})
        elif menu.preset(str(preset_id)) is None:
            errors.append({"code": CODE_UNKNOWN_PRESET, "path": "$.suggested_action",
                           "message": "预设未在菜单登记: {}".format(preset_id)})
        elif not bool(menu.preset(str(preset_id)).get("enabled")):
            errors.append({"code": CODE_PRESET_DISABLED, "path": "$.suggested_action",
                           "message": "预设未启用: {}".format(preset_id)})
        elif str(menu.preset(str(preset_id)).get("task")) != str(pack.get("task")):
            errors.append({"code": CODE_PRESET_TASK_MISMATCH,
                           "path": "$.suggested_action",
                           "message": "预设任务与当前任务不一致"})
        if target is not None:
            errors.append({"code": CODE_UPDATE_WITH_TARGET,
                           "path": "$.suggested_action",
                           "message": "UPDATE 不得指定 target"})
    elif action == "ROLLBACK":
        if target is None:
            errors.append({"code": "MISSING_ROLLBACK_TARGET",
                           "path": "$.suggested_action",
                           "message": "ROLLBACK 必须给 target"})
        if preset_id is not None:
            errors.append({"code": CODE_ROLLBACK_WITH_PRESET,
                           "path": "$.suggested_action",
                           "message": "ROLLBACK 不得带 preset_id"})
        stable_ids = {str(item.get("artifact_id")) for item in
                      (pack.get("verified_stable_artifacts") or [])
                      if isinstance(item, Mapping)}
        if target is not None and str(target) not in stable_ids:
            errors.append({"code": CODE_ROLLBACK_TARGET_UNVERIFIED,
                           "path": "$.suggested_action",
                           "message": "回滚目标不是已验证稳定制品"})
        regression = pack.get("regression") or {}
        if not bool(regression.get("detected")):
            errors.append({"code": CODE_ROLLBACK_WITHOUT_EVIDENCE,
                           "path": "$.suggested_action",
                           "message": "缺少退化证据时不得建议回滚"})
    return errors


def _budget_from_context(bundle: ExplanationBundle,
                         context: Optional[Mapping[str, Any]]) -> DecisionBudget:
    base = dict(bundle.decision_bundle.budget.get("limits") or {})
    overrides: Dict[str, Any] = {}
    if isinstance(context, Mapping) and isinstance(context.get("budget"), Mapping):
        budget = context["budget"]
        mapping = {
            "candidates_remaining": "max_candidates",
            "rollbacks_remaining": "max_rollbacks",
            "promotions_remaining": "max_promotions",
            "provider_calls_remaining": "max_provider_calls",
        }
        for source, target in mapping.items():
            value = _as_int(budget.get(source))
            if value is not None:
                overrides[target] = value
    return DecisionBudget(bundle.decision_bundle.budget, overrides or None)


def check_action_permission(explanation: Mapping[str, Any],
                            pack: Mapping[str, Any],
                            bundle: ExplanationBundle,
                            context: Optional[Mapping[str, Any]]
                            ) -> Dict[str, Any]:
    action = str((explanation.get("suggested_action") or {}).get("action"))
    if action == "KEEP":
        return {"allowed": True, "code": CODE_OK, "reasons": [],
                "checks": [{"check_id": "keep_noop", "ok": True, "code": CODE_OK,
                            "detail": "KEEP 无需执行权限"}]}
    if not isinstance(context, Mapping) or not context:
        return {"allowed": False, "code": CODE_NO_GATE_CONTEXT,
                "reasons": [CODE_NO_GATE_CONTEXT],
                "checks": [{"check_id": "gate_context_present", "ok": False,
                            "code": CODE_NO_GATE_CONTEXT,
                            "detail": "缺少触发/门控/数据/预算上下文，动作建议不可执行"}]}
    menu = MenuRegistry(bundle.decision_bundle.menu)
    guard = PermissionGuard(menu)
    guard_pack = {
        "task": pack.get("task"),
        "evidence_ids": list(pack.get("evidence_ids") or []),
        "trigger": dict(context.get("trigger") or {"triggered": False}),
        "gate": dict(context.get("gate") or {
            "independent_validation_available": False}),
        "cooldown": dict(context.get("cooldown") or {"remaining_events": 0}),
        "data_scope": dict(context.get("data_scope") or {
            "fit_eligible_events": [], "forbidden_accesses": []}),
        "allowed_presets": [{"preset_id": str(item.get("preset_id"))}
                            for item in (pack.get("allowed_presets") or [])],
        "verified_stable_artifacts": list(
            pack.get("verified_stable_artifacts") or []),
        "regression": dict(context.get("regression") or {"detected": False}),
    }
    proposal = {
        "action": action,
        "preset_id": (explanation.get("suggested_action") or {}).get("preset_id"),
        "target_artifact": (explanation.get("suggested_action") or {}).get("target"),
        "evidence_ids": list(explanation.get("evidence_ids") or []),
        "reason": "explanation suggested action",
    }
    budget = _budget_from_context(bundle, context)
    return guard.check(proposal, guard_pack, budget)


# ---------------------------------------------------------------------------
# 规则解释（降级/回落，确定性）
# ---------------------------------------------------------------------------

class RuleExplanationGenerator:
    def __init__(self, bundle: ExplanationBundle) -> None:
        self.bundle = bundle
        self.config = bundle.config

    def _pick(self, pack: Mapping[str, Any], keywords: Sequence[str],
              limit: int) -> List[str]:
        visible = [str(item) for item in (pack.get("evidence_ids") or [])]
        index = dict(pack.get("evidence_index") or {})
        lowered = [item.lower() for item in keywords]
        picked: List[str] = []
        for evidence_id in visible:
            meta = index.get(evidence_id) or {}
            haystack = "{} {}".format(evidence_id,
                                      meta.get("kind", "")).lower()
            if any(keyword in haystack for keyword in lowered):
                picked.append(evidence_id)
            if len(picked) >= limit:
                break
        if not picked:
            picked = visible[:limit]
        return picked

    def explain(self, pack: Mapping[str, Any], *,
                reason_code: str, detail: str = "") -> Dict[str, Any]:
        metrics = pack.get("metrics") or {}
        drift = pack.get("drift") or {}
        quality = pack.get("quality") or {}
        flags = [str(item) for item in (pack.get("flags") or [])]
        physical = list(pack.get("physical_hypotheses") or [])
        scored = metrics.get("scored") is True
        quality_ids = self._pick(pack, ("quality", "missing", "duplicate",
                                        "outlier"), 2)
        drift_ids = self._pick(pack, ("drift", "input", "psi", "js"), 2)
        perf_ids = self._pick(pack, ("perf", "support_share", "precision",
                                     "false_alarm", "macro"), 4)
        attribution_ids = self._pick(pack, ("attribution", "misclass",
                                             "confusion"), 2)
        observed: List[Dict[str, Any]] = []
        causes: List[Dict[str, Any]] = []
        gaps: List[Dict[str, Any]] = []
        quality_failed = bool(quality.get("quality_failed"))
        if quality_failed or str(quality.get("status", "")).upper() not in (
                "", "OK", "PASS", "STABLE", "NOT_CHECKED"):
            observed.append({
                "change_id": "rule-quality-channel",
                "channel": "data_quality",
                "description": "规则解释：数据质量通道 status={}（quality）".format(
                    quality.get("status")),
                "evidence_ids": quality_ids[:2],
            })
        if str(drift.get("status")) == "DRIFT":
            top = [str(item.get("feature")) for item in
                   (drift.get("top_features") or [])[:2]
                   if isinstance(item, Mapping) and item.get("feature")]
            observed.append({
                "change_id": "rule-input-drift",
                "channel": "input_drift",
                "description": "规则解释：输入分布偏移（top_features：{}；drift_input）。"
                               .format("、".join(top) or "多个特征"),
                "evidence_ids": drift_ids[:2],
            })
            causes.append({
                "cause_id": "rule-cause-input-drift",
                "description": "输入特征相对冻结参照偏移（drift_input）",
                "status": "SUPPORTED",
                "evidence_ids": drift_ids[:2],
            })
        if scored:
            observed.extend([
                {"change_id": "rule-support-share-c4", "channel": "performance",
                 "description": "规则解释：乙醛真值支持占比 support_share_c4={}".format(
                     _fmt_pct(metrics.get("support_share_c4"))),
                 "evidence_ids": perf_ids[:2]},
                {"change_id": "rule-precision-c4", "channel": "performance",
                 "description": "规则解释：乙醛精确率 precision_c4={}".format(
                     _fmt_pct(metrics.get("precision_c4"))),
                 "evidence_ids": perf_ids[:2]},
                {"change_id": "rule-false-alarm-c4", "channel": "performance",
                 "description": "规则解释：非乙醛误报率 false_alarm_rate_c4={}".format(
                     _fmt_pct(metrics.get("false_alarm_rate_c4"))),
                 "evidence_ids": perf_ids[:2]},
            ])
            causes.insert(0, {
                "cause_id": "rule-cause-class-composition",
                "description": "批次类别构成变化（support_share_c4 变化；与 "
                               "precision_c4/false_alarm_rate_c4 分开陈述）",
                "status": "SUPPORTED",
                "evidence_ids": perf_ids[:2],
            })
            for item in (metrics.get("misclassification") or []):
                true_class = item.get("true_class", item.get("from_class"))
                pred_class = item.get("pred_class", item.get("to_class"))
                if str(true_class) in ("6", "class6") and \
                        str(pred_class) in ("4", "class4"):
                    observed.append({
                        "change_id": "rule-class6-as-class4",
                        "channel": "performance",
                        "description": "规则解释：甲苯（class6）被误判为乙醛（class4）{} 条"
                                       "（attribution 错分计数）".format(item.get("count")),
                        "evidence_ids": (attribution_ids or perf_ids)[:2],
                    })
                    causes.append({
                        "cause_id": "rule-cause-class-boundary",
                        "description": "甲苯与乙醛类别边界混淆（待验证）",
                        "status": "INSUFFICIENT_EVIDENCE",
                        "evidence_ids": (attribution_ids or perf_ids)[:2],
                    })
                    break
        else:
            gaps.append({"gap_id": "rule-gap-performance",
                         "description": "缺性能通道证据：需获准反馈后评分"})
        physical_unverified = (not physical) or any(
            str(item.get("status")) != "VERIFIED" for item in physical
            if isinstance(item, Mapping))
        if physical_unverified:
            causes = causes[:3]
            causes.append({
                "cause_id": "rule-cause-physical-unverified",
                "description": "传感器老化/温湿度/浓度等物理解释缺少对应观测数据"
                               "（UNVERIFIED_NO_DATA）",
                "status": "UNVERIFIED_NO_DATA",
                "evidence_ids": [],
            })
            gaps.append({
                "gap_id": "rule-gap-physical",
                "description": "物理解释待验证：缺少温湿度/浓度/传感器老化数据"
                               "（UNVERIFIED_NO_DATA）",
            })
        cited: List[str] = []
        for item in observed + causes:
            for evidence_id in item.get("evidence_ids") or []:
                if evidence_id not in cited:
                    cited.append(str(evidence_id))
        if not cited:
            cited = [str(item) for item in (pack.get("evidence_ids") or [])[:2]]
        if not cited:
            gaps.append({"gap_id": "rule-gap-no-evidence",
                         "description": "当前批无可见证据 ID，需先补齐 T8 证据注册表"})
        return {
            "observed_changes": observed[:6],
            "possible_causes": causes[:4],
            "evidence_ids": cited[:10],
            "evidence_gaps": gaps[:6],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "{:.2f}%".format(number * 100.0 if abs(number) <= 1.0 else number)


# ---------------------------------------------------------------------------
# 解释器
# ---------------------------------------------------------------------------

class DriftExplainer:
    def __init__(self, bundle: ExplanationBundle, provider: Any, *,
                 run_id: str = "adhoc",
                 audit_log: Optional[DecisionAuditLog] = None,
                 evidence_class: str = "SYNTHETIC_ONLY",
                 output_limit: Optional[int] = None) -> None:
        self.bundle = bundle
        self.provider = provider
        self.run_id = run_id
        self.evidence_class = evidence_class
        self.menu = MenuRegistry(bundle.decision_bundle.menu)
        self.schema_validator = JsonSchemaValidator(bundle.schema)
        self.builder = DiagnosisEvidenceBuilder(bundle)
        self.rule_generator = RuleExplanationGenerator(bundle)
        self.audit = audit_log or DecisionAuditLog(
            None, run_id=run_id, evidence_class=evidence_class)
        self.limits = bundle.config.get("limits") or {}
        self.max_bytes = int(self.limits.get("max_bytes", 12288))
        self.output_limit = (int(self.limits.get("max_output_tokens", 400))
                             if output_limit is None else output_limit)
        self._seq = 0

    # -- 主入口 ----------------------------------------------------------
    def explain(self, diagnosis: Mapping[str, Any], *,
                scenario_id: str = "scenario-01", task: str = "gas",
                context: Optional[Mapping[str, Any]] = None,
                history_evidence: Optional[Mapping[str, Any]] = None,
                diagnosis_path: Optional[str] = None) -> Dict[str, Any]:
        self._seq += 1
        explanation_id = "exp-{}-{:04d}".format(self.run_id, self._seq)
        record: Dict[str, Any] = {
            "schema": EXPLANATION_RECORD_SCHEMA,
            "explanation_id": explanation_id,
            "run_id": self.run_id,
            "scenario_id": scenario_id,
            "task": task,
            "evidence_class": self.evidence_class,
            "contract_id": EXPLANATION_CONTRACT_ID,
            "diagnosis_source": {
                "path": str(diagnosis_path) if diagnosis_path else None,
                "sha256": sha256_text(canonical_json(dict(diagnosis))),
                "schema": str(diagnosis.get("schema", "")),
                "batch": dict(diagnosis.get("batch") or {}),
                "evidence_class": str(diagnosis.get("evidence_class", "")),
            },
            "evidence": {},
            "model_visible_pack": {"sha256": None, "bytes": 0},
            "model_output": {"sha256": None, "bytes": 0, "text_clipped": ""},
            "provider": None,
            "source": "MODEL",
            "fallback": None,
            "validation": {"diagnosis": {}, "structure": {}, "semantics": {},
                           "evidence": {}, "permission": {}},
            "explanation": None,
            "applied_suggested_action": None,
            "permission": {"allowed": None, "code": None, "reasons": [],
                           "checks": []},
            "promotion_performed": False,
            "execution_performed": False,
            "reason_code": CODE_OK,
            "at": utc_now(),
        }
        try:
            pack, visible_ids, build_report = self.builder.build(
                diagnosis, task=task, context=context,
                history_evidence=history_evidence)
        except ExplanationError as exc:
            record["reason_code"] = exc.code
            record["validation"]["diagnosis"] = {
                "ok": False, "errors": [{"code": exc.code,
                                         "message": exc.message}],
                "detail": exc.detail}
            record["source"] = "REJECTED"
            return self._finalize(record, pack=None)
        record["evidence"] = {
            "pack_sha256": build_report.get("pack_sha256"),
            "pack_bytes": build_report.get("pack_bytes"),
            "visible_ids": list(visible_ids),
            "scored": build_report.get("scored"),
            "build_report": build_report,
        }
        record["model_visible_pack"] = {"sha256": build_report.get("pack_sha256"),
                                        "bytes": build_report.get("pack_bytes")}
        record["validation"]["diagnosis"] = {"ok": True, "report": build_report}
        user_json = canonical_json(pack)
        budget = _budget_from_context(self.bundle, context)
        allowed, detail = budget.provider_call_allowed()
        if not allowed:
            return self._fallback(record, pack, CODE_BUDGET_EXCEEDED,
                                  "PROVIDER_BUDGET", detail)
        estimated = approx_tokens(self.bundle.system_prompt) + \
            approx_tokens(user_json) + self.output_limit
        token_ok, token_detail = budget.token_budget_allows(estimated)
        if not token_ok:
            return self._fallback(record, pack, CODE_BUDGET_EXCEEDED,
                                  "TOKEN_BUDGET", token_detail)
        try:
            response = self.provider.propose(self.bundle.system_prompt,
                                             user_json,
                                             output_limit=self.output_limit)
        except ProviderError as exc:
            code = (CODE_PROVIDER_TIMEOUT if exc.code == "PROVIDER_TIMEOUT"
                    else CODE_PROVIDER_DEGRADED)
            record["provider"] = {"error": exc.audit()}
            return self._fallback(record, pack, code, "PROVIDER_DEGRADED",
                                  exc.code)
        record["provider"] = response.audit()
        record["model_output"] = {
            "sha256": response.response_sha256,
            "bytes": len(response.text.encode("utf-8")),
            "text_clipped": response.text[:2048],
        }
        explanation, errors = parse_explanation(response.text,
                                                self.schema_validator,
                                                self.max_bytes)
        record["validation"]["structure"] = {
            "ok": explanation is not None, "errors": errors[:10]}
        if explanation is None:
            return self._fallback(record, pack, CODE_INVALID_PROVIDER_OUTPUT,
                                  "INVALID_OUTPUT", "解释输出结构校验失败")
        semantic_errors = validate_explanation_semantics(
            explanation, pack, self.menu, self.bundle.config)
        record["validation"]["semantics"] = {
            "ok": not semantic_errors, "errors": semantic_errors[:10]}
        record["validation"]["evidence"] = {
            "ok": not any(item["code"] == CODE_INVALID_EVIDENCE
                          for item in semantic_errors),
            "visible_ids": list(visible_ids),
            "cited_ids": list(explanation.get("evidence_ids") or []),
            "errors": [item for item in semantic_errors
                       if item["code"] == CODE_INVALID_EVIDENCE][:6],
        }
        if semantic_errors:
            return self._fallback(record, pack, semantic_errors[0]["code"],
                                  "SEMANTIC_REJECTED",
                                  semantic_errors[0]["message"])
        permission = check_action_permission(explanation, pack, self.bundle,
                                             context)
        record["permission"] = permission
        record["validation"]["permission"] = permission
        if not permission.get("allowed"):
            return self._fallback(record, pack, permission.get("code",
                                                               CODE_INVALID_EXPLANATION),
                                  "PERMISSION_REJECTED",
                                  "; ".join(permission.get("reasons") or []))
        record["explanation"] = explanation
        record["applied_suggested_action"] = dict(
            explanation.get("suggested_action") or {})
        record["reason_code"] = CODE_OK
        record["source"] = "MODEL"
        return self._finalize(record, pack=pack)

    # -- 回落 ------------------------------------------------------------
    def _fallback(self, record: Dict[str, Any], pack: Mapping[str, Any],
                  code: str, fallback_kind: str,
                  detail: str = "") -> Dict[str, Any]:
        explanation = self.rule_generator.explain(pack, reason_code=code,
                                                  detail=detail)
        fallback_errors = validate_explanation_semantics(
            explanation, pack, self.menu, self.bundle.config,
            require_evidence=False)
        record["explanation"] = explanation
        record["applied_suggested_action"] = {"action": "KEEP",
                                              "preset_id": None,
                                              "target": None}
        record["source"] = "RULE_FALLBACK"
        record["fallback"] = {"kind": fallback_kind, "code": code,
                              "detail": str(detail)[:240],
                              "rule_explanation_validation": {
                                  "ok": not fallback_errors,
                                  "errors": fallback_errors[:6]}}
        record["permission"] = {"allowed": False, "code": code,
                                "reasons": [code],
                                "checks": record["validation"].get(
                                    "permission", {}).get("checks", [])}
        record["validation"]["permission"] = record["permission"]
        record["reason_code"] = code
        record["promotion_performed"] = False
        record["execution_performed"] = False
        return self._finalize(record, pack=pack)

    def _finalize(self, record: Dict[str, Any],
                  pack: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        payload = {key: value for key, value in record.items()
                   if key != "record_sha256"}
        appended = self.audit.append(payload)
        record["record_sha256"] = appended["record_sha256"]
        return record


# ---------------------------------------------------------------------------
# T8 诊断读取（index.json / 每批 diagnosis.json）
# ---------------------------------------------------------------------------

def load_t8_index(t8_root: Path) -> Dict[str, Any]:
    root = Path(t8_root)
    index_path = root / "index.json"
    if not index_path.is_file():
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "缺少 T8 index.json: {}".format(index_path))
    index = _read_json_file(index_path)
    if not isinstance(index, Mapping):
        raise ExplanationError(CODE_INVALID_DIAGNOSIS, "T8 index.json 不是对象")
    return dict(index)


def _resolve_t8_path(root: Path, raw: str) -> Optional[Path]:
    """T8 index 中的 diagnosis_path 可能是绝对路径、相对 repo 根或相对 run 根。"""
    if not raw:
        return None
    candidate = Path(raw)
    candidates: List[Path] = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend([
            root / candidate,
            Path.cwd() / candidate,
            root.parents[3] / candidate if len(root.parents) > 3 else candidate,
        ])
    for item in candidates:
        if item.is_file():
            return item
    return None


def load_t8_batches(t8_root: Path,
                    target_units: Sequence[str] = ("gas.batch5", "gas.batch6")
                    ) -> Dict[str, Any]:
    root = Path(t8_root)
    index = load_t8_index(root)
    batches = index.get("batches")
    if not isinstance(batches, list):
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "T8 index.json 缺少 batches 数组")
    merged_registry: Dict[str, Any] = {}
    merged_path = root / "evidence_registry.json"
    if merged_path.is_file():
        merged = _read_json_file(merged_path)
        if isinstance(merged, Mapping):
            merged_registry = dict(merged.get("evidence_ids") or merged)
    result: Dict[str, Any] = {
        "t8_run_id": str(index.get("run_id", "")),
        "run_dir": str(root),
        "batches": {},
        "history_evidence": {},
        "evidence_class": str(index.get("evidence_class", "")),
        "evidence_registry_sha256": (_sha256_path(merged_path)
                                     if merged_path.is_file() else None),
        "index_sha256": _sha256_path(root / "index.json"),
    }
    entries_by_unit = {}
    event_order: List[str] = []
    for item in batches:
        if not isinstance(item, Mapping):
            continue
        unit_id = str(item.get("unit_id", ""))
        entries_by_unit[unit_id] = dict(item)
        if item.get("event_id"):
            event_order.append(str(item.get("event_id")))
    result["event_order"] = event_order
    for unit_id in target_units:
        item = entries_by_unit.get(unit_id)
        if item is None:
            continue
        diagnosis_path = _resolve_t8_path(root,
                                          str(item.get("diagnosis_path", "")))
        if diagnosis_path is None:
            # 兜底：按 run 内标准布局查找
            fallback = root / "diagnosis" / unit_id / "diagnosis.json"
            diagnosis_path = fallback if fallback.is_file() else None
        if diagnosis_path is None:
            continue
        diagnosis = _read_json_file(diagnosis_path)
        registry = diagnosis.get("evidence_registry")
        if not isinstance(registry, Mapping):
            registry = merged_registry
        result["batches"][unit_id] = {
            "unit_id": unit_id,
            "event_id": str(item.get("event_id", "")),
            "arrival_order": _as_int(item.get("arrival_order")),
            "diagnosis_path": str(diagnosis_path),
            "diagnosis_sha256": _sha256_path(diagnosis_path),
            "evidence_ids": list(item.get("evidence_ids") or []),
            "registry_evidence_ids": list(registry.keys())
            if isinstance(registry, Mapping) else [],
            "diagnosis": diagnosis,
            "evidence_registry": dict(registry) if isinstance(registry, Mapping)
            else {},
        }
    if not result["batches"]:
        raise ExplanationError(CODE_INVALID_DIAGNOSIS,
                               "T8 未提供目标批次诊断: {}".format(list(target_units)))
    # 历史证据 = 更早批次 registry 的可见子集（真实 batch5 作为 batch6 的允许历史）
    units_sorted = sorted(result["batches"].keys(),
                          key=lambda unit: result["batches"][unit].get(
                              "arrival_order") or 0)
    for unit_id in units_sorted:
        batch = result["batches"][unit_id]
        if batch is not result["batches"][units_sorted[-1]]:
            result["history_evidence"].update(batch["evidence_registry"])
    return result


# ---------------------------------------------------------------------------
# 合成诊断夹具（SYNTHETIC_ONLY；四场景 + 质量失败/稳定变体）
# ---------------------------------------------------------------------------

def _ev(unit: str, kind: str, payload: Mapping[str, Any]) -> str:
    digest = sha256_text(canonical_json(dict(payload)))[:12]
    return "ev-{}-{}-{}".format(unit, kind, digest)


def build_synthetic_diagnosis(variant: str = "degraded_labels",
                              unit: str = "gas.batch6",
                              event_id: str = "gas-mlp-dev-04",
                              arrival_order: int = 4) -> Dict[str, Any]:
    """构造符合 T8 契约的合成诊断（SYNTHETIC_ONLY），用于四场景与单元测试。"""
    n_samples = 2300 if unit == "gas.batch6" else 197
    support_c4 = 29 if unit == "gas.batch6" else 46
    misclass_count = 399 if unit == "gas.batch6" else 2
    if variant in ("degraded_labels", "explain_normal", "explain_normal_update",
                   "invalid_evidence"):
        scored = True
        performance = {
            "status": "DEGRADED",
            "scored": True,
            "support_total": n_samples,
            "support": n_samples,
            "class4_support": support_c4,
            "support_c4": support_c4,
            "support_share_c4": round(support_c4 / n_samples, 6),
            "precision_c4": 0.0559,
            "class4_precision": 0.0559,
            "class4_recall": 0.0,
            "false_alarm_rate_c4": 0.1783,
            "class4_false_alarm_rate": 0.1783,
            "class1_recall": 0.9091,
            "macro_f1": 0.2664,
            "per_class": {
                "1": {"support": 649, "recall": 0.9091, "precision": 0.3049},
                "4": {"support": support_c4, "recall": 0.0, "precision": 0.0559},
                "6": {"support": 1289, "recall": 0.61, "precision": 0.73},
            },
            "misclassification": [
                {"true_class": 6, "pred_class": 4, "count": misclass_count,
                 "rate": round(misclass_count / 1289.0, 6)},
            ],
        }
        flags: List[str] = []
        quality_status = "OK"
    elif variant in ("unlabeled", "explain_unlabeled", "explain_unlabeled_claim"):
        scored = False
        performance = {"status": "INSUFFICIENT", "scored": False,
                       "support_total": n_samples}
        flags = ["LABEL_UNAVAILABLE"]
        quality_status = "OK"
    elif variant == "quality_fail":
        scored = False
        performance = {"status": "INSUFFICIENT", "scored": False,
                       "support_total": n_samples}
        flags = ["DATA_QUALITY_FAILED", "LABEL_UNAVAILABLE"]
        quality_status = "FAILED_CHECKS"
    elif variant == "stable":
        scored = True
        performance = {
            "status": "STABLE", "scored": True, "support_total": n_samples,
            "support_c4": support_c4,
            "support_share_c4": round(support_c4 / n_samples, 6),
            "precision_c4": 0.9545, "false_alarm_rate_c4": 0.0132,
            "class1_recall": 0.9863, "macro_f1": 0.5939,
            "per_class": {"4": {"support": support_c4, "recall": 0.94,
                                "precision": 0.9545}},
        }
        flags = []
        quality_status = "OK"
    else:
        raise ValueError("未知合成诊断变体: {}".format(variant))

    registry: Dict[str, Any] = {}
    support = support_c4
    registry[_ev(unit, "quality.missing_rate", {"v": 0.0})] = {
        "kind": "quality.missing_rate", "batch": unit, "support": None,
        "value": 0.0, "reference_version": "ref-quality-v1", "flags": []}
    registry[_ev(unit, "drift_input.js", {"top": True})] = {
        "kind": "drift_input.js", "batch": unit, "support": None,
        "value": 0.072, "reference_version": "ref-fatbins-2026-11-12",
        "flags": ["REFERENCE_UNAVAILABLE"] if quality_status != "OK" else []}
    if scored:
        registry[_ev(unit, "perf.support_share_c4", {"v": round(support_c4 / n_samples, 6)})] = {
            "kind": "perf.support_share_c4", "batch": unit, "support": support_c4,
            "value": round(support_c4 / n_samples, 6),
            "reference_version": "gas-fixed6-r2", "flags": []}
        registry[_ev(unit, "perf.precision_c4", {"v": 0.0559})] = {
            "kind": "perf.precision_c4", "batch": unit, "support": support_c4,
            "value": 0.0559, "reference_version": "gas-fixed6-r2", "flags": []}
        registry[_ev(unit, "perf.false_alarm_rate_c4", {"v": 0.1783})] = {
            "kind": "perf.false_alarm_rate_c4", "batch": unit,
            "support": n_samples - support_c4, "value": 0.1783,
            "reference_version": "gas-fixed6-r2", "flags": []}
        registry[_ev(unit, "perf.macro_f1", {"v": 0.2664})] = {
            "kind": "perf.macro_f1", "batch": unit, "support": n_samples,
            "value": 0.2664, "reference_version": "gas-fixed6-r2", "flags": []}
        registry[_ev(unit, "attribution.class6_to_class4",
                     {"count": misclass_count})] = {
            "kind": "attribution.class6_to_class4", "batch": unit,
            "support": misclass_count, "value": misclass_count,
            "reference_version": "gas-fixed6-r2", "flags": []}
    else:
        registry[_ev(unit, "perf.unavailable", {"scored": False})] = {
            "kind": "perf.unavailable", "batch": unit, "support": None,
            "value": None, "reference_version": "gas-fixed6-r2",
            "flags": ["LABEL_UNAVAILABLE"]}
    if variant == "quality_fail":
        registry[_ev(unit, "quality.duplicate_rate", {"v": 0.12})] = {
            "kind": "quality.duplicate_rate", "batch": unit, "support": None,
            "value": 0.12, "reference_version": "ref-quality-v1",
            "flags": ["DATA_QUALITY_FAILED"]}
    return {
        "schema": DIAGNOSIS_SCHEMA_ID,
        "batch": {
            "event_id": event_id, "unit_id": unit,
            "arrival_order": arrival_order,
            "model_sha256": "sha256:" + "3" * 64,
            "reference_version": "ref-fatbins-2026-11-12",
        },
        "evidence_class": "SYNTHETIC_ONLY",
        "quality": {
            "status": quality_status,
            "quality_failed": quality_status == "FAILED_CHECKS",
            "missing_rate": 0.0,
            "duplicate_rate": 0.12 if quality_status == "FAILED_CHECKS" else 0.0,
            "outlier_rate": 0.0,
            "checks": [
                {"check_id": "schema_fields", "status": "PASS"},
                {"check_id": "duplicates", "status": "FAIL"
                 if quality_status == "FAILED_CHECKS" else "PASS"},
            ],
        },
        "reference": {"version": "ref-fatbins-2026-11-12",
                      "hash": "sha256:" + "4" * 64},
        "input": {
            "status": "DRIFT" if variant != "stable" else "STABLE",
            "method": "PSI/JS（冻结分箱）",
            "top_features": [
                {"feature": "f001", "delta": 0.31, "psi": 0.42,
                 "direction": "UP"},
                {"feature": "f023", "delta": -0.18, "psi": 0.29,
                 "direction": "DOWN"},
            ],
            "aggregate": {"psi_max": 0.42, "n_features_drifted": 17},
        },
        "performance": performance,
        "support": n_samples,
        "trigger_hint": {
            "triggered": variant not in ("unlabeled", "explain_unlabeled",
                                         "explain_unlabeled_claim",
                                         "quality_fail", "stable"),
            "code": "TRIGGERED" if variant not in (
                "unlabeled", "explain_unlabeled", "explain_unlabeled_claim",
                "quality_fail", "stable") else "NO_TRIGGER",
            "reason": "合成夹具 trigger_hint：仅提示，不替代门控",
        },
        "evidence_registry": registry,
        "flags": flags,
        "physical_hypotheses": [
            {"text": "传感器老化/温湿度/浓度变化导致响应漂移", "status": "UNVERIFIED_NO_DATA"},
        ],
    }


def build_synthetic_context(*, allow_update: bool = True,
                            candidates_remaining: int = 2) -> Dict[str, Any]:
    return {
        "trigger": {"triggered": bool(allow_update),
                    "rule_id": "gas-mlp-e0e2-trigger-r1",
                    "code": "TRIGGERED" if allow_update else "NO_TRIGGER",
                    "reason": "合成上下文：仅供解释器动作许可校验"},
        "gate": {"independent_validation_available": True,
                 "gate_block_available": False, "gate_used_count": 0,
                 "last_gate_decision": "NONE"},
        "cooldown": {"remaining_events": 0},
        "data_scope": {"fit_eligible_events": ["gas-mlp-dev-01",
                                                "gas-mlp-dev-02",
                                                "gas-mlp-dev-03"],
                       "forbidden_accesses": [],
                       "roles_allowed": ["init_fit", "dev_stream"]},
        "budget": {"candidates_remaining": int(candidates_remaining)},
    }
