"""通用候选门控记录（Lead 2026-11-12 冻结的 gate_decision 字段契约）。

职责边界
--------
- 本模块只做「候选门控记录」：把父/候选的指标、支持数、冻结门控规则落盘为统一
  ``gate_decision`` 结构，逐条件记录「实际值 / 阈值 / 是否满足 / 首个失败条件」。
- ``decision`` 支持三值 ``STAGE | REJECT | DEFER``（手册语义）；但**气体候选门控沿用
  r1/r2 已冻结语义，只输出 PASS/REJECT**（PASS 映射 STAGE，不产生 DEFER；支持不足判
  REJECT 并记录原因）。映射由 :func:`gas_candidate_gate` 提供，不改变 r1/r2 判定逻辑。
- 监测的 ALERT / ROLLBACK 是**独立监测状态机**（见 ``harness/gas_closedloop_monitor.py``），
  绝不写入本结构的 ``decision`` 字段；``promotion`` / ``rollback`` 子对象只记录
  "该候选门控所关联的晋升/回退事实引用"，不代表监测状态。
- 本模块不读取数据、不执行训练/晋升；纯记录与校验。

字段契约（与 Lead 消息逐字对齐）::

    gate_decision = {
      gate_id, task, gate_batch_id, gate_batch_role,
      parent_artifact_sha256, candidate_artifact_sha256, candidate_id,
      n, support:{min_samples, key_group_support{}},
      conditions:[{id, kind:"support"|"delta", metric, parent, candidate, delta,
                   threshold, op, satisfied}],
      first_failed, all_failed[], decision:"STAGE"|"REJECT"|"DEFER",
      delta_units, epsilon_units, precision_denominator,
      evidence_sha256, decided_at,
      promotion:{eligible, effective_from_event, blocked_reason},
      rollback:{checked, trigger_batch, e0_value, champ_value, threshold,
                before_sha256, after_sha256, effective_from_event}
    }
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from zhixun_engine.harness.authority import canonical_json, sha256_text, utc_now

SCHEMA = "zxe-gate-decision/1.0"
DECISIONS = ("STAGE", "REJECT", "DEFER")
GAS_DECISION_MAP = {"STAGE": "PASS", "REJECT": "REJECT", "DEFER": "REJECT"}
DEFAULT_DELTA_UNITS = "absolute_metric_delta"
DEFAULT_EPSILON_UNITS = "absolute_margin_tolerance"
DEFAULT_PRECISION_DENOMINATOR = "predicted_positive_support（precision 分母=预测为正的样本数；为 0 时按 0 处理）"

REQUIRED_FIELDS = (
    "gate_id", "task", "gate_batch_id", "gate_batch_role",
    "parent_artifact_sha256", "candidate_artifact_sha256", "candidate_id",
    "n", "support", "conditions", "first_failed", "all_failed", "decision",
    "delta_units", "epsilon_units", "precision_denominator",
    "evidence_sha256", "decided_at", "promotion", "rollback",
)
SUPPORT_FIELDS = ("min_samples", "key_group_support")
CONDITION_FIELDS = ("id", "kind", "metric", "parent", "candidate", "delta",
                    "threshold", "op", "satisfied")
PROMOTION_FIELDS = ("eligible", "effective_from_event", "blocked_reason")
ROLLBACK_FIELDS = ("checked", "trigger_batch", "e0_value", "champ_value",
                   "threshold", "before_sha256", "after_sha256",
                   "effective_from_event")


class GateDecisionError(ValueError):
    """门控记录不满足契约。"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _compare(actual: Optional[float], op: str, threshold: float,
             epsilon: float = 1e-12) -> bool:
    if actual is None:
        return False
    if op == ">=":
        return actual >= threshold - epsilon
    if op == "<=":
        return actual <= threshold + epsilon
    if op == ">":
        return actual > threshold + epsilon
    if op == "<":
        return actual < threshold - epsilon
    if op == "==":
        return abs(actual - threshold) <= epsilon
    raise GateDecisionError("未知比较符: {!r}".format(op))


def _support_conditions(rule: Mapping[str, Any], *,
                        min_samples: int, support: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """支持条件：min_samples + 每类/关键组支持数下限。"""
    conditions: List[Dict[str, Any]] = []
    minimum = int(rule.get("min_samples", min_samples))
    conditions.append({
        "id": "min_samples", "kind": "support", "metric": "n",
        "parent": None, "candidate": int(min_samples), "delta": None,
        "threshold": minimum, "op": ">=",
        "satisfied": bool(int(min_samples) >= minimum),
    })
    for key, threshold in sorted((rule.get("key_group_support") or {}).items()):
        actual = int((support or {}).get(str(key), 0))
        conditions.append({
            "id": "support__{}".format(key), "kind": "support",
            "metric": "support__{}".format(key),
            "parent": None, "candidate": actual, "delta": None,
            "threshold": int(threshold), "op": ">=",
            "satisfied": bool(actual >= int(threshold)),
        })
    return conditions


def _delta_conditions(rule: Mapping[str, Any], *,
                      parent_metrics: Mapping[str, Any],
                      candidate_metrics: Mapping[str, Any],
                      metric_map: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """收益/保护条件：候选 metric − parent metric 与阈值比较。"""
    conditions: List[Dict[str, Any]] = []
    mapping = dict(metric_map or {})
    for condition_id, spec in sorted((rule.get("conditions") or {}).items()):
        metric = str(spec.get("metric") or mapping.get(condition_id) or condition_id)
        parent_value = _as_float(spec.get("parent",
                                         parent_metrics.get(metric)))
        candidate_value = _as_float(spec.get("candidate",
                                             candidate_metrics.get(metric)))
        delta = None
        if parent_value is not None and candidate_value is not None:
            delta = candidate_value - parent_value
        threshold = float(spec["threshold"])
        op = str(spec.get("op") or ">=")
        epsilon = float(spec.get("epsilon", 1e-12))
        # 默认：id 以 delta_ 开头 → 比较变化量；否则比较候选绝对值
        # （例如 r1/r2 的 precision_class4_min 是 precision_c4 ≥ 0.25）。
        mode = str(spec.get("mode") or
                   ("delta" if str(condition_id).startswith("delta_")
                    else "absolute"))
        if mode == "delta":
            satisfied = _compare(delta, op, threshold, epsilon)
        else:
            satisfied = _compare(candidate_value, op, threshold, epsilon)
        conditions.append({
            "id": str(condition_id), "kind": "delta", "mode": mode,
            "metric": metric,
            "parent": parent_value, "candidate": candidate_value,
            "delta": delta, "threshold": threshold, "op": op,
            "satisfied": bool(satisfied),
        })
    return conditions


def build_gate_decision(
    *,
    gate_id: str,
    task: str,
    gate_batch_id: str,
    gate_batch_role: str,
    parent_artifact_sha256: str,
    candidate_artifact_sha256: str,
    candidate_id: str,
    n: int,
    support_rule: Mapping[str, Any],
    support: Mapping[str, Any],
    delta_rule: Mapping[str, Any],
    parent_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    metric_map: Optional[Mapping[str, str]] = None,
    delta_units: str = DEFAULT_DELTA_UNITS,
    epsilon_units: str = DEFAULT_EPSILON_UNITS,
    precision_denominator: str = DEFAULT_PRECISION_DENOMINATOR,
    promotion: Optional[Mapping[str, Any]] = None,
    rollback: Optional[Mapping[str, Any]] = None,
    decided_at: Optional[str] = None,
    decision_override: Optional[str] = None,
) -> Dict[str, Any]:
    """构建统一 gate_decision；条件顺序 = 支持条件在前、delta 条件在后。"""
    conditions = _support_conditions(support_rule, min_samples=int(n),
                                     support=support)
    conditions.extend(_delta_conditions(delta_rule,
                                        parent_metrics=parent_metrics,
                                        candidate_metrics=candidate_metrics,
                                        metric_map=metric_map))
    failed = [item["id"] for item in conditions if not item["satisfied"]]
    decision = "STAGE" if not failed else "REJECT"
    if decision_override is not None:
        if decision_override not in DECISIONS:
            raise GateDecisionError("非法 decision: {!r}".format(decision_override))
        decision = decision_override
    record: Dict[str, Any] = {
        "gate_id": str(gate_id),
        "task": str(task),
        "gate_batch_id": str(gate_batch_id),
        "gate_batch_role": str(gate_batch_role),
        "parent_artifact_sha256": str(parent_artifact_sha256),
        "candidate_artifact_sha256": str(candidate_artifact_sha256),
        "candidate_id": str(candidate_id),
        "n": int(n),
        "support": {"min_samples": int(support_rule.get("min_samples", n)),
                    "key_group_support": dict(support or {})},
        "conditions": conditions,
        "first_failed": failed[0] if failed else None,
        "all_failed": failed,
        "decision": decision,
        "delta_units": delta_units,
        "epsilon_units": epsilon_units,
        "precision_denominator": precision_denominator,
        "decided_at": decided_at or _utc_now(),
        "promotion": dict(promotion or {
            "eligible": False, "effective_from_event": None,
            "blocked_reason": "NOT_DECIDED_IN_THIS_RECORD"}),
        "rollback": dict(rollback or {
            "checked": False, "trigger_batch": None, "e0_value": None,
            "champ_value": None, "threshold": None, "before_sha256": None,
            "after_sha256": None, "effective_from_event": None}),
    }
    record["evidence_sha256"] = _evidence_sha256(record)
    return record


def _evidence_sha256(record: Mapping[str, Any]) -> str:
    stable = {key: value for key, value in record.items()
              if key not in ("evidence_sha256", "decided_at")}
    return sha256_text(canonical_json(stable))


def validate_gate_decision(record: Mapping[str, Any]) -> None:
    """契约校验；不通过抛 GateDecisionError（不静默降级）。"""
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise GateDecisionError("gate_decision 缺少字段: {}".format(missing))
    if record["decision"] not in DECISIONS:
        raise GateDecisionError("非法 decision: {!r}".format(record["decision"]))
    support = record["support"]
    if not isinstance(support, Mapping) or any(
            field not in support for field in SUPPORT_FIELDS):
        raise GateDecisionError("support 字段契约不完整: {}".format(support))
    conditions = record["conditions"]
    if not isinstance(conditions, list) or not conditions:
        raise GateDecisionError("conditions 必须为非空列表")
    failed: List[str] = []
    for condition in conditions:
        missing_fields = [field for field in CONDITION_FIELDS
                          if field not in condition]
        if missing_fields:
            raise GateDecisionError("condition 缺少字段: {} ({})".format(
                missing_fields, condition.get("id")))
        if condition["kind"] not in ("support", "delta"):
            raise GateDecisionError("condition.kind 非法: {!r}".format(
                condition["kind"]))
        if not isinstance(condition["satisfied"], bool):
            raise GateDecisionError("condition.satisfied 必须为 bool")
        if not condition["satisfied"]:
            failed.append(str(condition["id"]))
    if list(record["all_failed"]) != failed:
        raise GateDecisionError("all_failed 与实际不满足条件不一致")
    expected_first = failed[0] if failed else None
    if record["first_failed"] != expected_first:
        raise GateDecisionError("first_failed 与条件不一致")
    expected_decision = "STAGE" if not failed else "REJECT"
    if record["decision"] not in (expected_decision, "DEFER"):
        raise GateDecisionError("decision 与条件不一致: {} vs {}".format(
            record["decision"], expected_decision))
    if record["decision"] == "DEFER" and not failed:
        raise GateDecisionError("DEFER 必须带明确未满足/不可判条件")
    for field, expected in (("promotion", PROMOTION_FIELDS),
                            ("rollback", ROLLBACK_FIELDS)):
        block = record.get(field)
        if not isinstance(block, Mapping) or any(
                key not in block for key in expected):
            raise GateDecisionError("{} 字段契约不完整".format(field))
    if record.get("evidence_sha256") != _evidence_sha256(record):
        raise GateDecisionError("evidence_sha256 与记录内容不一致（记录被修改）")


def gas_candidate_gate(record: Mapping[str, Any]) -> Dict[str, Any]:
    """气体候选门控：三值记录 → r1/r2 冻结的 PASS/REJECT 语义映射。

    - ``STAGE`` → ``PASS``（手册 STAGE 的等价）；``REJECT``/``DEFER`` → ``REJECT``；
    - 支持不足导致的失败不产生 DEFER（与 r1/r2 一致：判 REJECT 并记录原因）；
    - 不修改 record 的 ``decision`` 字段（保留三值记录），只返回映射结果。
    """
    validate_gate_decision(record)
    mapped = GAS_DECISION_MAP[record["decision"]]
    return {
        "gate_id": record["gate_id"],
        "decision": mapped,
        "tri_state": record["decision"],
        "first_failed": record["first_failed"],
        "all_failed": list(record["all_failed"]),
        "support_insufficient": bool(
            any(item["id"] == "min_samples" or item["kind"] == "support"
                for item in record["conditions"] if not item["satisfied"])),
        "mapping": {"STAGE": "PASS", "REJECT": "REJECT", "DEFER": "REJECT"},
        "note": "气体候选门控沿用 r1/r2 冻结语义：只有 PASS/REJECT，不产生 DEFER。",
    }


def build_monitor_rollback_reference(*, checked: bool,
                                     trigger_batch: Optional[str] = None,
                                     e0_value: Optional[float] = None,
                                     champ_value: Optional[float] = None,
                                     threshold: Optional[float] = None,
                                     before_sha256: Optional[str] = None,
                                     after_sha256: Optional[str] = None,
                                     effective_from_event: Optional[str] = None
                                     ) -> Dict[str, Any]:
    """主动门控记录中的 rollback 子对象（不是监测状态机；只引用事实）。"""
    return {
        "checked": bool(checked), "trigger_batch": trigger_batch,
        "e0_value": e0_value, "champ_value": champ_value,
        "threshold": threshold, "before_sha256": before_sha256,
        "after_sha256": after_sha256,
        "effective_from_event": effective_from_event,
    }
