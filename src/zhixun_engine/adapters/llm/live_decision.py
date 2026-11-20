"""Live drift-stream 的真实 Qwen 决策引擎（PyTRiO 原生 SDK）。

职责：把统一执行器 ``harness/live_runner.py`` 的决策入口（``policy="qwen"``）接到真实
Qwen 提案，同时保证：

1. **授权守卫优先于网络**：真实项目诊断摘要外发未授权。只有「证据类别 = SYNTHETIC_ONLY
   且实际事件源身份也是合成源」时才允许外发；两者不一致直接 fail-closed；A_SIMULATED /
   真实数据源只有显式设置 ``ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1`` 才允许外发。
2. **聚合证据最小化**：从 diagnosis/row/menu/history/budget 构造 ≤900 token 的聚合证据包，
   包含逐类错分（per_class + 混淆矩阵）、输入漂移摘要、历史候选/门控/晋升结果、剩余预算、
   **决策时点预算机会成本/决策视野（``opportunity_cost``，v2 新增，仅协议结构+计数器）**、
   含 description 的菜单项；``evidence_ids`` 严格是 ``diagnosis.evidence_ids`` 的子集。
   不含逐样本特征、标签、门控批标签或任何凭据。
3. **预算硬上限**：Qwen 逻辑调用次数与 Token 上限来自 drift 配置 ``budget.max_qwen_calls``
   / ``budget.max_qwen_tokens``，并叠加 Provider 自身预算；耗尽后不再发起任何请求。
4. **失败分类**：超时/非法 JSON/截断/Provider 不可用/证据越界/预算耗尽都返回结构化
   ``status`` + ``reason_code``，由执行器统一回落规则并记录。本引擎从不返回 TRAIN/KEEP 的
   伪造结果——模型没给出合法动作就是回退，不代替模型决策。
5. **usage/audit 落 run 目录**：Provider 审计 JSONL（脱敏，无凭据）+ 本引擎
   ``decisions/qwen_calls.jsonl`` / ``decisions/qwen_usage.json``；每次调用登记
   prompt_sha256 / usage / finish_reason。

设计约束（与任务一致）：真实 Qwen 提案不能直接晋升，必须经执行器五级校验 →
训练许可 → 候选训练 → 下一事件前向门控；本模块只产出提案与审计，不执行训练/晋升。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REAL_EVIDENCE_ENV = "ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED"
LIVE_ENV = "ZHIXUN_LLM_ENABLE_LIVE"
AUTHORIZED_EVIDENCE_CLASS = "SYNTHETIC_ONLY"
EVIDENCE_SCHEMA = "zxe-live-qwen-evidence/2.0"
REPORT_SCHEMA = "zxe-live-qwen-usage/1.0"
DEFAULT_MAX_EVIDENCE_TOKENS = 900
DEFAULT_MAX_EVIDENCE_IDS = 8
MAX_HISTORY_EVENTS = 4
MAX_CANDIDATE_HISTORY = 3

BASE_SYSTEM_PROMPT = (
    "你是工业模型演进决策器。只能从给定动作集合中选择一个动作，"
    "只能引用给定证据 ID，只能选择已登记的训练预设。"
    "只输出一个 JSON 对象，不要输出任何其他文字。")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _round(value: Any, digits: int = 4) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def estimate_tokens(payload: Any) -> int:
    """保守 Token 估算：CJK 字符按 1 token、其余字符按 1/3 token 计。"""

    if isinstance(payload, str):
        text = payload
    else:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    cjk = sum(1 for char in text if ord(char) >= 0x2E80)
    other = len(text) - cjk
    return int(cjk + (other + 2) // 3)


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _append_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _primary(metrics: Mapping[str, Any]) -> Optional[float]:
    display = dict(metrics.get("display") or {})
    for key in ("primary", "macro_f1_fixed6", "rmse"):
        value = display.get(key, metrics.get(key))
        number = _round(value)
        if number is not None:
            return number
    return None


def _metric_label(metrics: Mapping[str, Any]) -> str:
    display = dict(metrics.get("display") or {})
    return str(display.get("metric") or "")


class LiveQwenDecisionEngine:
    """真实 Qwen 决策引擎（执行器 ``_decide`` 的 qwen 分支调用）。"""

    def __init__(self, *, config: Optional[Mapping[str, Any]] = None,
                 provider: Optional[Any] = None,
                 config_path: Optional[Path] = None,
                 run_dir: Optional[Path] = None,
                 max_evidence_tokens: Optional[int] = None,
                 live_enabled: Optional[bool] = None,
                 real_evidence_authorized: Optional[bool] = None) -> None:
        self.config = dict(config or {})
        decision_cfg = dict(self.config.get("decision") or {})
        qwen_cfg = dict(decision_cfg.get("qwen") or {})
        self.run_dir = Path(run_dir) if run_dir else None
        if provider is None:
            from zhixun_engine.adapters.llm.native_provider import (
                DEFAULT_CONFIG_PATH,
                NativePyTrioProvider,
            )

            provider = NativePyTrioProvider(
                config_path=Path(config_path) if config_path
                else DEFAULT_CONFIG_PATH,
                evidence_dir=(self.run_dir / "audit"
                              if self.run_dir else None))
        self.provider = provider
        self.max_evidence_tokens = int(
            max_evidence_tokens if max_evidence_tokens is not None
            else qwen_cfg.get("max_evidence_tokens",
                              DEFAULT_MAX_EVIDENCE_TOKENS))
        self.max_evidence_ids = int(qwen_cfg.get("max_evidence_ids",
                                                 DEFAULT_MAX_EVIDENCE_IDS))
        self.context_note = str(qwen_cfg.get("context_note") or "").strip()
        self._live_override = live_enabled
        self._authorized_override = real_evidence_authorized
        budget = dict(self.config.get("budget") or {})
        self.max_calls = int(budget.get("max_qwen_calls", 0) or 0)
        self.max_tokens = int(budget.get("max_qwen_tokens", 0) or 0)
        self.calls: List[Dict[str, Any]] = []
        self.guard_blocks: List[Dict[str, Any]] = []
        self.proposal_records: List[Dict[str, Any]] = []
        self._last_valid_decision: Optional[str] = None
        self._decision_dir = (self.run_dir / "decisions"
                              if self.run_dir else None)
        self._config_source_kind = str(
            (self.config.get("source") or {}).get("kind") or "")

    # ------------------------------------------------------------------
    # 环境/授权/预算状态
    # ------------------------------------------------------------------
    def _live_enabled(self) -> bool:
        if self._live_override is not None:
            return bool(self._live_override)
        return os.environ.get(LIVE_ENV) == "1"

    def _real_evidence_authorized(self) -> bool:
        if self._authorized_override is not None:
            return bool(self._authorized_override)
        return os.environ.get(REAL_EVIDENCE_ENV) == "1"

    def _usage_json(self) -> Dict[str, Any]:
        usage = getattr(self.provider, "usage", None)
        if usage is None:
            return {}
        if hasattr(usage, "to_json"):
            return dict(usage.to_json())
        return dict(usage)

    def _tokens_used(self) -> int:
        return int(self._usage_json().get("total_tokens") or 0)

    def _system_prompt(self) -> str:
        prompt = BASE_SYSTEM_PROMPT
        if self.context_note:
            prompt = prompt + "\n运行上下文：" + self.context_note
        return prompt

    def _source_identity(self, passed: Optional[Mapping[str, Any]]
                         ) -> Dict[str, Any]:
        if isinstance(passed, Mapping) and passed:
            identity = dict(passed)
            identity.setdefault("origin", "runtime")
            return identity
        # 未注入运行时事件源身份时按配置保守推断并标注 origin，执行器正常路径总会注入。
        config_synthetic = "synthetic" in self._config_source_kind.lower()
        return {"kind": self._config_source_kind or "unknown",
                "synthetic": bool(config_synthetic),
                "origin": "config",
                "driver_source_checks": {}}

    # ------------------------------------------------------------------
    # 守卫（任何失败都在网络之前返回，由执行器回落规则）
    # ------------------------------------------------------------------
    def _guard_block(self, *, event: Any, reason_code: str,
                     reason: str, detail: Mapping[str, Any],
                     evidence_class: str,
                     source_identity: Mapping[str, Any]) -> Dict[str, Any]:
        record = {
            "schema": "zxe-live-qwen-guard/1.0",
            "event_id": str(getattr(event, "event_id", "")),
            "reason_code": reason_code,
            "reason": reason,
            "evidence_class": evidence_class,
            "source_identity": dict(source_identity),
            "detail": dict(detail),
            "network_used": False,
            "at": _utc_now(),
        }
        self.guard_blocks.append(record)
        if self._decision_dir is not None:
            event_id = record["event_id"] or "event"
            _write_json(self._decision_dir
                        / "{}-qwen-guard.json".format(event_id), record)
        return {"status": "BLOCKED", "reason_code": reason_code,
                "decision": None, "source": "PYTRIO_GUARD",
                "reason": reason, "guard": record}

    def _guard(self, *, event: Any, diagnosis: Mapping[str, Any],
               row: Mapping[str, Any],
               source_identity: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        evidence_class = str(diagnosis.get("evidence_class")
                             or self.config.get("evidence_class") or "UNKNOWN")
        evidence_synthetic = evidence_class == AUTHORIZED_EVIDENCE_CLASS
        source_synthetic = bool(source_identity.get("synthetic"))
        identity = {"evidence_class": evidence_class,
                    "source_kind": source_identity.get("kind"),
                    "source_synthetic": source_synthetic,
                    "origin": source_identity.get("origin")}
        if evidence_synthetic != source_synthetic:
            return self._guard_block(
                event=event, reason_code="EVIDENCE_CLASS_SOURCE_MISMATCH",
                reason=("证据类别（{}）与实际事件源身份不一致，拒绝外发任何证据；"
                        "请检查 config.source.kind 与执行器注入的 driver/source"
                        ).format(evidence_class),
                detail=identity, evidence_class=evidence_class,
                source_identity=source_identity)
        if not source_synthetic and not self._real_evidence_authorized():
            return self._guard_block(
                event=event,
                reason_code="EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED",
                reason=("真实项目诊断摘要外发未授权：当前事件源为真实/模拟数据（{}），"
                        "只有 SYNTHETIC_ONLY 合成证据允许真实 Qwen 外发；"
                        "如已获授权需显式设置 ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1"
                        ).format(source_identity.get("kind")),
                detail=identity, evidence_class=evidence_class,
                source_identity=source_identity)
        if not bool(row.get("judgeable")):
            return self._guard_block(
                event=event, reason_code="EVENT_UNJUDGEABLE",
                reason="反馈不可判：不向真实 Qwen 发起请求，直接回落规则 KEEP",
                detail={"availability": row.get("availability")},
                evidence_class=evidence_class,
                source_identity=source_identity)
        if not self._live_enabled():
            return self._guard_block(
                event=event, reason_code="LIVE_CALLS_DISABLED",
                reason="真实调用开关未开（ZHIXUN_LLM_ENABLE_LIVE 未为 1）",
                detail={"live_env": LIVE_ENV},
                evidence_class=evidence_class,
                source_identity=source_identity)
        readiness: Dict[str, Any] = {}
        if hasattr(self.provider, "readiness"):
            try:
                readiness = dict(self.provider.readiness(live_enabled=True))
            except Exception as error:  # noqa: BLE001
                readiness = {"ready": False,
                             "error": "{}: {}".format(type(error).__name__,
                                                      error)}
        if not bool(readiness.get("ready")):
            return self._guard_block(
                event=event, reason_code="PROVIDER_NOT_CONFIGURED",
                reason="Provider 未就绪（解释器/桥接/开关），不发请求",
                detail={"readiness": readiness},
                evidence_class=evidence_class,
                source_identity=source_identity)
        if len(self.calls) >= self.max_calls:
            return self._guard_block(
                event=event, reason_code="BUDGET_EXHAUSTED",
                reason="Qwen 逻辑调用预算已用尽: {}/{}".format(
                    len(self.calls), self.max_calls),
                detail={"calls_used": len(self.calls),
                        "call_limit": self.max_calls},
                evidence_class=evidence_class,
                source_identity=source_identity)
        if self._tokens_used() >= self.max_tokens:
            return self._guard_block(
                event=event, reason_code="BUDGET_EXHAUSTED",
                reason="Qwen Token 预算已用尽: {}/{}".format(
                    self._tokens_used(), self.max_tokens),
                detail={"tokens_used": self._tokens_used(),
                        "token_limit": self.max_tokens},
                evidence_class=evidence_class,
                source_identity=source_identity)
        return None

    # ------------------------------------------------------------------
    # 证据包（≤900 token，聚合、无逐样本数据）
    # ------------------------------------------------------------------
    def _performance(self, diagnosis: Mapping[str, Any],
                     row: Mapping[str, Any]) -> Dict[str, Any]:
        scores = dict(row.get("scores") or {})
        e2 = dict(scores.get("E2") or {})
        e0 = dict(scores.get("E0") or {})
        performance = dict(diagnosis.get("performance") or {})
        primary2 = _primary(e2) if e2 else _round(
            performance.get("macro_f1"))
        primary0 = _primary(e0) if e0 else _round(
            performance.get("static_macro_f1"))
        if primary2 is None:
            primary2 = _round(performance.get("rmse"))
        if primary0 is None:
            primary0 = _round(performance.get("static_rmse"))
        delta = (round(primary2 - primary0, 4)
                 if primary2 is not None and primary0 is not None else None)
        label = _metric_label(e2) or str(performance.get("metric") or
                                         "macro_f1_fixed6")
        support = None
        display = dict(e2.get("display") or {})
        if display.get("support") is not None:
            support = int(display["support"])
        elif row.get("n_samples") is not None:
            support = int(row["n_samples"])
        packed: Dict[str, Any] = {
            "metric": label,
            "E2": primary2,
            "E0_static": primary0,
            "delta": delta,
            "support": support,
        }
        # 任务关键子指标（存在才带，保持聚合；分类/回归共用）
        for source_key, short in (
                ("class4_precision", "class4_precision"),
                ("class4_recall", "class4_recall"),
                ("false_alarm_rate_c4", "class4_false_alarm_rate"),
                ("class1_recall", "class1_recall"),
                ("class6_to_class4_rate", "class6_to_class4_rate"),
                ("precision_c4", "class4_precision"),
                ("recall_c4", "class4_recall"),
                ("mae", "mae"),
                ("overestimate_rate", "overestimate_rate"),
                ("overestimate_p95", "overestimate_p95"),
                ("worst_group_rmse", "worst_group_rmse")):
            for container in (display, performance, e2):
                if container.get(source_key) is not None:
                    packed.setdefault(short, _round(container[source_key]))
                    break
        if e2.get("accuracy") is not None:
            packed.setdefault("accuracy", _round(e2["accuracy"]))
        return packed

    def _misclassification(self, row: Mapping[str, Any],
                           diagnosis: Optional[Mapping[str, Any]] = None
                           ) -> Dict[str, Any]:
        def _slim_classes(entries: Any) -> List[Dict[str, Any]]:
            slim: List[Dict[str, Any]] = []
            for entry in entries or []:
                if not isinstance(entry, Mapping):
                    continue
                slim.append({
                    "class": entry.get("class"),
                    "support": entry.get("support"),
                    "recall": _round(entry.get("recall")),
                    "precision": _round(entry.get("precision")),
                    "f1": _round(entry.get("f1")),
                    "misclassified": entry.get("misclassified"),
                })
            return slim

        explicit = row.get("misclassification")
        if isinstance(explicit, Mapping) and isinstance(
                explicit.get("E2"), Mapping):
            arm = dict(explicit["E2"])
            static = dict(explicit.get("E0") or {})
            return {
                "source": "sealed_predictions",
                "labels": list(arm.get("labels") or []),
                "confusion_matrix": arm.get("confusion_matrix"),
                "row_true_col_pred": True,
                "n_samples": arm.get("n_samples"),
                "n_errors": arm.get("n_errors"),
                "error_rate": arm.get("error_rate"),
                "per_class": _slim_classes(arm.get("per_class")),
                "top_confusions": list(arm.get("top_confusions") or [])[:5],
                "static_arm": {
                    "n_errors": static.get("n_errors"),
                    "error_rate": static.get("error_rate"),
                } if static else None,
            }
        # 兼容来自 driver 评分结构（气体：classes + confusion_matrix）
        scores = dict(row.get("scores") or {})
        for arm_id in ("E2", "E0"):
            metrics = dict(scores.get(arm_id) or {})
            classes = dict(metrics.get("classes") or {})
            if not classes:
                continue
            labels = sorted(classes, key=lambda item: int(item))
            matrix = metrics.get("confusion_matrix")
            if isinstance(matrix, Mapping):
                matrix = matrix.get("matrix")
            per_class = []
            for label in labels:
                entry = dict(classes[label] or {})
                support = entry.get("support")
                true_positive = entry.get("true_positive")
                per_class.append({
                    "class": "class{}".format(label),
                    "support": support,
                    "recall": _round(entry.get("recall")),
                    "precision": _round(entry.get("precision")),
                    "f1": _round(entry.get("f1")),
                    "misclassified": (None if support is None
                                      or true_positive is None else
                                      int(support) - int(true_positive)),
                })
            top_confusions: List[Dict[str, Any]] = []
            if isinstance(matrix, list):
                for row_index, true_label in enumerate(labels):
                    if row_index >= len(matrix):
                        break
                    for col_index, pred_label in enumerate(labels):
                        row_values = matrix[row_index] or []
                        if col_index >= len(row_values):
                            continue
                        count = int(row_values[col_index] or 0)
                        if row_index != col_index and count:
                            top_confusions.append({
                                "true": "class{}".format(true_label),
                                "pred": "class{}".format(pred_label),
                                "count": count})
                top_confusions.sort(
                    key=lambda item: (-item["count"], item["true"],
                                      item["pred"]))
            n_samples = metrics.get("n_samples")
            accuracy = metrics.get("accuracy")
            error_rate = (round(1.0 - float(accuracy), 4)
                          if accuracy is not None else None)
            return {
                "source": "driver_score_{}".format(arm_id),
                "labels": ["class{}".format(item) for item in labels],
                "confusion_matrix": matrix,
                "row_true_col_pred": True,
                "n_samples": n_samples,
                "n_errors": (round(float(error_rate) * int(n_samples))
                             if error_rate is not None and n_samples else None),
                "error_rate": error_rate,
                "per_class": per_class,
                "top_confusions": top_confusions[:5],
            }
        # 回归任务（B/C）：无逐类混淆矩阵，降级为误差/高估聚合摘要。
        performance = dict((diagnosis or {}).get("performance") or {})
        scores = dict(row.get("scores") or {})
        display2 = dict((scores.get("E2") or {}).get("display") or {})
        display0 = dict((scores.get("E0") or {}).get("display") or {})
        rmse2 = _round(display2.get("primary"))
        if rmse2 is None:
            rmse2 = _round(performance.get("rmse"))
        rmse0 = _round(display0.get("primary"))
        if rmse0 is None:
            rmse0 = _round(performance.get("static_rmse"))
        over2 = _round(display2.get("overestimate_rate"))
        if over2 is None:
            over2 = _round(performance.get("overestimate_rate"))
        over0 = _round(display0.get("overestimate_rate"))
        if over0 is None:
            over0 = _round(performance.get("static_overestimate_rate"))
        if any(value is not None for value in (rmse2, rmse0, over2, over0)):
            relative_delta = (round((rmse2 - rmse0) / rmse0, 4)
                              if rmse2 is not None and rmse0 else None)
            return {
                "source": "regression_error_summary",
                "status": "NO_CONFUSION_MATRIX",
                "metric": "rmse",
                "E2_rmse": rmse2,
                "E0_rmse": rmse0,
                "relative_delta": relative_delta,
                "mae": _round(display2.get("mae")
                              or performance.get("mae")),
                "overestimate_rate": over2,
                "E0_overestimate_rate": over0,
                "overestimate_p95": _round(
                    display2.get("overestimate_p95")
                    or performance.get("overestimate_p95")),
                "worst_group_rmse": _round(
                    display2.get("worst_group_rmse")
                    or performance.get("worst_group_rmse")),
                "support": (int(display2["support"])
                            if display2.get("support") is not None
                            else performance.get("support")),
                "note": "回归任务无逐类混淆矩阵，降级为误差/高估聚合摘要",
            }
        return {"status": "UNAVAILABLE",
                "note": "该事件评分未提供逐类错分结构（非分类任务或反馈不可判）"}

    def _input_drift(self, diagnosis: Mapping[str, Any]) -> Dict[str, Any]:
        drift = dict(diagnosis.get("input_drift") or {})
        packed: Dict[str, Any] = {
            "status": str(drift.get("status")
                          or ("OBSERVED" if drift else "UNAVAILABLE"))}
        for key in ("n_rows", "n_features", "mean_row", "std_row",
                    "feature_abs_mean", "row_std_mean", "psi_mean", "js_mean",
                    "note"):
            if drift.get(key) is not None:
                packed[key] = drift[key]
        top_features = []
        for item in list(drift.get("top_features") or [])[:5]:
            if not isinstance(item, Mapping):
                continue
            top_features.append({
                "feature": item.get("feature"),
                "mean": _round(item.get("mean"), 6),
                "abs_mean": _round(item.get("abs_mean"), 6),
                "std": _round(item.get("std"), 6),
            })
        packed["top_features"] = top_features
        return packed

    def _event_history(self, history: Optional[Sequence[Mapping[str, Any]]]
                       ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for item in list(history or [])[-MAX_HISTORY_EVENTS:]:
            scores = dict(item.get("scores") or {})
            e2 = dict(scores.get("E2") or {})
            e0 = dict(scores.get("E0") or {})
            rows.append({
                "event_id": item.get("event_id"),
                "judgeable": bool(item.get("judgeable")),
                "E2": _primary(e2) if e2 else None,
                "E0": _primary(e0) if e0 else None,
            })
        return rows

    def _candidate_history(self, context: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        context = dict(context or {})
        promotions = {str(item.get("candidate_id")): dict(item)
                      for item in context.get("promotions") or []}
        rows: List[Dict[str, Any]] = []
        candidates = list((context.get("candidates") or []))[
            -MAX_CANDIDATE_HISTORY:]
        for record in candidates:
            record = dict(record or {})
            candidate_id = str(record.get("candidate_id"))
            promo = promotions.get(candidate_id) or {}
            gate = dict(record.get("gate_verdict") or {})
            detail = dict(gate.get("detail") or {})
            preset = dict(record.get("preset") or {})
            rows.append({
                "candidate_id": candidate_id,
                "preset": preset.get("preset_id"),
                "status": (promo.get("status")
                           or record.get("status")),
                "gate": record.get("gate_decision") or gate.get("decision"),
                "delta_macro_f1": _round(detail.get("delta_macro_f1")),
                "effective_event": (promo.get("effective_event_id")
                                    or record.get("effective_event_id")),
            })
        for candidate_id, promo in list(promotions.items())[
                -MAX_CANDIDATE_HISTORY:]:
            if any(row["candidate_id"] == candidate_id for row in rows):
                continue
            rows.append({"candidate_id": candidate_id,
                         "status": promo.get("status"),
                         "effective_event": promo.get("effective_event_id")})
        return {"candidates": rows}

    def _budget_remaining(self, live_budget: Optional[Mapping[str, Any]]
                          ) -> Dict[str, Any]:
        live = dict(live_budget or {})
        limits = dict(live.get("limits") or {})
        used = dict(live.get("used") or {})
        return {
            "candidates_used": int(used.get("candidates", 0) or 0),
            "candidates_limit": limits.get("max_total_candidates"),
            "promotions_used": int(used.get("promotions", 0) or 0),
            "promotions_limit": limits.get("max_promotions"),
            "rollbacks_used": int(used.get("rollbacks", 0) or 0),
            "rollbacks_limit": limits.get("max_rollbacks"),
            "qwen_calls_used": len(self.calls),
            "qwen_calls_limit": self.max_calls,
            "qwen_tokens_used": self._tokens_used(),
            "qwen_tokens_limit": self.max_tokens,
        }

    def _opportunity_cost(self, *, event: Any,
                          history: Optional[Sequence[Mapping[str, Any]]],
                          live_budget: Optional[Mapping[str, Any]]
                          ) -> Dict[str, Any]:
        """决策时点的预算机会成本/决策视野（v2 新增，additive）。

        只用**决策时点已知的协议结构与计数器**，不读未来标签、未来评分或候选质量：

        - ``events_total``：仅当 ``config.events`` 预注册了事件清单时取 ``len``，否则 null；
        - ``events_scored``：决策发生在事件 k 评分之后（执行器 ``_decide`` 顺序保证），
          以传入的 history（score_rows，含当前事件）行数为主；无 history 时回退
          ``event.arrival_order``；
        - ``events_remaining`` = events_total - events_scored；
        - ``remaining_candidates/promotions`` = 预算上限 - 已用（预算字段缺失则 null）；
        - ``train_now`` / ``wait_one_event``：按预注册协议结构推算
          「训练 → 下一事件前向门控 → 再下一事件生效（晋升只从门控后的下一事件生效）」，
          给出 门控事件序号（gate）、生效事件序号（effective）、
          可被新冠军影响的未来已评分批数（future，生效事件及之后仍会被评分的事件数）、
          该场景训练后剩余候选数（cand_left）。
          训练发生时即消耗 1 个候选（与门控结果无关）；若预注册事件流已无未来事件，
          执行器会跳过训练（candidates 不消耗），故 gate/effective 为 null 且 cand_left 不减。

        门控事件序号按已评分事件数 k 的相对位置（k+1、k+2…）计，与 pack 的 ``event_index``
        语义一致（dev_stream 事件的 arrival_order）。本字段不构成未来信息泄漏。
        """

        scored_rows = [item for item in (history or [])
                       if isinstance(item, Mapping)]
        arrival_order = int(getattr(event, "arrival_order", 0) or 0)
        events_scored = len(scored_rows) or arrival_order
        config_events = self.config.get("events")
        events_total = (len(config_events)
                        if isinstance(config_events, (list, tuple))
                        and config_events else None)
        events_remaining = (max(0, events_total - events_scored)
                            if events_total is not None else None)
        live = dict(live_budget or {})
        limits = dict(live.get("limits") or {})
        used = dict(live.get("used") or {})
        candidates_limit = limits.get("max_total_candidates")
        promotions_limit = limits.get("max_promotions")
        remaining_candidates = (
            max(0, int(candidates_limit) - int(used.get("candidates", 0) or 0))
            if candidates_limit is not None else None)
        remaining_promotions = (
            max(0, int(promotions_limit) - int(used.get("promotions", 0) or 0))
            if promotions_limit is not None else None)

        def _scenario(*, train_offset: int) -> Dict[str, Any]:
            # 在事件 k+offset 训练：门控 = k+offset+1，生效 = 门控+1。
            gate_event = events_scored + train_offset + 1
            effective_event = gate_event + 1
            feasible = events_total is None or gate_event <= events_total
            gate = gate_event if feasible else None
            effective = (effective_event if feasible and (
                events_total is None or effective_event <= events_total)
                else None)
            if events_total is None:
                future_affected: Optional[int] = None
            elif feasible:
                future_affected = max(0, events_total - effective_event + 1)
            else:
                future_affected = 0
            if remaining_candidates is None:
                candidates_after: Optional[int] = None
            elif feasible:
                candidates_after = max(0, remaining_candidates - 1)
            else:
                candidates_after = remaining_candidates
            return {"gate": gate, "effective": effective,
                    "future": future_affected,
                    "cand_left": candidates_after}

        return {
            "events_total": events_total,
            "events_scored": events_scored,
            "events_remaining": events_remaining,
            "remaining_candidates": remaining_candidates,
            "remaining_promotions": remaining_promotions,
            "train_now": _scenario(train_offset=0),
            "wait_one_event": _scenario(train_offset=1),
        }

    def _menu_presets(self, menu: Mapping[str, Any]) -> List[Dict[str, Any]]:
        fit_rule = dict(self.config.get("fit_rule") or {})
        registered = {str(item.get("preset_id")): dict(item)
                      for item in fit_rule.get("presets") or []
                      if isinstance(item, Mapping) and item.get("preset_id")}
        asked = [str(item) for item in menu.get("menu_presets") or []]
        if not asked:
            asked = list(registered)
        presets: List[Dict[str, Any]] = []
        for preset_id in asked:
            if preset_id not in registered:
                continue
            spec = registered[preset_id]
            entry: Dict[str, Any] = {
                "preset_id": preset_id,
                "description": str(
                    spec.get("description")
                    or "已登记训练预设（未提供描述）")}
            if spec.get("epochs") is not None:
                entry["epochs"] = spec.get("epochs")
            presets.append(entry)
        return presets

    def build_evidence_pack(self, *, task_key: str, event: Any,
                            diagnosis: Mapping[str, Any],
                            row: Mapping[str, Any], menu: Mapping[str, Any],
                            history: Optional[Sequence[Mapping[str, Any]]] = None,
                            live_budget: Optional[Mapping[str, Any]] = None,
                            candidate_context: Optional[Mapping[str, Any]] = None
                            ) -> Dict[str, Any]:
        diagnosis = dict(diagnosis or {})
        row = dict(row or {})
        menu = dict(menu or {})
        diagnosis_sha = str(diagnosis.get("diagnosis_sha256") or "")
        evidence_ids = [str(item) for item in
                        diagnosis.get("evidence_ids") or []][
            : self.max_evidence_ids]
        performance = self._performance(diagnosis, row)
        performance["misclassification"] = self._misclassification(
            row, diagnosis)
        pack: Dict[str, Any] = {
            "schema": EVIDENCE_SCHEMA,
            "pack_id": _sha256_text(
                "{}|{}|{}".format(event.event_id, diagnosis_sha,
                                  EVIDENCE_SCHEMA))[:16],
            "task_key": str(task_key),
            "event_id": str(event.event_id),
            "event_index": int(event.arrival_order),
            "evidence_class": str(diagnosis.get("evidence_class")
                                  or self.config.get("evidence_class")
                                  or "UNKNOWN"),
            "data_scope": "aggregate_only",
            "performance": performance,
            "input_drift": self._input_drift(diagnosis),
            "trigger_hint": diagnosis.get("trigger_hint"),
            "diagnosis": {"diagnosis_sha256": diagnosis_sha[:16]
                          if diagnosis_sha else None},
            "event_history": self._event_history(history),
            "candidate_history": self._candidate_history(candidate_context),
            "budget_remaining": self._budget_remaining(live_budget),
            "opportunity_cost": self._opportunity_cost(
                event=event, history=history, live_budget=live_budget),
            "menu": {
                "actions": [str(item).upper() for item in
                            menu.get("menu_actions") or ["KEEP", "TRAIN"]],
                "presets": self._menu_presets(menu),
            },
            "evidence_ids": evidence_ids,
        }
        if self.context_note:
            pack["run_context"] = self.context_note
        return self._fit_pack(pack)

    def _fit_pack(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        """按保守估算压到 ≤max_evidence_tokens；必需聚合字段不丢，压不下则抛错。"""

        packed = json.loads(json.dumps(pack, ensure_ascii=False))
        estimate = estimate_tokens(packed)
        if estimate <= self.max_evidence_tokens:
            packed["_token_estimate"] = estimate
            return packed
        # 轻度压缩：只裁可选条目的条目数，逐类错分/混淆矩阵/漂移/预算/菜单保留。
        packed["event_history"] = packed.get("event_history", [])[-2:]
        performance = dict(packed.get("performance") or {})
        misclassification = dict(performance.get("misclassification") or {})
        if misclassification.get("top_confusions"):
            misclassification["top_confusions"] = \
                misclassification["top_confusions"][:3]
            performance["misclassification"] = misclassification
            packed["performance"] = performance
        candidate_history = dict(packed.get("candidate_history") or {})
        candidate_history["candidates"] = \
            list(candidate_history.get("candidates") or [])[-2:]
        packed["candidate_history"] = candidate_history
        estimate = estimate_tokens(packed)
        if estimate <= self.max_evidence_tokens:
            packed["_token_estimate"] = estimate
            return packed
        # 中度压缩：去掉可选的事件历史/触发提示/运行上下文，候选只留最近一条必需字段。
        for key in ("event_history", "trigger_hint", "run_context",
                    "diagnosis"):
            packed.pop(key, None)
        candidates = list((packed.get("candidate_history") or {})
                          .get("candidates") or [])[-1:]
        required_candidate_keys = ("candidate_id", "preset", "status",
                                   "gate", "effective_event")
        packed["candidate_history"] = {
            "candidates": [{key: item.get(key)
                            for key in required_candidate_keys}
                           for item in candidates]}
        if isinstance((packed.get("performance") or {}).get(
                "misclassification"), Mapping):
            performance = dict(packed["performance"])
            misclassification = dict(performance["misclassification"])
            misclassification.pop("top_confusions", None)
            misclassification.pop("static_arm", None)
            performance["misclassification"] = misclassification
            packed["performance"] = performance
        estimate = estimate_tokens(packed)
        if estimate <= self.max_evidence_tokens:
            packed["_token_estimate"] = estimate
            return packed
        raise ValueError(
            "EVIDENCE_PACK_OVERSIZE: 压缩后仍超过 max_evidence_tokens={} "
            "（估算 {}）".format(self.max_evidence_tokens, estimate))

    # ------------------------------------------------------------------
    # 提案入口（执行器调用）
    # ------------------------------------------------------------------
    def propose(self, *, task_key: str, event: Any,
                diagnosis: Mapping[str, Any], row: Mapping[str, Any],
                menu: Mapping[str, Any],
                history: Optional[Sequence[Mapping[str, Any]]] = None,
                live_budget: Optional[Mapping[str, Any]] = None,
                candidate_context: Optional[Mapping[str, Any]] = None,
                source_identity: Optional[Mapping[str, Any]] = None
                ) -> Dict[str, Any]:
        identity = self._source_identity(source_identity)
        blocked = self._guard(event=event, diagnosis=diagnosis, row=row,
                              source_identity=identity)
        if blocked is not None:
            return blocked
        try:
            pack = self.build_evidence_pack(
                task_key=task_key, event=event, diagnosis=diagnosis, row=row,
                menu=menu, history=history, live_budget=live_budget,
                candidate_context=candidate_context)
        except ValueError as error:
            reason_code = str(error).split(":", 1)[0] or "EVIDENCE_PACK_INVALID"
            return self._guard_block(
                event=event, reason_code=reason_code,
                reason=str(error), detail={},
                evidence_class=str(diagnosis.get("evidence_class") or ""),
                source_identity=identity)
        allowed_ids = {str(item) for item in
                       diagnosis.get("evidence_ids") or []}
        pack_ids = {str(item) for item in pack.get("evidence_ids") or []}
        if not pack_ids or not pack_ids.issubset(allowed_ids):
            return self._guard_block(
                event=event, reason_code="EVIDENCE_ID_SUBSET_VIOLATION",
                reason="证据 ID 不是 diagnosis.evidence_ids 的非空子集",
                detail={"pack_ids": sorted(pack_ids),
                        "allowed_count": len(allowed_ids)},
                evidence_class=str(diagnosis.get("evidence_class") or ""),
                source_identity=identity)
        provider_menu = {
            "menu_actions": list(pack["menu"]["actions"]),
            "menu_presets": [item["preset_id"]
                             for item in pack["menu"]["presets"]],
        }
        system_prompt = self._system_prompt()
        prompt_sha = _sha256_text(_compact_json({
            "system_prompt": system_prompt,
            "evidence_pack": pack,
            "provider_menu": provider_menu,
        }))
        call_index = len(self.calls) + 1
        call_record: Dict[str, Any] = {
            "call_index": call_index,
            "event_id": str(event.event_id),
            "at": _utc_now(),
            "prompt_sha256": prompt_sha,
            "system_prompt_sha256": _sha256_text(system_prompt),
            "evidence_pack_id": pack.get("pack_id"),
            "evidence_ids": sorted(pack_ids),
            "evidence_ids_subset": True,
            "evidence_class": str(pack.get("evidence_class")),
            "source_identity": dict(identity),
            "pack_token_estimate": pack.get("_token_estimate"),
            "network_used": True,
            "status": "ATTEMPTED",
        }
        self.calls.append(call_record)
        started = time.perf_counter()
        try:
            result = self.provider.propose(
                evidence_pack=pack, menu=provider_menu,
                system_prompt=system_prompt)
        except Exception as error:  # noqa: BLE001 - Provider 异常统一回落
            elapsed = round(time.perf_counter() - started, 3)
            call_record.update({
                "status": "FAILED",
                "reason_code": "PROVIDER_DEGRADED",
                "error": "{}: {}".format(type(error).__name__, error),
                "latency_s": elapsed})
            self._flush_call(call_record, event, pack)
            return {"status": "FAILED",
                    "reason_code": "PROVIDER_DEGRADED",
                    "decision": None, "source": "PYTRIO",
                    "reason": "Provider 异常，回落规则",
                    "call": dict(call_record)}
        elapsed = round(time.perf_counter() - started, 3)
        result = dict(result or {})
        status = str(result.get("status") or "FAILED")
        reason_code = str(result.get("reason_code") or "PROVIDER_DEGRADED")
        proposal = result.get("proposal")
        usage = dict(result.get("usage") or self._usage_json())
        call_record.update({
            "status": status,
            "reason_code": reason_code,
            "latency_s": elapsed,
            "usage": usage,
            "finish_reason": result.get("finish_reason"),
            "text_sha256": result.get("text_sha256"),
            "text_length": result.get("text_length"),
            "model_id": result.get("model_id"),
            "response_status": result.get("status"),
            "network_used": True,
        })
        self._flush_call(call_record, event, pack)
        if not isinstance(proposal, Mapping):
            call_record["proposal"] = None
            return {"status": status, "reason_code": reason_code,
                    "decision": None, "source": "PYTRIO",
                    "reason": "模型未给出合法 JSON 提案，回落规则",
                    "call": dict(call_record)}
        proposal_payload = dict(proposal)
        proposal_payload["source"] = "PYTRIO"
        proposal_payload["proposal_status"] = status
        proposal_payload.setdefault("reason_code", reason_code)
        proposal_payload["evidence_pack_id"] = pack.get("pack_id")
        proposal_payload["call_index"] = call_index
        proposal_payload["prompt_sha256"] = prompt_sha
        decision = str(proposal_payload.get("decision") or "").upper()
        if decision:
            self._last_valid_decision = decision
        call_record["proposal"] = proposal_payload
        self.proposal_records.append({
            "event_id": str(event.event_id),
            "decision": decision or None,
            "preset_id": proposal_payload.get("preset_id"),
            "evidence_ids": list(proposal_payload.get("evidence_ids") or []),
            "reason": proposal_payload.get("reason"),
            "status": status,
            "reason_code": reason_code,
            "call_index": call_index,
            "prompt_sha256": prompt_sha,
            "usage": usage,
        })
        if self._decision_dir is not None:
            _write_json(self._decision_dir / "{}-qwen-proposal.json".format(
                str(event.event_id)), {
                    "event_id": str(event.event_id),
                    "recorded_at": _utc_now(),
                    "evidence_pack": pack,
                    "provider_menu": provider_menu,
                    "system_prompt_sha256": _sha256_text(system_prompt),
                    "call": call_record,
                })
        return proposal_payload

    def _flush_call(self, call_record: Mapping[str, Any], event: Any,
                    pack: Mapping[str, Any]) -> None:
        record = dict(call_record)
        record.setdefault("event_id", str(getattr(event, "event_id", "")))
        record.pop("proposal", None)
        if self._decision_dir is not None:
            _append_jsonl(self._decision_dir / "qwen_calls.jsonl", [record])

    # ------------------------------------------------------------------
    # 报告（写入 run 目录；不含凭据）
    # ------------------------------------------------------------------
    def report(self) -> Dict[str, Any]:
        provider_payload: Dict[str, Any] = {}
        if hasattr(self.provider, "sanitized_config"):
            try:
                provider_payload = dict(self.provider.sanitized_config())
            except Exception:  # noqa: BLE001
                provider_payload = {}
        payload = {
            "schema": REPORT_SCHEMA,
            "policy": "qwen",
            "generated_at": _utc_now(),
            "live_enabled": self._live_enabled(),
            "real_evidence_authorized": self._real_evidence_authorized(),
            "authorization": {
                "authorized_evidence_class": AUTHORIZED_EVIDENCE_CLASS,
                "real_evidence_env": REAL_EVIDENCE_ENV,
                "real_evidence_env_set": os.environ.get(
                    REAL_EVIDENCE_ENV) == "1",
                "guard_blocks": len(self.guard_blocks),
                "blocked_reason_codes": sorted({
                    str(item.get("reason_code"))
                    for item in self.guard_blocks}),
            },
            "budget": {"max_qwen_calls": self.max_calls,
                       "max_qwen_tokens": self.max_tokens,
                       "max_evidence_tokens": self.max_evidence_tokens},
            "logical_calls": len(self.calls),
            "usage": self._usage_json(),
            "calls": self.calls,
            "guard_blocks": self.guard_blocks,
            "proposals": self.proposal_records,
            "provider": provider_payload,
            "credentials_logged": False,
            "note": ("Provider 凭据只由 PyTRiO SDK 在桥接解释器内加载；"
                     "本报告与审计文件不含任何 key/secret。"),
        }
        if self._decision_dir is not None:
            _write_json(self._decision_dir / "qwen_usage.json", payload)
            if self.run_dir is not None:
                _write_json(self.run_dir / "audit" / "qwen_usage.json",
                            payload)
        return payload
