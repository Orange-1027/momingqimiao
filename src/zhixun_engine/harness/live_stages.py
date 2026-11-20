"""真实漂移数据流的阶段实现（LiveStreamRunner 的 mixin）。

覆盖：初始化拟合数据、封存、反馈释放、评分、诊断、决策、训练许可/候选训练、
前向门控、晋升生效、晋升后监测、回滚、汇总与验收检查。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.harness import data_source as ds_mod
from zhixun_engine.harness.live_stream import (
    ArmModel,
    ArmPrediction,
    CandidateArtifact,
    DecisionRecord,
    FitSample,
    GateVerdict,
    StreamEvent,
    TaskDriver,
    _canonical_json,
    _digest_json,
    _load_seal,
    _peak_rss_mib,
    _render_table,
    _seal_predictions_from_payload,
    _sha256_bytes,
    _sha256_file,
    _utc_now,
    _write_seal,
    write_json,
)
from zhixun_engine.harness.resumable import StateError

DEFAULT_MAX_GATE_ATTEMPTS = 2

# ---------------------------------------------------------------------------
# 拟合资格（stream 训练路径的唯一放行口）
# ---------------------------------------------------------------------------
#
# 本修复之前 stream 路径只用「score_rows.judgeable + work/released/<id>.json
# 存在」两条筛选已释放事件，既没核对反馈的 training_use，也没核对事件登记的
# fit_eligible_from_round。于是两类不该拟合的记录会进入 train_candidate：
#   1) 已可评分但显式 training_use="blocked"（score_only 外部评分）的记录；
#   2) 只允许在更晚轮次进入拟合（round_index < fit_eligible_from_round）的记录。
# data_source 的 LABELS 分支返回 training_use="allowed_after_round_rule"，
# SCORES 分支返回 training_use="blocked"；这里用 allowlist 显式放行。
FIT_TRAINING_USE_ALLOWED: Tuple[str, ...] = ("allowed_after_round_rule",)

# 旧 released 文件（本修复之前写入）没有 training_use 字段。回填策略（保守
# 可复现取向）：缺失该字段的已释放标签文件按 allow 处理并标记 legacy，因为
# 旧代码只对 LABELS 分支写 released 文件，历史运行确实把这些样本送进了训练；
# 回填不改变历史证据，只在清单里显式记录 legacy_backfilled=True。该策略同时
# 写入 result.json / README 与单元测试，不允许静默。
FIT_TRAINING_USE_LEGACY_DEFAULT = "allowed_after_round_rule"

# round_index 语义（与候选编号、driver.train_candidate 完全一致）：
#   round_index = 本次训练对应的 1-based dev 事件序号（0-based index + 1），
#   即 candidate_id 里的 {index+1} 与 train_candidate(round_index=...) 的数值。
#   事件 e 只有在 round_index >= fit_eligible_from_round(e) 时才有资格进入拟合；
#   fit_eligible_from_round 缺省取事件登记值（数据源清单/事件 payload）。
FIT_ROUND_SEMANTICS = (
    "round_index = 1-based dev event index (0-based index + 1), identical to "
    "candidate_id {index+1} and train_candidate(round_index=...); an event is "
    "eligible only when round_index >= its registered fit_eligible_from_round")


def _as_int(value: Any) -> Optional[int]:
    """宽松整数解析：None/非法值返回 None（资格判定里缺失必须显式可区分）。"""

    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def select_fit_events(*, round_index: int,
                      candidates: Sequence[Mapping[str, Any]],
                      allowed_training_use: Sequence[str] =
                      FIT_TRAINING_USE_ALLOWED,
                      backfill_legacy: bool = True) -> Dict[str, Any]:
    """按训练资格规则筛选已释放事件（纯函数；无 I/O、可单测、可恢复重算）。

    规则（四条同时满足才进入拟合）：
      1. released：``work/released/<event_id>.json`` 载荷存在（released 文件）；
      2. judgeable：持久化的评分行判定为可判（judgeable=True）；
      3. training_use：反馈显式允许（默认只允许 allowed_after_round_rule）；
      4. round_index >= 事件登记的 fit_eligible_from_round。

    ``candidates`` 每项字段：
      - event_id: str
      - released: Mapping | None  （从持久化 released 文件读到的载荷；None=缺文件）
      - judgeable: bool | None    （持久化评分行的 judgeable）
      - registered_fit_eligible_from_round: int | None （事件登记值）

    旧 released 文件缺失 training_use / fit_eligible_from_round 时：
      - training_use 未知 → 回填 FIT_TRAINING_USE_LEGACY_DEFAULT 并标记 legacy；
      - fit_eligible_from_round 缺失 → 用事件登记值回填并记录来源。
    ``backfill_legacy=False`` 时缺失 training_use 直接 fail-closed 排除
    （TRAINING_USE_MISSING），供严格模式/测试使用。

    返回：
      selected: {event_id: released 载荷}（仅通过资格的事件；不复制大数组）；
      eligible_event_ids / excluded_event_ids / excluded（逐项明细）/
      backfilled（逐字段回填明细）/ selected_detail（通过项资格摘要）。
    """

    round_value = int(round_index)
    allowed = tuple(dict.fromkeys(str(item) for item in allowed_training_use))
    selected: Dict[str, Any] = {}
    eligible_ids: List[str] = []
    excluded: List[Dict[str, Any]] = []
    backfilled: List[Dict[str, Any]] = []
    selected_detail: List[Dict[str, Any]] = []
    for candidate in candidates:
        event_id = str(candidate.get("event_id"))
        released_raw = candidate.get("released")
        released: Optional[Dict[str, Any]] = (
            dict(released_raw) if isinstance(released_raw, Mapping) else None)
        judgeable_value = candidate.get("judgeable")
        judgeable = (bool(judgeable_value) if judgeable_value is not None
                     else bool((released or {}).get("judgeable")))
        training_use_raw = (released or {}).get("training_use")
        training_use = (None if training_use_raw is None
                        else str(training_use_raw))
        training_use_source = "released" if training_use is not None else None
        fit_round = _as_int((released or {}).get("fit_eligible_from_round"))
        fit_round_source = "released" if fit_round is not None else None
        legacy_backfilled = False
        reason: Optional[str] = None
        if released is None:
            reason = "RELEASED_FILE_MISSING"
        elif not judgeable:
            reason = "NOT_JUDGEABLE"
        else:
            if fit_round is None:
                # 旧文件缺 fit_eligible_from_round：用事件登记值回填（只在
                # 进入资格判定时记入 backfilled，避免为已排除事件产生噪音）。
                registered = _as_int(
                    candidate.get("registered_fit_eligible_from_round"))
                if registered is not None:
                    fit_round = registered
                    fit_round_source = "event_registration"
                    backfilled.append({
                        "event_id": event_id,
                        "field": "fit_eligible_from_round",
                        "value": registered,
                        "source": "event_registration",
                        "policy": "legacy_use_event_registration"})
            if training_use is None:
                if not backfill_legacy:
                    reason = "TRAINING_USE_MISSING"
                else:
                    training_use = FIT_TRAINING_USE_LEGACY_DEFAULT
                    training_use_source = "legacy_default"
                    legacy_backfilled = True
                    backfilled.append({
                        "event_id": event_id,
                        "field": "training_use",
                        "value": training_use,
                        "source": "legacy_default",
                        "policy": "legacy_missing_training_use_allowed"})
            if reason is None and training_use not in allowed:
                reason = "TRAINING_USE_NOT_ALLOWED"
            if reason is None and fit_round is None:
                reason = "FIT_ELIGIBLE_ROUND_UNREGISTERED"
            if reason is None and round_value < int(fit_round):
                reason = "ROUND_NOT_ELIGIBLE"
        if reason is not None:
            excluded.append({
                "event_id": event_id,
                "judgeable": bool(judgeable),
                "training_use": training_use,
                "fit_eligible_from_round": fit_round,
                "registered_fit_eligible_from_round": _as_int(
                    candidate.get("registered_fit_eligible_from_round")),
                "reason": reason,
                "round_index": round_value})
            continue
        selected[event_id] = released
        eligible_ids.append(event_id)
        selected_detail.append({
            "event_id": event_id,
            "judgeable": True,
            "training_use": training_use,
            "training_use_source": training_use_source,
            "fit_eligible_from_round": int(fit_round),
            "fit_eligible_source": fit_round_source,
            "legacy_backfilled": legacy_backfilled,
            "round_index": round_value})
    excluded.sort(key=lambda item: item["event_id"])
    backfilled.sort(key=lambda item: (item["event_id"], item["field"]))
    selected_detail.sort(key=lambda item: item["event_id"])
    return {
        "round_index": round_value,
        "allowed_training_use": list(allowed),
        "selected": selected,
        "eligible_event_ids": sorted(eligible_ids),
        "excluded": excluded,
        "excluded_event_ids": sorted(item["event_id"] for item in excluded),
        "backfilled": backfilled,
        "legacy_backfilled_event_ids": sorted(
            item["event_id"] for item in selected_detail
            if item["legacy_backfilled"]),
        "selected_detail": selected_detail,
        "n_selected": len(eligible_ids),
        "n_excluded": len(excluded),
    }


def _confusion_breakdown(truth: Sequence[int],
                         predicted: Sequence[int]) -> Dict[str, Any]:
    """从已释放标签与封存预测计算逐类错分/混淆矩阵（只做聚合，不保存逐样本）。"""

    labels = sorted(set(int(item) for item in truth) |
                    set(int(item) for item in predicted))
    if labels and min(labels) >= 1 and max(labels) <= 20:
        span = list(range(1, max(labels) + 1))
    else:
        span = labels or [1]
    index = {label: position for position, label in enumerate(span)}
    matrix = [[0 for _ in span] for _ in span]
    for true_label, pred_label in zip(truth, predicted):
        row = index.get(int(true_label))
        col = index.get(int(pred_label))
        if row is not None and col is not None:
            matrix[row][col] += 1
    per_class: List[Dict[str, Any]] = []
    n = len(truth)
    correct = 0
    for position, label in enumerate(span):
        support = sum(matrix[position])
        predicted_support = sum(matrix[row][position]
                                for row in range(len(span)))
        true_positive = int(matrix[position][position])
        correct += true_positive
        recall = (true_positive / support) if support else None
        precision = (true_positive / predicted_support
                     if predicted_support else 0.0)
        if recall is None or (precision + recall) == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        per_class.append({
            "class": "class{}".format(label),
            "support": int(support),
            "predicted": int(predicted_support),
            "true_positive": true_positive,
            "recall": None if recall is None else round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "misclassified": int(support - true_positive),
        })
    top_confusions: List[Dict[str, Any]] = []
    for row_index, true_label in enumerate(span):
        for col_index, pred_label in enumerate(span):
            if row_index == col_index:
                continue
            count = int(matrix[row_index][col_index])
            if count:
                top_confusions.append({
                    "true": "class{}".format(true_label),
                    "pred": "class{}".format(pred_label),
                    "count": count})
    top_confusions.sort(key=lambda item: (-item["count"], item["true"],
                                          item["pred"]))
    errors = int(n - correct)
    return {
        "labels": ["class{}".format(label) for label in span],
        "confusion_matrix": matrix,
        "row_true_col_pred": True,
        "per_class": per_class,
        "top_confusions": top_confusions[:6],
        "n_samples": int(n),
        "n_errors": errors,
        "error_rate": round(errors / n, 4) if n else None,
    }


class StageMixin:
    """阶段方法（由 LiveStreamRunner 继承；依赖其 self.xxx 属性）。"""

    # ------------------------------------------------------------------
    # 初始化拟合数据（获准历史样本；只在需要时读取，记 load 审计）
    # ------------------------------------------------------------------
    def _load_init_fit(self) -> None:
        committed = self.store.find_committed("ARRIVAL", "init-fit")
        if committed:
            state = dict(committed["result"].get("init_fit") or {})
            self._init_fit = state
            self.s["init_fit"] = state
            return
        loaded = self.source.load_init_fit()
        rows = list(loaded.get("init_fit") or [])
        digest = _digest_json({
            "sample_ids": [str(item.get("sample_id")) for item in rows],
            "unit_file_sha256": dict(loaded.get("unit_file_sha256") or {}),
        })
        state = {
            "n_samples": int(loaded.get("n_samples") or len(rows)),
            "sha256": digest,
            "units": list(loaded.get("units") or []),
            "unit_file_sha256": dict(loaded.get("unit_file_sha256") or {}),
            "payload_path": str(self.exp_dir / "work" / "init_fit.json"),
        }
        write_json(self.exp_dir / "work" / "init_fit.json", loaded)
        self._init_fit = state
        self._commit(stage="ARRIVAL", key="init-fit", status="OK",
                     payload={"kind": "init_fit", "n_samples": state["n_samples"],
                              "sha256": digest},
                     result={"init_fit": state},
                     state_patch={"init_fit": state})
        self.ledger.add_metric(self.run_id, "init-fit", "shared", "init_fit", state)

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _feature_payload(self, begin: Mapping[str, Any]) -> Dict[str, Any]:
        sample_ids = [str(item) for item in begin["sample_ids"]]
        features = [[float(value) for value in row] for row in begin["features"]]
        return {
            "event_id": str(begin["event_id"]),
            "unit_id": str(begin.get("unit_id") or ""),
            "arrival_order": int(begin.get("arrival_order") or 0),
            "role": str(begin.get("role") or "dev_stream"),
            "sample_ids": sample_ids,
            "features": features,
            "feature_hash": ds_mod._feature_hash(sample_ids, features),
            "file_sha256": begin.get("file_sha256"),
            "fit_eligible_from_round": int(begin.get("fit_eligible_from_round") or 1),
        }

    # -- 训练资格：事件登记 / released 文件 / 选择 -----------------------
    def _fit_eligibility_registration(self, event: StreamEvent,
                                      payload: Mapping[str, Any]
                                      ) -> Dict[str, Any]:
        """事件登记字段（持久化到 state，恢复后不依赖内存）。"""

        return {
            "event_id": str(event.event_id),
            "unit_id": str(event.unit_id),
            "arrival_order": int(event.arrival_order),
            "role": str(event.role),
            "fit_eligible_from_round": int(
                payload.get("fit_eligible_from_round") or 1)}

    def _register_fit_eligibility(self, event: StreamEvent,
                                  payload: Mapping[str, Any]) -> Dict[str, Any]:
        entry = self._fit_eligibility_registration(event, payload)
        registry = dict(self.s.get("fit_eligibility") or {})
        registry[entry["event_id"]] = entry
        # 直接写 state（随后任一 _commit 会把整份 state 原子落盘），与
        # _remember_score_row 的做法一致；resume 时据此重算资格。
        self.s["fit_eligibility"] = registry
        return entry

    def _source_fit_eligibility(self) -> Dict[str, int]:
        """事件登记值兜底：从数据源清单读取（配置/计划即持久登记，重读确定）。"""

        cache = getattr(self, "_source_fit_rounds", None)
        if cache is not None:
            return cache
        mapping: Dict[str, int] = {}
        try:
            items = (list(self.source.list_events())
                     if hasattr(self.source, "list_events") else [])
        except Exception:  # noqa: BLE001 - 登记兜底失败 → 资格 fail-closed
            items = []
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            event_id = str(item.get("event_id") or "")
            if not event_id:
                continue
            value = _as_int(item.get("fit_eligible_from_round"))
            if value is None:
                value = _as_int(item.get("arrival_order",
                                         item.get("order", index + 1)))
            if value is not None:
                mapping[event_id] = value
        self._source_fit_rounds = mapping
        return mapping

    def _registered_fit_eligible_from_round(self,
                                            event_id: str) -> Optional[int]:
        """按优先级取事件登记值：state 持久登记 → 内存事件 meta → 数据源清单。"""

        entry = (self.s.get("fit_eligibility") or {}).get(str(event_id)) or {}
        value = _as_int(entry.get("fit_eligible_from_round"))
        if value is not None:
            return value
        for event in self._events:
            if event.event_id != event_id:
                continue
            meta_value = _as_int(event.meta.get("fit_eligible_from_round"))
            if meta_value is not None:
                return meta_value
        return self._source_fit_eligibility().get(str(event_id))

    def _released_record_path(self, event_id: str) -> Path:
        return self.exp_dir / "work" / "released" / "{}.json".format(event_id)

    def _released_payload_from_feedback(self, *, event: StreamEvent,
                                        payload: Mapping[str, Any],
                                        feedback: Mapping[str, Any],
                                        late_release: bool = False
                                        ) -> Dict[str, Any]:
        """构造 released 落盘记录：显式写入 training_use 与资格轮次。"""

        training_use_raw = feedback.get("training_use")
        training_use_source = "feedback"
        if training_use_raw is None:
            # 数据源 LABELS 分支应显式给出 training_use；缺失时按 legacy 策略
            # 允许并在文件里标注来源，避免后续无法区分「显式允许」与「回填」。
            training_use = FIT_TRAINING_USE_LEGACY_DEFAULT
            training_use_source = "legacy_default"
        else:
            training_use = str(training_use_raw)
        fit_round = _as_int(payload.get("fit_eligible_from_round"))
        fit_round_source = "event_payload"
        if fit_round is None:
            fit_round = self._registered_fit_eligible_from_round(
                event.event_id)
            fit_round_source = "event_registration"
        if fit_round is None:
            fit_round = 1
            fit_round_source = "legacy_default"
        record = {
            "event_id": str(event.event_id),
            "unit_id": str(event.unit_id),
            "role": str(event.role),
            "arrival_order": int(event.arrival_order),
            "sample_ids": list(payload.get("sample_ids") or []),
            "features": [list(row) for row in payload.get("features") or []],
            "labels": [float(value) for value in feedback.get("labels") or []],
            "label_sha256": feedback.get("label_sha256"),
            "scored": True,
            "judgeable": True,
            "training_use": training_use,
            "training_use_source": training_use_source,
            "feedback_mode": feedback.get("feedback_mode"),
            "fit_eligible_from_round": int(fit_round),
            "fit_eligible_source": fit_round_source,
        }
        if late_release:
            record["late_release"] = True
        return record

    def _write_released_record(self, *, event: StreamEvent,
                               payload: Mapping[str, Any],
                               feedback: Mapping[str, Any],
                               late_release: bool = False
                               ) -> Dict[str, Any]:
        record = self._released_payload_from_feedback(
            event=event, payload=payload, feedback=feedback,
            late_release=late_release)
        write_json(self._released_record_path(event.event_id), record)
        return record

    def _ensure_released_record(self, *, event: StreamEvent,
                                payload: Mapping[str, Any],
                                feedback: Mapping[str, Any]) -> None:
        """恢复/崩溃窗口自愈：FEEDBACK 已提交但 released 文件缺失时重建。

        重建只使用已持久化的 FEEDBACK 结果（labels/label_sha256）与事件 payload
        的样本/资格登记，不重新读标签、不伪造。
        """

        if str(feedback.get("kind")) != "LABELS":
            return
        path = self._released_record_path(event.event_id)
        self._register_fit_eligibility(event, payload)
        if path.is_file():
            # 旧文件不重写（不改历史工作目录证据）；缺失字段由选择函数按
            # legacy 回填策略处理并在 fit manifest 中显式记录。
            return
        self._write_released_record(event=event, payload=payload,
                                    feedback=feedback)

    def _current_fit_round_index(self) -> int:
        """当前训练轮次：cursor.next_event_index 是待处理的 0-based 事件下标。"""

        return int(self.s["cursor"]["next_event_index"]) + 1

    def _released_event_candidates(self) -> List[Dict[str, Any]]:
        """收集候选事件（只含 dev_stream）：released 文件 + 评分行 + 登记值。

        released 文件是持久事实；judgeable 来自持久化评分行。两者都从 state/
        磁盘重算，因此 kill/resume 后拟合清单一致，不依赖进程内缓存。
        """

        candidates: List[Dict[str, Any]] = []
        released_dir = self.exp_dir / "work" / "released"
        seen: set = set()
        for item in self.s.get("score_rows") or []:
            event_id = str(item.get("event_id"))
            if event_id in seen:
                continue
            role = str(item.get("role") or "")
            if role != "dev_stream":
                # 门控块事件只用于前向评估，绝不进入拟合（与 unified.py 一致）。
                continue
            seen.add(event_id)
            released: Optional[Dict[str, Any]] = None
            path = released_dir / "{}.json".format(event_id)
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    loaded = None
                if isinstance(loaded, Mapping):
                    released = dict(loaded)
            candidates.append({
                "event_id": event_id,
                "role": role,
                "judgeable": bool(item.get("judgeable")),
                "released": released,
                "registered_fit_eligible_from_round":
                    self._registered_fit_eligible_from_round(event_id)})
        candidates.sort(key=lambda item: item["event_id"])
        return candidates

    def _select_fit_events(self, *, round_index: Optional[int] = None
                           ) -> Dict[str, Any]:
        """训练路径实际调用的资格选择（纯函数 select_fit_events 的 IO 包装）。"""

        if round_index is None:
            round_index = self._current_fit_round_index()
        return select_fit_events(
            round_index=int(round_index),
            candidates=self._released_event_candidates())

    # ------------------------------------------------------------------
    # 封存（先封存后反馈）
    # ------------------------------------------------------------------
    def _seal_arms(self, event: StreamEvent,
                   payload: Mapping[str, Any]) -> Dict[str, Any]:
        seals: Dict[str, Any] = {}
        for arm_id in ("E0", "E2"):
            key = "{}:{}".format(event.event_id, arm_id)
            committed = self.store.find_committed("SEAL", key)
            if committed:
                seal_path = committed["result"]["path"]
                seals[arm_id] = {"record": committed["result"],
                                 "payload": _load_seal(seal_path),
                                 "path": seal_path}
                continue
            model = self._arm_model(arm_id)
            started = time.perf_counter()
            prediction = self.driver.predict(
                model=model, features=payload["features"],
                sample_ids=payload["sample_ids"],
                scratch_dir=self.exp_dir / "work" / "predict" / arm_id
                / event.event_id)
            self._inference_seconds += time.perf_counter() - started
            if len(prediction.values) != len(payload["sample_ids"]):
                raise RuntimeError("预测样本数与事件样本数不一致: {} vs {}".format(
                    len(prediction.values), len(payload["sample_ids"])))
            sample_set_hash = ds_mod._sample_set_hash(
                list(payload["sample_ids"]), payload["feature_hash"])
            seal = _write_seal(
                exp_dir=self.exp_dir, subdir="seals/" + arm_id,
                event_id=event.event_id, unit_id=event.unit_id, role=event.role,
                sample_ids=payload["sample_ids"],
                feature_hash=payload["feature_hash"],
                sample_set_hash=sample_set_hash,
                model=model, prediction=prediction)
            record = seal.to_json()
            outcome = self._commit(
                stage="SEAL", key=key, status="OK",
                payload={"event_id": event.event_id, "arm_id": arm_id,
                         "seal_id": seal.seal_id,
                         "model_sha256": seal.model_sha256,
                         "feature_hash": seal.feature_hash,
                         "sample_set_hash": seal.sample_set_hash,
                         "n_samples": seal.n_samples},
                result=record)
            if not outcome.get("duplicate"):
                self.ledger.add_seal(
                    seal.seal_id, self.run_id, event.event_id, arm_id,
                    seal.model_sha256, seal.feature_hash, seal.sample_set_hash,
                    seal.n_samples, seal.path,
                    {"model_artifact_path": model.artifact_path,
                     "evidence_class": self.evidence_class})
                self.ledger.trace.append("prediction_sealed", {
                    "event_id": event.event_id, "arm_id": arm_id,
                    "seal_id": seal.seal_id,
                    "model_sha256": seal.model_sha256})
            seals[arm_id] = {"record": record, "payload": seal.payload,
                             "path": seal.path}
        return seals

    def _seal_pending_candidate(self, event: StreamEvent,
                                payload: Mapping[str, Any]
                                ) -> Optional[Dict[str, Any]]:
        pending = (getattr(self, "_gate_only_candidate", None)
                   or self.s.get("pending_candidate"))
        if not pending:
            return None
        key = "{}:{}".format(event.event_id, pending["candidate_id"])
        committed = self.store.find_committed("SEAL", key)
        if committed:
            seal_path = committed["result"]["path"]
            return {"candidate": pending, "record": committed["result"],
                    "payload": _load_seal(seal_path), "path": seal_path}
        candidate_model = ArmModel(
            arm_id=str(pending["candidate_id"]),
            artifact_path=str(pending["artifact_path"]),
            sha256=str(pending["sha256"]),
            digests=dict(pending.get("digests") or {}),
            meta={**dict(pending.get("meta") or {}), "candidate": True,
                  "steps": int(pending.get("steps") or 0)})
        started = time.perf_counter()
        prediction = self.driver.predict(
            model=candidate_model, features=payload["features"],
            sample_ids=payload["sample_ids"],
            scratch_dir=self.exp_dir / "work" / "predict"
            / pending["candidate_id"] / event.event_id)
        self._inference_seconds += time.perf_counter() - started
        sample_set_hash = ds_mod._sample_set_hash(
            list(payload["sample_ids"]), payload["feature_hash"])
        seal = _write_seal(
            exp_dir=self.exp_dir, subdir="seals/candidates",
            event_id=event.event_id, unit_id=event.unit_id, role=event.role,
            sample_ids=payload["sample_ids"],
            feature_hash=payload["feature_hash"],
            sample_set_hash=sample_set_hash,
            model=candidate_model, prediction=prediction,
            extra={"candidate_id": pending["candidate_id"],
                   "trained_after_event": pending.get("trained_after_event")})
        record = seal.to_json()
        outcome = self._commit(
            stage="SEAL", key=key, status="OK",
            payload={"event_id": event.event_id,
                     "candidate_id": pending["candidate_id"],
                     "seal_id": seal.seal_id,
                     "model_sha256": seal.model_sha256},
            result=record)
        if not outcome.get("duplicate"):
            self.ledger.trace.append("candidate_prediction_sealed", {
                "event_id": event.event_id,
                "candidate_id": pending["candidate_id"],
                "seal_id": seal.seal_id, "model_sha256": seal.model_sha256})
        return {"candidate": pending, "record": record,
                "payload": seal.payload, "path": seal.path}

    # ------------------------------------------------------------------
    # 反馈释放（封存核验通过后才解析标签/分数）
    # ------------------------------------------------------------------
    def _release_feedback(self, event: StreamEvent, seals: Mapping[str, Any],
                          payload: Mapping[str, Any]) -> Dict[str, Any]:
        key = "{}:feedback".format(event.event_id)
        committed = self.store.find_committed("FEEDBACK", key)
        if committed:
            feedback = dict(committed["result"].get("feedback") or {})
            # 恢复自愈：FEEDBACK 已提交但 released 文件可能缺失（提交后崩溃窗口）。
            # 用已持久化反馈 + 事件 payload 重建，不重新释放标签、不伪造。
            self._ensure_released_record(event=event, payload=payload,
                                         feedback=feedback)
            return feedback
        availability = self.source.feedback_availability(event.event_id,
                                                         event.arrival_order)
        registration = self._fit_eligibility_registration(event, payload)
        if availability in ("DELAYED", "ABSENT"):
            detail = {"event_id": event.event_id, "availability": availability,
                      "kind": None, "judgeable": False}
            pending = list(self.s.get("pending_feedback") or [])
            if availability == "DELAYED" and event.event_id not in pending:
                pending.append(event.event_id)
            self._commit(stage="FEEDBACK", key=key, status=availability,
                         payload={"event_id": event.event_id,
                                  "availability": availability},
                         result={"feedback": detail},
                         state_patch={"feedbacks": {event.event_id: detail},
                                      "pending_feedback": pending,
                                      "fit_eligibility": {
                                          event.event_id: registration}})
            return detail
        seal_record = seals["E2"]["record"]
        verify_record = {
            "seal_id": seal_record["seal_id"],
            "event_id": event.event_id,
            "model_sha256": seal_record["model_sha256"],
            "feature_hash": seal_record["feature_hash"],
            "sample_set_hash": seal_record["sample_set_hash"],
            "n_samples": seal_record["n_samples"],
            "seal_path": seal_record["path"],
            "seal_file_sha256": seal_record["file_sha256"],
        }
        verified = ds_mod._verify_seal(event.event_id, payload, verify_record)
        feedback = dict(self.source.read_feedback(event.event_id, verify_record))
        feedback.update({"availability": availability,
                         "judgeable": feedback.get("kind") == "LABELS",
                         "verify": verified})
        if feedback.get("kind") == "LABELS":
            labels = [float(value) for value in feedback.get("labels") or []]
            if len(labels) != len(payload["sample_ids"]):
                raise ds_mod.FeedbackAccessDenied(
                    "LABEL_SAMPLE_MISMATCH",
                    "标签样本数与封存样本数不一致: {} vs {}".format(
                        len(labels), len(payload["sample_ids"])))
            feedback["labels"] = labels
        self._commit(stage="FEEDBACK", key=key, status="OK",
                     payload={"event_id": event.event_id,
                              "kind": feedback.get("kind"),
                              "label_sha256": feedback.get("label_sha256"),
                              "training_use": feedback.get("training_use"),
                              "seal_path": seal_record["path"],
                              "seal_file_sha256": seal_record["file_sha256"]},
                     result={"feedback": feedback},
                     state_patch={"feedbacks": {event.event_id: {
                         "kind": feedback.get("kind"),
                         "label_sha256": feedback.get("label_sha256"),
                         "training_use": feedback.get("training_use"),
                         "availability": availability,
                         "judgeable": bool(feedback.get("judgeable")),
                         "released_after_seal": True}},
                         "fit_eligibility": {event.event_id: registration}})
        if feedback.get("kind") == "LABELS":
            self.ledger.add_feedback(
                self.run_id, event.event_id, str(feedback.get("label_sha256")),
                [seals["E0"]["record"]["seal_id"],
                 seals["E2"]["record"]["seal_id"]])
            # 正常释放：显式落盘 training_use（来自反馈）与 fit_eligible_from_round
            # （来自事件 payload / 事件登记），供训练选择与恢复重算使用。
            self._write_released_record(event=event, payload=payload,
                                        feedback=feedback)
            released_events = list(self.s.get("released_events") or [])
            if event.event_id not in released_events:
                released_events.append(event.event_id)
            self.s["released_events"] = released_events
        return feedback


    # ------------------------------------------------------------------
    # 延迟反馈补评分（先封存、后补标签；仍不伪造）
    # ------------------------------------------------------------------
    def _retry_pending_feedback(self, arrivals: int) -> List[Dict[str, Any]]:
        pending = list(self.s.get("pending_feedback") or [])
        if not pending:
            return []
        resolved: List[Dict[str, Any]] = []
        remaining: List[str] = []
        for event_id in pending:
            availability = self.source.feedback_availability(event_id, arrivals)
            if availability != "AVAILABLE":
                remaining.append(event_id)
                continue
            event = next((item for item in self._events
                          if item.event_id == event_id), None)
            if event is None:
                continue
            begin = self.source.begin_event(event_id)
            payload = self._feature_payload(begin)
            registration = self._fit_eligibility_registration(event, payload)
            seals: Dict[str, Any] = {}
            for arm_id in ("E0", "E2"):
                committed = self.store.find_committed(
                    "SEAL", "{}:{}".format(event_id, arm_id))
                if committed is None:
                    raise StateError("延迟反馈补评分缺少封存: {} {}".format(
                        event_id, arm_id))
                seal_path = committed["result"]["path"]
                seals[arm_id] = {"record": committed["result"],
                                 "payload": _load_seal(seal_path),
                                 "path": seal_path}
            feedback = dict(self.source.read_feedback(
                event_id, seals["E2"]["record"]))
            feedback.update({"availability": "AVAILABLE", "judgeable":
                             feedback.get("kind") == "LABELS",
                             "late_release": True})
            if feedback.get("kind") == "LABELS":
                labels = [float(value) for value in feedback.get("labels") or []]
                feedback["labels"] = labels
                self.ledger.add_feedback(
                    self.run_id, event_id, str(feedback.get("label_sha256")),
                    [seals["E0"]["record"]["seal_id"],
                     seals["E2"]["record"]["seal_id"]])
                # 迟到补评分同样显式落盘两个资格字段：training_use 取自反馈、
                # fit_eligible_from_round 取自事件 payload/登记；恢复后可直接重算。
                self._write_released_record(event=event, payload=payload,
                                            feedback=feedback,
                                            late_release=True)
                released_events = list(self.s.get("released_events") or [])
                if event_id not in released_events:
                    released_events.append(event_id)
                self.s["released_events"] = released_events
            self._commit(stage="FEEDBACK",
                         key="{}:feedback".format(event_id), status="LATE_OK",
                         payload={"event_id": event_id,
                                  "kind": feedback.get("kind"),
                                  "label_sha256": feedback.get("label_sha256"),
                                  "training_use": feedback.get("training_use"),
                                  "late_release": True},
                         result={"feedback": feedback},
                         state_patch={"feedbacks": {
                             event_id: {"kind": feedback.get("kind"),
                                        "label_sha256":
                                            feedback.get("label_sha256"),
                                        "training_use":
                                            feedback.get("training_use"),
                                        "availability": "AVAILABLE_LATE",
                                        "judgeable":
                                            bool(feedback.get("judgeable")),
                                        "released_after_seal": True}},
                             "fit_eligibility": {event_id: registration}})
            scores: Dict[str, Any] = {}
            supports: Dict[str, Any] = {}
            labels = [float(value) for value in feedback.get("labels") or []]
            for arm_id in ("E0", "E2"):
                prediction = _seal_predictions_from_payload(
                    seals[arm_id]["payload"])
                metrics = self.driver.score(
                    prediction=prediction, labels=labels,
                    set_name="late-{}.{}".format(arm_id, event_id))
                scores[arm_id] = metrics
                supports[arm_id] = self.driver.support(metrics=metrics)
                self.ledger.add_metric(self.run_id, event_id, arm_id,
                                       "champion_late", metrics)
            row = {
                "event_id": event_id, "unit_id": event.unit_id,
                "arrival_order": event.arrival_order, "role": event.role,
                "judgeable": True, "availability": "AVAILABLE_LATE",
                "n_samples": len(labels), "scores": scores,
                "supports": supports,
                "model_sha256": {
                    "E0": seals["E0"]["record"]["model_sha256"],
                    "E2": seals["E2"]["record"]["model_sha256"]},
                "candidate_sha256": None, "candidate_id": None,
                "late_release": True,
            }
            self._commit(stage="SCORE", key="{}:score:late".format(event_id),
                         status="OK",
                         payload={"event_id": event_id,
                                  "late_release": True,
                                  "n_samples": len(labels)},
                         result={"row": row},
                         state_patch={"scores": {event_id: {
                             "judgeable": True, "scores": scores,
                             "supports": supports, "late_release": True}}})
            self._remember_score_row(row)
            resolved.append({"event_id": event_id, "row": row})
        self.s["pending_feedback"] = remaining
        return resolved

    # ------------------------------------------------------------------
    # 评分
    # ------------------------------------------------------------------
    def _score_event(self, event: StreamEvent, seals: Mapping[str, Any],
                     candidate_shadow: Optional[Mapping[str, Any]],
                     feedback: Mapping[str, Any]) -> Dict[str, Any]:
        key = "{}:score".format(event.event_id)
        committed = self.store.find_committed("SCORE", key)
        if committed:
            row = dict(committed["result"]["row"])
            self._remember_score_row(row)
            return row
        judgeable = bool(feedback.get("judgeable"))
        labels = [float(value) for value in feedback.get("labels") or []]
        scores: Dict[str, Any] = {}
        supports: Dict[str, Any] = {}
        if judgeable:
            for arm_id in ("E0", "E2"):
                prediction = _seal_predictions_from_payload(
                    seals[arm_id]["payload"])
                metrics = self.driver.score(
                    prediction=prediction, labels=labels,
                    set_name="arm-{}.{}".format(arm_id, event.event_id))
                scores[arm_id] = metrics
                supports[arm_id] = self.driver.support(metrics=metrics)
                self.ledger.add_metric(self.run_id, event.event_id, arm_id,
                                       "champion", metrics)
            if candidate_shadow is not None:
                candidate_prediction = _seal_predictions_from_payload(
                    candidate_shadow["payload"])
                candidate_metrics = self.driver.score(
                    prediction=candidate_prediction, labels=labels,
                    set_name="candidate.{}".format(
                        candidate_shadow["candidate"]["candidate_id"]))
                scores["candidate"] = candidate_metrics
                supports["candidate"] = self.driver.support(
                    metrics=candidate_metrics)
        row = {
            "event_id": event.event_id, "unit_id": event.unit_id,
            "arrival_order": event.arrival_order, "role": event.role,
            "judgeable": judgeable,
            "availability": feedback.get("availability"),
            "n_samples": len(labels),
            "scores": scores, "supports": supports,
            "model_sha256": {"E0": seals["E0"]["record"]["model_sha256"],
                             "E2": seals["E2"]["record"]["model_sha256"]},
            "candidate_sha256": (candidate_shadow["record"]["model_sha256"]
                                 if candidate_shadow else None),
            "candidate_id": (candidate_shadow["candidate"]["candidate_id"]
                             if candidate_shadow else None),
        }
        if judgeable and str(getattr(self.driver, "task_type", "")) == \
                "classification":
            breakdown = self._classification_breakdown(
                labels=labels, seals=seals,
                candidate_shadow=candidate_shadow)
            if breakdown:
                # 聚合证据（逐类错分/混淆矩阵）供诊断与 Qwen 决策使用；
                # 只从已封存预测 + 已释放标签计算，不改变门控口径，不含逐样本数据。
                row["misclassification"] = breakdown
        self._commit(stage="SCORE", key=key, status="OK",
                     payload={"event_id": event.event_id,
                              "judgeable": judgeable,
                              "n_samples": len(labels),
                              "model_sha256": row["model_sha256"]},
                     result={"row": row},
                     state_patch={"scores": {event.event_id: {
                         "judgeable": judgeable, "scores": scores,
                         "supports": supports}}})
        self._remember_score_row(row)
        return row

    def _remember_score_row(self, row: Mapping[str, Any]) -> None:
        rows = [item for item in self.s.get("score_rows") or []
                if item.get("event_id") != row.get("event_id")]
        rows.append(dict(row))
        rows.sort(key=lambda item: int(item.get("arrival_order") or 0))
        self.s["score_rows"] = rows
        self._score_rows = rows

    # ------------------------------------------------------------------
    # 聚合证据（供诊断/Qwen 决策；不含逐样本数据）
    # ------------------------------------------------------------------
    def _classification_breakdown(
            self, *, labels: Sequence[float],
            seals: Mapping[str, Any],
            candidate_shadow: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        truth = [int(round(float(value))) for value in labels]
        arms: Dict[str, Any] = {}
        for arm_id in ("E0", "E2"):
            payload = dict((seals.get(arm_id) or {}).get("payload") or {})
            values = list(payload.get("values") or [])
            if len(values) != len(truth):
                continue
            predicted = [int(round(float(value))) for value in values]
            arms[arm_id] = _confusion_breakdown(truth, predicted)
        if candidate_shadow is not None:
            payload = dict(candidate_shadow.get("payload") or {})
            values = list(payload.get("values") or [])
            if len(values) == len(truth):
                predicted = [int(round(float(value))) for value in values]
                arms["candidate"] = _confusion_breakdown(truth, predicted)
        return arms

    def _input_drift_summary(self, features: Sequence[Sequence[float]]
                             ) -> Dict[str, Any]:
        rows = [row for row in (features or []) if row]
        if not rows:
            return {}
        n_features = min(len(row) for row in rows)
        if n_features <= 0:
            return {}
        n_rows = len(rows)
        totals = [0.0] * n_features
        squares = [0.0] * n_features
        absolute = [0.0] * n_features
        for row in rows:
            for index in range(n_features):
                value = float(row[index])
                totals[index] += value
                squares[index] += value * value
                absolute[index] += abs(value)
        stats: List[Dict[str, Any]] = []
        for index in range(n_features):
            mean = totals[index] / n_rows
            variance = max(0.0, squares[index] / n_rows - mean * mean)
            stats.append({
                "feature": "f{}".format(index),
                "mean": round(mean, 6),
                "abs_mean": round(absolute[index] / n_rows, 6),
                "std": round(variance ** 0.5, 6)})
        top = sorted(stats, key=lambda item: (-item["abs_mean"],
                                              item["feature"]))[:5]
        return {"status": "OBSERVED", "n_rows": n_rows,
                "n_features": n_features, "top_features": top,
                "note": "本事件输入聚合统计（未做跨事件分布检验）"}

    def _candidate_context(self) -> Dict[str, Any]:
        candidates = [dict(item) for item in
                      (self.s.get("candidates") or {}).values()]
        promotions = [dict(item) for item in
                      self.s.get("promotions") or []]
        return {"candidates": candidates, "promotions": promotions}

    # ------------------------------------------------------------------
    # 诊断
    # ------------------------------------------------------------------
    def _diagnose(self, event: StreamEvent,
                  row: Mapping[str, Any]) -> Dict[str, Any]:
        key = "{}:diagnosis".format(event.event_id)
        committed = self.store.find_committed("DIAGNOSE", key)
        if committed:
            return dict(committed["result"]["diagnosis"])
        history = [{k: item.get(k) for k in
                    ("event_id", "judgeable", "scores")}
                   for item in (self.s.get("score_rows") or [])]
        diagnosis = dict(self.driver.diagnose(
            event=event, metrics=dict(row.get("scores") or {}),
            history=history,
            features_digest={"event_id": event.event_id,
                             "n_samples": row.get("n_samples")},
            features=self._current_features or None))
        # 统一的输入漂移聚合摘要（driver 已有时只补缺字段；不改变 driver 原有统计）。
        drift_summary = self._input_drift_summary(self._current_features or [])
        if drift_summary:
            merged = dict(diagnosis.get("input_drift") or {})
            for key, value in drift_summary.items():
                merged.setdefault(key, value)
            merged.setdefault("status", "OBSERVED")
            diagnosis["input_drift"] = merged
        diagnosis["event_id"] = event.event_id
        diagnosis["evidence_class"] = self.evidence_class
        diagnosis["generated_at"] = _utc_now()
        evidence_ids = [str(item) for item in diagnosis.get("evidence_ids") or []]
        diagnosis["evidence_ids"] = evidence_ids
        diagnosis_sha = _digest_json(diagnosis)
        diagnosis["diagnosis_sha256"] = diagnosis_sha
        write_json(self.exp_dir / "diagnosis" / "{}.json".format(event.event_id),
                   diagnosis)
        self._commit(stage="DIAGNOSE", key=key, status="OK",
                     payload={"event_id": event.event_id,
                              "diagnosis_sha256": diagnosis_sha,
                              "evidence_ids": evidence_ids},
                     result={"diagnosis": diagnosis},
                     state_patch={"diagnoses": {event.event_id: {
                         "diagnosis_sha256": diagnosis_sha,
                         "evidence_ids": evidence_ids,
                         "trigger_hint": diagnosis.get("trigger_hint")}}})
        return diagnosis

    # ------------------------------------------------------------------
    # 决策（规则 / Mock / Qwen 提案 + 规则回退）
    # ------------------------------------------------------------------
    def _rule_decision(self, event: StreamEvent, row: Mapping[str, Any],
                       history: Sequence[Mapping[str, Any]]) -> DecisionRecord:
        if not row.get("judgeable"):
            return DecisionRecord(decision="KEEP", source="RULE",
                                  reason="反馈不可判（{}），不训练".format(
                                      row.get("availability")),
                                  reason_code="UNJUDGEABLE")
        scores = dict(row.get("scores") or {})
        return self.driver.trigger(
            event=event, arm_metrics=dict(scores.get("E2") or {}),
            static_metrics=dict(scores.get("E0") or {}),
            history=history,
            trigger_rule=dict(self.config.get("trigger_rule") or {}))

    def _promotion_budget_spent(self) -> bool:
        if not self.config.get("decision", {}).get("skip_after_promotion_budget", False):
            return False
        budget = self.s["budget"]
        limit = budget["limits"].get("max_promotions")
        return limit is not None and budget["used"].get("promotions", 0) >= int(limit)

    def _decide(self, event: StreamEvent, row: Mapping[str, Any],
                diagnosis: Mapping[str, Any],
                history: Sequence[Mapping[str, Any]]) -> DecisionRecord:
        key = "{}:decision".format(event.event_id)
        committed = self.store.find_committed("DECIDE", key)
        if committed:
            record = dict(committed["result"]["decision"])
            return DecisionRecord(
                decision=record["decision"], source=record["source"],
                reason=record["reason"], preset_id=record.get("preset_id"),
                proposal=record.get("proposal"),
                validation=record.get("validation"),
                reason_code=record.get("reason_code", "OK"))
        promotion_budget_spent = self._promotion_budget_spent()
        if promotion_budget_spent:
            rule_record = DecisionRecord("KEEP", "RULE", "Promotion budget exhausted",
                                         reason_code="NO_PROMOTION_BUDGET")
        else:
            rule_record = self._rule_decision(event, row, history)
        record = rule_record
        menu = dict(self.config.get("decision") or {})
        policy = str(menu.get("policy") or "rule")
        engine = getattr(self, "decision_engine", None)
        if not promotion_budget_spent and engine is not None and policy in ("mock", "qwen"):
            proposal = engine.propose(
                task_key=self.task_key, event=event, diagnosis=diagnosis,
                row=row, menu=menu, history=history,
                live_budget=dict(self.s.get("budget") or {}),
                candidate_context=self._candidate_context(),
                source_identity=getattr(self, "source_identity", None))
            validated, fallback_reason = self._validate_proposal(
                proposal, diagnosis, menu)
            engine_label = type(engine).__name__
            self._write_json(
                "decisions/{}-proposal.json".format(event.event_id), {
                    "proposal": proposal, "validated": validated,
                    "fallback_reason": fallback_reason,
                    "rule_decision": rule_record.record(), "policy": policy,
                    "engine": engine_label,
                    "source_identity": getattr(self, "source_identity", None),
                    "note": "rule_decision 仅本地对照记录，不进入发给模型的外发证据包"})
            self._decision_runtime[policy] = int(
                self._decision_runtime.get(policy, 0)) + 1
            if validated and proposal.get("decision") in ("TRAIN", "KEEP"):
                record = DecisionRecord(
                    decision=str(proposal["decision"]),
                    source=str(proposal.get("source") or policy),
                    reason=str(proposal.get("reason") or "模型提案经校验通过"),
                    preset_id=proposal.get("preset_id"),
                    proposal=proposal,
                    validation={"validated": True,
                                "levels": ["structure", "action", "preset",
                                           "evidence", "budget"]},
                    reason_code="OK")
            else:
                record = DecisionRecord(
                    decision=rule_record.decision, source="RULE_FALLBACK",
                    reason="提案/证据/权限/预算校验失败，回落规则：{}".format(
                        fallback_reason or "unknown"),
                    preset_id=rule_record.preset_id, proposal=proposal,
                    validation={"validated": False,
                                "reason": fallback_reason or "PROPOSAL_INVALID"},
                    reason_code=fallback_reason or "PROPOSAL_INVALID")
        payload = record.record()
        ledger_record = {"event_id": event.event_id,
                         "decision": record.decision,
                         "source": record.source,
                         "preset_id": record.preset_id,
                         "reason_code": record.reason_code,
                         "reason": record.reason}
        self._commit(stage="DECIDE", key=key, status="OK",
                     payload=ledger_record, result={"decision": payload},
                     state_patch={"decisions": list(
                         (self.s.get("decisions") or []) + [ledger_record])})
        self.ledger.add_decision(
            "dec-{}-{}".format(event.event_id, record.decision), self.run_id,
            "train_or_keep", event.event_id, record.preset_id or "none",
            record.decision, record.reason, event.arrival_order)
        if record.proposal is not None:
            self.ledger.add_proposal(
                "proposal-{}".format(event.event_id), self.run_id,
                event.event_id, record.source,
                str(diagnosis.get("diagnosis_sha256")),
                dict(record.proposal), dict(record.validation or {}),
                record.decision, record.reason_code)
        self._write_json("decisions/{}.json".format(event.event_id), payload)
        return record

    def _validate_proposal(self, proposal: Any, diagnosis: Mapping[str, Any],
                           menu: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
        if not isinstance(proposal, Mapping):
            return False, "PROPOSAL_NOT_OBJECT"
        status = str(proposal.get("status") or "").upper()
        if status not in ("", "OK", "PROPOSED", "SAMPLED"):
            return False, str(proposal.get("reason_code") or status
                              or "PROVIDER_DEGRADED")
        decision = str(proposal.get("decision") or "").upper()
        actions = [str(item).upper() for item in
                   menu.get("menu_actions") or ["KEEP", "TRAIN"]]
        if decision not in actions:
            return False, "ILLEGAL_ACTION_REJECTED"
        presets = [str(item) for item in menu.get("menu_presets") or []]
        preset_id = proposal.get("preset_id")
        if decision == "TRAIN" and preset_id not in presets:
            return False, "UNREGISTERED_PRESET_REJECTED"
        if decision == "TRAIN":
            fit_presets = {str(item.get("preset_id"))
                           for item in (self.config.get("fit_rule") or {})
                           .get("presets") or []
                           if isinstance(item, Mapping)
                           and item.get("preset_id") is not None}
            if preset_id is None or str(preset_id) not in fit_presets:
                return False, "PRESET_NOT_REGISTERED_IN_FIT_RULE"
        evidence = [str(item) for item in proposal.get("evidence_ids") or []]
        allowed = set(str(item) for item in diagnosis.get("evidence_ids") or [])
        if not evidence:
            return False, "EVIDENCE_REQUIRED"
        if not set(evidence).issubset(allowed):
            return False, "EVIDENCE_NOT_IN_WHITELIST"
        if decision == "TRAIN":
            budget = dict(self.config.get("budget") or {})
            used = int(self.s["budget"]["used"].get("candidates", 0))
            if used >= int(budget.get("max_total_candidates", 0)):
                return False, "BUDGET_EXHAUSTED"
        return True, None

    # ------------------------------------------------------------------
    # 训练许可 + 候选训练
    # ------------------------------------------------------------------
    def _fit_manifest_relative_path(self, candidate_id: str) -> str:
        return "work/fit_manifests/{}.json".format(candidate_id)

    def _build_fit_manifest(self, *, candidate_id: str, round_index: int,
                            trigger_event_id: str,
                            selection: Mapping[str, Any],
                            fit_samples: Sequence[FitSample]
                            ) -> Tuple[Dict[str, Any], str]:
        """构造并落盘「实际拟合清单」：trainer 收到的每一行及其用途。

        清单是确定性的（不含时间戳/本机路径/run_id），所以同一前沿的
        kill/resume 重算得到同一 manifest_sha256；内容只保留 sha256 摘要，
        不写原始标签值。
        """

        selection_detail = {
            str(item["event_id"]): dict(item)
            for item in selection.get("selected_detail") or []}
        by_event: Dict[str, List[FitSample]] = {}
        rows: List[Dict[str, Any]] = []
        purpose_counts = {"init_fit": 0, "released_event": 0}
        source_counts: Dict[str, int] = {}
        for row_index, sample in enumerate(fit_samples):
            source_event_id = str(sample.source_event_id)
            purpose = ("init_fit" if source_event_id == "init_fit"
                       else "released_event")
            purpose_counts[purpose] += 1
            source_counts[source_event_id] = \
                source_counts.get(source_event_id, 0) + 1
            if purpose == "released_event":
                by_event.setdefault(source_event_id, []).append(sample)
            rows.append({
                "row_index": int(row_index),
                "purpose": purpose,
                "source_event_id": source_event_id,
                "sample_id_sha256": _sha256_bytes(
                    str(sample.sample_id).encode("utf-8"))})
        per_event: List[Dict[str, Any]] = []
        for event_id in selection.get("eligible_event_ids") or []:
            event_id = str(event_id)
            samples = by_event.get(event_id, [])
            detail = selection_detail.get(event_id) or {}
            per_event.append({
                "event_id": event_id,
                "purpose": "released_event",
                "row_count": len(samples),
                "contributed": bool(samples),
                "fit_eligible_from_round":
                    detail.get("fit_eligible_from_round"),
                "fit_eligible_source": detail.get("fit_eligible_source"),
                "training_use": detail.get("training_use"),
                "training_use_source": detail.get("training_use_source"),
                "legacy_backfilled": bool(detail.get("legacy_backfilled")),
                "sample_ids_sha256": (
                    _digest_json([str(item.sample_id) for item in samples])
                    if samples else None),
                "label_sha256": (
                    _digest_json([float(item.label) for item in samples])
                    if samples else None)})
        manifest: Dict[str, Any] = {
            "schema": "zxe-fit-manifest/1.0",
            "candidate_id": str(candidate_id),
            "task_key": str(self.task_key),
            "trigger_event_id": str(trigger_event_id),
            "round_index": int(round_index),
            "round_semantics": FIT_ROUND_SEMANTICS,
            "allowed_training_use": list(
                selection.get("allowed_training_use") or []),
            "eligible_event_ids": list(
                selection.get("eligible_event_ids") or []),
            "excluded_event_ids": list(
                selection.get("excluded_event_ids") or []),
            "excluded": [dict(item) for item in
                         selection.get("excluded") or []],
            "backfilled": [dict(item) for item in
                           selection.get("backfilled") or []],
            "legacy_backfilled_event_ids": list(
                selection.get("legacy_backfilled_event_ids") or []),
            "init_fit_rows": int(purpose_counts["init_fit"]),
            "per_event": per_event,
            "row_purpose_counts": dict(purpose_counts),
            "rows": rows,
            "total_rows": len(fit_samples),
            "fit_event_ids": sorted(source_counts),
            "source_event_row_counts": dict(sorted(source_counts.items())),
            "sample_ids_sha256": _digest_json(
                [str(sample.sample_id) for sample in fit_samples]),
            "label_sha256": _digest_json(
                [float(sample.label) for sample in fit_samples]),
            "row_purpose_sequence_sha256": _digest_json(
                [row["purpose"] for row in rows]),
            "row_purpose_by_sample_sha256": _digest_json([
                [row["purpose"], row["sample_id_sha256"]] for row in rows]),
            "note": ("清单只含 sha256 摘要，不写原始标签值；total_rows 等于 "
                     "driver.train_candidate 实际收到的 fit_samples 行数，"
                     "purpose 区分 init_fit 与 released_event")}
        manifest_sha = _digest_json(manifest)
        write_json(self.exp_dir / self._fit_manifest_relative_path(
            candidate_id), {**manifest, "manifest_sha256": manifest_sha})
        return manifest, manifest_sha

    def _fit_eligibility_summary(self, *, selection: Mapping[str, Any],
                                 manifest: Mapping[str, Any],
                                 manifest_sha: str,
                                 candidate_id: str) -> Dict[str, Any]:
        """PERMIT/候选记录里的资格摘要（含 manifest 摘要与逐事件行数）。"""

        return {
            "round_index": int(manifest.get("round_index") or 0),
            "round_semantics": FIT_ROUND_SEMANTICS,
            "allowed_training_use": list(
                manifest.get("allowed_training_use") or []),
            "eligible_event_ids": list(
                manifest.get("eligible_event_ids") or []),
            "excluded_event_ids": list(
                manifest.get("excluded_event_ids") or []),
            "excluded_reasons": [
                {"event_id": item.get("event_id"),
                 "reason": item.get("reason")}
                for item in manifest.get("excluded") or []],
            "legacy_backfilled_event_ids": list(
                manifest.get("legacy_backfilled_event_ids") or []),
            "backfilled_fields": [
                {"event_id": item.get("event_id"),
                 "field": item.get("field"),
                 "source": item.get("source")}
                for item in manifest.get("backfilled") or []],
            "n_eligible_events": len(
                manifest.get("eligible_event_ids") or []),
            "n_excluded_events": len(
                manifest.get("excluded_event_ids") or []),
            "init_fit_rows": int(manifest.get("init_fit_rows") or 0),
            "released_event_rows": int(
                (manifest.get("row_purpose_counts") or {})
                .get("released_event", 0)),
            "total_rows": int(manifest.get("total_rows") or 0),
            "per_event_row_counts": {
                str(item["event_id"]): int(item["row_count"])
                for item in manifest.get("per_event") or []},
            "fit_event_ids": list(manifest.get("fit_event_ids") or []),
            "fit_manifest_path": self._fit_manifest_relative_path(
                candidate_id),
            "fit_manifest_sha256": manifest_sha,
            "n_selected_events": int(selection.get("n_selected") or 0),
            "n_excluded_candidates": int(selection.get("n_excluded") or 0)}

    def _maybe_train(self, event: StreamEvent, index: int,
                     decision: DecisionRecord) -> None:
        if decision.decision != "TRAIN" or self._promotion_budget_spent():
            return
        if self.s.get("pending_candidate") or self.s.get("pending_effect"):
            self._commit(stage="TIMEOUT",
                         key="{}:candidate-in-flight".format(event.event_id),
                         status="SKIPPED_CANDIDATE_IN_FLIGHT",
                         payload={"event_id": event.event_id,
                                  "pending_gate": bool(self.s.get("pending_candidate")),
                                  "pending_effect": bool(self.s.get("pending_effect"))})
            return
        # Only development events run the forward promotion gate. A scheduled
        # effect also needs a later scored event (the gate block can score it).
        if (index + 1 >= len(self._events)
                or self._effective_from_event_id(index + 1) is None):
            self._commit(stage="TIMEOUT",
                         key="{}:no-effective-window".format(event.event_id),
                         status="SKIPPED_NO_EFFECTIVE_WINDOW",
                         payload={"event_id": event.event_id,
                                  "remaining_dev_events": len(self._events) - index - 1,
                                  "remaining_gate_events": len(self._gate_events)})
            return
        budget = dict(self.config.get("budget") or {})
        used = int(self.s["budget"]["used"].get("candidates", 0))
        limit = int(budget.get("max_total_candidates", 0))
        if used >= limit:
            self._commit(stage="TIMEOUT", key="{}:budget".format(event.event_id),
                         status="BUDGET_EXHAUSTED",
                         payload={"event_id": event.event_id, "used": used,
                                  "limit": limit})
            return
        presets = {str(item["preset_id"]): dict(item)
                   for item in (self.config.get("fit_rule") or {})
                   .get("presets") or []
                   if isinstance(item, Mapping)
                   and item.get("preset_id") is not None}
        preset_id = (None if decision.preset_id is None
                     else str(decision.preset_id))
        preset = presets.get(preset_id) if preset_id is not None else None
        if not preset:
            # fail-closed：未登记 preset 绝不静默回退到第一个预设，拒绝训练并留痕。
            detail = {
                "event_id": event.event_id,
                "candidate_preset_id": preset_id,
                "registered_presets": sorted(presets),
                "decision_source": decision.source,
                "reason_code": "PRESET_NOT_REGISTERED_IN_FIT_RULE",
                "fail_closed": True,
            }
            self._write_json(
                "candidates/{}-preset-rejected.json".format(event.event_id),
                {"at": _utc_now(), **detail})
            self._commit(
                stage="PERMIT",
                key="{}:preset-rejected".format(event.event_id),
                status="PRESET_NOT_REGISTERED", payload=detail,
                state_patch={"preset_rejections": list(
                    (self.s.get("preset_rejections") or []) + [detail])})
            return
        # 训练资格唯一入口：released 文件 + judgeable + training_use allowlist +
        # round_index >= fit_eligible_from_round。轮次语义与 candidate_id 的
        # {index+1} / train_candidate(round_index=...) 完全一致（见模块注释）。
        round_index = index + 1
        selection = self._select_fit_events(round_index=round_index)
        released = selection["selected"]
        try:
            fit_samples = self.driver.build_fit_samples(
                init_fit=self._init_fit, released=released,
                fit_rule=dict(self.config.get("fit_rule") or {}))
        except Exception as exc:  # noqa: BLE001
            self._write_json("candidates/{}-fit-failed.json".format(
                event.event_id), {
                    "at": _utc_now(),
                    "error": "{}: {}".format(type(exc).__name__, exc),
                    "round_index": round_index,
                    "eligible_event_ids": list(
                        selection.get("eligible_event_ids") or []),
                    "excluded_event_ids": list(
                        selection.get("excluded_event_ids") or [])})
            return
        if not fit_samples:
            self._write_json("candidates/{}-no-fit-samples.json".format(
                event.event_id), {
                    "at": _utc_now(),
                    "round_index": round_index,
                    "eligible_event_ids": list(
                        selection.get("eligible_event_ids") or []),
                    "excluded_event_ids": list(
                        selection.get("excluded_event_ids") or [])})
            return
        candidate_id = "cand-{}-{}-{}".format(self.task_key, index + 1, used + 1)
        # 实际拟合清单：先按 trainer 真正收到的 fit_samples 逐行生成并落盘，
        # 再发 PERMIT；清单 sha256 一并写入 PERMIT 与候选记录。
        manifest, manifest_sha = self._build_fit_manifest(
            candidate_id=candidate_id, round_index=round_index,
            trigger_event_id=event.event_id, selection=selection,
            fit_samples=fit_samples)
        fit_eligibility = self._fit_eligibility_summary(
            selection=selection, manifest=manifest,
            manifest_sha=manifest_sha, candidate_id=candidate_id)
        fit_event_ids = list(manifest["fit_event_ids"])
        if int(manifest["total_rows"]) != len(fit_samples):
            raise StateError(
                "拟合清单行数与 trainer 输入不一致: {} vs {}".format(
                    manifest["total_rows"], len(fit_samples)))
        permit_budget = {"used_candidates_before": used,
                         "max_total_candidates": limit,
                         "preset_id": preset.get("preset_id")}
        permit_id = "permit-{}".format(candidate_id)
        self._commit(
            stage="PERMIT", key=candidate_id, status="GRANTED",
            payload={"candidate_id": candidate_id, "event_id": event.event_id,
                     "preset_id": preset.get("preset_id"),
                     "fit_event_ids": fit_event_ids,
                     "fit_sample_count": len(fit_samples),
                     "fit_manifest_path": fit_eligibility["fit_manifest_path"],
                     "fit_manifest_sha256": manifest_sha,
                     "fit_eligibility": fit_eligibility,
                     "budget": permit_budget},
            result={"permit_id": permit_id,
                    "fit_sample_count": len(fit_samples),
                    "fit_manifest_sha256": manifest_sha})
        self.ledger.add_training_permit(
            permit_id, self.run_id, event.event_id, candidate_id,
            fit_event_ids, len(fit_samples), preset, permit_budget)
        base = self._arm_model("E2")
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            candidate = self.driver.train_candidate(
                base=base, fit_samples=fit_samples, preset=preset,
                out_dir=self.exp_dir / "candidates",
                candidate_id=candidate_id, round_index=round_index)
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - started
            self._training_seconds += elapsed
            # The frozen candidate limit counts admitted trainer attempts.
            # A failure still consumes this slot and actual measured compute.
            resources = {"wall_seconds": elapsed,
                         "cpu_seconds": time.process_time() - cpu_started,
                         "candidate_attempts": 1, "trained_candidates": 0}
            import traceback

            self._write_json("candidates/{}-failed.json".format(candidate_id), {
                "at": _utc_now(),
                "error": "{}: {}".format(type(exc).__name__, exc),
                "traceback": traceback.format_exc(),
                "parent_sha256": base.sha256,
                "resources": resources,
                "fit_sample_count": len(fit_samples),
                "fit_manifest_path": fit_eligibility["fit_manifest_path"],
                "fit_manifest_sha256": manifest_sha})
            self._commit(stage="TRAIN", key=candidate_id,
                         status="CANDIDATE_FAILED",
                         payload={"candidate_id": candidate_id,
                                  "error": str(exc),
                                  "fit_manifest_sha256": manifest_sha,
                                  "fit_sample_count": len(fit_samples)},
                         budget_delta={"candidates": 1},
                         state_patch={"candidates": {
                             candidate_id: {
                                 "candidate_id": candidate_id,
                                 "status": "CANDIDATE_FAILED",
                                 "parent_sha256": base.sha256,
                                 "resources": resources,
                                 "trained_after_event": event.event_id,
                                 "error": "{}: {}".format(
                                     type(exc).__name__, exc),
                                 "fit_sample_count": len(fit_samples),
                                 "fit_event_ids": fit_event_ids,
                                 "fit_manifest_path":
                                     fit_eligibility["fit_manifest_path"],
                                 "fit_manifest_sha256": manifest_sha,
                                 "fit_manifest_total_rows":
                                     int(manifest["total_rows"]),
                                 "fit_manifest_round_index": round_index,
                                 "fit_eligibility": fit_eligibility,
                                 "trainer_reported_fit_rows": None,
                                 "steps": 0}}})
            self.ledger.add_candidate(candidate_id, self.run_id, "E2",
                                      event.event_id, "", {"preset": preset},
                                      "CANDIDATE_FAILED")
            return
        self._training_seconds += time.perf_counter() - started
        # 验收以 trainer 实际收到行及用途为准：优先核对 driver 自报的
        # fit_summary.n_fit_samples（stream 各 driver 均提供）与清单 total_rows。
        reported_fit_rows: Optional[int] = None
        try:
            summary = dict(candidate.fit_summary or {})
            if summary.get("n_fit_samples") is not None:
                reported_fit_rows = int(summary["n_fit_samples"])
        except Exception:  # noqa: BLE001
            reported_fit_rows = None
        trainer_rows_match = (None if reported_fit_rows is None
                              else reported_fit_rows == len(fit_samples))
        record = candidate.record()
        record.update({
            "parent_sha256": base.sha256,
            "resources": {"wall_seconds": time.perf_counter() - started,
                          "cpu_seconds": time.process_time() - cpu_started,
                          "candidate_attempts": 1, "trained_candidates": 1},
            "trained_after_event": event.event_id,
            "gate_target_event_id": self._events[index + 1].event_id,
            "status": "PENDING_GATE", "preset": preset,
            "fit_sample_count": len(fit_samples),
            "fit_event_ids": fit_event_ids,
            "fit_manifest_path": fit_eligibility["fit_manifest_path"],
            "fit_manifest_sha256": manifest_sha,
            "fit_manifest_total_rows": int(manifest["total_rows"]),
            "fit_manifest_round_index": round_index,
            "fit_eligibility": fit_eligibility,
            "trainer_reported_fit_rows": reported_fit_rows,
            "trainer_fit_rows_match": trainer_rows_match})
        self._commit(stage="TRAIN", key=candidate_id, status="TRAINED",
                     payload={"candidate_id": candidate_id,
                              "artifact_sha256": candidate.sha256,
                              "steps": candidate.steps,
                              "fit_sample_count": len(fit_samples),
                              "preset_id": preset.get("preset_id"),
                              "fit_event_ids": record["fit_event_ids"],
                              "fit_manifest_sha256": manifest_sha,
                              "trainer_reported_fit_rows": reported_fit_rows,
                              "trainer_fit_rows_match": trainer_rows_match,
                              "trained_after_event": event.event_id},
                     result=record, budget_delta={"candidates": 1},
                     state_patch={"pending_candidate": record,
                                  "candidates": {candidate_id: record}})
        self.ledger.add_candidate(candidate_id, self.run_id, "E2",
                                  event.event_id, candidate.sha256,
                                  {"preset": preset,
                                   "fit_event_ids": record["fit_event_ids"],
                                   "fit_manifest_sha256": manifest_sha},
                                  "PENDING_GATE")
        self.ledger.add_artifact(candidate_id, self.run_id, "E2", "candidate",
                                 candidate.sha256, candidate.artifact_path,
                                 {"steps": candidate.steps,
                                  "digests": candidate.digests})

    def _released_events(self, *, exclude_event: Optional[str] = None,
                         round_index: Optional[int] = None) -> Dict[str, Any]:
        """已释放事件（保留给证据重建/门控替代证据的兼容入口）。

        修复点：本方法不再只按 judgeable + released 文件存在筛选，而是统一走
        ``select_fit_events`` 的四条资格规则（见 ``_select_fit_events``）。
        ``round_index`` 未显式给出时用当前游标推导（门控块阶段等于 dev 事件数
        +1）；训练路径由 ``_maybe_train`` 传入与 candidate_id 一致的轮次。
        """

        selection = self._select_fit_events(round_index=round_index)
        released = dict(selection["selected"])
        if exclude_event is not None:
            released.pop(str(exclude_event), None)
        return released


    # ------------------------------------------------------------------
    # 前向门控 / 晋升 / 监测 / 回滚
    # ------------------------------------------------------------------
    def _gate_candidate(self, event: StreamEvent, index: int,
                        candidate_shadow: Mapping[str, Any],
                        row: Mapping[str, Any]) -> None:
        pending = candidate_shadow["candidate"]
        scores = dict(row.get("scores") or {})
        if not row.get("judgeable") or "candidate" not in scores:
            return
        key = "{}:{}".format(event.event_id, pending["candidate_id"])
        committed = self.store.find_committed("GATE", key)
        if committed:
            verdict_record = dict(committed["result"]["verdict"])
        else:
            gate_rule = dict(self.config.get("gate_rule") or {})
            verdict = self.driver.gate(
                candidate=scores["candidate"],
                incumbent=dict(scores.get("E2") or {}),
                static=dict(scores.get("E0") or {}),
                support=dict((row.get("supports") or {}).get("E0") or {}),
                gate_rule=gate_rule)
            if self.task_key == "B" and verdict.reason_code == "PASS_SUBSTITUTE_LOO":
                from zhixun_engine.tasks.bearing.substitute_evidence import check

                verdict = check(self, verdict, pending, gate_rule)
            gate_id = "gate-{}".format(pending["candidate_id"])
            self.ledger.add_gate(
                gate_id, self.run_id, event.event_id, pending["candidate_id"],
                "forward_shadow", scores["candidate"],
                dict(scores.get("E2") or {}), dict(scores.get("E0") or {}),
                dict((row.get("supports") or {}).get("E0") or {}),
                verdict.decision, verdict.reason_code, dict(verdict.detail))
            write_json(self.exp_dir / "gates"
                       / "{}.json".format(pending["candidate_id"]), {
                           "gate_id": gate_id, "event_id": event.event_id,
                           "candidate_id": pending["candidate_id"],
                           "kind": "forward_shadow",
                           "verdict": verdict.record(),
                           "candidate_metrics": scores["candidate"],
                           "incumbent_metrics": dict(scores.get("E2") or {}),
                           "static_metrics": dict(scores.get("E0") or {}),
                           "support": dict(
                               (row.get("supports") or {}).get("E0") or {})})
            attempts = dict(self.s.get("gate_attempts") or {})
            attempt_count = int(attempts.get(pending["candidate_id"], 0)) + 1
            attempts[pending["candidate_id"]] = attempt_count
            verdict_record = {"verdict": verdict.record(),
                              "attempt": attempt_count,
                              "event_id": event.event_id}
            self._commit(stage="GATE", key=key, status=verdict.decision,
                         payload={"candidate_id": pending["candidate_id"],
                                  "event_id": event.event_id,
                                  "decision": verdict.decision,
                                  "reason_code": verdict.reason_code,
                                  "attempt": attempt_count,
                                  "support": dict(
                                      (row.get("supports") or {}).get("E0") or {})},
                         result={"verdict": verdict_record},
                         state_patch={"gate_attempts": attempts})
            self.ledger.add_decision(
                "gate-dec-{}-{}".format(pending["candidate_id"],
                                        event.event_id), self.run_id,
                "gate", event.event_id, pending["candidate_id"],
                verdict.decision, verdict.reason_code, event.arrival_order)
        verdict = dict(verdict_record["verdict"])
        decision = str(verdict["decision"])
        candidates = dict(self.s.get("candidates") or {})
        record = dict(candidates.get(pending["candidate_id"]) or {})
        if decision == "PASS":
            effective_event = self._effective_from_event_id(index)
            if effective_event is None:
                record.update({"status": "NO_EFFECTIVE_WINDOW",
                               "gate_decision": decision, "gate_verdict": verdict})
                self._commit(
                    stage="EFFECT", key="window-{}".format(pending["candidate_id"]),
                    status="NO_EFFECTIVE_WINDOW",
                    payload={"candidate_id": pending["candidate_id"],
                             "event_id": event.event_id},
                    state_patch={"pending_candidate": None,
                                 "candidates": {pending["candidate_id"]: record}})
                return
            used = int(self.s["budget"]["used"].get("promotions", 0))
            limit = self.s["budget"]["limits"].get("max_promotions")
            if effective_event is not None and limit is not None and used >= int(limit):
                record.update({"status": "PROMOTION_BUDGET_EXHAUSTED",
                               "gate_decision": decision, "gate_verdict": verdict})
                candidates[pending["candidate_id"]] = record
                self._commit(
                    stage="EFFECT", key="promotion-budget-{}".format(pending["candidate_id"]),
                    status="PROMOTION_BUDGET_EXHAUSTED",
                    payload={"candidate_id": pending["candidate_id"], "used": used, "limit": limit},
                    state_patch={"pending_candidate": None, "candidates": candidates})
                return
            previous = self._arm_model("E2").record()
            pending_effect = {
                "candidate_id": pending["candidate_id"], "candidate": record,
                "artifact_path": pending["artifact_path"],
                "sha256": pending["sha256"],
                "digests": dict(pending.get("digests") or {}),
                "meta": dict(pending.get("meta") or {}),
                "effective_from_index": index + 1,
                "effective_from_event_id": effective_event,
                "decided_event_id": event.event_id,
                "previous_stable": previous,
                "gate_metrics": scores["candidate"],
                "incumbent_metrics": dict(scores.get("E2") or {}),
                "decided_at": _utc_now()}
            record.update({"status": "PROMOTION_PENDING",
                           "gate_decision": decision,
                           "gate_verdict": verdict})
            candidates[pending["candidate_id"]] = record
            receipt = {
                "receipt_id": "release-{}".format(pending["candidate_id"]),
                "candidate_id": pending["candidate_id"],
                "artifact_sha256": pending["sha256"],
                "event_id": event.event_id, "platform": "LOCAL_LOOPBACK",
                "verified": True, "issued_at": _utc_now(),
                "effective_from_event_id":
                    pending_effect["effective_from_event_id"]}
            receipts = dict(self.s.get("release_receipts") or {})
            receipts[receipt["receipt_id"]] = receipt
            self.store.record_receipt(receipt)
            duplicate_receipts = list(self.faults.get("duplicate_receipts") or [])
            if receipt["receipt_id"] in duplicate_receipts:
                duplicate = self.store.record_receipt(receipt)
                self._write_json("evidence/duplicate_receipt.json", duplicate)
            self.ledger.add_release(receipt["receipt_id"], self.run_id,
                                    event.event_id, pending["candidate_id"],
                                    pending["sha256"], "LOCAL_LOOPBACK",
                                    receipt, True)
            self._commit(stage="PUBLISH", key=pending["candidate_id"],
                         status="STAGED",
                         payload={"candidate_id": pending["candidate_id"],
                                  "artifact_sha256": pending["sha256"],
                                  "decision_event": event.event_id},
                         result={"submission": receipt})
            self._commit(stage="RECEIPT", key=pending["candidate_id"],
                         status="VERIFIED",
                         payload={"receipt_id": receipt["receipt_id"],
                                  "artifact_sha256": pending["sha256"]},
                         result={"receipt": receipt})
            self._commit(stage="EFFECT", key=pending["candidate_id"],
                         status="PENDING", payload=pending_effect,
                         state_patch={"pending_candidate": None,
                                      "pending_effect": pending_effect,
                                      "candidates": candidates,
                                      "release_receipts": receipts})
        elif decision == "REJECT":
            record.update({"status": "REJECTED", "gate_decision": "REJECT",
                           "gate_verdict": verdict})
            candidates[pending["candidate_id"]] = record
            self._commit(stage="EFFECT",
                         key="reject-{}".format(pending["candidate_id"]),
                         status="CANDIDATE_REJECTED",
                         payload={"candidate_id": pending["candidate_id"],
                                  "verdict": verdict},
                         state_patch={"pending_candidate": None,
                                      "independent_candidate": record,
                                      "candidates": candidates})
        else:
            attempts = int((self.s.get("gate_attempts") or {}).get(
                pending["candidate_id"], 0))
            max_attempts = int(self.faults.get(
                "max_gate_attempts", DEFAULT_MAX_GATE_ATTEMPTS))
            if attempts >= max_attempts:
                record.update({"status": "DEFERRED", "gate_decision": "DEFER",
                               "gate_verdict": verdict})
                candidates[pending["candidate_id"]] = record
                self._commit(stage="TIMEOUT",
                             key="defer-{}".format(pending["candidate_id"]),
                             status="DEFER_EXHAUSTED",
                             payload={"candidate_id": pending["candidate_id"],
                                      "attempts": attempts, "verdict": verdict},
                             state_patch={"pending_candidate": None,
                                          "independent_candidate": record,
                                          "candidates": candidates})
            else:
                record.update({"status": "PENDING_GATE",
                               "gate_decision": "DEFER",
                               "gate_verdict": verdict})
                candidates[pending["candidate_id"]] = record
                self._commit(stage="EFFECT",
                             key="defer-{}".format(pending["candidate_id"]),
                             status="PENDING_NEXT_GATE",
                             payload={"candidate_id": pending["candidate_id"],
                                      "attempts": attempts},
                             state_patch={"candidates": candidates})

    def _effective_from_event_id(self, index: int) -> Optional[str]:
        """晋升/回滚生效事件：优先下一个 dev 事件；若 PASS 发生在最后一个
        dev 事件，则下一个事件是门控块首事件（r5 修复：此前记为 None）。"""
        if index + 1 < len(self._events):
            return self._events[index + 1].event_id
        gate_events = list(getattr(self, "_gate_events", []) or [])
        if gate_events:
            return gate_events[0].event_id
        return None

    def _apply_pending_effects(self, index: int, event: StreamEvent) -> None:
        pending_effect = self.s.get("pending_effect")
        if pending_effect and int(pending_effect["effective_from_index"]) <= index:
            key = "{}:effective".format(pending_effect["candidate_id"])
            if self.store.find_committed("EFFECT", key) is None:
                record = {"arm_id": "E2",
                          "artifact_path": pending_effect["artifact_path"],
                          "sha256": pending_effect["sha256"],
                          "digests": dict(pending_effect.get("digests") or {}),
                          "meta": {**dict(pending_effect.get("meta") or {}),
                                   "candidate_id":
                                       pending_effect["candidate_id"]}}
                self._set_arm_model("E2", record)
                candidates = dict(self.s.get("candidates") or {})
                promo_record = dict(candidates.get(
                    pending_effect["candidate_id"]) or {})
                promo_record.update({"status": "PROMOTED",
                                     "effective_event_id": event.event_id})
                candidates[pending_effect["candidate_id"]] = promo_record
                self._commit(
                    stage="EFFECT", key=key, status="EFFECTIVE",
                    payload={"candidate_id": pending_effect["candidate_id"],
                             "effective_event_id": event.event_id,
                             "from_sha256":
                                 pending_effect["previous_stable"]["sha256"],
                             "to_sha256": pending_effect["sha256"]},
                    result={"effective_event_id": event.event_id},
                    state_patch={
                        "pending_effect": None,
                        "candidates": candidates,
                        "previous_stable": pending_effect["previous_stable"],
                        "promotions": list((self.s.get("promotions") or []) + [{
                            "candidate_id": pending_effect["candidate_id"],
                            "decided_event_id":
                                pending_effect["decided_event_id"],
                            "effective_event_id": event.event_id,
                            "decided_at": pending_effect["decided_at"],
                            "gate_metrics": pending_effect["gate_metrics"],
                            "incumbent_metrics":
                                pending_effect["incumbent_metrics"],
                            "from_sha256":
                                pending_effect["previous_stable"]["sha256"],
                            "to_sha256": pending_effect["sha256"]}]),
                        "monitoring": {
                            "started": True,
                            "records": list(((self.s.get("monitoring") or {})
                                             .get("records")) or []),
                            "consecutive_alerts": 0,
                            "reference": {
                                "static_same_batch":
                                    pending_effect.get("incumbent_metrics"),
                                "previous_stable_sha256":
                                    pending_effect["previous_stable"]["sha256"],
                                "promotion_gate_metrics":
                                    pending_effect.get("gate_metrics")}}},
                    budget_delta={"promotions": 1})
                self.ledger.add_effect(
                    "promote-{}".format(pending_effect["candidate_id"]),
                    self.run_id, pending_effect["decided_event_id"],
                    pending_effect["candidate_id"],
                    pending_effect["previous_stable"]["sha256"],
                    pending_effect["sha256"], "PROMOTION", event.event_id)
        pending_rollback = self.s.get("pending_rollback")
        if pending_rollback and \
                int(pending_rollback["effective_from_index"]) <= index:
            key = "{}:effective".format(pending_rollback["rollback_id"])
            if self.store.find_committed("ROLLBACK", key) is None:
                self._set_arm_model("E2", pending_rollback["restore_record"])
                self._commit(
                    stage="ROLLBACK", key=key, status="EFFECTIVE",
                    payload={"rollback_id": pending_rollback["rollback_id"],
                             "effective_event_id": event.event_id,
                             "restored_sha256":
                                 pending_rollback["restore_record"]["sha256"]},
                    result={"effective_event_id": event.event_id},
                    state_patch={"pending_rollback": None})
                self.ledger.add_effect(
                    pending_rollback["rollback_id"], self.run_id,
                    pending_rollback["decided_event_id"], "rollback",
                    pending_rollback["from_sha256"],
                    pending_rollback["restore_record"]["sha256"],
                    "ROLLBACK", event.event_id)

    def _monitor_event(self, event: StreamEvent, row: Mapping[str, Any]) -> None:
        monitoring = dict(self.s.get("monitoring") or {})
        if not monitoring.get("started"):
            return
        key = "{}:monitor".format(event.event_id)
        if self.store.find_committed("MONITOR", key):
            return
        if not row.get("judgeable"):
            verdict: Dict[str, Any] = {"verdict": "UNJUDGEABLE", "alerts": [],
                                       "detail": {"reason": "反馈不可判"}}
        else:
            scores = dict(row.get("scores") or {})
            reference = dict(monitoring.get("reference") or {})
            reference["static_current"] = dict(scores.get("E0") or {})
            verdict = dict(self.driver.monitor(
                arm={"arm_id": "E2",
                     "metrics": dict(scores.get("E2") or {})},
                event_metrics=dict(scores.get("E2") or {}),
                reference=reference,
                monitoring_rule=dict(self.config.get("monitoring") or {})))
        records = list(monitoring.get("records") or [])
        consecutive = (0 if verdict.get("verdict") != "ALERT" else
                       int(monitoring.get("consecutive_alerts", 0)) + 1)
        record = {"event_id": event.event_id, "verdict": verdict.get("verdict"),
                  "alerts": list(verdict.get("alerts") or []),
                  "detail": dict(verdict.get("detail") or {}),
                  "champion_sha256": row["model_sha256"]["E2"],
                  "consecutive_alerts": consecutive, "at": _utc_now()}
        records.append(record)
        rollback_decision: Dict[str, Any] = {"triggered": False,
                                             "code": "ROLLBACK_NOT_TRIGGERED"}
        if verdict.get("verdict") == "ALERT":
            comparison = dict(self.driver.rollback_reference(
                event_metrics=dict((row.get("scores") or {}).get("E2") or {}),
                static_metrics=dict((row.get("scores") or {}).get("E0") or {}),
                previous_stable=monitoring.get("reference")))
            continuous_trigger = consecutive >= 2
            condition = bool(comparison.get("trigger")) or continuous_trigger
            used_rollbacks = int(self.s["budget"]["used"].get("rollbacks", 0))
            limit = int((self.config.get("budget") or {}).get("max_rollbacks", 0))
            previous = self.s.get("previous_stable") or {}
            if condition and used_rollbacks < limit and previous:
                rollback_id = "rollback-{}".format(event.event_id)
                # r5 修复：恢复记录必须保留被恢复制品的完整 meta（steps/epochs/
                # kind/custom_predictor_module 等）。此前把 meta 覆盖为
                # {"rollback": True}，导致回滚后官方 worker 预测因
                # "checkpoint steps mismatch: actual=6630 expected=0" 崩溃
                # （任何发生回滚的 C 任务 run 都会在回滚后第一个事件失败；
                # r1/r4 恰好 0 回滚，从未覆盖该路径）。不改变门控/监测/预算语义。
                restore_record = {"arm_id": "E2",
                                  "artifact_path": previous["artifact_path"],
                                  "sha256": previous["sha256"],
                                  "digests": dict(previous.get("digests") or {}),
                                  "meta": {**dict(previous.get("meta") or {}),
                                           "rollback": True}}
                pending_rollback = {
                    "rollback_id": rollback_id,
                    "restore_record": restore_record,
                    "from_sha256": row["model_sha256"]["E2"],
                    "decided_event_id": event.event_id,
                    "effective_from_index":
                        int(self.s["cursor"]["next_event_index"]) + 1,
                    "effective_from_event_id": (
                        self._events[int(self.s["cursor"]["next_event_index"]) + 1]
                        .event_id
                        if int(self.s["cursor"]["next_event_index"]) + 1
                        < len(self._events) else None),
                    "comparison": comparison, "decided_at": _utc_now()}
                rollback_decision = {
                    "triggered": True, "code": "ROLLBACK_TRIGGERED",
                    "rollback_id": rollback_id, "condition": comparison,
                    "consecutive_alerts": consecutive,
                    "effective_from_event_id":
                        pending_rollback["effective_from_event_id"]}
                self._commit(
                    stage="ROLLBACK", key=rollback_id, status="DECIDED",
                    payload=rollback_decision,
                    result={"rollback": pending_rollback},
                    state_patch={
                        "pending_rollback": pending_rollback,
                        "rollbacks": list((self.s.get("rollbacks") or []) + [
                            rollback_decision])},
                    budget_delta={"rollbacks": 1})
                self.ledger.add_effect(
                    rollback_id, self.run_id, event.event_id, "rollback",
                    row["model_sha256"]["E2"], restore_record["sha256"],
                    "ROLLBACK",
                    str(pending_rollback["effective_from_event_id"]))
            elif condition and used_rollbacks >= limit:
                rollback_decision = {"triggered": False,
                                     "code": "ROLLBACK_BUDGET_EXHAUSTED"}
            elif not previous:
                rollback_decision = {"triggered": False,
                                     "code": "ROLLBACK_NO_PREVIOUS_STABLE"}
            else:
                rollback_decision = {"triggered": False,
                                     "code": "ROLLBACK_CONDITIONS_NOT_MET",
                                     "condition": comparison}
        self._commit(stage="MONITOR", key=key, status="OK", payload=record,
                     result={"record": record,
                             "rollback_decision": rollback_decision},
                     state_patch={"monitoring": {
                         "started": True, "records": records,
                         "consecutive_alerts": consecutive,
                         "reference": monitoring.get("reference")}})
        self.ledger.add_monitoring(
            "monitor-{}".format(event.event_id), self.run_id, event.event_id,
            row["model_sha256"]["E2"],
            dict((row.get("scores") or {}).get("E2") or {}),
            str(verdict.get("verdict")), list(verdict.get("alerts") or []),
            rollback_decision)
        self._write_json("monitoring/{}.json".format(event.event_id),
                         {"record": record,
                          "rollback_decision": rollback_decision})

    # ------------------------------------------------------------------
    # 汇总与验收
    # ------------------------------------------------------------------
    def _per_event_table_rows(self, score_rows: Sequence[Mapping[str, Any]]
                              ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        promotions = {item.get("effective_event_id"): item
                      for item in self.s.get("promotions") or []}
        decisions = {item.get("event_id"): item
                     for item in self.s.get("decisions") or []}
        monitors = {item.get("event_id"): item for item in
                    (self.s.get("monitoring") or {}).get("records") or []}
        for item in score_rows:
            event_id = item.get("event_id")
            scores = dict(item.get("scores") or {})
            e0 = dict(scores.get("E0") or {})
            e2 = dict(scores.get("E2") or {})
            display = dict(e2.get("display") or {})
            static_display = dict(e0.get("display") or {})
            decision = decisions.get(event_id) or {}
            e0_primary = static_display.get("primary")
            e2_primary = display.get("primary")
            row = {
                "event_id": event_id, "unit_id": item.get("unit_id"),
                "arrival_order": item.get("arrival_order"),
                "role": item.get("role"),
                "n_samples": item.get("n_samples"),
                "judgeable": item.get("judgeable"),
                "E0_primary": e0_primary, "E2_primary": e2_primary,
                "delta_primary": ((e2_primary - e0_primary)
                                  if e0_primary is not None and
                                  e2_primary is not None else None),
                "E2_model_sha256": (item.get("model_sha256") or {}).get("E2"),
                "candidate_sha256": item.get("candidate_sha256"),
                "candidate_id": item.get("candidate_id"),
                "decision": decision.get("decision"),
                "decision_source": decision.get("source"),
                "reason_code": decision.get("reason_code"),
                "monitor_verdict": (monitors.get(event_id) or {}).get("verdict"),
                "promotion": promotions.get(event_id),
                "static_display": static_display, "E2_display": display,
                "E0_metrics": e0, "E2_metrics": e2,
                "candidate_metrics": dict(scores.get("candidate") or {}),
                "supports": item.get("supports") or {},
            }
            rows.append(row)
        return rows

    def _render_per_event_markdown(self, rows: Sequence[Mapping[str, Any]]) -> str:
        labels = {"A": "Macro-F1", "B": "RMSE", "C": "RMSE"}
        primary = labels.get(self.task_key, "primary")
        columns = [("event_id", "事件"), ("n_samples", "样本数"),
                   ("E0_primary", "E0 {}".format(primary)),
                   ("E2_primary", "E2 {}".format(primary)),
                   ("delta_primary", "E2-E0"),
                   ("E2_model_sha256", "E2 模型 sha256"),
                   ("decision", "决策"), ("reason_code", "原因码"),
                   ("monitor_verdict", "监测")]
        lines = ["# 逐事件对照表（{}）".format(
            self.config.get("config_id", "")), ""]
        lines.append(_render_table([dict(row) for row in rows], columns))
        lines.append("")
        lines.append("| 事件 | 支持数 | E2 指标明细 |")
        lines.append("|---|---|---|")
        for row in rows:
            support = (row.get("supports") or {}).get("E0") or {}
            lines.append("| {} | {} | {} |".format(
                row.get("event_id"),
                support.get("n", support),
                json.dumps(row.get("E2_display") or {}, ensure_ascii=False)))
        return "\n".join(lines)

    def _semantic_digest(self) -> Dict[str, Any]:
        payload = {
            "per_event": [
                {"event_id": item.get("event_id"),
                 "judgeable": item.get("judgeable"),
                 "E0": (item.get("scores") or {}).get("E0"),
                 "E2": (item.get("scores") or {}).get("E2"),
                 "candidate": (item.get("scores") or {}).get("candidate")}
                for item in self.s.get("score_rows") or []],
            "arms": {arm: self.s["arms"][arm]["sha256"]
                     for arm in ("E0", "E2")},
            "budget": dict(self.s["budget"]),
            "promotions": [{k: item.get(k) for k in
                            ("candidate_id", "effective_event_id",
                             "to_sha256")}
                           for item in self.s.get("promotions") or []],
            "rollbacks": self.s.get("rollbacks") or [],
        }
        return {"sha256": _digest_json(payload), "payload": payload}

    def _build_checks(self, score_rows: Sequence[Mapping[str, Any]],
                      audit: Mapping[str, Any],
                      verdict: Mapping[str, Any],
                      semantic: Mapping[str, Any],
                      promotions: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        self._checks = []
        startup = int(audit.get("startup_opens_total") or 0)
        self._check("startup_zero_data_opens", startup == 0,
                    {"startup_opens_total": startup})
        phases = {phase: len(audit.get(phase) or []) for phase in
                  ("startup", "load", "recovery")}
        self._check("audit_three_phases_recorded",
                    phases["load"] > 0 or phases["recovery"] > 0, phases)
        init_record = self.store.find_committed("INIT", "initial-arms")
        self._check(
            "initial_arms_identical",
            init_record is not None and (
                init_record["result"]["arms"]["E0"]["sha256"] ==
                init_record["result"]["arms"]["E2"]["sha256"]),
            {"sha256": init_record["result"]["arms"]["E0"]["sha256"]}
            if init_record else None)
        all_two_phase = all(
            self.store.find_committed("SEAL", "{}:E2".format(
                item["event_id"])) is not None for item in score_rows)
        self._check("seal_before_feedback", all_two_phase,
                    {"n_events": len(score_rows)})
        per_unit = dict(audit.get("per_unit") or {})
        locked = list((self.config.get("source") or {}).get("locked_units") or [])
        locked_opens = {unit: int((per_unit.get(unit) or {}).get("opens_total", 0) or 0)
                        for unit in locked}
        self._check("locked_units_never_opened",
                    all(value == 0 for value in locked_opens.values()),
                    locked_opens)
        order = {event.event_id: event.arrival_order for event in self._events}
        promote_ok = True
        for promo in promotions:
            decided = str(promo.get("decided_event_id"))
            effective = str(promo.get("effective_event_id"))
            promote_ok = promote_ok and order.get(decided, -1) < order.get(
                effective, 10 ** 9)
        self._check("promotion_effective_from_next_event", promote_ok,
                    {"n_promotions": len(promotions)})
        budgets = dict(self.s["budget"]["limits"])
        used = dict(self.s["budget"]["used"])
        within = True
        for bucket, limit_name in (("candidates", "max_total_candidates"),
                                   ("promotions", "max_promotions"),
                                   ("rollbacks", "max_rollbacks")):
            if limit_name in budgets:
                within = within and int(used.get(bucket, 0)) <= int(
                    budgets[limit_name])
        self._check("budget_within_limits", within,
                    {"used": used, "limits": budgets})
        monitor_records = list((self.s.get("monitoring") or {})
                               .get("records") or [])
        self._check("monitoring_separate_from_gate",
                    all("gate_decision" not in json.dumps(item)
                        for item in monitor_records),
                    {"n_monitor_records": len(monitor_records)})
        self._check("aggregate_verdict_recorded",
                    isinstance(verdict, Mapping) and "status" in verdict,
                    dict(verdict or {}))
        self._check("per_event_results_complete",
                    len(score_rows) > 0, {"n_rows": len(score_rows)})
        self._check("semantic_digest_recorded", bool(semantic.get("sha256")),
                    {"sha256": semantic.get("sha256")})
        source = dict(getattr(self, "source_identity", {}) or {})
        claim_synthetic = str(self.evidence_class) == "SYNTHETIC_ONLY"
        source_synthetic = bool(source.get("synthetic"))
        self._check(
            "evidence_class_source_consistent",
            claim_synthetic == source_synthetic,
            {"evidence_class": str(self.evidence_class),
             "source_kind": source.get("kind"),
             "source_synthetic": source_synthetic,
             "source_origin": source.get("origin")})
        preset_rejections = list(self.s.get("preset_rejections") or [])
        self._check(
            "unregistered_preset_not_trained", not preset_rejections,
            {"n_rejections": len(preset_rejections),
             "reason_codes": sorted({str(item.get("reason_code"))
                                     for item in preset_rejections})})
        # 实际拟合清单验收：manifest 摘要自洽 + total_rows 等于候选 fit_sample_count
        # + trainer 自报行数一致 + 实际行只来自 init_fit 与获准事件。
        manifest_checked = 0
        manifest_problems: List[Dict[str, Any]] = []
        for candidate_id, candidate_record in sorted(
                (self.s.get("candidates") or {}).items()):
            record = dict(candidate_record or {})
            manifest_sha = str(record.get("fit_manifest_sha256") or "")
            if not manifest_sha:
                continue  # 旧运行恢复：候选记录没有清单字段，不适用
            rel = str(record.get("fit_manifest_path") or "")
            path = self.exp_dir / rel
            problem: Optional[str] = None
            if not rel or not path.is_file():
                problem = "MANIFEST_FILE_MISSING"
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": problem})
                continue
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "MANIFEST_UNREADABLE"})
                continue
            manifest_checked += 1
            embedded = (manifest.pop("manifest_sha256", None)
                        if isinstance(manifest, dict) else None)
            if not isinstance(manifest, dict):
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "MANIFEST_NOT_OBJECT"})
                continue
            if embedded != manifest_sha or _digest_json(manifest) != manifest_sha:
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "MANIFEST_SHA_MISMATCH"})
            total = int(manifest.get("total_rows") or 0)
            if total != int(record.get("fit_sample_count") or 0):
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "TOTAL_ROWS_MISMATCH"})
            if "fit_manifest_total_rows" in record and \
                    int(record.get("fit_manifest_total_rows") or -1) != total:
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "RECORD_TOTAL_ROWS_MISMATCH"})
            reported = record.get("trainer_reported_fit_rows")
            if reported is not None and int(reported) != total:
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "TRAINER_ROWS_MISMATCH"})
            counts = dict(manifest.get("row_purpose_counts") or {})
            if (int(counts.get("init_fit") or 0) +
                    int(counts.get("released_event") or 0)) != total:
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "PURPOSE_COUNT_MISMATCH"})
            rows = list(manifest.get("rows") or [])
            if len(rows) != total:
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "ROW_LIST_MISMATCH"})
            source_counts = dict(manifest.get("source_event_row_counts") or {})
            if set(source_counts) != set(manifest.get("fit_event_ids") or []):
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "FIT_EVENT_IDS_MISMATCH"})
            allowed_sources = set(
                manifest.get("eligible_event_ids") or []) | {"init_fit"}
            if not set(source_counts).issubset(allowed_sources):
                manifest_problems.append({"candidate_id": candidate_id,
                                          "problem": "INELIGIBLE_EVENT_IN_FIT_ROWS"})
        self._check(
            "fit_manifest_matches_trainer", not manifest_problems,
            {"n_checked": manifest_checked,
             "problems": manifest_problems[:10]})
        if self._probe_results:
            denied = all(not probe.get("allowed") for probe in self._probe_results
                         if probe.get("probe") in ("feedback_before_seal",
                                                   "tampered_seal",
                                                   "forged_event_id"))
            self._check("negative_probes_denied", denied, self._probe_results)
        return self._checks
