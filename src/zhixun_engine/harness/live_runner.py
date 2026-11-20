"""真实漂移数据流执行器实现（由 ``harness/live_stream.py`` 的契约驱动）。

一条可恢复、无人值守的执行路径：

    启动（startup 只读事件清单，0 数据文件打开）
      → 初始化拟合数据（获准历史，load 审计）
      → 每事件：到达登记 → begin_event（只特征）→ E0/E2/候选影子预测封存
         → 封存核验 → read_feedback（封存通过后才解析反馈）
         → 评分 → 诊断 → 规则/Qwen 决策 → 训练许可 + 候选训练
         → 下一事件前向门控 → 晋升（只从下一事件生效）→ 晋升后监测 → 回滚
         → 游标推进/状态提交
      → 独立门控块 → 汇总/逐事件表/验收检查/账本导出

TaskDriver 负责任务模型与指标语义；本模块负责流程/权限/账本/恢复/报告。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from zhixun_engine.harness.live_stages import StageMixin
from zhixun_engine.harness.ledger import Ledger
from zhixun_engine.harness.live_stream import (
    ArmModel,
    DecisionRecord,
    StreamEvent,
    TaskDriver,
    _digest_json,
    _peak_rss_mib,
    _run_id,
    _sha256_bytes,
    _utc_now,
    write_json,
)
from zhixun_engine.harness.resumable import (
    Interrupted,
    InterruptionController,
    StateError,
    StateStore,
    idempotency_key,
)
from zhixun_engine.harness.runtime import FileAccessRecorder

SCHEMA = "zxe-live-stream-result/1.0"


def _event_from_manifest(item: Mapping[str, Any]) -> StreamEvent:
    return StreamEvent(
        event_id=str(item["event_id"]),
        unit_id=str(item.get("unit_id") or item.get("unit") or ""),
        arrival_order=int(item.get("arrival_order", item.get("order", 0))),
        role=str(item.get("role") or "dev_stream"),
        meta=dict(item.get("meta") or {}))


def _describe_source(*, driver: Any, source: Any,
                     config: Mapping[str, Any]) -> Dict[str, Any]:
    """返回实际事件源身份（授权守卫用；不信任 config.evidence_class）。"""

    kind = str(getattr(source, "kind", "") or "")
    checks: Dict[str, Any] = {}
    if hasattr(driver, "source_checks"):
        try:
            checks = dict(driver.source_checks() or {})
        except Exception:  # noqa: BLE001
            checks = {}
    checks_kind = str(checks.get("kind") or "")
    config_kind = str((config.get("source") or {}).get("kind") or "")
    # 实际 source/driver 身份优先；config 声明只在两者都缺失时兜底。
    actual_markers = [item for item in (kind, checks_kind) if item]
    if actual_markers:
        synthetic = any("synthetic" in item.lower()
                        for item in actual_markers) or bool(
                            checks.get("synthetic"))
    else:
        synthetic = "synthetic" in config_kind.lower()
    return {
        "kind": kind or checks_kind or config_kind or "unknown",
        "config_kind": config_kind,
        "driver_source_checks_kind": checks_kind,
        "synthetic": bool(synthetic),
        "origin": "runtime",
    }


def _build_synthetic_pair(config: Mapping[str, Any]) -> Tuple[Any, Any]:
    """按 config 构造合成夹具 driver/source（SYNTHETIC_ONLY 事件流专用）。"""

    from zhixun_engine.harness.synthetic_live import (
        SyntheticDriver,
        SyntheticEventSource,
        build_fixture,
    )

    fixture = build_fixture(config)
    source = SyntheticEventSource(fixture)
    driver = SyntheticDriver(config=dict(config))
    return driver, source


class MockDecisionEngine:
    """确定性 Mock 决策引擎（零网络），用于证明合法提案进入训练许可→候选门控。

    profile:
      valid            合法 TRAIN 提案（默认）
      illegal_action   非法动作（直接晋升）→ 规则回退
      missing_evidence 证据引用越界 → 规则回退
      truncated        JSON 截断 → 规则回退
      timeout          Provider 超时 → 规则回退
    """

    def __init__(self, profile: str = "valid") -> None:
        self.profile = str(profile or "valid")
        self.calls: List[Dict[str, Any]] = []

    def propose(self, *, task_key: str, event: StreamEvent,
                diagnosis: Mapping[str, Any], row: Mapping[str, Any],
                menu: Mapping[str, Any],
                history: Any = None,
                live_budget: Optional[Mapping[str, Any]] = None,
                candidate_context: Optional[Mapping[str, Any]] = None,
                source_identity: Optional[Mapping[str, Any]] = None
                ) -> Dict[str, Any]:
        evidence = [str(item) for item in diagnosis.get("evidence_ids") or []]
        presets = [str(item) for item in menu.get("menu_presets") or []]
        self.calls.append({"event_id": event.event_id, "profile": self.profile,
                           "n_evidence": len(evidence), "presets": presets,
                           "candidates_used": int((live_budget or {}).get(
                               "used", {}).get("candidates", 0)
                               if isinstance(live_budget, Mapping) else 0)})
        if self.profile == "timeout":
            return {"status": "PROVIDER_TIMEOUT",
                    "reason_code": "PROVIDER_TIMEOUT",
                    "decision": None, "source": "MOCK_PROVIDER"}
        if self.profile == "truncated":
            return {"status": "TRUNCATED", "reason_code": "JSON_TRUNCATED",
                    "decision": "TRAIN",
                    "preset_id": presets[0] if presets else None,
                    "evidence_ids": evidence, "source": "MOCK_PROVIDER"}
        if self.profile == "illegal_action":
            return {"decision": "PROMOTE_NOW",
                    "preset_id": presets[0] if presets else None,
                    "evidence_ids": evidence, "source": "MOCK_PROVIDER",
                    "reason": "非法动作（直接晋升）"}
        if self.profile == "missing_evidence":
            return {"decision": "TRAIN",
                    "preset_id": presets[0] if presets else None,
                    "evidence_ids": ["ev-not-in-whitelist"],
                    "source": "MOCK_PROVIDER", "reason": "证据引用越界"}
        if not row.get("judgeable"):
            return {"decision": "KEEP", "evidence_ids": evidence[:1],
                    "source": "MOCK_PROVIDER", "reason": "反馈不可判，保持现役"}
        if not presets:
            return {"decision": "KEEP", "evidence_ids": evidence[:1],
                    "source": "MOCK_PROVIDER", "reason": "无登记训练预设，保持现役"}
        return {"decision": "TRAIN", "preset_id": presets[0],
                "evidence_ids": evidence[: max(1, min(len(evidence), 3))],
                "expected_gain": 0.02, "risk": "low",
                "source": "MOCK_PROVIDER",
                "reason": "Mock 合法提案：诊断证据支持在已登记预设上训练候选"}


class LiveStreamRunner(StageMixin):
    """E0 静态 / E2 自适应双臂真实漂移数据流。"""

    def __init__(self, *, config: Mapping[str, Any], config_path: Path,
                 config_sha256: str, driver: TaskDriver, source: Any,
                 exp_dir: Path, run_id: str, operator: str,
                 interruption: Optional[InterruptionController],
                 recorder: Optional[FileAccessRecorder],
                 data_root: Optional[Path], baseline_root: Optional[Path],
                 decision_engine: Optional[Any] = None,
                 source_identity: Optional[Mapping[str, Any]] = None,
                 faults: Optional[Mapping[str, Any]] = None) -> None:
        self.config = dict(config)
        self.config_path = Path(config_path)
        self.config_sha256 = config_sha256
        self.driver = driver
        self.source = source
        self.source_identity = dict(source_identity or {})
        self.exp_dir = Path(exp_dir)
        self.run_id = run_id
        self.operator = operator
        self.interruption = interruption or InterruptionController()
        self.recorder = recorder
        self.data_root = data_root
        self.baseline_root = baseline_root
        self.decision_engine = decision_engine
        self.faults = dict(faults or {})
        self.task_key = str(config.get("task_key") or driver.task_key)
        self.evidence_class = str(config.get("evidence_class") or "A_SIMULATED")
        self.store = StateStore(self.exp_dir, "run-" + run_id)
        self.ledger = Ledger(self.exp_dir / "ledgers" / "ledger.sqlite",
                             self.exp_dir / "ledgers" / "events.jsonl")
        self.arm_models: Dict[str, ArmModel] = {}
        self._handle_cache: Dict[str, Any] = {}
        self._started_at = time.perf_counter()
        self._cpu_started = time.process_time()
        self._events: List[StreamEvent] = []
        self._gate_events: List[StreamEvent] = []
        self._init_fit: Dict[str, Any] = {}
        self._score_rows: List[Dict[str, Any]] = []
        self._gate_rows: List[Dict[str, Any]] = []
        self._checks: List[Dict[str, Any]] = []
        self._probe_results: List[Dict[str, Any]] = []
        self._resume_notes: List[Dict[str, Any]] = []
        self._training_seconds = 0.0
        self._inference_seconds = 0.0
        self._decision_runtime: Dict[str, Any] = {"rule": 0, "mock": 0, "qwen": 0}
        self._qwen_calls = 0
        self._manifest_sha256: Optional[str] = None
        self._startup_audit_snapshot: Dict[str, Any] = {}
        self._verdict_payload: Tuple[Dict[str, Any], None] = ({}, None)
        self._current_features: List[List[float]] = []
        self._gate_only_candidate: Optional[Mapping[str, Any]] = None

    # ------------------------------------------------------------------
    # 基础
    # ------------------------------------------------------------------
    @property
    def s(self) -> Dict[str, Any]:
        return self.store.state

    def _check(self, check_id: str, ok: bool, detail: Any = None) -> None:
        self._checks.append({"id": check_id,
                             "status": "PASS" if ok else "FAIL",
                             "ok": bool(ok), "detail": detail})

    def _write_json(self, relative: str, payload: Any) -> str:
        path = self.exp_dir / relative
        write_json(path, payload)
        return str(path)

    def _commit(self, *, stage: str, key: str, status: str,
                payload: Mapping[str, Any],
                result: Optional[Mapping[str, Any]] = None,
                state_patch: Optional[Mapping[str, Any]] = None,
                budget_delta: Optional[Mapping[str, int]] = None
                ) -> Dict[str, Any]:
        outcome = self.store.commit_stage(
            stage=stage, key=key, status=status, payload=payload,
            idempotency_key=idempotency_key(self.run_id, stage, key),
            result=result, state_patch=state_patch,
            budget_delta=budget_delta)
        if not outcome.get("duplicate"):
            self._record_budget_delta(stage, key, budget_delta)
        self.interruption.check(stage, key, committed=True)
        return outcome

    def _record_budget_delta(self, stage: str, key: str,
                             delta: Optional[Mapping[str, int]]) -> None:
        if not delta:
            return
        for bucket, amount in delta.items():
            used = int(self.s["budget"]["used"].get(bucket, 0))
            limit_name = {"candidates": "max_total_candidates",
                          "promotions": "max_promotions",
                          "rollbacks": "max_rollbacks"}.get(bucket)
            limit = self.s["budget"]["limits"].get(limit_name)
            self.ledger.add_budget_event(
                self.run_id, bucket, int(amount), used,
                None if limit is None else int(limit), stage, key)

    def _arm_model(self, arm_id: str) -> ArmModel:
        record = self.s["arms"][arm_id]
        return ArmModel(arm_id=arm_id,
                        artifact_path=record["artifact_path"],
                        sha256=record["sha256"],
                        digests=dict(record["digests"]),
                        meta=dict(record.get("meta") or {}))

    def _set_arm_model(self, arm_id: str, record: Mapping[str, Any]) -> None:
        old = self.s["arms"].get(arm_id)
        if old:
            self._handle_cache.pop(str(old.get("artifact_path")), None)
        self._handle_cache.pop(str(record["artifact_path"]), None)
        self.s["arms"][arm_id] = dict(record)
        self.ledger.set_arm_state(
            self.run_id, arm_id, str(record["sha256"]),
            {"event_index": int(self.s["cursor"]["next_event_index"])})

    def _load_handle(self, model: ArmModel) -> Any:
        if model.artifact_path not in self._handle_cache:
            self._handle_cache[model.artifact_path] = self.driver.load_model(
                model)
        return self._handle_cache[model.artifact_path]

    # ------------------------------------------------------------------
    # 启动 / 恢复
    # ------------------------------------------------------------------
    def _budget_limits(self) -> Dict[str, int]:
        return {key: int(value)
                for key, value in (self.config.get("budget") or {}).items()
                if isinstance(value, int) and not isinstance(value, bool)}

    def _config_fingerprint(self) -> Dict[str, Any]:
        return {"schema": "zxe-live-stream/1.0",
                "config_sha256": self.config_sha256,
                "task_key": self.task_key,
                "evidence_class": self.evidence_class,
                "run_id": self.run_id,
                "operator": self.operator,
                "event_manifest_sha256": self._manifest_sha256}

    def prepare(self, *, resume: bool) -> bool:
        for name in ("seals", "arms", "candidates", "gates", "diagnosis",
                     "decisions", "monitoring", "ledgers", "audit", "work",
                     "reports", "evidence", "feedback", "events", "monitoring"):
            (self.exp_dir / name).mkdir(parents=True, exist_ok=True)
        manifest = self.source.list_events()
        self._manifest_sha256 = _digest_json([
            {"event_id": str(item.get("event_id")),
             "unit_id": str(item.get("unit_id") or ""),
             "arrival_order": int(item.get("arrival_order",
                                          item.get("order", 0))),
             "role": str(item.get("role") or "")}
            for item in manifest])
        self._events = sorted(
            [_event_from_manifest(item) for item in manifest
             if str(item.get("role")) == "dev_stream"],
            key=lambda event: event.arrival_order)
        self._gate_events = sorted(
            [_event_from_manifest(item) for item in manifest
             if str(item.get("role")) == "candidate_gate"],
            key=lambda event: event.arrival_order)
        if not self._events:
            raise StateError("事件清单为空：数据源未返回 dev_stream 事件")
        self._startup_audit_snapshot = self.source.audit()
        startup = self._startup_audit_snapshot.get("startup_opens_total")
        if startup not in (0, None):
            raise StateError("启动阶段打开了数据文件，违反两阶段读取: {}".format(
                startup))
        fingerprint = self._config_fingerprint()
        if resume:
            if not self.store.exists():
                raise StateError("继续运行需要已存在的持久状态: {}".format(
                    self.store.state_path))
            self.store.load()
            if self.s.get("config_sha256") != _digest_json(fingerprint):
                raise StateError("配置/流指纹与上次运行不一致，拒绝恢复")
            journal = self.store.verify_journal()
            cursor = self.store.verify_cursor_history()
            if not journal["ok"]:
                raise StateError("journal 哈希链校验失败: {}".format(
                    journal["problems"]))
            if not cursor["ok"]:
                raise StateError("历史游标校验失败: {}".format(
                    cursor["problems"]))
            if hasattr(self.source, "enter_recovery"):
                self.source.enter_recovery()
            self.s["diagnostics"]["resumes"] = int(
                self.s["diagnostics"].get("resumes", 0)) + 1
            self._resume_notes.append({"at": _utc_now(),
                                       "action": "resume",
                                       "journal_ok": True,
                                       "cursor_ok": True})
            self.ledger.add_run("run-" + self.run_id, self.run_id,
                                self.task_key,
                                {"experiment_id": self.run_id,
                                 "resume": True,
                                 "config_sha256": self.config_sha256})
            self._restore_runtime_state()
            return True
        if self.store.exists():
            raise StateError("运行目录已有持久状态，需 --resume 才能继续: {}".format(
                self.store.state_path))
        self.store.initialize(
            task_key=self.task_key, task_slug="live-stream",
            mode="LOCAL_STREAM",
            fixture_id=str(self.config.get("config_id")
                           or self.config_path.stem),
            evidence_class=self.evidence_class,
            config_fingerprint=fingerprint,
            budget=self._budget_limits(),
            extra={
                "operator": self.operator,
                "config_path": str(self.config_path),
                "run_config_sha256": self.config_sha256,
                "preregistered": bool(self.config.get("preregistered")),
                "baseline_claim": dict(self.config.get("baseline_claim") or {}),
                "source_kind": str((self.config.get("source") or {}).get("kind")),
                "events": [event.to_json() for event in self._events],
                "gate_events": [event.to_json() for event in self._gate_events],
                "arms": {}, "init_fit": {}, "feedbacks": {}, "scores": {},
                "score_rows": [], "gate_rows": [], "released_events": [],
                "pending_candidate": None, "pending_effect": None,
                "pending_rollback": None, "promotions": [], "rollbacks": [],
                "monitoring": {"started": False, "records": [],
                               "consecutive_alerts": 0, "reference": None},
                "independent_gates": [], "diagnoses": {}, "decisions": [],
                "gate_attempts": {}, "release_receipts": {},
                "resume_notes": [], "checks": [],
                "pending_feedback": [],
            })
        self.ledger.add_run("run-" + self.run_id, self.run_id, self.task_key, {
            "experiment_id": self.run_id,
            "config_path": str(self.config_path),
            "config_sha256": self.config_sha256,
            "evidence_class": self.evidence_class,
            "evidence_scope": self.config.get("evidence_scope"),
            "operator": self.operator,
            "preregistered": bool(self.config.get("preregistered")),
            "data_root": None if self.data_root is None else str(self.data_root),
            "baseline_root": None if self.baseline_root is None
            else str(self.baseline_root)})
        self._init_stage()
        return True

    def _restore_runtime_state(self) -> None:
        # Older runs committed EFFECTIVE without updating the candidate record.
        for promo in self.s.get("promotions") or []:
            candidate = self.s["candidates"].get(promo["candidate_id"])
            if candidate and candidate["status"] == "PROMOTION_PENDING":
                candidate.update(status="PROMOTED",
                                 effective_event_id=promo["effective_event_id"])
        for arm_id in ("E0", "E2"):
            if self.s["arms"].get(arm_id):
                self.arm_models[arm_id] = self._arm_model(arm_id)
        self._init_fit = dict(self.s.get("init_fit") or {})
        self._score_rows = list(self.s.get("score_rows") or [])
        self._gate_rows = list(self.s.get("gate_rows") or [])
        self._checks = list(self.s.get("checks") or [])
        self._resume_notes.extend(self.s.get("resume_notes") or [])

    def _init_stage(self) -> None:
        committed = self.store.find_committed("INIT", "initial-arms")
        if committed:
            records = committed["result"]["arms"]
            for arm_id in ("E0", "E2"):
                self.s["arms"][arm_id] = dict(records[arm_id])
                self.arm_models[arm_id] = self._arm_model(arm_id)
            return
        arms = self.driver.initial_arms(
            config=self.config, baseline_root=self.baseline_root,
            out_dir=self.exp_dir / "arms")
        if set(arms) != {"E0", "E2"}:
            raise RuntimeError("initial_arms 必须返回 E0/E2 两臂")
        if arms["E0"].sha256 != arms["E2"].sha256:
            raise RuntimeError("E0/E2 初始制品必须字节相同（同一起点）")
        records = {arm_id: arms[arm_id].record() for arm_id in ("E0", "E2")}
        for arm_id, record in records.items():
            self._set_arm_model(arm_id, record)
            self.ledger.add_artifact(
                "{}-{}".format(self.run_id, arm_id), self.run_id, arm_id,
                "initial_artifact", record["sha256"],
                record["artifact_path"],
                {"digests": record["digests"], "meta": record["meta"],
                 "same_start": True})
        source_checks: Dict[str, Any] = {}
        if hasattr(self.driver, "source_checks"):
            try:
                source_checks = dict(self.driver.source_checks())
            except Exception:  # noqa: BLE001
                source_checks = {}
        self._commit(stage="INIT", key="initial-arms", status="OK",
                     payload={"arms": records,
                              "source_checks": source_checks,
                              "config_sha256": self.config_sha256},
                     result={"arms": records,
                             "source_checks": source_checks},
                     state_patch={"arms": records})
        self._check("initial_arms_identical", True,
                    {"sha256": arms["E0"].sha256})
        self._write_json("evidence/initial_artifacts.json",
                         {"arms": records, "source_checks": source_checks,
                          "same_start": True})

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self, *, resume: bool = False) -> Dict[str, Any]:
        status = "COMPLETED"
        try:
            self._run_events()
        except Interrupted as interrupted:
            status = "INTERRUPTED"
            self._write_json("audit/interrupted.json", {
                "stage": interrupted.stage, "key": interrupted.key,
                "after_commit": interrupted.after_commit,
                "at": _utc_now()})
        except Exception as exc:  # noqa: BLE001
            status = "FAILED"
            import traceback

            self._write_json("audit/failure.json", {
                "at": _utc_now(),
                "error": "{}: {}".format(type(exc).__name__, exc),
                "traceback": traceback.format_exc()})
            raise
        finally:
            if status != "FAILED":
                result = self._finalize(status)
            else:
                result = {"status": status, "run_id": self.run_id}
        return result

    def _run_events(self) -> None:
        if not self._init_fit:
            self._load_init_fit()
        start_index = int(self.s["cursor"]["next_event_index"])
        for index, event in enumerate(self._events):
            if index < start_index:
                continue
            self._process_dev_event(index, event)
        self._process_gate_events()
        self._retry_pending_feedback(len(self._events) + len(self._gate_events))
        pending = self.s.get("pending_candidate") or self.s.get("pending_effect")
        if pending:
            candidate_id = pending["candidate_id"]
            self._commit(
                stage="TIMEOUT", key="{}:end-of-stream".format(candidate_id),
                status="NO_EFFECTIVE_WINDOW", payload={"candidate_id": candidate_id},
                state_patch={"pending_candidate": None, "pending_effect": None,
                             "candidates": {candidate_id: {"status": "NO_EFFECTIVE_WINDOW"}}})
        self._commit(stage="FINALIZE", key="finalize", status="OK",
                     payload={"n_events": len(self._events),
                              "n_gate_events": len(self._gate_events)},
                     result={"n_events": len(self._events)})

    def _negative_probes(self, event: StreamEvent,
                         payload: Mapping[str, Any],
                         seals: Mapping[str, Any]) -> None:
        key = "{}:probes".format(event.event_id)
        if self.store.find_committed("SEAL", key):
            return
        from zhixun_engine.harness.data_source import (
            EventSourceError,
            FeedbackAccessDenied,
        )

        probes: List[Dict[str, Any]] = []
        try:
            self.source.read_feedback(event.event_id, {})
            probes.append({"probe": "feedback_before_seal", "allowed": True})
        except FeedbackAccessDenied as exc:
            probes.append({"probe": "feedback_before_seal",
                           "allowed": False, "code": exc.code})
        except EventSourceError as exc:
            probes.append({"probe": "feedback_before_seal",
                           "allowed": False,
                           "code": getattr(exc, "code", "ERROR")})
        locked = list((self.config.get("source") or {}).get("locked_units") or [])
        for unit in locked[:1]:
            try:
                self.source.begin_event(unit)
                probes.append({"probe": "locked_unit_open", "unit": unit,
                               "allowed": True})
            except Exception as exc:  # noqa: BLE001
                probes.append({"probe": "locked_unit_open", "unit": unit,
                               "allowed": False,
                               "code": getattr(exc, "code",
                                               type(exc).__name__)})
        record = seals["E2"]["record"]
        tampered = {"seal_id": record["seal_id"],
                    "event_id": event.event_id,
                    "model_sha256": record["model_sha256"],
                    "feature_hash": "0" * 64,
                    "sample_set_hash": record["sample_set_hash"],
                    "n_samples": record["n_samples"],
                    "seal_path": record["path"],
                    "seal_file_sha256": record["file_sha256"]}
        try:
            self.source.read_feedback(event.event_id, tampered)
            probes.append({"probe": "tampered_seal", "allowed": True})
        except Exception as exc:  # noqa: BLE001
            probes.append({"probe": "tampered_seal", "allowed": False,
                           "code": getattr(exc, "code",
                                           type(exc).__name__)})
        forged = dict(tampered)
        forged["feature_hash"] = record["feature_hash"]
        forged["event_id"] = "forged-event-id"
        try:
            self.source.read_feedback(event.event_id, forged)
            probes.append({"probe": "forged_event_id", "allowed": True})
        except Exception as exc:  # noqa: BLE001
            probes.append({"probe": "forged_event_id", "allowed": False,
                           "code": getattr(exc, "code",
                                           type(exc).__name__)})
        self._write_json("audit/{}-negative-probes.json".format(
            event.event_id), probes)
        self._commit(stage="SEAL", key=key, status="OK",
                     payload={"event_id": event.event_id, "probes": probes},
                     result={"probes": probes})
        self._probe_results = probes

    def _process_dev_event(self, index: int, event: StreamEvent) -> None:
        arrival_key = "{}#{}".format(event.event_id, index)
        if int(self.s["cursor"]["next_event_index"]) > index:
            return
        self._apply_pending_effects(index, event)
        self._retry_pending_feedback(event.arrival_order)
        if self.store.find_committed("ARRIVAL", arrival_key) is None:
            for other_index in range(len(self._events)):
                if other_index == index:
                    continue
                if self.store.find_committed(
                        "ARRIVAL",
                        "{}#{}".format(event.event_id, other_index)):
                    self.store.record_duplicate_event(event.event_id)
                    self._write_json("audit/duplicate-{}.json".format(
                        event.event_id), {"event_id": event.event_id,
                                          "first_index": other_index,
                                          "duplicate_index": index})
                    return
            self._commit(stage="ARRIVAL", key=arrival_key, status="OK",
                         payload={"event_id": event.event_id,
                                  "unit_id": event.unit_id,
                                  "arrival_order": event.arrival_order,
                                  "role": event.role,
                                  "meta": dict(event.meta)},
                         result={"event_id": event.event_id})
            self.ledger.record_event(self.run_id, event.event_id,
                                     event.unit_id, event.arrival_order,
                                     event.role, dict(event.meta))
        begin = self.source.begin_event(event.event_id)
        payload = self._feature_payload(begin)
        self._current_features = payload["features"]
        first = index == 0 and self.store.find_committed(
            "SEAL", "{}:probes".format(event.event_id)) is None
        seals = self._seal_arms(event, payload)
        if first:
            self._negative_probes(event, payload, seals)
        candidate_shadow = self._seal_pending_candidate(event, payload)
        feedback = self._release_feedback(event, seals, payload)
        row = self._score_event(event, seals, candidate_shadow, feedback)
        if candidate_shadow is not None:
            self._gate_candidate(event, index, candidate_shadow, row)
        self._monitor_event(event, row)
        diagnosis = self._diagnose(event, row)
        history = list(self.s.get("score_rows") or [])
        decision = self._decide(event, row, diagnosis, history)
        self._maybe_train(event, index, decision)
        self._advance(index, event)
        self._write_json("events/{}.json".format(event.event_id), {
            "event": event.to_json(),
            "n_samples": len(payload["sample_ids"]),
            "feature_hash": payload["feature_hash"],
            "seal_ids": {arm: seals[arm]["record"]["seal_id"]
                         for arm in seals},
            "feedback_kind": feedback.get("kind"),
            "judgeable": row.get("judgeable"),
            "decision": decision.record(),
            "diagnosis_sha256": diagnosis.get("diagnosis_sha256"),
        })

    def _advance(self, index: int, event: StreamEvent) -> None:
        stage_seqs: List[int] = []
        for stage, key in (
                ("ARRIVAL", "{}#{}".format(event.event_id, index)),
                ("SEAL", "{}:E0".format(event.event_id)),
                ("SEAL", "{}:E2".format(event.event_id)),
                ("FEEDBACK", "{}:feedback".format(event.event_id)),
                ("SCORE", "{}:score".format(event.event_id))):
            record = self.store.find_committed(stage, key)
            if record is not None:
                stage_seqs.append(int(record["seq"]))
        next_index = index + 1
        frontier = event.arrival_order
        if next_index < len(self._events):
            frontier = self._events[next_index].arrival_order
        self.store.advance_cursor(
            next_event_index=next_index, frontier_order=frontier,
            event_id=event.event_id, verified_stage_seqs=stage_seqs,
            verified_receipt_ids=[])
        self.s["rounds"]["completed"] = list(
            (self.s.get("rounds", {}).get("completed") or [])
            + [event.event_id])
        self.s["rounds"]["scored_dev_events"] = len(
            [item for item in self.s.get("score_rows") or []
             if item.get("event_id") != "init-fit"])
        self.s["rounds"]["fit_eligible_events"] = [
            item["event_id"] for item in self.s.get("score_rows") or []
            if item.get("judgeable")]

    def _process_gate_events(self) -> None:
        pending = self.s.get("pending_candidate")
        self._gate_only_candidate = self.s.get("independent_candidate")
        for gate_index, event in enumerate(self._gate_events):
            key = "{}#{}".format(event.event_id, gate_index)
            if self.store.find_committed("ARRIVAL", key):
                continue
            # r5 修复：晋升/回滚的 "自下一事件生效" 语义必须覆盖 dev 事件之后的
            # 门控块事件。此前只在 _process_dev_event 入口应用 pending effect，
            # 若 PASS 发生在最后一个 dev 事件（effective_from_index == len(dev
            # events)），门控块事件会错误地继续使用旧冠军。此处用连续的全局
            # 事件序号（len(dev)+gate_index）应用，语义与预注册一致，不改变
            # 任何阈值/预算/数据角色。
            self._apply_pending_effects(len(self._events) + gate_index, event)
            self._commit(stage="ARRIVAL", key=key, status="OK",
                         payload={"event_id": event.event_id,
                                  "unit_id": event.unit_id,
                                  "arrival_order": event.arrival_order,
                                  "role": "candidate_gate"},
                         result={"event_id": event.event_id})
            self.ledger.record_event(self.run_id, event.event_id,
                                     event.unit_id, event.arrival_order,
                                     "candidate_gate", dict(event.meta))
            begin = self.source.begin_event(event.event_id)
            payload = self._feature_payload(begin)
            self._current_features = payload["features"]
            if pending is None:
                pending = self.s.get("pending_candidate")
            seals = self._seal_arms(event, payload)
            candidate_shadow = self._seal_pending_candidate(event, payload)
            feedback = self._release_feedback(event, seals, payload)
            row = self._score_event(event, seals, candidate_shadow, feedback)
            gate_record: Dict[str, Any] = {}
            if candidate_shadow is not None and row.get("judgeable"):
                scores = dict(row.get("scores") or {})
                if "candidate" in scores:
                    verdict = self.driver.gate(
                        candidate=scores["candidate"],
                        incumbent=dict(scores.get("E2") or {}),
                        static=dict(scores.get("E0") or {}),
                        support=dict((row.get("supports") or {})
                                     .get("E0") or {}),
                        gate_rule=dict(self.config.get("gate_rule") or {}))
                    gate_record = {
                        "event_id": event.event_id,
                        "candidate_id":
                            candidate_shadow["candidate"]["candidate_id"],
                        "kind": "independent_gate_block",
                        "verdict": verdict.record(),
                        "candidate_metrics": scores["candidate"],
                        "incumbent_metrics": dict(scores.get("E2") or {}),
                        "static_metrics": dict(scores.get("E0") or {}),
                        "support": dict((row.get("supports") or {})
                                        .get("E0") or {})}
                    self.ledger.add_gate(
                        "gate-block-{}".format(event.event_id), self.run_id,
                        event.event_id,
                        candidate_shadow["candidate"]["candidate_id"],
                        "independent_gate_block", scores["candidate"],
                        dict(scores.get("E2") or {}),
                        dict(scores.get("E0") or {}),
                        dict((row.get("supports") or {}).get("E0") or {}),
                        verdict.decision, verdict.reason_code,
                        dict(verdict.detail))
                    self._commit(
                        stage="GATE_BLOCK",
                        key="{}:{}".format(
                            event.event_id,
                            candidate_shadow["candidate"]["candidate_id"]),
                        status=verdict.decision, payload=gate_record,
                        result={"gate": gate_record})
                    independent = list(self.s.get("independent_gates") or [])
                    independent.append(gate_record)
                    self.s["independent_gates"] = independent
            self._monitor_event(event, row)
            self._write_json("gates/{}-block.json".format(event.event_id),
                             {"event_id": event.event_id, "row": row,
                              "gate": gate_record})
            self._gate_rows.append({"event_id": event.event_id, "row": row,
                                    "gate": gate_record})
            self.s["gate_rows"] = self._gate_rows
            self.store.advance_cursor(
                next_event_index=int(
                    self.s["cursor"]["next_event_index"]),
                frontier_order=event.arrival_order,
                event_id=event.event_id, verified_stage_seqs=[],
                verified_receipt_ids=[])

    # ------------------------------------------------------------------
    # 收尾
    # ------------------------------------------------------------------
    def _llm_checks(self, report: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """qwen 决策路径的专项验收检查（用法/预算/授权/证据白名单）。"""

        checks: List[Dict[str, Any]] = []

        def add(check_id: str, ok: bool, detail: Any = None) -> None:
            checks.append({"id": check_id,
                           "status": "PASS" if ok else "FAIL",
                           "ok": bool(ok), "detail": detail})

        usage = dict(report.get("usage") or {})
        provider_calls = int(usage.get("calls") or 0)
        provider_tokens = int(usage.get("total_tokens") or 0)
        logical_calls = int(report.get("logical_calls") or 0)
        call_records = list(report.get("calls") or [])
        budget = dict(self.config.get("budget") or {})
        max_calls = int(budget.get("max_qwen_calls", 0) or 0)
        max_tokens = int(budget.get("max_qwen_tokens", 0) or 0)
        evidence_class = str(self.evidence_class)
        authorized = bool(report.get("real_evidence_authorized"))
        guard_blocks = list(report.get("guard_blocks") or [])
        guard_codes = sorted({str(item.get("reason_code"))
                              for item in guard_blocks})
        add("qwen_usage_recorded",
            logical_calls == len(call_records) and logical_calls >= provider_calls,
            {"logical_calls": logical_calls, "provider_calls": provider_calls,
             "call_records": len(call_records),
             "provider_tokens": provider_tokens})
        add("qwen_call_budget_respected", provider_calls <= max_calls,
            {"calls": provider_calls, "limit": max_calls})
        add("qwen_token_budget_respected", provider_tokens <= max_tokens,
            {"tokens": provider_tokens, "limit": max_tokens})
        add("real_evidence_externalization_blocked",
            (evidence_class == "SYNTHETIC_ONLY") or authorized
            or provider_calls == 0,
            {"evidence_class": evidence_class, "authorized": authorized,
             "calls": provider_calls, "guard_reason_codes": guard_codes})
        add("qwen_evidence_ids_whitelisted",
            all(bool(item.get("evidence_ids_subset")) for item in call_records),
            {"calls": len(call_records),
             "n_evidence_ids": [len(item.get("evidence_ids") or [])
                                for item in call_records]})
        add("qwen_source_identity_enforced",
            all(bool((item.get("source_identity") or {}).get("synthetic"))
                for item in call_records
                if str(item.get("evidence_class")) == "SYNTHETIC_ONLY"),
            {"source_kind": (self.source_identity or {}).get("kind"),
             "source_synthetic": bool(
                 (self.source_identity or {}).get("synthetic")),
             "guard_reason_codes": guard_codes})
        return checks

    def _finalize(self, status: str) -> Dict[str, Any]:
        wall = time.perf_counter() - self._started_at
        cpu = time.process_time() - self._cpu_started
        aggregation = self.driver.aggregate(
            per_event=list(self.s.get("score_rows") or []),
            baseline_claim=dict(self.config.get("baseline_claim") or {}))
        verdict = self.driver.verdict(
            per_event=list(self.s.get("score_rows") or []),
            aggregation=aggregation,
            baseline_claim=dict(self.config.get("baseline_claim") or {}))
        self._verdict_payload = (dict(verdict), None)
        audit = self.source.audit() if hasattr(self.source, "audit") else {}
        try:
            source_close = self.source.close()
        except Exception:  # noqa: BLE001
            source_close = None
        recorder_opens = None
        if self.recorder is not None:
            recorder_opens = {"open_count": self.recorder.open_count()}
        semantic = self._semantic_digest()
        promotions = list(self.s.get("promotions") or [])
        rollbacks = list(self.s.get("rollbacks") or [])
        candidates_snapshot: Dict[str, Any] = {
            key: dict(value) for key, value in
            (self.s.get("candidates") or {}).items()}
        budget = dict(self.s["budget"])
        score_rows = list(self.s.get("score_rows") or [])
        per_event_rows = self._per_event_table_rows(score_rows)
        table_md = self._render_per_event_markdown(per_event_rows)
        checks = self._build_checks(score_rows, audit, verdict, semantic,
                                    promotions)
        self._check("effective_candidates_match_state",
                    all(candidates_snapshot.get(promo["candidate_id"], {}).get("status")
                        == "PROMOTED" and
                        candidates_snapshot[promo["candidate_id"]].get("effective_event_id")
                        == promo["effective_event_id"] for promo in promotions),
                    {"promotions": len(promotions)})
        llm_report: Dict[str, Any] = {}
        if self.decision_engine is not None and hasattr(
                self.decision_engine, "report"):
            try:
                llm_report = dict(self.decision_engine.report())
            except Exception as error:  # noqa: BLE001
                llm_report = {"error": "{}: {}".format(type(error).__name__,
                                                       error)}
            checks.extend(self._llm_checks(llm_report))
        llm_usage = dict(llm_report.get("usage") or {})
        llm_required = (self.config.get("decision") or {}).get("policy") == "qwen"
        llm_adopted = sum(row.get("source") == "PYTRIO"
                          for row in self.s.get("decisions") or [])
        llm_acceptance = {
            "status": ("PASS" if int(llm_usage.get("calls") or 0) > 0 and llm_adopted
                       else "FAIL") if llm_required else "NOT_APPLICABLE",
            "provider_calls": int(llm_usage.get("calls") or 0),
            "adopted_proposals": llm_adopted,
        }
        qwen_calls = int(llm_usage.get("calls") or 0)
        qwen_tokens = int(llm_usage.get("total_tokens") or 0)
        self._qwen_calls = qwen_calls
        checks_ok = all(item["ok"] for item in checks)
        result = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "status": status if checks_ok else "FAILED_CHECKS",
            "task_key": self.task_key,
            "config_id": self.config.get("config_id"),
            "config_path": str(self.config_path),
            "config_sha256": self.config_sha256,
            "evidence_class": self.evidence_class,
            "evidence_scope": self.config.get("evidence_scope"),
            "source": dict(self.source_identity or {}),
            "evidence_class_source_consistent": (
                str(self.evidence_class) == "SYNTHETIC_ONLY")
            == bool((self.source_identity or {}).get("synthetic")),
            "llm": llm_report,
            "llm_decision_acceptance": llm_acceptance,
            "decision_runtime": dict(self._decision_runtime),
            "preregistered": bool(self.config.get("preregistered")),
            "operator": self.operator,
            "started_at": self.s.get("created_at"),
            "finished_at": _utc_now(),
            "n_events": len(self._events),
            "n_gate_events": len(self._gate_events),
            "n_scored_events": len([item for item in score_rows
                                    if item.get("judgeable")]),
            "initial_arm_sha256": (
                self.store.find_committed("INIT", "initial-arms")["result"]
                ["arms"]["E0"]["sha256"]
                if self.store.find_committed("INIT", "initial-arms") else None),
            "arms": {arm: self.s["arms"][arm] for arm in ("E0", "E2")},
            "live_arm_sha256": {"E0": self.s["arms"]["E0"]["sha256"],
                                "E2": self.s["arms"]["E2"]["sha256"]},
            "previous_stable": self.s.get("previous_stable"),
            "init_fit": self.s.get("init_fit"),
            "per_event": per_event_rows,
            "per_event_table_md": table_md,
            "gate_blocks": self.s.get("gate_rows") or [],
            "independent_gates": self.s.get("independent_gates") or [],
            "candidates": candidates_snapshot,
            "promotions": promotions,
            "rollbacks": rollbacks,
            "monitoring": self.s.get("monitoring") or {},
            "decisions": self.s.get("decisions") or [],
            "budget": budget,
            "aggregation": aggregation,
            "verdict": verdict,
            "semantic_digest": semantic["sha256"],
            "semantic_payload": semantic["payload"],
            "audit": audit,
            "audit_close": source_close,
            "recorder": recorder_opens,
            "checks_summary": {"total": len(checks),
                               "passed": sum(1 for item in checks
                                             if item["ok"])},
            "checks": checks,
            "resources": {
                "wall_seconds": round(wall, 3),
                "cpu_seconds": round(cpu, 3),
                "peak_rss_mib": _peak_rss_mib(),
                "training_seconds": round(self._training_seconds, 3),
                "inference_seconds": round(self._inference_seconds, 3),
                "n_candidates_used": int(budget["used"].get("candidates", 0)),
                "n_candidates_trained": sum(
                    item.get("status") != "CANDIDATE_FAILED"
                    for item in candidates_snapshot.values()),
                "n_candidate_training_failures": sum(
                    item.get("status") == "CANDIDATE_FAILED"
                    for item in candidates_snapshot.values()),
                "n_candidates_gate_rejected": sum(
                    item.get("status") == "REJECTED"
                    for item in candidates_snapshot.values()),
                "n_promotions": int(budget["used"].get("promotions", 0)),
                "n_rollbacks": int(budget["used"].get("rollbacks", 0)),
                "n_train_steps": int(sum(int((record or {}).get("steps") or 0)
                                         for record in
                                         (self.s.get("candidates") or {})
                                         .values())),
                "qwen_calls": qwen_calls,
                "qwen_tokens": qwen_tokens,
                "cloud_writes": 0,
                "gpu_seconds": 0,
                "data_source_opens": sum(
                    int((value or {}).get("opens_total", 0) or 0)
                    for value in (audit.get("per_unit") or {}).values()),
            },
            "runtime_notes": {
                "resumes": int(self.s["diagnostics"].get("resumes", 0)),
                "duplicate_inputs": int(
                    self.s["counters"].get("duplicate_inputs", 0)),
                "duplicate_receipts": int(
                    self.s["counters"].get("duplicate_receipts", 0)),
                "resume_notes": self._resume_notes,
                "decision_policy": str(
                    (self.config.get("decision") or {}).get("policy") or "rule")},
        }
        write_json(self.exp_dir / "result.json", result)
        write_json(self.exp_dir / "checks.json", {
            "run_id": self.run_id,
            "status": "PASS" if checks_ok else "FAIL", "checks": checks})
        write_json(self.exp_dir / "per_event.json", {
            "run_id": self.run_id, "per_event": per_event_rows,
            "gate_blocks": self.s.get("gate_rows") or []})
        (self.exp_dir / "per_event_table.md").write_text(
            table_md + "\n", encoding="utf-8")
        write_json(self.exp_dir / "audit" / "file_access_audit.json", audit)
        write_json(self.exp_dir / "evidence" / "semantic_digest.json", semantic)
        write_json(self.exp_dir / "evidence" / "verdict.json", verdict)
        write_json(self.exp_dir / "evidence" / "aggregation.json", aggregation)
        self.ledger.export_tables(self.exp_dir / "ledgers" / "ledger-export")
        self.ledger.finish_run("run-" + self.run_id,
                               "COMPLETED" if checks_ok else "FAILED")
        self.ledger.close()
        return result


def run_live_stream(*, config_path: Any, data_root: Any = None,
                    baseline_root: Any = None, out_root: Any = None,
                    experiment_id: Optional[str] = None,
                    resume: bool = False, operator: str = "lead",
                    interruption: Optional[InterruptionController] = None,
                    driver: Optional[TaskDriver] = None,
                    source: Optional[Any] = None,
                    mock_decision_profile: Optional[str] = None,
                    faults: Optional[Mapping[str, Any]] = None,
                    config: Optional[Mapping[str, Any]] = None,
                    decision_engine: Optional[Any] = None,
                    llm_config_path: Any = None
                    ) -> Dict[str, Any]:
    """统一 live drift-stream 入口：一条命令跑完一个任务的 E0/E2 闭环。"""

    from zhixun_engine.harness.live_stream import load_task_driver

    if config is None:
        config_path = Path(config_path).resolve()
        config_bytes = config_path.read_bytes()
        payload = json.loads(config_bytes.decode("utf-8"))
    else:
        config_path = Path(config_path).resolve()
        config_bytes = config_path.read_bytes() if config_path.is_file() else \
            _canonical_bytes(config)
        payload = dict(config)
    config_sha = _sha256_bytes(config_bytes)
    task_key = str(payload.get("task_key") or "")
    out_root = Path(out_root) if out_root else (
        Path(__file__).resolve().parents[3] / "outputs" / "experiments"
        / "d4-stream")
    run_id = experiment_id or _run_id(task_key)
    exp_dir = out_root / run_id
    if exp_dir.exists() and not resume:
        raise StateError("实验目录已存在（非恢复运行）: {}".format(exp_dir))
    if resume and not exp_dir.exists():
        raise StateError("恢复运行需要已存在的实验目录: {}".format(exp_dir))
    if driver is None and str((payload.get("source") or {}).get("kind")
                              or "") == "synthetic_fixture":
        # 配置声明合成夹具时必须使用合成 driver/source，绝不静默落到真实任务驱动
        # （否则真实证据会被标成 SYNTHETIC_ONLY，破坏真实证据外发授权约束）。
        driver, built_source = _build_synthetic_pair(payload)
        if source is None:
            source = built_source
    if driver is None:
        driver = load_task_driver(task_key, config=payload,
                                  baseline_root=baseline_root)
    policy = str((payload.get("decision") or {}).get("policy") or "rule")
    if decision_engine is None and (
            mock_decision_profile is not None or policy == "mock"):
        decision_engine = MockDecisionEngine(
            profile=mock_decision_profile or "valid")
    if decision_engine is None and policy == "qwen":
        from zhixun_engine.adapters.llm.live_decision import (
            LiveQwenDecisionEngine,
        )

        decision_engine = LiveQwenDecisionEngine(
            config=payload,
            config_path=Path(llm_config_path) if llm_config_path else None,
            run_dir=exp_dir)
    recorder = FileAccessRecorder()
    with recorder:
        if source is None:
            source = driver.build_source(
                config=payload, data_root=data_root,
                baseline_root=baseline_root)
        source_identity = _describe_source(
            driver=driver, source=source, config=payload)
        runner = LiveStreamRunner(
            config=payload, config_path=config_path, config_sha256=config_sha,
            driver=driver, source=source, exp_dir=exp_dir, run_id=run_id,
            operator=operator, interruption=interruption, recorder=recorder,
            data_root=Path(data_root) if data_root else None,
            baseline_root=Path(baseline_root) if baseline_root else None,
            decision_engine=decision_engine, source_identity=source_identity,
            faults=faults)
        runner.prepare(resume=resume)
        result = runner.run(resume=resume)
    if isinstance(decision_engine, MockDecisionEngine):
        write_json(exp_dir / "decisions" / "mock_engine_calls.json",
                   {"profile": decision_engine.profile,
                    "calls": decision_engine.calls,
                    "network_used": False})
    return result


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
