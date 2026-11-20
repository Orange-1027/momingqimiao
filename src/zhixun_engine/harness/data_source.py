"""T7 统一可替换数据源接口：逐批读取、两阶段解析、四类反馈、文件访问审计与恢复。

接口契约（与下游 T13 对齐）
--------------------------
``EventSource``：:

    list_events() -> list[dict]                      # 启动只加载事件清单，不打开数据文件内容
    begin_event(event_id) -> dict                    # 只返回当批特征（phase="features_only"）
    feedback_availability(event_id, dev_arrivals) -> "AVAILABLE"|"DELAYED"|"ABSENT"|"SCORE_ONLY"
    read_feedback(event_id, seal_record) -> dict      # 封存核验通过后才解析标签/分数
    audit() -> dict                                   # {"startup":[...],"load":[...],"recovery":[...],"per_unit":{...}}
    close() -> dict                                   # 结束运行并固化审计

工厂：``build_event_source(kind, plan_or_config, data_root, *, feedback_policy=None)``。

实现
----
- ``GasFileEventSource``：真实气体 ``.dat`` 批次。**复用 ``harness.mlp_e0e2.GasFileEventSource``**
  的两阶段读取语义（第一次只解析 ``token[1..128]`` 特征、第二次在封存核验后解析 ``token[0]``），
  本模块只做接口包装 + 封存核验 + 三阶段文件访问审计，不修改 ``mlp_e0e2.py``。
- ``MockGasEventSource``：合成气体长流（默认 2 批起），支持 ``normal / delayed / absent /
  score_only`` 四种反馈与重复投递；无文件打开，审计照样记录阶段与“打开”语义。
- ``SdkEventSource``：正式 SDK 占位，客户端必须运行时注入，本模块不实现任何网络。

两阶段与封存安全
----------------
``read_feedback`` 必须收到经过核验的封存记录：记录声明缺失 → ``NO_PREDICTIONS_SEALED``；
封存文件被篡改/与事件特征不一致/模型身份不符 → ``SEAL_VERIFICATION_FAILED``，且**绝不解析标签**。
标签读取发生在审计的 ``load``/``recovery`` 阶段，``parsed_label=True`` 才会计入逐 unit 统计。
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Callable, Dict, Iterator, List, Mapping, Optional, Protocol,
                    Sequence, Tuple, runtime_checkable)

from zhixun_engine.core.task_contract import (
    GAS_CLASSES,
    GAS_LABELS,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
)

PROTOCOL_VERSION = "zxe-data-source/1.0"
PHASES: Tuple[str, ...] = ("startup", "load", "recovery")
FEEDBACK_MODES: Tuple[str, ...] = ("normal", "delayed", "absent", "score_only")
AVAILABILITY_VALUES: Tuple[str, ...] = ("AVAILABLE", "DELAYED", "ABSENT", "SCORE_ONLY")
FEATURE_COUNT = 128
LABELS: Tuple[int, ...] = GAS_LABELS


# ---------------------------------------------------------------------------
# 错误码
# ---------------------------------------------------------------------------


class EventSourceError(RuntimeError):
    def __init__(self, code: str, reason: str, context: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("{}: {}".format(code, reason))
        self.code = code
        self.reason = reason
        self.context = dict(context or {})


class FeedbackAccessDenied(EventSourceError):
    """封存未核验/反馈不可用时拒绝释放标签或分数。"""


class SdkNotConfigured(EventSourceError):
    def __init__(self, reason: str = "SDK 事件源未注入客户端；本仓库不实现网络调用") -> None:
        super().__init__("SDK_NOT_CONFIGURED", reason)


# ---------------------------------------------------------------------------
# 文件访问审计（startup / load / recovery）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccessRecord:
    phase: str
    unit_id: str
    operation: str
    opened: bool
    parsed_label: bool
    file_sha256: Optional[str]
    path: Optional[str]
    at: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "unit_id": self.unit_id,
            "operation": self.operation,
            "opened": bool(self.opened),
            "parsed_label": bool(self.parsed_label),
            "file_sha256": self.file_sha256,
            "path": self.path,
            "at": self.at,
        }


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FileAccessAudit:
    """按阶段记录数据文件访问；startup 阶段打开次数应为 0。"""

    def __init__(self, *, protocol_version: str = PROTOCOL_VERSION) -> None:
        self.protocol_version = protocol_version
        self.records: List[AccessRecord] = []
        self._phase = "startup"
        self._stack: List[str] = []

    @property
    def phase(self) -> str:
        return self._phase

    @contextlib.contextmanager
    def use_phase(self, phase: str) -> Iterator["FileAccessAudit"]:
        if phase not in PHASES:
            raise ValueError("未知审计阶段: {!r}".format(phase))
        previous = self._phase
        self._stack.append(previous)
        self._phase = phase
        try:
            yield self
        finally:
            self._phase = self._stack.pop() if self._stack else "startup"

    def mark(self, *, unit_id: str, operation: str, opened: bool,
             parsed_label: bool = False, file_sha256: Optional[str] = None,
             path: Optional[str] = None) -> AccessRecord:
        record = AccessRecord(phase=self._phase, unit_id=str(unit_id),
                              operation=str(operation), opened=bool(opened),
                              parsed_label=bool(parsed_label),
                              file_sha256=file_sha256, path=path, at=_utc_now())
        self.records.append(record)
        return record

    # -- 汇总 ------------------------------------------------------------
    def phase_records(self, phase: str) -> List[Dict[str, Any]]:
        return [record.to_json() for record in self.records if record.phase == phase]

    @property
    def startup_opens(self) -> int:
        return sum(1 for record in self.records
                   if record.phase == "startup" and record.opened)

    def per_unit(self) -> Dict[str, Dict[str, Any]]:
        units: Dict[str, Dict[str, Any]] = {}
        for record in self.records:
            entry = units.setdefault(record.unit_id, {
                "unit_id": record.unit_id,
                "file_sha256": None,
                "path": None,
                "startup_opens": 0,
                "load_opens": 0,
                "recovery_opens": 0,
                "opens_total": 0,
                "parsed_label_parses": 0,
                "operations": [],
            })
            if record.file_sha256 and entry["file_sha256"] is None:
                entry["file_sha256"] = record.file_sha256
            if record.path and entry["path"] is None:
                entry["path"] = record.path
            if record.opened:
                entry["opens_total"] += 1
                if record.phase == "startup":
                    entry["startup_opens"] += 1
                elif record.phase == "load":
                    entry["load_opens"] += 1
                elif record.phase == "recovery":
                    entry["recovery_opens"] += 1
            if record.parsed_label:
                entry["parsed_label_parses"] += 1
            entry["operations"].append({"phase": record.phase,
                                        "operation": record.operation,
                                        "opened": record.opened,
                                        "parsed_label": record.parsed_label})
        return units

    def to_json(self, *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        phases = {phase: self.phase_records(phase) for phase in PHASES}
        startup_opens = {phase: sum(1 for record in self.records
                                    if record.phase == phase and record.opened)
                         for phase in PHASES}
        label_opens = {phase: sum(1 for record in self.records
                                  if record.phase == phase and record.parsed_label)
                       for phase in PHASES}
        payload: Dict[str, Any] = {
            "schema": "zxe-file-access-audit/1.0",
            "protocol_version": self.protocol_version,
            "phases": list(PHASES),
            "startup": phases["startup"],
            "load": phases["load"],
            "recovery": phases["recovery"],
            "phase_open_counts": startup_opens,
            "phase_label_parse_counts": label_opens,
            "startup_opens_total": startup_opens["startup"],
            "startup_must_be_zero": startup_opens["startup"] == 0,
            "per_unit": self.per_unit(),
            "n_records": len(self.records),
            "generated_at": _utc_now(),
        }
        if extra:
            payload.update(dict(extra))
        return payload

    def write(self, path: Path, *, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json(extra=extra)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return payload


# ---------------------------------------------------------------------------
# 反馈策略
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackPolicy:
    """四类反馈模式的运行期策略。

    ``mode`` 可为字符串（全事件统一）或 dict：``{"default": "...",
    "events": {event_id: {"mode": "...", "delay_until_arrivals": N}}}``。
    """

    mode: Any = "normal"

    def describe(self) -> Dict[str, Any]:
        if isinstance(self.mode, str):
            return {"default": self.mode, "events": {}}
        return json.loads(json.dumps(self.mode, ensure_ascii=False))

    def for_event(self, event_id: str) -> Dict[str, Any]:
        if isinstance(self.mode, str):
            return {"mode": self.mode}
        events = self.mode.get("events") or {}
        entry = events.get(event_id) or {}
        mode = entry.get("mode") or self.mode.get("default") or "normal"
        return {**entry, "mode": mode}

    def availability(self, event_id: str, dev_arrivals: int) -> str:
        entry = self.for_event(event_id)
        mode = str(entry["mode"])
        if mode == "normal":
            return "AVAILABLE"
        if mode == "delayed":
            delay_until = int(entry.get("delay_until_arrivals", 2))
            return "AVAILABLE" if int(dev_arrivals) >= delay_until else "DELAYED"
        if mode == "absent":
            return "ABSENT"
        if mode == "score_only":
            return "SCORE_ONLY"
        raise ValueError("未知反馈模式: {!r}".format(mode))


def _normalize_policy(feedback_policy: Any) -> FeedbackPolicy:
    if feedback_policy is None:
        return FeedbackPolicy()
    if isinstance(feedback_policy, FeedbackPolicy):
        return feedback_policy
    return FeedbackPolicy(mode=feedback_policy)


# ---------------------------------------------------------------------------
# 接口与工厂
# ---------------------------------------------------------------------------


@runtime_checkable
class EventSource(Protocol):
    kind: str

    def list_events(self) -> List[Dict[str, Any]]: ...

    def begin_event(self, event_id: str) -> Dict[str, Any]: ...

    def feedback_availability(self, event_id: str, dev_arrivals: int) -> str: ...

    def read_feedback(self, event_id: str, seal_record: Mapping[str, Any]) -> Dict[str, Any]: ...

    def audit(self) -> Dict[str, Any]: ...

    def close(self) -> Dict[str, Any]: ...


def _load_config(plan_or_config: Any) -> Dict[str, Any]:
    if plan_or_config is None:
        return {}
    if isinstance(plan_or_config, Mapping):
        return dict(plan_or_config)
    path = Path(plan_or_config)
    if not path.is_file():
        raise ValueError("配置不存在: {}".format(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _feature_hash(sample_ids: Sequence[str],
                  features: Sequence[Sequence[float]]) -> str:
    return sha256_json({
        "sample_ids": list(sample_ids),
        "features": [[round(float(value), 9) for value in row] for row in features],
    })


def _sample_set_hash(sample_ids: Sequence[str], feature_hash: str) -> str:
    return sha256_json({"sample_ids": list(sample_ids), "feature_hash": feature_hash})


def _labels_sha256(labels: Sequence[Any]) -> str:
    return sha256_json([int(value) for value in labels])


def _verify_seal(event_id: str, payload: Mapping[str, Any],
                 seal_record: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """封存核验：记录缺失/伪造/篡改一律拒绝，不返回标签。"""

    if not seal_record:
        raise FeedbackAccessDenied(
            "NO_PREDICTIONS_SEALED",
            "事件 {} 未提供封存记录；标签必须在预测封存并核验后才能释放".format(event_id))
    record = dict(seal_record)
    if record.get("verified") is False:
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED", "封存记录标记为未核验: {}".format(event_id))
    if str(record.get("event_id") or "") != event_id:
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED",
            "封存事件不一致: record={!r} expected={!r}".format(
                record.get("event_id"), event_id))
    if not record.get("model_sha256"):
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED", "封存记录缺少模型身份 model_sha256")
    feature_hash = _feature_hash(payload["sample_ids"], payload["features"])
    if str(record.get("feature_hash") or "") != feature_hash:
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED", "封存特征哈希与当前事件特征不一致")
    expected_sample_set = _sample_set_hash(list(payload["sample_ids"]), feature_hash)
    declared_sample_set = record.get("sample_set_hash")
    if declared_sample_set is not None and str(declared_sample_set) != expected_sample_set:
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED", "封存样本集合哈希与当前事件不一致")
    declared_count = record.get("n_samples")
    if declared_count is not None and int(declared_count) != len(payload["sample_ids"]):
        raise FeedbackAccessDenied(
            "SEAL_VERIFICATION_FAILED", "封存样本数与当前事件不一致")
    path_value = record.get("seal_path") or record.get("path")
    file_sha = record.get("seal_file_sha256") or record.get("file_sha256")
    if path_value:
        path = Path(str(path_value))
        if not path.is_file():
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED", "封存文件不存在: {}".format(path))
        actual_file_sha = sha256_file(path)
        if not file_sha:
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED",
                "封存记录缺少封存文件 SHA-256，无法检测篡改: {}".format(path))
        if actual_file_sha != str(file_sha):
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED",
                "封存文件被篡改: actual={} expected={}".format(
                    actual_file_sha, file_sha))
        try:
            sealed = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED",
                "封存文件无法解析: {}".format(exc)) from exc
        if str(sealed.get("event_id") or "") != event_id:
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED", "封存文件 event_id 与评分事件不一致")
        if sealed.get("model_sha256") != record.get("model_sha256"):
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED", "封存文件模型身份与记录不一致")
        sealed_sample_ids = [str(item) for item in sealed.get("sample_ids") or []]
        if sealed_sample_ids != [str(item) for item in payload["sample_ids"]]:
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED", "封存文件样本集合与当前事件不一致")
        if sealed.get("feature_hash") != feature_hash:
            raise FeedbackAccessDenied(
                "SEAL_VERIFICATION_FAILED", "封存文件特征哈希与当前事件不一致")
    return {
        "seal_id": record.get("seal_id"),
        "model_sha256": str(record["model_sha256"]),
        "feature_hash": feature_hash,
        "sample_set_hash": expected_sample_set,
        "file_sha256": file_sha,
        "path": str(path_value) if path_value else None,
        "verified": True,
    }


class _BaseEventSource:
    kind = "base"

    def __init__(self, *, feedback_policy: Any = None,
                 audit: Optional[FileAccessAudit] = None,
                 locked_units: Sequence[str] = ()) -> None:
        self.policy = _normalize_policy(feedback_policy)
        self.audit_log = audit or FileAccessAudit()
        self.locked_units = tuple(str(unit) for unit in locked_units)
        self._payloads: Dict[str, Dict[str, Any]] = {}
        self._closed = False
        self._recovery_mode = False
        self._availability_cache: Dict[str, str] = {}

    # -- 公共 ------------------------------------------------------------
    @property
    def audit_phase(self) -> str:
        return self.audit_log.phase

    def use_phase(self, phase: str) -> Any:
        return self.audit_log.use_phase(phase)

    def enter_recovery(self) -> Any:
        """恢复运行：此后 begin_event/read_feedback 记入 recovery 阶段。"""

        self._recovery_mode = True
        return self.audit_log.use_phase("recovery")

    def _ensure_not_locked(self, unit_id: str) -> None:
        if unit_id in self.locked_units:
            self.audit_log.mark(unit_id=unit_id, operation="locked_open_attempt",
                                opened=False, parsed_label=False)
            raise FeedbackAccessDenied(
                "LOCKED_UNIT_FORBIDDEN",
                "锁定终测 unit 禁止访问: {}".format(unit_id),
                {"unit_id": unit_id})

    def feedback_availability(self, event_id: str, dev_arrivals: int) -> str:
        availability = self.policy.availability(event_id, dev_arrivals)
        if availability not in AVAILABILITY_VALUES:
            raise ValueError("非法可用性返回值: {!r}".format(availability))
        self._availability_cache[event_id] = availability
        return availability

    def last_availability(self, event_id: str) -> str:
        return self._availability_cache.get(event_id, "AVAILABLE")

    def _event_payload(self, event_id: str) -> Dict[str, Any]:
        payload = self._payloads.get(event_id)
        if payload is None:
            raise EventSourceError(
                "EVENT_NOT_BEGUN",
                "事件 {} 特征尚未 begin_event 读取".format(event_id))
        return payload

    # -- 子类实现 --------------------------------------------------------
    def list_events(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    def read_feedback(self, event_id: str, seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def audit(self) -> Dict[str, Any]:
        return self.audit_log.to_json(extra={"source_kind": self.kind,
                                             "recovery_mode": self._recovery_mode})

    def close(self) -> Dict[str, Any]:
        self._closed = True
        payload = self.audit()
        self.audit_log.mark(unit_id="__source__", operation="close", opened=False)
        payload["closed"] = True
        payload["closed_at"] = _utc_now()
        return payload


# ---------------------------------------------------------------------------
# 真实气体文件事件源（包装 mlp_e0e2.GasFileEventSource 语义）
# ---------------------------------------------------------------------------


class GasFileEventSource(_BaseEventSource):
    """真实 ``.dat`` 批次事件源：两阶段解析 + 封存后反馈 + 三阶段审计。

    ``plan_or_config`` 兼容 T1 预注册计划（``configs/data_splits/gas_e0e2_mlp.json``）：
    读 ``event_rounds.dev_events``、``roles``、``holdout_rules``、``data_source``。
    也接受通用配置 ``{"events": [...], "source_subdir": "...", "locked_units": [...]}``。
    """

    kind = "real"

    def __init__(self, plan_or_config: Any, data_root: Any, *,
                 feedback_policy: Any = None,
                 audit: Optional[FileAccessAudit] = None,
                 inner_source: Any = None) -> None:
        config = _load_config(plan_or_config)
        if not config.get("data_source", {}).get("source_subdir") and \
                not config.get("source_subdir"):
            raise ValueError("真实事件源配置缺少 source_subdir")
        self.config = config
        self.data_root = Path(data_root).resolve() if data_root else None
        if self.data_root is None or not self.data_root.is_dir():
            raise ValueError("真实事件源需要存在的 data_root: {}".format(data_root))
        self.source_subdir = str(config.get("data_source", {}).get("source_subdir")
                                 or config.get("source_subdir"))
        self.events = self._extract_events(config)
        locked = list(config.get("locked_units") or [])
        if not locked:
            locked = list((config.get("roles") or {}).get("locked_final", {})
                          .get("unit_ids") or [])
        super().__init__(feedback_policy=feedback_policy, audit=audit,
                         locked_units=locked)
        if inner_source is None:
            from zhixun_engine.harness.mlp_e0e2 import GasFileEventSource as _InnerSource
            inner_source = _InnerSource(config, self.data_root)
        self.inner = inner_source

    @staticmethod
    def _extract_events(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if config.get("events"):
            raw_events = list(config["events"])
        else:
            rounds = config.get("event_rounds") or {}
            raw_events = list(rounds.get("dev_events") or [])
            if not raw_events:
                streams = config.get("streams") or {}
                raw_events = list((streams.get("dev") or {}).get("events") or [])
        events: List[Dict[str, Any]] = []
        for index, event in enumerate(sorted(raw_events,
                                             key=lambda item: int(
                                                 item.get("order", 0)))):
            event_id = str(event.get("event_id") or "gas-dev-{:02d}".format(index + 1))
            unit_id = str(event.get("unit_id") or "")
            if not unit_id:
                raise ValueError("事件 {} 缺少 unit_id".format(event_id))
            events.append({
                "event_id": event_id,
                "unit_id": unit_id,
                "arrival_order": int(event.get("order", index + 1)),
                "role": str(event.get("role") or "dev_stream"),
                "fit_eligible_from_round": int(
                    event.get("fit_eligible_from_round", index + 1)),
                "delivery_index": 0,
                "feedback_mode": str(((event.get("feedback") or {}).get("mode"))
                                     or "normal"),
            })
        if not events:
            raise ValueError("真实事件源没有事件清单")
        ordered = [event["arrival_order"] for event in events]
        if ordered != sorted(ordered):
            raise ValueError("事件到达序不是升序")
        return events

    def _event(self, event_id: str) -> Dict[str, Any]:
        for event in self.events:
            if event["event_id"] == event_id:
                return event
        raise EventSourceError("EVENT_UNKNOWN", "未登记事件: {}".format(event_id))

    # -- 接口 ------------------------------------------------------------
    def list_events(self) -> List[Dict[str, Any]]:
        with self.audit_log.use_phase("startup"):
            for event in self.events:
                self.audit_log.mark(unit_id=event["unit_id"],
                                    operation="list_events", opened=False,
                                    parsed_label=False)
        return [dict(event) for event in self.events]

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        phase = "recovery" if self._recovery_mode else "load"
        event = self._event(event_id)
        unit_id = event["unit_id"]
        self._ensure_not_locked(unit_id)
        with self.audit_log.use_phase(phase):
            record = self.inner.begin_event({"event_id": event_id,
                                             "unit_id": unit_id})
            features = tuple(tuple(float(value) for value in row)
                             for row in record["features"])
            sample_ids = tuple(str(item) for item in record["sample_ids"])
            payload = {
                "event_id": event_id,
                "unit_id": unit_id,
                "arrival_order": int(event["arrival_order"]),
                "role": event["role"],
                "sample_ids": sample_ids,
                "features": features,
                "file_sha256": str(record["file_sha256"]),
                "phase": "features_only",
                "n_samples": len(sample_ids),
                "fit_eligible_from_round": int(event["fit_eligible_from_round"]),
                "recovery": self._recovery_mode,
            }
            self.audit_log.mark(unit_id=unit_id, operation="open_features_only",
                                opened=True, parsed_label=False,
                                file_sha256=payload["file_sha256"],
                                path=str(record.get("path")))
        self._payloads[event_id] = payload
        return dict(payload)

    def read_feedback(self, event_id: str, seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._event_payload(event_id)
        verified = _verify_seal(event_id, payload, seal_record)
        availability = self.last_availability(event_id)
        event_policy = self.policy.for_event(event_id)
        mode = str(event_policy.get("mode") or "normal")
        if availability == "ABSENT":
            raise FeedbackAccessDenied(
                "FEEDBACK_ABSENT", "事件 {} 反馈缺失（absent 模式）；不伪造标签".format(
                    event_id))
        if availability == "DELAYED":
            raise FeedbackAccessDenied(
                "FEEDBACK_DELAYED", "事件 {} 反馈尚未到达（delayed 模式）".format(event_id))
        phase = "recovery" if self._recovery_mode else "load"
        if availability == "SCORE_ONLY" or mode == "score_only":
            scores = event_policy.get("scores")
            if scores is None:
                raise FeedbackAccessDenied(
                    "SCORES_NOT_CONFIGURED",
                    "score_only 模式需要调用方提供外部评分为 scores；不伪造标签",
                    {"event_id": event_id})
            score_values = [round(float(value), 12) for value in scores]
            with self.audit_log.use_phase(phase):
                self.audit_log.mark(unit_id=payload["unit_id"],
                                    operation="read_scores_only", opened=False,
                                    parsed_label=False,
                                    file_sha256=payload["file_sha256"])
            return {
                "kind": "SCORES",
                "scores": tuple(score_values),
                "label_sha256": None,
                "score_sha256": sha256_json(score_values),
                "released_after_seal": True,
                "training_use": "blocked",
                "feedback_mode": "score_only",
                "seal": verified,
                "file_sha256": payload["file_sha256"],
                "evidence_class": "A_SIMULATED",
            }
        unit_id = payload["unit_id"]
        with self.audit_log.use_phase(phase):
            label_payload = self.inner.read_labels(unit_id)
            labels = tuple(int(value) for value in label_payload["labels"])
            if label_payload.get("file_sha256") != payload["file_sha256"]:
                raise FeedbackAccessDenied(
                    "SEAL_VERIFICATION_FAILED",
                    "标签读取时的文件摘要与特征读取不一致（文件在运行中被修改）")
            if len(labels) != len(payload["sample_ids"]):
                raise FeedbackAccessDenied(
                    "LABEL_SAMPLE_MISMATCH", "标签样本数与封存样本数不一致")
            self.audit_log.mark(unit_id=unit_id, operation="open_labels_after_seal",
                                opened=True, parsed_label=True,
                                file_sha256=payload["file_sha256"],
                                path=str(label_payload.get("path") or ""))
        return {
            "kind": "LABELS",
            "labels": labels,
            "label_sha256": _labels_sha256(labels),
            "released_after_seal": True,
            "training_use": "allowed_after_round_rule",
            "feedback_mode": "normal",
            "seal": verified,
            "file_sha256": payload["file_sha256"],
            "evidence_class": "A_SIMULATED",
        }

    # -- 扩展：init_fit / old_domain_audit（两阶段之外，部署前已获准） -----
    def load_init_fit(self) -> Dict[str, Any]:
        with self.audit_log.use_phase("load"):
            loaded = self.inner.load_init_and_audit()
            for unit_id, sha in (loaded.get("unit_file_sha256") or {}).items():
                self.audit_log.mark(unit_id=unit_id, operation="open_init_fit",
                                    opened=True, parsed_label=True,
                                    file_sha256=sha)
        return loaded

    def audit(self) -> Dict[str, Any]:
        payload = super().audit()
        payload.update({
            "source_subdir": self.source_subdir,
            "events": [dict(event) for event in self.events],
            "locked_units": list(self.locked_units),
        })
        return payload


# ---------------------------------------------------------------------------
# 模拟气体事件源（合成夹具，四类反馈 + 重复投递）
# ---------------------------------------------------------------------------


def default_mock_config() -> Dict[str, Any]:
    return {
        "fixture_id": "mock-gas-default",
        "seed": 20261112,
        "source_subdir": "synthetic://mock-gas",
        "init_fit": {"n_samples": 240},
        "events": [
            {"event_id": "mock-dev-01", "unit_id": "mock.batch1",
             "order": 1, "n_samples": 120, "feedback": {"mode": "normal"}},
            {"event_id": "mock-dev-02", "unit_id": "mock.batch2",
             "order": 2, "n_samples": 120, "feedback": {"mode": "normal"}},
        ],
        "locked_units": [],
    }


def four_mode_mock_config() -> Dict[str, Any]:
    """四类反馈 + 重复投递的验收夹具（合成，不读原始数据）。"""

    return {
        "fixture_id": "mock-gas-four-modes",
        "seed": 20261112,
        "source_subdir": "synthetic://mock-gas",
        "init_fit": {"n_samples": 240},
        "events": [
            {"event_id": "mock-dev-01", "unit_id": "mock.batch1", "order": 1,
             "n_samples": 120, "feedback": {"mode": "normal"},
             "duplicate_deliveries": 1},
            {"event_id": "mock-dev-02", "unit_id": "mock.batch2", "order": 2,
             "n_samples": 96,
             "feedback": {"mode": "delayed", "delay_until_arrivals": 3}},
            {"event_id": "mock-dev-03", "unit_id": "mock.batch3", "order": 3,
             "n_samples": 90, "feedback": {"mode": "absent"}},
            {"event_id": "mock-dev-04", "unit_id": "mock.batch4", "order": 4,
             "n_samples": 84, "feedback": {"mode": "score_only"}},
        ],
        "locked_units": ["mock.batch9", "mock.batch10"],
    }


class MockGasEventSource(_BaseEventSource):
    """合成气体长流：无文件打开；四类反馈、重复投递、启动只出清单。"""

    kind = "mock"

    def __init__(self, config_or_none: Any = None, data_root: Any = None, *,
                 feedback_policy: Any = None,
                 audit: Optional[FileAccessAudit] = None) -> None:
        config = _load_config(config_or_none) if config_or_none else default_mock_config()
        if not config.get("events"):
            raise ValueError("mock 事件源配置缺少 events")
        self.config = config
        self.seed = int(config.get("seed", 20261112))
        self.data_root = data_root
        self.events = self._build_manifest(config)
        if feedback_policy is None:
            feedback_policy = self._policy_from_config(config)
        super().__init__(feedback_policy=feedback_policy, audit=audit,
                         locked_units=config.get("locked_units") or [])
        self._data: Dict[str, Dict[str, Any]] = {}
        self._begin_counts: Dict[str, int] = {}

    @staticmethod
    def _policy_from_config(config: Mapping[str, Any]) -> Dict[str, Any]:
        events: Dict[str, Dict[str, Any]] = {}
        for raw in config.get("events") or []:
            feedback = dict(raw.get("feedback") or {})
            events[str(raw.get("event_id"))] = feedback
        return {"default": str(config.get("default_feedback") or "normal"),
                "events": events}

    def _build_manifest(self, config: Mapping[str, Any]) -> List[Dict[str, Any]]:
        manifest: List[Dict[str, Any]] = []
        for raw in config["events"]:
            event_id = str(raw.get("event_id"))
            unit_id = str(raw.get("unit_id") or "mock.{}".format(event_id))
            order = int(raw.get("order", len(manifest) + 1))
            duplicates = int(raw.get("duplicate_deliveries", 0))
            for delivery in range(duplicates + 1):
                manifest.append({
                    "event_id": event_id,
                    "unit_id": unit_id,
                    "arrival_order": order,
                    "role": str(raw.get("role") or "dev_stream"),
                    "fit_eligible_from_round": int(
                        raw.get("fit_eligible_from_round", order)),
                    "n_samples": int(raw.get("n_samples", 120)),
                    "delivery_index": delivery,
                    "duplicate": delivery > 0,
                    "feedback_mode": str((raw.get("feedback") or {}).get("mode")
                                         or "normal"),
                })
        manifest.sort(key=lambda item: (item["arrival_order"], item["delivery_index"]))
        return manifest

    # -- 数据生成（确定性、惰性） ----------------------------------------
    def _unit_data(self, unit_id: str, n_samples: int) -> Dict[str, Any]:
        if unit_id in self._data:
            return self._data[unit_id]
        features: List[Tuple[float, ...]] = []
        labels: List[int] = []
        sample_ids: List[str] = []
        for index in range(n_samples):
            label = (index % len(LABELS)) + 1
            labels.append(label)
            sample_ids.append("{}#row{:05d}".format(unit_id, index))
            row: List[float] = []
            for position in range(FEATURE_COUNT):
                digest = sha256_bytes("{}-{}-{}-{}".format(
                    self.seed, unit_id, index, position).encode("utf-8"))
                value = int(digest[:12], 16) / float(0xFFFFFFFFFFFF)
                row.append(round((value - 0.5) * 2.0, 9))
            features.append(tuple(row))
        data = {
            "sample_ids": tuple(sample_ids),
            "features": tuple(features),
            "labels": tuple(labels),
            "file_sha256": sha256_json({
                "unit_id": unit_id,
                "sample_ids": sample_ids,
                "features": [[round(float(v), 9) for v in row] for row in features],
                "labels": labels,
                "synthetic": True,
            }),
            "path": "synthetic://{}".format(unit_id),
        }
        self._data[unit_id] = data
        return data

    # -- 接口 ------------------------------------------------------------
    def list_events(self) -> List[Dict[str, Any]]:
        with self.audit_log.use_phase("startup"):
            for event in self.events:
                self.audit_log.mark(unit_id=event["unit_id"],
                                    operation="list_events", opened=False,
                                    parsed_label=False)
        return [dict(event) for event in self.events]

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        phase = "recovery" if self._recovery_mode else "load"
        event = next((item for item in self.events if item["event_id"] == event_id),
                     None)
        if event is None:
            raise EventSourceError("EVENT_UNKNOWN", "未登记事件: {}".format(event_id))
        unit_id = event["unit_id"]
        self._ensure_not_locked(unit_id)
        count = self._begin_counts.get(event_id, 0) + 1
        self._begin_counts[event_id] = count
        duplicate = count > 1
        with self.audit_log.use_phase(phase):
            data = self._unit_data(unit_id, event["n_samples"])
            self.audit_log.mark(unit_id=unit_id,
                                operation="synthetic_open_features_only",
                                opened=True, parsed_label=False,
                                file_sha256=data["file_sha256"],
                                path=data["path"])
            if duplicate:
                self.audit_log.mark(unit_id=unit_id,
                                    operation="duplicate_delivery_ignored",
                                    opened=False, parsed_label=False)
        payload = {
            "event_id": event_id,
            "unit_id": unit_id,
            "arrival_order": int(event["arrival_order"]),
            "role": event["role"],
            "sample_ids": data["sample_ids"],
            "features": data["features"],
            "file_sha256": data["file_sha256"],
            "phase": "features_only",
            "n_samples": len(data["sample_ids"]),
            "fit_eligible_from_round": int(event["fit_eligible_from_round"]),
            "duplicate_delivery": duplicate,
            "delivery_index": int(event["delivery_index"]),
            "recovery": self._recovery_mode,
        }
        self._payloads[event_id] = payload
        return dict(payload)

    def read_feedback(self, event_id: str, seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._event_payload(event_id)
        verified = _verify_seal(event_id, payload, seal_record)
        availability = self.last_availability(event_id)
        event_policy = self.policy.for_event(event_id)
        mode = str(event_policy.get("mode") or "normal")
        unit_id = payload["unit_id"]
        data = self._data[unit_id]
        phase = "recovery" if self._recovery_mode else "load"
        if availability == "ABSENT":
            with self.audit_log.use_phase(phase):
                self.audit_log.mark(unit_id=unit_id, operation="read_feedback_absent",
                                    opened=False, parsed_label=False)
            raise FeedbackAccessDenied(
                "FEEDBACK_ABSENT", "事件 {} 反馈缺失（absent 模式）；不伪造标签".format(
                    event_id))
        if availability == "DELAYED":
            with self.audit_log.use_phase(phase):
                self.audit_log.mark(unit_id=unit_id, operation="read_feedback_delayed",
                                    opened=False, parsed_label=False)
            raise FeedbackAccessDenied(
                "FEEDBACK_DELAYED",
                "事件 {} 反馈尚未到达（delayed 模式，dev_arrivals={}）".format(
                    event_id, event_policy.get("dev_arrivals")))
        if availability == "SCORE_ONLY" or mode == "score_only":
            scores = self._synthetic_scores(payload)
            with self.audit_log.use_phase(phase):
                self.audit_log.mark(unit_id=unit_id, operation="read_scores_only",
                                    opened=False, parsed_label=False,
                                    file_sha256=data["file_sha256"],
                                    path=data["path"])
            return {
                "kind": "SCORES",
                "scores": scores,
                "label_sha256": None,
                "score_sha256": sha256_json([round(float(v), 12) for v in scores]),
                "released_after_seal": True,
                "training_use": "blocked",
                "feedback_mode": "score_only",
                "seal": verified,
                "file_sha256": data["file_sha256"],
                "evidence_class": "SYNTHETIC_ONLY",
            }
        with self.audit_log.use_phase(phase):
            self.audit_log.mark(unit_id=unit_id, operation="open_labels_after_seal",
                                opened=True, parsed_label=True,
                                file_sha256=data["file_sha256"], path=data["path"])
        labels = tuple(int(value) for value in data["labels"])
        return {
            "kind": "LABELS",
            "labels": labels,
            "label_sha256": _labels_sha256(labels),
            "released_after_seal": True,
            "training_use": "allowed_after_round_rule",
            "feedback_mode": mode,
            "seal": verified,
            "file_sha256": data["file_sha256"],
            "evidence_class": "SYNTHETIC_ONLY",
        }

    def _synthetic_scores(self, payload: Mapping[str, Any]) -> Tuple[float, ...]:
        scores: List[float] = []
        for index, sample_id in enumerate(payload["sample_ids"]):
            digest = sha256_bytes("score|{}|{}".format(self.seed, sample_id)
                                  .encode("utf-8"))
            scores.append(round(int(digest[:8], 16) / float(0xFFFFFFFF), 6))
        return tuple(scores)

    def init_fit(self) -> Dict[str, Any]:
        config = self.config.get("init_fit") or {}
        n_samples = int(config.get("n_samples", 240))
        with self.audit_log.use_phase("load"):
            data = self._unit_data("mock.init_fit", n_samples)
            self.audit_log.mark(unit_id="mock.init_fit",
                                operation="synthetic_open_init_fit",
                                opened=True, parsed_label=True,
                                file_sha256=data["file_sha256"], path=data["path"])
        return {
            "sample_ids": data["sample_ids"],
            "features": data["features"],
            "labels": data["labels"],
            "file_sha256": data["file_sha256"],
            "evidence_class": "SYNTHETIC_ONLY",
        }

    def audit(self) -> Dict[str, Any]:
        payload = super().audit()
        payload.update({
            "fixture_id": self.config.get("fixture_id"),
            "events": [dict(event) for event in self.events],
            "begin_counts": dict(self._begin_counts),
            "duplicate_deliveries": {
                event_id: count for event_id, count in self._begin_counts.items()
                if count > 1},
            "locked_units": list(self.locked_units),
            "generated_units": sorted(self._data),
        })
        return payload


# ---------------------------------------------------------------------------
# 正式 SDK 占位（运行时注入，不联网）
# ---------------------------------------------------------------------------


class SdkEventSource(_BaseEventSource):
    """正式 SDK 事件源占位：构造时不联网；所有调用委托注入的 client。

    ``client`` 是运行时注入对象（真实 SDK 会话或平台测试桩），必须实现与
    ``EventSource`` 相同的方法签名。未注入时任何调用抛 ``SDK_NOT_CONFIGURED``，
    因此本仓库不会伪造平台数据。
    """

    kind = "sdk"

    def __init__(self, plan_or_config: Any = None, data_root: Any = None, *,
                 feedback_policy: Any = None,
                 audit: Optional[FileAccessAudit] = None,
                 client: Any = None) -> None:
        config = _load_config(plan_or_config) if plan_or_config else {}
        self.config = config
        if client is None:
            client = config.get("client") if isinstance(config.get("client"), object) \
                else None
        self.client = client
        super().__init__(feedback_policy=feedback_policy, audit=audit,
                         locked_units=config.get("locked_units") or [])
        self.data_root = data_root

    def _require_client(self) -> Any:
        if self.client is None:
            raise SdkNotConfigured(
                "SdkEventSource 未注入 client；正式接口需由平台 SDK 运行时注入，"
                "本仓库不发起网络调用，也不伪造平台数据")
        return self.client

    @property
    def configured(self) -> bool:
        return self.client is not None

    def list_events(self) -> List[Dict[str, Any]]:
        self._require_client()
        with self.audit_log.use_phase("startup"):
            return list(self.client.list_events())

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        client = self._require_client()
        with self.audit_log.use_phase("recovery" if self._recovery_mode else "load"):
            payload = dict(client.begin_event(event_id))
        self._payloads[event_id] = payload
        return payload

    def read_feedback(self, event_id: str, seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        client = self._require_client()
        _verify_seal(event_id, self._event_payload(event_id), seal_record)
        with self.audit_log.use_phase("recovery" if self._recovery_mode else "load"):
            return dict(client.read_feedback(event_id, seal_record))

    def feedback_availability(self, event_id: str, dev_arrivals: int) -> str:
        self._require_client()
        return str(self.client.feedback_availability(event_id, dev_arrivals))

    def audit(self) -> Dict[str, Any]:
        payload = super().audit()
        payload.update({"configured": self.configured,
                        "note": "正式SDK适配占位；未注入client时不产生任何平台证据"})
        return payload


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------


_REAL_KINDS = ("real", "file", "gas_file", "gas_file_real")
_MOCK_KINDS = ("mock", "synthetic", "mock_gas", "synthetic_mock")
_SDK_KINDS = ("sdk", "official", "platform")


def build_event_source(kind: str, plan_or_config: Any, data_root: Any,
                       *, feedback_policy: Any = None,
                       audit: Optional[FileAccessAudit] = None,
                       client: Any = None) -> EventSource:
    """按 kind 构造可替换事件源；未知 kind 直接拒绝。"""

    normalized = str(kind or "").strip().lower()
    if normalized in _REAL_KINDS:
        return GasFileEventSource(plan_or_config, data_root,
                                  feedback_policy=feedback_policy, audit=audit)
    if normalized in _MOCK_KINDS:
        return MockGasEventSource(plan_or_config, data_root,
                                  feedback_policy=feedback_policy, audit=audit)
    if normalized in _SDK_KINDS:
        return SdkEventSource(plan_or_config, data_root,
                              feedback_policy=feedback_policy, audit=audit,
                              client=client)
    raise ValueError("未知数据源 kind={!r}；可用: real / mock / sdk".format(kind))


__all__ = [
    "PROTOCOL_VERSION", "PHASES", "FEEDBACK_MODES", "AVAILABILITY_VALUES",
    "EventSourceError", "FeedbackAccessDenied", "SdkNotConfigured",
    "AccessRecord", "FileAccessAudit", "FeedbackPolicy", "EventSource",
    "GasFileEventSource", "MockGasEventSource", "SdkEventSource",
    "build_event_source", "default_mock_config", "four_mode_mock_config",
    "canonical_json",
]
