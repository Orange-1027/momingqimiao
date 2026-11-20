"""受控数据/反馈接口（安全修复版）。

修复要点（对应本轮复核意见）：
1. LabelVault.release 不再信任调用方传入的非空 seal_ids：必须经 SealRegistry 核验
   真实封存记录（run/event/arm/模型身份/特征哈希/样本集合哈希/封存文件SHA-256），
   并检查本次比较所需的预测是否全部完成封存（required_arms）。
2. GateAuthority 只授予“门控评估授权”；GateEvaluationAuthority 记录“已完成且按
   冻结规则判定的门控结果”；PromotionAuthority 必须绑定候选/现役制品哈希、PASS
   判定、目标未来事件与证据年龄，不能仅凭授权放行，也不能拿历史单块最大gain晋升。
3. 锁定终测 unit 只登记元信息（来自审计事实），不装载特征/标签；访问一律拒绝。
4. TrainingPlanAuthority 真正执行 fit_eligible_from_round 检查，而不是仅凭标签已释放。

所有允许/拒绝写入账本 access_log 与事件轨迹。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.contracts import (
    AccessDecision,
    FeatureView,
    GateGrant,
    LabelBatch,
    TrainingPlan,
)

LABEL_CLASSES = (1, 2, 3, 4, 5, 6)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class AccessDenied(RuntimeError):
    def __init__(self, code: str, reason: str, context: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("{}: {}".format(code, reason))
        self.code = code
        self.reason = reason
        self.context = context or {}


class AccessAudit:
    def __init__(self, run_id: str, ledger: Any, trace: Any) -> None:
        self.run_id = run_id
        self.ledger = ledger
        self.trace = trace
        self.decisions: List[Dict[str, Any]] = []

    def record(self, api: str, subject: str, object_id: str, decision: AccessDecision) -> None:
        self.ledger.add_access(self.run_id, api, subject, object_id, decision.allowed,
                               decision.code, decision.reason, decision.frontier_order)
        self.trace.append("access_decision", {
            "api": api, "subject": subject, "object_id": object_id,
            "allowed": decision.allowed, "code": decision.code, "reason": decision.reason,
            "frontier_order": decision.frontier_order,
        })
        self.decisions.append({
            "api": api, "subject": subject, "object_id": object_id,
            "allowed": decision.allowed, "code": decision.code, "reason": decision.reason,
            "frontier_order": decision.frontier_order,
        })


# ---------------------------------------------------------------------------
# 到达与锁定终测元信息
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArrivalEntry:
    order: int
    event_id: str
    unit_id: str
    role: str
    arrivable: bool


class ArrivalTracker:
    def __init__(self, entries: Sequence[ArrivalEntry], audit: AccessAudit) -> None:
        self.entries = sorted(entries, key=lambda e: e.order)
        self.audit = audit
        self._arrived: List[ArrivalEntry] = []
        self._by_unit = {entry.unit_id: entry for entry in self.entries}
        self._by_event = {entry.event_id: entry for entry in self.entries}
        self._arrivable_orders = sorted(e.order for e in self.entries if e.arrivable)

    @property
    def frontier_order(self) -> int:
        return max((entry.order for entry in self._arrived), default=0)

    @property
    def arrived(self) -> List[ArrivalEntry]:
        return list(self._arrived)

    def is_arrived(self, unit_id: str) -> bool:
        return any(entry.unit_id == unit_id for entry in self._arrived)

    def find(self, unit_id: str) -> ArrivalEntry:
        entry = self._by_unit.get(unit_id)
        if entry is None:
            raise AccessDenied("UNKNOWN_UNIT", "未在到达序列中登记 unit={}".format(unit_id))
        return entry

    def by_event(self, event_id: str) -> ArrivalEntry:
        entry = self._by_event.get(event_id)
        if entry is None:
            raise AccessDenied("UNKNOWN_EVENT", "未登记事件 {}".format(event_id))
        return entry

    def arrive_next(self) -> ArrivalEntry:
        for order in self._arrivable_orders:
            if order > self.frontier_order:
                entry = next(e for e in self.entries if e.order == order)
                self._arrived.append(entry)
                self.audit.trace.append("event_arrived", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "arrival_order": entry.order, "role": entry.role,
                })
                return entry
        raise AccessDenied("NO_MORE_ARRIVALS", "没有更多可到达事件（锁定终测不会在开发阶段到达）")

    def require_arrived(self, unit_id: str, api: str, subject: str) -> ArrivalEntry:
        entry = self.find(unit_id)
        allowed = entry in self._arrived
        decision = AccessDecision(
            allowed=allowed,
            code="OK" if allowed else ("LOCKED_UNIT" if entry.role == "locked_final"
                                       else "EVENT_NOT_ARRIVED"),
            reason=("已到达" if allowed else
                    ("锁定终测不参与开发阶段，拒绝访问" if entry.role == "locked_final"
                     else "事件尚未到达（frontier={}，order={}）".format(
                         self.frontier_order, entry.order))),
            subject=subject, object_id=entry.unit_id,
            frontier_order=self.frontier_order, at=utc_now(),
        )
        self.audit.record(api, subject, entry.unit_id, decision)
        if not allowed:
            raise AccessDenied(decision.code, decision.reason,
                               {"unit_id": unit_id, "frontier_order": self.frontier_order})
        return entry


class LockedUnitRegistry:
    """锁定终测 unit 的元信息（来自审计事实），不装载任何特征/标签。"""

    def __init__(self, metadata: Sequence[Mapping[str, Any]]) -> None:
        self._units: Dict[str, Dict[str, Any]] = {}
        for item in metadata:
            unit_id = str(item["unit_id"])
            self._units[unit_id] = {
                "unit_id": unit_id,
                "role": str(item.get("role", "locked_final")),
                "arrival_order": int(item.get("arrival_order", 0)),
                "relative_path": item.get("relative_path"),
                "expected_sha256_from_audit": item.get("sha256"),
                "rows_from_audit": item.get("rows"),
                "source": item.get("source", "outputs/data_audit/dataset_audit.json"),
                "loaded_features": False,
                "loaded_labels": False,
            }

    def is_locked(self, unit_id: str) -> bool:
        return unit_id in self._units

    def metadata(self, unit_id: str) -> Optional[Dict[str, Any]]:
        return self._units.get(unit_id)

    def all_units(self) -> List[str]:
        return sorted(self._units)


# ---------------------------------------------------------------------------
# 特征金库（无标签，拒绝锁定单元）
# ---------------------------------------------------------------------------


def feature_hash_of(sample_ids: Sequence[str], features: Sequence[Sequence[float]]) -> str:
    payload = {"sample_ids": list(sample_ids),
               "features": [[float(v) for v in row] for row in features]}
    return sha256_text(canonical_json(payload))


def sample_set_hash_of(sample_ids: Sequence[str], feature_hash: str) -> str:
    return sha256_text(canonical_json({"sample_ids": list(sample_ids),
                                       "feature_hash": feature_hash}))


class FeatureVault:
    def __init__(self, tracker: ArrivalTracker, audit: AccessAudit,
                 locked_registry: Optional[LockedUnitRegistry] = None) -> None:
        self.tracker = tracker
        self.audit = audit
        self.locked_registry = locked_registry
        self._features: Dict[str, Tuple[Tuple[str, ...], Tuple[Tuple[float, ...], ...]]] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}

    def register_unit(self, unit_id: str, sample_ids: Sequence[str],
                      features: Sequence[Sequence[float]],
                      meta: Optional[Dict[str, Any]] = None) -> None:
        if self.locked_registry and self.locked_registry.is_locked(unit_id):
            raise AccessDenied("LOCKED_UNIT_LOAD_FORBIDDEN",
                               "锁定终测 unit 不得装载特征: {}".format(unit_id))
        self._features[unit_id] = (tuple(sample_ids),
                                   tuple(tuple(float(v) for v in row) for row in features))
        self._meta[unit_id] = dict(meta or {})

    def view(self, unit_id: str, subject: str = "harness") -> FeatureView:
        if self.locked_registry and self.locked_registry.is_locked(unit_id):
            meta = self.locked_registry.metadata(unit_id) or {}
            decision = AccessDecision(
                False, "LOCKED_UNIT_METADATA_ONLY",
                "锁定终测只登记元信息，开发运行不装载其特征；访问被拒绝: {}".format(unit_id),
                subject, unit_id, self.tracker.frontier_order, utc_now())
            self.audit.record("FeatureVault.view", subject, unit_id, decision)
            raise AccessDenied(decision.code, decision.reason, {"metadata": meta})
        entry = self.tracker.require_arrived(unit_id, "FeatureVault.view", subject)
        sample_ids, features = self._features[unit_id]
        return FeatureView(event_id=entry.event_id, unit_id=entry.unit_id,
                           arrival_order=entry.order, role=entry.role,
                           sample_ids=sample_ids, features=features,
                           feature_hash=feature_hash_of(sample_ids, features),
                           meta=dict(self._meta[unit_id]))

    def has_features(self, unit_id: str) -> bool:
        return unit_id in self._features


# ---------------------------------------------------------------------------
# 封存登记与核验
# ---------------------------------------------------------------------------


class SealRegistry:
    """登记真实封存记录；LabelVault 只能通过它核验，不能只信非空 seal_ids。"""

    def __init__(self, run_id: str, audit: AccessAudit) -> None:
        self.run_id = run_id
        self.audit = audit
        self.records: Dict[str, Dict[str, Any]] = {}
        self._by_event_arm: Dict[Tuple[str, str], str] = {}

    def register(self, *, seal_id: str, event_id: str, arm_id: str,
                 model_sha256: str, feature_hash: str, sample_set_hash: str,
                 n_samples: int, path: Path, run_id: Optional[str] = None,
                 kind: str = "prediction") -> Dict[str, Any]:
        if run_id is not None and run_id != self.run_id:
            raise AccessDenied("SEAL_RUN_MISMATCH",
                               "封存属于其他运行: {} != {}".format(run_id, self.run_id))
        if seal_id in self.records:
            raise AccessDenied("SEAL_DUPLICATE", "封存编号重复: {}".format(seal_id))
        if not path.is_file():
            raise AccessDenied("SEAL_FILE_MISSING", "封存文件不存在: {}".format(path))
        file_sha = sha256_file(path)
        record = {
            "seal_id": seal_id, "run_id": self.run_id, "event_id": event_id,
            "arm_id": arm_id, "model_sha256": model_sha256,
            "feature_hash": feature_hash, "sample_set_hash": sample_set_hash,
            "n_samples": int(n_samples), "path": str(path), "file_sha256": file_sha,
            "kind": kind, "registered_at": utc_now(), "verified": True,
        }
        self.records[seal_id] = record
        self._by_event_arm[(event_id, arm_id)] = seal_id
        self.audit.trace.append("seal_registered", {
            "seal_id": seal_id, "event_id": event_id, "arm_id": arm_id,
            "kind": kind, "file_sha256": file_sha,
            "model_sha256": model_sha256, "n_samples": n_samples})
        return record

    def find_for_event_arm(self, event_id: str, arm_id: str) -> Optional[Dict[str, Any]]:
        seal_id = self._by_event_arm.get((event_id, arm_id))
        return self.records.get(seal_id) if seal_id else None

    def verify(self, *, seal_id: str, event_id: str, arm_id: str,
               expected_model_sha256: str, expected_feature_hash: str,
               expected_sample_set_hash: str, subject: str = "evaluator") -> Dict[str, Any]:
        record = self.records.get(seal_id)
        code, reason = "OK", "封存记录与本次评分需求一致"
        frontier = 0
        if record is None:
            code, reason = "SEAL_NOT_FOUND", "封存编号不存在（伪造或未登记）: {}".format(seal_id)
        elif record["run_id"] != self.run_id:
            code, reason = "SEAL_RUN_MISMATCH", "封存属于其他运行: {}".format(record["run_id"])
        elif record["event_id"] != event_id:
            code, reason = "SEAL_EVENT_MISMATCH", "封存属于事件 {}，不是 {}".format(
                record["event_id"], event_id)
        elif record["arm_id"] != arm_id:
            code, reason = "SEAL_ARM_MISMATCH", "封存属于实验臂 {}，不是 {}".format(
                record["arm_id"], arm_id)
        elif record["model_sha256"] != expected_model_sha256:
            code, reason = "SEAL_MODEL_MISMATCH", "封存模型身份与预期不符"
        elif record["feature_hash"] != expected_feature_hash:
            code, reason = "SEAL_FEATURE_MISMATCH", "封存特征哈希与当前特征不符"
        elif record["sample_set_hash"] != expected_sample_set_hash:
            code, reason = "SEAL_SAMPLE_MISMATCH", "封存样本集合哈希与本次比较不符"
        elif not Path(record["path"]).is_file():
            code, reason = "SEAL_FILE_MISSING", "封存文件已丢失"
        elif sha256_file(Path(record["path"])) != record["file_sha256"]:
            code, reason = "SEAL_FILE_TAMPERED", "封存文件内容与登记哈希不符"
        decision = AccessDecision(code == "OK", code, reason, subject, seal_id, frontier, utc_now())
        self.audit.record("SealRegistry.verify", subject, seal_id, decision)
        if code != "OK":
            raise AccessDenied(code, reason, {"seal_id": seal_id, "event_id": event_id,
                                              "arm_id": arm_id})
        return record


# ---------------------------------------------------------------------------
# 标签金库
# ---------------------------------------------------------------------------


class LabelVault:
    def __init__(self, tracker: ArrivalTracker, audit: AccessAudit, ledger: Any,
                 run_id: str, seal_registry: SealRegistry,
                 locked_registry: Optional[LockedUnitRegistry] = None,
                 required_arms: Sequence[str] = ("arm-E0", "arm-E1")) -> None:
        self.tracker = tracker
        self.audit = audit
        self.ledger = ledger
        self.run_id = run_id
        self.seal_registry = seal_registry
        self.locked_registry = locked_registry
        self.required_arms = tuple(required_arms)
        self._labels: Dict[str, Tuple[str, Tuple[str, ...], Tuple[int, ...]]] = {}
        self._released: Dict[str, LabelBatch] = {}

    def register_unit(self, unit_id: str, sample_ids: Sequence[str],
                      labels: Sequence[int]) -> None:
        if self.locked_registry and self.locked_registry.is_locked(unit_id):
            raise AccessDenied("LOCKED_UNIT_LOAD_FORBIDDEN",
                               "锁定终测 unit 不得装载标签: {}".format(unit_id))
        if len(sample_ids) != len(labels):
            raise ValueError("样本与标签长度不一致: {}".format(unit_id))
        payload = canonical_json({"ids": list(sample_ids),
                                  "labels": [int(v) for v in labels]})
        self._labels[unit_id] = (sha256_text(payload), tuple(sample_ids),
                                 tuple(int(v) for v in labels))

    def _deny(self, code: str, reason: str, unit_id: str, subject: str) -> None:
        decision = AccessDecision(False, code, reason, subject, unit_id,
                                  self.tracker.frontier_order, utc_now())
        self.audit.record("LabelVault.release", subject, unit_id, decision)
        raise AccessDenied(code, reason, {"unit_id": unit_id})

    def release(self, view: FeatureView, predictor_specs: Sequence[Mapping[str, Any]],
                subject: str = "evaluator") -> LabelBatch:
        unit_id = view.unit_id
        if self.locked_registry and self.locked_registry.is_locked(unit_id):
            meta = self.locked_registry.metadata(unit_id) or {}
            decision = AccessDecision(False, "LOCKED_UNIT_METADATA_ONLY",
                                      "锁定终测只登记元信息，开发运行不装载其标签",
                                      subject, unit_id, self.tracker.frontier_order, utc_now())
            self.audit.record("LabelVault.release", subject, unit_id, decision)
            raise AccessDenied(decision.code, decision.reason, {"metadata": meta})
        entry = self.tracker.require_arrived(unit_id, "LabelVault.release", subject)
        if unit_id in self._released:
            self._deny("ALREADY_RELEASED", "该事件标签已释放；重复释放被拒绝", unit_id, subject)
        if view.event_id != entry.event_id:
            self._deny("VIEW_EVENT_MISMATCH", "传入视图与到达事件不一致", unit_id, subject)
        if not predictor_specs:
            self._deny("NO_PREDICTIONS_SEALED", "没有任何预测封存，不得释放标签", unit_id, subject)
        arms_seen: List[str] = []
        seen_seal_ids: set = set()
        verified: List[Dict[str, Any]] = []
        for spec in predictor_specs:
            seal_id = str(spec.get("seal_id"))
            arm_id = str(spec.get("arm_id"))
            if seal_id in seen_seal_ids:
                self._deny("DUPLICATE_PREDICTOR",
                           "同一封存被重复提交: {}".format(seal_id), unit_id, subject)
            seen_seal_ids.add(seal_id)
            arms_seen.append(arm_id)
            expected_sample_set = sample_set_hash_of(view.sample_ids, view.feature_hash)
            try:
                record = self.seal_registry.verify(
                    seal_id=seal_id, event_id=view.event_id, arm_id=arm_id,
                    expected_model_sha256=str(spec.get("model_sha256")),
                    expected_feature_hash=view.feature_hash,
                    expected_sample_set_hash=expected_sample_set,
                    subject=subject,
                )
            except AccessDenied as exc:
                self._deny(exc.code, exc.reason, unit_id, subject)
            verified.append(record)
        missing = [arm for arm in self.required_arms if arm not in arms_seen]
        if missing:
            self._deny("MISSING_REQUIRED_SEAL",
                       "本次比较需要的实验臂封存不完整，缺少: {}".format(missing),
                       unit_id, subject)
        label_sha, sample_ids, labels = self._labels[unit_id]
        if list(sample_ids) != list(view.sample_ids):
            self._deny("LABEL_SAMPLE_MISMATCH", "标签样本集合与特征视图不一致",
                       unit_id, subject)
        batch = LabelBatch(event_id=entry.event_id, unit_id=unit_id, sample_ids=sample_ids,
                           labels=labels, label_sha256=label_sha, released_at=utc_now(),
                           seal_ids=tuple(record["seal_id"] for record in verified))
        self._released[unit_id] = batch
        self.ledger.add_feedback(self.run_id, entry.event_id, label_sha,
                                 [record["seal_id"] for record in verified])
        self.audit.trace.append("feedback_released", {
            "event_id": view.event_id, "unit_id": unit_id,
            "label_sha256": label_sha,
            "seals": [{"seal_id": r["seal_id"], "arm_id": r["arm_id"],
                       "model_sha256": r["model_sha256"],
                       "file_sha256": r["file_sha256"]} for r in verified],
            "required_arms": list(self.required_arms),
            "labels_scope": "evaluation_side_only",
        })
        return batch

    def is_released(self, unit_id: str) -> bool:
        return unit_id in self._released


# ---------------------------------------------------------------------------
# 训练计划资格
# ---------------------------------------------------------------------------


class TrainingPlanAuthority:
    def __init__(self, entries: Sequence[ArrivalEntry], fit_eligible_by_event: Mapping[str, int],
                 audit: AccessAudit, locked_registry: LockedUnitRegistry,
                 allowed_fit_roles: Sequence[str] = ("dev_stream",)) -> None:
        self.entries = {entry.event_id: entry for entry in entries}
        self.units = {unit.event_id: unit for unit in entries}
        self.fit_eligible_by_event = dict(fit_eligible_by_event)
        self.audit = audit
        self.locked_registry = locked_registry
        self.allowed_fit_roles = tuple(allowed_fit_roles)

    def validate_plan(self, plan: TrainingPlan, released_events: Mapping[str, LabelBatch],
                      round_index: int, subject: str = "harness") -> None:
        problems: List[str] = []
        if plan.arm_id not in ("arm-E0", "arm-E1", "arm-E2"):
            problems.append("未知实验臂 {}".format(plan.arm_id))
        for event_id in plan.fit_event_ids:
            if event_id == "init_fit":
                continue
            entry = self.entries.get(event_id)
            if entry is None:
                problems.append("fit事件未登记: {}".format(event_id))
                continue
            if entry.role not in self.allowed_fit_roles:
                problems.append("fit事件角色不可训练: {} ({})".format(event_id, entry.role))
            if self.locked_registry.is_locked(entry.unit_id):
                problems.append("fit事件属于锁定终测: {}".format(event_id))
            if event_id not in released_events:
                problems.append("fit事件标签尚未释放: {}".format(event_id))
            rule = self.fit_eligible_by_event.get(event_id)
            if rule is None:
                problems.append("fit事件未登记 fit_eligible_from_round: {}".format(event_id))
            elif round_index < rule:
                problems.append("fit事件不满足 fit_eligible_from_round: {} (round={} < {})".format(
                    event_id, round_index, rule))
        if len(plan.fit_event_ids) < 2:
            problems.append("训练计划必须包含 init_fit 与至少一个已评分开发事件")
        decision = AccessDecision(not problems, "OK" if not problems else "PLAN_NOT_ELIGIBLE",
                                  "训练计划资格核验通过" if not problems
                                  else "; ".join(problems), subject, plan.trial_id,
                                  0, utc_now())
        self.audit.record("TrainingPlanAuthority.validate_plan", subject, plan.trial_id, decision)
        self.audit.trace.append("training_plan_checked", {
            "trial_id": plan.trial_id, "arm_id": plan.arm_id,
            "round_index": round_index, "fit_event_ids": list(plan.fit_event_ids),
            "result": "PASS" if not problems else "FAIL",
            "problems": problems,
        })
        if problems:
            raise AccessDenied("PLAN_NOT_ELIGIBLE", "; ".join(problems),
                               {"trial_id": plan.trial_id})

    def build_plan(self, *, arm_id: str, round_index: int, preset_id: str,
                   released_events: Mapping[str, LabelBatch],
                   replay_event_ids: Sequence[str] = (),
                   budget_note: str = "local_cpu_single_process") -> TrainingPlan:
        eligible = [event_id for event_id in released_events
                    if event_id in self.entries]
        eligible.sort(key=lambda eid: self.entries[eid].order)
        fit_ids: List[str] = ["init_fit"] + eligible
        label_shas = [released_events[eid].label_sha256 for eid in eligible]
        plan = TrainingPlan(
            trial_id="trial-{}-round{}".format(arm_id, round_index),
            arm_id=arm_id, cutoff_order=round_index,
            fit_event_ids=tuple(fit_ids), replay_event_ids=tuple(replay_event_ids),
            validation_event_ids=(), preset_id=preset_id,
            manifest_hash=sha256_text(canonical_json({
                "fit_event_ids": fit_ids,
                "label_sha256": label_shas,
                "round_index": round_index,
            })),
            budget_note=budget_note,
        )
        self.validate_plan(plan, released_events, round_index)
        return plan


# ---------------------------------------------------------------------------
# 门控授权 vs 门控结果
# ---------------------------------------------------------------------------


class GateAuthority:
    def __init__(self, tracker: ArrivalTracker, audit: AccessAudit,
                 blocks: Sequence[Dict[str, Any]], candidate_registry: Any) -> None:
        self.tracker = tracker
        self.audit = audit
        self.blocks = {block["block_id"]: block for block in blocks}
        self.candidate_registry = candidate_registry
        self.grants: Dict[str, GateGrant] = {}

    def request_gate(self, block_id: str, arm_id: str, candidate_id: str,
                     subject: str = "harness") -> GateGrant:
        block = self.blocks.get(block_id)
        frontier = self.tracker.frontier_order
        if block is None:
            decision = AccessDecision(False, "UNKNOWN_GATE_BLOCK",
                                      "未登记的门控块 {}".format(block_id), subject, block_id,
                                      frontier, utc_now())
            self.audit.record("GateAuthority.request_gate", subject, block_id, decision)
            raise AccessDenied(decision.code, decision.reason)
        arrived_units = [u for u in block["unit_ids"] if self.tracker.is_arrived(u)]
        arrival_ok = len(arrived_units) == len(block["unit_ids"])
        candidate = self.candidate_registry.get(candidate_id)
        candidate_ok = candidate is not None and candidate.get("arm_id") == arm_id
        status_ok = candidate is not None and candidate.get("status") == "FROZEN"
        code, reason = "OK", "门控块已到达，候选已冻结，允许门控评估"
        if not arrival_ok:
            code = "GATE_NOT_ARRIVED"
            reason = "门控块尚未到达（frontier={}，block arrival_order={}）；不得提前使用".format(
                frontier, block["arrival_order"])
        elif candidate is None or not candidate_ok:
            code = "CANDIDATE_ARM_MISMATCH"
            reason = "候选不存在或不属于该实验臂（禁止跨臂使用）"
        elif not status_ok:
            code = "CANDIDATE_NOT_FROZEN"
            reason = "候选未冻结，不能进行门控评估"
        allowed = code == "OK"
        decision = AccessDecision(allowed, code, reason, subject, block_id, frontier, utc_now())
        self.audit.record("GateAuthority.request_gate", subject, block_id, decision)
        if not allowed:
            raise AccessDenied(code, reason,
                               {"block_id": block_id, "candidate_id": candidate_id})
        grant_id = "grant-{}-{}".format(block_id, candidate_id)
        if grant_id in self.grants:
            grant_id = "{}#{}".format(grant_id, len(self.grants))
        grant = GateGrant(grant_id=grant_id, block_id=block_id, arm_id=arm_id,
                          candidate_id=candidate_id, granted_at=utc_now(),
                          frontier_order=frontier, unit_ids=tuple(block["unit_ids"]),
                          arrival_order=int(block["arrival_order"]))
        self.grants[grant_id] = grant
        self.audit.trace.append("gate_granted", {
            "grant_id": grant_id, "block_id": block_id, "arm_id": arm_id,
            "candidate_id": candidate_id, "frontier_order": frontier})
        return grant


def apply_decision_rule(rule: Mapping[str, Any], parent_metrics: Mapping[str, Any],
                        candidate_metrics: Mapping[str, Any], n_samples: int) -> Dict[str, Any]:
    """冻结规则：gain >= delta_min 且关键类Recall下降 <= epsilon_max。"""
    delta_min = float(rule.get("delta_min", 0.02))
    epsilon_max = float(rule.get("epsilon_max", 0.03))
    min_samples = int(rule.get("min_samples", 100))
    min_class_support = int(rule.get("min_class_support", 20))
    parent_f1 = float(parent_metrics["eval/current/macro_f1"])
    cand_f1 = float(candidate_metrics["eval/current/macro_f1"])
    gain = cand_f1 - parent_f1
    max_drop = 0.0
    drop_detail: List[Dict[str, Any]] = []
    for label in LABEL_CLASSES:
        key = "class/{}".format(label)
        parent_rec = (parent_metrics.get("per_class") or {}).get(key) or {}
        cand_rec = (candidate_metrics.get("per_class") or {}).get(key) or {}
        support = int(cand_rec.get("support", 0))
        if support < min_class_support:
            continue
        if parent_rec.get("recall") is None or cand_rec.get("recall") is None:
            continue
        drop = float(parent_rec["recall"]) - float(cand_rec["recall"])
        max_drop = max(max_drop, drop)
        drop_detail.append({"class": label, "support": support, "recall_drop": drop})
    if n_samples < min_samples:
        decision, code = "DEFER", "SUPPORT_TOO_LOW"
    elif gain < delta_min:
        decision, code = "REJECT", "GAIN_BELOW_THRESHOLD"
    elif max_drop > epsilon_max:
        decision, code = "REJECT", "KEY_GROUP_DEGRADED"
    else:
        decision, code = "PASS", "OK"
    return {"decision": decision, "code": code,
            "rule_id": rule.get("rule_id"), "delta_min": delta_min,
            "epsilon_max": epsilon_max, "min_samples": min_samples,
            "n_samples": n_samples, "gain": gain,
            "parent_macro_f1": parent_f1, "candidate_macro_f1": cand_f1,
            "max_key_class_recall_drop": max_drop,
            "key_class_drop_detail": drop_detail,
            "delta_units": "absolute_macro_f1",
            "note": "阈值在本轮运行前预注册；不得按本轮成绩回溯选择阈值或切分。"}


class GateEvaluationAuthority:
    """记录“已完成且按冻结规则判定的门控结果”，区别于 GateGrant（仅授权）。"""

    def __init__(self, tracker: ArrivalTracker, audit: AccessAudit, ledger: Any,
                 rule: Mapping[str, Any], candidate_registry: Mapping[str, Any],
                 allowed_context_roles: Sequence[str] = ("candidate_gate", "dev_stream"),
                 gate_authority: Optional[GateAuthority] = None,
                 allow_forward_shadow: bool = False) -> None:
        self.tracker = tracker
        self.audit = audit
        self.ledger = ledger
        self.rule = dict(rule)
        self.candidate_registry = candidate_registry
        self.allowed_context_roles = tuple(allowed_context_roles)
        self.gate_authority = gate_authority
        self.allow_forward_shadow = allow_forward_shadow
        self.evaluations: Dict[str, Dict[str, Any]] = {}

    def evaluate(self, *, grant: Optional[GateGrant], candidate_id: str,
                 context_event_id: str, context_role: str,
                 parent_metrics: Mapping[str, Any], candidate_metrics: Mapping[str, Any],
                 parent_sha256: str, candidate_sha256: str,
                 evaluation_id: Optional[str] = None,
                 subject: str = "harness") -> Dict[str, Any]:
        frontier = self.tracker.frontier_order
        code, reason = "OK", "门控结果完成并按冻结规则判定"
        candidate = self.candidate_registry.get(candidate_id)
        entry = self.tracker.entries and next(
            (e for e in self.tracker.entries if e.event_id == context_event_id), None)
        if grant is None:
            if self.allow_forward_shadow and context_role == "dev_stream":
                pass  # 前向影子：没有静态门控授权，凭同批封存预测做决策
            else:
                code, reason = "GATE_NOT_EVALUATED", "缺少已完成的门控结果（不能只凭授权放行）"
        elif self.gate_authority is not None and (
                grant.grant_id not in self.gate_authority.grants or
                self.gate_authority.grants[grant.grant_id].candidate_id != grant.candidate_id):
            code, reason = "GRANT_NOT_REGISTERED", "授权未在GateAuthority登记（伪造授权）"
        elif grant.candidate_id != candidate_id or grant.arm_id != (
                candidate or {}).get("arm_id"):
            code, reason = "GRANT_CANDIDATE_MISMATCH", "授权与候选不匹配"
        elif context_role not in self.allowed_context_roles:
            code, reason = "CONTEXT_ROLE_NOT_ALLOWED", "当前角色不允许作为门控结果上下文"
        elif entry is None or not self.tracker.is_arrived(entry.unit_id):
            code, reason = "GATE_CONTEXT_NOT_ARRIVED", "门控上下文事件尚未到达"
        elif candidate is None or candidate.get("status") != "FROZEN":
            code, reason = "CANDIDATE_NOT_FROZEN", "候选未冻结"
        elif candidate.get("artifact_sha256") != candidate_sha256:
            code, reason = "CANDIDATE_ARTIFACT_CHANGED", "候选制品哈希与登记不符"
        elif grant is not None and grant.arrival_order != frontier:
            code, reason = "GRANT_STALE", "授权与当前frontier不一致（可能过期）"
        decision = AccessDecision(code == "OK", code, reason, subject,
                                  evaluation_id or "pending", frontier, utc_now())
        self.audit.record("GateEvaluationAuthority.evaluate", subject,
                          evaluation_id or "pending", decision)
        if code != "OK":
            raise AccessDenied(code, reason, {"candidate_id": candidate_id})
        n_samples = int(parent_metrics.get("n_samples", 0))
        rule_result = apply_decision_rule(self.rule, parent_metrics, candidate_metrics, n_samples)
        evaluation_id = evaluation_id or "eval-{}-{}".format(context_event_id, candidate_id)
        evaluation = {
            "evaluation_id": evaluation_id,
            "candidate_id": candidate_id,
            "arm_id": candidate.get("arm_id"),
            "context_event_id": context_event_id,
            "context_role": context_role,
            "grant_id": (grant.grant_id if grant is not None else None),
            "block_id": (grant.block_id if grant is not None else "forward_shadow"),
            "frontier_order": frontier,
            "parent_sha256": parent_sha256,
            "candidate_sha256": candidate_sha256,
            "metrics": {"parent": dict(parent_metrics), "candidate": dict(candidate_metrics)},
            "rule": dict(self.rule),
            "rule_result": rule_result,
            "decision": rule_result["decision"],
            "code": rule_result["code"],
            "created_at": utc_now(),
        }
        stable_payload = {key: value for key, value in evaluation.items()
                          if key not in ("created_at", "evidence_sha256")}
        evaluation["evidence_sha256"] = sha256_text(canonical_json(stable_payload))
        self.evaluations[evaluation_id] = evaluation
        self.ledger.add_decision(evaluation_id, self.audit.run_id, "gate_evaluation",
                                 "arm-E1", candidate_id,
                                 rule_result["decision"], rule_result["code"], frontier)
        self.audit.trace.append("gate_evaluated", {
            "evaluation_id": evaluation_id, "candidate_id": candidate_id,
            "context_event_id": context_event_id, "decision": rule_result["decision"],
            "code": rule_result["code"], "gain": rule_result["gain"],
            "parent_sha256": parent_sha256, "candidate_sha256": candidate_sha256,
            "evidence_sha256": evaluation["evidence_sha256"],
        })
        return evaluation


class PromotionAuthority:
    """晋升必须绑定 PASS 门控结果、候选/现役哈希、目标未来事件与证据年龄。"""

    def __init__(self, tracker: ArrivalTracker, audit: AccessAudit, ledger: Any,
                 evaluations: GateEvaluationAuthority, candidate_registry: Any,
                 locked_registry: Optional[LockedUnitRegistry] = None,
                 max_promotions: int = 3, max_evidence_age_events: int = 1,
                 allowed_target_roles: Sequence[str] = ("dev_stream",)) -> None:
        self.tracker = tracker
        self.audit = audit
        self.ledger = ledger
        self.evaluations = evaluations
        self.candidate_registry = candidate_registry
        self.locked_registry = locked_registry
        self.max_promotions = max_promotions
        self.max_evidence_age_events = max_evidence_age_events
        self.allowed_target_roles = tuple(allowed_target_roles)
        self.promoted: Dict[str, Dict[str, Any]] = {}
        self._decision_counter = 0

    def request_promotion(self, *, candidate_id: str, arm_id: str, evaluation_id: str,
                          target_event_id: Optional[str], champion_sha256: str,
                          candidate_sha256: str, promotions_used: int,
                          subject: str = "harness") -> Dict[str, Any]:
        frontier = self.tracker.frontier_order
        code, reason = "OK", "晋升条件满足"
        evaluation = self.evaluations.evaluations.get(evaluation_id)
        candidate = self.candidate_registry.get(candidate_id)
        target_entry = None
        if evaluation is None:
            code, reason = "GATE_EVALUATION_MISSING", "缺少已完成且按规则判定的门控结果"
        elif evaluation["decision"] != "PASS":
            code, reason = "GATE_EVALUATION_NOT_PASSED", "门控结果未通过: {}".format(
                evaluation["decision"])
        elif evaluation["candidate_id"] != candidate_id:
            code, reason = "EVALUATION_CANDIDATE_MISMATCH", "门控结果与候选不匹配"
        elif candidate is None or candidate.get("status") != "FROZEN":
            code, reason = "CANDIDATE_NOT_FROZEN", "候选未冻结"
        elif promotions_used >= self.max_promotions:
            code, reason = "PROMOTION_BUDGET_EXHAUSTED", "晋升预算已用尽"
        elif candidate_id in self.promoted:
            code, reason = "ALREADY_PROMOTED", "候选已晋升过"
        else:
            if target_event_id is None:
                futures = [e for e in self.tracker.entries
                           if e.arrivable and e.order > frontier
                           and e.role in self.allowed_target_roles]
                if not futures:
                    code = "NO_FUTURE_DEV_SCORING_EVENT"
                    reason = ("门控结果已完成，但门控后没有开发评分事件可评价晋升后的模型；"
                              "这是评价覆盖缺口，与‘是否通过晋升条件’分开记录。")
                else:
                    target_entry = futures[0]
            else:
                try:
                    target_entry = self.tracker.by_event(target_event_id)
                except AccessDenied:
                    target_entry = None
                if target_entry is None:
                    code, reason = "TARGET_EVENT_UNKNOWN", "晋升目标事件未登记"
                elif target_entry.role not in self.allowed_target_roles:
                    code, reason = "TARGET_ROLE_NOT_ALLOWED", "晋升目标角色不可用"
                elif self.tracker.is_arrived(target_entry.unit_id):
                    code, reason = "TARGET_ALREADY_ARRIVED", "晋升必须在目标事件到达前完成"
                elif target_entry.order <= frontier:
                    code, reason = "TARGET_NOT_FUTURE", "晋升目标不是未来事件"
                elif target_entry.order - evaluation["frontier_order"] > self.max_evidence_age_events:
                    code, reason = "EVIDENCE_STALE", "门控证据超过允许的事件年龄，不能用于晋升"
                elif self.locked_registry is not None and \
                        self.locked_registry.is_locked(target_entry.unit_id):
                    code, reason = "TARGET_LOCKED", "晋升目标属于锁定终测"
            if code == "OK" and evaluation["candidate_sha256"] != candidate_sha256:
                code, reason = "CANDIDATE_ARTIFACT_CHANGED", "候选制品哈希与门控证据不符"
            elif code == "OK" and evaluation["parent_sha256"] != champion_sha256:
                code, reason = "CHAMPION_ARTIFACT_CHANGED", "现役制品哈希与门控证据不符"
        allowed = code == "OK"
        decision = AccessDecision(allowed, code, reason, subject, candidate_id, frontier, utc_now())
        self.audit.record("PromotionAuthority.request_promotion", subject, candidate_id, decision)
        record = {
            "allowed": allowed, "code": code, "reason": reason,
            "candidate_id": candidate_id, "arm_id": arm_id,
            "evaluation_id": evaluation_id,
            "target_event_id": target_entry.event_id if target_entry else None,
            "target_order": target_entry.order if target_entry else None,
            "frontier_order": frontier,
            "champion_sha256": champion_sha256,
            "candidate_sha256": candidate_sha256,
            "evaluation_decision": (evaluation or {}).get("decision"),
        }
        self._decision_counter += 1
        self.ledger.add_decision("promotion-{}-{}-{}".format(
                                     candidate_id, frontier, self._decision_counter),
                                 self.audit.run_id, "promotion", arm_id, candidate_id,
                                 "ALLOWED" if allowed else "DENIED", code, frontier)
        self.audit.trace.append("promotion_decision", record)
        if allowed:
            self.promoted[candidate_id] = record
        return record


# ---------------------------------------------------------------------------
# 跨臂隔离
# ---------------------------------------------------------------------------


class CrossArmGuard:
    def __init__(self, audit: AccessAudit) -> None:
        self.audit = audit
        self._artifacts: Dict[str, Dict[str, Any]] = {}

    def register_artifact(self, artifact_id: str, arm_id: str, sha256: str,
                          kind: str) -> None:
        self._artifacts[artifact_id] = {"arm_id": arm_id, "sha256": sha256, "kind": kind}

    def load_artifact(self, requesting_arm: str, artifact_id: str,
                      subject: str = "harness") -> Dict[str, Any]:
        record = self._artifacts.get(artifact_id)
        allowed = bool(record) and record["arm_id"] == requesting_arm
        code = "OK" if allowed else ("UNKNOWN_ARTIFACT" if record is None
                                     else "CROSS_ARM_ARTIFACT")
        reason = ("制品属于请求臂，允许加载" if allowed else
                  ("制品未登记" if record is None else
                   "制品属于臂 {}，禁止被臂 {} 加载（跨臂共享状态被拒绝）".format(
                       record["arm_id"], requesting_arm)))
        decision = AccessDecision(allowed, code, reason, subject, artifact_id, 0, utc_now())
        self.audit.record("CrossArmGuard.load_artifact", subject, artifact_id, decision)
        if not allowed:
            raise AccessDenied(code, reason, {"requesting_arm": requesting_arm})
        return record

    def transfer_state(self, from_arm: str, to_arm: str, subject: str = "harness") -> None:
        decision = AccessDecision(False, "CROSS_ARM_STATE_SHARE",
                                  "跨实验臂共享模型/缓冲/状态被禁止：{}→{}".format(from_arm, to_arm),
                                  subject, "{}->{}".format(from_arm, to_arm), 0, utc_now())
        self.audit.record("CrossArmGuard.transfer_state", subject,
                          "{}->{}".format(from_arm, to_arm), decision)
        raise AccessDenied(decision.code, decision.reason)
