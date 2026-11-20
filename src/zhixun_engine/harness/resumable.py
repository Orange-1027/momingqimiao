"""可重放持久状态机（T2 可恢复无人值守运行的基础设施）。

覆盖的故障/边界
--------------
- **进程重启**：所有阶段事实先落 ``state/state.json``（临时文件 + fsync + ``os.replace`` 原子替换），
  同时以哈希链逐条追加 ``state/journal.jsonl``；重启后从 state 恢复，已提交阶段直接跳过。
- **崩溃窗口（副作用完成但未提交）**：副作用前先 ``begin_intent`` 落盘意图；重启后
  ``reconcile_intent``：若副作用证据（封存文件/制品/回执）已存在且哈希匹配则“认领”提交，
  否则重做。重做训练是确定性的，且预算只按已提交事实计数，不会重复扣预算。
- **重复事件/重复输入**：``commit_stage`` 以 ``(stage, key, idempotency_key)`` 幂等；重复输入
  只记 DUPLICATE 审计记录，不重复训练/扣预算/发布。
- **重复回执**：回执按 ``receipt_id`` 去重，重复到达只增 ``duplicate_receipts`` 计数。
- **候选超时**：候选有 ``deadline_round``；状态机在轮次边界扫描超时并降级（不晋升、不发布）。
- **标签缺失/延迟**：评分阶段若标签未开放，事件进入 ``LABEL_PENDING``，不做乐观填补；
  标签后续到达时补评分，并按 ``round >= fit_eligible_from_round`` 重新判断拟合资格；始终缺失则记
  ``LABEL_ABSENT``（指标不可测）。
- **末轮与回滚**：末轮不允许产生“无法评价的晋升”；已生效候选在紧接的已评分事件上按预注册规则
  检查退化，退化则回滚到上一稳定版本（权重/预处理/优化器状态三组哈希均核验）。
- **游标推进**：``advance_cursor`` 前必须核对事件各阶段已提交记录的哈希与平台回执已核验；
  不一致即拒绝推进（``CURSOR_PRECONDITION_FAILED``），恢复时同样复核历史游标记录。

角色边界
--------
状态里只保存聚合证据与哈希，不保存原始标签数组或特征矩阵；原始标签只存在于运行期
``LabelVault``（评分侧），训练输入只由 ``FitInputs``（已评分且轮次达标的样本）构造。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.task_contract import STAGES, canonical_json, sha256_json

SCHEMA = "zxe-unified-resumable/1.0"
JOURNAL_SCHEMA = "zxe-unified-journal/1.0"
STATE_FILENAME = "state.json"
JOURNAL_FILENAME = "journal.jsonl"

# 不参与状态摘要的易变字段（时间戳/本机路径/纯计数诊断）
VOLATILE_KEYS = frozenset({
    "at", "created_at", "updated_at", "started_at", "finished_at", "recorded_at",
    "scored_at", "received_at", "submitted_at", "registered_at", "finalized_at",
    "path", "paths", "artifact_path", "seal_path", "receipt_path", "platform_path",
    "run_dir", "out_dir", "repo_root", "data_root", "baseline_root", "python_executable",
    "cwd", "pid", "wall_seconds", "train_seconds", "hostname", "run_id", "experiment_id",
})


class StateError(RuntimeError):
    """状态机拒绝推进（前置条件/幂等冲突/预算越界）。"""


class Interrupted(RuntimeError):
    """进程内模拟中断（单元测试/异常模式下使用）。"""

    def __init__(self, stage: str, key: str, after_commit: bool) -> None:
        super().__init__("interrupted at stage={} key={} after_commit={}".format(
            stage, key, after_commit))
        self.stage = stage
        self.key = key
        self.after_commit = after_commit


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _deep_merge(base: Dict[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _canonicalize_volatile(node: Any, drop: frozenset = VOLATILE_KEYS) -> Any:
    if isinstance(node, dict):
        return {key: _canonicalize_volatile(value, drop) for key, value in node.items()
                if key not in drop}
    if isinstance(node, list):
        return [_canonicalize_volatile(value, drop) for value in node]
    return node


# ---------------------------------------------------------------------------
# 中断控制：进程内异常 / 真实硬杀
# ---------------------------------------------------------------------------


@dataclass
class InterruptionController:
    """按 ``stage[:key]`` 匹配触发中断；``mode='kill'`` 时真正 ``os._exit(70)``。"""

    kill_at: Optional[str] = None
    after_commit: bool = True
    mode: str = "exception"

    @property
    def enabled(self) -> bool:
        return bool(self.kill_at)

    def _matches(self, stage: str, key: str) -> bool:
        if not self.kill_at:
            return False
        spec = str(self.kill_at)
        if ":" in spec:
            want_stage, want_key = spec.split(":", 1)
            return stage == want_stage and (want_key == "*" or key == want_key)
        return stage == spec

    def check(self, stage: str, key: str, *, committed: bool) -> None:
        if not self._matches(stage, key):
            return
        if committed != bool(self.after_commit):
            return
        if self.mode == "kill":
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:  # noqa: BLE001
                pass
            os._exit(70)
        raise Interrupted(stage, key, committed)

    def to_json(self) -> Dict[str, Any]:
        return {"kill_at": self.kill_at, "after_commit": self.after_commit,
                "mode": self.mode}


# ---------------------------------------------------------------------------
# 状态存储
# ---------------------------------------------------------------------------


class StateStore:
    def __init__(self, run_dir: Path, run_id: str, *, fsync: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.state_dir = self.run_dir / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / STATE_FILENAME
        self.journal_path = self.state_dir / JOURNAL_FILENAME
        self.fsync = fsync
        self._state: Optional[Dict[str, Any]] = None

    # -- 初始化/加载 -----------------------------------------------------
    def initialize(self, *, task_key: str, task_slug: str, mode: str,
                   fixture_id: str, evidence_class: str,
                   config_fingerprint: Mapping[str, Any],
                   budget: Mapping[str, Any],
                   extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if self.state_path.exists():
            raise StateError("运行目录已存在 state，拒绝重新初始化: {}".format(self.state_path))
        state: Dict[str, Any] = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "task_key": task_key,
            "task_slug": task_slug,
            "mode": mode,
            "fixture_id": fixture_id,
            "evidence_class": evidence_class,
            "config_fingerprint": copy.deepcopy(dict(config_fingerprint)),
            "config_sha256": sha256_json(dict(config_fingerprint)),
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "version": 0,
            "journal_head": {"seq": 0, "record_hash": None},
            "stages": [],
            "stage_index": {},
            "intents": {},
            "budget": {
                "limits": {key: value for key, value in budget.items()
                           if isinstance(value, int)},
                "used": {"candidates": 0, "promotions": 0, "rollbacks": 0},
                "train_seconds": 0.0,
            },
            "events": {},
            "rounds": {"completed": [], "current": None, "fit_eligible_events": []},
            "cursor": {"next_event_index": 0, "frontier_order": 0, "held": None,
                       "advances": []},
            "champion": None,
            "previous_stable": None,
            "candidates": {},
            "submissions": {},
            "receipts": {},
            "counters": {
                "duplicate_inputs": 0, "duplicate_receipts": 0, "reconciled": 0,
                "retrained_after_crash": 0, "rollbacks": 0, "timeouts": 0,
                "label_pending": 0, "label_absent": 0,
            },
            "diagnostics": {"actions": 0, "stage_commits": 0, "resumes": 0},
        }
        if extra:
            _deep_merge(state, dict(extra))
        self._state = state
        self._append_journal("STATE_INITIALIZED", {
            "task_key": task_key, "mode": mode, "fixture_id": fixture_id,
            "config_sha256": state["config_sha256"]})
        self._write_state()
        return state

    def load(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            raise StateError("state 文件不存在: {}".format(self.state_path))
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if raw.get("schema") != SCHEMA:
            raise StateError("state schema 不匹配: {!r}".format(raw.get("schema")))
        if raw.get("run_id") != self.run_id:
            raise StateError("state run_id 不一致: {} != {}".format(
                raw.get("run_id"), self.run_id))
        self._state = raw
        return raw

    @property
    def state(self) -> Dict[str, Any]:
        if self._state is None:
            raise StateError("state 尚未初始化/加载")
        return self._state

    @property
    def version(self) -> int:
        return int(self.state["version"])

    def exists(self) -> bool:
        return self.state_path.is_file()

    # -- 原子写 ----------------------------------------------------------
    def _write_state(self) -> None:
        payload = json.dumps(self.state, ensure_ascii=False, sort_keys=True, indent=1)
        temp = self.state_path.with_name(STATE_FILENAME + ".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
            handle.flush()
            if self.fsync:
                os.fsync(handle.fileno())
        os.replace(temp, self.state_path)

    def _append_journal(self, kind: str, payload: Mapping[str, Any],
                        *, commit: bool = False) -> Dict[str, Any]:
        journal = self.state["journal_head"]
        record = {
            "schema": JOURNAL_SCHEMA,
            "seq": int(journal["seq"]) + 1,
            "run_id": self.run_id,
            "kind": kind,
            "at": utc_now(),
            "payload": copy.deepcopy(dict(payload)),
            "prev_hash": journal["record_hash"],
        }
        record["record_hash"] = sha256_json({
            key: record[key] for key in ("seq", "run_id", "kind", "payload", "prev_hash")})
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if self.fsync:
                os.fsync(handle.fileno())
        self.state["journal_head"] = {"seq": record["seq"],
                                      "record_hash": record["record_hash"]}
        if commit:
            self.state["updated_at"] = utc_now()
            self.state["version"] = int(self.state["version"]) + 1
            self._write_state()
        return record

    # -- 审计 ------------------------------------------------------------
    def verify_journal(self) -> Dict[str, Any]:
        problems: List[str] = []
        records: List[Dict[str, Any]] = []
        if not self.journal_path.is_file():
            return {"ok": False, "problems": ["journal 缺失"], "n_records": 0,
                    "journal_sha256": None}
        prev_hash = None
        expected_seq = 1
        with self.journal_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    problems.append("journal 第{}行 JSON 损坏: {}".format(line_no, exc))
                    break
                records.append(record)
                if record.get("seq") != expected_seq:
                    problems.append("journal seq 不连续: 期望{} 实际{}".format(
                        expected_seq, record.get("seq")))
                if record.get("prev_hash") != prev_hash:
                    problems.append("journal 哈希链断点: seq={}".format(record.get("seq")))
                recomputed = sha256_json({key: record[key] for key in
                                          ("seq", "run_id", "kind", "payload", "prev_hash")})
                if recomputed != record.get("record_hash"):
                    problems.append("journal 记录哈希不符: seq={}".format(record.get("seq")))
                prev_hash = record.get("record_hash")
                expected_seq += 1
        head = self.state.get("journal_head") or {}
        if records and records[-1].get("record_hash") != head.get("record_hash"):
            problems.append("state.journal_head 与 journal 末条不一致")
        if records and records[-1].get("seq") != head.get("seq"):
            problems.append("state.journal_head.seq 与 journal 末条不一致")
        body = self.journal_path.read_bytes()
        return {"ok": not problems, "problems": problems, "n_records": len(records),
                "journal_sha256": hashlib.sha256(body).hexdigest()}

    def state_digest(self) -> str:
        return sha256_json(_canonicalize_volatile(self.state))

    def count_committed(self, stage: Optional[str] = None) -> int:
        return sum(1 for record in self.state["stages"]
                   if stage is None or record["stage"] == stage)

    # -- 阶段事实 --------------------------------------------------------
    @staticmethod
    def _index_key(stage: str, key: str) -> str:
        return "{}:{}".format(stage, key)

    def find_committed(self, stage: str, key: str) -> Optional[Dict[str, Any]]:
        seq = self.state["stage_index"].get(self._index_key(stage, key))
        if seq is None:
            return None
        return self.state["stages"][int(seq) - 1]

    def stage_records(self, stage: Optional[str] = None) -> List[Dict[str, Any]]:
        return [record for record in self.state["stages"]
                if stage is None or record["stage"] == stage]

    def begin_intent(self, *, stage: str, key: str, payload: Mapping[str, Any],
                     idempotency_key: str) -> Dict[str, Any]:
        """副作用前落盘意图；重复调用返回已有意图。已提交则直接返回已提交记录。"""

        committed = self.find_committed(stage, key)
        if committed is not None:
            return {"already_committed": True, "record": committed}
        intent_key = self._index_key(stage, key)
        existing = self.state["intents"].get(intent_key)
        if existing is not None:
            if existing["idempotency_key"] != idempotency_key:
                raise StateError("意图幂等键冲突: {} key={}".format(intent_key, key))
            return {"already_pending": True, "intent": existing}
        intent = {
            "stage": stage, "key": key, "payload": copy.deepcopy(dict(payload)),
            "payload_sha256": sha256_json(dict(payload)),
            "idempotency_key": idempotency_key, "at": utc_now(),
        }
        self.state["intents"][intent_key] = intent
        self._append_journal("STAGE_INTENT", {
            "stage": stage, "key": key, "idempotency_key": idempotency_key,
            "payload_sha256": intent["payload_sha256"]}, commit=True)
        return {"intent": intent}

    def pending_intent(self, stage: str, key: str) -> Optional[Dict[str, Any]]:
        return self.state["intents"].get(self._index_key(stage, key))

    def abandon_intent(self, stage: str, key: str, reason: str = "evidence_missing") -> None:
        """副作用证据不存在时放弃意图（下一步重做副作用，幂等键不变）。"""

        intent_key = self._index_key(stage, key)
        if intent_key not in self.state["intents"]:
            return
        self.state["intents"].pop(intent_key)
        self._append_journal("STAGE_INTENT_ABANDONED", {
            "stage": stage, "key": key, "reason": reason}, commit=True)

    def commit_stage(self, *, stage: str, key: str, status: str,
                     payload: Mapping[str, Any], idempotency_key: str,
                     result: Optional[Mapping[str, Any]] = None,
                     state_patch: Optional[Mapping[str, Any]] = None,
                     budget_delta: Optional[Mapping[str, int]] = None,
                     reconciled: bool = False) -> Dict[str, Any]:
        """提交不可变阶段事实；重复提交同幂等键只记 DUPLICATE，不重复副作用/预算。"""

        if stage not in STAGES:
            raise StateError("未登记阶段: {}".format(stage))
        committed = self.find_committed(stage, key)
        if committed is not None:
            self.state["counters"]["duplicate_inputs"] += 1
            self._append_journal("STAGE_DUPLICATE_IGNORED", {
                "stage": stage, "key": key, "existing_seq": committed["seq"],
                "incoming_idempotency_key": idempotency_key}, commit=True)
            return {"duplicate": True, "record": committed}
        patch = copy.deepcopy(dict(state_patch or {}))
        delta = dict(budget_delta or {})
        budget = self.state["budget"]
        for bucket, amount in delta.items():
            used = int(budget["used"].get(bucket, 0)) + int(amount)
            limit_name = {"candidates": "max_total_candidates",
                          "promotions": "max_promotions",
                          "rollbacks": "max_rollbacks"}.get(bucket)
            limit = budget["limits"].get(limit_name) if limit_name else None
            if limit is not None and used > int(limit):
                raise StateError("预算越界: {} used={} > limit={}".format(bucket, used, limit))
            patch.setdefault("budget", {}).setdefault("used", {})[bucket] = used
        record = {
            "seq": len(self.state["stages"]) + 1,
            "stage": stage,
            "key": key,
            "status": status,
            "idempotency_key": idempotency_key,
            "payload_sha256": sha256_json(_canonicalize_volatile(dict(payload))),
            "payload": copy.deepcopy(dict(payload)),
            "result": copy.deepcopy(dict(result or {})),
            "committed_version": int(self.state["version"]) + 1,
            "reconciled": bool(reconciled),
            "at": utc_now(),
        }
        self.state["stages"].append(record)
        self.state["stage_index"][self._index_key(stage, key)] = record["seq"]
        self.state["intents"].pop(self._index_key(stage, key), None)
        patch.setdefault("diagnostics", {})["stage_commits"] = \
            int(self.state["diagnostics"].get("stage_commits", 0)) + 1
        _deep_merge(self.state, patch)
        self._append_journal("STAGE_COMMITTED", {
            "stage": stage, "key": key, "status": status,
            "idempotency_key": idempotency_key,
            "payload_sha256": record["payload_sha256"],
            "result_sha256": sha256_json(record["result"]),
            "reconciled": bool(reconciled)}, commit=True)
        record["record_sha256"] = sha256_json({
            "stage": stage, "key": key, "status": status,
            "payload_sha256": record["payload_sha256"],
            "result_sha256": sha256_json(record["result"]),
            "committed_version": record["committed_version"]})
        return {"duplicate": False, "record": record}

    def record_duplicate_event(self, event_id: str) -> None:
        self.state["counters"]["duplicate_inputs"] += 1
        self._append_journal("EVENT_DUPLICATE_IGNORED", {"event_id": event_id},
                             commit=True)

    # -- 游标 ------------------------------------------------------------
    def advance_cursor(self, *, next_event_index: int, frontier_order: int,
                       event_id: str, verified_stage_seqs: Sequence[int],
                       verified_receipt_ids: Sequence[str]) -> Dict[str, Any]:
        """推进游标前核对：被引用阶段记录仍存在且哈希匹配、回执已核验。"""

        problems: List[str] = []
        stage_refs: List[Dict[str, Any]] = []
        for seq in verified_stage_seqs:
            position = int(seq)
            if position < 1 or position > len(self.state["stages"]):
                problems.append("引用的阶段序号越界: {}".format(seq))
                continue
            record = self.state["stages"][position - 1]
            stage_refs.append({"seq": record["seq"], "stage": record["stage"],
                               "key": record["key"],
                               "payload_sha256": record["payload_sha256"]})
        receipt_refs: List[Dict[str, Any]] = []
        for receipt_id in verified_receipt_ids:
            receipt = self.state["receipts"].get(receipt_id)
            if receipt is None or not receipt.get("verified"):
                problems.append("回执未核验: {}".format(receipt_id))
                continue
            receipt_refs.append({"receipt_id": receipt_id,
                                 "submission_id": receipt.get("submission_id"),
                                 "artifact_sha256": receipt.get("artifact_sha256")})
        if problems:
            self._append_journal("CURSOR_ADVANCE_REJECTED", {
                "event_id": event_id, "problems": problems}, commit=True)
            raise StateError("CURSOR_PRECONDITION_FAILED: " + "; ".join(problems))
        record = {
            "from_index": int(self.state["cursor"]["next_event_index"]),
            "next_event_index": int(next_event_index),
            "frontier_order": int(frontier_order),
            "committed_event_id": event_id,
            "verified_stage_refs": stage_refs,
            "verified_receipt_refs": receipt_refs,
            "at": utc_now(),
        }
        self.state["cursor"]["advances"].append(record)
        self.state["cursor"]["next_event_index"] = int(next_event_index)
        self.state["cursor"]["frontier_order"] = int(frontier_order)
        self.state["cursor"]["held"] = None
        self._append_journal("CURSOR_ADVANCED", record, commit=True)
        return record

    def verify_cursor_history(self) -> Dict[str, Any]:
        problems: List[str] = []
        for advance in self.state["cursor"].get("advances", []):
            for ref in advance.get("verified_stage_refs", []):
                position = int(ref["seq"])
                if position < 1 or position > len(self.state["stages"]):
                    problems.append("历史游标引用阶段越界: {}".format(ref["seq"]))
                    continue
                record = self.state["stages"][position - 1]
                if record["payload_sha256"] != ref["payload_sha256"]:
                    problems.append("历史游标引用阶段哈希不符: seq={}".format(ref["seq"]))
            for ref in advance.get("verified_receipt_refs", []):
                receipt = self.state["receipts"].get(ref["receipt_id"])
                if receipt is None or not receipt.get("verified"):
                    problems.append("历史游标引用回执未核验: {}".format(ref["receipt_id"]))
                elif receipt.get("artifact_sha256") != ref.get("artifact_sha256"):
                    problems.append("历史游标引用回执制品哈希不符: {}".format(ref["receipt_id"]))
        return {"ok": not problems, "problems": problems,
                "n_advances": len(self.state["cursor"].get("advances", []))}

    def hold_cursor(self, reason: str) -> None:
        self.state["cursor"]["held"] = {"reason": reason, "at": utc_now()}
        self._append_journal("CURSOR_HELD", {"reason": reason}, commit=True)

    # -- 回执 ------------------------------------------------------------
    def find_receipt(self, receipt_id: str) -> Optional[Dict[str, Any]]:
        return self.state["receipts"].get(receipt_id)

    def find_receipt_for_submission(self, submission_id: str) -> Optional[Dict[str, Any]]:
        for receipt in self.state["receipts"].values():
            if receipt.get("submission_id") == submission_id:
                return receipt
        return None

    def record_receipt(self, receipt: Mapping[str, Any]) -> Dict[str, Any]:
        receipt_id = str(receipt["receipt_id"])
        existing = self.state["receipts"].get(receipt_id)
        if existing is not None:
            self.state["counters"]["duplicate_receipts"] += 1
            self._append_journal("RECEIPT_DUPLICATE_IGNORED", {
                "receipt_id": receipt_id}, commit=True)
            return {"duplicate": True, "receipt": existing}
        record = copy.deepcopy(dict(receipt))
        self.state["receipts"][receipt_id] = record
        self._append_journal("RECEIPT_VERIFIED", {
            "receipt_id": receipt_id,
            "submission_id": record.get("submission_id"),
            "artifact_sha256": record.get("artifact_sha256"),
            "platform_status": record.get("platform_status")}, commit=True)
        return {"duplicate": False, "receipt": record}

    # -- 便捷摘要 --------------------------------------------------------
    def state_summary(self) -> Dict[str, Any]:
        receipt_verified = sum(1 for receipt in self.state["receipts"].values()
                               if receipt.get("verified"))
        return {
            "run_id": self.run_id,
            "task_key": self.state["task_key"],
            "mode": self.state["mode"],
            "fixture_id": self.state["fixture_id"],
            "evidence_class": self.state["evidence_class"],
            "version": int(self.state["version"]),
            "state_digest": self.state_digest(),
            "cursor": {
                "next_event_index": self.state["cursor"]["next_event_index"],
                "frontier_order": self.state["cursor"]["frontier_order"],
                "held": self.state["cursor"].get("held"),
            },
            "stage_counts": {stage: self.count_committed(stage) for stage in STAGES
                             if self.count_committed(stage)},
            "budget": copy.deepcopy(self.state["budget"]),
            "champion_sha256": (self.state["champion"] or {}).get("sha256"),
            "previous_stable": copy.deepcopy(self.state.get("previous_stable")),
            "candidates": {cid: {"status": value.get("status"),
                                 "artifact_sha256": value.get("artifact_sha256"),
                                 "round": value.get("round")}
                           for cid, value in sorted(self.state["candidates"].items())},
            "receipts_verified": receipt_verified,
            "receipt_ids": sorted(self.state["receipts"]),
            "counters": copy.deepcopy(self.state["counters"]),
            "rounds_completed": list(self.state["rounds"].get("completed", [])),
            "journal": self.verify_journal(),
            "cursor_history": self.verify_cursor_history(),
        }


# ---------------------------------------------------------------------------
# 辅助：确定性幂等键
# ---------------------------------------------------------------------------


def idempotency_key(*parts: Any) -> str:
    return sha256_json(list(parts))


def copy_tree(source: Path, target: Path) -> None:
    """崩溃安全目录复制（先临时目录再替换）；用于回滚快照。"""

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp-{}".format(os.getpid()))
    if temp.exists():
        shutil.rmtree(temp)
    shutil.copytree(source, temp)
    if target.exists():
        shutil.rmtree(target)
    os.replace(temp, target)


__all__ = [
    "SCHEMA", "JOURNAL_SCHEMA", "VOLATILE_KEYS", "StateError", "Interrupted",
    "InterruptionController", "StateStore", "idempotency_key", "copy_tree", "utc_now",
    "canonicalize_volatile",
]


def canonicalize_volatile(node: Any) -> Any:
    """对外暴露易变字段剔除，用于“中断+重启”与“不中断”运行的可比摘要。"""

    return _canonicalize_volatile(node)
