"""SQLite 账本 + JSONL 事件轨迹（最小 Harness 的可恢复事实层）。

设计：所有业务事实先落 SQLite（短事务），同时顺序追加 events.jsonl 供人工/Qwen读取与复现；
事件轨迹提供排除时间戳/路径后的规范化摘要，用于跨运行一致性比较。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, task TEXT NOT NULL,
  created_at TEXT NOT NULL, config_json TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts(
  artifact_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, arm_id TEXT NOT NULL,
  kind TEXT NOT NULL, sha256 TEXT NOT NULL, path TEXT NOT NULL,
  created_at TEXT NOT NULL, meta_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events(
  run_id TEXT NOT NULL, event_id TEXT NOT NULL, unit_id TEXT NOT NULL,
  arrival_order INTEGER NOT NULL, role TEXT NOT NULL, arrived_at TEXT NOT NULL,
  meta_json TEXT NOT NULL, PRIMARY KEY(run_id, event_id)
);
CREATE TABLE IF NOT EXISTS seals(
  seal_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  arm_id TEXT NOT NULL, model_sha256 TEXT NOT NULL, feature_hash TEXT NOT NULL,
  sample_set_hash TEXT NOT NULL, n_samples INTEGER NOT NULL,
  sealed_at TEXT NOT NULL, path TEXT NOT NULL, meta_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback(
  run_id TEXT NOT NULL, event_id TEXT NOT NULL, released_at TEXT NOT NULL,
  label_sha256 TEXT NOT NULL, seal_ids_json TEXT NOT NULL,
  released_after_seal INTEGER NOT NULL, PRIMARY KEY(run_id, event_id)
);
CREATE TABLE IF NOT EXISTS metrics(
  metric_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
  event_id TEXT NOT NULL, arm_id TEXT NOT NULL, kind TEXT NOT NULL,
  payload_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS candidates(
  candidate_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, arm_id TEXT NOT NULL,
  produced_after_event TEXT NOT NULL, artifact_sha256 TEXT NOT NULL,
  plan_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions(
  decision_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL,
  subject TEXT NOT NULL, object_id TEXT NOT NULL, decision TEXT NOT NULL,
  reason TEXT NOT NULL, frontier_order INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS access_log(
  access_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
  api TEXT NOT NULL, subject TEXT NOT NULL, object_id TEXT NOT NULL,
  allowed INTEGER NOT NULL, code TEXT NOT NULL, reason TEXT NOT NULL,
  frontier_order INTEGER NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS arm_state(
  run_id TEXT NOT NULL, arm_id TEXT NOT NULL, champion_artifact_sha TEXT NOT NULL,
  buffer_json TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY(run_id, arm_id)
);
-- 真实漂移数据流的扩展事实表：同一账本绑定事件/样本集合/模型/反馈/提案/许可/门控/回执/生效批次
CREATE TABLE IF NOT EXISTS training_permits(
  permit_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  candidate_id TEXT NOT NULL, fit_events_json TEXT NOT NULL,
  fit_sample_count INTEGER NOT NULL, preset_json TEXT NOT NULL,
  budget_json TEXT NOT NULL, granted_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals(
  proposal_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  source TEXT NOT NULL, diagnosis_sha256 TEXT NOT NULL,
  proposal_json TEXT NOT NULL, validation_json TEXT NOT NULL,
  decision TEXT NOT NULL, reason_code TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gates(
  gate_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  candidate_id TEXT NOT NULL, kind TEXT NOT NULL,
  candidate_metrics_json TEXT NOT NULL, incumbent_metrics_json TEXT NOT NULL,
  static_metrics_json TEXT NOT NULL, support_json TEXT NOT NULL,
  decision TEXT NOT NULL, reason_code TEXT NOT NULL,
  detail_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS releases(
  release_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  candidate_id TEXT NOT NULL, artifact_sha256 TEXT NOT NULL,
  platform TEXT NOT NULL, receipt_json TEXT NOT NULL,
  verified INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS effects(
  effect_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  candidate_id TEXT NOT NULL, from_sha256 TEXT NOT NULL, to_sha256 TEXT NOT NULL,
  kind TEXT NOT NULL, effective_from_event TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitoring(
  monitor_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL,
  champion_sha256 TEXT NOT NULL, metrics_json TEXT NOT NULL,
  verdict TEXT NOT NULL, alerts_json TEXT NOT NULL,
  rollback_decision_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS budget_events(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, bucket TEXT NOT NULL,
  amount INTEGER NOT NULL, used INTEGER NOT NULL, limit_value INTEGER,
  stage TEXT NOT NULL, subject TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class EventTrace:
    path: Path
    _seq: int = 0

    def append(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._seq += 1
        record = {"seq": self._seq, "kind": kind, "at": utc_now(), "payload": payload}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record


class Ledger:
    def __init__(self, db_path: Path, trace_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.trace = EventTrace(path=trace_path)

    # -- 通用 ------------------------------------------------------------
    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        try:
            self.conn.commit()
        finally:
            self.conn.close()
            self._closed = True

    def _insert(self, sql: str, params: Iterable[Any]) -> None:
        self.conn.execute(sql, tuple(params))

    # -- run / artifact ---------------------------------------------------
    def add_run(self, run_id: str, experiment_id: str, task: str, config: Dict[str, Any]) -> None:
        self._insert("INSERT OR REPLACE INTO runs(run_id,experiment_id,task,created_at,"
                     "config_json,status) VALUES(?,?,?,?,?,?)",
                     (run_id, experiment_id, task, utc_now(),
                      json.dumps(config, ensure_ascii=False, sort_keys=True),
                      "RUNNING"))
        self.conn.commit()

    def finish_run(self, run_id: str, status: str) -> None:
        self.conn.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))
        self.conn.commit()

    def add_artifact(self, artifact_id: str, run_id: str, arm_id: str, kind: str,
                     sha256: str, path: str, meta: Dict[str, Any]) -> None:
        self._insert("INSERT INTO artifacts(artifact_id,run_id,arm_id,kind,sha256,path,"
                     "created_at,meta_json) VALUES(?,?,?,?,?,?,?,?)",
                     (artifact_id, run_id, arm_id, kind, sha256, path, utc_now(),
                      json.dumps(meta, ensure_ascii=False, sort_keys=True)))
        self.conn.commit()

    # -- arrival ----------------------------------------------------------
    def record_event(self, run_id: str, event_id: str, unit_id: str, arrival_order: int,
                     role: str, meta: Dict[str, Any]) -> None:
        self._insert("INSERT INTO events(run_id,event_id,unit_id,arrival_order,role,"
                     "arrived_at,meta_json) VALUES(?,?,?,?,?,?,?)",
                     (run_id, event_id, unit_id, arrival_order, role, utc_now(),
                      json.dumps(meta, ensure_ascii=False, sort_keys=True)))
        self.conn.commit()

    # -- seals ------------------------------------------------------------
    def add_seal(self, seal_id: str, run_id: str, event_id: str, arm_id: str,
                 model_sha256: str, feature_hash: str, sample_set_hash: str,
                 n_samples: int, path: str, meta: Dict[str, Any]) -> None:
        self._insert("INSERT INTO seals(seal_id,run_id,event_id,arm_id,model_sha256,"
                     "feature_hash,sample_set_hash,n_samples,sealed_at,path,meta_json)"
                     " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                     (seal_id, run_id, event_id, arm_id, model_sha256, feature_hash,
                      sample_set_hash, n_samples, utc_now(), path,
                      json.dumps(meta, ensure_ascii=False, sort_keys=True)))
        self.conn.commit()

    def has_seal(self, run_id: str, event_id: str) -> bool:
        row = self.conn.execute("SELECT COUNT(1) AS n FROM seals WHERE run_id=? AND event_id=?",
                                (run_id, event_id)).fetchone()
        return bool(row and row["n"])

    # -- feedback ---------------------------------------------------------
    def add_feedback(self, run_id: str, event_id: str, label_sha256: str,
                     seal_ids: Iterable[str]) -> None:
        self._insert("INSERT INTO feedback(run_id,event_id,released_at,label_sha256,"
                     "seal_ids_json,released_after_seal) VALUES(?,?,?,?,?,1)",
                     (run_id, event_id, utc_now(), label_sha256,
                      json.dumps(list(seal_ids), ensure_ascii=False)))
        self.conn.commit()

    def has_feedback(self, run_id: str, event_id: str) -> bool:
        row = self.conn.execute("SELECT COUNT(1) AS n FROM feedback WHERE run_id=? AND event_id=?",
                                (run_id, event_id)).fetchone()
        return bool(row and row["n"])

    # -- metrics / candidates / decisions / access ------------------------
    def add_metric(self, run_id: str, event_id: str, arm_id: str, kind: str,
                   payload: Dict[str, Any]) -> None:
        self._insert("INSERT INTO metrics(run_id,event_id,arm_id,kind,payload_json,created_at)"
                     " VALUES(?,?,?,?,?,?)",
                     (run_id, event_id, arm_id, kind,
                      json.dumps(payload, ensure_ascii=False, sort_keys=True), utc_now()))
        self.conn.commit()

    def add_candidate(self, candidate_id: str, run_id: str, arm_id: str,
                      produced_after_event: str, artifact_sha256: str,
                      plan: Dict[str, Any], status: str) -> None:
        self._insert("INSERT INTO candidates(candidate_id,run_id,arm_id,produced_after_event,"
                     "artifact_sha256,plan_json,status,created_at) VALUES(?,?,?,?,?,?,?,?)",
                     (candidate_id, run_id, arm_id, produced_after_event, artifact_sha256,
                      json.dumps(plan, ensure_ascii=False, sort_keys=True), status, utc_now()))
        self.conn.commit()

    def add_decision(self, decision_id: str, run_id: str, kind: str, subject: str,
                     object_id: str, decision: str, reason: str, frontier_order: int) -> None:
        self._insert("INSERT INTO decisions(decision_id,run_id,kind,subject,object_id,"
                     "decision,reason,frontier_order,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (decision_id, run_id, kind, subject, object_id, decision, reason,
                      frontier_order, utc_now()))
        self.conn.commit()

    def add_access(self, run_id: str, api: str, subject: str, object_id: str,
                   allowed: bool, code: str, reason: str, frontier_order: int) -> None:
        self._insert("INSERT INTO access_log(run_id,api,subject,object_id,allowed,code,"
                     "reason,frontier_order,at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (run_id, api, subject, object_id, 1 if allowed else 0, code, reason,
                      frontier_order, utc_now()))
        self.conn.commit()

    def set_arm_state(self, run_id: str, arm_id: str, champion_sha: str,
                      buffer: Dict[str, Any]) -> None:
        self.conn.execute("INSERT OR REPLACE INTO arm_state(run_id,arm_id,"
                          "champion_artifact_sha,buffer_json,updated_at) VALUES(?,?,?,?,?)",
                          (run_id, arm_id, champion_sha,
                           json.dumps(buffer, ensure_ascii=False, sort_keys=True), utc_now()))
        self.conn.commit()

    # -- 真实漂移数据流扩展事实 -----------------------------------------
    def add_training_permit(self, permit_id: str, run_id: str, event_id: str,
                            candidate_id: str, fit_events: Iterable[str],
                            fit_sample_count: int, preset: Dict[str, Any],
                            budget: Dict[str, Any]) -> None:
        self._insert("INSERT OR REPLACE INTO training_permits(permit_id,run_id,event_id,"
                     "candidate_id,fit_events_json,fit_sample_count,preset_json,"
                     "budget_json,granted_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (permit_id, run_id, event_id, candidate_id,
                      json.dumps(list(fit_events), ensure_ascii=False, sort_keys=True),
                      int(fit_sample_count), json.dumps(preset, ensure_ascii=False,
                                                        sort_keys=True),
                      json.dumps(budget, ensure_ascii=False, sort_keys=True), utc_now()))
        self.conn.commit()

    def add_proposal(self, proposal_id: str, run_id: str, event_id: str, source: str,
                     diagnosis_sha256: str, proposal: Dict[str, Any],
                     validation: Dict[str, Any], decision: str,
                     reason_code: str) -> None:
        self._insert("INSERT OR REPLACE INTO proposals(proposal_id,run_id,event_id,source,"
                     "diagnosis_sha256,proposal_json,validation_json,decision,reason_code,"
                     "created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                     (proposal_id, run_id, event_id, source, diagnosis_sha256,
                      json.dumps(proposal, ensure_ascii=False, sort_keys=True),
                      json.dumps(validation, ensure_ascii=False, sort_keys=True),
                      decision, reason_code, utc_now()))
        self.conn.commit()

    def add_gate(self, gate_id: str, run_id: str, event_id: str, candidate_id: str,
                 kind: str, candidate_metrics: Dict[str, Any],
                 incumbent_metrics: Dict[str, Any], static_metrics: Dict[str, Any],
                 support: Dict[str, Any], decision: str, reason_code: str,
                 detail: Dict[str, Any]) -> None:
        self._insert("INSERT OR REPLACE INTO gates(gate_id,run_id,event_id,candidate_id,"
                     "kind,candidate_metrics_json,incumbent_metrics_json,"
                     "static_metrics_json,support_json,decision,reason_code,detail_json,"
                     "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (gate_id, run_id, event_id, candidate_id, kind,
                      json.dumps(candidate_metrics, ensure_ascii=False, sort_keys=True),
                      json.dumps(incumbent_metrics, ensure_ascii=False, sort_keys=True),
                      json.dumps(static_metrics, ensure_ascii=False, sort_keys=True),
                      json.dumps(support, ensure_ascii=False, sort_keys=True),
                      decision, reason_code,
                      json.dumps(detail, ensure_ascii=False, sort_keys=True), utc_now()))
        self.conn.commit()

    def add_release(self, release_id: str, run_id: str, event_id: str,
                    candidate_id: str, artifact_sha256: str, platform: str,
                    receipt: Dict[str, Any], verified: bool) -> None:
        self._insert("INSERT OR REPLACE INTO releases(release_id,run_id,event_id,"
                     "candidate_id,artifact_sha256,platform,receipt_json,verified,"
                     "created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (release_id, run_id, event_id, candidate_id, artifact_sha256,
                      platform, json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                      1 if verified else 0, utc_now()))
        self.conn.commit()

    def add_effect(self, effect_id: str, run_id: str, event_id: str,
                   candidate_id: str, from_sha256: str, to_sha256: str,
                   kind: str, effective_from_event: str) -> None:
        self._insert("INSERT OR REPLACE INTO effects(effect_id,run_id,event_id,"
                     "candidate_id,from_sha256,to_sha256,kind,effective_from_event,"
                     "created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (effect_id, run_id, event_id, candidate_id, from_sha256,
                      to_sha256, kind, effective_from_event, utc_now()))
        self.conn.commit()

    def add_monitoring(self, monitor_id: str, run_id: str, event_id: str,
                       champion_sha256: str, metrics: Dict[str, Any], verdict: str,
                       alerts: Iterable[Dict[str, Any]],
                       rollback_decision: Dict[str, Any]) -> None:
        self._insert("INSERT OR REPLACE INTO monitoring(monitor_id,run_id,event_id,"
                     "champion_sha256,metrics_json,verdict,alerts_json,"
                     "rollback_decision_json,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                     (monitor_id, run_id, event_id, champion_sha256,
                      json.dumps(metrics, ensure_ascii=False, sort_keys=True), verdict,
                      json.dumps(list(alerts), ensure_ascii=False, sort_keys=True),
                      json.dumps(rollback_decision, ensure_ascii=False, sort_keys=True),
                      utc_now()))
        self.conn.commit()

    def add_budget_event(self, run_id: str, bucket: str, amount: int, used: int,
                         limit_value: Optional[int], stage: str,
                         subject: str) -> None:
        self._insert("INSERT INTO budget_events(run_id,bucket,amount,used,limit_value,"
                     "stage,subject,created_at) VALUES(?,?,?,?,?,?,?,?)",
                     (run_id, bucket, int(amount), int(used),
                      None if limit_value is None else int(limit_value),
                      stage, subject, utc_now()))
        self.conn.commit()

    # -- 导出 -------------------------------------------------------------
    def export_tables(self, directory: Path) -> Dict[str, str]:
        directory.mkdir(parents=True, exist_ok=True)
        wrote: Dict[str, str] = {}
        for table in ("runs", "artifacts", "events", "seals", "feedback", "metrics",
                      "candidates", "decisions", "access_log", "arm_state",
                      "training_permits", "proposals", "gates", "releases", "effects",
                      "monitoring", "budget_events"):
            rows = [dict(row) for row in self.conn.execute("SELECT * FROM {}".format(table))]
            path = directory / "{}.json".format(table)
            with path.open("w", encoding="utf-8") as handle:
                json.dump(rows, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            wrote[table] = str(path)
        return wrote


DROP_KEYS = {
    "at", "arrived_at", "sealed_at", "released_at", "created_at", "updated_at",
    "granted_at", "checked_at", "generated_at", "started_at", "finished_at",
    "path", "artifact_path", "payload_path", "seal_path", "out_dir",
    "experiment_dir", "repo_root", "data_root", "run_id", "seal_id", "grant_id",
    "decision_id", "candidate_id", "request_id", "access_id", "metric_id",
    "artifact_id", "trial_id", "python_executable", "cwd", "experiment_id",
    # 封存文件字节含 sealed_at 等易变元数据，完整性由SealRegistry运行时核验；
    # trace摘要只比较流程/判定字段，故排除文件哈希与证据哈希。
    "file_sha256", "evidence_sha256", "previous_stable_path", "stable_path",
}


def canonicalize(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: canonicalize(value) for key, value in node.items() if key not in DROP_KEYS}
    if isinstance(node, list):
        return [canonicalize(value) for value in node]
    return node


def trace_digest(trace_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = [canonicalize(record) for record in trace_records]
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    import hashlib

    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return {"trace_sha256": digest, "n_records": len(trace_records)}
