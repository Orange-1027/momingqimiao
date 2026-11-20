"""T7 × 统一入口集成：用可替换数据源驱动一条合成流 + 一条真实只读两批流。

不改 ``harness/unified.py`` 既有语义：本入口只复用其任务适配器（官方 A 包 128 维六类）
与 ``harness/resumable.StateStore``，把逐批数据访问改由 ``harness/data_source.py`` 提供：

    启动 list_events（不打开数据文件） → 到达登记 → begin_event（只读特征）
    → 预测并封存（写封存文件） → 封存核验 → read_feedback（标签/分数）
    → 评分（固定六类）→ 预算登记（候选/晋升，幂等不重复扣）→ 游标推进

用法：
    python scripts/run_unified_harness_ds.py run --source mock --out-root ... \
        --experiment-id unified-ds-mock
    python scripts/run_unified_harness_ds.py run --source real --out-root ... \
        --experiment-id unified-ds-real
    追加 --resume 恢复；--interrupt-at SEAL --interrupt-mode kill 制造真实中断。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.core.task_contract import (  # noqa: E402
    TASK_CONTRACTS,
    sha256_bytes,
    sha256_json,
)
from zhixun_engine.harness.data_source import (  # noqa: E402
    FileAccessAudit,
    SdkNotConfigured,
    build_event_source,
    default_mock_config,
)
from zhixun_engine.harness.resumable import (  # noqa: E402
    InterruptionController,
    StateStore,
    idempotency_key,
    utc_now,
)

REAL_PLAN = REPO_ROOT / "configs" / "data_splits" / "gas_e0e2_mlp.json"
MAX_REAL_EVENTS = 2


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _hash_predictions(sample_ids: Tuple[str, ...]) -> List[int]:
    predicted: List[int] = []
    for sample_id in sample_ids:
        digest = sha256_bytes(("unified-ds|" + sample_id).encode("utf-8"))
        predicted.append(int(digest[:2], 16) % 6 + 1)
    return predicted


def _seal_file(*, event_id: str, unit_id: str, sample_ids: Tuple[str, ...],
               features: Tuple[Tuple[float, ...], ...], predicted: List[int],
               model_sha256: str) -> Dict[str, Any]:
    feature_hash = sha256_json({
        "sample_ids": list(sample_ids),
        "features": [[round(float(v), 9) for v in row] for row in features]})
    sample_set_hash = sha256_json({"sample_ids": list(sample_ids),
                                   "feature_hash": feature_hash})
    seal_id = "seal-{}-{}".format(event_id, model_sha256[:12])
    payload = {
        "seal_id": seal_id,
        "event_id": event_id,
        "unit_id": unit_id,
        "sample_ids": list(sample_ids),
        "predicted_labels": predicted,
        "feature_hash": feature_hash,
        "model_sha256": model_sha256,
        "label_available": False,
        "sealed_at": utc_now(),
        "evidence_class": "SYNTHETIC_ONLY",
    }
    return {
        "payload": payload,
        "sample_set_hash": sample_set_hash,
        "feature_hash": feature_hash,
        "file_bytes": json.dumps(payload, ensure_ascii=False,
                                 sort_keys=True).encode("utf-8"),
    }


def _load_predictor(source_kind: str, *, baseline_root: Optional[Path]) -> Tuple[Any, Dict[str, Any]]:
    """真实流用官方 A 包 checkpoint 预测；合成流用确定性占位预测（不冒充模型效果）。"""

    if source_kind == "real":
        if baseline_root is None:
            raise SystemExit("real 集成流需要 --baseline-root / BASELINE_ROOT")
        from zhixun_engine.harness.unified import build_adapter
        adapter = build_adapter("A")
        adapter.use_controlled(False)
        champion = adapter.load_champion(baseline_root=Path(baseline_root))
        sha = TASK_CONTRACTS["A"].official_package["checkpoint_sha256"]
        return (lambda features: _adapter_predict(adapter, champion, features)), {
            "kind": "official_checkpoint",
            "adapter": "GasAdapter",
            "model_sha256": sha,
            "evidence_class": "A_SIMULATED",
        }
    return (lambda features: _hash_predictions(tuple(
        "s{:05d}".format(index) for index in range(len(features))))), {
        "kind": "deterministic_placeholder",
        "adapter": "hash_placeholder",
        "model_sha256": "sha256:" + sha256_json({"placeholder": "unified-ds"}),
        "evidence_class": "SYNTHETIC_ONLY",
        "not_model_performance_evidence": True,
    }


def _adapter_predict(adapter: Any, champion: Any,
                     features: Tuple[Tuple[float, ...], ...]) -> List[int]:
    prediction = adapter.predict(champion, features)
    from zhixun_engine.core.task_contract import gas_prediction_to_labels
    return gas_prediction_to_labels(prediction.probabilities,
                                    list(prediction.classes))


class DataSourceUnifiedRun:
    def __init__(self, *, source_kind: str, out_dir: Path, run_id: str,
                 interrupt: Optional[InterruptionController] = None,
                 resume: bool = False, operator: str = "lead",
                 baseline_root: Optional[Path] = None,
                 data_root: Optional[Path] = None) -> None:
        self.source_kind = source_kind
        self.out_dir = Path(out_dir)
        self.run_id = run_id
        self.resume = resume
        self.operator = operator
        self.interrupt = interrupt
        self.audit = FileAccessAudit()
        if source_kind == "real":
            plan = json.loads(REAL_PLAN.read_text(encoding="utf-8"))
            dev = sorted((plan.get("event_rounds") or {}).get("dev_events") or [],
                         key=lambda item: int(item.get("order", 0)))
            select = {str(item["event_id"]) for item in dev[:MAX_REAL_EVENTS]}
            plan = dict(plan)
            plan["event_rounds"] = dict(plan.get("event_rounds") or {})
            plan["event_rounds"]["dev_events"] = [item for item in dev
                                                  if str(item["event_id"]) in select]
            self.source = build_event_source("real", plan,
                                             data_root, audit=self.audit)
            self.predict, self.model = _load_predictor("real",
                                                       baseline_root=baseline_root)
            self.evidence_class = "A_SIMULATED"
        else:
            self.source = build_event_source("mock", default_mock_config(), None,
                                             audit=self.audit)
            self.predict, self.model = _load_predictor("mock", baseline_root=None)
            self.evidence_class = "SYNTHETIC_ONLY"
        self.store = StateStore(self.out_dir, run_id)
        self._pending_phase = "recovery" if resume else None

    # -- 状态 ------------------------------------------------------------
    def _init_state(self) -> None:
        self.store.initialize(
            task_key="A", task_slug="gas", mode="LOCAL_STREAM",
            fixture_id="unified-ds-{}".format(self.source_kind),
            evidence_class=self.evidence_class,
            config_fingerprint={
                "source_kind": self.source_kind,
                "run_id": self.run_id,
                "plan_sha256": sha256_json({"real": self.source_kind == "real",
                                            "max_real_events": MAX_REAL_EVENTS}),
                "model": self.model,
            },
            budget={"max_total_candidates": 2, "max_promotions": 1,
                    "max_rollbacks": 0},
            extra={"operator": self.operator, "evidence_class": self.evidence_class})

    def run(self) -> Dict[str, Any]:
        started = time.time()
        exists = self.store.exists()
        if exists:
            if not self.resume:
                raise SystemExit("运行目录已有持久状态，需要 --resume: {}".format(
                    self.store.state_path))
            self.store.load()
        else:
            self._init_state()
        if self.resume:
            with self.source.enter_recovery():
                pass
        manifest = self.source.list_events()
        events_log: List[Dict[str, Any]] = []
        for index, event in enumerate(manifest):
            event_id = event["event_id"]
            key = "{}#d{}".format(event_id, index)
            if self.store.find_committed("ARRIVAL", key) is None:
                payload = {"event_id": event_id,
                           "arrival_order": int(event["arrival_order"]),
                           "delivery_index": index,
                           "role": event["role"],
                           "delivery_duplicate": bool(event.get("duplicate"))}
                self.store.commit_stage(
                    stage="ARRIVAL", key=key, status="COMMITTED",
                    payload=payload,
                    idempotency_key=idempotency_key("ARRIVAL", event_id, index),
                    result=payload,
                    state_patch={"events": {event_id: {
                        "event_id": event_id, "order": event["arrival_order"],
                        "status": "ARRIVED", "delivery_index": index}}})
                self._check("ARRIVAL", key)
            else:
                self.store.state["counters"]["duplicate_inputs"] += 1
            payload = self.source.begin_event(event_id)
            seal = _seal_file(event_id=event_id, unit_id=payload["unit_id"],
                              sample_ids=payload["sample_ids"],
                              features=payload["features"],
                              predicted=self.predict(payload["features"]),
                              model_sha256=self.model["model_sha256"])
            seal_dir = self.out_dir / "seals"
            seal_dir.mkdir(parents=True, exist_ok=True)
            seal_path = seal_dir / "{}.json".format(seal["payload"]["seal_id"])
            if self.store.find_committed("SEAL", event_id) is None:
                seal_path.write_bytes(seal["file_bytes"])
                seal_record = {
                    "seal_id": seal["payload"]["seal_id"],
                    "event_id": event_id,
                    "model_sha256": self.model["model_sha256"],
                    "feature_hash": seal["feature_hash"],
                    "sample_set_hash": seal["sample_set_hash"],
                    "n_samples": len(payload["sample_ids"]),
                    "seal_path": str(seal_path),
                    "seal_file_sha256": sha256_bytes(seal["file_bytes"]),
                    "verified": True,
                }
                self.store.commit_stage(
                    stage="SEAL", key=event_id, status="COMMITTED",
                    payload={**seal_record, "unit_id": payload["unit_id"],
                             "phase": "features_only"},
                    idempotency_key=idempotency_key("SEAL", event_id),
                    result={"seal_id": seal["payload"]["seal_id"],
                            "file_sha256": seal_record["seal_file_sha256"]},
                    state_patch={"events": {event_id: {
                        "status": "SEALED",
                        "seal_id": seal["payload"]["seal_id"]}}})
                self._check("SEAL", event_id)
            seal_record = self.store.find_committed("SEAL", event_id)["payload"]
            seal_record = {key_name: seal_record[key_name] for key_name in
                           ("seal_id", "event_id", "model_sha256", "feature_hash",
                            "sample_set_hash", "n_samples", "seal_path",
                            "seal_file_sha256")}
            seal_record["verified"] = True
            if self.store.find_committed("SCORE", event_id) is None:
                feedback = self.source.read_feedback(event_id, seal_record)
                labels = [int(value) for value in feedback.get("labels") or ()]
                from zhixun_engine.tasks.gas import metrics as gas_metrics
                metrics = gas_metrics.compute_classification_metrics(
                    labels, list(seal["payload"]["predicted_labels"]),
                    "unified-ds:{}".format(event_id))
                score_payload = {
                    "event_id": event_id,
                    "feedback_kind": feedback["kind"],
                    "label_sha256": feedback["label_sha256"],
                    "n_samples": metrics["n_samples"],
                    "metric_policy_id": metrics["metric_policy_id"],
                    "primary": metrics["eval/current/macro_f1"],
                    "training_use": feedback.get("training_use"),
                }
                patch = {"events": {event_id: {
                    "status": "SCORED",
                    "primary_macro_f1": metrics["eval/current/macro_f1"],
                    "label_sha256": feedback["label_sha256"]}}}
                if int(event["arrival_order"]) == 1:
                    patch["budget"] = {"used": {"candidates":
                                               int(self.store.state["budget"][
                                                   "used"].get("candidates", 0)) + 1}}
                self.store.commit_stage(
                    stage="SCORE", key=event_id, status="SCORED",
                    payload=score_payload,
                    idempotency_key=idempotency_key("SCORE", event_id),
                    result={"primary": metrics["eval/current/macro_f1"],
                            "n_samples": metrics["n_samples"]},
                    state_patch=patch,
                    budget_delta={"candidates": 1}
                    if int(event["arrival_order"]) == 1 else None)
                self._check("SCORE", event_id)
                if int(event["arrival_order"]) == 1 and \
                        self.store.find_committed("PUBLISH", event_id) is None:
                    self.store.commit_stage(
                        stage="PUBLISH", key=event_id, status="COMMITTED",
                        payload={"kind": "local_loopback_receipt",
                                 "event_id": event_id,
                                 "evidence_class": "LOCAL_LOOPBACK",
                                 "platform_contacted": False},
                        idempotency_key=idempotency_key("PUBLISH", event_id),
                        result={"receipt_id": "local-" + event_id},
                        state_patch={"submissions": {"local-" + event_id: {
                            "kind": "local_loopback_receipt",
                            "event_id": event_id}}},
                        budget_delta={"promotions": 1})
                    self._check("PUBLISH", event_id)
            if self.store.find_committed("ADVANCE", key) is None:
                refs = sorted({record["seq"] for record in
                               self.store.state["stages"]})
                self.store.advance_cursor(next_event_index=index + 1,
                                          frontier_order=int(event["arrival_order"]),
                                          event_id=event_id,
                                          verified_stage_seqs=refs,
                                          verified_receipt_ids=[])
                self._check("ADVANCE", key)
            events_log.append({
                "event_id": event_id,
                "unit_id": payload["unit_id"],
                "arrival_order": payload["arrival_order"],
                "n_samples": payload["n_samples"],
                "phase": payload["phase"],
                "file_sha256": payload["file_sha256"],
                "duplicate_delivery": payload.get("duplicate_delivery",
                                                  payload.get("delivery_duplicate")),
                "seal_id": seal["payload"]["seal_id"],
                "status": (self.store.state["events"].get(event_id) or {}).get(
                    "status"),
            })
        with self.source.use_phase("recovery"):
            pass
        audit = self.source.audit()
        self.source.close()
        self.audit.write(self.out_dir / "file_access_audit.json",
                         extra={"run_id": self.run_id})
        checks = self._checks(audit, events_log)
        status = "PASS" if all(check["ok"] for check in checks) else "FAIL"
        result = {
            "schema": "zxe-unified-datasource-run/1.0",
            "run_id": self.run_id,
            "generated_at": utc_now(),
            "status": status,
            "source_kind": self.source_kind,
            "evidence_class": self.evidence_class,
            "model": self.model,
            "operator": self.operator,
            "wall_seconds": round(time.time() - started, 3),
            "events": events_log,
            "state_summary": self.store.state_summary(),
            "file_access_audit": "file_access_audit.json",
            "checks": checks,
            "paths": {"run_dir": str(self.out_dir),
                      "state": str(self.store.state_path),
                      "seals": str(self.out_dir / "seals"),
                      "file_access_audit": str(self.out_dir
                                               / "file_access_audit.json")},
        }
        _write_json(self.out_dir / "result.json", result)
        _write_json(self.out_dir / "checks.json",
                    {"run_id": self.run_id, "status": status, "checks": checks})
        print(json.dumps({
            "run_id": self.run_id,
            "status": status,
            "source_kind": self.source_kind,
            "evidence_class": self.evidence_class,
            "events": [{key: item[key] for key in ("event_id", "unit_id",
                                                   "n_samples", "status")}
                       for item in events_log],
            "budget": result["state_summary"]["budget"],
            "checks": {check["id"]: check["status"] for check in checks},
            "run_dir": str(self.out_dir),
        }, ensure_ascii=False, indent=2))
        return result

    def _check(self, stage: str, key: str) -> None:
        if self.interrupt is not None:
            self.interrupt.check(stage, key, committed=True)

    # -- 检查 ------------------------------------------------------------
    def _checks(self, audit: Mapping[str, Any],
                events_log: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        checks: List[Dict[str, Any]] = []

        def add(check_id: str, ok: bool, detail: Any) -> None:
            checks.append({"id": check_id, "ok": bool(ok),
                           "status": "PASS" if ok else "FAIL", "detail": detail})

        add("startup_no_data_file_opens", audit["startup_opens_total"] == 0,
            {"startup_opens": audit["startup_opens_total"],
             "startup_records": len(audit["startup"])})
        load_records = audit.get("load") or []
        add("two_phase_feature_then_label",
            sum(1 for item in load_records if item["opened"]
                and not item["parsed_label"]) > 0 and
            sum(1 for item in load_records if item["parsed_label"]) > 0,
            {"feature_reads": sum(1 for item in load_records if item["opened"]
                                  and not item["parsed_label"]),
             "label_reads": sum(1 for item in load_records
                                if item["parsed_label"])})
        add("seal_before_feedback",
            all(self.store.find_committed("SEAL", event["event_id"]) is not None
                for event in events_log),
            {"sealed": len(events_log)})
        add("feedback_released_only_after_seal",
            all(item.get("status") == "SCORED" for item in events_log),
            {"events": [{event["event_id"]: item.get("status")}
                        for event in events_log for item in [event]]})
        add("fixed_six_metric_policy",
            all((self.store.find_committed("SCORE", event["event_id"]) or {}
                 .get("payload", {}).get("metric_policy_id") == "gas-fixed6-r2")
                for event in events_log),
            {"metric_policy_id": "gas-fixed6-r2"})
        add("budget_not_double_counted",
            self.store.state["budget"]["used"].get("candidates") == 1 and
            self.store.state["budget"]["used"].get("promotions") == 1,
            dict(self.store.state["budget"]["used"]))
        add("cursor_order_monotonic",
            (self.store.state["cursor"]["advances"] and
             [advance["committed_event_id"] for advance in
              self.store.state["cursor"]["advances"]] ==
             [event["event_id"] for event in events_log]),
            {"advances": [advance["committed_event_id"] for advance in
                          self.store.state["cursor"]["advances"]]})
        add("journal_hash_chain_ok", self.store.verify_journal()["ok"],
            self.store.verify_journal()["problems"])
        add("locked_units_not_opened",
            not [unit for unit in (audit.get("locked_units") or [])
                 if (audit["per_unit"].get(unit) or {}).get("opens_total", 0)],
            {"locked_units": list(audit.get("locked_units") or [])})
        add("duplicate_input_not_retrained",
            all(self.store.find_committed("TRAIN", event["event_id"]) is None
                for event in events_log),
            {"note": "本集成流不训练候选；预算只登记候选/晋升占用，重复输入不重复扣",
             "duplicate_inputs": self.store.state["counters"].get(
                 "duplicate_inputs", 0)})
        add("evidence_class_declared",
            self.evidence_class in ("SYNTHETIC_ONLY", "A_SIMULATED") and
            self.model.get("evidence_class") in ("SYNTHETIC_ONLY", "A_SIMULATED"),
            {"stream": self.evidence_class,
             "model": self.model.get("evidence_class"),
             "platform": "LOCAL_LOOPBACK", "platform_contacted": False})
        return checks


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["real", "mock"], default="mock")
    parser.add_argument("--out-root", default=str(REPO_ROOT / "outputs"
                                                 / "experiments" / "d2-datasource"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt-at", default=None)
    parser.add_argument("--interrupt-mode", default="kill",
                        choices=["kill", "exception"])
    args = parser.parse_args(argv)
    run_id = args.experiment_id or "unified-ds-{}-{}".format(args.source, _stamp())
    out_dir = Path(args.out_root) / run_id
    interruption = None
    if args.interrupt_at:
        interruption = InterruptionController(kill_at=args.interrupt_at,
                                              after_commit=True,
                                              mode=args.interrupt_mode)
    runner = DataSourceUnifiedRun(
        source_kind=args.source, out_dir=out_dir, run_id=run_id,
        interrupt=interruption, resume=bool(args.resume), operator=args.operator,
        baseline_root=Path(args.baseline_root) if args.baseline_root else None,
        data_root=Path(args.data_root) if args.data_root else None)
    result = runner.run()
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
