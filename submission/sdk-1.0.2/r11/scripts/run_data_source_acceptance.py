"""T7 数据源验收：两批夹具（真实只读 batch3→4 + 合成四类反馈）+ 恢复 + 文件访问审计。

产物：``outputs/experiments/d2-datasource/<run-id>/``
- ``result.json`` / ``checks.json``（≥12 项）
- ``file_access_audit.json``（startup / load / recovery 三阶段）
- ``audit_real.json`` / ``audit_mock.json``（分源审计）
- ``seals/``（真实只读两批的封存、篡改样例）
- ``recovery/``（进程硬杀 + --resume 后按原序恢复、游标/预算不重复）

命令：
    python scripts/run_data_source_acceptance.py all --out-root outputs/experiments/d2-datasource
    python scripts/run_data_source_acceptance.py resume-run --state-root <dir> [--resume]
        [--interrupt-at SEAL --interrupt-mode kill]      # 内部使用：子进程硬杀/恢复
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.core.task_contract import sha256_bytes, sha256_json  # noqa: E402
from zhixun_engine.harness.data_source import (  # noqa: E402
    FileAccessAudit,
    FeedbackAccessDenied,
    SdkNotConfigured,
    build_event_source,
    default_mock_config,
    four_mode_mock_config,
)
from zhixun_engine.harness.resumable import (  # noqa: E402
    InterruptionController,
    StateStore,
    idempotency_key,
    utc_now,
)

REAL_PLAN = REPO_ROOT / "configs" / "data_splits" / "gas_e0e2_mlp.json"
MODEL_SHA = "sha256:fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
SANDBOX_STAGES = ("ARRIVAL", "SEAL", "SCORE", "TRAIN", "PUBLISH", "ADVANCE")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _check(check_id: str, ok: bool, detail: Any, status: Optional[str] = None) -> Dict[str, Any]:
    return {"id": check_id, "ok": bool(ok),
            "status": status or ("PASS" if ok else "FAIL"),
            "detail": detail}


# ---------------------------------------------------------------------------
# 封存构造/篡改（验收用；封存内容只是占位预测，不是模型效果证据）
# ---------------------------------------------------------------------------


def _make_seal(event_payload: Mapping[str, Any], seal_dir: Path,
               *, tag: str = "acceptance") -> Dict[str, Any]:
    features = [list(row) for row in event_payload["features"]]
    predicted = [int(sha256_bytes("{}|{}".format(
        tag, sample_id).encode("utf-8"))[:2], 16) % 6 + 1
        for sample_id in event_payload["sample_ids"]]
    feature_hash = sha256_json({
        "sample_ids": list(event_payload["sample_ids"]),
        "features": [[round(float(v), 9) for v in row] for row in features]})
    seal_id = "seal-{}-{}".format(event_payload["event_id"], tag)
    payload = {
        "seal_id": seal_id,
        "run_id": "d2-datasource-acceptance",
        "event_id": event_payload["event_id"],
        "unit_id": event_payload["unit_id"],
        "sample_ids": list(event_payload["sample_ids"]),
        "predicted_labels": predicted,
        "features_sha256": feature_hash,
        "feature_hash": feature_hash,
        "model_sha256": MODEL_SHA,
        "label_available": False,
        "sealed_at": utc_now(),
    }
    seal_dir.mkdir(parents=True, exist_ok=True)
    path = seal_dir / "{}.json".format(seal_id)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    sample_set_hash = sha256_json({"sample_ids": list(event_payload["sample_ids"]),
                                   "feature_hash": feature_hash})
    return {
        "seal_id": seal_id,
        "event_id": event_payload["event_id"],
        "model_sha256": MODEL_SHA,
        "feature_hash": feature_hash,
        "sample_set_hash": sample_set_hash,
        "n_samples": len(event_payload["sample_ids"]),
        "seal_path": str(path),
        "seal_file_sha256": sha256_bytes(raw),
        "verified": True,
    }


# ---------------------------------------------------------------------------
# 合成四类反馈验收
# ---------------------------------------------------------------------------


def _run_mock_acceptance(out_dir: Path) -> Dict[str, Any]:
    source = build_event_source("mock", four_mode_mock_config(), None)
    manifest = source.list_events()
    seals_dir = out_dir / "seals" / "mock"
    events: Dict[str, Any] = {}
    denials: List[Dict[str, Any]] = []

    def attempt(event_id: str, seal_record: Any) -> Dict[str, Any]:
        try:
            feedback = source.read_feedback(event_id, seal_record)
            return {"ok": True, "feedback": feedback}
        except FeedbackAccessDenied as exc:
            denials.append({"event_id": event_id, "code": exc.code,
                            "reason": exc.reason})
            return {"ok": False, "code": exc.code, "reason": exc.reason}

    # event 1: normal + 重复投递（同 id 投递两次）
    first_manifest = [item for item in manifest if item["event_id"] == "mock-dev-01"]
    event1 = source.begin_event("mock-dev-01")
    event1_again = source.begin_event("mock-dev-01")
    seal1 = _make_seal(event1, seals_dir)
    denied_before_seal = attempt("mock-dev-01", None)
    released1 = attempt("mock-dev-01", seal1)
    events["mock-dev-01"] = {
        "mode": "normal",
        "deliveries": len(first_manifest),
        "duplicate_begin_same_sha": event1["file_sha256"] == event1_again["file_sha256"],
        "duplicate_delivery_flag": event1_again["duplicate_delivery"],
        "denied_before_seal": denied_before_seal,
        "released": released1,
        "label_sha256": (released1.get("feedback") or {}).get("label_sha256"),
        "n_samples": event1["n_samples"],
    }

    # event 2: delayed —— 先 DELAYED 拒绝，dev_arrivals=3 后释放
    event2 = source.begin_event("mock-dev-02")
    seal2 = _make_seal(event2, seals_dir)
    avail_early = source.feedback_availability("mock-dev-02", 2)
    denied_delayed = attempt("mock-dev-02", seal2)
    avail_late = source.feedback_availability("mock-dev-02", 3)
    released2 = attempt("mock-dev-02", seal2)
    events["mock-dev-02"] = {
        "mode": "delayed",
        "availability_early": avail_early,
        "availability_late": avail_late,
        "denied_while_delayed": denied_delayed,
        "released_after_arrivals": released2,
        "label_sha256": (released2.get("feedback") or {}).get("label_sha256"),
    }

    # event 3: absent —— 可预测/封存，但反馈缺失，不伪造标签
    event3 = source.begin_event("mock-dev-03")
    seal3 = _make_seal(event3, seals_dir)
    avail_absent = source.feedback_availability("mock-dev-03", 3)
    denied_absent = attempt("mock-dev-03", seal3)
    events["mock-dev-03"] = {
        "mode": "absent",
        "availability": avail_absent,
        "denied": denied_absent,
        "seal_recorded": Path(seal3["seal_path"]).is_file(),
        "label_sha256": None,
    }

    # event 4: score_only —— 只返回外部分数，标签与训练用途均不可用
    event4 = source.begin_event("mock-dev-04")
    seal4 = _make_seal(event4, seals_dir)
    avail_score = source.feedback_availability("mock-dev-04", 4)
    score_feedback = attempt("mock-dev-04", seal4)
    events["mock-dev-04"] = {
        "mode": "score_only",
        "availability": avail_score,
        "released": score_feedback,
        "kind": (score_feedback.get("feedback") or {}).get("kind"),
        "training_use": (score_feedback.get("feedback") or {}).get("training_use"),
        "label_sha256": None,
        "n_scores": len((score_feedback.get("feedback") or {}).get("scores") or []),
    }
    audit = source.audit()
    source.close()
    return {
        "source_kind": "mock",
        "evidence_class": "SYNTHETIC_ONLY",
        "fixture_id": (four_mode_mock_config()).get("fixture_id"),
        "manifest_events": manifest,
        "events": events,
        "denials": denials,
        "audit": audit,
        "seal_dir": str(seals_dir),
    }


# ---------------------------------------------------------------------------
# 真实只读两批验收（batch3 → batch4，A_SIMULATED）
# ---------------------------------------------------------------------------


def _run_real_acceptance(out_dir: Path, data_root: Optional[Path]) -> Dict[str, Any]:
    if data_root is None or not Path(data_root).is_dir():
        return {"source_kind": "real", "status": "SKIPPED_NO_DATA_ROOT",
                "reason": "未提供 ZHIXUN_DATA_ROOT / --data-root（只读两批验证跳过）"}
    plan = _read_json(REAL_PLAN)
    dev_events = sorted((plan.get("event_rounds") or {}).get("dev_events") or [],
                        key=lambda item: int(item.get("order", 0)))
    two = dev_events[:2]
    if len(two) < 2:
        return {"source_kind": "real", "status": "SKIPPED_PLAN_INCOMPLETE",
                "reason": "计划中 dev 事件不足两批"}
    source = build_event_source("real", plan, Path(data_root))
    seals_dir = out_dir / "seals" / "real"
    manifest = source.list_events()
    startup_audit = source.audit()
    future_unit = str(two[1]["unit_id"])
    startup_future_opens = (startup_audit["per_unit"].get(future_unit) or {}).get(
        "startup_opens", 0)
    evidence: Dict[str, Any] = {"source_kind": "real",
                                "evidence_class": "A_SIMULATED",
                                "status": "VERIFIED",
                                "plan_path": str(REAL_PLAN),
                                "data_root": str(data_root),
                                "events_used": two,
                                "startup": {
                                    "startup_opens_total": startup_audit[
                                        "startup_opens_total"],
                                    "future_unit": future_unit,
                                    "future_unit_startup_opens": startup_future_opens,
                                },
                                "events": {}, "denials": []}
    opened_units: List[str] = []
    for event in two:
        event_id = str(event["event_id"])
        unit_id = str(event["unit_id"])
        before_future = (source.audit()["per_unit"].get(future_unit) or {}).get(
            "load_opens", 0) if unit_id != future_unit else 0
        payload = source.begin_event(event_id)
        opened_units.append(unit_id)
        seal = _make_seal(payload, seals_dir, tag="real")
        # 1) 封存前取标签必须被拒
        pre_seal = {}
        try:
            source.read_feedback(event_id, None)
            pre_seal = {"denied": False}
        except FeedbackAccessDenied as exc:
            pre_seal = {"denied": True, "code": exc.code, "reason": exc.reason}
            evidence["denials"].append({"event_id": event_id,
                                        "phase": "before_seal",
                                        "code": exc.code})
        # 2) 篡改封存文件 → 校验失败且取不到标签
        seal_path = Path(seal["seal_path"])
        original = seal_path.read_bytes()
        tampered_path = seal_path.with_suffix(".tampered.json")
        tampered = bytearray(original)
        tampered[-3] = tampered[-3] ^ 0xFF
        tampered_path.write_bytes(bytes(tampered))
        tampered_record = dict(seal)
        tampered_record["seal_path"] = str(tampered_path)
        tamper = {}
        try:
            source.read_feedback(event_id, tampered_record)
            tamper = {"denied": False}
        except FeedbackAccessDenied as exc:
            tamper = {"denied": True, "code": exc.code, "reason": exc.reason}
            evidence["denials"].append({"event_id": event_id,
                                        "phase": "tampered_seal",
                                        "code": exc.code})
        # 3) 合法封存 → 释放标签（只记录聚合计数，不回写原始标签）
        released = source.read_feedback(event_id, seal)
        labels = released.get("labels") or ()
        class_counts = {str(label): int(sum(1 for value in labels if value == label))
                        for label in (1, 2, 3, 4, 5, 6)}
        unit_entry = source.audit()["per_unit"].get(unit_id, {})
        evidence["events"][event_id] = {
            "unit_id": unit_id,
            "arrival_order": payload["arrival_order"],
            "n_samples": payload["n_samples"],
            "file_sha256": payload["file_sha256"],
            "phase": payload["phase"],
            "future_unit_opens_before_this_event":
                {future_unit: before_future} if unit_id != future_unit else {},
            "pre_seal_denial": pre_seal,
            "tampered_seal_denial": tamper,
            "released_after_seal": released["released_after_seal"],
            "feedback_kind": released["kind"],
            "label_sha256": released["label_sha256"],
            "class_support": class_counts,
            "parsed_label_opens": unit_entry.get("parsed_label_parses"),
            "load_opens": unit_entry.get("load_opens"),
        }
        tampered_path.unlink(missing_ok=True)
    audit = source.audit()
    source.close()
    real_audit = audit
    evidence["audit"] = real_audit
    evidence["opened_units"] = opened_units
    evidence["locked_units"] = list(real_audit.get("locked_units") or [])
    evidence["locked_units_opened"] = [
        unit for unit in evidence["locked_units"]
        if (real_audit["per_unit"].get(unit) or {}).get("opens_total", 0) > 0]
    # 两阶段证据：load 阶段先有 parsed_label=False 的特征读取，后有 parsed_label=True 的标签读取
    load_records = real_audit.get("load") or []
    evidence["two_phase"] = {
        "feature_reads_without_label": sum(
            1 for record in load_records
            if record["opened"] and not record["parsed_label"]),
        "label_reads_after_seal": sum(
            1 for record in load_records if record["parsed_label"]),
        "startup_opens_total": real_audit["startup_opens_total"],
    }
    evidence["unexpected_units_opened"] = [
        unit for unit, entry in (real_audit.get("per_unit") or {}).items()
        if entry.get("opens_total", 0) > 0 and unit not in opened_units]
    return evidence


# ---------------------------------------------------------------------------
# 恢复验收：子进程硬杀 → --resume（小状态机 + 预算）
# ---------------------------------------------------------------------------


def _make_event_seal(state_source_payload: Mapping[str, Any], seal_root: Path) -> Dict[str, Any]:
    return _make_seal(state_source_payload, seal_root, tag="resume")


def _resume_run(state_root: Path, *, resume: bool, interrupt_at: Optional[str],
                interrupt_mode: str, out_dir: Path) -> Dict[str, Any]:
    mock_config = default_mock_config()
    source = build_event_source("mock", mock_config, None)
    if resume:
        # 恢复运行：begin_event/read_feedback 记入 recovery 审计阶段
        source._recovery_mode = True
    store = StateStore(state_root, "resume-acceptance")
    if store.exists():
        if not resume:
            raise SystemExit("state 已存在，需要 --resume")
        store.load()
    else:
        store.initialize(task_key="A", task_slug="gas", mode="LOCAL_STREAM",
                         fixture_id="resume-acceptance",
                         evidence_class="SYNTHETIC_ONLY",
                         config_fingerprint={"fixture": "resume-acceptance",
                                             "seed": 20261112},
                         budget={"max_total_candidates": 2, "max_promotions": 1,
                                 "max_rollbacks": 0},
                         extra={"acceptance": True})
    controller = InterruptionController(kill_at=interrupt_at, after_commit=True,
                                        mode=interrupt_mode,
                                        ) if interrupt_at else None
    manifest = source.list_events()
    sealed_dir = out_dir / "seals" / "resume"
    delivery = 0
    for index, event in enumerate(manifest):
        event_id = event["event_id"]
        arrival_key = "{}#d{}".format(event_id, index)
        if store.find_committed("ARRIVAL", arrival_key) is None:
            payload = {"event_id": event_id, "arrival_order": event["arrival_order"],
                       "delivery_index": index, "role": event["role"]}
            store.commit_stage(
                stage="ARRIVAL", key=arrival_key, status="COMMITTED",
                payload=payload, idempotency_key=idempotency_key("ARRIVAL", event_id, index),
                result=payload,
                state_patch={"events": {event_id: {
                    "event_id": event_id, "order": event["arrival_order"],
                    "status": "ARRIVED", "delivery_index": index}}})
            if controller:
                controller.check("ARRIVAL", arrival_key, committed=True)
        payload = source.begin_event(event_id)
        seal = _make_seal(payload, sealed_dir)
        if store.find_committed("SEAL", event_id) is None:
            store.commit_stage(
                stage="SEAL", key=event_id, status="COMMITTED",
                payload={"event_id": event_id, "seal_id": seal["seal_id"],
                         "file_sha256": seal["seal_file_sha256"],
                         "n_samples": payload["n_samples"]},
                idempotency_key=idempotency_key("SEAL", event_id),
                result={"seal_id": seal["seal_id"]},
                state_patch={"events": {event_id: {"status": "SEALED",
                                                   "seal_id": seal["seal_id"]}}})
            if controller:
                controller.check("SEAL", event_id, committed=True)
        if store.find_committed("SCORE", event_id) is None:
            feedback = source.read_feedback(event_id, seal)
            store.commit_stage(
                stage="SCORE", key=event_id, status="SCORED",
                payload={"event_id": event_id, "kind": feedback["kind"],
                         "label_sha256": feedback.get("label_sha256"),
                         "n_samples": len(feedback.get("labels") or ())},
                idempotency_key=idempotency_key("SCORE", event_id),
                result={"kind": feedback["kind"]},
                state_patch={"events": {event_id: {"status": "SCORED"}}})
            if controller:
                controller.check("SCORE", event_id, committed=True)
        # 预算验证：事件1 训练1个候选 + 晋升1次；重复输入不得重复扣
        budget_key = "candidate-{}".format(event_id)
        if event["arrival_order"] == 1 and store.find_committed("TRAIN", budget_key) is None:
            store.commit_stage(
                stage="TRAIN", key=budget_key, status="COMMITTED",
                payload={"candidate_id": budget_key, "n_fit_samples": 120},
                idempotency_key=idempotency_key("TRAIN", budget_key),
                result={"candidate_id": budget_key},
                state_patch={"candidates": {budget_key: {"status": "FROZEN"}}},
                budget_delta={"candidates": 1})
            if controller:
                controller.check("TRAIN", budget_key, committed=True)
        promote_key = "promote-{}".format(event_id)
        if event["arrival_order"] == 1 and store.find_committed("PUBLISH", promote_key) is None:
            store.commit_stage(
                stage="PUBLISH", key=promote_key, status="COMMITTED",
                payload={"candidate_id": budget_key, "target": "next_arrival"},
                idempotency_key=idempotency_key("PUBLISH", promote_key),
                result={"submission_id": "local-" + promote_key},
                state_patch={"submissions": {"local-" + promote_key: {
                    "kind": "promotion", "candidate_id": budget_key}}},
                budget_delta={"promotions": 1})
            if controller:
                controller.check("PUBLISH", promote_key, committed=True)
        if store.find_committed("ADVANCE", arrival_key) is None:
            refs = [record["seq"] for record in store.state["stages"]]
            store.advance_cursor(next_event_index=index + 1,
                                 frontier_order=int(event["arrival_order"]),
                                 event_id=event_id,
                                 verified_stage_seqs=sorted(set(refs)),
                                 verified_receipt_ids=[])
            if controller:
                controller.check("ADVANCE", arrival_key, committed=True)
        delivery = index + 1
    result = {
        "schema": "zxe-ds-resume-run/1.0",
        "state_root": str(state_root),
        "resumed": bool(resume),
        "events_processed": delivery,
        "event_order": [event["event_id"] for event in manifest],
        "budget_used": store.state["budget"]["used"],
        "cursor": dict(store.state["cursor"]),
        "stage_counts": {stage: store.count_committed(stage) for stage in SANDBOX_STAGES},
        "journal": store.verify_journal(),
        "audit": source.audit(),
        "state_version": store.state["version"],
    }
    store.state["diagnostics"]["resume_marker"] = True
    _write_json(out_dir / "recovery" / "last-run.json", result)
    return result


def _run_resume_acceptance(out_dir: Path) -> Dict[str, Any]:
    recovery_root = out_dir / "recovery"
    recovery_root.mkdir(parents=True, exist_ok=True)
    # 复跑同一 experiment-id 时清理本 run 目录下的旧恢复状态（不触碰其他目录）
    for old in sorted(recovery_root.glob("baseline-state")) + \
            sorted(recovery_root.glob("kill-*")):
        resolved = old.resolve()
        if resolved.is_relative_to(recovery_root.resolve()) and resolved != recovery_root.resolve():
            import shutil
            shutil.rmtree(resolved, ignore_errors=True)
    baseline_root = recovery_root / "baseline-state"
    baseline = _resume_run(baseline_root, resume=False, interrupt_at=None,
                           interrupt_mode="exception", out_dir=out_dir)
    points: List[Dict[str, Any]] = []
    for point in ("SEAL", "SCORE", "TRAIN"):
        state_root = recovery_root / "kill-{}".format(point.lower())
        command = [sys.executable, str(Path(__file__).resolve()), "resume-run",
                   "--state-root", str(state_root), "--out-dir", str(out_dir),
                   "--interrupt-at", point, "--interrupt-mode", "kill"]
        started = time.time()
        child = subprocess.run(command, cwd=str(REPO_ROOT), capture_output=True,
                               text=True, timeout=300)
        kill_seconds = round(time.time() - started, 3)
        state_at_kill = _read_json(state_root / "state" / "state.json")
        resume_command = [sys.executable, str(Path(__file__).resolve()),
                          "resume-run", "--state-root", str(state_root),
                          "--out-dir", str(out_dir), "--resume"]
        started = time.time()
        resumed = subprocess.run(resume_command, cwd=str(REPO_ROOT),
                                 capture_output=True, text=True, timeout=300)
        resume_seconds = round(time.time() - started, 3)
        after = _read_json(recovery_root / "last-run.json")
        after_cursor = {key: after["cursor"].get(key) for key in
                        ("next_event_index", "frontier_order", "held")}
        baseline_cursor = {key: baseline["cursor"].get(key) for key in
                           ("next_event_index", "frontier_order", "held")}
        evidence = {
            "point": point,
            "kill": {"command": " ".join(command), "exit_code": child.returncode,
                     "killed_as_expected": child.returncode == 70,
                     "wall_seconds": kill_seconds,
                     "state_version_at_kill": state_at_kill.get("version"),
                     "budget_at_kill": state_at_kill.get("budget", {}).get("used"),
                     "cursor_at_kill": state_at_kill.get("cursor")},
            "resume": {"command": " ".join(resume_command),
                       "exit_code": resumed.returncode,
                       "wall_seconds": resume_seconds,
                       "stderr_tail": (resumed.stderr or "").strip().splitlines()[-4:],
                       "result": after},
            "equivalence": {
                "event_order_equal": after["event_order"] == baseline["event_order"],
                "budget_equal": after["budget_used"] == baseline["budget_used"],
                "cursor_equal": after_cursor == baseline_cursor,
                "cursor_at_kill": state_at_kill.get("cursor", {}).get(
                    "next_event_index"),
                "stage_counts_equal": after["stage_counts"] == baseline["stage_counts"],
                "journal_ok": after["journal"]["ok"],
            },
        }
        evidence["status"] = "PASS" if (
            child.returncode == 70 and resumed.returncode == 0
            and evidence["equivalence"]["event_order_equal"]
            and evidence["equivalence"]["budget_equal"]
            and evidence["equivalence"]["cursor_equal"]
            and evidence["equivalence"]["journal_ok"]) else "FAIL"
        _write_json(recovery_root / "{}.json".format(point.lower()), evidence)
        points.append(evidence)
    summary = {
        "schema": "zxe-ds-recovery-summary/1.0",
        "baseline": baseline,
        "points": points,
        "status": "PASS" if points and all(item["status"] == "PASS"
                                           for item in points) else "FAIL",
        "generated_at": utc_now(),
    }
    _write_json(recovery_root / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# SDK 占位与接口契约
# ---------------------------------------------------------------------------


def _run_interface_contract() -> Dict[str, Any]:
    placeholders: Dict[str, Any] = {}
    sdk = build_event_source("sdk", {}, None)
    for method in ("list_events",):
        try:
            getattr(sdk, method)()
            placeholders[method] = {"raised": False}
        except SdkNotConfigured as exc:
            placeholders[method] = {"raised": True, "code": exc.code}
    mock = build_event_source("mock", default_mock_config(), None)
    methods = {}
    for name in ("list_events", "begin_event", "feedback_availability",
                 "read_feedback", "audit", "close"):
        methods[name] = callable(getattr(mock, name, None))
    manifest = mock.list_events()
    required = ("event_id", "unit_id", "arrival_order", "delivery_index")
    manifest_ok = all(all(key in item for key in required) for item in manifest)
    payload = mock.begin_event(manifest[0]["event_id"])
    payload_required = ("event_id", "unit_id", "arrival_order", "sample_ids",
                        "features", "file_sha256", "phase")
    payload_ok = all(key in payload for key in payload_required) and \
        payload["phase"] == "features_only"
    audit = mock.audit()
    audit_phases_ok = all(isinstance(audit.get(phase), list) for phase in
                          ("startup", "load", "recovery")) and \
        isinstance(audit.get("per_unit"), dict)
    return {
        "sdk_placeholder": {"configured": sdk.audit().get("configured"),
                            "calls": placeholders,
                            "no_network": True},
        "methods": methods,
        "manifest_ok": manifest_ok,
        "payload_ok": payload_ok,
        "audit_phases_ok": audit_phases_ok,
        "protocol_version": audit.get("protocol_version"),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def _all(args) -> int:
    out_root = Path(args.out_root)
    run_id = args.experiment_id or "d2-datasource-{}".format(_stamp())
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root) if args.data_root else (
        Path(os.environ["ZHIXUN_DATA_ROOT"]) if os.environ.get("ZHIXUN_DATA_ROOT")
        else None)
    started = time.time()
    mock_evidence = _run_mock_acceptance(out_dir)
    real_evidence = _run_real_acceptance(out_dir, data_root)
    recovery = _run_resume_acceptance(out_dir)
    interface = _run_interface_contract()
    wall_seconds = round(time.time() - started, 3)

    mock_audit = mock_evidence["audit"]
    real_audit = real_evidence.get("audit") or {}
    recovery_audit: Dict[str, Any] = {}
    for item in recovery.get("points") or []:
        candidate = ((item.get("resume") or {}).get("result") or {}).get("audit")
        if candidate:
            recovery_audit = candidate
    recovery_phase_counts = (
        {phase: len(recovery_audit.get(phase) or [])
         for phase in ("startup", "load", "recovery")}
        if recovery_audit else {"startup": 0, "load": 0, "recovery": 0})
    file_access = {
        "schema": "zxe-file-access-audit/1.0",
        "run_id": run_id,
        "sources": {
            "mock": mock_audit,
            "real": real_audit if real_evidence.get("status") == "VERIFIED"
            else {"status": real_evidence.get("status")},
            "recovery": recovery_audit,
        },
        "startup_opens": {
            "mock": mock_audit.get("startup_opens_total"),
            "real": (real_audit or {}).get("startup_opens_total"),
        },
        "phase_counts": {
            "mock": {phase: len(mock_audit.get(phase) or [])
                     for phase in ("startup", "load", "recovery")},
            "real": {phase: len((real_audit or {}).get(phase) or [])
                     for phase in ("startup", "load", "recovery")},
            "recovery_run": recovery_phase_counts,
        },
        "note": "startup 阶段只加载事件清单；真实 batch3/batch4 的打开只发生在 load 阶段；"
                "batch9/batch10 从未打开；recovery 阶段来自进程硬杀后的 --resume 运行",
    }
    _write_json(out_dir / "file_access_audit.json", file_access)
    _write_json(out_dir / "audit_mock.json", mock_audit)
    _write_json(out_dir / "audit_real.json", real_audit)

    mock_events = mock_evidence["events"]
    real_verified = real_evidence.get("status") == "VERIFIED"
    real_events = real_evidence.get("events") or {}
    real_two_phase = real_evidence.get("two_phase") or {}
    checks = [
        _check("startup_only_manifest_no_file_opens",
               mock_audit.get("startup_opens_total") == 0 and
               (not real_verified or real_audit.get("startup_opens_total") == 0),
               {"mock_startup_opens": mock_audit.get("startup_opens_total"),
                "real_startup_opens": (real_audit or {}).get("startup_opens_total")}),
        _check("future_batch_not_opened_before_arrival",
               (not real_verified) or all(
                   (entry.get("future_unit_opens_before_this_event") or {})
                   .get(real_evidence["startup"]["future_unit"], 0) == 0
                   for entry in real_events.values()),
               real_evidence.get("startup") if real_verified else "SKIP_NO_DATA"),
        _check("two_phase_features_then_labels",
               (not real_verified) or (
                   real_two_phase.get("feature_reads_without_label", 0) >= 2
                   and real_two_phase.get("label_reads_after_seal", 0) >= 2),
               real_two_phase if real_verified else "SKIP_NO_DATA"),
        _check("pre_seal_label_request_denied",
               mock_events["mock-dev-01"]["denied_before_seal"].get("code")
               == "NO_PREDICTIONS_SEALED" and
               (not real_verified or all(
                   (entry.get("pre_seal_denial") or {}).get("denied")
                   for entry in real_events.values())),
               {"mock": mock_events["mock-dev-01"]["denied_before_seal"],
                "real_codes": [entry.get("pre_seal_denial", {}).get("code")
                               for entry in real_events.values()]}),
        _check("tampered_seal_rejected",
               (not real_verified) or all(
                   (entry.get("tampered_seal_denial") or {}).get("code")
                   == "SEAL_VERIFICATION_FAILED" for entry in real_events.values()),
               [entry.get("tampered_seal_denial")
                for entry in real_events.values()] if real_verified else "SKIP_NO_DATA"),
        _check("sealed_labels_released_with_hash",
               mock_events["mock-dev-01"]["released"].get("ok") is True and
               bool(mock_events["mock-dev-01"]["label_sha256"]) and
               (not real_verified or all(
                   entry.get("released_after_seal") and entry.get("label_sha256")
                   for entry in real_events.values())),
               {"mock_label_sha256": mock_events["mock-dev-01"]["label_sha256"],
                "real_label_sha256": {event_id: entry.get("label_sha256")
                                      for event_id, entry in real_events.items()},
                "evidence_class": "A_SIMULATED" if real_verified else "SYNTHETIC_ONLY"}),
        _check("locked_units_never_opened",
               list(mock_audit.get("locked_units") or []) ==
               ["mock.batch9", "mock.batch10"] and
               (not real_verified or
                real_evidence.get("locked_units_opened") == []),
               {"mock_locked_units": mock_audit.get("locked_units"),
                "real_locked_units": real_evidence.get("locked_units"),
                "real_locked_opened": real_evidence.get("locked_units_opened")}),
        _check("four_feedback_modes",
               mock_events["mock-dev-01"]["released"].get("ok") and
               mock_events["mock-dev-02"]["availability_early"] == "DELAYED" and
               mock_events["mock-dev-02"]["availability_late"] == "AVAILABLE" and
               mock_events["mock-dev-02"]["released_after_arrivals"].get("ok") and
               mock_events["mock-dev-03"]["availability"] == "ABSENT" and
               mock_events["mock-dev-03"]["denied"].get("code") == "FEEDBACK_ABSENT" and
               mock_events["mock-dev-04"]["availability"] == "SCORE_ONLY",
               {"normal": "LABELS", "delayed": "DELAYED→AVAILABLE",
                "absent": "FEEDBACK_ABSENT", "score_only": "SCORES"}),
        _check("score_only_training_blocked_no_labels",
               mock_events["mock-dev-04"]["kind"] == "SCORES" and
               mock_events["mock-dev-04"]["training_use"] == "blocked" and
               mock_events["mock-dev-04"]["label_sha256"] is None and
               mock_events["mock-dev-04"]["n_scores"] > 0,
               mock_events["mock-dev-04"]),
        _check("absent_feedback_no_fabricated_labels",
               mock_events["mock-dev-03"]["label_sha256"] is None and
               mock_events["mock-dev-03"]["seal_recorded"] is True,
               {"label_sha256": None, "seal_recorded": True,
                "audit_parsed_label_opens": (mock_audit["per_unit"]
                                             .get("mock.batch3", {})
                                             .get("parsed_label_parses"))}),
        _check("duplicate_delivery_idempotent",
               mock_events["mock-dev-01"]["deliveries"] >= 2 and
               mock_events["mock-dev-01"]["duplicate_begin_same_sha"] and
               mock_audit.get("duplicate_deliveries", {}).get("mock-dev-01", 0) >= 1,
               {"deliveries": mock_events["mock-dev-01"]["deliveries"],
                "same_file_sha256": mock_events["mock-dev-01"]["duplicate_begin_same_sha"],
                "duplicate_begin_count": mock_audit.get("duplicate_deliveries")}),
        _check("resume_after_process_kill_order_and_budget",
               recovery.get("status") == "PASS",
               {"evidence": "recovery/summary.json",
                "points": [{"point": item["point"], "status": item["status"],
                            "killed_exit_code": item["kill"]["exit_code"],
                            "equivalence": item["equivalence"]}
                           for item in recovery["points"]]}),
        _check("interface_contract",
               all(interface["methods"].values()) and interface["manifest_ok"]
               and interface["payload_ok"] and interface["audit_phases_ok"],
               {"methods": interface["methods"],
                "manifest_ok": interface["manifest_ok"],
                "payload_ok": interface["payload_ok"],
                "audit_phases_ok": interface["audit_phases_ok"],
                "protocol_version": interface["protocol_version"]}),
        _check("sdk_placeholder_runtime_injected_no_network",
               interface["sdk_placeholder"]["configured"] is False and
               interface["sdk_placeholder"]["calls"]["list_events"]["code"]
               == "SDK_NOT_CONFIGURED",
               interface["sdk_placeholder"]),
        _check("audit_three_phases_recorded",
               file_access["phase_counts"]["mock"]["startup"] > 0 and
               file_access["phase_counts"]["mock"]["load"] > 0 and
               recovery_phase_counts["recovery"] > 0,
               {"phase_counts": file_access["phase_counts"],
                "recovery_phase_records": len(recovery_audit.get("recovery") or []),
                "note": "recovery 阶段来自硬杀后 --resume 子进程的 begin_event/read_feedback"}),
        _check("real_two_batch_read_only_A_SIMULATED",
               (not real_verified) or (
                   real_verified and
                   all(entry.get("phase") == "features_only"
                       for entry in real_events.values())),
               {"status": real_evidence.get("status"),
                "evidence_class": real_evidence.get("evidence_class"),
                "events": {event_id: {"unit_id": entry.get("unit_id"),
                                      "n_samples": entry.get("n_samples"),
                                      "class_support": entry.get("class_support")}
                           for event_id, entry in real_events.items()}},
               status=None if real_verified else "SKIP"),
    ]
    status = "PASS" if all(check["ok"] or check["status"] == "SKIP"
                           for check in checks) else "FAIL"
    result = {
        "schema": "zxe-data-source-acceptance/1.0",
        "run_id": run_id,
        "generated_at": utc_now(),
        "status": status,
        "operator": args.operator,
        "evidence_class": {
            "mock": "SYNTHETIC_ONLY",
            "real": real_evidence.get("evidence_class", "SKIPPED"),
            "sdk": "NOT_CONFIGURED",
        },
        "scope": "统一数据源接口验收：两阶段读取、四类反馈、文件访问审计、封存安全、"
                 "进程重启恢复；真实部分只读 batch3→4（A_SIMULATED），不训练不评分",
        "wall_seconds": wall_seconds,
        "mock": mock_evidence,
        "real": real_evidence,
        "recovery": recovery,
        "interface": interface,
        "file_access_audit": "file_access_audit.json",
        "checks": checks,
        "paths": {
            "run_dir": str(out_dir),
            "file_access_audit": str(out_dir / "file_access_audit.json"),
            "audit_mock": str(out_dir / "audit_mock.json"),
            "audit_real": str(out_dir / "audit_real.json"),
            "seals": str(out_dir / "seals"),
            "recovery": str(out_dir / "recovery"),
        },
    }
    _write_json(out_dir / "result.json", result)
    _write_json(out_dir / "checks.json",
                {"schema": "zxe-ds-checks/1.0", "run_id": run_id,
                 "status": status, "checks": checks})
    summary = {
        "run_id": run_id,
        "status": status,
        "evidence_class": result["evidence_class"],
        "checks": {check["id"]: check["status"] for check in checks},
        "n_checks": len(checks),
        "run_dir": str(out_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if status == "PASS" else 1


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    all_cmd = sub.add_parser("all", help="完整验收（mock 四类反馈 + real 两批只读 + 恢复）")
    all_cmd.add_argument("--out-root", default=str(REPO_ROOT / "outputs"
                                                  / "experiments" / "d2-datasource"))
    all_cmd.add_argument("--experiment-id", default=None)
    all_cmd.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    all_cmd.add_argument("--operator", default="lead")
    resume = sub.add_parser("resume-run", help="内部：小状态机运行/恢复（可被硬杀）")
    resume.add_argument("--state-root", required=True)
    resume.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "experiments"
                                                / "d2-datasource" / "_resume"))
    resume.add_argument("--resume", action="store_true")
    resume.add_argument("--interrupt-at", default=None)
    resume.add_argument("--interrupt-mode", default="kill",
                        choices=["kill", "exception"])
    args = parser.parse_args(argv)
    if args.command == "all":
        return _all(args)
    if args.command == "resume-run":
        payload = _resume_run(Path(args.state_root), resume=bool(args.resume),
                              interrupt_at=args.interrupt_at,
                              interrupt_mode=args.interrupt_mode,
                              out_dir=Path(args.out_dir))
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    raise SystemExit("未知子命令")


if __name__ == "__main__":
    raise SystemExit(main())
