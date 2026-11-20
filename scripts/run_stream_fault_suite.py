"""统一 live drift-stream 合成故障验证套件（SYNTHETIC_ONLY）。

覆盖：封存前/训练/门控/生效/监测/回滚各阶段进程硬杀 → --resume 后游标、现役版本、
预算一致；重复回执；反馈延迟（后续事件补评分）与缺失；候选训练失败；晋升只从下一
事件生效；晋升后监测告警 → 回滚从下一事件生效。

用法：
    .venv/Scripts/python.exe scripts/run_stream_fault_suite.py suite [--out-root ...]
    （内部子进程模式：--child --mode baseline|kill|resume ...）

证据：outputs/experiments/d4-stream/synthetic-fault-<stamp>/{baseline,points,scenarios}/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

CONFIG_PATH = REPO_ROOT / "configs" / "drift" / "synthetic_fault_r1.json"
OUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d4-stream"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _semantic(run_dir: Path) -> Dict[str, Any]:
    result = _read_json(run_dir / "result.json")
    state = _read_json(run_dir / "state" / "state.json")
    return {"semantic_digest": result.get("semantic_digest"),
            "budget": dict(state.get("budget") or {}),
            "cursor": dict(state.get("cursor") or {}),
            "arms_sha": {arm: (result.get("arms") or {}).get(arm, {}).get("sha256")
                         for arm in ("E0", "E2")},
            "candidates": sorted((state.get("candidates") or {}).keys())}


# ---------------------------------------------------------------------------
# 子进程执行
# ---------------------------------------------------------------------------


def child_main(args) -> int:
    from zhixun_engine.harness.live_runner import run_live_stream
    from zhixun_engine.harness.resumable import InterruptionController
    from zhixun_engine.harness.synthetic_live import (
        SyntheticDriver, SyntheticEventSource, synthetic_config)

    config = _read_json(CONFIG_PATH)
    scenario = args.scenario or "baseline"
    if scenario == "rollback":
        config = synthetic_config(rollback=True)
    elif scenario == "candidate-failure":
        config = synthetic_config(fail_train=True)
    elif scenario == "delayed-feedback":
        config = synthetic_config(delayed_event="syn-dev-02")
    elif scenario == "absent-feedback":
        config = synthetic_config(absent_event="syn-dev-02")
    elif scenario == "duplicate-receipt":
        config = synthetic_config(duplicate_receipts=True)
    elif scenario == "baseline":
        config = synthetic_config(n_events=5)
    config_path = Path(args.run_dir) / "config.json"
    _write_json(config_path, config)
    fixture = {"init_fit_samples": 200,
               "events": list(config.get("events") or [])}
    source = SyntheticEventSource(fixture)
    driver_config = dict(config)
    if scenario == "candidate-failure":
        driver_config["synthetic_fail_train"] = True
    driver = SyntheticDriver(config=driver_config)
    interruption = None
    if args.interrupt_at:
        interruption = InterruptionController(
            kill_at=args.interrupt_at, after_commit=True, mode="kill")
    faults = {}
    if scenario == "duplicate-receipt":
        faults = {"duplicate_receipts": ["release-cand-A-1-1"]}
    started = time.time()
    try:
        result = run_live_stream(
            config_path=config_path, config=config,
            out_root=Path(args.run_dir), experiment_id=args.run_id,
            resume=bool(args.resume), operator="lead",
            interruption=interruption, driver=driver, source=source,
            faults=faults)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "CHILD_FAILED",
                          "error": "{}: {}".format(type(exc).__name__, exc)}))
        return 1
    print(json.dumps({"status": result.get("status"),
                      "run_id": result.get("run_id"),
                      "semantic_digest": result.get("semantic_digest"),
                      "checks": result.get("checks_summary"),
                      "wall_seconds": round(time.time() - started, 2)}))
    return 0


def _child(args: List[str]) -> subprocess.CompletedProcess:
    command = list(args)
    if command and command[0] == "--child":
        command[0] = "child"
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(Path(__file__).resolve())]
        + command, cwd=str(REPO_ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 套件
# ---------------------------------------------------------------------------


def suite(args) -> int:
    stamp = _stamp()
    root = (Path(args.out_root) if args.out_root else OUT_ROOT) \
        / "synthetic-fault-{}".format(stamp)
    root.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []
    points: List[Dict[str, Any]] = []
    scenarios: Dict[str, Any] = {}

    def add(check_id: str, ok: bool, detail: Any = None) -> None:
        checks.append({"id": check_id, "ok": bool(ok), "detail": detail})

    # 1) 基线
    baseline_id = "baseline-{}".format(uuid.uuid4().hex[:8])
    baseline_dir = root / "baseline"
    run = _child(["--child", "--run-dir", str(baseline_dir),
                  "--run-id", baseline_id, "--scenario", "baseline"])
    if run.returncode != 0:
        _write_json(root / "suite.json", {
            "status": "FAIL", "checks": checks,
            "error": "baseline child failed", "stderr": run.stderr[-2000:]})
        print(run.stdout[-2000:], run.stderr[-2000:])
        return 1
    baseline = _semantic(baseline_dir / baseline_id)
    add("baseline_completed", True, baseline.get("semantic_digest"))
    add("baseline_promotion_effective",
        len(baseline.get("candidates") or []) >= 1, baseline)
    add("startup_zero_data_opens",
        _read_json(baseline_dir / baseline_id / "result.json")["audit"][
            "startup_opens_total"] == 0)

    # 回滚场景基线（用于 ROLLBACK 硬杀点比较）
    rollback_baseline_id = "rollback-baseline-{}".format(
        uuid.uuid4().hex[:8])
    rollback_baseline_dir = root / "rollback-baseline"
    rb = _child(["--child", "--run-dir", str(rollback_baseline_dir),
                 "--run-id", rollback_baseline_id, "--scenario", "rollback"])
    rollback_baseline = (_semantic(rollback_baseline_dir / rollback_baseline_id)
                         if rb.returncode == 0 else {})

    # 2) 杀进程 → 恢复
    for point in ("SEAL", "TRAIN", "GATE", "EFFECT", "MONITOR", "ROLLBACK"):
        scenario = "rollback" if point == "ROLLBACK" else "baseline"
        expected = (rollback_baseline if scenario == "rollback"
                    else baseline)
        run_id = "kill-{}-{}".format(point.lower(), uuid.uuid4().hex[:8])
        run_dir = root / "points" / point.lower()
        killed = _child(["--child", "--run-dir", str(run_dir),
                         "--run-id", run_id, "--scenario", scenario,
                         "--interrupt-at", point])
        resumed = _child(["--child", "--run-dir", str(run_dir),
                          "--run-id", run_id, "--scenario", scenario,
                          "--resume"])
        state = _semantic(run_dir / run_id) if (
            run_dir / run_id / "result.json").is_file() else {}
        digest_equal = state.get("semantic_digest") == expected.get(
            "semantic_digest")
        budget_equal = state.get("budget") == expected.get("budget")
        cursor_equal = (state.get("cursor") or {}).get(
            "next_event_index") == (expected.get("cursor") or {}).get(
                "next_event_index")
        points.append({
            "point": point,
            "child_exit": killed.returncode,
            "resume_exit": resumed.returncode,
            "semantic_digest_equal": digest_equal,
            "budget_equal": budget_equal,
            "cursor_equal": cursor_equal,
            "run_id": run_id,
        })
        add("recovery_{}".format(point.lower()),
            killed.returncode == 70 and resumed.returncode == 0 and
            digest_equal and budget_equal and cursor_equal, points[-1])

    # 3) 故障场景
    scenario_specs = [
        ("duplicate-receipt", "duplicate-receipt"),
        ("delayed-feedback", "delayed-feedback"),
        ("absent-feedback", "absent-feedback"),
        ("candidate-failure", "candidate-failure"),
        ("rollback", "rollback"),
    ]
    for name, scenario in scenario_specs:
        run_id = "{}-{}".format(name, uuid.uuid4().hex[:8])
        run_dir = root / "scenarios" / name
        run = _child(["--child", "--run-dir", str(run_dir),
                      "--run-id", run_id, "--scenario", scenario])
        scenario_ok = run.returncode == 0
        detail: Dict[str, Any] = {"exit": run.returncode}
        if scenario_ok:
            result = _read_json(run_dir / run_id / "result.json")
            state = _read_json(run_dir / run_id / "state" / "state.json")
            detail = {
                "status": result.get("status"),
                "semantic_digest": result.get("semantic_digest"),
                "counters": state.get("counters"),
                "score_events": [row.get("event_id") for row in
                                 result.get("per_event") or []],
                "promotions": result.get("promotions"),
                "rollbacks": result.get("rollbacks"),
                "monitoring": (result.get("monitoring") or {}).get("records"),
                "candidates": {key: value.get("status") for key, value in
                               (result.get("candidates") or {}).items()},
            }
        scenarios[name] = detail
        if name == "duplicate-receipt":
            add("duplicate_receipt_idempotent",
                scenario_ok and bool(
                    (detail.get("counters") or {}).get("duplicate_receipts")),
                detail.get("counters"))
        elif name == "delayed-feedback":
            rows = _read_json(run_dir / run_id / "per_event.json")[
                "per_event"] if scenario_ok else []
            scored = [row for row in rows if row.get("event_id") ==
                      "syn-dev-02" and row.get("judgeable")]
            add("delayed_feedback_late_scored", scenario_ok and bool(scored),
                {"syn_dev_02_scored": bool(scored),
                 "pending_feedback": (detail.get("counters") or {})})
        elif name == "absent-feedback":
            rows = _read_json(run_dir / run_id / "per_event.json")[
                "per_event"] if scenario_ok else []
            absent = [row for row in rows if row.get("event_id") ==
                      "syn-dev-02"]
            unjudgeable = absent and not absent[0].get("judgeable")
            add("absent_feedback_marks_unjudgeable",
                scenario_ok and bool(unjudgeable), absent[:1])
        elif name == "candidate-failure":
            failed = [status for status in
                      (detail.get("candidates") or {}).values()
                      if status == "CANDIDATE_FAILED"]
            add("candidate_failure_recorded_and_run_continues",
                scenario_ok and "COMPLETED" == detail.get("status") and
                bool(failed), detail.get("candidates"))
        elif name == "rollback":
            rollbacks = list(detail.get("rollbacks") or [])
            triggered = [item for item in rollbacks
                         if item.get("triggered") or item.get("code") ==
                         "ROLLBACK_TRIGGERED"]
            promotions = list(detail.get("promotions") or [])
            effective_ok = True
            for promo in promotions:
                effective_ok = effective_ok and \
                    promo.get("decided_event_id") != promo.get(
                        "effective_event_id")
            add("rollback_triggered_and_effective_next_event",
                scenario_ok and bool(triggered) and effective_ok,
                {"rollbacks": rollbacks, "promotions": promotions})

    status = "PASS" if checks and all(item["ok"] for item in checks) else "FAIL"
    payload = {
        "schema": "zxe-live-stream-fault-suite/1.0",
        "suite_id": "synthetic-fault-{}".format(stamp),
        "evidence_class": "SYNTHETIC_ONLY",
        "generated_at": _stamp(),
        "baseline": baseline,
        "points": points,
        "scenarios": scenarios,
        "checks": checks,
        "status": status,
        "note": "仅验证统一 live 执行器的流程/恢复/预算语义，不构成任何模型效果证据。",
    }
    _write_json(root / "suite.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2)[:12000])
    return 0 if status == "PASS" else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    suite_parser = sub.add_parser("suite")
    suite_parser.add_argument("--out-root", default=None)
    child = sub.add_parser("child")
    child.add_argument("--run-dir", required=True)
    child.add_argument("--run-id", required=True)
    child.add_argument("--scenario", default="baseline")
    child.add_argument("--interrupt-at", default=None)
    child.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "child":
        return child_main(args)
    if args.command == "suite":
        return suite(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
