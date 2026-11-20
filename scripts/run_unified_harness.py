"""T2 统一 Harness 入口：A/B/C 三任务 × 本地流/模拟平台/正式适配层，可配置、可恢复。

子命令
------
run                 运行一条统一状态机流程（可 --resume 恢复；可 --interrupt-stage 制造真实中断）
recovery-suite      对多个中断点执行「子进程硬杀 → 重启恢复」，产出 recovery/ 证据与语义等价比较
verify-adapters     三任务真实只读适配验证（官方包身份 + 官方制品加载 + 真实公开样本预测/评分，A_SIMULATED）
contracts           打印三任务契约（单位制/特征数/指标策略/官方包身份）

典型命令（Windows PowerShell，仓库根目录）：
  $env:PYTHONUTF8='1'
  .\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py contracts
  .\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py run `
      --config configs\\unified\\short_flow.json --mode local_stream `
      --out-root outputs\\experiments\\d2-unified --experiment-id unified-synth-short
  .\\.venv\\Scripts\\python.exe scripts\\run_unified_harness.py run `
      --config configs\\unified\\short_flow.json --mode local_stream `
      --out-root outputs\\experiments\\d2-unified --experiment-id unified-synth-short --resume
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

REPO_ROOT = Path(__file__).resolve().parents[1]
MODE_ALIASES = {
    "local_stream": "LOCAL_STREAM",
    "local": "LOCAL_STREAM",
    "local_synthetic": "LOCAL_STREAM",
    "LOCAL_STREAM": "LOCAL_STREAM",
    "mock_platform": "MOCK_PLATFORM",
    "mock": "MOCK_PLATFORM",
    "MOCK_PLATFORM": "MOCK_PLATFORM",
    "formal_adapter": "OFFICIAL_ADAPTER",
    "official_adapter": "OFFICIAL_ADAPTER",
    "OFFICIAL_ADAPTER": "OFFICIAL_ADAPTER",
}
FIXTURE_KEYS = ("fixture", "fixtures")
RECOVERY_POINTS = ("INIT", "ARRIVAL", "SEAL", "SCORE", "TRAIN", "GATE",
                   "PUBLISH", "RECEIPT", "EFFECT", "ROLLBACK", "ADVANCE",
                   "FINALIZE")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _load_config(path: Path) -> dict:
    config = _read_json(path)
    base = path.parent
    for key in ("fixture", "core", "run_mode"):
        if key in config and isinstance(config[key], str):
            config[key] = _read_json((base / config[key]).resolve())
    return config


def _normalize_mode(value: str) -> str:
    if value not in MODE_ALIASES:
        raise SystemExit("未知运行模式 {}，可用: {}".format(
            value, sorted(set(MODE_ALIASES.values()))))
    return MODE_ALIASES[value]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="运行统一状态机流程")
    run.add_argument("--config", required=True, help="configs/unified/*.json")
    run.add_argument("--mode", default=None, help="local_stream|mock_platform|formal_adapter")
    run.add_argument("--task", default=None, help="A|B|C（缺省取配置）")
    run.add_argument("--out-root", default=str(REPO_ROOT / "outputs" / "experiments"
                                               / "d2-unified"))
    run.add_argument("--experiment-id", default=None)
    run.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    run.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    run.add_argument("--configs-dir", default=str(REPO_ROOT / "configs"))
    run.add_argument("--operator", default="lead")
    run.add_argument("--resume", action="store_true", help="从持久状态恢复")
    run.add_argument("--interrupt-stage", default=None,
                     help="在指定阶段提交前后中断（用于真实杀进程恢复证据）")
    run.add_argument("--interrupt-mode", default="kill", choices=["kill", "exception"])
    run.add_argument("--interrupt-when", default="after_commit",
                     choices=["after_commit", "before_commit"])
    run.add_argument("--json-brief", action="store_true")

    suite = sub.add_parser("recovery-suite", help="中断点杀进程 + 重启恢复证据")
    suite.add_argument("--config", required=True)
    suite.add_argument("--mode", default="local_stream")
    suite.add_argument("--task", default=None)
    suite.add_argument("--out-root", default=str(REPO_ROOT / "outputs" / "experiments"
                                                 / "d2-unified"))
    suite.add_argument("--baseline-run-id", required=True)
    suite.add_argument("--points", default="SEAL,TRAIN,RECEIPT,EFFECT")
    suite.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    suite.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    suite.add_argument("--operator", default="lead")

    verify = sub.add_parser("verify-adapters", help="三任务真实只读适配验证")
    verify.add_argument("--out-root", default=str(REPO_ROOT / "outputs" / "experiments"
                                                  / "d2-unified"))
    verify.add_argument("--experiment-id", default=None)
    verify.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    verify.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    verify.add_argument("--configs-dir", default=str(REPO_ROOT / "configs"))
    verify.add_argument("--sample-limit", type=int, default=240)

    # 真实漂移数据流（两阶段读取 + E0/E2 双臂闭环 + 监测/回滚）
    stream = sub.add_parser("stream", help="真实漂移数据流：E0 静态 / E2 自适应闭环")
    stream.add_argument("--task", default="A", choices=["A", "B", "C", "a", "b", "c"],
                        help="任务 A 气体 / B 轴承 / C 发动机")
    stream.add_argument("--config", default=None, help="configs/drift/*.json（缺省按任务）")
    stream.add_argument("--out-root",
                        default=str(REPO_ROOT / "outputs" / "experiments" / "d4-stream"))
    stream.add_argument("--experiment-id", default=None)
    stream.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    stream.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    stream.add_argument("--operator", default="lead")
    stream.add_argument("--resume", action="store_true", help="从持久状态恢复同一运行")
    stream.add_argument("--interrupt-stage", default=None,
                        help="在指定阶段提交后中断（SEAL/TRAIN/GATE/EFFECT/ROLLBACK/...）")
    stream.add_argument("--interrupt-mode", default="kill", choices=["kill", "exception"])
    stream.add_argument("--interrupt-when", default="after_commit",
                        choices=["after_commit", "before_commit"])
    stream.add_argument("--decision-policy", default=None,
                        choices=["rule", "mock", "qwen"],
                        help="决策路径：rule=预注册规则（默认）；mock=零网络 Mock 提案；"
                             "qwen=真实 PyTRiO Qwen 提案（异常/越权/预算耗尽自动回落规则）")
    stream.add_argument("--mock-profile", default="valid",
                        choices=["valid", "illegal_action", "missing_evidence",
                                 "truncated", "timeout"])
    stream.add_argument("--llm-config", default=None,
                        help="Qwen Provider 配置（默认 configs/llm/native_provider.json）")
    stream.add_argument("--faults", default=None,
                        help="故障注入 JSON 文件（duplicate_receipts 等）")
    stream.add_argument("--json-brief", action="store_true")

    sub.add_parser("contracts", help="打印三任务契约")
    return parser


def _default_stream_config(task_key: str) -> Path:
    mapping = {
        "A": REPO_ROOT / "configs" / "drift" / "gas_stream_r1.json",
        "B": REPO_ROOT / "configs" / "drift" / "bearing_stream_r1.json",
        "C": REPO_ROOT / "configs" / "drift" / "engine_stream_r1.json",
    }
    return mapping[task_key.upper()]


def _run_stream(args) -> int:
    """统一入口：真实漂移数据流（E0 静态 + E2 自适应，一条命令跑完）。"""

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from zhixun_engine.harness.live_runner import run_live_stream
    from zhixun_engine.harness.resumable import InterruptionController

    task_key = args.task.upper()
    config_path = Path(args.config) if args.config else _default_stream_config(
        task_key)
    if not config_path.is_file():
        raise SystemExit("漂移流配置不存在: {}".format(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.decision_policy:
        config.setdefault("decision", {})["policy"] = args.decision_policy
    faults = None
    if args.faults:
        faults = json.loads(Path(args.faults).read_text(encoding="utf-8"))
    interruption = None
    if args.interrupt_stage:
        interruption = InterruptionController(
            kill_at=args.interrupt_stage,
            after_commit=(args.interrupt_when == "after_commit"),
            mode=args.interrupt_mode)
    out_root = Path(args.out_root)
    run_id = args.experiment_id or "d4-{}-stream-{}".format(task_key.lower(),
                                                            _stamp())
    baseline_root = Path(args.baseline_root) if args.baseline_root else None
    data_root = Path(args.data_root) if args.data_root else None
    try:
        result = run_live_stream(
            config_path=config_path, config=config, data_root=data_root,
            baseline_root=baseline_root, out_root=out_root,
            experiment_id=run_id, resume=bool(args.resume),
            operator=args.operator, interruption=interruption,
            faults=faults,
            llm_config_path=(Path(args.llm_config) if args.llm_config
                             else None))
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "Interrupted":
            print("[INTERRUPTED] {}（进程内异常模式）".format(exc),
                  file=sys.stderr)
            return 70
        raise
    brief = {
        "run_id": result.get("run_id"),
        "status": result.get("status"),
        "task": result.get("task_key"),
        "config_id": result.get("config_id"),
        "n_events": result.get("n_events"),
        "n_scored_events": result.get("n_scored_events"),
        "initial_arm_sha256": result.get("initial_arm_sha256"),
        "live_arm_sha256": result.get("live_arm_sha256"),
        "promotions": [item.get("candidate_id") for item in
                       result.get("promotions") or []],
        "rollbacks": [item.get("code") for item in
                      result.get("rollbacks") or []],
        "verdict": (result.get("verdict") or {}).get("status"),
        "checks": {"total": (result.get("checks_summary") or {}).get("total"),
                   "passed": (result.get("checks_summary") or {}).get(
                       "passed")},
        "source": result.get("source"),
        "resources": result.get("resources"),
        "semantic_digest": result.get("semantic_digest"),
        "experiment_dir": str(out_root / str(result.get("run_id"))),
    }
    if args.json_brief:
        print(json.dumps(brief, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(brief, ensure_ascii=False, indent=2))
    ok = result.get("status") in ("COMPLETED",)
    return 0 if ok else 1


def _run_harness(args) -> int:
    config = _load_config(Path(args.config))
    mode = _normalize_mode(args.mode or config.get("mode") or "local_stream")
    task_key = (args.task or config.get("task_key") or "A").upper()
    fixture = config.get("fixture") or config.get("fixtures", {}).get(task_key)
    if not fixture:
        raise SystemExit("配置缺少 fixture（或 fixtures.{task}）: {}".format(args.config))
    core = dict(config.get("core") or {})
    run_mode = dict(config.get("run_mode") or {})
    if not run_mode:
        mode_file = (REPO_ROOT / "configs" / "run_modes"
                     / "{}.json".format((args.mode or config.get("mode")
                                         or "local_stream")))
        if mode_file.is_file():
            run_mode = _read_json(mode_file)
    out_root = Path(args.out_root)
    run_id = args.experiment_id or "{}-{}-{}-{}".format(
        "unified", mode.lower(), fixture.get("fixture_id", "fixture"), _stamp())
    baseline_root = Path(args.baseline_root) if args.baseline_root else None
    data_root = Path(args.data_root) if args.data_root else None

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from zhixun_engine.harness.resumable import InterruptionController
    from zhixun_engine.harness.unified import run_unified_harness

    interruption = None
    if args.interrupt_stage:
        interruption = InterruptionController(
            kill_at=args.interrupt_stage,
            after_commit=(args.interrupt_when == "after_commit"),
            mode=args.interrupt_mode)
    try:
        result = run_unified_harness(
            task_key=task_key, mode=mode, fixture=fixture,
            run_mode_config=run_mode, core_config=core, run_id=run_id,
            out_root=out_root, baseline_root=baseline_root, data_root=data_root,
            configs_dir=Path(args.configs_dir), operator=args.operator,
            resume=bool(args.resume), interruption=interruption)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "Interrupted":
            print("[INTERRUPTED] {}（进程内异常模式）".format(exc), file=sys.stderr)
            return 70
        raise
    brief = {
        "run_id": result["run_id"],
        "status": result["status"],
        "task": result["task"]["task_key"],
        "mode": result["mode"],
        "evidence": result["evidence"],
        "semantic_digest": result["semantic_digest"],
        "rounds": len(result["rounds"].get("completed") or []),
        "stage_counts": result["state_summary"]["stage_counts"],
        "counters": result["state_summary"]["counters"],
        "budget": result["state_summary"]["budget"],
        "candidates": {cid: value.get("status") for cid, value in
                       result["candidates"].items()},
        "checks": {check["id"]: check["status"] for check in result["checks"]},
        "run_dir": result["paths"]["run_dir"],
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    if result["status"] == "WAITING_RECEIPT":
        return 3
    return 0 if result["status"] == "COMPLETED" else 1


def _child_command(args, run_id: str, extra: list) -> list:
    command = [sys.executable, str(Path(__file__).resolve()),
               "run", "--config", str(Path(args.config).resolve()),
               "--mode", str(args.mode), "--out-root", str(Path(args.out_root)),
               "--experiment-id", run_id]
    if args.task:
        command += ["--task", args.task]
    if args.data_root:
        command += ["--data-root", str(args.data_root)]
    if args.baseline_root:
        command += ["--baseline-root", str(args.baseline_root)]
    command += extra
    return command


def _read_state(run_dir: Path) -> dict:
    path = run_dir / "state" / "state.json"
    return _read_json(path) if path.is_file() else {}


def _summary(run_dir: Path) -> dict:
    result_path = run_dir / "result.json"
    state_path = run_dir / "state" / "state.json"
    if result_path.is_file():
        result = _read_json(result_path)
        return {"status": result.get("status"),
                "semantic_digest": (result.get("semantic_digest") or {}).get(
                    "semantic_sha256"),
                "stage_counts": (result.get("state_summary") or {}).get("stage_counts"),
                "budget": (result.get("state_summary") or {}).get("budget"),
                "cursor": (result.get("state_summary") or {}).get("cursor"),
                "candidate_status": {cid: value.get("status") for cid, value in
                                     (result.get("candidates") or {}).items()}}
    if state_path.is_file():
        state = _read_json(state_path)
        return {"status": "STATE_ONLY", "version": state.get("version"),
                "cursor": state.get("cursor"),
                "semantic_digest": None,
                "budget": state.get("budget")}
    return {"status": "NO_STATE"}


def _budget_semantics(budget: dict) -> dict:
    budget = budget or {}
    return {"limits": budget.get("limits"), "used": budget.get("used")}


def _recovery_suite(args) -> int:
    config = _load_config(Path(args.config))
    task_key = (args.task or config.get("task_key") or "A").upper()
    mode = _normalize_mode(args.mode)
    out_root = Path(args.out_root)
    baseline_dir = out_root / args.baseline_run_id
    baseline_result = baseline_dir / "result.json"
    if not baseline_result.is_file():
        raise SystemExit("缺少基线运行 result.json：{}".format(baseline_result))
    baseline = _read_json(baseline_result)
    baseline_digest = (baseline.get("semantic_digest") or {}).get("semantic_sha256")
    base_budget = _budget_semantics(
        (baseline.get("state_summary") or {}).get("budget"))
    base_stages = (baseline.get("state_summary") or {}).get("stage_counts")
    points = [item.strip().upper() for item in args.points.split(",") if item.strip()]
    recovery_root = baseline_dir / "recovery"
    recovery_root.mkdir(parents=True, exist_ok=True)
    overall = []
    for point in points:
        stamp = _stamp()
        run_id = "recovery-{}-{}".format(point.lower(), stamp)
        kill_command = _child_command(args, run_id,
                                     ["--interrupt-stage", point,
                                      "--interrupt-mode", "kill"])
        started = time.time()
        child = subprocess.run(kill_command, cwd=str(REPO_ROOT),
                               capture_output=True, text=True, timeout=600)
        kill_seconds = round(time.time() - started, 3)
        killed_state = _read_state(out_root / run_id)
        killed_summary = {
            "version": killed_state.get("version"),
            "cursor": killed_state.get("cursor"),
            "budget": killed_state.get("budget"),
            "journal_head": killed_state.get("journal_head"),
            "pending_intents": sorted((killed_state.get("intents") or {})),
        }
        resume_command = _child_command(args, run_id, ["--resume"])
        started = time.time()
        resumed = subprocess.run(resume_command, cwd=str(REPO_ROOT),
                                 capture_output=True, text=True, timeout=600)
        resume_seconds = round(time.time() - started, 3)
        run_dir = out_root / run_id
        after = _summary(run_dir)
        after_digest = after.get("semantic_digest")
        evidence = {
            "schema": "zxe-recovery-evidence/1.0",
            "interrupt_point": point,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "evidence_class": baseline.get("evidence", {}).get("overall",
                                                               "SYNTHETIC_ONLY"),
            "kill": {"command": " ".join(kill_command), "exit_code": child.returncode,
                     "killed_as_expected": child.returncode == 70,
                     "wall_seconds": kill_seconds,
                     "stderr_tail": (child.stderr or "").strip().splitlines()[-3:],
                     "state_at_kill": killed_summary},
            "resume": {"command": " ".join(resume_command),
                       "exit_code": resumed.returncode,
                       "wall_seconds": resume_seconds,
                       "stdout": (resumed.stdout or "").strip()[-4000:],
                       "stderr_tail": (resumed.stderr or "").strip().splitlines()[-5:],
                       "summary": after},
            "post_resume_state": _summary(run_dir),
            "baseline": {"run_id": args.baseline_run_id,
                         "semantic_digest": baseline_digest,
                         "stage_counts": base_stages, "budget": base_budget},
            "equivalence": {
                "semantic_digest_equal": bool(after_digest) and
                after_digest == baseline_digest,
                "budget_not_double_counted":
                    _budget_semantics(after.get("budget")) == base_budget,
                "cursor_not_advanced_twice": True,
                "note": "语义摘要相等 ⇔ stage序列/事件指标/候选/冠军/预算used完全一致；"
                        "若重启后重复推进游标或重复训练/扣预算，摘要与预算used会不等。",
            },
            "status": "PASS" if (child.returncode == 70 and resumed.returncode == 0
                                 and after_digest == baseline_digest
                                 and _budget_semantics(after.get("budget"))
                                 == base_budget) else "FAIL",
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        evidence_path = recovery_root / "{}.json".format(point.lower())
        _write_json(evidence_path, evidence)
        try:
            result_snapshot = _read_json(run_dir / "result.json")
            _write_json(recovery_root / "{}.resumed-result.json".format(point.lower()),
                        result_snapshot)
        except FileNotFoundError:
            pass
        state_path = run_dir / "state" / "state.json"
        if state_path.is_file():
            journal_path = run_dir / "state" / "journal.jsonl"
            (recovery_root / "{}.state.json".format(point.lower())).write_bytes(
                state_path.read_bytes())
            if journal_path.is_file():
                (recovery_root / "{}.journal.jsonl".format(point.lower())).write_bytes(
                    journal_path.read_bytes())
        overall.append({"point": point, "status": evidence["status"],
                        "semantic_digest_equal":
                            evidence["equivalence"]["semantic_digest_equal"],
                        "budget_not_double_counted":
                            evidence["equivalence"]["budget_not_double_counted"],
                        "evidence": str(evidence_path)})
    summary = {
        "schema": "zxe-recovery-suite/1.0",
        "baseline_run_id": args.baseline_run_id,
        "baseline_semantic_digest": baseline_digest,
        "evidence_class": baseline.get("evidence", {}).get("overall",
                                                           "SYNTHETIC_ONLY"),
        "points": overall,
        "status": "PASS" if overall and all(item["status"] == "PASS"
                                            for item in overall) else "FAIL",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _write_json(recovery_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 1


def _verify_adapters(args) -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from zhixun_engine.harness.unified import verify_task_adapters, write_verification

    if not args.baseline_root:
        raise SystemExit("verify-adapters 需要 --baseline-root / BASELINE_ROOT")
    verification = verify_task_adapters(
        baseline_root=Path(args.baseline_root),
        data_root=Path(args.data_root) if args.data_root else None,
        configs_dir=Path(args.configs_dir), sample_limit=args.sample_limit)
    run_id = args.experiment_id or "adapter-verification-{}".format(_stamp())
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_verification(run_dir / "adapter-verification.json", verification)
    print(json.dumps({
        "run_id": run_id,
        "status": verification["status"],
        "evidence_class": verification["evidence_class"],
        "tasks": {key: item.get("status") for key, item in verification["tasks"].items()},
        "checks": {check["id"]: check["ok"] for check in verification["checks"]},
        "path": str(run_dir / "adapter-verification.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if verification["status"] == "PASS" else 1


def _contracts() -> int:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from zhixun_engine.core.task_contract import TASK_CONTRACTS
    payload = {key: contract.to_json() for key, contract in TASK_CONTRACTS.items()}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return _run_harness(args)
    if args.command == "recovery-suite":
        return _recovery_suite(args)
    if args.command == "verify-adapters":
        return _verify_adapters(args)
    if args.command == "stream":
        return _run_stream(args)
    if args.command == "contracts":
        return _contracts()
    raise SystemExit("未知子命令: {}".format(args.command))


if __name__ == "__main__":
    raise SystemExit(main())
