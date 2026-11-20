"""气体闭环集成运行 + 晋升后监测/回滚入口（T13）。

用法（Windows PowerShell 5.1；含中文路径时用 UTF-8 BOM 的 .ps1 包装并 dot-source logs/set_env.ps1）::

    # 1) 合成流回滚验证（现在可跑；SYNTHETIC_ONLY）
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_closedloop_monitor.py `
        --mode synth-rollback --operator lead

    # 2) 真实闭环（等 T9 drift_explainer 解锁后执行；未解锁时写 DEFERRED 证据）
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_closedloop_monitor.py `
        --mode real --operator lead

默认使用 MockProvider。--mode explain-smoke 使用合成诊断，--mode explain-replay 使用已归档的 batch6 诊断。
显式选择 --llm-provider pytrio 时，最多一次 Qwen 解释请求。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["synth-rollback", "real", "explain-replay", "explain-smoke"],
                        default="synth-rollback")
    parser.add_argument("--llm-provider", choices=["mock", "pytrio"], default="mock")
    parser.add_argument("--allow-pytrio-batch6-summary", action="store_true",
                        help="确认已授权将 batch6 聚合诊断发送给 PyTRiO")
    parser.add_argument("--config", default=str(repo / "configs" / "data_splits"
                                                / "gas_closedloop_monitor_r1.json"))
    parser.add_argument("--freeze-record", default=str(
        repo / "outputs" / "experiments" / "d3-closedloop" / "prereg_freeze_r1.json"))
    parser.add_argument("--out-root", default=str(
        repo / "outputs" / "experiments" / "d3-closedloop"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--worker-python", default=str(
        repo / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--skip-prereg-check", action="store_true")
    return parser


def _verify_prereg(config_path: Path, freeze_record: Path) -> str:
    actual = "sha256:" + hashlib.sha256(config_path.read_bytes()).hexdigest()
    record = json.loads(freeze_record.read_text(encoding="utf-8"))
    expected = str(record.get("plan_sha256") or "")
    if actual != expected:
        raise SystemExit("[FAIL] 预注册 sha256 与冻结记录不一致: {} != {}".format(
            actual, expected))
    print("[OK] 预注册校验 PASS: {}（{}）".format(actual, config_path))
    return actual


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo = _repo_root()
    sys.path.insert(0, str(repo / "src"))
    args = build_parser().parse_args(argv)
    provider = None
    if args.llm_provider == "pytrio":
        if args.mode == "synth-rollback":
            print("[FAIL] 合成回滚仅使用本地 Provider", file=sys.stderr)
            return 2
        if args.mode != "explain-smoke" and not args.allow_pytrio_batch6_summary:
            print("[FAIL] batch6 聚合诊断发送需确认授权；可用 explain-smoke 验证合成诊断",
                  file=sys.stderr)
            return 3
        from zhixun_engine.adapters.llm.mock_provider import ProviderConfigError
        from zhixun_engine.adapters.llm.pytrio import provider_from_env
        from zhixun_engine.harness.drift_explainer import load_explanation_bundle

        bundle = load_explanation_bundle(repo)
        try:
            provider = provider_from_env(bundle.decision_bundle.provider_contract, no_retries=True)
        except ProviderConfigError as exc:
            print("[FAIL] PyTRiO 配置未就绪: {}".format(exc), file=sys.stderr)
            return 3
    if args.mode in ("explain-replay", "explain-smoke"):
        from zhixun_engine.harness.gas_closedloop_run import run_explanation_replay

        result = run_explanation_replay(
            repo, Path(args.out_root).resolve(), args.experiment_id, provider=provider,
            synthetic=args.mode == "explain-smoke")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "COMPLETED" else 1
    config_path = Path(args.config).resolve()
    freeze_record = Path(args.freeze_record).resolve()
    if not config_path.is_file():
        print("[FAIL] 缺少预注册配置: {}".format(config_path), file=sys.stderr)
        return 2
    if not freeze_record.is_file():
        print("[FAIL] 缺少预注册冻结记录: {}".format(freeze_record), file=sys.stderr)
        return 2
    if not args.skip_prereg_check:
        try:
            _verify_prereg(config_path, freeze_record)
        except SystemExit as exc:
            print(str(exc), file=sys.stderr)
            return 3
    started = time.perf_counter()
    if args.mode == "synth-rollback":
        from zhixun_engine.harness.gas_closedloop_monitor import run_synthetic_rollback

        try:
            result = run_synthetic_rollback(
                config_path=config_path, freeze_record_path=freeze_record,
                out_root=Path(args.out_root).resolve(),
                experiment_id=args.experiment_id, operator=args.operator,
                repo_root=repo)
        except Exception as exc:  # noqa: BLE001 - 失败证据已落盘
            print("[FAIL] 合成回滚验证失败: {}: {}".format(
                type(exc).__name__, exc), file=sys.stderr)
            return 1
        brief = {
            "status": result["status"],
            "run_id": result["run_id"],
            "evidence_class": result["evidence_class"],
            "plan_sha256": result["plan_sha256"],
            "states": [item["monitor_state"] for item in result["per_batch"]],
            "rollback": result["rollback"],
            "checks": {item["id"]: item["status"] for item in result["checks"]},
            "experiment_dir": result["paths"]["experiment_dir"],
            "wall_seconds": time.perf_counter() - started,
        }
        print(json.dumps(brief, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "COMPLETED" else 1
    # real 模式：T9 未解锁前只写 DEFERRED 证据
    from zhixun_engine.harness.gas_closedloop_monitor import run_closedloop_monitor

    try:
        record = run_closedloop_monitor(
            config_path=config_path, freeze_record_path=freeze_record,
            data_root=args.data_root, worker_python=args.worker_python,
            out_root=Path(args.out_root).resolve(),
            experiment_id=args.experiment_id, operator=args.operator,
            repo_root=repo, explainer_unlocked=True, explanation_provider=provider)
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] 真实闭环运行失败: {}: {}".format(type(exc).__name__, exc),
              file=sys.stderr)
        return 1
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if record.get("status") in ("DEFERRED", "COMPLETED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
