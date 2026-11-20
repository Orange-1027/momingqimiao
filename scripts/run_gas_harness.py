"""气体最小 Harness 闭环入口：E0 冻结 + E1 固定周期候选，事件→预测→封存→评分→账本。

用法：
  $env:ZHIXUN_DATA_ROOT='<数据集目录>'
  $env:PYTHONUTF8='1'
  cd D:/zhixun-engine
  ./.venv/Scripts/python.exe ./scripts/run_gas_harness.py `
      --e0-experiment-dir outputs/experiments/gas-e0-20261110T195134Z-seed42 `
      --operator lead --report-dir '<人工报告目录>'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--e0-experiment-dir",
                        default=str(repo / "outputs" / "experiments"
                                    / "gas-e0-20261110T195134Z-seed42"),
                        help="冻结 E0 实验目录（读取 model/artifact 与 result.json）")
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--configs-dir", default=str(repo / "configs"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--report-dir", default=os.environ.get("ZHIXUN_REPORT_DIR"))
    parser.add_argument("--swanlab-mode", default="auto",
                        choices=["auto", "online", "offline", "none"])
    return parser


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo = _repo_root()
    sys.path.insert(0, str(repo / "src"))
    args = build_parser().parse_args(argv)
    from zhixun_engine.harness.closed_loop import run_closed_loop
    from zhixun_engine.tasks.gas import dataset as gas_dataset

    data_root = gas_dataset.resolve_data_root(args.data_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = args.experiment_id or "gas-harness-{}-seed{}".format(stamp, args.seed)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else None
    try:
        result = run_closed_loop(
            e0_experiment_dir=Path(args.e0_experiment_dir).resolve(),
            configs_dir=Path(args.configs_dir).resolve(),
            data_root=data_root,
            out_root=Path(args.out_root).resolve(),
            experiment_id=experiment_id,
            seed=args.seed,
            operator=args.operator,
            report_dir=report_dir,
            swanlab_mode=args.swanlab_mode,
        )
    except ValueError as exc:
        print("[FAIL] 运行前置/参数错误：{}".format(exc), file=sys.stderr)
        return 2
    print("")
    print("== Harness 闭环完成 ==")
    brief = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "e0_artifact_sha256": result["e0_frozen"]["artifact_sha256"],
        "events": result["events"],
        "candidates": [{"candidate_id": c["candidate_id"], "after_event": c["after_event"],
                        "n_fit_samples": c["n_fit_samples"]} for c in result["candidates"]],
        "candidate_shadow_metrics": result["candidate_shadow_metrics"],
        "gate_results": result["gate_results"],
        "gate_evaluations": result["gate_evaluations"],
        "promotion_decisions": result["promotion_decisions"],
        "coverage_warnings": result["coverage_warnings"],
        "bypass_tests": result["bypass_tests"],
        "negative_tests": [{"test_id": t["test_id"], "expected": t["expected"],
                            "actual": t.get("code") or ("ALLOWED" if t["allowed"] else "?")}
                           for t in result["negative_tests"]],
        "checks": {c["id"]: c["status"] for c in result["checks"]},
        "locked_final": result["locked_final"],
        "coverage_gap": result["coverage_gap"],
        "trace": result["trace"],
        "swanlab": result.get("swanlab"),
        "experiment_dir": result["paths"]["experiment_dir"],
        "human_report": result["paths"].get("human_report"),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from zhixun_engine.adapters.experiment.swanlab import retire_historical_command

    retire_historical_command()
