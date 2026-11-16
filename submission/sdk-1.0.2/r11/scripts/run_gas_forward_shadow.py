"""气体 r4/P2 前向影子开发闭环入口：E0冻结 + E1真实晋升与后续评分（无Qwen）。

用法：
  $env:ZHIXUN_DATA_ROOT='<数据集目录>'
  $env:PYTHONUTF8='1'
  cd D:/zhixun-engine
  ./.venv/Scripts/python.exe ./scripts/run_gas_forward_shadow.py `
      --plan configs/data_splits/gas_p2.json `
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
    parser.add_argument("--plan", default=str(repo / "configs" / "data_splits" / "gas_p2.json"))
    parser.add_argument("--e0-experiment-dir",
                        default=str(repo / "outputs" / "experiments"
                                    / "gas-e0-20261110T195134Z-seed42"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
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
    from zhixun_engine.harness.forward_shadow import run_forward_shadow
    from zhixun_engine.tasks.gas import dataset as gas_dataset

    data_root = gas_dataset.resolve_data_root(args.data_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = args.experiment_id or "gas-p2-forward-shadow-{}-seed{}".format(stamp, args.seed)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else None
    try:
        result = run_forward_shadow(
            plan_path=Path(args.plan).resolve(),
            e0_experiment_dir=Path(args.e0_experiment_dir).resolve(),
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
    print("== P2 前向影子闭环完成 ==")
    brief = {
        "experiment_id": result["experiment_id"],
        "plan_id": result["plan_id"],
        "status": result["status"],
        "evidence_class": result["evidence_class"],
        "events": result["events"],
        "decisions": result["decision_events"],
        "promotions": [{"candidate_id": p["candidate_id"],
                        "decision_event_id": p.get("decision_event_id"),
                        "target_event_id": p.get("target_event_id"),
                        "promoted": p.get("promoted")} for p in result["promotions"]],
        "post_promotion_scoring": result["post_promotion_scoring"],
        "coverage_warnings": result["coverage_warnings"],
        "checks": {c["id"]: c["status"] for c in result["checks"]},
        "trace": result["trace"],
        "plan_validation": result.get("plan_validation", {}).get("summary"),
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
