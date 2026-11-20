"""气体 E2 触发式更新入口（E0/E1/E2 对照；无Qwen）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo = _repo_root()
    sys.path.insert(0, str(repo / "src"))
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--e0-experiment-dir",
                        default=str(repo / "outputs" / "experiments"
                                    / "gas-e0-20261110T195134Z-seed42"))
    parser.add_argument("--base-plan", default=str(repo / "configs" / "data_splits"
                                                  / "gas_p2.json"))
    parser.add_argument("--e2-config", default=str(repo / "configs" / "data_splits"
                                                  / "gas_p2_e2.json"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--report-dir", default=os.environ.get("ZHIXUN_REPORT_DIR"))
    parser.add_argument("--swanlab-mode", default="auto",
                        choices=["auto", "online", "offline", "none"])
    args = parser.parse_args(argv)
    from zhixun_engine.harness.e2_triggered import run_e2_triggered
    from zhixun_engine.tasks.gas import dataset as gas_dataset

    data_root = gas_dataset.resolve_data_root(args.data_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = args.experiment_id or "gas-e2-triggered-{}-seed{}".format(stamp, args.seed)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else None
    try:
        result = run_e2_triggered(
            e0_experiment_dir=Path(args.e0_experiment_dir).resolve(),
            base_plan_path=Path(args.base_plan).resolve(),
            e2_config_path=Path(args.e2_config).resolve(),
            data_root=data_root,
            out_root=Path(args.out_root).resolve(),
            experiment_id=experiment_id, seed=args.seed, operator=args.operator,
            report_dir=report_dir, swanlab_mode=args.swanlab_mode)
    except ValueError as exc:
        print("[FAIL] 运行前置/参数错误：{}".format(exc), file=sys.stderr)
        return 2
    print("")
    print("== E2 触发式更新完成 ==")
    brief = {
        "experiment_id": result["experiment_id"], "status": result["status"],
        "evidence_class": result["evidence_class"],
        "trigger_rule": result["trigger_rule"]["rule_id"],
        "trainings": result["training_records"],
        "triggers": result["trigger_records"],
        "decisions": result["decisions"],
        "promotions": [{"candidate_id": p["candidate_id"], "promoted": p.get("promoted"),
                        "target_event_id": p.get("target_event_id")}
                       for p in result["promotions"]],
        "post_promotion_scoring": result["post_promotion_scoring"],
        "comparison": result["comparison"],
        "checks": {c["id"]: c["status"] for c in result["checks"]},
        "trace": result["trace"], "swanlab": result.get("swanlab"),
        "experiment_dir": result["paths"]["experiment_dir"],
        "human_report": result["paths"].get("human_report"),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from zhixun_engine.adapters.experiment.swanlab import retire_historical_command

    retire_historical_command()
