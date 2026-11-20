"""气体 E0 静态基线入口（DEV_LOCAL_PUBLIC / A_SIMULATED）。

用法示例（Windows PowerShell，注意先设好数据根）：
  $env:ZHIXUN_DATA_ROOT = '<数据集目录>'
  $env:PYTHONUTF8 = '1'
  .\.venv\Scripts\python.exe scripts\run_gas_e0.py --report-dir '<人工报告目录>'

本入口只编排参数与输出位置；训练/评估/留证逻辑在
src/zhixun_engine/tasks/gas/e0.py，可被后续 Harness 直接导入复用。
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


def _default_experiment_id(seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-e0-{}-seed{}".format(stamp, seed)


def build_parser() -> argparse.ArgumentParser:
    repo_root = _repo_root()
    parser = argparse.ArgumentParser(
        description="气体任务 E0 静态基线：训练、独立验证、保存/重载复验、开发流静态评估与留证。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"),
                        help="数据集根目录（含气体A包子目录）；缺省读环境变量ZHIXUN_DATA_ROOT")
    parser.add_argument("--configs-dir", default=str(repo_root / "configs"),
                        help="配置目录（含data_protocol.json与data_splits/）")
    parser.add_argument("--out-root", default=str(repo_root / "outputs" / "experiments"),
                        help="系统运行原件输出根目录")
    parser.add_argument("--experiment-id", default=None,
                        help="实验ID；缺省按UTC时间+seed生成，已存在则拒绝覆盖")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（本轮预注册42）")
    parser.add_argument("--operator", default="lead", help="执行人标签（写入配置、SwanLab标签与报告）")
    parser.add_argument("--report-dir", default=os.environ.get("ZHIXUN_REPORT_DIR"),
                        help="仅供人阅读的实验报告输出根目录；缺省不导出人工副本")
    parser.add_argument("--swanlab-mode", default="auto",
                        choices=["auto", "online", "offline", "none"],
                        help="SwanLab记录模式；auto=先在线，失败则离线保留待同步")
    return parser


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo_root = _repo_root()
    sys.path.insert(0, str(repo_root / "src"))
    args = build_parser().parse_args(argv)

    from zhixun_engine.tasks.gas import dataset as gas_dataset  # noqa: E402
    from zhixun_engine.tasks.gas import e0  # noqa: E402

    data_root = gas_dataset.resolve_data_root(args.data_root)
    configs_dir = Path(args.configs_dir).resolve()
    out_root = Path(args.out_root).resolve()
    experiment_id = args.experiment_id or _default_experiment_id(args.seed)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else None

    try:
        result = e0.run_e0(
            data_root=data_root,
            configs_dir=configs_dir,
            out_root=out_root,
            experiment_id=experiment_id,
            seed=args.seed,
            operator=args.operator,
            report_dir=report_dir,
            swanlab_mode=args.swanlab_mode,
        )
    except gas_dataset.GasDataError as exc:
        print("[FAIL] 数据/配置错误：{}".format(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] 运行异常：{}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        raise

    print("")
    print("== E0 完成 ==")
    brief = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "counts": result["counts"],
        "init_valid_macro_f1_fixed6": result["init_valid_metrics"]["eval/current/macro_f1"],
        "dev_macro_f1_fixed6_per_batch": {
            batch["event_id"]: batch["metrics"]["eval/current/macro_f1"]
            for batch in result["dev_batches"]
        },
        "artifact_sha256": result["artifact"]["artifact_sha256"],
        "isolation_status": result["isolation_checks"]["status"],
        "swanlab": result.get("swanlab", {}),
        "experiment_dir": result["paths"]["experiment_dir"],
        "human_report": result["paths"].get("human_report"),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from zhixun_engine.adapters.experiment.swanlab import retire_historical_command

    retire_historical_command()
