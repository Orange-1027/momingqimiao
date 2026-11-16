"""气体 MLP 更新策略离线配对对照入口（T6 / DEV_CONTROL）。

用法（Windows PowerShell 5.1；含中文路径时用 UTF-8 BOM 的 .ps1 包装并 dot-source logs/set_env.ps1）::

    $env:ZHIXUN_DATA_ROOT='<数据集目录>'
    $env:PYTHONUTF8='1'
    cd D:/zhixun-engine
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_strategy_comparison.py `
        --worker-python ./.venv-d01/Scripts/python.exe --operator lead

在 T1 的三个候选训练时点（D1/D2/D3 评分后）用与 T1 完全一致的 fit 样本（直接 import T1
``select_fit_samples``/``OfficialMlpEngine``）与同更新步数训练 a–e 五个策略，在对应门控批
（D2/D3/D4）做影子评价并离线复算 T1 预注册门控（规则不改）。

证据类别：A_SIMULATED / DEV_CONTROL（batch3–8 已被观察；不是独立证据，不回流 T1 正式运行）。
不读取 batch9/10，不写云端，不重跑 T1 正式运行。
"""

from __future__ import annotations

import argparse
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
    parser.add_argument("--plan", default=str(repo / "configs" / "data_splits"
                                              / "gas_e0e2_mlp.json"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"
                                                  / "d2-gas-strategy"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--worker-python", default=str(
        repo / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--swanlab-mode", default="none", choices=["none", "offline"])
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
    plan_path = Path(args.plan).resolve()
    if not plan_path.is_file():
        print("[FAIL] 缺少 T1 预注册计划: {}".format(plan_path), file=sys.stderr)
        return 2
    worker_python = Path(args.worker_python).resolve()
    if not worker_python.is_file():
        print("[FAIL] 缺少官方 worker python: {}".format(worker_python), file=sys.stderr)
        return 2
    if not args.data_root:
        print("[FAIL] 需要 --data-root 或 ZHIXUN_DATA_ROOT", file=sys.stderr)
        return 2
    from zhixun_engine.tasks.gas.mlp_head_strategy import run_strategy_comparison

    started = time.perf_counter()
    try:
        result = run_strategy_comparison(
            plan_path=plan_path,
            data_root=Path(args.data_root).resolve(),
            out_root=Path(args.out_root).resolve(),
            experiment_id=args.experiment_id,
            operator=args.operator,
            repo_root=repo,
            worker_python=worker_python,
            mode="real",
        )
    except Exception as exc:  # noqa: BLE001 - 失败证据已落盘
        print("[FAIL] 运行失败: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 1
    exp_dir = result["paths"]["experiment_dir"]
    swanlab_mapping = {
        "experiment_id": result["run_id"],
        "requested_mode": args.swanlab_mode,
        "run_status": "SKIPPED_BY_REQUEST" if args.swanlab_mode == "none" else "NOT_STARTED",
        "sync_status": "LOCAL_ONLY",
        "swanlab_run_id": None, "url": None,
        "note": "DEV_CONTROL 不写云端；SwanLab 仅 none/offline。",
    }
    (Path(exp_dir) / "swanlab_mapping.json").write_text(
        json.dumps(swanlab_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    brief = {
        "status": result["status"],
        "run_id": result["run_id"],
        "evidence_class": result["evidence_class"],
        "evidence_scope": result["evidence_scope"],
        "checks": {item["id"]: item["status"] for item in result["checks"]},
        "judgement": result["judgement"],
        "gate_recalc": [
            {key: row[key] for key in ("variant_id", "time_point", "gate_event_id",
                                       "n", "delta_macro_f1", "delta_recall_class4",
                                       "precision_class4", "delta_recall_class1",
                                       "decision", "failed_conditions")}
            for row in result["gate_recalc_rows"]],
        "attribution": result["attribution"],
        "experiment_dir": exp_dir,
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
