"""气体回放样本选择单变量对照入口（T12 / DEV_CONTROL）。

用法（Windows PowerShell 5.1；含中文路径时用 UTF-8 BOM 的 .ps1 包装并 dot-source logs/set_env.ps1）::

    $env:ZHIXUN_DATA_ROOT='<数据集目录>'
    $env:PYTHONUTF8='1'
    cd D:/zhixun-engine
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_replay_selection.py `
        --worker-python ./.venv-d01/Scripts/python.exe --operator lead

运行前校验：预注册配置 sha256 必须等于独立冻结记录；两臂同父/同 lr/同步数/同总量。
证据类别：A_SIMULATED / DEV_CONTROL；不读 batch9/10；不写云端；不晋升正式模型。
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
    parser.add_argument("--config", default=str(repo / "configs" / "experiments"
                                                / "gas_replay_selection_r1.json"))
    parser.add_argument("--freeze-record", default=str(
        repo / "outputs" / "experiments" / "d2-gas-replay" / "prereg_freeze_r1.json"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"
                                                  / "d2-gas-replay"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--worker-python", default=str(
        repo / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--skip-prereg-check", action="store_true",
                        help="仅排障用；正式运行必须保留预注册校验")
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
    config_path = Path(args.config).resolve()
    freeze_record = Path(args.freeze_record).resolve()
    worker_python = Path(args.worker_python).resolve()
    if not config_path.is_file():
        print("[FAIL] 缺少预注册配置: {}".format(config_path), file=sys.stderr)
        return 2
    if not freeze_record.is_file():
        print("[FAIL] 缺少预注册冻结记录: {}".format(freeze_record), file=sys.stderr)
        return 2
    if not args.data_root:
        print("[FAIL] 需要 --data-root 或 ZHIXUN_DATA_ROOT", file=sys.stderr)
        return 2
    if not worker_python.is_file():
        print("[FAIL] 缺少官方 worker python: {}".format(worker_python), file=sys.stderr)
        return 2
    if not args.skip_prereg_check:
        import hashlib

        actual = "sha256:" + hashlib.sha256(config_path.read_bytes()).hexdigest()
        record = json.loads(freeze_record.read_text(encoding="utf-8"))
        expected = str(record.get("plan_sha256") or "")
        if actual != expected:
            print("[FAIL] 预注册 sha256 与冻结记录不一致: {} != {}".format(
                actual, expected), file=sys.stderr)
            return 3
        print("[OK] 预注册校验 PASS: {}（{}）".format(actual, config_path))
    from zhixun_engine.tasks.gas.replay_selection import run_replay_selection

    started = time.perf_counter()
    try:
        result = run_replay_selection(
            config_path=config_path, freeze_record_path=freeze_record,
            data_root=Path(args.data_root).resolve(),
            out_root=Path(args.out_root).resolve(),
            experiment_id=args.experiment_id, operator=args.operator,
            worker_python=worker_python, repo_root=repo, mode="real")
    except Exception as exc:  # noqa: BLE001 - 失败证据已由模块落盘
        print("[FAIL] 运行失败: {}: {}".format(type(exc).__name__, exc),
              file=sys.stderr)
        return 1
    exp_dir = Path(result["paths"]["experiment_dir"])
    (exp_dir / "swanlab_mapping.json").write_text(json.dumps({
        "experiment_id": result["run_id"], "requested_mode": "none",
        "run_status": "SKIPPED_BY_REQUEST", "sync_status": "LOCAL_ONLY",
        "swanlab_run_id": None, "url": None,
        "note": "DEV_CONTROL 不写云端；SwanLab 仅 none/offline。"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    brief = {
        "status": result["status"],
        "run_id": result["run_id"],
        "evidence_class": result["evidence_class"],
        "evidence_scope": result["evidence_scope"],
        "plan_sha256": result["plan_sha256_before"],
        "checks": {item["id"]: item["status"] for item in result["checks"]},
        "gate_results": {point: {"decision": gate["decision"],
                                 "conditions": [{"id": condition["id"],
                                                 "actual": condition["actual"],
                                                 "threshold": condition["threshold"],
                                                 "satisfied": condition["satisfied"]}
                                                for condition in gate["conditions"]]}
                         for point, gate in result["gate_results"].items()},
        "calibration_status": result["calibration_with_r2"]["status"],
        "overall_recommendation": result["overall_recommendation"],
        "metrics": {key: {metric: value.get(metric) for metric in
                          ("macro_f1_mean", "macro_f1_min", "recall_c4_mean",
                           "precision_c4_pooled", "false_alarm_rate_c4_pooled",
                           "class1_recall_mean")}
                    for key, value in result["metrics"].items()},
        "cpu_cost": result["cpu_cost"],
        "experiment_dir": str(exp_dir),
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
