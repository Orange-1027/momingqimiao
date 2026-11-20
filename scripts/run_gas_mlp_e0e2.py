"""气体官方 MLP E0/E2 六事件对照入口（A_SIMULATED；batch9/10 锁定）。

用法::

    $env:ZHIXUN_DATA_ROOT='<数据集目录>'
    $env:PYTHONUTF8='1'
    cd D:/zhixun-engine
    ./.venv/Scripts/python.exe ./scripts/run_gas_mlp_e0e2.py `
        --plan configs/data_splits/gas_e0e2_mlp.json `
        --worker-python ./.venv-d01/Scripts/python.exe `
        --operator lead --swanlab-mode none

运行前会先执行预注册静态校验（`scripts/validate_gas_e0e2_plan.py`），FAIL 则拒绝运行。
候选预测通过官方隔离 worker（numpy==1.26.4）加载并执行；不写云端。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# BLAS 单线程必须在导入 numpy 之前生效（官方 checkpoint 训练/推理可复现）。
os.environ.setdefault("BASELINE_CPU_THREADS", "1")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--plan", default=str(repo / "configs" / "data_splits"
                                              / "gas_e0e2_mlp.json"))
    parser.add_argument("--freeze-record", default=str(
        repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze.json"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"
                                                  / "d1-mlp-e0e2"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--worker-python", default=str(
        repo / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--swanlab-mode", default="none",
                        choices=["none", "offline"],
                        help="本轮禁止 online/云端写入")
    parser.add_argument("--skip-plan-validation", action="store_true",
                        help="仅用于排障；正式运行必须保留预注册校验")
    return parser


def _load_validator(repo: Path):
    import importlib.util

    path = repo / "scripts" / "validate_gas_e0e2_plan.py"
    spec = importlib.util.spec_from_file_location("zxe_validate_gas_e0e2_plan", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载预注册校验器: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    freeze_record = Path(args.freeze_record).resolve()
    worker_python = Path(args.worker_python).resolve()
    if not plan_path.is_file():
        print("[FAIL] 缺少预注册计划: {}".format(plan_path), file=sys.stderr)
        return 2
    if not worker_python.is_file():
        print("[FAIL] 缺少官方 worker python: {}".format(worker_python), file=sys.stderr)
        return 2
    expected_plan_sha = None
    if freeze_record.is_file():
        record = json.loads(freeze_record.read_text(encoding="utf-8"))
        expected_plan_sha = record.get("plan_sha256")
    else:
        print("[FAIL] 缺少预注册冻结记录: {}".format(freeze_record), file=sys.stderr)
        return 2
    if not args.skip_plan_validation:
        validator = _load_validator(repo)
        report = validator.validate_plan(plan_path, freeze_record)
        report_path = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "plan_validation.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        if report["status"] != "PASS":
            print("[FAIL] 预注册静态校验未通过: {}（{}）".format(
                report["summary"]["failed"], report_path), file=sys.stderr)
            return 3
        print("[OK] 预注册静态校验 PASS: {}（sha256={}）".format(
            report_path, report["plan_sha256"]))
    from zhixun_engine.harness.mlp_e0e2 import run_mlp_e0e2

    experiment_id = args.experiment_id
    started = time.perf_counter()
    try:
        result = run_mlp_e0e2(
            plan_path=plan_path,
            data_root=Path(args.data_root).resolve() if args.data_root else None,
            out_root=Path(args.out_root).resolve(),
            experiment_id=experiment_id,
            operator=args.operator,
            swanlab_mode=args.swanlab_mode,
            worker_python=worker_python,
            expected_plan_sha256=expected_plan_sha,
            prereg_record_path=freeze_record,
        )
    except Exception as exc:  # noqa: BLE001 - 失败证据已由 harness 落盘
        print("[FAIL] 运行失败: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 1
    brief = {
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "evidence_class": result["evidence_class"],
        "plan_sha256": result["plan_sha256_before"],
        "checks": {item["id"]: item["status"] for item in result["checks"]},
        "summary": {
            "e0_mean_macro_f1": (result["summary"]["e0"] or {}).get("mean_equal_weight"),
            "e2_mean_macro_f1": (result["summary"]["e2"] or {}).get("mean_equal_weight"),
            "e2_minus_e0": (result["summary"]["e2_minus_e0"] or {}).get(
                "mean_macro_f1_delta"),
            "candidates_used": len(result["candidates"]),
            "promotions_used": sum(1 for item in result["promotions"]
                                   if item.get("promoted")),
            "rollbacks_used": sum(1 for item in result["rollbacks"]
                                  if item.get("triggered")),
        },
        "per_batch": [
            {"event_id": row["event_id"], "n": row["n_samples"],
             "e0_macro_f1": row["e0"]["macro_f1_fixed6"],
             "e2_macro_f1": row["e2"]["macro_f1_fixed6"],
             "e2_minus_e0": row["e2_vs_e0"]["macro_f1_delta"],
             "trigger": row["trigger"]["code"],
             "gate": (row["candidate_gate"] or {}).get("decision"),
             "promoted": (row["promotion_this_event"] or {}).get("promoted"),
             "rolled_back": bool((row["rollback_this_event"] or {}).get("triggered"))}
            for row in result["per_batch"]],
        "experiment_dir": result["paths"]["experiment_dir"],
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
