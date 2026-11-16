"""气体官方 MLP 全层续训 E0/E2 六事件入口（cycle r2；A_SIMULATED / DEV_REPLAY）。

用法（Windows PowerShell 5.1；含中文路径时用 UTF-8 BOM 的 .ps1 包装并 dot-source logs/set_env.ps1）::

    $env:ZHIXUN_DATA_ROOT='<数据集目录>'
    $env:PYTHONUTF8='1'
    cd D:/zhixun-engine
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_mlp_e0e2_full.py `
        --worker-python ./.venv-d01/Scripts/python.exe --operator lead --swanlab-mode none

运行前先做 r2 预注册校验：
- r2 计划 sha256 必须等于独立冻结记录；
- r2 的事件序/样本规则/触发/门控/晋升/回退/预算/指标/汇总段必须与 r1 冻结计划逐字（深度）相等，
  唯一允许变化的是候选更新范围（head-only → 全层续训）；
- 校验报告写入 ``outputs/experiments/d1-mlp-e0e2/plan_validation_full.json``（新文件，不动 r1 index）。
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
                                              / "gas_e0e2_mlp_full.json"))
    parser.add_argument("--freeze-record", default=str(
        repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze_full.json"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments"
                                                  / "d1-mlp-e0e2"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--worker-python", default=str(
        repo / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--operator", default="lead")
    parser.add_argument("--swanlab-mode", default="none", choices=["none", "offline"])
    parser.add_argument("--skip-plan-validation", action="store_true",
                        help="仅用于排障；正式运行必须保留预注册校验")
    return parser


def _sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_plan_validation(repo: Path, plan_path: Path, freeze_record: Path) -> int:
    from zhixun_engine.harness.mlp_e0e2_full import validate_plan_equivalence

    r1_plan_path = repo / "configs" / "data_splits" / "gas_e0e2_mlp.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    r1_plan = json.loads(r1_plan_path.read_text(encoding="utf-8"))
    r1_sha = _sha256_file(r1_plan_path)
    plan_sha = _sha256_file(plan_path)
    record = json.loads(freeze_record.read_text(encoding="utf-8"))
    expected = str(record.get("plan_sha256") or "")
    frozen_sections = (record.get("frozen_sections_verbatim_equal_to_r1") or {})
    equivalence = validate_plan_equivalence(plan, r1_plan,
                                            require_data_sections=True,
                                            actual_r1_sha256=r1_sha)
    checks = [
        {"id": "plan_sha256_matches_freeze_record",
         "status": "PASS" if "sha256:" + plan_sha == expected else "FAIL",
         "detail": "r2 计划 sha256 与独立冻结记录一致",
         "evidence": {"plan_sha256": "sha256:" + plan_sha, "record": expected}},
        {"id": "freeze_record_frozen_sections_verbatim_equal",
         "status": "PASS" if frozen_sections.get("all_equal") is True else "FAIL",
         "detail": "冻结记录声明的事件序/样本/触发/门控/晋升/回退/预算段与 r1 逐字一致",
         "evidence": frozen_sections},
        {"id": "r2_plan_equivalence_with_r1",
         "status": equivalence["status"],
         "detail": "r2 计划与 r1 冻结计划逐字（深度）等价，仅候选更新范围不同",
         "evidence": equivalence},
        {"id": "cycle_r2_declared",
         "status": "PASS" if (plan.get("cycle") == "r2"
                              and plan.get("evidence_scope")
                              == "DEV_REPLAY_OBSERVED_BATCHES"
                              and plan.get("independent_evidence") is False
                              and bool(plan.get("strategy_selection_provenance")))
         else "FAIL",
         "detail": "cycle r2 / DEV_REPLAY / 非独立证据 / 策略来源已登记",
         "evidence": {"cycle": plan.get("cycle"),
                      "evidence_scope": plan.get("evidence_scope"),
                      "independent_evidence": plan.get("independent_evidence")}},
    ]
    overall = all(item["status"] == "PASS" for item in checks)
    report = {
        "schema": "zxe-plan-validation/1.1-r2-full-layer",
        "cycle": "r2",
        "validated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan_path": str(plan_path),
        "plan_sha256": "sha256:" + plan_sha,
        "freeze_record_path": str(freeze_record),
        "r1_plan_path": str(r1_plan_path),
        "r1_plan_sha256": "sha256:" + r1_sha,
        "status": "PASS" if overall else "FAIL",
        "checks": checks,
        "summary": {"checks_total": len(checks),
                    "checks_pass": sum(1 for item in checks
                                       if item["status"] == "PASS")},
    }
    out = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "plan_validation_full.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print("[{}] r2 预注册校验 {}: {}".format(
        "OK" if overall else "FAIL", report["status"], out))
    for item in checks:
        if item["status"] != "PASS":
            print("  - {}: {}".format(item["id"], item["detail"]), file=sys.stderr)
    return 0 if overall else 3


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
        print("[FAIL] 缺少 r2 预注册计划: {}".format(plan_path), file=sys.stderr)
        return 2
    if not freeze_record.is_file():
        print("[FAIL] 缺少 r2 独立冻结记录: {}".format(freeze_record), file=sys.stderr)
        return 2
    if not worker_python.is_file():
        print("[FAIL] 缺少官方 worker python: {}".format(worker_python), file=sys.stderr)
        return 2
    if not args.data_root:
        print("[FAIL] 需要 --data-root 或 ZHIXUN_DATA_ROOT", file=sys.stderr)
        return 2
    if not args.skip_plan_validation:
        try:
            code = _run_plan_validation(repo, plan_path, freeze_record)
        except Exception as exc:  # noqa: BLE001
            print("[FAIL] r2 预注册校验异常: {}: {}".format(type(exc).__name__, exc),
                  file=sys.stderr)
            return 3
        if code != 0:
            return code
    record = json.loads(freeze_record.read_text(encoding="utf-8"))
    expected_plan_sha = record.get("plan_sha256")
    from zhixun_engine.harness.mlp_e0e2_full import run_mlp_e0e2_full

    started = time.perf_counter()
    try:
        result = run_mlp_e0e2_full(
            plan_path=plan_path,
            data_root=Path(args.data_root).resolve(),
            out_root=Path(args.out_root).resolve(),
            experiment_id=args.experiment_id,
            operator=args.operator,
            swanlab_mode=args.swanlab_mode,
            worker_python=worker_python,
            expected_plan_sha256=expected_plan_sha,
            prereg_record_path=freeze_record,
            mode="real",
        )
    except Exception as exc:  # noqa: BLE001 - 失败证据已由 harness 落盘
        print("[FAIL] r2 运行失败: {}: {}".format(type(exc).__name__, exc),
              file=sys.stderr)
        return 1
    exp_dir = Path(result["paths"]["experiment_dir"])
    swanlab_mapping = {
        "experiment_id": result["run_id"], "cycle": "r2",
        "requested_mode": args.swanlab_mode,
        "run_status": "SKIPPED_BY_REQUEST" if args.swanlab_mode == "none"
        else "NOT_STARTED",
        "sync_status": "LOCAL_ONLY", "swanlab_run_id": None, "url": None,
        "note": "cycle r2 不写云端；SwanLab 仅 none/offline。",
    }
    (exp_dir / "swanlab_mapping.json").write_text(
        json.dumps(swanlab_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    brief = {
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "cycle": result["cycle"],
        "evidence_class": result["evidence_class"],
        "evidence_scope": result["evidence_scope"],
        "plan_sha256": result["plan_sha256_before"],
        "checks": {item["id"]: item["status"] for item in result["checks"]},
        "summary": {
            "e0_mean_macro_f1": (result["summary"]["e0"] or {}).get(
                "mean_equal_weight"),
            "e2_mean_macro_f1": (result["summary"]["e2"] or {}).get(
                "mean_equal_weight"),
            "e2_minus_e0": (result["summary"]["e2_minus_e0"] or {}).get(
                "mean_macro_f1_delta"),
            "candidates_used": len(result["candidates"]),
            "promotions_used": result["promotion_observations"]["promoted_count"],
            "rollbacks_used": sum(1 for item in result["rollbacks"]
                                  if item.get("triggered")),
        },
        "per_batch": [
            {"event_id": row["event_id"], "n": row["n_samples"],
             "e0_macro_f1": row["e0"]["macro_f1_fixed6"],
             "e2_macro_f1": row["e2"]["macro_f1_fixed6"],
             "e2_minus_e0": row["e2_vs_e0"]["macro_f1_delta"],
             "e2_model_sha256": row["sealed_model_sha256"]["E2"],
             "trigger": row["trigger"]["code"],
             "gate": (row["candidate_gate"] or {}).get("decision"),
             "promoted": (row["promotion_this_event"] or {}).get("promoted"),
             "effective_event_id": (row["promotion_this_event"] or {}).get(
                 "effective_event_id"),
             "post_promotion_actual": row.get("post_promotion_actual_scores")}
            for row in result["per_batch"]],
        "promotions": result["promotions"],
        "rollbacks": result["rollbacks"],
        "experiment_dir": result["paths"]["experiment_dir"],
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
