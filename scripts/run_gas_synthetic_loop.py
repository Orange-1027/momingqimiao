"""气体 D1 前置：Harness 合成闭环入口（SYNTHETIC_ONLY / 流程验收）。

用法（在仓库根目录）：
  $env:PYTHONUTF8='1'
  cd D:/zhixun-engine
  ./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator lead

默认输出到 ``outputs/experiments/system/gas/<experiment_id>/``；一次运行覆盖三条路径：
候选通过并生效、提前取标签被拒绝、候选失败保留现役（含规则 KEEP 未启动训练）。
本入口不读真实数据、不打开预留批次、不训练官方模型、不调用 Qwen，也不做 SwanLab 联网写入。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    parser = argparse.ArgumentParser(
        description="气体 Harness 合成闭环：三批人造事件，真实封存/标签权限/门控/生效检查。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out-root", default=None,
                        help="覆盖输出根目录（用于临时复跑；缺省使用仓库 outputs/experiments 的 system/gas 布局）")
    parser.add_argument("--experiment-id", default=None,
                        help="实验ID；缺省按UTC时间生成；已存在则拒绝覆盖")
    parser.add_argument("--scenario", default="all",
                        choices=["all", "candidate_pass", "candidate_fail", "rule_keep"],
                        help="运行全部场景或单个场景")
    parser.add_argument("--seed", type=int, default=20261112,
                        help="合成数据种子（默认与合成夹具预注册值一致）")
    parser.add_argument("--operator", default="lead", help="执行人标签")
    return parser


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def _short(value) -> str:
    return (value or "—")[:12]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo = _repo_root()
    sys.path.insert(0, str(repo / "src"))
    args = build_parser().parse_args(argv)

    from zhixun_engine.harness import synthetic_gas
    from zhixun_engine.adapters.experiment.swanlab import new_experiment

    experiment_id = args.experiment_id or "system-gas-synthetic-{}".format(_stamp())
    scenarios = None if args.scenario == "all" else [args.scenario]
    registration = {"mode": "registered", "experiment_id": experiment_id,
                    "stage": "system", "task": "gas"}
    if args.out_root:
        out_root = Path(args.out_root).resolve()
        out_dir = out_root / experiment_id
        if out_dir.exists():
            print("[FAIL] 实验目录已存在，拒绝覆盖: {}".format(out_dir), file=sys.stderr)
            return 2
        out_dir.mkdir(parents=True, exist_ok=False)
        registration = {"mode": "scratch_out_root", "experiment_id": experiment_id,
                        "out_root": str(out_root)}
    else:
        if args.experiment_id:
            print("[FAIL] 正式布局的实验ID由 new_experiment 分配；"
                  "如需自定义ID请同时传 --out-root", file=sys.stderr)
            return 2
        idd, out_dir = new_experiment("system", "gas")
        experiment_id = idd
        registration["experiment_id"] = idd
        out_dir = Path(out_dir)

    try:
        result = synthetic_gas.run_synthetic_loop(
            out_dir=out_dir, scenarios=scenarios, seed=args.seed,
            operator=args.operator, registration=registration)
    except Exception as exc:  # noqa: BLE001
        print("[FAIL] 运行异常：{}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        raise

    # 登记实验记录（本地模式，不联网；SwanLab run_status=SKIPPED_BY_REQUEST）。
    record_status = None
    if registration["mode"] == "registered":
        from zhixun_engine.adapters.experiment.swanlab import log_new

        scenario_table = {
            key: {"status": item["status"],
                  "gate_decisions": [gate["decision"] for gate in item["gate_evaluations"]],
                  "promoted": [promo["candidate_id"] for promo in item["promotions"]
                               if promo.get("promoted")],
                  "batch_seals": [event["seals"][0]["model_sha256"]
                                  for event in item["events"]],
                  "next_batch_effective_model": item["next_batch_effective_model"]}
            for key, item in result["scenarios"].items()
        }
        record_config = {
            "stage": "system", "task": "gas",
            "dataset": {"name": "synthetic-gas-three-batches",
                        "version": "synth-{}".format(args.seed),
                        "source_kind": "SYNTHETIC_ONLY"},
            "data_scope": "三批人造事件；未使用真实气体数据，未打开预留批次",
            "initial_checkpoint_sha256": None,
            "model_config": {"predictor": "controlled_fake_predictor",
                             "scenarios": {key: item["incumbent_strategy"]
                                           for key, item in synthetic_gas.SCENARIOS.items()}},
            "training_config": {"trainer": "controlled_fake_trainer",
                                "trigger_rule": synthetic_gas.TRAIN_TRIGGER_RULE},
            "model_version": "synthetic-gas-d1-prerequisite",
            "seed": args.seed,
            "validation_metrics": {
                "note": "合成流程验收，不构成模型效果指标",
                "scenario_table": scenario_table},
            "runtime_seconds": result["resource"]["wall_seconds"],
            "resources": {"cpu": "local_single_process", "gpu": None,
                          "measured": ["wall_seconds"]},
            "artifact_sha256": None,
            "conclusion": ("气体 Harness 合成闭环流程验收完成；只证明封存/标签权限/门控/"
                           "生效检查正确，不是模型效果证据。"),
            "no_qwen": True, "real_data_used": False,
            "reserved_batches_opened": False, "official_model_trained": False,
        }
        record_status = log_new(
            experiment_id, out_dir, mode="none", config=record_config,
            tags=["gas", "harness", "synthetic", "D1-prerequisite", "SYNTHETIC_ONLY",
                  "executor:{}".format(args.operator)],
            description="气体 D1 前置合成闭环：真实封存/标签权限/门控/生效检查；无Qwen。",
            emit=lambda sdk: None)
        result["registration"] = registration
        result["paths"]["experiment_record"] = "experiment.json"
        result["paths"]["swanlab_mapping"] = "swanlab_mapping.json"
        result["experiment_record_status"] = record_status.get("run_status")
        _write_json(out_dir / "result.json", result)

    latest = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "path": str(out_dir),
        "event_log": str(out_dir / "event_log.md"),
        "generated_at": result["generated_at"],
    }
    _write_json(out_dir.parent / "latest.json", latest)

    print("")
    print("== 气体 Harness 合成闭环完成 ==")
    brief = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "evidence_class": result["evidence_class"],
        "scope": result["scope_statement"],
        "experiment_dir": result["paths"]["experiment_dir"],
        "event_log": str(out_dir / "event_log.md"),
        "scenarios": {
            key: {
                "status": item["status"],
                "batch_seals": [_short(event["seals"][0]["model_sha256"])
                                for event in item["events"]],
                "trigger_actions": [trigger["action"]
                                    for trigger in item["trigger_records"]],
                "gate_decisions": [gate["decision"]
                                   for gate in item["gate_evaluations"]],
                "promoted": [promo["candidate_id"] for promo in item["promotions"]
                             if promo.get("promoted")],
                "batch3_model": _short(item["events"][2]["seals"][0]["model_sha256"]),
                "checks_pass": sum(1 for check in item["checks"]
                                   if check["status"] == "PASS"),
                "checks_total": len(item["checks"]),
            }
            for key, item in result["scenarios"].items()
        },
        "aggregate_checks": {check["id"]: check["status"]
                             for check in result["aggregate_checks"]},
        "reproduce_command": (
            "$env:PYTHONUTF8='1'; cd D:/zhixun-engine; "
            "./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator {}"
        ).format(args.operator),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
