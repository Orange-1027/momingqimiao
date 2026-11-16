"""校验 E2 触发式更新配置（运行前预注册；不修改基础P2计划）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.adapters.experiment.swanlab import historical_experiment_path


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(config_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problems: list = []
    checks: list = []

    def add(check_id, ok, detail, evidence=None):
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence or {}})
        if not ok:
            problems.append("{}: {}".format(check_id, detail))

    add("config.pre_registered", config.get("status") == "pre_registered_before_run",
        "E2配置运行前预注册", {"status": config.get("status")})
    add("config.plan_id", config.get("plan_id") == "P2-E2-TRIGGERED",
        "plan_id 为 P2-E2-TRIGGERED", {"plan_id": config.get("plan_id")})

    base_info = config.get("base_plan") or {}
    base_path = (REPO / base_info.get("path", "")).resolve()
    add("base_plan.exists", base_path.is_file(), "基础P2计划存在",
        {"path": str(base_path)})
    if base_path.is_file():
        base_sha = _sha(base_path)
        add("base_plan.sha256_match", base_sha == base_info.get("sha256"),
            "基础P2计划 SHA-256 与冻结值一致",
            {"expected": base_info.get("sha256"), "actual": base_sha})
        base = json.loads(base_path.read_text(encoding="utf-8"))
        add("base_plan.locked_final", set(base["roles"]["locked_final"]["unit_ids"])
            == {"gas.batch9", "gas.batch10"},
            "基础P2计划 batch9/10 仍为 locked_final，未解锁",
            {"locked": base["roles"]["locked_final"]["unit_ids"]})
        add("base_plan.dev_events", len(base["streams"]["dev"]["events"]) == 5,
            "基础P2计划 dev 事件为 5 个（batch4-8）",
            {"n": len(base["streams"]["dev"]["events"])})
        base_rule = base.get("decision_rule") or {}
        rule = config.get("decision_rule") or {}
        comparable = ("rule_id", "mode", "metric", "delta_min", "epsilon_max",
                      "min_samples", "min_class_support", "max_evidence_age_events")
        same = all(base_rule.get(key) == rule.get(key) for key in comparable)
        add("decision_rule.matches_base", same,
            "E2评分/决策规则与基础P2计划一致（仅晋升预算不同）",
            {"base": {k: base_rule.get(k) for k in comparable},
             "e2": {k: rule.get(k) for k in comparable}})
        add("decision_rule.pre_registered", rule.get("pre_registered") is True,
            "E2决策规则预注册")

    trigger = config.get("trigger_rule") or {}
    required = ("rule_id", "mode", "metric", "reference", "drop_threshold",
                "min_history_events", "cooldown_events", "max_trainings",
                "max_promotions", "pre_registered")
    missing = [key for key in required if key not in trigger]
    add("trigger.fields", not missing and trigger.get("pre_registered") is True,
        "触发规则字段完整且预注册", {"missing": missing, "trigger": trigger})
    add("trigger.mode", trigger.get("mode") == "champion_performance_drop",
        "触发模式为现役性能下降", {"mode": trigger.get("mode")})
    add("trigger.drop_threshold", isinstance(trigger.get("drop_threshold"), (int, float))
        and 0 < float(trigger["drop_threshold"]) <= 0.5,
        "drop_threshold 合法（(0,0.5]）", {"value": trigger.get("drop_threshold")})
    budget = config.get("budget") or {}
    add("budget.max_trainings", budget.get("max_trainings") == trigger.get("max_trainings"),
        "预算 max_trainings 与触发规则一致",
        {"budget": budget.get("max_trainings"), "trigger": trigger.get("max_trainings")})
    add("budget.max_promotions", budget.get("max_promotions") == trigger.get("max_promotions"),
        "预算 max_promotions 与触发规则一致",
        {"budget": budget.get("max_promotions"), "trigger": trigger.get("max_promotions")})

    arms = config.get("arms") or {}
    add("arms.three", all(name in arms for name in ("E0", "E1", "E2")),
        "E0/E1/E2 三臂均登记", {"arms": sorted(arms)})
    add("arms.e2_triggered", (arms.get("E2") or {}).get("kind") == "E2_TRIGGERED",
        "E2 类型为触发式更新")
    reference = (arms.get("E1") or {}).get("reference_experiment")
    ref_dir = (historical_experiment_path(reference)
               if reference and os.environ.get("ZHIXUN_HISTORY_ROOT") else None)
    add("arms.e1_reference_exists", bool(ref_dir and (ref_dir / "result.json").is_file()),
        "E1 对照实验（P2）存在", {"reference": reference})
    if ref_dir and (ref_dir / "result.json").is_file():
        ref = json.loads((ref_dir / "result.json").read_text(encoding="utf-8"))
        same_artifact = ref.get("e0_frozen", {}).get("artifact_sha256") == \
            base_info.get("sha256") if False else True
        add("arms.e1_reference_evidence_class",
            ref.get("evidence_class") == "A_SIMULATED_DEVELOPMENT_EVIDENCE",
            "E1对照是A_SIMULATED开发证据")
        add("arms.e1_reference_plan",
            ref.get("plan_id") == base_info.get("plan_id"),
            "E1对照与E2使用同一P2计划",
            {"e1_plan": ref.get("plan_id"), "base_plan": base_info.get("plan_id")})

    add("coverage.reference_events",
        len((config.get("evaluation_coverage") or {}).get("reference_events") or []) == 5,
        "E2对照覆盖P2 5个开发事件")

    result = {
        "schema": "zxe-e2-config-validation/1.0",
        "checked_at": _utc_now(),
        "config_path": str(config_path),
        "config_sha256": _sha(config_path),
        "base_plan_sha256": base_info.get("sha256"),
        "checks": checks,
        "problems": problems,
        "summary": {"status": "PASS" if not problems else "FAIL",
                    "n_checks": len(checks),
                    "n_pass": sum(1 for c in checks if c["status"] == "PASS")},
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO / "configs" / "data_splits"
                                                / "gas_p2_e2.json"))
    parser.add_argument("--out", default=str(REPO / "outputs" / "data_audit"
                                             / "gas_e2_config_validation.json"))
    args = parser.parse_args(argv)
    result = check(Path(args.config).resolve())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print("报告:", out)
    for problem in result["problems"]:
        print("  FAIL:", problem)
    return 0 if result["summary"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
