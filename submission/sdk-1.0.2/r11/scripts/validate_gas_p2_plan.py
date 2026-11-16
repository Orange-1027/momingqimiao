"""校验 r4/P2 前向影子计划配置（不修改数据角色；独立计划文件）。

检查：角色分区、数量与 r3 一致、arrival_sequence、无静态门控块、决策规则预注册字段、
训练资格映射、预算、locked_final 不被开发加载。输出 JSON 报告。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.tasks.gas import dataset as gas_dataset  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_plan(plan_path: Path, data_root: Path) -> dict:
    config = json.loads(plan_path.read_text(encoding="utf-8"))
    problems: list = []
    checks: list = []

    def add(check_id, ok, detail, evidence=None):
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence or {}})
        if not ok:
            problems.append("{}: {}".format(check_id, detail))

    add("plan.identity", config.get("plan_id") == "P2-FORWARD-SHADOW-DEV",
        "plan_id 为 P2-FORWARD-SHADOW-DEV", {"plan_id": config.get("plan_id")})
    add("plan.status_pre_registered", config.get("status") == "pre_registered_before_run",
        "计划状态为运行前预注册", {"status": config.get("status")})

    roles = config["roles"]
    init_units = set(roles["init_fit"]["unit_ids"])
    valid_units = set(roles["init_valid"]["unit_ids"])
    dev_units = set(roles["dev_stream"]["unit_ids"])
    gate_units = set(roles["candidate_gate"].get("unit_ids") or [])
    locked_units = set(roles["locked_final"]["unit_ids"])
    old_units = set(roles["old_domain_audit"]["unit_ids"])
    expected_dev = {"gas.batch4", "gas.batch5", "gas.batch6", "gas.batch7", "gas.batch8"}
    add("roles.dev_batch4_8", dev_units == expected_dev,
        "dev_stream 恰为 batch4–8", {"dev_units": sorted(dev_units)})
    add("roles.no_static_gate", gate_units == set()
        and (roles["candidate_gate"].get("mode") == "forward_shadow_on_next_dev_event"),
        "P2 取消静态门控块，mode=forward_shadow", {"gate_units": sorted(gate_units),
                                                    "mode": roles["candidate_gate"].get("mode")})
    add("roles.locked_final_9_10", locked_units == {"gas.batch9", "gas.batch10"},
        "locked_final 保持 batch9/10", {"locked_units": sorted(locked_units)})
    add("roles.dev_gate_disjoint", not (dev_units & gate_units),
        "dev 与 gate 无交集")
    add("roles.locked_disjoint", not (locked_units & (dev_units | init_units | valid_units
                                                      | old_units | gate_units)),
        "locked_final 与其他角色无交集")

    # 实际装载（只读初始/验证/开发/留出，不装载 locked）
    bundle = gas_dataset.load_gas_split(plan_path, data_root)
    counts = {"init_fit": len(bundle.init_fit), "init_valid": len(bundle.init_valid),
              "old_domain_audit": len(bundle.old_domain_audit),
              "dev_stream": sum(len(e.samples) for e in bundle.dev_events)}
    add("counts.init_fit_1349", counts["init_fit"] == 1349,
        "init_fit=1349", {"actual": counts["init_fit"]})
    add("counts.init_valid_1586", counts["init_valid"] == 1586,
        "init_valid=1586", {"actual": counts["init_valid"]})
    add("counts.old_domain_340", counts["old_domain_audit"] == 340,
        "old_domain=340", {"actual": counts["old_domain_audit"]})
    add("counts.dev_6565", counts["dev_stream"] == 6565,
        "dev_stream=6565", {"actual": counts["dev_stream"],
                            "per_event": [len(e.samples) for e in bundle.dev_events]})
    add("holdout.per_unit", bundle.holdout_by_unit == {"gas.batch1": 90, "gas.batch2": 250},
        "旧域留出逐单位 90/250", {"holdout_by_unit": bundle.holdout_by_unit})
    loaded_units = set(bundle.unit_rows)
    add("locked.not_loaded", not (loaded_units & locked_units),
        "locked_final 未被加载到开发数据对象", {"loaded_units": sorted(loaded_units)})
    split_check = gas_dataset.verify_bundle_against_config(bundle)
    add("split_role_isolation", split_check["status"] == "PASS",
        "切分/角色隔离检查通过", split_check)

    arrival = config["arrival_sequence"]
    orders = [int(item["order"]) for item in arrival]
    add("arrival.continuous_1_7", orders == list(range(1, 8)),
        "arrival_sequence order 连续 1..7", {"orders": orders})
    arrival_units = {item["unit_id"] for item in arrival}
    add("arrival.covers_dev_final", arrival_units == (dev_units | locked_units),
        "arrival_sequence 覆盖 dev+locked", {"units": sorted(arrival_units)})
    arrival_roles = {item["unit_id"]: item["role"] for item in arrival}
    add("arrival.roles_match", all(arrival_roles[u] == "dev_stream" for u in dev_units)
        and all(arrival_roles[u] == "locked_final" for u in locked_units),
        "arrival role 与角色分配一致")

    dev_events = config["streams"]["dev"]["events"]
    add("stream.dev_5_events", len(dev_events) == 5,
        "dev 流 5 个事件", {"n": len(dev_events)})
    fit_map = {event["event_id"]: int(event["fit_eligible_from_round"]) for event in dev_events}
    add("training.fit_eligible_map",
        sorted(fit_map.values()) == [1, 2, 3, 4, 5],
        "fit_eligible_from_round 映射为 1..5", {"map": fit_map})
    add("stream.gate_empty", config["streams"]["gate"]["events"] == [],
        "gate 流为空（无静态门控）")

    rule = config.get("decision_rule") or {}
    required_rule = ("rule_id", "mode", "metric", "delta_min", "epsilon_max",
                     "min_samples", "min_class_support", "max_candidates_per_event",
                     "max_promotions", "max_evidence_age_events", "pre_registered")
    missing = [key for key in required_rule if key not in rule]
    add("decision_rule.complete", not missing and rule.get("pre_registered") is True
        and rule.get("mode") == "forward_shadow_same_batch",
        "决策规则字段完整且预注册", {"missing": missing, "rule": rule})
    add("budget.pre_registered", (config.get("budget") or {}).get("max_promotions")
        == rule.get("max_promotions"),
        "预算与规则一致", {"budget": config.get("budget")})

    coverage = config.get("evaluation_coverage") or {}
    add("coverage.post_decision_events",
        set(coverage.get("post_gate_dev_scoring_events") or []) >=
        {"gas-p2-dev-02", "gas-p2-dev-03", "gas-p2-dev-04", "gas-p2-dev-05"},
        "门控后（前向影子）存在后续开发评分事件", {"events": coverage.get(
            "post_gate_dev_scoring_events")})

    result = {
        "schema": "zxe-plan-validation/1.0",
        "checked_at": _utc_now(),
        "plan_path": str(plan_path),
        "plan_sha256": gas_dataset.sha256_file(plan_path),
        "data_root_provided": True,
        "checks": checks,
        "problems": problems,
        "summary": {"status": "PASS" if not problems else "FAIL",
                    "n_checks": len(checks),
                    "n_pass": sum(1 for c in checks if c["status"] == "PASS")},
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(REPO / "configs" / "data_splits" / "gas_p2.json"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default=str(REPO / "outputs" / "data_audit"
                                             / "gas_p2_plan_validation.json"))
    args = parser.parse_args(argv)
    data_root = gas_dataset.resolve_data_root(args.data_root)
    result = check_plan(Path(args.plan).resolve(), data_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print("报告:", out)
    if result["problems"]:
        for problem in result["problems"]:
            print("  FAIL:", problem)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
