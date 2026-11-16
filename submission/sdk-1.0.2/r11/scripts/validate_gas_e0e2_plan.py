"""气体 MLP E0/E2 预注册计划静态校验（运行前必须 PASS）。

校验对象：``configs/data_splits/gas_e0e2_mlp.json`` 与冻结记录
``outputs/experiments/d1-mlp-e0e2/prereg_freeze.json``。

校验内容（全部为静态检查，不读取 batch4–10 原始数据）：
- 计划状态必须是 ``pre_registered_before_run``，且文件 sha256 与冻结记录一致；
- 初始制品 sha256/路径与 D0-4 冻结清单、m0 清单一致；
- 事件序 D1..D6 = batch3..batch8、fit_eligible_from_round == order、先封存后标签；
- 锁定终测 batch9/10 只登记元信息且运行时不装载；行数 470/3600；
- init_fit 1349 行 / old_domain_audit 340 行 / dev 8151 行与既有 split 配置一致；
- 候选训练配置（epochs=5、lr=0.003、batch_size=128、seed=42、仅更新 w2,b2）冻结；
- 触发/门控/晋升/回退阈值与预算、指标政策 gas-fixed6-r2、样本逐类上限 400 冻结；
- 配置中无本机绝对路径；
- 负向自检：人为篡改阈值/事件序/锁定角色时校验必须 FAIL（证明校验器不是恒真）。

用法::

    ./.venv/Scripts/python.exe ./scripts/validate_gas_e0e2_plan.py
    ./.venv/Scripts/python.exe ./scripts/validate_gas_e0e2_plan.py --plan <path> --out <report>

证据类别：A_SIMULATED（校验器本身只读工程内元信息，不打开数据根）。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp.json"
DEFAULT_FREEZE_RECORD = REPO / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze.json"
DEFAULT_OUT = REPO / "outputs" / "experiments" / "d1-mlp-e0e2" / "plan_validation.json"
FREEZE_MANIFEST = REPO / "outputs" / "experiments" / "d0-4" / "freeze-manifest-20261111T172403Z.json"
M0_MANIFEST = REPO / "configs" / "m0" / "manifest.v1.json"
GAS_SPLIT = REPO / "configs" / "data_splits" / "gas.json"
PROTOCOL = REPO / "configs" / "data_protocol.json"

FROZEN_INITIAL_SHA = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
EXPECTED_EVENTS = [
    ("gas-mlp-dev-01", "gas.batch3", 1, 1586),
    ("gas-mlp-dev-02", "gas.batch4", 2, 161),
    ("gas-mlp-dev-03", "gas.batch5", 3, 197),
    ("gas-mlp-dev-04", "gas.batch6", 4, 2300),
    ("gas-mlp-dev-05", "gas.batch7", 5, 3613),
    ("gas-mlp-dev-06", "gas.batch8", 6, 294),
]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(value: str) -> str:
    text = str(value or "")
    return text[len("sha256:"):] if text.startswith("sha256:") else text


def _iter_strings(node: Any):
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _iter_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_strings(value)
    elif isinstance(node, str):
        yield node


def _check(checks: List[Dict[str, Any]], check_id: str, ok: bool,
           detail: str, evidence: Optional[Mapping[str, Any]] = None) -> None:
    checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                   "detail": detail, "evidence": dict(evidence or {})})


def _evaluate(plan: Mapping[str, Any], *, plan_sha256: str,
              freeze_record: Optional[Mapping[str, Any]],
              m0: Mapping[str, Any], freeze: Mapping[str, Any],
              gas_split: Mapping[str, Any]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    _check(checks, "plan_status_pre_registered",
           plan.get("status") == "pre_registered_before_run"
           and plan.get("task") == "gas",
           "计划必须为 pre_registered_before_run 且 task=gas",
           {"status": plan.get("status"), "task": plan.get("task")})
    expected_sha = None
    if freeze_record:
        expected_sha = _norm(freeze_record.get("plan_sha256"))
    _check(checks, "plan_sha256_matches_freeze_record",
           expected_sha is not None and plan_sha256 == expected_sha,
           "计划文件 sha256 必须与冻结记录一致（冻结后不得修改）",
           {"plan_sha256": "sha256:" + plan_sha256, "freeze_record": expected_sha})
    # 初始制品与冻结身份
    initial = plan.get("initial_artifact") or {}
    frozen_gas = (freeze.get("models") or {}).get("gas") or {}
    artifact = frozen_gas.get("artifact") or {}
    m0_sha = _sha256_file(M0_MANIFEST)
    freeze_sha = _sha256_file(FREEZE_MANIFEST)
    _check(checks, "initial_artifact_matches_d0_4",
           _norm(initial.get("sha256")) == FROZEN_INITIAL_SHA
           and _norm(artifact.get("sha256")) == FROZEN_INITIAL_SHA
           and _norm(initial.get("path")).endswith(_norm(artifact.get("path")))
           and (REPO / _norm(initial.get("path"))).is_file()
           and _sha256_file(REPO / _norm(initial.get("path"))) == FROZEN_INITIAL_SHA,
           "初始制品必须是 D0-4 冻结官方 MLP（sha256 fd1e08b2…c757）且文件字节一致",
           {"plan_initial_sha256": initial.get("sha256"),
            "freeze_artifact_sha256": artifact.get("sha256"),
            "file_sha256": "sha256:" + _sha256_file(
                REPO / _norm(initial.get("path"))) if (REPO / _norm(initial.get("path"))).is_file()
            else None})
    _check(checks, "freeze_and_m0_manifest_identity",
           _norm(freeze.get("manifest_source", {}).get("sha256")) == m0_sha
           and _norm(initial.get("m0_manifest_sha256")) == m0_sha
           and _norm(initial.get("freeze_manifest")).endswith(
               "freeze-manifest-20261111T172403Z.json"),
           "M0 清单 sha256 与冻结清单 manifest_source 一致；计划登记一致",
           {"m0_manifest_sha256": "sha256:" + m0_sha,
            "freeze_manifest_sha256": "sha256:" + freeze_sha})
    # 事件序
    events = list((plan.get("event_rounds") or {}).get("dev_events") or [])
    got = [(str(item.get("event_id")), str(item.get("unit_id")),
            int(item.get("order")), None) for item in events]
    expected = [(eid, uid, order, rows) for eid, uid, order, rows in EXPECTED_EVENTS]
    events_ok = (
        len(events) == len(expected)
        and all(got[i][0] == expected[i][0] and got[i][1] == expected[i][1]
                and got[i][2] == expected[i][2] for i in range(len(expected)))
        and all(int(item.get("fit_eligible_from_round")) == int(item.get("order"))
                for item in events)
        and all(item.get("role") == "dev_stream" for item in events)
        and all(item.get("prediction_seal") == "before_label_release"
                and item.get("label_release") == "after_verified_seal" for item in events))
    _check(checks, "event_round_sequence_frozen", events_ok,
           "D1..D6 = batch3..batch8，order=1..6，fit_eligible_from_round==order，先封存后释放标签",
           {"events": got})
    # 数据行数与角色
    roles = plan.get("roles") or {}
    expected_rows = {
        "init_fit": int(roles.get("init_fit", {}).get("expected_rows") or -1),
        "init_valid_or_dev": int(roles.get("dev_stream", {}).get("expected_rows") or -1),
        "old_domain_audit": int(roles.get("old_domain_audit", {}).get("expected_rows") or -1),
        "locked_final": int(roles.get("locked_final", {}).get("expected_rows") or -1),
    }
    rows_ok = (expected_rows["init_fit"] == 1349
               and expected_rows["init_valid_or_dev"] == 8151
               and expected_rows["old_domain_audit"] == 340
               and expected_rows["locked_final"] == 4070
               and (roles.get("locked_final", {}).get("expected_rows_by_unit") or {})
               == {"gas.batch9": 470, "gas.batch10": 3600})
    _check(checks, "role_row_counts_frozen", rows_ok,
           "init_fit=1349、old_domain_audit=340、dev=8151、locked_final=470+3600=4070",
           expected_rows)
    units = {
        role: sorted(roles.get(role, {}).get("unit_ids") or [])
        for role in ("init_fit", "dev_stream", "candidate_gate", "locked_final",
                     "old_domain_audit")
    }
    disjoint_ok = (
        units["locked_final"] == ["gas.batch10", "gas.batch9"]
        and not set(units["init_fit"]) & set(units["dev_stream"])
        and not set(units["init_fit"]) & set(units["locked_final"])
        and not set(units["dev_stream"]) & set(units["locked_final"])
        and units["candidate_gate"] == [])
    _check(checks, "role_units_disjoint_and_frozen", disjoint_ok,
           "init_fit=batch1/2、dev=batch3–8、locked=batch9/10、无静态门控块；单位互斥",
           units)
    rule = (list(plan.get("holdout_rules") or []) or [{}])[0]
    split_rule = (list(gas_split.get("holdout_rules") or []) or [{}])[0]
    holdout_ok = (float(rule.get("fraction", -1)) == float(split_rule.get("fraction", -2))
                  and str(rule.get("salt")) == str(split_rule.get("salt"))
                  and int(rule.get("seed", -1)) == int(split_rule.get("seed", -2)))
    _check(checks, "holdout_rule_matches_gas_split", holdout_ok,
           "old_domain_b12 留出规则（fraction/salt/seed）与既有 gas.json 完全一致",
           {"plan_rule": rule, "gas_split_rule": split_rule})
    # 锁定终测
    locked = roles.get("locked_final") or {}
    _check(checks, "locked_final_metadata_only",
           bool(locked.get("must_not_open")) is True
           and locked.get("fit_eligible") is False
           and locked.get("replay_eligible") is False
           and locked.get("tunable_for_strategy") is False
           and locked.get("label_access") == "after_final_scoring_only",
           "batch9/10 只登记元信息：不装载、不可训练/回放/调参",
           {key: locked.get(key) for key in ("must_not_open", "fit_eligible",
                                             "replay_eligible", "tunable_for_strategy",
                                             "label_access")})
    # 候选训练配置
    policy = plan.get("candidate_policy") or {}
    optimizer = policy.get("optimizer") or {}
    checkpoint = policy.get("checkpoint") or {}
    candidate_ok = (
        int(policy.get("epochs", -1)) == 5
        and float(policy.get("learning_rate", -1)) == 0.003
        and int(policy.get("batch_size", -1)) == 128
        and int(policy.get("seed", -1)) == 42
        and list(policy.get("trainable_tensors") or []) == ["w2", "b2"]
        and {"w1", "b1", "mean", "scale"}.issubset(
            set(policy.get("frozen_tensors") or []))
        and optimizer.get("name") == "Adam"
        and float(optimizer.get("beta1", -1)) == 0.9
        and float(optimizer.get("beta2", -1)) == 0.999
        and float(optimizer.get("epsilon", -1)) == 1e-8
        and float(optimizer.get("gradient_clip_norm", -1)) == 5.0
        and str(checkpoint.get("format")) == "contest.cpu-mlp.v1")
    _check(checks, "candidate_head_only_config_frozen", candidate_ok,
           "仅更新 w2/b2；epochs=5、lr=0.003、batch_size=128、seed=42、Adam(beta1=.9,beta2=.999,eps=1e-8,clip=5)；官方 contest.cpu-mlp.v1",
           {"candidate_policy": {key: policy.get(key) for key in
                                 ("epochs", "learning_rate", "batch_size", "seed",
                                  "trainable_tensors", "frozen_tensors")},
            "optimizer": optimizer, "checkpoint_format": checkpoint.get("format")})
    # 样本规则
    sample = plan.get("sample_rule") or {}
    _check(checks, "sample_rule_frozen",
           int(sample.get("per_class_cap", -1)) == 400
           and str(sample.get("salt")) == "zxe-mlp-e0e2-classcap-2026-11-12"
           and "sha256" in str(sample.get("cap_ordering")) + str(sample.get("ranking")),
           "逐类上限 400，确定性 sha256 排序 salt=zxe-mlp-e0e2-classcap-2026-11-12",
           {"per_class_cap": sample.get("per_class_cap"), "salt": sample.get("salt")})
    # 触发规则
    trigger = plan.get("trigger_rule") or {}
    clauses = {str(item.get("id")): item for item in trigger.get("any_of") or []}
    limits = trigger.get("limits") or {}
    trigger_ok = (
        "class4_recall_low" in clauses and "macro_f1_low" in clauses
        and "class1_precision_low" in clauses
        and "0.50" in str(clauses.get("class4_recall_low", {}).get("condition"))
        and "0.62" in str(clauses.get("macro_f1_low", {}).get("condition"))
        and "0.60" in str(clauses.get("class1_precision_low", {}).get("condition"))
        and int(limits.get("max_candidates_per_event", -1)) == 1
        and int(limits.get("max_total_candidates", -1)) == 3)
    _check(checks, "trigger_rule_frozen", trigger_ok,
           "触发：class4 support>=20 且 recall<=0.50，或 macro_f1<=0.62，或 class1 precision<=0.60；单事件≤1、总候选≤3",
           {"clauses": clauses, "limits": limits})
    # 门控规则
    gate = plan.get("gate_rule") or {}
    support = gate.get("support_conditions") or {}
    delta = gate.get("delta_conditions") or {}
    gate_ok = (
        int(support.get("min_samples", -1)) == 100
        and int(support.get("min_class4_support", -1)) == 20
        and int(support.get("min_class1_support", -1)) == 20
        and float(delta.get("delta_macro_f1_min", -1)) == 0.02
        and float(delta.get("delta_recall_class4_min", -1)) == 0.05
        and float(delta.get("precision_class4_min", -1)) == 0.25
        and float(delta.get("delta_recall_class1_min", -2)) == -0.10)
    _check(checks, "gate_rule_frozen", gate_ok,
           "门控：n>=100、class4/class1 support>=20；Δmacro_f1>=+0.02、Δrecall_class4>=+0.05、precision_class4>=0.25、Δrecall_class1>=-0.10",
           {"support_conditions": support, "delta_conditions": delta})
    # 晋升/回退/预算
    promotion = plan.get("promotion_rule") or {}
    rollback = plan.get("rollback_rule") or {}
    budget = plan.get("budget") or {}
    rules_ok = (
        int(promotion.get("max_promotions", -1)) == 2
        and "PASS" in str(promotion.get("condition"))
        and int(budget.get("max_candidates_per_event", -1)) == 1
        and int(budget.get("max_total_candidates", -1)) == 3
        and int(budget.get("max_promotions", -1)) == 2
        and int(budget.get("max_rollbacks", -1)) == 1
        and float(rollback.get("drop_threshold", rollback.get("trigger_threshold", -1))) == 0.02
        and int(rollback.get("max_rollbacks", -1)) == 1)
    _check(checks, "promotion_rollback_budget_frozen", rules_ok,
           "晋升≤2、回退≤1（E2 < E0-0.02）；候选≤3、单事件≤1",
           {"promotion_rule": promotion, "rollback_rule": rollback, "budget": budget})
    # 指标政策
    metric = plan.get("metric_policy") or {}
    _check(checks, "metric_policy_frozen",
           metric.get("metric_policy_id") == "gas-fixed6-r2"
           and list(metric.get("labels") or []) == [1, 2, 3, 4, 5, 6]
           and metric.get("average") == "macro"
           and int(metric.get("zero_division", -1)) == 0,
           "固定六类指标政策 metric_policy_id=gas-fixed6-r2（labels=1..6, average=macro, zero_division=0）",
           {key: metric.get(key) for key in ("metric_policy_id", "labels", "average",
                                             "zero_division")})
    # 无绝对路径
    absolute_hits = []
    for text in _iter_strings(plan):
        if len(text) >= 3 and text[1:3] == ":\\":
            absolute_hits.append(text)
        elif "D:\\\\zhixun-engine" in text or "C:\\\\" in text:
            absolute_hits.append(text)
    _check(checks, "no_hardcoded_local_paths", not absolute_hits,
           "计划字符串中无本机绝对路径（数据根由 --data-root/ZHIXUN_DATA_ROOT 提供）",
           {"hits": absolute_hits[:5]})
    # 评测范围声明
    _check(checks, "evidence_and_scope_declared",
           plan.get("evidence_class") == "A_SIMULATED"
           and plan.get("not_independent_final") is True
           and "no_cloud" in (plan.get("task_binding") or {}),
           "证据类别 A_SIMULATED、非独立终测、禁止云端写入已声明",
           {"evidence_class": plan.get("evidence_class"),
            "not_independent_final": plan.get("not_independent_final")})
    return checks


def validate_plan(plan_path: Path = DEFAULT_PLAN,
                  freeze_record_path: Path = DEFAULT_FREEZE_RECORD,
                  *, expected_plan_sha256: Optional[str] = None) -> Dict[str, Any]:
    plan_raw = Path(plan_path).read_bytes()
    plan_sha = _sha256_bytes(plan_raw)
    plan = json.loads(plan_raw.decode("utf-8"))
    freeze_record = (_read_json(freeze_record_path)
                     if Path(freeze_record_path).is_file() else None)
    m0 = _read_json(M0_MANIFEST)
    freeze = _read_json(FREEZE_MANIFEST)
    gas_split = _read_json(GAS_SPLIT)
    protocol = _read_json(PROTOCOL)
    checks = _evaluate(plan, plan_sha256=plan_sha, freeze_record=freeze_record,
                       m0=m0, freeze=freeze, gas_split=gas_split)
    if expected_plan_sha256 is not None:
        _check(checks, "plan_sha256_matches_cli_expectation",
               plan_sha == _norm(expected_plan_sha256),
               "计划 sha256 与调用方冻结期望一致",
               {"expected": expected_plan_sha256, "actual": plan_sha})
    # 负向自检：人为篡改必须被拒绝（证明校验器不是恒真）
    negative_tests: List[Dict[str, Any]] = []

    def negative_probe(test_id: str, mutate, expected_failed: str) -> None:
        tampered = copy.deepcopy(plan)
        mutate(tampered)
        try:
            tampered_raw = json.dumps(tampered, ensure_ascii=False,
                                      sort_keys=True).encode("utf-8")
            tampered_checks = _evaluate(
                tampered, plan_sha256=plan_sha, freeze_record=freeze_record,
                m0=m0, freeze=freeze, gas_split=gas_split)
            failed = [item["id"] for item in tampered_checks
                      if item["status"] != "PASS"]
            ok = expected_failed in failed
        except Exception as exc:  # noqa: BLE001 - 负向用例的异常也算拒绝
            failed = ["EXCEPTION:{}".format(type(exc).__name__)]
            ok = True
        negative_tests.append({"test_id": test_id, "expected_failed_check": expected_failed,
                               "failed_checks": failed, "rejected": bool(ok)})

    negative_probe("tampered_total_candidates", lambda payload: payload["budget"].update(
        {"max_total_candidates": 9}), "promotion_rollback_budget_frozen")
    negative_probe("tampered_event_order", lambda payload: payload["event_rounds"][
        "dev_events"][0].update({"unit_id": "gas.batch4"}), "event_round_sequence_frozen")
    negative_probe("tampered_locked_role", lambda payload: payload["roles"][
        "locked_final"].update({"fit_eligible": True}), "locked_final_metadata_only")
    negative_probe("tampered_epochs", lambda payload: payload["candidate_policy"].update(
        {"epochs": 3}), "candidate_head_only_config_frozen")
    negative_tests_ok = all(item["rejected"] for item in negative_tests)
    _check(checks, "validator_negative_selftests", negative_tests_ok,
           "篡改预算/事件序/锁定角色/训练 epoch 时校验器必须 FAIL（负向自检）",
           {"tests": negative_tests})
    overall = all(item["status"] == "PASS" for item in checks)
    return {
        "schema": "zxe-plan-validation/1.0",
        "validator": "validate_gas_e0e2_plan",
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_path": str(Path(plan_path).resolve()),
        "plan_sha256": "sha256:" + plan_sha,
        "plan_id": plan.get("plan_id"),
        "plan_version": plan.get("plan_version"),
        "freeze_record_path": (str(Path(freeze_record_path).resolve())
                               if Path(freeze_record_path).is_file() else None),
        "status": "PASS" if overall else "FAIL",
        "summary": {"checks_total": len(checks),
                    "checks_pass": sum(1 for item in checks if item["status"] == "PASS"),
                    "failed": [item["id"] for item in checks
                               if item["status"] != "PASS"]},
        "checks": checks,
        "identity": {
            "m0_manifest_sha256": "sha256:" + _sha256_file(M0_MANIFEST),
            "freeze_manifest_sha256": "sha256:" + _sha256_file(FREEZE_MANIFEST),
            "gas_split_sha256": "sha256:" + _sha256_file(GAS_SPLIT),
            "protocol_sha256": "sha256:" + _sha256_file(PROTOCOL),
            "protocol_version": protocol.get("protocol_version"),
        },
        "scope_note": "校验器只读工程内配置/清单元信息；不读取 ZHIXUN_DATA_ROOT 下任何 batch 文件。",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(DEFAULT_PLAN))
    parser.add_argument("--freeze-record", default=str(DEFAULT_FREEZE_RECORD))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--expected-plan-sha256", default=None)
    args = parser.parse_args(argv)
    try:
        report = validate_plan(Path(args.plan), Path(args.freeze_record),
                               expected_plan_sha256=args.expected_plan_sha256)
    except Exception as exc:  # noqa: BLE001 - 校验失败也写证据
        report = {"schema": "zxe-plan-validation/1.0", "status": "FAIL",
                  "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "error_type": type(exc).__name__, "error": str(exc),
                  "summary": {"checks_total": 0, "checks_pass": 0,
                              "failed": ["EXCEPTION"]}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({"status": report.get("status"),
                      "report": str(out_path),
                      "failed": (report.get("summary") or {}).get("failed")},
                     ensure_ascii=False))
    return 0 if report.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
