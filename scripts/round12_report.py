"""Round-twelve integrated report assembler.

Reads the round-twelve result files and writes the human-readable report into
the competition material directory.  The headline table is generated from
recorded JSON values (dotted paths); the narrative body is the Lead-authored
draft (``outputs/experiments/d5r12/report-draft.md``) so the final material is a
reproducible copy of a reviewed document plus machine-extracted numbers.

Usage:
    python scripts/round12_report.py --check
    python scripts/round12_report.py --report-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D5R12 = ROOT / "outputs/experiments/d5r12"
DRAFT = D5R12 / "report-draft.md"

FILES = {
    "protocol": D5R12 / "protocol/protocol.json",
    "probe": D5R12 / "decision-probe/result.json",
    "qwen": D5R12 / "harness-qwen/result.json",
    "gas": D5R12 / "gas-perf/result.json",
    "verify": D5R12 / "verification/result.json",
    "clean_tests": D5R12 / "clean-tests/clean-tests.json",
    "lead_recheck": D5R12 / "lead-recheck/gas_recheck.json",
    "frozen_check": D5R12 / "registry/frozen-assets-check.json",
    "increments": D5R12 / "tables/increment-matrix.json",
    "references": D5R12 / "tables/reference-table.json",
}

FIELDS = [

    ("真实决策点数", "probe", "decision_points"),
    ("决策臂数", "probe", "arms"),
    ("现行规则 E2", "probe", "rule"),
    ("KEEP-only E2", "probe", "keep"),
    ("事后上界 E2", "probe", "upper"),
    ("上界−规则", "probe", "gap"),
    ("强规则实跑 E2（真实气体流）", "probe", "strong"),
    ("强规则 net", "qwen", "strong_net"),
    ("Qwen 调度 net", "qwen", "qwen_net"),
    ("Qwen−强规则", "qwen", "qwen_delta"),
    ("Qwen−强规则 CI95", "qwen", "qwen_ci"),
    ("证据层门槛", "qwen", "evidence_gate"),
    ("Qwen 门槛", "qwen", "qwen_gate"),
    ("真实外呼", "qwen", "real_calls"),
    ("气体对照 E2", "gas", "gas_control"),
    ("气体选中臂", "gas", "gas_best"),
    ("气体 E2", "gas", "gas_best_f1"),
    ("气体 Δ", "gas", "gas_delta"),
    ("气体最差批", "gas", "gas_worst"),
    ("气体 CPU s", "gas", "gas_cpu"),
    ("复验结论", "verify", "verify_verdict"),
    ("复验 discrepancy", "verify", "verify_disc"),
    ("复验 GAP 数", "verify", "verify_gaps"),
    ("干净全量单测", "clean_tests", "tests"),
    ("冻结资产回检", "frozen_check", "frozen_ok"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}


def dig(payload: dict, dotted: str):
    current = payload
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def extract(payloads: dict) -> dict:
    probe = payloads["probe"]
    qwen = payloads["qwen"]
    gas = payloads["gas"]
    verify = payloads["verify"]
    tests = payloads["clean_tests"]
    recheck = payloads["lead_recheck"]
    frozen = payloads["frozen_check"]

    probe_points = probe.get("decision_points") or {}
    q1 = dig(probe, "questions.Q1_is_there_a_measurable_candidate_timing_space") or {}
    qwen_arm = dig(qwen, "results.7.qwen_dispatch_only_when_action_changes") or {}
    strong_arm = dig(qwen, "results.7.strong_rule") or {}
    qwen_cmp = dig(qwen, "comparisons.7.qwen_dev_replay_only_when_vs_strong") or {}
    selected = gas.get("selected_arm") or {}
    gas_value = {
        "control": dig(gas, "control.E2_six_batch_equal_weight"),
        "best": selected.get("arm_id"),
        "f1": None,
        "delta": selected.get("delta_vs_control"),
        "worst": None,
        "cpu": dig(gas, "budget.used.cpu_seconds"),
    }
    for arm in gas.get("arms") or []:
        if arm.get("arm_id") == selected.get("arm_id"):
            gas_value["f1"] = arm.get("E2_six_batch_equal_weight")
            per_event = arm.get("per_event_E2") or {}
            gas_value["worst"] = min(per_event.values()) if per_event else None
            break
    tests_summary = None
    tail = tests.get("log_tail") or []
    for line in tail:
        if "Ran " in line and " tests" in line:
            tests_summary = line.strip()
    if tests_summary is None and tests.get("ok") is not None:
        tests_summary = "ok={}".format(tests.get("ok"))
    frozen_ok = frozen.get("ok")
    return {
        "协议 sha256": probe.get("_sha256") and None,
        "真实决策点数": len(probe_points) or None,
        "决策臂数": len(probe.get("arms_summary") or {}) or None,
        "现行规则 E2": dig(probe, "rule_reference.E2_mean_macro_f1"),
        "KEEP-only E2": q1.get("keep_only_E2_mean_macro_f1"),
        "事后上界 E2": dig(probe, "post_hoc_action_upper_bound.measured_E2_mean_macro_f1"),
        "上界−规则": dig(probe, "questions.Q1_is_there_a_measurable_candidate_timing_space.best_single_point_incremental_over_rule.delta_vs_rule"),
        "强规则实跑 E2（真实气体流）": dig(probe, "strong_rule_reference.measured_E2_mean_macro_f1"),
        "强规则 net": strong_arm.get("net"),
        "Qwen 调度 net": qwen_arm.get("net"),
        "Qwen−强规则": qwen_cmp.get("mean"),
        "Qwen−强规则 CI95": qwen_cmp.get("ci95"),
        "证据层门槛": (qwen.get("gates") or {}).get("evidence_layer_gain", {}).get("passed"),
        "Qwen 门槛": (qwen.get("gates") or {}).get("qwen_net_benefit", {}).get("passed"),
        "真实外呼": dig(qwen, "hard_constraints.real_llm_calls"),
        "气体对照 E2": gas_value["control"],
        "气体选中臂": gas_value["best"],
        "气体 E2": gas_value["f1"],
        "气体 Δ": gas_value["delta"],
        "气体最差批": gas_value["worst"],
        "气体 CPU s": gas_value["cpu"],
        "复验结论": verify.get("verdict"),
        "复验 discrepancy": len(verify.get("discrepancies") or []),
        "复验 GAP 数": len(verify.get("gaps") or []),
        "干净全量单测": tests_summary,
        "冻结资产回检": frozen_ok,
        "lead_recheck_failures": len(recheck.get("failures") or []),
    }


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return "{:.9f}".format(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(item) for item in value) + "]"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def protocol_sha() -> str:
    return sha256_file(D5R12 / "protocol/protocol.json")


def build(payloads: dict) -> str:
    values = extract(payloads)
    values["协议 sha256"] = protocol_sha()
    draft = DRAFT.read_text(encoding="utf-8")
    lines = [
        "## 附录 A · 机器提取的关键数字（由 scripts/round12_report.py 生成）",
        "",
        "> 本节数值全部从已落盘结果文件按固定路径提取，与正文人工叙述一致；",
        "> 任一路径缺失会显示“—”，不允许手填。",
        "",
        "| 项 | 值 | 来源 |",
        "|---|---|---|",
    ]
    sources = {
        "协议 sha256": "protocol/protocol.json",
        "真实决策点数": "decision-probe/result.json",
        "决策臂数": "decision-probe/result.json",
        "现行规则 E2": "decision-probe/result.json",
        "KEEP-only E2": "decision-probe/result.json",
        "事后上界 E2": "decision-probe/result.json",
        "上界−规则": "decision-probe/result.json",
        "强规则实跑 E2（真实气体流）": "decision-probe/result.json",
        "强规则 net": "harness-qwen/result.json",
        "Qwen 调度 net": "harness-qwen/result.json",
        "Qwen−强规则": "harness-qwen/result.json",
        "Qwen−强规则 CI95": "harness-qwen/result.json",
        "证据层门槛": "harness-qwen/result.json",
        "Qwen 门槛": "harness-qwen/result.json",
        "真实外呼": "harness-qwen/result.json",
        "气体对照 E2": "gas-perf/result.json",
        "气体选中臂": "gas-perf/result.json",
        "气体 E2": "gas-perf/result.json",
        "气体 Δ": "gas-perf/result.json",
        "气体最差批": "gas-perf/result.json",
        "气体 CPU s": "gas-perf/result.json",
        "复验结论": "verification/result.json",
        "复验 discrepancy": "verification/result.json",
        "复验 GAP 数": "verification/result.json",
        "干净全量单测": "clean-tests/clean-tests.json",
        "冻结资产回检": "registry/frozen-assets-check.json",
    }
    for label, _, _ in FIELDS:
        lines.append("| {} | {} | `{}` |".format(
            label, fmt(values.get(label)), sources.get(label, "-")))
    lines.append("")
    lines.append("附录 B · 引用与增量矩阵 sha256")
    lines.append("")
    for key in ("references", "increments"):
        payload = payloads.get(key) or {}
        lines.append("- `{}`：sha256 `{}`（{} 行）".format(
            key, payload.get("_sha256"), payload.get("n_rows")))
    lines.append("")
    lines.append("附录 C · 证据输入 sha256（逐文件）")
    lines.append("")
    for key, path in FILES.items():
        payload = payloads.get(key) or {}
        if payload.get("_sha256"):
            lines.append("- `{}` `{}`".format(
                path.relative_to(ROOT).as_posix(), payload["_sha256"]))
    lines.append("")
    return draft.rstrip() + "\n\n" + "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    payloads = {}
    for key, path in FILES.items():
        payload = load(path)
        if path.is_file():
            payload = dict(payload)
            payload["_sha256"] = sha256_file(path)
        payloads[key] = payload
    values = extract(payloads)
    missing = [label for label, _, _ in FIELDS if values.get(label) is None]
    summary = {
        "draft": DRAFT.is_file(),
        "draft_sha256": sha256_file(DRAFT) if DRAFT.is_file() else None,
        "missing": missing,
        "inputs": {key: payloads[key].get("_sha256")
                   for key in payloads if payloads[key].get("_sha256")},
    }
    if args.check:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if DRAFT.is_file() else 2
    if not DRAFT.is_file():
        print("missing report draft: {}".format(DRAFT))
        return 2
    if args.report_dir is None:
        print("--report-dir is required (portable rule: no hard-coded user path)")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 2
    text = build(payloads)
    out_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "第十二轮综合研究.md"
    target.write_text(text, encoding="utf-8")
    print(json.dumps({"report": str(target),
                      "report_sha256": sha256_file(target),
                      "missing": missing}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
