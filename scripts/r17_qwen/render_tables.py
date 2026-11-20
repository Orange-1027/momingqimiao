"""Render the numeric tables of deliverables 07/08 from the machine JSON.

Writes ``qwen/runs/report-tables.md`` (one table per evidence block) so the
markdown deliverables can be checked against ``r17-qwen-summary.json`` without
hand-copying numbers.  No network call.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, dict):
        return "/".join(str(value[key]) for key in (("p0", "p50", "p90", "p100")))
    return str(value)


def main() -> int:
    summary = live.read_json(live.QROOT / "r17-qwen-summary.json")
    audit = live.read_json(live.QROOT / "token-entry-audit.json")
    ledger = live.read_json(live.EVID / "ledger-audit.json")
    lines = ["# R17 Qwen 数值表（由 report-tables.py 从机器 JSON 生成）", ""]

    lines += ["## 表 A · 预算台账", "",
              "| limit | used | remaining | batches | max/batch |",
              "|---|---|---|---|---|"]
    budget = summary["budget"]
    lines.append("| {} | {} | {} | {} | {} |".format(
        budget["limit"], budget["used"], budget["remaining"],
        ", ".join("{}={}".format(k, v) for k, v in budget["batches"].items()),
        budget["max_calls_per_batch"]))
    lines += ["", "ledger sha256 = `{}`, token totals = input {} / output {} / total {}".format(
        ledger["ledger_sha256"], ledger["token_totals"]["input_tokens"],
        ledger["token_totals"]["output_tokens"],
        ledger["token_totals"]["total_tokens"]), ""]

    lines += ["## 表 B · P0-2 真实档位矩阵（每格 n=1）", "",
              "| 模型 | max_tokens | thinking | n | 截断率 | 合法率 | 输出 tokens(p0/p50/p90/p100) | 延迟 ms(p50/p90) |",
              "|---|---|---|---|---|---|---|---|"]
    for key, value in summary["budget_matrix"].items():
        model, tier, thinking = key.split("|")
        out = value["output_tokens_quantiles"] or {}
        latency = value["latency_ms_quantiles"] or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {}/{}/{}/{} | {}/{} |".format(
            model, tier, thinking.replace("thinking_", ""), value["n"],
            value["truncation_rate"], value["valid_rate"],
            out.get("p0"), out.get("p50"), out.get("p90"), out.get("p100"),
            latency.get("p50"), latency.get("p90")))
    lines.append("")

    lines += ["## 表 C · P0-3 证据契约（按提示词版本/模型/数据集）", "",
              "| 分组 | n | 合法率 | JSON可解析 | INVALID_EVIDENCE_REFERENCES | 发生率 | 输出 tok p50/p100 |",
              "|---|---|---|---|---|---|---|"]
    contract = summary["evidence_contract"]
    for key in sorted(contract):
        if key == "paired_fixed_vs_frozen":
            continue
        value = contract[key]
        out = value["output_tokens_quantiles"] or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {}/{} |".format(
            key, value["n"], value["valid_rate"], value["json_parsed"],
            value["invalid_evidence_references"],
            value["invalid_evidence_references_rate"],
            out.get("p50"), out.get("p100")))
    lines.append("")

    lines += ["## 表 D · fixed vs frozen 同 payload 配对", "",
              "| 模型 | payload | 证据类 | fixed 结果 | frozen 结果 | fixed 输出tok | frozen 输出tok |",
              "|---|---|---|---|---|---|---|"]
    paired = contract.get("paired_fixed_vs_frozen", {})
    for key in sorted(paired):
        value = paired[key]
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            key.split("|")[0], key.split("|", 1)[1], value["evidence_class"],
            value["fixed_failure_class"], value["frozen_failure_class"],
            value["fixed_output_tokens"], value["frozen_output_tokens"]))
    lines.append("")

    lines += ["## 表 E · 强规则 / 4B / 27B 公平对照（同一 evidence+menu）", "",
              "| 方案 | n | 合法率 | invalid refs 率 | 输出 tok 分位 | 延迟 p50 ms | 与强规则动作一致 |",
              "|---|---|---|---|---|---|---|"]
    fairness = summary["fairness"]
    consistency = fairness.get("semantic_consistency", {})
    for name, key in (("strong_rule", "strong_rule"), ("27B fixed", "27b_fixed"),
                      ("27B frozen", "27b_frozen"), ("4B fixed", "4b_fixed"),
                      ("4B frozen", "4b_frozen")):
        value = fairness["targets"].get(key, {})
        if key == "strong_rule":
            lines.append("| {} | {} | {} | — | 0 | {} | 6/6（规则基准） |".format(
                name, value.get("n"), value.get("valid_rate"),
                value.get("latency_ms_mean")))
            continue
        stats_key = key.replace("_", "|", 1)
        counter = consistency.get(stats_key, {})
        out = value.get("output_tokens_quantiles") or {}
        latency = value.get("latency_ms_quantiles") or {}
        lines.append("| {} | {} | {} | {} | {}/{}/{}/{} | {} | {}/{} |".format(
            name, value.get("n"), value.get("valid_rate"),
            value.get("invalid_evidence_references_rate"),
            out.get("p0"), out.get("p50"), out.get("p90"), out.get("p100"),
            latency.get("p50"), counter.get("agree", 0), counter.get("usable", 0)))
    lines.append("")

    lines += ["## 表 F · P0-1 Token 入口审计（四类）", "",
              "| 类别 | 条数 |", "|---|---|"]
    for name, count in sorted(audit["by_class"].items()):
        lines.append("| {} | {} |".format(name, len(count)))
    lines += ["", "verified = {}/{}；scan uncovered = {}；min(1024)在实时调用链 = {}；"
              "DECISION_TOKEN_LIMIT 仍是有效决策请求 = {}；parse_object(...,2048) = {}；"
              "WAIT min(32) = {}".format(
                  audit["verified_count"], audit["total_count"],
                  audit["scan"]["uncovered_count"],
                  audit["questions"]["min_1024_in_live_call_chain"]["still_present_in_code"],
                  audit["questions"]["decision_256_effective_request"]["still_present_in_code"],
                  audit["questions"]["parse_object_2048_active"]["still_present_in_code"],
                  audit["questions"]["wait_probe_min32_active"]["still_present_in_code"]), ""]

    lines += ["## 表 G · 失败分类（30 次真实调用的粗分类）", "",
              "| 代码 | 次数 |", "|---|---|"]
    for code, count in summary["failure_taxonomy"]["observed_totals"].items():
        lines.append("| {} | {} |".format(code, count))
    lines.append("")

    path = live.QROOT / "runs" / "report-tables.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
