"""Round-twelve reference table and increment matrix.

Builds two auditable tables:

* ``reference-table``  - results inherited from earlier rounds that round twelve
  re-uses or compares against (path-verified, sha256-recorded, numbers pulled
  from the recorded files rather than typed by hand).
* ``increment-matrix`` - what round twelve adds, with the exact evidence files
  and recorded numbers.

Read-only with respect to every referenced file.  Usage:
    python scripts/round12_tables.py            # build both tables
    python scripts/round12_tables.py --check    # verify evidence paths only
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r12/tables"
D5R12 = ROOT / "outputs/experiments/d5r12"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evidence(*paths: str) -> list[dict]:
    rows = []
    for rel in paths:
        path = ROOT / rel
        if path.is_file():
            rows.append({"path": rel, "exists": True,
                         "bytes": path.stat().st_size,
                         "sha256": sha256_file(path)})
        else:
            rows.append({"path": rel, "exists": False})
    return rows


def load(rel: str) -> dict:
    path = ROOT / rel
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def dig(payload: dict, dotted: str):
    current = payload
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def build_references() -> dict:
    rows = []

    def add(row):
        rows.append(row)

    add({
        "id": "R10-DECISION-ARCHIVE",
        "dimension": "Qwen 真实响应档案（合成决策流，解析器规范化后）",
        "claim": ("R10 的真实 Qwen 响应档案可复核，是本轮唯一真实响应来源；"
                  "强数值规则 0.37582 / 同文本规则 0.36568 / 原始 Qwen 0.30924 / "
                  "证据修复后 0.36568。"),
        "evidence": evidence(
            "outputs/experiments/d5r10/decision-normalized/result.json",
            "outputs/experiments/d5r10/decision-normalized/status.json",
            "outputs/experiments/d5r10/decision/calls/raw/0000.json"),
        "sources": evidence("scripts/round10_decision.py"),
        "numbers_exact": {
            "numeric_net": dig(load(
                "outputs/experiments/d5r10/decision-normalized/result.json"),
                "numeric.net"),
            "lexical_net": dig(load(
                "outputs/experiments/d5r10/decision-normalized/result.json"),
                "lexical.net"),
            "raw_net": dig(load(
                "outputs/experiments/d5r10/decision-normalized/result.json"),
                "raw.net"),
            "repair_both_net": dig(load(
                "outputs/experiments/d5r10/decision-normalized/result.json"),
                "repair_both.net"),
        },
        "risk": "合成决策流，非工业流；1 训练位/已知窗口环境",
        "evidence_class": "SYNTHETIC_ONLY",
    })
    add({
        "id": "R11-HARNESS-QWEN",
        "dimension": "历史条件多训练位转移（合成机制）与无效历史负对照",
        "claim": ("有效历史增益 +0.04766、无效历史 -0.04253，但 h2m 相对 R10 "
                  "强数值规则 +0.00192（CI 跨 0）→ 无可靠对外增量。"),
        "evidence": evidence(
            "outputs/experiments/d5r11/harness-qwen/result.json",
            "outputs/experiments/d5r11/harness-qwen/README.md"),
        "sources": evidence("scripts/round11_harness_qwen.py"),
        "numbers_exact": {
            "h2m": dig(load("outputs/experiments/d5r11/harness-qwen/result.json"),
                       "counterfactuals.h2m.mean_effect_vs_wait"),
            "history_effect": dig(load(
                "outputs/experiments/d5r11/harness-qwen/result.json"),
                "counterfactuals.h2m.mean_history_effect_vs_fresh"),
            "invalid_history_effect": dig(load(
                "outputs/experiments/d5r11/harness-qwen/result.json"),
                "counterfactuals.h2m_invalid_flipped.mean_history_effect_vs_fresh"),
        },
        "risk": "SYNTHETIC_ONLY；未扣远端成本；无真实流复验",
        "evidence_class": "SYNTHETIC_ONLY",
    })
    add({
        "id": "R11-GAS-BASELINE",
        "dimension": "气体官方父链两种数据时点（batch2 首轮可用 vs 后释放）",
        "claim": ("S1 0.619301 / S2 0.596353，差 -0.022948；S2 缺 data-release "
                  "阶段，只有 driver 级等价对照。"),
        "evidence": evidence(
            "outputs/experiments/d5r11/gas-frontier/result.json",
            "outputs/experiments/d5r11/gas-frontier/README.md",
            "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available/gas-frontier-run-summary.json"),
        "sources": evidence("scripts/round11_gas_frontier.py"),
        "numbers_exact": {
            "S1_macro_f1": dig(load(
                "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available/"
                "gas-frontier-run-summary.json"),
                "aggregation.E2_mean_macro_f1"),
        },
        "risk": "batch2 平台可用语义未知；受 S1/S2 条件约束",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    })
    add({
        "id": "R9-ENGINE-PAIRS",
        "dimension": "发动机同状态 TRAIN/WAIT 成对反事实",
        "claim": "六个同状态成对文件（dev-01/02/04/06/07/08）+ R11 在线机制臂，可直接复用。",
        "evidence": evidence(
            "outputs/experiments/d5r9/harness/comparison-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-01-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-02-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-04-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-06-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-07-final.json",
            "outputs/experiments/d5r9/harness/pair-rul-dev-08-final.json"),
        "sources": evidence("scripts/round9_harness.py"),
        "risk": "协议写七组、本地实为六对（计数不一致，已记 GAP）",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    })
    add({
        "id": "R8-GAS-STRONG-CONTROL",
        "dimension": "气体冻结强对照（非同父/同触发）",
        "claim": "d5r8 gas-control 六批等权 E2 0.754392（最差批 0.642785）。",
        "evidence": evidence(
            "outputs/experiments/d5r8/runs/gas-control/result.json",
            "outputs/experiments/d5r8/preregistered/gas-control.json"),
        "numbers_exact": {
            "E2_mean_macro_f1": dig(load(
                "outputs/experiments/d5r8/runs/gas-control/result.json"),
                "aggregation.E2_mean_macro_f1"),
            "worst_batch_E2": dig(load(
                "outputs/experiments/d5r8/runs/gas-control/result.json"),
                "aggregation.worst_batch_E2"),
        },
        "risk": ("非官方父、非同触发：只能作能力参照，不能与 R12 同协议臂直接"
                 "比较（已记录）"),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    })
    add({
        "id": "R11-DELIVERY-IMAGE",
        "dimension": "R11 已验收交付候选镜像与验收证据",
        "claim": ("镜像 zhixun-r11-delivery:local、19/19 断言 PASS、归档 312.9 MB；"
                  "本轮保持不动。"),
        "evidence": evidence(
            "outputs/experiments/d5r11/delivery/runs/20261113T204013Z/acceptance.json",
            "outputs/experiments/d5r11/README.md"),
        "risk": "本轮未重建镜像；R11 验收结论继续有效",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    })
    add({
        "id": "R11-VERIFICATION",
        "dimension": "R11 独立对抗复核与全量单测",
        "claim": "90 checks/89 pass、512 项干净全量单测通过（227.7 s）。",
        "evidence": evidence(
            "outputs/experiments/d5r11/verification/result.json",
            "outputs/experiments/d5r11/verification-clean-tests.json",
            "outputs/experiments/d5r11/clean_full_unittest.log"),
        "risk": "本轮代码新增需要新的单测与复验覆盖（WP4）",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    })
    add({
        "id": "R12-PROTOCOL",
        "dimension": "本轮协议与预算冻结",
        "claim": "预注册门槛、预算、动作空间、证据 schema、调用策略与真实请求矩阵。",
        "evidence": evidence(
            "outputs/experiments/d5r12/protocol/protocol.json",
            "outputs/experiments/d5r12/protocol/README.md",
            "outputs/experiments/d5r12/protocol/freeze.json"),
        "sources": evidence("scripts/round12_protocol.py"),
        "numbers_exact": {
            "protocol_sha256": sha256_file(
                ROOT / "outputs/experiments/d5r12/protocol/protocol.json"),
        },
        "risk": "协议在结果前冻结；后续 amendment 必须单独登记",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    })
    return {
        "schema": "zxe-round12-reference-table/1.0",
        "round": 12,
        "scope_note": ("既有成果引用表：只核验路径与 sha256、抽取已记录数字，"
                       "不重跑实验。所有行标注证据类别与残余风险。"),
        "n_rows": len(rows),
        "verification": {
            "all_evidence_exists": all(
                item.get("exists") for row in rows
                for item in (row.get("evidence") or [])),
            "all_sources_exist": all(
                item.get("exists") for row in rows
                for item in (row.get("sources") or [])),
        },
        "rows": rows,
    }


def build_increments() -> dict:
    probe = load("outputs/experiments/d5r12/decision-probe/result.json")
    qwen = load("outputs/experiments/d5r12/harness-qwen/result.json")
    gas = load("outputs/experiments/d5r12/gas-perf/result.json")
    rows = []

    def add(task, title, increment, source, ev, numbers):
        rows.append({
            "id": "INC-{:02d}".format(len(rows) + 1),
            "task": task,
            "increment": title,
            "detail": increment,
            "sources": evidence(*source),
            "evidence": evidence(*ev),
            "numbers": numbers,
        })

    add("WP0", "协议与预算冻结",
        ("三工作包预算、动作空间、证据 schema、Qwen 两项有限任务、调用策略、"
         "成本单位、确认门槛、隔离规则、封存与真实请求矩阵在结果前冻结。"),
        ["scripts/round12_protocol.py"],
        ["outputs/experiments/d5r12/protocol/protocol.json",
         "outputs/experiments/d5r12/protocol/README.md"],
        {"protocol_sha256": sha256_file(
            ROOT / "outputs/experiments/d5r12/protocol/protocol.json")})
    add("WP1", "真实工业决策点与动作机会空间",
        ("28 臂真实气体流全流实跑，逐决策点 KEEP/TRAIN×4 配方的共同终点后果；"
         "事后上界−规则低于预注册门槛 → 停止投资决策质量；证据包 6/6 超限与"
         "字段缺口可执行清单。"),
        ["scripts/round12_decision_probe.py"],
        ["outputs/experiments/d5r12/decision-probe/result.json",
         "outputs/experiments/d5r12/decision-probe/counterfactuals.json",
         "outputs/experiments/d5r12/decision-probe/packs/analysis.json"],
        {
            "rule_E2": dig(probe, "rule_reference.E2_mean_macro_f1"),
            "keep_only_E2": dig(
                probe, "questions.Q1_is_there_a_measurable_candidate_timing_space."
                       "keep_only_E2_mean_macro_f1"),
            "upper_bound_E2": dig(
                probe, "post_hoc_action_upper_bound.measured_E2_mean_macro_f1"),
            "upper_bound_minus_rule": dig(
                probe, "questions.Q1_is_there_a_measurable_candidate_timing_space."
                       "best_single_point_incremental_over_rule.delta_vs_rule"),
            "gate_decision": dig(
                probe, "questions.Q1_is_there_a_measurable_candidate_timing_space."
                       "gate_decision"),
            "qwen_improvable_states": dig(
                probe, "questions.Q3_how_many_states_could_qwen_improve.count"),
            "cpu_seconds": dig(probe, "cost.cpu_seconds"),
            "candidate_trainings": dig(probe, "cost.candidate_trainings"),
        })
    add("WP2", "证据层模块与 Qwen 净收益配对消融",
        ("新增 research_evidence.py（证据登记/候选历史扩展/两项 Qwen 任务 schema"
         "与确定性校验/调度器），四臂 + 组件剥离 + 调用策略消融；Qwen 真实外呼 0，"
         "结论分标 DEV_REPLAY/MOCK。"),
        ["scripts/round12_harness_qwen.py",
         "src/zhixun_engine/adapters/llm/research_evidence.py"],
        ["outputs/experiments/d5r12/harness-qwen/result.json",
         "outputs/experiments/d5r12/harness-qwen/README.md"],
        {
            "strong_rule_net": dig(qwen, "results.7.strong_rule.net"),
            "rule_r11_net": dig(qwen, "results.7.rule_r11.net"),
            "evidence_layer_ci95": dig(
                qwen, "gates.evidence_layer_gain.ci95"),
            "qwen_vs_strong_ci95": dig(
                qwen, "comparisons.7.qwen_dev_replay_only_when_vs_strong.ci95"),
            "real_llm_calls": dig(qwen, "hard_constraints.real_llm_calls"),
        })
    add("WP3", "气体官方父链性能：边界难例权重配方",
        ("预注册 6 配方 + 2 调度 + 1 amendment 臂，10 个完整流；选中 R6 边界难例"
         "权重配方 +0.071082 且安全守卫全过；独立预测入口逐行一致。"),
        ["scripts/round12_gas_perf.py"],
        ["outputs/experiments/d5r12/gas-perf/result.json",
         "outputs/experiments/d5r12/gas-perf/README.md",
         "outputs/experiments/d5r12/gas-perf/preregistered.json"],
        {
            "control_E2": dig(gas, "control.E2_six_batch_equal_weight"),
            "selected_delta": dig(gas, "selected_arm.delta_vs_control"),
            "selected_arm": dig(gas, "selected_arm.arm_id"),
            "gate_pass": dig(gas, "selected_arm.gate_pass"),
            "independent_prediction_ok": dig(
                gas, "checks.independent_prediction_ok"),
        })
    add("WP4", "独立复验与对抗审计",
        "从封存预测与标签独立重算、证据链逐环节追溯、新目录复跑、禁止项与信息泄漏审计。",
        ["scripts/round12_verify.py"],
        ["outputs/experiments/d5r12/verification/result.json",
         "outputs/experiments/d5r12/verification/README.md"],
        {"status": dig(load("outputs/experiments/d5r12/verification/result.json"),
                       "summary.status")})
    add("LEAD", "Lead 侧独立复算与冻结资产守卫",
        "从封存概率与 released 标签独立重算全部气体臂指标；对 R11 资产与冻结配置做"
        "快照/回检。",
        ["scripts/round12_lead_recheck.py", "scripts/round12_frozen_guard.py"],
        ["outputs/experiments/d5r12/lead-recheck/gas_recheck.json",
         "outputs/experiments/d5r12/registry/frozen-assets.json"],
        {"failures": len(load("outputs/experiments/d5r12/lead-recheck/"
                              "gas_recheck.json").get("failures") or [])})
    verification = {
        "all_evidence_exists": all(
            item.get("exists") for row in rows
            for item in (row.get("evidence") or [])),
        "all_sources_exist": all(
            item.get("exists") for row in rows
            for item in (row.get("sources") or [])),
    }
    return {
        "schema": "zxe-round12-increment-matrix/1.0",
        "round": 12,
        "scope_note": ("本轮增量矩阵：每行给出源码入口、证据文件（逐路径 sha256）"
                       "与已记录数字；不重跑。"),
        "n_rows": len(rows),
        "verification": verification,
        "rows": rows,
    }


def write_markdown(path: Path, payload: dict, title: str) -> None:
    lines = ["# " + title, ""]
    lines.append("> {} 行；证据路径逐项核验（evidence {} / sources {}）。".format(
        payload["n_rows"],
        payload["verification"].get("all_evidence_exists"),
        payload["verification"].get("all_sources_exist")))
    lines.append("")
    lines.append("| id | 维度/任务 | 内容 | 关键数字 | 证据 |")
    lines.append("|---|---|---|---|---|")
    for row in payload["rows"]:
        if "dimension" in row:
            middle = row["dimension"]
            body = row["claim"]
        else:
            middle = row["task"]
            body = row["increment"]
        numbers = row.get("numbers_exact") or row.get("numbers") or {}
        shown = ", ".join("`{}={}`".format(key, value)
                          for key, value in sorted(numbers.items()))[:300]
        ev = "<br>".join("`{}`".format(item["path"])
                         for item in (row.get("evidence") or []))[:600]
        lines.append("| `{}` | {} | {} | {} | {} |".format(
            row["id"], middle, body, shown, ev))
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    references = build_references()
    increments = build_increments()
    summary = {
        "references_n_rows": references["n_rows"],
        "references_evidence_ok":
            references["verification"]["all_evidence_exists"],
        "references_sources_ok": references["verification"]["all_sources_exist"],
        "increments_n_rows": increments["n_rows"],
        "increments_evidence_ok":
            increments["verification"]["all_evidence_exists"],
        "increments_sources_ok": increments["verification"]["all_sources_exist"],
    }
    if args.check:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        ok = all(value for key, value in summary.items() if key.endswith("_ok"))
        return 0 if ok else 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference-table.json").write_text(
        json.dumps(references, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    (OUT / "increment-matrix.json").write_text(
        json.dumps(increments, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    write_markdown(OUT / "reference-table.md", references,
                   "第十二轮既有成果引用表")
    write_markdown(OUT / "increment-matrix.md", increments,
                   "第十二轮增量矩阵")
    print(json.dumps(summary, ensure_ascii=False))
    ok = all(value for key, value in summary.items() if key.endswith("_ok"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
