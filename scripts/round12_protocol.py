"""Round twelve protocol freeze: budgets, action space, evidence schema, Qwen
task contract, call policy, cost accounting, confirmation gates and seals.

The protocol is written *before* any round-twelve result exists.  It is
deterministic: the same source produces the same bytes, so its sha256 is a
usable pre-registration identity.  Nothing here reads sealed data, calls a
provider or opens the network.

Usage:
    python scripts/round12_protocol.py            # freeze + verify
    python scripts/round12_protocol.py --check    # verify only
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r12/protocol"
SCHEMA = "zxe-round12-protocol/1.0"

# ---------------------------------------------------------------------------
# Inherited evidence quoted verbatim from round nine/ten/eleven result files.
# The protocol records how each item constrains the round-twelve design.
# ---------------------------------------------------------------------------
INHERITED = [
    {
        "id": "R10-NUMERIC",
        "path": "outputs/experiments/d5r10/decision-normalized/result.json",
        "value": {"net": 0.3758222279433225, "wrong_evidence": 0,
                  "wrong_transfer": 0, "queried_states": 124},
        "meaning": "R10 synthetic strong deterministic rule (1 slot, known window).",
        "design_effect": (
            "The rule stays the deployment reference.  R12 must compare Qwen "
            "against this *same-evidence* rule instead of a weak baseline, and "
            "must report the Qwen arm's own net, not its extraction accuracy."),
    },
    {
        "id": "R10-LEXICAL",
        "path": "outputs/experiments/d5r10/decision-normalized/result.json",
        "value": {"net": 0.36567701119788054, "wrong_evidence": 0,
                  "wrong_transfer": 0, "queried_states": 123},
        "meaning": "R10 same-text rule (lexical evidence matching) net.",
        "design_effect": (
            "A text-only rule reaches within 0.01015 of the numeric rule, so "
            "R12 evidence packs must carry something a text rule cannot "
            "reconstruct (source, independence, frontier, coverage)."),
    },
    {
        "id": "R10-QWEN-EXTRACT",
        "path": "outputs/experiments/d5r10/decision-normalized/result.json",
        "value": {"net": 0.2567707032095278, "wrong_evidence": 56,
                  "wrong_transfer": 55, "queried_states": 165},
        "meaning": "Qwen extraction + dispatcher net (real R10 responses).",
        "design_effect": (
            "Extraction-only Qwen loses 0.11905 net to the numeric rule; R12 "
            "must not re-run extraction-only arms.  Qwen is limited to two "
            "judgement tasks (independence, applicability) whose validated "
            "output feeds the same dispatcher."),
    },
    {
        "id": "R10-CORRECT-EVIDENCE",
        "path": "outputs/experiments/d5r10/decision-normalized/result.json",
        "value": {"net": 0.36567701119788054, "arm": "repair_both",
                  "wrong_evidence": 20, "wrong_transfer": 55},
        "meaning": ("Replacing Qwen evidence with ground truth recovers the "
                    "lexical rule net exactly (0.365677)."),
        "design_effect": (
            "Evidence correctness, not action choice, bounded R10.  R12 "
            "therefore improves *evidence usability* first and only then "
            "measures the Qwen contribution on top of the strong rule."),
    },
    {
        "id": "R11-HISTORY-SYNTHETIC",
        "path": "outputs/experiments/d5r11/harness-qwen/result.json",
        "value": {"h2m": 0.34526, "h2m_no_history": 0.33371,
                  "history_effect": 0.04765579120887829,
                  "invalid_history_effect": -0.04253140732148036,
                  "vs_numeric_ci95": [-0.05233009379835522,
                                      0.06464746179906168]},
        "meaning": ("Two-slot synthetic mechanism: valid history helps "
                    "(+0.04766), invalid history hurts (-0.04253), but the "
                    "net versus R10 numeric is +0.00192 with CI crossing 0."),
        "design_effect": (
            "The history-matching effect is a synthetic deterministic "
            "mechanism and added no new Qwen calls; R12 reuses it only as a "
            "development mechanism and must re-establish the applicability "
            "judgement on real industrial decision points."),
    },
    {
        "id": "R9-STATE-PAIRS",
        "path": "outputs/experiments/d5r9/harness/comparison-final.json",
        "value": {"pairs": 7, "per_pair": "TRAIN/WAIT branches from same state",
                  "training_cpu_seconds_range": [9.125, 26.734375]},
        "meaning": "Paired TRAIN/WAIT counterfactuals already exist for seven "
                   "engine decision points copied from the same state.",
        "design_effect": (
            "R12 reuses these pairs for the engine validation line instead of "
            "re-running them, and only pays for actions that are not covered."),
    },
    {
        "id": "R11-GAS-BASELINE",
        "path": "outputs/experiments/d5r11/gas-frontier/result.json",
        "value": {"S1_macro_f1": 0.619300506, "S2_macro_f1": 0.596352562,
                  "S2_minus_S1": -0.022948, "worst_batch_S1": 0.334016},
        "meaning": ("Official-parent gas chain: batch2 first-round availability "
                    "is worth +0.022948 equal-weight Macro-F1."),
        "design_effect": (
            "R12 keeps S1/S2 as the two data-timing references, keeps the "
            "same parent/budget/preset, and must beat the S1 rule arm by "
            ">= +0.01 without degrading the worst batch."),
    },
    {
        "id": "R11-GAS-OFFICIAL-PREDICT",
        "path": "outputs/experiments/d5r11/gas-frontier/result.json",
        "value": {"seals": 24, "rows": 32604,
                  "probability_max_abs_diff": 5.003775e-13,
                  "class_equal": "32604/32604", "bundle_bytes": 937408},
        "meaning": "Independent NumPy prediction entry reproduces harness work.",
        "design_effect": (
            "Any round-twelve candidate must stay loadable by that entry and "
            "by the official loader; calibration must be serialisable inside "
            "the artifact."),
    },
]

# ---------------------------------------------------------------------------
# Work packages: registered budgets.  Hard ceilings, not targets.
# ---------------------------------------------------------------------------
WORK_PACKAGES = [
    {
        "id": "WP0",
        "name": "protocol",
        "owner": "lead",
        "budget": {"cpu_seconds": 120, "candidate_trainings": 0,
                   "verification_reruns": 0, "real_llm_calls": 0},
        "stop_rule": "protocol frozen and readable by every worker",
    },
    {
        "id": "WP1",
        "name": "industrial decision points / action opportunity space",
        "owner": "decision-probe",
        "budget": {"cpu_seconds": 3600, "candidate_trainings": 40,
                   "verification_reruns": 0, "real_llm_calls": 0,
                   "wall_seconds": 5400},
        "stop_rule": ("action upper bound minus strong rule < 0.005 on every "
                      "real decision point, or remaining gap depends on "
                      "information unavailable at decision time"),
    },
    {
        "id": "WP2",
        "name": "evidence layer + Qwen net benefit ablations",
        "owner": "harness-qwen",
        "budget": {"cpu_seconds": 1800, "candidate_trainings": 0,
                   "offline_decision_calls": 200, "real_llm_calls": 0,
                   "wall_seconds": 3600},
        "stop_rule": ("either the paired Qwen-vs-strong-rule interval is "
                      "decided, or the remaining uncertainty needs real calls "
                      "that are not authorised"),
    },
    {
        "id": "WP3",
        "name": "gas performance on the official parent chain",
        "owner": "gas-perf",
        "budget": {"cpu_seconds": 3600, "candidate_trainings": 60,
                   "verification_reruns": 0, "real_llm_calls": 0,
                   "wall_seconds": 5400},
        "stop_rule": ("a registered mechanism passes the +0.01 gate with "
                      "safety guards, or every registered mechanism family "
                      "has a negative paired result"),
    },
    {
        "id": "WP4",
        "name": "independent verification",
        "owner": "verifier",
        "budget": {"cpu_seconds": 1800, "candidate_trainings": 0,
                   "verification_reruns": 3, "real_llm_calls": 0,
                   "wall_seconds": 3600},
        "stop_rule": "every reported metric recomputed or explicitly marked as "
                     "not recomputed",
    },
    {
        "id": "RESERVE",
        "name": "targeted improvement reserve",
        "owner": "lead",
        "budget": {"cpu_seconds": 2400, "candidate_trainings": 24,
                   "verification_reruns": 1, "real_llm_calls": 0},
        "stop_rule": "released only after a stage review shows a mechanism "
                     "still has measurable space",
    },
]

# ---------------------------------------------------------------------------
# Frozen decision-point and action space definitions.
# ---------------------------------------------------------------------------
DECISION_POINTS = {
    "gas_primary": {
        "task_key": "A",
        "stream": "A_SIMULATED gas-mlp-dev-01..06",
        "events": ["gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
                   "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06"],
        "batches": ["gas.batch3", "gas.batch4", "gas.batch5", "gas.batch6",
                    "gas.batch7", "gas.batch8"],
        "selection_rule": ("a decision point is legal iff, at that event, the "
                           "harness can TRAIN (candidate budget, no pending "
                           "candidate, a future gate event exists) or KEEP"),
        "information_rule": ("only evidence already produced by the harness "
                             "before the decision is visible to any policy: "
                             "diagnosis, sealed E0/E2 scores of scored events, "
                             "candidate/gate/promotion history, budget "
                             "counters, drift aggregates"),
    },
    "engine_validation": {
        "task_key": "B",
        "stream": "A_SIMULATED rul-dev-01..12 + rul-gate-01",
        "selection_rule": "reuse the seven R9 paired states where available",
        "role": "validation only; no third primary mechanism",
    },
}

ACTION_SPACE = {
    "actions": ["KEEP", "TRAIN"],
    "presets": ["c46-heavy-replay-calibrated", "ls-invsqrt-calibrated",
                "wce-invsqrt-calibrated", "full-layer-calibrated"],
    "mask": ("TRAIN is masked out when there is no future event, no candidate "
             "budget left, or a candidate is already pending; KEEP is never "
             "masked out"),
    "single_change_rule": ("an arm may change exactly one registered variable: "
                           "the training time schedule, or the preset/recipe, "
                           "or the evidence-to-action mapping; everything else "
                           "stays byte-identical to the R11 frozen control"),
}

EVIDENCE_SCHEMA = {
    "schema": "zxe-research-evidence/1.0",
    "record_fields": {
        "evidence_id": "stable id derived from event + field path",
        "source": ("one of sealed_score | diagnosis | drift | event_history | "
                   "candidate_history | budget"),
        "independence": ("INDEPENDENT | CORRELATED | DUPLICATE | UNKNOWN; "
                         "duplicate reports from one source are CORRELATED or "
                         "DUPLICATE, never INDEPENDENT"),
        "emergence_frontier": ("first scored event index at which this "
                               "evidence could have been observed"),
        "support": {"n": "int or null when support is unknown",
                    "min_required": "int"},
        "applicability_domain": ("named condition set; empty set means the "
                                "record does not claim transfer"),
        "known": "bool; false marks an explicit UNKNOWN instead of a default",
        "missing_conditions": "list of strings, empty when known",
    },
    "candidate_record_fields": {
        "candidate_id": "harness id",
        "parent_artifact_sha256": "parent checkpoint identity",
        "preset_id": "registered preset identity",
        "normalised_gain": "task-normalised E2-E0 delta, null when not scored",
        "main_risk": "class/cost risk label",
        "scored_coverage_events": "events that were actually scored under the "
                                  "candidate",
        "effective_event": "event from which the candidate actually served, "
                           "null when never effective",
        "rolled_back": "bool",
        "cpu_seconds": "training + prediction CPU actually spent",
    },
}

QWEN_TASK_CONTRACT = {
    "enabled_tasks": [
        {
            "task_id": "INDEPENDENCE_CHECK",
            "question": ("Given conflicting or duplicated evidence records, "
                         "which records are independent measurements and "
                         "which are copies of one source?"),
            "answer_schema": {
                "records": [{"evidence_id": "str",
                             "verdict": "INDEPENDENT|DUPLICATE|CONFLICT|UNKNOWN",
                             "reason": "str"}],
                "missing_conditions": ["str"],
            },
            "external_side_effects": "none",
        },
        {
            "task_id": "APPLICABILITY_CHECK",
            "question": ("Does a historical candidate still apply to the "
                         "current operating condition?"),
            "answer_schema": {
                "verdict": "APPLICABLE|NOT_APPLICABLE|UNKNOWN",
                "evidence_ids": ["str"],
                "missing_conditions": ["str"],
            },
            "external_side_effects": "none",
        },
    ],
    "forbidden_tasks": ["free-form action ranking", "confidence-only training",
                        "reading future labels", "inventing evidence ids"],
    "validation": ("every returned evidence id must be in the pack whitelist; "
                   "verdicts must be in the enum; UNKNOWN is a legal answer; "
                   "invalid/duplicate/oversized output is rejected"),
    "fallback": ("existing deterministic rule; no repair beyond one short "
                 "format retry; a timeout or provider error never triggers "
                 "training"),
    "mapping_rule": ("the deterministic dispatcher alone maps validated "
                     "verdicts to KEEP/TRAIN and preset choice; Qwen never "
                     "writes an action directly"),
}

CALL_POLICY = {
    "arms": ["rule_only", "fixed_quota_sample", "only_when_action_changes"],
    "frozen_trigger": {
        "ambiguous_states": ("KEEP and TRAIN are both legal and the strong "
                             "rule's numeric margin is inside +/-0.01 of its "
                             "threshold"),
        "fixed_quota": "deterministic stride over the ordered decision points",
        "budget_cap_per_run": {"max_calls": 24, "max_tokens": 24000},
    },
    "report_fields": ["calls", "tokens", "skipped_valid_opportunities",
                      "avoidable_calls", "coverage", "false_triggers",
                      "abstentions"],
    "note": ("the call policy is itself an ablation arm and is frozen before "
             "results are seen; a confidence self-report can never trigger "
             "training on its own"),
}

COST_UNITS = {
    "cpu": "process CPU seconds reported by the harness resources block",
    "wall": "wall seconds",
    "tokens": "provider usage when available; otherwise ceil(utf8_bytes/4)",
    "cny": ("published-rate estimate only: prefill 8.41 CNY/Mtok, sample "
            "25.29 CNY/Mtok (round eight frozen rates); R10 measured "
            "0.7801/0.8530/0.9331/0.8699 CNY per 63-request arm"),
    "sensitivities": [0.5, 1.0, 2.0],
    "net_utility": ("sealed post-effect metric improvement minus CPU cost "
                    "converted at the registered exchange, minus remote token "
                    "cost; the same currency for every arm"),
}

CONFIRMATION_GATES = {
    "qwen_net_benefit": {
        "gate": ("paired Qwen-dispatch arm minus strong deterministic rule on "
                 "the same evidence: mean net utility > 0 with the lower "
                 "bootstrap 95% bound above 0"),
        "pre_registered_minimum": 0.01,
        "scope_split": ("real-authorised calls and mock/human-visible "
                        "development evidence are reported separately and "
                        "never merged"),
        "risk_guards": ["no increase in rollbacks",
                        "no degradation of the worst-scored batch",
                        "coverage >= 0.8 of action-changing ambiguous states"],
    },
    "evidence_layer_gain": {
        "gate": "strong rule under the new evidence > current R11 rule, CI95 "
                "lower bound above 0, on at least two independent mechanisms",
        "pre_registered_minimum": 0.005,
    },
    "gas_performance": {
        "gate": ("same-protocol six-batch equal-weight Macro-F1 >= official "
                 "parent-chain rule arm + 0.01"),
        "pre_registered_minimum": 0.01,
        "safety": {
            "worst_batch_drop_max": 0.02,
            "class4_precision_min": 0.25,
            "class4_false_alarm_max": 0.10,
            "old_domain_drop_max": 0.01,
            "class1_recall_drop_max": 0.10,
        },
        "deployability": ("independent prediction on 4 CPU / 8 GiB / no GPU; "
                          "candidate CPU and wall reported; artifact stays "
                          "loadable by the official loader"),
    },
    "opportunity_space": {
        "gate": ("if the post-hoc action upper bound minus the strongest "
                 "deployable rule < 0.005, stop investing in decision quality "
                 "for that stream and record it"),
    },
}

ISOLATION_RULES = {
    "human_visible_evidence_arm": ("a human-readable evidence arm and the "
                                   "post-hoc action upper bound are measurement "
                                   "instruments only; they never enter model "
                                   "input, prompts, or the evaluated policy "
                                   "state"),
    "mock": ("local mock responses are labelled MOCK and can only prove "
             "wiring/degradation, never Qwen quality"),
    "synthetic": ("synthetic mechanisms are labelled SYNTHETIC_ONLY and are "
                  "not industrial evidence"),
    "future_information": ("post-hoc labels, batch seven/eight outcomes used "
                           "to pick an action, and any sealed-data read are "
                           "prohibited; violation voids the arm"),
}

SEALS = {
    "sealed_and_unread": ["gas.batch9", "gas.batch10", "Bearing3_5",
                          "C-MAPSS test/RUL"],
    "preserved_round11_assets": [
        "deploy/delivery image record and docker archive metadata",
        "outputs/experiments/d5r11/**",
        "all frozen configs and shared presets used by rounds nine to eleven",
    ],
    "history_rule": ("existing outputs/, configs/ and delivered artifacts are "
                     "read-only; new runs go to outputs/experiments/d5r12/**"),
    "network": "no network, no real provider call without explicit "
               "authorisation, no platform trial or submission",
}

# ---------------------------------------------------------------------------
# Pending real-call request matrix.  Budget must be approved before any call.
# ---------------------------------------------------------------------------
REAL_CALL_MATRIX = {
    "status": "PENDING_CAPTAIN_AUTHORISATION",
    "why_needed": ("the Qwen net-benefit gate can only be decided on real "
                   "responses for the industrial decision points; the round "
                   "has no new authorisation, credentials or endpoint"),
    "stage_1_screen": {"states": 20, "calls": 20, "max_tokens": 20000,
                       "cny_cap": 2.0,
                       "decision_rule": "only continue if at least 60% of "
                                        "responses parse and at least one "
                                        "verdict changes an action"},
    "stage_2_main": {"states": 120, "calls_per_state": 1, "calls": 120,
                     "max_tokens": 120000, "cny_cap": 12.0},
    "stage_2_repair_and_policy_arms": {"calls": 160, "max_tokens": 160000,
                                       "cny_cap": 16.0},
    "total": {"calls": 300, "max_tokens": 300000, "cny_cap": 30.0,
              "wall_seconds": 1800},
    "frozen_settings": {"model": "Qwen/Qwen3.8-27B", "temperature": 0.0,
                        "seed": 0, "enable_thinking": False,
                        "max_tokens_per_call": 1024},
    "execution_rule": ("one logical request per decision state, banked to "
                       "outputs/experiments/d5r12/harness-qwen/calls/, "
                       "per-call usage recorded whether known or estimated"),
}

BOUNDARIES = {
    "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE / A_SIMULATED / DEV_REPLAY",
    "not_official_score": True,
    "gpu": "disabled for every run",
    "git": "no commit required; identity by file sha256 snapshot",
}

GAS_BASELINES = {
    "official_static": {"source": "baseline/cpu-a-guide-20261110-v1",
                        "checkpoint_sha256": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"},
    "S1_batch2_first_round": {"macro_f1": 0.619300506,
                              "worst_batch": 0.334016,
                              "run": "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available"},
    "S2_batch2_deferred": {"macro_f1": 0.596352562, "worst_batch": 0.307202,
                           "run": "outputs/experiments/d5r11/gas-frontier/runs/S2-deferred-release-k2"},
    "d5r8_frozen_strong_control": {"macro_f1": 0.754392,
                                   "source": "outputs/experiments/d5r8",
                                   "note": "reference only; its evaluation "
                                           "protocol differs and must be "
                                           "matched before any claim"},
    "parent_chain_rule_arm": "S1 (frozen config sha256 867073496996...)",
}

PROTOCOL = {
    "schema": SCHEMA,
    "round": 12,
    "title": "Qwen decision net benefit on industrial model updates + gas "
             "performance on the official parent chain",
    "created_at": None,  # filled with a fixed timestamp for determinism
    "inherited_evidence": INHERITED,
    "work_packages": WORK_PACKAGES,
    "decision_points": DECISION_POINTS,
    "action_space": ACTION_SPACE,
    "evidence_schema": EVIDENCE_SCHEMA,
    "qwen_task_contract": QWEN_TASK_CONTRACT,
    "call_policy": CALL_POLICY,
    "cost_units": COST_UNITS,
    "confirmation_gates": CONFIRMATION_GATES,
    "isolation_rules": ISOLATION_RULES,
    "seals": SEALS,
    "real_call_matrix": REAL_CALL_MATRIX,
    "gas_baselines": GAS_BASELINES,
    "boundaries": BOUNDARIES,
    "output_root": "outputs/experiments/d5r12",
    "entry_points": {
        "protocol": "python scripts/round12_protocol.py",
        "decision_probe": "python scripts/round12_decision_probe.py",
        "harness_qwen": "python scripts/round12_harness_qwen.py",
        "gas_perf": "python scripts/round12_gas_perf.py",
        "verify": "python scripts/round12_verify.py",
    },
}

FIXED_CREATED_AT = "2026-11-14T02:45:00Z"


def canonical_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2,
                      sort_keys=True).encode("utf-8")


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def build():
    payload = json.loads(json.dumps(PROTOCOL, ensure_ascii=False))
    payload["created_at"] = FIXED_CREATED_AT
    raw = canonical_bytes(payload)
    return payload, raw


def write_readme(payload, protocol_sha):
    lines = [
        "# d5r12 协议冻结（第十二轮）",
        "",
        "> 本文件在第十二轮任何结果产生**之前**冻结；sha256 `{}`。".format(
            protocol_sha[:16]),
        "> 证据类别：`LOCAL_DEVELOPMENT_ACCEPTANCE / A_SIMULATED / DEV_REPLAY`；"
        "不是官方成绩或平台回执。",
        "",
        "## 1. 继承证据对下一轮设计的约束",
        "",
        "| ID | 数字 | 对 R12 设计的约束 |",
        "|---|---|---|",
    ]
    for item in payload["inherited_evidence"]:
        lines.append("| {} | `{}` | {} |".format(
            item["id"],
            json.dumps(item["value"], ensure_ascii=False, sort_keys=True),
            item["design_effect"]))
    lines += [
        "",
        "## 2. 工作包预算（硬上限，不是目标）",
        "",
        "| WP | 名称 | owner | 预算 | 停止/转移依据 |",
        "|---|---|---|---|---|",
    ]
    for wp in payload["work_packages"]:
        lines.append("| {} | {} | {} | `{}` | {} |".format(
            wp["id"], wp["name"], wp["owner"],
            json.dumps(wp["budget"], ensure_ascii=False, sort_keys=True),
            wp["stop_rule"]))
    lines += [
        "",
        "## 3. 决策点与动作空间（冻结）",
        "",
        "- 气体主流程：`gas-mlp-dev-01..06`（batch3–batch8），合法决策点=当时可 "
        "TRAIN（候选预算、无 pending、存在未来门控事件）或 KEEP。",
        "- 发动机为验证线，优先复用 R9 的 7 组同状态 TRAIN/WAIT 配对。",
        "- 动作：`KEEP` 或 `TRAIN × 4 个已登记配方`；每臂只允许改变一个登记变量"
        "（训练时机 / 配方 / 证据到动作映射）。",
        "- 决策时可见信息仅限 harness 在决策前已产生的证据（诊断、已评分事件的"
        "封存 E0/E2、候选/门控/晋升历史、预算计数、漂移聚合）。",
        "",
        "## 4. 证据字段（新增）",
        "",
    ]
    for key, value in payload["evidence_schema"]["record_fields"].items():
        lines.append("- `{}`: {}".format(key, value))
    lines += [
        "",
        "候选历史新增：父制品身份、预设身份、任务归一化收益、主要风险、实际计分"
        "覆盖批次、生效批次、回滚、成本。缺支持显式 `UNKNOWN`。",
        "",
        "## 5. Qwen 两项有限任务与调度",
        "",
    ]
    for task in payload["qwen_task_contract"]["enabled_tasks"]:
        lines.append("- `{}`：{}。答案 `{}`".format(
            task["task_id"], task["question"],
            json.dumps(task["answer_schema"], ensure_ascii=False,
                       sort_keys=True)))
    lines += [
        "",
        "- 确定性调度器独占动作映射；Qwen 不直接写动作。",
        "- 校验失败/矛盾/超时/无有效窗口一律回落现行规则；置信度自述不能单独"
        "触发训练。",
        "- 禁止任务：自由动作排序、只凭置信度训练、读取未来标签、编造证据 ID。",
        "",
        "## 6. 调用策略（先冻结后跑）",
        "",
        "- 臂：`rule_only`、`fixed_quota_sample`、`only_when_action_changes`。",
        "- 歧义触发定义：KEEP 与 TRAIN 均合法，且强规则数值裕度落在阈值 "
        "±0.01 内。",
        "- 每次运行调用上限 `max_calls=24`、`max_tokens=24000`。",
        "- 统计：调用数、Token、跳过后错失的有效机会、可避免调用、覆盖率、"
        "误触发、弃权。",
        "",
        "## 7. 成本单位与净效用",
        "",
    ]
    for key, value in payload["cost_units"].items():
        lines.append("- `{}`: {}".format(key, value))
    lines += [
        "",
        "## 8. 预注册确认门槛与风险守卫",
        "",
    ]
    for gate, spec in payload["confirmation_gates"].items():
        lines.append("- **{}**：{}；预注册最小值 `{}`".format(
            gate, spec.get("gate"), spec.get("pre_registered_minimum")))
        for guard in spec.get("risk_guards") or []:
            lines.append("  - 守卫：{}".format(guard))
        for key, value in (spec.get("safety") or {}).items():
            lines.append("  - 安全：`{}={}`".format(key, value))
    lines += [
        "",
        "## 9. 隔离规则（信息泄漏防线）",
        "",
    ]
    for key, value in payload["isolation_rules"].items():
        lines.append("- `{}`: {}".format(key, value))
    lines += [
        "",
        "## 10. 封存与不变量",
        "",
    ]
    for key, value in payload["seals"].items():
        lines.append("- `{}`: {}".format(
            key, value if isinstance(value, str) else "；".join(value)))
    lines += [
        "",
        "## 11. 真实 Qwen 调用请求矩阵（等待队长授权，本轮不执行）",
        "",
        "| 阶段 | 状态数 | 调用 | Token 上限 | 费用上限（CNY） |",
        "|---|---|---|---|---|",
    ]
    for name in ("stage_1_screen", "stage_2_main",
                 "stage_2_repair_and_policy_arms", "total"):
        item = payload["real_call_matrix"][name]
        lines.append("| {} | {} | {} | {} | {} |".format(
            name, item.get("states", "-"), item.get("calls"),
            item.get("max_tokens"), item.get("cny_cap")))
    lines += [
        "",
        "冻结采样设置：`{}`。".format(json.dumps(
            payload["real_call_matrix"]["frozen_settings"],
            ensure_ascii=False, sort_keys=True)),
        "执行规则：{}。".format(payload["real_call_matrix"]["execution_rule"]),
        "",
        "## 12. 复跑入口",
        "",
        "```powershell",
        "cd D:/zhixun-engine; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force",
        ". ./scripts/round11_env.ps1",
        "$PY ./scripts/round12_protocol.py --check",
        "```",
        "",
        "## 13. 边界",
        "",
        "- 本轮全部为本地开发验收证据；无官方成绩、无平台回执、无联网、"
        "无真实 LLM 外呼、GPU 禁用。",
        "- 真实 Qwen 净收益结论只能在获得授权后的真实响应上得出；本轮若未获"
        "授权，报告该项为确切缺口并附可直接执行的请求矩阵。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload, raw = build()
    protocol_sha = sha256_bytes(raw)
    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    readme_path = out / "README.md"
    if args.check:
        if not protocol_path.is_file():
            print("MISSING protocol.json", file=sys.stderr)
            return 2
        current = protocol_path.read_bytes()
        if current != raw:
            print("PROTOCOL_DRIFT sha256={} expected={}".format(
                sha256_bytes(current), protocol_sha), file=sys.stderr)
            return 1
        print(json.dumps({"status": "OK", "protocol_sha256": protocol_sha,
                          "path": str(protocol_path)}, ensure_ascii=False))
        return 0
    protocol_path.write_bytes(raw)
    readme_path.write_bytes(write_readme(payload, protocol_sha).encode("utf-8"))
    summary = {
        "schema": SCHEMA,
        "protocol_sha256": protocol_sha,
        "protocol_path": str(protocol_path.relative_to(ROOT).as_posix()),
        "readme_path": str(readme_path.relative_to(ROOT).as_posix()),
        "work_packages": [wp["id"] for wp in payload["work_packages"]],
        "real_call_status": payload["real_call_matrix"]["status"],
        "created_at": payload["created_at"],
        "frozen_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
    }
    (out / "freeze.json").write_bytes(canonical_bytes(summary))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
