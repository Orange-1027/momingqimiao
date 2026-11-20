"""Aggregate the R17 forward evidence into matrix.json + resource-efficiency.json.

Reads only files under ``forward/`` (runs/**, evidence/call-ledger-forward.jsonl)
and the models workstream evidence used for the benefit split.  No network, no
new model calls.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import (EVIDENCE, FORWARD, MAX_LOGICAL_CALLS, MODEL_27B, PRESETS,
                    REPO, ledger_records, now_local, read_json, sha256_text,
                    write_json)

TASKS = ("A", "B", "C")
ARMS = ("S", "R", "R_legacy", "R_recipe", "Q27", "H")
METRIC = {"A": {"name": "macro_f1_fixed6", "unit": "score", "higher_is_better": True,
                "source": "executor.score(current event labels) / holdout event"},
          "B": {"name": "rmse", "unit": "minutes", "higher_is_better": False,
                "source": "executor.score(current event labels) / holdout event"},
          "C": {"name": "rmse", "unit": "cycles", "higher_is_better": False,
                "source": "executor.score(current event labels) / holdout event"}}
EVENT_CEILING = {
    "A": {"events_available": 6, "events_target": 10,
          "constrained": True,
          "reason": "法律开发批次只有 gas.batch3..8；gas.batch9/10 是锁定测试批，"
                    "本工作流从未读取",
          "locked_excluded": ["gas.batch9", "gas.batch10"]},
    "B": {"events_available": 8, "events_target": 10,
          "constrained": True,
          "reason": "带公开 train 标签的合法轴承单位共 8 个；其余单位 1_4/2_4/3_4 是"
                    "公开验证设备，保留为门控投影，不作为流事件重复计分",
          "units": ["Bearing2_1", "Bearing3_1", "Bearing3_2", "Bearing3_3",
                    "Bearing3_4", "Bearing1_3", "Bearing2_2", "Bearing2_3"]},
    "C": {"events_available": 12, "events_target": 10, "constrained": False,
          "reason": "R15 发动机开发段共 12 个（>=10）", "units": None},
}
MODELS = REPO / "outputs/experiments/r17-performance-efficiency/models"


def arm_result(task: str, arm: str) -> dict | None:
    path = FORWARD / "runs" / task / arm / "result.json"
    return read_json(path) if path.is_file() else None


def round_records(result: dict) -> list:
    return [row for row in result.get("rounds", []) if row.get("event_metric") is not None]


def cell(task: str, arm: str, result: dict | None) -> dict:
    metric = METRIC[task]
    info = {"task": task, "arm": arm, "metric_name": metric["name"],
            "metric_unit": metric["unit"], "higher_is_better": metric["higher_is_better"],
            "status": "NOT_RUN", "evidence_class": "DEV",
            "event_count_constrained": EVENT_CEILING[task]["constrained"]}
    if result is None:
        info["not_run_reason"] = "arm not executed in this workstream"
        return info
    rows = round_records(result)
    if arm == "Q27":
        info["status"] = result.get("status", "NOT_RUN")
        info["rounds_run"] = result.get("rounds_run")
        info["rounds_planned"] = result.get("planned_rounds")
        info["not_run_rounds"] = result.get("not_run_rounds", [])
    else:
        info["status"] = result.get("status", "COMPLETE")
    info["complete_stream"] = len(rows) == EVENT_CEILING[task]["events_available"]
    info["executed_rounds"] = len(rows)
    metric_values = [row["event_metric"] for row in rows]
    static_values = [row["static_metric"] for row in rows]
    n_samples = sum(int((row.get("visible_data") or {}).get("n_rows") or 0) for row in rows)
    info.update({
        "events": len(rows),
        "n_samples": n_samples,
        "n_samples_note": ("executed rounds only (Q27 planned subset)" if arm == "Q27"
                           and not info["complete_stream"] else "all legal events"),
        "mean_event_metric": (sum(metric_values) / len(metric_values)) if metric_values else None,
        "mean_static_metric": (sum(static_values) / len(static_values)) if static_values else None,
        "delta_mean_vs_static": ((sum(metric_values) - sum(static_values)) / len(metric_values)
                                 if metric_values else None),
        "trainings": result.get("trainings", 0),
        "promotions": result.get("promotions", 0),
        "final_parent_sha256": (result.get("final_parent") or {}).get("sha256"),
        "gate_version": "r17-v1",
        "gate_protocol": "trial2_policy.gas_risk" if task == "A"
                         else "trial2_policy.regression_risk",
        "gate_decisions": [{
            "round": row["round"], "event_id": row["event_id"],
            "action": row.get("action"), "decision": row.get("decision"),
            "promoted": row.get("promoted"),
            "event_metric": row["event_metric"], "event_n": (row.get("visible_data") or {}).get("n_rows"),
            "static_metric": row.get("static_metric"),
            "parent_sha256": row.get("parent_sha256"),
            "candidate_sha256": row.get("candidate_sha256"),
            "gate_decision": (row.get("gate") or {}).get("decision"),
            "gate_passed": (row.get("gate") or {}).get("passed"),
            "gate_reason": (row.get("gate") or {}).get("decision_reason"),
            "gate_failed": (row.get("gate") or {}).get("decision_failed"),
            "analysis": ((row.get("analysis_decision") or {}).get("action")
                         if arm == "Q27" else None),
            "analysis_drift": ((row.get("analysis_decision") or {}).get("drift_type")
                               if arm == "Q27" else None),
            "selection": ((row.get("selection") or {}).get("action")
                          if arm == "Q27" else None),
            "hybrid_route": ((row.get("decision_detail") or {}).get("routed_to")
                             if arm == "H" else None),
        } for row in rows],
        "trajectory": [{
            "round": row["round"], "event_id": row["event_id"],
            "parent_sha256": row.get("parent_sha256"),
            "event_metric": row["event_metric"], "static_metric": row.get("static_metric"),
            "next_parent_sha256": row.get("next_parent_sha256")} for row in rows],
    })
    return info


def token_totals(result: dict) -> dict:
    tokens = result.get("tokens") or {}
    return {"calls": tokens.get("calls", 0),
            "input_tokens": tokens.get("input_tokens", 0),
            "output_tokens": tokens.get("output_tokens", 0),
            "total_tokens": tokens.get("total_tokens", 0)}


def ledger_summary() -> dict:
    rows = ledger_records()
    calls = len(rows)
    ok = [row for row in rows if row.get("ok")]
    truncated = [row for row in rows if row.get("finish_reason") == "length"]
    timeouts = [row for row in rows
                if "TIMEOUT" in str(row.get("error_code") or "").upper()]
    latencies = [row["latency_ms"] for row in rows
                 if isinstance(row.get("latency_ms"), (int, float))]
    by_task = {}
    for row in rows:
        bucket = by_task.setdefault(row.get("task") or "?", {"calls": 0, "input_tokens": 0,
                                                             "output_tokens": 0,
                                                             "total_tokens": 0})
        bucket["calls"] += 1
        usage = row.get("usage") or {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            bucket[key] += int(usage.get(key) or 0)
    return {
        "ledger": str(FORWARD / "evidence/call-ledger-forward.jsonl"),
        "ledger_sha256": (sha256_text(Path(FORWARD / "evidence/call-ledger-forward.jsonl")
                                      .read_text(encoding="utf-8"))
                          if (FORWARD / "evidence/call-ledger-forward.jsonl").is_file()
                          else None),
        "budget_limit": MAX_LOGICAL_CALLS,
        "calls": calls, "remaining": MAX_LOGICAL_CALLS - calls,
        "over_budget": calls > MAX_LOGICAL_CALLS,
        "provider_ok": len(ok), "success_rate": (len(ok) / calls) if calls else None,
        "truncated": len(truncated),
        "truncation_rate": (len(truncated) / calls) if calls else None,
        "timeouts": len(timeouts),
        "timeout_rate": (len(timeouts) / calls) if calls else None,
        "latency_ms": {"p50": _pct(latencies, 50), "p90": _pct(latencies, 90),
                       "max": max(latencies) if latencies else None},
        "by_task": by_task,
        "batches": sorted({row.get("batch") for row in rows}),
        "batch_count": len({row.get("batch") for row in rows}),
        "max_calls_in_batch": _max_batch(rows),
        "models": sorted({row.get("model_id") for row in rows}),
    }


def _pct(values: list, pct: float):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def _max_batch(rows: list) -> int:
    counts = {}
    for row in rows:
        key = row.get("batch")
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) if counts else 0


def resource_entry(task: str, arm: str, result: dict | None) -> dict:
    if result is None:
        return {"task": task, "arm": arm, "status": "NOT_RUN"}
    rows = round_records(result)
    training_wall = 0.0
    training_cpu = 0.0
    prediction_wall = 0.0
    rejected_training_wall = 0.0
    rejected_training_cpu = 0.0
    rejected = 0
    peak_rss = (result.get("resources") or {}).get("peak") or {}
    for row in rows:
        training = (row.get("resource") or {}).get("training") or {}
        training_wall += float(training.get("wall_seconds") or 0)
        training_cpu += float(training.get("cpu_seconds") or 0)
        prediction = ((row.get("resource") or {}).get("prediction")
                      or row.get("predict_resource") or {})
        prediction_wall += float(prediction.get("wall_seconds") or 0)
        if row.get("trained") and row.get("decision") != "PROMOTE":
            rejected += 1
            rejected_training_wall += float(training.get("wall_seconds") or 0)
            rejected_training_cpu += float(training.get("cpu_seconds") or 0)
    resources = result.get("resources") or {}
    total_wall = float(resources.get("wall_seconds") or 0)
    total_cpu = float(resources.get("cpu_seconds") or 0)
    trainings = int(result.get("trainings") or 0)
    tokens = token_totals(result)
    return {
        "task": task, "arm": arm, "status": result.get("status", "COMPLETE"),
        "events": len(rows),
        "wall_seconds": round(total_wall, 3), "cpu_seconds": round(total_cpu, 3),
        "training_wall_seconds": round(training_wall, 3),
        "training_cpu_seconds": round(training_cpu, 3),
        "inference_wall_seconds": round(prediction_wall, 3),
        "training_share_of_wall": round(training_wall / total_wall, 4) if total_wall else None,
        "memory": {"rss_start_bytes": resources.get("rss_start_bytes"),
                   "rss_peak_bytes": peak_rss.get("rss_bytes"),
                   "peak_wset_bytes": peak_rss.get("peak_wset_bytes")},
        "trainings": trainings, "promotions": int(result.get("promotions") or 0),
        "rejected_trainings": rejected,
        "invalid_training_cost": {
            "rejected_trainings": rejected,
            "rejected_training_wall_seconds": round(rejected_training_wall, 3),
            "rejected_training_cpu_seconds": round(rejected_training_cpu, 3),
            "rejected_share_of_training_wall": (round(rejected_training_wall / training_wall, 4)
                                                if training_wall else None),
            "cost_per_promotion_wall_seconds": (round(training_wall
                                                      / int(result.get("promotions") or 0), 3)
                                                if result.get("promotions") else None),
        },
        "single_training_cost": {
            "mean_wall_seconds": round(training_wall / trainings, 3) if trainings else None,
            "mean_cpu_seconds": round(training_cpu / trainings, 3) if trainings else None,
        },
        "end_to_end": {"wall_seconds": round(total_wall, 3),
                       "cpu_seconds": round(total_cpu, 3),
                       "wall_per_event": round(total_wall / len(rows), 3) if rows else None},
        "tokens": tokens,
        "calls": tokens["calls"],
    }


def benefit_attribution(cells: dict) -> list:
    def mean(task, arm):
        return (cells.get((task, arm)) or {}).get("mean_event_metric")

    def delta(task, arm):
        return (cells.get((task, arm)) or {}).get("delta_mean_vs_static")

    recipe = read_json(MODELS / "recipe-recommendation.json")
    agreement = {}
    for task in TASKS:
        r_actions = {row["round"]: row.get("action")
                     for row in (cells.get((task, "R")) or {}).get("gate_decisions", [])}
        q_actions = {row["round"]: row.get("analysis")
                     for row in (cells.get((task, "Q27")) or {}).get("gate_decisions", [])}
        common = sorted(set(r_actions) & set(q_actions))
        agreement[task] = {
            "rounds_compared": common,
            "r_actions": [r_actions[round] for round in common],
            "q27_actions": [q_actions[round] for round in common],
            "agree": sum(1 for round in common if r_actions[round] == q_actions[round]),
            "n": len(common),
        }
    total_agree = sum(item["agree"] for item in agreement.values())
    total_rounds = sum(item["n"] for item in agreement.values())
    return [
        {
            "source": "工业模型升级：A per-round lr 3e-4 -> 3e-3（1 epoch，同 4 步）",
            "forward_test": {"task": "A", "comparison": "R vs R_legacy",
                             "R_mean_event_metric": mean("A", "R"),
                             "R_legacy_mean_event_metric": mean("A", "R_legacy"),
                             "delta": (None if mean("A", "R") is None or
                                       mean("A", "R_legacy") is None
                                       else mean("A", "R") - mean("A", "R_legacy")),
                             "trainings": {"R": (cells.get(("A", "R")) or {}).get("trainings"),
                                           "R_legacy": (cells.get(("A", "R_legacy")) or {}).get("trainings")},
                             "promotions": {"R": (cells.get(("A", "R")) or {}).get("promotions"),
                                            "R_legacy": (cells.get(("A", "R_legacy")) or {}).get("promotions")}},
            "models_workstream_evidence": {
                "class": "DEV",
                "projection": "official public FIT batch1(445) -> public validation batch2(1244)",
                "delta_macro_f1_fixed6_mean": 0.00973,
                "delta_min": 0.00305, "delta_max": 0.01167,
                "public_gate_passes": "10/10 shuffle seeds",
                "source": "models/recipe-recommendation.json:A.why; models/json/a-seed-sensitivity.json",
            },
            "verdict": "NOT_CONFIRMED_IN_FORWARD_STREAM",
            "confidence": "medium (two DEV projections disagree; gate blocks the upgraded preset)",
            "explanation": "在 R17 事件流（batch3..8）上，17 预设与 legacy 预设的 4 个候选全部被 "
                           "r17-v1 分层门控 PERFORMANCE_REJECT（recall_1 与配对退化检验失败），"
                           "部署轨迹没有变化；在 models 的官方 round-1 公开投影（batch1->batch2）"
                           "上同一改动 +0.00973 且 10/10 seed 过本地 public gate。同一改动在不同数据批"
                           "上结论相反，收益是批依赖的；平台侧由门控拦截退化候选。",
        },
        {
            "source": "训练配方：r6_boundary_hard（class46 边界重采样+逆sqrt权重+平滑+prior_boost 校准）",
            "forward_test": {"task": "A", "comparison": "R_recipe vs S/R",
                             "R_recipe_mean_event_metric": mean("A", "R_recipe"),
                             "static_mean_event_metric": mean("A", "S"),
                             "delta": delta("A", "R_recipe"),
                             "trainings": (cells.get(("A", "R_recipe")) or {}).get("trainings"),
                             "promotions": (cells.get(("A", "R_recipe")) or {}).get("promotions"),
                             "gate": [(row["round"], row["gate_decision"])
                                      for row in (cells.get(("A", "R_recipe")) or {})
                                      .get("gate_decisions", []) if row.get("gate_decision")]},
            "models_workstream_evidence": {
                "class": "DEV",
                "projection": "official public round-1 projection (batch1 FIT -> batch2 validation)",
                "delta_macro_f1_fixed6": -0.0293,
                "public_gate": "rejected",
                "source": "models/recipe-recommendation.json:A.rejected_directions.r6_boundary_hard",
            },
            "verdict": "BATCH_DEPENDENT / NOT_FREEZABLE",
            "confidence": "low (forward stream gain; official round-1 projection negative; never frozen)",
            "explanation": "注意两个口径的事件定义不同：R17 事件均值 = 在 batch3..8 各事件 holdout 上"
                           "的 macro_f1_fixed6 逐事件平均（每轮 fit 用累计已释放批次 + 445 行 init，"
                           "约 3000~5600 行，类别分布随批次变化）；models 测的是 batch1(445) 单轮续训"
                           "后在 batch2(1244) 固定投影上的 macro_f1_fixed6。R17 流上配方 2 次过门控"
                           "并晋升（round2/3），但 round4/5 因 fixed6_gain_ci_positive 失败被拒；"
                           "官方 round-1 投影上配方为 -0.0293。结论只能是「r6 在部分批上有效、在 "
                           "round-1 投影上负迁移」，不得据此宣称配方收益，镜像仍用 legacy 默认。",
        },
        {
            "source": "工业模型升级：C 每轮 1 epoch -> 10 epochs（同 lr 2e-4）",
            "forward_test": {"task": "C", "comparison": "R (10ep) vs S / models 1ep",
                             "R_mean_event_metric": mean("C", "R"),
                             "static_mean_event_metric": mean("C", "S"),
                             "delta": delta("C", "R"),
                             "trainings": (cells.get(("C", "R")) or {}).get("trainings"),
                             "promotions": (cells.get(("C", "R")) or {}).get("promotions")},
            "models_workstream_evidence": {
                "class": "DEV",
                "delta_mae_cycles": -0.969, "mae_ci": [-1.085, -0.854],
                "delta_rmse_cycles": -1.139, "rmse_ci": [-1.258, -1.022],
                "public_gate": "passes", "cost": "4.95 s / 15 epochs CPU",
                "source": "models/recipe-recommendation.json:C.why; models/json/c-experiments.json",
            },
            "verdict": "PARTIALLY_CONFIRMED",
            "confidence": "medium (forward stream RMSE mean improves, 1 of 12 rounds promotes; "
                          "official projection also improves with CI)",
            "explanation": "R17 流上 10ep 候选 3 次训练 1 次晋升（round4），事件均值 RMSE 下降；"
                           "方向与 models 的官方公开投影结论一致，但幅度不可直接比较（事件定义、"
                           "训练数据量与 subset 分布不同）。",
        },
        {
            "source": "LLM 额外决策：Q27（27B）vs 强规则 R",
            "forward_test": {"task": "A/B/C",
                             "agreement": agreement,
                             "agreement_total": {"agree": total_agree, "n": total_rounds,
                                                 "rate": (total_agree / total_rounds)
                                                 if total_rounds else None},
                             "q27_actions": {task: [row.get("analysis")
                                                    for row in (cells.get((task, "Q27")) or {})
                                                    .get("gate_decisions", [])]
                                             for task in TASKS},
                             "r_actions": {task: [row.get("action")
                                                  for row in (cells.get((task, "R")) or {})
                                                  .get("gate_decisions", [])]
                                           for task in TASKS}},
            "models_workstream_evidence": {
                "class": "REAL_GATEWAY (qwen workstream, reused receipts)",
                "claim": "27B fixed 提示词与强规则在 6 个真实 payload 上 6/6 动作一致；"
                         "无证据支持 27B 比强规则决策更好；成本显著更高",
                "source": "qwen/07_Qwen自主实验决策与强规则公平对照.md §4.2",
            },
            "verdict": "CONFIRMED_NO_EXTRA_DECISION_GAIN",
            "confidence": "high for action agreement; NOT_RUN for 4-10 rounds",
            "explanation": "完整流独立验证：27B 在 9 个真实轮次全部合法（origin=model）但全部 WAIT；"
                           "R15 强规则在同一事件流上训练（A 4 次/B 2 次/C 3 次）。"
                           f"动作一致 {total_agree}/{total_rounds}（仅第 1 轮均为 WAIT）。"
                           "这与 qwen 的 6/6 一致不矛盾：qwen 的'强规则'是基于同一 evidence 的"
                           "漂移→动作规则（无漂移即 WAIT），R 臂是 R15 域感知强规则（有 fit 即训练），"
                           "两者不是同一策略。Q27 的成本是 Token/延迟（9 调用 11,216 tok），"
                           "训练成本为 0；R 的成本是 CPU 训练且多数被门控拒绝。"
                           "在 A 上两者终值相同（门控全拒），在 B/C 上 R 因门控晋升 1 次而 Q27 不训练"
                           "——终止均值差异同样来自门控，不构成 LLM 决策质量证据。",
        },
    ]


def main() -> int:
    matrix_cells = {}
    for task in TASKS:
        for arm in ARMS:
            matrix_cells[(task, arm)] = cell(task, arm, arm_result(task, arm))
    cells = [matrix_cells[key] for key in sorted(matrix_cells, key=lambda k: (k[0], k[1]))]
    ledger = ledger_summary()
    matrix = {
        "schema": "r17.forward.matrix/1.0",
        "generated_at": now_local(),
        "evidence_class": "DEV (real public projections + local train/predict; "
                          "REAL_GATEWAY only for the Q27 ledger calls)",
        "source": "outputs/experiments/r17-performance-efficiency/forward/runs/**",
        "tasks": TASKS, "arms": ARMS,
        "protocol": {
            "initial_parent": {"A": "sha256:fd1e08b2…", "B": "sha256:c7d819fc…",
                               "C": "sha256:98ec6e30…"},
            "initial_parent_source": "outputs/d0-1/baseline/{A,B,C}/checkpoint.npz",
            "event_stream": EVENT_CEILING,
            "presets": PRESETS,
            "gate": "platform_sdk/trial2_policy.py r17-v1 (gas_risk / regression_risk)",
            "validation_projection": {
                "A": "outputs/d0-1/baseline/A/public/validation.jsonl (1244 rows)",
                "B": "outputs/d0-1/baseline/B/public/validation.jsonl (1679 rows)",
                "C": "outputs/d0-1/baseline/C/public/validation.jsonl (23049 rows)",
                "note": "same fixed host projection contract as the R16 acceptance rounds; "
                        "the hosts' per-round public validation is this projection"},
            "fit_data": "initial public FIT rows (A 445 / B 284 / C 11942) + all released "
                        "events strictly before the current round; public validation is "
                        "never merged into fitting",
            "decision_contract": {
                "rule": "r15_multitask.strong_rule adapted to the single R17 preset",
                "llm": "training_strategy.recommend_training + production selection prompt/parse",
                "arm_semantics": {"S": "never trains", "R": "strong rule + R17 preset",
                                  "R_legacy": "strong rule + pre-R17 preset (A only)",
                                  "R_recipe": "strong rule + r6_boundary_hard recipe (A only)",
                                  "Q27": "27B production analysis + selection (3 rounds/task)",
                                  "H": "27B receipt where evidence is complex/TRAIN, rule otherwise"}},
            "metric_definitions": {
                task: {"event_metric": METRIC[task]["name"], "unit": METRIC[task]["unit"],
                       "n_samples": "per-round event holdout rows (see gate_decisions[].event_n)",
                       "static_baseline": "initial parent prediction on the same event rows"}
                for task in TASKS},
        },
        "cells": cells,
        "benefit_attribution": benefit_attribution(matrix_cells),
        "ledger": ledger,
        "not_run": {
            "arms": [{"task": task, "arm": arm,
                      "reason": matrix_cells[(task, arm)].get("not_run_reason") or
                                (matrix_cells[(task, arm)].get("status"))}
                     for task in TASKS for arm in ARMS
                     if matrix_cells[(task, arm)].get("status") == "NOT_RUN"],
            "events": {task: {"run": (matrix_cells[(task, "Q27")] or {}).get("rounds_run"),
                              "planned": (matrix_cells[(task, "Q27")] or {}).get("rounds_planned"),
                              "not_run_rounds": (matrix_cells[(task, "Q27")] or {})
                              .get("not_run_rounds")}
                       for task in TASKS},
            "q4": "NOT_RUN: qwen measured Qwen3.5-4B legal replies 0/3 on the production "
                  "contract (fixed prompt) / 0 valid, see qwen/07 §2.2; no forward budget spent",
        },
    }
    write_json(FORWARD / "matrix.json", matrix)

    resources = {
        "schema": "r17.forward.resource-efficiency/1.0",
        "generated_at": now_local(),
        "evidence_class": "DEV + REAL_GATEWAY (ledger)",
        "method": {
            "wall_clock": "time.monotonic per round/arm (includes gateway wait for Q27)",
            "cpu": "time.process_time per arm (excludes gateway wait; gateway inference "
                   "runs remotely and appears only as wall time)",
            "memory": "psutil RSS sampled per arm start + process peak (Windows peak_wset)",
            "training_vs_inference": "per-candidate train_run wall/cpu vs event prediction wall",
            "single_training_cost": "mean candidate fit cost on CPU",
            "end_to_end_cost": "per-arm wall/cpu/tokens/calls for the whole 6/8/12-event flow",
            "invalid_training_cost": "candidates trained but not promoted: fit cost still paid",
            "call_metrics": "logical gateway calls from forward/evidence/call-ledger-forward.jsonl",
        },
        "call_budget": ledger,
        "per_arm": [resource_entry(task, arm, arm_result(task, arm))
                    for task in TASKS for arm in ARMS],
        "totals": {
            "arms_run": sum(1 for task in TASKS for arm in ARMS
                            if arm_result(task, arm) is not None),
            "trainings": sum(int((arm_result(task, arm) or {}).get("trainings") or 0)
                             for task in TASKS for arm in ARMS),
            "promotions": sum(int((arm_result(task, arm) or {}).get("promotions") or 0)
                              for task in TASKS for arm in ARMS),
            "wall_seconds": round(sum(float(((arm_result(task, arm) or {}).get("resources") or {})
                                           .get("wall_seconds") or 0)
                                      for task in TASKS for arm in ARMS), 3),
            "cpu_seconds": round(sum(float(((arm_result(task, arm) or {}).get("resources") or {})
                                          .get("cpu_seconds") or 0)
                                     for task in TASKS for arm in ARMS), 3),
        },
        "models_cross_check": {
            "source": "models/recipe-recommendation.json + models/json/*",
            "note": "models workstream measured single-round continuation strength on the "
                    "official public round-1 projection; these are a different (and cheaper) "
                    "cost unit than the forward flow's per-event cumulative fit. They are "
                    "reported side by side, never pooled into one table as a fair comparison.",
        },
    }
    write_json(FORWARD / "resource-efficiency.json", resources)
    print("wrote", FORWARD / "matrix.json", "and", FORWARD / "resource-efficiency.json")
    print("cells:", len(cells), "arms_run:", resources["totals"]["arms_run"],
          "trainings:", resources["totals"]["trainings"],
          "promotions:", resources["totals"]["promotions"],
          "ledger calls:", ledger["calls"], "/", ledger["budget_limit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
