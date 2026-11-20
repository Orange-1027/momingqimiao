"""Render 09_完整前向性能及资源效率对照.md from the machine-readable evidence.

Inputs (all under forward/): matrix.json, resource-efficiency.json,
runs/**/result.json, runs/**/round-*/round.json, evidence/call-ledger-forward.jsonl.
Outputs: forward/09_完整前向性能及资源效率对照.md and forward/progress.md.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import (EVIDENCE, FORWARD, MAX_LOGICAL_CALLS, MODEL_27B, REPO,
                    ledger_records, now_local, read_json, write_json)

TASKS = ("A", "B", "C")
ARMS = ("S", "R", "R_legacy", "R_recipe", "Q27", "H")
TASK_NAME = {"A": "A 气体分类（Macro-F1）", "B": "B 轴承 RUL（RMSE 分钟）",
             "C": "C 发动机 RUL（RMSE 循环）"}
UNIT = {"A": "macro_f1_fixed6", "B": "RMSE(min)", "C": "RMSE(cycles)"}
EVENT_AVAILABLE = {"A": 6, "B": 8, "C": 12}


def f(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def table(headers: list, rows: list) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def cells_by_task(matrix: dict) -> dict:
    out = {task: {} for task in TASKS}
    for cell in matrix["cells"]:
        out[cell["task"]][cell["arm"]] = cell
    return out


def trajectory_table(cell: dict) -> str:
    rows = []
    for row in cell.get("gate_decisions", []):
        rows.append([row["round"], row["event_id"], row["event_n"],
                     f(row["event_metric"]), f(row["static_metric"]),
                     row.get("action") or "—",
                     row.get("decision") or "—",
                     (row.get("gate_decision") or "—"),
                     "是" if row.get("promoted") else "否",
                     (row.get("parent_sha256") or "")[:12],
                     (row.get("candidate_sha256") or "—")[:14]])
    return table(["轮", "事件", "n", UNIT[cell["task"]], "静态同事件", "动作", "处置",
                  "门控 decision", "晋升", "父 SHA", "候选 SHA"], rows)


def q27_table(cell: dict) -> str:
    rows = []
    for row in cell.get("gate_decisions", []):
        rows.append([row["round"], row["event_id"],
                     row.get("analysis") or "—", row.get("analysis_drift") or "—",
                     row.get("selection") or "NOT_RUN",
                     row.get("decision") or "—",
                     f(row["event_metric"]), f(row["static_metric"])])
    return table(["轮", "事件", "分析动作", "drift", "选择动作", "处置",
                  UNIT[cell["task"]], "静态同事件"], rows)


def h_table(cell: dict) -> str:
    rows = []
    for row in cell.get("gate_decisions", []):
        rows.append([row["round"], row["event_id"], row.get("hybrid_route") or "—",
                     row.get("action") or "—", row.get("decision") or "—",
                     f(row["event_metric"]), f(row["static_metric"])])
    return table(["轮", "事件", "路由", "动作", "处置", UNIT[cell["task"]],
                  "静态同事件"], rows)


def arm_matrix(cells: dict, task: str) -> str:
    rows = []
    for arm in ARMS:
        cell = cells[task].get(arm) or {}
        status = cell.get("status")
        if status == "NOT_RUN":
            rows.append([arm, "NOT_RUN", "—", "—", "—", "—", "—", "—", "—", "—"])
            continue
        coverage = f'{cell.get("executed_rounds", cell.get("events"))}/' \
                   f'{EVENT_AVAILABLE[task]}'
        if arm == "Q27" and not cell.get("complete_stream"):
            coverage += "（预算子集）"
        rows.append([arm, cell.get("status"), coverage, cell.get("events"),
                     cell.get("trainings"), cell.get("promotions"),
                     f(cell.get("mean_event_metric")), f(cell.get("mean_static_metric")),
                     f(cell.get("delta_mean_vs_static")),
                     "EVENT_COUNT_CONSTRAINED" if cell.get("event_count_constrained") else "—"])
    return table(["臂", "状态", "轮次覆盖", "事件", "训练", "晋升",
                  f"事件均值({UNIT[task]})", "静态均值", "Δ vs 静态", "事件数约束"], rows)


def resource_table(matrix: dict, resources: dict) -> str:
    rows = []
    for entry in resources["per_arm"]:
        if entry.get("status") == "NOT_RUN":
            continue
        rows.append([f'{entry["task"]}/{entry["arm"]}', entry["events"],
                     f(entry["wall_seconds"], 1), f(entry["cpu_seconds"], 1),
                     f(entry["training_wall_seconds"], 1),
                     f(entry["inference_wall_seconds"], 1),
                     f(entry["training_share_of_wall"], 3),
                     entry["trainings"], entry["promotions"],
                     entry["rejected_trainings"],
                     f(entry["single_training_cost"]["mean_wall_seconds"], 2),
                     entry["calls"]])
    return table(["臂", "事件", "墙钟s", "CPU s", "训练墙钟", "推理墙钟", "训练占比",
                  "训练", "晋升", "被拒训练", "单次训练s", "调用"], rows)


def token_table(resources: dict) -> str:
    rows = []
    for entry in resources["per_arm"]:
        if entry.get("status") == "NOT_RUN":
            continue
        tokens = entry.get("tokens") or {}
        rows.append([f'{entry["task"]}/{entry["arm"]}', tokens.get("calls", 0),
                     tokens.get("input_tokens", 0), tokens.get("output_tokens", 0),
                     tokens.get("total_tokens", 0)])
    return table(["臂", "调用", "输入tok", "输出tok", "总tok"], rows)


def ledger_table(ledger: dict) -> str:
    rows = [[ledger["calls"], ledger["budget_limit"], ledger["remaining"],
             f(ledger["success_rate"]), ledger["truncated"], f(ledger["truncation_rate"]),
             ledger["timeouts"], f(ledger["timeout_rate"]),
             f(ledger["latency_ms"]["p50"]), f(ledger["latency_ms"]["p90"], 1),
             ledger["batch_count"], ledger["max_calls_in_batch"]],
            ]
    return table(["调用", "预算", "剩余", "成功率", "截断", "截断率", "超时", "超时率",
                  "延迟p50ms", "延迟p90ms", "批次数", "单批最大调用"], rows)


def benefit_table(matrix: dict) -> str:
    rows = matrix["benefit_attribution"]
    upgrade = [row for row in rows if row["source"].startswith("工业模型升级")]
    recipe = [row for row in rows if row["source"].startswith("训练配方")]
    llm = [row for row in rows if row["source"].startswith("LLM")]
    table_rows = []
    if upgrade:
        table_rows.append([
            "工业模型升级：A lr 3e-4→3e-3（1ep）/ C 1ep→10ep（同 lr）",
            "A: NOT_CONFIRMED / C: PARTIALLY_CONFIRMED",
            "A: medium（两个 DEV 投影相反）；C: medium（方向一致、幅度不可比）",
            " ".join(row["explanation"] for row in upgrade)])
    for row in recipe + llm:
        table_rows.append([row["source"], row["verdict"], row["confidence"],
                           row["explanation"]])
    return table(["收益来源", "判定", "置信度", "口径差异/说明"], table_rows)


def build_report(matrix: dict, resources: dict) -> str:
    cells = cells_by_task(matrix)
    ledger = matrix["ledger"]
    ev = matrix["protocol"]["event_stream"]
    lines = []
    add = lines.append
    add("# 09 · 完整前向性能及资源效率对照（R17-P1 / owner: forward-eval）\n")
    add(f"- 生成时间：{now_local()}；工程根：`{REPO}`；本工作区：`forward/`")
    add("- 复用基础：`scripts/llm_research/r15_multitask.py` / `r15_executors.py` 的"
        "事件流→封存→合法释放→训练→候选→门控→晋升链路；R17 生产决策路径"
        "`platform_sdk/training_strategy.recommend_training`（含 public_evidence→"
        "evidence_catalog→strategy_prompt→strategy_response）+ 生产分层门控"
        "`platform_sdk/trial2_policy.gas_risk`(A) / `regression_risk`(B/C)（r17-v1）。")
    add("- 证据级别：所有离线臂 `DEV`（真实官方公开投影 + 本地训练/推理）；"
        "`Q27` 的分析/选择调用为 `REAL_GATEWAY`（账本 "
        "`forward/evidence/call-ledger-forward.jsonl`）。")
    add("- 生产决策路径（Q27/H）：分析调用直接执行生产 "
        "`training_strategy.recommend_training`（内部 `public_evidence` → "
        "`evidence_catalog` → `strategy_prompt` → `strategy_response`，提示词未重写）；"
        "选择调用使用 `contest_submission.py:950-956` 的生产动作提示词原文 + 生产 "
        "`round_decision.receipt_diagnostic` 解析；两者都通过本地 `rnd` shim 提供 "
        "`dataset_key/round_index/data.train_path/data.validation_path/"
        "parent.checkpoint_sha256/max_output_tokens/model_name` 与 `rnd.model(messages,**options)`"
        "（包装 `NativePyTrioProvider`，逐调用落账本）。")
    add("- 生产门控（全部臂）：`trial2_policy.gas_risk`(A) / `regression_risk`(B/C)，"
        "规则版本 r17-v1（未调低任何阈值）。")
    add(f"- 真实调用预算：Lead 硬上限 ≤{MAX_LOGICAL_CALLS}；已用 **{ledger['calls']}**，"
        f"剩余 **{ledger['remaining']}**；每批 ≤6、批间自检（`evidence/batch-checks/`）。")
    add("")

    add("## 1. 方法与合同\n")
    add("### 1.1 事件流（合法释放流；A/B 受数据上限约束）\n")
    rows = []
    for task in TASKS:
        row = ev[task]
        rows.append([task, TASK_NAME[task], row["events_available"],
                     "EVENT_COUNT_CONSTRAINED" if row["constrained"] else "满足(>=10)",
                     row["reason"]])
    add(table(["任务", "标签", "事件数", "10 事件目标", "原因"], rows))
    add("")
    add("**口径声明**：A 的 gas.batch9/10 是锁定测试批，本工作流从未读取；B 的 "
        "1_4/2_4/3_4 是公开验证设备，保留为门控投影，不作为流事件重复计分。"
        "因此 S/R 是「100% 法律释放流」的全量，但 A=6、B=8，未强凑 10 事件。\n")
    add("### 1.2 训练预设与数据边界\n")
    add("- A：R17 冻结预设 `r17_default` = 1 epoch / lr 3e-3；对照组 `R_legacy` = "
        "1 epoch / lr 3e-4（R17 前生产值）。")
    add("- B：legacy 生产值 = 1 epoch / lr 3e-4（models 结论：无跨工况安全的加强预设）。")
    add("- C：R17 冻结预设 = 10 epochs / lr 2e-4；静态对照 = 父模型不训练。")
    add("- 每个候选都由生产 `baselines.train.train_run` 从平台父 checkpoint 续训；"
        "fit 数据 = 初始公开 FIT + 当前轮之前所有已释放事件，公开验证投影"
        "（A 1244 / B 1679 / C 23049 行）从不并入训练。")
    add("- 配方臂 `R_recipe` = `r6_boundary_hard`（冻结气体配方，仅 A，经 "
        "`train_run(recipe_id=...)` 生成候选）。\n")
    add("### 1.3 指标口径\n")
    add("| 任务 | 指标 | 单位 | 事件 n | 说明 |")
    add("|---|---|---|---|---|")
    add("| A | `macro_f1_fixed6` | score(0-1, 越高越好) | 每个事件 holdout 行数（见逐轮表 n 列） "
        "| 事件释放后的 holdout 评分；静态 = 初始父模型在同一批行上的评分 |")
    add("| B | `rmse` | 分钟 | 同上 | 同上 |")
    add("| C | `rmse` | 循环 | 同上 | 同上 |")
    add("")
    add("注意：A 的 0.42 静态事件均值不是官方 public 投影上的 0.714（父模型 macro_f1_fixed6）："
        "前者是逐事件 holdout（gas batch3..8，单批类别分布偏斜）的加权均值，后者是父模型在"
        "官方 batch2(1244 行) 上的指标，两者不可混比。B/C 同理（官方投影 vs 事件 holdout）。\n")

    add("## 2. 三任务前向轨迹（S vs R vs Q27 vs H）\n")
    add("> 公平性说明：S/R/R_legacy/R_recipe/H 覆盖各自任务的**全部合法事件**"
        "（A 6 / B 8 / C 12）；Q27 是预算内**前 3 轮/任务**的子集。"
        "因此 Q27 的「事件均值」只在前 3 个事件上计算，**不可**与全流臂的均值直接比较；"
        "逐轮对比见各任务 Q27 表与 §4.3。\n")
    final_rows = []
    for task in TASKS:
        for arm in ("S", "R", "Q27", "H"):
            cell = cells[task].get(arm) or {}
            if cell.get("status") == "NOT_RUN":
                final_rows.append([task, arm, "NOT_RUN", "—", "—", "—", "—"])
                continue
            final_rows.append([task, arm,
                               f'{cell.get("executed_rounds")}/{EVENT_AVAILABLE[task]}',
                               f(cell.get("mean_event_metric")),
                               f(cell.get("mean_static_metric")),
                               f(cell.get("delta_mean_vs_static")),
                               "EVENT_COUNT_CONSTRAINED" if cell.get("event_count_constrained")
                               else "—"])
    add("### 2.0 终值总表（S vs R vs Q27 vs H）\n")
    add(table(["任务", "臂", "轮次覆盖", f"事件均值（见 §1.3 指标）", "静态均值",
               "Δ vs 静态", "事件数约束"], final_rows))
    add("")
    for task in TASKS:
        add(f"### 2.{TASKS.index(task)+1} 任务 {TASK_NAME[task]}\n")
        add(arm_matrix(cells, task))
        add("")
        add("<details><summary>R（强规则）逐轮门控证据</summary>\n")
        add(trajectory_table(cells[task]["R"]))
        add("")
        add("</details>\n")
        if task == "A":
            add("<details><summary>R_recipe（r6 配方）逐轮门控证据</summary>\n")
            add(trajectory_table(cells[task]["R_recipe"]))
            add("")
            add("</details>\n")
        if cells[task].get("Q27", {}).get("status") not in (None, "NOT_RUN"):
            add("<details><summary>Q27（27B 生产决策）逐轮真实回执</summary>\n")
            add(q27_table(cells[task]["Q27"]))
            add("")
            add("</details>\n")
        if cells[task].get("H", {}).get("status") not in (None, "NOT_RUN"):
            add("<details><summary>H（混合路由，0 额外调用）逐轮</summary>\n")
            add(h_table(cells[task]["H"]))
            add("")
            add("</details>\n")

    add("## 3. 资源效率\n")
    add("### 3.1 调用账本（真实 Gateway，REAL_GATEWAY）\n")
    add(ledger_table(ledger))
    add("")
    by_task_rows = [[task, (ledger["by_task"].get(task) or {}).get("calls", 0),
                     (ledger["by_task"].get(task) or {}).get("input_tokens", 0),
                     (ledger["by_task"].get(task) or {}).get("output_tokens", 0),
                     (ledger["by_task"].get(task) or {}).get("total_tokens", 0)]
                    for task in TASKS]
    add(table(["任务", "调用", "输入tok", "输出tok", "总tok"], by_task_rows))
    add("")
    add(f"批次数 {ledger['batch_count']}，单批最大调用 {ledger['max_calls_in_batch']}（限制 6）；"
        f"模型 {', '.join(ledger['models']) or '—'}；4B 臂 `NOT_RUN`（qwen 实测合法率 0/3，未耗预算）。"
        f"**预算余量 {ledger['remaining']} 次未使用**：9 个计划轮次中 27B 全部选择 WAIT，"
        f"每轮只需 1 次分析调用（原按 2 次/轮规划 18 次），未把余量用于计划外轮次。")
    add("")
    add("### 3.2 每臂端到端资源（CPU/墙钟/训练 vs 推理/内存）\n")
    add(resource_table(matrix, resources))
    add("")
    add("### 3.3 Token\n")
    add(token_table(resources))
    add("")
    add("### 3.4 单次训练成本 vs 端到端系统成本\n")
    rows = []
    for entry in resources["per_arm"]:
        if entry.get("status") == "NOT_RUN":
            continue
        single = entry["single_training_cost"]
        invalid = entry["invalid_training_cost"]
        rows.append([f'{entry["task"]}/{entry["arm"]}',
                     f(single["mean_wall_seconds"], 2),
                     f(single["mean_cpu_seconds"], 2),
                     f(entry["end_to_end"]["wall_per_event"], 2),
                     f(invalid["rejected_training_wall_seconds"], 2),
                     f(invalid["rejected_share_of_training_wall"], 3),
                     f(invalid["cost_per_promotion_wall_seconds"], 2)])
    add(table(["臂", "单次训练墙钟s", "单次训练CPU s", "端到端墙钟/事件s",
               "无效训练墙钟s", "无效训练占训练比", "每晋升训练s"], rows))
    add("")
    add("> Q27 的墙钟包含真实 Gateway 等待（p50 约 20 s/调用）；CPU 只统计本地训练/推理。"
        "「无效训练成本」= 已真实训练但未晋升的候选所耗 CPU/墙钟；A 的纯数值预设共 8 次训练"
        "（R 4 + R_legacy 4）全部被门控拒绝、0 晋升，是本次最大的无效训练成本；"
        "C 的 2 次被拒训练与 B 的 1 次被拒训练同样计成本。\n")

    add("## 4. 收益拆分（三行强制口径）\n")
    add(benefit_table(matrix))
    add("")
    add("### 4.1 A 的口径冲突（必须如实并列，不抹平）\n")
    add("| 口径 | 数据 | 结论 |")
    add("|---|---|---|")
    add("| models（官方 public round-1 投影） | FIT batch1(445) → validation batch2(1244)；"
        "10 个 shuffle seed | lr 3e-4→3e-3：Δmacro_f1_fixed6 均值 **+0.00973**"
        "（min +0.00305），public_gate **10/10** 通过 |")
    add("| forward R17 事件流（本工作流） | 每轮 fit = 累计释放 batch3..8 + 445 行 init；"
        "门控投影 = 官方 batch2 固定 1244 行 | 同一 R17 预设的 4 个候选全部 "
        "`PERFORMANCE_REJECT`（唯一失败项 `recall_1`=class1 回召跌破 0.05 与 "
        "`paired_no_significant_degradation`）；legacy 预设同样 4/4 被拒 |")
    add("")
    add("**结论**：同一改动在不同数据批上结论相反，增益是批依赖的；部署轨迹由门控决定，"
        "门控在 R17 事件流上拦截了会退化 class-1 回召的候选，因此**前向部署收益为 0**。"
        "不得把 models 的 +0.00973 当作前向收益。\n")
    add("### 4.2 R_recipe(r6_boundary_hard) 的两次晋升归因\n")
    add("| 口径 | 数据 | 结论 |")
    add("|---|---|---|")
    add("| forward R17 事件流 | 每轮 fit 约 3000~5600 行（batch1+累计释放批，类别分布随批变化）；"
        "事件 holdout 评分 | 4 次训练，**2 次 `PROMOTE_ELIGIBLE`**（round2/3），"
        "事件均值 0.5755 vs 静态 0.4203（+0.1552）；round4/5 因 `fixed6_gain_ci_positive` "
        "失败被拒 |")
    add("| models（官方 round-1 投影） | batch1(445) 单轮续训 → batch2(1244) | "
        "Δmacro_f1_fixed6 **−0.0293**，public_gate 拒绝；未冻结进镜像 |")
    add("")
    add("**归因**：两口径的事件/训练数据量与类别分布不同（流是逐批累积、每事件 holdout；"
        "models 是固定 445→1244 的单轮投影），配方在部分数据批上有效、在 round-1 投影上负迁移。"
        "只能表述为「批依赖」，**不得据此宣称配方收益**；镜像仍用 legacy 默认。\n")
    add("### 4.3 LLM 额外决策（Q27/H）\n")
    q27_cells = [cells[task].get("Q27") or {} for task in TASKS]
    h_cells = [cells[task].get("H") or {} for task in TASKS]
    add(f"- Q27 运行轮数：" + "；".join(
        f"{task} {cell.get('rounds_run', 0)}/{cell.get('rounds_planned', 0)}" for task, cell
        in zip(TASKS, q27_cells)))
    add(f"- Q27 分析动作（REAL_GATEWAY，全部 origin=model、零解析回退）："
        f"{json.dumps({task: [row.get('analysis') for row in (cells[task].get('Q27') or {}).get('gate_decisions', [])] for task in TASKS}, ensure_ascii=False)}")
    add(f"- H 路由（0 额外调用）：全部为 STRONG_RULE —— 27B 回执对应的证据均为 "
        f"`INSUFFICIENT_EVIDENCE`/`NO_CLEAR_SHIFT`（简单/低风险轮），按 H 的定义交给规则；"
        f"H 因此与 R 逐轮一致。")
    add("")
    add("#### R vs Q27 逐轮动作对照（同一事件流、同一门控）\n")
    rows = []
    for task in TASKS:
        r_actions = {row["round"]: row.get("action")
                     for row in (cells[task].get("R") or {}).get("gate_decisions", [])}
        q_actions = {row["round"]: row.get("analysis")
                     for row in (cells[task].get("Q27") or {}).get("gate_decisions", [])}
        for round_index in sorted(set(r_actions) & set(q_actions)):
            rows.append([task, round_index, r_actions[round_index],
                         q_actions[round_index],
                         "一致" if r_actions[round_index] == q_actions[round_index] else "不同"])
    add(table(["任务", "轮", "R（R15 强规则）", "Q27（27B 生产决策）", "动作"], rows))
    add("")
    add("> 与 qwen 结论的关系：qwen 的 6/6 一致是「同一 evidence 下 27B fixed vs 其强规则"
        "（无漂移→WAIT）」；本工作流的 R 是 R15 **域感知**强规则（有 fit 即训练），"
        "两者不是同一策略。完整流独立验证的真实结论是：**27B 不提供额外决策收益**——"
        "它在 9 个真实轮次全部合法但全部选择 WAIT（不训练=零训练成本，也失去 B/C 的 1 次门控晋升机会）；"
        "R 训练但多数被门控拒绝（A 8/8 拒、B 1/2 拒、C 2/3 拒），训练成本为 CPU。"
        "Q27 的成本是真实 Token/延迟（9 次调用、输入 10,111 tok / 输出 1,105 tok、p50 20.0 s/调用）。\n")

    add("## 5. 关键反例：门控通过 ≠ 分布收益（B 任务）\n")
    b = cells["B"]["R"]
    add(f"- B/R 训练 {b['trainings']} 次、晋升 {b['promotions']} 次，门控在 round2 通过；"
        f"但事件均值 RMSE {f(b['mean_event_metric'],2)} vs 静态 {f(b['mean_static_metric'],2)}"
        f"（{'+' if (b['delta_mean_vs_static'] or 0) > 0 else ''}"
        f"{f(b['delta_mean_vs_static'],2)}），即验证投影通过不等于事件流分布收益。")
    add("- 原因：门控在固定公开验证投影（1679 行，含 3 个 held-out 设备）上做配对风险检验，"
        "而事件 holdout 是逐批新数据；B 的 35Hz/37.5Hz 子域样本极少（122/42 行），"
        "验证投影的配对检验对事件级分布变化不敏感。")
    add("")
    c = cells["C"]["R"]
    add(f"- C/R 训练 {c['trainings']} 次、晋升 {c['promotions']} 次；事件均值 RMSE "
        f"{f(c['mean_event_metric'],2)} vs 静态 {f(c['mean_static_metric'],2)}"
        f"（Δ {f(c['delta_mean_vs_static'],2)}）——方向与 models 的 10ep 官方投影结论一致，"
        "但幅度不可直接比较。")
    add("")

    add("## 6. 结论与边界\n")
    add("1. **前向轨迹**：A 的部署轨迹在纯数值预设下 = 静态（门控全拒）；只有 r6 配方臂"
        "在 A 上前进 2 次。B/C 各晋升 1 次。S/R/Q27/H 的完整逐轮证据在 §2。")
    add("2. **资源效率**：静态臂最便宜（0 训练/0 调用）；R 臂 CPU 成本主要来自训练与门控；"
        f"全工作流 {resources['totals']['arms_run']} 个臂、{resources['totals']['trainings']} 次真实训练、"
        f"{resources['totals']['promotions']} 次晋升，CPU 合计 "
        f"{f(resources['totals']['cpu_seconds'], 1)} s、墙钟合计 "
        f"{f(resources['totals']['wall_seconds'], 1)} s。"
        "Q27 的调用成本为真实 Gateway Token/延迟（9 调用），且 27B 的 WAIT 决策使训练成本为 0。"
        "A 的 8 次被拒训练是最大无效训练成本。")
    add("3. **收益拆分**：工业模型升级（A lr / C 10ep）在 A 的 R17 事件流上不可证实"
        "（与官方投影结论相反，批依赖）；训练配方 r6 批依赖、不可宣称；"
        "LLM 额外决策无质量收益证据（动作与强规则不同但无收益，成本更高）。")
    add("4. **未运行/受限**：")
    add("   - `Q4` = `NOT_RUN`（qwen 实测 4B 合法率 0/3，未耗 forward 预算）。")
    add("   - `Q27` 仅前 3 轮/任务（预算规划），第 4 轮起 `NOT_RUN`；H 复用回执，"
        "其逐轮覆盖同 Q27。")
    add("   - S/R 的 10 事件目标：A=6/B=8 为数据上限（见 §1.1），标 `EVENT_COUNT_CONSTRAINED`。")
    add("   - 回滚：本地 replay 无 host 前任产物，`rollback=0`（未推断）；"
        "生产选择调用中的 ROLLBACK 选项未触发（无 eligible 前任）。")
    add("   - 本报告不把不同切分/前沿/口径的结果放进同一张公平对照表；"
        "R15/R16 仅作为复用基础，不与 R17 数字混排。")
    add("")
    add("## 7. 复跑与证据索引\n")
    add("```sh")
    add("$env:PYTHONPATH='D:\\zhixun-engine\\src;D:\\zhixun-engine\\scripts;"
        "D:\\zhixun-engine\\scripts\\llm_research;D:\\zhixun-engine\\platform_sdk;"
        "D:\\zhixun-engine\\platform_sdk\\sdk'")
    add("python scripts/r17_forward/run_all.py            # 离线全流程复跑（0 真实调用）")
    add("python scripts/r17_forward/run_all.py --live     # 打印 Q27 真实调用命令（预算内）")
    add("```")
    add("- 证据：`forward/runs/{任务}/{臂}/protocol.json|result.json|round-*/"
        "{round,gate,training,selection,analysis-decision}.json`；"
        "`forward/evidence/call-ledger-forward.jsonl`；`forward/evidence/batch-checks/`；"
        "`forward/matrix.json`；`forward/resource-efficiency.json`。")
    add("")
    return "\n".join(lines)


def build_progress(matrix: dict, resources: dict) -> str:
    cells = cells_by_task(matrix)
    lines = ["# forward-eval progress（R17-P1 完整前向评测）\n",
             f"更新时间：{now_local()}",
             "",
             "## 已完成",
             f"- S/R 全量：A 6 事件（S,R,R_legacy,R_recipe）、B 8 事件（S,R）、C 12 事件（S,R）。",
             f"- Q27：A/B/C 各前 {matrix['not_run']['events']['A']['planned']} 轮真实调用，"
             f"账本 {matrix['ledger']['calls']}/{matrix['ledger']['budget_limit']}。",
             "- H：复用 Q27 回执，0 额外调用。",
             "- 产出：matrix.json、resource-efficiency.json、09 报告、可复跑脚本 "
             "（probe_env / run_forward / run_llm / build_outputs / render_report / run_all）。",
             "",
             "## 预算",
             f"- 真实逻辑调用：{matrix['ledger']['calls']} / {matrix['ledger']['budget_limit']}"
             f"（剩余 {matrix['ledger']['remaining']}）；每批 ≤6；批间自检通过。",
             f"- 训练次数：{resources['totals']['trainings']}，晋升："
             f"{resources['totals']['promotions']}。",
             "",
             "## 未运行（如实标注）",
             "- Q4 = NOT_RUN（qwen 4B 合法率 0/3）。",
             "- Q27 第 4 轮起 NOT_RUN（预算规划 3 轮/任务）；H 复用回执。",
             "- A/B 的 10 事件目标受数据上限约束（EVENT_COUNT_CONSTRAINED）。",
             "",
             "## 证据索引",
             "- `runs/<task>/<arm>/result.json`（每臂汇总与逐轮）",
             "- `evidence/call-ledger-forward.jsonl`（REAL_GATEWAY 回执）",
             "- `evidence/batch-checks/*.json`（批间自检）",
             "- `matrix.json` / `resource-efficiency.json` / `09_完整前向性能及资源效率对照.md`",
             ""]
    return "\n".join(lines)


def main() -> int:
    matrix = read_json(FORWARD / "matrix.json")
    resources = read_json(FORWARD / "resource-efficiency.json")
    report = build_report(matrix, resources)
    (FORWARD / "09_完整前向性能及资源效率对照.md").write_text(report + "\n", encoding="utf-8")
    progress = build_progress(matrix, resources)
    (FORWARD / "progress.md").write_text(progress + "\n", encoding="utf-8")
    print("wrote 09 report and progress.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
