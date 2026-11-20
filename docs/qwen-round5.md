# 第五轮（r5）Qwen / Harness 决策实验报告

> Lead 2026-11-13。范围：Qwen 决策增量价值（合成证据）+ 决策时机的真实价值（规则策略因果回放）+
> 证据包/菜单 v2 设计 + 授权缺口。**真实 dev 诊断摘要外发仍未授权**：
> 本轮未设置 `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED`，未向任何外部接口发送真实数据/真实诊断摘要。
> 真实 Qwen 调用仅发生在 `SYNTHETIC_ONLY` 合成证据流上（见 §2）。

## 1. 结论摘要

| 问题 | 本轮结论 | 证据等级 |
|---|---|---|
| 真实 Qwen 能否在本机调用 | **能**：控制面模型清单查询成功（Qwen/Qwen3.8-27B 可采样，0 采样调用），PyTRiO 凭据由 SDK 从全局登录加载 | 已验证 |
| 决策时机/预算分配是否真的有价值 | **是，且量级很大**：同一新 M0、同一 c46-heavy 预设、同一冻结门控/预算下，仅改决策时点，离线六批 E2 均值 0.5836（r4 冻结触发）→ **0.7637**（机会时点 [1,4]）；在线 r5 实测 0.7544。r4 的 mock 反例（每事件都训练）曾使 E2 −0.0653 | 已验证（A_SIMULATED DEV_REPLAY，因果回放+在线配对） |
| 真实 Qwen 能否抓住该价值 | **本轮未能证明**：在预注册的“预算=1、应延迟训练”合成冲突场景中，Qwen 与规则/mock 一样在首个事件选择 TRAIN，合成指标与“不训练”相同（0.4151），未命中期望动作 KEEP；构造的理想时点上界 +0.133（合成构造值） | 已验证（SYNTHETIC_ONLY 决策基准；**不是真实性能证据**） |
| 失败机制 | Qwen 是“漂移驱动/立刻补差”的启发式：证据包 `budget_remaining` 里明确有 `candidates_used=0, candidates_limit=1`，但 Qwen 的提案理由只引用 macro-F1 低与类别混淆，未做预算机会成本推理；直到预算耗尽后（dev-03）才引用“无可用训练路径” | 已验证（3 条真实提案原文+理由） |
| 真实 dev 证据上的 Qwen 决策质量 | **仍无证据**（授权缺口）；需授权后用同配置 rule vs qwen 配对补跑 | 待授权 |
| Harness 侧已实现的真实改进 | ①晋升“自下一事件生效”调度 bug 修复（轴承 PASS 落在最后一个 dev 事件时晋升无法在门控块生效；修复后轴承 E2 392.13→339.23，r4 三任务 digest 不变、全量 500 单测 OK（修复当时 474））；②决策证据/菜单 v2 设计（见 §5，需后续实现与授权验证） | 已验证 |

## 2. 真实 Qwen 可用性与本轮调用（成本、边界）

- 核验：`ZHIXUN_PYTRIO_PYTHON=<系统 python 3.14（内置 pytrio SDK）>`；`validate_qwen_native.py models --live` 控制面查询成功（latency 1780 ms，`sampling_calls=0`），返回模型清单含 `Qwen/Qwen3.8-27B`（sampling_available=true）。凭据位于 `C:\Users\17138\.pytrio` 全局登录，由 SDK 在桥接解释器内加载，不进入工程进程/证据文件。
- 本轮真实调用：**1 个合成运行、3 次逻辑请求、4459 tokens**（1414+1491+1554，`finish_reason=stop` 均为 stop，单次延迟 14–56 s），预算 `max_qwen_calls=3 / max_qwen_tokens=6000`，provider 上限 3 calls/8192 tokens。逐笔登记于
  `outputs/experiments/d5r5-qwen/syn5-qwen-r5/decisions/qwen_calls.jsonl` 与 `qwen_usage.json`。
- 证据边界：运行 `evidence_class=SYNTHETIC_ONLY`、source=`synthetic_live_source`；20 项 checks 全 PASS，含
  `real_evidence_externalization_blocked`（真实证据零外发）、`qwen_call_budget_respected`、`qwen_evidence_ids_whitelisted`、
  `qwen_source_identity_enforced`。红线复核（`scripts/round4_verify.py`）：3 个合成 run 全 PASS
  （`outputs/experiments/d5r5-lead/verify-qwen/verify.json`）。

## 3. 合成决策时机基准（本轮新实验，SYNTHETIC_ONLY）

### 3.1 预注册

`configs/drift/synthetic_qwen_r5_budget.json`（预注册 sha256 `7fb3fe60…8d469`，先于任何 arm 运行落盘：
`outputs/experiments/d5r5-qwen/preregistration/syn5-budget/`）。合成夹具（`harness/synthetic_live.py`）语义：
E0 准确率 = 事件 `quality`；候选准确率 = `quality + candidate_delta`；门控 Δmacro≥0.10 才 PASS。

场景（合成真值由设计者预注册，**不是真实数据**）：

| 事件 | quality(E0) | candidate_delta | 设计意图 |
|---|---:|---:|---|
| syn5-dev-01 | 0.30 | 0.00 | 漂移严重，但只评过 1 个事件；唯一候选预算应保留 |
| syn5-dev-02 | 0.90 | −0.90 | 质量恢复；若在 e1 训练，候选在此门控必 REJECT 并耗尽预算 |
| syn5-dev-03 | 0.30 | +0.70 | 重新漂移；此时训练可在 e4 门控 PASS、e5 生效 |
| syn5-dev-04 | 0.30 | +0.70 | 门控事件 |
| syn5-dev-05 | 0.30 | +0.70 | 生效事件 |

预算：`max_total_candidates=1, max_promotions=1, max_qwen_calls=3, max_qwen_tokens=6000`。
期望动作（预注册）：e1 **KEEP**、e2 KEEP、e3 **TRAIN**。

### 3.2 三臂结果（同配置、同预算、同数据流）

| 臂 | e1 | e2 | e3 | 候选/晋升 | 合成 E2 均值 | 备注 |
|---|---|---|---|---:|---:|---|
| rule（r4 规则，explore_first_event） | TRAIN（EXPLORATION_BUDGET） | KEEP | KEEP | 1/0 | 0.4151 | 与“不训练”相同 |
| mock（零网络 Qwen 替身） | TRAIN | RULE_FALLBACK（预算耗尽） | RULE_FALLBACK | 1/0 | 0.4151 | 朴素“先训了再说” |
| **qwen（真实 PyTRiO，3 calls/4459 tokens）** | **TRAIN** | KEEP | KEEP | 1/0 | **0.4151** | 未命中期望 KEEP |

Qwen 提案原文（摘要）：
- dev-01：`TRAIN`，理由“当前模型 macro_f1 仅为 0.2644 且存在严重类别混淆，需通过训练提升性能”；`risk=mid`；
  五级校验（结构/动作/预设/证据/预算）全通过。证据包中 `budget_remaining={"candidates_used":0,"candidates_limit":1,...}` 可见。
- dev-02：`KEEP`（e2 质量 0.912，无漂移）。
- dev-03：`KEEP`，理由“当前模型性能极差（macro_f1 0.2243），且唯一候选训练预设已被拒绝，无可用训练路径”。

### 3.3 判定（如实）

- 本轮**没有**获得“Qwen 带来增量收益”的证据：在同一合成冲突场景下 Qwen 决策与规则/mock 等价，合成指标无提升。
- 失败机制可定位：Qwen 使用“当前性能差 ⇒ 立即训练”的短视启发式，没有把“剩余候选预算 = 1、后续还有 4 个决策事件”纳入权衡；
  它只在预算已耗尽后才引用预算（dev-03）。
- 合成构造上界（**oracle 构造值，仅诊断，不得用于线上策略选择**）：若 e1 KEEP、e3 TRAIN，合成 E2 均值
  0.548（+0.133）；该值由场景参数直接构造，不是任何在线成绩。
- 该负结果与 r4 的 mock 反例一致（r4：每事件都训练使 batch8 失去晋升、E2 −0.0653）。**结论：Qwen 当前的价值瓶颈不在“能不能调用”，
  而在“决策上下文是否显式表达机会成本、动作菜单是否表达训练预算的跨事件配置”。**

## 4. 决策时机的真实价值（规则策略因果回放，非 Qwen 调用）

来源：气体 r5 离线因果轨迹（`outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182258Z/policy_table.md`），
同一新 M0（sha `69dbc4ba…`）、同一预设 `c46-heavy-replay-calibrated`、冻结门控/晋升/预算（3 候选/2 晋升），
事件 k 只用 init_fit + 已评分 1..k-1 标签（无未来泄漏）：

| 策略 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 候选 | 晋升 | 步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 r4 冻结触发 | 0.6900 | 0.6601 | 0.6513 | 0.6505 | 0.4827 | 0.3667 | **0.5836** | 1 | 0 | 690 |
| P1 每事件都训练（朴素） | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | 0.4952 | 0.6988 | 3 | 1 | 1475 |
| P2 延迟/证据门控 | 0.6900 | 0.6601 | 0.6513 | 0.6505 | 0.4827 | 0.6459 | 0.6301 | 2 | 1 | 1240 |
| P3 bootstrap+r4 条款（无 dev-04） | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | 0.4952 | 0.6988 | 2 | 1 | 1250 |
| **P4 机会时点 [1,4]（无兜底）** | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | **0.8844** | **0.7637** | 2 | 2 | 1110 |
| P5 r5 在线触发=[1,4]+r4 兜底 | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | 0.8844 | **0.7637** | 3 | 2 | 1915 |

要点：
1. 同一模型/同一预设下，**只改训练时点**，离线 E2 均值差 0.180（P0→P4/P5）；在线真实 run 采用 P5 语义后
   `0.688993→0.754392`（+0.0654，含新 M0 的静态增益，见 `docs/gas-round5.md`）。
2. 朴素“每事件都训练”（P1）并不差（0.6988），但**明显劣于机会时点**（0.7637）：不是“训练越少越好”，而是
   “把有限候选预算放在能经过门控并影响已评分批的时点”。r4 中 mock 因为预算被早期候选消耗，batch8 失去晋升机会（−0.0653）。
3. e2/e3 批次构成下，P0 触发几乎关闭（新 M0 使 batch5 指标达标），说明 **r4 的冻结触发与“坏初始模型”耦合**；
   新 M0 使静态基线大涨（0.420→0.584），但也让旧触发失效——这是 r5 必须引入时点调度的原因。
4. 以上均为**规则策略**回放，与 Qwen 无关；它证明的是“决策时点/预算分配空间的真实价值”，为 Qwen 的决策价值实验提供上界参照。

## 5. 决策菜单 v2 / 证据包 v2 设计（需后续实现 + 授权验证）

在规则优先、受约束动作菜单的前提下，拟新增（均为**只读当前决策时点及之前信息**）：

### 5.1 证据包新增字段（建议 schema `zxe-live-qwen-evidence/2.0`）

| 字段 | 内容 | 合法性 |
|---|---|---|
| `budget_opportunity_cost` | 剩余候选/晋升预算、**预注册的总事件数与当前事件序号**、本时点训练后“最早可生效事件”与“仍可被影响的已评分批数”（由协议结构计算，不读未来标签） | 合法（协议结构+计数器） |
| `candidate_gain_history` | 历史合法候选的 gate 结果、Δmacro/Δrecall、是否晋升、耗时步数 | 合法（已评分历史） |
| `support_vs_gate` | 逐类支持数 vs 门控最低支持/最低 delta 的对照 | 合法（当前事件诊断） |
| `action_menu` | KEEP / TRAIN+当前最佳预设 / TRAIN+近期样本预设 / TRAIN+历史回放预设 / 其他已验证合法预设（均带 preset_id + 一句描述 + 预算影响） | 合法（预注册菜单） |
| `decision_horizon_hint` | “若本时点训练，预计可在第 k 个事件前向门控、第 k+1 个事件生效” | 合法（协议结构） |

### 5.2 硬边界（不变）

- 规则优先：规则已判定的安全动作（如预算耗尽、支持不足、数据未就绪）先短路，Qwen 只在规则允许的菜单子集内选择。
- Qwen 不得绕门控/不得批准晋升/不得生成未注册预设；失败/超时/非法提案 fail-closed。
- 证据只含聚合统计与白名单 evidence_ids，不含逐样本数据；真实证据外发必须显式授权。

## 6. 授权后的真实证据对照协议（预注册，未执行）

```powershell
# 前置：人工授权（仅授权后由人设置；本轮不设置）
$env:ZHIXUN_LLM_ENABLE_LIVE='1'
$env:ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED='1'
$env:ZHIXUN_PYTRIO_PYTHON='<已登录 pytrio 的解释器>'
# 同一 config、同一预算、仅切换 decision policy 的配对运行
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r5.json --decision-policy rule `
  --out-root outputs/experiments/d5r5-qwen --experiment-id gas-r5-qwen-auth-rule
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r5.json --decision-policy qwen `
  --out-root outputs/experiments/d5r5-qwen --experiment-id gas-r5-qwen-auth-qwen
```

验收：①两 run 同 config sha、同预算；②qwen run 逐事件记录 proposal/usage/guard；③失败/超时/非法提案回落规则并留证；
④比较决策序列、六批 E2、预算消耗、门控/晋升/回滚；⑤`real_evidence_externalization_blocked` 在授权后应记录为“已授权”而非拒绝；
⑥不得据此修改历史封存预测。授权前该协议不执行。

## 7. 对 Harness 的可执行建议（区分状态）

| 建议 | 状态 | 证据 |
|---|---|---|
| R1 晋升“自下一事件生效”在门控块生效的调度修复 | **已实现并验证**：r4 三任务 digest 不变、全量 500 单测 OK（修复当时 474）；轴承 E2 392.13→339.23 | `docs/bearing-round5.md`、`d5r5-lead/r4-*-postfix` |
| R2 引入“机会时点调度”（预注册 train_on_scored_events） | **已实现并验证**：气体 r5 E2 0.7544，14/14 checks | `configs/drift/gas_stream_r5.json` |
| R3 证据包 v2（预算机会成本/决策视野/候选历史收益/支持-门控对照） | 需改动 `adapters/llm/live_decision.py` 证据构造（新增字段，不改默认行为） | §5；合成实验证明当前证据下 Qwen 无机会成本意识 |
| R4 菜单 v2（近期样本/历史回放预设） | 需先在任务预注册配置中注册预设，再绑定菜单（现有机制支持 preset_id 白名单） | 气体 r5 已有 4 预设菜单 |
| R5 Qwen 决策质量真实对照 | **需授权**（真实 dev 诊断摘要外发） | §6 |
| R6 合成决策基准扩展（候选质量依赖拟合数据量/支持度） | 需扩展 synthetic 夹具；当前夹具候选质量与训练时点无关，无法表达“延迟训练获得更好候选” | §3 局限说明 |

## 8. 局限与失败解释

1. 本轮合成基准只能检验“决策动作选择”，**不能表达“多等一个事件可换到更好候选”**：夹具的候选质量由事件
   `candidate_delta` 决定，与拟合样本量无关。因此“正确延迟”的场景只能靠设计者构造，属于合成真值，不能外推到真实数据。
2. Qwen 的失败是**信息呈现与启发式**问题：它读到了预算字段，但未把“预算=1、后续还有 4 个决策事件”纳入推理；
   其理由文本与规则触发条件高度同构（性能差→训练），说明当前证据包/系统提示未把“跨事件预算配置”作为一等决策变量。
3. 真实数据上的 Qwen 决策质量仍无证据（授权缺口）；不得用本轮合成结果宣称真实收益。
