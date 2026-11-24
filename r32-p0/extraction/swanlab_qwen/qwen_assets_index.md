# 历史 Qwen / PyTRiO 资料全貌与可用性索引

> 生成：`agent-swan`（task-2），脚本 `build_qwen_assets.py:v1`、`build_swanlab_runs.py:v1`、`qa_selfcheck.py:v1`。
> 数据源只读：`D:\zhixun-engine\outputs\experiments`、`D:\zhixun-engine\outputs\r31-p*-worktree`、
> `D:\zhixun-engine\docs`、`D:\zhixun-engine\scripts`、竞赛资料目录（配套材料）。
> 本文件只做**索引与口径说明**；逐调用数据见 `qwen_calls.jsonl`，逐轮聚合见 `qwen_round_records.jsonl`。

## 1. 一句话结论

- 历史 Qwen 资产可分三类：**真实 Gateway 调用**（D4–D5 探针、R17、R25–R28、R14 harness、R31-P2/P3/P4/P12）、
  **本地 mock/dry-run**（d5/d5r5/R14 dryrun、R25/R26/R28 dry-run 记录）、**只有文档没有逐调用回执**
  （R6–R13）。
- 可用于后训练（SFT/偏好/奖励）的原始轨迹：**R31 的 216 条真实调用**（request+response 全保留）、
  **R25–R28 的 214 条真实解释记录**（其中 30 条是 final-verifier 重复轨迹、2 条失败痕迹、60 条 4B 变体；
  唯一 request+response 组为 171 组）、**R17 的 30 条预算矩阵调用**、
  **R14 的 32 条 A_SIMULATED 在环调用**（失败多、证据为模拟数据）。
- 后训练前必须做两件事：① 与 34 题专项评估 / 开发投影 FIT 行做**互斥检查**；② 把
  "Qwen 只解释机器决策"（R25–R28）与 "Qwen 真实决策"（R31）分开标注，二者不可混为监督标签。

## 2. 真实调用 vs mock 判定口径

| endpoint_kind | 判定依据 | 数量（条） | 是否计入真实调用 |
|---|---|---|---|
| `gateway` | 有真实请求/回执证据：`evidence_class=REAL_GATEWAY`，或 `network_used=true` 且非 STUB（含失败回执） | **547** | 是 |
| `local_mock` | `qwen=null/attempts=null` 的 dry-run、`model_id=STUB` 本地桩、显式 `network_used=false` | 153 | 否（保留证据） |

- 真实调用 547 条中：成功 500、超时 30、错误 17；**失败回执全部保留**并计入 `qwen_calls.jsonl`。
- "同一 prompt 同模型同输出文本、但延迟不同的多次物理调用"（如 R25 `final-verifier-v1-27of30/` 与
  `final/` 的 30 组、R26 4B 的 full/compact 同 prompt 轮次、R31 温度 0 重采样）**不合并**（每条回执都是
  真实请求），但写入 `extra.identity_claims`（组 id/组大小）；全库共 136 条此类调用、412 组唯一
  request+response。等价证据统计时应按 412 组计。
- token 归因：d5/harness 的 `qwen_calls.jsonl` 中 `usage` 为**按 run 累计**，提取时按记录顺序取增量；
  R31/R25–R28/R17 的 usage 本就是单次调用口径。token 总量只统计 gateway 调用。

## 3. 按轮次分布（`qwen_calls.jsonl` 实测）

| round | gateway | local_mock | timeout | error | tokens_in | tokens_out | 模型 | 主要证据位置 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| D4 | 7 | 0 | 1 | 2 | 514 | 137 | 未记录 model 字段（provider audit） | `d4-qwen/qwen-*` |
| D5 | 2 | 0 | 0 | 0 | 2,892 | 243 | Qwen3.8-27B | `d5-qwen/syn-qwen-real-r1` |
| D5R5 | 6 | 0 | 0 | 0 | 8,448 | 703 | Qwen3.8-27B | `d5r5-qwen/syn5-qwen-r5(-ev2)` |
| D5R6 | 3 | 0 | 0 | 3 | 0 | 0 | 未记录 | `d5r6/qwen-synthetic`（provider audit） |
| D5R7 | 3 | 0 | 0 | 0 | 1,825 | 517 | 未记录 | `d5r7/qwen-diagnosis`（provider audit） |
| R14 | 32 | 3 | 11 | 6 | 115,054 | 2,498 | Qwen3.8-27B / 3.5-4B | `llm-harness-ablation/closedloop/**` |
| R17 | 39 | 0 | 0 | 0 | 41,796 | 6,688 | Qwen3.8-27B / 3.5-4B | `r17-performance-efficiency/qwen/evidence` |
| R18 | 7 | 0 | 0 | 0 | 5,146 | 1,464 | 未记录 | `r18-multimodel-autotrain/qwen` |
| R19 | 15 | 0 | 0 | 6 | 2,121 | 54 | 未记录 | `r19-a-simulated/qwen-*` |
| R23 | 3 | 0 | 0 | 0 | 1,008 | 22 | 未记录 | `r23-formal/live` |
| R25 | 64 | 60 | 0 | 0 | 71,158 | 20,863 | Qwen3.8-27B | `r25-qwen/final`、`final-verifier-v1-27of30`、`smoke` |
| R26 | 90 | 60 | 0 | 0 | 95,422 | 22,398 | Qwen3.8-27B / 3.5-4B | `r26-qwen/final`、`4b-vs-27b/*` |
| R27 | 30 | 0 | 0 | 0 | 32,184 | 9,218 | Qwen3.8-27B | `r27-qwen/final` |
| R28 | 30 | 30 | 0 | 0 | 38,593 | 10,401 | Qwen3.8-27B | `r28-qwen/final` |
| R31-P12 | 18 | 0 | 0 | 0 | 49,204 | 8,876 | Qwen3.8-27B | `r31-p12-*/model-evidence` |
| R31-P2 | 91 | 0 | 3 | 0 | 332,517 | 25,207 | Qwen3.8-27B | `r31-p2-*/**/model-evidence` |
| R31-P3 | 57 | 0 | 0 | 0 | 257,188 | 14,332 | Qwen3.8-27B | `r31-p3/**/model-evidence` |
| R31-P4 | 50 | 0 | 15 | 0 | 205,539 | 10,612 | Qwen3.8-27B | `r31-p4/**/model-evidence` |
| **合计** | **547** | **153** | **30** | **17** | **1,260,609** | **134,233** | | |

（另有 58 条仅 provider-audit 证据的调用没有 model 字段，无法从证据本身确定模型型号，故不补造。）

## 4. 分族可用性判断（给数据集建设 agent）

| 数据族 | 路径 | 样本 | 真实调用 | 训练可用性 | 泄漏/边界风险 |
|---|---|---|---:|---|---|
| R31 P2/P3/P4/P12 model-evidence | `outputs/experiments/r31-*/**/model-evidence/raw/*.json` + `calls.jsonl` | 216 原始调用（request+response 全保留；含 18 条失败回执） | ✅ | **首选原始轨迹**：可构造 decision SFT、失败对（timeout 重试）、偏好对（同轮不同方案） | A_SIMULATED 开发域；r31-p4 projections 的 FIT 行与 eval case 同轮生成，必须按 round/case 做互斥 |
| R25–R28 Qwen 解释记录 | `r25-qwen/final/records.jsonl` 等 6 组 | 364 条（214 真实 + 150 dry-run 空壳） | ✅ | 可做"解释生成"SFT / 评审偏好；**不可当决策标签**（Qwen 不决定动作） | dev A_SIMULATED；final-verifier 与 final 为同一 prompt 的两次物理调用，同文本同 token，需按 identity_claims 去重（唯一 request+response 组 171） |
| R17 预算矩阵 | `r17-performance-efficiency/qwen/evidence/calls/**` | 30 条（27B 18 + 4B 12） | ✅ | 可做"推理预算/thinking 开关"对比与模型选择偏好 | 证据包来自 A_SIMULATED dev，部分 prompt 含当轮指标，做训练前要排除评估同源 |
| R14 harness 在环 | `llm-harness-ablation/closedloop/**/qwen_calls.jsonl` | 35 条（32 真实 gateway + 3 STUB） | ⚠️ | 训练价值低：17/32 失败（provider timeout/unavailable），证据为 A_SIMULATED | 失败率高、mock 与真实混杂；只建议用于失败恢复/错误处理样本 |
| D4/D5/D5R5–R7 探针与合成 | `d4-qwen/**`、`d5-qwen/**`、`d5r5-qwen/**`、`d5r6/**`、`d5r7/**` | 24 条真实调用 + mock-chain | ⚠️ | 联调/证据链用途；`SYNTHETIC_ONLY` 记录不可用于工业训练 | mock 链路按设计无模型回执；部分仅有 provider audit（无 response 文本） |
| R18/R19/R23 | `r18-multimodel-autotrain/qwen`、`r19-a-simulated/qwen-*`、`r23-formal/live` | 25 条 | ⚠️ | 仅 provider audit（token/latency/status），无 response 文本 | 无法做 SFT；可做 gateway 使用审计 |
| R6–R13 早期 Qwen | `docs/qwen-*.md`、`scripts/round{6,7,8,9,10,11,12,13}_qwen*.py` | 无逐调用数据 | ❌ | 不可用（never_saved，见 missing_assets） | 只有设计/结论文档；引用时不得声称有逐调用证据 |

## 5. 历史文档清单（知识证据，不是数据集）

| 文档 | 内容 | 对应轮次 |
|---|---|---|
| `docs/qwen-round5.md`、`qwen-round5-evidence-v2.md` | Round5 Qwen 真实在环与证据 v2（含失败/超时治理结论） | R5 |
| `docs/qwen-decision-stream.md` | Qwen 决策流协议、动作 schema、隔离要求 | R7 前后 |
| `docs/qwen-native-sdk.md` | PyTRiO 原生 SDK 调用与凭据边界 | R8 前后 |
| `docs/qwen-checklist-20261113.md` | Qwen 轮次检查清单/字段核验矩阵 | R8–R13 |
| `docs/llm-adapter.md` | LLM adapter 设计（含 Qwen/PyTRiO 接口） | R2–R13 |
| `scripts/r25_qwen_records.py`、`round11/12/13_harness_qwen.py`、`round13_qwen_samples.py` | 真实调用管线（字段：request messages/response_raw/usage/latency/attempts sha256） | R11–R13、R25–R28 |
| `r31-p4/specialty-eval.json`、`r31-p3/specialty-eval.jsonl` | 34 题专项评估（P3 9 + P4 25） | R31-P3/P4 |

## 6. 与训练/评估数据的隔离要求（红线）

1. **34 题专项评估（`eval_items.jsonl`）不得进入任何训练集**：P3 9 题 + P4 25 题，均已在
   `eval_items.jsonl` 中带 `sha256` 与 `record_ref`、`overlap_flags=["development_evaluation","locked_terminal_excluded"]`。
2. **R31 原始调用**与 r31-p4/r31-p2 的 FIT 投影同属 A_SIMULATED 开发域：r31-p4 projections 的
   `B`（43,521 行）`C`（1,211,271 行）与 r31-p2 projections（1,940/1,940/2,070 行）是"训练行"，
   而 model-evidence 是"决策时点证据"，二者按 round/partition 区分，混用前须逐 case 核对。
3. **R25–R28 记录是"解释"而非决策**：`parsed_decision.decision_authority` 已写明
   `none: explanation-only record of machine decision`；作为 SFT 目标只能学"解释风格"，不能学动作。
4. **锁定终测**：本索引不包含任何 locked-terminal 数据；SwanLab R31 config 中 `terminal_data=excluded`
   已原样保留在 `swanlab_runs.jsonl.extra`。

## 7. 快速定位

- 每次调用：`qwen_calls.jsonl`（`call_uid`、`request_sha256`、`response_sha256`、`tokens_*`、`status`、
  `parsed_decision`、`experiment_uid`、`source_refs`，`extra.step_key` 关联轮次聚合）。
- 每个 SDK 轮/case：`qwen_round_records.jsonl`（`step_uid`、`experiment_uid`、`decided_by=qwen|none`、
  `cost.calls/tokens/latency`、`gate.success/timeout/error/rejected`）。
- 资产索引：`dataset_seeds.jsonl`（60 条，31 条 usable；含 n_samples/schema/泄漏风险/可用性）。
- 缺失资产：`missing_assets.jsonl`（28 条：r6–r13 逐调用回执 never_saved、audit-only 响应文本 never_saved、
  2 个本地 run dir overwritten、9 个云端 run 本地痕迹 unknown）。
- 计数与自检：`summary.json`、`selfcheck.json`、`coverage_report.md`。
