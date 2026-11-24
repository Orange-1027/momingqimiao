# R32-P0 Qwen 专项后训练候选数据集 — DATA CARD

生成时间：2026-11-24T15:47:51+08:00　构建脚本：`build_datasets.py`　Schema：`r32p0-datasets-v1`

> **候选资产声明**：本目录全部数据均为 `use=dev_candidate_only`。**不得用于正式训练**，不得用于宣称官方成绩；训练准入须经 Sol 独立审计并完成与 34 题专项评估的隔离。

## 1. 用途

- 为 Qwen 专项后训练（SFT / 偏好 / GRPO 研究）提供**可追溯的候选数据**：工业事实理解、真实实验诊断/规划、反馈后判断与停止决策、严格偏好对、工件级奖励与真实反事实、专项能力评估题。
- 为 R32-P0 审计提供样本级 provenance，便于逐条复核回原始 Qwen 请求/回执与实验记录。
- 本轮**没有启动任何训练，没有消耗官方额度**；所有数字可由 `build_datasets.py` 重跑复核。

## 2. 文件与条数

| 文件 | 条数 | 说明 |
| --- | ---: | --- |
| `sft/industrial_facts.jsonl` | 74 | sft；sha256 `770ce031652ec304…` |
| `sft/diagnosis_planning.jsonl` | 94 | sft；sha256 `64e4ce02d9c7d7d7…` |
| `sft/feedback_stop.jsonl` | 66 | sft；sha256 `8a8c00c4e36f833b…` |
| `preference/pairs.jsonl` | 4 | preference；sha256 `3cda54e4097e8ee1…` |
| `preference/pair_validation.jsonl` | 4 | validation；sha256 `c00d0174a3489a05…` |
| `reward/grpo_counterfactual.jsonl` | 49 | reward；sha256 `d7641333bcf8ec5e…` |
| `eval/specialty_34.jsonl` | 34 | eval；sha256 `f83070d7c9192c32…` |
| `eval/candidates_extra.jsonl` | 14 | eval；sha256 `46270b686211c411…` |

## 3. 来源（全部为真实本地资产，只读引用）

- 冻结数据协议与口径：`D:\zhixun-engine\configs\data_protocol.json`、`configs/data_splits/{gas,bearing,rul}.json`、`configs/data_protocols/r20-frozen-v2/r20_data_protocol.json`、`r31-p4-worktree/platform_sdk/trial2-gas-risk.json`。
- 统一实验轨迹库：`r32-p0/data/r32p0_experiments.sqlite`（experiments/steps/candidates/qwen_calls/eval_items/lineage）。
- Qwen 原始请求/回执：`D:\zhixun-engine\outputs\experiments\r31-*\**\model-evidence\raw\batch-*\*.json` 与 `calls.jsonl`；失败/超时回执保留。
- R31-P4 审计产物：`r31-p4/audited-trajectories.json`、`aggregate-audit.json`、`specialty-eval.json`、`preregistered.json` 及人工报告 `配套材料/项目工作资料/2026-11-24_R31-P4/R31-P4-report.md`。
- 基线专项评估：P3 9 题 + P4 25 题（34 题原样结构化，逐条重算 sha256）。

## 4. 标签与质量分级

- `label_kind`：`raw_fact`（冻结配置/协议/原始回执的原始事实）、`curated_label`（事后整理口径/案例判断，有真实证据）、`hypothesis`（未经验证假设）。
- SFT label_kind 分布：{'raw_fact': 204, 'curated_label': 30}；质量分级分布：{'A': 128, 'B': 105, 'C': 1}。
- 高质量 SFT 候选（A+B）：**233** / 234；剔除 34 题来源重叠与已知缺陷后建议可训练：**188** / 234（按数据集：{'industrial_facts': 74, 'diagnosis_planning': 71, 'feedback_stop': 43}）。
- 偏好对：逐对通过 `validate_pairs.py` 校验（同父/同投影/同合法机会/同预算包/真实结果/风险门控/方向一致/无未来信息/无锁定终测），校验明细见 `preference/pair_validation.jsonl`。

## 5. 为什么不能直接训练

1. 全部数据来自开发期实验（`A_SIMULATED`），不是官方 B 包成绩；不能用本数据宣称正式平台能力。
2. 部分样本与 34 题专项评估**来源重叠**（record/sha 级），直接训练会使对应评估题失效；重叠逐条见 summary/source_overlap_matrix 与各条 overlap_flags。
3. 严格有效偏好对仅 **4** 对，且其中 **4** 对与评估来源重叠；样本量不足以支撑跨任务/跨链留出结论。
4. 多数反事实为单次执行，不满足 GRPO 低方差与可重复条件；当前仅 **2** 条反事实奖励记录同时满足“同父/同投影/每动作>=2 次独立重复且指标一致”，其余只能用于奖励定义验证与离线研究。
5. 本轮禁止启动 SFT/DPO/GRPO 训练与消耗官方额度；数据集仅作为研发候选与审计素材。

## 6. 划分建议（若后续获准训练）

- **按原始状态与实验谱系分组**：同一 parent checkpoint + fit/validation 投影的实验必须整组进同一 split；不得把反复调优的开发状态当独立盲测。
- **从训练集剔除与 34 题重叠的记录**：`overlap_flags` 含 `overlaps_specialty_eval` 的样本（SFT 行、偏好对）应整条剔除或与对应评估题二选一。
- **按轮次/任务做时间前向留出**：建议用 R31-P4（最新一轮）作为留出，R31-P2/P3 作为训练；A/B/C 分任务报告，不同协议（pre_R20_legacy vs R20_high_utilization）不混算。
- **偏好/奖励数据按对/组整体划分**：同一 `state.parent_sha256 + fit_id_sha256` 的 pair 不得跨 split。
- **锁定终测**：任何 split 都不得包含 `locked_final`（C test 707 台 / 官方 RUL 真值 / A batch9-10 终测角色）或 `old_domain_audit` 数据。

## 7. 与 34 题基线的关系（record/sha 级）

- 34 题 record 均可解析且 sha256 复核：34 / 34。
- 新增候选题：14 条（dev-only），其中来源与 34 题重叠：5 条。
- SFT/偏好来源重叠：SFT 行 46 行（diagnosis 23、feedback 23）、偏好对 4 对、奖励记录 6 条。
- 逐条重叠明细：SFT 行见 `extra.overlap_flags`/`extra.overlap_hit`；偏好对见 `overlap_flags`/`overlap_hit`；反查每个 34 题条目被哪些数据集行引用见 `checks/eval_overlap_matrix.json`；汇总见 summary.json 的 `source_overlap_matrix`。

## 8. 时序泄漏检查

- 结论：**PASS**；错误 0，警告 6。
- 警告来源：6 条 R31-P4 curated 案例的输入是整理后的紧凑状态（`temporal_basis=proxy`），不含原始 request packet，故不做 packet 级轮次解析；其证据全部指向 R31-P4 报告与聚合审计，已在 sample_type/case_study 标注。
- 检查项：messages 只来自调用时原始请求（`temporal_basis=recorded_at_call`）；experience 检索轮次必须早于当前轮；不得出现未来轮/锁定终测内容；`terminal_rows_exposed_to_harness=0`；34 题来源重叠逐条报告。
- 报告文件：`checks/leakage_report.json`（由 `check_leakage.py` 生成，可重跑）。

## 9. 已知限制

- 真实 Qwen 回执以英文 JSON 为主，工业事实为中文；混合语料需在训练前确认 tokenizer/模板一致性。
- 部分 R31-P2 早期批次存在 timeout/异常回执，SFT 只收录 `status=success` 且能解析 JSON 的调用；失败回执保留在原始库，未伪造补全。
- 权威口径（官方评分脚本 Q07、SDK 字段映射、B 包标签解释）仍待确认；本数据卡口径为本地开发口径。
- 数据库可能随其他 agent 收尾小幅增长；manifest.json 记录构建时点与输入指纹，重跑 `build_datasets.py` 可更新。

## 10. 复现

```powershell
$py = 'C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
& $py r32-p0\datasets\build_datasets.py            # 全量重建（含 validate_pairs / check_leakage 子步骤）
& $py r32-p0\datasets\validate_pairs.py             # 单独重跑偏好对校验
& $py r32-p0\datasets\check_leakage.py              # 单独重跑泄漏/重叠检查
```
