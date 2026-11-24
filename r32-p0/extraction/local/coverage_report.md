# R32-P0 agent-local 提取覆盖报告

生成时间：2026-11-24T15:31:12+08:00；脚本：`extract_local.py` + `extract_local_assets.py`

## 1. 范围与口径

- 扫描根：`D:\zhixun-engine\outputs\experiments`，按族分批扫描并缓存分片（`_cache/shards/*.json.gz`），共 **75** 族。
- 排除 r25*–r31*（由现代轮次 agent/lead 提取，避免重复计数）。
- 协议口径：`round_index<=19` 一律 `pre_R20_legacy`，R20+（r20*/r22/r23/r24）为 `R20_high_utilization`；SwanLab run 不计真实训练；mock/smoke/dryrun/preflight/rehearsal/connectivity 等标记的运行不计真实工业训练。
- 真实工业训练判定（`extra.evidence_flags.real_industrial_training`）：同时具备工业数据行数、训练产物/训练记录、工业评估指标，且无 mock/smoke 标记。
- 每族轮次映射主要依据：competition `02_R5–R18实验索引.md`、`docs/round*.md`、`R5_Batch9增量训练` 目录、`llm-harness-ablation/README.md(r14)`；batch9/bc/next-stage-20261118 族按资料归入 R5（执行日期 2026-11-18，见每族 note）。
- **修正记录**：初版 `container_path`/`source_refs` 曾错误指向 experiments 根目录（缺少 family 段），已修正为该族真实绝对路径；所有 `source_refs` 写前经 `os.path.exists` 校验，无效引用被替换或回退到容器目录，无效引用数=0，回退=0。

## 2. 交付计数

| 产物 | 条数 |
|---|---|
| run_containers.jsonl | 2025 |
| experiments.jsonl | 1036 |
| steps.jsonl | 4485 |
| candidates.jsonl | 7569 |
| report_assets.jsonl | 1379 |
| git_commits.jsonl | 42 |
| dataset_seeds.jsonl | 583 |
| missing_assets.jsonl | 549 |

## 3. 实验口径分布

- experiment_kind：{"eval_run": 1, "mock_run": 72, "industrial_training_run": 876, "candidate_experiment": 58, "sdk_round": 29}
- quality_grade：{"Q2": 390, "Q3": 567, "Q1": 73, "Q0": 6}
- protocol：{"pre_R20_legacy": 969, "R20_high_utilization": 67}
- task：{"A": 459, "B": 73, "C": 114, "mixed": 390}
- container_kind：{"eval": 1, "smoke": 285, "sdk_round": 122, "industrial_training": 1508, "sdk_chain": 63, "mock": 15, "ablation": 31}
- 真实工业训练（evidence_flags 判定）：**860** 条；工业训练类实验（含仅 A_SIMULATED 无产物者）：876 条
- 按轮次：{"R5": 123, "D0": 17, "D1": 5, "D2": 99, "D3": 8, "D4": 19, "D5": 27, "R10": 19, "R11": 7, "R12": 4, "R13": 6, "R6": 23, "R7": 15, "R8": 9, "R9": 30, "R14": 28, "R15": 18, "R16": 6, "R17": 97, "R18": 101, "R19": 84, "R2": 48, "R20": 40, "R22": 3, "R23": 14, "R24": 10, "R4": 166, "None": 10}

## 4. 各族覆盖明细

| family | round | files | bytes | facts | md | sqlite | containers | experiments |
|---|---|---|---|---|---|---|---|---|
| batch9-independent-20261118 | R5 | 12 | 206404 | 12 | 0 | 0 | 1 | 1 |
| bc-assets-20261118-verified | R5 | 1 | 3162819 | 0 | 0 | 0 | 0 | 0 |
| bc-assets-20261118 | R5 | 1 | 3083934 | 0 | 0 | 0 | 0 | 0 |
| bc-batch9-20261118-preflight | R5 | 19 | 8703 | 19 | 0 | 0 | 2 | 2 |
| bc-paired-20261118-recheck | R5 | 48 | 14674983 | 2 | 0 | 0 | 0 | 0 |
| bc-paired-20261118 | R5 | 760 | 105120109 | 559 | 0 | 0 | 50 | 50 |
| bc-targeted-20261118-repro | R5 | 1 | 346 | 1 | 0 | 0 | 0 | 0 |
| bc-targeted-20261118-verified | R5 | 18 | 4721879 | 2 | 0 | 0 | 0 | 0 |
| bc-targeted-20261118 | R5 | 434 | 29793259 | 320 | 0 | 0 | 27 | 27 |
| d0-1 | D0 | 115 | 27318769 | 67 | 0 | 0 | 6 | 6 |
| d0-2 | D0 | 70 | 13982225 | 40 | 0 | 0 | 3 | 3 |
| d0-3 | D0 | 226 | 38887167 | 109 | 0 | 0 | 8 | 8 |
| d0-4 | D0 | 31 | 93170 | 30 | 1 | 0 | 0 | 0 |
| d0-cloud-sync | D0 | 72 | 174179 | 20 | 0 | 0 | 0 | 0 |
| d1-dn | D1 | 33 | 840999 | 25 | 0 | 2 | 1 | 1 |
| d1-mlp-e0e2 | D1 | 577 | 192373040 | 414 | 4 | 5 | 4 | 4 |
| d2-datasource | D2 | 42 | 522676 | 40 | 0 | 0 | 3 | 3 |
| d2-diagnosis | D2 | 36 | 1821998 | 32 | 0 | 0 | 2 | 2 |
| d2-evidence | D2 | 125 | 8430249 | 29 | 9 | 0 | 6 | 6 |
| d2-explain | D2 | 35 | 487681 | 24 | 1 | 0 | 1 | 1 |
| d2-gas-replay | D2 | 191 | 83887300 | 98 | 3 | 0 | 12 | 12 |
| d2-gas-strategy | D2 | 100 | 192505856 | 62 | 1 | 0 | 12 | 12 |
| d2-hetero | D2 | 70 | 14078045 | 50 | 8 | 0 | 9 | 9 |
| d2-llm | D2 | 164 | 1418795 | 143 | 6 | 0 | 5 | 5 |
| d2-training | D2 | 1245 | 503681958 | 635 | 76 | 0 | 12 | 12 |
| d2-unified | D2 | 1013 | 19863651 | 850 | 0 | 31 | 31 | 31 |
| d2-windows | D2 | 199 | 438500685 | 86 | 28 | 0 | 6 | 6 |
| d3-closedloop | D3 | 869 | 299801124 | 568 | 3 | 7 | 8 | 8 |
| d4-gas-batch6 | D4 | 45 | 33056392 | 26 | 1 | 0 | 1 | 1 |
| d4-qwen | D4 | 323 | 87352453 | 156 | 2 | 2 | 2 | 2 |
| d4-stream | D4 | 1533 | 226062485 | 758 | 16 | 16 | 16 | 16 |
| d5-bearing | D5 | 1970 | 691316659 | 1029 | 6 | 1 | 4 | 4 |
| d5-engine | D5 | 234 | 87051615 | 141 | 1 | 1 | 3 | 3 |
| d5-final | D5 | 1570 | 408624400 | 1011 | 16 | 9 | 9 | 9 |
| d5-gas | D5 | 168 | 138348844 | 104 | 10 | 1 | 1 | 1 |
| d5-qwen | D5 | 1259 | 254825908 | 754 | 12 | 10 | 10 | 10 |
| d5r10 | R10 | 3835 | 1213400830 | 1509 | 19 | 20 | 19 | 19 |
| d5r11 | R11 | 13273 | 5830951535 | 5226 | 91 | 61 | 17 | 7 |
| d5r12 | R12 | 6316 | 2864693093 | 2997 | 52 | 40 | 4 | 4 |
| d5r13 | R13 | 3781 | 1835030147 | 1628 | 32 | 18 | 6 | 6 |
| d5r5-bearing | R5 | 384 | 45491752 | 188 | 7 | 2 | 5 | 5 |
| d5r5-check | R5 | 158 | 75806258 | 106 | 1 | 1 | 1 | 1 |
| d5r5-engine | R5 | 549 | 251339688 | 350 | 10 | 2 | 8 | 8 |
| d5r5-gas | R5 | 373 | 143413885 | 215 | 17 | 2 | 2 | 2 |
| d5r5-lead | R5 | 1077 | 275472346 | 679 | 15 | 7 | 7 | 7 |
| d5r5-qwen | R5 | 307 | 3236784 | 233 | 4 | 4 | 4 | 4 |
| d5r5-verify | R5 | 710 | 231943165 | 448 | 6 | 4 | 4 | 4 |
| d5r6 | R6 | 3128 | 1320848185 | 1351 | 16 | 18 | 23 | 23 |
| d5r7 | R7 | 2182 | 986086256 | 1002 | 12 | 12 | 15 | 15 |
| d5r8 | R8 | 1276 | 1055301240 | 499 | 6 | 6 | 9 | 9 |
| d5r9 | R9 | 15809 | 3245361518 | 2489 | 42 | 40 | 30 | 30 |
| llm-harness-ablation | R14 | 4265 | 1826370720 | 1914 | 50 | 24 | 30 | 28 |
| next-stage-20261118-audit | R5 | 6 | 85614 | 4 | 0 | 0 | 0 | 0 |
| next-stage-20261118-preflight | R5 | 6 | 85386 | 4 | 0 | 0 | 0 | 0 |
| next-stage-20261118-reviewed | R5 | 100 | 73838235 | 79 | 0 | 0 | 6 | 6 |
| r15-multitask-autonomy | R15 | 1758 | 244193514 | 979 | 0 | 0 | 21 | 18 |
| r16-trial2-root-cause | R16 | 6613 | 269834411 | 51 | 27 | 0 | 6 | 6 |
| r17-performance-efficiency | R17 | 1715 | 358984661 | 964 | 25 | 0 | 97 | 97 |
| r18-multimodel-autotrain | R18 | 3764 | 1406064384 | 2334 | 28 | 0 | 103 | 101 |
| r19-a-simulated | R19 | 3434 | 202447906 | 2480 | 2 | 0 | 750 | 84 |
| r2-20261118 | R2 | 308 | 6899083 | 107 | 10 | 0 | 14 | 14 |
| r20-formal-dry-run | R20 | 1151 | 106093342 | 871 | 0 | 0 | 258 | 33 |
| r20-formal-preflight | R20 | 33 | 80992537 | 31 | 0 | 0 | 1 | 1 |
| r20-gas-f1 | R20 | 134 | 5292181 | 101 | 0 | 0 | 30 | 3 |
| r20-gas-gate | R20 | 126 | 5139851 | 93 | 0 | 0 | 30 | 3 |
| r22-receipt-safe | R22 | 44 | 81207774 | 41 | 0 | 0 | 3 | 3 |
| r23-formal | R23 | 207 | 85094820 | 170 | 0 | 0 | 41 | 14 |
| r24-phase2-20261123 | R24 | 2002 | 29913085 | 1793 | 0 | 0 | 10 | 10 |
| r2b-20261118 | R2 | 356 | 115629682 | 149 | 11 | 0 | 34 | 34 |
| r3-20261118 | R3 | 18 | 313293852 | 5 | 0 | 0 | 0 | 0 |
| r4-20261118 | R4 | 2257 | 1482225674 | 1769 | 0 | 0 | 166 | 166 |
| r5-batch9-incremental | R5 | 95 | 73346242 | 76 | 0 | 0 | 6 | 6 |
| second-trial-prep-20261118 | None | 3 | 939017728 | 0 | 0 | 0 | 0 | 0 |
| swanlab-summary-sync | None | 122 | 107636 | 30 | 0 | 0 | 0 | 0 |
| system | None | 331 | 4499319 | 107 | 2 | 3 | 10 | 10 |

## 5. 抽样回读核验（每族 ≥3 条，程序化重读源文件）

- 抽样记录：171 条；PASS=171；REVIEW=0。
- 覆盖族数：63/75；无实验记录的族回退核验 run_container 主引用（无样本族：['bc-assets-20261118-verified', 'bc-assets-20261118', 'bc-paired-20261118-recheck', 'bc-targeted-20261118-repro', 'bc-targeted-20261118-verified', 'd0-4', 'd0-cloud-sync', 'next-stage-20261118-audit', 'next-stage-20261118-preflight', 'r3-20261118', 'second-trial-prep-20261118', 'swanlab-summary-sync']）。
- 校验方法：取记录 `source_refs[0]` 真实文件，重新读取原文件（不足时读取 unit 目录内 ≤50 个小 JSON/JSONL/MD），逐项确认记录中的 metrics 数值/fit_rows 在源文件中出现。

### 5b. 人工指定关键数字交叉校验（原文件 vs 记录 vs 报告）

- 人工核验项：14；PASS=14；REVIEW=0。

| # | 核验项 | 期望 | 实测 | 证据 | 结果 |
|---|---|---|---|---|---|
| 1 | A: d5r5 gas-r5 E2_mean_macro_f1 raw result.json == experiments record | 0.7543923844561128 | 0.7543923844561128 | `D:\zhixun-engine\outputs\experiments\d5r5-gas\gas-r5-20261112T181651Z\result.json` | PASS |
| 2 | B: docs/gas-round5.md contains 6-decimal E2 mean of raw value | True | True | `D:\zhixun-engine\docs\gas-round5.md` | PASS |
| 3 | C: R24 E1/A cumulative fit rows (rounds.jsonl) == experiments record | 11314 | 11314 | `D:\zhixun-engine\outputs\experiments\r24-phase2-20261123\E1\A\rounds.jsonl` | PASS |
| 4 | D: R24 E1/A validation rows (rounds.jsonl) == experiments record | 1996 | 1996 | `D:\zhixun-engine\outputs\experiments\r24-phase2-20261123\E1\A\rounds.jsonl` | PASS |
| 5 | E: batch9-independent verdict FAIL present in source | FAIL | FAIL | `D:\zhixun-engine\outputs\experiments\batch9-independent-20261118\evaluation.json` | PASS |
| 6 | F: batch9-independent R6 arm accuracy recoverable from source | True | True | `D:\zhixun-engine\outputs\experiments\batch9-independent-20261118\evaluation.json` | PASS |
| 7 | G: bc-paired B/C result SHA stated in audit doc | True | True | `D:\Users\1713810750\北京市“人工智能+”创新赛\配套材料\项目工作资料\2026-11-18_数据角色对账_BC配对实验与第二次试运行准入.md` | PASS |
| 8 | H: bc-paired B/C-result.json sha256 == audit doc values | True | True | `D:\zhixun-engine\outputs\experiments\bc-paired-20261118\B-result.json` | PASS |
| 9 | I: R14 acceptance real_experiment_count from source | True | True | `D:\zhixun-engine\outputs\experiments\llm-harness-ablation\r14-three-iterations\acceptance.json` | PASS |
| 10 | J: R14 acceptance promotion_count=0 (three iterations, source field) | 0 | 0 | `D:\zhixun-engine\outputs\experiments\llm-harness-ablation\r14-three-iterations\acceptance.json` | PASS |
| 11 | K: git commits count (inventory) == git_commits.jsonl | 42 | 42 | `work/git_inventory.json` | PASS |
| 12 | L: engine docs/*.md fully indexed | 46 | 46 | `D:\zhixun-engine\docs` | PASS |
| 13 | M: competition 项目工作资料/**/*.md fully indexed | 291 | 291 | `D:\Users\1713810750\北京市“人工智能+”创新赛\配套材料\项目工作资料` | PASS |
| 14 | N: r3-host-probe partial tar recorded as missing_asset | True | True | `missing_assets.jsonl` | PASS |

## 6. 报告资产与 Git

- report_assets=1379；按 doc_type：{"round_report": 695, "delivery": 193, "protocol": 122, "teaching": 146, "audit": 104, "design": 109, "errata": 10}
- 按 source_group：{"engine_docs": 46, "engine_deploy": 5, "platform_sdk": 6, "engine_logs": 6, "engine_root": 2, "engine_configs": 110, "experiment_family": 446, "competition_work": 550, "competition_delivery": 148, "competition_baseline": 33, "competition_dataset": 15, "competition_contest": 12}
- 完整性抽核：engine `docs/**/*.md` 46/46 全部索引；竞赛资料 `配套材料/项目工作资料/**/*.md` 291/291 全部索引；`配套材料/正式交付/**/*.md` 40/40 全部索引；engine `configs/**` 配置文件 作为 protocol 资产索引（110 条）。`.v2_build` 构建副本不重复索引。
- 每条报告资产含 `title / doc_type / claims(≤6 条，含 locator) / completeness_notes`，claims 总数=2905。
- git_commits=42（2 位作者；branches/tags/关联资产写入 extra；commit→round/task 由 git_inventory + subject 推断）。

## 7. 缺失资产

- missing_assets=549；按 reason：{"corrupted": 15, "never_saved": 401, "unknown": 131, "external_only": 2}
- 按轮次：{"R11": 5, "R14": 8, "R3": 1, "R4": 1, "None": 133, "R9": 11, "D1": 3, "R10": 148, "R12": 3, "D3": 2, "D2": 24, "D4": 38, "D5": 132, "R5": 30, "R6": 4, "R7": 1, "R8": 1, "R18": 1, "R13": 2, "R16": 1}
- 引用路径存在性核查：检查 23426 条引用，缺失引用路径 769 个（按路径去重后入 missing_assets，`reason=never_saved`，evidence_refs 指向引用它的真实运行文件）。
- 另有 **corrupted** 类：`*.partial` / `*.tmp` / 中断 attempt 产物（r3 host probe tar、d5r11/r14 aborted 运行残留），保留作失败/中断证据；**external_only** 类：R16 平台侧输入/候选身份、早期 SwanLab 云端逐轮关联（后者明细由 agent-swan 提取）。
- 缺失记录不补造数据，`evidence_refs` 指向引用了该资产/盘上残片的真实路径或审计报告。

## 7b. 轨迹步覆盖（任务要求：至少覆盖 r4-、llm-harness-ablation、r15–r24）

| family | steps | 轨迹来源 |
|---|---|---|
| r4-20261118 | 340 | state-out/*-rNN/decision.json+training.json |
| llm-harness-ablation | 28 | closedloop run/result.json+config+gateway-usage |
| r15-multitask-autonomy | 227 | continuity|forward|paired/<task>/<arm>/event-NN/* |
| r16-trial2-root-cause | 6 | ablation work/out/training.json |
| r17-performance-efficiency | 196 | forward/runs/<task>/<arm>/round-NN+training |
| r18-multimodel-autotrain | 430 | forward/runs+repro round-NN/training |
| r19-a-simulated | 809 | bench-v2-cached/<task>/<arm>/rNN/training + sdk-rounds.json |
| r20-formal-dry-run | 313 | b-production-gate|b-sdk-replay rNN/training + sdk-rounds.json |
| r22-receipt-safe | 37 | sdk-*/sdk-rounds.json(tasks.rounds[]) |
| r23-formal | 37 | live|development/<task>/round-NN + sdk-rounds.json |
| r24-phase2-20261123 | 1447 | E*/<task>/rounds.jsonl(10 rounds)+host-state/round-NN/decision.json |

## 8. 已知限制与口径说明

- D0–D3 早期资产结构不统一（无统一 result/training schema），以 `experiment.json`/`metrics.json`/`history.jsonl` 为主恢复；缺原始产物者降为 Q1/Q0 并记录 missing。
- `promotion_result` 提取口径：优先显式 action/promoted 字段（`extra.promotion_basis=actions`），其次运行级 verdict（`IMPROVE/PASS→promoted`、`INSUFFICIENT→held`、`REJECT/FAIL→rejected`、`STOP→stopped`，`extra.promotion_basis=verdict:*`）。verdict 是**运行/链级结论**，单轮晋升/回滚明细在 `steps.jsonl`（rounds/decision）；experiments 级字段是可审计的汇总代理，不是凭空判定成功。失败/未晋升/回滚记录均保留。
- `experiments.fit_rows/validation_rows`：多轮链（rounds.jsonl）取**末轮累计** fit 行与最终验证并集行数；单轮运行取该轮行数。metrics 优先取末轮 candidate（after）并保留 before。
- `steps.step_index` 口径：显式 round 字段优先；否则由源路径解析（`round-NN`/`event-NN`/`rNN`/`state-out` 链轮次）；再否则按实验单元内路径排序分配序号。最终全部 steps 均有 step_index（0 null）。
- batch9/bc/next-stage 族（2026-11-18）按 competition `R5_Batch9增量训练` 与 R5 索引行归入 R5（confidence 0.6，`extra.round_note` 已注明）。`system` / `swanlab-summary-sync` / `second-trial-prep-20261118` 无可靠轮次标签，round=null。
- `llm-harness-ablation` 为 R14 研究族（含 R13 基线与 r14-three-iterations）；R13 子目录（sft-review/audit）在容器层标注 R13。
- r16-trial2-root-cause 目录以 site-packages/wheel 文件为主，真实运行记录仅 6 个容器；平台侧回执属 external-only（见 missing_assets）。
- Qwen 调用记录、SwanLab run 明细由 agent-swan 负责，本文件仅在 `qwen_involved`/`tags` 标记，不导出 qwen_call 记录。
- `r32-p0/scripts/common.py` 的 `COMP_DIR` 使用 raw string 构造 `\u201c` 路径，实际不存在该路径；本 agent 使用独立正确路径常量（已记录，建议 lead 修复 common.py）。

## 9. 复现命令

```powershell
$py = 'C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
& $py r32-p0/extraction/local/extract_local.py             # 分批扫描+分片缓存+四类记录
& $py r32-p0/extraction/local/extract_local_assets.py      # 报告/git/数据集/缺失/覆盖
& $py r32-p0/extraction/local/selfcheck_local.py           # 自检
```

## 10. 给 lead 的合并建议（关键数字与字段约定）

- 可直接引用的计数：真实工业训练 **860**（`experiments.extra.evidence_flags.real_industrial_training=true`）、industrial_training_run **876**、experiments **1036**、run_containers **2025**、steps **4485**、candidates **7569**。
- `experiment_uid` 格式 `exp:<family>:<hash>`，与 `run_containers.record_id` 通过 `extra.container_record_ids` 关联；steps/candidates 的 `experiment_uid` 已与 experiments 对齐（自检 dangling=0）。
- 同一实验在 experiments 与 run_containers 各一条，**不要相加**：容器是运行目录清单，experiments 是实验单元（链/arms 已折叠，见 `extra.unit_rel`）。
- 旧协议 969 / R20+ 67；`mock/smoke` 类 72 条 experiment（r20 dry-run、preflight、mock-chain、synthetic 夹具）**不得计入真实训练**，其 evidence_flags 为 false。
- 与 agent-modern 的边界：本 agent 只覆盖 D0–R24（r25*–r31* 完全未扫），合并时以 `round_index<=24` 与本文件清单为准，避免重复。
- 与 agent-swan 的边界：未导出 qwen_call / swanlab_run；`qwen_involved` 仅为标记。`.swanlab` 本地 run 目录只计数（d0-cloud-sync/swanlab-summary-sync），SwanLab 云端以 agent-swan 为准。
- 质量分级：Q3 567 / Q2 390 / Q1 73 / Q0 6；Q0/Q1 主要来自早期 D0–D3 只有摘要或 report 的资产，合并时建议保留但不要用于「完整可复核轨迹」统计。
- 已记录的系统性问题：`scripts/common.py` 的 `COMP_DIR` 路径由 raw string 拼 `\u201c` 导致不存在（建议 lead 修复，否则依赖 COMP_DIR 的脚本会扫不到竞赛资料）。
