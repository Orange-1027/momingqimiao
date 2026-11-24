# R32-P0 全项目历史实验资产清单与覆盖统计

生成时间：2026-11-24T15:50:23+08:00　生成脚本：`scripts/build_asset_inventory.py`

## 1. 本地文件资产

- 文件总数：**165,447**，总字节：**51.08 GB**，已计算 sha256：0

### 1.1 按资产根

| root | files | bytes(MB) |
| --- | --- | --- |
| engine_outputs | 147,006 | 35,294.2 |
| competition_materials | 13,105 | 14,355.3 |
| r31_worktrees | 3,653 | 391.1 |
| engine_sources | 1,683 | 1,038.9 |

### 1.2 按文件类型

| file_kind | files |
| --- | --- |
| json_data | 69,471 |
| run_record | 30,630 |
| code | 16,833 |
| trajectory_log | 15,055 |
| dataset | 10,074 |
| artifact | 9,103 |
| log | 6,799 |
| other | 5,433 |
| report | 1,518 |
| ledger | 380 |
| image | 151 |

### 1.3 实验族 Top 40（文件数）

| family | files | bytes(MB) |
| --- | --- | --- |
| d5r9 | 15,773 | 3,202.6 |
| d5r11 | 13,336 | 5,832.4 |
| competition_materials | 11,534 | 14,282.9 |
| r25-runs | 10,186 | 176.6 |
| r16-trial2-root-cause | 6,613 | 269.8 |
| d5r12 | 6,380 | 2,865.7 |
| r26-runs | 5,494 | 97.5 |
| llm-harness-ablation | 4,265 | 1,826.4 |
| r28-repro | 4,040 | 66.6 |
| d5r10 | 3,875 | 1,214.1 |
| d5r13 | 3,781 | 1,835.0 |
| r18-multimodel-autotrain | 3,764 | 1,406.1 |
| r31-p3 | 3,673 | 757.4 |
| r31_worktrees | 3,533 | 390.5 |
| r27-final-20261123 | 3,458 | 76.0 |
| r31-p4 | 3,435 | 613.7 |
| r19-a-simulated | 3,434 | 202.4 |
| d5r6 | 3,128 | 1,320.8 |
| r28-b | 3,059 | 55.2 |
| r28-c | 2,821 | 183.7 |
| r26-final-20261123 | 2,528 | 45.7 |
| r25-final-20261123 | 2,526 | 45.7 |
| r4-20261118 | 2,257 | 1,482.2 |
| d5r7 | 2,182 | 986.1 |
| r24-phase2-20261123 | 2,002 | 29.9 |
| d5-bearing | 1,972 | 691.3 |
| r15-multitask-autonomy | 1,746 | 244.2 |
| r17-performance-efficiency | 1,706 | 359.0 |
| d2-training | 1,667 | 503.7 |
| engine_sources | 1,661 | 1,038.8 |
| d5-final | 1,588 | 408.9 |
| d4-stream | 1,565 | 226.6 |
| d5-qwen | 1,279 | 255.2 |
| d5r8 | 1,276 | 1,055.3 |
| r30-on-demand-20261124 | 1,239 | 21.8 |
| r28-final-20261124 | 1,227 | 24.0 |
| r20-formal-dry-run | 1,151 | 106.1 |
| r31-p2-trials | 1,099 | 175.8 |
| d5r5-lead | 1,077 | 275.5 |
| d2-unified | 1,075 | 20.9 |

## 2. 提取记录资产

| record kind | records |
| --- | --- |
| step | 11,889 |
| candidate | 9,746 |
| run_container | 2,354 |
| report_asset | 1,421 |
| experiment | 1,337 |
| lineage | 1,020 |
| qwen_call | 700 |
| dataset_seed | 643 |
| missing_asset | 582 |
| swanlab_run | 99 |
| eval_item | 34 |

### 2.1 提取输出文件

| file | records | kinds |
| --- | --- | --- |
| r32-p0\extraction\local\candidates.jsonl | 7569 | candidate:7569 |
| r32-p0\extraction\local\dataset_seeds.jsonl | 583 | dataset_seed:583 |
| r32-p0\extraction\local\experiments.jsonl | 1036 | experiment:1036 |
| r32-p0\extraction\local\git_commits.jsonl | 42 | report_asset:42 |
| r32-p0\extraction\local\missing_assets.jsonl | 549 | missing_asset:549 |
| r32-p0\extraction\local\report_assets.jsonl | 1379 | report_asset:1379 |
| r32-p0\extraction\local\run_containers.jsonl | 2025 | run_container:2025 |
| r32-p0\extraction\local\steps.jsonl | 4485 | step:4485 |
| r32-p0\extraction\swanlab_qwen\dataset_seeds.jsonl | 60 | dataset_seed:60 |
| r32-p0\extraction\swanlab_qwen\eval_items.jsonl | 34 | eval_item:34 |
| r32-p0\extraction\swanlab_qwen\missing_assets.jsonl | 28 | missing_asset:28 |
| r32-p0\extraction\swanlab_qwen\qwen_calls.jsonl | 700 | qwen_call:700 |
| r32-p0\extraction\swanlab_qwen\qwen_round_records.jsonl | 557 | step:557 |
| r32-p0\extraction\swanlab_qwen\swanlab_runs.jsonl | 99 | swanlab_run:99 |
| r32-p0\extraction\modern\candidates.jsonl | 2177 | candidate:2177 |
| r32-p0\extraction\modern\experiments.jsonl | 301 | experiment:301 |
| r32-p0\extraction\modern\lineage.jsonl | 1020 | lineage:1020 |
| r32-p0\extraction\modern\missing_assets.jsonl | 5 | missing_asset:5 |
| r32-p0\extraction\modern\run_containers.jsonl | 329 | run_container:329 |
| r32-p0\extraction\modern\steps.jsonl | 6847 | step:6847 |

## 3. Git 历史

- commits：42；branches：7；tags：7
- 最早 commit：2026-11-20T16:04:11+08:00；最新 commit：2026-11-24T13:59:48+08:00
- branches：codex/r31-p12, codex/r31-p2, codex/r31-p3, codex/r31-p4, dev/a-simulated-r19, main, r32-p0
- tags：r24-phase1-20261123, r24-phase2-baseline-20261123, r24-pre-phase1-20261123, r27-accepted-2799e70, r28-accepted, r28-baseline, r28-trial-delivery

| round | commits |
| --- | --- |
| D0 | 1 |
| R19 | 1 |
| R20 | 1 |
| R24 | 3 |
| R25 | 3 |
| R26 | 1 |
| R27 | 4 |
| R28 | 8 |
| R30 | 1 |
| R31 | 3 |
| R31-P4 | 2 |
| unlabelled | 14 |

## 4. SwanLab 云端资产

- run 总数：**99**

| project | runs |
| --- | --- |
| zhixun-momingqimiao-2026/zhixun-engine-pre | 14 |
| zhixun-momingqimiao-2026/zhixun-engine | 85 |

| state | runs |
| --- | --- |
| FINISHED | 98 |
| RUNNING | 1 |

| run_kind | runs |
| --- | --- |
| training | 34 |
| connectivity-only | 2 |
| system | 5 |
| qwen | 1 |
| summary | 12 |
| archive | 45 |

## 5. 统一实验库

| table | rows |
| --- | --- |
| experiments | 1491 |
| real_training | 1143 |
| steps | 11889 |
| candidates | 9746 |
| qwen_calls | 700 |
| swanlab_runs | 99 |
| report_assets | 1421 |
| sources | 165525 |
| missing_assets | 582 |
| eval_items | 34 |

### 5.1 按轮次

| round | experiments | real_training |
| --- | --- | --- |
| None | 10 | 3 |
| D0 | 17 | 17 |
| D1 | 5 | 4 |
| D2 | 99 | 55 |
| R2 | 48 | 47 |
| D3 | 8 | 4 |
| D4 | 26 | 17 |
| R4 | 166 | 166 |
| D5 | 28 | 17 |
| D5R5 | 2 | 0 |
| R5 | 123 | 116 |
| D5R6 | 1 | 0 |
| R6 | 23 | 16 |
| D5R7 | 1 | 0 |
| R7 | 15 | 12 |
| R8 | 9 | 6 |
| R9 | 30 | 25 |
| R10 | 19 | 6 |
| R11 | 7 | 3 |
| R12 | 4 | 2 |
| R13 | 6 | 4 |
| R14 | 39 | 23 |
| R15 | 18 | 16 |
| R16 | 6 | 6 |
| R17 | 104 | 94 |
| R18 | 103 | 99 |
| R19 | 89 | 80 |
| R20 | 40 | 6 |
| R22 | 3 | 0 |
| R23 | 17 | 5 |
| R24 | 10 | 10 |
| R25 | 48 | 35 |
| R26 | 28 | 23 |
| R27 | 13 | 9 |
| R28 | 32 | 29 |
| R29 | 17 | 17 |
| R30 | 6 | 6 |
| R31 | 171 | 165 |
| R31-P12 | 4 | 0 |
| R31-P2 | 22 | 0 |
| R31-P3 | 45 | 0 |
| R31-P4 | 29 | 0 |

### 5.2 按实验类型

| experiment_kind | n | real_training |
| --- | --- | --- |
| industrial_training_run | 1004 | 987 |
| sdk_round | 188 | 156 |
| qwen_session | 154 | 0 |
| mock_run | 75 | 0 |
| candidate_experiment | 69 | 0 |
| eval_run | 1 | 0 |

## 6. 覆盖范围说明

- 资产根：`D:\zhixun-engine`（Git、docs、configs、outputs/experiments、scripts、platform_sdk、deploy、tests）与竞赛资料目录（配套材料/项目工作资料、正式交付、平台运行测试结果、baseline、数据集、赛题）。
- Git 历史为 2026-11-20 重建基线（42 commits），R20 之前的轮次调用链不在 Git 提交历史中，只能从运行产物与报告恢复；已在 `missing_assets` 记录该结构性缺口。
- SwanLab 两个项目共 2 个（pre / 正式）；云端 run 只作为日志与证据来源，不直接等同于工业训练。
- 本清单为程序化统计结果；实验级统计（真实训练数、完整轨迹数）以统一实验库与审计报告为准。
