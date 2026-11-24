# R32-P0 核心统计（canonical counts）

生成：2026-11-24T15:50:23+08:00　脚本：`scripts/canonical_counts.py`　库：`data/r32p0_experiments.sqlite`

| 指标 | 数值 | 口径 |
| --- | ---: | --- |
| 实验单元总数 | 1491 | `experiment_units_total` |
| 训练相关实验单元（不含 Qwen 会话 stub） | 1337 | `experiment_units_training_related` |
| 真实工业训练实验单元数 | 1143 | `real_industrial_training_units` |
| 可恢复完整实验轨迹数（Q2/Q3+step） | 1009 | `recoverable_full_trajectories_q2q3` |
| 完整可复核轨迹数（Q3+step） | 631 | `recoverable_full_trajectories_q3` |
| 轨迹步数 | 11889 | `steps` |
| 候选工件数 | 9746 | `candidates` |
| 有效知识条目数 | 124 | `knowledge_items` |
| 高质量 SFT 候选样本数（候选资产） | 234 | `sft_candidates` |
| 严格有效偏好候选对数 | 4 | `preference_pairs_valid` |
| 独立合法评估状态数（parent checkpoint × validation 投影，独立计数器口径） | 381 | `independent_legal_eval_states` |
| 独立评估状态（库内 fit+val 散列口径，覆盖不全，下限参考） | 59 | `independent_legal_eval_states_db_fitval` |
| 真实 Qwen Gateway 调用数 | 547 | `qwen_calls_gateway` |
| Qwen 成功回执数 | 500 | `qwen_calls_gateway_success` |
| SwanLab run 数 | 99 | `swanlab_runs` |
| 已索引文件数 | 165525 | `files_indexed` |
| 报告/文档资产数 | 1379 | `report_assets_docs` |
| Git 提交数 | 42 | `git_commits` |
| 缺失资产记录数 | 582 | `missing_assets` |

## 按任务（真实工业训练单元）

| task | n |
| --- | ---: |
| A | 556 |
| B | 127 |
| C | 165 |
| mixed | 295 |

## 按轮次（真实工业训练单元）

| round | n |
| --- | ---: |
| unknown | 3 |
| D0 | 17 |
| D1 | 4 |
| D2 | 55 |
| R2 | 47 |
| D3 | 4 |
| D4 | 17 |
| R4 | 166 |
| D5 | 17 |
| R5 | 116 |
| R6 | 16 |
| R7 | 12 |
| R8 | 6 |
| R9 | 25 |
| R10 | 6 |
| R11 | 3 |
| R12 | 2 |
| R13 | 4 |
| R14 | 23 |
| R15 | 16 |
| R16 | 6 |
| R17 | 94 |
| R18 | 99 |
| R19 | 80 |
| R20 | 6 |
| R23 | 5 |
| R24 | 10 |
| R25 | 35 |
| R26 | 23 |
| R27 | 9 |
| R28 | 29 |
| R29 | 17 |
| R30 | 6 |
| R31 | 165 |

## 质量分级

| grade | n |
| --- | ---: |
| Q0 | 6 |
| Q1 | 235 |
| Q2 | 399 |
| Q3 | 851 |

## 独立对账（training.json 证据计数器）

- 去重后独立训练事件：**950**（A 465 / B 233 / C 252）
- 独立 checkpoint：920
- 独立父状态×验证集：381
- 说明：independent counter dedupes by (task, train_sha, val_sha, parent, checkpoint, lr, steps); experiment_units counts chains/runs as units, so units >= events is expected when a unit contains one trained candidate or when several units are copies of one training event.
