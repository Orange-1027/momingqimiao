# R32-P0 全项目历史实验资产重建（工作区契约）

基线：R31-P4 交付提交 `e1247ea`（worktree `D:\zhixun-engine\outputs\r32-p0-worktree`，分支 `r32-p0`）。
本目录为 R32-P0 研发工作区，独立于主工作树 `D:\zhixun-engine`（Sol 并行研发）与竞赛资料目录。

## 目录分工（写作用域，勿越界）

| 目录 | 属主 | 内容 |
| --- | --- | --- |
| `r32-p0/scripts/` | lead | 提取/标准化/建库/检查/增量更新脚本（可重复执行） |
| `r32-p0/schema/` | lead | 统一实验 Schema（记录契约 + SQLite DDL） |
| `r32-p0/extraction/local/` | agent-local | 本地资料、Git 历史、竞赛资料提取产物 |
| `r32-p0/extraction/swanlab_qwen/` | agent-swan | SwanLab、PyTRiO、Qwen 调用与历史后训练资料提取产物 |
| `r32-p0/extraction/modern/` | lead | R20–R31 现代轮次运行目录程序化提取产物 |
| `r32-p0/data/` | lead | 合并后的统一轨迹库 SQLite + 来源索引 |
| `r32-p0/kb/` | agent-kb | A/B/C 与 Harness 知识库 SQLite + 检索接口 |
| `r32-p0/datasets/` | agent-data | SFT / 偏好 / 奖励 / 评估候选数据集 |
| `r32-p0/audit/` | lead + verifier | 质量、去重、合法性、时序泄漏审计 |
| `r32-p0/report/` | lead | R32-P0 报告与交接说明 |
| `r32-p0/work/` | 全员 | 只读协作记录：任务板、决策、中间结论摘要 |

**禁止**：写入 `D:\zhixun-engine` 主工作树任何文件；修改 `outputs/experiments` 原始运行产物；覆盖历史资产；伪造缺失数据；启动正式 SFT/DPO/GRPO；消耗官方试运行额度；打开锁定终测。

## 数据来源（只读）

1. `D:\zhixun-engine`（Git 历史、docs、outputs/experiments/* 运行产物、configs、scripts）。
2. `D:\zhixun-engine\outputs\r31-p*-worktree` 与 `r31-p11-input`（R31 阶段产物）。
3. `D:\Users\1713810750\北京市“人工智能+”创新赛`（配套材料/项目工作资料、正式交付、平台运行测试结果、baseline、数据集）。
4. SwanLab：`zhixun-momingqimiao-2026/zhixun-engine-pre`、`zhixun-momingqimiao-2026/zhixun-engine`（`.venv` python + `C:\Users\17138\.swanlab\.netrc` 凭据，`swanlab.Api` 只读查询）。
5. Qwen/PyTRiO 历史记录：运行目录 `case-*/model-evidence/raw/`、`*-qwen` 产物、历史 Qwen 后训练脚本与数据。

## 统一记录契约

见 `schema/records.md`。所有提取产物为 `*.jsonl`（UTF-8，每行一个 JSON），字段以契约为准，额外信息放 `extra`。
所有 `record` 必带 `record_id / kind / source_refs / derivation / derived_at / confidence`。

## 执行流水线

```
阶段0 资产清点   scripts/inventory_files.py  -> work/file_inventory.jsonl（全量文件级索引）
阶段1 资产提取   extraction/{local,swanlab_qwen,modern}/*.jsonl（记录级）
阶段2 统一合并   scripts/build_db.py -> data/r32p0_experiments.sqlite（源、实验、轨迹、候选、Qwen 调用、谱系、去重）
阶段3 知识库     kb/build_kb.py -> kb/r32p0_kb.sqlite（FTS5 + 时序/协议过滤 + 检索接口）
阶段4 后训练候选 datasets/build_*.py -> datasets/*.jsonl + 数据卡
阶段5 审计       scripts/audit_*.py -> audit/*.json
阶段6 报告       report/R32-P0-report.md + 交接说明
```

每个阶段可单独重跑；`scripts/run_all.py --incremental` 支持增量更新（按文件 mtime+size+sha 跳过未变源）。

## 关键口径（全项目统一，禁止混算）

- **SwanLab run**：云端一次运行记录，可能只承载日志；不等于真实训练。
- **真实工业训练运行**：在本机对 A/B/C 工业数据实际拟合（含续训），有训练产物与工业评估证据。
- **SDK 轮次**：SDK 宿主一次 `round` 决策/提交记录，可能不训练。
- **候选实验**：某轮产生的一个 candidate（含规则/Qwen/Hybrid 决策产生的配置）。
- **Qwen 调用**：一次真实模型 Gateway 请求/回执（含失败回执），与 SDK 轮次多对多。
- **数据协议**：R20 协议与旧协议（R19 及以前）成绩不可直接比较；`A_SIMULATED` 为本地模拟包。
- **时序合法**：任何知识/样本只允许使用其 `available_at` 之前可用的信息；`before=<iso>` 检索必须过滤未来条目。

## 统计口径

最终报告给出口径明确的数字，并附 SQL/脚本可复现命令：
历史真实工业训练实验数、可恢复完整轨迹数、有效知识条目数、高质量 SFT 候选数、严格有效偏好对数、独立合法评估状态数、Qwen 后训练准入判断。
