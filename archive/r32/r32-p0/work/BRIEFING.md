# R32-P0 团队简报（所有 agent 必读）

## 任务背景

智训引擎项目从最早研发阶段到 R31-P4，积累了大量实验资产（运行产物、报告、SwanLab 记录、Qwen 调用记录、Git 历史）。
R32-P0 要把这些资产**实际重建**为：统一实验轨迹库 + 可检索实验知识库 + Qwen 专项后训练候选数据 + 工业模型研究路线 + 审计报告。
基线提交 `e1247ea`（R31-P4），工作区 `D:\zhixun-engine\outputs\r32-p0-worktree`，分支 `r32-p0`，交付目录 `r32-p0/`。

**不是写研究报告，是产出可用的数据与工程产物。** 所有统计必须可追溯到具体文件/记录。

## 必读

1. `r32-p0/README.md`（目录分工、数据来源、口径、统计标准）
2. `r32-p0/schema/records.md`（**提取记录契约 v1，字段名必须严格遵守**）
3. `r32-p0/work/structure_probe.json`（各实验族文件/容器统计）
4. `r32-p0/work/file_inventory_summary.json`（全量文件索引摘要；明细 `work/file_inventory.jsonl.gz`）
5. `r32-p0/work/git_inventory.json`（Git 历史：42 commits、7 branches、7 tags；历史基线 2026-11-20 重建）

## 环境

- Python：`C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`（3.12，含 pandas/numpy，脚本优先 stdlib）
- SwanLab 专用 Python：`D:\zhixun-engine\.venv\Scripts\python.exe`（3.11，`swanlab` 0.10.5，凭据在 `C:\Users\17138\.swanlab\.netrc`，`from swanlab import Api`）
- 共享工具：`r32-p0/scripts/common.py`（路径、稳健 IO、sha256、git、round/task 推断、记录构造）
- 原始资料**只读**；不得写入 `D:\zhixun-engine`、不得修改 `outputs/experiments`；凭据不得写入任何交付物。

## 关键口径（违反即返工）

- **SwanLab run ≠ 真实工业训练**；`mock`/`smoke`/`dryrun`/`preflight`/`rehearsal` 不算真实训练。
- **真实工业训练**需同时有：工业数据（行数/散列）+ 实际训练产物或训练报告 + 工业评估指标。
- **R19 及以前旧协议**与 **R20 high-utilization 协议**成绩不可比较；写入 `protocol` 字段。
- 必须保留失败、未晋升、归档、超时、回滚、拒绝的资产；`promotion_result` 不允许只收成功。
- 缺失资产写 `missing_asset` 记录，**禁止补造数据**；不确定的字段填 `null` 并在 `extra` 说明。
- 去重：同一实验在不同目录/报告/云端出现时，用 `experiment_uid` + `identity_claims` 合并，不得重复计数。

## 产出质量要求

- JSONL 每行合法 JSON；`record_id` 全局唯一；`source_refs` 至少一项真实存在的路径/URL。
- 每条记录 `derivation` 写明生成脚本（如 `extract_modern_r25.py:v3`），`derived_at` 为生成时间。
- 每个 agent 交付：数据文件 + `coverage_report.md`（覆盖范围、数量、缺失、口径说明）+ `summary.json`（供 lead 合并的计数）。
- 自检：写完运行 `python -c` 抽查 JSONL 解析、记录数、重复 `record_id`、字段完整性，并在报告写出自检结果。
- 发现与其他 agent 范围重叠时，不要重复劳动，在 `work/` 记录并由 lead 裁决。

## 时序与泄漏红线

- 锁定终测不得打开；不得构造未来轮次信息泄漏样本。
- 训练/评估数据按原始状态、数据来源、实验谱系隔离；已反复调优的开发状态不得声称独立盲测。
- 本轮禁止启动 SFT/DPO/GRPO 训练、禁止消耗官方试运行额度、禁止构建正式交付镜像。

## 协作

- 共享任务板：`team_task_list`，领取任务用 `team_task_update(action=claim)`，完成后 `complete`。
- 中间结论/给 lead 的问题写 `r32-p0/work/notes_<agent>.md`；不要修改别人的文件。
- 有阻塞立即用 `send_message` 通知 lead，不要空转。
