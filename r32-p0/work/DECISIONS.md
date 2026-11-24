# R32-P0 口径与决策记录（lead 维护）

## 环境与边界

- 工作区：`D:\zhixun-engine\outputs\r32-p0-worktree`（新 worktree，分支 `r32-p0`，基线 `e1247ea`）。主工作树 `D:\zhixun-engine` 与竞赛资料目录只读。
- 原始资料不复制、不覆盖；R32 产物全部在 `r32-p0/` 下。
- 不启动训练、不消耗官方试运行额度、不构建正式镜像、不打开锁定终测。

## 统一统计口径（关键）

1. **实验单元（experiment）**：一个可辨识的训练/候选/评估单元。
   - R25–R28：一个 arm/chain 目录（含 10 轮）= 1 个 experiment（轮为 steps）。
   - R29/R30：一个 on-demand/fixed chain（A-on 等）= 1 个 experiment。
   - R31：一个 `case-*/work-*/sdk-*` 单轮运行 = 1 个 experiment（即使未训练也算候选实验，但 `is_real_industrial_training=0`）；R31 chain arm = 1 个 chain experiment。
   - D0–R24：按容器（含 `rounds.jsonl`/`frozen-config.json`/`run.json` 等运行记录）识别；无运行记录的只作 report_asset。
2. **真实工业训练（is_real_industrial_training）**：必须同时满足
   - 实际对 A/B/C 工业数据拟合（有训练记录或训练产物），
   - 有工业验证指标，
   - 非 mock/smoke/dryrun/preflight/rehearsal/compat/eval-only。
   不满足者保留为 experiment 但标记 false；SwanLab run 单独计，不并入。
3. **完整可恢复轨迹**：`quality_grade ∈ {Q2,Q3}` 且有 ≥1 step 或原始容器完整（配置+数据散列+训练产物+工业指标+决策记录中至少缺 1 项以内）。
4. **协议隔离**：D0–R19 为 `pre_R20_legacy`，R20 起为 `R20_high_utilization`；两协议成绩不比较，报告与数据集中显式字段隔离。
5. **范围标识**：所有本地模拟实验 `scope=A_SIMULATED`（A 包来源 2026-11-11 已确认）。不得把模拟结果写成真实平台成绩。
6. **Qwen 调用**：仅 `endpoint_kind=gateway` 且真实回执计入真实调用；mock/本地假回执保留但单列。超时/错误回执保留。
7. **评估独立状态**：按 (task, parent_checkpoint_sha256, validation_sha256, protocol) 去重后的状态数；同一状态重复复跑不算独立。

## 交付决策

- 交付位置：工程产物在 `r32-p0/`（worktree，可提交）；报告与 Sol 交接说明同步到 `配套材料\项目工作资料\2026-11-24_R32-P0\`。
- 数据库/知识库为 SQLite（复用现有 sqlite3 能力与历史 `research_evidence.py` 的 EvidenceRegistry/visible 设计），不引入向量库等复杂架构。
- 所有数据集均为 **候选资产**（`use=dev_candidate_only`），正式训练准入由 Sol 独立审计决定。

## 风险与已知缺口（持续更新）

- Git 历史为 2026-11-20 重建基线（42 commits），R20 之前调用链不在 Git 中，早期实验只能依赖运行产物与报告。
- 早期（D0–D5r13）运行族结构不统一，部分实验只有摘要/日志，`quality_grade` 偏低。
- R31 单轮运行多、候选数量大，需防止把同一父状态的多候选/复跑重复计为独立实验。
- SwanLab 早期 run 缺少本地对应产物（或本地产物缺少云端 run），身份匹配置信度需审计。
- 34 题专项评估与新增候选训练数据可能来源重叠，必须显式报告。
