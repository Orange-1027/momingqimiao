# R32-P0 全项目历史实验资产重建报告

- 冻结基线：`e1247ea`（R31-P4 交付提交）　工作区：`D:\zhixun-engine\outputs\r32-p0-worktree`（分支 `r32-p0`）
- 数据快照：统一实验库 `data/r32p0_experiments.sqlite`（**2026-11-24T15:31:42+08:00 冻结**）、知识库 `kb/r32p0_kb.sqlite`（15:31:14）、数据集 `datasets/`（summary **2026-11-24T15:47:51+08:00 冻结**，数据文件 15:47:5x；数值与 lead 15:45 冻结值一致，agent-data 已停止重建）
- 审计：独立审计见 `audit/audit_report.md`、`audit/findings.jsonl`（26 条）、`audit/independent_counts.json`；本报告全部数字可由 DB/JSON 与 `audit/audit_counts.py` 复现
- 口径边界：本报告全部为 **A_SIMULATED 本地模拟**口径（A 包来源 2026-11-11 已确认），**不代表官方平台成绩**；旧协议（R19 及以前）与 R20 high-utilization 协议不混算

## 0. 执行摘要

R32-P0 把 2026-11-11 至 2026-11-24 的全部实验资产（165,447 个本地文件 / 51.08 GB、Git 42 commits、SwanLab 99 runs、Qwen 700 条调用）实际重建为：

1. **统一实验轨迹库**（SQLite，16 表 + 视图 + FTS）：1,491 个实验单元（其中真实工业训练 1,143）、11,889 条轨迹步、9,746 行候选记录、1,020 条谱系记录、34 题专项评估、582 条缺失资产、165,525 条来源索引。
2. **可检索实验知识库**：124 条知识（A25/B22/C20/harness43/common14），322 条证据全部解析，45/45 交叉验证 SQL 通过，支持 FTS5 + 时序（before）+ 协议过滤。
3. **Qwen 后训练候选数据**（dev_candidate_only，未训练）：SFT 234 条（建议可训练 188）、偏好对 4 对（严格有效 4 对，去 34 题重叠后可训练 0 对）、奖励记录 49 条、评估 34 题 + 14 候选题。
4. **工业模型研究路线**：A/B/C + Harness 的有效/失败/旧协议/未验证四分类与 P0–P4 优先级（`kb/model_roadmap.md`）。
5. **独立审计**：未发现造假；修正 10 类口径/去重/关联问题并给出正确值。

**一句话结论**：历史资产已可追溯地重建为可查询、可审计的数据底座；但**独立信息量远小于物理记录量**（14,451 份训练记录只对应 950 个独立训练事件、381 个独立评估状态），且 Qwen 后训练数据尚未达到准入条件（`ready=false`）。

## 1. 七个核心问题的明确答案

| # | 问题 | 答案 | 口径与证据（可复现） |
| --- | --- | --- | --- |
| 1 | 历史真实工业训练实验数量 | **1,143 个实验单元**（A556/B127/C165/mixed295）；**950 个独立训练事件**（A465/B233/C252；920 独立 checkpoint） | 单元：`SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1`（audit 复核 1,143）；事件：独立扫描 14,451 个 `training.json` 按 8 元组去重=950。两口径不可相加，见 §3.1 |
| 2 | 可恢复完整实验轨迹数量 | **1,009 条**（Q2/Q3 且有 ≥1 step；Q3 631 条；真实单元 944 条） | `quality_grade∈{Q2,Q3} AND EXISTS(step)`；Q2/Q3 总量 1,250，其中 241 条无 step（容器级可恢复） |
| 3 | 有效知识条目数量 | **124 条** | `kb/r32p0_kb.sqlite#knowledge_items`；322/322 证据解析、45/45 crosscheck 独立复算 match |
| 4 | 高质量 SFT 候选样本数量 | **234 条候选（233 条 A/B 级；建议可训练 188 条）**，冻结口径 | `datasets/summary.json`（15:47:51）：industrial_facts 74 + diagnosis_planning 94 + feedback_stop 66；raw_fact 204/curated_label 30；A128/B105/C1；46 行因 34 题来源重叠须隔离 |
| 5 | 严格有效的偏好候选对数量 | **严格有效 4 对**（总 4 对）；**剔除 34 题来源重叠后可训练 0 对** | pair 校验 4/4 通过 same_parent/same_projection/same_opportunity/same_budget；`valid_without_eval_overlap=0`、`valid_with_eval_overlap=4` |
| 6 | 独立合法评估状态数量 | **381 个**（A211/B79/C91；协议 legacy 150 / R20 231） | 独立计数器 (task,parent_checkpoint_sha,validation_sha) 去重；DB fit+val 口径 59 仅下限参考 |
| 7 | 当前是否具备 Qwen 专项后训练准入条件 | **否**。需补充数据见 §9 | `ready=false`：数据全为 dev_candidate_only；46 行 SFT 与 34 题源重叠、4 对有效偏好全部重叠（可训练 0）；GRPO 低方差条件满足 2/49（仍不足）；本轮禁止训练 |

## 2. 资产范围与覆盖

### 2.1 本地文件资产

- 文件总数 **165,447**，总字节 **51,079,521,986 B = 51.08 GB（十进制）/ 47.57 GiB**；sha256 覆盖 0（stat-only 清单，避免对 33GB 产物全量哈希）。
- 按资产根：`engine_outputs` 147,006 / `competition_materials` 13,105 / `r31_worktrees` 3,653 / `engine_sources` 1,683。
- 按文件类型：json_data 69,471、run_record 30,630、code 16,833、trajectory_log 15,055、dataset 10,074、artifact 9,103、log 6,799、report 1,518、ledger 380、image 151 等。
- 实验族 Top：d5r9 15,773 文件、d5r11 13,336、r25-runs 10,186、r16-trial2-root-cause 6,613、d5r12 6,380、r26-runs 5,494 等（完整见 `report/asset_coverage.md`）。
- 来源索引：**165,525 = 165,447 文件 + 78 条外部引用路径**（竞赛数据集目录等，`root=extraction_ref`）。

### 2.2 Git 历史

- **42 commits**（全分支计数；HEAD 链 31）、**7 branches**（main、r32-p0、codex/r31-p12/p2/p3/p4、dev/a-simulated-r19）、**7 tags**（r24-phase1/2、r27-accepted、r28-accepted/baseline/trial-delivery 等）。
- 历史为 **2026-11-20 重建基线**：R20 之前的调用链不在 Git 中，早期实验只能依赖运行产物与报告（结构性缺口，见 §8）。

### 2.3 SwanLab 云端

- **99 runs**：`zhixun-engine-pre` 14 + `zhixun-engine` 85；状态 FINISHED 98 / RUNNING 1。
- 按 run_kind：archive 45、training 34、summary 12、system 5、connectivity-only 2、qwen 1。
- **SwanLab run ≠ 真实工业训练**：全部保留在独立表，不计入真实训练；与本地实验强链接仅 37 个（另 53 个为名称匹配 `exp:comp:*` 伪 uid，不可 join）。
- 只读导出（`Api.runs_get/series/summary`），凭据不落交付物。

### 2.4 Qwen / PyTRiO 历史调用

- **700 条**调用记录：真实 Gateway **547** 条（成功 500 / 超时 30 / 错误 17）、local_mock 153 条单列。
- token 合计 **1,394,842**（全部来自 gateway：in 1,260,609 / out 134,233）；模型 Qwen3.8-27B 561、Qwen3.5-4B 81、未标注 58。
- 独立复核：request sha 246/246、response sha 442/442 与原始文件一致；R32 期间（>=2026-11-24 14:45+08:00）gateway 调用 **0 次**。
- 限制：700/700 调用挂在 `qexp:*` 会话 stub，**无一条直连训练实验**；调用→结果关联须二次核验（见 §8）。

### 2.5 报告与数据集资产

- 报告/文档资产 **1,379** 篇（round_report 695、delivery 193、teaching 146、protocol 122、design 109、audit 104、errata 10）+ Git commit 42 = report_assets **1,421**（Git 去重后）。
- 历史数据集索引 **643** 条（raw 469、sft 75、reward 73、eval 26；usable 544），为历史已有 Qwen 后训练/数据资产索引，非本轮训练数据。

## 3. 统一 Schema 与轨迹库

### 3.1 口径链（必须按四层理解，禁止混加）

```
① 物理训练记录：14,451 份 training.json（含大量复制件；721 事件多源，最大单事件 698 份）
② 独立训练事件：   950 个（A465/B233/C252；920 独立 checkpoint）
③ 实验单元：     1,143 个真实工业训练单元（容器/链/单轮；R25-R28 一个 arm=10 轮事件）
④ 可恢复轨迹：   1,009 条（Q2/Q3 且 ≥1 step；Q3 631）
```

- 严格按 (task, fit_sha, validation_sha) join：790 个有双散列的单元中 339 个命中事件；451 个 joinable 未命中（R25-R28 arm 聚合、modern `fit_sha` 为聚合/配置散列）；353 个无双散列。
- 因此 950（信息量）与 1,143（工程单元）**不是矛盾**；也不能把 14,451 写成训练次数。

### 3.2 数据库结构（`data/r32p0_experiments.sqlite`，138 MB）

| 表/视图 | 行数 | 说明 |
| --- | --- | --- |
| experiments | 1,491 | 实验单元（含 154 qwen_session stub）；真实训练 1,143 |
| steps | 11,889 | 轨迹步（决策/训练/评估/晋升/回滚/停止/重试/反馈）；修复前 11,765 |
| candidates | 9,746 | 候选工件记录（去重后独立候选约 1,017，见 §6.2） |
| qwen_calls | 700 | Qwen 调用（gateway 547 / local_mock 153） |
| swanlab_runs | 99 | 云端 run（独立，不并入训练） |
| report_assets | 1,421 | 文档 1,379 + Git commit 42 |
| sources | 165,525 | 来源索引（文件 165,447 + 外部引用 78） |
| missing_assets | 582 | 缺失资产（真缺失 567；见 §8） |
| eval_items | 34 | P3 9 + P4 25 专项评估题（sha 34/34） |
| dataset_assets | 643 | 历史数据集索引（usable 544） |
| lineage | 1,020 | 谱系（step 级 1,011、实验级 4、孤儿 retry 5） |
| raw_records | 2,354 | 原始提取记录归档 |

- 实验类型：industrial_training_run 1,004（real 987）、sdk_round 188（real 156）、qwen_session 154、mock_run 75、candidate_experiment 69、eval_run 1。
- 任务分布（真实）：A 556 / B 127 / C 165 / mixed 295；协议（实验级 1,491）：pre_R20_legacy 969 / R20_high_utilization 368 / unknown 154（全为 stub）；真实训练单元级：legacy 838 / R20 305。
- 质量：Q3 851 / Q2 399 / Q1 235 / Q0 6；真实单元 Q3 803 / Q2 331 / Q1 9。
- 晋升结果完整保留：promoted 673 / rejected 163 / held 87 / failed 5 / unknown 563。
- 视图：`v_real_training_experiments`、`v_experiment_summary`、`v_round_coverage`；全库 FTS 3,001 行。
- 重建：`python scripts/build_db.py`（全量重建，禁止依赖残余数据）；提取契约见 `schema/records.md`，DDL 见 `schema/sqlite_schema.sql`。

## 4. 统计口径对账

| 指标 | canonical（15:32） | 独立审计 | 一致 |
| --- | ---: | ---: | :---: |
| 实验单元总数 | 1,491 | 1,491 | ✅ |
| 训练相关实验单元 | 1,337 | 1,337 | ✅ |
| 真实工业训练单元 | 1,143 | 1,143 | ✅ |
| 可恢复完整轨迹（Q2/Q3+step） | 1,009 | 1,009 | ✅ |
| 轨迹步 | 11,889 | 11,889 | ✅ |
| 候选工件（行） | 9,746 | 9,746 | ✅ |
| 有效知识条目 | 124 | 124 | ✅ |
| 独立合法评估状态 | 381 | 381 | ✅ |
| 真实 Qwen Gateway 调用 / 成功 | 547 / 500 | 547 / 500 | ✅ |
| SwanLab runs | 99 | 99 | ✅ |
| 报告资产（含 Git 42） | 1,421 | 1,421 | ✅ |
| 缺失资产 | 582 | 582 | ✅ |
| SFT 候选 | 0（未交付占位） | 234（已交付） | ⚠ 数据集交付更新 |

共比对 124 个键：123 一致；1 项为数据集交付导致的更新（SFT 0→234）。数据集交付后对照：canonical `dataset_counts` 仍为占位（sft 0 / preference null / reward 0），冻结 `datasets/summary.json` 为 SFT 234 / 偏好严格有效 4 / 奖励 49（其中 GRPO 低方差满足 2）；以 datasets summary 为准。**内部口径问题 2 处**（已入 findings）：`independent_legal_eval_states` 主值 381 与 `by_task`（59 口径）不一致；协议拆分 144/237 应为 150/231。

## 5. 知识库

- **124 条知识**：failure 26、procedure 24、mechanism 23、comparison 17、constraint 15、success 15、risk_boundary 4；任务 A25/B22/C20/harness43/common14；质量 Q3 78/Q2 44/Q1 2；协议 R20 82 / legacy 38 / agnostic 4。
- **证据**：322 条链接全部解析（INDEPENDENT 271 / CORRELATED 51）；271 条路径证据 0 缺失；195 条有 sha 的全部匹配；45 条关键数字 SQL 独立重执行 45 match。
- **时序**：全部 available_at = 证据 mtime 最大值（保守策略，无未来信息）；before 检索 0 违规；协议过滤 0 违规（R20 查询 82 条全 R20）。
- **接口**：`kb/retrieve.py` 支持 FTS5（CJK bigram）+ task/protocol/before/category/min_confidence + superseded 过滤；`--stats/--self-check` 可用。使用示例见 `kb/README.md`。
- **研究路线**：`kb/model_roadmap.md` 给出 A/B/C + Harness 的有效/失败/旧协议/未验证四分类与 P0–P4 优先级（见 §7）。

## 6. 后训练候选数据（`datasets/`，dev_candidate_only）

> 冻结：summary.generated_at=2026-11-24T15:47:51+08:00（数据文件 15:47:5x，lead 确认已停止重建；数值与 15:45 冻结值一致）。审计明细见 `audit/datasets_audit.json`。

### 6.1 内容与规模（冻结快照 15:47:51）

| 数据 | 条数 | 说明 |
| --- | ---: | --- |
| SFT 合计 | **234** | industrial_facts 74（raw 50/curated 24）+ diagnosis_planning 94（R31-P12/P2/P3 真实 Gateway messages）+ feedback_stop 66（R31 第二阶段反馈/停止） |
| ├ 质量分级 | A128 / B105 / C1 | 高质量（A/B）233；建议可训练 188（其余 46 行因 34 题来源重叠须隔离） |
| ├ 标签类型 | raw_fact 204 / curated_label 30 | 区分原始事实与整理标签 |
| 偏好对 | **4（严格有效 4）** | 全部通过 same_parent/same_projection/same_opportunity/same_budget 硬校验；**4 对均与 34 题来源重叠 → 去重叠后可训练 0 对** |
| 奖励记录 | **49** | reward_definition 5、counterfactual 4、opportunity_table 2、reproducibility 36、chain 2；**GRPO 低方差条件满足 2 条**（4.1%，仍不足） |
| 评估题 | **34（+14）** | P3 9 + P4 25；sha 34/34 一致；candidates_extra 14（9 独立/5 与 34 题源重叠） |

### 6.2 审计结论（必须与数字一起读）

1. **数据集自查已通过（冻结版）**：`temporal_leakage_check.pass=true`（n_errors 0、n_warnings 6；structure/traceability/temporal/terminal/eval_overlap/pair/34sha 全 true）、`selfcheck.n_errors=0`（n_record_ids=339）。此前审计快照（15:40）曾 pass=false（167 errors），说明 agent-data 在收尾中修复了结构/重叠声明问题；报告采用冻结版结论。
2. **使用隔离要求（硬约束）**：SFT 46 行、偏好 4 对、reward 6 条、eval_candidates_extra 5 条与 34 题**来源记录**重叠；训练前必须按 `overlap_flags/used_for_training_recommended` 剔除，或冻结对应评估题。`sft_trainable_recommended=188` 已扣除不可训练样本。
3. **偏好对严格有效 4 对，但可训练 0 对**：全部与 34 题源重叠（`valid_without_eval_overlap=0`）；这是"严格有效"的真实结论，不能写成 4 对可直接用。
4. **口径说明**：冻结版 datasets summary 已把 `independent_legal_eval_states.independent_counter_count` 更新为 **381**（A211/B79/C91），并保留 `db_fitval_count=59` 作 DB 双散列口径下限参考；与本报告主口径一致。
5. **GRPO 前提**：reward 49 条中低方差条件满足 **2** 条（4.1%），远不足以支撑 GRPO；准入维持 false。
6. **使用限制**：`use=dev_candidate_only`、`not_for_formal_training=true`；本轮未启动任何 SFT/DPO/GRPO 训练。

## 7. 工业模型研究路线与优先级

> 详版见 `kb/model_roadmap.md`（kb-R-001…R-014）；此处为摘要。全部为 A_SIMULATED、单种子/单链描述性比较，不是官方成绩。

### 7.1 已验证有效（既定口径下多轮/多链复现）

| 任务 | 机制 | 关键结果 | 条件 |
| --- | --- | --- | --- |
| A | R6 boundary-hard 配方（label smoothing 0.05 + inverse-sqrt 权重 + class46 重采样） | 旧协议前向 0.4203→0.5755；甲苯→乙醛率 0.844→0.0021 | 官方父续训、逐轮门控 |
| A | 历史份额上限 `history_share=0.35` | R20 十轮 clean Macro-F1 **0.963866**、最差批次 0.8031、最低类召回 0.907 | 累计 FIT、单种子 |
| B | RUL 分箱等质量采样 + 逐设备 10% 否决 | 655.316（−3.79%）、设备等权 432.34 | 官方父续训 |
| B | R28 `mlp_sqrt_ens3`（3 seed、sqrt 目标、start_round 5） | **615.910（−3.25%）**、设备等权 340.38 | 离线筛选+预注册 |
| C | R25 `ep5`（训练强度 1→5 epoch） | 50.970、MAE 38.06 | 只改训练强度 |
| C | R28 受约束 HGB + sqrt 混合（start 1） | **47.1582（−7.48%）**、MAE 33.75、NASA 1.918e9 | sklearn + fail-safe 回退 |
| Harness | R20 数据协议（high-utilization、逐轮释放、锁定终测） | FIT 占比 81.3%/80.5%/80.8%；terminal_rows=0 | 协议隔离 |
| Harness | 晋升门控块/回滚 meta 修复、R30 按需训练（无损降本）、规则策略 E1≡E2 | B 训练 10→6、C 10→8；E1/E2 同模型逐字节一致 | legacy+fixed 默认臂 |

### 7.2 已验证失败（保留证据，不重蹈）

A：历史等质量/衰减纠偏（0.8912/0.5493）、取消类权重/弱化边界（0.7456/0.7320）、双模型固定融合（φ=0.74–0.85）、逐批 z-score、R27 多模型嵌套族负迁移（0.9459<0.9639）。
B：全局 affine 跨工况（+50%~+265%）、阶次/包络物理特征全部 FAIL、OOD 检测/rolling 特征（最差折 +326%）、长寿命加权全部设备否决、HGB 长寿命 severe FAIL。
C：HistGB+Ridge（FD003 +12.5）、overest_weight 1.5 恶化 NASA、ep3/lr1e-4/等策略不达标、R27 C 多模型 0 候选过门控。
Harness/Qwen：Qwen 合成基准决策增量未命中、R31 A 线序贯/规划前向 G3 对 G0 0 胜 2 平 2 负、H1 与 H1-noQwen 3 状态持平。

### 7.3 旧协议结果（只作机制研究，禁止与 R20 混算）

A 0.9720（回顾性开发留出，不可部署）/0.8437（唯一独立封存评价但乙醛召回 FAIL）/0.754392 等；B 295.97/339.2318/370.81/322.4460；C 44.403/49.277/50.396/53.0752；平台试运行隐藏评分 A 0.406823（acc 0.495907）、B 720.065935、C 56.225925（三任务最终均使用起始模型）。

### 7.4 尚未充分验证（不写成结论）

A 隐藏阶段泛化（无独立合法状态）；B 长寿命段机制（标签漂移+特征条件下限）；C 按释放阶段建模/校准；序列模型（TCN/GRU/CNN 受正式输入合同限制未实现）；B 阶次归一化/树回归；Qwen 规划净收益（仅个别状态有效）；B/C 跨任务适配。

### 7.5 后续优先级

- **P0**：B 设备/寿命段校准与特征门控；C 按 FD/释放阶段分别建模或校准（先补独立状态或预注册新链；验收：最差设备/最长寿命段不劣化、severe 不恶化、同父配对）。
- **P1**：正式输入合同允许后评估序列模型（先复现 30 周期摘要表示收益到 MLP/TCN）。
- **P2**：B 阶次归一化/树回归；C 独立 FD 目标变换（需输入合同变更审批）。
- **P3**：融合/嵌套族推广（B 已验证；A/C 未验证，A 已证负迁移）。
- **P4**：Qwen 规划（仅在"规则缺少可执行方案"或"候选失败后有据可验的不同机制"时使用；需同父同预算配对+反事实+最差状态不退化）。

## 8. 质量、去重、合法性与时序泄漏审计（摘要）

完整审计见 `audit/audit_report.md`；26 条 findings 见 `audit/findings.jsonl`（0 critical / 0 high / 10 medium / 7 low / 9 info）。

| 维度 | 结论 | 关键数字 |
| --- | --- | --- |
| 数据质量 | 提取零解析错误、可追溯率 99.995%；DB 字段完整率中上；Q3 有 113 个真实单元无实验级 artifact sha | 29,737 条记录 / 21,641 引用（21,640 存在） |
| 去重 | 物理记录→事件 15.2:1 复制；候选 9,746 行去重后约 1,017；Git commit 修复 84→42；steps 修复 11,765→11,889 | 950 事件；883 候选 sha；441 重复组 |
| 合法性 | mock 未混入真实（75 mock 全 0）；SwanLab 未混入；旧/新协议未混比；锁定终测 NEVER_OPEN 99/opened 0；R32 未消耗官方额度 | 94 类口径违规=0（协议/轮次一致性） |
| 时序泄漏 | KB 124/124 安全、before/protocol 过滤 0 违规；34 题与训练 sha 零重叠；数据集自查 pass=true（46 行 SFT、4 对偏好与 34 题源重叠，训练前须隔离） | 时序违规 0；数据集 n_errors=0 |
| 跨源关联 | SwanLab 强链接 37/90；Qwen 调用 700/700 stub；lineage 实验级仅 4 条 | 见 findings AUD-003/004/006 |

### 8.1 缺失资产与风险

- **582 条缺失资产**：never_saved 422、unknown 140、corrupted 15、external_only 3、overwritten 2。复核：567 条期望路径确实不存在；15 条 reason=corrupted 的路径实际存在（10 条 npz 可正常加载）→ 真实缺失约 567–572，需 agent-local 复核。
- **结构性缺口**：Git 为 2026-11-20 重建基线（R20 前调用链缺失）；R6–R13 无逐调用记录；SwanLab 早期 run 本地产物部分在竞赛资料归档；文件清单 sha256 覆盖 0。
- **口径风险（最需注意）**：950 vs 1,143 vs 1,009 必须按四层口径表述；candidates 9,746 是行数不是独立候选；SwanLab 90 linked 中仅 37 有效；Qwen 调用无训练实验直连。
- **数据集风险**：冻结版自查通过（leakage pass=true），但 SFT 46 行/偏好 4 对/奖励 6 条/extra 5 条与 34 题来源重叠（可训练偏好 0 对）；GRPO 低方差满足仅 2/49。

## 9. Qwen 专项后训练准入判断

**结论：当前不具备准入条件（`qwen_posttraining_ready=false`）**，理由与所需补充：

1. **数据状态**：全部为 `dev_candidate_only`；SFT 234 条中 46 行与 34 题来源重叠（建议可训练 188），偏好 4 对严格有效但全部与 34 题源重叠 → 去重叠后可训练 **0 对**；reward 中 GRPO 低方差条件满足 **2**/49 条（仍远不足以支撑 GRPO）。
2. **独立信息量不足**：1,143 单元仅对应 950 独立训练事件、381 独立评估状态；SFT 主要来自 R31 真实 Gateway messages（100 条）与 R31 反馈/停止（60 条），覆盖面窄。
3. **评估合法性**：34 题为开发评估（P3/P4 全部参与过迭代），不能作为训练后独立验证；正式盲测需锁定终测。
4. **仍需补充的数据**：
   - 更多同父状态、同投影、同预算的**真实反事实对**（当前 4 对，严格有效 4 对、可训练 0 对）；
   - **B/C 跨设备/跨工况独立合法状态**（OOD、冻结公开验证），用于证明泛化而非开发集拟合；
   - 计入风险与训练开销的**低方差、可重复工件级奖励轨迹**（GRPO 前提，当前 2/49 条满足，仍不足）；
   - 与评估题**完全隔离**的 SFT/偏好数据（或冻结对应评估题）；
   - 一次**锁定的、未参与调参的盲测**，作为准入验证集。
5. **准入流程建议**：由 Sol 独立审计本报告 + `audit/findings.jsonl` + `datasets/` 数据卡 → 修复 P0 问题 → 小规模离线准入实验（不消耗官方额度）→ 由 lead 决定是否进入正式训练。

## 10. 后续建议

1. **P0（交付前）**：统一独立评估状态 381 口径（canonical by_task 仍为 59 口径需改名/更新；datasets summary 已有 381+59 双口径，报告已用 381）；修正协议拆分 150/231；数据集自查已通过（leakage pass=true）但需剔除/隔离 34 题重叠行（SFT 46/偏好 4/奖励 6/extra 5）；更新 HANDOFF（本审计已更新）。
2. **P1（数据修复）**：lineage 粒度拆分与孤儿修复；candidate 去重字段化；missing_assets 复核 15 条；补 108 条孤儿 step 归属；补 Qwen model 归属 58 条；重算/标注 fit_sha 语义。
3. **P1（研究）**：按 §7.5 P0→P1 推进 B/C 数据协议层根因与序列模型（需输入合同变更）。
4. **P2（工具）**：file inventory 增 hash 策略；`scripts/run_all.py --incremental` 常态化；SwanLab/Qwen 强链接表；把实验谱系与知识 lineage 打通。
5. **禁止事项**：不得打开锁定终测；不得把 A_SIMULATED 写成官方成绩；不得把 34 题当盲测；不得在未修复数据集问题前启动 SFT/DPO/GRPO；不得消耗官方试运行额度。

## 11. 复现入口

```powershell
$py = "C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
cd D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0

# 1) 全流水线重建（提取 -> 统一库 -> KB -> 数据集 -> 审计）
& $py -X utf8 scripts\run_all.py --stage 0,2,3,4,5,6
# 2) 复核核心数字（lead 口径）
& $py -X utf8 scripts\canonical_counts.py
# 3) 独立审计（本报告数字来源）
& $py -X utf8 audit\audit_counts.py
& $py -X utf8 audit\datasets_audit.py
# 4) 提取契约校验 / KB 自检
& $py -X utf8 scripts\validate_extraction.py
& $py -X utf8 kb\retrieve.py --self-check
```

- 交付物索引见 `report/HANDOFF_TO_SOL.md`；审计明细见 `audit/audit_report.md`；问题清单 `audit/findings.jsonl`。
- 本报告所有数字可由 `data/canonical_counts.json`、`data/build_report.json`、`audit/independent_counts.json`、`audit/datasets_audit.json` 与原始 DB/JSONL 复现。
