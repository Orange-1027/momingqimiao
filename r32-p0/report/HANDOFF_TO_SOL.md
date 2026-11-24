# R32-P0 → Sol 独立审计交接说明

- 冻结基准：**2026-11-24T15:31:44**（`data/r32p0_experiments.sqlite` mtime 15:31:42）；数据集冻结 summary 15:47:51（数据文件 15:47:5x，数值与 lead 15:45 冻结值一致；agent-data 已停止重建）
- 代码基线：`e1247ea`（R31-P4）；工作区 `D:\zhixun-engine\outputs\r32-p0-worktree`（分支 `r32-p0`）
- 本说明已由 agent-audit 按冻结版本修订；所有数字以 `data/canonical_counts.json`（15:32:00）与 `audit/independent_counts.json` 为准。

## 1. 交付清单

| # | 交付物 | 位置 | 说明 |
| --- | --- | --- | --- |
| 1 | 资产清单与覆盖统计 | `report/asset_coverage.md`、`data/asset_inventory.json` | 165,447 文件 / 51.08 GB；+78 外部引用 = sources 165,525 |
| 2 | 统一轨迹库 | `data/r32p0_experiments.sqlite` | 16 表 + 3 视图 + FTS；1,491 实验单元 / 11,889 steps / 9,746 candidates / 700 qwen_calls / 99 swanlab_runs / 1,421 report_assets / 582 missing |
| 3 | Schema | `schema/records.md`、`schema/sqlite_schema.sql` | 记录契约 v1 + DDL |
| 4 | 知识库 | `kb/r32p0_kb.sqlite`、`kb/retrieve.py`、`kb/README.md`、`kb/model_roadmap.md` | 124 条知识 + 322 条证据（全部解析）+ FTS5 + 时序/协议过滤 |
| 5 | 后训练候选数据 | `datasets/`（sft 234 / preference 4 对（严格有效 4，去重叠可训练 0）/ reward 49 / eval 34+14）、`datasets/DATA_CARD.md`、`datasets/summary.json` | 全部 `dev_candidate_only`，**未用于训练**；冻结版自查 pass=true，46 行 SFT 与 34 题源重叠须隔离 |
| 6 | 审计 | `audit/audit_report.md`、`audit/findings.jsonl`（26 条）、`audit/independent_counts.json`、`audit/datasets_audit.json`、`audit/selfcheck.txt` | 质量/去重/合法性/时序泄漏 + 7 核心数字独立重算 |
| 7 | 报告 | `report/R32-P0-report.md`（正式报告）、`report/canonical_counts.md`、本交接 | 7 个核心问题答案与口径 |
| 8 | 可重复脚本 | `scripts/run_all.py`、`scripts/build_db.py`、`scripts/canonical_counts.py`、`audit/audit_counts.py`、`kb/build_kb.py`、`datasets/build_datasets.py` | 支持全量/增量重建 |

## 2. 七个核心问题的权威口径（先读此表）

| # | 问题 | 值 | 口径 |
| --- | --- | --- | --- |
| 1 | 真实工业训练 | **1,143 实验单元** / **950 独立训练事件** | 单元 vs 事件两种口径，不可相加（见 §3） |
| 2 | 可恢复完整轨迹 | **1,009** | Q2/Q3 且 ≥1 step（Q3 631；Q2/Q3 总量 1,250） |
| 3 | 有效知识条目 | **124** | 全部有解析成功证据 + 45/45 crosscheck |
| 4 | 高质量 SFT 候选 | **234（233 A/B 级；建议可训练 188）**，冻结口径；46 行须隔离 34 题重叠 | dev_candidate_only |
| 5 | 严格有效偏好对 | **4 对**（总 4）；去 34 题重叠后 **0 对** | 同父/同投影/同机会/同预算硬校验通过，但全部与 34 题源重叠 |
| 6 | 独立合法评估状态 | **381**（A211/B79/C91；legacy 150 / R20 231） | parent checkpoint×validation 去重 |
| 7 | Qwen 后训练准入 | **否（false）** | 见 §5 |

## 3. 重建与验证

```powershell
$py = "C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
cd D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0

& $py -X utf8 scripts\run_all.py --stage 0,2,3,4,5,6   # 全流水线重建
& $py -X utf8 scripts\validate_extraction.py          # 提取契约校验
& $py -X utf8 scripts\canonical_counts.py             # lead 口径核心数字
& $py -X utf8 audit\audit_counts.py                   # 独立审计（含独立 training.json 扫描）
& $py -X utf8 audit\datasets_audit.py                 # 数据集审计
```

- 统一库可一键重建：`build_db.py` 从空文件重建，禁止依赖残余数据。
- `inventory_files.py` 为 stat-only 增量（当前 165,447 条路径/大小/时间，无全量 sha256）。
- SwanLab 只读导出：`extraction/swanlab_qwen/scripts/export_swanlab.py`（需 `C:\Users\17138\.swanlab\.netrc`；凭据不在交付物内）。
- 探针/过程脚本（`_probe*.py`、`_patch*.py`）不属于交付接口。

## 4. 审计重点（按优先级）

1. **口径链**（最容易误读）：14,451 份 `training.json` → 950 独立事件 → 1,143 实验单元 → 1,009 可恢复轨迹。R25–R28 一个 arm=10 轮事件；721 个事件有多份拷贝（最大 698）。不可把 14,451 当训练次数，也不可把 1,143 当独立样本量。
2. **去重**：candidates 9,746 为记录行数（7,276 行无 experiment_uid），去重后独立候选约 1,017（883 个 artifact sha / 441 重复组）；artifact_sha 在真实单元中多为父/初始模型散列（1,029 个单元仅 186 个不同值），不可当独立模型数。
3. **独立评估状态**：主口径 381（独立计数器）；DB `fit_sha256+validation_sha256` 口径仅 59，为下限参考（fit_sha 实为数据散列）。协议拆分以 150/231 为准（原报 144/237 因 r2*/r3* 旧协议族被字符串前缀误判）。
4. **跨源关联**：SwanLab 99 runs 中仅 37 个强链接（90 个 linked 中 53 为伪 `exp:comp:*` uid）；Qwen 700/700 挂在 `qexp:*` stub，无训练实验直连；lineage 1,020 条中仅 4 条实验级（1,011 条为 step 级 next_step，5 条孤儿 retry）。使用这些关联前必须二次核验。
5. **协议/合法性**：mock_run 75 全部 non-real，真实单元无 mock 标记；DB 内协议与轮次一致（0 违规）；99 个 R25+ 实验 `locked_terminal="NEVER_OPEN"`（opened 0）；R32 期间 gateway 调用 0 次；34 题为开发评估（use=development evaluation only），不可当盲测。
6. **数据集**：冻结版自查 `pass=true`（n_errors 0、n_warnings 6），但 **SFT 46 行、偏好 4 对、reward 6 条、eval_extra 5 条与 34 题来源重叠**，训练前必须按 `overlap_flags/used_for_training_recommended` 剔除或冻结对应评估题；偏好 4 对严格有效但 `valid_without_eval_overlap=0`（可训练 0 对）；冻结版 datasets summary 已同时给出 `independent_counter_count=381`（主口径，A211/B79/C91）与 `db_fitval_count=59`（DB 双散列下限参考），与报告一致。SFT 234（建议可训练 188，46 行隔离 34 题重叠）、偏好 4 对严格有效但全部重叠（可训练 0）、奖励 49（GRPO 低方差满足 2，仍不足）。
7. **缺失资产**：582 条（never_saved 422 / unknown 140 / corrupted 15 / external 3 / overwritten 2）；复核 567 条确实缺失，15 条路径实际存在（10 条 npz 可正常加载），需复核后再引用。不得据缺失资产推断结论。

## 5. 已知缺陷与限制（不得掩盖）

- **Git 历史不完整**：2026-11-20 重建基线（42 commits 全分支 / HEAD 31），R20 前调用链不在 Git；早期轮次依赖运行产物与报告（部分 Q1）。
- **文件级 sha256 缺失**：stat-only 清单（0 哈希），关键产物散列仅存在于实验记录 JSON。
- **Qwen 与实验的精确 join 不完整**：700/700 为 qexp stub；R25–R28 的 Qwen 记录是会话/解释，不是可训练决策轨迹。
- **候选与谱系**：候选行数高估约 9.6 倍、lineage 粒度混杂（见 §4.2/4.4）。
- **Q3 证据边界**：113 个真实 Q3 单元无实验级 artifact sha（依赖容器/step/candidate 级证据）。
- **混合任务实验**：293 个真实训练单元 `task=mixed`（早期 harness 覆盖 A/B/C），不与单任务直接比较。
- **SwanLab 早期 run 产物**：部分 run 的原始目录在竞赛资料归档（`配套材料/项目工作资料/历史实验归档/`）。
- **数据集为候选**：SFT 234（建议可训练 188；46 行隔离 34 题重叠）/ 偏好 4 严格有效（去重叠 0）/ 奖励 49（GRPO 低方差满足 2/49，仍不足）；正式准入需 Sol 独立审计。
- **未验证项**（UNVERIFIED）：全部历史轮次锁定终测零访问（仅 R25+ 有 NEVER_OPEN 记录）；历史官方额度消耗；Qwen 调用→结果强关联；artifact 内容真实性（只存声明散列）；数据集最终版。

## 6. 禁止事项（本轮已遵守）

- 未打开锁定终测（99 条 NEVER_OPEN 记录 + R31-P4 预注册/验收证据）。
- 未启动 SFT/DPO/GRPO，未消耗官方试运行额度（R32 期间 gateway 调用 0），未构建正式交付镜像。
- 未覆盖/修改任何历史资产；R30 冻结生产路径与 R31 研发成果保持原样。
- 所有统计为本地模拟（A_SIMULATED）口径，不代表官方平台成绩。

## 7. 联系

本交付由 R32-P0 多智能体团队完成（lead + agent-local/swan/modern/kb/data/audit）。审计问题优先引用 `audit/findings.jsonl` 的 `finding_id`（R32P0-AUD-001…026）与 `data/canonical_counts.json` 的键名。
