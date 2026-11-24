# R32-P0 独立审计报告

- 审计 agent：agent-audit（T5，独立视角）
- 审计基准（数据快照）：`data/r32p0_experiments.sqlite` mtime **2026-11-24T15:31:42+08:00**（lead 宣布冻结 15:31:44 版本）、`kb/r32p0_kb.sqlite` mtime 15:31:14、`datasets/` 冻结 summary.generated_at **15:47:51**（数值与 lead 15:45 冻结值一致；审计过程中曾多次重建，最终以冻结版为准，见 §7）
- 审计脚本：`audit/audit_counts.py`（主审计，独立 SQL/独立 training.json 扫描，不调用 lead 的 `canonical_counts.py` 作为取数来源）、`audit/datasets_audit.py`（数据集）、`audit/_probe_audit4.py`（缺失资产 npz 抽样）
- 机器可读结果：`audit/independent_counts.json`、`audit/datasets_audit.json`；问题清单：`audit/findings.jsonl`（26 条）；复现记录：`audit/selfcheck.txt`
- 结论：**未发现造假或故意夸大**；发现 10 条中等问题（口径混用/去重高估/关联不足/数据集自查未通过），均已给出正确值与修复建议。7 个核心问题的数字见 §2。

## 1. 审计方法

1. 不采信任何 agent 的 `summary.json`，从原始输入独立重算：
   - 统一库：只读 sqlite（`mode=ro`），用独立 SQL 复算表计数、分布、去重、字段完整率；
   - 训练事件：独立遍历 `D:\zhixun-engine\outputs\experiments` 下 14,451 个 `training.json`，用自写去重键（task/train_sha/val_sha/parent/checkpoint/lr/steps/epochs）重算独立训练事件与父状态×验证投影；
   - 提取契约：重读 18 个提取 JSONL 共 29,737 条记录，校验 JSON 解析、必填字段、`record_id` 唯一性、`source_refs` 路径存在性（21,641 条引用逐条 stat）；
   - 知识库：只读 KB SQLite，独立重执行 45 条 crosscheck SQL；逐条复验 271 条路径证据存在性、195 条 sha、时序过滤与协议过滤；用 `kb/retrieve.py` 实测 before/protocol 过滤；
   - 数据集：只读 `datasets/`，逐文件校验 JSONL/记录 id/消息结构/标签分布/重叠标记/manifest sha，并复算 pair 结构（同父/同预算）与泄漏报告一致性。
2. 与 lead 的 `data/canonical_counts.json`（15:32:00）做 124 个键逐一比对（见 §2.2）。
3. 所有差异都给出原因；无法验证的写 `UNVERIFIED`（§8）。

## 2. 核心数字独立重算

### 2.1 七个核心问题（最终口径）

| # | 问题 | 独立重算结果 | 口径与证据 |
| --- | --- | --- | --- |
| 1 | 历史真实工业训练实验数量 | **1,143 个实验单元**（A556/B127/C165/mixed295）；**950 个独立训练事件**（A465/B233/C252） | 单元=DB `is_real_industrial_training=1`（容器/链/单轮，SwanLab 不计）；事件=独立扫描 14,451 个 training.json 按 8 元组去重；920 独立 checkpoint。两者口径不同，见 §3.1 口径链 |
| 2 | 可恢复完整实验轨迹数量 | **1,009 条**（Q2/Q3 且有 ≥1 step；其中 Q3 631 条） | `quality_grade∈{Q2,Q3}` 且 steps 存在；Q2/Q3 总量 1,250，另有 241 条 Q2/Q3 无 step（容器级可恢复）。见 AUD-026 |
| 3 | 有效知识条目数量 | **124 条** | KB `knowledge_items=124`，全部有证据（322/322 解析成功），45/45 交叉验证 SQL 独立复算 match。见 AUD-017 |
| 4 | 高质量 SFT 候选样本数量 | **234 条候选（233 条 A/B 级；建议可训练 188）**，冻结口径 | `datasets/summary.json`（15:47:51）：industrial_facts 74 + diagnosis_planning 94 + feedback_stop 66；raw_fact 204/curated_label 30；A128/B105/C1；46 行建议隔离 34 题重叠 |
| 5 | 严格有效的偏好候选对数量 | **严格有效 4 对**（总 4 对），**去 34 题来源重叠后可用于训练的 0 对** | 4/4 通过 same_parent/same_projection/same_opportunity/same_budget；`valid_without_eval_overlap=0` |
| 6 | 独立合法评估状态数量 | **381 个**（A211/B79/C91；协议 legacy 150 / R20 231） | 独立计数器按 (task,parent_checkpoint_sha256,validation_sha256) 去重；DB 内 fit+val 口径仅 59 为下限参考（fit_sha 实为数据散列，distinct 66/32）。协议拆分修正见 AUD-005 |
| 7 | 是否具备 Qwen 专项后训练准入条件 | **否（false）** | 理由：①数据全部 `dev_candidate_only`，SFT 46 行与 34 题源重叠须隔离（建议可训练 188）；②严格有效偏好 4 对但全部与 34 题源重叠、可训练用 0 对；③GRPO 低方差条件满足仅 2/49；④本轮禁止训练，未做准入验证 |

### 2.2 与 canonical_counts.json 的对账（124 键）

| 结果 | 数量 | 说明 |
| --- | --- | --- |
| 一致 | 123 | 全部表计数、任务/轮次/协议/质量分布、Qwen、KB、缺失资产等 |
| 不一致 | 1 | `sft_candidates`：canonical=0（数据集未交付时占位）vs 独立=234（数据集已交付） |
| 内部不一致（非键值） | 2 | ①`independent_legal_eval_states=381` 与 `by_task`（59 口径）不一致（AUD-001）；②协议拆分 144/237 应修正为 150/231（AUD-005） |

另：lead 交接消息中曾写 `protocol legacy 918 / R20 373`、`missing_assets 574`，与冻结库（legacy 969 / R20 368 / unknown 154；missing 582）不符；`canonical_counts.json`（15:32）本身是正确的，以文件为准。

### 2.3 关键规模数字

| 指标 | 独立值 | 证据 |
| --- | --- | --- |
| 文件清单 | 165,447 个 / 51,079,521,986 B（51.08 GB 十进制 / 47.57 GiB），sha256 覆盖 0（stat-only） | work/file_inventory_summary.json + 逐行复算 file_inventory.jsonl.gz |
| 来源索引 sources | 165,525 = 165,447 文件 + 78 外部引用路径 | DB sources；AUD-010 |
| Git | 42 commits（全分支计数；HEAD 链 31）/ 7 branches / 7 tags；历史为 2026-11-20 重建基线 | work/git_inventory.json + `git rev-list/branch/tag` 实测 |
| SwanLab | 99 runs（pre 14 / 正式 85；training 34、archive 45、summary 12、system 5、qwen 1、connectivity 2） | DB swanlab_runs；raw 导出文件逐 run 核对 |
| 报告/文档资产 | 1,379 文档 + 42 commit = 1,421（Git 去重后） | DB report_assets；AUD-011 |
| 提取记录 | 29,737 条，0 JSON 错误，可追溯率 99.995% | extraction_contract；AUD-012 |
| 轨迹步 | 11,889 条（修复前 11,765；64 个重复 uid / 124 行已保留） | steps_dedup；AUD-009 |
| 候选工件 | 9,746 行（去重后独立候选约 1,017；可归入轨迹 2,470 行/409 单元） | candidates_dedup；AUD-002 |
| Qwen 调用 | 700 条（gateway 547：成功 500/超时 30/错误 17；local_mock 153）；token 1,394,842；请求 sha 246/246、回执 sha 442/442 独立复算一致 | DB qwen_calls；AUD-022 |
| 缺失资产 | 582 条（真缺失 567；15 条路径实际存在，10 条 npz 可加载） | missing_assets_check；AUD-008 |

## 3. 数据质量审计

### 3.1 口径链（防误读，最重要）

```
物理训练记录 14,451 份 training.json（含复制件；721 个事件多源，最大单事件 698 份）
      │ 去重键 (task,train_sha,val_sha,parent,ckpt,lr,steps,epochs)
      ▼
独立训练事件 950 个（A465/B233/C252；920 独立 checkpoint）
      │ 实验单元 = 容器 / R25-R28 arm 链（1 arm=10 轮事件）/ R31 单轮或 chain 聚合
      ▼
真实工业训练实验单元 1,143 个（A556/B127/C165/mixed295）
      │ quality_grade∈{Q2,Q3} 且 ≥1 step
      ▼
可恢复完整轨迹 1,009 条（Q3 631；real 944）
```

- 严格按 (task, fit_sha, validation_sha) 三字段 join：1,143 个单元中 790 个有双散列、其中 339 个命中独立事件；451 个 joinable 未命中（主因：R25-R28 为 arm 级聚合单元、`fit_sha256` 在 modern 提取中为聚合/配置散列，与 training.json 的 train_sha 不同源）；353 个单元无双散列。
- 因此 **950 与 1,143 不是矛盾，也不可相加或互换**：950 是独立训练事件（信息量口径），1,143 是工程实验单元（交付目录口径）。见 AUD-018。
- 98.5% 的 training.json 是复制件（14,451/950≈15.2 份/事件），任何"14,451 次训练"的表述都是错误的。

### 3.2 字段完整率（DB experiments，1,491 行）

| 字段 | 非空/占比 | 说明 |
| --- | --- | --- |
| metrics_json 非空 | 1,399 / 93.9% | 主要指标覆盖高 |
| metric_value | 774（real 中 774） | 部分链/候选实验只有嵌套指标 |
| fit_rows | 1,121 / 75.2% | 真实单元 1,072 |
| artifact_sha256 | 1,211 / 81.2% | 真实单元 1,029；语义不统一（见 AUD-007/024） |
| validation_sha256 | 848 / 56.9% | 数据/版本散列，distinct 32 |
| fit_sha256 | 903 / 60.6% | 数据散列，distinct 66 |
| protocol_sha256 | 269 / 18.0% | 早期未提取，协议主要靠 round 映射 |
| quality_grade / protocol / scope | 100% | 无空值 |
| 真实单元三证齐全（fit_rows+artifact_sha+metrics） | 963 / 1,143（84.3%） | 其余为链/候选类单元（无双散列但容器完整） |

质量分布：Q3 851 / Q2 399 / Q1 235 / Q0 6（合计 1,491），与 canonical 一致；真实单元 Q3 803 / Q2 331 / Q1 9。Q3 real 中 113 个无实验级 artifact sha（AUD-007）。

### 3.3 证据可追溯率

- 提取记录：29,737 条，`source_refs` 路径 21,640/21,641 存在（唯一缺失：`r29-b-on-demand-20261124/on-demand/round-04/round-summary.json`，由 modern candidate/step 引用）→ **99.995%**。
- 报告资产：1,421/1,421 路径存在（含 42 个 `git:` 引用）。
- DB 中 1,029 个真实单元有 artifact sha、1,072 有 fit_rows、1,143 全部有工业指标字段（非空 metrics）。
- KB：322/322 证据链接解析成功；271 条路径证据 0 缺失、195 条有 sha 的全部匹配。
- 缺失资产：573/578 证据引用可解析（5 条缺失），582 条期望路径中 567 条确实不存在。

## 4. 去重审计

1. **实验单元重复**：experiment_uid 主键唯一；真实单元中 artifact_sha（主要是初始/父模型散列）重复严重——1,029 个有 sha 的单元落在 186 个不同散列上，最大一组 242 个单元共享同一 artifact sha（bc-paired 初始模型），此类重复是"同一父状态多候选/多链"的合理展开，不应再按 sha 去重成"更少实验"，但**不能把 artifact sha 当独立模型数**（AUD-024）。
2. **训练事件去重**：14,451 份 → 950 事件；721 个事件有多份拷贝，最大 698 份。复制判断按 8 元组键，保守。
3. **候选重复**：9,746 行 → 883 个不同 artifact sha / 约 1,017 条 (sha|metrics) 独立候选 / 仅 2,470 行可归入 409 个实验单元；7,276 行来自 `extract_local.py:v1:candidates` 的 ledger 级候选（无 experiment_uid）。**候选数被高估约 9.6 倍**（AUD-002）。
4. **SwanLab/本地/报告重复计数**：三者分表；SwanLab 99 runs 不进入真实训练计数（run_kind 显式分类：training 34 也不等于工业训练）。强链接仅 37/90（AUD-003）。
5. **Git 重复**：冻结前 report_assets 把 42 commit 计了两次（'commit' + 'git_commit' → 1,463/84）；冻结版修复为 1,421/42（AUD-011）。
6. **step uid 重复**：64 个 uid / 124 行冲突（同实验同 kind），冻结版以稳定后缀保留全部 → 11,889 行（AUD-009）。
7. **lineage 跨粒度**：1,020 条中 1,011 条是 step 级 next_step，仅 4 条实验级（AUD-006）。

## 5. 合法性审计

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| mock/smoke 是否误计真实训练 | **没有**：75 个 mock_run 全部 `is_real=0`；真实单元中 extra 含 is_mock_marker/is_smoke_marker=true 的 =0 | DB 查询（audit_counts.py: legality） |
| SwanLab run 是否混入 | **没有**：SwanLab 独立表；99 runs 各类 run_kind 均未进入 real | DB swanlab_runs |
| 旧/新协议混比 | DB 内协议与轮次一致（legacy-after-R20=0、R20-before-R20=0）；KB 协议过滤 82 条全 R20、0 违规；**但协议状态拆分数字需修正为 150/231**（AUD-005） | 独立重算 |
| 锁定终测是否触碰 | **未发现打开证据**：99 个 R25+ 实验 `locked_terminal="NEVER_OPEN"`、opened=0；R31-P4 预注册/验收记录称 terminal_rows_exposed=0 | DB extra + 原始报告 |
| 官方额度是否消耗 | **R32 期间 0 次**：真实 gateway 调用最晚 2026-11-24T09:00:41+08:00（R32 开始约 14:45），之后 0 次；全部 700 条为历史调用 | DB qwen extra.at 逐条解析 |
| 开发状态是否被当盲测 | **34 题为开发评估**：use 字段全部 development evaluation only；与训练资产 sha 零重叠；R31-P4 报告 14:02 后 KB 条目 14:04 才可用 | eval_items + KB available_at |
| 失败/拒绝是否保留 | 保留：promotion rejected 163 / held 87 / failed 5 / unknown 563；真实单元 Q2 331、Q1 9 | DB promotion_distribution |
| 凭证泄漏 | 未发现：qwen 记录中无 `sk-`/api_key/netrc 路径 | DB 扫描 |

## 6. 时序泄漏审计

1. **KB**：124/124 available_at=证据 mtime 最大值（`available_at_basis=evidence_mtime_max`）；271 条证据 mtime 全部不晚于 available_at（违规 0）；`retrieve(before=2026-11-23)` 返回 37 条 0 违规；R31-P4 结论条目 available_at=14:04:24 晚于报告 14:02 → 无未来信息（AUD-015）。
2. **dataset**：冻结版 summary 自查 `temporal_leakage_check.pass=true`（7 项 check 全 true，n_errors 0、n_warnings 6；此前审计快照曾 pass=false，为收尾过程状态）；SFT/偏好/奖励记录**不含** `available_at/before` 字段，时序约束靠 round/来源审计；SFT 46 行、偏好 4 对、reward 6 条与 34 题来源重叠，训练前必须隔离（AUD-020/021）。
3. **34 题重叠**：34 题与候选训练数据 sha 零重叠；但 SFT diagnosis 36 行、feedback 30 行与 34 题**来源记录**重叠（checker 口径），preference 2 个有效对全部与 34 题来源重叠 → 训练前必须隔离（AUD-020）。
4. **偏好对同父同预算**：冻结版 4 对全部通过 same_parent/same_projection/same_opportunity/same_budget 硬校验（valid=4）；但 `valid_without_eval_overlap=0`——4 对全部与 34 题来源重叠，可训练 0 对（AUD-021）。
5. **开发状态**：R31-P3/P4 34 题已被多轮开发使用，不是独立盲测；报告不得把 34 题成绩写成泛化证明（AUD-016）。

## 7. 数据集审计（冻结快照：summary 15:45:43，数据文件 15:45:07）

> 审计过程中 agent-data 连续重建（15:40/15:44/15:45 多版，SFT 216→234、偏好有效 0→4、自查 pass false→true）；以下为冻结版复核结果。

| 项 | 值 | 审计结论 |
| --- | --- | --- |
| SFT | 234 条（A128/B105/C1；raw_fact 204/curated_label 30；建议可训练 188）；三文件 0 bad JSON、0 重复 id、消息角色 0 错误、必填 `task` 0 缺失 | 结构可用；**46 行与 34 题来源重叠，训练前必须隔离**；`sft_trainable_recommended=188` |
| Preference | 4 对：**严格有效 4**（B-r01/B-r05/C-r04-stop/C-r04-revision 全部通过硬校验）；**valid_without_eval_overlap=0 / valid_with_eval_overlap=4** | 可直接用于训练的严格有效对 = **0**（须先隔离 34 题源） |
| Reward | 49 条（reward_definition 5、counterfactual 4、opportunity_table 2、reproducibility 36、chain 2）；grpo 低方差条件满足 **2**（4.1%） | GRPO 前提仍不满足（样本量远不足） |
| Eval | specialty_34 34 条 sha 34/34；candidates_extra 14（9 独立/5 与 34 题源重叠） | 34 题为开发评估，不可当盲测 |
| 自查 | `temporal_leakage_check.pass=true`（n_errors 0、n_warnings 6；7 项 check 全 true）；`selfcheck.n_errors=0`（n_record_ids 339） | 冻结版自查通过；此前快照 pass=false（167 errors）为收尾过程状态，已在 findings 记录 |
| 口径 | 冻结版 datasets summary：`independent_counter_count=381`（A211/B79/C91）+ `db_fitval_count=59` | 与报告主口径 381 一致；59 仅 DB 双散列下限参考 |
| 使用限制 | `use=dev_candidate_only`、`not_for_formal_training=true` | 符合本轮红线 |

## 8. 未验证 / UNVERIFIED 项

1. **UNVERIFIED：全部历史轮次的锁定终测零访问**。有 99 条 R25+ NEVER_OPEN 记录与 R31-P4 文档支持，但早期轮次（D0–R19）无逐轮 terminal 标志，无法从 DB 单独证明"每一轮都未打开"。
2. **UNVERIFIED：官方平台试运行额度历史消耗**。DB 中 gateway 调用均为历史调用且 R32 期间 0 次；但"历史轮次是否消耗过官方额度"依赖运行时报告，未逐条审计。
3. **UNVERIFIED：Qwen 调用与工业结果的强关联**。700/700 挂在 qexp stub（AUD-004），无法从 DB 直接验证每条调用对应哪次训练/结果；需原始 run 目录二次核验。
4. **UNVERIFIED：数据集最终版**已由 lead 于 15:45:43 冻结（SFT 234/偏好 4/奖励 49）；本报告采用该快照，其余数据集行级细节以 `datasets/summary.json` 与 `audit/datasets_audit.json` 为准。
5. **UNVERIFIED：artifact_sha256 的模型级真实性**。抽样未逐文件重算 checkpoint 内容与你（DB 只存散列声明）；Q3 中 113 个真实单元无实验级 artifact sha。

## 9. 主要风险与建议（按优先级）

1. **P0（交付前）**：统一 381 口径（canonical by_task、datasets summary、报告）；修正协议拆分 150/231；重生成 datasets checks/summary（对最终 JSONL）并隔离 34 题重叠行。
2. **P0（报告口径）**：使用四层口径链（14,451→950→1,143→1,009）；候选写 9,746 行/约 1,017 独立；SwanLab 写 37 强链接；Qwen 写 700/700 stub 限制。
3. **P1（数据修复）**：lineage 粒度拆分（1,011 step 级 / 4 实验级 / 5 孤儿）；候选去重字段化；missing_assets 复核 15 条；补 108 条孤儿 step 归属。
4. **P1（准入）**：Qwen 后训练准入维持 false；需补充 §9 清单（同父同预算真实反事实、B/C 独立合法状态、GRPO 低方差奖励、锁定盲测）。
5. **P2（长期）**：fit_sha/validation_sha 语义在 schema 中显式区分"数据散列"与"模型状态散列"；SwanLab/Qwen 强链接表；file inventory 增加 hash 策略（当前 0 哈希）。

## 10. 复现入口

```powershell
$py = "C:\Users\17138\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
cd D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0
& $py -X utf8 audit\audit_counts.py                 # 主审计（含独立 training.json 扫描；约 3 分钟）
& $py -X utf8 audit\audit_counts.py --reuse-scan    # 复用 scan 缓存（约 60 秒）
& $py -X utf8 audit\datasets_audit.py               # 数据集审计
```

- 关键取数 SQL 见 `scripts/canonical_counts.sql` 与 `audit/audit_counts.py` 内联 SQL；独立训练扫描实现见 `audit/audit_counts.py#independent_training_scan`。
- 本报告所有数字可由 `audit/independent_counts.json`（键名见正文）与 `audit/datasets_audit.json` 复现。
