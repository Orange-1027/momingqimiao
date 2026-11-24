# T2 覆盖报告：SwanLab / PyTRiO / Qwen 历史资产提取（agent-swan）

- 任务：`task-2`（共享任务板），写入域 `r32-p0/extraction/swanlab_qwen/` + `r32-p0/work/`。
- 生成脚本：`scripts/`（见 §9），全部可重跑；源数据只读，未向 SwanLab 写入任何 run/label，未改
  `D:\zhixun-engine` 任何文件。
- 自检：`selfcheck.json` → **ok=true**（2026-11-24 15:18 生成，详见 §7）。

## 1. 交付物清单

| 文件 | 记录数 | 大小 | 说明 |
|---|---:|---:|---|
| `swanlab_runs.jsonl` | 99 | 539 KB | kind=swanlab_run：2 个项目全部 run 的完整元数据/配置/summary/标签/URL/run_kind/本地链接 |
| `qwen_calls.jsonl` | 700 | 2.4 MB | kind=qwen_call：547 条真实 Gateway 调用 + 153 条本地 mock/dry-run 回执 |
| `qwen_round_records.jsonl` | 557 | 1.4 MB | kind=step：按 SDK 轮/Case 聚合的 Qwen 决策记录（decided_by=qwen 404 / none 153） |
| `eval_items.jsonl` | 34 | 179 KB | kind=eval_item：P3 9 题 + P4 25 题，全部 sha256 校验通过 |
| `dataset_seeds.jsonl` | 60 | 79 KB | kind=dataset_seed：历史 Qwen 后训练/评估/轨迹资产索引（31 条 usable） |
| `missing_assets.jsonl` | 28 | 30 KB | kind=missing_asset：never_saved/overwritten/unknown/external_only，未补造 |
| `summary.json` | — | 4.7 KB | 给 lead 合并用的计数（两项目 run 数、真实调用/失败/token、34 题校验、自检） |
| `selfcheck.json` | — | 6.4 KB | 全量自检（JSONL 合法、唯一 id、字段、sha、对齐、泄漏扫描） |
| `qwen_assets_index.md` | — | — | 历史 Qwen 资料全貌/可用性/隔离红线 |
| `coverage_report.md` | — | — | 本文件 |

辅助：`raw/`（SwanLab API 原始导出、源清点 inventory、构建统计）；`scripts/`（可重跑脚本，含结构探针）。

## 2. SwanLab 覆盖

### 2.1 项目与 run 数（与 API 一致）

| 项目 | API run 数 | 提取 run 数 | 状态分布 |
|---|---:|---:|---|
| `zhixun-momingqimiao-2026/zhixun-engine-pre` | 14 | **14** | RUNNING 1 / FINISHED 13 |
| `zhixun-momingqimiao-2026/zhixun-engine` | 85 | **85** | FINISHED 85 |
| 合计 | 99 | **99** | 唯一 run_id=99、URL=99 |

- 读取方式：`.venv` Python + `from swanlab import Api`，`api.runs_get(project, page=1, size=100, all=True)`
  全量拉取；逐个 run 取 `json()`（profile.config/metadata/labels/state/created/finished/description）+
  `summary()`（全部标量最新值）+ `series()` 的指标 key 列表。**只读**，未调用任何写接口。
- 校验：`raw/swanlab_export_meta.json` 记录 API 返回 run_count=14/85，与 `swanlab_runs.jsonl` 逐项目
  一致（`selfcheck.json.swanlab.project_counts_match_api=true`）。

### 2.2 run_kind 分类（口径见 §8.1）

| run_kind | pre | main | 说明 |
|---|---:|---:|---|
| training | 12 | 22 | 早期 E0/E2/harness 实验、D0-1/2/3、R15、R17、第二次官方试运行、SDK102 离线验收 |
| archive | 0 | 45 | 2026-11-12 历史实验补传（`backfill-summary` / `backfill_kind`），含 d0-4/d1-dn/d2-*/gas-*/mock-chain/qwen-diagnosis 等 |
| summary | 0 | 12 | `evidence-20261117-*` 回顾性训练证据汇总 |
| system | 0 | 5 | `system-system-2026*` R31 系统摘要 run |
| qwen | 0 | 1 | `r17-qwen-evidence-contract-20261119`（qwen_involved 标记另见 `run_kind_secondary`） |
| connectivity-only | 2 | 0 | 2026-11-10 smoke 连通性测试 |
| **合计** | **14** | **85** | |

- 每个 run 另带 `extra.qwen_involved`、`run_kind_secondary`（qwen 相关但主类不是 qwen 的 run 会标
  secondary=qwen）、`tags`（label:* / kind:*）。
- 明确口径：**SwanLab run ≠ 真实工业训练**。`archive`/`summary` 是补传摘要，`system` 是系统日志，
  只有 `training` 可能承载实验质量信息，且仍需结合本地产物判定。

### 2.3 本地实验链接（linked_experiment_uid）

| link_status | 数量 | 说明 |
|---|---:|---|
| local_name_match | 67 | config.experiment_id / run 名命中本地（含竞赛资料区历史归档副本） |
| source_report | 11 | `evidence-*` run 的 `config.source_reports` 命中本地实验报告文件 |
| run_dir_exists | 5 | R31 system run 的 `metadata.swanlab.run_dir` 本地存在 |
| receipt_source_file | 1 | 补传回执的 source_file 本地存在 |
| receipt_only_no_local_path | 4 | 回执有记录但本地无路径（3 条 SDK102 + 1 条训练索引） |
| run_dir_recorded_missing | 2 | run metadata 记录了本地 run_dir，但归档后已缺失（记入 missing_assets） |
| unmatched | 9 | 云端 run 存在、本地无对应痕迹（7 条 r17-*、第二次官方试运行、1 条 smoke），记入 missing_assets |
| 合计已链接 | 90/99 | 每条附 `link_method`/`link_status`/`linked_local_path` 证据 |

## 3. Qwen / PyTRiO 调用覆盖（S1–S5 五类源）

| # | 源族 | 扫描/提取方式 | 记录数 | 真实 gateway / mock |
|---|---|---|---:|---|
| S1 | R31 model-evidence（r31-p2/p3/p4/p12，含 worktree 若存在） | `r31-*/**/model-evidence/calls.jsonl` 逐行 + 同目录 `raw/**/*.json` 原始请求/回执 | **216** | 216 / 0 |
| S2 | R25–R28 Qwen records | `r2[5-8]-qwen/**/records.jsonl`（final、verifier、smoke、4b-vs-27b、dryrun/preflight） | **364** | 214 / 150 |
| S3 | d5 / d5r5 / d5r6 / d5r7 / llm-harness-ablation 调用账本 | `**/decisions/qwen_calls.jsonl` + 同目录 `*-qwen-proposal.json` 取解析决策 | **43** | 40 / 3（含 3 STUB） |
| S4 | R17 Qwen 预算矩阵 | `r17.../qwen/evidence/call-ledger-qwen.jsonl` + `evidence/calls/**/*.json` | **30** | 30 / 0 |
| S5 | provider audit 兜底（D4/D5R6/D5R7/R17-forward/R18/R19/R23/R31-p11） | `**/native_provider_audit.jsonl`（排除已被 S1/S3/S4 覆盖的目录） | **47** | 47 / 0 |
| | **合计** | | **700** | **547 / 153** |

- 真实调用按 `endpoint_kind=gateway` 计：成功 500、超时 30、错误 17 → **失败 47 条全部保留**。
- `local_mock` 153 条 = R25/R26/R28 dry-run 150 条（`qwen=null`，无请求）+ R14 的 3 条 STUB 本地桩。
- 每条调用重算/保留双哈希：
  - request：`request_sha256` 用 `json.dumps(messages, sort_keys=True, ensure_ascii=False,
    separators=(',',':'))` 重算；有记录值可比的 **246 条全部一致**（R31 216 + R17 30）。
  - response：`response_sha256` 对 response_text 重算；有记录值可比的 **438 条全部一致、0 不一致**
    （R31 216 + R17 30 + R25–R28 192）。
  - 仅有 recorded hash、原始文本未保留的调用（audit-only / 部分 d5）明确标
    `request_sha_source="recorded_prompt_sha256"` 或 `not_available_sanitized_only`，不伪造"已重算"。
- 解析决策：R31/R17 从回执 JSON 解析（action/candidates/hypothesis 等）；R25–R28 解析 4 字段解释 +
  复制机器决策（`decision_authority` 标注"仅解释"）；d5/harness 取同目录 proposal 的 `proposal` 字段。

### 3.1 轮次聚合 `qwen_round_records.jsonl`

- 557 条 step（decided_by=qwen 404 / none 153），覆盖 **D4、D5、D5R5、D5R6、D5R7、R14、R17、R18、
  R19、R23、R25、R26、R27、R28、R31-P12/P2/P3/P4**。
- 每组含：`input_state`（调用数/模型/evidence_class）、`action.decisions`、`gate.status`、
  `cost`（calls/tokens/latency）、`timestamp`、`extra.aggregated_call_ids`（回连 qwen_calls 记录）。
- mock/dry-run 组 `decided_by=none`，`extra.note` 明确"未发出模型请求"，不与真实决策混算。

### 3.2 交叉对账（`selfcheck.json.reconciliation`）

| 对账项 | 源侧 | 提取侧 | 结果 |
|---|---:|---:|---|
| R31 `calls.jsonl` 行数 | 216 | 216 | ✅ |
| R17 ledger 行数 | 30 | 30 | ✅ |
| R25 `final` manifest calls | 30 | 30 | ✅ |
| R25 `final` manifest total_tokens | 43,569 | 43,569 | ✅ |

## 4. 专项评估 34 题（`eval_items.jsonl`）

- 来源：`outputs/experiments/r31-p4/specialty-eval.json`（`p3_items` 9 + `bc_items` 25），
  P3 原始副本 `r31-p3/specialty-eval.jsonl`（9 行，逐项 sha256/record 与 r31-p4 P3 完全一致）。
- 校验（`selfcheck.json.eval_items`）：
  - P3：9/9 题 `sha256` 与 `record` 文件字节哈希一致；
  - P4：25/25 题 `source_sha256` 与 `source` 文件一致；25 题内嵌 `raw[]` 共 **40 个原始调用证据文件
    sha256 全部一致**（40/40）；
  - 总数 **34 = 9 + 25**，`all_sha_ok=true`。
- 字段：`item_uid, ability, question, rubric, record_ref, sha256, source_stage, use, overlap_flags`
  + `extra`（provenance/partition/partition_key/original_state/raw_evidence/error_codes 等）。
  P4 schema 无独立 question 字段，`question` 取原 `check` 字段并在 `extra.question_source` 说明。
- 重叠审计：34 题全部落在 **development_evaluation** 开发分区；训练候选投影清单
  （`r31-p2-acceptance/projection-*/train.jsonl`、`r31-p4/projections/**/train.jsonl`）已枚举并写入
  P4 记录的 `extra.train_projection_files/sha256`，`train_source_overlap=false`；锁定终测按协议排除
  （`overlap_flags` 含 `locked_terminal_excluded`）。**注意**：这是路径/分区分层检查，逐行 disjointness
  需数据集 agent 在建集时再做行级校验。

## 5. 历史后训练资产索引（`dataset_seeds.jsonl`）

- 60 条 seed（31 条 usable）：SFT 15、raw 42、eval 3；覆盖 R14/R17/R25–R28/R31-P2/P3/P4/P12/D5/D5R5。
- 主要 usable 资产：
  - R25–R28 正式解释记录 6 组 ×30 条（27B 四组 + 4B 两变体）；
  - R31 model-evidence 原始调用 216 条（按 16 个子族目录索引，含 18 条失败回执）；
  - R17 预算矩阵 30 条；r31-p4 audited-trajectories 127 条；
  - 工业训练投影：r31-p4 `B` 43,521 行 / `C` 1,211,271 行，r31-p2 projection-03/04/05 各
    1,940/1,940/2,070 行；34 题评估集 + P3 9 题副本。
- 每条带 `path/n_samples/format/schema_notes/leakage_notes/usable/sha256`；不可用资产（mock 记录、
  交付包重复副本、文档）`usable=false` 并说明原因。

## 6. 缺失资产（`missing_assets.jsonl`，28 条，不补造）

| 原因 | 数量 | 内容 |
|---|---:|---|
| never_saved | 16 | R6–R13 逐调用 Qwen 回执 8 条；audit-only 轮次（D4/D5R6/D5R7/R17/R18/R19/R23）响应文本 7 条；R25/R26/R28 dry-run 空壳说明 1 条 |
| unknown | 9 | 云端 run 存在但本地无源痕迹（7 条 r17-*、第二次官方试运行、1 条 smoke） |
| overwritten | 2 | pre 项目 run metadata 记录的本地 swanlog 目录在归档清理后缺失 |
| external_only | 1 | d4-qwen mock-chain 按设计无真实模型回执 |

## 7. 自检结果（`selfcheck.json`）

| 检查项 | 结果 |
|---|---|
| 6 个 JSONL 全部可解析 | ✅（0 parse error；行数 99/700/557/34/60/28） |
| `record_id` 全局唯一 | ✅（每个文件 unique=行数，0 重复） |
| 公共字段齐全（record_id/kind/source_system/round/round_index/task/source_refs/derivation/derived_at/confidence/extra） | ✅（0 缺失） |
| `kind` 与文件契约一致 | ✅（0 不符） |
| `source_refs` 非空 | ✅（0 空） |
| SwanLab run 数 = API 数（14/85） | ✅ |
| SwanLab run_id 唯一、99/99 带 URL | ✅ |
| request sha 校验（有记录值者） | ✅ 246/246 |
| response sha 校验（有记录值者） | ✅ 438/438，mismatch 0 |
| 34 题 + 40 个 P4 原始证据 sha | ✅ 全部一致 |
| 凭证泄漏扫描（Bearer/api-key/Authorization/sk-/.netrc/SwanLab token） | ✅ 0 命中 |
| 整体 | **ok=true** |

## 8. 口径说明（合并入库时请沿用）

1. **run_kind**：`training` 实验型 run；`summary` 回顾性汇总（`evidence-*`、retrospective_summary）；
   `archive` 历史补传摘要（backfill）；`system` 系统摘要日志；`qwen` Qwen 证据 run；
   `connectivity-only` 连通性 smoke。`qwen_involved`/`run_kind_secondary` 标记交叉属性。
2. **真实 Qwen 调用**：`endpoint_kind=gateway`；mock/dry-run/STUB 记 `local_mock` 且不计入真实调用与
   token 统计。失败回执（timeout/error）保留并计入真实调用。
3. **identity_claims**：同模型+同 request+同 response 文本的多次物理调用（确定性重采样/验证重跑）
   不并条，但写 `extra.identity_claims`（group_id/group_size）；等价证据数按唯一组（412）计。
4. **token 归因**：d5/harness 账本 usage 为 run 级累计，已按记录顺序取增量；其余为单调用口径。
5. **时间**：`derived_at` 为提取时间；SwanLab 时间保留 API 原值（UTC ISO）；audit 的 `at_epoch`
   转本地 ISO 存 `extra.at`。
6. **不重复计数**：R25 `final-verifier-v1-27of30` 与 `final` 为同一 prompt 的两次物理调用（延迟不同、
   文本/token 相同），保留两条但归属 `run_role=superseded_failure_trace`；交付包中的
   `qwen-records-30.jsonl` 副本标注 duplicate、usable=false。

## 9. 复现命令

```powershell
$py = "D:\zhixun-engine\.venv\Scripts\python.exe"
$base = "D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen"
# 1) SwanLab 只读全量导出（含 series 指标 key）
& $py "$base\scripts\export_swanlab.py"
& $py "$base\scripts\enrich_swanlab_series.py"
& $py "$base\scripts\build_swanlab_runs.py"
# 2) Qwen/PyTRiO 调用 + 轮次 + 34 题 + 资产索引
& $py "$base\scripts\scan_qwen_sources.py"      # 源清点（raw/qwen_source_inventory.json）
& $py "$base\scripts\probe_qwen_sources.py"     # 结构探针（raw/qwen_probe_targeted.json）
& $py "$base\scripts\build_qwen_assets.py"
# 3) 缺失资产 + 自检 + summary
& $py "$base\scripts\build_missing_assets.py"
& $py "$base\scripts\qa_selfcheck.py"
```

## 10. 已知限制 / 风险

1. 58 条 audit-only 调用没有 model 字段与 response 文本（provider audit 只记 token/latency/status），
   已在 missing_assets 标注 never_saved；不要将其视为可训练样本。
2. R14 的 32 条真实 gateway 调用中 17 条失败（provider timeout/unavailable），且证据为 A_SIMULATED
   模拟数据，训练价值有限。
3. `r31-p2-*` / `r31-p4` 的 model-evidence 与工业训练投影同属 A_SIMULATED 开发域；训练/评估互斥需
   数据集 agent 做行级校验（本报告只做到路径/分区分层检查）。
4. SwanLab 的 45 条 archive run 是 2026-11-12 补传摘要（`backfill-summary`），不能当作运行时刻的一手
   指标；其 summary 值来自历史报告/产物。
5. 9 条云端 run 本地无痕迹（r17 系列等），其数值只能引报告，不可声称本地可复现。
6. 本轮未调用任何 SwanLab 写接口、未新建 run、未消耗官方试运行额度；未打开锁定终测。
