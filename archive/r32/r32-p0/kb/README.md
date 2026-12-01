# R32-P0 知识库（A/B/C 工业模型 + 公共 Harness）

本目录是 R32-P0 的 **可检索实验知识库**，由 agent-kb 负责。它把 2026-11-11 至 2026-11-24 的
A（气体分类）/ B（轴承 RUL）/ C（发动机 RUL）工业模型实验与公共 Harness 实验，整理为
**每条可追溯、带时序与协议标签的知识条目**，并提供 stdlib-only 的检索接口供 Harness / Qwen 规划层调用。

> 数据范围：`A_SIMULATED`（组委会 A 包本地模拟）。**不是官方隐藏阶段成绩**。
> 旧协议（R19 及以前）与 R20 high-utilization 协议结论分开存放，检索时可强制隔离。

## 1. 文件清单

| 文件 | 作用 |
| --- | --- |
| `r32p0_kb.sqlite` | 知识库（SQLite + FTS5）：`knowledge_items` / `evidence` / `entity_index` / `lineage` / `crosscheck` / `knowledge_fts` |
| `retrieve.py` | 检索接口（stdlib sqlite3），`retrieve(...)` + CLI，含时序/协议/superseded 过滤与 EvidenceRegistry 兼容辅助函数 |
| `build_kb.py` | 构建器：seeds → 校验 → 证据解析 → 实体索引 → FTS → 交叉验证 → `summary.json` |
| `schema.sql` | 知识库 DDL（FTS5 + 索引） |
| `entities.json` | 实体词条目录（模型架构/特征/训练方法/协议/指标/决策模式），用于 `entity_index` |
| `crosscheck_claims.json` | 关键数字交叉验证声明（SQL 只读统一实验库），结果写 `crosscheck` 表 |
| `seeds/task_a.jsonl` | A 气体知识条目（含旧协议与 R20 协议、正/负结果） |
| `seeds/task_b.jsonl` | B 轴承知识条目 |
| `seeds/task_c.jsonl` | C 发动机知识条目 |
| `seeds/harness.jsonl` | 公共 Harness / Qwen 规划 / 门控 / 按需训练 / 评估口径知识条目 |
| `seeds/roadmap.jsonl` | 工业模型研究路线四分类、适用条件与候选优先级（task_scope=common） |
| `model_roadmap.md` | 人工阅读版研究路线（有效/失败/旧协议/未充分验证 + 优先级） |
| `summary.json` | 计数、分布、证据覆盖率、交叉验证与自检结果（含 `crosscheck_failures`，不掩盖失败） |

## 2. Schema

### 2.1 `knowledge_items`（每条知识一行）

| 字段 | 说明 |
| --- | --- |
| `id` | `kb-A-001` / `kb-B-012` / `kb-C-008` / `kb-H-013` / `kb-R-005`（按 task_scope） |
| `category` | `success` / `failure` / `mechanism` / `constraint` / `risk_boundary` / `procedure` / `comparison` |
| `task_scope` | `A` / `B` / `C` / `harness` / `common` |
| `statement` | 中文结论陈述（含可检索关键词；限定条件与不确定性显式写入） |
| `conditions_json` | 生效条件列表（协议/资源/依赖/风险约束） |
| `evidence_refs_json` | 证据链接（`kind/ref/locator/note/independence/resolved/resolution/sha256`） |
| `counter_evidence_json` | 反证/边界证据（可选） |
| `protocol_tag` | `R20_high_utilization` / `pre_R20_legacy` / `protocol_agnostic` |
| `available_at` | 该知识最早可用时间（ISO-8601 含时区）——**时序合法过滤依据**；由该条最晚一份支撑证据的 mtime 推导（`available_at_basis=evidence_mtime_max`），无 mtime 证据时退回 seed 声明值 |
| `valid_from` | 生效时间（= available_at） |
| `available_at_basis` | `evidence_mtime_max` / `seed_declared`（时序依据，审计用） |
| `evidence_available_at_json` | 各证据的可用时间（文件 mtime / 运行目录关键结果文件最大 mtime） |
| `declared_available_at` | seed 中人工声明的可用时间（与证据时间对照，便于审计） |
| `superseded_by` | 被哪条知识取代（NULL=现行有效） |
| `confidence` | 0.0–1.0（事实提取高、推断低） |
| `quality_grade` | `Q3` / `Q2` / `Q1` / `Q0`（见 §5） |
| `tags` / `entities` / `round` | 检索词元、实体、轮次 |
| `evidence_count` / `independent_evidence_count` / `supersedes_count` | 证据计数（独立证据不含 CORRELATED/DUPLICATE） |
| `search_text` | CJK bigram + 拉丁词元预分词列（FTS5 索引内容） |

### 2.2 其余表

- `evidence`：证据链接明细。`kind ∈ {doc, report, run_dir, run_file, artifact, dataset, experiment_uid, qwen_call, swanlab_run, sql, url}`；
  `independence ∈ {INDEPENDENT, DUPLICATE, CORRELATED, UNKNOWN}`；`resolution ∈ {found, missing, pending_db, external, schema_mismatch}`。
  报告与统一实验库对同一实验的引用标 `CORRELATED`，避免把同一证据算两次独立支持。
- `entity_index`：模型架构（MLP/HGB/ExtraTrees/RandomForest/XGBoost/Ridge/kNN/序列）、特征（气体128维/轴承34维/发动机24维/30周期窗/阶次包络）、
  方法（boundary-hard、class weight、label smoothing、校准、历史回放、采样、风险门控、回滚、按需训练、序贯反馈、历史检索、停止决策、Qwen 规划、规则保护、seed 集成）、
  协议（R20/locked_terminal/A_SIMULATED/R31 模式）与指标（Macro-F1/最差批次/RMSE/MAE/NASA/严重高估/设备等权/召回）。
- `lineage`：`supersedes` / `refines` / `contradicts` / `derived_from` / `duplicate`（含 statement 归一化重复检测结果）。
- `crosscheck`：`claims` 中每条 SQL 的 `match/mismatch/pending_db/error` 结果；`mismatch` 同步进入 `summary.json.crosscheck_failures`。

### 2.3 FTS5

`knowledge_fts(item_id UNINDEXED, search_text, tokenize='unicode61')`。
中文按 **CJK bigram** 预分词（`气体分类` → `气体 体分 分类`）后建索引，查询侧同样展开，
因此中文子串、英文缩写（`RMSE`/`HGB`）、数字（`0.754392`）都可检索；查询无命中时退回过滤排序（按置信度/等级），保证接口不失效。

## 3. 检索接口

```python
from kb.retrieve import retrieve, visible, support_for, duplicate_groups, stats

results = retrieve(
    "长寿命 RMSE 设备守卫",     # 中文/关键词；空字符串 = 纯过滤
    task="B",                   # A|B|C|harness|common，None=全部；A/B/C 时默认附带 common
    protocol="R20",             # R20 | legacy | any | 完整标签；None=不过滤但 meta 标注 protocol_mixed
    before="2026-11-24T00:00:00+08:00",  # 时序合法：只返回此前 available_at 的条目
    category="risk_boundary",   # 可选
    min_confidence=0.7,
    limit=10,
)
```

返回字段：知识条目全字段 + `_score`、`_snippet`、`evidence` 列表、`support`
（`n`=独立且已解析证据数、`n_unknown`、`n_total`）、`superseded_by` 标记。
`retrieve(..., return_meta=True)` 返回 `{"results":..., "meta":...}`，`meta` 含
`protocols_present` / `protocol_mixed` / `temporal_filter_applied` / `n_candidates`。

语义要点（与仓库既有 `src/zhixun_engine/adapters/llm/research_evidence.py` 的 `EvidenceRegistry` 对齐）：

- `before`：只返回 `available_at <= before` 的条目（对应 `visible(event_index)`）；
  `before` 可写完整时间戳（必须带时区）或只写 `YYYY-MM-DD`（按“该本地日 23:59:59 前已知”处理，
  便于表达“11-23 结束前已知”）。`available_at` 是按**证据 mtime**回填的（见 §2.1），
  例如 R25 结论的运行产物写于 2026-11-23 02:07–02:51，因此 `--before 2026-11-23T00:00:00+08:00`
  会（正确地）返回空；`--before 2026-11-23` 或 `--before 2026-11-23T03:00:00+08:00` 才返回 R25 结论。
  R31-P4 结论的 available_at 均为 2026-11-24 14:02 之后，`--before 2026-11-24T00:00:00+08:00` 不会返回。
- `protocol`：R20 与旧协议**互斥过滤**；`None` 时返回两者但 `meta.protocol_mixed=true`，调用方必须显式处理，
  不得把两协议数字直接比较。
- `superseded`：默认排除 `superseded_by` 非空条目；`include_superseded=True` 时保留并标注。
- `support_for(item_id)`：独立证据计数，存在 `UNKNOWN` 独立性时返回 `n=None`（不默认投票）。
- `duplicate_groups()`：按 `DUPLICATE/CORRELATED` 来源与 `lineage.duplicate` 分组，避免同一实验被多条目重复计数。
- 去重思路与 `src/zhixun_engine/adapters/experiment/export_offline.py` 的
  “源文件 → 记录 → 指标扁平化 + fingerprint”一致：build 阶段把每条证据规范化为
  `kind/ref/locator/sha256/resolution/mtime`，检索阶段不再二次解释原始目录。

### CLI 示例

```powershell
# 1) 按任务+协议检索
python kb/retrieve.py "历史回放 最差批次" --task A --protocol R20 --limit 5

# 2) 时序合法检索（2026-11-24 之前可用的知识）
python kb/retrieve.py "轴承 长寿命 风险边界" --task B --before 2026-11-24T00:00:00+08:00 --json

# 3) 只要负结果，且置信度 ≥0.8
python kb/retrieve.py "R26 负结果" --category failure --min-confidence 0.8

# 4) 库统计 / 接口自检
python kb/retrieve.py --stats
python kb/retrieve.py --self-check
```

## 4. 更新方法（增量 upsert）

1. 修改/新增 `kb/seeds/*.jsonl`（一行一条；`id` 为唯一键）。
2. 运行 `python kb/build_kb.py`：按 `id` **幂等 upsert**，重建 evidence / entity_index / lineage / FTS；
   已存在的其余条目保留，因此支持“只改一条种子、重跑一次”。
3. 如新增关键数字，把 SQL 写进 `kb/crosscheck_claims.json` 再重跑；`mismatch`/`error` 会进入
   `summary.json.crosscheck_failures` 与 `crosscheck` 表。
4. `python kb/retrieve.py --self-check` 复核 FTS/时序/协议/superseded。
5. 统一实验库重建后（数据增长）重跑 build 即可刷新交叉验证与 `sql` 证据链接（同 id 覆盖，不重复计数）。

**证据必填、不可补造**：每条知识至少 1 条 `evidence_refs`；路径证据在 build 时做存在性、sha256 与
**mtime 可用时间**校验；统一实验库证据在 build 时按 `experiment_uid/qwen_call/call_uid` 解析并标
`pending_db`（库未就绪时）或 `found`。`available_at` 由证据 mtime 自动推导（见 §2.1），
新增/修改条目后重跑 build 即可；若确需固定历史时点，可保留 seed 声明值并写进
`declared_available_at` 供审计，但最终 `available_at` 必须是其证据确实已存在的时间。
单次未复现实验不得写成通用结论（statement 必须写明限定条件）；旧协议结论必须带 `protocol_tag`。

## 5. 质量分级标准

| 等级 | 定义 | 典型来源 |
| --- | --- | --- |
| `Q3` 完整可复核 | 有原始配置/数据散列/训练产物/工业指标/决策-晋升记录，且能被统一库或运行目录重算 | R25–R31 的 final/chain 运行（`summary.json`、`acceptance.json`、`chain-summary.json`） |
| `Q2` 可复核但缺申报 | 核心数字与产物齐全，缺假设/风险/成本之一，或只有报告 + 运行目录之一 | docs 轮次报告 + 对应 run 目录；R18 复算报告 |
| `Q1` 部分可恢复 | 只有摘要/日志/报告，无原始产物或散列 | 早期 D0–D5 部分报告、单一 docs 结论 |
| `Q0` 仅提及 | 只在报告/commit 出现，无本地痕迹 | git commit、口头结论 |

`confidence` 约定：直接可复核事实 0.9–0.95；多证据支撑的工程结论 0.85–0.9；单状态/单种子案例 0.8–0.85；
机制归因/路线判断 0.7–0.8；推断 ≤0.65。Q0/Q1 条目不用于生产决策。

## 6. 自检与交叉验证结果

- `build_kb.py` 自检项：`unique_ids` / `every_item_has_evidence` / `temporal_fields_complete` /
  `protocol_tag_set` / `grades_valid` / `category_valid` / `task_scope_valid` / `seed_validation_problems` /
  `db_crosscheck_ok`（库就绪时要求 `mismatch==0` 且 `match>=10`）/ `fts_probe`；
  `summary.json.temporal` 给出 `cutoff=2026-11-24T00:00:00+08:00` 前/后可用条数与 R31 条目是否全部晚于该时点。
- `retrieve.py --self-check` 额外做 5 项接口级断言：FTS 命中、`before` 早于最早证据返回空、
  R31 条目全部晚于 2026-11-24 零点、`H1-noQwen` 查询在 2026-11-24 前不返回任何 R31 条目、
  R25 消融在 2026-11-23T03:00 之后可见、协议过滤互斥。全部通过才输出 `"pass": true`。
- 交叉验证：`crosscheck_claims.json` 中对 A/B/C/Harness 关键数字的 SQL 声明（R25 A 0.963866、
  R25 C 50.970、R27 A E1f 0.945891、R28 C 47.1582/33.7518/40.7193、R30 B 394.7751 / C 47.1582、
  R31-P4 chain 均值 592.933/571.151/47.557、R31-P4 固定父表 B R1 G0/G1/G2/G3 与 B R5、C R1/C R4、
  B R5 O1 727.797、C R4 O3 47.492、R31-P3 H1 0.877878、34 题基线等），
  结果写入 `crosscheck` 表与 `summary.json.crosscheck`；未对上条目列入 `summary.json.crosscheck_failures`
  （当前为空，45/45 match）。
- 时序依据回填（R32-P0 阶段 B 修复）：`available_at` 不再使用统一报告时间，而是按每条知识
  **最晚一份支撑证据的 mtime** 推导（运行目录取 completed/summary/acceptance/rounds 等关键结果文件的最大 mtime），
  `declared_available_at` 保留人工声明值供审计；`summary.json.availability` 给出按天分布与依据计数。
- 详细计数见 `summary.json`（`n_items` / `by_category` / `by_task` / `by_grade` / `by_protocol` /
  `evidence` / `crosscheck` / `db_facts` / `availability` / `temporal` / `self_check`）。
