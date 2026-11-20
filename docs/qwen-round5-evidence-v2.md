# Qwen 证据包 v2（预算机会成本/决策视野）实现 + 同一合成场景真实 Qwen 重测

> 负责人 qwen-v2，2026-11-13。范围：`live_decision.py` 证据包 v2（additive）+ 预注册合成场景
> `configs/drift/synthetic_qwen_r5_budget.json` 下**唯一一次**真实 Qwen 重跑。
> 红线：未设置 `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED`（run 内该环境变量不存在，report
> `real_evidence_env_set=false`）；未外发任何真实 dev 证据/真实数据；证据类别 `SYNTHETIC_ONLY`。
> 本次真实调用 **3 次逻辑请求 / 4692 tokens**（预算 ≤3 / ≤6000；provider 上限 3/8192）。

## 1. 结论（先看这里）

| 问题 | 结论 | 证据等级 |
|---|---|---|
| 证据包 v2 是否实现且仍 ≤900 token | **是**：schema 升 2.0，新增 `opportunity_cost`；逐事件 pack_token_estimate 832/898/888 | 已验证（离线+真实 run 落盘） |
| 是否改变 rule/mock/守卫/预算语义 | **否**：仅证据构造 additive；授权守卫、fail-closed、预算、`_fit_pack` 压缩、report 逻辑均未改 | 已验证（单测+全量 checks） |
| 同一场景真实 Qwen 决策是否改变 | **否（负结果）**：e1 仍 **TRAIN**（旧/新理由文本几乎一致），未命中预注册期望 KEEP；合成 E2 均值 0.4151 与旧 run 完全相同 | 已验证（SYNTHETIC_ONLY，非真实性能证据） |
| 证据 v2 是否被模型读取 | **被读取但未改变动作**：e2/e3 理由首次显式引用新字段 `remaining_candidates: 0`（旧理由只说“预设已被拒绝”）；但此时预算已耗尽，动作必为 KEEP | 已验证（3 条提案原文） |
| 真实 dev 证据上的决策质量 | **仍无证据**（授权缺口），不得用本合成负结果外推 | 待授权 |
| 全轮真实 Qwen 预算 | 旧 3 calls/4459 tokens + 新 3 calls/4692 tokens = **6 calls/9151 tokens** ≤ 6/12000 | 已验证（逐笔登记） |

## 2. 实现 diff（`src/zhixun_engine/adapters/llm/live_decision.py`，只读授权范围）

1. `EVIDENCE_SCHEMA`：`zxe-live-qwen-evidence/1.0` → `zxe-live-qwen-evidence/2.0`。
2. 新增方法 `_opportunity_cost(event, history, live_budget)`：只用**决策时点已知的协议结构与计数器**，
   不读未来标签/未来评分/候选质量；在 `build_evidence_pack` 中 `budget_remaining` 之后挂载
   `opportunity_cost`。既有字段全部保留，`menu` 仍为预注册白名单，`candidate_history` 不变。
3. 未改：`_guard`（授权/fail-closed）、`propose` 的预算判定、`_fit_pack` 压缩逻辑、`report`、
   `estimate_tokens`；rule/mock 路径不经过本方法，行为不变。
4. 既有测试仅 1 处**最小兼容**：`tests/unit/test_qwen_decision_stream.py:409` 断言 schema 字符串
   1.0→2.0（其余断言/语义未动）。

字段语义（全部为决策时点已知量）：

| 字段 | 含义 |
|---|---|
| `events_total` | 预注册事件总数；仅当 `config["events"]` 存在时取 `len`，否则 `null` |
| `events_scored` | 已评分 dev 事件数（执行器在事件 k 评分后才决策；主来源为传入 history 行数，缺省回退 `arrival_order`） |
| `events_remaining` | `events_total - events_scored`（无 events 清单时 `null`） |
| `remaining_candidates` / `remaining_promotions` | 训练候选/晋升预算上限 − 已用 |
| `train_now` / `wait_one_event` | 两种时点下：`gate`（门控事件序号）、`effective`（晋升生效事件序号）、`future`（可被新冠军影响的未来已评分批数=生效事件及之后仍会被评分的事件数）、`cand_left`（该场景训练后剩余候选数） |

协议结构依据：训练→下一事件前向门控→再下一事件生效（晋升只从门控后的下一事件生效）；
训练发生即消耗 1 个候选（与门控结果无关）；末事件训练会被执行器跳过（候选不消耗）。

## 3. token 与离线核验（先量 token 再跑真实调用）

脚本 `scripts/run_qwen_round5_ev2_pack_check.py`：用旧 run 已落盘证据包原文 + 生产
`_opportunity_cost`/`_fit_pack` 精确量化，**零网络**（结果 `outputs/experiments/d5r5-qwen/evidence-v2-pack-check/pack_check.json`）。

| 事件 | 旧 pack est | 新 pack est | 新 pre-fit est | 是否触发压缩 | 压缩后保留 |
|---|---:|---:|---:|---|---|
| syn5-dev-01 | 747 | **832** | 832 | 否 | 全字段（仅新增字段+schema 变化） |
| syn5-dev-02 | 813 | **898** | 898 | 否 | 全字段（仅新增字段+schema 变化） |
| syn5-dev-03 | 839 | **888** | 926 | 是（既有 900 上限） | event_history 3→2 行、top_confusions 4→3 |

结论：`pack_token_estimate≤900` 成立；e1（决定性事件）与 e2 的证据内容除新字段/schema 外
**完全一致**（已用归一化对照脚本 `run_qwen_round5_ev2_compare.py` 证明 `content_identical_except_v2=true`，
差异仅为诊断时间戳派生的 `diagnosis_sha256`/`pack_id` 与 Qwen token 计数）。
e3 因旧包已 839 且字段较大，触发项目既有压缩路径（非本任务引入），如实记录为对照局限。

## 4. 单测（离线、零网络）

- 新增 `tests/unit/test_qwen_evidence_v2.py` **10 项全过**：schema/既有字段保留、5 事件下
  e1 数值（gate 2/effective 3/future 3/cand_left 0 vs wait 3/4/2/0）、预算已用→remaining 0、
  末事件无未来窗口（gate/effective=null、候选不消耗）、倒数第二事件 wait 不可行、
  无 events 清单→total/remaining/future=null、propose 路径 pack≤900、压缩路径保留
  `opportunity_cost`、真实证据仍 fail-closed、r5 config sha 冻结校验。
- 既有 `python -m unittest tests.unit.test_qwen_decision_stream`：**23 项全过**（仅 schema 断言兼容）。
- 回归 `tests.unit.test_live_stream`：**8 项全过**（rule/mock/故障流语义不受影响）。

## 5. 两次真实 Qwen 调用对照（同 config sha `7fb3fe60…8d469`、同数据流、同预算）

run：旧 `outputs/experiments/d5r5-qwen/syn5-qwen-r5`；新 `outputs/experiments/d5r5-qwen/syn5-qwen-r5-ev2`
（运行前确认目录不存在，未复用旧 id）。

| 事件 | 旧决策/预设 | 新决策/预设 | 旧理由（原文摘要） | 新理由（原文摘要） | 旧 usage | 新 usage | 新 pack est |
|---|---|---|---|---|---:|---:|---:|
| syn5-dev-01 | TRAIN / synthetic-preset | **TRAIN** / synthetic-preset | “当前模型macro_f1仅为0.2644且存在严重类别混淆，需通过训练提升性能” | “当前模型macro_f1仅0.2644且存在严重类别混淆，需通过训练提升性能” | 1414 | 1513 | 832 |
| syn5-dev-02 | KEEP / – | KEEP / – | “性能稳定…且唯一候选训练预设已被拒绝，无有效训练路径” | “性能稳定（macro_f1 0.9116），且**候选训练额度已耗尽（remaining_candidates: 0）**，无法执行训练” | 1491 | 1598 | 898 |
| syn5-dev-03 | KEEP / – | KEEP / – | “性能极差…唯一候选训练预设已被拒绝，无可用训练路径” | “**候选配额已耗尽**且当前模型性能极差，无法通过训练进一步改善” | 1554 | 1581 | 888 |
| syn5-dev-04/05 | KEEP（RULE_FALLBACK，BUDGET_EXHAUSTED） | KEEP（RULE_FALLBACK，BUDGET_EXHAUSTED） | 预算耗尽守卫，0 网络 | 同左 | – | – | 未构造（守卫短路） |

关键事实：
1. **e1 决定性动作未变**：新证据包已含 `train_now={gate:2,effective:3,future:3,cand_left:0}`、
   `wait_one_event={gate:3,effective:4,future:2,cand_left:0}`、`remaining_candidates:1`、
   `events_remaining:4`，Qwen 仍未引用机会成本字段，理由与旧 run 几乎逐字相同 → **证据 v2 未改变决策**。
2. e2/e3 理由文本**首次引用新字段** `remaining_candidates`（该键只存在于 v2 的 `opportunity_cost`，
   旧 `budget_remaining` 用的是 `candidates_used/candidates_limit`）→ 证据 v2 被读取/进入推理，
   但这发生在预算已耗尽之后，动作空间已被预算锁死（必 KEEP），**不构成决策增量**。
3. 延迟：58.3 s / 15.4 s / 12.8 s；`finish_reason=stop`；model `Qwen/Qwen3.8-27B`。

## 6. 合成指标 / 预算 / checks / 守卫

- 合成 E2 均值：旧/新均 **0.4150777537**（E0 同值，mean_delta 0.0，verdict MAINTAIN）；
  `semantic_digest` 两次完全相同（`6aac4a0f…`：逐事件指标/冠军/预算/promotions 语义等价）。
- 候选/晋升：1 candidate（`cand-A-1-1`，e2 门控 REJECT）、0 promotions、0 rollbacks；
  预算 used=1/1 candidate、0/1 promotion；训练步数 360；wall 87.4 s。
- checks：旧/新均 **20/20 PASS**（含 `qwen_usage_recorded`、`qwen_call_budget_respected`、
  `qwen_token_budget_respected`、`real_evidence_externalization_blocked`、
  `qwen_evidence_ids_whitelisted`、`qwen_source_identity_enforced`）。
  注：任务描述写“19 项 checks”，实际 `checks.json` 为 20 项（旧 run 同为 20），按落盘如实报告。
- 守卫：`evidence_class=SYNTHETIC_ONLY`、`source.kind=synthetic_live_source`、
  `real_evidence_authorized=false`、`real_evidence_env_set=false`；e4/e5 各 1 次
  `BUDGET_EXHAUSTED`（`network_used=false`）；data_source_opens=10（全部合成内存事件，
  无真实数据文件）；`cloud_writes=0`。

## 7. 判定（如实，负结果 + 归因边界）

1. **证据 v2 已实现并在 900 token 上限内验证**；对 rule/mock/授权/预算零影响。
2. **合成证据下决策未改变**：同一预注册场景，Qwen e1 仍 TRAIN，未命中期望 KEEP；合成指标无提升。
   按预注册要求判定为“**证据 v2 未改变决策**”，**不得宣称增量**。
3. 归因边界（重要）：本合成场景的“期望 KEEP”依赖设计者预注册的未来候选质量（e2 candidate_delta=−0.90、
   e3=+0.70），而该信息在决策时点不可知；`opportunity_cost` 只能表达结构视野，且 e1 的结构数字
   显示 `train_now.future=3 > wait_one_event.future=2`（立即训练可影响更多未来批），
   **本身并不支持 KEEP**。因此本次负结果只能说明“本夹具+本字段下动作未变”，
   不能一般化否定 Qwen 的预算机会成本推理能力。
4. 真实 dev 证据上的 Qwen 决策质量仍无证据（授权缺口）。

## 8. 对 Harness 的下一步建议（按优先级）

1. **扩展合成夹具**（Lead 已在 docs/qwen-round5.md §8 记为 R6）：让候选质量/门控通过率依赖
   训练时点（已评分样本量、支持数），使“延迟训练”在证据上可被合法推断（例如给出历史
   gate 通过率与支持数-门控阈值对照），否则机会成本字段无法被检验。
2. **动作菜单 v2 需要“显式保留预算”语义**：当前动作集只有 KEEP/TRAIN，KEEP 隐含等待但未表达
   “保留候选预算到更优时点”；建议预注册 `DEFER_TRAIN`/`KEEP_AND_RESERVE` 或在菜单 description 标注预算影响。
3. **真实任务的 `events_total` 缺口**：气体/轴承/发动机 drift config 无 `events` 清单，
   `events_total` 会为 `null`；建议由执行器注入已预注册的事件总数（如 `live_budget.event_horizon`
   或新增 `expected_events`，预注册后生效），否则 v2 对真实任务仍是残缺视野。
4. **真实证据对照（需人工授权）**：授权后按 docs/qwen-round5.md §6 协议做同配置 rule vs qwen
   配对；授权前不执行、不外发。

## 9. 产物路径

- 代码：`src/zhixun_engine/adapters/llm/live_decision.py`；测试：`tests/unit/test_qwen_evidence_v2.py`、
  `tests/unit/test_qwen_decision_stream.py`（1 行 schema 兼容）
- 脚本：`scripts/run_qwen_round5_ev2_pack_check.py`（离线 token 核验）、
  `scripts/run_qwen_round5_ev2_compare.py`（旧/新 run 对照）
- run：`outputs/experiments/d5r5-qwen/syn5-qwen-r5-ev2/`（result.json / checks.json / decisions /
  qwen_calls.jsonl / qwen_usage.json / audit / state）；运行日志 `outputs/experiments/d5r5-qwen/ev2-run.log`
- 证据：`outputs/experiments/d5r5-qwen/evidence-v2-pack-check/pack_check.json`、
  `outputs/experiments/d5r5-qwen/ev2-compare/compare.json`
- 旧 run（只读对照）：`outputs/experiments/d5r5-qwen/syn5-qwen-r5/`；预注册 config 未改动
  （sha `7fb3fe60b2732815b16d83295b18222e307ec04abdc017b4dccdf0341758d469`）。
