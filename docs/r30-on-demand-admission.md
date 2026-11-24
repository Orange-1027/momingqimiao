# R30 按需训练准入报告

截至 2026-11-24。范围是**本地与打包**：A/B/C 各十轮在仓库本地模拟宿主上按 2 核 / 4 GiB 复验，另跑开关关闭对照；不消耗官方试运行次数，平台提交由队长确认。运行事实以本报告引用的机器可读记录为准。

## 1. 结论

| 项 | 结果 |
|---|---|
| 代码版本 | `48ff95d` + 本轮改动（新增 `platform_sdk/on_demand.py`、`Dockerfile.r30`、`deploy/build_r30.py`、`deploy/run_r30_acceptance.py`、`tests/unit/test_r30_on_demand.py`；改 `contest_submission.py`、`offline_smoke.py` 回执观测、交付身份与文档；含“上一轮训练中止／异常回退必须重新训练”的边界修复） |
| 策略开关 | `CONTEST_ON_DEMAND`，代码默认关闭；R30 候选镜像设 `1`，`0` 恢复固定训练 |
| 候选镜像 | `zhixun-r30-sdk:trial-on-demand-20261124` / `sha256:10e0a29d9b4f21801f68f547adabddf54eb80ee51ef8d1198497c4579d5d15ba` |
| 开关关闭对照镜像 | `zhixun-r30-sdk:trial-on-demand-off-20261124` / `sha256:8dc68e8e0135d4cdb565f2cb9b17f3faa0a249e4286d709fc41777f8ebabae5d` |
| 官方 SDK | `describe` 返回 `sdk_version":"1.0.4"`（镜像内 `contest_harness` 1.0.4） |
| 十轮验收 | **PASS**：3 个任务 × 开/关两条链，共 60 回合，逐轮与固定对照一致 |
| 触发条件用例 | **PASS**：36 项确定性用例（含新增数据、刚晋升、配方变化、评估退步、上轮中止或异常回退） |
| 单元/回归 | `tests/unit` 共 917 项（`.venv` Python 3.11.9）：910 通过、6 跳过、1 项失败（R3 冻结清单陈旧，`HEAD` 已存在，见 §9）；平台相关 342 项全通过 |
| 交付身份 | `delivery-identity.py --check` OK / drift 0，40 个 runtime 源文件；本轮清单 sha256 `92b8fe53b8b0bc09d5ea38f036df9a97ba7cf2c213c316d8566a1c8a372a5b1c`（HEAD=`48ff95d`，清单按约定保持未提交） |
| 机器可读记录 | [deploy/r30-acceptance.json](../deploy/r30-acceptance.json) · [deploy/r30-candidate-build.json](../deploy/r30-candidate-build.json) · [outputs/experiments/r30-on-demand-20261124/](../outputs/experiments/r30-on-demand-20261124/) |

## 2. 合入了什么

R29 的三套实验镜像各自打了 `contest_submission.py` 补丁。本轮把三套逻辑合并成一个正式开关，复用仓库既有机制而不是另起一套：

- **父模型复评**：复用 `observe_drift`／`training_strategy.public_evidence` 的当轮公开验证投影与快照，A 另取 `baselines.train.classification_detail` 的六类明细，B/C 另按门控规则补算严重高估率。
- **是否训练**：新模块 [on_demand.py](../platform_sdk/on_demand.py) 只读“本提交已确认的决策记录 + 本轮实测证据”，纯函数返回 `TRAIN`／`WAIT` 与原因，不看轮次号。
- **保留父模型**：直接调用既有 `finish_wait`（保留父产物、上传状态、写 `decision.json`），并在 `finish` 的 `model_call_ids` 中引用本轮的模型调用回执（本地为仓库模拟宿主返回）。
- **继承校验**：直接使用既有 `lineage.verify_inheritance` 结果（`MATCH` 且优化器摘要已核验）作为跳过前提。
- **门控不变**：候选评分、确定性守卫、分层风险门控、回滚、选模调用与 `model_call_ids` 契约全部未改。

开关注入每轮 `round_policy`（`on_demand`／`on_demand_source`／`on_demand_raw` 与 `on_demand_policy`），另记 `on_demand_plan`（是否适用及原因）与 `on_demand_assessment`（动作、原因、参考轮次与参考指标、父产物文件指纹、配方指纹、父模型本轮实测指标与类别明细）。

### 2.1 两族策略

| 任务 | 策略 | 跳过（WAIT）条件 |
|---|---|---|
| A、B | `prior_normal_rejection` | 最近一次产生候选的训练：父产物文件与检查点摘要一致、FIT 投影一致、验证投影一致、有效配方一致；该候选被确定性门控按**实测性能**正常拒绝；其后各轮都是本策略自己做出的干净 WAIT；当前父模型指标（A 另含六类召回与 support）没有退步；无漂移信号 |
| C | `stable_parent` | 上一轮选中的就是当前父模型；训练集、验证集投影与配方都与本轮相同；父模型自身已测指标没有退步；无漂移信号 |

配方指纹含：R25 臂与冻结选项、`final_validation_only`、gas 配方、R25 模式、步长预设、历史模式、R27 模式／是否启用辅助模型／家族／融合空间。B 的配方因此包含“辅助模型是否启用”，R2 这种“数据相同、换了父模型还能提分”的回合不会被误跳过。

“正常拒绝”只认 `public_guard_rejected`、`gas_performance_risk`、`regression_performance_risk`、`per_device_degradation`（按任务映射，兼容历史 `gas_key_class_risk`）；`*_evidence_insufficient`、`gate_legality_failed` 一律按“证据不足”处理并重新训练。辅助模型的“配方已验证”证据取自本链最近一次真正训练的回合（WAIT 轮不产生 `r27` 记录）。

A 的配方回退不构成风险：`hist_limited → quota_mild` 的回退是 FIT 投影字节的纯函数，FIT 摘要已在指纹内，因此“同一配方指纹”必然对应同一实际回退结果。

### 2.2 “干净 WAIT”按过程判定

“保留父模型”不等于“可以继续跳过”。训练中止（`experiment.training_action=TRAIN_ABORTED` 或带 `training_attempt`）、历史回放降级等安全回退、评估不可用等异常回退，结果上同样保留父模型，但都不能证明“再训练一次没有价值”。因此干净 WAIT 必须是**本策略自己**做出的 WAIT：

- 决策记录里 `on_demand.action == "WAIT"`（本策略的判定，而不是安全兜底）；
- `wait_no_candidate` 为真、无候选、未选中别的产物；
- `experiment.training_action == "WAIT"` 且没有 `training_attempt`；
- 父检查点摘要等于当前父产物。

A/B 参考拒绝之后的每一轮、以及 C 用来复用的上一轮，都必须满足这套条件；否则本轮记为 `previous_round_training_aborted`（有中止记录）或 `previous_round_not_clean_wait`（其他异常回退）并重新训练。C 的“上一轮训练并保留父模型”仍属正常回合，不算异常。

### 2.3 适用边界

`CONTEST_ON_DEMAND` 只作用于 `CONTEST_TRAINING_POLICY=legacy`、`CONTEST_R25_MODE=fixed`、使用冻结默认臂、且本轮没有历史回放的回合。Qwen 分析、R25 `rule`、注入实验臂、`CONTEST_GAS_HISTORY=state` 都不受影响（`on_demand_plan` 会记录不适用原因）。

## 3. 验收方法与判据

- 同一候选镜像、同一批完整本地数据（与 R29 对照完全相同）：A 用 `outputs/experiments/r29-a-on-demand-20261124/input/round-*`，B 用 `r29-b-on-demand-20261124/verified-inputs.json`，C 用公开包 R1–R3 与 `r29-c-full-replay-20261124/input/round-04..10`；每个文件按 R29 记录的 SHA-256 复核。
- 每轮容器限额 2 核 / 4 GiB（`round_worker_resources_at_finish` 断言 `cpu_quota_cores=2`、`memory_limit_bytes=4 GiB`）。
- 对照是 R29 记录的三条固定训练链：[A](../outputs/experiments/r29-a-on-demand-20261124/fixed-summary.json)、[B](../outputs/experiments/r29-b-on-demand-20261124/fixed-summary.json)、[C](../outputs/experiments/r29-c-full-replay-20261124/summary.json)（镜像均为 `cb622beb…`）。
- 逐轮核对：跳过轮次、晋升、父产物与状态交接、最终模型文件、公开指标（A 另含六类明细）、训练轮的候选文件、fit 选项、门控原因与失败检查、谱系链。
- “跳过轮次”既对照交接表，也由固定对照的已测轮次独立推导（A/B：同一父模型、同一投影、同一配方、同一拒绝原因、同一候选检查点摘要；C：相邻两轮投影相同），两者必须一致。
- WAIT 轮另核对：本轮恰好一次模型调用、`max_tokens<=32`、`temperature=0`、关闭思考、无 `response_format`，`finish` 的 `model_call_ids` 等于宿主本轮返回的调用号。

## 4. 十轮验收结果

| 任务 | 跳过轮次 | 晋升轮次 | 最终公开指标 | 最终模型文件（前 8 位） | 开（秒） | 关（秒） |
|---|---|---|---|---|---:|---:|
| A | 2、4 | 6、7、8、9、10 | macro_f1=0.949609，macro_f1_fixed6=0.949609，accuracy=0.962425 | checkpoint.npz `48ba8fed` | 66.71 | 72.92 |
| B | 4、7、9、10 | 1、2、5 | rmse=394.775100，mae=314.082896，severe_overestimate_rate=0.021412 | checkpoint.npz `91b00ac4`、aux_r28_bearing.npz `837df8e1`、aux_r28_bearing.json `92ac5e70` | 69.35 | 110.37 |
| C | 2、3 | 1、4、5、6 | rmse=47.158175，mae=33.751847，nasa_score=1.9176e9，severe_overestimate_rate=0.125209 | checkpoint.npz `0e97eda2`、aux_r28_hgb.joblib `14b6112b`、aux_r28_hgb.json `7e8b7dc6` | 247.58 | 279.01 |

最终模型文件与 R29 实验记录**逐字节一致**：A `48ba8fed…`、B `91b00ac4…`+`837df8e1…`+`92ac5e70…`、C `0e97eda2…`+`14b6112b…`+`7e8b7dc6…`；最终公开指标也与 R29 记录相同。

### 4.1 逐轮触发原因（开链，全部由数据与记录判断）

| 任务 | 轮次 → 动作（原因） |
|---|---|
| A | 1→TRAIN(first_round)，2→**WAIT**(stable_parent_prior_normal_rejection)，3→TRAIN(training_projection_changed)，4→**WAIT**，5→TRAIN、6→TRAIN(training_projection_changed)，7–10→TRAIN(no_prior_normal_rejection) |
| B | 1→TRAIN(first_round)，2–3→TRAIN(no_prior_normal_rejection)，4→**WAIT**，5→TRAIN(training_projection_changed)，6→TRAIN(no_prior_normal_rejection)，7→**WAIT**，8→TRAIN(training_projection_changed)，9–10→**WAIT** |
| C | 1→TRAIN(first_round)，2–3→**WAIT**(stable_parent_unchanged_data)，4–10→TRAIN(training_projection_changed) |

A 的 3、5、6 轮是新增/变化的公开投影，7–10 轮是刚发生晋升后的父模型变化；B 的 2、3、6 轮是晋升后父模型变化，5、8 轮是新数据；C 的 4–10 轮每轮都是新的训练/验证投影。这些正是“有新增数据、刚发生晋升、配方变化、评估退步或上轮异常就重新训练”的现场证据。

### 4.2 跳过节省

按同轮对照（同一数据、同一镜像、同一限额，仅差是否跳过）：

| 任务 | 跳过轮次对照耗时 → 实际耗时 | 同轮合计节省 |
|---|---|---:|
| A | R2 3.65→1.92 秒；R4 5.21→2.07 秒 | 4.87 秒 |
| B | R4 3.83→1.92；R7 11.27→2.16；R9 11.80→2.30；R10 12.07→2.37 秒 | 30.21 秒 |
| C | R2 18.13→5.28；R3 18.27→5.11 秒 | 26.01 秒 |

主机负载会让端到端总耗时明显漂移（本轮三次复验：A 58.62/68.62 → 69.33/77.00 → 66.71/72.92 秒，B 58.89/93.21 → 72.60/116.98 → 69.35/110.37 秒，C 216.32/226.69 → 261.58/283.79 → 247.58/279.01 秒，开 / 关），但跳过轮次、晋升、父产物与状态交接、最终文件与指标每次完全相同。**判据用同轮配对差值**，不用跨时段总时长；上表数字取自最终验收记录。

## 5. 开关关闭对照

`CONTEST_ON_DEMAND=0` 的同一镜像（`FROM` 候选 + `ENV CONTEST_ON_DEMAND=0`）跑同样三条链：三个任务都是 10/10 轮训练、**0 次跳过**，晋升轮次、父产物与状态交接、候选文件、fit 选项、门控结果、最终模型文件与最终指标全部等于 R29 固定对照，链上没有任何 `on_demand_assessment` 事件。这说明开关关闭时行为退回 R28 提速版。

## 6. WAIT 轮回执

开链共 8 个 WAIT 轮（A 2、B 4、C 2）。这 8 个 WAIT 轮都走通了 SDK 的模型调用路径，并在 `finish` 中引用了本轮拿到的回执；本地回执由仓库模拟宿主返回，不是真实网关。每轮：

1. 用 `rnd.model` 发一次调用（`max_tokens=32`、`temperature=0`、`enable_thinking=False`、无 `response_format`），提示词只陈述本轮复评结论与参考轮次；
2. SDK 宿主返回本轮 `call_id`，本地夹具断言 `round_complete.model_call_ids == 本轮返回的调用号`；
3. `finish_wait` 在 `finish` 中提交该 `model_call_ids`，同时保留父产物、上传状态、写 `decision.json`（`candidate_artifact_id=null`、`wait_no_candidate=true`、`experiment.training_action="WAIT"`）；
4. 整个 WAIT 轮没有 `candidate_request`、没有 `main_training`，帧序为 `history_request → model_request → state_request → round_complete`。

这满足官方 SDK 1.0.4 “每轮结束前须获得调用回执并在 finish 引用”的本地可核验部分；**真实网关对“无候选且单次调用”回合的处理仍待平台核验**（见 §9）。

## 7. 触发条件确定性用例

`tests/unit/test_r30_on_demand.py`（36 项，验收脚本会重跑并记录）覆盖：

- 开关：默认关闭、`1/on/true`、`0/off/false`、非法值 fail-fast；
- 适用边界：策略非 legacy、R25 非 fixed、臂非冻结默认、`static`、历史回放；
- 首轮、父模型继承未核验、无历史训练记录、上一候选为晋升、证据不足型拒绝；
- **上轮训练中止**（A/B/C 各一例，记 `previous_round_training_aborted`）与**上轮异常回退**（安全兜底 WAIT，A/B/C 各一例，记 `previous_round_not_clean_wait`）都重新训练；C 在“R1 晋升、R2 数据相同且父模型稳定”时仍正常跳过；
- 父产物变化（含刚晋升）、FIT／验证投影变化（含新增数据）、配方变化、辅助模型未按配方训练（含构建失败）；
- 父模型指标不可用、指标退步（A/B/C 各自指标）、A 六类召回／support 退步、漂移或证据不足；
- 稳定父模型 WAIT（A/B）与 C 稳定父模型 WAIT、C 晋升后同数据 WAIT、辅助证据取自最近训练轮。

端到端接线另由 `tests/unit/test_platform_submission_plumbing.py` 两个用例覆盖（真实 `train()`、真实训练与谱系，仅门控与宿主为夹具）：第二轮 WAIT 不产生候选、`finish.model_call_ids` 引用本轮回执、验证投影变化后重新训练、晋升后立即重新训练。

## 8. 与 R29 实验的关系

本轮不修改 R29 的三套实验镜像与记录，它们仍是各自逻辑的独立证据。合并后的正式实现与三套实验的结论一致：

| 任务 | R29 实验结论 | 本轮正式镜像 |
|---|---|---|
| A | 跳过 R2、R4；晋升 6–10；最终 F1 0.949609 | 相同（含六类召回一致） |
| B | 跳过 R4、R7、R9、R10；晋升 1、2、5；最终 RMSE 394.7751 | 相同 |
| C | 跳过 R2、R3；晋升 1、4、5、6；最终 RMSE 47.1582 | 相同 |

R29 的 5 epoch 配对实验结论（收益不稳定、保留 5 epoch）与本轮无关，未改动训练轮数。

## 9. 残余风险与平台待核验

1. **真实网关**：WAIT 轮是“无候选 + 单次小额度调用”的回合。本地用仓库模拟宿主与官方 1.0.4 协议代码验证；真实网关是否接受该形态、是否触发 `MODEL_CALL_REQUIRED` 或额外校验，须在平台试运行中确认。若平台拒绝，回退方法是设 `CONTEST_ON_DEMAND=0`（或直接用回退包）。
2. **宿主动限**：本地为 2 核 / 4 GiB；完整试运行实际配额与墙钟上限以平台诊断为准。
3. **分数口径**：宿主打分键沿用 R28 本地夹具口径（A `macro_f1`+`accuracy`、B/C `rmse`+`mae`、C `nasa_score`）；真实宿主的字段名、精度与是否提供 fixed-six 定义仍未验证。
4. **状态上传**：WAIT 轮同样上传状态（新增一个 `decision.json`）；平台状态配额与回读行为须在试运行中确认。
5. **R3 冻结清单（既有问题，非本轮引入）**：`test_r3_contracts` 报 `platform_sdk/baselines/data.py`、`model.py` 与 R3 时代 `configs/r3/batch9.json` 冻结摘要不一致。这两个文件在 `HEAD 48ff95d` 已如此、本轮未改，属历史记录陈旧；本轮不放宽该校验。用系统 Python 3.14 运行同一套用例还会多出 5 项环境类失败（锁定范围 3.10–3.13、未安装 `xgboost`），用仓库 `.venv`（3.11.9）时不出现。

## 10. 证据路径

- 验收记录：[deploy/r30-acceptance.json](../deploy/r30-acceptance.json)（另存 `outputs/experiments/r30-on-demand-20261124/acceptance.json`）
- 逐轮产物：`outputs/experiments/r30-on-demand-20261124/{A,B,C}-{on,off}/round-*/{events.jsonl,result.json,round-summary.json}`，每链 `chain-summary.json`
- 构建记录：[deploy/r30-candidate-build.json](../deploy/r30-candidate-build.json)（含 40 个 runtime 文件摘要与两镜像环境）
- 归档：`outputs/deliveries/r30-on-demand-20261124/`（TAR、`.sha256`、`archive.json`）
- 交付手册：[deploy/R30_ON_DEMAND_DELIVERY.md](../deploy/R30_ON_DEMAND_DELIVERY.md)
