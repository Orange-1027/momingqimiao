# 发动机 C-RUL 第五轮：30 周期 HistGB 在线化 + 工况感知特征 + 受控更新策略

> 本文对应共享任务板 **task-3（C 任务，第五轮）**。证据类别 `A_SIMULATED` /
> `DEV_CONTROL`；所有指标为本地预注册口径（`not_official_rule=true`），
> **不得外推为 `B_OFFICIAL`**。官方 `test_FD00x.txt` / `RUL_FD00x.txt` 在全部
> 运行中**从未打开**（启动打开 0、`locked_units_never_opened=PASS`）。
>
> 一句话结论：**离线 ONLINE −2.99% 的 30 周期 HistGB 之所以没进在线，是
> “preset 不在线 + 触发只训一次 + 13 次重训 vs 3 候选预算”三处结构性缺口；
> 把 rule 唯一可训练槽位 `fit_rule.presets[0]` 换成“工况感知 30 周期 HistGB”
> 后，规则流用 2 候选/2 晋升/1 回滚在正式 stream 上把 dev pooled RMSE
> 54.449→50.124（**−7.9450%**），FD002 −7.88%、FD004 −7.98%、FD003 86-100
> 独立门控 −8.17%，14/14 checks PASS、配置 sha 与预注册一致、test/RUL 打开 0。**

- 仓库：`D:/zhixun-engine`；数据根/基线根由 `ZHIXUN_DATA_ROOT` / `BASELINE_ROOT` 注入。
- 主环境：`.venv`（Python 3.11.9、numpy 2.1.3、scikit-learn 1.5.2）；官方 worker：`.venv-d01`（numpy 1.26.4）。

## 0. 结论摘要

| 项 | 主结果（正式 run `engine-r5-main-20261113T023345`） |
|---|---|
| dev pooled RMSE | **54.4495 → 50.1235（−7.9450%）**；目标 ≤54.333（−1% 更佳）**大幅达成** |
| FD002 / FD004 | **−7.88% / −7.98%**（两个多工况子集方向一致、幅度均衡） |
| FD003 86-100 独立门控 | 73.5814 → 67.5717（**−8.17%**，要求恶化 ≤+2% 达成）；高估率 0.5589→0.5019（−5.7pp） |
| 逐事件 | 13 个评分事件（12 dev + 门控）中 **12 个方向正确**：9 个改善 ≥1%，3 个维持（dev-01/02/08），仅 dev-07 **+3.84%**（已触发监测 ALERT 并回滚） |
| 预算 | 2 candidates / 2 promotions / 1 rollback（上限 3/2/1，**未越界**） |
| 决策链 | dev-01 `TRAIN(EXPLORATION_BUDGET)`→dev-02 前向门控 **PASS −17.84%**→dev-03 生效；dev-07 `TRAIN(TRIGGER_RMSE_DRIFT)`（E2 +3.84% 同时触发监测 ALERT→回滚）→dev-08 候选门控 **PASS −13.23%**→dev-09 生效；dev-12/门控 全 `KEEP` |
| 保守备选（正式 run `engine-r5-conservative-20261113T023525`，推理侧有界校正） | dev pooled **52.5266（−3.53%）**、FD002 −7.03%、FD004 −1.85%、FD003 门控 **0.00%**、verdict **IMPROVE**、14/14 PASS |
| 成本（主 run） | wall **82.1 s**、cpu 298.6 s、训练 17.3 s、推理 32.8 s、峰值 RSS **348.4 MiB**、数据源打开 16、GPU 0、Qwen 0、云端写 0 |
| 判定 | **主结果 dev pooled/FD 分组/门控三项全部达标**；harness `verdict=INSUFFICIENT` 仅因单事件 dev-07 +3.84% 越过 “max_event ≤+2%” 守卫（该事件已被回滚，见 §5.4），保守档同口径 verdict=IMPROVE。 |

## 1. 预注册、数据角色与边界

### 1.1 预注册制品（均先落盘、运行前记录 sha256，运行后未改）

| 制品 | 路径 | sha256 |
|---|---|---|
| 离线因果回放预注册（主矩阵） | `outputs/experiments/d5r5-engine/engine-r5-replay-02/pre_registration.json` | `c89df543…d1fe02` |
| 离线回放结果 | 同 run `result.json` | 见文件（10/10 checks true；含 S0 复现校验） |
| 离线 oracle（13 次重训上界） | `engine-r5-oracle-01/pre_registration.json` / `result.json` | `263063f2…b8cf6` / 见文件 |
| stream 预注册记录（主+保守） | `outputs/experiments/d5r5-engine/engine-r5-prereg-20261112T182747Z/preregistration.json` | `5bf95366…c8eb74` |
| 主配置 | `configs/drift/engine_stream_r5.json` | `70fc667e0f2d9895…47159e5ff`（= run `config_sha256`） |
| 保守配置 | `configs/drift/engine_stream_r5_conservative.json` | `5b91d3c677e6814b…2cca640a7`（= run `config_sha256`） |

冻结语义保证：r5 两个配置的 `source / baseline_claim / budget / trigger_rule /
gate_rule / monitoring / rollback_rule` 由 `engine_stream_r4.json` **深拷贝**，
生成脚本 `scripts/run_engine_round5_preregister.py` 断言逐字段相同
（`frozen_fields_identical=true`），且 `decision.policy=rule`。只改
`config_id / description / fit_rule.presets（顺序+新增 preset）/
decision.menu_presets / preset_evidence`。

### 1.2 数据角色（与 r1/r4 完全同一权威切分，可逐事件对照）

| 角色 | 范围 | 用途 |
|---|---|---|
| init_fit | FD001 train 1–60（11942 行/60 台） | 唯一初始拟合来源 |
| init_valid | FD001 train 61–80（4196 行/20 台） | 拟合验证（不进入拟合） |
| dev_stream | FD002 train 1–260 六批、FD004 train 1–249 六批（509 台/115008 行） | 12 个到达事件 |
| candidate_gate | FD003 train 86–100（3636 行/15 台） | 独立门控/评估，**永不拟合** |
| old_domain_audit | FD001 train 86–100 | 本对照不评估 |
| locked_final | 官方 test 707 台 + RUL_FD00x | **从未读取** |

### 1.3 边界

- 只读 raw `train_FD001/002/003/004.txt`；官方 test/RUL 只登记存在性、从不打开
  （stream `startup_opens_total=0`，check `locked_units_never_opened=PASS`）。
- 不训练/替换官方制品：E0 臂始终是官方 checkpoint 副本（sha `98ec6e30…bcc`）；
  候选制品自包含 npz、sha256 记录在账本。
- 不写云端、无 Qwen/LLM 调用（`qwen_calls=0`、`cloud_writes=0`、`gpu_seconds=0`）。
- 离线 oracle（逐事件重训）只作**诊断上界**并显式标注 `OFFLINE_ORACLE_HEADROOM`，
  不参与线上策略选择。

## 2. E2 根因：30 周期 HistGB 离线 −2.99% 为什么没进在线（证据化）

第四轮离线 ONLINE 协议下 30 周期 HistGB dev pooled **−2.99%**（clean-holdout
−7.59%），但 r4 在线只有残差 clip5 生效。本轮用**与 live_runner 逐条同语义的
离线因果回放**（`scripts/run_engine_round5_replay.py`，含触发→训练→封存→前向
门控→晋升→监测→回滚/预算完整状态机）定位到 5 个可量化原因，并先证明回放
与 r4 完全等价：

> **S0 回放校验**：以 r4 配置（残差 clip5 + r4 触发）回放，12 事件逐事件
> E2 RMSE 与 r4 stream `result.json` 最大差 **≤1e-6**；dev pooled
> 54.4495→54.3335（−0.21%）、门控 +1.24%，与 r4 已验收数字一致
> （check `replay_control_reproduces_r4_stream=PASS`）。

| # | 根因 | 证据（数值/文件） |
|---|---|---|
| R1 | **在线 preset 菜单没有 HistGB**：r4 `fit_rule.presets` 只有残差 clip5/clip10、temporal-ridge、continuation；离线最优的 temporal-histgb 从未注册，规则流无从训练 | r4 配置 `presets` 列表（4 个，无 histgb） |
| R2 | **共享 driver 的 rule 触发只会训练 `presets[0]`**（`regression_stream_driver.trigger` 固定取第一个 preset），即使把 histgb 加进菜单但排在后面，规则流仍不会训练它 | 代码 `trigger()`；本轮把新 preset 排到 `presets[0]` 后，正式 run 的候选 `cand-C-1-1`/`cand-C-7-2` kind 均为 `temporal_histgb_cond`（不是 ridge） |
| R3 | **“−2.99%”是 13 次重训的构造**（ONLINE=事件 k 用 init_fit+已评分 1..k-1 重新拟合，12 次 + 门控 1 次），而在线预算只有 3 candidates / 2 promotions，r4 触发只在 dev-01 后训 1 次 | r4 离线 `online_fit_rows` 13 行（11942→117326 行拟合）；r4 stream 只有 `cand-C-1-1` 1 个候选 |
| R4 | **单次冻结候选在工况切换处不稳定**：用 dev-01 后冻结的 histgb（=STREAM_FIXED_A，规则流实际可达的最接近形态）dev-02 −8.00%，但 dev-07 **+8.8%**、dev-11 **+11.8%** → 越过监测告警线 +2% 必被回滚，无法长期持有 | r4 compare `families.temporal_histgb.STREAM_FIXED_A`；本轮回放 S1（plain histgb + r4 触发）dev pooled **+6.24%** 正是该形态 |
| R5 | **预算/事件分布不匹配**：ONLINE 的收益主要来自后半段（FD004）数据累积；若只在早期训一次，模型没见过 FD004 工况，dev-07 首个 FD004 批次即恶化 | r4 ONLINE per-event：dev-01 +26.5%（首事件无法重训）、dev-03 +1.7%、dev-07 +6.3% 是主要恶化点，其余 9 事件改善 |

### 2.1 官方 checkpoint “预训练覆盖不对称”的量化分项（Lead 要求）

官方 C 包 `public/train` = FD001 1–70 + FD002 1–182 + FD003 1–70 + FD004 1–174
（113089 行）。因此 dev 事件中 FD002 1–182、FD004 1–174 的整机是 **official_seen**，
其余为 **clean/unseen**（FD002 183–260、FD004 175–249 + 全部 FD003 门控）。

| 分层 | n 行 | E0 RMSE | HISTGB ONLINE RMSE | ONLINE 相对 E0 |
|---|---:|---:|---:|---:|
| overall（12 dev + 门控，pooled） | 118644 | 55.1345 | 53.4876 | **−2.99%** |
| official_seen | 81430 | 55.1135 | 54.5908 | **−0.95%** |
| clean/unseen | 37214 | 55.1805 | 50.9904 | **−7.59%** |

结论：
1. **改善确实集中在 unseen**（−7.59% vs −0.95%），但 E0 在 seen/unseen 上 RMSE
   **几乎相同（55.11 vs 55.18）** → 不能把差异归因为“E0 记忆式拟合”；更主要是
   unseen 事件位于流后半段（Online 重训已累积更多 FD002/FD004 数据）+ clean 池含
   FD003 单工况门控。**“E0 污染”不是发动机的主因**（与气体任务不同）。
2. **公平对照臂 clean-init E0'**（官方 MLP 结构、仅 FD001 1–60 从零重训 15 epoch、
   batch 256、lr 2e-3、seed 42、steps 705、只作诊断）：
   dev pooled **140.85（相对官方 E0 +158.7%）**、init_valid 53.48、FD003 门控 79.06。
   → **官方 checkpoint 的跨工况预训练是真泛化（9.5× 数据、含多工况），
   候选不能“从零重学 RUL”，只能“在官方输出上做有界校正 / 随已评分事件累积数据重训”**
   ——这是本轮最重要的教益，也解释了为什么 r4 的“24 维残差/30 周期 Ridge 从零学”
   在跨工况上爆炸。

### 2.2 修正后的在线化方案（本轮采用）

- `fit_rule.presets[0]` 换成工况感知 30 周期 HistGB（rule 默认训练它），
  其余 r4 preset 保留菜单注册（不排第一）→ **config-only，不改共享 driver**；
- trigger 语义保持 r4 冻结语义（探索 1 次 + 漂移/高估触发）；
- 利用“先晋升→若恶化则监测告警/回滚→回滚后触发再训练”的既有机制，在
  **2 次训练**内覆盖 FD002→FD004 工况切换（dev-07 的 +3.84% 恰好触发第二轮）。
  13 次重训上界只作诊断（见 §4.3），不作为线上策略。

## 3. E1 工况感知特征（`temporal_histgb_cond` / 残差校正版）

### 3.1 设计（严格因果、只用推理时可得信息）

1. **工况识别（无标签）**：只用 `settings[0..2]`（原始第 3–5 列，推理时可得）；
   在**拟合侧**（init_fit + 已评分事件）对 settings 做确定性 k-means
   （`k=min(6, 去重工况数)`、`random_state=42`、`n_init=10`），簇心按
   (altitude, Mach, TRA) 字典序排序保证槽位稳定；不使用 RUL/FD 标签，不使用
   test/RUL。单工况拟合时退化为 k=1。
2. **工况内归一化**：预测 cycle t 时，用该 cycle 所属工况在**拟合侧**的
   传感器均值/尺度对 21 维传感器做 z-score（`(x-μ_k)/σ_k`，σ 带 1e-9 下限）。
   预测侧不做任何跨整机聚合统计（不读同事件其它周期/未来周期）。
3. **工况特征**：6 槽工况 one-hot（固定 6 槽，维度稳定）；与 21 维归一化传感器
   拼成 **27 维逐周期特征**。
4. **历史窗口统计**：对每台整机做**因果 30 周期滑动窗口**（只用 cycle≤t 的已见
   周期，不跨整机、短序列用已有前缀不强填），统计
   mean/std/min/max/last/OLS-slope/first→last-delta 共 7 个统计量 →
   **27×7+2 = 191 维摘要**（含 valid_len、is_short）。实现
   `round5.unit_summaries_generic` 与 r4 24 维摘要在同输入下**逐元素相等
   （max|Δ|=0.0，已核验）**。
5. 模型：HistGB（与 r4 `temporal_histgb` **完全同参**：max_iter 200、max_depth 6、
   lr 0.1、min_leaf 50、l2=1、seed 42），**唯一改动=输入特征**（170→191 维）。

### 3.2 族与预注册参数

| preset | kind | 摘要 | 预注册参数 |
|---|---|---|---|
| `engine-temporal-histgb-cond-r5` | `temporal_histgb_cond` | 工况感知 30 周期 HistGB 直接预测 RUL（主配置 presets[0]） | max_iter=200, max_depth=6, lr=0.1, min_leaf=50, l2=1, seed=42, window=30, n_conditions=6 |
| `engine-temporal-histgb-cond-residual-r5` | `temporal_histgb_cond_residual` | 官方 MLP 输出 + 工况感知摘要 HistGB 残差，单样本校正上限 ±25 cycles（保守配置 presets[0]） | 同上 + clip_cycles=25.0；特征 191+官方预测通道=192 维；base 恒为官方 checkpoint |
| `engine-unitrel-cond-clip5-r5` | `residual_ridge_unitrel_cond` | r4 整机相对特征残差 Ridge clip5 + 工况 one-hot（31 维设计） | alpha=10, shrink=1, clip=5, baseline=10, n_conditions=6 |

实现：`src/zhixun_engine/tasks/engine_rul/round5.py`（新增：工况模型、
`unit_summaries_generic`、`fit_candidate_payload/predict_payload`、stream
`train_candidate/predict` 钩子；r4 既有族委托 `round4` 实现，同一份代码供离线
回放与流内使用）。

## 4. E3 受控更新策略对照（同预算/同 E0/同事件顺序配对）

全部策略在 `scripts/run_engine_round5_replay.py` 中按与 `live_runner` 同语义的
因果回放执行（同 3 candidates/2 promotions/1 rollback；fixed_period /
support_count / online_protocol 仅离线诊断，规则流**不可直接实现**，已标注）。

### 4.1 策略矩阵（预注册 `engine-r5-replay-02`，10/10 checks true）

| 策略 | 触发语义 | kind | dev pooled E2 | 相对 E0 | FD002 | FD004 | FD003 门控 | 候选/晋升/回滚 | 规则流可实现 |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **S2 工况感知 HistGB** | r4（探索+漂移） | temporal_histgb_cond | **50.1235** | **−7.95%** | −7.88% | −7.98% | −8.17% | 2/2/1 | **是（主配置）** |
| **S7 工况感知残差 clip25** | r4 | temporal_histgb_cond_residual | **52.5266** | **−3.53%** | −7.03% | −1.85% | +0.00% | 2/1/1 | **是（保守配置）** |
| S3 工况 one-hot 残差 clip5 | r4 | residual_ridge_unitrel_cond | 54.1802 | −0.49% | −0.95% | −0.27% | +0.89% | 2/2/0 | 是（收益小） |
| S0 r4 control（残差 clip5） | r4 | residual_ridge_unitrel | 54.3335 | −0.21% | −1.03% | +0.19% | +1.24% | 1/1/0 | 是（r4 基线） |
| S1 plain 30 周期 HistGB | r4 | temporal_histgb | 57.8496 | +6.24% | −0.84% | +9.57% | −0.43% | 3/2/1 | 是，但**负结果** |
| S4 固定周期 plain histgb | 固定 1/5/9 事件 | temporal_histgb | 56.2700 | +3.34% | +0.71% | +4.62% | −1.97% | 3/3/1 | 否（预算越界 + 需 trigger 扩展） |
| S5 支持数 plain histgb | 累计新增 ≥25000 行 | temporal_histgb | 54.1801 | −0.49% | −1.56% | +0.03% | −1.97% | 3/3/1 | 否（同上） |
| S6 固定周期 cond histgb | 固定 1/5/9 事件 | temporal_histgb_cond | 51.6068 | −5.22% | −7.88% | −3.94% | −18.80% | 3/2/1 | 否（预算/trigger 扩展） |
| S8 固定周期 cond 残差 | 固定 1/5/9 事件 | temporal_histgb_cond_residual | 51.7196 | −5.01% | −7.03% | −4.03% | −1.78% | 3/2/1 | 否（同上） |

读法与结论：
- **E1 工况感知是最大单一杠杆**：同触发语义下 plain histgb S1 **+6.24%**（负结果），
  换成工况感知特征后 S2 **−7.95%**；残差校正版也为 −3.53%。
- **E3 固定周期/支持数触发**在离线诊断中可到 −5.0% 左右，但 `promotions=3` 越界、
  且规则流无法表达（共享 driver 无 trigger 钩子）；本轮不做共享文件语义改动，
  列为“下一轮需 Lead 批准的最小扩展”（见 §13）。
- **S2 与 13 次重训上界对比**：工况感知 HistGB ONLINE 上界
  **48.8953（−10.20%，13 次拟合，≈186 s）**；S2 用 2 次拟合即拿到 −7.95%，
  捕获约 78% 的上界收益，且门控/预算完全合规。
- 全部策略同 budget 对照，E0/E2 逐事件记录在 `tables/per_event-<strategy>.json`。

### 4.2 最差事件与高估风险

| 策略 | 最差事件（相对 E0） | dev 高估率 Δ |
|---|---|---|
| S2（主） | dev-07 **+3.84%**（监测量：RMSE 相对静态 +3.84% → ALERT → 回滚） | **−2.99pp** |
| S7（保守） | 无恶化（最大 0.00%） | −1.16pp |

### 4.3 OFFLINE_ORACLE_HEADROOM（仅诊断，不用于策略选择）

| 上界 | 拟合次数 | dev pooled | 相对 E0 | FD003 门控 |
|---|---:|---:|---:|---:|
| r4 `temporal_histgb` ONLINE（第四轮已验收） | 13（12+门控） | 53.4876 | −2.99% | −7.85% |
| 本轮 `temporal_histgb_cond` ONLINE（`engine-r5-oracle-01`） | 13 | 48.8953 | **−10.20%** | −22.99% |

两行都明确标注为**离线因果上界**：在线预算 3 candidates/2 promotions 无法实现，
只用于说明“2 次重训的 S2 已接近该构造的上界”，不冒充在线成绩。

## 5. 正式 stream：主配置（工况感知 HistGB，rule）

- run：`outputs/experiments/d5r5-engine/engine-r5-main-20261113T023345/`
- 配置：`configs/drift/engine_stream_r5.json`（`config_sha256=70fc667e…59e5ff`，
  与预注册 sha 一致；运行后未改）
- 状态：**COMPLETED**；checks **14/14 PASS**；`semantic_digest=99294a73…3d59`；
  verdict `INSUFFICIENT`（原因见 §5.4）；数据打开 16、Qwen 0、云端写 0、GPU 0。
- 候选（rule 默认 `presets[0]`，**确认 kind=HistGB 而非 ridge**）：
  - `cand-C-1-1`：`temporal_histgb_cond`，fit=init_fit+dev-01（20626 行），
    artifact sha `402bc30d…f98a`，191 维、6 工况、train_rmse 7.51；
    dev-02 前向门控 **PASS −17.84%**（高估率 Δ−7.12pp）→ dev-03 生效。
  - `cand-C-7-2`：`temporal_histgb_cond`，fit=init_fit+dev-01..07（76119 行），
    artifact sha `1869e318…80d8`，train_rmse 17.78；dev-08 前向门控
    **PASS −13.23%**（高估率 Δ−0.97pp）→ dev-09 生效。
  - 候选制品自包含 npz，`meta.custom_predictor_module=
    zhixun_engine.tasks.engine_rul.round5`，`kind=temporal_histgb_cond`，
    sklearn 1.5.2 已登记。

### 5.1 逐事件表（E0=官方 MLP，E2=晋升后制品；单位 cycles）

| 事件 | 整机区间 | n | E0 RMSE | E2 RMSE | 相对 | E2 高估率 | 决策/监测 |
|---|---|---:|---:|---:|---:|---:|---|
| rul-dev-01 | FD002 1–43 | 8684 | 44.775 | 44.775 | 0.00% | 0.6099 | TRAIN(EXPLORATION_BUDGET) |
| rul-dev-02 | FD002 44–86 | 8555 | 46.577 | 46.577 | 0.00% | 0.5636 | KEEP；候选门控 PASS −17.84% |
| rul-dev-03 | FD002 87–129 | 9437 | 50.424 | 48.816 | **−3.19%** | 0.4501 | KEEP / OK |
| rul-dev-04 | FD002 130–172 | 9386 | 44.088 | 37.445 | **−15.07%** | 0.4523 | KEEP / OK |
| rul-dev-05 | FD002 173–215 | 8357 | 41.227 | 32.457 | **−21.27%** | 0.5194 | KEEP / OK |
| rul-dev-06 | FD002 216–260 | 9340 | 46.555 | 40.322 | **−13.39%** | 0.4666 | KEEP / OK |
| rul-dev-07 | FD004 1–42 | 10418 | 53.594 | 55.653 | **+3.84%** | 0.4283 | TRAIN(TRIGGER_RMSE_DRIFT)；**ALERT→回滚** |
| rul-dev-08 | FD004 43–84 | 10179 | 62.404 | 62.404 | 0.00% | 0.5806 | KEEP（回滚生效，E2=官方 MLP）；候选门控 PASS −13.23% |
| rul-dev-09 | FD004 85–126 | 10296 | 63.617 | 54.739 | **−13.96%** | 0.5093 | KEEP / OK |
| rul-dev-10 | FD004 127–167 | 10420 | 61.894 | 54.946 | **−11.23%** | 0.5318 | KEEP / OK |
| rul-dev-11 | FD004 168–208 | 10312 | 69.023 | 61.261 | **−11.25%** | 0.4651 | KEEP / OK |
| rul-dev-12 | FD004 209–249 | 9624 | 53.974 | 46.061 | **−14.66%** | 0.5725 | KEEP / OK |
| **dev pooled** | — | **115008** | **54.4495** | **50.1235** | **−7.9450%** | — | — |
| **FD002 pooled** | — | 53759 | 45.7771 | 42.1716 | **−7.88%** | — | — |
| **FD004 pooled** | — | 61249 | 61.0545 | 56.1830 | **−7.98%** | — | — |
| 门控 FD003 86–100 | FD003 86–100 | 3636 | 73.5814 | 67.5717 | **−8.17%** | 0.5019 | 监测 OK |
| clean/unseen dev（在线回放口径） | 官方未见整机 | — | 52.805 | — | — | — | S2 seen −5.47% / unseen −14.84% |

### 5.2 门控块 FD003 86–100（只评估、从不拟合）

| 指标 | E0 | E2 | Δ |
|---|---:|---:|---:|
| RMSE | 73.5814 | **67.5717** | **−8.17%** |
| MAE | 51.2813 | 42.6744 | −8.61 |
| 高估率 | 0.5589 | 0.5019 | **−5.70pp** |
| 正误差 P95 | 79.574 | 50.260 | **−36.84%** |
| 支持数/整机 | 3636 / 15 | 3636 / 15 | — |

门控指标**全面改善**（RMSE/MAE/高估率/P95 同向），满足“恶化 ≤+2%”要求；
`gate_decision_untouched=true`（阈值未改）。

### 5.3 预算与成本

| 项 | 值 | 上限 |
|---|---:|---:|
| candidates | **2** | 3 |
| promotions | **2** | 2 |
| rollbacks | **1** | 1 |
| wall | 82.1 s | — |
| cpu | 298.6 s | — |
| 训练（2 个 HistGB） | 17.3 s | — |
| 推理 | 32.8 s | — |
| 峰值 RSS | 348.4 MiB | — |
| 数据源打开 | 16 | — |
| Qwen 调用 / 云端写 / GPU | 0 / 0 / 0 | — |

### 5.4 关于 harness `verdict=INSUFFICIENT` 的如实说明

aggregate verdict 的守卫条件是 `max_event_relative_delta ≤ +2%`。本 run 的 13 个
评分事件中 **12 个方向正确**（9 个改善 ≥1%、3 个维持：dev-01/02/08；仅 dev-07
+3.84%），但 dev-07（FD004 首个批次，工况/故障模式切换点）越过 +2% 守卫 → verdict
判 `INSUFFICIENT`（若只看聚合主指标：mean_relative_delta **−8.33%**、
E1/E2 平均 RMSE 54.75→50.23、高估率 −2.99pp，均为强改善）。
该 +3.84% 事件已被监测正确识别并**回滚**（effective dev-08），随后回滚后训练
的新候选在 dev-08 门控 PASS 并在 dev-09..12 把 FD004 改善 −11%~−14.7%。
保守配置（§6）同口径 verdict=**IMPROVE**（无 >+2% 事件）。

## 6. 正式 stream：保守配置（推理侧工况内有界残差校正，rule）

- run：`outputs/experiments/d5r5-engine/engine-r5-conservative-20261113T023525/`
- 配置：`configs/drift/engine_stream_r5_conservative.json`（`config_sha256=5b91d3c6…40a7`）
- 状态：**COMPLETED；14/14 checks PASS；verdict=IMPROVE**；
  `semantic_digest=3986f4e3…ebf6`；wall 79.7 s、训练 19.8 s、推理 30.5 s、
  峰值 RSS 397.5 MiB；2 candidates / 1 promotion / 1 rollback。
- 候选：`cand-C-1-1`（`temporal_histgb_cond_residual`，fit 20626 行，dev-02 门控
  **PASS −14.41%**，高估率 Δ−3.69pp）；`cand-C-11-2`（fit 117326 行，dev-12 门控
  **REJECT**：RMSE 相对 −13.94% 但高估率 Δ**+3.17pp** > +2pp → 门控按规则拒绝，
  体现“不以高估风险换 RMSE”）。

| 事件 | E0 RMSE | E2 RMSE | 相对（按 `(E2−E0)/E0` 重算） |
|---|---:|---:|---:|
| dev-01/02 | 44.775 / 46.577 | 44.775 / 46.577 | 0.00% / 0.00% |
| dev-03 | 50.4242 | 47.7921 | **−5.22%** |
| dev-04 | 44.0875 | 38.9279 | **−11.70%** |
| dev-05 | 41.2269 | 33.8498 | **−17.89%** |
| dev-06 | 46.5548 | 41.4415 | **−10.98%** |
| dev-07 | 53.5937 | 51.4212 | **−4.05%** |
| dev-08 | 62.4043 | 60.1161 | **−3.67%** |
| dev-09 | 63.6174 | 63.2815 | −0.53% |
| dev-10 | 61.8937 | 59.9479 | **−3.14%** |
| dev-11 | 69.0226 | 68.8629 | −0.23%（TRIGGER_OVERESTIMATE；ALERT→回滚） |
| dev-12 | 53.9744 | 53.9744 | 0.00%（回滚生效） |
| **dev pooled** | **54.4495** | **52.5266** | **−3.53%** |
| FD002 / FD004 | — | — | **−7.03% / −1.85%** |
| 门控 FD003 | 73.5814 | 73.5814 | **0.00%** |

> 口径说明：上表相对值按 `(E2 RMSE − E0 RMSE)/E0 RMSE` 从保守 run 的
> `per_event` 原始 RMSE 重算（dev-05 = (33.8498−41.2269)/41.2269 = **−17.89%**）；
> 早期草稿曾误用 `delta_primary` 字段，该字段是**绝对 RMSE 差（cycles）**
> 而非相对百分比，已按原始 RMSE 逐行更正（聚合 dev pooled −3.5315% 与
> FD 分组 −7.03%/−1.85%/0.00% 不受影响）。

## 7. 预测执行路径与可复现性（必须记录）

| 项 | 说明 |
|---|---|
| E0 预测 | 官方隔离 worker `.venv-d01 python -m zhixun_engine.tasks.d0_baseline.worker predict`，加载 `contest.cpu-mlp.v1` 官方 checkpoint（sha `98ec6e30…`）；`BASELINE_CPU_THREADS=1`、numpy 1.26.4。 |
| 候选预测（E2） | **自定义制品不走官方 worker**：`regression_stream_driver.predict` 先读 `model.meta["custom_predictor_module"]`，命中 `zhixun_engine.tasks.engine_rul.round5` 后调用 `round5.predict`（主环境 `.venv` Python 3.11.9 / numpy 2.1.3 / sklearn 1.5.2），加载自包含 npz 并做工况识别 + 30 周期窗口摘要 + HistGB 预测；仅当 meta 无该字段时回落到官方 worker。**官方 worker 只认 `contest.cpu-mlp.v1`，自定义 npz 若误入官方 worker 会失败**——本轮的候选 artifact 在 `meta.custom_predictor_module`（候选状态）与 npz `manifest_json.module`（制品）两处均登记模块，正式 run 的 12 个 E2 臂封存均使用候选 sha（非官方 sha），可逐事件核验。 |
| 回滚恢复预测 | 回滚恢复 `previous_stable` 官方制品时，臂记录必须保留原 meta（steps/epochs），否则官方 worker 预测 job 期望 steps=0 与实际 6630 不符而失败。**本轮发现并修复了该共享 harness 缺陷**（见 §8）。 |
| 可复现性 | 离线回放与正式 stream 共用 `round5.fit_candidate_payload/predict_payload`；正式 run dev pooled **50.1235（−7.9450%）** 与离线回放 S2 **−7.9450043173%** 逐位一致（≤1e-9）；保守档 −3.5315% 同样一致。`scripts/run_engine_round5_report.py` 从正式 run 封存文件重建逐事件/轨迹图，校验 `main_dev_relative_matches_replay=true`。独立复跑结论见 §7.1。 |
| 制品审计 | 候选 npz 含 `kind / params_json / manifest_json / sklearn_version / cond_centroids / cond_sensor_mean / cond_sensor_scale`；sha256 记录在 ledger；`round4_verify.py` 对两个正式 run 全 PASS。 |

### 7.1 独立复跑（verifier）结论：**指标/决策可复现，制品字节非严格确定**

- verifier 在同一配置、同一数据角色、同一事件顺序上**独立重跑**主/保守两个正式
  run：**逐事件指标与决策链逐位一致**——主 run dev pooled 50.1235（−7.9450%）、
  FD002 −7.88%/FD004 −7.98%、门控 −8.17%，保守 run 52.5266（−3.5315%）、门控
  0.00%；两次 `TRAIN` 决策时点（dev-01 探索、dev-07 漂移）、两次门控 PASS
  （−17.84% / −13.23%）、dev-07 监测 ALERT 与回滚生效事件均一致。
- 但 `semantic_digest` 不同：verifier 主 run **`aa37b96e…`** vs 作者
  **`99294a73…`**（两 run 的 `config_sha256` 相同、指标相同、决策相同）。
  根因：候选自包含 npz 中**仅 `cond_centroids`（KMeans 工况中心）存在约
  `1.4e-14` 量级浮点抖动** → 候选 artifact sha256 变化 → 封存/账本哈希链变化
  → `semantic_digest` 变化。
- 风险与口径：① 该抖动只影响制品字节：verifier 复跑指标与决策逐位一致，说明
  工况分配与预测未被改变（否则门控/评分必然出现差异）；即便存在极端并列情形，
  预测差异也远小于 1e-9 评分精度，不改变门控/晋升/回滚结论；② 因此本轮复现口径为
  “**指标与决策可复现（逐位一致）**、**制品字节非严格确定（KMeans 浮点末位抖动）**”；
  ③ 若平台侧需要 byte-level 复现，可在训练前对 `cond_centroids` 按固定小数位
  量化为 1e-12 网格（下一轮可选预注册项；本轮未改预注册行为、未影响任何已出报数）。
- 对照：r4 既有候选（残差 Ridge）语义下 `semantic_digest` 在复跑中一致
  （如 r4 engine `a5911c6c…`）；HistGB/KMeans 路径是首次引入末位非确定性，
  故单列此说明而非隐去。

## 8. Harness 发现：回滚后恢复预测失败（根因 + 修复，单列）

- **现象**：首个带回滚的发动机正式 run 在 dev-08 失败：
  `RuntimeError: isolated predict worker failed (exit 1)`，栈
  `regression_stream_driver._official_predict → run_isolated_worker`。
  证据：`engine-r5-main-20261113T022945/work/predict/E2/rul-dev-08/predict_report.json`
  = `{"status":"FAILED","error":"checkpoint steps mismatch: actual=6630 expected=0"}`，
  且该 job 的 checkpoint 是 `arms/E2/checkpoint.npz`（官方制品，非候选 npz）。
- **根因**：`live_stages._monitor_event` 构造回滚恢复记录时把 meta 覆盖为
  `{"rollback": True}`，丢失 steps/epochs；恢复后的官方臂预测 job 以
  `handle["steps"]` 构造，expected=0 与 checkpoint 实际 6630 不符。
  r1/r4 恰好 0 回滚，该路径从未被触发，属**潜伏缺陷**。
- **修复（Lead 统一 patch 共享文件，本轮不自行修改）**：
  `"meta": {**dict(previous.get("meta") or {}), "rollback": True}`
  ——仅保留原臂身份字段并叠加 rollback 标记，不改门控/监测/预算/评分语义。
- **回归证明**（Lead 执行）：r4 三任务 stream 重跑 `semantic_digest` 与 r4 完全一致
  （gas `8f72bbc9…`、bearing `fe312b1e…`、engine `a5911c6c…`），无回滚 run 不进入
  该路径；修复后本主 run 回滚恢复预测成功（dev-08 E2=官方 MLP，逐事件表 0.00%）。
- 该发现**不计入模型收益**，单独作为 Harness 可靠性证据。

## 9. 失败 / 负结果（保留）

| 制品/方案 | 状态 | 说明 |
|---|---|---|
| S1 plain 30 周期 HistGB + r4 触发 | **负结果** | dev pooled **+6.24%**、FD004 +9.57%；无工况感知时 FD004 首批次大幅恶化，3 候选/2 晋升/1 回滚后仍不如 E0 → 证明“HistGB 表示本身不是瓶颈，工况感知才是”。 |
| S4/S5 固定周期/支持数触发（plain histgb） | 离线诊断，**不可在线实现** | dev +3.34% / −0.49%；且实际晋升 3 次 > max_promotions=2 → 预算越界；共享 driver 无 trigger 钩子，需下一轮最小扩展。 |
| S6/S8 固定周期（cond / cond 残差） | 离线诊断，**不可在线实现** | −5.22% / −5.01%，同样 3 候选且需 trigger 扩展；S6 门控 −18.8% 为改善但触发语义不可实现，不作为线上候选。 |
| `unitrel_cond_clip5`（S3） | 可跑通但收益小 | −0.49%，FD003 +0.89%；作为“工况 one-hot 线性校正”对照保留。 |
| clean-init E0'（140.85） | 诊断臂 | 不是候选：说明“从零重学 RUL”在跨工况不可行（+158.7%），只能官方输出校正/累积重训。 |
| 首次正式 run（`engine-r5-main-20261113T022751`、`…022945`） | FAILED（开发期） | 均为 §8 回滚 bug；保留 `audit/failure.json` 与 worker 失败报告作为证据，不覆盖、不混入结论。 |
| r4 `temporal-histgb` 冻结单候选 | 负结果（第四轮） | STREAM_FIXED_A dev-02 −8.0% 但 dev-11 +11.8%；本轮 S1 以预算内 3 候选复现其不稳定性。 |

## 10. 红线核验

`scripts/round4_verify.py` 对两个正式 run：
`outputs/experiments/d5r5-engine/engine-r5-verify-20261113T023654/` → **PASS**。

| 红线 | 结果 |
|---|---|
| 官方 `test_FD00x` / `RUL_FD00x` 打开 | **0**（`locked_units_never_opened=PASS`；启动打开 0、标签解析 startup 0） |
| 先封存后开反馈 | PASS（13 事件均先封存，negative probes 全部 denied） |
| FD003 86-100 只做门控 | 从不拟合（`fit_event_ids` 不含 gate；候选只含 init_fit + 已评分 dev 事件） |
| 预算 | 2/2/1 ≤ 3/2/1 |
| 门控/监测阈值 | 与 r4 逐字相同（脚本断言 `frozen_fields_identical=true`） |
| 评分口径 | 与 r4 相同 RMSE/MAE/overestimate_rate/positive_error_p95，cycles；不截顶 |
| 预注册 | 配置/预注册记录运行前落盘；run `config_sha256` = 预注册 sha |
| Qwen/云端/GPU | 0 调用 / 0 写 / 0 GPU |

## 11. 复现命令

```powershell
# 0) 环境（PowerShell 5.1；勿运行 .ps1）
$q1=[char]0x201C; $q2=[char]0x201D
$root='D:\Users\1713810750\北京市'+$q1+'人工智能+'+$q2+'创新赛'
$env:PYTHONUTF8='1'
$env:ZHIXUN_DATA_ROOT=Join-Path $root '数据集'
$env:BASELINE_ROOT=Join-Path $root 'baseline'
cd D:/zhixun-engine

# 1) 预注册（生成 engine_stream_r5.json / _conservative.json + 记录 sha；已落盘，
#    重跑若内容相同则幂等；--force 仅限开发期）
.\.venv\Scripts\python.exe -X utf8 scripts\run_engine_round5_preregister.py

# 2) 离线因果回放（主策略矩阵 9 策略；先写 pre_registration.json 再训练）
.\.venv\Scripts\python.exe -X utf8 scripts\run_engine_round5_replay.py `
  --run-id engine-r5-replay-<UTCstamp>
# 2b) 离线 oracle 上界（13 次重训，仅诊断）
.\.venv\Scripts\python.exe -X utf8 scripts\run_engine_round5_replay.py `
  --strategies S0_control_r4_clip5,S9_oracle_online_histgb_cond `
  --run-id engine-r5-oracle-<UTCstamp>

# 3) 正式 stream（主；rule；约 82 s）
.\.venv\Scripts\python.exe -X utf8 scripts\run_unified_harness.py stream --task C `
  --config configs\drift\engine_stream_r5.json --decision-policy rule `
  --out-root outputs\experiments\d5r5-engine --experiment-id engine-r5-main-<UTCstamp>

# 3b) 正式 stream（保守）
.\.venv\Scripts\python.exe -X utf8 scripts\run_unified_harness.py stream --task C `
  --config configs\drift\engine_stream_r5_conservative.json --decision-policy rule `
  --out-root outputs\experiments\d5r5-engine --experiment-id engine-r5-conservative-<UTCstamp>

# 4) 图表 + 逐事件对照表
.\.venv\Scripts\python.exe -X utf8 scripts\run_engine_round5_report.py

# 5) 红线核验
.\.venv\Scripts\python.exe -X utf8 scripts\round4_verify.py `
  --run outputs\experiments\d5r5-engine\engine-r5-main-20261113T023345 `
  --run outputs\experiments\d5r5-engine\engine-r5-conservative-20261113T023525 `
  --out outputs\experiments\d5r5-engine\engine-r5-verify-<UTCstamp>
```

## 12. 产物索引

| 路径 | 内容 |
|---|---|
| `src/zhixun_engine/tasks/engine_rul/round5.py` | 工况识别/归一化、30 周期通用摘要、`temporal_histgb_cond` / `cond_residual` / `unitrel_cond`、stream 钩子（r4 族委托） |
| `scripts/run_engine_round5_replay.py` | 离线因果回放（9 策略 + oracle + 根因 + E0' + seen/unseen + 图） |
| `scripts/run_engine_round5_preregister.py` | stream 配置预注册生成（冻结字段断言 + sha 记录） |
| `scripts/run_engine_round5_report.py` | 正式 run 图表与逐事件对照表 |
| `configs/drift/engine_stream_r5.json` | 主预注册配置（presets[0]=`engine-temporal-histgb-cond-r5`；sha `70fc667e…`） |
| `configs/drift/engine_stream_r5_conservative.json` | 保守预注册配置（presets[0]=`engine-temporal-histgb-cond-residual-r5`；sha `5b91d3c6…`） |
| `outputs/experiments/d5r5-engine/engine-r5-main-20261113T023345/` | **正式主 run**：result/checks/per_event_table/decisions/gates/monitoring/rollbacks/seals/candidates |
| `outputs/experiments/d5r5-engine/engine-r5-conservative-20261113T023525/` | **正式保守 run** |
| `outputs/experiments/d5r5-engine/engine-r5-replay-02/` | 离线回放主矩阵（10/10 checks；pre_registration/result/tables/figures） |
| `outputs/experiments/d5r5-engine/engine-r5-oracle-01/` | 离线 oracle 上界（13 次重训，仅诊断） |
| `outputs/experiments/d5r5-engine/engine-r5-report-20261112T183749Z/` | 正式 run 图表（见下）与逐事件对照 |
| `outputs/experiments/d5r5-engine/engine-r5-prereg-20261112T182747Z/` | stream 预注册记录（两配置 sha + 离线证据 sha + 冻结字段断言） |
| `outputs/experiments/d5r5-engine/engine-r5-verify-20261113T023654/` | 红线核验（PASS） |
| `outputs/experiments/d5r5-engine/engine-r5-main-20261113T022751/`、`…022945/` | **失败 run 证据保留**（§8 回滚 bug） |

图表（`engine-r5-report-20261112T183749Z/figures/`）：

| 文件 | 内容 |
|---|---|
| `per_fd_metrics.png` | dev / FD002 / FD004 / FD003 门控 RMSE：E0 vs 主 E2 vs 保守 E2 |
| `per_event_rmse.png` | 12 dev 事件逐事件 RMSE 折线（E0 / 主 / 保守） |
| `strategy_comparison.png` | 9 策略 dev pooled 与 FD003 门控相对变化（离线因果回放，同预算） |
| `rul_trajectories.png` | 3 台整机 RUL 轨迹（FD002 u216 unseen / FD004 u200 unseen / FD003 u96 门控）：truth vs E0 vs 主 E2（取自正式 run 封存预测） |

## 13. 需授权 / 下一轮清单（如实报告）

1. **trigger 语义扩展（需 Lead 批准，最小改动）**：为 `regression_stream_driver`
   增加可选 `trigger` 钩子（`trigger_rule.custom_trigger_module`），默认无钩子时
   行为与 r4 完全一致（现有语义）。有此钩子后可在同 3 候选/2 晋升预算内实现
   “固定周期/支持数触发”（离线诊断 S6 −5.22%、S8 −5.01%、oracle 上界 −10.20%），
   预计可把在线 dev pooled 从 50.12 再压到 49 左右；本轮**未改**共享语义。
2. **候选制品平台化**：当前 HistGB 候选为自包含 npz + 主环境 custom predict
   hook，不是官方 `contest.cpu-mlp.v1` 格式；若要在官方 worker/镜像链路使用，
   需平台侧等价实现或固化（与 r4 结论一致）。
3. **官方评分规则（Q07）**：本地 RMSE/MAE/高估率/P95 为预注册口径，非官方成绩；
   `MAINTAIN/INSUFFICIENT` 不等于平台结论。
4. **Qwen 决策路径**：本轮 `qwen_calls=0`；真实证据授权仍缺（由 qwen-opt 任务负责）。
5. **dev-07 单事件恶化**：主策略在 FD004 首个批次出现 +3.84%（已回滚+重训恢复）。
   若追求 verdict=IMPROVE 的严格守卫，下一轮可预注册“工况切换守卫”候选
   （例如在推理侧对 unseen 工况组合降权/回退官方输出），本轮保守配置已给出
   verdict=IMPROVE 的可选路线。
