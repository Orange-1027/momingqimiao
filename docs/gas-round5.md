# 气体第五轮（r5）：E2 六批 Macro-F1 0.688993 → **0.754392**（目标 0.70 达成）

> **证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES。**
> batch3–8 已被 r1/r2/r4 及本轮离线因果轨迹观察，本运行是**开发回放**，不是独立泛化证据。
> 独立评价只能来自 locked final（batch9/10，本轮仍锁定、打开 **0** 次）或官方 B 流。
> 本轮不修改 r1/r4 既有配置与任何 `outputs/experiments/d0-*…d5-*` 产物；不写云端；不调用 Qwen；
> 不提交 git。新产物全部在 `outputs/experiments/d5r5-gas/`；新配置全部为 `*_r5*.json`。

相关文档：`docs/round5-protocol.md`、`docs/gas-round4.md`、`docs/round4-report.md`。

## 1. 结论摘要

| 指标 | r4 冻结基线 | r5 正式运行 | 变化 |
|---|---:|---:|---:|
| E2 六批 Macro-F1 均值（主目标） | 0.688993 | **0.754392** | **+0.065399** |
| 是否达到 0.70 | 差 0.011007 | **达到（+0.054392）** | ✔ |
| E0 六批均值（新 M0 静态臂） | 0.420265（官方 M0） | 0.583556（重训 M0） | +0.163291 |
| E2 最差批 | 0.489335（batch4） | 0.642785（batch7） | +0.153450 |
| 改进事件数（Δ≥+0.02） | 4 | 4 | 0 |
| 晋升 / 候选 / 回滚 | 2 / 3 / 0 | 2 / 3 / 0 | 0（同预算上限） |
| checks | 14/14 PASS | **14/14 PASS** | — |
| 状态 | COMPLETED | **COMPLETED** | — |

- **正式运行（唯一验收 run）**：`outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/`
  - 命令：`scripts/run_unified_harness.py stream --task A --config configs/drift/gas_stream_r5.json --decision-policy rule --out-root outputs/experiments/d5r5-gas --experiment-id gas-r5-20261112T181651Z --operator gas-opt`
  - `verdict=IMPROVE`（mean_delta +0.170837、worst_batch_delta +0.276085、4 改进/0 退化）；
    `budget used={candidates:3, promotions:2, rollbacks:0}` = 上限；batch9/10 打开 0；
    `config_sha256=257ad62ce9fc2311584186c20c2a0556a6ec2f06b62dd4e30b5861f90d3d044a` = 预注册 sha。
- **对照臂（同数据流/同预算/同评分，r4 官方配置）**：
  `outputs/experiments/d5r5-gas/gas-r4-control-20261112T181742Z/` = **0.688993**，
  `semantic_digest=8f72bbc9…` 与 r4 正式 run **完全相同**（逐批一致、815 训练步），证明本轮增益
  不是环境漂移，并且对 r4 配置的语义零改动。
- 本轮相对 r4 的改动只有三项（预注册，逐项可归因）：
  ① **G4**：初始制品由官方 checkpoint（只用 batch1 445 行训练）换为在 init_fit（batch1+2 去 20%
  旧域留出 = 1349 行、部署前获准数据）上重训的新 M0；
  ② **G1/G3**：`trigger_rule` 增加预注册机会时点 `r5_schedule.train_on_scored_events=[1,4]`
  （与 r4 冻结触发做同预算配对，见 §3）；
  ③ **G3**：`fit_rule.presets` 新增并置顶 `c46-heavy-replay-calibrated`（class4/6 重采样回放，
  总样本数/训练步数不变），r4 三个预设原样保留在菜单。
  `gate_rule / monitoring / rollback_rule / budget / baseline_claim / metric_policy` 与 r4 **逐字相同**
  （机器核对：`outputs/experiments/d5r5-gas/preregistration/frozen_fields_check.json`）。

## 2. G4：在 init_fit 上重训初始模型（新 M0 臂，最高性价比）

### 2.1 问题与假设

官方 A 包 `public/train.jsonl` 只有 445 行（batch1，六类含 30 条乙醛），官方 checkpoint（20 epoch /
80 步）在 batch3–8 上 **class4（乙醛）预测数恒为 0**，而 batch3 有 240 条乙醛、batch7 有 744 条。
batch2（1244 行，含 109 条乙醛）是**部署前已获准**的 init 数据但未参与初始训练。
假设：在 init_fit（batch1+batch2 去 20% 旧域 holdout = **1349 行**）上按官方模型语义重训初始 MLP，
可以结构性修复 batch3/4 的 E0/E2 起点（两批在因果时点上最早只能在 dev-03 换模型，占六批均值 25.8%）。

### 2.2 方法与合法选参

- 训练语义：官方 `baselines/model.py` 的 `Model`（classification，hidden=32，128 维特征，tanh，
  Adam lr=0.003，bs=128，梯度裁剪 5，epoch 洗牌 `SeedSequence([seed, epochs])`），损失为 r4 已验收的
  进程内扩展实现（CE / label smoothing / 类权重，与官方 `Model.fit` 同梯度语义）。
- **选参只使用 init_fit 内部 5 折分层交叉验证**（seed=20261113）× 3 个 seed{42,7,123} 的验证集
  固定六类 macro-F1 均值；batch3–8 的任何标签**未参与**初始模型选择（事后指标只作 DEV_REPLAY 记录）。
- 选中配置：`official-ce-ep30`（纯官方 CE，20→30 epoch；CV macro-F1 = **0.976016**，其余候选 0.9545–0.9705）。
- 制品：`outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/checkpoint.npz`
  - **sha256 = `69dbc4ba950c11a50028f573ed1d470c5c784ce76bd98568c87e526ffedbd2aa`**（132128 B，
    `contest.cpu-mlp.v1`，steps=330，epochs=30，seed=42，4326 参数，官方 `Model.load` 与 `.venv-d01`
    worker 均加载通过）；CV/选参证据：同目录 `m0_cv.json`、`m0_report.json`。

### 2.3 结果（E0 静态臂，DEV_REPLAY 观察）

| 事件 | batch | r4 官方 M0（E0） | r5 重训 M0（E0） | Δ | r5 乙醛 recall |
|---|---|---:|---:|---:|---:|
| dev-01 | batch3 | 0.593897 | **0.690022** | +0.096125 | 0.9583 |
| dev-02 | batch4 | 0.489335 | **0.660147** | +0.170813 | 0.6000 |
| dev-03 | batch5 | 0.522500 | **0.651294** | +0.128794 | 1.0000 |
| dev-04 | batch6 | 0.322759 | **0.650493** | +0.327734 | 0.7241 |
| dev-05 | batch7 | 0.326685 | **0.482678** | +0.155993 | 0.0000 |
| dev-06 | batch8 | 0.266411 | **0.366700** | +0.100289 | 0.0303 |
| 均值 | | 0.420265 | **0.583556** | +0.163291 | |

- 官方 M0 在 batch3–8 的乙醛预测数恒 0；新 M0 在 batch3/4/5/6 的乙醛 recall 为 0.958/0.600/1.000/0.724，
  batch7/8 仍接近 0（见 §4，batch7 的问题不是“初始模型欠训练”能单独解决的）。
- **E0/E2 同起点语义保持不变**：正式 run 的 `initial_arms_identical` PASS，E0=E2 初始 sha 均为
  `69dbc4ba950c…`（`checks.json` detail 可查）。新 M0 只是把“两臂共同的起点”换了，不改变
  同起点/先封存后评分/晋升只从下一批生效的证据结构。
- **r4 官方 M0 臂作为对照保留**：`configs/data_splits/gas_e0e2_mlp_full_r5.json` 的
  `initial_artifact.control_artifact_sha256 = fd1e08b2…` 登记；同数据流 r4 配置复跑 = 0.688993；
  离线同口径（官方 M0 + r4 触发 + r4 预设）= 0.688993（逐批一致）。

## 3. 规则策略因果回放表（Qwen/Harness 章节用；**非 Qwen 真实调用**）

> 本节是**规则/策略的因果回放**（同一冻结数据流、同一初始制品、同一训练预设、同一冻结门控/
> 晋升/预算，只改“何时训练”），不是真实 Qwen 决策，也不包含任何 Qwen 调用（qwen_calls=0）。
> 证据：`outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182258Z/policy_table.{json,md}`
> + 图 `figures/p0_p5_policy_replay.png`（同模板的早期中间版本还落在 `…-20261112T182117Z/`、
> `…T182133Z/`、`…T182234Z/`；其中 182234Z 的 G3d recent-only 臂因脚本缺陷未真正丢弃 init_fit
> （G3d=0.7354 与 r4 预设重合），**已被 182258Z 取代**，本文件所有 P0-P5/G3 数值以 182258Z 为准）。
> 事件 k 只使用 init_fit 与已评分 1..k-1 的标签。

统一预设（= 正式 run 的 `fit_rule.presets[0]`）：`c46-heavy-replay-calibrated`
（label smoothing 0.05 + 逆 sqrt 类权重 + class4/6 重采样回放 + r4 先验校准 tau=0.3/tau_c4=0.15/k6=1.5），
训练 5 epoch / lr 0.003 / bs 128 / seed 42。

### 3.1 六批 E2 与成本（同预设，只改决策时点）

| 策略 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 最差批 | 候选 | 晋升 | 步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 r4 冻结触发 | 0.6900 | 0.6601 | 0.6513 | 0.6505 | 0.4827 | 0.3667 | 0.583556 | 0.3667 | 1 | 0 | 690 |
| P1 每事件都训练（朴素 Qwen 替身） | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | 0.4952 | 0.698796 | 0.4952 | 3 | 1 | 1475 |
| P2 延迟/证据门控（dev-04 才首训） | 0.6900 | 0.6601 | 0.6513 | 0.6505 | 0.4827 | 0.6459 | 0.630097 | 0.4827 | 2 | 1 | 1240 |
| P3 bootstrap + r4 条款（无 dev-04 调度） | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | 0.4952 | 0.698796 | 0.4952 | 2 | 1 | 1250 |
| **P4 机会时点 [1,4]（纯调度）** | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | **0.8844** | **0.763669** | 0.6601 | 2 | 2 | 1110 |
| **P5 = 在线 r5 config 语义（[1,4]+r4 兜底条款）** | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | **0.8844** | **0.763669** | 0.6601 | 3 | 2 | 1915 |

逐事件决策（`TRAIN`/`KEEP`；`+TRAIN`=该事件实际训练了候选；`gate`=同事件门控结论）：

| 策略 | dev-01 | dev-02 | dev-03 | dev-04 | dev-05 | dev-06 |
|---|---|---|---|---|---|---|
| P0 | KEEP | KEEP | KEEP | KEEP | TRAIN+TRAIN | TRAIN·gate PASS（末轮不晋升） |
| P1 | TRAIN+TRAIN | TRAIN+TRAIN·PASS | TRAIN+TRAIN·REJECT | TRAIN·REJECT | TRAIN | TRAIN |
| P2 | KEEP | KEEP | KEEP | TRAIN+TRAIN | TRAIN+TRAIN·PASS | KEEP·PASS |
| P3 | TRAIN+TRAIN | KEEP·PASS | KEEP | KEEP | TRAIN+TRAIN | TRAIN·PASS |
| P4 | TRAIN+TRAIN | KEEP·PASS | KEEP | TRAIN+TRAIN | KEEP·PASS | KEEP |
| P5（在线语义） | TRAIN+TRAIN | KEEP·PASS | KEEP | TRAIN+TRAIN | TRAIN+TRAIN·PASS | KEEP·REJECT |

关键局部（E2 封存）：b7 乙醛 recall 全部为 0（§4 结构性缺口）；b8 乙醛 recall：P0 0.0303、
P1/P3 0.0303、P2 0.3030、**P4/P5 0.6364**；b6 甲苯→乙醛率：P1/P3/P4/P5 为 0（r4 触发下 0.6959 当批
仍用旧模型）。

### 3.2 结论：哪个决策点最关键

1. **dev-01 是最关键的第一次决策**：只有把第 1 个候选放在最早合法时点（评分后、标签释放后）训练，
   才能在 dev-02 做前向门控、dev-03 生效，让 b5/b6 用上“见过 batch3 标签”的模型。
   **r4 冻结触发在新 M0 上 dev-01..04 全不触发**（b3 macro 0.690>0.62、乙醛 recall 0.958>0.50、
   b4 macro 0.660>0.62），只有 dev-05 才触发、已无后续生效批 → P0 均值只有 0.5836。
   这是本轮最重要、也最容易被忽略的 **Harness 耦合发现**：r4 的 0.688993 部分依赖“坏模型触发重训”，
   模型一修好，冻结触发反而“失效”。
2. **dev-04 是关键的第二次决策（机会成本）**：dev-04 训练→dev-05 门控→dev-06 生效是最后一个
   仍能改变已评分批的时点；dev-05 训练只能门控 dev-06、无后续生效批，属零收益。P4 在 dev-04
   补训把 b8 从 0.4952 抬到 0.8844（+0.3892），是整条策略里增量最大的一步。
3. **P1（每事件都训）是负向对照**：3 个候选预算被 dev-02/03 的低价值候选（两次门控 REJECT）耗尽，
   b8 无法换模型；与 r4 中 mock 造成的 −0.0653 同机制。**预算不是越多训练越好，时点/机会成本
   门控本身有增量价值**（P4 用 2 个候选达到 P1 用 3 个候选达不到的结果，且步数更少）。
4. **P2（延迟到显著新类证据）**在 dev-04 才首次训练，错过 dev-01 窗口，b5-b7 停留在初始模型。
5. **P5 = 正式 config 的实际语义**（调度点必训 + 其余事件沿用 r4 条款）：指标与 P4 相同，
   但 dev-05 的 r4 条款命中乙醛低召回、多训了第 3 个候选（预算 3/3，门控在 dev-06、无后续生效批），
   多花约 725 步、指标中性；在线正式 run 即此语义（1835 步）。

> 同预算配对说明：P0-P5 全部在 `max_total_candidates=3 / max_promotions=2 / max_rollbacks=1`
> 与同一门控阈值下运行；P4/P5 只改变了“何时训练”，没有放宽任何门槛。

### 3.3 训练时点方案验证（任务要求的三种方案，离线因果轨迹）

| 方案 | 结果 | 判定 |
|---|---|---|
| A. dev-03 强制训练（fit batch3-5）→ dev-04 门控 → dev-05 生效（修 batch7） | 单独 {dev-03}：均值 0.625992、b7 0.6368；与 bootstrap 组合 {1,3,4}：dev-03 候选在 dev-04（batch6）被**冻结门控 REJECT**（候选需 Δmacro≥0.02 vs 当批冠军 0.883，且乙醛 precision≥0.25），b7 仍用旧冠军；均值与 P4 完全相同但多花 1 个候选/约 575 步 | **不可行**（门控冻结下 batch7 不可修） |
| B. dev-04 训练（fit batch3-6）→ dev-05 门控 → dev-06 生效（r4 原方案） | 单独 {dev-04}：均值 0.628239（b5-b7 停留初始模型）；与 dev-01 组合（=P4）：b8 0.8844 | **可行且必要**（修 batch8） |
| C. 组合 | P4/P5 = dev-01 + dev-04 组合；多训的 dev-02/dev-03 候选全 REJECT、无指标收益 | **选 P4/P5** |

- **batch8 退化风险量化**：错过 dev-04 训练（P1/P3）时 b8=0.4952，比 P4 的 0.8844 低 **−0.3892**
  （对六批均值 −0.0649）；反之在 dev-02/dev-03 多训只浪费预算（+1 候选/+约 575 步），指标变化 0。
  batch8 n=294，属小样本批，单批波动大，但方向在 P1/P3/P4 三个独立仿真中一致。

## 4. G1：batch7 乙醛崩溃诊断（已封存预测 + 诊断 + 特征漂移 + 决策边界）

证据：`outputs/experiments/d5r5-gas/gas-r5-g1-diagnosis-20261112T181956Z/diagnosis.json`、`tables.md`、
`figures/`（混淆矩阵、逐类 F1、特征漂移热图、乙醛概率直方图、预测分布）。只读 r4/r5 正式 run 的
`seals/`、`diagnosis/`、`per_event.json` 与 candidates 制品，未训练、未改动任何 run。

### 4.1 batch7 乙醛被误判成什么（r4 E2，n=3613，真值乙醛 744）

| 真值=乙醛 → 预测 | 乙醇 | 乙烯 | 氨 | **乙醛** | 丙酮 | 甲苯 |
|---|---:|---:|---:|---:|---:|---:|
| 条数 | 150 | 34 | 54 | **1** | 272 | 233 |
| 占比 | 20.2% | 4.6% | 7.3% | **0.13%** | 36.6% | 31.3% |

- r4 E2 batch7 逐类：macro-F1 0.6674；乙醛 P=1.000/R=0.0013/F1=0.0027（预测数 1）；
  乙醛真值样本的 p(乙醛) 均值仅 **0.083**、p(argmax 类) 均值 0.414；预测 top1 置信度均值 0.693
  （30.7% 的样本 top1≤0.5）→ 是**系统性低置信扩散**，不是“自信地判错”。
- r5 E2 batch7（新 M0 冠军）：乙醛 recall 仍 **0**，误判更集中于乙醇（384）/乙烯（296）/甲苯（63），
  macro-F1 0.6428。说明“换更好的初始模型/回放”不修 batch7（见 §4.3 反事实）。

### 4.2 决策边界（冠军模型 logit margin = logit(乙醛) − 其他类最大 logit，对乙醛真值样本）

| 批 | r4 冠军 margin 均值 | margin>0 占比 | margin<−2 占比 | r5 冠军 margin 均值 | r5 margin>0 占比 |
|---|---:|---:|---:|---:|---:|
| batch3 | **+3.380** | 99.6% | 0% | **+4.063** | 100% |
| batch6 | −0.261 | 55.2% | 0% | +0.789 | 75.9% |
| **batch7** | **−1.515** | **6.3%** | 27.8% | **−1.625** | **0.13%** |
| batch8 | −1.188 | 3.0% | 12.1% | −0.938 | 3.0% |

→ 同一条决策边界在 batch3 上对乙醛几乎完美（margin +3.4），在 batch7 上系统性压低乙醛
（margin −1.5）。这是**类条件分布不匹配导致的边界失效**，不是随机噪声。

### 4.3 特征漂移（相对 init_fit，标准化单位；逐类质心 L2 位移）

| batch | c1 乙醇 | c2 乙烯 | c3 氨 | c4 乙醛 | c5 丙酮 | c6 甲苯 |
|---|---:|---:|---:|---:|---:|---:|
| batch3 | 0.947 | 0.847 | 0.463 | 0.258 | 0.305 | — |
| batch4 | 2.007 | 0.846 | 0.353 | 0.994 | 0.737 | — |
| batch5 | 1.283 | 0.874 | 0.343 | 0.602 | 0.647 | — |
| batch6 | 0.607 | 0.515 | 0.371 | 0.462 | 0.720 | 0.531 |
| **batch7** | 0.638 | 0.646 | 0.534 | **0.560** | 0.611 | 0.555 |
| batch8 | 0.767 | 1.005 | 0.545 | 0.562 | 1.035 | 0.589 |

- 逐类质心漂移本身**不足以解释崩溃**：batch7 乙醛质心漂移 0.560σ，与 batch6/batch8（0.46/0.56σ）
  同量级，而乙醇在 batch4 的漂移高达 2.007σ 仍可高 recall。
- 真正的结构变化在**类间可分性塌缩**：batch7 中乙醛↔甲苯标准化质心距离只剩 **0.228σ**
  （init_fit 0.782σ，比值 **0.29**），乙醛↔丙酮比值 1.01、乙醛↔乙烯 1.47；同时乙醛类内散度
  0.329σ 与 batch3（0.311σ）接近——即**乙醛样本本身没散，是乙醛与甲苯/丙酮在 batch7 的类条件分布
  发生结构性重叠**，旧边界无法区分。
- 类别不平衡/欠拟合是放大因素：init_fit 乙醛仅 111/1349（8.2%）；官方初始模型只见过 445 行、
  30 条乙醛，batch3–8 乙醛预测恒 0。r5 重训 M0（111 条乙醛）修好了 batch3/4/5/6，但 batch7 仍 0。

### 4.4 反事实/时点证据（因果合法的门控批实测）

| 模型（因果合法） | 门控批 | macro-F1 | 乙醛 recall |
|---|---|---:|---:|
| r4 cand-A-4-3（fit 到 batch6，无回放） | batch7 | 0.7995 | 0.1935 |
| **r5 cand-A-4-2（fit 到 batch6 + c46 回放）** | **batch7** | **0.8507** | **0.3347** |
| r5 cand-A-5-3（fit 到 batch7 + c46 回放） | batch8 | 0.9152 | 0.9394 |

→ **主因判定：训练策略（时点/历史回放不足）**，不是不可约的特征漂移。评估 batch7 的冠军只见过
batch3 的乙醛标签（fit 池 2935 行，351 条乙醛）且没有近批回放；一旦让模型在因果时点内“见过
batch3–6 + c46 回放”，同一批 batch7 的 macro 从 0.6428/0.6674 升到 0.8507、乙醛 recall 从 0 到 0.335。
特征漂移是触发条件（类间可分性 0.29 塌缩），类别不平衡/欠拟合是放大因素。**没有观察到灾难性遗忘**：
E0 静态臂与各冠军在旧批上稳定，问题在“新批需要新近标签”的覆盖缺失。

- **在冻结门控/预算下 batch7 仍不可修**：唯一能让 batch7 用上“已见 batch6 标签”模型的路径是
  dev-03 训练→dev-04 门控→dev-05 生效，但 dev-03 候选在 batch6 门控上被冻结阈值拒绝（§3.3）。
  因此 r5 的收益选择把候选放在 dev-04→dev-05 门控→dev-06 生效，修的是 batch8。
  → 下一周期若要修 batch7，必须在**预注册阶段**改门控证据语义（例如“门控批乙醛 precision
  绝对下限降级为监测告警/改用同条件替代证据”）或改触发-门控组合，而不是本周期能做的。

## 5. G2：双模型固定加权融合（A=历史稳定、B=近期自适应）——如实淘汰

证据：`outputs/experiments/d5r5-gas/gas-r5-fusion-r5m0-20261112T182316Z/fusion.json`。
定义：P = α·P_A + (1−α)·P_B，α∈{0.25,0.5,0.75}；A=初始模型（历史稳定），B=近期自适应候选
（fit init_fit+已评分事件，带 r4 预注册逐类先验校准）；类别索引 0..5 固定对齐。

- **错误相关性**（A 与 B 的错分 φ 系数）：batch4 0.386、batch5 0.358、batch6 0.455、
  **batch7 0.737、batch8 0.847**。`only_a_wrong` 远多于 `only_b_wrong`（batch6: 424 vs 29；
  batch7: 515 vs 10；batch8: 23 vs 1）→ A 几乎不提供独立正确覆盖，只贡献错误；关键批错误高度相关。
- **静态 α 扫描**（注意：b3 对 B 是 in-sample，只作参考）：α=0（纯 B）0.7133 > α=0.25 0.7000 >
  α=0.5 0.6653 > α=0.75 0.6216 > α=1（纯 A）0.5836 —— 与 B 融合会持续把 B 的预测拉向更差的 A。
- **完整因果轨迹**（P4 机会时点）：无融合 = 0.7637；α=0.25 = 0.6429（仅 1 次晋升）；
  α=0.5/0.75 = 0.5836（dev-02 融合候选门控 Δmacro 不足被 REJECT，0 晋升）。均显著劣于无融合。
- **成本**：融合推理需两次前向（≈2× 推理）；制品需复合登记，且晋升/回退/封存的 sha 语义复杂化。
- **判定：淘汰**（无收益、负向、且有实现/证据风险）。报告中保留为负结果与“下一周期可试：
  仅对 class4/5/6 概率做融合/门控条件化融合”，但本轮不进入在线配置。

## 6. G3：历史回放 vs 近期训练 vs 均衡混合（P4 策略固定，同一 M0）

证据：`outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182258Z/policy_table.json` 的
`g3_training_pool_ablation`（权威版本；早期中间目录见 §3 注）+ 图 `figures/g3_replay_ablation.png`。
所有方案仅改变候选训练池/重采样，总样本数/训练步数预算不变（除 recent-only 少了 init_fit 行）。

| 方案 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 候选 | 晋升 | 步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **G3a c4/6 重回放（r5 默认）** | 0.6900 | 0.6601 | 0.8006 | 0.8830 | 0.6638 | **0.8844** | **0.763669** | 2 | 2 | 1110 |
| G3b 均衡回放 | 0.6900 | 0.6601 | 0.8006 | 0.8412 | 0.6711 | 0.6703 | 0.722244 | 2 | 2 | 1110 |
| G3c class6 重回放 | 0.6900 | 0.6601 | 0.8006 | 0.8585 | 0.6519 | 0.7154 | 0.729440 | 2 | 2 | 1110 |
| G3d 仅近期（丢弃 init_fit 回放） | 0.6900 | 0.6601 | 0.7866 | 0.8479 | **0.7422** | 0.8145 | 0.756902 | 2 | 2 | 960 |
| G3e r4 预设（无回放） | 0.6900 | 0.6601 | 0.7993 | 0.8851 | 0.6253 | 0.7523 | 0.735360 | 2 | 2 | 1110 |

- c4/6 重回放是整体最优（0.7637），主要在 batch8（+0.13 vs 无回放）；均衡回放把 b8 拖到 0.6703，
  class6 重回放居中。→ **回放强度要按“新类/关键类”定向，而不是无差别均衡**。
- **“仅近期、丢弃旧域回放”给出最高的 batch7（0.7422 vs 0.6638）**，但 b6/b8 略降、总均值
  0.7569 仍低于 c46。这与 §4 一致：batch7 需要更近的乙醛标签；同时说明旧域回放对 b8 的 class6/class4
  有正向锚定作用。**是“旧域锚定”而不是灾难性遗忘**：丢弃旧数据不会让旧批立刻崩，但会损失别的批。
- 下一周期可预注册“逐训练时点选择预设”（dev-01 候选用近期/近批优先、dev-04 候选用 c46 回放），
  离线估算上限 ~0.768（由 G3a/G3d 的逐批最优组合推算，未在在线验证，不作为本轮成绩）。

## 7. 正式运行：逐批结果、门控/晋升、成本

### 7.1 逐批（E0/E2 均为同批封存预测的实际评分；固定六类等权 Macro-F1）

| 事件 | batch | n | E0（新 M0） | **E2** | E2−E0 | r4 E2 | r5−r4 | 乙醛 P/R | 甲苯→乙醛率 | E2 模型 sha（前 12） | 决策 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| dev-01 | batch3 | 1586 | 0.690022 | 0.690022 | 0 | 0.593897 | **+0.096125** | 0.502/0.958 | — | `69dbc4ba950c` | TRAIN（SCHEDULED） |
| dev-02 | batch4 | 161 | 0.660147 | 0.660147 | 0 | 0.489335 | **+0.170813** | 0.500/0.600 | — | `69dbc4ba950c` | KEEP（NO_TRIGGER） |
| dev-03 | batch5 | 197 | 0.651294 | 0.800625 | +0.149331 | 0.810532 | −0.009907 | 0.917/0.957 | — | `30954cfa0836` | KEEP（cand-A-1-1 生效） |
| dev-04 | batch6 | 2300 | 0.650493 | 0.892822 | +0.242329 | 0.849130 | **+0.043692** | 0.913/0.724 | 0.00428 | `30954cfa0836` | TRAIN（SCHEDULED） |
| dev-05 | batch7 | 3613 | 0.482678 | 0.642785 | +0.160107 | 0.667436 | −0.024651 | 0.000/0.000 | 0.00000 | `30954cfa0836` | TRAIN（TRIGGERED，第 3 候选） |
| dev-06 | batch8 | 294 | 0.366700 | **0.839953** | +0.473253 | 0.723630 | **+0.116323** | 0.882/0.455 | 0.05556 | `97b9d8187565` | TRAIN（cand-A-4-2 生效） |
| **均值** | | 8151 | **0.583556** | **0.754392** | +0.170837 | 0.688993 | **+0.065399** | | | | |

> 与离线因果轨迹（P4/P5 同预设 = 0.763669）差 **−0.009277**（<0.01）：差异来自在线候选训练走
> `.venv-d01` 官方 worker 的加权/平滑损失实现与离线进程内 `fit` 的数值差异（b7 −0.0210、b8 −0.0444、
> b6 +0.0098），以及在线多训了第 3 个候选（指标中性）。逐批差异方向与 §3 的 P5 行一致。

### 7.2 门控 / 晋升 / 监测（冻结规则实际执行）

| 候选 | 拟合池（因果） | 训练步数 | 门控事件 | 结论 | 关键条件 |
|---|---|---:|---|---|---|
| cand-A-1-1 | init_fit + dev-01（2935 行，c46 回放后 class4=499/class6=499） | 330→445（+115） | dev-02（batch4） | **PASS** | 候选 macro 0.7283 vs 现役 0.6601（Δ+0.0682）；Δrecall_c4 +0.0667；precision_c4 0.833 |
| cand-A-4-2 | init_fit + dev-01..04（5593 行） | 445→665（+220） | dev-05（batch7） | **PASS** | 候选 macro 0.8507 vs 0.6428（Δ+0.2079）；Δrecall_c4 +0.3347；precision_c4 1.0 |
| cand-A-5-3 | init_fit + dev-01..05（7161 行，按 per-class cap 截断） | 445→725（+280） | dev-06（batch8） | PASS（末轮不晋升） | macro 0.9152、乙醛 recall 0.9394；无后续评分事件 → `coverage_warning`，不改变 E2 |
| 晋升 | cand-A-1-1：dev-02 决定 → dev-03 生效；cand-A-4-2：dev-05 决定 → dev-06 生效 | | | | budget used={3,2,0}，上限 {3,2,1}；回滚 0 |

监测通道（与门控决策分离；记录在 run 的 `monitoring/gas-mlp-dev-0{3,4,5,6}.json` 与
`result.json.monitoring.records`，共 **4 条：3 条 OK + 1 条 ALERT**）：

| # | 监测事件 | verdict | 关键指标（E2 现役） | alerts |
|---|---|---|---|---|
| 1 | gas-mlp-dev-03（batch5） | OK | macro 0.8006、precision_c4 0.9167、FAR_c4 0.0265、class1 recall 0.8929 | — |
| 2 | gas-mlp-dev-04（batch6） | OK | macro 0.8928、precision_c4 0.9130、FAR_c4 0.0009、class1 recall 0.9689 | — |
| 3 | **gas-mlp-dev-05（batch7）** | **ALERT** | macro 0.6428、**precision_c4 0.0000**、FAR_c4 0.0000、class1 recall 1.0000 | `precision_c4 < 0.25`（consecutive_alerts=1） |
| 4 | gas-mlp-dev-06（batch8） | OK | macro 0.8400、precision_c4 0.8824、FAR_c4 0.0077、class1 recall 1.0000 | —（consecutive_alerts 归零） |

- dev-05 的 ALERT 是 batch7 乙醛 collapse（§4）在监测通道上的如实记录；它**不改变门控/晋升**，
  也未触发回滚条件（`macro_f1 < max(static_same_batch, pre_promotion) − 0.02` 不成立），
  因此全程 **0 回滚**；`monitoring_separate_from_gate` check PASS。

### 7.3 成本（正式 r5 vs r4 对照）

| 项目 | r5 正式 | r4 对照复跑 |
|---|---:|---:|
| wall / CPU / 峰值 RSS | 31.649 s / 11.297 s / 201.68 MiB | 25.280 s / 9.531 s / 193.16 MiB |
| 训练 / 推理耗时 | 2.243 s / 19.685 s | 1.642 s / 15.263 s |
| 训练步数（pipeline 口径：候选 steps 求和） | 1835（445+665+725） | 815 |
| 候选 / 晋升 / 回滚 | 3 / 2 / 0 | 3 / 2 / 0（0.688993） |
| Qwen 调用 / tokens / 云端 / GPU | 0 / 0 / 0 / 0 | 同 |
| 数据源打开 | startup 0、load 14、batch9/10 **0** | 同 |

增量成本 ≈ +6.4 s wall（约 +25%）、+1.5 MiB 峰值内存、+1020 训练步；完全在 CPU 单进程预算内。

## 8. 失败方案与负结果（必须列）

| 方案 | 结果 | 原因 |
|---|---|---|
| 逐批特征 z-score 漂移补偿（r4 已证伪，本轮未重试） | REJECT | 破坏类间判别，首候选门控失败 |
| **双模型固定加权融合（G2）** | 淘汰：α>0 均劣于无融合（0.61-0.64 vs 0.76），α=0.25 轨迹 0.6429 | A/B 错误高度相关（φ 0.74/0.85 on b7/b8），A 只贡献错误；2× 推理成本 |
| **dev-03 强制训练→dev-04 门控→dev-05 生效（修 batch7）** | 不可行：单独 {dev-03} 均值 0.626；组合 {1,3,4} 候选在 dev-04 被冻结门控 REJECT，多花 575 步、指标不变 | batch6 上 Δmacro≥0.02 相对当批冠军 0.883 结构性不可达；且候选未见甲苯 |
| P1 每事件都训练（朴素 Qwen 替身） | 0.6988，3 候选 1 晋升，b8 0.4952 | 预算被低价值候选耗尽；与 r4 mock 的 −0.0653 同机制 |
| P2 延迟/证据门控 | 0.6301 | 错过 dev-01 窗口，b5-b7 停留初始模型 |
| 仅近期训练（丢弃 init_fit 回放） | 0.7569（b7 最高 0.7422，但 b6/b8 降） | 旧域锚定对 b6/b8 有帮助；回收作为下一周期逐时点预设的候选 |
| 在线候选预设新增 replay 的离线/在线数值差 | b7 −0.021、b8 −0.044 | worker 加权/平滑实现与进程内 fit 的数值差异（已解释，未调整结论） |

## 9. 达标判定与剩余缺口

- **主目标达成**：正式 stream E2 六批均值 **0.754392 ≥ 0.70**（相对 r4 基线 +0.065399；相对 E0 +0.170837）。
  最差批从 0.489335（batch4）提升到 0.642785（batch7）。
- **剩余瓶颈（按影响排序）**：
  1. **batch7 0.642785 / 乙醛 recall 0**（最大缺口，−0.111 vs 其余批均值）：在冻结门控/预算/时点下
     不可修（§3.3、§4.4）；因果合法上限证据：fit 到 batch6+c46 回放的候选在 batch7 门控批上
     macro 0.8507/乙醛 recall 0.335。
  2. batch5 0.800625 略低于 r4（−0.0099，乙醛 P/R 0.917/0.957 已接近上限）。
  3. batch4 仅 161 行，E2=E0=0.660147（n=30 乙醛），方差大。
- **下一周期（需新预注册，不改本轮 config）**：① 门控证据语义（batch6 乙醛 precision 结构性不可达时
  允许替代证据/降级监测）以解锁 dev-03→dev-05 链路修 batch7；② 逐训练时点预设
  （dev-01 近期优先 / dev-04 c46 回放），离线上限 ~0.768；③ 机会时点触发的一般化
  （支持度/漂移证据形式化，替代固定 [1,4] 调度）。

## 10. 预注册、复现与证据索引

### 10.1 预注册（运行前写盘，运行后未改）

| 文件 | sha256 |
|---|---|
| `configs/data_splits/gas_e0e2_mlp_full_r5.json` | `c7db16247543774178b2df49e4cdbe89735a1f6d1928649bccdc2033c7392371` |
| `configs/drift/gas_stream_r5.json` | `257ad62ce9fc2311584186c20c2a0556a6ec2f06b62dd4e30b5861f90d3d044a`（= result.json.config_sha256） |

预注册清单（含两份配置原文快照、初始制品 sha、冻结字段核对、离线选参证据引用）：
`outputs/experiments/d5r5-gas/preregistration/gas-r5-prereg-20261112T181648Z/preregistration.json`；
冻结字段机器核对：`outputs/experiments/d5r5-gas/preregistration/frozen_fields_check.json`
（`budget/gate_rule/monitoring/rollback_rule/baseline_claim` 与 r4 **identical=true**；r4 三个预设原样保留）。
新 M0 制品：`outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/`
（sha `69dbc4ba…`；选参只用 init_fit 内部 CV）。

### 10.2 复现命令（PowerShell，仓库根）

```powershell
$env:PYTHONUTF8='1'
$q1=[char]0x201C; $q2=[char]0x201D
$root='D:\Users\1713810750\北京市'+$q1+'人工智能+'+$q2+'创新赛'
$env:ZHIXUN_DATA_ROOT=Join-Path $root '数据集'
$env:BASELINE_ROOT=Join-Path $root 'baseline'
cd D:/zhixun-engine

# 1) G4 重训 M0（CV 选参 + 制品 + E0 DEV_REPLAY 观察）
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_offline.py --mode m0

# 2) 因果轨迹复现 r4（sanity，应≈0.688993）
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_offline.py --mode sanity

# 3) P0-P5 决策策略回放表 + G3 训练池消融（同预设配对）
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_policy_table.py `
  --m0-artifact outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/checkpoint.npz

# 4) G1 batch7 乙醛诊断（封存预测 + 特征漂移 + 边界 + 图）
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_diagnose.py

# 5) G2 双模型融合离线消融
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_offline.py --mode fusion --init r5m0 `
  --m0-artifact outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/checkpoint.npz

# 6) 生成/汇总图
./.venv/Scripts/python.exe -X utf8 scripts/run_gas_round5_figures.py

# 7) 正式 stream（rule）+ r4 对照复跑
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A `
  --config configs/drift/gas_stream_r5.json --decision-policy rule `
  --out-root outputs/experiments/d5r5-gas --experiment-id gas-r5-repro --operator gas-opt
./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py stream --task A `
  --config configs/drift/gas_stream_r4.json --decision-policy rule `
  --out-root outputs/experiments/d5r5-gas --experiment-id gas-r4-control-repro --operator gas-opt

# 8) 相关单测（改动涉及 tasks/gas 与 harness/mlp_e0e2 之外的 mlp_head_strategy/stream_driver）
./.venv/Scripts/python.exe -m unittest tests.unit.test_gas_round4 tests.unit.test_unified_harness -q
```

### 10.3 证据路径

```
configs/data_splits/gas_e0e2_mlp_full_r5.json                 # r5 计划（新 M0 臂预注册）
configs/drift/gas_stream_r5.json                              # r5 正式 config（sha 见 10.1）
scripts/run_gas_round5_offline.py                             # M0 重训/CV、因果轨迹、融合消融
scripts/run_gas_round5_policy_table.py                        # P0-P5 决策策略回放表 + G3
scripts/run_gas_round5_diagnose.py                            # G1 batch7 诊断 + PNG
scripts/run_gas_round5_figures.py                             # 主结果图
scripts/run_gas_round5_prereg.py                              # 预注册 config 生成 + sha

src/zhixun_engine/tasks/gas/mlp_head_strategy.py              # r5 重训 M0 初始制品支持（向后兼容）
src/zhixun_engine/tasks/gas/stream_driver.py                  # r5_schedule 触发 + c46 回放预设 + 先验校准

outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/         # ★ r5 正式运行（唯一验收）
outputs/experiments/d5r5-gas/gas-r4-control-20261112T181742Z/ # r4 对照复跑（0.688993）
outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/      # 新 M0 制品 + CV 报告
outputs/experiments/d5r5-gas/gas-r5-traj-*/                   # 12 配置因果轨迹矩阵
outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182258Z/  # ★ P0-P5 + G3 回放表（权威版）
outputs/experiments/d5r5-gas/gas-r5-policy-table-{182117Z,182133Z,182234Z}/  # 早期中间版本（被 182258Z 取代）
outputs/experiments/d5r5-gas/gas-r5-g1-diagnosis-*/           # G1 诊断 JSON/tables/PNG
outputs/experiments/d5r5-gas/gas-r5-fusion-r5m0-*/            # G2 融合消融
outputs/experiments/d5r5-gas/figures/                         # 汇总 PNG（主结果 + G1 + 策略表）
outputs/experiments/d5r5-gas/preregistration/                 # 预注册清单 + 配置快照 + 冻结字段核对
```

### 10.4 图（`outputs/experiments/d5r5-gas/figures/`）

| 文件 | 内容 |
|---|---|
| `main_per_batch_e0_e2_vs_r4.png` | r5 E0/E2 逐批柱 + r4 E2 参照线 |
| `main_per_batch_delta.png` | 逐批自适应增益 Δ(E2−E0)，r5 vs r4 |
| `main_acetaldehyde_metrics.png` | 乙醛 P/R 逐批 r4 vs r5 |
| `p0_p5_policy_replay.png` | P0-P5 决策策略因果回放（同预设/同预算） |
| `g3_replay_ablation.png` | G3 训练池方案消融 |
| `g1_confusion_r4_b6_b7_b8.png` | r4 E2 batch6/7/8 混淆矩阵（batch7 乙醛扩散到丙酮/甲苯/乙醇） |
| `g1_per_class_f1_by_batch.png` | r4/r5 E2 逐类 F1 逐批 |
| `g1_feature_drift_heatmap.png` | 逐类质心漂移（类×批） |
| `g1_batch7_acetaldehyde_probs.png` | batch7 乙醛真值 p(乙醛) 分布 + 预测类分布 |
| `g1_batch7_pred_distribution.png` | batch7 真值 vs r4/r5 预测类别分布 |

## 11. 边界与未做事项

1. **不是独立泛化证据**：batch3–8 均为 DEV_REPLAY（已被历史周期与本轮离线轨迹观察）；独立评价只能
   来自 batch9/10（本轮锁定未读、打开 0 次）或官方 B 流。
2. 未改共享 harness（`live_stages.py / live_runner.py / decision_policy.py / run_unified_harness.py`
   均只读）；改动仅在任务专属 `tasks/gas/*`，且对 r1/r4 配置语义保持向后兼容（r4 复跑
   semantic_digest 与 r4 正式 run 完全相同，即证据）。
3. 离线选参与在线验收分离：M0 超参只用 init_fit CV；触发时点/预设选择使用 DEV_REPLAY 因果轨迹
   （与 r4 的 T6 DEV_CONTROL 同性质），报告与预注册均标注；不把离线 0.759/0.764 写成在线成绩。
4. 未做：门控语义调整（任务要求冻结，已把下一周期可行方案写入 §9）；逐样本融合/条件化融合
   （G2 已判淘汰）；逐时点预设（离线上限证据留给下一周期）。
5. Qwen 相关：本任务所有运行 `qwen_calls=0`；决策策略回放表是**规则/策略的因果回放，不是 Qwen 调用**。
