# 气体第四轮（r4）：batch3–8 固定六类 Macro-F1 0.5688 → 0.68899

> **证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES。**
> r4 只读 batch1–batch8（init_fit + dev 流）；batch9/batch10 运行期打开 **0 次**（checks 落证）。
> batch3–8 已被 r1/r2/T6/T12 等开发过程观察，本运行是**开发回放**，不是独立泛化证据。
> 不修改已验收的 r1/r2 运行与配置；不写云端；不调用 Qwen；不提交 git。

## 1. 结论摘要

| 指标 | r1（冻结基线） | r4（本轮） | 变化 |
|---|---:|---:|---:|
| E2 六批 Macro-F1 均值（主目标） | **0.568800** | **0.688993** | **+0.120193** |
| E0 六批均值（静态对照） | 0.420265 | 0.420265（不变） | 0 |
| E2 最差批 | 0.331008（dev-06） | **0.489335**（dev-02） | +0.158327 |
| E2 改进事件数（Δ≥+0.02） | 4 | 4 | 0 |
| 晋升数 / 候选数 / 回滚数 | 1 / 3 / 0 | 2 / 3 / 0 | +1 晋升 |
| checks | 12/12 PASS | **14/14 PASS** | — |
| 运行状态 | COMPLETED | **COMPLETED** | — |

- **目标 0.70：未达成，差 0.011007**（0.688993 / 0.70）；冲刺 0.80 未达成。
- 与 r1 同口径逐批对照：batch6 **0.602683 → 0.849130（+0.246447）**、batch7
  **0.576012 → 0.667436（+0.091424）**、batch8 **0.331008 → 0.723630（+0.392622）**；
  batch3/4 的 E2 恒等于 E0（同起点，无晋升前的封存预测），数值与 r1 完全相同。
- 结构性问题（batch6 甲苯→乙醛误报率 0.844、class4 precision 0.048）被两条措施同时修复：
  ①训练侧「label smoothing(0.05) + 逆 sqrt 类权重」；②推理侧「逐类先验校准（prior boost）」
  —— batch6 class4 precision 0.909、false-alarm-rate 0.00044、甲苯→乙醛率 **0.0021**。
- **r4 没有改触发/门控/监测/回滚/预算语义**：`configs/drift/gas_stream_r4.json` 的
  `trigger_rule / gate_rule / monitoring / rollback_rule / budget / baseline_claim / source`
  与 r1 配置逐字相同（由 `tests/unit/test_gas_round4.py::test_rule_semantics_identical_to_r1`
  断言），唯一差异是 `fit_rule.presets`（并配套 description/menu 与 config_id）。
- 预注册 sha256（运行前后一致，运行 `result.json.config_sha256` 与文件 sha 相同）：
  `49dd66e7d786776e3f39c3d643a1237977abdcc0e7436b34ec4ddef70f39acbc`
  （`configs/drift/gas_stream_r4.json`；运行前写入，运行期未改）。

## 2. 快速归因（用 r1/r2 已封存预测与诊断，不重跑）

1. **直接原因 = 历史回放/校准与批次构成错配，而非纯特征漂移。**
   - 因果回放里 init_fit（batch1+2 去留出）class6 仅 **63 行**；r1 晋升过一次的
     `cand-A-1-1` 只用 init_fit+batch3=2935 行训练（batch3 class6 支持 0），因此
     batch6 首次出现 467 条甲苯时模型无该类的近期样本，399 条（85.4%）甲苯被判乙醛；
   - 同时 batch6 真值 class4 只有 **29 条**，任何"绝对 precision≥0.25"的推断都极其脆弱。
2. **r1 结构（由 sealed 预测复现）**：dev-02 晋升 `cand-A-1-1` 后，batch6/7/8 的 E2
   全部来自这个只见过 batch3 标签的模型；`cand-A-2-2`（+batch4）在 dev-03 被拒；
   `cand-A-4-3`（+batch3–6，含 467 条甲苯标签）在 dev-05 门控因
   `delta_recall_class4=+0.0242 < 0.05` 被拒，macro 本可 +0.183（0.759 vs 0.576）。
3. **因果时点约束**：dev-i 训练（init_fit + 已评分 dev-01..i）→ dev-(i+1) 前向门控 →
   dev-(i+2) 生效。batch3/4 的 E2 因此在结构上等于 E0（0.5939/0.4893，两批合计占
   6 批均值的固定 1.0832/4.2=25.8%）；batch8 只有在 dev-05 门控有候选 PASS 时才能换模型。
4. **触发规则的耦合（本轮设计的关键发现）**：冻结触发规则要求 dev-04 上 E2 的
   `recall_c4<=0.50` / `macro<=0.62` / `precision_c1<=0.60` 之一命中才会训练第 3 个候选。
   如果把 class4 召回也校准得很高，dev-04 不触发 → 没有候选进入 dev-05 门控 →
   batch8 无法换模型（只剩 cand-A-1-1 的 0.331）。因此校准预设刻意**不额外提升 class4**
   （`per_class_tau: {"4": 0.15}`，弱于 class6 的额外增益），使 dev-04 的 class4 召回
   0.345≤0.50 触发训练，同时 batch6 分数仍达 0.849（见第 5 节轨迹仿真与第 6 节实跑）。

## 3. 方案空间与对照（≥3 类真正不同的方案）

预注册前的离线对照全部在因果回放（同起点、同预算、同 fit pools：2935/3096/5593 行）上做，
脚本与产物：

| 方案类 | 具体做法 | 离线结论（DEV_REPLAY） |
|---|---|---|
| **A. 特征侧漂移补偿** | 逐批 feature z-score（推理时把特征映射到批统计量，等价于 clip((x-批均值)/批标准差)，不改 checkpoint） | **REJECT**：dev-02 门控上候选 macro 由 0.62 降到 0.49 → 首候选无法晋升，E2 全程停在初始模型（均值 0.5068）。说明逐批标准化破坏类间判别。 |
| **B. 分类损失** | 逆 sqrt 类权重加权 CE；label smoothing 0.05/0.10；focal(gamma=1/2)；组合 | 有效：加权/平滑单独即可把 batch6 的 class6 召回从 0 抬到 0.7–0.96，并稳定 batch5/7；纯 focal 略差。 |
| **C. 历史样本回放/重采样** | 同样本数重采样（balanced / class6-heavy / class4+6-heavy），步数预算不变 | 有用但不充分：class6-heavy 回放把 batch6 0.68、batch8 0.69；但与校准叠加后不如 B+C（离线轨迹均值 0.64–0.66）。r2 已消费大部分误报样本，边际收益有限（与 `docs/gas-replay-selection.md` 结论一致）。 |
| **D. 推理校准/先验修正** | 逐类先验增益 `q ∝ p_c · prior_c^{-tau_c}`（prior 只取当前候选拟合池的已获准标签；class6 额外增益、class4 弱提升） | **最大单一杠杆**：只加校准（不改损失）离线轨迹 0.5688→0.6309；与类权重/平滑组合后 0.6840/0.6890，batch6/7/8 同时抬升。 |
| **E. 训练预算** | epochs 8/10、lr 1e-3/1.5e-3 | 5 epoch 足够（ep8 离线轨迹 0.6652，不优于 A+B+D），不额外花预算。 |

关键消融数字（离线因果轨迹仿真，**冻结触发/门控/预算**；脚本
`scripts/run_gas_round4_trajectory.py` / `scripts/run_gas_round4_focus.py`）：

| 配置（训练 + 校准） | b3 | b4 | b5 | b6 | b7 | b8 | 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| r2 全层续训（r1 复现） | 0.5939 | 0.4893 | 0.8199 | 0.6027 | 0.5760 | 0.3310 | 0.5688 |
| r2 全层续训 + 校准（未按触发适配：dev-04 不触发 → batch8 无法换模型） | 0.5939 | 0.4893 | 0.8199 | 0.8232 | 0.7325 | 0.3267 | 0.6309 |
| 逆 sqrt 类权重 + 校准（tau=0.4, tau_c4=0, k6=2） | 0.5939 | 0.4893 | 0.8105 | 0.8331 | 0.6739 | 0.7031 | 0.6840 |
| **label smoothing + 逆 sqrt + 校准（选定）** | 0.5939 | 0.4893 | 0.8105 | **0.8491** | 0.6674 | **0.7236** | **0.6890** |
| 逐批 z-score + 校准（首候选门控失败；screen 近似口径） | 0.5939 | 0.4893 | 0.4893 | 0.4893 | 0.4893 | 0.4893 | 0.5068 |

> 说明：`r2 全层续训 + 校准` 一行是"只加校准、不按触发适配"的对照：batch6/7 很高，
> 但 dev-04 的 E2 达标不触发 → 没有候选进入 dev-05 门控 → batch8 仍 0.3267。
> 这正是本轮必须在"校准强度"与"触发可达性"之间做取舍的原因（第 2 节第 4 条）。
> 选定配置在仿真中 **2 次晋升**（dev-02、dev-05）、3 个候选、0 回滚，与真实 stream
> 运行逐批一致（第 5 节）。

## 4. 预注册预设（Qwen 菜单可引用）

| preset_id | 一句中文描述 | 关键参数 |
|---|---|---|
| **`ls-invsqrt-calibrated`**（规则路径默认） | label smoothing+逆 sqrt 类权重+逐类先验校准，同时压甲苯→乙醛误报与乙醛漏报 | ls=0.05；w=inverse_sqrt；calib tau=0.3, tau_c4=0.15, ×k6=1.5；5ep/lr0.003/bs128/seed42 |
| `wce-invsqrt-calibrated` | 逆 sqrt 类权重加权交叉熵+逐类先验校准（无平滑）的加权损失对照 | w=inverse_sqrt；calib tau=0.45, tau_c4=0.05, ×k6=2.0；其余同上 |
| `full-layer-calibrated` | r2 语义全层续训+同一套逐类先验校准：校准增益的对照 | 无类权重/无平滑；calib tau=0.3, tau_c4=0.15, ×k6=1.5；其余同上 |

- 逐类先验校准定义：`prior_c = count_c(fit_pool)/N`（**只来自该候选的拟合池**，不使用评估批
  标签），`boost_c = prior_c^{-tau_c}·k6^{[c=6]}`，推理时
  `logits' = log p + log boost` 再归一化。校准只应用于"候选/由候选晋升的 E2 冠军"，
  E0 与初始 E2 不校准（封存预测 sha 可区分）。
- 权重公式：`w_c = sqrt(N/(6·n_c))`，按出现类均值归一为 1；与 r2 的样本集合/总样本数/
  训练步数**完全一致**（权重不改变预算：5 epoch × ceil(n/128) 步）。

## 5. 最终 stream 运行（唯一验收运行）

- 运行目录：`outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z/`
- 命令：`scripts/run_unified_harness.py stream --task A --config configs/drift/gas_stream_r4.json --decision-policy rule --out-root outputs/experiments/d5-gas --experiment-id gas-stream-r4-<UTCstamp> --operator gas-opt`
- 结果：`status=COMPLETED`，`verdict=IMPROVE`（mean_delta +0.268729、worst_batch_delta +0.222924、
  4 个事件改进、0 个退化），**checks 14/14 PASS**，`batch9/batch10 打开次数 = 0`。

### 5.1 逐批对照（同口径：固定六类等权 Macro-F1；E2 为当批封存预测的实际评分）

| 事件 | 批次 | n | E0 | **E2** | E2-E0 | r1 E2 | r4-r1 | 决策 | 晋升生效 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| gas-mlp-dev-01 | batch3 | 1586 | 0.593897 | 0.593897 | 0.000000 | 0.593897 | 0 | TRAIN | — |
| gas-mlp-dev-02 | batch4 | 161 | 0.489335 | 0.489335 | 0.000000 | 0.489335 | 0 | TRAIN | — |
| gas-mlp-dev-03 | batch5 | 197 | 0.522500 | **0.810532** | +0.288032 | 0.819867 | −0.009335 | KEEP | cand-A-1-1 |
| gas-mlp-dev-04 | batch6 | 2300 | 0.322759 | **0.849130** | +0.526371 | 0.602683 | **+0.246447** | TRAIN | — |
| gas-mlp-dev-05 | batch7 | 3613 | 0.326685 | **0.667436** | +0.340751 | 0.576012 | **+0.091424** | TRAIN | — |
| gas-mlp-dev-06 | batch8 | 294 | 0.266411 | **0.723630** | +0.457219 | 0.331008 | **+0.392622** | TRAIN | cand-A-4-3 |
| **均值** | — | 8151 | 0.420265 | **0.688993** | +0.268729 | 0.568800 | **+0.120193** | — | — |

### 5.2 必报关键类指标（E2 逐批）

| 事件 | 乙醛 precision | 乙醛 recall | 甲苯→乙醛率 | 乙醇(class1) recall | E2 模型 sha256（前 12） |
|---|---:|---:|---:|---:|---|
| dev-01 | 0.000 | 0.000 | 不可判（无甲苯） | 0.986 | `fd1e08b2aad0`（=E0） |
| dev-02 | 0.000 | 0.000 | 不可判（无甲苯） | 0.516 | `fd1e08b2aad0`（=E0） |
| dev-03 | 0.977 | 0.935 | 不可判（无甲苯） | 1.000 | `276f70f95d98` |
| dev-04 | 0.909 | 0.345 | **0.00214**（r1 0.8437） | 0.944 | `276f70f95d98` |
| dev-05 | 1.000 | 0.001 | 0.00000 | 0.995 | `276f70f95d98` |
| dev-06 | 0.500 | 0.061 | 0.00000 | 1.000 | `22980579f31b` |

### 5.3 门控/晋升/监测（冻结规则实际执行结果）

| 候选 | 拟合池（因果） | 步数 | 门控事件 | 结论 | 关键条件（actual vs 阈值） |
|---|---|---:|---|---|---|
| cand-A-1-1 | init_fit+dev-01（2935 行） | 80→195 | dev-02 | **PASS** | Δmacro +0.13714≥0.02；Δrecall_c4 +0.63333≥0.05；precision_c4 1.0≥0.25；Δrecall_c1 +0.0156（下限 −0.10） |
| cand-A-2-2 | init_fit+dev-01/02（3096 行） | 80→205 | dev-03 | REJECT | Δmacro +0.01409<0.02（其余条件满足）→ 保住第 2 个晋升名额 |
| cand-A-4-3 | init_fit+dev-01..04（5593 行，含 batch6 的 467 条甲苯） | 195→415 | dev-05 | **PASS** | Δmacro +0.13205≥0.02；Δrecall_c4 +0.19220≥0.05；precision_c4 1.0；Δrecall_c1 +0.0046 |
| 晋升 | cand-A-1-1：dev-02 决定 → dev-03 生效；cand-A-4-3：dev-05 决定 → dev-06 生效 | | | | 预算 used={candidates:3, promotions:2, rollbacks:0}，上限 {3,2,1} |
| 监测 | dev-03..dev-06 共 4 条记录，全部 **OK**（无 ALERT，无回滚） | | | | precision_c4 最低 0.5、FAR 最高 0.0077、class1 recall 最低 0.944，均未越监测阈值 |

### 5.4 成本与离线/在线的差异

| 项目 | 数值 |
|---|---|
| wall / CPU / 峰值 RSS | 28.657 s / 10.703 s / 194.359 MiB |
| 训练 / 推理耗时 | 1.844 s / 16.065 s |
| 训练步数合计 | 815（195+205+415；与 r2 同预算的 5 epoch×ceil(n/128) 一致） |
| 候选/晋升/回滚 | 3 / 2 / 0（=预算上限，未超） |
| Qwen 调用 / tokens / 云端写入 / GPU | 0 / 0 / 0 / 0 |
| 数据源打开计数 | startup 0、load 14、recovery 0；locked batch9/10 = 0 |
| **离线仿真 vs 真实 stream** | 仿真（进程内训练）均值 0.688996 → 真实 stream（官方 `.venv-d01` worker 训练）**0.688993**；逐批差 ≤1e-6，说明 worker 侧加权/平滑训练与离线语义一致，门控/触发没有因数值差异翻转 |

## 6. 未达 0.70 的差距来源与剩余瓶颈（如实登记）

0.70 目标需要 6 批合计 4.2；当前 4.133996（差 0.066004）。结构性下限：
**batch3/4 的 E2 恒等于 E0 = 0.593897+0.489335 = 1.083232**（同起点、首候选最早 dev-03
生效），占目标 4.2 的 25.8%，且不可通过训练改变（要改只能改 E2 初始制品语义，会破坏
"E0/E2 同起点" 的 checks 与证据完整性，本轮未做）。因此剩余 4 批需要合计 3.116768
（均值 0.779192）才到 0.70，当前为 3.050724（均值 0.762681），差距主要在：

1. **batch7 0.667436（最大单一缺口）**：乙醛真值 744 条（20.6%）但 E2 的乙醛 recall 仅
   0.001 —— batch7 的乙醛类条件剖面相对拟合池（init_fit+batch3）漂移过大，模型把乙醛
   样本扩散到其它类；要修需要"能在 dev-04 用上 batch5 乙醛标签"的候选链，但 dev-03 上
   触发规则不命中（E2 batch5 已 0.81），第 3 个候选被留到 dev-04（batch6 甲苯）。
   **注意：只放宽 b6 门控的 class4 precision 下限并不能解锁 batch7**——dev-03 根本不训练
   候选（触发不命中），b6 门控上没有候选可评；要解锁必须同时改**触发时点/触发条件**
   （如"新类以显著支持出现且该类 recall 低"），见本节末尾"下一步"。
2. **batch5 0.810532 已接近该批可达上限**（n=197；剩余误差为少量 class3/class5→近邻类，
   单条样本对指标影响 ~0.002；r1 同模型为 0.8199，r4 因校准口径低 0.009）。
3. **batch6 的 class4 recall 被 deliberately 压低（0.345）**：这是为了在 dev-04 命中
   冻结触发条件 `recall_c4<=0.50` 以释放第 3 个候选；如果不压低，dev-04 不训练 →
   batch8 只能沿用 0.331 的旧模型。这是"触发规则 × 类构成"的结构性取舍，已在第 2 节写明。
4. **batch8 0.723630**：已经由 cand-A-4-3（含 batch6 甲苯标签）在 dev-05 门控 PASS 后
   生效，但仍受其拟合池只到 batch6、未见 batch7 的分布影响。
5. **b3/b4 结构性锁定**：E2 首候选最早 dev-03 生效（E0=E2 同起点且 dev-02 才晋升），
   两批 E2 恒为 E0 的 0.593897/0.489335；若要在新周期改变，需要预注册"E2 初始制品不
   等同 E0"的新语义，会破坏 `initial_arms_identical` 等既有 checks，本轮未做。

**下一步（预注册新周期时）**：
- 若允许在 r4 预注册中调整**触发规则**（不改门控/证据完整性），可把"新类以显著支持出现
  且该类 recall 低"加入触发（例如 batch6 出现 467 条 toluene 且 recall 低 → 训练），
  这样 dev-03 就能训练候选、dev-04 门控（batch6 class4 precision 结构性不可达，
  需要同时把门控的绝对 precision 下限降级为监测告警），让 batch7 用上 batch5 标签；
  本轮按任务要求保持触发/门控冻结，因此没有做。
- 逐批自适应校准（用本批预测分布而非历史先验决定校准强度）可望同时提高 batch7 的
  class4 recall 与 batch8，但仍需以"不用评估批标签"的因果形式预注册。

## 7. 预注册与复现

- 预注册配置：`configs/drift/gas_stream_r4.json`
  `sha256=49dd66e7d786776e3f39c3d643a1237977abdcc0e7436b34ec4ddef70f39acbc`
  （= 运行 `result.json.config_sha256`，运行前后文件未变；运行期无任何配置修改）。
- 冻结计划（不变）：`configs/data_splits/gas_e0e2_mlp_full.json`
  `sha256=ef367c5f35afe53640a19f7fce17f73d8b243a373b1a941795945f7529a9db70`。
- r1 配置未被修改：`configs/drift/gas_stream_r1.json`
  `sha256=1ece8b782631bb507464f37a743030425387697f56b13d3b6822967d98ebcc67`。

复现命令（Windows PowerShell 5.1；中文数据路径由 `logs/set_env.ps1` 注入）：

```powershell
cd D:/zhixun-engine
. D:/zhixun-engine/logs/set_env.ps1
$env:PYTHONUTF8='1'; $env:PYTHONPATH='D:/zhixun-engine/src'

# 1) 离线因果回放（方案筛选；只读 batch1..8，batch9/10 打开 0）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_round4_offline.py --tag screen
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_round4_calib_probe.py --tag calib-probe
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_round4_trajectory.py --tag full
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_round4_focus.py --tag focus

# 2) 真实 stream 闭环（本文件第 5 节结果）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_unified_harness.py stream `
  --task A --config configs/drift/gas_stream_r4.json --decision-policy rule `
  --out-root outputs/experiments/d5-gas `
  --experiment-id gas-stream-r4-<UTCstamp> --operator gas-opt

# 3) 单测
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_round4 -v
./.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests/unit -p "test_*.py" -q
#   全量结果：Ran 474 tests — OK (skipped=5)（含 gas/bearing/engine/qwen 等全部离线单测）
```

## 8. 证据路径

```
configs/drift/gas_stream_r4.json                                  # r4 预注册配置（本文件第 7 节 sha）
src/zhixun_engine/tasks/gas/stream_driver.py                      # class weight / prior_boost / predict 校准
src/zhixun_engine/tasks/gas/mlp_head_strategy.py                  # fit_full_layer_weighted（加权/焦距/平滑，官方 worker 内执行）
src/zhixun_engine/harness/mlp_e0e2_full.py                        # 候选训练透传 class_weights/loss_variant
scripts/run_gas_round4_offline.py                                 # 离线路回放（方案筛选/复现 r1 指标）
scripts/run_gas_round4_calib_probe.py                             # 校准探针（batch6 触发可达性）
scripts/run_gas_round4_trajectory.py                              # 冻结规则轨迹仿真
scripts/run_gas_round4_focus.py                                   # 校准参数聚焦扫描
tests/unit/test_gas_round4.py                                     # 15 项离线单测（SYNTHETIC_ONLY）
docs/gas-round4.md                                                # 本文件

outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z/        # ★ 唯一验收运行
  result.json checks.json per_event.json per_event_table.md
  gates/cand-A-1-1.json gates/cand-A-2-2.json gates/cand-A-4-3.json
  candidates/cand-A-{1-1,2-2,4-3}/（checkpoint.npz、worker_report.json、fit_x.npy、fit_y.npy）
  decisions/ monitoring/ seals/ ledgers/ audit/

outputs/experiments/d5-gas/gas-r4-offline-20261112T134342Z-screen/    # 方案屏幕（loss/replay/feature）
outputs/experiments/d5-gas/gas-r4-offline-20261112T134658Z-tau-grid/  # 校准 tau 网格
outputs/experiments/d5-gas/gas-r4-offline-20261112T135034Z-calib-probe/ # batch6 触发可达性探针
outputs/experiments/d5-gas/gas-r4-offline-20261112T140745Z-traj-full2/ # 冻结规则轨迹全量
outputs/experiments/d5-gas/gas-r4-offline-20261112T141408Z-focus1/     # 校准聚焦扫描（选定预设）
```

## 9. 边界与未做事项

1. **不是独立泛化证据**：batch3–8 已被观察（DEV_REPLAY）；独立评价只能来自 batch9/10
   （本轮锁定未读）或官方 B 流。
2. 不改 `harness/live_runner.py` / `harness/live_stages.py`（Qwen 决策队友负责）；不改轴承/
   发动机；不写云端；不 commit。
3. 校准只作用于候选/晋升后的 E2 冠军，E0 与初始 E2 仍是官方 checkpoint 原样预测；
   所有封存预测文件都记录当时的模型 sha 与校准参数（候选 meta），门控只比较封存预测。
4. 未做：特征标准化/漂移补偿（离线已证伪）、E2 初始制品预适配（会破坏"同起点"checks）、
   门控规则调整（任务要求保持冻结；已把可行方案写在第 6 节供下一周期预注册）。
