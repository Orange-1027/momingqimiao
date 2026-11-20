# 发动机 C-RUL 第四轮：跨工况 MLP vs 残差校正 vs 轻量时序（task-4）

本文档对应共享任务板 **task-4**：在同一权威整机切分上比较现役官方 MLP、全层续训 control、
官方输出 + 残差校正、30 周期轻量时序候选，并给出第四轮 stream 闭环结果。

> **证据类别**：`A_SIMULATED` / `DEV_CONTROL`。所有指标均为本地预注册口径
> （`not_official_rule=true`），**不得外推为 `B_OFFICIAL`**；官方评分脚本（Q07）与
> SDK/平台契约（Q01/Q02）仍待平台侧复验。官方 `test_FD00x.txt` 与 `RUL_FD00x.txt`
> 在全部运行中**从未打开**（启动打开 0、审计无记录、checks PASS）。

- 仓库：`D:/zhixun-engine`；数据根/基线根由 `ZHIXUN_DATA_ROOT` / `BASELINE_ROOT` 注入。
- 主环境：`.venv`（numpy 2.1.3 / scikit-learn 1.5.2 / scipy 1.17.1 / xgboost 3.2.0）；
  官方 worker：`.venv-d01`（numpy 1.26.4）。**未引入 torch 或任何重依赖**。

## 0. 结论摘要

| 项 | 结果 |
| --- | --- |
| 权威切分 | `configs/data_splits/rul.json`（`zxe-data-split/2026-11-11-r3`）：init_fit=FD001 train 1–60；init_valid=FD001 train 61–80；dev=`streams.dev` **12 事件**（FD002 1–260 六批 + FD004 1–249 六批，509 台，115008 行）；门控=candidate_gate FD003 86–100（15 台）；审计=FD001 86–100。**T3 的 8 事件（FD002 222–260 / FD004 212–249）是旧构造，本文不混用。** |
| 基线 E0（官方 MLP 原样） | 12 dev 事件 pooled RMSE **54.449**；FD002 **45.777**、FD004 **61.054**、FD003 门控 **73.581**；高估率 0.539、正误差 P95 73.20 cycles |
| 跨工况候选（ONLINE 因果在线协议，dev pooled RMSE 相对 E0） | 整机相对特征残差 clip10 **−1.78%**、clip5 **−1.18%**、clip3 −0.79%；30 周期 HistGB −2.99%（但单次冻结候选不稳定，见 §5）；24 维残差 HistGB −0.11%；全层续训 control **+0.12%**；24 维残差 Ridge / 30 周期 Ridge 跨工况**外推爆炸**（+2e10% / +10.95%） |
| 官方未见整机（clean holdout，39222 行含门控） | clip10 −2.51%、clip5 −1.54%、temporal-histgb −7.59%（ONLINE）；control +0.39% |
| 第四轮 stream（`engine-stream-r4-20261112T141103Z`） | **COMPLETED，14/14 checks PASS；1 次晋升、0 回滚；verdict=MAINTAIN**。dev pooled RMSE 54.449→54.333（−0.21%），FD002 −1.03%、FD004 +0.19%、FD003 门控 +1.24%；高估率 dev −0.10pp、门控 −0.36pp；P95 dev −3.80%、门控 −5.92% |
| 最强证据 | 残差校正候选在流内**真实通过前向门控**（dev-02：45.207 vs 46.577，**−2.94%**，高估率 −0.49pp）并从 dev-03 生效；FD002 六事件中 4 个方向一致改善；FD004 近中性；唯一恶化事件是 FD003 独立门控 +1.24%（< +2% 维持守卫），**不宣称独立工况取得净收益** |
| 未达成 / 瓶颈 | ① FD003 独立门控方向不一致（RMSE +1.24%，但 MAE/高估率/P95 均改善）；② 规则触发只在 dev-01 后训练一次，未对后续 FD004 工况再训练；离线 ONLINE 最优的 30 周期 HistGB（−2.99%）需要逐事件重训，当前 trigger_rule 不提供该能力 → 留待下一预注册周期；③ 原始 24 维残差校正跨工况不可用（外推爆炸，已留失败证据） |

## 1. 预注册、数据角色与边界

### 1.1 两个预注册制品（先落盘、后训练/运行）

| 制品 | 路径 | sha256 |
| --- | --- | --- |
| 跨工况对照预注册 | `outputs/experiments/d5-engine/engine-r4-compare-20261112T140207Z-300d53f9/pre_registration.json` | `48073386c364a8763d7a04b77480e37d5cdf4ec30b5c6f21da970851acfa99c0` |
| 对照 run 结果 | 同 run `result.json` | `8c596e1171ccc9bdebb51e52688b530f07bba253b00e585625f1fab641885b25` |
| stream 预注册配置 | `configs/drift/engine_stream_r4.json` | `ef13a8f282fcf6287373578eafa781e40ce33081ec37a8c82bb008a8d7679e45`（run 记录 `config_sha256`） |

预注册顺序：先写 `pre_registration.json`（模型族/超参/协议/门槛/角色/边界）→ 再装载数据
训练候选 → 最后写 `result.json`；stream 配置在运行前落盘并由 `run_unified_harness.py`
记录 `config_sha256`。预注册后未改超参、阈值、切分或评估批次。

### 1.2 数据角色（与 r1 同一整机切分，可逐事件对照）

| 角色 | 范围 | 用途 |
| --- | --- | --- |
| init_fit | FD001 train 1–60（11942 行/60 台） | 唯一初始拟合来源 |
| init_valid | FD001 train 61–80（4196 行/20 台） | 拟合验证（不进入拟合） |
| dev_stream | FD002 train 1–260 六批、FD004 train 1–249 六批（509 台/115008 行） | 12 个到达事件，逐事件封存→释放标签→评分 |
| candidate_gate | FD003 train 86–100（3636 行/15 台） | 独立门控/评估，永不拟合 |
| old_domain_audit | FD001 train 86–100 | 本对照不评估（只登记） |
| locked_final | 官方 test 707 台 + RUL_FD00x | **从未读取** |

**官方 checkpoint 见过哪些整机**（官方包 `public/train.jsonl`：FD001 1–70、FD002 1–182、
FD003 1–70、FD004 1–174）。因此本文额外做 **clean-holdout 分层**：`unit > seen_max[subset]`
的整机是官方 checkpoint 训练时未见过的（dev 事件中 FD002 183–260、FD004 175–249 的未见部分
+ 全部门控 FD003 86–100）。该分层用于避免把“官方模型在训练集上的欠拟合校正”误当作跨工况收益。

### 1.3 边界（F08 / 授权）

- 只读 raw `train_FD001/002/003/004.txt`；官方 `test_FD00x.txt`/`RUL_FD00x.txt` 只 stat
  存在性、从不打开（stream run `startup_opens_total=0`，check `locked_units_never_opened=PASS`）。
- 不训练/不替换官方制品：候选制品单独落盘（sha256 记录），E0 臂始终是官方 checkpoint 副本。
- 不写云端、无 Qwen/LLM 调用（`qwen_calls=0`、`cloud_writes=0`）。

## 2. 对照协议（预注册）

| 协议 | 拟合数据 | 评估 | 用途 |
| --- | --- | --- | --- |
| STATIC | 仅 init_fit | init_valid + 12 dev + 门控 | 与 T11 静态口径对齐 |
| **ONLINE** | 事件 k 只用 init_fit + 已评分事件 1..k-1；12 事件后拟合全部再评估门控 | 逐事件 | 与 stream `fit_rule` 因果语义对齐（跨工况主口径） |
| STREAM_FIXED_A | 仅 init_fit + dev-01（流内探索候选） | dev-02..12 + 门控 | **preset 级证据**：dev-02 行即 r4 前向门控输入 |
| STREAM_FIXED_B | init_fit + dev-01..07（漂移后换臂反事实） | dev-08..12 + 门控 | 回退/再训练反事实 |

三项实现等价核验（都是本 run 的 checks 项）：

1. **基线等价**：主环境 numpy 复算官方 MLP 预测 vs T10 已落盘 sealed 预测（119204 行）
   `max_abs_difference <= 1e-6`（check `baseline_matches_cached_t10_predictions=PASS`）。
2. **续训 control 复现**：本脚本在主环境复现 r1 流内候选（init_fit+dev-01、lr=2e-4、1 epoch，
   steps 6630→6711），对 dev-02 逐样本预测与 r1 候选封存文件 `max|diff| = 5.0e-10`
   （check `continuation_reproduced_matches_r1_candidate=PASS`，r1 报 46.11819070573971）。
3. **30 周期摘要等价**：`round4.summary_matrix` vs `tasks/engine_rul/window.py`
   参考实现（init_valid 4196 行 × 170 维）`max_abs_difference = 5.5e-12`。

## 3. 候选族（预注册超参）

| 候选 | 设置 |
| --- | --- |
| `control_continuation` | 官方 checkpoint 全层续训 1 epoch、lr=2e-4、batch=256（r1 同参） |
| `residual_ridge` | 官方 MLP 输出 + 24 维标准化线性残差 Ridge（alpha=10） |
| `residual_histgb` | 官方 MLP 输出 + 24 维 HistGB 残差（200 树/depth4/lr0.1/min_leaf100/l2=1） |
| `residual_ridge_unitrel_clip3/5/10` | 官方 MLP 输出 + **整机相对特征**（当前周期特征 − 该整机第 1..min(10,t) 周期均值，因果）+ 预测通道的残差 Ridge（alpha=10），单样本校正幅度 |corr|≤3/5/10 cycles |
| `temporal_ridge` | 30 周期因果窗口摘要 170 维 + Ridge（alpha=10） |
| `temporal_histgb` | 30 周期因果窗口摘要 170 维 + HistGB（200 树/depth6/lr0.1/min_leaf50/l2=1） |

候选制品是**自包含 npz**（内嵌官方 MLP 权重/归一化 + 候选参数 + manifest JSON，HistGB 以受控
pickle 字节存储并登记 sklearn 版本）；预测恒为非负 cycles。实现：
`src/zhixun_engine/tasks/engine_rul/round4.py`；stream 通过
`fit_rule.presets[].custom_trainer_module` / 候选 `meta.custom_predictor_module` 接入
（共享 driver 的通用扩展钩子，未改共享文件逻辑）。

## 4. 跨工况对照结果（canonical run）

Run：`outputs/experiments/d5-engine/engine-r4-compare-20261112T140207Z-300d53f9/`
（`result.json`、`comparison.json`、`tables/families.json`、`tables/comparison.json`、
`tables/verdicts.json`、17 项 checks 全 true；脚本 wall 480.0s）。

### 4.1 基线 E0 逐事件（官方 MLP，单位 cycles）

| 事件 | n | RMSE | MAE | 高估率 | 正误差 P95 |
| --- | --- | --- | --- | --- | --- |
| init_valid | 4196 | 52.789 | 39.444 | 0.5708 | 76.49 |
| rul-dev-01 (FD002 1–43) | 8684 | 44.775 | 34.651 | 0.6099 | 65.69 |
| rul-dev-02 (FD002 44–86) | 8555 | 46.577 | 35.022 | 0.5636 | 69.96 |
| rul-dev-03 (FD002 87–129) | 9437 | 50.424 | 36.435 | 0.5127 | 59.16 |
| rul-dev-04 (FD002 130–172) | 9386 | 44.088 | 32.998 | 0.4958 | 54.53 |
| rul-dev-05 (FD002 173–215) | 8357 | 41.227 | 31.837 | 0.5793 | 66.01 |
| rul-dev-06 (FD002 216–260) | 9340 | 46.555 | 34.902 | 0.5040 | 61.75 |
| rul-dev-07 (FD004 1–42) | 10418 | 53.594 | 40.821 | 0.4988 | 73.50 |
| rul-dev-08 (FD004 43–84) | 10179 | 62.404 | 47.123 | 0.5806 | 95.91 |
| rul-dev-09 (FD004 85–126) | 10296 | 63.617 | 43.718 | 0.5227 | 71.30 |
| rul-dev-10 (FD004 127–167) | 10420 | 61.894 | 46.280 | 0.5638 | 93.90 |
| rul-dev-11 (FD004 168–208) | 10312 | 69.023 | 49.290 | 0.4717 | 68.45 |
| rul-dev-12 (FD004 209–249) | 9624 | 53.974 | 41.140 | 0.5790 | 86.84 |
| 门控 FD003 86–100 | 3636 | 73.581 | 51.281 | 0.5589 | 79.57 |

分条件（pooled）：FD001 52.789、FD002 45.777、FD004 61.054、FD003 73.581；dev pooled
54.449。clean-holdout（官方未见整机）39222 行 RMSE 54.527 / 高估率 0.5436 / P95 71.65；
official-seen 83618 行 RMSE 55.302。E0 逐事件 RMSE 与 r1 stream 完全一致（同 checkpoint/worker）。

### 4.2 候选总表（ONLINE 因果在线协议；相对 E0 的 pooled dev RMSE）

| 候选 | dev RMSE 相对 | clean-holdout 相对 | FD002 | FD004 | FD003 门控 | 高估率 Δ | P95 相对 | 预注册门槛 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control 全层续训 | +0.12% | +0.39% | +0.16% | −0.21% | +3.68% | +0.79pp | +1.75% | 不达标（FD003 恶化>2%） |
| residual_ridge（24 维） | +2.19e10% | −0.87% | 外推爆炸 | +0.60% | +1.17% | +2.71pp | 外推爆炸 | **不可用（跨工况外推爆炸）** |
| residual_histgb（24 维） | −0.11% | −4.76% | +7.96% | −4.55% | +2.30% | −5.28pp | −4.74% | 不达标（FD002/FD003 恶化>2%） |
| **unitrel clip3** | **−0.79%** | −1.00% | −1.06% | −0.74% | +0.19% | +0.21pp | −2.34% | 未达 −1% |
| **unitrel clip5** | **−1.18%** | −1.54% | −1.57% | −1.12% | +0.41% | +0.22pp | −3.55% | **达成** |
| **unitrel clip10** | **−1.78%** | −2.51% | −2.28% | −1.77% | +0.94% | +0.11pp | −5.86% | **达成** |
| temporal_ridge（170 维） | +10.95% | −6.14% | +36.39% | −3.65% | +6.79% | −4.48pp | −8.70% | 不达标（FD002/FD003 恶化>2%） |
| temporal_histgb（170 维） | **−2.99%** | −7.59% | +0.26% | −4.21% | −7.85% | −1.78pp | −0.41% | **达成** |

**STATIC 协议（仅 init_fit 拟合，T11 口径）**暴露同一事实：初始拟合集只有 FD001 单工况，
任何“从零学预测”的候选在 FD002/FD004 多工况上都会失真：
`temporal_histgb +25.4%`、`residual_histgb +46.0%`、`temporal_ridge +113285%`（线性外推）、
`residual_ridge +7.8e10%`；相反，官方 MLP 自身在 STATIC 下就是 E0（无变化），
unitrel/续训等“在官方输出上做有界修正”的族在 STATIC 下只有 +0.6%~+3.0% 的小幅变化。
**关键结论：跨工况收益不能来自“重学 RUL”，只能来自“对官方 MLP 输出的有界、工况无关校正”。**

### 4.3 与 T11 已验收对照的关系（只读引用）

T11（`outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8`）在同一 12 事件上：
树单周期 88.263、30 周期摘要树 64.620、官方 MLP 单周期 54.392（pooled，119204 行），
树摘要比官方 MLP 差 +18.8%。本轮 STATIC 口径复算 temporal_histgb（200 树/depth6）pooled
+25.4%，与 T11 方向一致（30 周期摘要整体仍不如官方单周期路径）；但本次进一步发现：
**当拟合集随时间累积到 12 个事件后（ONLINE 口径），30 周期 HistGB 可以反超 E0（−2.99%）**，
说明表示本身不是瓶颈，瓶颈是“初始拟合集只有单工况 + 规则流只允许 dev-01 后训练一次”。

### 4.4 preset 级证据（STREAM_FIXED_A，即 r4 前向门控的直接输入）

| 候选 | dev-02 相对 E0（=前向门控） | dev-02..12 pooled 相对 | clean-holdout 相对 | 门控 FD003 相对 | 事件级最大恶化 |
| --- | --- | --- | --- | --- | --- |
| control 续训 | −0.98% | +0.57% | +1.17% | +5.73% | dev-11 +1.83% |
| unitrel clip3 | −1.86% | −0.25% | −0.30% | +0.70% | dev-09 +0.46% |
| **unitrel clip5** | **−2.94%** | −0.30% | −0.36% | +1.24% | dev-09 +0.85% |
| unitrel clip10 | −5.09% | −0.08% | −0.20% | +2.73% | dev-09 +1.99% |
| residual_histgb（24 维） | −3.25% | −0.66% | −0.93% | −1.05% | dev-07 +0.65% |
| temporal_histgb | −8.00% | +4.42% | +3.13% | +0.61% | dev-11 +11.81% |

流内主候选选 **unitrel clip5**：前向门控 −2.94% 达标；事件级最大恶化 +0.85% < 监测告警
线 +2%，不会触发回退；独立门控 +1.24% < maintain 的最差事件守卫 +2%。clip10 虽然离线
ONLINE 更好（−1.78%），但独立门控 +2.73% 会越过 +2% 守卫（若按规则晋升会在门控事件触发
监测告警），因此只作为 Qwen 菜单放宽档登记，不作规则流主候选。

### 4.5 最差整机与风险方向

- ONLINE 口径下各候选的最差整机与 E0 相同（FD004 后期整机 `FD004_u0118` 543 周期 RMSE
  约 175.8、`FD004_u0179` 约 134.6、门控 `FD003_u0096` 约 133.0），说明残差校正没有把
  长轨迹/晚寿命整机显著推坏；unitrel clip5 对最差整机的影响在 ±1% 内。
- 高估风险：所有 unitrel 档位 dev 高估率 Δ≤+0.22pp、P95 −2.3%~−5.9%（风险下降）；
  唯一恶化事件为 FD003 门控 RMSE +1.24%，但同组 MAE −0.01、高估率 −0.36pp、P95 −5.92%。

## 5. 第四轮 stream 闭环（规则决策）

- run：`outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z/`
- 配置：`configs/drift/engine_stream_r4.json`（config_sha256 `ef13a8f2…9e45`；预注册
  preset 级证据见配置 `preset_evidence`）
- 状态：**COMPLETED**；checks **14/14 PASS**；verdict **MAINTAIN**；
  `semantic_digest=a5911c6cf67291faa3fc8f288c1c4c5450bc2921af1a0e9d7be6ce24e94f9d1f`
- 候选：`cand-C-1-1`（preset `engine-residual-unitrel-clip5-r4`，fit=init_fit+dev-01，
  20626 行；kind=residual_ridge_unitrel，clip=5），artifact sha256 `ecf8d955…7bcc`
- 决策链：dev-01 `TRAIN(EXPLORATION_BUDGET)` → **dev-02 前向门控 PASS**（候选 45.2069 vs
  现役 46.5769，**−2.94%**，高估率 Δ−0.49pp）→ dev-03 起生效 → 之后 12 事件全部
  `KEEP(NO_TRIGGER)`、监测全部 `OK`、**0 回滚**
- 门控块 `rul-gate-01`（FD003 86–100）：E0 73.581 → E2 74.493（RMSE +1.24%），
  MAE 51.281→51.269、高估率 0.5589→0.5553、P95 79.57→74.86

逐事件表（E0=官方 MLP，E2=晋升后的残差校正制品）：

| 事件 | n | E0 RMSE | E2 RMSE | 相对 | E2 高估率 | E2 P95 | 监测 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev-01 | 8684 | 44.775 | 44.775 | 0.00% | 0.6099 | 65.69 | — |
| dev-02 | 8555 | 46.577 | 46.577 | 0.00% | 0.5636 | 69.96 | — |
| dev-03 | 9437 | 50.424 | 50.288 | −0.27% | 0.5029 | 54.58 | OK |
| dev-04 | 9386 | 44.088 | 43.300 | −1.79% | 0.4855 | 50.27 | OK |
| dev-05 | 8357 | 41.227 | 39.784 | −3.50% | 0.5735 | 62.12 | OK |
| dev-06 | 9340 | 46.555 | 45.910 | −1.38% | 0.5010 | 57.56 | OK |
| dev-07 | 10418 | 53.594 | 53.526 | −0.13% | 0.4984 | 70.17 | OK |
| dev-08 | 10179 | 62.404 | 62.329 | −0.12% | 0.5827 | 92.32 | OK |
| dev-09 | 10296 | 63.617 | 64.157 | +0.85% | 0.5274 | 68.39 | OK |
| dev-10 | 10420 | 61.894 | 61.881 | −0.02% | 0.5631 | 90.19 | OK |
| dev-11 | 10312 | 69.023 | 69.525 | +0.73% | 0.4867 | 65.56 | OK |
| dev-12 | 9624 | 53.974 | 53.605 | −0.68% | 0.5729 | 82.87 | OK |
| 门控 FD003 | 3636 | 73.581 | 74.493 | +1.24% | 0.5553 | 74.86 | OK |
| **dev pooled** | 115008 | **54.449** | **54.333** | **−0.21%** | 0.5377 | 70.41 | — |
| **FD002 pooled** | 53759 | 45.777 | 45.305 | **−1.03%** | — | — | — |
| **FD004 pooled** | 61249 | 61.054 | 61.169 | +0.19% | — | — | — |
| clean-holdout dev | 33578 | 52.805 | 52.435 | **−0.70%** | — | — | — |
| official-seen dev | 81430 | 55.113 | 55.097 | −0.03% | — | — | — |

成本（psutil 峰值 RSS）：wall **71.4s**、cpu 57.0s、推理 32.3s、候选训练 0.43s
（re 训练为 numpy 闭式解，steps=0）、峰值 RSS **284.5MB**、数据源打开 16 次、
Qwen 调用 0、云端写 0、GPU 0。

## 6. 解读与剩余瓶颈

1. **收益是“对官方输出的有界校正”，不是“换模型”。** 初始拟合集只有 FD001 单工况；
   任何从零学 RUL 的候选（30 周期 Ridge/HistGB、24 维残差树）在 STATIC 口径下跨工况失真
   +25% ~ +1e10%；在官方输出上加“工况无关的整机相对特征、且限制单样本校正幅度”的方案才
   同时通过跨工况与 clean-holdout 检验。
2. **FD002 方向一致、FD004 近中性、FD003 门控轻微不一致。** 12 dev 事件里 FD002 六批
   4 个改善（−1.4%~−3.5%）、2 个在 ±0.9% 内；FD004 六批在 ±0.9% 内；独立门控 FD003
   RMSE +1.24%。因此本文只宣称“FD002 跨批方向一致改善 + 总体维持”，**不宣称独立工况净收益**；
   FD003 的 MAE/高估率/P95 实际改善，说明误差更多来自长尾/个别整机（`FD003_u0096` 等）。
3. **规则流只训练一次是最大瓶颈。** r4 的 trigger_rule（r1 语义）只在 dev-01 后训练 1 个
   候选，之后无漂移触发（E2 未越过 +1% RMSE / +2pp 高估率）就不再训练；因此 FD004 阶段
   仍用“只见过 FD001+FD002 dev-01”的校正。离线 ONLINE 口径证明“随事件累积重训”可把
   30 周期 HistGB 做到 −2.99%（clean-holdout −7.59%），但当前规则触发不支持“每事件/每工况
   重训”，需要下一预注册周期显式修改 trigger 语义（或由 Qwen 在指定事件选择 TRAIN），
   不能在本轮事后修改。
4. **早期批次被官方模型见过。** dev-01..09 的多数整机在官方 checkpoint 训练集中
   （FD002 ≤182、FD004 ≤174），因此校正模型可能部分利用“官方在训练集上的欠拟合”；
   clean-holdout 分层显示 FD002/门控的未见整机仍方向改善（stream clean-holdout −0.70%，
   ONLINE clip5 −1.54%），但幅度小于总体数字，解释时以 clean-holdout 为准。
5. **官方评分口径未知（Q07）**：本地 RMSE/MAE/高估率/P95 为预注册口径，不是官方分数；
   不得外推为平台成绩。

## 7. 失败 / 负结果证据（保留）

| 制品 | 状态 | 说明 |
| --- | --- | --- |
| `outputs/experiments/d5-engine/engine-r4-compare-DEV-20261112T220005/` | FAILED（开发期） | 首次开发运行 check `baseline_matches_cached_t10_predictions` 误报：T10 封存预测只含 init_valid+12 dev（119204 行），比对时把门控 3636 行也算入导致 `missing_ids`；修复为按 T10 存在样本子集比对后 canonical run PASS。失败证据保留。 |
| `residual_ridge`（24 维） | DEV_CONTROL 负结果 | STATIC/ONLINE 跨工况线性外推爆炸（+7.8e10%）→ 被门槛拒绝 |
| `temporal_ridge`（170 维） | DEV_CONTROL 负结果 | STATIC +113285%、ONLINE +10.95%（FD002 +36.39%）→ 被门槛拒绝 |
| `temporal_histgb`（170 维） | 方向有但流内不可直接用 | ONLINE −2.99%/clean −7.59% 达标，但 STREAM_FIXED_A 事件级最大恶化 +11.81%（触发监测），冻结单候选不适用；留作下一周期“逐事件重训”方案 |
| control 全层续训 | 拒绝 | ONLINE +0.12% / 门控 +3.68% → 无改善且独立门控恶化 >2%，与 r1 结论一致 |

## 8. 给 Qwen 菜单的 preset（1–2 个，Lead 汇总用）

| preset_id | 一句中文描述 | 预注册参数 |
| --- | --- | --- |
| `engine-residual-unitrel-clip5-r4` | 官方 MLP 输出 + 整机相对特征（早期寿命基线差分+预测通道）残差 Ridge 校正、单样本校正上限 5 cycles；r4 流内已真实晋升，FD002 循环 RMSE −1.03%、dev 总体 −0.21%、FD003 门控 +1.24%，高估率与 P95 均下降 | kind=residual_ridge_unitrel, alpha=10, shrink=1.0, clip_cycles=5, baseline_cycles=10 |
| `engine-residual-unitrel-clip10-r4` | 同族放宽档（校正上限 10 cycles）：离线 ONLINE dev RMSE −1.78%（clean-holdout −2.51%），但 FD003 门控 +2.73% 越过 +2% 维持守卫；仅在可接受 FD003 波动、追求更大幅度时选择 | kind=residual_ridge_unitrel, alpha=10, shrink=1.0, clip_cycles=10, baseline_cycles=10 |

（另有 `engine-temporal-ridge-r4` 与 `continuation-lr0.0002` 已登记在配置菜单中，但前者离线
STATIC/ONLINE 不达标、后者与 r1 一致无收益，**不建议 Qwen 选择**。）

## 9. 复现命令

```powershell
# 0) 本地路径环境（脚本只读 env/参数，不写死本机路径）
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. D:\zhixun-engine\logs\set_env.ps1

# 1) 离线预注册对照（同一整机切分；只读 raw train；官方 test/RUL 不打开）
.\.venv\Scripts\python.exe scripts\run_engine_round4_comparison.py

# 2) 第四轮 stream 闭环（规则决策；与 r1 同一数据角色/门控/监测/回滚语义）
.\.venv\Scripts\python.exe scripts\run_unified_harness.py stream --task C `
  --config configs\drift\engine_stream_r4.json `
  --decision-policy rule `
  --out-root outputs\experiments\d5-engine `
  --experiment-id engine-stream-r4-<UTC时间戳>

# 3) 离线单测（合成数据，不依赖原始数据）
.\.venv\Scripts\python.exe -m unittest tests.unit.test_engine_round4 -q

# 4) 结果复核：comparison run 的 pre_registration.json / result.json / checks.json /
#    tables/；stream run 的 result.json / per_event_table.md / gates/ / monitoring/ /
#    candidates/cand-C-1-1/model/candidate.npz
```

两个入口都支持 `--run-id`/`--experiment-id`；输出目录已存在时拒绝覆盖（新实验新 ID，
不覆盖既有已验收运行）。

## 10. 产物索引

| 路径 | 内容 |
| --- | --- |
| `src/zhixun_engine/tasks/engine_rul/round4.py` | 候选族实现（残差/整机相对特征/30 周期摘要、制品读写、stream 扩展钩子） |
| `scripts/run_engine_round4_comparison.py` | 跨工况预注册对照入口（4 协议 × 8 候选 × 逐事件/子集/整机/工况） |
| `configs/drift/engine_stream_r4.json` | 第四轮预注册 stream 配置（4 preset + `preset_evidence`） |
| `tests/unit/test_engine_round4.py` | 18 项离线单测（摘要因果/等价、相对特征因果、模型拟合、制品 roundtrip、钩子端到端、配置一致性、门槛/门控纯函数） |
| `outputs/experiments/d5-engine/engine-r4-compare-20261112T140207Z-300d53f9/` | 对照：pre_registration、result、comparison、tables、checks |
| `outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z/` | stream：result、per_event_table.md、gates、monitoring、seals、candidates、checks |
| `outputs/experiments/d4-stream/engine-stream-r1-20261112T143000Z/` | 基线 r1 运行（只读引用） |

## 11. 本地已验证 vs 需平台复验

本地已验证（`A_SIMULATED`）：
- 同一权威整机切分下 8 个候选 × 4 协议的逐事件/逐子集/逐整机/逐工况指标，与 T10/T11
  已验收产物交叉核验等价；官方 test/RUL 打开 0；候选制品自包含、sha256 可审计；
- r4 stream 闭环 COMPLETED、14/14 checks PASS、候选真实通过前向门控并晋升、监测无告警；
- 全层续训 control 在本地复现与 r1 候选逐样本一致（5e-10）。

需平台复验 / 仍待核实：
- 官方评分公式（Q07）与 SDK 批次/提交/标签契约（Q01/Q02）；本地指标非官方规则；
- 隐藏 B 包与正式评测准入不在本地；`MAINTAIN` 不等于平台成绩；
- 候选制品不是官方制品格式（非 `contest.cpu-mlp.v1`），若要在官方 worker/镜像链路使用，
  需要把“官方 MLP + 残差校正”固化为可加载制品或平台侧等价实现（本轮只交付开发期证据）；
- 逐事件重训（可让 30 周期 HistGB 达到 ONLINE −2.99%）需要下一预注册周期调整 trigger 语义，
  本轮未事后修改规则。
