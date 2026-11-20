# 轴承第四轮（task-3）：整根留出跨设备筛选与 stream 替代证据门控

> **证据类别**：`A_SIMULATED`（官方 A/B 包本地副本上的开发对照），**不是 `B_OFFICIAL`**，
> 不得外推为官方成绩；不修改既有已验收运行与 r1 配置；`Bearing3_5` 从未读取。
> 本文档所有指标来自运行产物（worker 封存预测 + 本地指标 + 运行 result.json），不手填、不估计。

- 仓库：`D:/zhixun-engine`；数据根 `ZHIXUN_DATA_ROOT`，基线根 `BASELINE_ROOT`（`logs/set_env.ps1`）。
- 任务板：共享任务 **task-3**（owner: bearing-opt）。
- 预注册（整根 LOO）：`configs/experiments/bearing_loo_r4.json`
- 预注册（stream r4）：`configs/drift/bearing_stream_r4.json`
- 代码：`scripts/run_bearing_loo_r4.py`、`src/zhixun_engine/tasks/bearing/round4.py`
- 测试：`tests/unit/test_bearing_round4.py`

## 0. 结论摘要

| 项 | 结果 | 判定 |
| --- | --- | --- |
| 整根 LOO 候选筛选（9 折 × 8 候选） | 全部候选 `eligible=false`：折均 ΔRMSE +2.05%～+11.90%，最差整根 ΔRMSE +7.82%～+65.98% | **无候选通过预注册门槛**（全部 KEEP_ORIGINAL） |
| `public/validation`（1_4/2_4/3_4）独立确认 | 官方 checkpoint RMSE 681.1598326043112（与 T3 完全一致）；全层续训 lr=3e-4 RMSE 651.6266612496216（−4.34%，高估 +2.20pp）；但最薄设备 Bearing1_4 恶化 +13.40%，高估率/P95 触发 T3 预注册风险旗标 | 复现 T3；跨设备**方向不一致** |
| 旧域审计 Bearing1_5 / 门控 Bearing2_5 | 本轮 LOO 阶段不读取 raw（不碰 1_5/2_5）；stream 运行按角色读取（1_5 仅审计标签不解析、2_5 仅门控） | 边界保持 |
| r4 stream 闭环 | run `bearing-stream-r4-20261112T140100Z`：**COMPLETED**，checks **14/14 PASS**，语义摘要 `fe312b1e…`；候选 1 个（affine 校正 `a=0.8182`），晋升 0、回滚 0，**MAINTAIN** | 闭环完成、如实记录 DEFER |
| 门控结论 | 前向门控 dev-03：候选 ΔRMSE −0.31%、Δ高估 −12.57pp（前向守卫通过），但 LOO 替代证据不满足（方向一致 1/9、最差整根 +7.82%>+2%、P95 +17.56%>+5%）→ **DEFER / GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET**；gate-01（2_4，42 样本）**DEFER 支持不足**；gate-02（2_5，339 样本）同一替代证据原因 DEFER | **不晋升**（证据不足） |
| 值得记录的跨设备线索 | 同一 affine 候选在**独立门控设备**上：2_4 RMSE 390.815→316.654（**−18.98%**）、2_5 RMSE 866.072→675.735（**−21.98%**），高估率同时下降 | 方向很好，但按预注册支持/证据规则**不可晋升**；列入下一轮晋升条件 |

**第二预注册周期（Lead 批准的有界验证，见 §13）**：stream-composition 协议下 3 个
condition-aware/分段/全局 affine 候选均不达标（折均 ΔRMSE +21.15%～+47.86%，最差未拟合整根
+264.81%～+360.26%）；按批准边界立即停止，未跑 r4b stream，第一轮 MAINTAIN 交付保持有效。

**一句话**：本轮把「整根留出」做成可复现的预注册筛选，证明现有多数候选的包内 validation 收益不能迁移到未见整根；
最好可执行方案（affine 输出尺度校正）在 stream 中完成闭环且门控证据链完整，但因预注册替代证据门槛未满足而
如实 DEFER；它在真正的独立门控设备（2_4/2_5）上表现显著更好，这是下一轮最值得追的线索。

## 1. 预注册与证据身份

| 证据 | sha256 / id |
| --- | --- |
| LOO 预注册配置 `configs/experiments/bearing_loo_r4.json` | `0b5510e217531d4968506d0a24be2e391b8a9447c851de7af659d155f506c50f` |
| LOO 规范运行（result.json） | run `loo-r4-20261112T2215Z`；result sha256 `826805ed3597b2dd8534f5117f0c68a70d0bf5d3be29fef76632177f9779ad81` |
| LOO 预注册落盘 | 运行目录 `pre_registration.json`（含 config sha、折定义、候选、门槛、数据角色；先落盘后训练） |
| stream r4 预注册配置 `configs/drift/bearing_stream_r4.json` | `d7790216b69b74ae047ee4c7126d570ba85c9617f48ba2ee31410a07497507f5`（运行 result.json 内 `config_sha256` 同值） |
| stream r4 运行 | `bearing-stream-r4-20261112T140100Z`；**COMPLETED**；checks 14/14 PASS；semantic digest `fe312b1e7201a2401eaa7fa7778a8eefd3fbf4274bc5ba0aaf29416c1420e368` |
| 共享 driver hooks | Lead 所有（`regression_stream_driver.py` 2026-11-12 版）：`custom_trainer_module` / `custom_predictor_module` / `_official_predict` / `custom_gate_module`；本轮只新增 `tasks/bearing/round4.py` 与配置，未改共享文件 |

数据角色与边界（全部沿用 m0/r1 冻结口径）：

- LOO 池 = 官方 `public/train.jsonl` 9 根整轴承（7032 行，35Hz12kN / 37.5Hz11kN / 40Hz10kN 三工况）；
- 独立确认 = 官方 `public/validation.jsonl`（1_4/2_4/3_4，1679 行）；
- 旧域审计 `Bearing1_5` 仅审计、候选门控 `Bearing2_4/2_5` 仅门控、`Bearing3_5` 锁定永不读；
- LOO 阶段不读任何 raw CSV（`checks.raw_devices_not_read_in_loo=true`），stream 阶段按角色读取并留文件访问审计。

## 2. LOO 设计（预注册）与一个必须写明的偏差

- **9 折整根留一**：每折训练 = 其余 8 根整轴承（完整轨迹），评估 = 留出 1 根整轴承；
  覆盖 3 个工况各 3 根。指标：RMSE（主）、MAE、高估率（e=pred−truth，e>0 高估）、正误差 P95。
- 预注册门槛（沿用 D0-3 已登记口径，`configs/experiments/bearing_loo_r4.json` thresholds）：
  折均相对改善 ≥1%；最差整根恶化 ≤2%；折均高估率上升 ≤2pp；折最大 P95 上升 ≤5%；
  至少 5/9 折改善且**每个工况 ≥2/3 折方向一致**才记 `ELIGIBLE`。
- **偏差（必须如实登记）**：官方 checkpoint 的原始训练集就是 `public/train` 的 9 根轴承，因此
  LOO 的「留出整根」对 control 是**已见设备**、对候选是**未见设备**——这一设计对候选是保守/不利的。
  它回答的是「候选在训练集以外的整根上能否一致不退化」，而不是「候选绝对泛化上限」。
  真正对两臂都未见的数据是 `public/validation`（官方训练未用）与 stream 门控设备
  （2_4 官方训练未用；2_5 不在包内公开数据）。本文把这两类证据单列，不与 LOO 混判。
- init_valid 只做独立确认，不参与候选挑选（防对验证集过拟合）。
- 迁移检查（次级，预注册于 stream_mapping）：用 r1/r4 stream 首候选的同一拟合集
  `init_fit(1_1,1_2)+dev-01(2_1)=775 行` 训练，评估 6 根未参与拟合的整轴承
  （1_3/2_2/2_3/3_1/3_2/3_3），把 LOO 结论映射到 stream 训练预算（步数不同）。

## 3. LOO 结果（run `loo-r4-20261112T2215Z`）

LOO 运行：wall 168.8 s；官方 worker 训练 54 次 / 预测 68 次；worker 训练累计 53.91 s；
worker 峰值 RSS 66.11 MB；主环境 numpy 2.1.3（head-only / Ridge 显式标注为非官方训练车间）。
checks 12/12 全 true（含 control/续训复现 T3 数值、head-only/affine 制品可被官方 worker 加载、
锁定轴承未读、折不泄漏、raw 未读）。

### 3.1 control（官方 checkpoint）逐根表

| 折 | 整根 | 工况 | n | RMSE | MAE | 高估率 | 正误差 P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| loo-Bearing1_1 | Bearing1_1 | 35Hz12kN | 123 | 119.22 | 86.84 | 0.5935 | 235.26 |
| loo-Bearing1_2 | Bearing1_2 | 35Hz12kN | 161 | 152.84 | 103.21 | 0.4286 | 351.34 |
| loo-Bearing1_3 | Bearing1_3 | 35Hz12kN | 158 | 482.53 | 346.12 | 0.8291 | 991.91 |
| loo-Bearing2_1 | Bearing2_1 | 37.5Hz11kN | 491 | 171.81 | 137.89 | 0.3747 | 182.96 |
| loo-Bearing2_2 | Bearing2_2 | 37.5Hz11kN | 161 | 404.13 | 233.51 | 0.5901 | 1006.10 |
| loo-Bearing2_3 | Bearing2_3 | 37.5Hz11kN | 533 | 127.83 | 97.62 | 0.4447 | 211.08 |
| loo-Bearing3_1 | Bearing3_1 | 40Hz10kN | 2538 | 253.16 | 190.93 | 0.3948 | 309.49 |
| loo-Bearing3_2 | Bearing3_2 | 40Hz10kN | 2496 | 210.07 | 157.57 | 0.4884 | 392.14 |
| loo-Bearing3_3 | Bearing3_3 | 40Hz10kN | 371 | 222.26 | 158.27 | 0.4609 | 335.53 |

### 3.2 候选对比（9 折，Δ 相对 control）

| 候选 | 家族 | 折均 ΔRMSE | 最差整根 ΔRMSE | 改善折(≥1%) | 恶化折(≥1%) | 折均 Δ高估 | 折最大 ΔP95 | 工况一致 | 预注册合格 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| continuation-lr3e-4-e1 | 全层续训 | **+3.16%** | +19.90% | 3/9 | 4/9 | −0.66pp | +36.65% | 否 | 否 |
| continuation-lr3e-4-e3 | 全层续训 | +11.90% | +62.87% | 3/9 | 6/9 | −1.81pp | +37.83% | 否 | 否 |
| continuation-lr1e-4-e3 | 全层续训 | +3.31% | +21.21% | 3/9 | 4/9 | −1.41pp | +29.50% | 否 | 否 |
| continuation-lr1e-3-e1 | 全层续训 | +11.77% | +65.98% | 3/9 | 5/9 | −1.95pp | +42.32% | 否 | 否 |
| continuation-lr3e-4-e1-devcap400 | 条件平衡/回放加权 | **+2.05%** | +16.31% | 3/9 | 5/9 | −0.99pp | +9.82% | 否 | 否 |
| head-only-lr1e-3-e3 | head-only | +2.44% | +33.09% | 3/9 | 4/9 | −3.05pp | +34.66% | 否 | 否 |
| residual-affine-scale | 残差校正（输出尺度） | +2.36% | **+7.82%** | 0/9 | 7/9 | +0.54pp | +17.56% | 否 | 否 |
| residual-ridge-feature | 残差校正（特征 Ridge） | +9.48% | +56.13% | 2/9 | 6/9 | −6.06pp | +35.00% | 否 | 否 |

结论：**没有任何候选达到预注册门槛**。全层续训/head-only/Ridge 在 40Hz10kN 的两根长轨迹
（3_1/3_2）上显著退化；条件平衡 cap400 最接近（折均 +2.05%、最差 +16.31%），affine 校正最“温和”
（最差 +7.82%）但 7/9 折恶化、0/9 折改善 ≥1%。工况内一致性全部为 false。

### 3.3 代表候选逐根 ΔRMSE（%）

| 整根 | 工况 | continuation-e1 | cap400 | head-only | affine |
| --- | --- | ---: | ---: | ---: | ---: |
| Bearing1_1 | 35Hz12kN | −18.92 | −7.34 | −20.88 | +1.16 |
| Bearing1_2 | 35Hz12kN | +0.58 | +3.27 | −0.10 | +1.16 |
| Bearing1_3 | 35Hz12kN | +7.69 | +3.10 | +7.10 | +1.59 |
| Bearing2_1 | 37.5Hz11kN | −6.21 | −1.07 | −6.00 | −0.02 |
| Bearing2_2 | 37.5Hz11kN | +19.90 | +4.85 | +8.39 | +1.44 |
| Bearing2_3 | 37.5Hz11kN | −7.92 | +1.27 | −5.54 | +0.57 |
| Bearing3_1 | 40Hz10kN | +18.22 | +16.31 | +33.09 | +7.82 |
| Bearing3_2 | 40Hz10kN | −0.73 | −0.26 | −0.28 | +6.44 |
| Bearing3_3 | 40Hz10kN | +15.87 | −1.68 | +6.19 | +1.06 |

### 3.4 `public/validation` 独立确认（候选在 9 根 LOO 池全部训练后评估）

| 候选 | pooled RMSE | Δ | 1_4 Δ | 2_4 Δ | 3_4 Δ | pooled Δ高估 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control（官方原样） | 681.1598326043112 | — | — | — | — | — |
| continuation-lr3e-4-e1 | 651.6266612496216 | **−4.34%** | +13.40% | −8.22% | −4.48% | +2.20pp |
| continuation-lr3e-4-e3 | — | −2.38% | +6.83% | −6.11% | −2.44% | +1.55pp |
| continuation-lr1e-4-e3 | — | −3.05% | +8.13% | −7.23% | −3.13% | +1.61pp |
| continuation-lr1e-3-e1 | 664.6490427480561 | −2.42% | +8.16% | −2.77% | −2.53% | +1.55pp |
| continuation-devcap400 | — | −1.17% | +0.29% | −4.97% | −1.15% | +0.18pp |
| head-only-lr1e-3-e3 | — | −2.79% | +6.94% | −5.12% | −2.87% | +1.31pp |
| residual-affine-scale | — | −0.08% | +1.08% | +0.98% | −0.10% | +0.30pp |
| residual-ridge-feature | — | −2.92% | +6.31% | −18.85% | −2.89% | +1.43pp |

复现 check：control 与 T3 `681.1598326043112`、lr=3e-4 `651.6266612496216`、lr=1e-3
`664.6490427480561` 均一致（`checks.control_init_valid_matches_t3` 等三项 = true）。
**事实**：包内 validation 的 −2.4%～−4.3% 收益全部来自 2_4/3_4，最薄设备 1_4 一律恶化
（+1%～+13%）；同一候选在 LOO 的 9 根上折均退化。→ T3 的“validation 改善”不能当作跨设备收益。

### 3.5 stream-fit 迁移检查（fit=1_1+1_2+2_1=775 行；eval=6 根未参与拟合整轴承）

| 候选（全层续训） | pooled ΔRMSE | 1_3 | 2_2 | 2_3 | 3_1 | 3_2 | 3_3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| continuation-lr3e-4-e1 | −0.37% | +1.50% | +3.17% | −4.40% | −1.74% | +0.05% | +2.03% |

775 行拟合的候选跨设备方向不一致（3 改善/3 恶化），与 LOO 结论一致。

## 4. 候选可执行性（round4 hooks）

| 候选 | 实现方式 | 制品可加载性 | stream 可执行 |
| --- | --- | --- | --- |
| 全层续训 lr/epoch 网格 | 官方 worker 续训（官方 checkpoint 起点；保 Adam/标准化/目标缩放/批次语义） | 官方 checkpoint | 是（官方 worker 路径） |
| cap400（条件平衡/回放加权） | 逐设备 sha256 截断 400 行后官方 worker 续训 | 官方 checkpoint | 否（driver 的 build_fit_samples 只支持全局 max_samples 截断，不支持逐设备 cap；需共享 driver 扩展） |
| head-only | 主环境 numpy 冻结 w1/b1、仅训练 w2/b2，产出官方格式 checkpoint；**官方 worker 加载并预测验证通过**（`checks.head_only_artifact_loadable_by_official_worker`） | 官方 checkpoint（可加载） | 是（round4 `custom_trainer_module`） |
| affine 输出尺度校正 | 官方 MLP 输出上拟合标量 a，把 a 吸收进 target_scale/target_mean，复制官方 checkpoint（pred'=a·pred），**官方 worker 加载/解析等价校验通过**（`affine_metadata_loadable_equals_analytic`，最大绝对差 <1e-6） | 官方 checkpoint（可加载） | 是（round4 `custom_trainer_module`） |
| Ridge 特征残差 | 主环境 sklearn：34 维特征 → 残差；预测 = max(0, 官方输出 + Ridge) | 非官方 checkpoint，需推理 wrapper | 是（round4 `custom_predictor_module`，但不属于官方制品链） |

本轮 `tasks/bearing/round4.py` 实现了共享 driver 的三个通用 hook（Lead 所有 driver，未改共享文件）：

- `train_candidate(driver, *, base, fit_samples, preset, out_dir, candidate_id, round_index)`：
  `preset.custom_family ∈ {head_only, affine_scale, ridge_residual}`；其他/缺省返回 `None` → 官方 worker 续训（零行为变化）。
- `predict(driver, *, model, features, sample_ids, scratch_dir)`：仅候选 `meta.custom_predictor_module` 时启用；
  先取 `driver._official_predict` 官方 MLP 输出，再应用校准（affine 制品直接走官方 checkpoint，无需此钩子）。
- `gate(driver, *, candidate, incumbent, static, support, gate_rule)`：预注册替代证据门控（见 §5.3）。

## 5. r4 stream 完整闭环（run `bearing-stream-r4-20261112T140100Z`）

### 5.1 运行身份

- 配置：`configs/drift/bearing_stream_r4.json`（sha `d7790216…`；运行前冻结；E0/E2/门控/监测/回滚语义与 r1 相同）
- 命令：`scripts/run_unified_harness.py stream --task B --config configs/drift/bearing_stream_r4.json --decision-policy rule --out-root outputs/experiments/d5-bearing --experiment-id bearing-stream-r4-20261112T140100Z`
- 结果：**COMPLETED**、checks **14/14 PASS**、语义摘要 `fe312b1e…`、verdict **MAINTAIN**、零网络（qwen 0/cloud 0）。

### 5.2 逐事件对照（分钟级 RMSE；E0=静态官方 checkpoint，E2=自适应）

| 事件 | 设备 | n | E0 RMSE | E2 RMSE | E2−E0 | 高估率(E0/E2) | 决策 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| bearing-dev-01 | Bearing2_1 | 491 | 171.815 | 171.815 | 0 | 0.3747 / 0.3747 | TRAIN（探索预算，训练 affine 候选） |
| bearing-dev-02 | Bearing2_2 | 161 | 404.128 | 404.128 | 0 | 0.5901 / 0.5901 | KEEP（无漂移触发） |
| bearing-dev-03 | Bearing2_3 | 533 | 127.827 | 127.827 | 0 | 0.4447 / 0.4447 | KEEP；候选前向门控 DEFER（见 §5.3） |
| bearing-gate-01 | Bearing2_4 | 42 | 390.815 | 390.815 | 0 | 0.9524 / 0.9524 | 独立门控 DEFER（42<200 样本） |
| bearing-gate-02 | Bearing2_5 | 339 | 866.072 | 866.072 | 0 | 0.8083 / 0.8083 | 独立门控 DEFER（替代证据未满足） |

聚合：E0 均值 RMSE 392.131 → E2 均值 392.131（Δ=0）→ **MAINTAIN**；晋升 0、回滚 0（E2 全程保持静态基线）。

### 5.3 候选与门控证据链（替代证据口径）

候选 `cand-B-1-1`：preset `affine-scale-calib-v1`，custom_family `affine_scale`；
拟合集 = init_fit(1_1,1_2) + 已评分 dev-01(2_1) = **775 行**；拟合标量 **a = 0.8182170317598253**；
制品为官方格式 checkpoint（sha `ea3e9928…`，`meta.artifact_kind=official_checkpoint_affine_scale_calibrated`）。

门控记录（`gates/`）：

| 门控 | 设备/样本 | 候选 vs 现役 | 前向守卫（ΔRMSE≤+1%、Δ高估≤+2pp） | 替代证据 | 判定 |
| --- | --- | --- | --- | --- | --- |
| forward_shadow（dev-03） | Bearing2_3，533 | RMSE 127.431 vs 127.827（**−0.31%**）；高估 0.3189 vs 0.4447（**−12.57pp**）；P95 −35.11% | 通过 | 不满足：方向一致 1/9；最差整根 +7.82%>+2%；P95 +17.56%>+5% | **DEFER** `GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET` |
| independent block-01（2_4） | Bearing2_4，42 | RMSE 316.654 vs 390.815（**−18.98%**）；高估 0.9286 vs 0.9524（−2.38pp）；P95 −18.47% | —（样本不足，交默认逻辑） | 不检查 | **DEFER** `GATE_SUPPORT_INSUFFICIENT`（42<200） |
| independent block-02（2_5） | Bearing2_5，339 | RMSE 675.735 vs 866.072（**−21.98%**）；高估 0.7906 vs 0.8083（−1.77pp）；P95 −21.90% | 通过 | 不满足（同一 LOO 报告） | **DEFER** `GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET` |

替代证据规则（Lead 2026-11-12 批准方向，`gate_rule.substitute_evidence` 预注册）：
(a) preset 级 LOO 证据：≥2 根留出整轴承、≥2 工况方向一致，且最差留出设备 RMSE 恶化 ≤2%、
高估率上升 ≤2pp、P95 ≤5%；(b) 流内前向门控事件不出现实质退化：RMSE ≤+1%、高估 ≤+2pp；
(c) 通过时记 `PASS_SUBSTITUTE_LOO`（含 LOO 报告 sha + 门控指标）；(d) 不满足则维持默认 DEFER。
证据完整性不放宽：门控事件仍需 `min_support_samples>=200`、封存后才释放标签、门控/审计/锁定数据永不拟合。

**本运行结论**：规则 (a) 不成立（`residual-affine-scale` 的 LOO 逐根方向一致仅 1/9、最差 +7.82%、P95 +17.56%），
因此即使 (b) 前向守卫通过，门控仍 DEFER，E2 保持静态基线。`result.json` 的 checks 中
`unregistered_preset_not_trained=true`、`locked_units_never_opened=true`、`startup_zero_data_opens=true`。

### 5.4 红线与边界核查

- `Bearing3_5`：审计 `locked_units` 含 `Bearing3_5`，`per_unit` 无 3_5 记录，打开 0（`locked_units_never_opened=PASS`）。
- `Bearing1_5`：仅 `open_old_domain_audit_features`（parsed_label=false，审计特征），未拟合。
- `Bearing2_4/2_5`：仅门控阶段 JSONL/raw 特征读取；未进入拟合（`fit_event_ids` 只含 init_fit + bearing-dev-01）。
- 先封存后反馈：`seal_before_feedback=PASS`；负向探针（feedback_before_seal / tampered_seal / forged_event_id）全部拒绝。
- 锁定数据/网络：qwen_calls 0、cloud_writes 0；未改 r1 运行与 r1 配置。

## 6. 补充分析：affine 校正的逐根行为（解释门控设备收益的来源）

说明：下表由运行产物 `work/control/all_train_rows/predictions.raw.jsonl`（官方 checkpoint 在 public/train
全部 7032 行的封存预测，按行对齐）与 public/train 标签确定性计算，属于**运行产物的追加分析，
不是预注册指标**，只用于解释 §5.3 的门控设备收益与 §7 的门槛差距。

- 用 stream 同构拟合集（1_1+1_2+2_1 = 775 行）拟合的 affine `a = 0.8182`（与 r4 候选一致）；
- 逐根结果（Δ 相对官方 checkpoint）：

| 整轴承 | 工况 | n | 官方 RMSE | affine RMSE | ΔRMSE | Δ高估 | ΔP95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bearing1_3 | 35Hz12kN | 158 | 482.53 | 380.47 | **−21.15%** | −1.90pp | −21.00% |
| Bearing2_2 | 37.5Hz11kN | 161 | 404.13 | 319.07 | **−21.05%** | −3.11pp | −21.07% |
| Bearing2_3 | 37.5Hz11kN | 533 | 127.83 | 127.43 | −0.31% | −12.57pp | −35.11% |
| Bearing3_1 | 40Hz10kN | 2538 | 253.16 | 408.34 | **+61.30%** | −25.49pp | −61.64% |
| Bearing3_2 | 40Hz10kN | 2496 | 210.07 | 316.68 | **+50.75%** | −31.97pp | −71.00% |
| Bearing3_3 | 40Hz10kN | 371 | 222.26 | 187.81 | **−15.50%** | −4.58pp | −20.76% |

解读：775 行拟合出的 a=0.82 校正对「官方模型高估」的设备（1_3/2_2/2_3/3_3，尤以 37.5Hz 工况
与 stream 门控设备 2_4/2_5 为代表）非常有效；但 40Hz 两根长轨迹（3_1/3_2）官方模型本来偏低，
统一缩小放大了欠估 → 最差整根远超 +2% 门槛。也就是说：**affine 的方向是对的，缺的是“条件化”**
（按工况/设备长度或预测分位分段校准），这正好对应 §7 的下一轮条件。

补充：8 根拟合的 LOO affine（a≈1.01，见 §3.2）与 stream 775 行拟合的 affine（a=0.818）分布差别很大，
说明预注册替代证据需要「与 stream 拟合集同构」的 LOO 设计，否则会低估/错估候选的真实跨设备行为。

## 7. 晋升所需条件（本轮未满足，明确列出）

1. **门控支持**：独立门控需要 ≥2 台真实独立设备且每台 ≥200 样本（或由 Lead 预注册“多门控块合并/门控后仍有下一事件生效”的规则）；
   当前 2_4 仅 42 样本、2_5 1 台，满足不了原 `min_independent_units=2 + min_support_samples=200`。
2. **preset 级替代证据**：候选须在 ≥2 根留出整轴承、≥2 工况上方向一致，且最差留出设备 RMSE 恶化 ≤2%、
   高估率上升 ≤2pp、P95 上升 ≤5%（Lead 2026-11-12 口径）。当前 affine：方向一致 1/9、最差 +7.82%、P95 +17.56% → 不满足。
3. **替代证据与 stream 拟合集同构**：LOO 折必须评估“与 stream 相同的拟合构成（init_fit + 已评分事件）”
   下的候选行为；本轮 affine 的 8 根拟合 (a≈1.01) 与 775 行拟合 (a=0.818) 不同分布，是替代证据失配的主因。
4. **门槛差距的具体补法（下一轮建议）**：
   - 把 affine 升级为**条件化校准**（按工况/设备长度/预测分位分段；或加单调约束），先做预注册 LOO，
     目标最差整根 ≤+2%、≥2 工况方向一致；
   - 或预注册“stream 同构 LOO”为替代证据（拟合集=init_fit+锚定整根，评估 6 根未参与拟合整根），
     并用它约束候选（当前错误方向会因 40Hz 两根被直接拒绝）；
   - 若保持现规则，需要未来数据流提供 ≥2 台 ≥200 样本的独立门控设备，或把门控块放在仍有后续事件生效的位置。

## 8. 成本

| 项 | 值 |
| --- | --- |
| LOO 全流程 | wall 168.8 s；worker 训练 54 次 / 预测 68 次；worker 训练累计 53.91 s；worker 峰值 RSS 66.11 MB；主环境 head-only/Ridge（numpy 2.1.3） |
| r4 stream 全流程 | wall 22.589 s；CPU 16.75 s；峰值 RSS 53.96 MB；候选训练阶段 0.712 s（含 1 次官方 worker 预测用于取基准输出）；推理 8.359 s；数据源打开 13 次；qwen/cloud 0 |
| 候选训练成本 | 全层续训 1 epoch（7032 行）≈1.8 s/次（worker），LOO 中 54 次训练合计 53.91 s；affine/head-only 主环境秒级；Ridge 毫秒级 |

## 9. 复现命令

```powershell
# 0) 本地路径环境（脚本只读 env/参数，不写死本机路径）
. D:\zhixun-engine\logs\set_env.ps1

# 1) 整根 LOO 候选筛选（预注册 configs/experiments/bearing_loo_r4.json；先落预注册再训练）
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_loo_r4.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 2) r4 stream 完整闭环（E0 静态 + E2 自适应；--decision-policy rule）
.\.venv\Scripts\python.exe -X utf8 scripts\run_unified_harness.py stream --task B `
  --config configs\drift\bearing_stream_r4.json --decision-policy rule `
  --out-root outputs\experiments\d5-bearing --experiment-id bearing-stream-r4-<UTC>

# 3) 离线单测（合成数据，不依赖原始数据/worker）
.\.venv\Scripts\python.exe -X utf8 -m unittest tests.unit.test_bearing_round4 -v
```

运行目录已存在时脚本拒绝覆盖（新实验新 ID）；r1 运行与 r1 配置未修改。

## 10. 产物索引

| 路径 | 内容 |
| --- | --- |
| `configs/experiments/bearing_loo_r4.json` | LOO 预注册（折、候选、门槛、选择规则、stream 映射） |
| `configs/drift/bearing_stream_r4.json` | r4 stream 预注册（presets、替代证据门控、LOO 报告 sha） |
| `scripts/run_bearing_loo_r4.py` | LOO 入口（预注册→9 折→init_valid→迁移检查→判定/决策/表格） |
| `src/zhixun_engine/tasks/bearing/round4.py` | round4 custom trainer / predictor / gate 钩子（PASS_SUBSTITUTE_LOO） |
| `tests/unit/test_bearing_round4.py` | 20 项离线单测（门控替代证据、校准预测、LOO 聚合门槛、r4 配置约束） |
| `outputs/experiments/d5-bearing/loo-r4-20261112T2215Z/` | LOO 规范运行：`pre_registration.json`、`result.json`、`decision.json`、`checks.json`、`candidates/*.json`、`work/`（逐折训练/预测封存与 worker 日志）、`tables/` |
| `outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z/` | r4 stream 运行：`result.json`、`checks.json`、`per_event.json`、`gates/`、`candidates/`、`state/`、`ledgers/`、`audit/` |
| `outputs/experiments/d5-bearing/loo-r4-20261112T2145Z/` | 开发期失败 run（脚本 bug：特征展平函数误用 + 汇总 KeyError；未产生 result.json，candidate JSON 仅保留不引用） |

## 11. 未完成 / 限制

1. **未晋升任何候选**：E2 在 r4 全程等于 E0（MAINTAIN）；没有“晋升后实际收益”可报，只有候选门控证据。
2. LOO 对候选保守（control 见过留出整根），不能当作候选绝对泛化成绩；真正独立的 gate 设备证据见 §5.3/§6。
3. `cap400`、`head-only`、`Ridge` 在本轮 LOO 中 `stream_executable=false`（driver 扩展前评估）；
   round4 hooks 已让 head-only/affine/Ridge 可执行，但 cap400 仍需共享 driver 的逐设备 cap 支持（未改共享文件）。
4. B-RUL 标签来源仍登记 `draft`；官方评分脚本/SDK 契约/隐藏测试集不在本地，本文数字不得外推 `B_OFFICIAL`。
5. 2_4 只有 42 样本、2_5 单台设备，门控统计稳定性受限（与 `configs/data_splits/bearing.json` 的既有说明一致）。
6. 本轮未做真实 Qwen 决策（rule 路径）；preset 菜单已提供给 Qwen 集成（见 §12）。

## 12. 给 Qwen 菜单的 preset（Lead 汇总用）

| preset_id | 一句中文描述 |
| --- | --- |
| `affine-scale-calib-v1` | 官方 checkpoint 输出尺度保守校正（不改网络权重、官方格式制品可加载；整根 LOO 未达替代证据门槛，2_4/2_5 独立门控显著改善） |
| `continuation-lr0.0003` | 官方 checkpoint 全层续训 1 epoch lr=3e-4（D0-3 已登记；包内 validation −4.34%，旧域与整根 LOO 退化） |

## 13. 第二预注册周期（stream-composition，Lead 批准的有界验证）

**批准与边界**：Lead 2026-11-12 批准一个 ≤40 分钟的有界第二预注册周期，只验证
「condition-aware 输出尺度校正能否在**与 stream 拟合集同构**的留出评估上过预注册门槛」；
通过才写 `bearing_stream_r4b.json` 跑 stream，不通过立即停止。**结论：不通过 → 立即停止**，
未跑 r4b stream，第一轮 MAINTAIN 交付保持正式有效。不覆盖第一轮产物。

### 13.1 预注册与协议

| 证据 | 值 |
| --- | --- |
| 预注册配置 `configs/experiments/bearing_loo_r4b.json` | sha256 `ced7de9b4457327562952492c10e61d029eb1f8ddc12d942b89b54598d87262d` |
| 运行 | `loo-r4b-20261112T2215Z`（result.json sha256 `3ad902825c810613a1355ad460a70a1247d20dce3bdf637d5d701bb6b5076829`） |
| 运行 checks | 8/8 全 true（预注册先落盘、control 复现 T3 681.1598…、3_5 未读、2_5 gate 未读、1_5 audit only、三时点齐全、折与拟合池不重叠、condition-aware 校准 checkpoint 官方 worker 可加载） |
| 成本 | 全流程 wall 14.6 s；官方 worker 预测 5 次；**无模型训练**；校正拟合主环境秒级 |

- **时点构造**（与 stream 一致）：S1 = dev-01 评分后，拟合池 = init_fit(1_1,1_2)+Bearing2_1 = 775 行；
  S2 = 再 +Bearing2_2 = 936 行；S3 = 再 +Bearing2_3 = 1469 行。
- **评估**：该时点未参与拟合的整根全部行（S1 6 根 / S2 5 根 / S3 4 根）+ 官方
  `public/validation`（1_4/2_4/3_4，每个时点都评估），共 24 条（时点×整根）记录。
- **控制候选 = 官方 checkpoint 原样**（不重训、不拿 9 根训练数据重训冒充）；候选只在该时点
  获准拟合池上做校正拟合。`Bearing1_5` 仅审计报告（不计门槛）；**`Bearing2_5` 本周期不读**，
  保持独立门控证据纯净、避免用门控设备反推替代证据（证据完整性优先）。
- 候选：a) 全局 affine 复查；b) condition-aware affine（训练侧按 1_/2_/3_ 条件分组建模 a_c，
  推理侧用拟合池特征训条件分类器，分布外样本回退 identity）；c) 分段 affine（按拟合池预测 RUL 中位数两段）。
- 门槛（Lead 批准）：折均 ΔRMSE ≤ −1%、最差未拟合整根 ≤ +2%、折均 Δ高估 ≤ +2pp、最大 ΔP95 ≤ +5%、
  且 ≥2 个工况方向一致（工况平均 ΔRMSE < 0）。

### 13.2 结果（24 条评估记录聚合）

| 候选 | 折均 ΔRMSE | 最差未拟合整根 ΔRMSE | 折均 Δ高估 | 最大 ΔP95 | 工况方向一致 | 预注册合格 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| global-affine | **+21.15%** | +264.81% | −15.74pp | −18.47% | 2/3 | 否 |
| condition-aware-affine | +47.86% | +360.26% | −17.38pp | +2.25% | 2/3 | 否 |
| segmented-affine | +28.45% | +302.83% | −12.80pp | −24.94% | 2/3 | 否 |

逐工况折均 ΔRMSE：

| 候选 | 35Hz12kN | 37.5Hz11kN | 40Hz10kN |
| --- | ---: | ---: | ---: |
| global-affine | **−40.15%** | **−14.65%** | **+69.71%** |
| condition-aware-affine | **−40.80%** | **−17.87%** | **+125.05%** |
| segmented-affine | **−43.11%** | **−15.85%** | **+86.38%** |

逐时点/逐根明细见 run 的 `result.json.candidates[*].folds`（字段 timepoint_id / unit_id /
condition / reference / candidate / delta）。典型事实：S2 时点 40Hz 两根最长轨迹
（Bearing3_1/3_2）在 global-affine 下 ΔRMSE 分别 **+229.6% / +264.8%**、condition-aware 下
+252.8% / +353.6%；而 35Hz/37.5Hz 的未拟合整根（1_3、2_2、2_3、3_3、1_4、2_4）多数大幅改善。

审计设备 Bearing1_5（audit only，不计门槛）：control RMSE 724.2715；三候选分别为
466.47 / 251.64 / 431.57（注意：1_5 属流内已见工况 35Hz12kN，其大幅改善不改变跨工况失败结论）。

condition-aware 校准 checkpoint（权重=官方 base，校正参数嵌入 metadata；sha256
`5c56808fa8cf8063dedb1f9cb5986c7213b66bf7d846d03f468e624387d2d640`）被官方 worker
成功加载并在 1679 行 validation 上完成预测，metadata 回读 `round4_predictor=condition_affine`。

### 13.3 判定与瓶颈（更新）

- **判定：全部不合格 → 按批准边界立即停止第二周期**；保留第一轮 MAINTAIN + DEFER 正式交付，
  不写 `bearing_stream_r4b.json`、不跑 r4b stream（避免“为通过门控而改证据”）。
- **瓶颈定位（比第一轮更精确）**：三类校正在 stream 拟合池**出现过的工况**（35Hz12kN / 37.5Hz11kN）
  上全部大幅改善（折均 −14.65%～−43.11%），但在 **stream 拟合池从未出现过的工况**（40Hz10kN）
  上灾难性退化（+69.71%～+125.05%）。退化主因是**条件覆盖缺失**，不是校正公式或分类器精度：
  - condition-aware + 逐样本 OOD 回退仍失败——40Hz 样本被条件分类器判入 37.5Hz 且落在
    该条件质心距离包络内，因此仍被缩小；逐样本条件分类在“未见工况”上没有可靠的拒绝信号。
  - 任何在 775～1469 行拟合池上拟合的输出校正，都无法保证对完全未见工况不退化；
    “最差未拟合整根 ≤+2%”在这种条件覆盖下不可达。
- **下一轮晋升所需条件（在前述 §7 基础上更新）**：
  1. 数据流必须能提供 40Hz（或任何未在拟合池出现的工况）的获准样本，或预注册“未见工况
     不校正”的**可验证**规则（需要强判别器/条件自适应特征，且必须在该周期内被验证）；
  2. 或把替代证据限定在“同条件”范围，并明确不承诺跨条件收益（则不能宣称跨工况改善）；
  3. 门控侧仍需要 ≥2 台 ≥200 样本的独立设备（当前 2_4=42、2_5 单台），或门控后仍有下一事件生效。
- 本周期**没有产生可晋升候选**，因此不更新 Qwen 菜单（仍为 §12 两个 preset）。

### 13.4 复现命令与产物

```powershell
. D:\zhixun-engine\logs\set_env.ps1
.\.venv\Scripts\python.exe -X utf8 scripts\run_bearing_loo_r4b.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"
```

产物：`configs/experiments/bearing_loo_r4b.json`、`scripts/run_bearing_loo_r4b.py`、
`src/zhixun_engine/tasks/bearing/round4.py`（新增 condition/segmented 校正与 checkpoint
metadata 嵌入）、`tests/unit/test_bearing_round4.py`（新增离线单测）、
`outputs/experiments/d5-bearing/loo-r4b-20261112T2215Z/`
（`pre_registration.json`、`result.json`、`decision.json`、`checks.json`、`work/predict/`、`tables/`）。
第一轮 `loo-r4-20261112T2215Z` 与 `bearing-stream-r4-20261112T140100Z` 未被覆盖。
