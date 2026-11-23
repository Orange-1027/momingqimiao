# R28 轴承长寿命误差攻关与发动机多模型优化（系统说明与验收记录）

- 轮次：R28（延续 R27 工程，不是新建项目）
- 范围：`A_SIMULATED`（本地模拟口径；不是官方成绩）
- 冻结边界：R20 数据协议冻结划分、合法轮次时序、锁定终测隔离；本轮**未打开锁定终测**、**未进行官方试运行或正式提交**、**无外网**、单种子配对描述性比较（不作显著性声明）
- 资源口径：4 核 CPU / 8 GB RAM / 无 GPU；数值库单线程

## 0. 工程接管、基线与回滚点

| 项 | 值 |
|---|---|
| R27 最终提交 / 验收 | `2799e70`，R27 验收 PASS（A_SIMULATED，附条件） |
| R27 验收态回滚标签 | `r27-accepted-2799e70` |
| R28 基线提交 | `c94ec95`（把 R27 验收时工作区里待提交的交付文档与身份清单冻结进 Git） |
| R28 起点回滚标签 | `r28-baseline` |
| R28 最终提交 | 见 §7（代码提交后以 `delivery_identity.py --write` 渲染身份清单并保留为工作区未提交修改，沿用 R27 约定） |
| R28 验收回滚标签 | `r28-accepted`（R28 最终提交，见 §7） |

接管核验（不是照抄报告）：

1. Git HEAD、工作区与 R27 提交核对；本机 Git 对保留设备名目录 `platform_sdk/aux/` 受 `core.protectNTFS` 影响产生误报，仓库本地设 `core.protectNTFS=false` 消解（该目录内容与 HEAD 逐字节一致，已核实）。
2. 阅读 R27 总说明、R27 独立审计、R27 Qwen 记录、交付身份与必要 Harness 源码（`contest_submission.py`、`r27_aux.py`、`numpy_family.py`、`r25_strategy.py`、`baselines/model.py`/`train.py`、`HARNESS_SDK.md` 产物/预测合同）。
3. 核实 A/B/C 工业模型（MLP hidden 32/24/32）、训练策略（R25 `legacy|fixed|rule` 三档与冻结配方菜单）、多模型辅助预测（嵌套家族 + 冻结风险约束 + 粗权重选择）、模型保存/加载（`checkpoint.npz` + 声明文件随候选产物；加载路径统一走 `load_checkpoint_predictor`）、自动切换（`off|fixed|auto` + 注册默认）、晋升与回滚（确定性门控 + `check_rollback` 前驱核验）。
4. 在 R28 代码树上把 R27 验收四臂**逐臂复现**（见 §1），并建立上述回滚点后，才进入研发。

## 1. R27 有效基线复现（R28 接管门，4/4 PASS）

在 R28 冻结代码树上，用 R27 `frozen-config.json` 的原始参数复跑四臂（`scripts/run_r25_benchmark.py`，输出 `outputs/experiments/r28-repro/final-gate/`）：

| 臂 | R27 selected sha256 | R28 复现 | 决策 | 逐轮指标差 | summary 深比较 |
|---|---|---|---|---|---|
| E1-A（A 纯 MLP） | `0ef89ec6…` | `0ef89ec6…` | 10/10 相同 | 0 | 0 |
| E1-B（B 纯 MLP） | `b31786fb…` | `b31786fb…` | 10/10 相同 | 0 | 0 |
| E2-B（B 规则+自动切换） | `44c90413…` | `44c90413…` | 10/10 相同 | 0 | 0 |
| E1-C（C 纯 MLP） | `77d9f162…` | `77d9f162…` | 10/10 相同 | 0 | 0 |

- 复现指标与 R27 完全相同：A macro-F1 `0.9638660172037695`；B 最终 public RMSE `435.0225`（R1 全长审计 1679 行 `636.5992`）；C RMSE `50.9700`、NASA `3.7857e9`、MAE `38.0645`。
- 唯一哈希差异是 `harness_sha256`（R27 之后一次性提交 `1d2714b` 引入 `dataset_mode` 默认值切换）与 `git_head`；显式 env 臂的行为经逐轮决策与指标 0 差验证为中性。
- 发现并修复一个 R27 遗留的**实验工具溯源缺陷**：`--r27-mode off` 原先不导出 `CONTEST_R27_MODE`，在 `1d2714b` 之后会被解释为“未设置=注册默认”（B=auto），导致同参数的 E1-B 复跑实际运行了嵌套家族。R28 让 runner 始终显式导出 mode（含 off），E1-B 由此恢复为真正的纯 MLP 复现（`b31786fb`）。该缺陷只影响实验工具，不影响 R27 已验收产物。

## 2. R27 C 家族负结果勘误（本轮重要发现）

R27 记录中的 C 嵌套家族（E1f-C/E2-C，sqrt 目标随机森林）“负迁移”结论是**度量缺陷**，不是模型结论：

- R27 `build_candidate` 在选择权重时对 sqrt 家族预测做了平方（回到原始尺度），但 `AuxBlendedModel.predict` 直接混合了未反变换的 sqrt 尺度输出。
- 用 R27 运行时的代码字节与 R27 产物逐样本复放：R27 记录的候选 RMSE（E1f-C R1 `79.912606`、R10 `103.358717`；E2-C R1 `79.912606`、R4 `77.780161`、R7 `77.030935`、R10 `103.358717`）被**旧路径逐位复现**；修复逆变换后同批样本为 `51.19/50.04/51.19/50.07/49.91/50.04`，均优于/接近同轮 MLP。
- R27 决策记录自身也留下证据：selection 中 family.rmse=`52.590415`（等于“已平方”复放），而 raw 家族=`131.962285`，main=`52.020852`。
- 影响范围：仅 C 的 sqrt 家族路径；A/E1-A、B/E2-B、C/E1-C 三条被验收基线不受影响（identity/off 路径已逐轮 0 差验证）。R28 修复该逆变换并在 R28 C 实验中重新检验（§4）。

## 3. 任务一：B 轴承长寿命误差攻关

### 3.1 诊断（真实产物，非报告转述）

R27 B 基线的误差高度集中（冻结 1679 行全长审计）：

- RUL>500 的两个长寿命箱占**总 MSE 的 99%**（(500,1000]：500 行 RMSE 452.4；(1000,inf]：514 行 RMSE 1008.9）；Bearing3_4 单设备占**总 MSE 的 95%**。B1_4/B2_4 仅 122+42 行。
- 长寿命系统性低估：B3_4 早期寿命行真实 RUL≈1257，MLP 与 ET 都塌缩到≈240；B3_4 内部 Spearman(pred,true)=−0.445（预测顺序反向）。
- 特征条件上限（kNN 用 FIT 参考、验证并集查询）：kNN k=25 全长 RMSE 637.59（长寿命 944.8），即 R27 E2-B 已处于**训练分布的特征条件均值**；测试行是标签漂移的：514 条 RUL 1000–1514 行全部来自单一长寿命设备 B3_4（寿命 1515 min），其早期特征与其它轴承“健康”行无法区分；kNN 邻居 29% 来自 B2_3、27% B3_3、18% B2_1、10% B1_2、9% B3_1，条件均值≈350 vs 真值≈1257。
- 设备迁移探针：仅用 condition-3 FIT 训练 ET 可把 B3_4 长寿命 RMSE 从 986 降到 699，但 B1_4 被毁到 679；按特征的路由器失败（B1 路由准确率 0% / B2 81% / B3 37%）。→ 只能做**特征门控的折中**，不能硬路由。
- 无信号下限：逐设备常数预测整体 RMSE 415.55；真实 RUL 分箱均值（需要知道阶段）116.54。636.6→415.6 的差距是“知道是哪个设备”，415.6→116.5 是“知道寿命阶段”，二者在测试时都不合法。
- 结论：**主因是设备漂移下的特征表达限制**（长寿命偏差是其症状）；模型族几乎无关（长寿命段 MLP 1040 / HGB 1032 / ET 986 / kNN 945）；权重 0.15 是冻结风险约束下的合理折中，更大权重只会用 B1_4/严重高估换取长寿命。

### 3.2 有针对性的模型实验（离线筛选，冻结同口径）

筛选条件：只用当轮累计 FIT 训练；用冻结 `r27_aux._select_weight` 在当轮公开验证行（1258 行）选权重；在冻结 1679 行并集 + 逐设备/短寿命段/严重高估率上评估（`outputs/experiments/r28-b/screening/CANDIDATES.md`）。候选包括：tuned ExtraTrees、HGB（sqrt/log/raw 目标、长寿命加权）、更深 MLP、残差/阶段门控设计、kNN、3–5 seed 集成。关键行：

| 候选（选中权重） | 并集 RMSE | 相对 R27 | B1_4 | B2_4 | (0,100] | (100,200] | severe | 保护 |
|---|---|---|---|---|---|---|---|---|
| **mlp_sqrt_ens3（w=0.50）** | **615.91** | **−3.25%** | 253.9 | 123.2 | 166.1 | 168.7 | 0.0923 | 全 PASS |
| mlp64_sqrt 单 seed（w=1.0） | 619.55 | −2.68% | 234.0 | 143.8 | 168.3 | 145.2 | 0.0703 | 全 PASS |
| hgb_sqrt_longweight（w=0.15） | 592.41 | −6.94% | 253.6 | 334.7 | 271.7 | 341.6 | 0.2573 | FAIL severe |
| hgb_raw_longweight（w=0.25） | 519.41 | −18.4% | 254.6 | 319.4 | 259.0 | 337.5 | 0.2728 | FAIL severe |
| R27 numpy ET（w=0.15，对照） | 642.86 | +0.98% | 252.2 | 333.3 | 276.5 | 353.3 | 0.2531 | ≈E2 对照 |

机制：获胜家族是**宽单隐层 MLP（hidden 64）× 3 seed 平均、sqrt RUL 目标、纯 NumPy 前向**，它不试图抬升长寿命段，而是把短/中寿命段从官方 1×24 MLP 的欠拟合中拉回来，并顺带小幅改善 B3_4；长寿命段停留在特征条件上限（(1000,inf] 995.8 vs 1008.9）。单 seed 波动大（并集 574–632）故取 3 成员平均；5 成员平均反而略差（619.78）不采用。

### 3.3 十轮前向配对验证（同冻结协议/种子）

| 臂 | 说明 | 最终轮 | RMSE | 相对 | 设备等权 | B1_4 | B2_4 | (0,100] | (100,200] | severe | 保护 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-E2B | R27 基线复跑 | r05 | 636.60 | 0.00% | 416.81 | 251.75 | 334.66 | 275.49 | 359.92 | 0.2537 | PASS（复现） |
| REF-E1fB | R27 E1f 固定 ET 复跑 | r03 | 621.02 | −2.45% | 411.29 | 253.57 | 332.87 | 280.80 | 345.43 | 0.2680 | FAIL（已知两项） |
| CB1 | 固定模式 w=1.0 链 | r03 | 597.64 | −6.12% | 346.97 | **269.13** | 147.75 | 169.27 | 188.62 | 0.1024 | **FAIL B1_4 +6.9% → 拒绝** |
| CB2 | 规则+auto，start 1 | r08 | 627.60 | −1.41% | 358.84 | 260.67 | 159.85 | 165.43 | 192.87 | 0.1233 | PASS（auto 证据） |
| CB4 | 规则+auto，start 5 | r08 | 627.60 | −1.41% | 358.84 | 260.67 | 159.85 | 165.43 | 192.87 | 0.1233 | PASS（auto 证据） |
| CB5 | 固定策略+auto，start 5 | r08 | 627.60 | −1.41% | 358.84 | 260.67 | 159.85 | 165.43 | 192.87 | 0.1233 | PASS（auto 证据） |
| CB6 | 固定策略+auto start5，`SWITCH_HISTORY=fixed`（修正状态机） | r07 | 615.91 | −3.25% | 340.38 | 253.93 | 123.16 | 166.06 | 168.74 | 0.0923 | 全 PASS（与 CB3 产物逐字节相同） |
| **CB3（采用）** | **固定模式，start 5** | **r07** | **615.91** | **−3.25%** | **340.38** | **253.93** | **123.16** | **166.06** | **168.74** | **0.0923** | **全 PASS** |

- 采用 **CB3 配置**：`DEFAULT_MODES["B"]="fixed"`、`DEFAULT_FAMILIES["B"]="mlp_sqrt_ens3"`、B 起始轮 5（`START_ROUNDS["B"]=5`）、raw 混合空间；目标变换在家族内部完成（sqrt），主 checkpoint 仍是平台父模型真实续训。
- 起始轮 5 依据：CB1 在 R3 以 w=1.00 晋升时 B1_4=269.13 违反保护；B1_5 在 R5 首次进入 FIT 后再启用家族更稳。该起始轮随后被 CB3/CB4/CB5 三个独立链验证安全（本次为**确认性**设计，PREREGISTRATION.md §6/§7 如实记录其形成过程）。
- 说明：CB2/CB4/CB5 的 auto 链暴露 R27 遗留的自动切换历史记录形状缺陷（`record["enabled"]` 实际嵌套在 `record["plan"]["enabled"]`，且缺 `promoted`），会产生“启用→关闭→再试”的振荡；R28 以 `CONTEST_R27_SWITCH_HISTORY=fixed` 提供修正实现（默认 legacy 保持 R27 逐字节兼容）。CB6 用修正后的状态机验证：R1–R4 未到起始轮（不计入历史）→ R5 能力测试 w=0.50 PROMOTE → R6/R7 保持状态 w=0.75/1.00 PROMOTE → R8/R9 连续两轮 enabled 未晋升 → R10 确定性 `family_failed_twice_switch_back`；最终产物与 CB3 逐字节相同（615.91，全程保护 PASS）。固定模式是预注册优胜配置，交付默认采用固定模式，auto 作为已验证能力保留。
- 资源：CB3 wall 169.5 s / CPU ~160 s / 峰值 RSS 184 MB；CB6 98.5 s / 93.2 s / 183 MB；最终交付重跑（§5）B 147.4 s。

## 4. 任务二：C 发动机 HGB 落地

### 4.1 接入实现（sklearn 在正式训练与预测环境均可用）

- 新增 `platform_sdk/aux_family.py`：可插拔后端协议（`train/predict/save/load/describe` + `default_params` + `declaration_names`/`model_files`）与注册表；R27 纯 NumPy 家族（extra_trees/random_forest/ridge）原样迁入后端，文件与声明字节兼容；新增 `hgb` 后端（`HistGradientBoostingRegressor`，joblib 载荷 `aux_r28_hgb.joblib` + `aux_r28_hgb.json`，回归任务，允许参数白名单）。
- `platform_sdk/r27_aux.py` 改为经后端派发；新增 `CONTEST_R27_PARAMS`（JSON 覆盖后端默认参数）、`CONTEST_R27_BLEND_SPACE=raw|sqrt`、`CONTEST_R27_START_ROUND`、`CONTEST_R27_SWITCH_HISTORY=legacy|fixed`；选择/风险约束、声明格式、交付默认行为保持不变（off/fixed/auto 与 R27 显式参数行为逐项回归）。
- 预测路径：`load_checkpoint_predictor` 读取 checkpoint 同目录的声明/载荷 → `AuxBlendedModel`；**fail-safe**：sklearn 缺失、载荷缺失/损坏、特征数或任务不匹配、预测抛错时回退主 MLP（stderr 记录一次）；HGB 载荷 180 KB，候选产物 4 文件 ≈213 KB（远低于 64 文件/64 MiB 合同）。
- `scripts/run_r25_benchmark.py`：新增 `--r27-start-round/--r27-params/--r27-blend-space/--r27-mode default`，并把所有 r27 环境量显式记录到 `frozen-config.json`/`completed.json`；`--r27-mode default` 不导出任何辅助模型 env，端到端演练交付默认。
- 单测：`tests/unit/test_r28_aux_family.py`、`test_r28_sklearn_hgb.py`（训练/存取一致性、声明、start-round、blend space、回退、R27 向后兼容）；R27 两个辅助模型单测保持通过。
- Dockerfile COPY 增加 `aux_family.py`、`r28_bearing_family.py`（runtime 源文件 37→39）；交付身份清单在代码提交后重新渲染（§7）。

### 4.2 离线筛选与预注册（先于十轮运行）

复用 R27 筛选缓存 + 逐轮 1–10 提取（`outputs/experiments/r28-c/screening/`）。HGB sqrt-target 在 R5/R10 复现 R27 结论（约 47.2 vs 51.0）；R1–R4 的 NASA 尾风险由**冻结选择约束**（NASA ≤ 父 +5%、MAE、严重高估、逐设备/寿命阶段、最小增益）处理，blend space=sqrt 版本在 R1 即可附加并通过门控（与 R27 纯 sqrt 目标相比这是关键差异：R27 是纯 HGB 预测，R28 是**受约束的 MLP+HGB 混合**）。预注册写入 `outputs/experiments/r28-c/PREREGISTRATION.md`（early-round 风险、start_round、混合空间、HGB 参数、E1h/E2h 选择规则）。

### 4.3 十轮前向配对（C，28752 行审计）

| 臂 | 说明 | 最终 RMSE | 相对 | MAE | NASA | severe | engine-equal | FD001/2/3/4 | 结论 |
|---|---|---|---|---|---|---|---|---|---|
| E1 | R27 纯 MLP（复现） | 50.9700 | 0% | 38.0645 | 3.786e9 | 0.3345 | 44.120 | 39.74/40.96/52.43/61.38 | 基线 |
| **E1h（采用）** | 固定模式 hgb，start 1，sqrt 混合 | **47.1582** | **−7.48%** | **33.7518** | **1.918e9** | **0.2701** | **40.719** | **36.91/39.55/46.96/56.43** | **全 PASS** |
| E2h | 规则+auto hgb，start 1 | 47.0432 | −7.70% | 33.7364 | 1.623e9 | 0.2734 | 40.723 | 36.70/39.54/46.63/56.36 | 全 PASS（auto 证据） |

- 交付默认采用 **E1h**：`DEFAULT_MODES["C"]="fixed"`、`DEFAULT_FAMILIES["C"]="hgb"`、C 起始轮 1、sqrt 混合空间、sqrt 目标；原因是 E2h 需要全局 `CONTEST_R25_MODE=rule`，而该全局策略会让 A 回退（R27 E2-A 0.9164 < E1-A 0.9639），而 E1h 与 E2h 差距仅 0.24%（在预注册的同价位 tie-break 容差内，但交付策略一致性优先）；交付保持生产策略 `fixed` 不变。
- 晋升链（E1h）：R1 PROMOTE（w=0.75）→ R2/R3/R4 KEEP（无可行混合）→ R5 PROMOTE（w=1.00）→ R6 PROMOTE（w=1.00）→ R7–R10 KEEP（父模型已最优，风险约束不再附加）；每轮附加/否决原因都写入决策记录。
- 资源：E1h wall 784.5 s / CPU 769.0 s / 峰值 RSS ~855 MB；最终交付重跑（§5）与之一致。

## 5. 最终 A/B/C 十轮模拟（交付默认端到端）与 Qwen 真实记录

最终模拟**不显式指定任何辅助模型 env**（`--r27-mode default`），端到端验证交付默认：A=off、B=fixed+mlp_sqrt_ens3+start5+raw、C=fixed+hgb+start1+sqrt。三臂各十轮，`outputs/experiments/r28-final-20261124/`：

| 任务 | 交付默认 | 最终 clean 审计 | 相对 R27 | 关键保护项 | 结论 |
|---|---|---|---|---|---|
| A | 纯 MLP（off） | macro-F1 `0.9638660172`、worst-batch `0.803094`、min recall `0.906977`、sha `0ef89ec6…` | 0 | 与 R27 完全一致 | PASS（负结果保持基线） |
| B | fixed mlp_sqrt_ens3 start5 | RMSE `615.9101`（1679 行）、设备等权 `340.38`、B1_4 `253.93`、B2_4 `123.16`、B3_4 `644.05`、(0,100] `166.06`、(100,200] `168.74`、severe `0.0923`、sha `2c661bd6…` | **−3.25%** | 全部 PASS | PASS（采用） |
| C | fixed hgb start1 sqrt | RMSE `47.1582`、MAE `33.7518`、NASA `1.918e9`、severe `0.2701`、engine-equal `40.72`、FD 36.91/39.55/46.96/56.43、sha `9889b11a…` | **−7.48%** | 全部 PASS | PASS（采用） |

Qwen 记录（`outputs/experiments/r28-qwen/final/`）：

- 模型 `Qwen/Qwen3.8-27B`，PyTRiO 真实调用，**30/30 解析成功、30/30 核验通过**；三字段 + confidence 30/30，动作一致 30/30；无失败、无重试（`attempts.total_sampling_calls=30`、`retried_calls=[]`），`complete=true`。
- 用量：input **38,593** / output **10,401** / total **48,994** tokens；30 次真实采样调用。
- 隔离性：Qwen 只解释已由确定性规则/风险门控/多模型自动附加完成的轮次；TRAIN/WAIT、家族/参数/混合权重/起始轮、KEEP/PROMOTE/ROLLBACK 全部复制机器记录；Qwen 不参与训练与晋升决策（manifest `isolation` 三项均为期望值）。
- 输入：A=`r28-final-20261124/A`、B=`r28-final-20261124/B`、C=`r28-final-20261124/C`；plans=`configs/experiments/r28_pre_registered_plans.json`（sha256 `6a59d139…`）。
- 运行资源（最终十轮）：A wall 87.3 s / CPU 81.7 s；B wall 147.4 s / CPU 141.3 s；C wall 754.9 s / CPU 739.2 s / 峰值 RSS < 1.1 GB。三臂均 `terminal_rows_scored=0`、`scope=A_SIMULATED`、使用交付默认（`r27_delivered_defaults_used=true`）。

（逐轮记录、原始回复与延迟见该目录 `records.jsonl`、`manifest.json`、30 个逐组 JSON。）

## 6. 验收记录

**R28 验收结论：PASS（A_SIMULATED，附条件）**。由 `scripts/r28_acceptance.py` 在最终 A/B/C 十轮模拟 + 30 组 Qwen 记录之后读取机器记录重算，阈值在最终结果读取之前写入 `outputs/experiments/r28-final-20261124/acceptance-spec.json`：

- A：`no_family_attached` + macro-F1/worst-batch/min-class-recall 全部不低于 R27 E1-A；
- B：RMSE 改善 3.25%（要求 ≥1%）、设备等权 340.38（基线 416.81）、B1_4/B2_4/B3_4 分别在 264.34/351.39/730.42 上限内、短寿命箱 (0,100]/(100,200] 分别 166.06/168.74（基线 275.49/359.92）、severe 0.0923（基线 0.2537）；`required_family=mlp_sqrt_ens3` 有附加；
- C：RMSE 改善 7.48%（要求 ≥1%）、NASA 1.9176e9（基线 3.7857e9）、MAE 33.75（基线 38.06）、severe 0.2701（基线 0.3345）、四个 FD 均在基线 +5% 内；`required_family=hgb` 有附加；
- Qwen：30/30 完整、30/30 字段核验、动作一致 30/30、隔离性 3 项通过；
- 结论文件：`outputs/experiments/r28-final-20261124/acceptance.json`（`verdict=PASS`）。

其它验收证据：

- 独立审计：`outputs/experiments/r28-final-20261124/independent-audit.json`（只从最终机器记录重算，不参与训练/选择/晋升）。
- R27 复现证据：`outputs/experiments/r28-repro/REPORT.md` + `repro.json` + `final-gate/`（四臂 selected sha/决策/逐轮指标 0 差）。
- 部署冒烟（`scripts/r28_predict_smoke.py`，用真实平台预测入口 + 嵌套载荷逐样本验证）：
  - B 最终产物：3 文件 95,805 B，官方 predict 与离线批量预测 |Δ|≤1.2e-13，去掉载荷后 fail-safe 回退主 MLP（家族平均改变预测 166.4）；
  - C 最终产物：3 文件 213,757 B，官方 predict 与离线批量预测 |Δ|=0，回退主 MLP（平均改变 16.7）。
- 测试：最终代码提交后交付身份重新渲染并复跑全量测试（见 §7）。已知继承条件：`tests/unit/test_r3_contracts.py::test_custodian_format_and_full_one_time_cli` 在 R27 验收态即已失败（R25 提交 `66a1750` 改了 `platform_sdk/baselines/data.py` 而 `configs/r3/batch9.json` 的冻结摘要未同步），非 R28 回归，本轮不修改冻结配置。

## 7. 交付身份、提交与回滚

- 最终代码提交：见本文件所在提交（`R28: ...`）。
- 交付身份：代码提交后运行 `platform_sdk/delivery_identity.py --write` 重新渲染 `platform_sdk/delivery-identity.json`（39 个 runtime 源文件、Dockerfile COPY 39/39、18 个 pristine SDK 文件、11 个直接本地 runtime import），并保留为工作区未提交修改；随后 `--check` MUST PASS（drift 0）。这是 R27 起沿用的自引用约定：清单记录的是当前 HEAD 与其自身未被提交这一状态。
- 回滚点：
  - `r27-accepted-2799e70`：R27 验收态（回到 R27 全量行为）。
  - `r28-baseline`：R28 起点。
  - `r28-accepted`：R28 最终代码提交（本提交）。
  - 行为级回滚：`CONTEST_R27_MODE=off` 关闭嵌套家族（A/B/C 均回纯 MLP 链）；`CONTEST_R27_SWITCH_HISTORY=legacy` 恢复 R27 自动切换历史语义；B/C 家族可由 `CONTEST_R27_FAMILY` 按任务覆盖；`CONTEST_R25_MODE=legacy` 回退到最原始训练策略。
- 运输与运行：最终产物为 `checkpoint.npz` + 嵌套家族声明/载荷，均在 64 文件 / 64 MiB 合同内（B 3 文件 95,805 B；C 3 文件 213,757 B），`predict_argv` 仍为平台固定入口；容器构建本轮未执行（本机 Docker daemon 不可用，且本轮不做官方试运行/提交）；镜像构建输入（Dockerfile + 39 文件清单 + base image 口径）已在交付身份中固定。

## 8. 边界与限制

- 单冻结种子、单链配对描述性比较；不声称统计显著性；`A_SIMULATED` 不是官方成绩。
- B 的长寿命误差是数据协议层面的设备标签漂移（测试集唯一长寿命设备 B3_4 在 FIT 中无对应长寿命样本），特征条件下限约 637；本轮净收益来自短/中寿命段的欠拟合修复与小幅 B3_4 改善，长寿命箱基本不动；这是诚实的机制边界，不是调参可突破的。
- C 的 HGB 预测依赖正式环境提供 scikit-learn（用户已确认训练与预测环境均支持）；若预测端 sklearn/载荷不可用，会 fail-safe 回退纯 MLP（会损失增益但不会失败）。
- 自动切换机制：R27 遗留的历史记录形状缺陷已用 opt-in 修复（`CONTEST_R27_SWITCH_HISTORY=fixed`）并用 CB6 单独验证；交付默认使用确定性固定模式（预注册优胜），auto 作为已验证能力保留。
- 实验工具的一个已知溯源限制（不影响平台行为与交付决策）：`scripts/run_r25_benchmark.py` 对 `--r27-start-round 1` 与 `--r27-blend-space raw` 采用“等于缺省则不导出”的哨兵写法，因此显式传入这两个缺省值时实际会继承交付默认（B 起始轮 5、C sqrt 混合空间）。R27 E2-B 复现的输出完全一致（selected sha/10 轮决策/逐轮指标 0 差），并另有受控 start=1 复算证明语义等价（`outputs/experiments/r28-repro/_e2b-start1-controlled/`）；决策记录中的 `plan.start_round`/`family`/`blend_space` 才是权威生效值。最终交付模拟使用 `--r27-mode default`，不经过该哨兵路径。
- R27 C 家族负结果按 §2 勘误作废；R27 其它结论不受影响。
