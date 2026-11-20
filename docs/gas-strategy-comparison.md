# 气体 MLP 更新策略离线配对对照（T6 / DEV_CONTROL）

> **证据类别：A_SIMULATED / DEV_CONTROL。** batch3–8 已被 T1 开发过程观察，本对照用于解释 T1
> 否决原因并判断哪个更新策略值得进入**下一预注册周期**；不是独立终测证据，不回流 T1 正式运行，
> 不重跑正式流，不写云端，不读取 batch9/10（运行时打开计数=0）。

## 1. 交付范围

| 文件 | 作用 |
|---|---|
| `src/zhixun_engine/tasks/gas/mlp_head_strategy.py` | 策略对照核心：全层续训（官方 worker 环境子进程）、加权头、小步长头、门控复算、检查与报告；**不改 T1 任何文件** |
| `scripts/run_gas_strategy_comparison.py` | 真实运行入口（数据根从 `--data-root`/`ZHIXUN_DATA_ROOT`） |
| `tests/unit/test_gas_strategy_comparison.py` | 合成夹具（SYNTHETIC_ONLY，不依赖原始数据）10 项测试 |
| `outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/` | 本次运行证据（variants/、comparison.json、comparison_table.md、checks.json 等） |
| `docs/gas-strategy-comparison.md` | 本文件 |

T1 侧文件（`configs/data_splits/gas_e0e2_mlp.json`、`tasks/gas/mlp_head.py`、`harness/mlp_e0e2.py`、
T1 运行目录）**未修改**；仅按 Lead 要求在 `docs/gas-mlp-e0e2.md` 末尾加一句指针。

## 2. 与 T1 的一致性校准（全部 PASS）

本对照在 T1 的三个候选训练时点 **D1/D2/D3 评分后**训练，`fit` 样本范围严格等于 T1：
`init_fit` + 已评分事件 1..k，逐类上限 400、salt 与 T1 相同（直接 import T1 `select_fit_samples`）。
T1 正式运行 0 晋升 ⇒ E2 现役全程等于 E0，因此**所有变体的 parent 统一为 E0 冻结官方 checkpoint**，
与 T1 候选实际 parent 一致。

| 校准项 | 结果 |
|---|---|
| 链接 T1 正式运行 `gas-mlp-e0e2-20261111T200003Z-95c2f762`（plan sha256 `f2c62a4c…ac9`） | PASS |
| 三个时点 fit 事件范围/样本量/逐类样本数与 T1 候选完全一致（1976/2018/2057；400/400/362/351/400/63 等） | PASS |
| b) head-only 预注册变体 checkpoint **逐字节复现** T1 候选（`ec32f83f…` / `b4817bb0…` / `f3a64cb2…`） | PASS |
| b) 离线门控复算与 T1 正式门控**逐条件逐数值一致**（决策、失败条件、Δmacro_f1、Δrecall_class4、precision_class4、Δrecall_class1、n、支持数全等） | PASS |
| a) E0 在六个 dev 事件上的固定六类 macro_f1/accuracy 与 T1 逐位一致 | PASS |
| 预测引擎 = 官方隔离 worker（`.venv-d01`，numpy 1.26.4；单次调用批量覆盖多事件） | 证据记录 |

## 3. 变体定义（比较配置冻结）

| 变体 | 定义 |
|---|---|
| a) `e0_baseline` | E0 冻结官方 MLP 不更新（校准 T1 六批指标） |
| b) `head_only_prereg` | T1 预注册 head-only：5 epoch、lr=0.003、batch=128、seed=42，仅 w2/b2（复现 T1 三候选） |
| c) `full_layer_continuation` | 官方 `baselines/train.py --from-baseline` 语义：同样本、5 epoch、同批大小、同 lr/seed，**全层** w1/b1/w2/b2 更新；真实运行在官方 worker 环境 `.venv-d01` 子进程执行 |
| d) `class_weighted_head_only` | 加权交叉熵 head-only：`w_c=(N/(6*n_c))**0.5` 按出现类均值归一、按 batch 权重均值归一梯度尺度；除类权重外与 b 相同 |
| e) `head_only_lr_0p001` | head-only、lr=0.001（官方 train.py 允许 `--learning-rate`）；除学习率外与 b 相同 |

同起点：全部 parent = E0 冻结 `sha256:fd1e08b2…c757`；同步数：每个时点全部变体
`steps = 80 + 5*ceil(n_fit/128)`、`epochs = 25`（与 T1 候选完全相同）；mean/scale 对所有变体逐元素不变。

## 4. 复现命令（Windows PowerShell 5.1）

```powershell
# 环境：logs/set_env.ps1 设置 ZHIXUN_DATA_ROOT / PYTHONUTF8（含中文路径时用 UTF-8 BOM 的 .ps1 包装执行）
cd D:/zhixun-engine
$env:PYTHONUTF8='1'

# 合成夹具（不依赖原始数据；10 项）
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_strategy_comparison -v

# 真实 DEV_CONTROL 对照（约 70s；先校验 T1 计划 sha 与冻结记录一致；不写云端）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_strategy_comparison.py `
    --operator lead --swanlab-mode none
```

本轮实际运行：`RUN_EXIT=0`，status `COMPLETED`，**13/13 checks PASS**，wall 67.6s；
batch9/10 打开次数 0；`checks.json` status=PASS。

## 5. 结果

### 5.1 离线复算 T1 预注册门控（规则不改）

规则：n>=100、class4/class1 support>=20；Δmacro_f1>=+0.02、Δrecall_class4>=+0.05、
precision_class4>=0.25、Δrecall_class1>=-0.10；全部满足才 PASS。

| 变体 | 时点 | 门控批 | n | Δmacro_f1 | Δrecall_c4 | prec_c4 | Δrecall_c1 | 结论 | 未通过条件 |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| head_only_prereg (b) | D1 | D2 | 161 | -0.0005 | +0.3333 | 0.3030 | -0.3281 | REJECT | Δmacro_f1, Δrecall_c1 |
| head_only_prereg (b) | D2 | D3 | 197 | +0.1604 | +0.9348 | 0.6143 | -0.6429 | REJECT | Δrecall_c1 |
| head_only_prereg (b) | D3 | D4 | 2300 | -0.0339 | +0.8276 | 0.0448 | -0.9397 | REJECT | Δmacro_f1, prec_c4, Δrecall_c1 |
| **full_layer_continuation (c)** | D1 | D2 | 161 | **+0.1408** | **+0.6333** | **1.0000** | **+0.0312** | **PASS** | — |
| **full_layer_continuation (c)** | D2 | D3 | 197 | **+0.2776** | **+1.0000** | **0.8364** | **+0.0000** | **PASS** | — |
| full_layer_continuation (c) | D3 | D4 | 2300 | +0.2994 | +0.9310 | 0.0599 | +0.0058 | REJECT | precision_class4 |
| class_weighted_head_only (d) | D1 | D2 | 161 | +0.0080 | +0.3667 | 0.3235 | -0.3281 | REJECT | Δmacro_f1, Δrecall_c1 |
| class_weighted_head_only (d) | D2 | D3 | 197 | +0.1530 | +0.9348 | 0.6056 | -0.6786 | REJECT | Δrecall_c1 |
| class_weighted_head_only (d) | D3 | D4 | 2300 | -0.0347 | +0.8276 | 0.0449 | -0.9377 | REJECT | Δmacro_f1, prec_c4, Δrecall_c1 |
| head_only_lr_0p001 (e) | D1 | D2 | 161 | -0.0887 | +0.0333 | 0.0286 | -0.5156 | REJECT | 全部四项 |
| head_only_lr_0p001 (e) | D2 | D3 | 197 | +0.1371 | +0.8913 | 0.6721 | -0.7500 | REJECT | Δrecall_c1 |
| head_only_lr_0p001 (e) | D3 | D4 | 2300 | -0.0168 | +0.0000 | 0.0000 | -0.7957 | REJECT | 全部四项 |

**结论：存在变体在部分门控时点同时满足全部收益条件与 class1 保护条件——全层续训 c) 在 D1、D2
两个时点 PASS（D3 仅因 precision_class4=0.0599<0.25 被拒）。** 其余三个 head-only 系变体 0 PASS。

### 5.2 门控批（D2/D3/D4）聚合（各变体使用对应时点 checkpoint）

| 变体 | 均值 Macro-F1 | 最差批 | 均值 Acc | class4 recall | class4 precision | class1 recall | ΣCM[4→1] | ΣCM[1→4] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a) E0 | 0.4449 | 0.3228 | 0.6113 | 0.0000 | 0.0000 | 0.8184 | 89 | 0 |
| b) head-only | 0.4868 | 0.2888 | 0.5801 | 0.6986 | 0.3207 | 0.1815 | 11 | 526 |
| **c) full-layer** | **0.6841** | **0.6221** | **0.8037** | **0.8548** | **0.6321** | **0.8308** | **1** | **0** |
| d) 加权头 | 0.4869 | 0.2880 | 0.5803 | 0.7097 | 0.3247 | 0.1703 | 11 | 526 |
| e) lr=0.001 | 0.4554 | 0.3059 | 0.5451 | 0.3082 | 0.2336 | 0.1313 | 45 | 459 |

### 5.3 全 dev 回溯（各变体 D3 时点 checkpoint；D4–D6 为时间前向）

| 变体 | 均值 Macro-F1 | 最差批 | 均值 Acc | class4 recall | class1 recall |
|---|---:|---:|---:|---:|---:|
| a) E0 | 0.4203 | 0.2664 | 0.5550 | 0.0000 | 0.8918 |
| b) head-only | 0.4235 | 0.0734 | 0.5194 | 0.5130 | 0.1862 |
| **c) full-layer** | **0.6871** | **0.3593** | **0.8080** | **0.8630** | **0.9873** |
| d) 加权头 | 0.4243 | 0.0734 | 0.5202 | 0.5213 | 0.1833 |
| e) lr=0.001 | 0.4023 | 0.1529 | 0.5010 | 0.2389 | 0.3252 |

### 5.4 归因（门控批均值差，分离"样本覆盖"与"更新策略"）

| 对比 | ΔMacro-F1 | ΔAcc | Δclass4 recall | Δclass4 precision | Δclass1 recall |
|---|---:|---:|---:|---:|---:|
| 样本覆盖 a→c（全层 - E0） | **+0.2392** | +0.1924 | **+0.8548** | +0.6321 | +0.0124 |
| 更新策略 c→b（头 - 全层） | -0.1973 | -0.2236 | -0.1562 | -0.3114 | **-0.6493** |
| 类权重 b→d | +0.0001 | +0.0002 | +0.0111 | +0.0040 | -0.0113 |
| 步长 b→e | -0.0314 | -0.0350 | -0.3904 | -0.0871 | -0.0502 |

解读：
- **主收益来自"全层续训 + 覆盖已评分新批次"**：全层把 class4 recall 从 0 抬到 0.855，
  同时 class1 recall 0.818→0.831（+0.012），CM[1→4] 为 0、CM[4→1] 由 89 降到 1；
- **head-only 结构性受限**：只改 w2/b2 时，为了抬 class4 recall 会把大量 class1 判成 class4
  （CM[1→4]=526，class1 recall 崩到 0.18），这正是 T1 全部否决的根因；
- **类权重不是有效修复**：b→d 只有 +0.0001 Macro-F1 / +0.011 class4 recall，class1 仍然崩塌；
- **小步长不可行**：b→e 全面变差（更新不足，class4 recall 甚至降到 0.31）。

### 5.5 训练记录（同起点/同步数/更新范围）

| 变体 | D1 checkpoint sha256 | D2 | D3 | 步数 | mean/scale | 更新范围 |
|---|---|---|---|---|---|---|
| b) head-only | `ec32f83f…`（=T1 候选1） | `b4817bb0…`（=T1 候选2） | `f3a64cb2…`（=T1 候选3） | 80→160/160/165 | 不变 | 仅 w2/b2 |
| c) full-layer | `3065f554…` | `b568c4ba…` | `4e93a677…` | 80→160/160/165 | 不变 | w1,b1,w2,b2（`.venv-d01` numpy 1.26.4 子进程） |
| d) 加权头 | `5e5e1546…` | `67bc0757…` | `7f10d724…` | 同上 | 不变 | 仅 w2/b2 |
| e) lr=0.001 | `e196de67…` | `ab3f450c…` | `33befffb…` | 同上 | 不变 | 仅 w2/b2 |

## 6. 结论与下一预注册周期建议

**判断：策略可修，而非"该数据上不可行"。**
证据：在同一预注册门控规则下，全层续训（c）在 D1、D2 两个独立门控批 PASS（Δmacro_f1 +0.141/+0.278、
Δrecall_class4 +0.633/+1.000、precision_class4 1.000/0.836、Δrecall_class1 +0.031/0.000）；
而 head-only 系（b/d/e）在 9 个门控判定中 0 PASS。说明 T1 的失败是**更新范围**（只改分类头）
造成的边界整体偏移，不是数据不可学，也不是阈值过严——全层更新把隐藏层一起适配漂移后能同时
抬乙醛召回且保住乙醇召回。

**D3 被拒的解释（误报不可接受）**：全层变体在 D3→D4（batch6，2300 行，六类齐全）上
class4 recall 0.931、precision_class4 仅 0.0599，误报来自 **Toluene(class6) 411/467 条被判成
class4**（另有 class5 12 条），而 class1→class4=0（class1 recall 反而 +0.6pp）。precision 0.06
在工业上不可接受，预注册门控 `precision_class4>=0.25` 正确拦截，不需要动阈值。

**下一周期（只在建议中登记，本轮不执行）**：
1. 候选训练策略改为**全层续训**（官方 `baselines/train.py --from-baseline` 语义：保留权重/Adam/
   mean/scale/steps，5 epoch、lr=0.003、batch=128、seed=42），样本规则沿用 T1（init_fit +
   已评分 round>=fit_eligible 的 dev 事件、逐类上限 400、同 salt）。
2. 事件流与门控规则**保持不变**（D1=batch3..D6=batch8，D2/D3/D4 门控；阈值不改）。
3. 预算建议：`max_candidates_per_event=1`、`max_total_candidates=3`、`max_promotions=2`，
   回退规则沿用 T1（0.02 / 最多 1 次）。
4. 若担心 D3 型误报，可在下一周期**新增登记**（不是修改本轮）"全层 1 epoch 或 lr=0.001"作对照，
   并在门控中保留 precision_class4 保护条件；不得回改本轮阈值或结果。
5. 正式证据仍需独立终测（locked_final 或官方 B 流）；本轮 DEV_CONTROL 不能替代。

## 7. 失败/拒绝证据与局限

- 本轮运行无异常失败；`checks.json` 13/13 PASS（含 T1 校准 6 项、同起点/同步数/更新范围/门控规则/
  batch9-10 未打开/无云端/Qwen=0）。
- 被拒绝的是**策略变体**：head-only 原样、加权头、lr=0.001 在全部 3 个门控批 REJECT；
  全层续训在 D3 被 `precision_class4` 拒绝。拒绝记录与逐条件实际值见 `comparison.json.gate_recalc`
  与 `comparison_table.md` 第 1 节。
- 局限：DEV_CONTROL（batch3–8 已被观察，非独立证据）；全层续训在 `.venv-d01`（numpy 1.26.4）
  子进程执行、预测用官方隔离 worker（同一环境），数值与主环境可能有 ULP 级差异但不影响判定；
  b) 变体逐字节复现 T1 候选、E0 六批指标逐位复现，保证对照与正式运行同口径。
- 不读取 batch9/10；不写云端；不重跑 T1 正式运行。

## 8. 证据路径

```
outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/
  comparison.json                 # 全量结果（含 gate_recalc / attribution / judgement / checks）
  comparison_table.md             # 6 张表 + 结论（人工阅读版）
  checks.json                     # 13/13 PASS
  config.json                     # 变体/时点/样品规则/门控规则/候选策略冻结快照
  variants/<variant>/D{1,2,3}/    # checkpoint.npz + training.json（+ 全层 worker job/report + fit_x/fit_y）
  timepoints/D{1,2,3}/selection.json
  evidence/consistency_with_t1.json
  code_identity.json  environment.json  swanlab_mapping.json
  work/predict/                   # 各 checkpoint 的官方 worker 预测请求/结果/报告
```
