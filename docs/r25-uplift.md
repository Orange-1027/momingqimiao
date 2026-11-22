# R25 工业模型专项优化与自主训练能力改进

本页是系统执行说明（不是仅供人阅读的报告）。R25 在 R24 冻结基线上继续：
`060bd4c`（R24 第一阶段）→ `2d8ccea` / tag `r24-phase2-baseline-20261123`（R24 冻结 E0/E1/E2 十轮基准）
→ R25 提交。测量口径一律为 `A_SIMULATED`，不代表官方隐藏阶段成绩。

## 1. 组成

| 部分 | 位置 | 说明 |
|---|---|---|
| R25 训练/采样机制 | `platform_sdk/baselines/train.py` `R25_ARMS`、`continuation_options`、`_r25_sample`、`boundary_hard_fit_indices`/`_history_balance_weights`、`class_weight_vector`、`train_run` `fit_filter` | 单因素冻结变体；默认路径不变 |
| 数据集元数据 | `platform_sdk/baselines/data.py` | `read_dataset` 额外返回受限 `meta/groups/splits`（仅供采样分层与合法审计，绝不作为模型输入） |
| 冻结配方登记 | `platform_sdk/baselines/configs/A.json` `training_recipes.r25_a_*` | 由 `scripts/build_r25_gas_recipes.py` 从 `r6_boundary_hard_nocalib` 确定性派生 |
| 风险守卫 | `platform_sdk/r25-risk.json` + `platform_sdk/trial2_policy.py::bearing_device_guard` | B 逐设备 RMSE 相对父模型恶化 >10%（≥30 行）→ 拒绝晋升；只否决不晋升 |
| 确定性策略 | `platform_sdk/r25_strategy.py` | `DEFAULT_ARMS`（提交默认配方）、`RULE_RECIPE_MENUS`、可解释 WAIT/TRAIN 规则与配方选择；Qwen 不参与 |
| Harness 接入 | `platform_sdk/contest_submission.py` | `CONTEST_R25_MODE=off|fixed|rule`；off 时与 R24 冻结行为逐位兼容；rule 分支复用原 `strategy_response` 校验、原门控/回滚/持久化 |
| 十轮基准 | `scripts/run_r25_benchmark.py`、`scripts/summarize_r25_benchmark.py`、`configs/experiments/r25_r20_uplift.json` | 复用冻结 R20 协议与生产 Harness；新增 clean audit 与分组指标 |
| Qwen 验收记录 | `scripts/r25_qwen_records.py`、`configs/schemas/`、`configs/experiments/r25_pre_registered_plans.json` | 真实 PyTRiO 调用生成 3 任务 ×10 轮记录；只解释、不决策 |

## 2. 数据与合法性边界

- 冻结 R20 协议 `configs/data_protocols/r20-frozen-v2/`（sha256 `8156c71a…`）逐字节复用，未重划分。
- 训练只用每轮已授权累计 FIT；评价用当前轮公开 validation。锁定终测（`final_score` 行）永不进入训练、选择、校准、调参，也不再评分。
- clean audit：A/C 的 validation union 减去所有已进入 FIT 的行；实测 A/C 的 FIT 与 validation 行集合互不相交，因此 clean==union，保留该口径作为对协议变化的保护。
- 截尾轨迹（C，527 台/76959 行，占最终 FIT 35.92%）是官方 RUL 文件反推的已授权 FIT，与 144 台终端评分单元单元级互斥；R25 用 `fit_filter="drop_censored"` 做包含/排除配对消融，不重建标签、不改投影摘要。
- B 的 34 维官方标量特征接口不变；阶次归一化/包络谱等需要改输入维数的方案不进入推理。

## 3. 策略语义

`CONTEST_R25_MODE`：

- `off`（默认）：与 R24 完全一致；仍可用 `CONTEST_R19_ARM_<TASK>` 注入冻结实验臂。
- `fixed`：不注入实验臂时使用 `DEFAULT_ARMS`（A `r25_a_hist_limited`、B `r25_b_rul_stratified`、C `r25_c_ep5`），每轮训练；B 启用冻结设备守卫。
- `rule`：`r25_strategy.rule_recommendation` 在训练前给出 WAIT/TRAIN（复用 `training_strategy.strategy_response` 五字段校验），并从 `RULE_RECIPE_MENUS` 选择冻结配方。规则只响应：首轮、新增授权 FIT、相同父+相同投影的重复无效训练、连续两轮无收益且无新增 FIT、公开漂移信号。Qwen 不在此路径内。

所有模式下，父 checkpoint 继承、Adam/step 校验、公开验证、分层风险门控、KEEP/PROMOTE/ROLLBACK、状态保存均由原实现执行，阈不放宽。

## 4. 复现

```powershell
Set-Location D:\zhixun-engine
$env:PYTHONUTF8='1'; $env:PYTHONPATH='src;platform_sdk;platform_sdk/sdk'
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 单因素消融（每个 arm 独立输出目录，可并行）
& .venv/Scripts/python.exe scripts/run_r25_benchmark.py `
  --protocol-dir configs/data_protocols/r20-frozen-v2 `
  --baseline 'D:\Users\1713810750\北京市“人工智能+”创新赛\baseline' `
  --data 'D:\Users\1713810750\北京市“人工智能+”创新赛\数据集' `
  --config configs/experiments/r25_r20_uplift.json `
  --task A --policy fixed --arm r25_a_hist_limited --label R25-A3-hist_limited `
  --output outputs/experiments/r25-runs/R25-A3-hist_limited

# 最终 E0/E1/E2（E0=static; E1=默认配方路径; E2=规则）
#   --policy static | fixed --guard on | rule
& .venv/Scripts/python.exe scripts/summarize_r25_benchmark.py `
  --root outputs/experiments/r25-final-20261123 `
  --baseline-root outputs/experiments/r24-phase2-20261123
```

Qwen 记录（用装有 pytrio 的解释器，最终运行完成后执行）：

```powershell
& 'C:\Users\17138\AppData\Local\Python\bin\python.exe' scripts/r25_qwen_records.py `
  --runs A=outputs/experiments/r25-final-20261123/E2-A `
  --runs B=outputs/experiments/r25-final-20261123/E2-B `
  --runs C=outputs/experiments/r25-final-20261123/E2-C `
  --plans configs/experiments/r25_pre_registered_plans.json `
  --output outputs/experiments/r25-qwen/final
```

## 5. 回滚

- R24 冻结基线：commit `2d8ccea`，tag `r24-phase2-baseline-20261123`；R24 第一阶段 `060bd4c` / tag `r24-phase1-20261123`；回滚点 tag `r24-pre-phase1-20261123`。
- R25 默认策略集中在 `r25_strategy.DEFAULT_ARMS`；将 `CONTEST_R25_MODE` 设为 `off` 即恢复 R24 行为（容器构建参数 `--build-arg R25_MODE=off`）。
- 设备守卫阈值位于 `platform_sdk/r25-risk.json`，只在 `CONTEST_R25_MODE=fixed|rule` 时启用。

## 6. 已知边界

- 单种子、单链的配对描述性比较，不做显著性主张；A_SIMULATED 数值不是官方成绩。
- 本地宿主回执/选择回执/ACK 是协议替身；训练、候选生成、门控与指标重算是真实执行。
- 10 epoch（历史 `r17_default`）只做了离线单轮对照，未进入本轮最终十轮链。
- 现有 4C/8GiB 容器合同不变；R25 的 CPU/内存成本在实验记录中实测，未宣称已完成 Linux 限额验收。
