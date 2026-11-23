# R26 工业模型泛化与持续训练优化（系统说明）

R26 在 R25 基线上继续，范围 `A_SIMULATED`。R25 提交：`7e62b3e`→`66a1750`→`d28e3ad`；R26 提交：`d2c8719`（回滚点同 §5）。

## 1. 结论摘要（代码/配置层面）

- **工业模型默认配方不变**：`r25_strategy.DEFAULT_ARMS` 仍为
  `A=r25_a_hist_limited`、`B=r25_b_rul_stratified`、`C=r25_c_ep5`。
  R26 的 14 个单因素消融（A 5、B 6、C 3）均未达到 `configs/experiments/r26_ablation_matrix.json`
  中预注册的胜出标准；按“未胜出则保留 R25 基线”的规则不改变默认配方。
- **唯一策略变化**：C 的规则 fallback 菜单从 `guarded_current` 改为 R25 已十轮验证的 `r25_c_ep2`
  （`RULE_RECIPE_MENUS["C"] = ["r25_c_ep5","r25_c_ep2"]`）。语义：ep5 连续两轮无晋升/无改善时，
  规则自动尝试更轻的阶段预算；不改变任何门控阈值，也不会强行晋升。
- **实验记录模型保持 Qwen3.8-27B**：4B 在 30 组相同输入下 28/30 通过核验（未达 30/30 门槛），
  按预注册规则不切换；4B 保留为开发期快速预览（延迟约 −75%）。

## 2. R26 新增机制登记

| 任务 | 机制 | 位置 |
|---|---|---|
| A | 5 个 `r26_a_*` 单因素配方（history_share 0.25/0.50/0.65、decay 0.9、class46 quota 0.27） | `scripts/build_r26_gas_recipes.py` → `platform_sdk/baselines/configs/A.json`；`train.R26_ARMS["A"]` |
| B | RUL 长寿命区间权重 1.2/1.5/1.8/2.0、逐设备行数上限 400 | `train.R26_SAMPLING_MODES`、`train._r25_sample`、`train.R26_ARMS["B"]` |
| C | ep5+overest1.2、ep5+censored 权重 0.5、ep5+FD 等质量采样；规则阶段预算 ep2 | `train.R26_SAMPLING_MODES`、`train.R26_ARMS["C"]`、`r25_strategy.RULE_RECIPE_MENUS["C"]` |
| 消融/审计 | `configs/experiments/r26_ablation_matrix.json`、`scripts/build_r26_ablation_results.py`、`scripts/r26_independent_audit.py` | 配对消融 + 组独立审计（旧批次/非主导设备/尾部工况） |

旧 R25 路径逐字节兼容：`CONTEST_R25_MODE=off`，或继续用 `CONTEST_R19_ARM_*` 注入 R25 arm。

## 3. 复现

```powershell
Set-Location D:\zhixun-engine
$env:PYTHONUTF8='1'; $env:PYTHONPATH='src;platform_sdk;platform_sdk/sdk'
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 单因素消融（示例：B 的长寿命权重）
& .venv/Scripts/python.exe scripts/run_r25_benchmark.py `
  --protocol-dir configs/data_protocols/r20-frozen-v2 `
  --baseline 'D:\Users\1713810750\北京市“人工智能+”创新赛\baseline' `
  --data 'D:\Users\1713810750\北京市“人工智能+”创新赛\数据集' `
  --config configs/experiments/r26_r20_uplift.json `
  --task B --policy fixed --arm r26_b_strat_long15 --guard on `
  --label R26-B1-strat_long15 --output outputs/experiments/r26-runs/R26-B1-strat_long15

# 最终 E0/E1/E2：--policy static | fixed --guard on | rule
& .venv/Scripts/python.exe scripts/summarize_r25_benchmark.py --root outputs/experiments/r26-final-20261123
& .venv/Scripts/python.exe scripts/r26_independent_audit.py --run-root outputs/experiments/r26-final-20261123

# Qwen 最终记录：最终模拟完成后（27B）
& 'C:\Users\17138\AppData\Local\Python\bin\python.exe' scripts/r25_qwen_records.py `
  --runs A=outputs/experiments/r26-final-20261123/E2-A `
  --runs B=outputs/experiments/r26-final-20261123/E2-B `
  --runs C=outputs/experiments/r26-final-20261123/E2-C `
  --plans configs/experiments/r26_pre_registered_plans.json `
  --model-id Qwen/Qwen3.8-27B --output outputs/experiments/r26-qwen/final
```

4B 对照复现：`scripts/r25_qwen_records.py --replay-records outputs/experiments/r25-qwen/final/records.jsonl ... --model-id Qwen/Qwen3.5-4B`（见 `outputs/experiments/r26-qwen/4b-vs-27b/REPORT.md`）。

## 4. 提交与回滚

- R26 提交 `d2c8719`：R26 机制/消融/阶段预算/Qwen 管线与测试。
- 回滚：`CONTEST_R25_MODE=off` 恢复 R25 行为；git 回到 `d28e3ad`（R25）或 tag `r24-phase2-baseline-20261123`（R24 冻结基线）。
- `platform_sdk/delivery-identity.json` 在 `d2c8719` 之后由 `--write` 生成，`--check` PASS（按 R25 惯例保留工作区未提交以记录当前 HEAD）。

## 5. 边界

- 单种子、单链配对描述性比较；A_SIMULATED 不是官方成绩。
- R26 的负结果（A 链方差、B 长寿命加权与设备守卫的张力、C 尾部风险）保留在消融矩阵与报告中，不强制晋升。
- 锁定终测不参与训练/选择/调参；未进行官方试运行或正式提交。
- 现有 4C/8GiB 容器合同不变。
