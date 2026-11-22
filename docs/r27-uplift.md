# R27 多模型自主训练与动态模型切换（系统说明）

R27 在 R26 基线上继续，`A_SIMULATED`。R26 提交：`d2c8719`；R27 提交见 §4。本轮不重新划分数据，沿用冻结 R20 协议。

## 0. 最终选择（R27 十轮实测）

- A：嵌套家族 E1f=0.9459、E2=0.9164 均低于 R26 基线 0.9639 → **负迁移，保持纯 MLP**。
- B：**E2（规则+自动切换）为胜出方案**：全长 1679 行 RMSE 636.60（R26 655.32，−2.86%），设备等权 416.81（432.34），最差设备 B1_4 251.75（253.69，更好），严重高估率 0.2537（0.2615，更好），剔除主导设备 B3_4 657.3（676.8）；RUL 6 箱全部改善；E1f 固定家族 RMSE 621.02（−5.24%）但严重高估 +0.0065，未采用。
- C：嵌套家族/E2 均无晋升（最终=初始模型 52.39 vs 基线 50.97）→ **负迁移，保持纯 MLP**。
- 默认部署：DEFAULT_MODES={A:off,B:auto,C:off}（B 使用 extra_trees 自动切换）；CONTEST_R27_MODE 可显式覆盖。

## 1. 模型空间与合法边界

| 项 | 内容 |
|---|---|
| 主模型 | 官方 MLP，每轮真实续训父 checkpoint；父链/Adam/标准化/预测接口合同不变 |
| 嵌套多模型族 | `platform_sdk/numpy_family.py`（纯 NumPy：extra_trees / random_forest / ridge；无 sklearn/pandas/xgboost import；正式 predict worker 只有 NumPy） |
| 携带方式 | 候选 artifact 内与 `checkpoint.npz` 并列的 `aux_r27.npz` + `aux_r27.json`，声明在 `code_paths`；平台按 64 文件/64MiB 合同复制与执行 predict（`HARNESS_SDK.md` 第 104-165 行），KEEP/PROMOTE/ROLLBACK 时随 artifact 一起保留/恢复 |
| 混合 | `platform_sdk/r27_aux.py`：在当前轮公开验证行上选粗权重（0.10/0.15/0.25/0.50/0.75/1.00）；约束以**父 checkpoint** 为风险参考（与生产门控同参考）：A 逐类召回/accuracy、B/C 逐设备 RMSE+MAE ≤ 父 +10%、寿命阶段 RMSE/MAE ≤ 父 +15%、严重高估/NASA 不恶化、主指标最小增益；无可行权重则不附加（失败安全回退主模型） |
| 切换 | `CONTEST_R27_MODE=off|fixed|auto`；auto 规则：首轮启用→保留上轮状态→连续两轮启用未晋升则切回纯 MLP→连续两轮纯 MLP 未晋升再重试；决策写入 decision 记录 |
| 决策隔离 | Qwen 只解释，不参与家族/权重/TRAIN/WAIT/PROMOTE/ROLLBACK |

模型族工程规模（同机实测，合成数据=声明行×列）：A 11k×128 ET 1.85s/RF 14.0s，单行 0.78/0.88ms；B 7.4k×34 ET 1.27s；C 214k×24 ET 18.8s/RF 50.3s；模型 0.16–0.46 MiB；NumPy 2.1→1.26 读回预测一致（`outputs/experiments/r27-family/`）。

## 2. Harness 修改点

- `platform_sdk/r27_aux.py`（新）：模式/自动切换计划、家族训练+混合选择、`AuxBlendedModel`、`save_aux`/`load_checkpoint_predictor`/`aux_inventory`。
- `platform_sdk/numpy_family.py`（新）：纯 NumPy 多模型族（train/predict/save/load/blend，单文件 npz）。
- `platform_sdk/contest_submission.py`：候选训练后可选构建嵌套家族；门控/风险/选择用 `AuxBlendedModel` 预测；aux 文件随候选提交并在 `code_paths` 声明；`load_prediction_model`/rollback/父参考统一走 `load_checkpoint_predictor`。
- `platform_sdk/offline_history_check.py`：MockHost 候选评分改用可部署预测器（含嵌套家族），否则模拟会只看 MLP 而失真。
- `platform_sdk/Dockerfile`：COPY 显式加入 `r27_aux.py`、`numpy_family.py`。
- `scripts/run_r25_benchmark.py`：新增 `--r27-mode` / `--r27-family`，评分走可部署预测器。
- 配置：`configs/experiments/r27_r20_uplift.json`、`r27_pre_registered_plans.json`、`r27_ablation_matrix.json`；单测 `tests/unit/test_r27_aux.py`、`test_r27_numpy_family.py`。

旧路径兼容：`CONTEST_R27_MODE=off`（默认）时与 R26 逐字节等价；R26/R25/R24 的 arm 与规则策略不变。

## 3. 复现

```powershell
Set-Location D:\zhixun-engine
$env:PYTHONUTF8='1'; $env:PYTHONPATH='src;platform_sdk;platform_sdk/sdk'
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
# 最终三臂（E1 纯 MLP / E1f 固定嵌套家族 / E2 规则+自动切换）
& .venv/Scripts/python.exe scripts/run_r25_benchmark.py --protocol-dir configs/data_protocols/r20-frozen-v2 `
  --baseline 'D:\Users\1713810750\北京市“人工智能+”创新赛\baseline' `
  --data 'D:\Users\1713810750\北京市“人工智能+”创新赛\数据集' `
  --config configs/experiments/r27_r20_uplift.json `
  --task B --policy fixed --guard on --r27-mode fixed --r27-family extra_trees `
  --label E1f --output outputs/experiments/r27-final-20261123/E1f-B
& .venv/Scripts/python.exe scripts/summarize_r25_benchmark.py --root outputs/experiments/r27-final-20261123
& .venv/Scripts/python.exe scripts/r26_independent_audit.py --run-root outputs/experiments/r27-final-20261123
# Qwen 最终记录（30 组，27B）
& 'C:\Users\17138\AppData\Local\Python\bin\python.exe' scripts/r25_qwen_records.py `
  --runs A=outputs/experiments/r27-final-20261123/E2-A --runs B=outputs/experiments/r27-final-20261123/E2-B `
  --runs C=outputs/experiments/r27-final-20261123/E2-C --plans configs/experiments/r27_pre_registered_plans.json `
  --model-id Qwen/Qwen3.8-27B --output outputs/experiments/r27-qwen/final
```

## 4. 提交与回滚

- R27 提交：见最终交付记录（R26 基线 `d2c8719`）。
- 回滚：`CONTEST_R27_MODE=off` 恢复 R26 行为；git 回到 `d2c8719` 或 tag `r24-phase2-baseline-20261123`。
- 交付身份：代码冻结后 `delivery_identity.py --write` 重新生成并 `--check` PASS。

## 5. 边界

- 单种子、单链配对描述性比较；A_SIMULATED 不是官方成绩；锁定终测不打开。
- 嵌套族只在候选层增加预测，主 checkpoint 仍是平台父模型续训；不改变晋升门控阈值。
- 纯 NumPy HGB 未实现：C 的筛选最优（HGB sqrt-target）本轮不可部署，已记录为下一步；可部署 RF 变体在链上验证。
