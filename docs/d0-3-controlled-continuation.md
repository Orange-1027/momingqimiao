# D0-3 首轮配对受控续训

本文件说明 `scripts/run_d0_3.py`：三任务各比较两档学习率，每档从对应 ZIP 的**官方原始 `checkpoint.npz`** 续训 1 epoch（保留 Adam 一/二阶矩、标准化、seed 与累计步数），仅用随包 `train.jsonl` 拟合、`validation.jsonl` 评分，并与 D0-1 冻结预测做同样本配对。机器清单为 `configs/m0/manifest.v1.json`。D0-2 复训权重、旧气体模型与 D1–Dn 数据不挂载。

## 先登记评价口径，再跑实验

必须先执行协议登记（写入 `outputs/experiments/d0-3/protocol-<UTC>.json`），任何候选训练之前完成：

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe scripts\run_d0_3.py --register-protocol `
  --zip-dir <官方 ZIP 目录> --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe
```

协议固定：候选矩阵（气体 LR 0.0003/0.001，4 steps；轴承 0.0003/0.001，55 steps；发动机 0.0002/0.0006，442 steps）、指标定义、分组定义、数值容差、最小实用增益、关键组最低支持、退化上限、决策规则和 3 epochs 扩展规则。协议还登记 D0-1 参考实验 ID、封存预测 SHA-256 与分组参考指标。

## 运行六个候选

```powershell
.venv\Scripts\python.exe scripts\run_d0_3.py `
  --zip-dir <官方 ZIP 目录> --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe `
  --tasks gas,bearing,engine
```

`--learning-rates` 可只跑协议内已登记的某档；`--record-mode none` 只训练/评分不建记录；`--tasks` 可跑单任务，顺序固定 gas → bearing → engine。每个候选自动分配独立实验 ID，目录为 `outputs/experiments/d0-3/<task>/<experiment_id>/`。

## 固定起点与状态

- 训练作业带 `continuation=true`、`resume=<官方 checkpoint.npz>`、`epochs=1`、指定 `learning_rate`；`batch_size` 沿用 profile（128/128/256），不传 `--from-baseline`。
- 训练前核验官方父 checkpoint SHA-256 与元数据（steps/epochs/seed/hidden/参数量/特征路径/类别）；训练后要求父 checkpoint 摘要不变。
- 候选必须保留父 checkpoint 的标准化（mean/scale 摘要逐位相同）与目标缩放（target_mean/target_scale 相同），Adam 一/二阶矩非零；最终步数 = 官方步数 + ceil(train_rows/batch)，epochs = 官方 epochs + 1。
- 候选 checkpoint 必须可由随包 `Model.load` 重载；预测与 D0-1 参考均先封存再评分，评分与配对进程对两份封存文件字节做 SHA-256 校验。

## 决策口径（节选）

- 气体主指标：固定六类 Macro-F1（labels 固定、macro、zero_division=0）；辅助 Accuracy、逐类召回与支持数。类支持 < 30 记证据不足（Toluene 只有 5 条）。
- 轴承主指标：分钟 RMSE（辅助 MAE），逐轴承/工况分组；组支持 < 200 证据不足。
- 发动机主指标：循环 RMSE（辅助 MAE），FD 子集分组与单机误差；组支持 < 1000 证据不足；寿命高估风险看高估率与正误差 P95。
- 最小实用增益：气体 ΔMacro-F1 ≥ +0.002；轴承/发动机 RMSE 相对改善 ≥ 1%。关键组回归/高估风险会覆盖主指标改善。允许结论为保留原版。
- 3 epochs 扩展规则见协议 `extension_rule`：仅在有候选 IMPROVED 或双档弱正向信号且无回归时建议扩展。

## 验收与留证

每个候选核验：官方父 checkpoint SHA-256、步数增量、候选可重载、封存预测摘要、配对样本对齐、离线记录状态。证据含 `experiment.json`、`swanlab_mapping.json`、`artifacts/model/`（候选 checkpoint、`training.json`、`history.jsonl`）、`artifacts/predict_{requests,raw,sealed}.jsonl`、`evidence/`（输入、训练报告、父状态、预测/配对报告、决策、记录回执）。失败与无收益结果同样保留。离线记录默认 `offline`；未经明确授权不同步到 SwanLab 云端。
