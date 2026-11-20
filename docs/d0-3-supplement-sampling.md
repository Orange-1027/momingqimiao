# D0-3 补充实验：有上限的均衡抽样

本文件说明 `scripts/run_d0_3_supplement.py`。两项同训练预算的抽样对照：

| 任务 | 唯一改动 | 固定条件 | 重点 |
| --- | --- | --- | --- |
| 气体 | 原始抽样 → **有上限的类别均衡抽样** | lr=0.001，1 epoch，4 个更新步 | 固定六类 Macro-F1、逐类召回/支持；重点看乙醛召回；甲苯验证 5 条仍记证据不足 |
| 轴承 | 原始按快照抽样 → **有上限的按轴承均衡抽样** | lr=0.0003，1 epoch，55 个更新步 | 分钟 RMSE/MAE、逐轴承 RMSE、逐轴承 RMSE 等权平均；单列 Bearing1_4；整体收益是否仍由 Bearing3_4 主导 |

两个候选都从各任务**官方原始 checkpoint.npz** 独立起步，保留 Adam、标准化、seed 与累计步数；模型结构、损失、batch size、学习率与更新步数与其首轮对照一致。抽样对照为已验收的首轮原始抽样候选（气体 lr=0.001、轴承 lr=0.0003），不修改其记录。发动机保留 lr=0.0002 的 1 epoch 候选，本轮不重跑、不加训。

## 抽样公式（协议登记）

- 分组：气体为 ZIP `train.jsonl` 的六类 `answer`；轴承为 ZIP `train.jsonl` 的 `meta.bearing`（设备编号只用于抽样分组）。
- 原始权重：`N / (K * n_g)`；上限权重：`min(原始权重, cap)`；行概率 ∝ 上限权重。
- 抽样：`numpy.random.default_rng(seed).choice(N, size=N, replace=True, p=行概率)`，即每轮抽样量 `N` 与原始训练行数相同，更新步数不变。
- 已登记参数：气体 cap=2.0、seed=42001；轴承 cap=3.0、seed=42002。权重只由 ZIP `train.jsonl` 计算，验证集只用于评分与配对。
- 确定性：NumPy 1.26.4、单 BLAS 线程；抽样方案先在独立进程生成摘要，训练进程复算必须一致。
- 关闭抽样器（`strategy=none`）时走原逻辑：以同条件复跑必须逐位复现首轮对照的 checkpoint SHA-256、封存预测与验证指标。

## 运行

```powershell
$env:PYTHONUTF8 = "1"
# 1) 先登记补充协议
.venv\Scripts\python.exe scripts\run_d0_3_supplement.py --register-protocol `
  --zip-dir <官方 ZIP 目录> --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe

# 2) 验证关闭抽样器仍走原逻辑
.venv\Scripts\python.exe scripts\run_d0_3_supplement.py --verify-sampler-disabled `
  --zip-dir <官方 ZIP 目录> --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe

# 3) 运行两个补充候选
.venv\Scripts\python.exe scripts\run_d0_3_supplement.py `
  --zip-dir <官方 ZIP 目录> --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe --tasks gas,bearing
```

`--record-mode none` 只训练/评分不建记录；`--tasks` 可只跑单个任务。结果使用新实验 ID 存入 `outputs/experiments/d0-3/<task>/`，SwanLab 默认离线，云端同步须明确授权。

## 决策规则（协议登记）

- 气体：与首轮原始抽样对照配对；若（ΔMacro-F1 ≥ +0.001 或 Δ乙醛召回 ≥ +0.10）且 ΔMacro-F1 ≥ -0.002 且支持 ≥30 的类无召回下降 >0.05，则均衡配方值得带入后续模拟；甲苯（5 条）仍记证据不足，D0 起点保留官方原版。
- 轴承：若（逐轴承等权平均 RMSE 改善 ≥2% 或整体 RMSE 改善 ≥1%）且 Bearing1_4 恶化不超过 2% 且整体 RMSE 不恶化超过 1%，则值得带入后续模拟；Bearing1_4（122 条）/Bearing2_4（42 条）仍低于 200 条最低支持，D0 起点保留官方原版。另报告每个验证轴承对整体 MSE 变化的贡献份额；Bearing3_4 份额 >50% 记“收益仍由其主导”。

## 验收与留证

每候选核验：父 checkpoint SHA-256 前后一致、步数增量 4/55、候选可重载、封存预测摘要、抽样确定性（跨进程摘要一致）、首轮对照记录未变。证据含 `experiment.json`、`swanlab_mapping.json`、`artifacts/model/`、`artifacts/predict_*.jsonl`、`evidence/`（输入、抽样分布 JSON/CSV、抽样计划、训练报告、父状态、与首轮对照及 D0-1 的配对报告、决策、记录回执）。失败与无收益结果同样保留。
