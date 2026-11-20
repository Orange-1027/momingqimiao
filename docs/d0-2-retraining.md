# D0-2 官方训练流程复现

本文件说明 `scripts/run_d0_2.py`：三任务用各自 ZIP 内的 `public/train.jsonl` 从头拟合、`public/validation.jsonl` 评分，并与随包 `history.jsonl`、`training.json` 对照。机器清单为 `configs/m0/manifest.v1.json`（`zhixun-m0/2026-11-11-v1`）。本阶段**不传 `--from-baseline`/`--resume`**，官方 ZIP 与 checkpoint 只读，产物独立于 D0-1 和 D0-3。

## 输入与环境

- 官方 ZIP 与隔离解压目录、锁定推理环境（Python 3.10–3.12、NumPy 1.26.4、单 BLAS 线程）与 D0-1 相同，见 `docs/d0-1-baseline-reproduction.md`。
- 任务绑定：A=gas（分类，20 epochs/80 steps）、B=bearing（专用 B-RUL 包，回归，分钟，15/825）、C=engine（回归，循环，15/6630）。
- 训练在独立工作进程中调用随包 `baselines.train.train_run`：`profile` 使用各 ZIP 的 `baselines/configs/<A|B|C>.json`；`train`/`validation` 为清单成员；`stage_id` 为 `d0-2-<task>`；`resume=None`。B 为回归任务，随包 B-RUL 训练器不要求标签来源声明（`label_provenance` 为 null），本阶段未引入派生健康标签。

## 运行

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe scripts\run_d0_2.py `
  --zip-dir <官方 ZIP 目录> `
  --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe `
  --tasks gas,bearing,engine
```

`--record-mode none` 只训练/评分不建 SDK 记录；`--tasks` 可跑子集，顺序固定 `gas → bearing → engine`。产物写入 `outputs/experiments/d0-2/<task>/<experiment_id>/`，离线记录到 `zhixun-momingqimiao-2026/zhixun-engine`，不上传。

## 验收内容

- 输入摘要与清单一致（ZIP、checkpoint、train/validation、profile、源码），训练前后官方 checkpoint 摘要不变。
- 每任务 `epochs`/`steps` 等于清单（80/20、825/15、6630/15），`initial_steps=0`、`parent_checkpoint_sha256=null`、`from_baseline=false`。
- 逐轮 `loss`、逐轮验证指标、`validation_before/after` 与随包 `history.jsonl`、`training.json` 对照，绝对差 ≤ `1e-9`；`training.json` 的数据/配置摘要与清单一致。
- 新 checkpoint 可由随包 `Model.load` 重载（元数据 steps/epochs/seed/类别/特征路径一致），并再次用于验证集推理和评分；评分指标与随包 `validation_after` 对照 ≤ `1e-9`。
- 与 D0-1 已验收的官方 checkpoint 封存预测做功能等价对照（A 类别一致；B/C 数值差不超过 1e-6，实际约 1e-9 以下）。
- 训练环境记录 Python/NumPy/线程/平台/峰值内存/耗时；因平台与 BLAS 浮点差异，新 checkpoint 的 NPZ 字节通常与官方 checkpoint 不同（参数差约 1e-15），指标一致，属预期差异并在证据中登记。

每个实验目录含 `experiment.json`、`swanlab_mapping.json`、`artifacts/model/`（新 checkpoint、`training.json`、`history.jsonl`）、`artifacts/predict_*.jsonl` 与 `evidence/`（输入、训练报告、对照、评分、记录回执）。失败时保留 `evidence/failure.json` 并以非零退出码结束。
