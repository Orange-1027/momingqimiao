# D0-1 官方 CPU baseline 冻结推理复现

本文件说明 `scripts/run_d0_1.py`：三个官方检查点通过统一入口完成只读加载、公开验证集推理、指标复算和离线实验记录。机器清单为 `configs/m0/manifest.v1.json`（`zhixun-m0/2026-11-11-v1`），本入口不修改该清单、官方 ZIP、源码或 checkpoint。

## 输入与环境

- 官方 ZIP 目录由 `--zip-dir` 或 `ZHIXUN_BASELINE_ZIP_DIR` 注入；目录内为清单绑定的 `cpu-a-guide-20261110-v1.zip`、`cpu-b-rul-20261110-v1.zip`、`cpu-c-guide-20261110-v1.zip`。
- 每任务独立解压目录由 `--baseline-root` 或 `ZHIXUN_BASELINE_ROOT` 注入；默认 `outputs/d0-1/baseline/{A,B,C}`，已存在文件不会被覆盖，摘要不符即中止。
- 推理进程使用随包锁定的 Python 3.10–3.12 与 NumPy 1.26.4，独立虚拟环境由 `--worker-python` 或 `ZHIXUN_BASELINE_PYTHON` 注入（默认 `.venv-d01/`）。
- 启动推理进程前设置 `BASELINE_CPU_THREADS=1` 及 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`；工作进程启动后再次核验 NumPy 版本与线程值。

一次性准备锁定环境：

```powershell
python -m venv .venv-d01
.venv-d01\Scripts\python.exe -m pip install numpy==1.26.4
```

## 运行

```powershell
.venv\Scripts\python.exe scripts\run_d0_1.py `
  --zip-dir <官方 ZIP 目录> `
  --baseline-root outputs\d0-1\baseline `
  --worker-python .venv-d01\Scripts\python.exe `
  --tasks gas,bearing,engine --repeats 2
```

运行器环境需要 SwanLab（离线记录用，当前为 0.10.5），通过 `src/zhixun_engine/adapters/experiment/swanlab.py` 写入 `zhixun-momingqimiao-2026/zhixun-engine`，默认 `offline`。`--record-mode none` 只做推理与评分、不建 SDK 记录。`--tasks` 可只跑子集，但任务顺序固定为 `gas → bearing → engine`。

## 步骤与边界

1. **核验输入**：ZIP 与全部清单成员的 SHA-256、四个源码模块、profile 字段、`baseline-info.json`、`training.json`/`history.jsonl` 中的随包指标和验证集行数；validation 只解析 `id`/`inputs`/`answer`。train 成员只校验摘要，不解析、不用于拟合。
2. **预测**：运行器从 validation 抽取样本 ID 与 `{task, inputs}` 请求，写入 `artifacts/predict_requests.jsonl`；独立工作进程用随包 `Model.load` 读取原版 NPZ，核验 checkpoint 元数据（task、特征路径、类别、hidden、steps、epochs、seed、参数量）后调用 `Model.predict` 批量推理，并用 `baselines.predict.predict` 对固定样本行做逐行/批量一致性核对。
3. **封存与评分**：预测只含 `outputs`，运行器按样本 ID 与原始顺序封存为 `artifacts/predictions.sealed.jsonl` 后，另起评分进程读取 validation 中的 `answer`，按 ID/顺序严格对齐，用随包指标定义复算；A 为出现类别 Macro-F1 + Accuracy（同时报固定六类 Macro-F1），B/C 为 RMSE/MAE（原单位）。评分进程先对**实际读取的封存文件字节**做 SHA-256 校验，摘要不符立即中止、不计算指标；校验通过后再解析同一份字节并评分。
4. **记录**：每个实验 ID 使用 `outputs/experiments/d0-1/<task>/<experiment_id>/`，写入 `experiment.json`、`swanlab_mapping.json`、`evidence/`（输入、环境、预测/评分报告、耗时、峰值内存、封存摘要）和 `artifacts/`（请求、原始预测、封存预测）。复跑使用新 ID，比较样本 ID、封存预测与指标。

## 验收标准

- 输入摘要全部匹配清单，验证集行数为 1,244 / 1,679 / 23,049。
- 复算指标与随包目标绝对误差 ≤ `1e-9`（默认 `--tolerance`）。
- checkpoint 摘要运行前后一致且等于清单值；checkpoint 元数据步数与清单一致（无更新步）。
- 复跑与首跑样本 ID、预测值、指标一致（相同环境下期望逐位一致）。
- 评分进程对封存文件字节的 SHA-256 校验通过；篡改字节时评分在计算指标前中止。定向验证结果见 `outputs/d0-1/verification/sealed-sha-verification.json`。
- 离线 SDK 记录状态为 `COMPLETED`、`LOCAL_SAVED_PENDING_SYNC`，不创建云端运行。

任一任务或复跑未通过时，运行器仍保留 `evidence/failure.json` 与离线记录，并以非零退出码结束。
