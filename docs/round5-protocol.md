# 第五轮（r5）性能攻关 · 跨任务实验协议（Lead 预注册）

> 本文件是第五轮所有任务共同遵守的实验协议，先于任何 r5 运行写定（Lead 2026-11-13）。
> 第五轮目标：在不放宽晋升门槛、不扩大预算、不泄漏未来标签的前提下，
> 提升气体/轴承/发动机三个工业任务的在线预测性能，并证明 Harness 决策策略的增量价值。
> 第四轮产物（`outputs/experiments/d0-*` … `d5-*`）**只读**，本轮所有新产物写在 `d5r5-*`。

## 1. 环境（每条 PowerShell 命令开头复制）

```powershell
$env:PYTHONUTF8='1'
$q1=[char]0x201C; $q2=[char]0x201D
$root='D:\Users\1713810750\北京市'+$q1+'人工智能+'+$q2+'创新赛'
$env:ZHIXUN_DATA_ROOT=Join-Path $root '数据集'
$env:BASELINE_ROOT=Join-Path $root 'baseline'
cd D:/zhixun-engine
```

- 主环境：`D:/zhixun-engine/.venv/Scripts/python.exe`（Python 3.11.9；numpy 2.1.3、scipy 1.17.1、scikit-learn 1.5.2、xgboost 3.2.0；**无 pandas / 无 torch / 无 lightgbm**）。
- 官方 worker：`D:/zhixun-engine/.venv-d01/Scripts/python.exe`（numpy 1.26.4；气体候选训练必须走它，已有封装）。
- 本机 PowerShell 5.1，**禁止运行 .ps1**（执行策略）；不要 dot-source `logs/set_env.ps1`。
- **不要把含中文引号的数据路径直接写进 `python -c` 命令行**（会被截断）；一律用 `os.environ['ZHIXUN_DATA_ROOT']` 读取，或写成 .py 脚本文件。
- 数据根：`<root>\数据集`（气体 `gas+sensor+array+drift+dataset\Dataset\batch{1..10}.dat`；轴承 `XJTU-SY_Bearing_Datasets\{35Hz12kN,37.5Hz11kN,40Hz10kN}\BearingX_Y\*.csv`；发动机 `CMAPSSData\train_FD00x.txt` 等）。
- 官方基线包：`<root>\baseline\cpu-a-guide-20261110-v1` / `cpu-b-rul-20261110-v1` / `cpu-c-guide-20261110-v1`（`public/train.jsonl`、`public/validation.jsonl`、`checkpoint.npz`、`baselines/` 源码）。
- 已验证可复现：`run_unified_harness.py stream --task A --config configs/drift/gas_stream_r4.json --decision-policy rule` 约 24 s，`semantic_digest=8f72bbc9…`，与第四轮完全一致（本轮检查产物 `outputs/experiments/d5r5-check/gas-rule-r5-check/`）。

## 2. 红线（违反即该实验作废）

1. **锁定数据不打开**：气体 `batch9/batch10`；轴承 `Bearing3_5`；发动机官方 `test_FD00x` / `RUL_FD00x`。所有运行必须保留数据打开计数证据。
2. **时序/标签释放**：事件 k 只能使用 `init_fit` 与已评分事件 1..k-1（流内训练决策在事件 k 评分后才允许使用 k 的标签，且只能用于下一次预测）；不得用事件 k 的标签改进事件 k 的预测。
3. **不覆盖/不修改** `outputs/experiments/d0-*` … `d5-*` 既有目录与 `configs` 既有 r1/r4 配置；新配置一律新文件（`*_r5*.json`）。
4. **不放宽晋升门槛、不扩大预算**：`budget.max_total_candidates / max_promotions / max_rollbacks`、`gate_rule` 阈值、`monitoring` 阈值维持 r4 冻结值。若实验需要不同触发语义，只能改 `trigger_rule`（明确预注册），且必须做同预算配对对照。
5. **不改变评分口径**：气体固定六类等权 Macro-F1（缺失类按 0 计）；轴承 RMSE/MAE（分钟）、高估率；发动机 RMSE（cycles）。聚合口径与 r4 一致，不得发明更有利的聚合。
6. **Qwen 真实证据外发未授权**：禁止把真实 dev 诊断摘要/真实数据发送到任何外部 LLM 接口；真实 Qwen 只允许 `SYNTHETIC_ONLY` 证据（若环境不可用则如实报告）。`ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED` 不得设置。
7. **离线 oracle/事后最优**只能作为“诊断上界”报告，必须显著标注，不得当作在线成绩，也不得根据其结论直接挑选线上策略。
8. 不 git commit / 不写云端 / 不用 GPU；不为了凑数训练无意义候选。

## 3. 目录、命名与预注册

- 每个任务的新实验目录：`outputs/experiments/d5r5-<task>/<实验名>-<UTCstamp>/`（`<task>` ∈ `gas|bearing|engine|qwen|lead`）。
- 每个候选/方案必须有 **唯一主要改动**，并记录：假设、基线、数据与标签使用范围、训练预设、参数选择依据（只能用合法验证/因果回放选参）、训练与推理成本、主指标、关键局部指标、门控结果、是否值得集成。
- **预注册**：新 drift 配置/实验配置在运行前写盘并记录 `sha256`；运行后不得改动；运行 `result.json.config_sha256` 必须等于预注册 sha。离线筛选脚本把预注册（方案矩阵、阈值、选参规则）写进脚本常量或 config，产物落盘。
- 同一实验必须给出**配对比较**：同初始制品（除“init 重训”臂，需单独成臂并同时报告 r4 初始制品对照）、同数据流、同预算、同验证切分。
- 阶段四统一对照由 Lead 复跑：三个任务各自最佳配置各跑一次正式 stream，并用 `scripts/round4_verify.py` 或等价检查核验红线。

## 4. 第四轮冻结基线（r5 对照起点，均已核验）

| 任务 | 运行 | 主指标 | 关键局部 | 结论 |
|---|---|---|---|---|
| 气体 | `outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z` | E2 六批 Macro-F1 均值 **0.688993**（E0 0.420265） | batch6 0.8491、batch7 0.6674（乙醛 recall 0.0013）、batch8 0.7236；batch3/4=E0 | 目标 0.70 差 0.011007 |
| 轴承 | `outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z` | 5 事件均值 RMSE **392.131**（E2=E0，MAINTAIN） | 2_1 171.8 / 2_2 404.1 / 2_3 127.8 / 2_4 390.8 / 2_5 866.1；门控候选实际 −19%/−22% 但 DEFER | 未过门控，交付 681.16 官方 checkpoint |
| 发动机 | `outputs/experiments/d5-engine/engine-stream-r4-20261112T141103Z` | dev pooled **54.333**（E0 54.449，−0.21%） | FD002 −1.03%、FD004 +0.19%、FD003 门控 +1.24%；clip5 已晋升 | MAINTAIN |
| Qwen | `outputs/experiments/d5-qwen/syn-qwen-real-r1`、`d5-final/compare-*` | 合成证据真实 Qwen 与规则语义等价；真实证据 fail-closed | Mock 朴素 TRAIN 使气体 E2 −0.0653 | 决策质量证据缺失（授权缺口） |

## 5. Lead 已完成的证据核验与关键事实（队友可直接使用，勿重复采信未验证结论）

1. **气体初始模型只见过 batch1**：官方 A 包 `public/train.jsonl`=445 行（batch1，六类含 30 条乙醛），`public/validation.jsonl`=1244 行（batch2，含 109 条乙醛）。官方 checkpoint（60 步）在 batch3–8 上 **class4 预测数恒为 0**（E0 class4 F1=0），而 batch3 有 240 条乙醛、batch7 有 744 条。
   → 第四轮 `initial_artifact` 是官方 checkpoint 原样；`configs/data_splits/gas_e0e2_mlp_full.json` 明示“本计划不重新训练初始模型”。**r5 的 G4 允许在 init_fit（batch1+2 去 20% 旧域留出=1349 行）上重训初始模型（新 M0 臂，单独预注册）**，这是 batch3/4 结构性锁死 E0 的最直接突破口。
2. **气体 batch7 崩溃的直接结构原因**：dev-05 用的冠军仍是 `cand-A-1-1`（只见过 batch3 标签）；r4 在 dev-03 因 E2 已达 0.81 未触发训练，导致“用上 batch4/5 标签的候选”最早只能在 dev-04 训练、dev-05 门控、dev-06 生效。因果轨迹仿真（`scripts/run_gas_round4_trajectory.py`）可在进程内快速验证“dev-03 强制训练→dev-04 门控→dev-05 生效”等触发时点方案，先离线筛选再实跑。
3. **轴承角色与数据**：官方 B 包 `public/train.jsonl` 7032 行 = Bearing1_1/1_2/1_3/2_1/2_2/2_3/3_1/3_2/3_3（覆盖三个工况）；`public/validation.jsonl` = 1_4/2_4/3_4。第四轮 stream 的 init_fit 只用了 1_1/1_2，dev=2_1/2_2/2_3，gate=2_4（官方 validation 42 行）与 2_5（原始重建 339 行），audit=1_5，锁定=3_5。**r5 可在“与 dev/gate/audit/locked 不相交”前提下，把 init_fit 扩展到 1_1/1_2/1_3/3_1/3_2/3_3（六根、含 40Hz 工况）**——须新建 `configs/data_splits/bearing_r5.json` 预注册并论证角色合法性（data_protocol：init_fit 仅限获准公开初始数据，dev/gate 角色不变）。注意官方 package 的 `train.jsonl` 行是特征+answer，可直接使用；原始 40Hz CSV 仅用于特征重建验证。
4. **发动机官方 C 包 public/train 同时含 FD001/FD002/FD004 等训练单元**；但 `configs/data_splits/rul.json` 已把 FD002/FD004 划为 dev stream，**不得在首批前用其标签**。init_fit 仍为 FD001 1–60，init_valid FD001 61–80，门控 FD003 86–100。FD002/FD004 的工况（settings[0..2]）在推理时可用 → 工况识别/工况内归一化是合法特征工程，不依赖标签。
5. **发动机 HistGB 在线未收益的可检验原因**：① r4 trigger 只在 dev-01 后训练一次；② 在线 preset 菜单里只有 `temporal-ridge`，离线 −2.99% 的“30 周期 HistGB”没有在线 preset；③ 候选门控在 dev-02 只对 clip5 PASS。→ 需把 HistGB 30 周期做成 pre-registered preset（`tasks/engine_rul/round4.py` + `tree_regressor.py` 已有 HistGB/Ridge 实现）+ 触发语义对照（固定周期/性能触发/支持数触发）。
6. **气体最终指标的结构**：0.70 需 6 批合计 4.2；r4 为 4.134。batch3/4 合计 1.083 是结构性下限（E2=E0），batch7 0.667 是最大缺口。r5 的任何增益必须逐项归因到这 6 批，不接受“平均有效但某批崩”的结果（监测/门控/回退必须记录）。

## 6. 共享文件与写权限

- **只读/需 Lead 批准才能改**：`src/zhixun_engine/harness/live_stages.py`、`live_runner.py`、`decision_policy.py`、`e2_triggered.py`、`data_source.py`、`unified.py`、`closed_loop.py`、`scripts/run_unified_harness.py`、`scripts/round4_*.py`、`configs/drift/*_r1.json`、`*_r4.json`。
- 任务专属可改：气体 `src/zhixun_engine/tasks/gas/*`、`src/zhixun_engine/harness/mlp_e0e2*.py`；轴承 `src/zhixun_engine/tasks/bearing/*`；发动机 `src/zhixun_engine/tasks/engine_rul/*`；Qwen `src/zhixun_engine/adapters/llm/*`、新增 `configs/llm/*_r5.json`、新增测试。
- **共享文件（`regression_stream_driver.py`、`regression_stream_source.py`）**：轴承/发动机如需改动，先在任务内新增自定义 hook 模块；确需改共享文件时发消息给 Lead，由 Lead 统一改。
- 每人新增脚本前缀：气体 `scripts/run_gas_round5_*.py`；轴承 `scripts/run_bearing_round5_*.py`；发动机 `scripts/run_engine_round5_*.py`；Qwen `scripts/run_qwen_round5_*.py`。
- 每人输出目录：`outputs/experiments/d5r5-<task>/`，文档 `docs/<task>-round5.md`。

## 7. 汇报模板（每人最终 send_message 给 lead，≤800 字）

```
【<任务> 结论】
1. 主结果：<指标基线 → 最优候选 → Δ>（配对口径、run 路径）
2. 关键局部：<最差批/设备/FD、门控/晋升/回退、红线打开计数>
3. 成本：wall/训练/推理/峰值RSS、候选数、步数
4. 判定：<集成/淘汰/需授权>，并给出一条“为什么”
5. 失败方案与原因（必须列）
6. 产物路径（config/run/docs/图表）
```

## 8. 时间与算力纪律

- 单次 stream 正式运行：气体 ≈25 s、轴承 ≈2–4 min、发动机 ≈75 s；离线筛选控制在几分钟内。
- 不用全量单测做每步验证（101 s/次）；只跑与改动相关的 `tests.unit.test_*`。
- 4 个队友并行时 CPU 共享，避免同时开 >8 进程的重任务；离线 sweep 用 `n_jobs` 默认串行或 ≤4。
- 阶段门：**先诊断→最小消融→有收益证据再改在线路径**；无收益的负结果同样要落盘并解释。
