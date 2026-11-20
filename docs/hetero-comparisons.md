# 异构与树模型对照（T11 / task-11）

本文档对应共享任务板 **task-11**：气体 XGBoost 异构对照、轴承/发动机树回归对照、
发动机「单周期输入 vs 30 周期历史摘要」对照。

> **证据类别**：`A_SIMULATED` / `DEV_CONTROL`。batch3–8、轴承 1_5/2_5、发动机 dev 事件
> 均属已被开发过程观察的数据，**不是独立泛化证据**；不训练/晋升官方模型、不改 D0-4
> 冻结候选、不写云端。所有结论**不得外推为 `B_OFFICIAL`**。
>
> **数据边界**：气体只读 batch1–8（batch9/10 locked_final 未读）；轴承只读官方 B 包
> 公开 JSONL + `Bearing1_5`（审计）/`Bearing2_5`（门控）raw 特征，`Bearing3_5` 未读；
> 发动机只读原始 `train_FD001/002/004.txt`，官方 test 与 `RUL_FD00x.txt` 未读，
> `candidate_gate`/`old_domain_audit`/`locked_final` 未进入对照。
>
> **依赖提醒**：xgboost 3.2.0 已由 Lead 装入主环境 `.venv`（本对照使用 nthread=1、seed=42）；
> 官方 worker `.venv-d01` 仍只有 numpy，树模型全部在主环境运行、不是官方制品；
> `requirements.lock.txt` 的 xgboost 入锁由 T14/delivery-evidence 负责更新。

## 0. 三个预注册运行（先写预注册→再训练）

| 对照 | run id | pre_registration sha256 | checks |
| --- | --- | --- | --- |
| 气体 XGBoost | `outputs/experiments/d2-hetero/gas-xgb-20261112T073053Z-0bea8f06/` | `93065c5b0d901c45…` | 13 项全 true |
| 轴承树回归 | `outputs/experiments/d2-hetero/bearing-tree-20261112T072544Z-80a7a8b5/` | `7de68312c0d5cf73…` | 15 项全 true |
| 发动机树 + 单 vs 30 周期 | `outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8/` | `9951bab886b2cb5a…` | 17 项全 true |

每个 run 均含 `pre_registration.json`（模型身份/超参/样本规则/评估批次/指标/门槛/
数据边界，训练前落盘并记录 sha）、`result.json`、`comparison.json`、`checks.json`、
`tables/`。预注册后未改超参、阈值、切分或评估批次。

公共成本口径：树模型在主环境运行；fit/predict 墙钟 + psutil/ctypes 峰值 RSS 实测
（气体用 20ms 进程内采样；轴承/发动机用分析进程峰值）。确定性以同 seed/同超参重复拟合
两次要求预测逐位一致。

## 1. 气体 XGBoost vs E0 / T1 全层续训 / T12 回放选择候选

预注册要点：训练样本与 T6/T12 已记录的 `fit_x.npy/fit_y.npy` **逐字节一致**
（D1–D3 取 T6 `full_layer_continuation`；D4–D5 取 T12 `baseline_r2_rule`，n=2400、
6 类各 400），运行内校验逐类计数与来源选择记录一致；评估批次为该时点未参与拟合的
前向批（D1→batch4、D2→batch5、D3→batch6、D4→batch7+8、D5→batch8）；指标为 Lead
冻结的 `support_share_c4 / precision_c4 / false_alarm_rate_c4 / recall_c4 /
class1_recall / 固定六类 macro_f1`；超参：n_estimators=200、max_depth=4、lr=0.1、
subsample/colsample=0.8、reg_lambda=1.0、tree_method=hist、nthread=1、seed=42。

### 1.1 结果（macro_f1=固定六类；prec4/false-alarm 为 c4 汇总口径）

| 时点 | 评估批（行） | 臂 | macro_f1 | precision_c4 | false_alarm_c4 | class1_recall |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | batch4（161） | E0 | 0.4893 | 0.000 | 不可判 | 0.516 |
| D1 | | full-layer 续训 | **0.6301** | 1.000 | 不可判 | 0.547 |
| D1 | | **XGBoost** | 0.5953 | 1.000 | 0.000 | **0.703** |
| D2 | batch5（197） | E0 | 0.5225 | 0.000 | 不可判 | 1.000 |
| D2 | | full-layer 续训 | **0.8001** | 0.836 | 不可判 | 1.000 |
| D2 | | **XGBoost** | 0.7671 | 0.846 | 0.053 | 1.000 |
| D3 | batch6（2300） | E0 | 0.3228 | 0.000 | 不可判 | 0.940 |
| D3 | | full-layer 续训 | **0.6221** | 0.060 | 不可判 | 0.946 |
| D3 | | **XGBoost** | 0.5764 | 0.037 | 0.331 | **0.558** |
| D4 | batch7+8（3907） | E0 | 0.2965 | 0.000 | 0.0000 | 0.955 |
| D4 | | T12 基线（r2 规则） | 0.6597 | 1.000 | 0.0000 | 1.000 |
| D4 | | **T12 处理（回放选择）** | **0.6706** | 1.000 | 0.0000 | 1.000 |
| D4 | | **XGBoost** | 0.6313 | 0.721 | 0.0125 | 1.000 |
| D5 | batch8（294） | E0 | 0.2664 | 0.000 | 0.0000 | 1.000 |
| D5 | | T12 基线（r2 规则） | 0.7250 | 0.732 | 0.0421 | 1.000 |
| D5 | | T12 处理（回放选择） | **0.7778** | 0.646 | 0.0651 | 1.000 |
| D5 | | **XGBoost** | 0.7568 | 0.846 | 0.0230 | 1.000 |

### 1.2 预注册判定（D1–D3 gate window）

| 指标 | E0 | full-layer 续训 | XGBoost | 判定 |
| --- | --- | --- | --- | --- |
| macro_f1 均值 | 0.4449 | **0.6841** | 0.6463 | XGBoost 比最佳对照低 **−3.78pp**（< +2pp 门槛） |
| 单批 macro_f1 最小 | 0.3228 | 0.6221 | 0.5764 | 高于 E0 最小 −0.02 门槛，但低于 full-layer |
| precision_c4 均值 | — | — | 0.6278 | ≥ 0.25（满足） |

**结论：`xgb_worth_next_cycle=false`。XGBoost 明显强于 E0（macro_f1 +20.1pp），
但仍低于 T1/T6 全层续训（−3.78pp），且 D3 大样本批 class1 召回从 full-layer 的 0.946
掉到 0.558、false_alarm_c4 达 0.331（该批 class4 支持仅 29，乙醛识别不稳定）。
D4/D5 与 T12 两臂相比：D4 低 −2.84/−3.93pp；D5 高于 T12 基线 +3.19pp、低于处理臂 −2.09pp，
但 false_alarm_c4 更低（0.023 vs 0.042/0.065）。**DEV_CONTROL 事实记录，不进入下一周期候选；
当前仍以 MLP 现役制品为准。**

### 1.3 确定性 / 成本

- 重复拟合 2 次预测逐位一致（`determinism.predictions_equal=true`）。
- 5 个时点 fit 合计 18.66s、推理评估 6859 行；分析进程峰值 RSS 260.3MB、
  fit 进程内采样峰值 257.1MB；全流程墙钟 28.3s；命令行 nthread=1/seed=42 锁定。
- 失败/拒绝证据：T12 比较 run 的 `comparison.json.status=FAILED`（其 `checks` 中
  `pipeline_stages_recorded` 一项 FAIL，非本任务造成）；本对照只把 T12 两臂指标作事实引用，
  已在 docs 标注不可作为独立证据。batch9/10 从未读取（`checks.forbidden_batches_9_10_not_read`）。

## 2. 轴承树回归 vs 官方 MLP checkpoint（同官方切分）

预注册：fit=官方 B 包 `public/train.jsonl`（9 根整轴承，34 维→分钟 RUL 回归）；
eval=`public/validation.jsonl`（3 台独立设备）+ Bearing1_5（审计，52）+ Bearing2_5（门控，339）；
官方 MLP 参照复用 T3 canonical run（`d2-training-bearing-201521Z…` 的 baseline_official，
只读）；XGBRegressor：n_estimators=300、max_depth=4、lr=0.05、subsample/colsample=0.8、
nthread=1、seed=42；预注册判定：validation RMSE ≤ MLP×1.10、gate RMSE ≤ MLP×1.10、
audit/gate 高估率上升 ≤ +5pp → 才可进入下一周期考虑。

| 评估集 | 行数 | MLP RMSE | 树 RMSE | 相对变化 | 高估率变化 |
| --- | --- | --- | --- | --- | --- |
| init_valid（1_4/2_4/3_4） | 1679 | 681.16 | **625.98** | **−8.10%** | −13.46pp |
| 其中 Bearing1_4 | 122 | 241.98 | 305.26 | **+26.15%** | +13.93pp |
| 其中 Bearing2_4 | 42 | 390.82 | 268.87 | −31.20% | −4.76pp |
| 其中 Bearing3_4 | 1515 | 710.81 | 651.74 | −8.31% | −15.91pp |
| old_domain audit（Bearing1_5） | 52 | 724.27 | 405.42 | −44.02% | **+11.54pp** |
| candidate gate（Bearing2_5） | 339 | 866.07 | **177.14** | **−79.55%** | −45.72pp |

**判定：`competitive_for_next_cycle_consideration=false`，`recommendation=KEEP_CURRENT_MLP_ARTIFACT`。**
虽然整体 validation RMSE 优于 MLP 8.1%、2_5 门控设备远好于 MLP，但
① 审计设备 Bearing1_5 高估率上升 +11.54pp（超过预注册 +5pp 上限）；
② 验证集最薄设备 Bearing1_4 恶化 +26.15%，说明收益不均匀（42 快照的 2_4 波动大）；
③ 树模型未纳入官方 worker/镜像依赖链。因此仅作 DEV_CONTROL 事实记录，不替换官方制品。
`Bearing3_5` 未读取（`checks.locked_bearing_3_5_not_read`）。
成本：fit 1.00s、全流程 32.3s、峰值 RSS 274.3MB；重复拟合预测逐位一致。

## 3. 发动机：树回归 + 单周期（24 维）vs 30 周期历史摘要（170 维）

预注册：事件定义以本轮 Lead 冻结的 `rul.json streams.dev` **12 事件**为权威
（`zxe-data-split/2026-11-11-r3`；T3 的 8 事件是另一套已对照构造，不混用）；
fit=`init_fit` FD001 train 1–60（11942 周期/摘要窗口）；eval=`init_valid` FD001 61–80（4196）
+ 12 个 dev 事件（115008），共 119204 周期（每个周期对应一个 30 周期窗口）；
官方 MLP 单周期参照复用 T10 `engine-window-20261112T063828Z…` 的残差表（只读）；
受控表示对照 = 同一 XGBoost 家族下 `tree_single(24维)` vs `tree_summary(170维)`，
预注册判定：摘要 pooled RMSE 改善 ≥1% 且无 subset 恶化 >2% 且最差事件恶化 ≤2% →
表示收益明确，才建议小型 TCN。

| 分组 | 官方 MLP 单周期 RMSE | 树单周期(24) RMSE | 树 30 周期摘要(170) RMSE |
| --- | --- | --- | --- |
| 全部 119204 周期 | **54.392** | 88.263 | 64.620 |
| init_valid（4196） | 52.789 | 54.200 | 48.894 |
| 12 dev 事件（115008） | 54.450 | 89.261 | 65.122 |
| FD001 | 52.789 | 54.196 | 48.894 |
| FD002 | 45.777 | 87.351 | 56.908 |
| FD004 | 61.054 | 90.904 | 71.558 |

高估率 / 正误差 P95：树单周期 0.7220 / 155.73；树摘要 0.6316 / 88.26；
官方 MLP 0.5399 / 73.36（cycles）。

**受控表示对照（tree_single → tree_summary）**：

- pooled RMSE 88.263 → 64.620，**相对 −26.79%**；
- 12 个跨整机事件 pooled RMSE −27.04%；12/12 事件均改善（最差事件 `rul-dev-11`
  相对 −15.44%，最好 `rul-dev-05` −39.06%）；
- 三个 subset 全部改善：FD001 −9.78%、FD002 −34.85%、FD004 −21.28%；
- `subset_regressions=[]`、`worst_event_regression=−15.4%`（远优于 +2% 上限）
  → 预注册条件满足：`representation_benefit_clear=true`、`small_tcn_suggestion=true`
  （**只在“表示/模型方向”上建议进入下一预注册周期评估小型 TCN；本轮不实现 TCN**，
  镜像与依赖约束未评估）。

**但与官方 MLP 相比**：树摘要仍比官方单周期路径差 **+18.8%**（64.62 vs 54.39 RMSE），
因此本对照的 `recommendation=KEEP_CURRENT_OFFICIAL_SINGLE_CYCLE_PATH`：TCN 只是下一周期
可评估方向，不是替代官方现役模型的依据；同一树家族内的表示收益说明“历史窗口摘要值得
在下一周期用官方 MLP/TCN 家族进一步验证”，而非直接换模型。

成本：fit 单周期 0.85s / 摘要 2.50s；全流程墙钟 125.7s；分析进程峰值 RSS 852.8MB
（119204×170 摘要矩阵一次性内存，已避免 Python list 膨胀）；重复拟合两路径预测逐位一致。
checks：预注册先写、事件定义 12 事件、只读 raw train、排除角色未评估、fit 仅 init_fit、
维度 24/170、窗口数==周期行数、因果/不跨机、非负、确定性、cycles 口径、不训练官方模型、
不晋升、不写云端、TCN 未实现。

## 4. 与 D0-4 冻结候选的区别（明确声明）

- D0-4 冻结候选 = **官方 checkpoint 家族**上的选择/验收冻结（官方 worker、官方制品格式、
  不改变依赖链）；本任务的 XGBoost/树模型只在主环境运行，**不是官方制品、不进入官方
  提交链路、不参与 D0-4 选择**。
- 本任务所有对比是开发期事实对照（`DEV_CONTROL`），样本已被观察、非独立泛化；
  阈值与判定写入预注册，但**不用于正式晋升/回退**。
- xgboost 3.2.0 依赖仅记录于本报告；`requirements.lock.txt` 与依赖复核由 T14/
  delivery-evidence 更新；官方 `.venv-d01` 不安装 xgboost。

## 5. 复现命令

```powershell
# 0) 本地路径环境（脚本只读 env/参数）
. D:\zhixun-engine\logs\set_env.ps1

# 1) 气体 XGBoost 对照（只读 batch1–8；复用 T6/T12 已记录 fit 数组与指标）
.\.venv\Scripts\python.exe scripts\run_gas_xgboost_comparison.py `
  --data-root "$env:ZHIXUN_DATA_ROOT"

# 2) 轴承树回归对照（官方 B 包同切分；3_5 不读）
.\.venv\Scripts\python.exe scripts\run_bearing_tree_comparison.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

# 3) 发动机树 + 单周期 vs 30 周期摘要（rul.json 12 事件；test/RUL 不读）
.\.venv\Scripts\python.exe scripts\run_engine_tree_comparison.py `
  --data-root "$env:ZHIXUN_DATA_ROOT"

# 4) 合成单测（不依赖原始数据）
.\.venv\Scripts\python.exe -m unittest tests.unit.test_hetero_models -q
```

## 6. 产物索引

| 路径 | 内容 |
| --- | --- |
| `src/zhixun_engine/tasks/gas/xgboost_model.py` | 气体 batch 解析、XGBoost 训练/预测、冻结气体指标、确定性 |
| `src/zhixun_engine/tasks/bearing/tree_regressor.py` | 轴承 34 维官方顺序、XGBRegressor、非负预测、确定性 |
| `src/zhixun_engine/tasks/engine_rul/tree_regressor.py` | 发动机单周期 24 维 / 30 周期摘要 170 维、逐整机指标 |
| `scripts/run_gas_xgboost_comparison.py` / `run_bearing_tree_comparison.py` / `run_engine_tree_comparison.py` | 三个预注册运行入口 |
| `tests/unit/test_hetero_models.py` | 9 项合成单测 |
| `outputs/experiments/d2-hetero/gas-xgb-20261112T073053Z-0bea8f06/` | 预注册、逐时点指标、对照表、checks |
| `outputs/experiments/d2-hetero/bearing-tree-20261112T072544Z-80a7a8b5/` | 预注册、逐设备对照、feature equivalence、checks |
| `outputs/experiments/d2-hetero/engine-tree-20261112T073327Z-49d340d8/` | 预注册、单周期/摘要/官方 MLP 对照、表示对照、checks |

## 7. 未完成 / 不做（明确声明）

- **不实现小型 TCN**：仅按预注册条件给出"下一周期可评估"建议；镜像/体积/依赖约束未评估。
- **不修改官方模型与 D0-4 冻结候选**；xgb/树模型不入官方 worker、不参与平台提交。
- xgboost 3.2.0 的依赖锁更新（`requirements.lock.txt`）由 T14/delivery-evidence 负责；
  本任务未改该文件。
- T12 比较 run 当前 `status=FAILED`（非本任务检查项），其指标只作事实引用并已标注；
  待 T12 owner 修复后其结论以修复版为准。
- 不读 batch9/10、`Bearing3_5`、发动机官方 test/RUL；不写云端；所有结果 `A_SIMULATED`。
