# 三任务训练对照（T3：轴承 B-RUL / 发动机 C-RUL）

本文档对应共享任务板 **task-3**：用官方 B/C 基线包与随包公开数据，验证「官方 checkpoint
原样评估」vs「小预算续训 1 epoch」的配对对照，并给出可审计结果、失败/拒绝证据与复现命令。
气体（A）任务由 task-1/task-6 负责，本文只引用其口径。

> **证据类别声明**：本文件所有结果均为 `A_SIMULATED`（本地 A 包副本上的开发对照，
> 不是 `B_OFFICIAL` 正式成绩），指标口径为本地预注册口径（`not_official_rule=true`），
> **不得外推为 B_OFFICIAL**、也不得冒充官方评分脚本或平台评测结果。官方评分脚本（Q07）、
> SDK 批次/提交/标签契约（Q01/Q02）、隐藏 B 包数据与平台正式准入仍待平台侧复验。

- 仓库：`D:/zhixun-engine`
- 数据根：`--data-root` 或 `ZHIXUN_DATA_ROOT`；基线 ZIP 根：`--zip-dir` 或 `BASELINE_ROOT`
- 官方 worker（锁定 numpy 1.26.4）：`--worker-python` 或 `.venv-d01/Scripts/python.exe`
- 判定阈值：沿用 D0-3 已登记协议
  `outputs/experiments/d0-3/protocol-20261111T143103Z.json`
  （相对改善 ≥1% 记 IMPROVED；≥1% 恶化 / 关键组 +2% / 高估风险 +2pp 或 P95 +5% 记 REGRESSED）
- 无云端调用、无 SwanLab 写入、无正式提交。

## 0. 结论摘要（本轮判定：证据不足 / 未通过 → 两任务均 KEEP_ORIGINAL）

| 任务 | 对照 | 主结果 | 判定 |
| --- | --- | --- | --- |
| B 轴承（分钟 RUL） | 官方 checkpoint 原样 vs 接续 1 epoch；fit=public/train，评估=public/validation（3 台独立设备） | RMSE 681.16 → **651.63（lr=0.0003，−4.34%）**；→ **664.65（lr=0.001，−2.42%）** | lr=0.0003 高估率 +2.20pp / P95 +6.11% 触发风险旗标 → **REGRESSED**（D0-3 兼容口径 IMPROVED）；lr=0.001 → **IMPROVED**，但 Bearing1_4 恶化 +8.2%（n=122<200 证据不足） |
| B 旧域审计（Bearing1_5，52 快照，audit_only） | 同上 | 724.27 → 780.06（+7.70%，lr=0.0003）/ 750.42（+3.61%，lr=0.001） | 两候选均 **REJECT**（旧域退化） |
| B 独立设备门控（Bearing2_5，339 快照，gate_only） | 同上 | 866.07 → **851.90（−1.64%）** / 858.39（−0.89%） | lr=0.0003 **PASS**；lr=0.001 **DEFER**（<1%），但仅单设备、不足以晋升（见 §6.3 决策记录） |
| B 锁定轴承 Bearing3_5 | — | **从未读取、未评估** | 不属于本实验授权范围 |
| C 发动机（循环 RUL） | 官方 checkpoint 原样 vs 接续 1 epoch；fit=public/train，评估=8 个整机事件 | 8 事件汇总 RMSE 51.57 → 51.31（lr=0.0002，**−0.49%**）/ 51.45（lr=0.0006，−0.23%）；同候选包内 validation 52.87 → 51.85（−1.94%） | lr=0.0002 高估率 **+2.65pp>2pp → REGRESSED**；lr=0.0006 **NO_MATERIAL_CHANGE**。包内 validation 收益未迁移到新整机 |
| C 最差事件/整机 | 同上 | 最差事件 D8：+0.90%（lr=0.0002）/+1.07%（lr=0.0006），高估率 +2.17pp/+1.62pp；逐事件最差整机见 §6.2；34/33 台整机 RMSE 恶化>1%，最差 FD002_u253 +8.30% | 事件级 D2–D6 小幅改善，D1/D7/D8 恶化且高估风险普遍上升 |
| C 旧域审计（FD001 86–100，15 台） | 同上 | 52.58 → 53.21（+1.21%）/ 52.58（+0.01%） | lr=0.0002 **REGRESSED**；lr=0.0006 **NO_MATERIAL_CHANGE** |
| C 门控（FD003 86–100，15 台） | 同上 | 73.58 → 74.86（+1.74%）/ 73.71（+0.17%） | lr=0.0002 **REGRESSED**；lr=0.0006 **NO_MATERIAL_CHANGE** |
| C 锁定 test/RUL_FD00x | — | **从未读取、未评估**（F08 守卫） | 不属于本实验授权范围 |

**最终决策（已写入各 run 的 `result.json.final_decision` 与 `evidence/final_decision.json`）**：

- **B：KEEP_ORIGINAL，不晋升任何候选，不做 3-epoch 追加。** 理由：lr=0.0003 有高估风险旗标；
  lr=0.001 虽在包内 validation 改善，但独立门控改善仅来自单台薄设备（Bearing2_5，339 快照），
  且旧域审计 Bearing1_5（52 快照薄设备）两候选均退化 → 证据不足 + 旧域退化。
  3-epoch 属事后追加的确认实验，需**新的预注册周期**，本轮不执行。
- **C：KEEP_ORIGINAL，不晋升任何候选。** 理由：包内 validation 改善（−1.94%/−0.87%）
  未迁移到未参与训练的整机事件（8 事件汇总 −0.49%/−0.23%）且高估率上升；
  审计/门控组无改善。**在线逐事件 FIT/REPLAY 未执行**（§8），不作为已达成项。

成本（psutil 20 ms 采样 worker 峰值 RSS；训练耗时区分 fit 与整段 train_run）：

- B：两候选 fit 合计 0.032s / train_run 合计 3.69s / worker 墙钟 4.63s / 峰值 63.3MB；
  全流程 32.9s（含 284 个快照重建 + 两个 raw 设备 391 个快照特征提取）。
- C：两候选 fit 合计 0.406s / train_run 合计 25.88s / worker 墙钟 26.91s / 峰值 244.3MB；
  全流程 94.1s。

## 1. 事实核对（先核对，后发现两处任务书与实物不一致）

核验产物：各 run 的 `evidence/inputs.json`、`evidence/data_facts.json`、
`evidence/feature_equivalence.json`、`evidence/converter_equivalence.json`、
`evidence/role_partition.json`；开发期总表
`outputs/experiments/d2-training/_factcheck/package_data_facts.json`。

1. **B 包实际是 RUL 回归（分钟），不是三分类**。任务书初稿写"轴承正常/早期退化/严重退化
   3 类，24 隐单元"，但 `cpu-b-rul-20261110-v1` 的 `TASK.md`/`baseline-info.json`/`training.json`
   明确为 `task=regression, target_unit=minutes`、34 维输入（双通道×17 特征）、24 隐单元、
   1 个线性输出、865 参数。**本实验按实际包执行回归对照，不伪造三分类标签**。
2. **B 包公开数据按整根轴承隔离**：`public/train.jsonl`=7032 行/9 根
   （Bearing1_1/1_2/1_3、2_1/2_2/2_3、3_1/3_2/3_3），
   `public/validation.jsonl`=1679 行/3 根（1_4/2_4/3_4），设备集合不相交；
   `Bearing1_5`/`Bearing2_5`/`Bearing3_5` 均不在包内公开数据中。
3. **B 包标签公式可逐行验证**：所有公开行
   `answer == (该轴承最后快照序号 − 当前快照序号) × 1 分钟`，train/validation 均通过
   （`label_definition_verified=true`）。
4. **C 包公开数据按整机隔离**：train=113089 行（FD001 1–70、FD002 1–182、FD003 1–70、
   FD004 1–174），validation=23049 行（FD001 71–85、FD002 183–221、FD003 71–85、
   FD004 175–211），整机集合不相交。
5. **8 个事件/审计/门控整机来自原始 C-MAPSS train 文件中未随包分发的整机**：
   D1–D4=FD002 222–260、D5–D8=FD004 212–249、审计=FD001 86–100、门控=FD003 86–100。
   原始 train 709 台 = 包内公开 602 台 + 8 事件 77 台 + 审计 15 台 + 门控 15 台，
   无重叠、无缺口（`evidence/role_partition.json` verified=true）。
6. **F08 守卫**：官方 `test_FD00x.txt` 与 `RUL_FD00x.txt` 从未读取
   （run 记录的 `read_raw_paths` 只含 `train_FD00x.txt`），RUL 标签只由完整 train 轨迹的
   `last_cycle − cycle` 得到，绝不由 test 截断末尾反推失效终点。
7. **锁定轴承**：`Bearing3_5` 从不构造路径、不读取；模块与单测对"读取锁定轴承"显式抛错
   （`tests/unit/test_task_training.py`；`evidence/inputs.json.locked_bearing.accessed=false`）。

官方身份核验（ZIP/成员/checkpoint/training.json/source sha，全部与
`configs/m0/manifest.v1.json` 一致）：

| 包 | ZIP sha256 | checkpoint sha256 | 公开 train/validation |
| --- | --- | --- | --- |
| cpu-b-rul-20261110-v1 | `68db6a72…69d68` | `c7d819fc…314b4` | 7032 / 1679 行 |
| cpu-c-guide-20261110-v1 | `6cb8784e…4211f` | `98ec6e30…bc4e` | 113089 / 23049 行 |

## 2. 标签来源（B-RUL provenance：保守登记为 draft）

官方 B 包自身 `baseline-info.json` 声明 `label_status=approved`，目标是
「由官方完整 run-to-failure 记录确定性换算的 RUL 分钟数」。**本工程不据此声称委员会已批准**，
运行级 provenance 保守登记为 `draft`，正式准入由平台负责。canonical run 中记录的
`evidence/label_provenance.json` 内容为：

```json
{
  "status": "draft",
  "method": "deterministic RUL regression target computed from published complete run-to-failure records: RUL_minutes = (last snapshot index - current snapshot index) * 1 minute; the last observed snapshot is 0. Not a health/degradation class label.",
  "target_origin": "remaining_time_from_lifecycle",
  "target_unit": "minutes",
  "source_artifact": "cpu-b-rul-20261110-v1/baseline-info.json (label_status=approved) + TASK.md",
  "package_declared_label_status": "approved",
  "committee_approval_claimed": false,
  "disclaimer": "官方包 baseline-info 声明 label_status=approved，本工程不据此声称委员会已批准；A 包阶段角色标签仍 pending_official，正式准入由平台负责",
  "scope": "B-RUL regression target only; A-package stage/health label remains pending_official",
  "verified_from_data": true,
  "verification": "public train/validation answers equal (max_snapshot_index - snapshot) exactly"
}
```

- provenance JSON 通过训练作业 `--label-provenance` 语义显式传入（`train_job.label_provenance`）；
  注意官方 B **回归** trainer 会接收该文件但不把它写进 `training.json`（仅历史 B 分类 profile
  校验并落盘），因此本工程以 run 级 `evidence/label_provenance.json` + `train_job` 为权威证据，
  并在 `continuation_checks.label_provenance_passed_to_trainer` 中记录。
- A 包阶段/健康标签仍为 `pending_official`；本实验没有把 RUL 自动转换成任何"正常/早期退化/
  严重退化"官方健康标签。

## 3. 特征与标签重建等价核验（解锁 raw_conversion）

`configs/m0/manifest.v1.json` 对 B 标注 `raw_conversion: blocked_until_feature_equivalence_verified`。
本任务先用**包内公开行**逐位反解并核验了 34 维 B 特征实现（双通道各 17 维）：

- 时域：`rms/peak/peak_to_peak/mean_abs/kurtosis/skewness/crest_factor/shape_factor/
  impulse_factor/margin_factor`（对原始信号）；
- 频域（对**去均值**信号 `x−mean(x)` 的 rfft，N=32768，fs=25.6kHz）：
  `dominant_freq`、`spectral_centroid = Σ(f·|X|²)/Σ|X|²`、
  `spectral_rms = sqrt(mean((|X|/N)²))`、
  `spectral_kurtosis = E[(P−E[P])⁴]/(E[(P−E[P])²])²`（P=|X|²）、
  `band1=(0,2k)`、`band2=[2k,6k)`、`band3=[6k,min(12.8k,fs/2)]` 的 `Σ|X|²/N²`；
- 核验：Bearing1_1（123 快照）+ Bearing1_4（122 快照）全部 284 快照 × 2 通道 × 17 特征
  = 9656 值，**最大相对误差 1.15e-13**；因此 Bearing1_5/2_5 的 raw 特征重建可视为与官方
  转换器等价（`evidence/feature_equivalence.json` verified=true）。

C 的转换核验更直接：把包内 **136138 行公开数据全部** 用原始 `train_FD00x.txt` 重建
（settings=第 3–5 列、sensors=第 6–26 列、`RUL=last_cycle−cycle`），
**136138/136138 行逐一相同**（id/数值/answer 全等，
`evidence/converter_equivalence.json` verified=true）。

## 4. 数据角色与隔离（与 m0 冻结计划一致）

| 角色 | B 轴承（分钟） | C 发动机（循环） |
| --- | --- | --- |
| init_fit（唯一拟合来源） | `public/train.jsonl`（9 根整轴承） | `public/train.jsonl`（602 台整机） |
| init_valid（独立评估） | `public/validation.jsonl`（1_4/2_4/3_4） | `public/validation.jsonl`（62 台整机） |
| dev 事件（独立整机） | 无（m0 simulation.B 无 dev 事件） | D1–D8：FD002 222–260、FD004 212–249 |
| old_domain_audit | **Bearing1_5（52 快照，audit_only，永不拟合）** | **FD001 86–100（15 台，audit_only，永不拟合）** |
| candidate_gate | **Bearing2_5（339 快照，gate_only，永不拟合）** | **FD003 86–100（15 台，gate_only，永不拟合）** |
| locked_final | **Bearing3_5（未读取）** | **官方 test 707 台 + RUL_FD00x（未读取）** |

续训只使用 `public/train.jsonl`；validation、8 事件、审计、门控样本都不进入任何拟合。
两臂共享同一初始制品（官方 checkpoint，SHA-256 前后不变）。

## 5. 实验设计

- 臂：`baseline_official`（官方 checkpoint 原样，不更新）+ 每任务两个小预算候选
  （B：lr=0.0003 / 0.001；C：lr=0.0002 / 0.0006；沿用 D0-3 已登记档位，1 epoch，
  batch_size 沿用包内 128/256，保留 Adam 一/二阶矩、初始化标准化、目标缩放、seed=42）。
- 流程：先写协议（注册臂/预算/角色/阈值/口径，训练前落盘）→ 核验包与数据 → 重建特征 →
  构造**不含 answer 的预测请求** → 逐臂 worker 预测并落封存文件（id+outputs）→
  全部臂封存后，才用标签做 paired 评分（worker `paired` 模式，逐样本 id 对齐、封存文件
  sha256 先验后读）→ 逐设备/逐事件指标与判定 → 证据落盘。
- 指标（`configs/data_protocol.json` evaluation.rul 口径）：RMSE（主）、MAE、
  `e=预测−真实`、`overestimate_rate=#(e>0)/N`、`overestimate_p95=所有样本 max(e,0) 的 95 分位`；
  B 单位分钟、C 单位循环。分组：B 逐轴承 + 工况；C 逐事件 + 逐整机 + 逐 FD 子集。
- 判定：D0-3 已登记回归规则原样复用（见文首），另对 B 附「D0-3 兼容口径」
  （D0-3 的 B 规则没有高估风险旗标，仅 C 有），两种判定都写进证据，避免事后换口径。

## 6. 结果（canonical runs）

### 6.0 canonical run 与 protocol

| 任务 | run id | protocol sha256 | checks |
| --- | --- | --- | --- |
| B | `outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/` | `de043e02ce6e4ef7580cceb22006ad9786699d6a87d26c41b67c0764b791ef22` | 20 项全 true |
| C | `outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/` | `bdb9c54ee6f408cfe064e48fc8d3c535f443cf88127d638b26ff1380bd38e1fd` | 20 项全 true |

每个 run 含：`protocol-*.json`（训练前写入的 config/阈值/角色快照）、`result.json`、
`comparison.json`、`checks.json`、`evidence/`（包核验、data facts、feature/converter 等价、
train/predict/paired 报告与 worker 日志、封存文件哈希、`final_decision.json`）、
`artifacts/model/lr*/{checkpoint.npz,training.json,history.jsonl}`、
`artifacts/predictions/`（含 `*.sealed.jsonl` 封存预测与逐集合封存文件）。

### 6.1 B 轴承 baseline vs 候选（配对表）

`init_valid`（public/validation，3 台独立设备，1679 快照；基线指标与包内
`training.json` 的 validation_after 完全一致：RMSE 681.1598326043112、MAE 563.1058414514887）：

| 候选 | RMSE | ΔRMSE | 高估率 | 高估率 Δ | 正误差 P95 | P95 Δ | 判定（预注册） | D0-3 兼容判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 681.160 | — | 32.40% | — | 520.65 | — | — | — |
| lr=0.0003 | 651.627 | **−4.34%** | 34.60% | +2.20pp | 552.45 | +6.11% | **REGRESSED**（高估风险） | IMPROVED |
| lr=0.001 | 664.649 | **−2.42%** | 33.95% | +1.55pp | 541.46 | +3.99% | **IMPROVED** | IMPROVED |

逐设备 RMSE（括号内 Δ%）：

| 设备 | n | baseline | lr=0.0003 | lr=0.001 |
| --- | --- | --- | --- | --- |
| Bearing1_4 | 122（<200 证据不足） | 241.98 | 274.40 (+13.40%) | 261.72 (+8.16%) |
| Bearing2_4 | 42（<200 证据不足） | 390.82 | 358.71 (−8.22%) | 380.01 (−2.77%) |
| Bearing3_4 | 1515 | 710.81 | 678.93 (−4.48%) | 692.86 (−2.53%) |

### 6.2 C 发动机 baseline vs 候选（配对表）

`init_valid`（23049 行/62 台；基线指标与包内 training.json 完全一致：RMSE 52.86857256611151）：

| 候选 | RMSE | ΔRMSE | 高估率 Δ | P95 Δ |
| --- | --- | --- | --- | --- |
| baseline | 52.869 | — | — | — |
| lr=0.0002 | 51.845 | **−1.94%** | −0.37pp | −3.07% |
| lr=0.0006 | 52.410 | −0.87% | +0.90pp | +0.46% |

8 个整机事件（两臂均未见过这些整机；事件整机互不重叠）：
ΔRMSE%（lr=0.0002 / lr=0.0006）与高估率 Δpp：

| 事件 | 子集 | 台数 | 行数 | ΔRMSE% | Δ高估pp |
| --- | --- | --- | --- | --- | --- |
| D1 | FD002 | 10 | 1873 | +0.78 / +0.84 | +3.52 / +2.56 |
| D2 | FD002 | 10 | 2090 | **−3.06 / −2.36** | +3.68 / +2.49 |
| D3 | FD002 | 10 | 2161 | **−1.87 / −1.21** | +2.92 / +1.57 |
| D4 | FD002 | 9 | 2020 | **−1.40 / −0.92** | +1.44 / +1.63 |
| D5 | FD004 | 10 | 2261 | **−1.51 / −1.31** | +3.23 / +1.81 |
| D6 | FD004 | 10 | 2619 | +0.00 / +0.08 | +2.37 / +1.57 |
| D7 | FD004 | 9 | 2106 | +0.76 / +0.73 | +1.99 / +1.09 |
| D8（最差） | FD004 | 9 | 2164 | +0.90 / +1.07 | +2.17 / +1.62 |

逐整机最差（每个事件内 RMSE 恶化最大的整机；下表为 lr=0.0002，lr=0.0006 的最差整机与中位趋势一致；
完整逐整机表见 `result.json.eval_sets.dev_D*/arms/*/groups.unit`）：

| 事件 | 整机数 | 最差整机（lr=0.0002） | ΔRMSE% | 该事件整机中位 ΔRMSE% |
| --- | --- | --- | --- | --- |
| D1 | 10 | FD002_u224 | +6.59 | +3.42 |
| D2 | 10 | FD002_u234 | +3.71 | −3.42 |
| D3 | 10 | FD002_u244 | +6.02 | −3.58 |
| D4 | 9 | FD002_u253 | +8.30 | +2.32 |
| D5 | 10 | FD004_u214 | +6.13 | −0.05 |
| D6 | 10 | FD004_u222 | +4.00 | +2.04 |
| D7 | 9 | FD004_u240 | +4.17 | +0.89 |
| D8 | 9 | FD004_u245 | +4.98 | +1.76 |

汇总（8 事件 pooled，17294 行/49 台）：baseline RMSE 51.566；
lr=0.0002 → 51.314（−0.49%，高估率 **+2.65pp**，P95 +3.34%）→ 预注册判定 **REGRESSED**；
lr=0.0006 → 51.445（−0.23%，高估率 +1.78pp，P95 +2.96%）→ **NO_MATERIAL_CHANGE**。
逐 FD 子集：FD002 −1.51% / −1.01%；FD004 +0.18% / +0.27%。
整机层面：34 台（lr=0.0002）/33 台（lr=0.0006）RMSE 恶化 >1%，最差 `FD002_u253` +8.30%。

### 6.3 旧域审计（audit_only）与独立门控（gate_only）分表

B（单位分钟）：

| 角色 | 设备 | 快照数 | baseline RMSE | lr=0.0003 | 判定 | lr=0.001 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| audit_only | **Bearing1_5** | 52（薄设备） | 724.27 | 780.06 (+7.70%) | **REJECT**（旧域退化） | 750.42 (+3.61%) | **REJECT**（旧域退化） |
| gate_only | **Bearing2_5** | 339 | 866.07 | 851.90 (−1.64%, 高估率 −1.77pp) | **PASS**（单设备，不足以晋升） | 858.39 (−0.89%) | **DEFER** |
| locked_final | **Bearing3_5** | — | — | **未读取** | — | **未读取** | — |

C（单位循环）：

| 角色 | 整机 | 行数/台数 | baseline RMSE | lr=0.0002 | 判定 | lr=0.0006 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| audit_only | FD001 86–100 | 3291 行/15 台 | 52.575 | 53.212 (+1.21%，高估率 −7.38pp) | **REGRESSED** | 52.578 (+0.01%) | NO_MATERIAL_CHANGE |
| gate_only | FD003 86–100 | 3636 行/15 台 | 73.581 | 74.862 (+1.74%，高估率 −7.10pp) | **REGRESSED** | 73.707 (+0.17%) | NO_MATERIAL_CHANGE |
| locked_final | 官方 test 707 台 | — | — | **未读取** | — | **未读取** | — |

### 6.4 明确决策记录（本轮不晋升）

`result.json.final_decision` / `evidence/final_decision.json` 已落盘：

- **B**：`decision=KEEP_ORIGINAL`，`promotion=none`；
  `extension_3_epoch.executed=false`，理由「3-epoch 属事后追加的确认实验，需新预注册周期；
  本轮旧域退化 + 单设备门控构成证据不足，不执行追加」。
- **C**：`decision=KEEP_ORIGINAL`，`promotion=none`；
  `online_fit_replay_executed=false`（见 §8）。

## 7. 与 D0-3 已验收结果的一致性（回归证据）

新 run 的 baseline 臂与 D0-3 参考完全一致（同一官方 checkpoint、同一 validation）：

- B baseline RMSE 681.1598326043112 / MAE 563.1058414514887（与包内 training.json
  差值 1.1e-13）；候选 lr=0.0003 RMSE 651.6266612496216、lr=0.001 RMSE 664.6490427480561
  （与 D0-3 相同）。
- C baseline RMSE 52.86857256611151；候选 lr=0.0002 RMSE 51.84507364127954、
  lr=0.0006 RMSE 52.41002615889088（均与 D0-3 相同）。
- 差异只来自本任务新增证据：C 的 8 事件/审计/门控逐组评估、B 的 raw 独立设备
  1_5/2_5 评估、psutil 资源实测与显式标签来源登记；训练行为/阈值/切分与 D0-3 相同
  （本轮按 lead 决策只把 provenance 登记从 approved 改为 draft，模型与训练行为未改）。

## 8. 可复用的 8 事件构造与封存产物（供下一预注册周期的在线流使用）

本节只说明**产物可复用**，不表示在线闭环已执行。

可复用产物（canonical C run 与 `src/zhixun_engine/tasks/engine_rul/training.py`）：

1. **事件整机构造**：`SIMULATED_EVENTS`（D1–D8 的 subset/unit 范围）+
   `records_from_raw()` / `build_event_records()` 可按整机生成官方 schema 记录
   （settings 3 + sensors 21、`RUL=last_cycle−cycle`）；事件/审计/门控与包内公开整机的
   完整划分由 `verify_role_partition()` 证明（709 台无重叠无缺口）。
2. **raw 转换核验**：`converter_equivalence_report()` 重建包内 136138 行逐位一致；
   新环境复跑同一函数即可重新确认等价性，失败则阻断事件/审计/门控评估。
3. **封存预测与逐整机指标**：`evidence/events/D*.jsonl`、`artifacts/predictions/*.sealed.jsonl`、
   `artifacts/sealed_sets/*`、`result.json.eval_sets.dev_D*/arms/*/groups.unit` 可直接作为
   下一周期在线流的事件输入清单、初始制品对照与逐整机指标基线。
4. **守卫与顺序约束**：标签只能由完整 train 轨迹得到；官方 test/RUL 真值不读取（F08）；
   事件按整机分组、互不重叠；先封存后评分。在线流只需在其上增加
   「逐事件到达 → 预测封存 → 标签开放 → 评分 → 满足 fit_eligible 后进入后续 FIT/REPLAY」
   的顺序控制与账本，属 T2 可恢复状态机范围。

**明确声明：在线 FIT/REPLAY 顺序本轮未执行，不作为已达成项。**
本任务只完成静态配对对照；C 的 `result.json.scope.online_fit_replay_executed=false`、
`checks.online_fit_replay_not_claimed=true`。在线闭环需 T2 完成状态机后按新预注册周期执行。

## 9. 失败与拒绝证据（全部保留，不删不覆盖）

### 9.1 开发期失败 run（FAILED，保留失败证据）

| run id | 任务 | 原因 |
| --- | --- | --- |
| `d2-training-bearing-20261111T195853Z-5cb15763` | B | 包核验逻辑 bug（held-out 集合比较写错），已修复 |
| `d2-training-bearing-20261111T195901Z-7a590f98` | B | 结果表缺少 `overestimate_rate_pp` 字段（B 组表无风险列），已修复 |
| `d2-training-bearing-20261111T195945Z-230920ec` | B | 续训验收把官方 B 回归 trainer 不落盘的 provenance 字段误判为失败，改为登记运行级证据 |
| `d2-training-engine-20261111T200151Z-fdded4ad` | C | 事件整机重叠检查未带子集前缀（FD002/FD004 同号整机误报），已修复 |

### 9.2 旧 PASS 版本（`SUPERSEDED_RETAINED`，保留不覆盖）

| run id | 任务 | 状态 | 说明 |
| --- | --- | --- | --- |
| `d2-training-bearing-20261111T200037Z-ec94da09` | B | SUPERSEDED_RETAINED | 早期 PASS；缺计时字段/D0-3 兼容判定/checks.json |
| `d2-training-bearing-20261111T200556Z-6278a1e4` | B | SUPERSEDED_RETAINED | 早期 PASS；provenance 尚未改 draft |
| `d2-training-bearing-20261111T201043Z-80d0b402` | B | SUPERSEDED_RETAINED | provenance=approved、无 final_decision；被本轮 canonical 取代 |
| `d2-training-engine-20261111T200353Z-44aa1f12` | C | SUPERSEDED_RETAINED | 早期 PASS；缺计时字段 |
| `d2-training-engine-20261111T200634Z-8ad72e23` | C | SUPERSEDED_RETAINED | 早期 PASS；缺 final_decision/scope |
| `d2-training-engine-20261111T201116Z-66cb8c08` | C | SUPERSEDED_RETAINED | 早期 PASS；缺 final_decision/scope；被本轮 canonical 取代 |

### 9.3 拒绝证据

- `Bearing3_5` 锁定：模块对读取该轴承显式抛错（单测覆盖）；
  run 证据 `evidence/inputs.json.locked_bearing.accessed=false`。
- 官方 C-MAPSS test/RUL 真值文件未读取（`checks.locked_test_split_and_rul_truth_not_read=true`）。
- `dev_events_all` 与逐事件指标一致性校验、requests 不含 answer
  （`checks.no_answers_in_requests=true`）、封存文件 sha256 先验后读
  （`checks.sealed_digest_verification=true`）均在校验内。
- 原始 CSV 特征核验前不得做 raw 设备评估——本 run 已通过核验
  （`evidence/feature_equivalence.json`）；若核验失败脚本会写 blocked 证据并跳过 1_5/2_5。
- 本轮判定为「证据不足/未通过」：无候选达到可推广改善，未晋升任何候选（§6.4）。

## 10. 复现命令

```powershell
# 0) 本地路径环境（脚本只读 env/参数，不写死本机路径）
. D:\zhixun-engine\logs\set_env.ps1

# 1) B 轴承：官方 checkpoint 原样 vs 接续 1 epoch
#    fit=public/train；评估=validation(1_4/2_4/3_4) + 审计 Bearing1_5 + 门控 Bearing2_5
#    （raw 特征等价核验通过才评估 1_5/2_5；Bearing3_5 不读取）
.\.venv\Scripts\python.exe scripts\run_bearing_continuation.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT" `
  --learning-rates "0.0003,0.001" --raw-device-eval auto

# 2) C 发动机：官方 checkpoint 原样 vs 接续 1 epoch
#    fit=public/train；评估=validation + 8 个整机事件 + 审计 FD001 86-100 + 门控 FD003 86-100
#    （官方 test/RUL 真值不读取）
.\.venv\Scripts\python.exe scripts\run_engine_continuation.py `
  --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT" `
  --learning-rates "0.0002,0.0006"

# 3) 单测：tests/unit/test_task_training.py（23 项合成小样本，不依赖原始数据）
.\.venv\Scripts\python.exe -m unittest tests.unit.test_task_training -q

# 4) 结果复核：每个 run 的 protocol-*.json / result.json / comparison.json / checks.json /
#    evidence/（含 final_decision.json）与 artifacts/model/lr*/training.json
```

`--run-id` 可指定 run 名；不指定时自动生成 `d2-training-<task>-<UTC>-<nonce>`；
输出目录已存在时脚本拒绝覆盖（新实验新 ID，不覆盖既有已验收运行）。

## 11. 本地已验证 vs 需平台复验

本地已验证（A_SIMULATED）：

- 官方包身份/哈希、源码/配置/checkpoint 摘要校验；
- B 34 维特征重建（284 快照/9656 值，1.15e-13）与 C 转换（136138 行全等）；
- 设备/整机隔离、标签公式、旧域/门控/锁定角色划分；
- 官方 checkpoint 原样评估与续训 1 epoch 的封存-评分配对对照、逐设备/逐事件/逐整机指标、
  psutil 峰值内存与耗时；
- 1_5/2_5 raw 设备与 8 事件/审计/门控评估均在本地完成并带哈希；
- B-RUL provenance 运行级登记为 draft（含免责声明），训练行为与 D0-3 相同。

需平台复验 / 仍待核实：

- 官方评分脚本与指标（Q07）未发布，本地 RMSE/MAE/高估率/P95 口径为自定且标注
  `not_official_rule=true`；**不得外推为 B_OFFICIAL**；
- 官方 B 包阶段标签解释（A 包阶段标签仍 `pending_official`）、SDK 批次/提交/标签契约
  （Q01/Q02）与正式准入由平台负责；
- 隐藏 B 官方数据与 test 引擎名单不在本地，"绝对泛化成绩"不能由本实验外推；
- 在线逐事件 FIT/REPLAY 闭环未执行（本轮仅静态配对），需 T2 状态机 + 新预注册周期；
- 续训候选若要在平台使用，需按官方 PyTRiO/Harness 路径重新跑并做平台侧封存与评分。

## 12. 产物索引

| 路径 | 内容 |
| --- | --- |
| `scripts/run_bearing_continuation.py` | B 复现入口（包核验→特征等价→封存→配对→判定→决策记录） |
| `scripts/run_engine_continuation.py` | C 复现入口（转换等价→8 事件/审计/门控→配对→判定→决策记录） |
| `src/zhixun_engine/tasks/bearing/training.py` | B 训练适配：设备隔离、标签来源(draft)、官方续训作业、指标/判定 |
| `src/zhixun_engine/tasks/engine_rul/training.py` | C 训练适配：整机分组、8 事件、转换核验、指标/判定 |
| `tests/unit/test_task_training.py` | 23 项合成单测（特征公式/指标/判定/隔离/封存对齐/续训检查） |
| `outputs/experiments/d2-training/<run>/` | protocol、result.json、comparison.json、checks.json、evidence/、artifacts/ |
| `outputs/experiments/d2-training/_factcheck/package_data_facts.json` | 开发期包与数据事实核对（含 D0-3 参考摘要） |

canonical run：

- B：`outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/`
- C：`outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/`
