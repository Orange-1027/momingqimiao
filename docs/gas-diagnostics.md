# 气体逐批漂移归因诊断（T8 / batch5→batch6 验收，A_SIMULATED）

> **证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES。**
> 本诊断只读 r2 已封存预测（`outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/`）
> 与 A 包原始数据（只读），复算 batch5(batch5)/batch6 的漂移归因**事实**。
> batch5/6 属已观察开发流，**不是独立泛化证据**；诊断不训练、不晋升、不改门控实现、不写云端、不读 batch9/10。

## 1. 交付范围

| 文件 | 作用 |
|---|---|
| `configs/diagnostics/gas_reference.json` | **冻结参照 v1**（`ref_id=gas-ref-initfit-r1`）：等频分箱边界、平滑 epsilon、零假设校准阈值、质量/性能预注册规则、ref_hash + sha256。运行期只读；变更必须新建 ref_id 并写 `superseded_ref_id` |
| `src/zhixun_engine/learning/reference.py` | 任务无关：等频分箱、空箱平滑、JS/PSI 散度的零假设阈值校准、参照序列化/校验（ref_hash/sha256）、ref_id 版本块 |
| `src/zhixun_engine/learning/drift.py` | 任务无关：输入通道 JS（默认）/PSI（对照）、族级判定、类条件剖面、稳定证据 ID、`drift_evidence` 组装 |
| `src/zhixun_engine/tasks/gas/diagnostics.py` | 气体专用编排：两阶段 .dat 读取（先特征后标签）、质量通道、输入通道、性能通道、类别构成/错分来源、归因事实、`diagnosis.json`/证据注册表、契约自检 |
| `scripts/run_gas_batch56_diagnosis.py` | 验收运行入口（冻结参照→复算→诊断→负向用例→checks→产物） |
| `tests/unit/test_gas_diagnostics.py` | 合成夹具 19 项（SYNTHETIC_ONLY，不依赖原始数据） |
| `outputs/experiments/d2-diagnosis/<run-id>/` | 验收证据（见第 6 节） |
| `docs/gas-diagnostics.md` | 本文件 |

验收运行（两次，互相校验）：

- `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062703Z-bfd7c96f/` —— **首次运行**，冻结参照 + 30/30 checks PASS，wall 22.9s；
- `outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/` —— **复跑校验**，`reference_reproducible_from_data` PASS + 31/31 checks PASS，wall 18.0s；两次运行的 31 个证据 ID 与内容逐字节一致。

## 2. 算法（按手册第七部分 7.1/7.2.1/7.2.2 与气体 6.1.4，经 Lead 核对）

### 2.1 三通道分离（7.1）

| 通道 | 计算 | 失败/不足时 |
|---|---|---|
| 质量通道 `quality` | 字段/单位/缺失/异常/重复/行键，11 项显式检查（q01–q11） | 只标记（`PASS/WARN/FAIL` + `flags`），**不触发训练**，不因漂移判质量失败 |
| 输入通道 `input` | 冻结参照分箱下的 JS（默认）/PSI（对照），与性能通道分开记录 | `NOT_COMPUTABLE` + `INSUFFICIENT_SUPPORT` |
| 性能通道 `performance` | 封存核验 + 标签获准释放后：固定六类指标、类别构成、错分来源、class4/class1 指标 | `INSUFFICIENT`，指标显式 `null`（协议 F09：不得按 0/1 补齐） |

质量通道的极值检查采用**批内远外栅栏** `Q1-12*IQR / Q3+12*IQR`：气体特征是多类别混合分布，类间差异远大于 IQR，用普通稳健 z 会把"类别构成"误判为质量问题（开发期合成批次上 30% 行被误标）。参照范围外比例 `clipped_rate` 只作漂移信号记录（INFO），不判质量失败。

### 2.2 漂移统计量（7.2.1）

- 拟合侧**等频分箱**：分位点 0,10,…,100%（`n_bins=10`），只保留内部边界 `(9, 128)`，值域外自动落首/末箱；边界全为有限浮点数，可逐位序列化。
- **JS 散度**为默认：自然对数（`log_base="e"`），固定箱 + 预注册平滑 `smoothing=1e-6`（空箱加 epsilon 后重新归一化）。不得与 log2 版本阈值混用。
- **PSI** 使用同一套箱，仅作对照（`cross_check="PSI"`），不改变主判定口径。
- KS：只在可比工况内解释；原始 `.dat` 无工况/温湿度列，本轮**不做**，仅登记 `ks_note`。ADWIN/CUSUM 需标定，MMD 默认关闭——本轮均不启用。

### 2.3 阈值：参照零假设校准，禁用"0.1/0.2 即漂移"

阈值**不是**通用经验数，而是在参照冻结时由参照自身的分箱概率校准得到，并随 `ref_id` 冻结：

1. 零假设：当前批 ≈ 从参照分箱概率 `p_ref` 独立抽样；
2. 对校准网格 `n ∈ {100,197,500,1000,2300}` 各做 `replicas=2000` 次多项分布模拟，得每特征阈值
   `threshold_f = quantile(1-alpha_feature)`（`alpha_feature=0.01`）；
3. 用**另一批独立模拟**统计"超过每特征阈值的特征数"分布，取 `K = quantile(1-alpha_family)`
   （`alpha_family=0.01`）作为族级命中数阈值，控制 128 个特征同时检测的多重比较；
4. 判定规则：`命中特征数 >= K → DRIFT`；`1 <= 命中数 < K → WATCH`；`0 → NO_DRIFT`。
   PSI 用同一流程另算一套阈值作交叉校验（`cross_check_agrees`）。

本冻结参照的校准结果（`calibration.per_n`）：

| n | K_JS | K_PSI | JS 阈值中位 | PSI 阈值中位 |
|--:|--:|--:|---:|---:|
| 100 | 5 | 5 | 0.05567 | 0.47699 |
| 197 | 5 | 5 | 0.027666 | 0.22703 |
| 500 | 5 | 5 | 0.010891 | 0.088052 |
| 1000 | 4 | 4 | 0.005408 | 0.043441 |
| 2300 | 5 | 5 | 0.002344 | 0.018785 |

当前批按"覆盖其样本量的最小校准网格 n"取阈值（`resolve_grid_n`）；`n < min_samples=100` 判 `NOT_COMPUTABLE`。

### 2.4 参照版本管理

- `ref_id=gas-ref-initfit-r1`，`ref_hash=sha256:3a51da75cd80c5f1398ef86ea24f48c2de780325fbed83153d51a88761170581`，
  payload `sha256=4e6613c2c628cf3820311af18ebc0d926a8661678c1e3c4a4925c0cb2156061c`，
  文件字节 `sha256=4d1a9d1cb685d8293b29b499275615e8961593fa39ed6ed501b791bcf4c02ed4`，`frozen_at=2026-11-12T06:27:04Z`。
- `ref_hash` 覆盖：分箱边界、平滑、缺失规则、方法参数、校准参数、参照身份；`sha256` 覆盖整个 payload（除自身）。
- 参照数据：`init_fit` = `gas.batch1+gas.batch2` 去掉 `old_domain_audit` 340 行留出 = **1349 行**，
  逐类 `1:203 2:345 3:146 4:111 5:481 6:63`；留出按 `gas.json holdout_rules` 用**同一实现**
  （`tasks/gas/dataset.compute_holdout`）复算，行数/逐类支持强校验。
- 运行期只读：每次运行用同一 `frozen_at` 重建参照并逐位比对 `sha256`（`reference_reproducible_from_data`）；
  运行前后配置文件 sha256 不变（`reference_config_frozen_unchanged`）。**告警后静默重置参照视为违规**；
  变更参照必须新建 ref_id 并写 `superseded_ref_id`（当前为 `null`）。
- `old_domain_audit` 行按协议 F02 不进入诊断参照。

### 2.5 稳定证据 ID

```
evidence_id = ev-<unit>-<kind-with-dots>-<sha256(canonical_payload)[:12]>
canonical_payload = {"kind","batch","support","value","reference_version","flags"}
```

- kind 三分：`quality/*`、`drift_input/*`、`perf/*`（另有 `attribution/*` 归因事实）；
- ID 中 `/` 写作 `.`（如 `quality/data_quality` → `ev-gas.batch5-quality.data_quality-85b3dfeb4d0e`）；
- `computed_at` **不进入** ID payload，重复运行/换时间戳 ID 逐字节稳定；
- 缺标签/支持不足时显式 `flags=[LABEL_UNAVAILABLE|INSUFFICIENT_SUPPORT|INCOMPLETE_CLASS_SUPPORT|…]`，不用 0/1 补齐。

本次两批共 **31 个证据 ID**（batch5 15 个、batch6 16 个，见附录 A），两次运行完全一致。

## 3. `diagnosis.json` 字段契约

顶层同时包含**原始契约键**与 **Lead 核对稿（message-3）键**，两组指向同一事实，避免下游二选一：

```
{
  "schema": "zxe-gas-diagnosis/1.0",
  "batch": {event_id, unit_id, arrival_order, model_sha256, reference_version, evidence_class,
            seal_id, feedback_status},
  "evidence_class": "A_SIMULATED",

  // —— 原始契约键 ——
  "data_quality": {status, checks[...11], missing_rate, duplicate_rows, outliers{...},
                   schema_ok, units_ok, clipped_rate, duplicate_rate, key_violations[],
                   n_rows, n_groups, n_features, notes[]},
  "input_drift": {status:"DRIFT|STABLE|INSUFFICIENT", status_detail:"NO_DRIFT|WATCH|DRIFT|NOT_COMPUTABLE",
                  method:"JS", reference_version, ref_hash, top_features[{feature_index,name,metric,value,
                  support,direction,psi,threshold,mean_shift_iqr}], aggregate{rule,score,topk_hits,k,
                  n_grid_used,alpha_feature,alpha_family,cross_check_*,js_median,js_max,psi_median,psi_max},
                  n_current, n_valid_rows, n_reference, missing_rate, cross_check{...}, ks_note, detail_ref:"input"},
  "performance": {status:"DEGRADED|STABLE|INSUFFICIENT", scored, metric_name, metric_policy_id,
                  value, delta, delta_basis, metrics{macro_f1, accuracy, balanced_accuracy,
                  incomplete_classes, confusion_matrix, ...}, class_mixture{true_share, pred_share},
                  misclassification[{true_class,pred_class,count,rate}],
                  class4_precision, class4_recall, class4_false_alarm_rate, class1_recall,
                  macro_f1, support,
                  support_share_c4, precision_c4, false_alarm_rate_c4,   // Lead 冻结三键
                  per_class{...}, support_total, support_c4, predicted_c4, tp_c4, support_c1, tp_c1,
                  n_errors, incomplete_support_reasons[], degraded_conditions_hit[],
                  e0_comparison{...}, thresholds{...}, note},
  "evidence_registry": {"<evidence_id>": {kind, batch, support, value, reference_version, flags}},
  "flags": ["LABEL_UNAVAILABLE"|"INSUFFICIENT_SUPPORT"|"INCOMPLETE_CLASS_SUPPORT"|
            "QUALITY_WARN"|"DATA_QUALITY_FAILED"|"SCORE_ONLY"|"DRIFT_BY_PSI_CROSSCHECK_ONLY"|...],
  "physical_hypotheses": [{"text","status":"UNVERIFIED_NO_DATA"|"SUPPORTED"}],

  // —— message-3 字段契约（同一批事实） ——
  "quality": <同上 data_quality>,
  "reference": {ref_id, ref_hash, ref_frozen_at, ref_roles[], ref_batches[], ref_n,
                bin_edges_sha256, method_params_sha256, superseded_ref_id},
  "input": {method:"JS", cross_check:"PSI", status(4值), original_status,
            per_feature[{feature_index,name,n_ref,n_cur,stat,stat_cross,threshold,threshold_cross,
                         status,status_cross,bin_counts_cur[],missing_rate_cur,mean_ref,mean_cur,
                         mean_shift_iqr,direction}],
            aggregate{...}, top_features[], ks_note},
  "support": {n_current, class_mix, condition_mix, condition_mix_note},
  "trigger_hint": {rule_id, conditions_hit[], code:"NO_HINT|MONITOR_ALERT|INSUFFICIENT", note},
  "computed_at": "...Z",
  "contract_problems": []   // 自检结果，必须为空
}
```

同名事实块（`data_quality`/`quality`、`input_drift`/`input`、`performance`）内容一致或互为投影；`input_drift.status` 是三值投影
（`DRIFT→DRIFT`、`WATCH/NO_DRIFT→STABLE`、`NOT_COMPUTABLE→INSUFFICIENT`），`input.status` 保留四值枚举。
未评分批次：`performance.metrics={}`、所有指标 `null`、`class_mixture.true_share=null`、`misclassification=[]`、
`flags` 含 `LABEL_UNAVAILABLE`，证据注册表只登记 `perf/unavailable`（`fabricated_metrics=false`）。

`drift_evidence.json`（每批一份，`learning/drift.py` 组装）：
`{evidence_id, task, batch_id, event_id, quality, reference, input, performance, support, trigger_hint, computed_at}`。

## 4. 冻结指标口径（Lead 要求，禁止把占比当精确率）

| 键 | 公式 | batch5 | batch6 |
|---|---|---|---|
| `support_share_c4` | `support_c4 / n` | 46/197 = **0.233502538071066**（23.35%） | 29/2300 = **0.012608695652173913**（1.26%） |
| `precision_c4` | `CM[4][4] / Σ_i CM[i][4]` | 42/44 = **0.9545454545454546**（95.45%） | 24/429 = **0.055944055944055944**（5.59%） |
| `false_alarm_rate_c4` | `(true≠4 且 pred=4) / (n - support_c4)` | 2/151 = **0.013245033112582781**（1.32%） | 405/2271 = **0.178335535006605**（17.83%） |
| `class4_precision` / `class4_false_alarm_rate` | 与 `precision_c4` / `false_alarm_rate_c4` 同值（兼容旧键） | 同上 | 同上 |
| `class4_recall` | `CM[4][4] / support_c4` | 42/46 = 0.9130434782608695 | 24/29 = 0.8275862068965517 |
| `class1_recall` | `CM[1][1] / support_c1` | 28/28 = 1.0 | 488/514 = 0.9494163424124513 |
| `macro_f1` | sklearn 固定六类 labels=1..6, macro, zero_division=0 | 0.8028376068376067 | 0.607089768160467 |
| `support` | n | 197 | 2300 |

405 = 399 条真值 class6（甲苯）误报 class4 + 6 条真值 class5（丙酮）误报 class4，已在
`performance.misclassification` 与 `perf/class4_error_confidence` 中显式列出。

## 5. batch5→batch6 验收结果

### 5.1 复算（只用 r2 封存预测 + 原始标签；封存特征 hash 逐位复核）

- 两批 E2 封存模型均为 `3065f554aa1ca7d67881dcd52ed9fb479ed1d04b2a6c19f0be2133cbd08c7bdf`（同一现役模型）；
  E0 均为 `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757`；
- 无标签读取的特征 `feature_hash`/`sample_set_hash` 与封存记录**逐位一致**（batch5 `454168e163ea…`、batch6 对应值），
  证明诊断用的特征就是当时封存的同一集合；
- 复算与 r2 `result.json` 记录逐位一致（n、macro-F1、accuracy、balanced-accuracy、混淆矩阵、class1/class4
  support/recall/precision、TP/预测支持数）——`recompute_gas_batch5_recorded_metrics_exact` /
  `recompute_gas_batch6_recorded_metrics_exact` PASS；
- 全部 18 个验收数字（上表 + 整数计数）在 `result.json.claims` 中逐位 MATCH。

### 5.2 诊断三通道

| 项 | batch5 (`gas.batch5`) | batch6 (`gas.batch6`) |
|---|---|---|
| arrival_order / event | 3 / `gas-mlp-dev-03` | 4 / `gas-mlp-dev-04` |
| 质量通道 | PASS（11/11；远外点行率 0.51%） | PASS（11/11；远外点行率 0.087%） |
| 输入通道 `input.status` | **DRIFT**（JS：128/128 特征超阈值，K=5，网格 n=197；JS 中位 0.1811、最大 0.4335；PSI 128/128 一致） | **DRIFT**（128/128，K=5，网格 n=2300；JS 中位 0.1145、最大 0.3678；PSI 128/128 一致） |
| 性能通道 `performance.status` | **STABLE**（precision_c4 0.9545、FAR 0.0132、class1_recall 1.0、macro-F1 0.8028 全部在预注册阈值内） | **DEGRADED**（`precision_c4_below` + `false_alarm_rate_c4_above` 命中） |
| `flags` | `INCOMPLETE_CLASS_SUPPORT`（batch5 无 class6，其 Recall 记不可判） | `[]` |
| `trigger_hint` | `NO_HINT` | `MONITOR_ALERT`（conditions: `precision_c4_below`, `false_alarm_rate_c4_above`） |
| 证据 ID | 15 | 16 |

关键分离事实：**两批相对冻结 init_fit 参照都是输入 DRIFT（气体跨月域漂移是常态），但性能通道独立判定**——
batch5 STABLE、batch6 DEGRADED（且只有 class4 精确率/误报率越阈，class4 recall 与 class1 recall 未越阈）。
输入变化与性能退化分开记录，不使用"输入漂移 ⇒ 性能退化"的自动推断。

### 5.3 归因事实（区分"类别构成变化"与"错分来源"）

**类别构成（batch6 真值/预测占比）**：batch5 无甲苯（class6 占比 0），batch6 甲苯真值占 **20.30%**（467/2300）、
乙醛真值占比降至 **1.26%**；batch6 预测 class6 占比仅 **0.30%**、预测 class4 占比 **18.65%**（真值 1.26%）。
即"甲苯真值出现 + 乙醛真值占比变小"是构成变化，而"大量甲苯被判成乙醛"是错分来源。

**类条件剖面（冻结参照分箱，当前批 vs 参照同类剖面 JS 中位）**：

| 真值类 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| batch6 JS 中位 | 0.2678 | 0.2129 | 0.2878 | 0.2246 | 0.2169 | **0.4484** |

batch6 甲苯（class6）样本的相对参照各类剖面 JS（中位）：
`class4 0.2836` < `class1 0.2868` < `class3 0.3113` < `class5 0.3390` < `class2 0.3736` < `class6 0.4484`；
**最近参照剖面 = class4（乙醛），同类 rank 仅第 6**。逐特征看，甲苯样本相对参照甲苯剖面偏移最大的特征，
其"偏移到参照乙醛剖面"的 JS 反而很小（例：f061 0.664 vs 0.159；f053 0.629 vs 0.168；f029 0.608 vs 0.167），
即甲苯的响应剖面整体移入参照乙醛区域。

**模型分数分布（E2 class4 概率按真值分组）**：真值 class6 均值 **0.4818 / 中位 0.5227**（p10 0.113、p90 0.620），
真值 class4 均值 0.5352 / 中位 0.5653，而 class1/2/3/5 均 < 0.07。甲苯与乙醛的 class4 概率分布几乎重叠。

**错分来源**：batch6 `true_class=6 → pred_class=4` **399 条**（占真值 class6 的 85.44%）；
另有 `6→1` 66 条、`2→1` 27 条、`2→3` 25 条。batch5 的 class4 漏报 4 条全部 → class1，其 class4 概率
均值 0.396（对照判对样本 0.777），即小批次下乙醛分类置信度偏低而非错源。

**跨批增量（batch5→batch6，同一冻结箱；不重定阈值）**：JS 中位 0.2066、最大 0.4497；PSI 中位 4.0556；
变化最大的特征为 f036/f043/f035/f041/f105/f033/f038/f044（JS 0.377–0.450），多为传感器组 33–45 与 101–110，
方向以**下降**为主（`shift_iqr` 约 −0.8…−1.2），f038/f046/f078 上升。

**物理解释**：`physical_hypotheses` 中传感器老化、温湿度、浓度配比三条均标 `UNVERIFIED_NO_DATA`
（原始 .dat 无温湿度/配比/设备维护元数据）；仅"batch6 甲苯类条件剖面偏移且更接近参照乙醛剖面"标 `SUPPORTED`
——它是**统计事实**，不是物理机制结论。

### 5.4 负向用例（checks 中落证）

| 用例 | 结果 |
|---|---|
| 缺标签（同特征、不给标签/预测） | 只做无标签诊断：`performance.status=INSUFFICIENT`、全部指标 `null`、`flags=[LABEL_UNAVAILABLE]`、契约自检为空；batch5、batch6 各一次 |
| n=50 < min_samples | `input.status=NOT_COMPUTABLE`、`input_drift.status=INSUFFICIENT`、`performance.status=INSUFFICIENT`、`flags` 含 `INSUFFICIENT_SUPPORT` |
| class4 支持=10 < 20（batch6 人为子集） | `performance.status=INSUFFICIENT`、`flags` 含 `INSUFFICIENT_SUPPORT`；已算数值保留但不作结论 |
| 输入/性能分离 | 缺标签 batch6：`input.status=DRIFT` 同时 `performance.status=INSUFFICIENT`、`macro_f1=null` |
| 质量通道不触发训练 | 质量检查失败只进 `DATA_QUALITY_FAILED` 标记；`trigger_hint` 只来自性能规则，输出不含训练/门控/晋升字段 |
| 数据边界 | 读取记录：batch1×1、batch2×1（参照）、batch5×2、batch6×2（特征+标签各一次）；封存核验另记决策记录各 1；**batch9/batch10 读取 0 次**，batch3/4/7/8 也未打开 |
| 零外呼 | `qwen_calls=0`、`cloud_writes=0` |

### 5.5 checks 与资源

- 首次运行 **30/30 PASS**；复跑 **31/31 PASS**（多出 `reference_config_verifies` 与 `reference_reproducible_from_data`）。
  全部 check id 见 `checks.json`；≥12 项要求已满足。
- 资源（首次运行）：wall **22.88 s**、CPU 21.83 s、峰值内存 **134.77 MB**（psutil `peak_wset`）、
  python 3.11.9、进程数 1；复跑 wall 17.96 s、峰值 136.61 MB。

## 6. 证据路径

```
configs/diagnostics/gas_reference.json                                  # 冻结参照 v1（只读）
src/zhixun_engine/learning/{__init__,reference,drift}.py                # 任务无关统计层
src/zhixun_engine/tasks/gas/diagnostics.py                              # 气体编排
scripts/run_gas_batch56_diagnosis.py                                    # 验收入口
tests/unit/test_gas_diagnostics.py                                      # 合成夹具（19 项）
docs/gas-diagnostics.md                                                 # 本文件

outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062703Z-bfd7c96f/   # 首次（冻结参照）
  result.json  checks.json  index.json  evidence_registry.json
  access_audit.json  resources.json  negative_checks.json
  diagnosis/gas.batch5/diagnosis.json
  diagnosis/gas.batch5/drift_evidence.json
  diagnosis/gas.batch6/diagnosis.json
  diagnosis/gas.batch6/drift_evidence.json
  attribution/gas.batch5_attribution.json
  attribution/gas.batch6_attribution.json
  attribution/batch5_to_batch6_pairwise.json
  recomputation/gas.batch5.json  recomputation/gas.batch6.json
  reference/gas_reference_snapshot.json  reference/reference_build_manifest.json

outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/   # 复跑校验（同一参照可复算）
```

`index.json` 供下游定位：`batches[].diagnosis_path / drift_evidence_path / attribution_path / evidence_ids / key_numbers`；
**index 内路径相对 run 目录**（`path_semantics="run_dir_relative"`），下游按 run-root 解析即可；
`result.json` 内 `paths` 与 `batches[].diagnosis_path` 为仓库相对路径（用途不同）。
T9 的 `harness/drift_explainer.load_t8_batches` 已按该语义读取，真实链 3 项测试通过。

## 7. 与下游接口

### 7.1 T9（Qwen 证据解释）

- 只读 `<run>/diagnosis/<unit>/diagnosis.json`、`<run>/evidence_registry.json`、`index.json`；
- 白名单聚合字段：`quality.*`（计数/比率）、`input.status/aggregate/top_features`、
  `performance.metrics/class_mixture/misclassification/class4_*/class1_recall/macro_f1/support/support_share_c4/precision_c4/false_alarm_rate_c4`、
  `flags`、`trigger_hint`、`physical_hypotheses`、`evidence_ids`；
- **不得**读取标签、逐样本特征/预测、原始 .dat；证据引用只能使用本 registry 中的 `evidence_id`；
- 与 T9 的对接约定已在实现期间经 `llm-platform` 确认：路径 `diagnosis/gas.batch{5,6}/diagnosis.json`、
  三键（`support_share_c4`/`precision_c4`/`false_alarm_rate_c4`）+ 兼容旧键、`ev-<unit>-<kind>-<hash12>` 规则、
  `misclassification` 显式给出 6→4。

### 7.2 T13（晋升后监测与回滚）

- 每批监测输入：`performance.status`、`performance.scored`、`support_c4`/`support_c1`、
  `support_share_c4`、`precision_c4`、`false_alarm_rate_c4`、`class1_recall`、`macro_f1`、`e0_comparison`、
  `trigger_hint.conditions_hit/code`、`input.status`、`flags`、`evidence_ids`；
- 缺标签/score_only：`performance.scored=false` 且性能指标为 `null`，监测只能记录不可判项，不伪造、不因缺标签回滚；
- 支持不足：`flags` 含 `INSUFFICIENT_SUPPORT`，按 DEFER 处理；
- 基准比较：`performance.e0_comparison` 给出同批 E0 封存对照（`delta_macro_f1`、`delta_class1_recall`），
  回滚判定仍由 T13 自己的预注册规则执行，本诊断不改变门控实现。

### 7.3 门控语义差异（必须随引用说明）

手册第七部分的 STAGE/REJECT/DEFER 与现行气体门控的 PASS/REJECT 不是同一套语义；本诊断**不修改**门控实现
（`configs/data_splits/gas_e0e2_mlp*.json`、`harness/*` 未改动），只输出事实与 `trigger_hint` 建议。

## 8. 复现命令（Windows PowerShell 5.1）

```powershell
# 1) 合成夹具（不依赖原始数据；19 项）
cd D:/zhixun-engine
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_diagnostics -v

# 2) 真实验收（含中文路径：用 UTF-8/Bypass 包装脚本 dot-source logs/set_env.ps1）
#    logs/run_t8.ps1 内容见下；首次运行创建并冻结 configs/diagnostics/gas_reference.json
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\zhixun-engine\logs\run_t8.ps1" `
    --build-reference --operator drift-attrib

# 3) 复跑校验（参照已存在时只校验不复写：reference_reproducible_from_data 必须 PASS）
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\zhixun-engine\logs\run_t8.ps1" `
    --operator drift-attrib
```

`logs/run_t8.ps1`（ASCII-only，可移植到任意本机；数据根由 `set_env.ps1` 注入）：

```powershell
$ErrorActionPreference = "Stop"
. "D:\zhixun-engine\logs\set_env.ps1"
Set-Location "D:\zhixun-engine"
$env:PYTHONUTF8 = "1"
& "D:\zhixun-engine\.venv\Scripts\python.exe" -X utf8 "D:\zhixun-engine\scripts\run_gas_batch56_diagnosis.py" @args
exit $LASTEXITCODE
```

参数：`--data-root`（默认 `ZHIXUN_DATA_ROOT`）、`--split-config`、`--reference-config`、
`--source-root`（r2 证据目录）、`--out-root`、`--run-id`、`--top-k`、`--calibration-replicas`、
`--build-reference`（仅当参照不存在时允许创建；存在时一律只校验）。退出码 0 = 全部 checks PASS。

## 9. 限制与未完成事项（DEFERRED）

1. **证据独立性**：batch5/6 已被 T1/T6 观察，属 DEV_REPLAY；本诊断不能作为泛化成绩，独立评价仍需 batch9/10（未读）或官方 B 流。
2. **参照零假设的近似**：零假设以参照自身分箱概率为真值，未额外计入参照概率估计误差（ref_n=1349、10 箱，影响相对漂移量级很小）；已在 `calibration.limitation` 登记。
3. **KS/ADWIN/CUSUM/MMD 未启用**：KS 需可比工况（数据无工况列）；ADWIN/CUSUM 需任务标定；MMD 默认关闭。本轮只做 JS+PSI。
4. **物理解释不可验证**：无温湿度/浓度配比/传感器维护元数据，`physical_hypotheses` 只有 1 条 `SUPPORTED` 的统计事实，其余 `UNVERIFIED_NO_DATA`。
5. **class4 支持不足场景**：batch6 class4 真值仅 29 条（≥20 但偏少），精确率/误报率估计方差较大；诊断已标注支持数，T13 监测应按支持数下限判 DEFER。
6. **probe 的质量状态**：`negative_checks.json` 中 n=50 / class4 子集探针的 `quality_status` 是人为子集副产物，仅用于负向路径，不作为数据质量结论。
7. **诊断不改门控**：`trigger_hint` 只是监测排查建议；STAGE/REJECT/DEFER 与 PASS/REJECT 语义差异见 7.3。
8. **未做**：训练/候选/晋升/回滚/云端写入（全部交给 T13 闭环），也不改 r2 任何文件。

## 附录 A：本批证据 ID（31 个，两次运行逐字节一致）

batch5（15）：

```
ev-gas.batch5-quality.data_quality-85b3dfeb4d0e        quality/data_quality
ev-gas.batch5-quality.schema_units-6904e814bf5d        quality/schema_units
ev-gas.batch5-drift_input.js-39697e574a01              drift_input/js
ev-gas.batch5-drift_input.psi_crosscheck-61451f458c54  drift_input/psi_crosscheck
ev-gas.batch5-drift_input.top_features-bc7576f337c9    drift_input/top_features
ev-gas.batch5-perf.macro_f1-4c419e4bbbe8               perf/macro_f1
ev-gas.batch5-perf.class4_metrics-ce1afce00534         perf/class4_metrics
ev-gas.batch5-perf.class1_metrics-1edb29e0de6d         perf/class1_metrics
ev-gas.batch5-perf.class_mixture-afe4d3ccb020          perf/class_mixture
ev-gas.batch5-perf.misclassification-60e2b193042f      perf/misclassification
ev-gas.batch5-perf.e0_comparison-c4f3b3069064          perf/e0_comparison
ev-gas.batch5-perf.class4_error_confidence-c1a6ff2916f8 perf/class4_error_confidence
ev-gas.batch5-perf.score_distribution-ede29a756683     perf/score_distribution
ev-gas.batch5-attribution.class_conditional_js-941c23165966  attribution/class_conditional_js
ev-gas.batch5-attribution.toluene_profile_shift-a86ae488c559 attribution/toluene_profile_shift
```

batch6（16）：

```
ev-gas.batch6-quality.data_quality-505fc7f91295        quality/data_quality
ev-gas.batch6-quality.schema_units-1bf5b0fc155c        quality/schema_units
ev-gas.batch6-drift_input.js-89ed2e15e430              drift_input/js
ev-gas.batch6-drift_input.psi_crosscheck-da58e0746d6c  drift_input/psi_crosscheck
ev-gas.batch6-drift_input.top_features-f1da8a793eb1    drift_input/top_features
ev-gas.batch6-perf.macro_f1-35ef7ddbbbd9               perf/macro_f1
ev-gas.batch6-perf.class4_metrics-5dc7ecad4919         perf/class4_metrics
ev-gas.batch6-perf.class1_metrics-00c4e0b4917b         perf/class1_metrics
ev-gas.batch6-perf.class_mixture-6cd9881dae48          perf/class_mixture
ev-gas.batch6-perf.misclassification-219fda9715d0      perf/misclassification
ev-gas.batch6-perf.e0_comparison-594795ba2d37          perf/e0_comparison
ev-gas.batch6-perf.class4_error_confidence-580574f5e617 perf/class4_error_confidence
ev-gas.batch6-perf.score_distribution-75719ad87689     perf/score_distribution
ev-gas.batch6-attribution.class_conditional_js-6b42e7ff985f  attribution/class_conditional_js
ev-gas.batch6-attribution.toluene_profile_shift-09619db63e80 attribution/toluene_profile_shift
ev-gas.batch6-attribution.pairwise_vs_previous-b581484f9ece  attribution/pairwise_vs_previous
```

## 附录 B：开发期修正记录（冻结前，不在正式证据链）

- 参照校验分箱形状检查轴写反（`(F, n_bins-1)` vs `(n_bins-1, F)`）、单调性检查错轴 → 修正后 `verify_reference_payload` 才可用；
  正式冻结的 `configs/diagnostics/gas_reference.json` 是一次性正确构建并在复跑中复算校验。
- 参照类条件剖面存储方向不一致（`(n_bins,F)` vs `(F,n_bins)`）→ 统一为 `(F,n_bins)` 后类条件归因才与原型手算一致。
- 质量通道极值检查从"批内稳健 z>6"改为"批内 12×IQR 远外栅栏"：前者在 batch5（197 行、多类别混合）把 30% 行误判为质量失败，
  违反"质量失败不得由类别构成触发"；该修正在**参照冻结前**完成并写入 `quality_rules`。
- **index.json 路径语义修正（只改指针文件）**：首次两轮运行的 index 使用仓库相对路径，而 T9
  `drift_explainer.load_t8_batches` 按 run-root 解析，导致找不到 diagnosis。修正为 run-dir-relative
  （`path_semantics="run_dir_relative"`），带 `index_correction` 说明；**diagnosis/evidence/checks/result
  等证据文件未做任何改动**。修正后 T9 真实链测试（`TestT8RealChain` 3 项）通过。
  脚本已同步修复，后续运行直接生成 run-dir-relative 的 index。
