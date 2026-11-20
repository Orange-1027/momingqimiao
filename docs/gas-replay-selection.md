# 气体回放样本选择单变量对照（T12 / DEV_CONTROL）

> **证据等级：A_SIMULATED / DEV_CONTROL_OBSERVED_BATCHES。** batch3–8 已被 T1/r2/T6 等开发过程
> 观察，本实验是离线影子对照，**不是独立证据**；不晋升正式模型；不写云端、不调用 Qwen；
> batch9/10 未读取（运行期打开计数=0）。r1/r2 文件与运行结果均未修改（`r1_r2_untouched` PASS）。

## 1. 交付范围

| 文件 | 作用 |
|---|---|
| `configs/experiments/gas_replay_selection_r1.json` | 预注册：两臂定义、唯一变量、固定顺序过滤/容量截断、评估批、冻结指标键、门控阈值、CPU 口径 |
| `outputs/experiments/d2-gas-replay/prereg_freeze_r1.json` | 预注册冻结记录（sha256 + 时间戳） |
| `src/zhixun_engine/tasks/gas/replay_selection.py` | 回放选取规则、固定顺序过滤、容量截断、r2 封存证据误报识别、全层续训与 CPU 测量、门控复算 |
| `scripts/run_gas_replay_selection.py` | 运行入口（运行前校验预注册 sha） |
| `tests/unit/test_gas_replay_selection.py` | 合成夹具（SYNTHETIC_ONLY）8 项测试 |
| `outputs/experiments/d2-gas-replay/gas-replay-20261112T062958Z-9e3a0833/` | 本次运行证据（对比/checkpoint/选择记录/预测/CPU 成本） |
| `docs/gas-replay-selection.md` | 本文件 |

## 2. 预注册与冻结

- 预注册配置：`configs/experiments/gas_replay_selection_r1.json`
- **冻结 sha256：`sha256:688d23783a7f45cb1d5adae9c45ff88685a9eea5a481506c53f55f19adf9643c`**
  （18980 字节；冻结记录 `outputs/experiments/d2-gas-replay/prereg_freeze_r1.json`，frozen_at `2026-11-12T05:45:45Z`）
- 基线臂 = r2 全层续训语义（父检查点 = 当时 E2 现役；5 epoch、lr=0.003、bs=128、seed=42；
  样本规则 = init_fit + 已评分 dev 样本、逐类上限 400、salt 与 r1/r2 一致）。
- 处理臂 = **类别均衡回放选择**：设计手册 7.4 固定顺序（授权过滤→时点过滤→拟合/验证排斥→去重→
  任务分层→容量截断），25% 历史回放目标（最近 3 批）+ 优先覆盖历史上被现役模型错报为乙醛
  （class4）的非乙醛样本（class6 甲苯优先），确定性 `sha256(salt|sample_id)` 排序。
- **两臂唯一差异 = 回放样本选取**；同父、同 lr、同 epoch、同 batch、同 seed、同总样本数、
  同逐类配额、同特征/标签字节量（`two_arms_total_and_per_class_aligned` PASS）。
- 指标键（Lead 2026-11-12 冻结，全篇不换名/不换分母）：
  `support_share_c4`、`precision_c4`、`false_alarm_rate_c4`（另用 `recall_c4`、`class1_recall`、`macro_f1`）。

## 3. 训练时点与偏离说明（如实登记）

预注册选择的时点 = **D4、D5**（Lead 原建议 D2/D3）。理由（预注册已登记）：
- r2 封存证据显示 D1–D2 现役模型完全不做 class4 预测、D3 仅 2 条 class4 误报 → D2/D3 时点
  回放优先规则几乎没有目标样本，无法构成有意义的单变量对照；
- D4 是首个误报历史显著的时点（407 条：399 条真值甲苯 + 8 条真值丙酮），且是 r2 实际候选3 的
  训练时点，可逐字节校准基线臂；
- D5 增加 batch7 的 35 条误报（共 442 条），r2 因预算未训练 → 基线臂为反事实，登记为不可与
  r2 封存成绩逐字节校准（只校准父检查点身份）。

## 4. 复现命令（Windows PowerShell 5.1）

```powershell
# 环境：logs/set_env.ps1 设置 ZHIXUN_DATA_ROOT / PYTHONUTF8；含中文路径时用 UTF-8 BOM 的 .ps1 包装
cd D:/zhixun-engine
$env:PYTHONUTF8='1'
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_replay_selection -v
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_replay_selection.py `
    --worker-python ./.venv-d01/Scripts/python.exe --operator lead
```

本轮实际运行：`RUN_EXIT=0`，status `COMPLETED`，**17/17 checks PASS**，wall 20.6s；
batch9/10 打开 0；r2 result sha 运行前后不变。

## 5. 样本选取（固定顺序 + 配额 + 容量）

| 时点 | 臂 | 过滤后样本 | 选中 | 逐类配额 | 历史份额(最近3批) | 优先误报样本 | 容量三项 |
|---|---|---:|---:|---|---:|---:|---|
| D4 | baseline（r2 规则） | 5593 | 2400 | 每类 400 | —（规则不区分） | 308 | OK |
| D4 | treatment | 5593 | 2400 | 每类 400 | 49.5% | 407/407 | OK |
| D5 | baseline（r2 规则） | 9206 | 2400 | 每类 400 | — | 165 | OK |
| D5 | treatment | 9206 | 2400 | 每类 400 | 69.4% | 408/442（class6 配额 400，按 sha 截断 34 条） | OK |

- 过滤逐步剩余（D4）：授权 5593 → 时点 5593 → 排斥 5593 → 去重 5593 → 分层 5593 → 容量截断 2400；
  D5：9206 → 9206 → 9206 → 9206 → 9206 → 2400（逐步记录在 `variants/*/D*/selection.json.pipeline_stages`）。
- 容量三项上限：样本数 2400（=baseline）、特征+标签字节 2,457,600+19,200 字节（=baseline）、
  元数据（≤6 源事件 / ≤3000 条记录 / ≤256 KiB）均满足（`capacity_three_limits_recorded` PASS）。
- **历史份额偏离说明**：实际 49.5%（D4）/69.4%（D5）高于参考 25%，因为优先误报样本本身位于最近
  历史窗口，且 class1/class4 按预注册保持 baseline 选中集合；预注册把 25% 作为历史回放目标/下限，
  优先规则优先。本轮未事后改规则；下一周期若要求严格 ≈25%，需在新预注册中改写配额算法。
- 误报历史识别：从 r2 运行 `seals/arm-E2/*.json` 封存预测 + 原始真值逐样本识别，
  封存文件 sha256 与 r2 `ledgers/events.jsonl` 的 `seal_registered.file_sha256` 交叉核验；
  407/442 条计数与 r2 混淆矩阵证据一致（`history_counts_match_r2_confusion` PASS）。

## 6. 影子评估结果（评估批 = 后续未参与拟合的批次；冻结指标键）

### 6.1 D4 时点（训练后评估 dev-05 / dev-06）

| 臂 | 评估批 | n | Macro-F1 | support_share_c4 | recall_c4 | precision_c4 | false_alarm_rate_c4 | class1_recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | dev-05 (batch7) | 3613 | 0.766570 | 0.2059 | 0.1290 | 1.0000 | 0.0000 | 1.0000 |
| baseline | dev-06 (batch8) | 294 | 0.552804 | 0.1122 | 0.0303 | 1.0000 | 0.0000 | 1.0000 |
| treatment | dev-05 | 3613 | 0.712593 | 0.2059 | 0.0927 | 1.0000 | 0.0000 | 1.0000 |
| treatment | dev-06 | 294 | 0.628522 | 0.1122 | 0.0303 | 1.0000 | 0.0000 | 1.0000 |

聚合：baseline Macro-F1 均值 0.6597 / 最差 0.5528；treatment 均值 0.6706 / 最差 0.6285；
两臂 pooled false_alarm_rate_c4 均为 0、precision_c4 均为 1.0、class1_recall 均为 1.0。

### 6.2 D5 时点（训练后评估 dev-06；反事实基线，无 r2 逐字节对照）

| 臂 | n | Macro-F1 | support_share_c4 | recall_c4 | precision_c4 | false_alarm_rate_c4 | class1_recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 294 | 0.724977 | 0.1122 | 0.9091 | 0.7317 | 0.0421 | 1.0000 |
| treatment | 294 | 0.777809 | 0.1122 | 0.9394 | 0.6458 | **0.0651** | 1.0000 |

## 7. 预注册门控复算（逐条件实际值/阈值/是否满足/首个失败条件）

| 时点 | Δfalse_alarm_rate_c4（≤−0.05） | ΔMacro-F1 均值（≥0） | Δrecall_c4 均值（≥−0.05） | Δ最差批 Macro-F1（≥0） | 结论 | 首个失败条件 |
|---|---:|---:|---:|---:|---|---|
| D4 | **0.0000**（不满足） | +0.01087（满足） | −0.01815（满足） | +0.07572（满足） | **REJECT** | delta_false_alarm_rate_c4 |
| D5 | **+0.02299**（不满足，变差） | +0.05283（满足） | +0.03030（满足） | +0.05283（满足） | **REJECT** | delta_false_alarm_rate_c4 |

**误报空间可达性（关键诚实结论）**：D4 评估批上两臂 pooled false_alarm_rate_c4 均为 **0**，
ΔFPR 最多只能从 0 往负方向变化 0 → 预注册的 −5pp 条件**数学上不可达**；D5 基线 FPR 4.21%，
最大可达降幅也只有 4.21pp（< 5pp）。另外 r2 现役冠军在评估批上的封存 FPR 仅 1.22%（dev-05）/
1.15%（dev-06），同样远小于 5pp。⇒ 本轮门控 REJECT 是**规则按预注册如实执行**的结果，
且暴露两个设计问题：(a) 评估批上没有足够的 class4 误报空间可供"降低 5pp"；
(b) 处理臂在 D5 反事实时点上误报率反而升高（6.51% vs 4.21%，dev-06 上 CM[6→4] 16 vs 8）——
优先覆盖甲苯样本没有转化为更好的误报抑制，反而略增甲苯→乙醛误报。

## 8. 校准（与 r2 已封存结果）

| 校准项 | 结果 |
|---|---|
| baseline D4 父检查点 = r2 候选1 `3065f554…` | PASS |
| baseline D4 checkpoint **逐字节复现** r2 候选3 `eae6812b…` | PASS |
| baseline D4 逐类样本数 = r2 候选3（每类 400） | PASS |
| baseline D4 在 dev-05 的封存预测标签与 r2 候选3 门控影子封存预测完全一致 | PASS（labels_equal=true） |
| baseline D4 在 dev-05 的 Macro-F1 = r2 门控记录 0.766570413959792 | PASS（逐位） |
| D5 基线臂 | r2 在该时点预算耗尽未训练 → 反事实，只校准父检查点身份（已登记不可比原因） |

## 9. CPU / 内存成本（预注册口径）

| 项目 | 数值 |
|---|---|
| 全层训练（4 次：2 时点 × 2 臂） | wall 0.425–0.487 s/次；每次 5 epoch × 19 批（n=2400，步数 160→255）；candidate 132,180 字节 |
| 官方 worker 子进程 CPU/峰值 RSS | child_cpu ≤0.016s、峰值 RSS ≈4.27 MiB（psutil 采样对快进程偏低，wall 为主口径；worker 报告 predict_seconds 见下） |
| 官方 worker 预测（4 次） | wall 0.68–2.51 s；worker predict_seconds 0.0016–0.037 s；rows 294/3907 |
| 运行总计 | wall 20.6 s（含数据装载、4 次训练、4 次预测、指标/证据写盘） |
| 未测项 | 容器峰值内存、镜像大小、GPU、Token（如实列出） |

## 10. 结论与下一周期建议

**结论（DEV_CONTROL，单变量对照）**：
1. 两臂在样本总量/逐类配额/字节量/父检查点/更新步数上完全对齐，基线臂逐字节复现 r2 候选3、
   影子指标与 r2 门控记录逐位一致 ⇒ 对照可信、单变量成立。
2. 处理臂（类别均衡 + 25% 近期历史 + 优先历史乙醛误报样本）在两时点均 **REJECT**：
   D4 因评估批无 FPR 空间（Δ=0，预注册 −5pp 不可达）；D5 因 ΔFPR 变差 +2.30pp。
   Macro-F1/最差批有正收益（D4 +1.09pp/+7.57pp；D5 +5.28pp/+5.28pp），乙醛召回未显著损失
   （D4 −1.81pp，D5 +3.03pp），但**收益条件未被满足**。
3. r2 规则已经"消费"了包含误报批次在内的所有已评分 dev 样本，导致后续批次上 class4 误报空间
   很小；把历史误报样本再优先回放，边际信息有限，且在 D5 反事实时点反而增加甲苯→乙醛误报。
4. 因此**不建议**把该回放选择规则直接纳入下一预注册周期；若继续，应先解决评估设计与阈值可达性。

**下一周期若要继续，建议登记（不在本轮执行）**：
- 评估场景：优先在 task-13 闭环/监测场景中，用"告警批次本身之后的下一批"作为门控批，并确保
  baseline 在门控批上确有可观 FPR 空间（预注册前用现役封存证据核算可达降幅）；
- 阈值：按可达降幅预注册（例如以现役 FPR 实测值为上限的绝对降幅，而不是固定 −5pp），
  并把"阈值可达性分析"作为预注册前置检查；
- 样本规则：把"历史回放 ≈25%"实现为**严格配额（上下限）**，与优先误报覆盖的冲突在预注册中显式
  定义优先级（本轮实际历史份额 49.5%/69.4% 高于参考 25%，已如实登记）；
- 若坚持优先甲苯误报覆盖，可在闭环监测中用"告警后回放窗口"设计，并预注册其与当前 r2 规则
  的对照，而不是在已评分数据上重复回放。

## 11. 证据路径

```
configs/experiments/gas_replay_selection_r1.json
outputs/experiments/d2-gas-replay/prereg_freeze_r1.json
outputs/experiments/d2-gas-replay/gas-replay-20261112T062958Z-9e3a0833/
  comparison.json  comparison_table.md  checks.json  costs.json
  pre_registration.json  code_identity.json  environment.json  swanlab_mapping.json
  variants/{baseline_r2_rule,treatment_replay_selection}/D{4,5}/
      checkpoint.npz  training.json  selection.json  predictions/<event>.json
      worker_job.json  worker_report.json  fit_x.npy  fit_y.npy
  evidence/{misreport_history,calibration,gate_results,data_identity,r2_integrity}.json
tests/unit/test_gas_replay_selection.py
docs/gas-replay-selection.md
```
