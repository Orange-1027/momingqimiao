# 气体官方 MLP 版 E0/E2 独立入口（T1）

> 证据类别：**A_SIMULATED**（本地组委会 A 包副本上的开发模拟；不是 B 包正式成绩，也不是独立终测）。
> 本轮 **未读取 batch9/batch10 内容**（运行时文件打开计数为 0，仅登记审计元信息），
> 未修改既有 D0-4 冻结清单、既有运行与原始数据，未写入云端。

## 1. 交付范围

在 `D:/zhixun-engine` 新建以下文件（全部为本次任务写作用域内）：

| 文件 | 作用 |
|---|---|
| `configs/data_splits/gas_e0e2_mlp.json` | 预注册计划：事件序、触发/门控/晋升/回退阈值、预算、样本规则、汇总口径（运行前冻结） |
| `src/zhixun_engine/tasks/gas/mlp_head.py` | 官方 MLP 分类头训练（仅 w2,b2）、官方 `contest.cpu-mlp.v1` 保存、官方隔离 worker 预测 |
| `src/zhixun_engine/harness/mlp_e0e2.py` | 六事件 E0/E2 闭环：逐批只读特征→封存→标签释放→评分→门控→晋升/回退→触发训练 |
| `scripts/run_gas_mlp_e0e2.py` | 真实运行入口（先跑预注册校验；数据根从 `--data-root`/`ZHIXUN_DATA_ROOT`） |
| `scripts/validate_gas_e0e2_plan.py` | 预注册静态校验（含篡改负向自检） |
| `tests/unit/test_gas_mlp_e0e2.py` | 合成夹具（SYNTHETIC_ONLY，不依赖原始数据） |
| `outputs/experiments/d1-mlp-e0e2/` | 预注册冻结记录、校验报告与运行证据 |
| `docs/gas-mlp-e0e2.md` | 本文件（复现命令与结果） |

## 2. 预注册与冻结

- 计划文件：`configs/data_splits/gas_e0e2_mlp.json`
- **最终冻结 sha256：`sha256:f2c62a4c62aee6ada54a0c5e36fbb4b136906c829650707ddbf72d689dc59ac9`**（22343 字节）
- 冻结记录：`outputs/experiments/d1-mlp-e0e2/prereg_freeze.json`（revision 4，含 revision 1→4 历史）
- 预注册在**任何 batch4–8 原始内容读取之前**完成；冻结后的全部修改（行数算术修正、删除本机绝对路径、
  补显式 `rollback_rule.drop_threshold`）都发生在打开 batch4–8 之前，且不改变规则/阈值/预算/事件序，
  已逐条记录在计划 `provenance.corrections_before_first_batch4_8_content_read` 与冻结记录中。
- 运行前后计划 sha256 一致性由运行期检查 `preregistration_sha256_unchanged` 验证（本轮 PASS）。

## 3. 数据角色与事件序（沿用 `configs/data_splits/gas.json` 的既有留出规则）

| 角色 | 内容 | 行数 |
|---|---|---|
| init_fit | batch1+batch2 去掉 `old_domain_b12` 分层留出（逐单位×逐类、sha256 排序、salt `zxe-old-domain-2026-11-11`） | 1349 |
| dev 事件 | D1..D6 = batch3,4,5,6,7,8（到达序 1..6，`fit_eligible_from_round`=序） | 1586+161+197+2300+3613+294 = 8151 |
| old_domain_audit | batch1/2 的 340 行留出，仅审计评分，永不训练 | 340 |
| locked_final | batch9(470)+batch10(3600)=4070 行，**只登记元信息、不装载、不打开** | 4070 |

每个事件严格顺序：读取该批特征（不解析标签）→ E0/E2/待评候选预测并封存 → 封存核验负向探测 →
重新读取并登记标签 → 释放（`LabelVault` 核验封存后才返回）→ 评分 → 门控 → 晋升/回退 → 触发训练。

## 4. 冻结的规则（运行期不可改）

候选训练（`candidate_policy`）：只更新分类头 **w2,b2**；w1,b1,mean,scale 与特征顺序 1..128 永久冻结；
epochs=5、lr=0.003、batch_size=128、seed=42；Adam(beta1=.9, beta2=.999, eps=1e-8, clip=5.0，裁剪范数只对
可训练头梯度)；按 `default_rng(SeedSequence([seed, epochs_before_epoch]))` 洗牌（与官方 `Model.fit` 同语义）；
保存为官方 `contest.cpu-mlp.v1`，必须能被官方 `Model.load` 与官方隔离 worker（`.venv-d01`，numpy 1.26.4）加载。

样本规则：init_fit 全部 + 已评分且 `round>=fit_eligible_from_round` 的 dev 事件；逐类上限 400，
`sha256('zxe-mlp-e0e2-classcap-2026-11-12|'+sample_id)` 升序取前 400；门控批不可能进入被门控候选拟合。

触发（每批评分后，作用于 E2 现役；规则策略、无 Qwen）：任一命中 →
`class4 support>=20 且 recall<=0.50` / `fixed6 macro_f1<=0.62` / `class1 precision<=0.60`；
单事件候选≤1、总候选≤3。

前向门控（候选在下一到达 dev 事件做影子预测，同批 E2 现役为对照，E0 为贯穿对照）：
`n>=100`、`class4 support>=20`、`class1 support>=20`；
`Δmacro_f1(候选-现役)>=+0.02`、`Δrecall_class4>=+0.05`、`precision_class4>=0.25`、`Δrecall_class1>=-0.10`；
全部满足才是 PASS，否则 REJECT（支持不足也判 REJECT，不宣称过门）。

晋升：PASS 且存在下一到达事件、晋升预算<2 → 只从**下一到达批次**生效（门控批仍用晋升前现役封存预测）。
回退：晋升目标事件上 `macro_f1(E2) < macro_f1(E0)-0.02` → 回滚上一 stable champion（最多 1 次；
同事件与晋升冲突时回退优先，PASS 候选记 `PROMOTION_BLOCKED_BY_ROLLBACK`）。

指标：`metric_policy_id=gas-fixed6-r2`（labels=1..6、average=macro、zero_division=0），
主指标 `eval/current/macro_f1`；缺类 Recall 记不可判；逐类 precision 由固定六类混淆矩阵计算（分母 0 记 0.0）。
汇总口径：六批等权均值 + 最差批 + 逐批配对 E2-E0；事后反事实不得替换封存预测得分。

## 5. 复现命令（Windows PowerShell 5.1）

环境：数据根由 `ZHIXUN_DATA_ROOT` 提供（`logs/set_env.ps1` 已设置）；主环境 `.venv`，官方 worker `.venv-d01`。

```powershell
# 1) 预注册静态校验（不读数据根；含篡改负向自检）
cd D:/zhixun-engine
$env:PYTHONUTF8='1'
./.venv/Scripts/python.exe -X utf8 ./scripts/validate_gas_e0e2_plan.py

# 2) 合成夹具（SYNTHETIC_ONLY，不依赖原始数据；六项断言 + 晋升/回退/可复现）
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_mlp_e0e2 -v

# 3) 真实 A_SIMULATED 六事件运行（先自动跑校验；batch9/10 只登记元信息）
#    注意：含中文路径时用 UTF-8 BOM 的 .ps1 包装执行，避免 pwsh -Command 破坏中文
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_mlp_e0e2.py `
    --plan configs/data_splits/gas_e0e2_mlp.json `
    --worker-python ./.venv-d01/Scripts/python.exe `
    --operator lead --swanlab-mode none
```

本轮实际运行（执行入口脚本 `logs/run_gas_mlp_e0e2_real.ps1`，dot-source `logs/set_env.ps1`）：
`RUN_EXIT=0`，`status=COMPLETED`，19/19 checks PASS，wall 23s（本地 CPU 单进程）。

## 6. 运行结果（run-id `gas-mlp-e0e2-20261111T200003Z-95c2f762`）

数据：init_fit 1349、old_domain_audit 340、dev 8151；batch9/10 打开次数 0。
两臂初始制品一致且等于 D0-4 冻结值 `sha256:fd1e08b2…c757`；E0 全程未被候选/晋升触碰。

| 事件 | 单元 | n | E0 Macro-F1 | E2 Macro-F1 | E2-E0 | E0 Acc | class4 sup/rec/prec（E0=E2） | class1 sup/rec/prec | CM[4→1] | CM[1→4] | 触发码 | 门控 |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---|
| gas-mlp-dev-01 | batch3 | 1586 | 0.593897 | 0.593897 | 0 | 0.807062 | 240 / 0.000 / 0.000 | 365 / 0.986 / 0.561 | 240 | 0 | TRIGGERED | — |
| gas-mlp-dev-02 | batch4 | 161 | 0.489335 | 0.489335 | 0 | 0.608696 | 30 / 0.000 / 0.000 | 64 / 0.516 / 0.623 | 19 | 0 | TRIGGERED | REJECT（候选1） |
| gas-mlp-dev-03 | batch5 | 197 | 0.522500 | 0.522500 | 0 | 0.685279 | 46 / 0.000 / 0.000 | 28 / 1.000 / 0.337 | 46 | 0 | TRIGGERED | REJECT（候选2） |
| gas-mlp-dev-04 | batch6 | 2300 | 0.322759 | 0.322759 | 0 | 0.540000 | 29 / 0.000 / 0.000 | 514 / 0.940 / 0.394 | 24 | 0 | BUDGET_EXHAUSTED | REJECT（候选3） |
| gas-mlp-dev-05 | batch7 | 3613 | 0.326685 | 0.326685 | 0 | 0.409909 | 744 / 0.000 / 0.000 | 649 / 0.909 / 0.305 | 518 | 0 | BUDGET_EXHAUSTED | — |
| gas-mlp-dev-06 | batch8 | 294 | 0.266411 | 0.266411 | 0 | 0.278912 | 33 / 0.000 / 0.000 | 30 / 1.000 / 0.150 | 33 | 0 | NO_FUTURE_SCORING_EVENT | — |

- E0 六批等权均值 `0.420265`；最差批 dev-06 `0.266411`；E0 在 batch3 的值与 D0-4 已验收运行逐位一致
  （macro_f1=0.593897、accuracy=0.807062、class4 240 条全部判为 class1）。
- **E2 与 E0 相同（本轮无晋升）**：3 个候选全部被预注册门控 REJECT，E2 现役始终是冻结官方 MLP。
  六批等权均值 `0.420265`，E2-E0 平均差 `0.000000`。
- 旧域审计（340 行，仅审计、不参与训练/门控/晋升）：E0 = E2 = Macro-F1 `0.811809`、Accuracy `0.911765`，
  保持差 `0.000000`。

### 6.1 触发记录（逐事件都记录，不只记录命中）

| 事件 | 码 | 命中条件 | 现役 Macro-F1 | class4 sup/recall | class1 precision |
|---|---|---|---:|---|---:|
| dev-01 | TRIGGERED | class4_recall_low, macro_f1_low, class1_precision_low | 0.593897 | 240 / 0.000 | 0.561 |
| dev-02 | TRIGGERED | class4_recall_low, macro_f1_low | 0.489335 | 30 / 0.000 | 0.623 |
| dev-03 | TRIGGERED | class4_recall_low, macro_f1_low, class1_precision_low | 0.522500 | 46 / 0.000 | 0.337 |
| dev-04 | BUDGET_EXHAUSTED | 条件命中但候选预算（3/3）用尽 | 0.322759 | 29 / 0.000 | 0.394 |
| dev-05 | BUDGET_EXHAUSTED | 条件命中但候选预算用尽 | 0.326685 | 744 / 0.000 | 0.305 |
| dev-06 | NO_FUTURE_SCORING_EVENT | 条件命中但最后事件后无评分事件 | 0.266411 | 33 / 0.000 | 0.150 |

### 6.2 候选训练与门控明细

| 候选 | 训练后事件 | fit 事件 | fit 样本（逐类） | 官方步数 | 门控批 | 门控结论 | 未通过条件 |
|---|---|---|---|---:|---|---|---|
| `e2-mlp-cand-gas-mlp-dev-01-1` | dev-01 | init_fit + dev-01 | 1976（400/400/362/351/400/63） | 80→160 | dev-02 (n=161) | REJECT | Δmacro_f1=-0.0005；Δrecall_class1=-0.328 |
| `e2-mlp-cand-gas-mlp-dev-02-2` | dev-02 | init_fit + dev-01..02 | 2018（400/400/374/381/400/63） | 80→160 | dev-03 (n=197) | REJECT | Δrecall_class1=-0.643（Δmacro_f1=+0.160，precision_class4=0.614 达标也未放行） |
| `e2-mlp-cand-gas-mlp-dev-03-3` | dev-03 | init_fit + dev-01..03 | 2057（400/400/394/400/400/63） | 80→165 | dev-04 (n=2300) | REJECT | Δmacro_f1=-0.0339；precision_class4=0.0448；Δrecall_class1=-0.940 |

三个候选均只改分类头（w1/b1/mean/scale 与 parent 逐元素相等，w2/b2 变化；官方 `Model.load` 与官方隔离
worker 均加载通过；候选证据副本 sha256 与冻结制品一致）。

**结论（诚实记录，不降阈值凑晋升）**：头-only 5 epoch 候选确实把 class4 recall 从 0 抬到
0.33/0.93/0.83，但把大量 class1（乙醇）判成 class4（乙醛）——Δrecall_class1 分别 -0.33/-0.64/-0.94，
第三候选还整体退化（Δmacro_f1 -0.034、precision_class4 0.045）。预注册的 class1 保护条件（-0.10）
与收益条件因此全部 REJECT，晋升 0 次、回退 0 次（回退规则仅在晋升后才检查，本轮无可检查对象）。
这正是门控要拦截的"牺牲旧类换取目标类召回"的更新，E2 保持 E0 是规则的预期行为；
`E2-E0` 的平均差为 0 与本轮结论一致，不能据此宣称 E2 改善了漂移适应。

## 7. 防泄漏 / 隔离检查（checks.json，19/19 PASS）

- `preregistration_sha256_unchanged`：运行前后 sha256 均为 `f2c62a4c…ac9`。
- `initial_artifacts_identical_and_frozen`：E0/E2 独立复制，摘要均等于 D0-4 冻结值。
- `e0_static_no_update`：E0 无候选、无晋升、制品字节不变。
- `locked_final_files_not_opened`：**batch9.dat / batch10.dat 打开次数均为 0**（FileAccessRecorder）。
- `locked_final_metadata_only`：batch9/10 只登记审计元信息，`loaded_features/labels=false`。
- `seal_before_label_release_all_events`：每事件 features(seq4) < all-seals(seq13) < labels < release。
- `current_batch_labels_not_used_for_prediction`：FeatureView 无标签字段；预测封存先于标签解析。
- `negative_and_bypass_probes_rejected`：封存前取标签 `NO_PREDICTIONS_SEALED`、伪造封存 `SEAL_NOT_FOUND`、
  缺臂 `MISSING_REQUIRED_SEAL`、重复臂 `DUPLICATE_PREDICTOR`、跨事件封存 `SEAL_EVENT_MISMATCH`、
  下一批未到达 `EVENT_NOT_ARRIVED`、跨臂加载 `CROSS_ARM_ARTIFACT`、跨臂状态转移 `CROSS_ARM_STATE_SHARE` 均被拒绝。
- `candidate_gate_batch_not_in_fit`：候选 fit 事件序号 ≤ 训练后事件序号，门控批不在 fit；候选在门控批到达前冻结。
- `candidate_head_only_update` / `candidate_checkpoint_official_format`：见 6.2。
- `promotion_effective_from_next_arrival_only`：本轮无晋升，空集判定为 PASS（合成夹具另有真实晋升路径验证）。
- `rollback_rule_evidence`：无晋升 → 无回退检查；回退实现已由合成夹具的必触发路径验证（见第 8 节）。
- `budget_respected` / `trigger_records_complete` / `gate_evaluations_complete` / `data_roles_and_counts` /
  `metric_policy_selftest` / `no_qwen_no_cloud`：均 PASS。

## 8. 合成夹具（运行前验证；SYNTHETIC_ONLY）

`tests/unit/test_gas_mlp_e0e2.py`（12 个测试）用合成 128 维数据 + 工程内官方 `baselines/model.py` 构造的
官方格式初始 checkpoint，**不读数据根、不调官方 worker、不调 Qwen**。夹具刻意模拟"历史 class4 与 class1 混淆、
漂移后 class4 可分辨"：候选在门控批 PASS → 晋升从下一批次生效，用于验证六项断言：

1. E0/E2 初始制品摘要一致；2. 候选仅 w2/b2 变化（w1/b1/mean/scale 逐元素相等、隐藏层/归一化不变）；
3. 封存前取标签被拒（`NO_PREDICTIONS_SEALED`）、下一批到达前取标签/特征被拒（`EVENT_NOT_ARRIVED`）；
4. 当前批标签不进入该批预测（FeatureView 无标签、预测封存早于标签解析、候选在评分后才冻结）；
5. 门控批不在候选拟合内、候选在门控批到达前冻结；
6. 晋升只从下一到达批次生效（门控批用晋升前现役 `sha`，生效批用新冠军 `sha`）；
另验证：官方 `Model.load` 可加载候选、预算/触发/门控记录完整、checks 全 PASS、两次运行 trace 摘要一致，
以及**回退路径**：把合成计划回退阈值改成必触发后，晋升目标事件上 E2<E0-阈值 → 回滚到上一 stable champion
（恢复字节 `sha` 等于初始制品）、下一批封存模型等于回滚后 champion、同事件 PASS 候选被
`PROMOTION_BLOCKED_BY_ROLLBACK` 阻止，`rollback_rule_evidence` PASS。

## 9. 失败与保留证据

- 首次真实运行（`gas-mlp-e0e2-20261111T195822Z-8cd97fa8`）在读取 batch4 标签前因代码缺陷
  `AttributeError: 'str' object has no attribute 'decode'`（`read_labels` 对 str 再 decode）失败；
  `failure.json`、已写封存/账本/导出均保留在该目录作为失败证据。修复后重跑（本次报告使用
  `gas-mlp-e0e2-20261111T200003Z-95c2f762`），未修改预注册计划、未补写任何结果。
- 无其他失败；没有"为了让门控 PASS 而改阈值/样本规则"的操作。

## 10. 局限与后续

- 本结果是 **A_SIMULATED 开发证据**：batch3–8 已被开发过程观察，不是新的独立终测；独立评价仍需
  locked_final（batch9/10）或官方 B 流，本轮按授权不解锁。
- 头-only 候选的过冲说明：在当前 5 epoch/lr=0.003/逐类 400 上限的冻结预算下，分类头会把
  class4/class1 决策边界整体推向 class4，需要更稳的更新策略（例如全层小学习率对照、有限层解冻、
  类别回放/正则），但这属于**下一预注册周期/对照任务（如 T6）**，不得回改本轮阈值或结果。
- 官方 worker / 云端：本轮无云端调用，SwanLab 仅 `none`；正式平台复验、SDK 标签释放时序与
  官方评分脚本仍未验证（见 `configs/data_protocol.json` 的 unresolved 项）。

## 11. 证据路径

```
outputs/experiments/d1-mlp-e0e2/
  prereg_freeze.json                         # 预注册冻结记录（sha256 + revision 历史）
  plan_validation.json                       # 静态校验报告（PASS，含负向自检）
  gas-mlp-e0e2-20261111T200003Z-95c2f762/    # 正式运行（本文件第 6 节）
    result.json  per_batch.json  per_batch_table.md  checks.json
    config/plan_snapshot.json  config/plan_original.json
    seals/arm-E0/  seals/arm-E2/  seals/candidates/
    candidates/<candidate_id>/checkpoint.npz + training.json
    arms/arm-E0/champion.npz  arms/arm-E2/champion.npz（含 previous_stable/）
    ledgers/events.jsonl  ledgers/ledger.sqlite  ledgers/export/
    evidence/{negative_tests,bypass_tests,gate_evaluations,training_records,
              trigger_records,promotions,rollbacks,data_identity,old_domain_audit}.json
    code_identity.json  environment.json  preregistration.json  swanlab_mapping.json
    diagnostics/summary.json
  gas-mlp-e0e2-20261111T195822Z-8cd97fa8/    # 首次失败运行（failure.json 等失败证据）
```

> T6 更新策略离线配对对照（DEV_CONTROL）与下一预注册周期建议见 [docs/gas-strategy-comparison.md](gas-strategy-comparison.md)；本文件的数字与结论不受其影响。

