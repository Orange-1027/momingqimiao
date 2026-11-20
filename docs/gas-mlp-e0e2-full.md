# 气体官方 MLP 全层续训 E0/E2（cycle r2，A_SIMULATED / DEV_REPLAY）

> **证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES。**
> 本周期（r2）的候选策略由 T6 DEV_CONTROL 在 batch4–8 上离线对照选定（全层续训），
> 因此 r2 的 batch4–8 属于**已被 T1/T6 开发过程观察过的批次的开发回放**，不是独立证据，
> 不能作为外推/泛化成绩。独立评价只能来自 locked_final（batch9/10，本轮仍锁定、未打开）
> 或官方 B 流。r2 结论与 r1 结论分列，不合并成一个数字。

## 1. 交付范围

| 文件 | 作用 |
|---|---|
| `configs/data_splits/gas_e0e2_mlp_full.json` | **cycle r2 新预注册计划**（事件序/样本/触发/门控/晋升/回退/预算/指标/汇总与 r1 逐字一致；唯一变化：候选更新范围 head-only → 全层） |
| `src/zhixun_engine/harness/mlp_e0e2_full.py` | r2 闭环：复用 r1 的事件源/实验臂/规则实现，仅替换候选训练为全层续训；**不修改 r1 任何文件** |
| `scripts/run_gas_mlp_e0e2_full.py` | r2 运行入口（运行前做 r2 预注册校验 + 与 r1 逐字等价校验） |
| `tests/unit/test_gas_mlp_e0e2_full.py` | 合成夹具（SYNTHETIC_ONLY）7 项测试 |
| `outputs/experiments/d1-mlp-e0e2/prereg_freeze_full.json` | r2 独立预注册冻结记录（sha256/时间戳/与 r1 逐字等价声明） |
| `outputs/experiments/d1-mlp-e0e2/plan_validation_full.json` | r2 运行前校验报告（sha 与冻结记录一致 + 与 r1 逐字等价） |
| `outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/` | r2 正式运行证据 |
| `docs/gas-mlp-e0e2-full.md` | 本文件 |

r1 的计划/代码/运行目录/index.json **未修改**（运行期检查 `r1_untouched` PASS，r1 计划 sha 仍
`sha256:f2c62a4c62aee6ada54a0c5e36fbb4b136906c829650707ddbf72d689dc59ac9`）。

## 2. 预注册与冻结（新文件，写入早于本 cycle 任何 batch4–8 读取）

- 计划文件：`configs/data_splits/gas_e0e2_mlp_full.json`
- **r2 预注册 sha256：`sha256:ef367c5f35afe53640a19f7fce17f73d8b243a373b1a941795945f7529a9db70`**（27426 字节）
- 冻结记录：`outputs/experiments/d1-mlp-e0e2/prereg_freeze_full.json`（revision 1，frozen_at `2026-11-11T20:16:29Z`）
- `supersedes`：`configs/data_splits/gas_e0e2_mlp.json` / `sha256:f2c62a4c…ac9`（r1）
- 策略来源：`strategy_selection_provenance` = T6 DEV_CONTROL 离线对照
  `gas-strategy-20261111T201002Z-2f0eb680`（全层续训在 D1/D2 门控 PASS，head-only/加权头/lr=0.001 0 PASS）
- **冻结段逐字等价**：`event_rounds / roles / holdout_rules / streams / sample_rule / trigger_rule /
  gate_rule / promotion_rule / rollback_rule / budget / metric_policy / aggregation_policy /
  initial_artifact / data_source / units` 与 r1 深度完全相等（运行期 `plan_equivalent_to_r1_frozen_rules` PASS）；
  候选超参（epochs=5、lr=0.003、batch=128、seed=42、Adam/clip/epoch 洗牌/softmax CE/类别下标）与 r1 相同。
- 唯一变化：`candidate_policy.trainable_tensors = [w1,b1,w2,b2]`、`frozen_tensors = [mean,scale]`
  （r1 为仅 w2/b2），即 Lead 指定的单一因素变化。

## 3. 全层续训候选（r2）

- 父 checkpoint = 训练时点 E2 现役冠军（初始冻结官方 MLP；晋升后为已晋升候选；回退后为 stable champion）。
- 官方 `baselines/train.py --from-baseline` 语义：5 epoch、lr=0.003、batch=128、seed=42、
  Adam(β1=.9,β2=.999,eps=1e-8,clip=5)、按 `(seed, epochs_before_epoch)` 洗牌、softmax 交叉熵；
  **w1/b1/w2/b2 全部可训练，mean/scale 冻结为父 checkpoint 值**（不从拟合集重估）。
- 真实运行在官方 worker 环境 `.venv-d01`（numpy 1.26.4）子进程中执行：worker 先按 m0 清单核验
  官方 `baselines/model.py` 源码 sha256，再 `Model.load(parent)`、逐 epoch `Model.fit`、`Model.save`，
  报告步数/epoch/张量变化；主进程再校验 sha、四张量均变化、mean/scale 逐元素相等、步数预算。
- 候选保存为官方 `contest.cpu-mlp.v1`；官方 `Model.load` 与官方 worker predict 均加载通过；
  门控批影子预测由官方隔离 worker 执行（真实运行）。

## 4. 复现命令（Windows PowerShell 5.1）

```powershell
# 环境：logs/set_env.ps1 设置 ZHIXUN_DATA_ROOT / PYTHONUTF8；含中文路径时用 UTF-8 BOM 的 .ps1 包装
cd D:/zhixun-engine
$env:PYTHONUTF8='1'

# 1) 合成夹具（不依赖原始数据；7 项，含回退必触发路径）
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_mlp_e0e2_full -v

# 2) 真实 cycle r2 运行（先做 r2 预注册校验；约 25s；不写云端）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_mlp_e0e2_full.py `
    --operator lead --swanlab-mode none
```

本轮实际运行：`RUN_EXIT=0`，status `COMPLETED`，**23/23 checks PASS**，wall 24.1s；
batch9/batch10 打开次数 0；无 Qwen/云端调用。

## 5. 运行结果（run-id `gas-mlp-e0e2-full-20261111T202231Z-c9782883`）

数据：init_fit 1349、old_domain_audit 340、dev 8151；两臂初始制品一致且等于 D0-4 冻结值
`sha256:fd1e08b2…c757`；E0 全程未更新。

| 事件 | 单元 | n | E0 Macro-F1 | E2 Macro-F1 | E2-E0 | E0 Acc | E2 Acc | E2 实际封存模型 | 触发码 | 门控（影子） | 晋升/生效 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| dev-01 | batch3 | 1586 | 0.593897 | 0.593897 | 0 | 0.8071 | 0.8071 | `fd1e08b2…`(=E0) | TRIGGERED | — | — |
| dev-02 | batch4 | 161 | 0.489335 | 0.489335 | 0 | 0.6087 | 0.6087 | `fd1e08b2…`(=E0) | TRIGGERED | PASS（候选1，Δmacro +0.1408） | 晋升，生效 dev-03 |
| dev-03 | batch5 | 197 | 0.522500 | **0.802838** | **+0.2803** | 0.6853 | 0.9645 | `3065f554…` | NO_TRIGGER | REJECT（候选2，Δmacro +0.0109） | — |
| dev-04 | batch6 | 2300 | 0.322759 | **0.607090** | **+0.2843** | 0.5400 | 0.7352 | `3065f554…` | TRIGGERED | — | — |
| dev-05 | batch7 | 3613 | 0.326685 | **0.611823** | **+0.2851** | 0.4099 | 0.6764 | `3065f554…` | BUDGET_EXHAUSTED | REJECT（候选3，Δrecall_c4 -0.1747） | — |
| dev-06 | batch8 | 294 | 0.266411 | **0.318661** | **+0.0522** | 0.2789 | 0.3980 | `3065f554…` | NO_FUTURE_SCORING_EVENT | — | — |

- **六批等权均值：E0 `0.420265` → E2 `0.570607`，差 `+0.150343`**。
- E2 逐批 class4 支持/recall/precision：dev-03 → 46/0.913/0.955；dev-04 → 29/0.828/0.0559；
  dev-05 → 744/0.304/0.866；dev-06 → 33/0.182/0.667；class1 recall 全程保持（dev-04 0.949、
  dev-05 0.995、dev-06 1.000，未出现 T1 head-only 的 class1 崩塌）。
- 旧域审计（340 行，仅审计）：E0 macro `0.811809` → E2 最终冠军 `0.977767`（旧域未遗忘，反而提升；
  该指标只作 audit_only 报告，不参与训练/门控/晋升）。

### 5.1 候选训练（3 个，全层）

| 候选 | 训练后事件 | fit 事件 | n（逐类上限400） | 父 checkpoint | 步数/epoch | 全层变化 | 门控批 | 门控结论 |
|---|---|---|---|---:|---|---|---|---|
| `e2-full-cand-gas-mlp-dev-01-1` | dev-01 | init_fit + dev-01 | 1976（400/400/362/351/400/63） | `fd1e08b2…` | 80→160 / 25 | w1/b1/w2/b2 均变，mean/scale 冻结 | dev-02 | **PASS** |
| `e2-full-cand-gas-mlp-dev-02-2` | dev-02 | init_fit + dev-01..02 | 2018（400/400/374/381/400/63） | `3065f554…` | 160→240 / 30 | 同上 | dev-03 | REJECT（Δmacro_f1 +0.0109 < +0.02） |
| `e2-full-cand-gas-mlp-dev-04-3` | dev-04 | init_fit + dev-01..04 | 2400（六类各 400） | `3065f554…` | 160→255 / 30 | 同上 | dev-05 | REJECT（Δrecall_class4 -0.1747） |

训练执行环境：官方 worker `.venv-d01`（python 3.11.9 / numpy 1.26.4），候选 checkpoint 均官方格式
且官方 `Model.load`/worker 加载通过；候选证据副本 sha256 与冻结制品一致。

### 5.2 门控影子分 vs 晋升后实际分（分列）

| 事件 | 门控影子（候选 vs 现役 Macro-F1） | 晋升后实际分（封存预测） |
|---|---|---|
| dev-02 | 候选1 `0.630091` vs E0 `0.489335`（PASS） | —（门控批，未晋升） |
| dev-03 | 候选2 `0.813709` vs 候选1 `0.802838`（REJECT） | 候选1 实际 `0.802838` vs E0 `0.522500`（**+0.280338**） |
| dev-04 | — | 候选1 实际 `0.607090` vs E0 `0.322759`（**+0.284331**） |
| dev-05 | 候选3 `0.766570` vs 候选1 `0.611823`（REJECT） | 候选1 实际 `0.611823` vs E0 `0.326685`（**+0.285138**） |
| dev-06 | — | 候选1 实际 `0.318661` vs E0 `0.266411`（**+0.052250**） |

影子分是门控批上的候选预测；实际分是晋升生效后批次的**封存预测**评分（非事后反事实），两者分列。

### 5.3 晋升/回退记录

- **晋升 1 次**：候选1 在 dev-02（batch4）门控 PASS（Δmacro +0.1408、Δrecall_class4 +0.6333、
  precision_class4 1.0、Δrecall_class1 +0.0313、n=161、support c4/c1=30/64）→ 晋升，**只从
  dev-03（batch5）到达起生效**；门控批 dev-02 仍使用旧现役 `fd1e08b2…` 的封存预测，
  dev-03 起的封存模型为 `3065f554…`。
- 未晋升候选：候选2（dev-03 门控 REJECT，Δmacro 不足）、候选3（dev-05 门控 REJECT，
  Δrecall_class4 为负；该候选在六类均衡的 batch7 上 precision_class4=1.0 但 recall 下降）。
- **回退：0 次**（预算 1 次未使用）。晋升目标事件 dev-03 上回退检查：
  E2 `0.802838` > E0 `0.522500` - 0.02 ⇒ `ROLLBACK_NOT_TRIGGERED`；无回退发生。
- 触发码逐事件：dev-01 TRIGGERED、dev-02 TRIGGERED、dev-03 NO_TRIGGER、dev-04 TRIGGERED、
  dev-05 BUDGET_EXHAUSTED、dev-06 NO_FUTURE_SCORING_EVENT（见 result.json.trigger_records）。

## 6. r1 vs r2 对照（分列，不合并）

| 项目 | cycle r1（head-only，run `…200003Z-95c2f762`） | cycle r2（全层，run `…202231Z-c9782883`） |
|---|---|---|
| 预注册 sha256 | `sha256:f2c62a4c…ac9` | `sha256:ef367c5f…db70` |
| 候选更新范围 | 仅 w2/b2 | w1/b1/w2/b2（mean/scale 冻结） |
| 候选/门控 | 3 候选，0 PASS | 3 候选，1 PASS（候选1） |
| 晋升 | 0 | **1**（dev-02 → 生效 dev-03） |
| 回退 | 0（无可检查对象） | 0（已检查，未触发） |
| E0 六批等权均值 | 0.420265 | 0.420265（同一 E0） |
| E2 六批等权均值 | 0.420265（=E0） | **0.570607** |
| E2-E0 六批平均差 | 0.000000 | **+0.150343** |
| 旧域审计 macro（E0→E2） | 0.811809 → 0.811809 | 0.811809 → **0.977767** |
| 证据等级 | A_SIMULATED（batch3–8 已观察） | A_SIMULATED / **DEV_REPLAY**（batch4–8 已观察） |

## 7. 检查（23/23 PASS，节选）

- `preregistration_sha256_unchanged`：r2 计划运行前后 sha256 均为 `ef367c5f…db70`。
- `plan_equivalent_to_r1_frozen_rules`：15 个冻结段与 r1 深度相等，无差异；仅候选更新范围不同。
- `r1_untouched`：r1 计划 sha、r1 正式运行 result.json、r1 index.json、r1 两处代码在 r2 运行前后 sha 不变。
- `initial_artifacts_identical_and_frozen` / `e0_static_no_update`：两臂初始均 `fd1e08b2…c757`；E0 无候选/晋升。
- `locked_final_files_not_opened`：batch9/batch10 打开次数均为 **0**；`locked_final_metadata_only` PASS。
- `seal_before_label_release_all_events` / `current_batch_labels_not_used_for_prediction`：
  features(seq) < all-seals < labels < release；FeatureView 无标签。
- `negative_and_bypass_probes_rejected`：封存前取标签、伪造封存、缺臂、重复臂、跨事件封存、
  跨臂加载/状态转移、未到达事件访问、锁定终测特征/标签访问均被拒绝。
- `candidate_gate_batch_not_in_fit`：每个候选 fit 范围不含其门控批，候选在门控批到达前冻结。
- `candidate_full_layer_update`：3 个候选 w1/b1/w2/b2 均变化、mean/scale 与 parent 逐元素相等；
  `candidate_checkpoint_official_format`：官方格式 + 官方 `Model.load` + 官方 worker 加载通过。
- `promotion_effective_from_next_arrival_only` / `rollback_rule_evidence` / `budget_respected` /
  `trigger_records_complete` / `gate_evaluations_complete` / `shadow_and_post_promotion_scores_separated`：
  见第 5 节与 result.json。
- `data_roles_and_counts`（1349/340/8151）/ `metric_policy_selftest`（gas-fixed6-r2）/
  `no_qwen_no_cloud`：PASS。

## 8. 失败与保留证据

- 首次 r2 运行 `gas-mlp-e0e2-full-20261111T202128Z-05424ce3` 在 checks 阶段 FAILED：唯一失败项是
  负向探测 `locked_final_label_access` 的测试夹具参数顺序错误（期望 `LOCKED_UNIT_METADATA_ONLY`，
  实际触发 `UNKNOWN_UNIT`）。该运行 `result.json`（status=FAILED）与全部已写证据保留，未修改预注册
  计划；修正探测调用后重跑得到本报告使用的 `…202231Z-c9782883`。
- 无其他失败；未为了让门控 PASS 调整任何阈值或样本规则（r2 与 r1 规则逐字一致）。
- 合成夹具（`tests/unit/test_gas_mlp_e0e2_full.py`）7 项 PASS：全层改 w1/b1、mean/scale 冻结、
  官方格式可加载、门控 PASS 后仅下一批生效、回退必触发路径、r1 未被修改、batch9/10 未打开。

## 9. 结论（r2 独立结论，不与 r1 合并）

在 **A_SIMULATED / DEV_REPLAY** 的已观察批次开发回放中，全层续训候选产生了**可采纳的正向收益**：
候选1 通过 r1 同一套预注册门控（D2：Δmacro +0.1408、Δrecall_class4 +0.6333、prec4 1.0、
Δrecall1 +0.0313），晋升只从下一批生效；E2 六批等权均值 0.570607 vs E0 0.420265（**+0.150343**），
晋升后实际分（封存预测）在 dev-03..dev-06 分别为 +0.280338/+0.284331/+0.285138/+0.052250，
未触发回退，旧域审计未遗忘（0.811809→0.977767），class1 recall 未被牺牲。

**限制（必须随结论一起引用）**：
1. batch4–8 已被 T1/T6 观察，本周期是 DEV_REPLAY，**不是独立证据**；独立验证仍需 batch9/10
   （本轮锁定、打开 0）或官方 B 流。
2. 候选3 在 batch7（六类均衡）上出现 class4 recall 下降（门控已 REJECT）；T6 记录的 D3 型
   class4 误报（precision_class4 低）在 r2 的 D4 批次仍可见（E2 在 dev-04 的 class4 precision 0.0559），
   属下一周期建议范围，本轮未加变体/未改阈值。
3. 本轮仅 1 次晋升、3 个候选（预算 3），样本来自同一 A 包域；不得把 A_SIMULATED 成绩当作 B 包成绩。

## 10. 证据路径

```
configs/data_splits/gas_e0e2_mlp_full.json                     # r2 预注册计划
outputs/experiments/d1-mlp-e0e2/prereg_freeze_full.json        # r2 独立冻结记录
outputs/experiments/d1-mlp-e0e2/plan_validation_full.json      # r2 运行前校验（PASS）
outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/
  result.json  per_batch.json  per_batch_table.md  checks.json
  config/plan_snapshot.json  config/plan_original.json
  seals/arm-E0/  seals/arm-E2/  seals/candidates/
  candidates/<candidate_id>/checkpoint.npz + training.json
  arms/arm-E0/champion.npz  arms/arm-E2/champion.npz + previous_stable/
  ledgers/events.jsonl  ledgers/ledger.sqlite  ledgers/export/
  evidence/{negative_tests,bypass_tests,gate_evaluations,training_records,trigger_records,
            promotions,rollbacks,post_promotion,plan_equivalence,r1_integrity,
            data_identity,old_domain_audit}.json
  work/train/<candidate>/worker_job.json + worker_report.json  # 全层训练官方环境证据
  code_identity.json  environment.json  preregistration.json  swanlab_mapping.json
  diagnostics/summary.json
outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202128Z-05424ce3/  # 首次失败运行证据
docs/gas-mlp-e0e2-full.md                                      # 本文件
```
