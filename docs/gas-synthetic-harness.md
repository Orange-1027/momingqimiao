# 气体 Harness 合成闭环（D1 前置验收）

`scripts/run_gas_synthetic_loop.py` 用三批**人造事件**验收气体任务的 Harness 闭环：
封存、标签权限、门控判定与晋升/生效检查使用工程现有实现；预测器与训练器是可控制
的假件，只用来稳定覆盖 PASS / REJECT / KEEP 分支。

> 本记录是 **SYNTHETIC_ONLY 流程验收证据，不是模型效果证据**。不读真实气体数据、
> 不打开 batch9/10、不训练官方模型、不调用 Qwen。真实气体批次等本轮验收通过后另行接入。

## 复跑命令

在仓库根目录（`D:/zhixun-engine`）：

```powershell
$env:PYTHONUTF8='1'
cd D:/zhixun-engine
./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator lead
```

输出在 `outputs/experiments/system/gas/<experiment_id>/`，并通过
`outputs/experiments/system/gas/latest.json` 指向最近一次运行。

单场景调试可用 `--scenario candidate_pass|candidate_fail|rule_keep`；临时复跑可用
`--out-root <目录>`（不再写正式实验登记）。

## 三个夹具场景

| 场景 | 现役/候选 | 固定规则 | 门控 | 预期生效 |
|---|---|---|---|---|
| `candidate_pass` | 弱现役 / 强候选 | 第1批评分后 TRAIN | PASS | 第3批由候选担任现役 |
| `candidate_fail` | 强现役 / 弱候选 | 第1批评分后 TRAIN | REJECT | 第3批仍用原现役 |
| `rule_keep` | 强现役 / — | 已评分事件数未达下限，始终 KEEP | 无门控 | 不启动训练，第3批仍用原现役 |

三批事件固定为 `gas-syn-01`、`gas-syn-02`、`gas-syn-03`（unit `gas.syn.batch1..3`），
每批 150 个合成样本、128 维特征、1..6 六类各 25 个。

## 真实代码与假件的边界

- 真实 Harness：`ArrivalTracker`、`FeatureVault`、`LabelVault`、`SealRegistry`、
  `Arm.seal` / `Arm.promote_candidate`、`TrainingPlanAuthority`、
  `GateEvaluationAuthority`（`apply_decision_rule`）、`PromotionAuthority`、
  `post_promotion.attribute_post_promotion`、`Ledger` / `AccessAudit`。
- 可控假件：`SyntheticLabelProvider`（合成数据与答案）、`SyntheticAdapter`
  （强/弱预测器与假训练器）。假件不参与任何权限或门控判定。

## 提前取标签负向用例

每个场景在固定时点自动发起并留痕：

| 用例 | 时点 | 预期拒绝码 |
|---|---|---|
| `label_before_seal_current_batch` | 当前批到达后、任何预测封存前 | `NO_PREDICTIONS_SEALED` |
| `label_before_next_batch_arrival` | 当前批标签释放后、下一批到达前 | `EVENT_NOT_ARRIVED` |
| `feature_before_next_batch_arrival` | 同上（预测接口提前取下一批特征） | `EVENT_NOT_ARRIVED` |

拒绝写入 `ledgers/ledger.sqlite` 的 `access_log`、`ledgers/export/access_log.json`
与 `ledgers/events.jsonl` 的 `security_probe` 记录。

## 输出文件

- `event_log.md` / `event_log.json`：每批封存时机（trace 序号 + 模型摘要）、标签释放时机、
  固定规则 TRAIN/KEEP 及原因、门控与晋升结果、下一批实际使用的模型。
- `scenarios/<id>/result.json`：场景级完整证据、负向/绕过用例与逐项检查。
- `scenarios/<id>/seals/arm-E1/`：真实 Harness 封存文件（含模型 SHA-256）。
- `scenarios/<id>/ledgers/`：SQLite 账本、events.jsonl 与导出表。
- `config/snapshot.json`：门控规则、触发规则、夹具预期与事件计划。
- `code_identity.json`：参与本轮运行的代码与配置摘要。

## 测试

```powershell
$env:PYTHONUTF8='1'
cd D:/zhixun-engine
./.venv/Scripts/python.exe -m unittest tests.unit.test_gas_synthetic_loop -v
```

测试覆盖三条验收路径、封存摘要与生效时点、训练输入范围、提前取标签拒绝留痕、
KEEP 未训练、trace 可复现以及 CLI 复跑。

## 范围

- D0-4 冻结清单只读引用，运行前后 SHA-256 一致；历史产物不修改。
- 不打开真实预留批次、不训练官方模型、不调用 Qwen、不做 runner 重构或全量独立审计。
- 本轮通过后停止；接入真实气体批次需另行确认。
