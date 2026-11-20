# 气体闭环集成运行 + 晋升后持续监测与回滚（T13）

## Qwen 接入验证

气体闭环的诊断解释接口支持在 Windows 上复用 `trio login` 的全局凭据。
全局凭据仅用于 PyTRiO 官方 OpenAI 兼容入口。显式注入的环境变量或密钥文件优先。
以下命令在工程根目录执行，使用纯合成诊断和一次请求，无重试。

```powershell
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
$env:PYTRIO_BASE_URL = 'https://pytrio.com/api/openai/v1'
$env:PYTRIO_MODEL_ID = 'Qwen/Qwen3.8-27B'
$env:PYTRIO_APPROVED_ENDPOINTS = $env:PYTRIO_BASE_URL
$env:PYTRIO_APPROVED_MODELS = $env:PYTRIO_MODEL_ID
$env:PYTRIO_MAX_OUTPUT_TOKENS = '1536'
$env:PYTRIO_TIMEOUT_S = '55'
./.venv/Scripts/python.exe -B -X utf8 scripts/run_gas_closedloop_monitor.py --mode explain-smoke --llm-provider pytrio
```

合成模式不装载任何项目批次。结构、证据引用或服务异常时，按规则保留现役并记录原因。
授权发送 batch6 白名单聚合诊断后，可使用 `--mode explain-replay --llm-provider pytrio --allow-pytrio-batch6-summary`
回放已归档诊断，无需重跑训练。完整闭环的 `--mode real` 也支持相同 Provider 参数，单次仅在
batch6 的诊断解释环节调用。规则和独立门控负责训练、晋升及回滚。

> **证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES；不独立、不晋升正式平台模型、不写云端。**
> batch3–8 已被 T1/r2/T6/T12 等开发过程观察；本闭环运行是新 run-id 的 DEV_REPLAY，与 r1/r2
> 分列，不合并数字、不重跑 r1/r2、不修改其文件与结果。batch9/10 未读取（文件打开计数=0）。
> 合成回滚验证为 **SYNTHETIC_ONLY**（见 §7），只验证监测/回滚机制，不是模型成绩。

## 1. 交付范围

| 文件 | 作用 |
|---|---|
| `configs/data_splits/gas_closedloop_monitor_r1.json` | 运行前预注册（事件序、预算、门控沿用 r1/r2、晋升后监测 ALERT/ROLLBACK 规则、Qwen Mock 单场景、checks 清单） |
| `outputs/experiments/d3-closedloop/prereg_freeze_r1.json` | 预注册冻结记录（sha256 + 时间戳） |
| `src/zhixun_engine/learning/gate.py` | 通用门控记录（Lead 冻结的 gate_decision 字段契约；PASS=STAGE/REJECT，气体候选不产生 DEFER） |
| `src/zhixun_engine/harness/gas_closedloop_monitor.py` | 晋升后监测状态机（独立于候选门控）+ 合成流回滚验证 + Qwen 提案结构化护栏 |
| `src/zhixun_engine/harness/gas_closedloop_run.py` | 真实闭环执行器（数据源→封存→反馈→评分→诊断→解释/提案→训练→门控→晋升→监测→告警/回滚） |
| `scripts/run_gas_closedloop_monitor.py` | 入口（`--mode real` / `--mode synth-rollback`；运行前校验预注册 sha） |
| `tests/unit/test_gas_closedloop_monitor.py`、`tests/unit/test_learning_gate.py` | 合成夹具测试（监测规则、缺标签、ALERT/ROLLBACK、下一批生效、回滚摘要、Qwen 提案拒绝路径、门控契约） |
| `outputs/experiments/d3-closedloop/gas-closedloop-20261112T073411Z-412f22d6/` | **真实闭环运行证据** |
| `outputs/experiments/d3-closedloop/synth-rollback-20261112T070747Z-60be12ba/` | 合成流回滚验证（SYNTHETIC_ONLY） |
| `outputs/experiments/d3-closedloop/index.json` | 两次 run 与失败/被取代运行的索引 |

## 2. 预注册（运行前冻结）

- 预注册：`configs/data_splits/gas_closedloop_monitor_r1.json`
- **冻结 sha256：`sha256:7191e6e572b4e227e44b6c19874cd63c0472425315da9afc64af2f8893f250b0`**
  （19433 字节；冻结记录 `outputs/experiments/d3-closedloop/prereg_freeze_r1.json`，frozen_at `2026-11-12T07:01:16Z`）
- 事件序：D1..D6 = `gas-mlp-dev-01..06` = batch3..8；init_fit=batch1+batch2（1349 行，old_domain_b12 holdout 之外）；
  old_domain_audit 340 行；batch9/10 仅元信息。
- 预算：候选/事件 1、总候选 3、晋升 2、回滚 1；训练预设=**全层续训（r2 语义）**（5 epoch、lr=0.003、
  bs=128、seed=42、w1/b1/w2/b2 可训、mean/scale 冻结）；T12 回放预设已登记但**默认不启用**。
- 门控：**逐字沿用 r1/r2 冻结阈值**（support: n≥100、class4≥20、class1≥20；delta macro_f1 +0.02、
  class4 recall +0.05、class4 precision ≥0.25、class1 recall −0.10）。气体候选映射 PASS=STAGE、
  REJECT=REJECT，不产生 DEFER。
- 监测（独立状态机，不写入 gate_decision.decision）：指标固定键
  `support_share_c4`、`precision_c4`、`false_alarm_rate_c4`（分母=n−support_c4）、`class1_recall`、`macro_f1`；
  支持不足 → **DEFER**；缺标签/absent/score_only/delayed → **UNJUDGEABLE**（不伪造、不因缺标签回滚）。
  ALERT 任一：precision_c4<0.25、false_alarm_rate_c4>0.10、class1 召回相对 E0 同批（或晋升前现役）
  下降>0.10、macro_f1 < E0−0.02。ROLLBACK：ALERT 且（macro_f1 < max(E0, 晋升前现役)−0.02 或
  连续 2 个 ALERT 批次），从**下一批生效**，预算 ≤1，恢复上一 stable champion 的字节/权重/mean/scale/Adam。
- Qwen：MockProvider、零网络、单确定性场景（`closedloop-<unit>-explain`）；解释/提案只引用白名单
  evidence ID；提案经结构化/许可/预算/门控护栏校验（`validate_proposal`）且**不得直接晋升**。
- 依赖：T7 `harness/data_source.py`（real/mock 四类反馈）；T8 诊断
  `gas-diagnosis-batch56-20261112T062743Z-08e2e49c`；T9 `harness/drift_explainer.py`
  （`DriftExplainer.explain`）。

## 3. 真实闭环运行（官方 run）

- **run-id：`gas-closedloop-20261112T073411Z-412f22d6`**
- status **COMPLETED**，**26/26 checks PASS**，wall **22.44s**（本地 CPU，无 GPU/云）。
- 数据源：T7 real 源（batch3–8）；启动仅清单（startup 打开 0），每事件 `begin_event` 只取特征，
  封存核验通过后才 `read_feedback` 解析标签；负向探测（未封存取反馈 / 篡改 feature_hash /
  伪造 event_id / 访问 batch9）全部被拒。
- 训练：3 个全层续训候选，**逐字节复现 r2 候选1/2/3**（`3065f554…`、`0932d0a6…`、`eae6812b…`）；
  候选1 在 D2 门控 PASS → **晋升 effective D3**；候选2（D3 门控）、候选3（D5 门控）均 REJECT 不晋升。
- batch9/batch10：`begin_event` 被拒（`LOCKED_UNIT_FORBIDDEN`）；构建的 batch9/10 文件路径打开计数 **0**，
  审计中无 batch9/10 记录。

### 3.1 逐批表（E0 = 静态官方 MLP；E2 = 触发式全层续训冠军）

| 事件 | batch | n | E0 Macro-F1 | E2 Macro-F1 | E2−E0 | E2 class4 precision | E2 class4 recall | E2 class1 recall | 门控 | 晋升 | 监测 | 回滚 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| gas-mlp-dev-01 | batch3 | 1586 | 0.593897 | 0.593897 | +0.000000 | 0.0000 | 0.0000 | 0.9863 | — | — | — | — |
| gas-mlp-dev-02 | batch4 | 161 | 0.489335 | 0.489335 | +0.000000 | 0.0000 | 0.0000 | 0.5156 | PASS | **PROMOTED → D3** | — | ROLLBACK_NOT_TRIGGERED |
| gas-mlp-dev-03 | batch5 | 197 | 0.522500 | **0.802838** | +0.280338 | 0.9545 | 0.9130 | 1.0000 | REJECT | GATE_REJECT | **OK** | — |
| gas-mlp-dev-04 | batch6 | 2300 | 0.322759 | **0.607090** | +0.284331 | **0.0559** | 0.8276 | 0.9494 | — | — | **ALERT** | 未触发（记录并继续） |
| gas-mlp-dev-05 | batch7 | 3613 | 0.326685 | **0.611823** | +0.285138 | 0.8659 | 0.3038 | 0.9954 | REJECT | GATE_REJECT | **OK（恢复）** | — |
| gas-mlp-dev-06 | batch8 | 294 | 0.266411 | 0.318661 | +0.052250 | 0.6667 | 0.1818 | 1.0000 | — | — | **OK** | — |

### 3.2 晋升 / 告警 / 回滚记录

- 晋升：`e2-full-cand-gas-mlp-dev-01-1`（`3065f554…`）在 dev-02 门控 PASS，仅从 **dev-03 生效**；
  previous champion=`fd1e08b2…`（D0-4 冻结官方 MLP）。
- 门控 REJECT：候选2（dev-03 门控，首失败见 `gates/*.json`）、候选3（dev-05 门控）；均未晋升。
- **D4 batch6 监测 ALERT**：命中 `precision_c4_low`（0.0559 < 0.25）与 `false_alarm_rate_high`
  （0.1783 > 0.10）两条；`class1_recall` 0.9494（相对 E0 下降 0.0，未命中）；macro_f1 相对 E0
  为 +0.2843（未命中）。**回滚条件不满足**：macro_f1 0.6071 > max(E0 0.3228, 晋升前现役 dev-02 的
  0.4893) − 0.02 = 0.4693；且仅 1 个 ALERT 批次（非连续 2 次）→ `ROLLBACK_CONDITIONS_NOT_MET`，
  记录并继续（符合 r2 期望）。
- **D5 batch7 恢复 OK**：precision 0.8659、false_alarm 0.0122、class1 0.9954、Macro-F1 0.6118。
- **D6 batch8 OK**；全程 **无 ROLLBACK 执行**（回滚预算 1 保留），与 r2 期望一致。
- 监测记录声明 `gate_decision_untouched=true`；`gate_decision.decision` 仅 STAGE/REJECT，ALERT/ROLLBACK
  只存在于监测状态机（checks `monitoring_separate_from_gate` PASS）。

### 3.3 r2 期望事实对齐（checks 全部 PASS）

| 期望（Lead 复算） | 本次运行实际 | 结果 |
|---|---|---|
| r2 候选1/2/3 sha 逐字节 | `3065f554…` / `0932d0a6…` / `eae6812b…` | PASS |
| E2 逐批 Macro-F1 与 r2 封存逐位一致 | dev-03..06 = 0.802838 / 0.607090 / 0.611823 / 0.318661 | PASS |
| D3 无告警 | OK | PASS |
| D4 batch6 精确率+误报率双告警且不满足回滚 | ALERT（2 条命中），rollback 未触发 | PASS |
| D5 恢复 | OK | PASS |
| D6 正常 | OK | PASS |
| 监测只从晋升生效批开始 | 监测记录恰为 dev-03..06 | PASS |
| batch9/10 打开 0 | 文件打开计数 0、无审计记录 | PASS |

## 4. 诊断与 Qwen 解释/提案（T8/T9 引用，仅参考）

- T8：`outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/`；
  本 run 的 `diagnosis/` 已复制 `gas.batch5/gas.batch6` 的 `diagnosis.json`+`drift_evidence.json`
  并写 `diagnosis/index.json`（含 sha、顶层键、evidence IDs）。
- 诊断顶层键当前含 `schema/batch/evidence_class/data_quality/input_drift/performance/evidence_registry/
  flags/physical_hypotheses/quality/reference/input/support/trigger_hint/computed_at/contract_problems`
  （旧键 `data_quality/input_drift` 仍在，属兼容冗余；新键 `quality/reference/input/support/trigger_hint`
  齐全，T9 校验时 legacy 字段按白名单处理，未伪造缺失键）。
- T9：`DriftExplainer.explain(...)` + MockProvider（单确定性场景），解释记录、`validation`、
  `applied_suggested_action` 落盘到 `explanations/<unit>/`；本 run 引用 T8 evidence ID：
  **batch5 引 5 个 / batch6 引 7 个**（均为 registry 子集，`cited_subset_of_registry=true`）。
- Qwen 提案（`KEEP`）经 `validate_proposal` 护栏校验（actions/证据白名单/预算/直晋升拒绝）后记录；
  `promotion_performed=false`、`execution_performed=false`；主决策仍由预注册规则+已登记预设决定。

## 5. 合成流回滚验证（SYNTHETIC_ONLY）

- **run-id：`synth-rollback-20261112T070747Z-60be12ba`**，14/14 checks PASS。
- 场景：批次1 未晋升 → 批次2 晋升（SYNTHETIC_FIXTURE_PROMOTION）后正常 → 批次3 误报暴涨
  → `false_alarm_rate_high` 告警 + macro 条件满足 → **ROLLBACK 触发** → **批次4 生效**，
  sealed model sha = 恢复的 stable champion sha、状态摘要（权重/mean/scale/Adam）一致；
  absent/score_only → UNJUDGEABLE 不告警不回滚；小样本批次 → DEFER；监测与门控分离。
- 该 run 用于验证机制，不参与 r2 数值对齐；证据类别 SYNTHETIC_ONLY。

## 6. 与 r1/r2 的关系

- r1/r2 计划与 r2 运行结果**未修改**：checks `r1_r2_untouched` PASS（前后 sha 逐位一致）。
- 本 run 是新 run-id 的 DEV_REPLAY；逐批表/晋升/监测数字均独立列出，**不与 r1/r2 混表**。
- E2 数值与 r2 封存结果对齐只用于校准（候选逐字节一致），不代表新的独立证据。

## 7. 复现命令（Windows PowerShell 5.1）

```powershell
# 环境：logs/set_env.ps1 设置 ZHIXUN_DATA_ROOT / PYTHONUTF8；含中文路径时用 UTF-8 BOM 的 .ps1 包装
cd D:/zhixun-engine
$env:PYTHONUTF8='1'
# 测试
./.venv/Scripts/python.exe -X utf8 -m unittest tests.unit.test_gas_closedloop_monitor tests.unit.test_learning_gate -v
# 合成回滚验证（SYNTHETIC_ONLY）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_closedloop_monitor.py --mode synth-rollback --operator lead
# 真实闭环（A_SIMULATED/DEV_REPLAY；需 T7/T8/T9 就绪）
./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_closedloop_monitor.py --mode real --operator lead `
    --worker-python ./.venv-d01/Scripts/python.exe
```

入口会先校验预注册 sha256 与冻结记录一致；真实模式写入 `outputs/experiments/d3-closedloop/<run-id>/`。

## 8. 证据文件

```
outputs/experiments/d3-closedloop/gas-closedloop-20261112T073411Z-412f22d6/
  result.json  per_batch.json  per_batch_table.md  checks.json  preregistration.json
  code_identity.json  environment.json  swanlab_mapping.json
  seals/  candidates/  gates/  monitoring/  explanations/<unit>/{explanation,validation,binding,evidence_pack}.json
  diagnosis/{index,gas.batch5/diagnosis.json,gas.batch6/diagnosis.json}
  evidence/run_evidence.json  ledgers/{events.jsonl,ledger.sqlite,export/}
  arms/（E0/E2 champion 与 previous_stable）  audit/
outputs/experiments/d3-closedloop/synth-rollback-20261112T070747Z-60be12ba/
outputs/experiments/d3-closedloop/index.json
```

## 9. 未完成项 / 限制

1. **Qwen 仅 MockProvider**：零云端、零真实 Qwen；真实平台 token/回执与端到端 Qwen 决策未验证（按任务要求
   本轮不得调用真实 Qwen）。主决策全部来自预注册规则+已登记训练预设。
2. **诊断只覆盖 batch5/batch6**（T8 当前产出范围）：其余批次未伪造诊断/解释，仅记录 `diagnosis_available=false`。
3. **候选门控是本地 r1/r2 冻结语义**（`learning/gate.py` 记录 + PASS/REJECT 映射）；未接正式平台门控/SDK。
4. **真实 run 未触发回滚**（r2 期望即如此）；回滚机制由 SYNTHETIC_ONLY 合成流验证；真实数据下的
   告警→回滚→恢复尚未在真实 dev 批上发生，不能外推。
5. **监测规则阈值**来自任务书/Lead 给定值（precision<0.25、FPR>0.10 等），未做零假设校准；下周期可用
   r2 封存分布复核阈值合理性（不在本轮修改预注册）。
6. batch3–8 已被观察，**DEV_REPLAY 非独立证据**；结论不得作为正式晋升依据。
7. T14 的最终整合材料引用本 run 时，需同时保留“DEV_REPLAY + Mock Qwen”限制说明。
