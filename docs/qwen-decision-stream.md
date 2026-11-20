# 真实 Qwen 决策接入统一 stream 入口（SYNTHETIC_ONLY 联调 + 真实证据 fail-closed）

> 证据类别：`SYNTHETIC_ONLY`（合成夹具事件）+ `A_SIMULATED`（气体真实漂移回放的授权守卫验证）。
> 本文的「真实 Qwen」指走真实 PyTRiO `Qwen/Qwen3.8-27B` 完成推理；但上下文只是合成聚合证据，
> **不是平台评测成绩、不是真实数据决策质量证据**，也不得当作 `PLATFORM` 证据。
> 本轮真实调用预算：**≤2 次逻辑请求、≤4000 Token，实际用满 2 次 / 3135 Token，之后不再发起真实调用**。

## 0. 结论摘要

| 项 | 结果 | 证据 |
|---|---|---|
| 决策入口 | `scripts/run_unified_harness.py stream --decision-policy qwen` 直接驱动真实 Qwen；`mock`/`rule` 仍可用 | `run_unified_harness.py`、`harness/live_runner.py` |
| 真实 Qwen 合成联调 | **PASS**：真实 Qwen 第 1 个事件给 `TRAIN` → 五级校验 → `PERMIT` → 候选训练 → 下一事件前向 `GATE PASS` → 晋升（decided=事件2，effective=事件3） | `outputs/experiments/d5-qwen/syn-qwen-real-r1/` |
| Qwen 第 2 次调用 | `KEEP`（理由：性能无改善、已有候选等待门控）；事件 3–5 预算耗尽 → 零网络规则回落 | 同上 `result.json` / `decisions/` |
| 同配置 rule 对照（零网络） | `syn-rule-control-r1` 与真实 Qwen run **语义摘要完全相同**（候选/门控/晋升/逐事件指标/预算一致），差异只在决策来源与预算回退 | `outputs/experiments/d5-qwen/syn-qwen-vs-rule-comparison.md` |
| 真实证据 fail-closed | **PASS**：气体 batch3–8（`A_SIMULATED`）+ `--decision-policy qwen` → 6/6 事件零网络 `RULE_FALLBACK`（`EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`），`qwen_calls=0`，语义摘要与已验收 rule 基线**完全相同** | `outputs/experiments/d5-qwen/gas-qwen-failclosed-r1/` |
| Mock 零网络对照 | `--decision-policy mock` 在真实聚合证据上走完「提案→许可→候选→门控」，与 rule 基线唯一差异：第 3 个候选训练时点 dev-03 vs dev-04；指标轨迹一致、成本 −90 train steps | `outputs/experiments/d5-qwen/gas-mock-compare-r1/`、`gas-mock-vs-rule-comparison.md` |
| 授权硬约束 | 真实项目诊断摘要外发**仍未授权**：`A_SIMULATED`/真实源默认零网络回落；只有合成源 + `SYNTHETIC_ONLY` 才允许外发；两者不一致 fail-closed | `result.llm.authorization` / `decisions/*-qwen-guard.json` |
| 回归任务（B/C）通用性 | 证据包对回归任务降级为 RMSE/高估聚合摘要（无混淆矩阵），不报错；`qwen`/`mock` 对任意 drift 配置可用。**已实测**：B 轴承 r1 `--decision-policy mock` 走通提案→许可→候选→门控（DEFER）；C 发动机 r1 `--decision-policy qwen` 真实证据 12/12 事件零网络回落 | `outputs/experiments/d5-qwen/bearing-mock-compare-r1/`、`engine-qwen-failclosed-r1/` |

## 1. 真实 Qwen 合成决策链（`syn-qwen-real-r1`）

命令（真实调用需已获准合成证据外发，并设 `ZHIXUN_LLM_ENABLE_LIVE=1`）：

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8 = '1'
$env:ZHIXUN_PYTRIO_PYTHON = '<已登录 pytrio 的解释器路径>'   # 运行时注入，不写死到源码
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\synthetic_qwen_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id syn-qwen-real-r1 `
  --decision-policy qwen
# 预期：COMPLETED；resources.qwen_calls=2；decisions 中事件1=TRAIN(PYTRIO)、事件2=KEEP(PYTRIO)、
#       事件3-5=RULE_FALLBACK(BUDGET_EXHAUSTED)；存在 PERMIT/TRAIN/GATE/promotion 证据链。
```

运行结果（`outputs/experiments/d5-qwen/syn-qwen-real-r1/result.json`）：

| 项 | 值 |
|---|---|
| status | `COMPLETED`（checks 20/20 PASS） |
| config | `configs/drift/synthetic_qwen_r1.json`，policy=qwen，`max_qwen_calls=2`，`max_qwen_tokens=4000` |
| config_sha256 | `7f285b4c7a14707b26326ae3b082f573d4343240e395b29f3dad469bdd8609cf` |
| 实际事件源 | `synthetic_live_source`（`source.kind`），`evidence_class=SYNTHETIC_ONLY`，`evidence_class_source_consistent=PASS` |
| Qwen 调用 | 2 次逻辑请求，0 次重试；prompt 1408+1484、output 124+119、合计 **3135 Token** |
| finish_reason | 两次均 `stop`，严格 JSON，无截断 |
| 训练预算 | 候选 1/2、晋升 1/1、回滚 0/1 |

### 1.1 决策链证据

| 阶段 | 证据文件 | 关键值 |
|---|---|---|
| DECIDE（Qwen 提案） | `decisions/syn-dev-01.json`、`decisions/syn-dev-01-proposal.json`、SQLite `proposals` 表 | `decision=TRAIN`、`source=PYTRIO`、`preset_id=synthetic-preset`、`reason_code=OK`、`validated=true`；证据 ID 2 条均为 `diagnosis.evidence_ids` 子集；模型理由原文："SYNTHETIC_ONLY 联调场景下，选择 TRAIN 以验证已登记预设的训练候选生成及下一事件前向门控语义。" |
| PERMIT（训练许可） | `ledgers/ledger-export/training_permits.json` | `permit-cand-A-1-1`：事件 `syn-dev-01`，拟合事件 `["init_fit","syn-dev-01"]`，360 样本，preset `synthetic-preset`，预算快照 `used_candidates_before=0 / max=2` |
| TRAIN（候选训练） | `candidates/cand-A-1-1/artifact.json` | sha256 `db05466a34311203983418e26168308f657fe1106bf5b41b8b9d3e1d96eacd7f`，360 steps（合成预设 1 epoch 占位） |
| GATE（下一事件前向门控） | `gates/cand-A-1-1.json` | 事件 `syn-dev-02`：`PASS`（`GATE_PASS`），候选 Macro-F1 0.8366 vs 当批现役 0.5049，Δ=+0.3317，support=160 |
| EFFECT（晋升生效） | `result.json.promotions`、`state/state.json` | decided=`syn-dev-02`，effective=`syn-dev-03`；`5ec2aa28…` → `db05466a…` |
| 生效后逐事件指标 | `result.json.per_event` | dev-03/04/05 的 E2−E0 Δ Macro-F1 = **+0.3408 / +0.3606 / +0.3196**（E0 为静态官方 MLP，E2 为晋升后的合成候选） |

第 2 次调用的模型提案（事件 2）：

```json
{
  "decision": "KEEP",
  "preset_id": null,
  "evidence_ids": ["ev-syn-dev-02-perf.macro_f1", "ev-syn-dev-02-perf.accuracy"],
  "reason": "当前性能无改善（delta=0），且已有候选处于 PROMOTION_PENDING，需等待下一事件前向门控验证，故保持现状。",
  "source": "PYTRIO",
  "status": "PROPOSED",
  "reason_code": "OK"
}
```

事件 3–5 的 `reason_code=BUDGET_EXHAUSTED` 是**预算纪律的预期行为**（第 3 次逻辑请求不发出）：
守卫在调用 Provider 之前返回，`network_used=false`，执行器回落规则。

### 1.2 每次调用的登记（`decisions/qwen_calls.jsonl`）

| call | 事件 | 证据包估算 | prompt_tokens | output_tokens | total | finish | prompt_sha256（前 16） |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | syn-dev-01 | 837 | 1408 | 124 | 1532 | stop | `670cb9d6ae620403` |
| 2 | syn-dev-02 | 895 | 1484 | 119 | 1603 | stop | `d2014c7b5a5fc4d6` |

Provider 侧脱敏审计：`audit/native_provider_audit.jsonl`（只记录 mode/max_tokens/status/usage/latency，
`credentials_logged=false`）；凭据只由 PyTRiO SDK 在桥接解释器内加载，未进入工程进程或任何证据文件。
引擎侧报告：`decisions/qwen_usage.json` 与 `audit/qwen_usage.json`。

### 1.3 同配置 rule 对照（零网络）

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8 = '1'
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\synthetic_qwen_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id syn-rule-control-r1 --decision-policy rule
```

对照结果（`syn-rule-control-r1` vs `syn-qwen-real-r1`，同 config/同事件/同预算）：

| 事件 | rule 决策/来源 | Qwen 决策/来源 | rule E2 / Δ | Qwen E2 / Δ |
|---|---|---|---|---|
| syn-dev-01 | TRAIN / RULE | TRAIN / **PYTRIO**（真实提案） | 0.4820 / +0.0000 | 0.4820 / +0.0000 |
| syn-dev-02 | KEEP / RULE | KEEP / **PYTRIO** | 0.5049 / +0.0000 | 0.5049 / +0.0000 |
| syn-dev-03 | KEEP / RULE | KEEP / RULE_FALLBACK（BUDGET_EXHAUSTED） | 0.8677 / +0.3408 | 0.8677 / +0.3408 |
| syn-dev-04 | KEEP / RULE | KEEP / RULE_FALLBACK | 0.8356 / +0.3606 | 0.8356 / +0.3606 |
| syn-dev-05 | KEEP / RULE | KEEP / RULE_FALLBACK | 0.8861 / +0.3196 | 0.8861 / +0.3196 |

**语义摘要完全相同**（`6945dd34bd50b05dcc9b74613b3e809096be61a62d1c5beb2dcfc4bbb098cfa3`）：
候选训练（cand-A-1-1，360 steps）、门控 PASS、晋升（decided=dev-02，effective=dev-03）、
逐事件指标与预算使用完全一致。差异只在事件 1–2 的决策来源（真实 Qwen 采用）与事件 3–5 的
预算耗尽回退；成本差为 2 次真实调用/3135 Token vs 0。
完整对照：`outputs/experiments/d5-qwen/syn-qwen-vs-rule-comparison.md`（JSON 同名 .json）。

## 2. 证据包（≤900 token，聚合且最小化）

由 `adapters/llm/live_decision.py::LiveQwenDecisionEngine.build_evidence_pack` 从
`diagnosis + row.scores/supports + menu + history + budget` 构造；实际 run 的
`decisions/<event>-qwen-proposal.json` 保存完整证据包（脱敏，无逐样本数据）。字段：

| 字段 | 内容 |
|---|---|
| `performance` | E2/E0 主指标、Δ、支持数、任务关键子指标；`performance.misclassification` 为 E2 逐类错分（`per_class`：support/recall/precision/f1/misclassified）+ `confusion_matrix`（行=真值、列=预测）+ `top_confusions`；逐类口径来自封存预测与已释放标签的通用计算，不改变门控口径 |
| `input_drift` | `status`、`n_rows`、`n_features`、`top_features`（逐特征 mean/abs_mean/std，最多 5 个）+ 任务驱动原有漂移统计 |
| `trigger_hint` | 任务诊断提供的触发提示（数值聚合，不替代规则决策） |
| `event_history` | 最近 4 个已评分事件的 E2/E0 主指标 |
| `candidate_history` | 最近候选结果：`preset`、`status`、门控决定、Δmacro-F1、生效事件 |
| `budget_remaining` | 候选/晋升/回滚已用与上限、Qwen 调用/Token 已用与上限 |
| `menu` | `actions` + `presets[{preset_id, description}]`（描述取自**本 run 配置** `fit_rule.presets[].description`，不依赖 `configs/llm/menu.json` 旧菜单） |
| `evidence_ids` | 严格是 `diagnosis.evidence_ids` 的非空子集（≤8 条） |

脱敏示例（真实 run 事件 1 证据包节选，完整文件见 `decisions/syn-dev-01-qwen-proposal.json`）：

```json
{
  "schema": "zxe-live-qwen-evidence/1.0",
  "pack_id": "e590c6eb8a86f988",
  "task_key": "A",
  "event_id": "syn-dev-01",
  "event_index": 1,
  "evidence_class": "SYNTHETIC_ONLY",
  "data_scope": "aggregate_only",
  "performance": {
    "metric": "macro_f1_fixed6", "E2": 0.482, "E0_static": 0.482, "delta": 0.0,
    "support": 160, "accuracy": 0.4875,
    "misclassification": {
      "source": "sealed_predictions",
      "labels": ["class1", "class2", "class3", "class4"],
      "confusion_matrix": [[24, 18, 0, 0], [0, 13, 20, 0], [0, 0, 19, 18], [26, 0, 0, 22]],
      "row_true_col_pred": true, "n_samples": 160, "n_errors": 82, "error_rate": 0.5125,
      "per_class": [{"class": "class1", "support": 42, "recall": 0.5714,
                     "precision": 0.48, "f1": 0.5217, "misclassified": 18}],
      "top_confusions": [{"true": "class4", "pred": "class1", "count": 26}]
    }
  },
  "input_drift": {"status": "OBSERVED", "n_rows": 160, "n_features": 4,
                  "top_features": [{"feature": "f1", "mean": 0.5158, "abs_mean": 0.5158, "std": 0.296}]},
  "candidate_history": {"candidates": []},
  "budget_remaining": {"candidates_used": 0, "candidates_limit": 2,
                       "promotions_used": 0, "promotions_limit": 1,
                       "qwen_calls_used": 0, "qwen_calls_limit": 2,
                       "qwen_tokens_used": 0, "qwen_tokens_limit": 4000},
  "menu": {"actions": ["KEEP", "TRAIN"],
           "presets": [{"preset_id": "synthetic-preset",
                        "description": "合成联调预设：1 epoch 的合成训练占位（只验证决策链/门控语义，不产生真实生产制品）",
                        "epochs": 1}]},
  "evidence_ids": ["ev-syn-dev-01-perf.macro_f1", "ev-syn-dev-01-perf.accuracy"],
  "_token_estimate": 837
}
```

约束与实现保证：

- **≤900 token**：构造后按保守估算（CJK 1 token/字、其余 1/3 token/字）压缩；只裁可选项，
  逐类错分/混淆矩阵/输入漂移/预算/菜单/证据 ID 保留；压不下时以 `EVIDENCE_PACK_OVERSIZE`
  零网络回落，不发送超限证据。实际两次调用的证据包估算为 837/895 token。
- **不含 rule_decision**：本地 `decisions/<event>-proposal.json` 有 `rule_decision` 字段仅作
  对照记录，明确标注「不进入发给模型的外发证据包」；Qwen 证据包里不含规则建议动作。
- **无逐样本数据**：不包含逐样本特征、标签、门控批标签、原始数据路径；`data_scope=aggregate_only`。
- **菜单描述**：来自本 run 的 `configs/drift/<config>.json` 的 `fit_rule.presets[].description`
  （气体 r1/r4、轴承、发动机各自配置），不读取 `configs/llm/menu.json` 的旧 gas 预设。
- **回归任务（B/C）**：无 `classes/confusion_matrix` 时 `performance.misclassification` 降级为
  `regression_error_summary`（RMSE/E0 RMSE/relative_delta/MAE/高估率/P95/最差组），不报错。

## 3. 授权矩阵与 fail-closed

`LiveQwenDecisionEngine` 的守卫顺序（**全部在网络之前**，失败即返回结构化
`status=BLOCKED` + `reason_code`，由执行器回落规则并落账）：

| 证据类别声明 | 实际事件源身份 | 默认（未设授权开关） | `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1` |
|---|---|---|---|
| `SYNTHETIC_ONLY` | 合成源（`synthetic_live_source`） | 允许调用（仍需 `ZHIXUN_LLM_ENABLE_LIVE=1` + 预算） | 允许（同上） |
| `A_SIMULATED`/真实 | 真实源（如 `gas_two_phase_real_source`） | **零网络回落** `EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED` | 允许调用（仍需预算；授权外发前必须先获队长/团队的明确授权） |
| `SYNTHETIC_ONLY` | **真实源** | 零网络回落 `EVIDENCE_CLASS_SOURCE_MISMATCH`（配置声明与实际源不一致 → fail-closed） | 仍回落（不一致本身不可授权绕过） |
| `A_SIMULATED`/真实 | **合成源** | 零网络回落 `EVIDENCE_CLASS_SOURCE_MISMATCH` | 仍回落 |
| 任意 | 判定事件不可判 | `EVENT_UNJUDGEABLE`（零网络，直接规则 KEEP） | 同 |
| 任意 | `ZHIXUN_LLM_ENABLE_LIVE!=1` | `LIVE_CALLS_DISABLED`（零网络） | 同 |
| 任意 | Provider 未就绪 | `PROVIDER_NOT_CONFIGURED`（零网络） | 同 |
| 任意 | 调用/Token 预算耗尽 | `BUDGET_EXHAUSTED`（零网络） | 同 |
| 任意 | `preset_id ∉ config.fit_rule.presets` | 提案校验拒绝（`PRESET_NOT_REGISTERED_IN_FIT_RULE`）；`_maybe_train` 双层再拒绝，绝静默回退第一个预设 | 同 |

**实际源身份来源**：`live_runner._describe_source` 读取运行时 `source.kind` 与
`driver.source_checks()["kind"]`，不信任 `config.evidence_class`；不一致时 run 级检查
`evidence_class_source_consistent` 也会 FAIL。

### 3.1 真实证据 fail-closed 运行（`gas-qwen-failclosed-r1`）

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8 = '1'
# 不设 ZHIXUN_LLM_ENABLE_LIVE、不设 ZHIXUN_PYTRIO_PYTHON、不设 ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\gas_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id gas-qwen-failclosed-r1 `
  --decision-policy qwen
# 预期：COMPLETED；qwen_calls=0；6/6 事件 RULE_FALLBACK/EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED；
#       semantic_digest 与 d4-stream/gas-stream-r1-20261112T143000Z 完全相同。
```

| 项 | 结果 |
|---|---|
| status / checks | `COMPLETED`，checks 20/20 PASS |
| 事件源身份 | `kind=real`、`config_kind=gas_two_phase`、`driver_source_checks_kind=gas_two_phase_real_source`、`synthetic=false` |
| 每事件决策 | 6/6 `RULE_FALLBACK`，`reason_code=EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`（守卫 `network_used=false`） |
| qwen_calls / qwen_tokens | **0 / 0** |
| guard_blocks | 6 条（事件 1–6），`blocked_reason_codes=["EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED"]` |
| 语义摘要 | `a42abf50b9ff8ff1a6f2a715a6ad5102a7a82eddb14885d61a2931bfdc586df0`，与已验收 rule 基线**完全相同**（fail-closed 等价于规则路径） |
| 候选/晋升 | 与 rule 基线一致：3 候选，`cand-A-1-1` 门控 PASS、晋升（decided=dev-02，effective=dev-03） |

守卫证据：`decisions/<event>-qwen-guard.json`、`decisions/qwen_usage.json`、`result.json.llm`。

## 4. Mock 零网络对照（真实聚合证据上的执行能力证明）

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8 = '1'
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\gas_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id gas-mock-compare-r1 `
  --decision-policy mock
```

对照对象：已验收 rule 运行 `outputs/experiments/d4-stream/gas-stream-r1-20261112T143000Z`（未重跑）。

| 候选 | rule 训练时点 | mock 训练时点 | rule 门控 | mock 门控 | rule steps | mock steps |
|---|---|---|---|---:|---:|
| cand-A-1-1 | dev-01 后 | dev-01 后 | `GATE_PASS` | `GATE_PASS` | 195 | 195 |
| cand-A-2-2 | dev-02 后 | dev-02 后 | `GATE_FAILED:delta_macro_f1` | `GATE_FAILED:delta_macro_f1` | 205 | 205 |
| cand-A-3-3 | — | **dev-03 后**（rule 事件3为 KEEP，mock 提案 TRAIN） | — | `GATE_FAILED:class4_precision` | — | **325** |
| cand-A-4-3 | **dev-04 后** | — | `GATE_FAILED:delta_recall_class4` | — | **415** | — |

- **差异**：mock 把第 3 个候选从「dev-04 后」提前到「dev-03 后」（训练样本更少：325 vs 415 steps），
  门控分别在 dev-04/dev-05 均 REJECT；晋升链与逐事件 E2/E0 Macro-F1（含 Δ）**完全一致**，
  监控触发（dev-04 ALERT）一致；总训练步数 815 → 725（−90，−11.04%），训练秒 1.74 → 1.52。
- 完整逐事件决策差异表（决策/来源/preset/生效事件/Δ）：`outputs/experiments/d5-qwen/gas-mock-vs-rule-comparison.md`
  （机器可读：`gas-mock-vs-rule-comparison.json`）。
- 定位说明：**mock 不是真实 Qwen 调用证据**，只证明「真实聚合证据 → 提案 → 五级校验 → 训练许可 →
  候选训练 → 前向门控」的执行链路可用；真实 Qwen 的决策质量证据只有合成 run（§1）。

## 4.1 回归任务（B/C）与任意 drift 配置的通用性

同一入口/引擎对回归任务直接可用（证据包自动降级为 RMSE/高估摘要，菜单描述来自各自配置）：

```powershell
# B 轴承：真实证据 + Mock 决策（零网络）——验证提案→许可→候选→门控在回归任务可执行
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task B --config configs\\drift\\bearing_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id bearing-mock-compare-r1 --decision-policy mock
# C 发动机：真实证据 + qwen 策略——验证回归任务上授权守卫同样零网络 fail-closed
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task C --config configs\\drift\\engine_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id engine-qwen-failclosed-r1 --decision-policy qwen
```

| run | 任务 | 结果 |
|---|---|---|
| `bearing-mock-compare-r1` | B 回归（RMSE） | `COMPLETED`，checks 14/14；3/3 事件 `TRAIN/MOCK_PROVIDER`（preset `continuation-lr0.0003` 来自 bearing 配置）→ 候选 `cand-B-1-1`（832 steps）→ 门控 `DEFER(GATE_SUPPORT_INSUFFICIENT)`（533 样本/1 独立单位）；`qwen_calls=0` |
| `engine-qwen-failclosed-r1` | C 回归（RMSE） | `COMPLETED`，checks 20/20；12/12 事件 `RULE_FALLBACK/EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED`（guard 12 条、`network_used=false`）；`qwen_calls=0`；与 C rule 基线同为 `MAINTAIN`、无晋升 |

说明：B/C 的 Qwen 证据包把 `performance.misclassification` 降级为
`regression_error_summary`（E2/E0 RMSE、relative_delta、MAE、高估率/P95、最差组），
不会因缺少 `classes/confusion_matrix` 报错；`reason_code`/guard 行为与 A 任务一致。
真实 Qwen 在 B/C 上的调用仍受真实证据外发授权约束（未授权 → 零网络）。

## 5. 调用预算登记（本轮真实调用）

| # | 时间（UTC） | run | 用途 | 逻辑请求 | prompt / output / total tokens | finish_reason | 结果 |
|---:|---|---|---|---:|---|---|---|
| 1 | 2026-11-12T13:58:18Z | `syn-qwen-real-r1` | 合成证据事件 1 决策 | 1 | 1408 / 124 / 1532 | stop | `TRAIN`，经五级校验采纳 → PERMIT/候选 |
| 2 | 2026-11-12T13:58:45Z | `syn-qwen-real-r1` | 合成证据事件 2 决策 | 1 | 1484 / 119 / 1603 | stop | `KEEP`，采纳 |
| **合计** | | | **2 / 2**（硬上限 2；未超） | **2** | **2892 / 243 / 3135**（≤4000） | | 0 次重试、0 次失败请求 |

历史轮次（`docs/qwen-native-sdk.md` §3）已用 3 次（结构 probe + 合成诊断 + 1 次 SDK 首轮失败）；
**本轮之后不再发起真实调用**。授权后补跑需另行批准预算，并用 §3 同样的 `--decision-policy qwen`
一条命令即可；成本可先由证据包估算（本次 837/895 token）+ 输出预算（≤1024 token/次）预估。

## 6. 合成夹具接线修复（本轮发现并修复的入口 bug）

发现：此前 `stream --config configs/drift/synthetic_fault_r1.json` 只按 `task_key` 加载真实
`GasStreamDriver`，忽略 `config.source.kind=synthetic_fixture`，实际读取真实 gas batch3–8 数据却把
`evidence_class` 标成 `SYNTHETIC_ONLY` —— 会让真实聚合证据被误标合成、破坏授权约束。
证据保留：`outputs/experiments/d5-qwen/_probe/syn-probe-1/`（6 事件全为 `gas-mlp-dev-01..06`，真实 gas 驱动）。

修复：`live_runner.run_live_stream` 在 `config.source.kind=="synthetic_fixture"` 且未注入
driver/source 时构造 `synthetic_live.SyntheticDriver/SyntheticEventSource`（不改变真实任务驱动行为）；
新增 run 级检查 `evidence_class_source_consistent`（`SYNTHETIC_ONLY` ⇔ 实际合成源，否则
`FAILED_CHECKS`），授权守卫也改用运行时源身份。回归测试：
`tests/unit/test_qwen_decision_stream.py::RunnerIntegrationTest::test_synthetic_fixture_config_uses_synthetic_driver`
与 `...::test_synthetic_claim_with_real_source_fails_closed`。

另修复 `adapters/llm/native_provider.py` 的 `REPO_ROOT` 层级错误（默认配置路径曾指向
`src/configs/llm/native_provider.json`）；现默认解析到仓库根 `configs/llm/native_provider.json`。

## 7. 实现改动（本轮）

| 文件 | 改动 |
|---|---|
| `src/zhixun_engine/adapters/llm/live_decision.py`（新增） | `LiveQwenDecisionEngine`：授权/开关/就绪/预算守卫（全部先于网络）、≤900 token 聚合证据包、逐类错分与回归误差摘要、candidate/budget 上下文、菜单描述、每次调用 prompt_sha/usage/finish_reason 登记、`qwen_usage.json`/`qwen_calls.jsonl` 落 run 目录 |
| `src/zhixun_engine/adapters/llm/native_provider.py` | `propose()` 返回 prompt_sha256/system_prompt_sha256/user_payload_sha256；修正默认配置路径 `REPO_ROOT` |
| `src/zhixun_engine/harness/live_stages.py` | `_score_event` 增通用分类逐类错分/混淆矩阵（封存预测+已释放标签）；`_diagnose` 补 `input_drift.status/top_features`；`_decide` 向引擎传预算/候选上下文/实际源身份并记录引擎名；`_validate_proposal` + `_maybe_train` preset 双层 fail-closed；`_build_checks` 增 `evidence_class_source_consistent`、`unregistered_preset_not_trained` |
| `src/zhixun_engine/harness/live_runner.py` | qwen 引擎构造（Provider 审计写 run 目录）；合成 fixture 接线与 `_describe_source` 运行时源身份；`result.resources.qwen_calls/qwen_tokens` 取真实 usage；`result.llm`（脱敏授权/usage/guard/calls）+ 6 项 qwen 专项 checks |
| `scripts/run_unified_harness.py` | `stream --decision-policy {rule,mock,qwen}`、`--llm-config`；brief 增 source |
| `configs/drift/synthetic_qwen_r1.json`（新增） | 5 个合成事件、policy=qwen、`max_qwen_calls=2`、`max_qwen_tokens=4000`、候选预算 2、preset 1 个含 description |
| `tests/unit/test_qwen_decision_stream.py`（新增） | 23 项离线测试：证据包结构/六类混淆矩阵/回归降级/白名单子集、授权矩阵各分支、预算耗尽、Provider 异常/超时、执行器 qwen 训练链+真实计数+预算回退、preset 双层 fail-closed、合成夹具接线回归 |

## 8. 复现命令汇总

```powershell
cd D:/zhixun-engine
$env:PYTHONUTF8 = '1'
# 1) 离线单测（零网络）
.\\.venv\\Scripts\\python.exe -m unittest tests.unit.test_qwen_decision_stream -q

# 2) 合成真实 Qwen（需授权开关 + 真实调用预算，≤2 次）
$env:ZHIXUN_PYTRIO_PYTHON = '<已登录 pytrio 的解释器路径>'
$env:ZHIXUN_LLM_ENABLE_LIVE = '1'
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\synthetic_qwen_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id <new-run-id> --decision-policy qwen

# 3) 真实证据 fail-closed（零网络；不设上述两个环境变量）
Remove-Item Env:ZHIXUN_LLM_ENABLE_LIVE, Env:ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED -ErrorAction SilentlyContinue
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\gas_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id <new-run-id> --decision-policy qwen

# 4) 真实证据 Mock 对照（零网络）
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\gas_stream_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id <new-run-id> --decision-policy mock

# 5) 同配置 rule 对照（零网络；与合成真实 Qwen 同 config 对照）
.\\.venv\\Scripts\\python.exe -X utf8 scripts\\run_unified_harness.py stream `
  --task A --config configs\\drift\\synthetic_qwen_r1.json `
  --out-root outputs\\experiments\\d5-qwen --experiment-id <new-run-id> --decision-policy rule

# 6) 任意任务/配置（含 B/C 回归任务与 r4 预注册配置）复用同一入口：
#    --task B --config configs\\drift\\bearing_stream_r4.json --decision-policy qwen|mock
```

## 9. 未完成 / 剩余风险

1. **真实项目诊断摘要外发未授权**（硬约束）：所有 `A_SIMULATED`/真实证据的 qwen 路径默认零网络回落，
   已用 `gas-qwen-failclosed-r1` 证明。授权后需：①队长/团队对真实聚合证据外发的明确授权；
   ②设置 `ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1`、`ZHIXUN_LLM_ENABLE_LIVE=1` 与解释器注入；
   ③单独批准真实调用预算；④用 §8 第 3 条同构命令（把配置换成目标 drift 配置，如
   `configs/drift/gas_stream_r4.json`）即可补跑并留证。
2. **合成 Qwen 提案质量不可外推**：仅 2 次调用、4 类合成夹具、训练预设为 1-epoch 占位；
   模型在事件 1 选择 TRAIN、事件 2 选择 KEEP 属于模型行为记录，不能据此声称真实证据上的决策质量。
3. **每事件 Qwen 咨询**需要更大预算：本轮 2 次调用后事件 3–5 全部规则回落（`BUDGET_EXHAUSTED`），
   这是预算纪律的预期行为，不是故障。
4. **B/C 回归任务**：证据包降级路径有离线测试 + 实跑证据（B mock 走通候选/门控、C qwen
   真实证据 12/12 零网络回落，见 §4.1）；真实 Qwen 在 B/C 上仍未调用（真实数据外发未授权）。
   Lead 统一跑 r4 对照时可直接使用 `--decision-policy qwen|mock`（B/C 配置）；若之后授权，
   需同样设置授权开关/解释器并批准预算。
5. **全量单测**：收口后复跑 `unittest discover -s tests/unit` = **Ran 474 tests, OK (skipped=5)**
   （含本模块 23 项与四任务全部新增测试；`test_live_stream`/`test_unified_harness`/`test_data_source`/
   `test_llm_adapter` 等既有测试无回归）。并行队友在途期间的临时失败已随其收口消失。

