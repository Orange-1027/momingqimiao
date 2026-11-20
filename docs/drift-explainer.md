# 漂移归因证据解释器（T9 / drift_explainer）

2026-11-12 · 证据类别：`SYNTHETIC_ONLY`（合成场景）+ `A_SIMULATED`（T8 真实 batch5→6 诊断输入）+ `MOCK_PLATFORM`（回执）· 本轮零网络、零真实 Qwen 调用、零 PLATFORM 证据

## 1. 职责与边界

T9 是**证据解释**，不是执行者，也区别于 T4 的决策提案：

| 层 | 输入 | 输出 | 是否可改变现役模型 |
|---|---|---|---|
| T8 诊断（drift-attrib） | 原始批次特征 + 参照/标签 | `diagnosis.json`（事实） | 否 |
| T9 解释器（本模块） | T8 聚合诊断证据 | `explanation.json`（观察/原因/证据/缺口/动作建议） | **否**（不执行、不晋升） |
| T4 决策层 | metrics/drift/trigger + 菜单 | 动作提案（KEEP/UPDATE/ROLLBACK） | 经许可后才交给执行器 |
| 独立门控（T1/T2/T13） | 候选 vs 现役同批配对 | PASS/REJECT（手册为 STAGE/REJECT/DEFER） | 只有门控 PASS 才能晋升 |

本模块记录 `promotion_performed=false`、`execution_performed=false`；`suggested_action` 只是建议，
T13 必须把建议交给自己的许可/门控链执行，解释器不能晋升。手册门控三值 STAGE/REJECT/DEFER 与现行气体门控
PASS/REJECT 的差异记录在 `configs/llm/explanation_config.json → action_policy.manual_gate_values_note`；
`suggested_action` 只取已登记菜单的 KEEP/UPDATE/ROLLBACK，不引入 DEFER，也不改变门控语义。

## 2. 输入契约（T8 `diagnosis.json`）

顶层键（Lead 2026-11-12 最终对齐）：

```json
{
  "schema": "zxe-gas-diagnosis/1.0",
  "batch": {"event_id": "...", "unit_id": "gas.batch6", "arrival_order": 4,
            "model_sha256": "sha256:...", "reference_version": "..."},
  "evidence_class": "A_SIMULATED",
  "quality": {"status": "...", "checks": [...], "missing_rate": 0.0,
              "duplicate_rate": 0.0, "outlier_rate": 0.0,
              "quality_failed": false},
  "reference": {"version": "...", "hash": "sha256:..."},
  "input": {"status": "DRIFT|STABLE|INSUFFICIENT", "method": "PSI/JS（冻结分箱）",
            "top_features": [{"feature": "f001", "delta": 0.31, "psi": 0.42}],
            "aggregate": {"psi_max": 0.42, "n_features_drifted": 17}},
  "performance": {"status": "DEGRADED|STABLE|INSUFFICIENT", "scored": true,
                  "support_total": 2300, "class4_support": 29,
                  "support_share_c4": 0.0126, "precision_c4": 0.0559,
                  "false_alarm_rate_c4": 0.1783, "class1_recall": 0.9091,
                  "macro_f1": 0.2664,
                  "per_class": {"4": {"support": 29, "recall": 0.0, "precision": 0.0559}},
                  "misclassification": [{"true_class": 6, "pred_class": 4,
                                          "count": 399, "rate": 0.3096}]},
  "support": {"..." : "批级支持数（或直接给 number）"},
  "trigger_hint": {"triggered": true, "code": "TRIGGERED", "reason": "..."},
  "evidence_registry": {"ev-gas.batch6-perf.precision_c4-abc123def456":
                        {"kind": "perf.precision_c4", "batch": "gas.batch6",
                         "support": 29, "value": 0.0559,
                         "reference_version": "gas-fixed6-r2", "flags": []}},
  "flags": ["..."],
  "physical_hypotheses": [{"text": "传感器老化/温湿度/浓度", "status": "UNVERIFIED_NO_DATA"}]
}
```

兼容旧名：`data_quality`→`quality`、`input_drift`→`input`（仅兼容读取，构建报告记录 `legacy_used`；
正式以顶层新名为准）。`evidence_registry` 的 ID 规则为 `ev-<unit>-<kind>-<hash12>`。

### 白名单映射（F10：模型只见聚合证据）

| 模型可见字段 | 来源 | 说明 |
|---|---|---|
| `batch` | `batch` + `reference` | event/unit/arrival_order/model_sha256/reference_version/evidence_class |
| `metrics` | `performance` + `support` | `scored`、`support_total`、冻结三口径、`per_class`、`misclassification`；`scored=false` 时**只保留 scored/support_total** |
| `drift` | `input` | status/method/reference_version/top_features/aggregate |
| `quality` | `quality` | status/quality_failed/缺失率/异常率/重复率/checks —— 仅质量通道 |
| `trigger` | `trigger_hint` | 只看提示，不替代门控 |
| `evidence_ids` / `evidence_index` | `evidence_registry` 可见子集 | 质量/输入/性能三类；无标签时抑制 label-derived 证据；历史证据 ≤4 |
| `flags` / `physical_hypotheses` | 同名 | 物理解释 UNVERIFIED_NO_DATA |
| `context`（可选） | Harness 提供 | 触发/门控/冷却/数据范围/预算，用于动作许可校验 |

禁用字段（任意层级出现即移除并在构建报告中留痕，不落值）：`labels`、`label_values`、`y_true`、
`y_pred`、`per_sample`、`sample_rows`、`sample_ids`、`raw_features`、`features`、`confusion_matrix`、
`probabilities`、`scores`、`predictions`、`gate_labels`、`gate_block_labels`、`locked_final`、
`hidden_test`、`old_domain_samples`、原始路径类字段等（沿用 `configs/llm/evidence_whitelist.json`）。

## 3. 输出契约（严格 JSON）

`configs/llm/explanation_schema.json`（`additionalProperties=false`、必填全字段、≤12288 字节）：

```json
{
  "observed_changes": [
    {"change_id": "obs-precision-c4", "channel": "performance",
     "description": "乙醛精确率 precision_c4=5.59%", "evidence_ids": ["ev-..."]}
  ],
  "possible_causes": [
    {"cause_id": "cause-class-composition", "description": "...",
     "status": "SUPPORTED|UNVERIFIED_NO_DATA|INSUFFICIENT_EVIDENCE",
     "evidence_ids": ["ev-..."]}
  ],
  "evidence_ids": ["ev-..."],
  "evidence_gaps": [
    {"gap_id": "gap-performance-channel",
     "description": "缺性能通道证据：需获准反馈后评分"}
  ],
  "suggested_action": {"action": "KEEP|UPDATE|ROLLBACK",
                       "preset_id": null, "target": null}
}
```

硬性语义规则：

1. **指标命名冻结**：`support_share_c4`（乙醛真值支持占比）、`precision_c4`（乙醛精确率）、
   `false_alarm_rate_c4`（非乙醛误报率 =(true≠4 & pred=4)/(n−support_c4)）；文本引用「占比/精确率/误报率」
   必须同时出现对应冻结名，防止把占比当精确率（`METRIC_NAMING_INCONSISTENT`）。
2. **反馈缺失**（`performance.scored=false` / flags 含 LABEL_UNAVAILABLE 或 SCORE_ONLY）：
   `evidence_gaps` 必须显式包含「缺性能通道证据：需获准反馈后评分」；`possible_causes`/`observed_changes`
   不得声称性能退化、精确率下降、Macro-F1 等需要标签的结论（`PERFORMANCE_CLAIM_WITHOUT_LABELS`）。
3. **三通道分开**：质量通道失败只能进异常处置，不得据此建议 UPDATE/ROLLBACK
   （`QUALITY_CHANNEL_BLOCK_TRAINING`）；输入漂移与性能退化分开陈述。
4. **物理解释**：无温湿度/浓度/传感器老化数据时，物理原因必须 `UNVERIFIED_NO_DATA`，且
   `evidence_gaps` 必须含「物理解释待验证」（`PHYSICAL_CAUSE_UNVERIFIED` / `MISSING_PHYSICAL_HYPOTHESIS_GAP`）。
5. **证据 ID**：顶层及逐项引用的 ID 必须属于本次可见集合（当前批 + 允许历史），否则
   `INVALID_EVIDENCE` 并回落规则解释。
6. **动作语义**：KEEP 不带目标；UPDATE 只允许已登记且启用的菜单预设；ROLLBACK 只允许已验证稳定制品
   且有退化证据；任何越权/未登记 → 语义拒绝。
7. **动作许可**：对 UPDATE/ROLLBACK 复用 T4 `PermissionGuard` 校验证据可见性、预设任务匹配、冻结触发、
   独立验证可用性、冷却、数据范围与候选/回滚预算；缺少上下文 → `NO_GATE_CONTEXT`。
   许可失败 → 回落规则解释（保留模型原始输出摘要供审计）。

## 4. 校验流水线与降级

```
load_explanation_bundle（解释 schema/config/prompt + 复用 T4 menu/whitelist/provider/budget/platform 契约）
→ diagnosis 契约校验（字段/批次/证据 ID）
→ 白名单证据包构建（F10；无标签抑制 perf 证据；历史证据有上限）
→ Provider 调用（MockProvider / 真实 Qwen 运行时注入；本模块不直接联网）
→ 结构校验（严格 JSON + schema）→ 语义校验（§3 规则）→ 动作证据/许可校验
→ 成功：explanation.json（source=MODEL）
→ 失败/超时/非法建议：规则解释回落（source=RULE_FALLBACK，fallback.code 记录原因），始终留痕
```

规则解释（`RuleExplanationGenerator`）同样引用冻结指标名、补齐缺标签/物理缺口，建议动作固定 KEEP；
其自身也过语义校验（`fallback.rule_explanation_validation`）。

团队内部原因码（非官方 SDK）：`INVALID_DIAGNOSIS`、`INVALID_EVIDENCE`、`PERFORMANCE_CLAIM_WITHOUT_LABELS`、
`MISSING_LABELS_EVIDENCE_GAP`、`MISSING_PHYSICAL_HYPOTHESIS_GAP`、`PHYSICAL_CAUSE_UNVERIFIED`、
`METRIC_NAMING_INCONSISTENT`、`QUALITY_CHANNEL_BLOCK_TRAINING`、`NO_GATE_CONTEXT`、`NO_TRIGGER`、
`BUDGET_EXCEEDED`、`PROVIDER_TIMEOUT`、`PROVIDER_DEGRADED`、`INVALID_PROVIDER_OUTPUT` 等。

## 5. 四场景与负向/边界场景（实测）

运行入口 `scripts/run_drift_explainer_demo.py`（T8 未产出时可用 `--allow-missing-t8` 并行开发）：

| 场景 ID | 输入 | Mock 场景 | 预期 |
|---|---|---|---|
| `normal-attribution` | 有标签降级诊断（SYNTHETIC_ONLY 夹具） | `explain_normal_update` | 接受；观测/原因/证据 ID/缺口齐全；动作建议 UPDATE 且通过许可 |
| `invalid-evidence-rejected` | 同上 | `explain_invalid_evidence` | 拒绝 `INVALID_EVIDENCE` → 规则解释回落（KEEP） |
| `feedback-missing-gaps` | `performance.scored=false` + LABEL_UNAVAILABLE | `explain_unlabeled` | 接受；必须含「缺性能通道证据：需获准反馈后评分」；不得声称性能退化 |
| `feedback-missing-negative-claim` | 同无标签 | `explain_unlabeled_claim` | 拒绝 `PERFORMANCE_CLAIM_WITHOUT_LABELS` → 规则回落 |
| `provider-timeout-fallback` | 有标签降级诊断 | `timeout` | 回落 `PROVIDER_TIMEOUT`，规则解释自身通过校验 |
| `quality-fail-blocks-training` | 质量通道 FAIL + 无标签 | `explain_normal_update` | 拒绝训练建议 `QUALITY_CHANNEL_BLOCK_TRAINING` → KEEP |

产物：`outputs/experiments/d2-explain/<run-id>/`：`result.json`、`checks.json`、`config_snapshot.json`、
`zero_network_evidence.json`、`determinism.json`、`scenarios/<id>/{explanation.json,evidence_pack.json,validation.json}`、
`audit/explanations.jsonl`、`platform/{receipts,validation}.json`（`MOCK_PLATFORM`）、`README.md`。

### 本机实测（2026-11-12）

- 正式 run：`outputs/experiments/d2-explain/d2-explain-20261112T070504Z-ea9df0e5/`，**35/35 checks PASS**；
  6 个合成场景 + 2 条 T8 真实链（batch5/batch6），8 条解释审计记录；
- 四场景结果：`normal-attribution` → MODEL/OK/UPDATE（许可通过）；`invalid-evidence-rejected` →
  RULE_FALLBACK/`INVALID_EVIDENCE`；`feedback-missing-gaps` → MODEL/OK（含指定缺口）；
  `feedback-missing-negative-claim` → RULE_FALLBACK/`PERFORMANCE_CLAIM_WITHOUT_LABELS`；
  `provider-timeout-fallback` → RULE_FALLBACK/`PROVIDER_TIMEOUT`；边界 `quality-fail-blocks-training` →
  RULE_FALLBACK/`QUALITY_CHANNEL_BLOCK_TRAINING`；
- 零网络：`zero_network_evidence.json` 记录 8 个 Provider 调用（全部 `MOCK_PROVIDER`，`real_llm_calls=0`，
  PyTRiO Provider 未实例化）；`network_used=false`；
- 确定性：`determinism.json → all_equal=true`（6 个合成场景重放摘要一致）。

## 6. T8 真实链（batch5→batch6）

当 T8 产出 `outputs/experiments/d2-diagnosis/<run-id>/{index.json,evidence_registry.json,diagnosis/gas.batchN/diagnosis.json}`
后，运行入口自动追加真实证据解释链（A_SIMULATED 输入 + MockProvider，零网络）：

- 本机使用的 T8 产物：`outputs/experiments/d2-diagnosis/gas-diagnosis-batch56-20261112T062743Z-08e2e49c/`
  （T8 复跑，31/31 checks；首次 run `...062703Z-bfd7c96f` 30/30，两次 31 个证据 ID 逐字节一致）；
- 读取 `index.json` 定位 batch5/batch6 诊断；每批诊断的 SHA-256 与 `evidence_registry` 摘要落盘
  （本 run：`index_sha256=17d9f372…5f4c`，`registry_sha256=e7ca1257…db13`）；
- batch5 作为 batch6 的允许历史证据（只读引用）；
- 两条真实链的 evidence ID 绑定（`scenarios/real/<unit>/t8_binding.json`，解释 `evidence_ids` 均 ⊆ 可见集合）：
  - `gas.batch5`（event `gas-mlp-dev-03`，cited 5）：`ev-gas.batch5-drift_input.js-39697e574a01`、
    `...-drift_input.psi_crosscheck-61451f458c54`、`...-quality.data_quality-85b3dfeb4d0e`、
    `...-perf.macro_f1-4c419e4bbbe8`、`...-perf.class4_metrics-ce1afce00534`；
  - `gas.batch6`（event `gas-mlp-dev-04`，cited 7）：`...-drift_input.js-89ed2e15e430`、
    `...-drift_input.psi_crosscheck-da58e0746d6c`、`...-quality.data_quality-505fc7f91295`、
    `...-perf.macro_f1-35ef7ddbbbd9`、`...-perf.class4_metrics-5dc7ecad4919`、
    `...-perf.misclassification-219fda9715d0`、`...-attribution.class_conditional_js-6b42e7ff985f`；
- batch5 真实解释记录：`support_share_c4=23.35%`、`precision_c4=95.45%`、`false_alarm_rate_c4=1.32%`；
  batch6：`support_share_c4=1.26%`、`precision_c4=5.59%`、`false_alarm_rate_c4=17.83%`；
- batch6 解释明确记录：**甲苯（class6）被误判为乙醛（class4）399 条**（attribution 错分计数），
  并在 `evidence_gaps` 写下 **「物理解释待验证：缺少温湿度/浓度/传感器老化数据（UNVERIFIED_NO_DATA）」**；
- batch5 因 class6 支持不足，记录「本批未见甲苯→乙醛显式错分计数，待后续批次核实」缺口（不伪造）；
- 真实 T8 两批标签均可用（flags 无 LABEL_UNAVAILABLE），缺标签路径只在合成场景/负向 checks 中验证。

`checks.json` 对应检查：`t8_real_chain`、`t8_batch6_toluene_misclassification`、`t8_batch6_physical_gap`、
`t8_evidence_ids_cited`、`t8_evidence_class_a_simulated`。

## 7. 与 T8 / T13 接口

- **T8 → T9**：`diagnosis.json` 顶层契约（§2）+ `index.json` 批次定位；T9 只读，不改写 T8 产物。
- **T9 → T13**：
  - `DriftExplainer.explain(diagnosis, scenario_id=..., task="gas", context=..., history_evidence=...,
    diagnosis_path=...) -> record`；
  - `record["explanation"]` 为通过校验的解释（或规则回落）；`record["applied_suggested_action"]` 仅为建议；
  - `record["promotion_performed"]=false`、`execution_performed=false`；T13 必须用自己的许可/门控链执行动作；
  - `context` 契约与 T4 `PermissionGuard` 一致：`trigger/gate/cooldown/data_scope/budget`
    （缺上下文时 UPDATE/ROLLBACK 建议会因 `NO_GATE_CONTEXT` 回落 KEEP）；
  - 建议 T13 把解释记录与 `diagnosis evidence_id` 一起写入自己的账本，便于“读历史→做实验→依据结果决策”链追溯。
- **T4 复用**：解释器复用 `configs/llm/{menu,evidence_whitelist,budget,provider}.json` 与
  `harness/decision_policy.py` 的 `MenuRegistry`/`PermissionGuard`/`PlatformReceiptValidator`，不改变其语义；
  新增配置仅为 `configs/llm/explanation_{schema,config}.json`、`explanation_prompt.txt` 与
  `evidence_whitelist.json` 的 `diagnosis_*` 附加节。

## 8. 运行与通过条件

```powershell
cd D:\zhixun-engine
$py = "D:\zhixun-engine\.venv\Scripts\python.exe"

# T8 未产出时的并行开发（只跑合成场景，checks 允许 T8 缺失）
& $py -X utf8 scripts\run_drift_explainer_demo.py --allow-missing-t8

# T8 产出后的完整运行（要求真实链）
& $py -X utf8 scripts\run_drift_explainer_demo.py
```

通过条件：exit code 0；`checks.json → all_passed=true`（本机 35 项：6 合成场景 + 2 真实链 + 契约/零网络/确定性/平台回执）；
`result.json → evidence_scope.network_used=false`、`real_llm_calls_performed=false`、
`formal_platform_evidence_produced=false`；场景记录 `promotion_performed=false`/`execution_performed=false`；
平台回执全部 `MOCK_PLATFORM`；真实链 `t8_real_chain` 等 check 全 PASS（若 T8 尚未产出，最终验收保持未完成状态）。

测试：`python -m unittest tests.unit.test_drift_explainer -q`（合成夹具；T8 存在时追加真实链测试）。

## 9. 11-13 真实 Qwen 联调入口

真实 Provider 仍使用 T4 的调用约束（`docs/qwen-checklist-20261113.md`）：

- 凭据、模型 ID、endpoint 全部运行时注入（`ZHIXUN_LLM_ENABLE_LIVE=1` + `PYTRIO_*`），不写入仓库/日志；
- 真实逻辑请求硬上限 ≤3：计划内 **1 probe + 1 live-decision、真实回退 0**；本解释器的真实调用也沿同一预算口径，
  需先取得授权；本轮保持 0 次；
- 真实模型输出仍过同一 schema/语义/许可校验；失败/超时回落规则解释；
- 真实联调只产生 `PLATFORM_LLM` 运行记录，不是平台评测成绩，也不得写成 `PLATFORM` 证据。

## 10. 已知限制与待完成

- T8 真实 diagnosis 尚未产出时，真实链处于 `PENDING_T8`；合成场景与负向路径已全部验证。
- MockProvider 解释**不代表真实 Qwen 行为**（结构遵从率、Token、延迟需 11-13 实测）。
- 动作建议的许可校验依赖 Harness 提供 `context`；缺少触发/门控/预算上下文时按 `NO_GATE_CONTEXT` 回落 KEEP。
- T8 真实 `misclassification` 字段若与契约（`true_class/pred_class`）不同，需在适配层记录映射；
  evidence ID 允许 `.` 与 `/`，长度上限 72。
- 未接入进程级隔离/文件系统 ACL；本轮为接口级隔离 + 白名单/审计。
- 不产生 `PLATFORM` 平台证据；任何“正式平台已验证”的陈述不成立。
