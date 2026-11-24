# R32-P0 提取记录契约 v1

所有提取 agent 产物均为 UTF-8 JSONL，一行一个记录对象。字段名固定；可选字段缺省即视为未知，
禁止用占位值伪造。时间一律 ISO-8601 带时区（如 `2026-11-24T14:00:00+08:00`），未知填 `null`。

## 公共字段（所有 kind 必带）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `record_id` | str | 全局唯一，格式 `<source_system>:<kind>:<slug-or-hash>` |
| `kind` | str | 见下方记录类型 |
| `source_system` | str | `local_fs` / `git` / `swanlab` / `report` / `dataset` |
| `round` | str|null | 轮次标签：`D0`、`R1`…`R31`、`R31-P4` 等；未知 null |
| `round_index` | int|null | 轮次数值索引（D0=0，R19=19，R31=31；P 阶段取主轮次） |
| `task` | str|null | `A` / `B` / `C` / `common` / `harness` / `mixed` / null |
| `source_refs` | list | `[{path|url, sha256?, locator?, note?}]`，至少一项真实存在 |
| `derivation` | str | 生成脚本/方法标识 |
| `derived_at` | str | 生成时间 ISO |
| `confidence` | float | 0–1，证据强度（事实提取=1.0，推断≤0.6） |
| `extra` | obj | 其他补充（可为空对象） |

## 记录类型

### 1. `source_file`
文件级索引（由 `inventory_files.py` 生成，agent 可补充）
`path, size, sha256, mtime, family(round dir), container_id, file_kind(run_record|ledger|config|report|artifact|log|dataset|code), round, task`

### 2. `run_container`
一个可识别的运行容器（目录）。`container_path, family, round, task, container_kind(industrial_training|sdk_chain|sdk_round|ablation|eval|mock|smoke|swanlab_only), protocol, scope, profile, rounds_count, files_count, complete_flag, config_snapshot_path, expected_artifacts(list), missing_artifacts(list), quality_grade(Q0..Q3), notes`

### 3. `experiment`
一次可辨识的**训练/候选实验**（run 级）。核心字段：
`experiment_uid, parent_uids(list), round, task, phase, experiment_kind(industrial_training_run|sdk_round|candidate_experiment|swanlab_run|eval_run|mock_run), decision_source(rule|qwen|hybrid|frozen|none), scope(A_SIMULATED|SIMULATED|REAL|UNKNOWN), protocol(R20_high_utilization|pre_R20_legacy|unknown), data_profile, model_family, architecture(obj), hyperparams(obj), hypothesis, expected_gain(obj), fit_rows, validation_rows, fit_sha256, validation_sha256, protocol_sha256, metrics(obj incl rmse/mae/macro_f1/acc and eval sets), primary_metric, metric_direction, promotion_result(promoted|rejected|held|stopped|failed|unknown), outcome_summary, risk_notes, cost(cpu_seconds|wall_seconds|memory_peak_bytes|gateway_calls|tokens|cost_usd), qwen_involved(bool), qwen_call_ids(list), artifact_sha256, recoverability(full|partial|stub), quality_grade, tags(list)`

### 4. `step`
轨迹步（一轮内部的一次决策/训练/评估/晋升）。`step_uid, experiment_uid, round, step_index, step_kind(decision|training|evaluation|promotion|rollback|stop|retry|feedback), decided_by, input_state(obj), action(obj), metrics_before/after(obj), gate(obj), promoted(bool|null), reason, cost(obj), timestamp`

### 5. `candidate`
`candidate_uid, experiment_uid, round, candidate_index, config(obj), artifact_sha256, fit_sha256, metrics(obj), eligible(bool|null), promoted(bool|null), gate_reason, cost(obj)`

### 6. `qwen_call`
`call_uid, experiment_uid, round, task, provider, model(如 Qwen/Qwen3.8-27B), endpoint_kind(gateway|local_mock), request_sha256, request_path, response_sha256, response_text, response_sha_ok(bool), latency_seconds, tokens_in, tokens_out, status(success|timeout|error|rejected), parsed_decision(obj), linked_step_uid, industrial_outcome(obj), tags(list)`

### 7. `swanlab_run`
`run_id, project, name, state, created_at, finished_at, group, job_type, labels(list), config(obj), summary(obj), url, description, linked_experiment_uid, run_kind(training|summary|system|qwen|archive), log_metrics_available(bool)`

### 8. `report_asset`
人工报告/交付文档级记录（不直接当实验结果）。`report_path, title, doc_type(round_report|delivery|audit|protocol|teaching|design|errata), round, task, claims(list of {claim, evidence_refs, kind}), completeness_notes`

### 9. `missing_asset`
缺失/不可恢复资产。`missing_id, expected_asset, reason(never_saved|corrupted|overwritten|external_only|unknown), evidence_refs, impact, round`, **不得补造数据**。

### 10. `knowledge_seed`
候选知识条目（供 KB 阶段消费；最终 KB 由 agent-kb 复核）。`seed_uid, category(success|failure|mechanism|constraint|risk_boundary|procedure|comparison), task_scope, statement(中文，含可检索关键词), conditions(list), evidence_refs(list), counter_evidence(list), protocol_tag, available_at, confidence, tags`

### 11. `eval_item`
专项评估题（P3 9 题 + P4 25 题 = 34 题基线必须保留）。`item_uid, ability, question, rubric, record_ref, sha256, source_stage(P3|P4), use, overlap_flags(list)`

### 12. `dataset_seed`
已有历史 Qwen 后训练/SFT/偏好资产索引。`dataset_uid, path, format(jsonl|json|md), n_samples, sample_kind(sft|preference|reward|eval|raw), round, task, schema_notes, leakage_notes, usable(bool), sha256`

## 质量分级（Q0–Q3）

- `Q3 完整可复核`：有原始配置+数据散列+训练产物+工业指标+决策/晋升记录。
- `Q2 可复核但缺申报`：核心数字与产物齐全，缺少假设/风险/成本之一。
- `Q1 部分可恢复`：只有摘要/日志/报告，无原始产物或散列。
- `Q0 仅提及`：只在报告或 commit 中出现，无本地痕迹。

## 重要口径（提取时强制）

1. SwanLab run ≠ 真实训练；`mock`/`smoke`/`dryrun`/`preflight` 不计为真实工业训练。
2. 判断"真实工业训练"需同时具备：工业数据行数/散列、实际训练产物或训练报告、工业验证指标三者之一以上 + 本地记录。
3. R19 及以前（旧协议）与 R20+（`R20_high_utilization`）不可混算成绩；写入 `protocol` 字段。
4. 候选/轮次/实验/调用必须用 `experiment_uid`、`step_uid`、`call_uid` 区分，禁止重复统计。
5. 失败、未晋升、已归档实验必须保留，`promotion_result` 不得只收成功。
