-- R32-P0 统一实验轨迹数据库 schema v1
-- DB: r32-p0/data/r32p0_experiments.sqlite
-- 设计口径：SwanLab run / 真实工业训练 / SDK 轮次 / 候选实验 / Qwen 调用 严格分表，
-- experiment_kind 区分实体类型，禁止跨类型重复计数。

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = OFF;

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT
);

-- 1) 来源索引：全量文件 + 运行容器 + 报告 + 云端对象
CREATE TABLE IF NOT EXISTS sources (
  source_id   TEXT PRIMARY KEY,
  source_system TEXT NOT NULL,          -- local_fs | git | swanlab | report | dataset
  path        TEXT,
  url         TEXT,
  root        TEXT,                     -- engine_outputs | engine_sources | competition_materials | swanlab | git
  file_kind   TEXT,
  family      TEXT,
  round       TEXT,
  round_index REAL,
  task        TEXT,
  size        INTEGER,
  mtime       TEXT,
  sha256      TEXT,
  notes       TEXT
);
CREATE INDEX IF NOT EXISTS idx_sources_path ON sources(path);
CREATE INDEX IF NOT EXISTS idx_sources_root ON sources(root);
CREATE INDEX IF NOT EXISTS idx_sources_sha  ON sources(sha256);

-- 2) 实验主表：一个可辨识的实验单元（含链/单轮/候选/评估）
CREATE TABLE IF NOT EXISTS experiments (
  experiment_uid TEXT PRIMARY KEY,
  source_system  TEXT,
  round          TEXT,
  round_index    REAL,
  phase          TEXT,
  task           TEXT,                  -- A | B | C | common | harness | mixed
  experiment_kind TEXT,                 -- industrial_training_run | chain_run | sdk_round |
                                        -- candidate_experiment | swanlab_run | eval_run |
                                        -- mock_run | analysis_run | compat_run | unknown
  decision_source TEXT,                 -- rule | qwen | hybrid | frozen | none | unknown
  scope          TEXT,                  -- A_SIMULATED | SIMULATED | REAL | UNKNOWN
  protocol       TEXT,                  -- R20_high_utilization | pre_R20_legacy | unknown
  data_profile   TEXT,
  model_family   TEXT,
  architecture_json TEXT,
  hyperparams_json  TEXT,
  hypothesis     TEXT,
  expected_gain_json TEXT,
  fit_rows       INTEGER,
  validation_rows INTEGER,
  fit_sha256     TEXT,
  validation_sha256 TEXT,
  protocol_sha256 TEXT,
  metrics_json   TEXT,
  primary_metric TEXT,
  metric_value   REAL,
  metric_unit    TEXT,
  promotion_result TEXT,                -- promoted | rejected | held | stopped | failed | unknown
  outcome_summary TEXT,
  risk_notes     TEXT,
  cost_json      TEXT,
  cpu_seconds    REAL,
  wall_seconds   REAL,
  gateway_calls  INTEGER,
  tokens         INTEGER,
  qwen_involved  INTEGER DEFAULT 0,
  artifact_sha256 TEXT,
  recoverability TEXT,                  -- full | partial | stub
  quality_grade  TEXT,                  -- Q0..Q3
  confidence     REAL,
  is_real_industrial_training INTEGER DEFAULT 0,
  n_steps        INTEGER DEFAULT 0,
  n_candidates   INTEGER DEFAULT 0,
  parent_uids_json TEXT,
  source_refs_json TEXT,
  extra_json     TEXT,
  record_id      TEXT,
  derivation     TEXT,
  derived_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_exp_round  ON experiments(round_index);
CREATE INDEX IF NOT EXISTS idx_exp_task   ON experiments(task);
CREATE INDEX IF NOT EXISTS idx_exp_kind   ON experiments(experiment_kind);
CREATE INDEX IF NOT EXISTS idx_exp_real   ON experiments(is_real_industrial_training);
CREATE INDEX IF NOT EXISTS idx_exp_grade  ON experiments(quality_grade);
CREATE INDEX IF NOT EXISTS idx_exp_proto  ON experiments(protocol);

-- 3) 轨迹步
CREATE TABLE IF NOT EXISTS steps (
  step_uid       TEXT PRIMARY KEY,
  experiment_uid TEXT,
  round          TEXT,
  round_index    REAL,
  step_index     INTEGER,
  step_kind      TEXT,                  -- decision | training | evaluation | promotion | rollback | stop | retry | feedback
  decided_by     TEXT,
  source_system  TEXT,
  input_state_json TEXT,
  action_json    TEXT,
  metrics_before_json TEXT,
  metrics_after_json  TEXT,
  gate_json      TEXT,
  promoted       INTEGER,
  reason         TEXT,
  cost_json      TEXT,
  timestamp      TEXT,
  source_refs_json TEXT,
  extra_json     TEXT,
  derivation     TEXT
);
CREATE INDEX IF NOT EXISTS idx_steps_exp ON steps(experiment_uid);
CREATE INDEX IF NOT EXISTS idx_steps_kind ON steps(step_kind);

-- 4) 候选工件
CREATE TABLE IF NOT EXISTS candidates (
  candidate_uid  TEXT PRIMARY KEY,
  experiment_uid TEXT,
  round          TEXT,
  round_index    REAL,
  task           TEXT,
  candidate_index INTEGER,
  config_json    TEXT,
  artifact_sha256 TEXT,
  fit_sha256     TEXT,
  validation_sha256 TEXT,
  metrics_json   TEXT,
  eligible       INTEGER,
  promoted       INTEGER,
  gate_reason    TEXT,
  cost_json      TEXT,
  source_refs_json TEXT,
  extra_json     TEXT,
  derivation     TEXT
);
CREATE INDEX IF NOT EXISTS idx_cand_exp ON candidates(experiment_uid);

-- 5) Qwen / PyTRiO 调用
CREATE TABLE IF NOT EXISTS qwen_calls (
  call_uid       TEXT PRIMARY KEY,
  experiment_uid TEXT,
  round          TEXT,
  round_index    REAL,
  task           TEXT,
  provider       TEXT,
  model          TEXT,
  endpoint_kind  TEXT,                  -- gateway | local_mock | unknown
  status         TEXT,                  -- success | timeout | error | rejected
  request_sha256 TEXT,
  request_path   TEXT,
  response_sha256 TEXT,
  response_text  TEXT,
  latency_seconds REAL,
  tokens_in      INTEGER,
  tokens_out     INTEGER,
  parsed_decision_json TEXT,
  linked_step_uid TEXT,
  industrial_outcome_json TEXT,
  source_refs_json TEXT,
  extra_json     TEXT,
  derivation     TEXT
);
CREATE INDEX IF NOT EXISTS idx_qwen_exp ON qwen_calls(experiment_uid);
CREATE INDEX IF NOT EXISTS idx_qwen_status ON qwen_calls(status);

-- 6) SwanLab run
CREATE TABLE IF NOT EXISTS swanlab_runs (
  run_id         TEXT PRIMARY KEY,
  project        TEXT,
  name           TEXT,
  state          TEXT,
  created_at     TEXT,
  finished_at    TEXT,
  group_name     TEXT,
  job_type       TEXT,
  run_kind       TEXT,                  -- training | summary | system | qwen | archive | connectivity
  labels_json    TEXT,
  config_json    TEXT,
  summary_json   TEXT,
  url            TEXT,
  description    TEXT,
  linked_experiment_uid TEXT,
  log_metrics_available INTEGER,
  source_refs_json TEXT,
  extra_json     TEXT
);

-- 7) 谱系
CREATE TABLE IF NOT EXISTS lineage (
  parent_uid TEXT,
  child_uid  TEXT,
  relation   TEXT,                      -- parent_state | continuation | rerun | retry | rollback | supersede | chain_step
  round      TEXT,
  source_refs_json TEXT,
  extra_json TEXT,
  PRIMARY KEY (parent_uid, child_uid, relation)
);

-- 8) 身份匹配（跨来源）
CREATE TABLE IF NOT EXISTS identity_map (
  identity_id    TEXT PRIMARY KEY,
  experiment_uid TEXT,
  identity_type  TEXT,                  -- run_name | experiment_id | container_path | swanlab_run | report_locator | hash
  identity_value TEXT,
  match_confidence REAL,
  source         TEXT
);
CREATE INDEX IF NOT EXISTS idx_identity_val ON identity_map(identity_value);

-- 9) 去重组
CREATE TABLE IF NOT EXISTS dedup_groups (
  group_id      TEXT PRIMARY KEY,
  canonical_uid TEXT,
  member_uids_json TEXT,
  rule          TEXT,
  notes         TEXT
);

-- 10) 缺失资产
CREATE TABLE IF NOT EXISTS missing_assets (
  missing_id    TEXT PRIMARY KEY,
  expected_asset TEXT,
  reason        TEXT,                   -- never_saved | corrupted | overwritten | external_only | unknown
  round         TEXT,
  round_index   REAL,
  task          TEXT,
  evidence_refs_json TEXT,
  impact        TEXT,
  extra_json    TEXT
);

-- 11) 覆盖率统计
CREATE TABLE IF NOT EXISTS coverage (
  coverage_id TEXT PRIMARY KEY,
  scope       TEXT,
  dimension   TEXT,
  key         TEXT,
  value_json  TEXT,
  notes       TEXT
);

-- 12) 报告/文档资产
CREATE TABLE IF NOT EXISTS report_assets (
  report_id     TEXT PRIMARY KEY,
  path          TEXT,
  title         TEXT,
  doc_type      TEXT,                   -- round_report | delivery | audit | protocol | teaching | design | errata | git_commit
  round         TEXT,
  round_index   REAL,
  task          TEXT,
  claims_json   TEXT,
  completeness_notes TEXT,
  sha256        TEXT,
  mtime         TEXT,
  derived_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_report_round ON report_assets(round_index);
CREATE INDEX IF NOT EXISTS idx_report_type ON report_assets(doc_type);

-- 13) 数据集资产（历史已有 + 本轮候选）
CREATE TABLE IF NOT EXISTS dataset_assets (
  dataset_uid   TEXT PRIMARY KEY,
  path          TEXT,
  format        TEXT,
  n_samples     INTEGER,
  sample_kind   TEXT,                   -- sft | preference | reward | eval | raw | trajectory
  round         TEXT,
  task          TEXT,
  schema_notes  TEXT,
  leakage_notes TEXT,
  usable        INTEGER,
  sha256        TEXT,
  source_refs_json TEXT,
  extra_json    TEXT
);

-- 14) 专项评估题（P3 9 + P4 25 = 34 基线）
CREATE TABLE IF NOT EXISTS eval_items (
  item_uid     TEXT PRIMARY KEY,
  ability      TEXT,
  question     TEXT,
  rubric       TEXT,
  record_ref   TEXT,
  sha256       TEXT,
  source_stage TEXT,                    -- P3 | P4 | R32-new
  use          TEXT,
  overlap_flags_json TEXT,
  extra_json   TEXT
);

-- 15) 原始记录归档（所有提取记录，保留可追溯性）
CREATE TABLE IF NOT EXISTS raw_records (
  record_id  TEXT,
  kind       TEXT,
  source_system TEXT,
  round      TEXT,
  task       TEXT,
  record_json TEXT,
  origin_file TEXT,
  PRIMARY KEY (record_id, origin_file)
);
CREATE INDEX IF NOT EXISTS idx_raw_kind ON raw_records(kind);

-- 16) 全库检索 FTS（实验/知识/报告共用视图）
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
  entity_type UNINDEXED,
  entity_id   UNINDEXED,
  title,
  body,
  tags
);

-- ---------------- 便利视图 ----------------
CREATE VIEW IF NOT EXISTS v_real_training_experiments AS
SELECT * FROM experiments
WHERE is_real_industrial_training = 1;

CREATE VIEW IF NOT EXISTS v_experiment_summary AS
SELECT experiment_uid, round, round_index, task, experiment_kind, decision_source, scope, protocol,
       model_family, primary_metric, metric_value, metric_unit, promotion_result,
       quality_grade, recoverability, is_real_industrial_training, n_steps, n_candidates
FROM experiments
ORDER BY round_index, task, experiment_uid;

CREATE VIEW IF NOT EXISTS v_round_coverage AS
SELECT round, round_index, task, experiment_kind,
       COUNT(*) AS n,
       SUM(is_real_industrial_training) AS n_real_training,
       SUM(CASE WHEN quality_grade IN ('Q2','Q3') THEN 1 ELSE 0 END) AS n_high_quality
FROM experiments
GROUP BY round, round_index, task, experiment_kind;
