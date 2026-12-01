-- R32-P0 knowledge base schema (SQLite, FTS5)
-- Owner: agent-kb. Generated/consumed by kb/build_kb.py and kb/retrieve.py.
-- Design note: 知识条目 = 结构化事实/经验；evidence = 可追溯证据链接；
-- FTS5 使用 CJK bigram 预分词列（search_text）以支持中文子串检索。

PRAGMA journal_mode = DELETE;  -- 知识库为只读分发为主；DELETE 模式避免产生 -wal/-shm 伴生文件

CREATE TABLE IF NOT EXISTS kb_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT
);

CREATE TABLE IF NOT EXISTS knowledge_items (
    id                  TEXT PRIMARY KEY,
    category            TEXT NOT NULL CHECK (category IN
                            ('success','failure','mechanism','constraint',
                             'risk_boundary','procedure','comparison')),
    task_scope          TEXT NOT NULL CHECK (task_scope IN ('A','B','C','harness','common')),
    statement           TEXT NOT NULL,
    conditions_json     TEXT NOT NULL DEFAULT '[]',
    evidence_refs_json  TEXT NOT NULL DEFAULT '[]',
    counter_evidence_json TEXT NOT NULL DEFAULT '[]',
    protocol_tag        TEXT NOT NULL CHECK (protocol_tag IN
                            ('R20_high_utilization','pre_R20_legacy','protocol_agnostic')),
    available_at        TEXT NOT NULL,        -- 该知识最早可用时间 ISO-8601 (含时区)
    valid_from          TEXT,                 -- 生效时间（默认 = available_at）
    available_at_basis  TEXT,                 -- evidence_mtime_max | seed_declared
    evidence_available_at_json TEXT NOT NULL DEFAULT '[]',  -- 各证据的 mtime（时序合法性依据）
    declared_available_at TEXT,               -- seed 声明值（审计对照）
    superseded_by       TEXT,                 -- 被哪条知识取代（NULL=现行有效）
    confidence          REAL NOT NULL,        -- 0.0-1.0
    quality_grade       TEXT NOT NULL CHECK (quality_grade IN ('Q0','Q1','Q2','Q3')),
    tags                TEXT NOT NULL DEFAULT '',
    entities            TEXT NOT NULL DEFAULT '',
    round               TEXT,
    evidence_count      INTEGER NOT NULL DEFAULT 0,
    independent_evidence_count INTEGER NOT NULL DEFAULT 0,
    supersedes_count    INTEGER NOT NULL DEFAULT 0,
    search_text         TEXT NOT NULL DEFAULT '',
    derivation          TEXT,
    created_at          TEXT,
    updated_at          TEXT
);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id   TEXT PRIMARY KEY,
    item_id       TEXT NOT NULL,
    kind          TEXT NOT NULL,     -- doc|report|run_dir|run_file|experiment_uid|qwen_call|swanlab_run|sql|url
    ref           TEXT NOT NULL,
    locator       TEXT,
    note          TEXT,
    independence  TEXT NOT NULL DEFAULT 'INDEPENDENT',  -- INDEPENDENT|DUPLICATE|CORRELATED|UNKNOWN
    resolved      INTEGER NOT NULL DEFAULT 0,           -- 1=本地/库内可核验存在
    resolution    TEXT,                                 -- found|missing|pending_db|external|schema_mismatch
    sha256        TEXT,
    verified_at   TEXT,
    FOREIGN KEY (item_id) REFERENCES knowledge_items(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_evidence_item ON evidence(item_id);
CREATE INDEX IF NOT EXISTS idx_evidence_resolved ON evidence(resolution);

CREATE TABLE IF NOT EXISTS entity_index (
    entity_id      TEXT PRIMARY KEY,
    entity_type    TEXT NOT NULL,   -- architecture|feature|method|protocol|metric|mode
    name           TEXT NOT NULL,
    aliases_json   TEXT NOT NULL DEFAULT '[]',
    description    TEXT,
    item_ids_json  TEXT NOT NULL DEFAULT '[]',
    n_items        INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS lineage (
    lineage_id  TEXT PRIMARY KEY,
    from_id     TEXT NOT NULL,
    to_id       TEXT NOT NULL,
    relation    TEXT NOT NULL,   -- supersedes|refines|contradicts|generalizes|derived_from|duplicate
    note        TEXT,
    created_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_lineage_from ON lineage(from_id);
CREATE INDEX IF NOT EXISTS idx_lineage_to ON lineage(to_id);

CREATE TABLE IF NOT EXISTS crosscheck (
    id          TEXT PRIMARY KEY,
    item_ids    TEXT,
    claim       TEXT NOT NULL,
    expected    TEXT,
    observed    TEXT,
    source_sql  TEXT,
    source_db   TEXT,
    status      TEXT NOT NULL,   -- match|mismatch|pending_db|error
    checked_at  TEXT,
    note        TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    item_id UNINDEXED,
    search_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE INDEX IF NOT EXISTS idx_items_task   ON knowledge_items(task_scope);
CREATE INDEX IF NOT EXISTS idx_items_cat    ON knowledge_items(category);
CREATE INDEX IF NOT EXISTS idx_items_proto  ON knowledge_items(protocol_tag);
CREATE INDEX IF NOT EXISTS idx_items_avail  ON knowledge_items(available_at);
CREATE INDEX IF NOT EXISTS idx_items_super  ON knowledge_items(superseded_by);
