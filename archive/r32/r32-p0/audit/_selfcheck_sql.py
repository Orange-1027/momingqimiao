"""Self-check SQL: recompute the 7 core numbers with plain SQL and print (for audit/selfcheck.txt)."""
import json
import sqlite3

DB = r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\data\r32p0_experiments.sqlite"
KB = r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\kb\r32p0_kb.sqlite"
DS = r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\datasets\summary.json"

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
q = lambda s: con.execute(s).fetchone()[0]

checks = [
    ("real_industrial_training_units",
     "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1"),
    ("experiment_units_total",
     "SELECT COUNT(*) FROM experiments"),
    ("recoverable_q2q3_with_steps",
     "SELECT COUNT(*) FROM experiments e WHERE quality_grade IN ('Q2','Q3') AND EXISTS "
     "(SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"),
    ("recoverable_q3_with_steps",
     "SELECT COUNT(*) FROM experiments e WHERE quality_grade='Q3' AND EXISTS "
     "(SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"),
    ("steps", "SELECT COUNT(*) FROM steps"),
    ("candidates_rows", "SELECT COUNT(*) FROM candidates"),
    ("report_assets", "SELECT COUNT(*) FROM report_assets"),
    ("git_commit_rows", "SELECT COUNT(*) FROM report_assets WHERE doc_type IN ('commit','git_commit')"),
    ("missing_assets", "SELECT COUNT(*) FROM missing_assets"),
    ("sources", "SELECT COUNT(*) FROM sources"),
    ("qwen_calls_gateway", "SELECT COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway'"),
    ("qwen_calls_gateway_success",
     "SELECT COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' AND status='success'"),
    ("qwen_tokens_total", "SELECT SUM(COALESCE(tokens_in,0)+COALESCE(tokens_out,0)) FROM qwen_calls"),
    ("locked_terminal_never_open",
     "SELECT COUNT(*) FROM experiments WHERE extra_json LIKE '%\"locked_terminal\": \"NEVER_OPEN\"%'"),
    ("locked_terminal_opened",
     "SELECT COUNT(*) FROM experiments WHERE extra_json LIKE '%\"locked_terminal\": \"%' "
     "AND extra_json NOT LIKE '%\"locked_terminal\": \"NEVER_OPEN\"%'"),
    ("swanlab_runs", "SELECT COUNT(*) FROM swanlab_runs"),
    ("eval_items", "SELECT COUNT(*) FROM eval_items"),
]
print("== SQL core checks (data/r32p0_experiments.sqlite, mode=ro) ==")
for name, sql in checks:
    print(f"{name:36s} = {q(sql)}")
print()
print("-- real per task --")
for row in con.execute("SELECT task, COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY task"):
    print("  ", row)
print("-- quality distribution --")
for row in con.execute("SELECT quality_grade, COUNT(*) FROM experiments GROUP BY quality_grade"):
    print("  ", row)
print("-- protocol distribution --")
for row in con.execute("SELECT protocol, COUNT(*) FROM experiments GROUP BY protocol"):
    print("  ", row)
print("-- candidates dedup --")
print("  rows:", q("SELECT COUNT(*) FROM candidates"),
      "| unlinked:", q("SELECT COUNT(*) FROM candidates WHERE experiment_uid IS NULL"),
      "| distinct artifact sha:", q("SELECT COUNT(DISTINCT artifact_sha256) FROM candidates WHERE artifact_sha256 IS NOT NULL"),
      "| distinct sha|metrics:", q("SELECT COUNT(*) FROM (SELECT DISTINCT COALESCE(artifact_sha256,'')||'|'||COALESCE(metrics_json,'') FROM candidates)"))
print("-- lineage granularity --")
for row in con.execute("SELECT relation, COUNT(*) FROM lineage GROUP BY relation"):
    print("  ", row)
print("  experiment-level usable edges:", q(
    "SELECT COUNT(*) FROM lineage l WHERE EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=l.parent_uid) "
    "AND EXISTS (SELECT 1 FROM experiments e2 WHERE e2.experiment_uid=l.child_uid)"))
con.close()

kcon = sqlite3.connect(f"file:{KB}?mode=ro", uri=True)
print()
print("== KB checks (kb/r32p0_kb.sqlite, mode=ro) ==")
print("knowledge_items =", kcon.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0])
print("evidence_links  =", kcon.execute("SELECT COUNT(*) FROM evidence").fetchone()[0])
print("evidence_found  =", kcon.execute("SELECT COUNT(*) FROM evidence WHERE resolution='found'").fetchone()[0])
print("items_no_evidence =", kcon.execute(
    "SELECT COUNT(*) FROM knowledge_items k WHERE NOT EXISTS (SELECT 1 FROM evidence e WHERE e.item_id=k.id)").fetchone()[0])
print("crosscheck match =", kcon.execute("SELECT COUNT(*) FROM crosscheck WHERE status='match'").fetchone()[0],
      "/", kcon.execute("SELECT COUNT(*) FROM crosscheck").fetchone()[0])
print("available_at null =", kcon.execute(
    "SELECT COUNT(*) FROM knowledge_items WHERE available_at IS NULL").fetchone()[0])
kcon.close()

print()
print("== datasets/summary.json (snapshot) ==")
s = json.load(open(DS, encoding="utf-8"))
for k in ("generated_at", "sft_samples", "sft_high_quality", "preference_pairs_total",
          "preference_pairs_valid", "reward_records", "eval_34", "eval_candidates_extra",
          "qwen_posttraining_ready"):
    print(f"{k:28s} = {s.get(k)}")
print("temporal_leakage_check.pass =", (s.get("temporal_leakage_check") or {}).get("pass"),
      "n_errors =", (s.get("temporal_leakage_check") or {}).get("n_errors"))
print("preference.valid =", (s.get("preference") or {}).get("valid"),
      "valid_with_eval_overlap =", (s.get("preference") or {}).get("valid_with_eval_overlap"),
      "valid_without_eval_overlap =", (s.get("preference") or {}).get("valid_without_eval_overlap"))
