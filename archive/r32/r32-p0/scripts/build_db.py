"""Build the unified R32-P0 experiment trajectory database.

Reads all extraction JSONL records (r32-p0/extraction/*/*.jsonl), the file inventory
(work/file_inventory.jsonl.gz) and the git inventory (work/git_inventory.json), then:

  1. validates + normalises records against schema/records.md
  2. merges duplicate experiments by experiment_uid (records are complementary)
  3. derives is_real_industrial_training / metric_value / quality flags
  4. builds identity matches (local run <-> swanlab run)
  5. writes data/r32p0_experiments.sqlite, data/source_index.json, data/build_report.json
  6. writes data/canonical_counts.sql (documented counting queries)

Re-runnable: drops and recreates the DB each time. Add --incremental to keep the old DB as
backup before rebuild (raw extraction is cheap, rebuild is always full).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


TASK_HINT_PATTERNS = [
    ("B", ["bearing", "_b-", "-b-", "\\b\\", "sdk-b", " rul-dev", "bearing3"]),
    ("C", ["engine", "fb00", "fd00", "_c-", "-c-", "sdk-c", "cmapss", "rul-dev"]),
    ("A", ["gas", "_a-", "-a-", "\\a\\", "sdk-a", "acetald", "ethanol"]),
]


def infer_task_from_text(*parts) -> str | None:
    blob = " ".join(str(x).lower() for x in parts if x)
    for task, pats in TASK_HINT_PATTERNS:
        if any(p in blob for p in pats):
            return task
    return None


def infer_round_from_uid(uid: str) -> str | None:
    import re as _re
    if not isinstance(uid, str):
        return None
    m = _re.search(r"r(\d{1,2})(?:-p(\d{1,2}))?", uid.lower())
    if m:
        base = f"R{int(m.group(1))}"
        return f"{base}-P{m.group(2).upper()}" if m.group(2) else base
    return None


VALID_KINDS = {
    "source_file", "run_container", "experiment", "step", "candidate", "qwen_call",
    "swanlab_run", "report_asset", "missing_asset", "knowledge_seed", "eval_item",
    "dataset_seed", "lineage", "coverage", "unknown",
}
REQUIRED = ("record_id", "kind", "source_refs", "derivation")
MOCK_MARKERS = ("mock", "smoke", "dryrun", "dry-run", "preflight", "rehearsal", "connectivity", "sanity", "fake")
EXPERIMENT_KIND_ALIASES = {
    "industrial_training": "industrial_training_run",
    "training_run": "industrial_training_run",
    "chain": "chain_run",
    "run": "industrial_training_run",
    "sdk": "sdk_round",
    "candidate": "candidate_experiment",
    "eval": "eval_run",
    "mock": "mock_run",
}
PROMOTION_ALIASES = {
    "promote": "promoted", "promoted": "promoted", "accepted": "promoted", "adopted": "promoted",
    "reject": "rejected", "rejected": "rejected", "refused": "rejected", "gate_failed": "rejected",
    "hold": "held", "held": "held", "wait": "held", "keep": "held", "parent": "held",
    "stop": "stopped", "stopped": "stopped", "early_stop": "stopped",
    "fail": "failed", "failed": "failed", "error": "failed", "timeout": "failed",
    "unknown": "unknown", None: "unknown", "": "unknown",
}
QUALITY_RANK = {"Q3": 3, "Q2": 2, "Q1": 1, "Q0": 0, None: -1}


def g(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


JSON_FIELD_LIMIT = 32 * 1024
RAW_RECORD_LIMIT = 16 * 1024


def gj(obj, limit: int = JSON_FIELD_LIMIT) -> str | None:
    """JSON dump with size cap; oversized values are truncated with a marker (source refs kept)."""
    if obj is None:
        return None
    s = json.dumps(obj, ensure_ascii=False, default=str)
    if len(s) <= limit:
        return s
    return json.dumps({"__truncated__": True, "original_bytes": len(s), "preview": s[:limit // 2]},
                      ensure_ascii=False)


def load_records(extraction_dirs: list[Path]) -> tuple[dict[str, list[dict]], list[str]]:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    errors: list[str] = []
    for d in extraction_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.jsonl")):
            n = 0
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for ln, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        errors.append(f"{p}:{ln} json error {e}")
                        continue
                    if not isinstance(rec, dict):
                        errors.append(f"{p}:{ln} not object")
                        continue
                    rid = rec.get("record_id")
                    kind = rec.get("kind")
                    if not rid:
                        errors.append(f"{p}:{ln} missing record_id")
                        continue
                    if kind not in VALID_KINDS:
                        rec.setdefault("extra", {})["original_kind"] = kind
                        rec["kind"] = "unknown"
                        kind = "unknown"
                    for req in REQUIRED:
                        if req not in rec:
                            rec[req] = [] if req == "source_refs" else (rec.get("derivation", "unknown"))
                    # defensive: uid fields must be strings; nested records are flattened
                    for uid_field in ("experiment_uid", "step_uid", "candidate_uid", "call_uid",
                                      "run_id", "parent_uid", "child_uid", "seed_uid", "item_uid",
                                      "dataset_uid", "missing_id", "linked_step_uid"):
                        v = rec.get(uid_field)
                        if isinstance(v, dict):
                            rec[uid_field] = v.get(uid_field) or v.get("experiment_uid") or v.get("uid")
                            rec.setdefault("extra", {}).setdefault("flat_uid_from_dict", []).append(uid_field)
                        elif v is not None and not isinstance(v, str):
                            rec[uid_field] = str(v)
                    if isinstance(rec.get("step_index"), dict):
                        rec["step_index"] = None
                    rec.setdefault("source_system", "local_fs")
                    rec.setdefault("round", None)
                    rec.setdefault("task", None)
                    rec.setdefault("confidence", 0.5)
                    rec.setdefault("derived_at", C.now_iso())
                    rec["_origin_file"] = str(p)
                    by_kind[kind].append(rec)
                    n += 1
            if n:
                print(f"  loaded {n:6d} from {C.rel(p, C.WORKTREE)}")
    return by_kind, errors


def merge_experiments(recs: list[dict]) -> tuple[list[dict], dict]:
    merged: dict[str, dict] = {}
    n_merged = 0
    for r in recs:
        uid = r.get("experiment_uid") or r.get("record_id")
        r["experiment_uid"] = uid
        if uid not in merged:
            merged[uid] = r
            continue
        n_merged += 1
        base = merged[uid]
        # keep the higher quality / higher confidence version as base
        better = r if (QUALITY_RANK.get(r.get("quality_grade"), -1), r.get("confidence", 0)) > \
                       (QUALITY_RANK.get(base.get("quality_grade"), -1), base.get("confidence", 0)) else base
        other = base if better is r else r
        for k, v in other.items():
            if k.startswith("_"):
                continue
            if better.get(k) in (None, "", [], {}) and v not in (None, "", [], {}):
                better[k] = v
        extra = better.setdefault("extra", {})
        extra.setdefault("merged_from", []).append(
            {"record_id": other.get("record_id"), "source": other.get("source_system"),
             "origin": other.get("_origin_file"), "kind": other.get("experiment_kind")})
        # merge source_refs
        refs = better.get("source_refs") or []
        seen = {g(x) for x in refs}
        for x in other.get("source_refs") or []:
            if g(x) not in seen:
                refs.append(x)
        better["source_refs"] = refs
        merged[uid] = better
    return list(merged.values()), {"input_records": len(recs), "unique": len(merged), "merged_duplicates": n_merged}


def norm_kind(v: str | None) -> str:
    if not v:
        return "unknown"
    v = str(v).strip().lower()
    return EXPERIMENT_KIND_ALIASES.get(v, v if v in (
        "industrial_training_run", "chain_run", "sdk_round", "candidate_experiment",
        "swanlab_run", "eval_run", "mock_run", "analysis_run", "compat_run", "unknown") else "unknown")


def has_mock_marker(r: dict) -> bool:
    blob = " ".join(str(r.get(k, "")) for k in ("experiment_kind", "phase", "tags", "outcome_summary", "data_profile")).lower()
    blob += " " + " ".join(str(x) for x in (r.get("extra") or {}).get("tags", [])).lower()
    return any(m in blob for m in MOCK_MARKERS)


def derive_metrics(r: dict) -> None:
    m = r.get("metrics")
    if not isinstance(m, dict):
        m = {}
        r["metrics"] = m
    # common nested forms
    for src_key in ("validation_after", "validation_after_metrics", "final_metrics", "eval_metrics"):
        sub = r.get(src_key) or (r.get("extra") or {}).get(src_key)
        if isinstance(sub, dict):
            for k, v in sub.items():
                m.setdefault(k, v)
    if isinstance(r.get("metrics_json"), str):
        try:
            m.update(json.loads(r["metrics_json"]))
        except json.JSONDecodeError:
            pass
    pm = r.get("primary_metric")
    if not pm:
        for cand in ("rmse", "mae", "macro_f1", "f1", "accuracy", "acc"):
            if cand in m:
                pm = cand
                break
    r["primary_metric"] = pm
    if pm and r.get("metric_value") is None:
        v = m.get(pm)
        if isinstance(v, (int, float)):
            r["metric_value"] = float(v)
    unit = r.get("metric_unit")
    if not unit:
        unit = {"rmse": "min", "mae": "min"}.get(pm) if r.get("task") == "B" else \
               ({"rmse": "cycle", "mae": "cycle"}.get(pm) if r.get("task") == "C" else None)
        if pm in ("macro_f1", "f1", "accuracy", "acc"):
            unit = "ratio"
        r["metric_unit"] = unit


def derive_real_training(r: dict) -> int:
    """Conservative: only count as real industrial training with concrete evidence."""
    kind = norm_kind(r.get("experiment_kind"))
    extra = r.get("extra") or {}
    flags_raw = extra.get("evidence_flags") or {}
    if isinstance(flags_raw, list):
        flags = {str(x): True for x in flags_raw}
    elif isinstance(flags_raw, dict):
        flags = flags_raw
    else:
        flags = {}
    # explicit agent judgement (modern extractor writes this)
    if isinstance(extra.get("real_industrial_training"), bool):
        if extra["real_industrial_training"] and kind not in ("mock_run", "eval_run", "analysis_run", "swanlab_run", "compat_run"):
            return 1
        return 0
    if kind in ("mock_run", "eval_run", "analysis_run", "swanlab_run", "compat_run"):
        return 0
    if has_mock_marker(r):
        return 0
    if r.get("is_real_industrial_training") in (0, 1) and flags:
        return int(r["is_real_industrial_training"])
    if flags.get("actual_training") is True or flags.get("industrial_data_fit") is True:
        return 1
    if kind in ("industrial_training_run", "chain_run"):
        if r.get("fit_rows") or extra.get("fit_rows"):
            return 1
        if any(k in flags for k in ("training_artifacts", "training_artifact_present",
                                    "training_records", "industrial_validation_metrics")):
            return 1
    if kind in ("sdk_round", "candidate_experiment"):
        if flags.get("actual_training") or r.get("validation_before") is not None:
            return 1
    return 0


def norm_promotion(v) -> str:
    if isinstance(v, bool):
        return "promoted" if v else "rejected"
    return PROMOTION_ALIASES.get(v if not isinstance(v, str) else v.lower(), "unknown")


def jstr(v, limit: int = JSON_FIELD_LIMIT):
    """Return a TEXT-safe value: strings unchanged, other objects JSON-dumped (size capped)."""
    if v is None or isinstance(v, str):
        return v
    return gj(v, limit)


def insert_experiments(cur, recs: list[dict]) -> dict:
    n = 0
    kinds = Counter()
    real = 0
    for r in recs:
        kind = norm_kind(r.get("experiment_kind"))
        kinds[kind] += 1
        derive_metrics(r)
        is_real = derive_real_training(r)
        real += is_real
        cost = r.get("cost") if isinstance(r.get("cost"), dict) else {}
        metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        arch = r.get("architecture") if r.get("architecture") is not None else r.get("architecture_json")
        hyper = r.get("hyperparams") if r.get("hyperparams") is not None else r.get("hyperparams_json")
        cur.execute("""
            INSERT OR REPLACE INTO experiments (
              experiment_uid, source_system, round, round_index, phase, task, experiment_kind,
              decision_source, scope, protocol, data_profile, model_family, architecture_json,
              hyperparams_json, hypothesis, expected_gain_json, fit_rows, validation_rows,
              fit_sha256, validation_sha256, protocol_sha256, metrics_json, primary_metric,
              metric_value, metric_unit, promotion_result, outcome_summary, risk_notes, cost_json,
              cpu_seconds, wall_seconds, gateway_calls, tokens, qwen_involved, artifact_sha256,
              recoverability, quality_grade, confidence, is_real_industrial_training, n_steps,
              n_candidates, parent_uids_json, source_refs_json, extra_json, record_id, derivation, derived_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            r["experiment_uid"], r.get("source_system"), r.get("round"), C.round_rindex(r.get("round")),
            jstr(r.get("phase"), 2048), r.get("task"), kind, r.get("decision_source"), r.get("scope"),
            r.get("protocol") or "unknown", jstr(r.get("data_profile"), 2048), jstr(r.get("model_family"), 2048),
            jstr(arch, 64 * 1024), jstr(hyper, 64 * 1024), jstr(r.get("hypothesis"), 16 * 1024),
            jstr(r.get("expected_gain"), 8 * 1024),
            r.get("fit_rows"), r.get("validation_rows"), jstr(r.get("fit_sha256"), 512),
            jstr(r.get("validation_sha256"), 512), jstr(r.get("protocol_sha256"), 512),
            g(metrics), jstr(r.get("primary_metric"), 256),
            r.get("metric_value") if isinstance(r.get("metric_value"), (int, float)) else None,
            jstr(r.get("metric_unit"), 64), norm_promotion(r.get("promotion_result")),
            jstr(r.get("outcome_summary"), 16 * 1024), jstr(r.get("risk_notes"), 8 * 1024),
            g(cost) if cost else jstr(r.get("cost_json")),
            r.get("cpu_seconds") if isinstance(r.get("cpu_seconds"), (int, float)) else cost.get("cpu_seconds"),
            r.get("wall_seconds") if isinstance(r.get("wall_seconds"), (int, float)) else cost.get("wall_seconds"),
            r.get("gateway_calls") if isinstance(r.get("gateway_calls"), int) else cost.get("gateway_calls"),
            r.get("tokens") if isinstance(r.get("tokens"), int) else cost.get("tokens"),
            1 if (r.get("qwen_involved") or r.get("decision_source") in ("qwen", "hybrid")) else 0,
            jstr(r.get("artifact_sha256"), 512), r.get("recoverability"), r.get("quality_grade"),
            r.get("confidence"), is_real, 0, 0,
            jstr(r.get("parent_uids"), 4096),
            jstr(r.get("source_refs") or [], 64 * 1024), jstr(r.get("extra") or {}, 64 * 1024),
            r.get("record_id"), r.get("derivation"), r.get("derived_at"),
        ))
        n += 1
    return {"n": n, "kinds": dict(kinds), "real_training": real}


def insert_steps(cur, recs: list[dict]) -> int:
    n = 0
    for r in recs:
        uid = jstr(r.get("step_uid") or r.get("record_id"), 512)
        cur.execute("""
          INSERT OR REPLACE INTO steps (step_uid, experiment_uid, round, round_index, step_index,
            step_kind, decided_by, source_system, input_state_json, action_json, metrics_before_json,
            metrics_after_json, gate_json, promoted, reason, cost_json, "timestamp", source_refs_json,
            extra_json, derivation)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            uid, jstr(r.get("experiment_uid"), 512), r.get("round"), C.round_rindex(r.get("round") or r.get("round_label")),
            r.get("step_index") if isinstance(r.get("step_index"), (int, float))
            else (r.get("round") if isinstance(r.get("round"), (int, float)) else None),
            jstr(r.get("step_kind"), 128), jstr(r.get("decided_by"), 256), r.get("source_system"),
            jstr(r.get("input_state")), jstr(r.get("action")),
            jstr(r.get("metrics_before"), 16 * 1024), jstr(r.get("metrics_after"), 16 * 1024),
            jstr(r.get("gate")), int(r["promoted"]) if isinstance(r.get("promoted"), bool) else
            (int(r["promoted"]) if isinstance(r.get("promoted"), int) else None),
            jstr(r.get("reason"), 16 * 1024), jstr(r.get("cost")), jstr(r.get("timestamp"), 128),
            jstr(r.get("source_refs") or [], 64 * 1024), jstr(r.get("extra") or {}, 64 * 1024),
            jstr(r.get("derivation"), 512),
        ))
        n += 1
    return n


def insert_candidates(cur, recs: list[dict]) -> int:
    n = 0
    for r in recs:
        uid = jstr(r.get("candidate_uid") or r.get("record_id"), 512)
        cur.execute("""
          INSERT OR REPLACE INTO candidates (candidate_uid, experiment_uid, round, round_index, task,
            candidate_index, config_json, artifact_sha256, fit_sha256, validation_sha256, metrics_json,
            eligible, promoted, gate_reason, cost_json, source_refs_json, extra_json, derivation)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            uid, jstr(r.get("experiment_uid"), 512), r.get("round"), C.round_rindex(r.get("round")),
            r.get("task"), r.get("candidate_index") if isinstance(r.get("candidate_index"), int) else None,
            jstr(r.get("config"), 64 * 1024), jstr(r.get("artifact_sha256"), 512),
            jstr(r.get("fit_sha256"), 512), jstr(r.get("validation_sha256"), 512),
            g(r.get("metrics")) if isinstance(r.get("metrics"), dict) else jstr(r.get("metrics"), 16 * 1024),
            int(r["eligible"]) if isinstance(r.get("eligible"), bool) else
            (r["eligible"] if isinstance(r.get("eligible"), int) else None),
            int(r["promoted"]) if isinstance(r.get("promoted"), bool) else
            (r["promoted"] if isinstance(r.get("promoted"), int) else None),
            jstr(r.get("gate_reason"), 4096), jstr(r.get("cost")),
            jstr(r.get("source_refs") or [], 64 * 1024), jstr(r.get("extra") or {}, 64 * 1024),
            jstr(r.get("derivation"), 512),
        ))
        n += 1
    return n


def insert_qwen(cur, recs: list[dict]) -> int:
    n = 0
    for r in recs:
        uid = jstr(r.get("call_uid") or r.get("record_id"), 512)
        cur.execute("""
          INSERT OR REPLACE INTO qwen_calls (call_uid, experiment_uid, round, round_index, task,
            provider, model, endpoint_kind, status, request_sha256, request_path, response_sha256,
            response_text, latency_seconds, tokens_in, tokens_out, parsed_decision_json,
            linked_step_uid, industrial_outcome_json, source_refs_json, extra_json, derivation)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            uid, jstr(r.get("experiment_uid"), 512), r.get("round"), C.round_rindex(r.get("round")),
            r.get("task"), jstr(r.get("provider"), 256), jstr(r.get("model"), 256),
            jstr(r.get("endpoint_kind"), 128), jstr(r.get("status"), 64),
            jstr(r.get("request_sha256"), 512), jstr(r.get("request_path"), 1024),
            jstr(r.get("response_sha256"), 512), jstr(r.get("response_text"), 32 * 1024),
            r.get("latency_seconds") if isinstance(r.get("latency_seconds"), (int, float)) else None,
            r.get("tokens_in") if isinstance(r.get("tokens_in"), int) else None,
            r.get("tokens_out") if isinstance(r.get("tokens_out"), int) else None,
            jstr(r.get("parsed_decision"), 16 * 1024), jstr(r.get("linked_step_uid"), 512),
            jstr(r.get("industrial_outcome"), 16 * 1024), jstr(r.get("source_refs") or [], 64 * 1024),
            jstr(r.get("extra") or {}, 64 * 1024), jstr(r.get("derivation"), 512),
        ))
        n += 1
    return n


def insert_swanlab(cur, recs: list[dict]) -> int:
    n = 0
    for r in recs:
        rid = jstr(r.get("run_id") or r.get("record_id"), 512)
        labels = r.get("labels")
        if isinstance(labels, list) and labels and isinstance(labels[0], dict):
            labels = [x.get("name") if isinstance(x, dict) else x for x in labels]
        cur.execute("""
          INSERT OR REPLACE INTO swanlab_runs (run_id, project, name, state, created_at, finished_at,
            group_name, job_type, run_kind, labels_json, config_json, summary_json, url, description,
            linked_experiment_uid, log_metrics_available, source_refs_json, extra_json)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            rid, jstr(r.get("project"), 256), jstr(r.get("name"), 512), jstr(r.get("state"), 64),
            jstr(r.get("created_at"), 128), jstr(r.get("finished_at"), 128),
            jstr(r.get("group_name") or r.get("group"), 256), jstr(r.get("job_type"), 256),
            jstr(r.get("run_kind"), 128), jstr(labels), jstr(r.get("config")), jstr(r.get("summary")),
            jstr(r.get("url"), 1024), jstr(r.get("description"), 16 * 1024),
            jstr(r.get("linked_experiment_uid"), 512),
            int(bool(r.get("log_metrics_available"))), jstr(r.get("source_refs") or [], 64 * 1024),
            jstr(r.get("extra") or {}, 64 * 1024),
        ))
        n += 1
    return n


def insert_simple(cur, table: str, recs: list[dict], mapper) -> int:
    n = 0
    for r in recs:
        cur.execute(mapper["sql"], mapper["fn"](r))
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incremental", action="store_true", help="keep a backup copy of the previous DB")
    ap.add_argument("--skip-file-inventory", action="store_true")
    args = ap.parse_args()

    C.ensure_dirs()
    db_path = C.DATA_DIR / "r32p0_experiments.sqlite"
    if args.incremental and db_path.exists():
        backup = db_path.with_name(f"r32p0_experiments.{C.now_iso().replace(':', '')}.bak.sqlite")
        db_path.replace(backup)
        print(f"backup -> {backup}")
    # full rebuild: always start from a clean file so removed/shrunk records do not linger
    for suffix in ("", "-wal", "-shm"):
        stale = db_path.with_name(db_path.name + suffix) if suffix else db_path
        try:
            if stale.exists():
                stale.unlink()
        except OSError as e:
            print("WARN could not remove stale db file", stale, e)

    extraction_dirs = [
        C.RAW_DIR / "local", C.RAW_DIR / "swanlab_qwen", C.RAW_DIR / "modern",
    ]
    print("[1/6] loading extraction records")
    by_kind, errors = load_records(extraction_dirs)
    stats = {k: len(v) for k, v in by_kind.items()}
    print("  kinds:", dict(sorted(stats.items(), key=lambda kv: -kv[1])))

    # ---- normalise uid collisions (same uid, different record_id) ----
    uid_fields = {"step": ("step_uid",), "candidate": ("candidate_uid",), "qwen_call": ("call_uid",),
                  "swanlab_run": ("run_id",)}
    collisions_fixed = 0
    for kind, fields in uid_fields.items():
        seen = {}
        for r in by_kind.get(kind, []):
            for f in fields:
                uid = r.get(f)
                if not isinstance(uid, str) or not uid:
                    continue
                rid = r.get("record_id")
                prev = seen.get((f, uid))
                if prev is None:
                    seen[(f, uid)] = rid
                elif prev != rid:
                    new_uid = f"{uid}:{C.stable_uid(rid, uid)[:8]}"
                    r[f] = new_uid
                    r.setdefault("extra", {})["uid_collision_from"] = uid
                    collisions_fixed += 1
    if collisions_fixed:
        print(f"  normalised {collisions_fixed} uid collisions (kept all rows)")

    print("[2/6] merging experiments by uid")
    exp_recs, merge_stats = merge_experiments(by_kind.get("experiment", []))

    print("[3/6] creating database schema")
    ddl = C.read_text(C.SCHEMA_DIR / "sqlite_schema.sql")
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript(ddl)

    print("[4/6] inserting entities")
    ins = {}
    ins["experiments"] = insert_experiments(cur, exp_recs)
    ins["steps"] = insert_steps(cur, by_kind.get("step", []))
    ins["candidates"] = insert_candidates(cur, by_kind.get("candidate", []))
    ins["qwen_calls"] = insert_qwen(cur, by_kind.get("qwen_call", []))
    ins["swanlab_runs"] = insert_swanlab(cur, by_kind.get("swanlab_run", []))

    # qwen decision sessions (qexp:*) are recorded as light-weight experiment stubs so that
    # qwen_calls always join to an entity; they are NOT training experiments and never counted as such.
    qexp_sessions = {}
    for r in by_kind.get("qwen_call", []):
        uid = r.get("experiment_uid")
        if isinstance(uid, str) and uid.startswith("qexp:"):
            qexp_sessions.setdefault(uid, []).append(r)
    for uid, calls in qexp_sessions.items():
        rounds = sorted({str(c.get("round")) for c in calls if c.get("round")})
        rnd = rounds[0] if rounds else None
        parts = uid.split(".")
        family = parts[0].replace("qexp:", "")
        n_ok = sum(1 for c in calls if c.get("status") == "success")
        cur.execute("""INSERT OR REPLACE INTO experiments
            (experiment_uid, source_system, round, round_index, phase, task, experiment_kind,
             decision_source, scope, protocol, model_family, metrics_json, promotion_result,
             outcome_summary, cpu_seconds, wall_seconds, gateway_calls, tokens, qwen_involved,
             recoverability, quality_grade, confidence, is_real_industrial_training,
             source_refs_json, extra_json, record_id, derivation, derived_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            uid, "local_fs", rnd, C.round_rindex(rnd), "qwen_session", None, "qwen_session",
            "qwen", "A_SIMULATED", "unknown", "qwen_decision",
            g({"n_calls": len(calls), "n_success": n_ok}), "unknown",
            f"Qwen decision session {family} ({len(calls)} calls, {n_ok} success)",
            None, None, len(calls),
            sum(int(c.get("tokens_in") or 0) + int(c.get("tokens_out") or 0) for c in calls
                if isinstance(c.get("tokens_in"), (int, float)) or isinstance(c.get("tokens_out"), (int, float))),
            1, "partial", "Q1", 0.8, 0,
            g([{"path": c.get("request_path")} for c in calls if c.get("request_path")][:20]),
            g({"family": family, "call_uids": [c.get("call_uid") for c in calls][:50]}),
            f"stub:qwen_session:{family}", "build_db.py:qwen_session_stub", C.now_iso()))

    # report assets + git commits
    rep_n = 0
    for r in by_kind.get("report_asset", []):
        cur.execute("""INSERT OR REPLACE INTO report_assets
            (report_id, path, title, doc_type, round, round_index, task, claims_json,
             completeness_notes, sha256, mtime, derived_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (
            r.get("report_id") or r.get("record_id"), r.get("path") or r.get("report_path"),
            r.get("title"), r.get("doc_type"), r.get("round"), C.round_rindex(r.get("round")),
            r.get("task"), g(r.get("claims")), r.get("completeness_notes"), r.get("sha256"),
            r.get("mtime"), r.get("derived_at")))
        rep_n += 1
    # git commits as report assets -- skip if extraction already indexed them (avoid double count)
    existing_git = cur.execute(
        "SELECT COUNT(*) FROM report_assets WHERE doc_type IN ('git_commit','commit')").fetchone()[0]
    git_inv = C.read_json(C.WORK_DIR / "git_inventory.json", {}) or {}
    for c in ([] if existing_git else git_inv.get("commits", [])):
        cur.execute("""INSERT OR REPLACE INTO report_assets
            (report_id, path, title, doc_type, round, round_index, task, claims_json,
             completeness_notes, sha256, mtime, derived_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (
            f"git:{c['commit'][:12]}", "git:" + c["commit"], c.get("subject", "")[:200],
            "git_commit", c.get("round"), C.round_rindex(c.get("round")), c.get("task"),
            g({"commit": c["commit"], "parents": c.get("parents"), "refs": c.get("refs"),
               "files": c.get("files"), "insertions": c.get("insertions"),
               "deletions": c.get("deletions"), "top_paths": c.get("top_paths"),
               "author_date": c.get("author_date")}),
            c.get("body_head"), None, c.get("commit_date"), C.now_iso()))
        rep_n += 1

    # dataset seeds / eval items / missing / lineage / coverage
    ds_n = 0
    for r in by_kind.get("dataset_seed", []):
        cur.execute("""INSERT OR REPLACE INTO dataset_assets
            (dataset_uid, path, format, n_samples, sample_kind, round, task, schema_notes,
             leakage_notes, usable, sha256, source_refs_json, extra_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            r.get("dataset_uid") or r.get("record_id"), r.get("path"), r.get("format"),
            r.get("n_samples"), r.get("sample_kind"), r.get("round"), r.get("task"),
            r.get("schema_notes"), r.get("leakage_notes"),
            int(r["usable"]) if r.get("usable") is not None else None, r.get("sha256"),
            g(r.get("source_refs") or []), g(r.get("extra") or {})))
        ds_n += 1
    ev_n = 0
    for r in by_kind.get("eval_item", []):
        cur.execute("""INSERT OR REPLACE INTO eval_items
            (item_uid, ability, question, rubric, record_ref, sha256, source_stage, use,
             overlap_flags_json, extra_json)
            VALUES (?,?,?,?,?,?,?,?,?,?)""", (
            r.get("item_uid") or r.get("record_id"), r.get("ability"), r.get("question"),
            r.get("rubric"), r.get("record_ref") or r.get("record"), r.get("sha256"),
            r.get("source_stage") or ("P3" if r.get("provenance") == "P3" else None),
            r.get("use"), g(r.get("overlap_flags")), g(r.get("extra") or {})))
        ev_n += 1
    miss_n = 0
    for r in by_kind.get("missing_asset", []):
        cur.execute("""INSERT OR REPLACE INTO missing_assets
            (missing_id, expected_asset, reason, round, round_index, task, evidence_refs_json,
             impact, extra_json) VALUES (?,?,?,?,?,?,?,?,?)""", (
            r.get("missing_id") or r.get("record_id"), r.get("expected_asset"), r.get("reason"),
            r.get("round"), C.round_rindex(r.get("round")), r.get("task"),
            g(r.get("source_refs") or r.get("evidence_refs") or []), r.get("impact"),
            g(r.get("extra") or {})))
        miss_n += 1
    lin_n = 0
    for r in by_kind.get("lineage", []):
        cur.execute("""INSERT OR REPLACE INTO lineage
            (parent_uid, child_uid, relation, round, source_refs_json, extra_json)
            VALUES (?,?,?,?,?,?)""", (
            r.get("parent_uid"), r.get("child_uid"), r.get("relation"),
            r.get("round"), g(r.get("source_refs") or []), g(r.get("extra") or {})))
        lin_n += 1
    cov_n = 0
    for r in by_kind.get("coverage", []):
        cur.execute("""INSERT OR REPLACE INTO coverage
            (coverage_id, scope, dimension, key, value_json, notes) VALUES (?,?,?,?,?,?)""", (
            r.get("coverage_id") or r.get("record_id"), r.get("scope"), r.get("dimension"),
            r.get("key"), g(r.get("value")), r.get("notes")))
        cov_n += 1

    # raw records archive: only kinds without a dedicated table (keeps the DB compact);
    # entity kinds are already normalised into their own tables and can be re-derived from extraction files.
    DEDICATED_TABLES = {"experiment", "step", "candidate", "qwen_call", "swanlab_run",
                        "report_asset", "dataset_seed", "eval_item", "missing_asset",
                        "lineage", "coverage"}
    raw_n = 0
    for kind, recs in by_kind.items():
        if kind == "source_file" or kind in DEDICATED_TABLES:
            continue
        for r in recs:
            r2 = {k: v for k, v in r.items() if k != "_origin_file"}
            cur.execute("""INSERT OR REPLACE INTO raw_records
                (record_id, kind, source_system, round, task, record_json, origin_file)
                VALUES (?,?,?,?,?,?,?)""", (
                r.get("record_id"), kind, r.get("source_system"), r.get("round"),
                r.get("task"), gj(r2, RAW_RECORD_LIMIT), r.get("_origin_file")))
            raw_n += 1

    print("[5/6] loading sources index")
    src_n = 0
    inv_path = C.WORK_DIR / "file_inventory.jsonl.gz"
    seen_paths = set()
    if not args.skip_file_inventory and inv_path.exists():
        with gzip.open(inv_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = r.get("path")
                if not p or p in seen_paths:
                    continue
                seen_paths.add(p)
                cur.execute("""INSERT OR REPLACE INTO sources
                    (source_id, source_system, path, url, root, file_kind, family, round,
                     round_index, task, size, mtime, sha256, notes)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    r.get("record_id") or f"src:{C.stable_uid(p)}", "local_fs", p, None,
                    r.get("root"), r.get("file_kind"),
                    (p.split("experiments\\")[-1].split("\\")[0] if "experiments\\" in p else r.get("root")),
                    r.get("round"), r.get("round_index"), r.get("task"), r.get("size"),
                    r.get("mtime"), r.get("sha256"), None))
                src_n += 1
    # add any source_refs paths not in the file inventory
    extra_src = 0
    for kind, recs in by_kind.items():
        for r in recs:
            for ref in r.get("source_refs") or []:
                p = ref.get("path") if isinstance(ref, dict) else None
                if not p or p in seen_paths or (not os.path.exists(p)):
                    continue
                seen_paths.add(p)
                try:
                    st = os.stat(p)
                    size, mtime = st.st_size, C._dt.datetime.fromtimestamp(st.st_mtime, C._dt.timezone.utc).isoformat(timespec="seconds")
                except OSError:
                    size, mtime = None, None
                cur.execute("""INSERT OR REPLACE INTO sources
                    (source_id, source_system, path, url, root, file_kind, family, round,
                     round_index, task, size, mtime, sha256, notes)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
                    f"src:{C.stable_uid(p)}", "local_fs", p, None, "extraction_ref", None,
                    None, r.get("round"), C.round_rindex(r.get("round")), r.get("task"), size, mtime,
                    (ref.get("sha256") if isinstance(ref, dict) else None), f"referenced_by:{kind}"))
                extra_src += 1
                src_n += 1

    print("[6/6] identity matching + aggregates")
    # swanlab run <-> experiment
    links = 0
    cur.execute("SELECT run_id, name, config_json, linked_experiment_uid FROM swanlab_runs")
    sw_rows = cur.fetchall()
    cur.execute("SELECT experiment_uid, extra_json, source_refs_json, round, task FROM experiments")
    exp_rows = cur.fetchall()
    exp_index = {}
    for uid, extra_json, refs_json, rnd, task in exp_rows:
        extra = json.loads(extra_json or "{}")
        for key in ("run_name", "experiment_name", "name", "experiment_id", "container_name"):
            v = extra.get(key)
            if isinstance(v, str):
                exp_index[(key, v)] = uid
        refs = json.loads(refs_json or "[]")
        for ref in refs:
            p = ref.get("path") if isinstance(ref, dict) else None
            if p:
                base = os.path.basename(p.rstrip("\\/"))
                exp_index.setdefault(("path_base", base), uid)
    # ---- path-suffix index for experiments (used by swanlab + qwen linkers) ----
    def norm_path(x: str) -> str:
        s = str(x or "").lower().replace("/", "\\")
        for marker in ("outputs\\experiments\\", "experiments\\"):
            if marker in s:
                s = s.split(marker, 1)[1]
                break
        return s.strip("\\")

    exp_path_index = {}      # normalised container path -> experiment_uid
    exp_family_index = {}    # (round, family) -> [experiment_uid]
    cur.execute("SELECT experiment_uid, round, extra_json, source_refs_json FROM experiments")
    for uid, rnd, extra_json, refs_json in cur.fetchall():
        extra = json.loads(extra_json or "{}")
        refs = json.loads(refs_json or "[]")
        paths = []
        for key in ("container_path", "container_rel", "run_dir", "linked_local_path",
                    "unit_rel", "family_path", "rounds_file", "config_snapshot_path"):
            v = extra.get(key)
            if isinstance(v, str):
                paths.append(v)
        for ref in refs:
            if isinstance(ref, dict) and isinstance(ref.get("path"), str):
                paths.append(ref["path"])
        for raw in paths:
            npth = norm_path(raw)
            if not npth:
                continue
            exp_path_index.setdefault(npth, uid)
            first = npth.split("\\")[0]
            exp_family_index.setdefault((str(rnd), first), []).append(uid)
        fam = extra.get("family")
        if isinstance(fam, str):
            exp_family_index.setdefault((str(rnd), fam), []).append(uid)

    exp_base_index = {}
    for pth, uid in exp_path_index.items():
        base = pth.rsplit("\\", 1)[-1]
        if base:
            exp_base_index.setdefault(base, uid)

    def match_by_path(raw_path: str, rnd=None) -> str | None:
        npth = norm_path(raw_path)
        if not npth:
            return None
        if npth in exp_path_index:
            return exp_path_index[npth]
        base = npth.rsplit("\\", 1)[-1]
        if base in exp_base_index:
            return exp_base_index[base]
        for part in reversed(npth.split("\\")):
            if part in exp_base_index:
                return exp_base_index[part]
        # longest prefix match
        parts = npth.split("\\")
        for cut in range(len(parts) - 1, 0, -1):
            cand = "\\".join(parts[:cut])
            if cand in exp_path_index:
                return exp_path_index[cand]
        if rnd is not None:
            first = parts[0] if parts else ""
            fam_hits = exp_family_index.get((str(rnd), first)) or []
            if len(fam_hits) == 1:
                return fam_hits[0]
        return None

    # ---- swanlab run -> experiment ----
    cur.execute("SELECT run_id, name, config_json, extra_json FROM swanlab_runs")
    for run_id, name, config_json, extra_json in cur.fetchall():
        cfg = json.loads(config_json or "{}")
        extra = json.loads(extra_json or "{}")
        uid = None
        for candidate_key in (("run_name", name), ("experiment_name", name), ("name", name)):
            uid = exp_index.get(candidate_key)
            if uid:
                break
        if not uid:
            for raw in (extra.get("linked_local_path"), extra.get("run_dir")):
                if isinstance(raw, str):
                    uid = match_by_path(raw)
                    if uid:
                        break
        if not uid:
            eid = (cfg.get("experiment_id") if isinstance(cfg, dict) else None) or \
                  ((cfg.get("config") or {}).get("experiment_id")
                   if isinstance(cfg, dict) and isinstance(cfg.get("config"), dict) else None)
            if eid:
                uid = exp_index.get(("experiment_id", str(eid)))
        if uid:
            cur.execute("UPDATE swanlab_runs SET linked_experiment_uid=? WHERE run_id=?", (uid, run_id))
            cur.execute("INSERT OR REPLACE INTO identity_map VALUES (?,?,?,?,?,?)", (
                f"idmap:{C.stable_uid(run_id, uid)[:16]}", uid, "swanlab_run", run_id, 0.85, "swanlab_path_or_name"))
            links += 1

    # ---- qwen call -> experiment (run-dir prefix) ----
    qlinks = 0
    cur.execute("SELECT call_uid, event_uid FROM (SELECT call_uid, NULL AS event_uid FROM qwen_calls)")
    cur.execute("SELECT call_uid, experiment_uid, request_path, round, extra_json FROM qwen_calls")
    for call_uid, old_uid, request_path, rnd, extra_json in cur.fetchall():
        if old_uid and not str(old_uid).startswith("qexp:"):
            continue
        extra = json.loads(extra_json or "{}")
        paths = [request_path] if request_path else []
        for k in ("run_dir", "container_path", "linked_local_path"):
            if isinstance(extra.get(k), str):
                paths.append(extra[k])
        uid = None
        for raw in paths:
            if not isinstance(raw, str):
                continue
            uid = match_by_path(raw, rnd)
            if uid:
                break
        if uid:
            cur.execute("UPDATE qwen_calls SET experiment_uid=? WHERE call_uid=?", (uid, call_uid))
            qlinks += 1

    # n_steps / n_candidates aggregates
    cur.execute("UPDATE experiments SET n_steps=(SELECT COUNT(*) FROM steps WHERE steps.experiment_uid=experiments.experiment_uid)")
    cur.execute("UPDATE experiments SET n_candidates=(SELECT COUNT(*) FROM candidates WHERE candidates.experiment_uid=experiments.experiment_uid)")

    # ---- fill null task / round where confidently inferable ----
    cur.execute("SELECT call_uid, request_path, round, task, extra_json FROM qwen_calls")
    for call_uid, req_path, rnd, task, extra_json in cur.fetchall():
        extra = json.loads(extra_json or "{}")
        new_task = task or infer_task_from_text(req_path, extra.get("batch"), extra.get("label"),
                                               extra.get("run_dir"), extra.get("call_id"))
        new_round = rnd or infer_round_from_uid(call_uid)
        if new_task or new_round:
            cur.execute("UPDATE qwen_calls SET task=COALESCE(?, task), round=COALESCE(?, round), round_index=? WHERE call_uid=?",
                        (new_task, new_round, C.round_rindex(new_round), call_uid))
    cur.execute("SELECT experiment_uid, round, task, phase, hypothesis, extra_json, source_refs_json FROM experiments")
    for uid, rnd, task, phase, hypo, extra_json, refs_json in cur.fetchall():
        extra = json.loads(extra_json or "{}")
        refs = json.loads(refs_json or "[]")
        paths = [extra.get("container_path"), extra.get("family"), extra.get("run_dir")]
        paths += [r.get("path") for r in refs if isinstance(r, dict)]
        new_task = task or infer_task_from_text(*paths, phase, hypo)
        new_round = rnd or infer_round_from_uid(uid)
        if new_task or new_round:
            cur.execute("UPDATE experiments SET task=COALESCE(?, task), round=COALESCE(?, round), round_index=? WHERE experiment_uid=?",
                        (new_task, new_round, C.round_rindex(new_round), uid))

    # FTS
    cur.execute("DELETE FROM search_fts")
    for uid, rnd, task, kind, fam, hypo, outcome, arch, risk in cur.execute(
            "SELECT experiment_uid, round, task, experiment_kind, model_family, hypothesis, outcome_summary, architecture_json, risk_notes FROM experiments").fetchall():
        cur.execute("INSERT INTO search_fts (entity_type, entity_id, title, body, tags) VALUES (?,?,?,?,?)",
                    ("experiment", uid, f"{rnd or ''} {task or ''} {kind or ''} {fam or ''}".strip(),
                     " ".join(str(x) for x in (hypo, outcome, arch, risk) if x)[:8000],
                     " ".join(str(x) for x in (task, kind, fam) if x)))
    for rid, title, claims, rnd, task, doc_type in cur.execute(
            "SELECT report_id, title, claims_json, round, task, doc_type FROM report_assets").fetchall():
        cur.execute("INSERT INTO search_fts (entity_type, entity_id, title, body, tags) VALUES (?,?,?,?,?)",
                    ("report", rid, title or "", (claims or "")[:8000], " ".join(str(x) for x in (rnd, task, doc_type) if x)))
    for run_id, name, desc, state in cur.execute("SELECT run_id, name, description, state FROM swanlab_runs").fetchall():
        cur.execute("INSERT INTO search_fts (entity_type, entity_id, title, body, tags) VALUES (?,?,?,?,?)",
                    ("swanlab_run", run_id, name or "", desc or "", str(state or "")))

    # meta + coverage rows
    cur.execute("INSERT OR REPLACE INTO meta VALUES ('built_at', ?)", (C.now_iso(),))
    cur.execute("INSERT OR REPLACE INTO meta VALUES ('baseline_commit', 'e1247ea')")
    cur.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', 'r32p0-v1')")
    cur.execute("INSERT OR REPLACE INTO meta VALUES ('n_extraction_records', ?)", (str(sum(stats.values())),))
    for dim, key, val in [
        ("kind", k, v) for k, v in stats.items()
    ] + [
        ("experiments", "by_kind", ins["experiments"]["kinds"]),
        ("experiments", "real_industrial_training", ins["experiments"]["real_training"]),
        ("sources", "total", src_n),
        ("sources", "from_extraction_refs", extra_src),
        ("identity", "swanlab_links", links),
        ("merge", "experiments", merge_stats),
    ]:
        cur.execute("INSERT OR REPLACE INTO coverage VALUES (?,?,?,?,?,?)",
                    (f"cov:{C.stable_uid(dim, key)[:16]}", "build", dim, key, g(val), None))
    con.commit()

    # source index json: record -> source refs (only paths referenced by extraction records);
    # the full 165k-file index lives in the sources table (queryable) to keep this file reviewable.
    ref_index = defaultdict(set)
    for kind, recs in by_kind.items():
        for r in recs:
            rid = r.get("record_id")
            for ref in r.get("source_refs") or []:
                if isinstance(ref, dict) and ref.get("path"):
                    ref_index[ref["path"]].add(rid)
                elif isinstance(ref, dict) and ref.get("url"):
                    ref_index[ref["url"]].add(rid)
    C.write_json(C.DATA_DIR / "source_index.json", {
        "generated_at": C.now_iso(),
        "n_referenced_paths": len(ref_index),
        "n_total_files_indexed": cur.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
        "note": "full file-level index is in SQLite table `sources`; this file maps source path -> record_ids",
        "references": {k: sorted(v)[:50] for k, v in sorted(ref_index.items())},
    })

    # canonical counts SQL
    (C.DATA_DIR / "canonical_counts.sql").write_text(CANONICAL_SQL, encoding="utf-8")

    # build report
    def one(q):
        try:
            return cur.execute(q).fetchone()[0]
        except sqlite3.Error as e:
            return f"ERR {e}"

    report = {
        "generated_at": C.now_iso(),
        "db": str(db_path),
        "extraction_records": stats,
        "validation_errors": errors[:200],
        "n_validation_errors": len(errors),
        "merged_experiments": merge_stats,
        "inserted": ins,
        "n_steps": one("SELECT COUNT(*) FROM steps"), "n_candidates": one("SELECT COUNT(*) FROM candidates"),
        "n_qwen_calls": one("SELECT COUNT(*) FROM qwen_calls"), "n_swanlab_runs": one("SELECT COUNT(*) FROM swanlab_runs"),
        "n_report_assets": rep_n, "n_dataset_assets": ds_n, "n_eval_items": ev_n,
        "n_missing_assets": miss_n, "n_lineage": lin_n, "n_coverage": cov_n,
        "n_raw_records": raw_n, "n_sources": src_n, "n_identity_links": links, "n_qwen_experiment_links": qlinks,
        "counts": {
            "experiments": one("SELECT COUNT(*) FROM experiments"),
            "real_training": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1"),
            "experiments_q2q3": one("SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3')"),
            "experiments_with_steps": one("SELECT COUNT(DISTINCT experiment_uid) FROM steps"),
            "qwen_calls_success": one("SELECT COUNT(*) FROM qwen_calls WHERE status='success'"),
            "qwen_calls_total": one("SELECT COUNT(*) FROM qwen_calls"),
            "swanlab_runs": one("SELECT COUNT(*) FROM swanlab_runs"),
            "report_assets": one("SELECT COUNT(*) FROM report_assets"),
        },
        "by_round": [dict(zip(("round", "n", "real", "q2q3"), row)) for row in cur.execute(
            """SELECT round, COUNT(*), SUM(is_real_industrial_training),
                      SUM(CASE WHEN quality_grade IN ('Q2','Q3') THEN 1 ELSE 0 END)
               FROM experiments GROUP BY round ORDER BY MIN(round_index)""").fetchall()],
        "by_task": [dict(zip(("task", "n", "real"), row)) for row in cur.execute(
            "SELECT task, COUNT(*), SUM(is_real_industrial_training) FROM experiments GROUP BY task").fetchall()],
        "by_kind": [dict(zip(("kind", "n", "real"), row)) for row in cur.execute(
            "SELECT experiment_kind, COUNT(*), SUM(is_real_industrial_training) FROM experiments GROUP BY experiment_kind").fetchall()],
        "by_promotion": [dict(zip(("promotion", "n"), row)) for row in cur.execute(
            "SELECT promotion_result, COUNT(*) FROM experiments GROUP BY promotion_result").fetchall()],
    }
    C.write_json(C.DATA_DIR / "build_report.json", report)
    con.commit()
    cur.execute("ANALYZE")
    con.commit()
    con.close()
    # compact the database (raw archive + trunced JSON can leave free pages)
    try:
        con2 = sqlite3.connect(db_path)
        con2.execute("VACUUM")
        con2.close()
    except sqlite3.Error as e:
        print("vacuum skipped:", e)

    print(json.dumps({k: report[k] for k in ("n_steps", "n_candidates", "n_qwen_calls", "n_swanlab_runs",
                                            "n_report_assets", "n_sources", "n_identity_links",
                                            "n_validation_errors")}, ensure_ascii=False, indent=2))
    print("counts:", json.dumps(report["counts"], ensure_ascii=False))
    print("by_round:", json.dumps(report["by_round"], ensure_ascii=False)[:1500])
    return 0


CANONICAL_SQL = """-- R32-P0 统计口径（可复现）
-- 用法: sqlite3 r32p0_experiments.sqlite < canonical_counts.sql

-- 0) 总览
SELECT 'experiments_total', COUNT(*) FROM experiments;
SELECT 'experiments_real_industrial_training', COUNT(*) FROM experiments WHERE is_real_industrial_training=1;
SELECT 'experiments_with_full_trajectory', COUNT(DISTINCT experiment_uid) FROM experiments
  WHERE quality_grade IN ('Q2','Q3') AND experiment_uid IN (SELECT experiment_uid FROM steps);
SELECT 'steps_total', COUNT(*) FROM steps;

-- 1) 历史真实工业训练实验数量（按实验单元口径：chain/arm/run 各计 1）
SELECT round, COUNT(*) FROM experiments
  WHERE is_real_industrial_training=1 GROUP BY round ORDER BY MIN(round_index);
SELECT 'real_industrial_training_total', COUNT(*) FROM experiments WHERE is_real_industrial_training=1;

-- 1b) 真实工业训练（按任务 A/B/C 口径）
SELECT task, COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY task;

-- 2) 可恢复完整实验轨迹数量（Q2/Q3 且有 step 或容器完整）
SELECT 'recoverable_full_trajectory', COUNT(*) FROM experiments
  WHERE quality_grade IN ('Q2','Q3')
    AND (n_steps>0 OR extra_json LIKE '%"recoverability": "full"%');
SELECT quality_grade, COUNT(*) FROM experiments GROUP BY quality_grade;

-- 3) 有效知识条目数量
SELECT 'knowledge_items', COUNT(*) FROM knowledge_items;

-- 4) 高质量 SFT 候选样本数量
SELECT 'sft_candidates', COUNT(*) FROM dataset_samples WHERE dataset_role='sft';

-- 5) 严格有效的偏好候选对数量
SELECT 'preference_pairs_valid', COUNT(*) FROM preference_pairs WHERE valid=1;

-- 6) 独立合法评估状态数量
SELECT 'independent_legal_states', COUNT(DISTINCT parent_state) FROM eval_states;

-- 7) Qwen 后训练准入条件
SELECT 'qwen_calls_real_total', COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway';
SELECT 'qwen_calls_real_success', COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' AND status='success';
SELECT round, COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' GROUP BY round;

-- 8) 混淆风险检查
SELECT 'swanlab_runs', COUNT(*) FROM swanlab_runs;
SELECT 'swanlab_linked_to_experiment', COUNT(*) FROM swanlab_runs WHERE linked_experiment_uid IS NOT NULL;
SELECT 'mock_experiments', COUNT(*) FROM experiments WHERE experiment_kind='mock_run';
SELECT protocol, COUNT(*) FROM experiments GROUP BY protocol;
SELECT scope, COUNT(*) FROM experiments GROUP BY scope;
"""


if __name__ == "__main__":
    sys.exit(main())
