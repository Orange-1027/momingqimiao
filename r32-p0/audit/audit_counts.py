"""R32-P0 independent audit + recount (agent-audit, T5).

Independently recomputes the 7 headline numbers and audits data quality, dedup,
legality and temporal leakage. Does NOT import or call scripts/canonical_counts.py;

Usage:
  python audit/audit_counts.py            # full run (independent training.json scan included)
  python audit/audit_counts.py --reuse-scan   # reuse audit/_training_scan_cache.json if fresh

Outputs:
  audit/independent_counts.json   machine-readable audit facts (all numbers below)
  audit/_training_scan_cache.json  independent training.json scan cache
All inputs are read-only: unified DB, KB DB, extraction JSONL, work/*.json, raw experiment dirs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

R32 = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0")
MAIN = Path(r"D:\zhixun-engine")
EXP_ROOT = MAIN / "outputs" / "experiments"
DATA_DB = R32 / "data" / "r32p0_experiments.sqlite"
KB_DB = R32 / "kb" / "r32p0_kb.sqlite"
AUDIT = R32 / "audit"
SCAN_CACHE = AUDIT / "_training_scan_cache.json"
OUT = AUDIT / "independent_counts.json"
KB_RETRIEVE_DIR = R32 / "kb"

NOW = dt.datetime.now(dt.timezone.utc).astimezone()


def now_iso() -> str:
    return NOW.isoformat(timespec="seconds")


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha256_file(p: Path, chunk: int = 1 << 20) -> str | None:
    h = hashlib.sha256()
    try:
        with p.open("rb") as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def norm_sha(v) -> str:
    if not isinstance(v, str):
        return ""
    s = v.strip().lower()
    for pre in ("sha256:", "sha256-"):
        if s.startswith(pre):
            s = s[len(pre):]
    return s


def is_sha(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def iter_jsonl(p: Path):
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {"__parse_error__": line[:200]}
    except OSError:
        return


def walk_experiments():
    """Yield every file path under outputs/experiments (dirs pruned of heavy VCS dirs)."""
    for dp, dn, fns in os.walk(EXP_ROOT):
        dn[:] = [d for d in dn if d not in (".git", "__pycache__", "node_modules")]
        for fn in fns:
            yield Path(dp) / fn


# ---------------------------------------------------------------------------
# 1) Independent scan of training.json evidence (population-level recount)
# ---------------------------------------------------------------------------
def independent_training_scan() -> dict:
    n_all = n_training = 0
    by_family_tj = Counter()
    events: dict[str, dict] = {}
    checkpoints: set[str] = set()
    parent_states: set[tuple] = set()
    parent_state_rows: list[dict] = []
    bad_json = 0
    no_ckpt = 0
    for p in walk_experiments():
        n_all += 1
        if p.name.lower() != "training.json":
            continue
        n_training += 1
        try:
            d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            bad_json += 1
            continue
        if not isinstance(d, dict):
            bad_json += 1
            continue
        rel = p.relative_to(EXP_ROOT)
        family = rel.parts[0]
        by_family_tj[family] += 1
        task = d.get("profile") or d.get("task") or "?"
        task = str(task).upper() if str(task).upper() in ("A", "B", "C") else str(task)
        train_sha = norm_sha(d.get("train_sha256") or d.get("fit_sha256"))
        val_sha = norm_sha(d.get("validation_sha256"))
        parent = norm_sha(d.get("parent_checkpoint_sha256"))
        ckpt = norm_sha(d.get("checkpoint_sha256"))
        lr = d.get("learning_rate")
        steps = d.get("final_steps") or d.get("steps")
        epochs = d.get("final_epochs") or d.get("epochs")
        train_rows = d.get("train_rows") or 0
        train_sec = d.get("training_seconds") or 0
        if not ckpt:
            no_ckpt += 1
        if not ckpt and not train_sha:
            continue
        actual = bool(train_rows and (
            ckpt or (isinstance(steps, (int, float)) and steps > 0) or (train_sec or 0) > 0))
        if not actual:
            continue
        key = "|".join(str(x) for x in (task, train_sha, val_sha, parent, ckpt, lr, steps, epochs))
        k = hashlib.sha256(key.encode()).hexdigest()[:20]
        ent = events.get(k)
        if ent is None:
            events[k] = {"task": task, "train_sha": train_sha, "val_sha": val_sha,
                         "parent": parent, "ckpt": ckpt, "n_sources": 1,
                         "family": family, "train_rows": train_rows}
        else:
            ent["n_sources"] += 1
        if val_sha:
            parent_states.add((task, parent, val_sha))
            parent_state_rows.append({"task": task, "parent": parent, "val_sha": val_sha,
                                      "family": family})
        if ckpt:
            checkpoints.add(ckpt)
    # protocol split for parent states: R20 protocol == main-line round >=20; legacy otherwise.
    def protocol_of(family: str) -> str:
        low = family.lower()
        m = re.match(r"r(\d+)", low)
        if m:
            return "R20_high_utilization" if int(m.group(1)) >= 20 else "pre_R20_legacy"
        if low.startswith("d") or low.startswith("llm-harness") or low.startswith("bc-") \
                or low.startswith("batch9") or low.startswith("next-stage") \
                or low.startswith("second-trial") or low.startswith("system") \
                or low.startswith("swanlab-"):
            return "pre_R20_legacy"
        return "unknown"

    ps_by_task = Counter()
    ps_by_proto = Counter()
    ps_by_family = Counter()
    ps4: set[tuple] = set()
    state_rep = {}
    for row in parent_state_rows:
        state_rep.setdefault((row["task"], row["parent"], row["val_sha"]), row)
    for row in parent_state_rows:
        ps_by_family[row["family"]] += 1
    for rep in state_rep.values():
        ps_by_task[rep["task"]] += 1
        ps_by_proto[protocol_of(rep["family"])] += 1
        ps4.add((rep["task"], rep["parent"], rep["val_sha"], protocol_of(rep["family"])))
    by_task_events = Counter(e["task"] for e in events.values())
    fam_events = Counter(e["family"] for e in events.values())
    n_srcs = [e["n_sources"] for e in events.values()]
    return {
        "checked_at": now_iso(),
        "_events": list(events.values()),
        "root": str(EXP_ROOT),
        "files_walked": n_all,
        "training_json_files": n_training,
        "training_json_bad_json": bad_json,
        "training_json_without_checkpoint": no_ckpt,
        "distinct_training_events": len(events),
        "distinct_checkpoints": len(checkpoints),
        "distinct_parent_validation_states": len(parent_states),
        "distinct_parent_validation_protocol_states": len(ps4),
        "parent_validation_states_by_task": dict(ps_by_task),
        "parent_validation_states_by_protocol": dict(ps_by_proto),
        "parent_validation_states_by_family_top": dict(ps_by_family.most_common(20)),
        "events_by_task": dict(by_task_events),
        "events_by_family_top": dict(fam_events.most_common(25)),
        "duplication": {
            "events_with_multiple_source_files": sum(1 for n in n_srcs if n > 1),
            "max_source_files_per_event": max(n_srcs) if n_srcs else 0,
            "files_per_event_ratio": round(n_training / max(1, len(events)), 2),
        },
        "training_json_by_family_top": dict(by_family_tj.most_common(15)),
    }


# ---------------------------------------------------------------------------
# 2) Extraction JSONL contract validation (independent of build_db)
# ---------------------------------------------------------------------------
REQUIRED = ["record_id", "kind", "source_system", "source_refs", "derivation", "derived_at", "confidence"]
EXTRACT_FILES = [
    ("local", "experiments.jsonl", "experiment"),
    ("local", "steps.jsonl", "step"),
    ("local", "candidates.jsonl", "candidate"),
    ("local", "run_containers.jsonl", "run_container"),
    ("local", "report_assets.jsonl", "report_asset"),
    ("local", "missing_assets.jsonl", "missing_asset"),
    ("local", "dataset_seeds.jsonl", "dataset_seed"),
    ("local", "git_commits.jsonl", "report_asset"),
    ("swanlab_qwen", "qwen_calls.jsonl", "qwen_call"),
    ("swanlab_qwen", "swanlab_runs.jsonl", "swanlab_run"),
    ("swanlab_qwen", "eval_items.jsonl", "eval_item"),
    ("swanlab_qwen", "qwen_round_records.jsonl", "step"),
    ("modern", "experiments.jsonl", "experiment"),
    ("modern", "steps.jsonl", "step"),
    ("modern", "candidates.jsonl", "candidate"),
    ("modern", "run_containers.jsonl", "run_container"),
    ("modern", "lineage.jsonl", "lineage"),
    ("modern", "missing_assets.jsonl", "missing_asset"),
]


def resolve_ref_path(ref: str) -> tuple[Path, str]:
    """Return (abs_path, base_kind). Handles abs paths and relative experiment-root refs."""
    r = str(ref).replace("/", os.sep)
    if os.path.isabs(r):
        return Path(r), "absolute"
    cand = EXP_ROOT / r
    return cand, "relative_experiments_root"


def extraction_contract_audit() -> dict:
    files = {}
    total_rows = 0
    total_bad = 0
    all_ids: dict[str, list[str]] = defaultdict(list)
    ref_check_pool: list[tuple[str, str, int]] = []  # (file, path, idx)
    for agent, fn, kind in EXTRACT_FILES:
        p = R32 / "extraction" / agent / fn
        rows = 0
        bad_json = 0
        missing = Counter()
        empty_refs = 0
        dup_in_file = 0
        ids_in_file: set[str] = set()
        ref_total = 0
        ref_bad = 0
        examples = []
        for i, rec in enumerate(iter_jsonl(p)):
            rows += 1
            if "__parse_error__" in rec:
                bad_json += 1
                continue
            rid = rec.get("record_id")
            if not rid:
                missing["record_id"] += 1
            else:
                if rid in ids_in_file:
                    dup_in_file += 1
                ids_in_file.add(rid)
                all_ids[rid].append(f"{agent}/{fn}")
            for f in REQUIRED:
                if f != "record_id" and (f not in rec or rec.get(f) in (None, "", [], {})):
                    missing[f] += 1
            if not rec.get("source_refs"):
                empty_refs += 1
            if kind == "experiment":
                for f in ("experiment_uid", "experiment_kind", "quality_grade", "protocol"):
                    if not rec.get(f):
                        missing[f] += 1
            refs = rec.get("source_refs") or []
            if isinstance(refs, list):
                for r in refs:
                    ref_total += 1
                    rp = r.get("path") if isinstance(r, dict) else r
                    if not rp:
                        ref_bad += 1
                        continue
                    abs_p, _ = resolve_ref_path(rp)
                    if len(ref_check_pool) < 400_000:
                        ref_check_pool.append((str(abs_p), f"{agent}/{fn}", i))
            if len(examples) < 3:
                examples.append(rid)
        total_rows += rows
        total_bad += bad_json
        files[f"{agent}/{fn}"] = {
            "rows": rows, "kind": kind, "bad_json": bad_json,
            "duplicate_record_id_in_file": dup_in_file,
            "records_missing_required_field": dict(missing),
            "records_without_source_refs": empty_refs,
            "source_refs_total": ref_total,
        }
    # path existence check: all refs (dedup by path)
    uniq_paths = {}
    for path, src, idx in ref_check_pool:
        uniq_paths.setdefault(path, []).append(src)
    exist = 0
    missing_paths = []
    for path, srcs in uniq_paths.items():
        if os.path.exists(path):
            exist += 1
        else:
            missing_paths.append({"path": path, "sources": sorted(set(srcs))[:3]})
    multi_file_ids = {k: v for k, v in all_ids.items() if len(v) > 1}
    return {
        "checked_at": now_iso(),
        "files": files,
        "total_rows": total_rows,
        "total_bad_json": total_bad,
        "record_ids_across_files_duplicated": len(multi_file_ids),
        "record_ids_across_files_duplicated_examples": dict(list(multi_file_ids.items())[:10]),
        "source_ref_paths_checked": len(uniq_paths),
        "source_ref_paths_exist": exist,
        "source_ref_path_missing": len(missing_paths),
        "source_ref_path_missing_examples": missing_paths[:25],
        "source_ref_existence_rate": round(exist / max(1, len(uniq_paths)), 4),
    }


# ---------------------------------------------------------------------------
# 3) Unified DB audit
# ---------------------------------------------------------------------------
def db_audit() -> dict:
    con = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True)
    q = lambda sql: con.execute(sql).fetchall()
    one = lambda sql: (con.execute(sql).fetchone() or [None])[0]
    out = {"checked_at": now_iso(), "db": str(DATA_DB)}
    out["table_counts"] = {
        t: one(f'SELECT COUNT(*) FROM "{t}"')
        for t in ("experiments", "steps", "candidates", "qwen_calls", "swanlab_runs", "report_assets",
                  "sources", "missing_assets", "eval_items", "dataset_assets", "lineage", "identity_map",
                  "dedup_groups", "raw_records")
    }
    out["experiments"] = {
        "total": one("SELECT COUNT(*) FROM experiments"),
        "kinds": dict(q("SELECT experiment_kind, COUNT(*) FROM experiments GROUP BY 1 ORDER BY 2 DESC")),
        "real_by_kind": dict(q("SELECT experiment_kind, COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1")),
        "real_total": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1"),
        "real_by_task": dict(q("SELECT COALESCE(task,'unknown'), COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1")),
        "real_by_round": dict(q("SELECT COALESCE(round,'unknown'), COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1 ORDER BY MIN(round_index)")),
        "protocol": dict(q("SELECT protocol, COUNT(*) FROM experiments GROUP BY 1")),
        "quality": dict(q("SELECT COALESCE(quality_grade,'unknown'), COUNT(*) FROM experiments GROUP BY 1")),
        "quality_real": dict(q("SELECT COALESCE(quality_grade,'unknown'), COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1")),
        "scope": dict(q("SELECT COALESCE(scope,'unknown'), COUNT(*) FROM experiments GROUP BY 1")),
        "recoverability": dict(q("SELECT COALESCE(recoverability,'unknown'), COUNT(*) FROM experiments GROUP BY 1")),
        "promotion": dict(q("SELECT promotion_result, COUNT(*) FROM experiments GROUP BY 1")),
        "decision_source": dict(q("SELECT decision_source, COUNT(*) FROM experiments GROUP BY 1")),
        "with_steps": one("SELECT COUNT(DISTINCT experiment_uid) FROM steps"),
        "no_steps": one("SELECT COUNT(*) FROM experiments e WHERE NOT EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"),
    }
    # --- illegal / inconsistent flags -------------------------------------
    out["legality"] = {
        "real_but_mock_kind": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND experiment_kind IN ('mock_run','eval_run','swanlab_run','analysis_run','compat_run')"),
        "mock_kind_total": one("SELECT COUNT(*) FROM experiments WHERE experiment_kind='mock_run'"),
        "mock_kind_but_real": one("SELECT COUNT(*) FROM experiments WHERE experiment_kind='mock_run' AND is_real_industrial_training=1"),
        "real_with_mock_marker_in_extra": one(
            "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND ("
            "lower(extra_json) LIKE '%\"is_mock_marker\": true%' OR "
            "lower(extra_json) LIKE '%\"is_smoke_marker\": true%' OR "
            "lower(outcome_summary) LIKE '%mock%' OR lower(outcome_summary) LIKE '%smoke%' OR "
            "lower(outcome_summary) LIKE '%dryrun%' OR lower(outcome_summary) LIKE '%preflight%' OR "
            "lower(outcome_summary) LIKE '%rehearsal%')"),
        "real_examples_with_mock_marker": [r[0] for r in q(
            "SELECT experiment_uid FROM experiments WHERE is_real_industrial_training=1 AND ("
            "lower(extra_json) LIKE '%\"is_mock_marker\": true%' OR "
            "lower(extra_json) LIKE '%\"is_smoke_marker\": true%' OR "
            "lower(outcome_summary) LIKE '%mock%' OR lower(outcome_summary) LIKE '%smoke%') LIMIT 15")],
        "protocol_unknown_non_qwen": one("SELECT COUNT(*) FROM experiments WHERE protocol='unknown' AND experiment_kind!='qwen_session'"),
        "protocol_legacy_after_r20": one(
            "SELECT COUNT(*) FROM experiments WHERE protocol='pre_R20_legacy' AND round_index>=20"),
        "protocol_r20_before_r20": one(
            "SELECT COUNT(*) FROM experiments WHERE protocol='R20_high_utilization' AND round_index<20 AND round_index IS NOT NULL"),
        "locked_terminal_mentions": one("SELECT COUNT(*) FROM experiments WHERE lower(extra_json) LIKE '%locked_terminal%'"),
        "locked_terminal_true": one("SELECT COUNT(*) FROM experiments WHERE lower(extra_json) LIKE '%\"locked_terminal\": true%' OR lower(extra_json) LIKE '%\"locked_terminal\":true%'"),
    }
    # --- recoverable trajectories / eval states ---------------------------
    out["evidence_strength"] = {
        "real_with_fit_rows_and_artifact_and_metrics": one(
            "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND fit_rows IS NOT NULL "
            "AND artifact_sha256 IS NOT NULL AND metrics_json IS NOT NULL AND metrics_json NOT IN ('','{}')"),
        "real_with_none_of_three": one(
            "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND fit_rows IS NULL "
            "AND artifact_sha256 IS NULL AND (metrics_json IS NULL OR metrics_json IN ('','{}'))"),
        "real_with_fit_rows": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND fit_rows IS NOT NULL"),
        "real_with_artifact_sha": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND artifact_sha256 IS NOT NULL"),
        "real_with_metrics_nonempty": one(
            "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND metrics_json IS NOT NULL AND metrics_json NOT IN ('','{}')"),
        "real_with_metric_value": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND metric_value IS NOT NULL"),
        "real_with_step": one(
            "SELECT COUNT(*) FROM experiments e WHERE is_real_industrial_training=1 "
            "AND EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"),
        "real_without_step": one(
            "SELECT COUNT(*) FROM experiments e WHERE is_real_industrial_training=1 "
            "AND NOT EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"),
        "industrial_runs_without_step_by_round": dict(q(
            "SELECT COALESCE(round,'unknown'), COUNT(*) FROM experiments e WHERE is_real_industrial_training=1 "
            "AND NOT EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid) GROUP BY 1")),
    }
    # candidates: row count vs distinct artifacts (dedup audit)
    out["candidates_dedup"] = {
        "rows": one("SELECT COUNT(*) FROM candidates"),
        "unlinked_rows": one("SELECT COUNT(*) FROM candidates WHERE experiment_uid IS NULL OR experiment_uid=''"),
        "linked_rows": one("SELECT COUNT(*) FROM candidates WHERE experiment_uid IS NOT NULL AND experiment_uid!=''"),
        "linked_experiments": one("SELECT COUNT(DISTINCT experiment_uid) FROM candidates WHERE experiment_uid IS NOT NULL"),
        "rows_with_artifact_sha": one("SELECT COUNT(*) FROM candidates WHERE artifact_sha256 IS NOT NULL"),
        "distinct_artifact_sha": one("SELECT COUNT(DISTINCT artifact_sha256) FROM candidates WHERE artifact_sha256 IS NOT NULL"),
        "distinct_sha_or_metrics": one(
            "SELECT COUNT(*) FROM (SELECT DISTINCT COALESCE(artifact_sha256,'') || '|' || COALESCE(metrics_json,'') FROM candidates)"),
        "artifact_sha_groups_multi": one(
            "SELECT COUNT(*) FROM (SELECT artifact_sha256 FROM candidates WHERE artifact_sha256 IS NOT NULL "
            "GROUP BY 1 HAVING COUNT(*)>1)"),
        "top_duplicate_groups": [
            {"artifact_sha": (r[0] or "")[:20], "rows": r[1], "experiments": r[2]}
            for r in q("SELECT artifact_sha256, COUNT(*), COUNT(DISTINCT COALESCE(experiment_uid,'NULL')) "
                       "FROM candidates WHERE artifact_sha256 IS NOT NULL GROUP BY 1 HAVING COUNT(*)>1 "
                       "ORDER BY 2 DESC LIMIT 10")],
    }
    # eval_items: independent sha verification (P3 refs are relative to experiments root,
    # P4 refs are relative to outputs/experiments/r31-p4) + overlap with training shas
    import hashlib as _hl
    items = q("SELECT item_uid, source_stage, record_ref, sha256, use FROM eval_items")
    bases = [EXP_ROOT, EXP_ROOT / "r31-p4"]
    it_ok = it_bad = it_miss = 0
    it_examples = []
    for uid, stage, ref, sha, use in items:
        p = Path(str(ref).replace("/", os.sep))
        found = None
        if p.is_absolute():
            found = p if p.exists() else None
        else:
            for b in bases:
                if (b / p).exists():
                    found = b / p
                    break
        if found is None:
            it_miss += 1
            if len(it_examples) < 5:
                it_examples.append({"item": uid, "ref": str(ref), "error": "path_missing"})
            continue
        h = sha256_file(found)
        if h and h == sha:
            it_ok += 1
        else:
            it_bad += 1
            if len(it_examples) < 5:
                it_examples.append({"item": uid, "ref": str(found), "error": "sha_mismatch"})
    eval_shas = {r[0] for r in q("SELECT sha256 FROM eval_items WHERE sha256 IS NOT NULL")}
    train_shas = set()
    for sql in ("SELECT artifact_sha256 FROM experiments WHERE artifact_sha256 IS NOT NULL",
                "SELECT fit_sha256 FROM experiments WHERE fit_sha256 IS NOT NULL",
                "SELECT validation_sha256 FROM experiments WHERE validation_sha256 IS NOT NULL",
                "SELECT artifact_sha256 FROM candidates WHERE artifact_sha256 IS NOT NULL"):
        train_shas |= {r[0] for r in q(sql)}
    out["eval_items_check"] = {
        "items": len(items),
        "sha_verified": it_ok,
        "sha_mismatch": it_bad,
        "path_missing": it_miss,
        "examples": it_examples,
        "use_distribution": dict(q("SELECT use, COUNT(*) FROM eval_items GROUP BY 1")),
        "sha_overlap_with_training_assets": len(eval_shas & train_shas),
    }
    # missing assets: verify the expected path is still absent, and evidence refs resolve
    ma_rows = q("SELECT missing_id, expected_asset, reason, evidence_refs_json FROM missing_assets")
    ma_absent = ma_still_exists = 0
    ma_exists_examples = []
    ma_ref_ok = ma_ref_bad = 0
    for mid, ea, reason, refs in ma_rows:
        if ea:
            p = Path(str(ea).replace("/", os.sep))
            if p.exists():
                ma_still_exists += 1
                if len(ma_exists_examples) < 8:
                    ma_exists_examples.append({"missing_id": mid, "reason": reason, "path": str(ea)})
            else:
                ma_absent += 1
        try:
            rl = json.loads(refs or "[]")
        except ValueError:
            rl = []
        for r in rl if isinstance(rl, list) else []:
            rp = r.get("path") if isinstance(r, dict) else None
            if not rp:
                continue
            if Path(str(rp).replace("/", os.sep)).exists():
                ma_ref_ok += 1
            else:
                ma_ref_bad += 1
    out["missing_assets_check"] = {
        "rows": len(ma_rows),
        "expected_path_absent": ma_absent,
        "expected_path_still_exists": ma_still_exists,
        "still_exists_examples": ma_exists_examples,
        "evidence_refs_resolved": ma_ref_ok,
        "evidence_refs_missing": ma_ref_bad,
        "by_reason": dict(q("SELECT reason, COUNT(*) FROM missing_assets GROUP BY 1")),
    }
    # locked terminal / official quota markers
    lt = dict(q("SELECT COALESCE(json_extract(extra_json,'$.locked_terminal'),'null'), COUNT(*) "
                "FROM experiments WHERE extra_json LIKE '%locked_terminal%' GROUP BY 1"))
    out["legality"]["locked_terminal_distribution"] = lt
    out["legality"]["locked_terminal_opened"] = sum(
        v for k, v in lt.items() if k not in ("NEVER_OPEN", "null"))
    out["legality"]["steps_with_collision_tag"] = one(
        "SELECT COUNT(*) FROM steps WHERE extra_json LIKE '%uid_collision_from%'")
    out["legality"]["db_step_rows"] = one("SELECT COUNT(*) FROM steps")
    out["legality"]["db_step_distinct_uid"] = one("SELECT COUNT(DISTINCT step_uid) FROM steps")
    out["trajectories"] = {
        "q2q3_total": one("SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3')"),
        "q2q3_with_step_any": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3') "
            "AND EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=experiments.experiment_uid)"),
        "q3_with_step_any": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade='Q3' "
            "AND EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=experiments.experiment_uid)"),
        "q2q3_real_with_step": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3') AND is_real_industrial_training=1 "
            "AND EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=experiments.experiment_uid)"),
        "q2q3_without_step": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3') "
            "AND NOT EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=experiments.experiment_uid)"),
        "q3_without_artifact_sha": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade='Q3' AND artifact_sha256 IS NULL"),
        "q3_real_without_artifact_sha": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade='Q3' AND is_real_industrial_training=1 AND artifact_sha256 IS NULL"),
        "q2q3_no_metrics": one(
            "SELECT COUNT(*) FROM experiments WHERE quality_grade IN ('Q2','Q3') AND "
            "(metrics_json IS NULL OR metrics_json IN ('','{}'))"),
    }
    # independent legal evaluation states: multiple definitions
    out["eval_states"] = {
        "field_fill": {
            "fit_sha256": one("SELECT COUNT(*) FROM experiments WHERE fit_sha256 IS NOT NULL"),
            "validation_sha256": one("SELECT COUNT(*) FROM experiments WHERE validation_sha256 IS NOT NULL"),
            "protocol_sha256": one("SELECT COUNT(*) FROM experiments WHERE protocol_sha256 IS NOT NULL"),
            "artifact_sha256": one("SELECT COUNT(*) FROM experiments WHERE artifact_sha256 IS NOT NULL"),
            "real_with_validation_sha": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL"),
            "real_with_artifact_sha": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND artifact_sha256 IS NOT NULL"),
            "distinct_fit_sha": one("SELECT COUNT(DISTINCT fit_sha256) FROM experiments WHERE fit_sha256 IS NOT NULL"),
            "distinct_validation_sha": one("SELECT COUNT(DISTINCT validation_sha256) FROM experiments WHERE validation_sha256 IS NOT NULL"),
            "distinct_artifact_sha": one("SELECT COUNT(DISTINCT artifact_sha256) FROM experiments WHERE artifact_sha256 IS NOT NULL"),
        },
        # canonical definition as implemented in lead script
        "by_task_fit_validation_protocol": one(
            "SELECT COUNT(*) FROM (SELECT task, fit_sha256, validation_sha256, protocol FROM experiments "
            "WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL "
            "GROUP BY task, fit_sha256, validation_sha256, protocol)"),
        # DECISIONS.md definition: parent checkpoint sha should be used, not fit data sha
        "by_task_artifact_validation_protocol": one(
            "SELECT COUNT(*) FROM (SELECT task, artifact_sha256, validation_sha256, protocol FROM experiments "
            "WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL AND artifact_sha256 IS NOT NULL "
            "GROUP BY task, artifact_sha256, validation_sha256, protocol)"),
        # per-task for DECISIONS definition
        "by_task_by_task_artifact_validation_protocol": dict(q(
            "SELECT COALESCE(task,'unknown'), COUNT(*) FROM (SELECT task, artifact_sha256, validation_sha256, protocol "
            "FROM experiments WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL "
            "AND artifact_sha256 IS NOT NULL GROUP BY task, artifact_sha256, validation_sha256, protocol) GROUP BY 1")),
        "real_without_any_sha": one(
            "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 "
            "AND fit_sha256 IS NULL AND validation_sha256 IS NULL AND artifact_sha256 IS NULL"),
    }
    # --- dedup: artifact/model sha duplicates across experiment units -----
    dup_art = q(
        "SELECT task, artifact_sha256, COUNT(*) n, GROUP_CONCAT(experiment_uid) FROM experiments "
        "WHERE is_real_industrial_training=1 AND artifact_sha256 IS NOT NULL "
        "GROUP BY task, artifact_sha256 HAVING n > 1 ORDER BY n DESC LIMIT 40")
    out["duplication"] = {
        "real_units_with_artifact_sha": one("SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1 AND artifact_sha256 IS NOT NULL"),
        "real_artifact_sha_groups_multi": len(dup_art),
        "real_units_in_multi_artifact_groups": sum(r[2] for r in dup_art),
        "top_duplicate_artifact_groups": [
            {"task": r[0], "artifact_sha": (r[1] or "")[:16], "n": r[2], "uids": (r[3] or "").split(",")[:12]}
            for r in dup_art[:15]],
        "candidate_total": one("SELECT COUNT(*) FROM candidates"),
        "candidate_distinct_artifact_sha": one("SELECT COUNT(DISTINCT artifact_sha256) FROM candidates WHERE artifact_sha256 IS NOT NULL"),
        "candidate_with_artifact_sha": one("SELECT COUNT(*) FROM candidates WHERE artifact_sha256 IS NOT NULL"),
        "candidate_distinct_fit_sha": one("SELECT COUNT(DISTINCT fit_sha256) FROM candidates WHERE fit_sha256 IS NOT NULL"),
        "candidate_with_fit_sha": one("SELECT COUNT(*) FROM candidates WHERE fit_sha256 IS NOT NULL"),
        "candidate_duplicate_artifact_rows": one(
            "SELECT COALESCE(SUM(n-1),0) FROM (SELECT artifact_sha256, COUNT(*) n FROM candidates "
            "WHERE artifact_sha256 IS NOT NULL GROUP BY artifact_sha256 HAVING n>1)"),
        "candidates_per_experiment_top": [
            {"experiment_uid": r[0], "n": r[1], "round": r[2]}
            for r in q("SELECT experiment_uid, COUNT(*), MIN(round) FROM candidates GROUP BY 1 ORDER BY 2 DESC LIMIT 10")],
        "orphan_candidates": one("SELECT COUNT(*) FROM candidates c WHERE NOT EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=c.experiment_uid)"),
        "orphan_steps": one("SELECT COUNT(*) FROM steps s WHERE NOT EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=s.experiment_uid)"),
        "steps_total": one("SELECT COUNT(*) FROM steps"),
        "steps_distinct_uid": one("SELECT COUNT(DISTINCT step_uid) FROM steps"),
    }
    # --- report assets / sources / git -----------------------------------
    out["report_assets"] = {
        "total": one("SELECT COUNT(*) FROM report_assets"),
        "by_doc_type": dict(q("SELECT doc_type, COUNT(*) FROM report_assets GROUP BY 1 ORDER BY 2 DESC")),
        "git_commit_rows": one("SELECT COUNT(*) FROM report_assets WHERE doc_type IN ('git_commit','commit')"),
        "distinct_commit_sha": one("SELECT COUNT(DISTINCT path) FROM report_assets WHERE doc_type IN ('git_commit','commit')"),
        "docs_rows": one("SELECT COUNT(*) FROM report_assets WHERE doc_type NOT IN ('git_commit','commit')"),
        "path_exists": None,
    }
    # path existence over report_assets.path
    paths = [r[0] for r in q("SELECT path FROM report_assets WHERE path IS NOT NULL")]
    exists = 0
    miss = []
    for pth in paths:
        if pth.startswith("git:"):
            exists += 1
            continue
        p = Path(str(pth).replace("/", os.sep))
        if p.exists():
            exists += 1
        elif len(miss) < 10:
            miss.append(str(pth))
    out["report_assets"]["path_exists"] = exists
    out["report_assets"]["path_total"] = len(paths)
    out["report_assets"]["path_missing_examples"] = miss
    out["sources"] = {
        "total": one("SELECT COUNT(*) FROM sources"),
        "by_system_root": dict(q("SELECT source_system || '/' || COALESCE(root,'?'), COUNT(*) FROM sources GROUP BY 1 ORDER BY 2 DESC")),
    }
    # --- qwen calls -------------------------------------------------------
    out["qwen_calls"] = {
        "total": one("SELECT COUNT(*) FROM qwen_calls"),
        "by_endpoint": dict(q("SELECT COALESCE(endpoint_kind,'unknown'), COUNT(*) FROM qwen_calls GROUP BY 1")),
        "by_status": dict(q("SELECT status, COUNT(*) FROM qwen_calls GROUP BY 1")),
        "gateway_by_status": dict(q("SELECT status, COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' GROUP BY 1")),
        "tokens_total": one("SELECT COALESCE(SUM(COALESCE(tokens_in,0)+COALESCE(tokens_out,0)),0) FROM qwen_calls"),
        "gateway_tokens": one("SELECT COALESCE(SUM(COALESCE(tokens_in,0)+COALESCE(tokens_out,0)),0) FROM qwen_calls WHERE endpoint_kind='gateway'"),
        "models": dict(q("SELECT COALESCE(model,'null'), COUNT(*) FROM qwen_calls GROUP BY 1")),
        "by_round": dict(q("SELECT COALESCE(round,'unknown'), COUNT(*) FROM qwen_calls GROUP BY 1 ORDER BY MIN(round_index)")),
        "request_sha_recorded": one("SELECT COUNT(*) FROM qwen_calls WHERE request_sha256 IS NOT NULL"),
        "response_sha_recorded": one("SELECT COUNT(*) FROM qwen_calls WHERE response_sha256 IS NOT NULL"),
        "experiment_links_stub": one("SELECT COUNT(*) FROM qwen_calls WHERE experiment_uid LIKE 'qexp:%'"),
        "experiment_links_nonstub": one("SELECT COUNT(*) FROM qwen_calls WHERE experiment_uid NOT LIKE 'qexp:%'"),
        "call_uid_distinct": one("SELECT COUNT(DISTINCT call_uid) FROM qwen_calls"),
        "distinct_request_response": one(
            "SELECT COUNT(*) FROM (SELECT DISTINCT request_sha256, response_sha256 FROM qwen_calls "
            "WHERE endpoint_kind='gateway' AND request_sha256 IS NOT NULL)"),
    }
    # re-verify request sha: for raw .json request files recompute
    # sha256(canonical_json(messages)) and compare with declared request_sha256.
    def canon_sha(obj) -> str:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    req_rows = q("SELECT call_uid, request_path, request_sha256, "
                 "json_extract(extra_json,'$.recorded_messages_sha256'), "
                 "json_extract(extra_json,'$.at') FROM qwen_calls WHERE request_path IS NOT NULL")
    req_checked = req_match = req_mismatch = req_skip = 0
    req_miss = []
    req_mismatch_examples = []
    call_times = []
    for uid, rp, rsha, rec_sha, at in req_rows:
        if at:
            call_times.append(str(at))
        p = Path(str(rp).replace("/", os.sep))
        if not p.exists():
            if len(req_miss) < 5:
                req_miss.append(str(rp))
            continue
        msgs = None
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                obj = None
            if isinstance(obj, dict):
                msgs = obj.get("messages")
        if msgs is None:
            req_skip += 1
            continue  # jsonl ledger lines: raw line sha != canonical messages sha
        actual = canon_sha(msgs)
        req_checked += 1
        expect = rsha or rec_sha
        if expect and norm_sha(actual) == norm_sha(expect):
            req_match += 1
        else:
            req_mismatch += 1
            if len(req_mismatch_examples) < 5:
                req_mismatch_examples.append({"call_uid": uid, "expected": str(expect)[:24],
                                              "actual": actual[:24]})
    out["qwen_calls"]["request_sha_canon_checked"] = req_checked
    out["qwen_calls"]["request_sha_canon_match"] = req_match
    out["qwen_calls"]["request_sha_canon_mismatch"] = req_mismatch
    out["qwen_calls"]["request_sha_skipped_noncanon"] = req_skip
    out["qwen_calls"]["request_path_missing"] = len(req_miss)
    out["qwen_calls"]["request_sha_mismatch_examples"] = req_mismatch_examples
    # response sha: recompute sha256(response_text)
    checked = matched = resp_mismatch = 0
    for rsha, rtext in q("SELECT response_sha256, response_text FROM qwen_calls WHERE response_sha256 IS NOT NULL AND response_text IS NOT NULL"):
        checked += 1
        calc = hashlib.sha256(str(rtext).encode("utf-8")).hexdigest()
        if calc == rsha:
            matched += 1
        else:
            resp_mismatch += 1
    out["qwen_calls"]["response_sha_recomputed_checked"] = checked
    out["qwen_calls"]["response_sha_recomputed_match"] = matched
    out["qwen_calls"]["response_sha_recomputed_mismatch"] = resp_mismatch
    # official quota audit: all real gateway calls must predate R32-P0 start (~2026-11-24T14:45+08:00)
    out["qwen_calls"]["gateway_call_time_min"] = min(call_times) if call_times else None
    out["qwen_calls"]["gateway_call_time_max"] = max(call_times) if call_times else None
    r32_start = dt.datetime(2026, 11, 24, 14, 45, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    after_r32 = []
    for t in call_times:
        try:
            ts = dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
        except ValueError:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=dt.timezone.utc)
        if ts >= r32_start:
            after_r32.append(t)
    out["qwen_calls"]["gateway_calls_after_r32_start"] = len(after_r32)
    out["qwen_calls"]["gateway_calls_after_r32_start_examples"] = after_r32[:5]
    out["qwen_calls"]["gateway_calls_by_day"] = dict(Counter(t[:10] for t in call_times))
    out["qwen_calls"]["evidence_class"] = dict(q(
        "SELECT COALESCE(json_extract(extra_json,'$.evidence_class'),'null'), COUNT(*) FROM qwen_calls GROUP BY 1"))
    # --- swanlab ----------------------------------------------------------
    out["swanlab"] = {
        "runs": one("SELECT COUNT(*) FROM swanlab_runs"),
        "by_project": dict(q("SELECT project, COUNT(*) FROM swanlab_runs GROUP BY 1")),
        "by_kind": dict(q("SELECT run_kind, COUNT(*) FROM swanlab_runs GROUP BY 1")),
        "linked": one("SELECT COUNT(*) FROM swanlab_runs WHERE linked_experiment_uid IS NOT NULL"),
        "linked_valid": one(
            "SELECT COUNT(*) FROM swanlab_runs s WHERE s.linked_experiment_uid IS NOT NULL "
            "AND EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=s.linked_experiment_uid)"),
        "linked_invalid_examples": [r[0] for r in q(
            "SELECT linked_experiment_uid FROM swanlab_runs s WHERE s.linked_experiment_uid IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=s.linked_experiment_uid) LIMIT 10")],
    }
    out["identity_map"] = {
        "rows": one("SELECT COUNT(*) FROM identity_map"),
        "valid": one("SELECT COUNT(*) FROM identity_map i WHERE EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=i.experiment_uid)"),
        "types": dict(q("SELECT identity_type, COUNT(*) FROM identity_map GROUP BY 1")),
    }
    out["missing_assets"] = {
        "total": one("SELECT COUNT(*) FROM missing_assets"),
        "by_reason": dict(q("SELECT reason, COUNT(*) FROM missing_assets GROUP BY 1")),
    }
    out["eval_items"] = {
        "total": one("SELECT COUNT(*) FROM eval_items"),
        "by_stage": dict(q("SELECT COALESCE(source_stage,'unknown'), COUNT(*) FROM eval_items GROUP BY 1")),
    }
    out["lineage"] = {
        "rows": one("SELECT COUNT(*) FROM lineage"),
        "by_relation": dict(q("SELECT relation, COUNT(*) FROM lineage GROUP BY 1")),
        "orphan_parent": one("SELECT COUNT(*) FROM lineage l WHERE NOT EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=l.parent_uid)"),
        "orphan_child": one("SELECT COUNT(*) FROM lineage l WHERE NOT EXISTS (SELECT 1 FROM experiments e WHERE e.experiment_uid=l.child_uid)"),
        "granularity": {
            rel: {
                "rows": n,
                "parent_in_experiments": one(
                    "SELECT COUNT(*) FROM lineage l WHERE l.relation='%s' AND EXISTS "
                    "(SELECT 1 FROM experiments e WHERE e.experiment_uid=l.parent_uid)" % rel),
                "parent_in_steps": one(
                    "SELECT COUNT(*) FROM lineage l WHERE l.relation='%s' AND EXISTS "
                    "(SELECT 1 FROM steps s WHERE s.step_uid=l.parent_uid)" % rel),
            }
            for rel, n in q("SELECT relation, COUNT(*) FROM lineage GROUP BY 1")
        },
        "usable_experiment_edges": one(
            "SELECT COUNT(*) FROM lineage l WHERE EXISTS (SELECT 1 FROM experiments e "
            "WHERE e.experiment_uid=l.parent_uid) AND EXISTS (SELECT 1 FROM experiments e2 "
            "WHERE e2.experiment_uid=l.child_uid)"),
    }
    con.close()
    return out


# ---------------------------------------------------------------------------
# 4) Unit <-> independent event reconciliation
# ---------------------------------------------------------------------------
def real_flag_fidelity() -> dict:
    """Trace the extraction agents' own real-training judgement into the DB flag.

    This is the 'no fabrication' check: DB is_real_industrial_training must equal the
    extraction record's explicit judgement, and any override must be explainable.
    """
    flags: dict[str, bool | None] = {}
    kinds: dict[str, str] = {}
    for agent in ("local", "modern"):
        for rec in iter_jsonl(R32 / "extraction" / agent / "experiments.jsonl"):
            uid = rec.get("experiment_uid")
            if not uid:
                continue
            ex = rec.get("extra") or {}
            f = None
            ev = ex.get("evidence_flags")
            if isinstance(ev, dict) and isinstance(ev.get("real_industrial_training"), bool):
                f = ev["real_industrial_training"]
            elif isinstance(ex.get("real_industrial_training"), bool):
                f = ex["real_industrial_training"]
            flags[uid] = f
            kinds[uid] = rec.get("experiment_kind")
    con = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True)
    rows = con.execute("SELECT experiment_uid, experiment_kind, is_real_industrial_training, "
                       "quality_grade, round FROM experiments").fetchall()
    con.close()
    db_map = {r[0]: r for r in rows}
    match = mismatch_extraction_true_db_false = mismatch_extraction_false_db_true = 0
    db_extra = []
    examples = []
    for uid, f in flags.items():
        row = db_map.get(uid)
        if row is None:
            continue  # missing rows reported separately
        db_real = bool(row[2])
        if f is None:
            continue
        if bool(f) == db_real:
            match += 1
        elif f and not db_real:
            mismatch_extraction_true_db_false += 1
            if len(examples) < 15:
                examples.append({"experiment_uid": uid, "kind": row[1], "round": row[4],
                                 "extraction_flag": f, "db_flag": db_real})
        else:
            mismatch_extraction_false_db_true += 1
            if len(examples) < 15:
                examples.append({"experiment_uid": uid, "kind": row[1], "round": row[4],
                                 "extraction_flag": f, "db_flag": db_real})
    for uid, row in db_map.items():
        if uid not in flags:
            db_extra.append({"experiment_uid": uid, "kind": row[1], "is_real": row[2]})
    missing_in_db = [uid for uid in flags if uid not in db_map]
    return {
        "extraction_records": len(flags),
        "extraction_flag_true": sum(1 for v in flags.values() if v is True),
        "extraction_flag_false": sum(1 for v in flags.values() if v is False),
        "db_real": sum(1 for r in rows if r[2] == 1),
        "match": match,
        "mismatch_extraction_true_db_false": mismatch_extraction_true_db_false,
        "mismatch_extraction_false_db_true": mismatch_extraction_false_db_true,
        "mismatch_examples": examples,
        "db_rows_not_in_extraction": len(db_extra),
        "db_rows_not_in_extraction_examples": db_extra[:8],
        "extraction_records_missing_from_db": len(missing_in_db),
        "extraction_records_missing_from_db_examples": missing_in_db[:8],
    }


def reconcile_units_events(scan: dict) -> dict:
    con = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True)
    events = scan.get("_events")
    if not events:
        con.close()
        return {"error": "no event detail in scan cache"}
    ev_by_key = {}
    for e in events:
        k = (e["task"], norm_sha(e["train_sha"]), norm_sha(e["val_sha"]))
        ev_by_key.setdefault(k, 0)
        ev_by_key[k] += 1
    rows = con.execute(
        "SELECT experiment_uid, task, fit_sha256, validation_sha256, round, experiment_kind, n_steps "
        "FROM experiments WHERE is_real_industrial_training=1").fetchall()
    matched_units = 0
    unmatched = []
    units_per_event = Counter()
    for uid, task, fsha, vsha, rnd, kind, nsteps in rows:
        k = (task, norm_sha(fsha), norm_sha(vsha))
        if k in ev_by_key:
            matched_units += 1
            units_per_event[k] += 1
        else:
            if len(unmatched) < 40:
                unmatched.append({"experiment_uid": uid, "task": task, "round": rnd,
                                  "kind": kind, "n_steps": nsteps,
                                  "has_fit_sha": bool(fsha), "has_val_sha": bool(vsha)})
    con.close()
    # stricter breakdown: both fit_sha and validation_sha present vs partial
    strict_joinable = strict_matched = 0
    for uid, task, fsha, vsha, rnd, kind, nsteps in rows:
        if fsha and vsha:
            strict_joinable += 1
            if (task, norm_sha(fsha), norm_sha(vsha)) in ev_by_key:
                strict_matched += 1
    return {
        "real_units": len(rows),
        "units_matched_to_training_json_event": matched_units,
        "units_without_training_json_event": len(rows) - matched_units,
        "units_with_both_fit_and_validation_sha": strict_joinable,
        "strict_three_field_match": strict_matched,
        "units_without_both_sha": len(rows) - strict_joinable,
        "units_without_event_examples": unmatched,
        "independent_training_events": scan["distinct_training_events"],
        "unit_event_ratio": round(len(rows) / max(1, scan["distinct_training_events"]), 3),
        "events_shared_by_multiple_units": sum(1 for v in units_per_event.values() if v > 1),
        "max_units_per_event": max(units_per_event.values()) if units_per_event else 0,
    }


# ---------------------------------------------------------------------------
# 5) KB audit (independent)
# ---------------------------------------------------------------------------
def kb_audit() -> dict:
    out = {"checked_at": now_iso(), "kb_db": str(KB_DB)}
    con = sqlite3.connect(f"file:{KB_DB}?mode=ro", uri=True)
    if not Path(KB_DB).exists():
        out["error"] = "kb db missing"
        return out
    q = lambda sql: con.execute(sql).fetchall()
    one = lambda sql: (con.execute(sql).fetchone() or [None])[0]
    out.update({
        "items": one("SELECT COUNT(*) FROM knowledge_items"),
        "distinct_ids": one("SELECT COUNT(DISTINCT id) FROM knowledge_items"),
        "by_category": dict(q("SELECT category, COUNT(*) FROM knowledge_items GROUP BY 1")),
        "by_task": dict(q("SELECT task_scope, COUNT(*) FROM knowledge_items GROUP BY 1")),
        "by_grade": dict(q("SELECT quality_grade, COUNT(*) FROM knowledge_items GROUP BY 1")),
        "by_protocol": dict(q("SELECT protocol_tag, COUNT(*) FROM knowledge_items GROUP BY 1")),
        "by_confidence_bucket": dict(q(
            "SELECT CASE WHEN confidence<0.7 THEN 'lt0.7' WHEN confidence<0.9 THEN '0.7-0.9' ELSE 'ge0.9' END, "
            "COUNT(*) FROM knowledge_items GROUP BY 1")),
        "available_at_null": one("SELECT COUNT(*) FROM knowledge_items WHERE available_at IS NULL"),
        "available_at_basis": dict(q("SELECT available_at_basis, COUNT(*) FROM knowledge_items GROUP BY 1")),
        "available_at_min": one("SELECT MIN(available_at) FROM knowledge_items"),
        "available_at_max": one("SELECT MAX(available_at) FROM knowledge_items"),
        "superseded": one("SELECT COUNT(*) FROM knowledge_items WHERE superseded_by IS NOT NULL"),
        "evidence_links": one("SELECT COUNT(*) FROM evidence"),
        "evidence_by_kind": dict(q("SELECT kind, COUNT(*) FROM evidence GROUP BY 1")),
        "evidence_by_resolution": dict(q("SELECT resolution, COUNT(*) FROM evidence GROUP BY 1")),
        "evidence_by_independence": dict(q("SELECT independence, COUNT(*) FROM evidence GROUP BY 1")),
        "items_without_evidence": one(
            "SELECT COUNT(*) FROM knowledge_items k WHERE NOT EXISTS (SELECT 1 FROM evidence e WHERE e.item_id=k.id)"),
        "evidence_with_sha": one("SELECT COUNT(*) FROM evidence WHERE sha256 IS NOT NULL"),
        "crosscheck_rows": one("SELECT COUNT(*) FROM crosscheck"),
        "crosscheck_status": dict(q("SELECT status, COUNT(*) FROM crosscheck GROUP BY 1")),
        "lineage_links": one("SELECT COUNT(*) FROM lineage"),
        "entity_index": one("SELECT COUNT(*) FROM entity_index"),
    })
    # re-verify evidence path existence + sha for path-backed evidence
    ev_rows = q("SELECT item_id, kind, ref, sha256 FROM evidence WHERE kind IN ('doc','report','run_dir','run_file','artifact','dataset')")
    path_checked = path_missing = sha_checked = sha_match = 0
    miss_examples = []
    for item_id, kind, ref, sha in ev_rows:
        p = Path(str(ref).replace("/", os.sep))
        path_checked += 1
        if not p.exists():
            path_missing += 1
            if len(miss_examples) < 10:
                miss_examples.append(f"{item_id}:{ref}")
            continue
        if sha:
            sha_checked += 1
            actual = sha256_file(p) if p.is_file() else None
            if actual and actual == sha:
                sha_match += 1
    out["evidence_path_checked"] = path_checked
    out["evidence_path_missing"] = path_missing
    out["evidence_path_missing_examples"] = miss_examples
    out["evidence_sha_checked"] = sha_checked
    out["evidence_sha_match"] = sha_match
    # temporal safety: available_at must not precede any evidence artifact mtime
    leak = []
    mtime_checked = 0
    for item_id, avail in q("SELECT id, available_at FROM knowledge_items"):
        if not avail:
            continue
        try:
            avail_dt = dt.datetime.fromisoformat(avail)
        except ValueError:
            continue
        for kind, ref in con.execute(
                "SELECT kind, ref FROM evidence WHERE item_id=? AND kind IN "
                "('doc','report','run_dir','run_file','artifact','dataset')", (item_id,)):
            p = Path(str(ref).replace("/", os.sep))
            if not p.exists():
                continue
            mtime_checked += 1
            mt = dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).astimezone()
            if avail_dt < mt - dt.timedelta(seconds=2):
                if len(leak) < 10:
                    leak.append({"item": item_id, "available_at": avail,
                                 "evidence_mtime": mt.isoformat(timespec="seconds"),
                                 "evidence": str(ref)[:160]})
    out["temporal_leak_check"] = {
        "items_checked": one("SELECT COUNT(*) FROM knowledge_items WHERE available_at IS NOT NULL"),
        "evidence_mtimes_checked": mtime_checked,
        "violations_available_before_evidence": len(leak),
        "violation_examples": leak,
        "basis": out.get("available_at_basis"),
    }
    # re-execute crosscheck SQL claims against unified DB independently
    claims = q("SELECT id, item_ids, claim, expected, source_sql, status FROM crosscheck")
    dcon = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True) if DATA_DB.exists() else None
    cc_ok = cc_fail = cc_err = 0
    fails = []
    for cid, item_ids, claim, expected, sql, status in claims:
        if not dcon:
            cc_err += 1
            continue
        try:
            row = dcon.execute(sql).fetchone()
        except sqlite3.Error as exc:
            cc_err += 1
            if len(fails) < 10:
                fails.append({"id": cid, "error": str(exc)[:160]})
            continue
        if row is None:
            cc_err += 1
            if len(fails) < 10:
                fails.append({"id": cid, "error": "no row"})
            continue
        exp = json.loads(expected) if isinstance(expected, str) and expected.startswith("[") else expected
        got = row[0]

        def as_num(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        ok = False
        if isinstance(exp, list):
            en_list = [as_num(x) for x in exp]
            gn0 = as_num(got)
            ok = gn0 is not None and any(x is not None and abs(gn0 - x) < 1e-9 for x in en_list)
        else:
            en, gn = as_num(exp), as_num(got)
            if en is not None and gn is not None:
                dec = 0
                if isinstance(exp, str) and "." in exp:
                    dec = len(exp.split(".")[1])
                elif isinstance(exp, float):
                    dec = 9
                ok = round(gn, dec) == round(en, dec) if dec else abs(gn - en) < 1e-9
            else:
                ok = str(got).strip() == str(exp).strip()
        if ok:
            cc_ok += 1
        else:
            cc_fail += 1
            if len(fails) < 10:
                fails.append({"id": cid, "claim": claim, "expected": expected, "got": got})
    if dcon:
        dcon.close()
    out["crosscheck_reverified"] = {"ok": cc_ok, "mismatch": cc_fail, "error": cc_err,
                                    "failures": fails}
    con.close()
    # retrieval interface tests: temporal filter + protocol filter
    try:
        sys.path.insert(0, str(KB_RETRIEVE_DIR))
        from retrieve import retrieve  # type: ignore

        before = "2026-11-23T00:00:00+08:00"
        res = retrieve("", task=None, protocol=None, before=before, limit=200, return_meta=True)
        items = res.get("results", res) if isinstance(res, dict) else res
        bad = [it for it in items if (it.get("available_at") or "") > before]
        out["retrieve_temporal_test"] = {
            "before": before, "n_returned": len(items), "violations": len(bad),
            "violation_examples": [it.get("id") for it in bad[:5]],
        }
        res2 = retrieve("", task=None, protocol="R20", limit=300, return_meta=True)
        items2 = res2.get("results", res2) if isinstance(res2, dict) else res2
        protos = Counter(it.get("protocol_tag") for it in items2)
        out["retrieve_protocol_test"] = {
            "n_returned": len(items2),
            "protocols": dict(protos),
            "violations": sum(1 for it in items2
                              if it.get("protocol_tag") not in ("R20_high_utilization", "protocol_agnostic")),
        }
        res3 = retrieve("锁定终测", task=None, protocol=None, limit=10)
        out["retrieve_keyword_probe"] = {"query": "锁定终测", "hits": len(res3)}
    except Exception as exc:  # noqa: BLE001
        out["retrieve_error"] = repr(exc)[:300]
    return out


# ---------------------------------------------------------------------------
# 6) Cover / inventory / git / swanlab raw facts
# ---------------------------------------------------------------------------
def coverage_audit() -> dict:
    out = {"checked_at": now_iso()}
    finv = read_json(R32 / "work" / "file_inventory_summary.json", {}) or {}
    ain = read_json(R32 / "data" / "asset_inventory.json", {}) or {}
    out["file_inventory"] = {
        "records": finv.get("records"),
        "by_root": finv.get("by_root"),
        "sum_by_root": sum((finv.get("by_root") or {}).values()),
        "n_hashed": finv.get("n_hashed"),
        "hash_policy": finv.get("hash_policy"),
        "generated_at": finv.get("generated_at"),
    }
    out["asset_inventory_top"] = {k: ain.get(k) for k in ("generated_at", "file_count", "total_bytes", "n_files", "total_size") if k in ain}
    # actual bytes from file inventory if available (gzip jsonl): sum sizes
    try:
        tot_files = tot_bytes = 0
        with gzip.open(R32 / "work" / "file_inventory.jsonl.gz", "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                tot_files += 1
                tot_bytes += int(rec.get("size") or 0)
        out["file_inventory_actual"] = {"records": tot_files, "bytes": tot_bytes,
                                        "gib": round(tot_bytes / (1024 ** 3), 2)}
    except OSError as exc:
        out["file_inventory_actual"] = {"error": repr(exc)[:200]}
    gin = read_json(R32 / "work" / "git_inventory.json", {}) or {}
    git_actual = {}
    try:
        import subprocess

        def git(args):
            p = subprocess.run(["git"] + args, cwd=str(MAIN), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=60)
            return p.stdout.decode("utf-8", errors="replace") if p.returncode == 0 else ""

        rev = git(["rev-list", "--count", "HEAD"]).strip()
        branches = [b.strip().lstrip("* ").strip() for b in git(["branch", "--format=%(refname:short)"]).splitlines() if b.strip()]
        tags = [t.strip() for t in git(["tag"]).splitlines() if t.strip()]
        git_actual = {
            "commits_head": int(rev) if rev.isdigit() else None,
            "branches": branches, "n_branches": len(branches),
            "tags": tags, "n_tags": len(tags),
            "head_sha": git(["rev-parse", "HEAD"]).strip(),
        }
    except Exception as exc:  # noqa: BLE001
        git_actual = {"error": repr(exc)[:200]}
    out["git"] = {
        "commits": len(gin.get("commits") or []),
        "branches": gin.get("branches"),
        "tags": gin.get("tags"),
        "head": gin.get("head"),
        "generated_at": gin.get("generated_at"),
        "actual_git": git_actual,
    }
    # sources vs file inventory reconciliation
    sources = None
    try:
        con = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True)
        sources = dict(con.execute("SELECT source_system || '/' || COALESCE(root,'?'), COUNT(*) "
                                   "FROM sources GROUP BY 1").fetchall())
        con.close()
    except sqlite3.Error:
        sources = None
    finv_records = finv.get("records")
    extraction_ref = (sources or {}).get("local_fs/extraction_ref", 0)
    out["sources_reconciliation"] = {
        "sources_total": sum((sources or {}).values()) if sources else None,
        "file_inventory_records": finv_records,
        "extraction_ref_extra": extraction_ref,
        "expected_total": (finv_records or 0) + extraction_ref,
        "by_system_root": sources,
        "note": "files_indexed 口径 = 文件清单 165,447 + 记录引用但不在清单根内的外部路径 78",
    }
    # report docs staleness: mtimes & parsed headline numbers vs DB
    docs = {}
    for name in ("asset_coverage.md", "canonical_counts.md", "HANDOFF_TO_SOL.md", "R32-P0-report.md"):
        p = R32 / "report" / name
        docs[name] = {
            "exists": p.exists(),
            "mtime": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).astimezone().isoformat(timespec="seconds") if p.exists() else None,
            "bytes": p.stat().st_size if p.exists() else None,
        }
    # parse headline rows from canonical_counts.md if present
    cc_md = R32 / "report" / "canonical_counts.md"
    if cc_md.exists():
        txt = cc_md.read_text(encoding="utf-8", errors="replace")
        parsed = {}
        for key in ("experiment_units_total", "real_industrial_training_units",
                    "recoverable_full_trajectories", "steps", "knowledge_items",
                    "independent_legal_eval_states"):
            m = re.search(rf"\|[^|\n]*\|[^|\n]*\|\s*`{key}`", txt)
            parsed[key] = bool(m)
        docs["canonical_counts.md"]["parsed_keys"] = parsed
    out["report_docs"] = docs
    out["db_vs_report_snapshot"] = {
        "db_mtime": dt.datetime.fromtimestamp(DATA_DB.stat().st_mtime, dt.timezone.utc).astimezone().isoformat(timespec="seconds") if DATA_DB.exists() else None,
        "asset_coverage_mtime": docs["asset_coverage.md"]["mtime"],
        "canonical_counts_mtime": docs["canonical_counts.md"]["mtime"],
        "handoff_mtime": docs["HANDOFF_TO_SOL.md"]["mtime"],
    }
    raw_pre = read_json(R32 / "extraction" / "swanlab_qwen" / "raw" / "swanlab_raw_zhixun-engine-pre.json", {})
    raw_main = read_json(R32 / "extraction" / "swanlab_qwen" / "raw" / "swanlab_raw_zhixun-engine.json", {})
    def n_runs(obj):
        if isinstance(obj, dict):
            for k in ("runs", "data", "items"):
                if isinstance(obj.get(k), list):
                    return len(obj[k])
            return None
        return len(obj) if isinstance(obj, list) else None
    out["swanlab_raw"] = {
        "pre_runs": n_runs(raw_pre),
        "main_runs": n_runs(raw_main),
        "export_meta": read_json(R32 / "extraction" / "swanlab_qwen" / "raw" / "swanlab_export_meta.json", {}),
        "run_stats": read_json(R32 / "extraction" / "swanlab_qwen" / "raw" / "swanlab_run_stats.json", {}),
    }
    for fn in ("local", "swanlab_qwen", "modern"):
        s = read_json(R32 / "extraction" / fn / "summary.json", {}) or {}
        out[f"summary_{fn}"] = {"generated_at": s.get("generated_at"),
                                "counts": s.get("counts") or s.get("totals") or {}}
    return out


# ---------------------------------------------------------------------------
# 7) Cross-file steps dedup (why 11889 JSONL rows -> 11765 DB rows)
# ---------------------------------------------------------------------------
def steps_dedup_audit() -> dict:
    by_uid: dict[str, list[dict]] = defaultdict(list)
    files = [("local", "steps.jsonl"), ("swanlab_qwen", "qwen_round_records.jsonl"), ("modern", "steps.jsonl")]
    rows = 0
    for agent, fn in files:
        for rec in iter_jsonl(R32 / "extraction" / agent / fn):
            rows += 1
            uid = rec.get("step_uid") or rec.get("record_id")
            by_uid[uid].append({"file": f"{agent}/{fn}", "experiment_uid": rec.get("experiment_uid"),
                                "step_kind": rec.get("step_kind"), "record_id": rec.get("record_id")})
    collisions = {k: v for k, v in by_uid.items() if len(v) > 1}
    identical = 0
    conflicting = []
    for uid, lst in collisions.items():
        sig = {(x["file"], x["experiment_uid"], x["step_kind"], x["record_id"]) for x in lst}
        if len({(x["experiment_uid"], x["step_kind"]) for x in lst}) == 1:
            identical += 1
        else:
            conflicting.append({"step_uid": uid, "variants": lst[:4]})
    return {
        "checked_at": now_iso(),
        "jsonl_rows": rows,
        "distinct_step_uids": len(by_uid),
        "collisions": len(collisions),
        "extra_rows_from_collisions": rows - len(by_uid),
        "collisions_same_experiment_kind": identical,
        "collisions_conflicting": len(conflicting),
        "conflicting_examples": conflicting[:10],
    }


# ---------------------------------------------------------------------------
# 8) Datasets (may be absent)
# ---------------------------------------------------------------------------
def datasets_audit() -> dict:
    ds = R32 / "datasets"
    out = {"checked_at": now_iso(), "dir": str(ds)}
    all_files = [p for p in ds.rglob("*") if p.is_file()] if ds.exists() else []
    data_files = [p for p in all_files if p.suffix in (".jsonl", ".sqlite", ".db")]
    summary = read_json(ds / "summary.json", {}) or {}
    if not data_files and not summary:
        out["status"] = "PENDING_AGENT_DATA"
        out["files_found"] = [str(p.relative_to(R32)) for p in all_files]
        out["note"] = "datasets/ 仅有构建脚本，尚无数据文件/summary.json"
        return out
    files = all_files
    out["status"] = "PRESENT"
    out["files_found"] = [{"path": str(p.relative_to(R32)), "bytes": p.stat().st_size}
                          for p in sorted(files)]
    out["summary"] = summary
    # audit each jsonl
    per_file = {}
    for p in files:
        if p.suffix != ".jsonl":
            continue
        n = bad = 0
        ids = set(); dup = 0
        fields = Counter()
        samples = []
        for rec in iter_jsonl(p):
            n += 1
            if "__parse_error__" in rec:
                bad += 1
                continue
            rid = rec.get("id") or rec.get("sample_id") or rec.get("pair_id") or rec.get("record_id")
            if rid:
                if rid in ids:
                    dup += 1
                ids.add(rid)
            for k in rec.keys():
                fields[k] += 1
            if len(samples) < 2:
                samples.append({k: rec.get(k) for k in list(rec.keys())[:20]})
        per_file[str(p.relative_to(R32))] = {
            "rows": n, "bad_json": bad, "dup_ids": dup, "fields": dict(fields.most_common(40)),
            "samples": samples,
        }
    out["files"] = per_file
    # leakage / before checks on any record with as_of / available_at / before fields
    leak = []
    checked = 0
    for p in files:
        if p.suffix != ".jsonl":
            continue
        for i, rec in enumerate(iter_jsonl(p)):
            checked += 1
            blob = json.dumps(rec, ensure_ascii=False)
            if "before" in blob or "available_at" in blob or "as_of" in blob:
                if len(leak) < 20:
                    leak.append({"file": str(p.relative_to(R32)), "row": i})
    out["rows_scanned_for_temporal_fields"] = checked
    out["temporal_field_examples"] = leak
    return out


# ---------------------------------------------------------------------------
# 9) Seven core numbers
# ---------------------------------------------------------------------------
def build_core(db: dict, scan: dict, kb: dict, datasets: dict, recon: dict) -> dict:
    core = {}
    core["1_real_industrial_training"] = {
        "caliber_A_experiment_units": db["experiments"]["real_total"],
        "caliber_A_definition": "统一库 experiments.is_real_industrial_training=1 的实验单元（容器/链/单轮），含 mixed 任务；SWANLAB run 不计入",
        "caliber_A_by_task": db["experiments"]["real_by_task"],
        "caliber_A_by_round": db["experiments"]["real_by_round"],
        "caliber_B_independent_events": scan["distinct_training_events"],
        "caliber_B_definition": "独立扫描 14,451 个 training.json，按 (task,train_sha,val_sha,parent,ckpt,lr,steps,epochs) 去重后的真实训练事件",
        "caliber_B_by_task": scan["events_by_task"],
        "caliber_B_checkpoints": scan["distinct_checkpoints"],
        "reconciliation": recon,
    }
    core["2_recoverable_trajectories"] = {
        "q2q3_with_steps": db["trajectories"]["q2q3_with_step_any"],
        "q3_with_steps": db["trajectories"]["q3_with_step_any"],
        "q2q3_total": db["trajectories"]["q2q3_total"],
        "q2q3_without_steps": db["trajectories"]["q2q3_without_step"],
        "q2q3_real_with_steps": db["trajectories"]["q2q3_real_with_step"],
        "definition": "quality_grade ∈ {Q2,Q3} 且至少 1 条轨迹步；Q3=完整可复核，Q2=可复核但缺申报",
    }
    core["3_valid_knowledge_items"] = {
        "items": kb.get("items"),
        "with_evidence": (kb.get("items") or 0) - (kb.get("items_without_evidence") or 0),
        "evidence_links": kb.get("evidence_links"),
        "evidence_resolved": (kb.get("evidence_by_resolution") or {}).get("found"),
        "crosscheck_reverified": kb.get("crosscheck_reverified"),
        "by_grade": kb.get("by_grade"),
        "definition": "KB knowledge_items 全部有 ≥1 条解析成功证据，且 KB 交叉验证 SQL 全部 match",
    }
    core["4_sft_candidates"] = {
        "status": datasets.get("status"),
        "count": (datasets.get("summary") or {}).get("sft_samples") if datasets.get("status") == "PRESENT" else None,
        "definition": "候选 SFT 样本（dev_candidate_only，未用于训练）",
    }
    core["5_preference_pairs"] = {
        "status": datasets.get("status"),
        "valid": (datasets.get("summary") or {}).get("preference_pairs_valid") if datasets.get("status") == "PRESENT" else None,
        "total": (datasets.get("summary") or {}).get("preference_pairs_total") if datasets.get("status") == "PRESENT" else None,
        "definition": "同父状态/同投影/同预算/真实同口径结果的严格有效偏好对",
    }
    core["6_independent_legal_eval_states"] = {
        "decisions_definition_parent_checkpoint": scan["distinct_parent_validation_states"],
        "by_task": scan["parent_validation_states_by_task"],
        "by_protocol": scan["parent_validation_states_by_protocol"],
        "with_protocol_in_key": scan["distinct_parent_validation_protocol_states"],
        "canonical_as_implemented_fit_data_sha": db["eval_states"]["by_task_fit_validation_protocol"],
        "db_parent_artifact_sha_definition": db["eval_states"]["by_task_artifact_validation_protocol"],
        "definition": "按 (task, parent_checkpoint_sha256, validation_sha256, protocol) 去重的可核验评估状态；复跑/拷贝不计",
    }
    core["7_qwen_posttraining_ready"] = {
        "ready": False,
        "basis": [
            "本轮禁止启动 SFT/DPO/GRPO，未做任何训练准入验证",
            "SFT/偏好/奖励数据集若未交付则无候选；即使交付也仅 dev_candidate_only",
            "严格有效偏好对数量有限、跨任务/跨链独立留出不足",
            "独立合法评估状态数（381 父状态）相对 1,143 实验单元偏少，说明重复率极高，独立信息量有限",
        ],
        "pending_data": [
            "同父同预算真实反事实偏好对（当前严格口径数量待 datasets 交付确认）",
            "B/C 跨设备/跨工况独立合法状态（OOD、冻结公开验证）",
            "计入风险与训练开销的低方差工件级奖励轨迹（GRPO 前提）",
            "一次锁定的、未参与调参的盲测评估（当前 34 题为开发/验收用，不能当盲测结论）",
        ],
    }
    return core


# ---------------------------------------------------------------------------
# 10) Reconciliation against data/canonical_counts.json (lead's numbers)
# ---------------------------------------------------------------------------
def canonical_compare(db: dict, scan: dict, kb: dict, steps: dict) -> dict:
    cc = read_json(R32 / "data" / "canonical_counts.json", {}) or {}
    c = cc.get("counts") or {}
    comp = {}

    def add(key, canon, mine, note=""):
        if isinstance(canon, (int, float)) and isinstance(mine, (int, float)):
            ok = abs(float(canon) - float(mine)) < 1e-9
        else:
            ok = canon == mine
        comp[key] = {"canonical": canon, "independent": mine, "match": ok, "note": note}

    add("files_indexed", c.get("files_indexed"), db["sources"]["total"],
        "含 78 条来源引用路径；文件清单实数 165,447")
    add("report_assets", c.get("report_assets"), db["report_assets"]["total"])
    add("report_assets_docs", c.get("report_assets_docs"), db["report_assets"]["docs_rows"])
    add("git_commits", c.get("git_commits"), db["report_assets"]["git_commit_rows"],
        "冻结版已修去重：42（修复前 84）")
    add("swanlab_runs", c.get("swanlab_runs"), db["swanlab"]["runs"])
    add("experiment_units_total", c.get("experiment_units_total"), db["experiments"]["total"])
    add("experiment_units_training_related", c.get("experiment_units_training_related"),
        db["experiments"]["total"] - (db["experiments"]["kinds"].get("qwen_session") or 0))
    add("real_industrial_training_units", c.get("real_industrial_training_units"),
        db["experiments"]["real_total"])
    for k in ("A", "B", "C", "mixed"):
        add(f"real_training_by_task.{k}", (c.get("real_training_by_task") or {}).get(k),
            (db["experiments"]["real_by_task"] or {}).get(k))
    for k, v in (c.get("real_training_by_round") or {}).items():
        add(f"real_training_by_round.{k}", v, (db["experiments"]["real_by_round"] or {}).get(k))
    for k, v in (c.get("experiment_kind_distribution") or {}).items():
        add(f"experiment_kind.{k}", v, (db["experiments"]["kinds"] or {}).get(k))
    for k, v in (c.get("protocol_distribution") or {}).items():
        add(f"protocol.{k}", v, (db["experiments"]["protocol"] or {}).get(k))
    add("recoverable_full_trajectories_q2q3", c.get("recoverable_full_trajectories_q2q3"),
        db["trajectories"]["q2q3_with_step_any"])
    add("recoverable_full_trajectories_q3", c.get("recoverable_full_trajectories_q3"),
        db["trajectories"]["q3_with_step_any"])
    for k, v in (c.get("quality_grade_distribution") or {}).items():
        add(f"quality.{k}", v, (db["experiments"]["quality"] or {}).get(k))
    add("steps", c.get("steps"), steps["jsonl_rows"],
        "JSONL 11,889 行；64 个重复 uid/124 行经稳定后缀保留，冻结库 11,889 行")
    add("candidates", c.get("candidates"), db["candidates_dedup"]["rows"],
        "行数；去重后独立候选工件≈1,017（artifact sha+metrics），见 candidates_dedup")
    add("lineage_edges", c.get("lineage_edges"), db["lineage"]["rows"])
    add("experiments_with_steps", c.get("experiments_with_steps"), db["experiments"]["with_steps"])
    for k, v in (c.get("promotion_distribution") or {}).items():
        add(f"promotion.{k}", v, (db["experiments"]["promotion"] or {}).get(k))
    add("qwen_calls_total", c.get("qwen_calls_total"), db["qwen_calls"]["total"])
    add("qwen_calls_gateway", c.get("qwen_calls_gateway"), db["qwen_calls"]["by_endpoint"].get("gateway"))
    add("qwen_calls_gateway_success", c.get("qwen_calls_gateway_success"),
        (db["qwen_calls"]["gateway_by_status"] or {}).get("success"))
    for k, v in (c.get("qwen_calls_by_status") or {}).items():
        add(f"qwen_status.{k}", v, (db["qwen_calls"]["by_status"] or {}).get(k))
    add("qwen_tokens_total", c.get("qwen_tokens_total"), db["qwen_calls"]["tokens_total"])
    for k, v in (c.get("qwen_models") or {}).items():
        add(f"qwen_model.{k}", v, (db["qwen_calls"]["models"] or {}).get(k))
    for k, v in (c.get("qwen_calls_by_round") or {}).items():
        add(f"qwen_round.{k}", v, (db["qwen_calls"]["by_round"] or {}).get(k))
    add("independent_legal_eval_states", c.get("independent_legal_eval_states"),
        scan["distinct_parent_validation_states"], "主口径应为独立计数器 parent×validation 状态")
    add("independent_legal_eval_states_db_fitval", c.get("independent_legal_eval_states_db_fitval"),
        db["eval_states"]["by_task_fit_validation_protocol"], "DB fit+val 散列口径（覆盖不足，仅下限参考）")
    add("eval_items_34", c.get("eval_items_34"), db["eval_items"]["total"])
    for k, v in (c.get("eval_items_by_stage") or {}).items():
        add(f"eval_stage.{k}", v, (db["eval_items"]["by_stage"] or {}).get(k))
    add("missing_assets", c.get("missing_assets"), db["missing_assets_check"]["rows"])
    add("dataset_assets", c.get("dataset_assets"), db["table_counts"].get("dataset_assets"))
    add("knowledge_items", c.get("knowledge_items"), kb.get("items"))
    for k, v in (c.get("knowledge_by_category") or {}).items():
        add(f"knowledge_category.{k}", v, (kb.get("by_category") or {}).get(k))
    for k, v in (c.get("knowledge_by_task") or {}).items():
        add(f"knowledge_task.{k}", v, (kb.get("by_task") or {}).get(k))
    add("sft_candidates", c.get("sft_candidates"), None,
        "datasets 未交付，canonical=0 为占位")
    add("preference_pairs_valid", c.get("preference_pairs_valid"), None, "datasets 未交付")
    add("reconciliation_independent_training_events",
        (cc.get("reconciliation") or {}).get("independent_training_events_deduped"),
        scan["distinct_training_events"])
    add("reconciliation_distinct_checkpoints",
        (cc.get("reconciliation") or {}).get("independent_distinct_checkpoints"),
        scan["distinct_checkpoints"])
    add("reconciliation_parent_validation_states",
        (cc.get("reconciliation") or {}).get("independent_parent_validation_states"),
        scan["distinct_parent_validation_states"])
    # canonical internal consistency checks
    internal = {}
    ev = c.get("independent_legal_eval_states")
    ev_by_task = c.get("independent_legal_eval_states_by_task") or {}
    if ev is not None and ev_by_task:
        internal["eval_states_main_vs_by_task"] = {
            "main": ev, "by_task_sum": sum(ev_by_task.values()), "by_task": ev_by_task,
            "consistent": ev == sum(ev_by_task.values()),
            "note": "主口径已切到独立计数器 381，但 by_task 仍为旧 fit_sha 口径 59，二者口径不一致",
        }
    proto = c.get("protocol_distribution") or {}
    if proto and c.get("experiment_units_total") is not None:
        internal["protocol_sum_vs_total"] = {
            "protocol_sum": sum(proto.values()), "total": c.get("experiment_units_total"),
            "consistent": sum(proto.values()) == c.get("experiment_units_total"),
        }
    n_units = c.get("experiment_units_total")
    by_task = c.get("real_training_by_task") or {}
    by_round = c.get("real_training_by_round") or {}
    internal["real_by_task_sum"] = {"sum": sum(by_task.values()), "canonical_real": c.get("real_industrial_training_units")}
    internal["real_by_round_sum"] = {"sum": sum(by_round.values()), "canonical_real": c.get("real_industrial_training_units")}
    q = c.get("quality_grade_distribution") or {}
    internal["quality_sum_vs_total"] = {"sum": sum(q.values()), "total": n_units,
                                        "consistent": sum(q.values()) == n_units}
    mismatches = {k: v for k, v in comp.items() if not v["match"]}
    return {
        "canonical_generated_at": cc.get("generated_at"),
        "compared_keys": len(comp),
        "match": len(comp) - len(mismatches),
        "mismatch": len(mismatches),
        "mismatches": mismatches,
        "all": comp,
        "internal_consistency": internal,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-scan", action="store_true")
    args = ap.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)

    print("[1/8] coverage/inventory/git/swanlab")
    coverage = coverage_audit()
    print("[2/8] independent training.json scan")
    scan = None
    if args.reuse_scan and SCAN_CACHE.exists():
        scan = read_json(SCAN_CACHE, {})
        print("   reused cache:", scan.get("checked_at"))
    if not scan:
        scan = independent_training_scan()
        write_json(SCAN_CACHE, scan)
    print("[3/8] extraction contract audit")
    extraction = extraction_contract_audit()
    print("[4/8] unified DB audit")
    db = db_audit()
    print("[4b/8] extraction->DB real flag fidelity")
    fidelity = real_flag_fidelity()
    print("[5/8] steps dedup audit")
    steps = steps_dedup_audit()
    print("[6/8] KB audit")
    kb = kb_audit()
    print("[7/8] datasets audit")
    datasets = datasets_audit()
    print("[8/8] reconcile + core numbers")
    # event detail for unit<->event join is stored in the scan cache under "_events"
    recon = {}
    try:
        recon = reconcile_units_events(scan)
    except Exception as exc:  # noqa: BLE001
        recon = {"error": repr(exc)[:300]}

    core = build_core(db, scan, kb, datasets, recon)
    compare = canonical_compare(db, scan, kb, steps)
    out = {
        "audit_agent": "agent-audit",
        "generated_at": now_iso(),
        "purpose": "independent recount of the 7 headline numbers; sources and definitions inline",
        "data_snapshot": {
            "db_mtime": dt.datetime.fromtimestamp(DATA_DB.stat().st_mtime, dt.timezone.utc).astimezone().isoformat(timespec="seconds") if DATA_DB.exists() else None,
            "db_bytes": DATA_DB.stat().st_size if DATA_DB.exists() else None,
            "kb_mtime": dt.datetime.fromtimestamp(KB_DB.stat().st_mtime, dt.timezone.utc).astimezone().isoformat(timespec="seconds") if KB_DB.exists() else None,
            "kb_bytes": KB_DB.stat().st_size if KB_DB.exists() else None,
            "extraction_local_summary_generated_at": (coverage.get("summary_local") or {}).get("generated_at"),
            "extraction_swan_summary_generated_at": (coverage.get("summary_swanlab_qwen") or {}).get("generated_at"),
            "extraction_modern_summary_generated_at": (coverage.get("summary_modern") or {}).get("generated_at"),
            "datasets": datasets.get("status"),
        },
        "core": core,
        "canonical_compare": compare,
        "coverage": coverage,
        "independent_training_scan": scan,
        "extraction_contract": extraction,
        "real_flag_fidelity": fidelity,
        "data_db": db,
        "steps_dedup": steps,
        "kb": kb,
        "datasets": datasets,
    }
    write_json(OUT, out)
    # console summary (used to build audit/selfcheck.txt)
    print(json.dumps({
        "generated_at": out["generated_at"],
        "snapshot": out["data_snapshot"],
        "core": {k: {kk: vv for kk, vv in v.items() if kk in (
            "caliber_A_experiment_units", "caliber_B_independent_events", "q2q3_with_steps",
            "items", "count", "valid", "decisions_definition_parent_checkpoint",
            "canonical_as_implemented_fit_data_sha", "ready", "status")} for k, v in core.items()},
        "scan": {k: scan.get(k) for k in ("training_json_files", "distinct_training_events",
                                          "distinct_checkpoints", "distinct_parent_validation_states",
                                          "distinct_parent_validation_protocol_states",
                                          "parent_validation_states_by_protocol")},
        "extraction": {k: extraction.get(k) for k in ("total_rows", "total_bad_json",
                                                      "source_ref_paths_checked", "source_ref_paths_exist",
                                                      "source_ref_path_missing")},
        "real_flag_fidelity": {k: fidelity.get(k) for k in (
            "extraction_flag_true", "db_real", "match", "mismatch_extraction_true_db_false",
            "mismatch_extraction_false_db_true", "db_rows_not_in_extraction",
            "extraction_records_missing_from_db")},
        "issues": {
            "real_with_mock_marker": db["legality"]["real_with_mock_marker_in_extra"],
            "protocol_unknown_non_qwen": db["legality"]["protocol_unknown_non_qwen"],
            "real_but_mock_kind": db["legality"]["real_but_mock_kind"],
            "locked_terminal": db["legality"].get("locked_terminal_distribution"),
            "git_commit_rows": db["report_assets"]["git_commit_rows"],
            "report_assets_total": db["report_assets"]["total"],
            "steps_rows": steps["jsonl_rows"],
            "steps_distinct": steps["distinct_step_uids"],
            "steps_collisions": steps["collisions"],
            "steps_extra_rows": steps["extra_rows_from_collisions"],
            "steps_conflicting": steps["collisions_conflicting"],
            "db_step_rows": db["legality"]["db_step_rows"],
            "orphan_steps_null_exp": db["duplication"]["orphan_steps"],
            "swanlab_linked": db["swanlab"]["linked"],
            "swanlab_linked_invalid": (db["swanlab"]["linked"] or 0) - (db["swanlab"]["linked_valid"] or 0),
            "qwen_request_sha_canon_match": f'{db["qwen_calls"]["request_sha_canon_match"]}/{db["qwen_calls"]["request_sha_canon_checked"]}',
            "qwen_response_sha_match": f'{db["qwen_calls"]["response_sha_recomputed_match"]}/{db["qwen_calls"]["response_sha_recomputed_checked"]}',
            "kb_crosscheck": kb.get("crosscheck_reverified"),
            "kb_evidence_missing": kb.get("evidence_path_missing"),
            "kb_temporal_violations": (kb.get("temporal_leak_check") or {}).get("violations_available_before_evidence"),
            "eval_items_sha": f'{db["eval_items_check"]["sha_verified"]}/{db["eval_items_check"]["items"]}',
            "eval_items_sha_overlap_with_training": db["eval_items_check"]["sha_overlap_with_training_assets"],
            "missing_assets_rows": db["missing_assets_check"]["rows"],
            "missing_assets_still_exists": db["missing_assets_check"]["expected_path_still_exists"],
            "candidates_rows": db["candidates_dedup"]["rows"],
            "candidates_distinct_evidence": db["candidates_dedup"]["distinct_sha_or_metrics"],
            "candidates_unlinked": db["candidates_dedup"]["unlinked_rows"],
            "real_units_without_step": db["evidence_strength"]["real_without_step"],
            "canonical_compare": {"match": compare["match"], "mismatch": compare["mismatch"],
                                  "mismatches": {k: {"canonical": v["canonical"], "independent": v["independent"]}
                                                 for k, v in compare["mismatches"].items()},
                                  "internal_consistency": compare["internal_consistency"]},
        },
    }, ensure_ascii=False, indent=2, default=str))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

