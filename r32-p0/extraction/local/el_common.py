"""R32-P0 agent-local extraction: shared config/helpers.

Used by extract_local.py (runs/experiments/steps/candidates) and
extract_local_assets.py (reports/git/datasets/missing/summary).

Read-only over source assets. Writes only under r32-p0/extraction/local/.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R32 = HERE.parents[1]  # r32-p0
sys.path.insert(0, str(R32 / "scripts"))
import common as C  # noqa: E402

OUT = R32 / "extraction" / "local"
CACHE = OUT / "_cache"
SHARDS = CACHE / "shards"
DERIV = "extract_local.py:v1"
DERIV_ASSETS = "extract_local_assets.py:v1"

EXPERIMENTS_ROOT = C.PRIMARY_EXP_ROOT
# r25..r31 are owned by the modern-rounds agent (lead).
EXCLUDE_FAMILY_PREFIXES = ("r25-", "r26-", "r27-", "r28-", "r29-", "r30-", "r31-")

# Competition materials root (note: common.COMP_DIR uses a raw string with \u escapes and is invalid).
COMP_ROOT = Path("D:\\Users\\1713810750\\北京市\u201c人工智能+\u201d创新赛")
COMP_WORK = COMP_ROOT / "配套材料" / "项目工作资料"
COMP_DELIVERY = COMP_ROOT / "配套材料" / "正式交付"
COMP_BASELINE = COMP_ROOT / "baseline"
COMP_DATASET = COMP_ROOT / "数据集"
COMP_CONTEST = COMP_ROOT / "赛题"

# ---------------------------------------------------------------- round mapping
# Grounded in: competition 02_R5-R18-experiment-index.md, docs/round*.md, R5_Batch9 folder,
# llm-harness-ablation/README.md (r14-three-iterations), and directory names.
FAMILY_ROUND = {
    # D-phase data iterations
    "d0-1": "D0", "d0-2": "D0", "d0-3": "D0", "d0-4": "D0", "d0-cloud-sync": "D0",
    "d1-dn": "D1", "d1-mlp-e0e2": "D1",
    "d2-datasource": "D2", "d2-diagnosis": "D2", "d2-evidence": "D2", "d2-explain": "D2",
    "d2-gas-replay": "D2", "d2-gas-strategy": "D2", "d2-hetero": "D2", "d2-llm": "D2",
    "d2-training": "D2", "d2-unified": "D2", "d2-windows": "D2",
    "d3-closedloop": "D3",
    "d4-gas-batch6": "D4", "d4-qwen": "D4", "d4-stream": "D4",
    "d5-bearing": "D5", "d5-engine": "D5", "d5-final": "D5", "d5-gas": "D5", "d5-qwen": "D5",
    # batch9/BC follow-up work executed 2026-11-18 (competition folder R5_Batch9增量训练,
    # R5 index row "11-18 Batch9 专题及成绩勘误"); grouped to R5 with note.
    "batch9-independent-20261118": "R5",
    "bc-assets-20261118": "R5", "bc-assets-20261118-verified": "R5",
    "bc-batch9-20261118-preflight": "R5", "bc-paired-20261118": "R5",
    "bc-paired-20261118-recheck": "R5", "bc-targeted-20261118": "R5",
    "bc-targeted-20261118-repro": "R5", "bc-targeted-20261118-verified": "R5",
    "next-stage-20261118-audit": "R5", "next-stage-20261118-preflight": "R5",
    "next-stage-20261118-reviewed": "R5",
    "r5-batch9-incremental": "R5",
    # rounds
    "r2-20261118": "R2", "r2b-20261118": "R2", "r3-20261118": "R3", "r4-20261118": "R4",
    "llm-harness-ablation": "R14",
    "r15-multitask-autonomy": "R15", "r16-trial2-root-cause": "R16",
    "r17-performance-efficiency": "R17", "r18-multimodel-autotrain": "R18",
    "r19-a-simulated": "R19", "r20-formal-dry-run": "R20", "r20-formal-preflight": "R20",
    "r20-gas-f1": "R20", "r20-gas-gate": "R20", "r22-receipt-safe": "R22",
    "r23-formal": "R23", "r24-phase2-20261123": "R24",
    # ambiguous (no reliable round label) -> null
    "second-trial-prep-20261118": None, "system": None, "swanlab-summary-sync": None,
}
FAMILY_ROUND_NOTE = {
    "batch9-independent-20261118": "batch9 follow-up executed 2026-11-18; grouped to R5 per R5_Batch9增量训练 folder",
    "bc-paired-20261118": "BC paired development executed 2026-11-18; grouped to R5 (Batch9 专题)",
    "bc-targeted-20261118": "BC targeted diagnostics executed 2026-11-18; grouped to R5 (Batch9 专题)",
    "next-stage-20261118-reviewed": "batch9 next-stage review executed 2026-11-18; same run set as r5-batch9-incremental",
    "bc-assets-20261118": "asset audit blob, no run container; grouped to R5 (Batch9 专题)",
    "bc-batch9-20261118-preflight": "batch9 BC preflight (synthetic arms), grouped to R5",
    "llm-harness-ablation": "research stage R14 (contains r14-three-iterations; also R13 basis in sft-review/audit)",
    "second-trial-prep-20261118": "harness tarballs only, no run records",
    "system": "legacy System-mode scenario runs (2026-11-11/17), round label unknown",
    "swanlab-summary-sync": "SwanLab summary sync .swanlab dirs only, round unknown",
}
TASK_BY_FAMILY = {
    "d4-qwen": "A", "d5-qwen": "A", "d5-gas": "A", "d5-bearing": "B", "d5-engine": "C",
    "d2-gas-replay": "A", "d2-gas-strategy": "A", "d2-gas-batch6": "A",
    "d4-gas-batch6": "A", "d4-stream": "mixed", "d3-closedloop": "A",
    "batch9-independent-20261118": "A", "bc-batch9-20261118-preflight": "mixed",
    "bc-paired-20261118": "mixed", "bc-targeted-20261118": "mixed",
    "next-stage-20261118-reviewed": "A", "r5-batch9-incremental": "A",
    "llm-harness-ablation": "mixed", "r15-multitask-autonomy": "mixed",
    "r16-trial2-root-cause": "mixed", "r17-performance-efficiency": "mixed",
    "r18-multimodel-autotrain": "mixed", "r19-a-simulated": "mixed",
    "r20-formal-dry-run": "mixed", "r20-formal-preflight": "mixed",
    "r20-gas-f1": "A", "r20-gas-gate": "A", "r22-receipt-safe": "mixed",
    "r23-formal": "mixed", "r24-phase2-20261123": "mixed",
    "r2-20261118": "mixed", "r2b-20261118": "mixed", "r3-20261118": "mixed",
    "r4-20261118": "mixed", "system": "mixed", "second-trial-prep-20261118": "mixed",
    "swanlab-summary-sync": "mixed",
}


def round_index(label):
    if not label:
        return None
    s = str(label).upper()
    m = re.match(r"R(\d+)", s)
    if m:
        return int(m.group(1))
    m = re.match(r"D(\d)", s)
    if m:
        return int(m.group(1))
    return None


def family_round(family):
    if family in FAMILY_ROUND:
        label = FAMILY_ROUND[family]
        return label, round_index(label)
    low = family.lower()
    m = re.match(r"d5r(\d+)", low)
    if m:
        return f"R{int(m.group(1))}", int(m.group(1))
    m = re.match(r"r(\d+)", low)
    if m:
        return f"R{int(m.group(1))}", int(m.group(1))
    m = re.match(r"d(\d)", low)
    if m:
        return f"D{int(m.group(1))}", int(m.group(1))
    return None, None


def protocol_for(round_label):
    idx = round_index(round_label)
    if idx is None:
        return "pre_R20_legacy"  # every extracted historical family predates R20
    return "R20_high_utilization" if idx >= 20 else "pre_R20_legacy"


def infer_task_from_text(*texts):
    blob = " ".join(str(t) for t in texts if t).lower()
    hits = set()
    if re.search(r"(^|[\\/ _-])gas([\\/ _.-]|$)|task[-_ ]?a\b|/a-r\d+|\\a-r\d+|profile[-_ ]a\b", blob):
        hits.add("A")
    if re.search(r"(^|[\\/ _-])bearing([\\/ _.-]|$)|task[-_ ]?b\b|/b-r\d+|\\b-r\d+|profile[-_ ]b\b", blob):
        hits.add("B")
    if re.search(r"(^|[\\/ _-])engine([\\/ _.-]|$)|task[-_ ]?c\b|/c-r\d+|\\c-r\d+|rul|profile[-_ ]c\b", blob):
        hits.add("C")
    if len(hits) == 1:
        return next(iter(hits))
    if len(hits) > 1:
        return "mixed"
    return None


MANUAL_ROUND_HINTS = [
    (re.compile(r"llm-harness-ablation[\\/](sft-review|audit)"), "R13"),
    (re.compile(r"llm-harness-ablation[\\/]r14-three-iterations"), "R14"),
]


def container_round(family, rel):
    label, idx = family_round(family)
    p = rel.replace("/", "\\")
    for pat, hint in MANUAL_ROUND_HINTS:
        if pat.search(p):
            return hint, round_index(hint)
    return label, idx


# ---------------------------------------------------------------- time / sanitize
def now_iso():
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def sanitize(obj):
    """Replace non-finite floats / bytes / Path with JSON-safe values."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(sanitize(row), ensure_ascii=False, allow_nan=False) + "\n")
            n += 1
    return n


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(obj), ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    total = 0
    try:
        with open(path, "rb") as fh:
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
                total += len(b)
                if limit and total >= limit:
                    break
    except OSError:
        return None
    return h.hexdigest()


def read_text_capped(path, cap=400_000):
    try:
        size = os.path.getsize(path)
        raw = Path(path).read_bytes()[:cap]
    except OSError:
        return ""
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_json_capped(path, cap=3_000_000):
    try:
        if os.path.getsize(path) > cap:
            return None, "too_large"
        txt = read_text_capped(path, cap=cap + 1000)
        if not txt.strip():
            return None, "empty"
        return json.loads(txt), None
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        return None, f"parse_error:{type(exc).__name__}"


def norm_sha(v):
    if not isinstance(v, str):
        return None
    s = v.strip()
    m = re.search(r"([0-9a-fA-F]{40,64})", s)
    return m.group(1).lower() if m else None


# ---------------------------------------------------------------- fact extraction
SHA_KEY_RE = re.compile(r"(sha256|sha|digest|hash)", re.I)
METRIC_KEYS = {
    "rmse", "mae", "mape", "mse", "f1", "macro_f1", "macro_f1_fixed6", "micro_f1",
    "weighted_f1", "accuracy", "acc", "precision", "recall", "auc", "loss", "val_loss",
    "score", "r2", "r2_score", "severe_overestimate", "p95", "mean", "pooled_rmse",
    "device_equal_rmse", "fold_rmse", "f1_6", "macro_f1_fixed6_labels",
}
METRIC_KEY_RE = re.compile(
    r"^(rmse|mae|mape|mse|f1|macro_f1|macro_f1_fixed6|micro_f1|weighted_f1|accuracy|acc|"
    r"precision|recall|auc|loss|val_loss|score|r2|r2_score|severe_overestimate|p95|mean|"
    r"pooled_rmse|device_equal_rmse|fold_rmse|f1_6)$", re.I)
ROW_KEYS = {"train_rows", "fit_rows", "validation_rows", "valid_rows", "n_rows", "rows",
            "eligible_rows", "new_fit_rows", "cumulative_fit_rows", "validation_union_to_date",
            "terminal_rows", "terminal_rows_scored", "n_samples", "sample_count", "row_count",
            "remaining_unreleased_excluding_terminal", "fit_step_rows", "total_fit_rows"}
HP_KEYS = {"lr", "learning_rate", "batch", "batch_size", "seed", "epochs", "epoch", "steps",
           "step", "initial_steps", "final_steps", "initial_epochs", "final_epochs",
           "parameter_count", "input_features", "hidden", "layers", "dropout", "weight_decay",
           "max_tokens", "temperature", "top_p", "enable_thinking"}
COST_KEYS = {"wall_seconds", "cpu_seconds", "process_cpu_seconds", "training_seconds",
             "tokens", "total_tokens", "input_tokens", "output_tokens", "model_output_tokens",
             "gateway_calls", "latency_seconds", "memory_peak_bytes", "cost_usd",
             "known_gateway_tokens_including_unadopted"}
ACTION_KEYS = {"status", "action", "decision", "verdict", "result", "training_action",
               "selection_action", "promoted", "promotion", "promotion_result", "outcome",
               "eligibility", "eligible", "state", "decision_kind"}
TEXT_KEYS = {"hypothesis", "change_summary", "reason", "gate_reason", "notes", "note",
             "description", "outcome_summary", "evidence_scope", "purpose", "summary",
             "error", "failure_reason", "rollback_reason"}
SCOPE_VALUES = {"A_SIMULATED", "SIMULATED", "REAL", "DEV_REPLAY", "SYNTHETIC_ONLY", "MOCK"}
SCOPE_KEYS = {"scope", "evidence_class", "data_scope", "source_scope", "dataset_scope"}
PATH_RE = re.compile(r"(outputs[\\/]experiments[\\/][^\s\"',;)]+|D:[\\/]zhixun-engine[\\/][^\s\"',;)]+)", re.I)
NEST_KEYS = {"metrics", "validation", "validation_after", "validation_before", "evaluation",
             "evidence", "detail", "finish", "model", "decision", "training_decision",
             "gate", "checks", "resources", "projection", "cost", "stats", "score",
             "aggregate", "summary", "result", "report", "candidate", "selection",
             "parent", "selected", "scored_parent", "rollback", "seals", "arms", "events",
             "artifact", "artifacts", "metrics_after", "metrics_before", "local_public_parent",
             "local_public_candidate", "host_public_candidate", "counters", "budget"}
BOOLMAP_SKIP = 40


def _flatten_facts(obj, facts, depth=0, path="", node_budget=None):
    if node_budget is None:
        node_budget = [30000]
    node_budget[0] -= 1
    if node_budget[0] <= 0 or depth > 6:
        return
    if isinstance(obj, dict):
        # boolean check-map -> summary only
        if len(obj) > BOOLMAP_SKIP and all(isinstance(v, bool) for v in obj.values()):
            n_true = sum(1 for v in obj.values() if v)
            facts["checks"].append({"path": path, "n": len(obj), "n_true": n_true,
                                    "n_false": len(obj) - n_true})
            return
        for k, v in obj.items():
            kl = str(k).lower()
            sub = f"{path}.{k}" if path else str(k)
            if isinstance(v, dict):
                if depth < 2 or kl in NEST_KEYS or any(nk in kl for nk in NEST_KEYS):
                    _flatten_facts(v, facts, depth + 1, sub, node_budget)
                continue
            if isinstance(v, list):
                if v and all(isinstance(x, bool) for x in v):
                    facts["checks"].append({"path": sub, "n": len(v),
                                            "n_true": sum(1 for x in v if x),
                                            "n_false": sum(1 for x in v if not x)})
                elif v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                    if len(v) <= 32:
                        facts["arrays"].append({"path": sub, "len": len(v),
                                                "min": min(v), "max": max(v)})
                elif v and all(isinstance(x, str) for x in v) and len(v) <= 32:
                    if any(kl2 in kl for kl2 in ("ids", "groups", "sources", "labels", "files")):
                        facts["str_lists"].append({"path": sub, "n": len(v), "head": v[:5]})
                if depth < 4 and any(isinstance(x, dict) for x in v[:2]):
                    for i, x in enumerate(v[:3]):
                        if isinstance(x, dict):
                            _flatten_facts(x, facts, depth + 1, f"{sub}[{i}]", node_budget)
                continue
            # scalars
            if isinstance(v, bool):
                if any(t in kl for t in ("promot", "eligible", "complete", "passed", "ok",
                                         "improved", "verified", "consistent")):
                    facts["actions"].append({"path": sub, "key": kl, "value": v})
                continue
            if isinstance(v, (int, float)):
                if ROW_KEYS & {kl}:
                    facts["rows"].append({"path": sub, "value": v})
                elif kl in HP_KEYS:
                    facts["hyper"].append({"path": sub, "key": kl, "value": v})
                elif kl in COST_KEYS:
                    facts["cost"].append({"path": sub, "key": kl, "value": v})
                elif METRIC_KEY_RE.match(kl):
                    facts["metrics"].append({"path": sub, "key": kl, "value": v})
                elif kl in ("round", "rounds", "n_events", "n_gate_events", "n_scored_events",
                            "promotion_count", "rollback_count"):
                    facts["counts"].append({"path": sub, "key": kl, "value": v})
                continue
            if isinstance(v, str):
                if SHA_KEY_RE.search(kl):
                    s = norm_sha(v)
                    if s:
                        facts["shas"].append({"path": sub, "key": kl, "value": s})
                elif kl in TEXT_KEYS:
                    facts["texts"].append({"path": sub, "key": kl, "value": v[:400]})
                elif kl in ACTION_KEYS:
                    facts["actions"].append({"path": sub, "key": kl, "value": v[:120]})
                elif kl in SCOPE_KEYS or v in SCOPE_VALUES:
                    facts["scopes"].append({"path": sub, "key": kl, "value": v[:80]})
                elif "protocol" in kl:
                    facts["protocols"].append({"path": sub, "value": v[:120]})
                elif PATH_RE.search(v) and len(v) < 400:
                    facts["paths"].append({"path": sub, "value": v})
                elif kl in ("task", "track", "profile", "primary_metric", "metric_direction",
                            "experiment", "arm", "arm_id", "artifact_id", "selected_artifact_id",
                            "candidate_artifact_id", "parent_artifact_id", "model", "schema",
                            "run_id", "stage_id", "config_id", "format"):
                    facts["labels"].append({"path": sub, "key": kl, "value": v[:160]})


def empty_facts():
    return {k: [] for k in ("shas", "metrics", "rows", "hyper", "cost", "actions", "texts",
                            "scopes", "protocols", "paths", "labels", "counts", "checks",
                            "arrays", "str_lists", "arms", "extra", "result_summary",
                            "round_lines")}


def result_summary(obj):
    """Curated summary of a result.json across the heterogeneous historical schemas."""
    out = {}
    if not isinstance(obj, dict):
        return out

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def grab(d, prefix, depth=0):
        if not isinstance(d, dict) or depth > 2 or len(out) > 140:
            return
        for k, v in d.items():
            kl = str(k).lower()
            if num(v):
                out[prefix + str(k)] = v
            elif isinstance(v, dict) and depth < 2:
                grab(v, prefix + str(k) + ".", depth + 1)

    for key in ("aggregation", "headline", "guard_summary", "summary", "resources", "budget",
                "counts", "cost"):
        v = obj.get(key)
        if isinstance(v, dict):
            grab(v, key + ".")
    verdict = obj.get("verdict")
    if isinstance(verdict, dict):
        if isinstance(verdict.get("status"), str):
            out["__verdict"] = verdict["status"][:60]
        grab(verdict.get("detail") or {}, "verdict.")
    for k in ("status", "task_key", "track", "round", "schema", "n_events", "n_gate_events",
              "n_scored_events", "cpu_seconds", "wall_seconds", "peak_rss_mib", "run_id",
              "evidence_class", "evidence_scope", "operator"):
        if k in obj and not isinstance(obj[k], (dict, list)):
            out["__" + k] = obj[k] if not isinstance(obj[k], str) else obj[k][:120]
    pe = obj.get("per_event")
    if isinstance(pe, list) and pe and isinstance(pe[-1], dict):
        ev = pe[-1]
        for k in ("E0_primary", "E2_primary", "delta_primary", "n_samples"):
            if num(ev.get(k)):
                out["last." + k] = ev[k]
        for mk in ("E0_metrics", "E2_metrics", "candidate_metrics"):
            if isinstance(ev.get(mk), dict):
                for k, v in ev[mk].items():
                    if num(v) and METRIC_KEY_RE.match(str(k)):
                        out[f"last.{mk}.{k}"] = v
    # headline sub-arms are dicts of RMSE-like values -> grab one level deeper
    return dict(list(out.items())[:140])


def valid_path(p):
    try:
        return bool(p) and Path(p).exists()
    except OSError:
        return False


def existing_refs(cands, fallback_dir=None, limit=4):
    """Return (refs, n_invalid) keeping only existing paths; fallback to dir if needed."""
    refs = []
    n_invalid = 0
    for c in cands:
        if isinstance(c, str):
            c = {"path": c}
        if not isinstance(c, dict) or not c.get("path"):
            continue
        if valid_path(c["path"]):
            refs.append(c)
        else:
            n_invalid += 1
    if not refs and fallback_dir and valid_path(fallback_dir):
        refs.append({"path": str(fallback_dir), "note": "container dir (file refs missing)"})
    return refs[:limit], n_invalid


def extract_json_facts(obj):
    facts = empty_facts()
    _flatten_facts(obj, facts)
    if isinstance(obj, dict):
        facts["extra"].append({"top_keys": list(obj.keys())[:40]})
    facts["metrics"] = facts["metrics"][:200]
    facts["shas"] = facts["shas"][:120]
    facts["paths"] = facts["paths"][:80]
    for k in ("rows", "hyper", "cost", "actions", "texts", "scopes", "protocols", "labels",
              "counts", "checks", "arrays", "str_lists"):
        facts[k] = facts[k][:80]
    return facts


def merge_facts(dst, src):
    if not dst:
        dst = empty_facts()
    for k, v in (src or {}).items():
        if isinstance(v, list):
            dst.setdefault(k, []).extend(v)
    return dst


def first_label(facts, keys, path_contains=None):
    for row in facts.get("labels", []):
        p = row.get("path", "")
        k = (row.get("key") or "").lower()
        if k in keys and (path_contains is None or path_contains(Path(p))):
            return row.get("value")
    return None


def pick_metric(facts, key, prefer_paths=("after", "candidate", "finish", "metrics")):
    hits = [m for m in facts.get("metrics", []) if (m.get("key") or "").lower() == key.lower()]
    if not hits:
        return None
    for pref in prefer_paths:
        for m in hits:
            if pref in m.get("path", "").lower():
                return m["value"]
    return hits[0]["value"]


def metrics_dict(facts, prefer=("after", "candidate", "validation", "metrics", "finish")):
    out = {}
    for m in facts.get("metrics", []):
        k = (m.get("key") or "").lower()
        if k in out:
            continue
        if any(p in m.get("path", "").lower() for p in prefer):
            out[k] = m["value"]
    if not out:
        for m in facts.get("metrics", []):
            out.setdefault((m.get("key") or "").lower(), m["value"])
    return out


def actions_set(facts):
    return {(a.get("key") or "").lower(): a.get("value") for a in facts.get("actions", [])}


PROMOTE_WORDS = {"promote", "promoted", "improve", "improved", "accept", "accepted",
                 "adopt", "adopted", "PROMOTE", "PROMOTED", "ACCEPT"}
REJECT_WORDS = {"reject", "rejected", "rollback", "rolled_back", "decline", "declined",
                "REJECT", "REJECTED", "ROLLBACK", "FAIL", "FAILED"}
HOLD_WORDS = {"keep", "hold", "wait", "noop", "skip", "not_established", "held", "KEEP",
              "WAIT", "HOLD", "INSUFFICIENT_EVIDENCE"}
STOP_WORDS = {"stop", "stopped", "halt", "halted", "terminate", "terminated", "STOP"}
FAIL_WORDS = {"fail", "failed", "error", "timeout", "crash", "aborted"}


def promotion_from_actions(acts, texts=""):
    vals = []
    for k, v in acts.items():
        if isinstance(v, str):
            vals.append(v)
        elif isinstance(v, bool):
            vals.append("promoted" if v else "")
    blob = " ".join(vals).lower()
    if any(w in blob for w in ("promoted", "promote", "improve", "accept", "adopt")):
        return "promoted"
    if any(w in blob for w in ("reject", "rollback", "decline")):
        return "rejected"
    if any(w in blob for w in ("stop", "halt", "terminate")):
        return "stopped"
    if any(w in blob for w in ("fail", "error", "timeout", "crash")):
        return "failed"
    if any(w in blob for w in ("keep", "hold", "wait", "not_established")):
        return "held"
    if isinstance(acts.get("promoted"), bool):
        return "promoted" if acts["promoted"] else "held"
    return "unknown"


def scope_from_facts(facts):
    for s in facts.get("scopes", []):
        v = s.get("value")
        if v in SCOPE_VALUES:
            return v
    return None


def protocol_from_facts(facts, round_label):
    base = protocol_for(round_label)
    for p in facts.get("protocols", []):
        v = (p.get("value") or "").lower()
        if "high_utilization" in v or "high-utilization" in v:
            return "R20_high_utilization"
        if "legacy" in v:
            return "pre_R20_legacy"
    if base == "R20_high_utilization":
        return base
    # explicit frozen-config marker for high utilization even in pre-R20 dirs
    for t in facts.get("texts", []):
        v = (t.get("value") or "").lower()
        if "high_utilization" in v:
            return "R20_high_utilization"
    return base


# ---------------------------------------------------------------- file classification
SIG_FILES = {
    "completed.json", "frozen-config.json", "rounds.jsonl", "preregistered.json",
    "aggregate-audit.json", "run.json", "summary.json", "manifest.json", "training.json",
    "decision.json", "experiment.json", "result.json", "evaluation.json", "metrics.json",
    "events.jsonl", "history.jsonl", "state.json", "config.json", "records.jsonl",
    "sdk-rounds.json", "sdk-promote.json", "acceptance.json", "completion.json",
}
TIER1 = {"experiment.json", "result.json", "run_summary.json", "completed.json",
         "rounds.jsonl", "sdk-rounds.json", "acceptance.json", "aggregate-audit.json",
         "evaluation.json"}
TIER2 = {"training.json", "decision.json", "evaluation.json", "history.jsonl", "events.jsonl",
         "summary.json", "manifest.json", "frozen-config.json", "completed.json",
         "completion.json", "rounds.jsonl", "sdk-promote.json", "preregistered.json",
         "preregistration.json", "pre_registration.json", "protocol.json", "stage.json",
         "selection.json", "verdict.json", "checks.json", "gate.json", "gate_results.json"}
SUBPART_NAMES = {"ledgers", "ledger-export", "export", "state", "artifacts", "artifact",
                 "model", "models", "candidate", "candidates", "gas_history", "figures",
                 "tables", "logs", "evidence", "reports", "preregistered", "preregistration",
                 "seals", "archives", "archive", "work", "tmp", "temp", "cache", "_scratch",
                 "images", "figures-raw", "report-assets", "__pycache__", "diagnostics",
                 "scores", "augment", "downloaded", "delivery-images", "node_modules"}
EXPORT_COPY_MARKERS = ("build-context", "delivery\\", "delivery/", "exported", "-export",
                       "archives", "bundled", "backup")

JSON_INTEREST = {
    "result.json", "run_summary.json", "completed.json", "frozen-config.json",
    "experiment.json", "training.json", "decision.json", "evaluation.json", "metrics.json",
    "summary.json", "manifest.json", "experiment-contract.json", "preregistered.json",
    "preregistration.json", "pre_registration.json", "protocol.json", "acceptance.json",
    "aggregate-audit.json", "audited-trajectories.json", "sdk-rounds.json",
    "sdk-promote.json", "selection.json", "gate.json", "gate_results.json", "checks.json",
    "verdict.json", "completion.json", "artifact-check.json", "environment.json",
    "final-model-manifest.json", "training_intent.json", "pretrain-exchanges.jsonl",
    "experiment.json", "batch9-dev-split.json", "data-audit.json",
    "development-evaluation.json", "fit-ids.json", "actual-fit-order.json", "guard.json",
    "instrumentation.json", "local-commit.json", "reproduction-checks.json",
    "harness-shadow-verification.json", "paired-mechanism-review.json",
    "parent-lineage.json", "post-hoc-mechanism.json", "evidence-manifest.json",
    "acceptance.json", "aggregation.json", "verdict.json", "per_event.json",
    "candidates.json", "decisions.json", "failures.json", "failure.json", "runs.json",
    "seals.json", "artifact.json", "artifacts.json", "initial_artifacts.json", "arm_state.json",
    "verification.json", "audit.json", "access_log.json", "score.json", "result.json",
    "task.json", "round.json", "analysis-decision.json", "analysis-evidence.json",
    "diagnosis.json", "feedback.json", "proposal-validation.json", "llm-request.json",
    "native_provider_audit.jsonl", "gateway-usage.json", "summary.json",
}
JSONL_INTEREST = {
    "rounds.jsonl", "events.jsonl", "history.jsonl", "execution.jsonl", "journal.jsonl",
    "predictions.jsonl", "train.jsonl", "validation.jsonl", "public-train.jsonl",
    "old-domain-validation.jsonl", "decisions.jsonl", "decision_bindings.jsonl",
    "qwen_calls.jsonl", "usage.jsonl", "native_provider_audit.jsonl", "requests.jsonl",
    "stderr.jsonl", "fit.train.jsonl", "init_valid.fit.train.jsonl",
}


def file_kind(path):
    name = Path(path).name.lower()
    if name.endswith(".sqlite") or name.endswith(".db"):
        return "ledger"
    if name in JSONL_INTEREST or name.endswith(".jsonl"):
        return "trajectory_log"
    if name in JSON_INTEREST or name.endswith(".json"):
        return "run_record"
    if name.endswith((".npz", ".npy", ".joblib", ".pkl", ".ckpt", ".pt", ".onnx", ".zip",
                      ".tar", ".tgz", ".gz", ".parquet", ".bin", ".pth", ".h5")):
        return "artifact"
    if name.endswith(".md"):
        return "report"
    if name.endswith((".log", ".txt", ".out")):
        return "log"
    if name.endswith((".py", ".ps1", ".sh", ".yml", ".yaml", ".toml", ".cfg", ".ini")):
        return "code"
    if name.endswith((".csv", ".tsv", ".xlsx")):
        return "dataset"
    if name.endswith((".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp", ".pdf")):
        return "image"
    return "other"


def is_export_copy(rel):
    low = rel.lower().replace("/", "\\")
    return any(m in low for m in EXPORT_COPY_MARKERS)


def looks_like_path(s):
    return bool(PATH_RE.search(s or ""))


def resolve_ref(value):
    """Resolve a referenced path string to an existing absolute Path if possible."""
    if not isinstance(value, str) or not value:
        return None
    cands = []
    v = value.strip().replace("\\\\", "\\")
    for pat in (PATH_RE,):
        for m in pat.finditer(v):
            cands.append(m.group(1))
    if not cands:
        return None
    for cand in cands:
        cand = cand.strip("\"'").rstrip(".,;)")
        p = Path(cand)
        if not p.is_absolute():
            p = C.MAIN_ENGINE / cand
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------- sqlite summary
def sqlite_summary(path):
    try:
        uri = f"file:{Path(path).as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=2)
        try:
            cur = con.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
            tables = [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]
            counts = {}
            for t in tables[:20]:
                try:
                    cur.execute(f'SELECT COUNT(*) FROM "{t}"')
                    counts[t] = cur.fetchone()[0]
                except sqlite3.Error:
                    counts[t] = None
            cur.execute("PRAGMA user_version")
            uv = cur.fetchone()
            return {"tables": tables[:20], "rows": counts,
                    "user_version": uv[0] if uv else None}
        finally:
            con.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}"}
