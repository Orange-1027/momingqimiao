"""R32-P0 agent-local extraction main script: local historical run assets.

Scans `D:\\zhixun-engine\\outputs\\experiments` families EXCLUDING r25*-r31* (owned by the
modern-rounds agent), extracts contract records:
  run_containers.jsonl, experiments.jsonl, steps.jsonl, candidates.jsonl

Design: one metadata walk per family -> shard (gzip) in _cache/shards; parsing is budgeted
(JSON <= 3MB, JSONL head+count, ledger.sqlite summary, never reads npz/checkpoint payloads).
Re-runs reuse shards; --force rescans. Writes only under r32-p0/extraction/local/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import el_common as E  # noqa: E402
import common as C  # noqa: E402

OUT = E.OUT
CACHE = E.CACHE
SHARDS = E.SHARDS
DERIV = E.DERIV

JSON_MAX_BYTES = 3_000_000
JSONL_MAX_BYTES = 16_000_000
FACTS_MAX_PER_FAMILY = 9000
FACTS_MAX_BYTES_PER_FAMILY = 14_000_000
SQLITE_MAX_PER_FAMILY = 400

EXTRA_JSON_NAMES = {
    "experiment.json", "metrics.json", "record.json", "inputs.json", "consistency.json",
    "predict_report.json", "swanlab_mapping.json", "predict_job.json", "train_job.json",
    "score_job.json", "run_summary.json", "config_snapshot.json", "code_identity.json",
    "data_identity.json", "pre_registration.json", "preregistration.json", "frozen_fields_check.json",
    "comparison.json", "index.json", "costs.json", "environment.json", "verification.json",
    "code-sha256.json", "gas-audit.json", "freeze-b.json", "freeze-c.json", "seal-b.json",
    "seal-c.json", "asset-audit.json", "r3-delivery-evidence.json", "image-evidence.json",
    "batch9-model-identity.json", "manifest.json", "protocol.json", "policy_table.json",
    "features_meta.json", "label_provenance_bearing_loo.json", "package_facts.json",
    "evidence.json", "evidence_pack.json", "validation.json", "state.json", "round.json",
    "training_intent.json", "artifact-check.json", "completion.json", "gateway-usage.json",
    "batch9-dev-split.json", "data-audit.json", "development-evaluation.json", "fit-ids.json",
    "actual-fit-order.json", "experiment-contract.json", "guard.json", "instrumentation.json",
    "local-commit.json", "reproduction-checks.json", "harness-shadow-verification.json",
    "paired-mechanism-review.json", "parent-lineage.json", "post-hoc-mechanism.json",
    "evidence-manifest.json", "aggregation.json", "verdict.json", "per_event.json",
    "candidates.json", "decisions.json", "failures.json", "failure.json", "runs.json",
    "seals.json", "artifact.json", "artifacts.json", "initial_artifacts.json", "arm_state.json",
    "audit.json", "access_log.json", "score.json", "analysis-decision.json",
    "analysis-evidence.json", "diagnosis.json", "feedback.json", "proposal-validation.json",
    "llm-request.json", "declaration.json", "matrix.json", "sdk-promote.json", "sdk-rounds.json",
}
JSONL_MAX_LINES = 200_000
ROUND_LINE_CAP = 40

# path-validity counters (must end at 0 invalid kept refs; see coverage report)
INV = {"n_invalid_refs": 0, "n_ref_fallbacks": 0, "n_records_no_refs": 0}

PRIORITY_NAMES_0 = E.TIER1
PRIORITY_NAMES_1 = E.SIG_FILES


def list_families():
    root = E.EXPERIMENTS_ROOT
    fams = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if d.name.lower().startswith(E.EXCLUDE_FAMILY_PREFIXES):
            continue
        fams.append(d)
    return fams


# ---------------------------------------------------------------- scan
def _round_line(obj):
    out = {}
    for k in ("experiment", "task", "round", "arm", "id", "epoch"):
        if isinstance(obj.get(k), (str, int, float)) and not isinstance(obj.get(k), bool):
            out[k] = obj[k]
    ev = obj.get("evidence") if isinstance(obj.get("evidence"), dict) else {}
    for k in ("new_fit_rows", "cumulative_fit_rows", "validation_rows",
              "validation_union_to_date", "fit_id_sha256", "valid_id_sha256",
              "train_file_sha256", "validation_file_sha256", "protocol_sha256", "scope",
              "profile", "terminal_rows_exposed_to_harness"):
        if k in ev:
            out["ev." + k] = ev[k]
    fin = obj.get("finish") if isinstance(obj.get("finish"), dict) else {}
    for k in ("selected_artifact_id", "hypothesis", "change_summary", "training_action",
              "selection_action", "promoted", "reason", "decision", "candidate_artifact_id"):
        if k in fin:
            v = fin[k]
            out["fin." + k] = v[:300] if isinstance(v, str) else v
    dec = obj.get("decision") if isinstance(obj.get("decision"), dict) else {}
    for src, dst in (("local_public_candidate", "dec.cand"), ("local_public_parent", "dec.parent"),
                     ("host_public_candidate", "dec.host_cand")):
        d = dec.get(src)
        if isinstance(d, dict):
            for k, v in list(d.items())[:24]:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out[f"{dst}.{k}"] = v
    return out


def _summarize_jsonl(path, size):
    """Count lines and flatten a few head/tail records. Returns (facts, meta)."""
    head, tail = [], []
    n = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                n += 1
                if n <= 12 or (n % 997 == 0):
                    if len(head) < 12:
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            head.append(obj)
                if n >= JSONL_MAX_LINES:
                    break
    except OSError:
        return None, {"error": "oserror"}
    facts = E.empty_facts()
    round_lines = []
    for obj in head[:12]:
        E._flatten_facts(obj, facts)
        if "round" in obj and ("finish" in obj or "evidence" in obj):
            round_lines.append(_round_line(obj))
    facts["round_lines"] = round_lines[:ROUND_LINE_CAP]
    if head:
        title = Path(path).name
        if title == "events.jsonl":
            cnt = Counter()
            for obj in head:
                if isinstance(obj.get("event"), str):
                    cnt[obj["event"]] += 1
            facts["event_names"] = [{"name": k, "n": v} for k, v in cnt.most_common(12)]
    meta = {"n_lines": n, "size": size, "n_tail_skipped": max(0, n - len(head)) if n > len(head) else 0}
    return facts, meta


def _summarize_rounds_lines(path, size):
    """Parse up to ROUND_LINE_CAP lines of a rounds.jsonl into compact summaries + facts."""
    rows = []
    n = 0
    objs = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                n += 1
                if len(rows) < ROUND_LINE_CAP:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        rows.append(_round_line(obj))
                        objs.append(obj)
    except OSError:
        return None, {"error": "oserror"}
    facts = E.empty_facts()
    facts["round_lines"] = rows
    for obj in objs:
        E._flatten_facts(obj, facts)
    facts["metrics"] = facts["metrics"][:200]
    facts["shas"] = facts["shas"][:120]
    for k in ("rows", "hyper", "cost", "actions", "texts", "scopes", "protocols", "labels",
              "counts", "checks", "arrays", "str_lists"):
        facts[k] = facts[k][:80]
    return facts, {"n_lines": n, "size": size, "round_lines": len(rows)}


def _parse_yaml_light(path):
    """Tiny YAML key: value extractor for config.yaml (no PyYAML dependency)."""
    facts = E.empty_facts()
    try:
        txt = E.read_text_capped(path, cap=200_000)
    except OSError:
        return facts
    for line in txt.splitlines()[:400]:
        m = re.match(r"\s*([A-Za-z_][\w\-]*)\s*:\s*(.+?)\s*$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip("\"'")
        keyl = key.lower()
        if E.SHA_KEY_RE.search(keyl):
            s = E.norm_sha(val)
            if s:
                facts["shas"].append({"path": key, "key": key, "value": s})
        elif keyl in E.TEXT_KEYS:
            facts["texts"].append({"path": key, "key": key, "value": val[:300]})
        elif keyl in E.SCOPE_KEYS or val in E.SCOPE_VALUES:
            facts["scopes"].append({"path": key, "key": key, "value": val[:80]})
        elif keyl in ("round", "task", "profile", "model", "seed", "lr", "epochs", "batch_size",
                      "learning_rate", "scope", "protocol", "experiment", "run_mode"):
            facts["labels"].append({"path": key, "key": key, "value": val[:160]})
    return facts


def scan_family(fam: Path, force=False):
    shard_path = SHARDS / f"{fam.name}.json.gz"
    if not force and shard_path.exists():
        try:
            with gzip.open(shard_path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            pass
    label, idx = E.family_round(fam.name)
    files = []
    sig = {}
    mds = []
    n_files = 0
    n_bytes = 0
    scan_errors = []
    # pass 1: metadata only
    for dirpath, dirnames, filenames in os.walk(fam):
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", "__pycache__", "node_modules", ".venv")]
        rel_dir = os.path.relpath(dirpath, fam).replace("\\", "/")
        prefix = "" if rel_dir == "." else rel_dir + "/"
        sigs = set()
        for fn in filenames:
            low = fn.lower()
            if low in E.SIG_FILES:
                sigs.add(low)
        if sigs:
            sig[rel_dir] = sorted(sigs)
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = prefix + fn
            kind = E.file_kind(fn)
            files.append([rel, st.st_size, kind])
            n_files += 1
            n_bytes += st.st_size
            if fn.lower().endswith(".md"):
                mds.append([rel, st.st_size])
    # pass 2: parse budgeted interesting files
    parse_candidates = []
    for rel, size, kind in files:
        name = rel.rsplit("/", 1)[-1].lower()
        depth = rel.count("/")
        prio = 5
        if name in PRIORITY_NAMES_0:
            prio = 0
        elif name in PRIORITY_NAMES_1:
            prio = 1
        elif name in E.JSON_INTEREST or name in JSONL_INTEREST2:
            prio = 2
        elif name in EXTRA_JSON_NAMES:
            prio = 3
        elif name.endswith(".config.json") or re.match(r"(seal|freeze|arm|stage|round)-.*\.json$", name):
            prio = 3
        elif name == "config.yaml":
            prio = 3
        elif (name.endswith(".json") or name.endswith(".jsonl")) and depth <= 2:
            prio = 4
        else:
            continue
        ev_copy = E.is_export_copy(rel)
        if ev_copy:
            prio += 2
        if kind == "artifact":
            continue
        parse_candidates.append((prio, depth, rel, size, name))
    parse_candidates.sort()
    facts = {}
    parsed = 0
    fact_bytes = 0
    for prio, depth, rel, size, name in parse_candidates:
        if parsed >= FACTS_MAX_PER_FAMILY or fact_bytes >= FACTS_MAX_BYTES_PER_FAMILY:
            break
        full = fam / rel
        f = None
        meta = None
        try:
            if name.endswith(".sqlite") or name.endswith(".db"):
                continue
            if name == "config.yaml":
                f = _parse_yaml_light(full)
                meta = {"kind": "yaml"}
            elif name.endswith(".jsonl"):
                if size > JSONL_MAX_BYTES:
                    continue
                if name == "rounds.jsonl":
                    f, meta = _summarize_rounds_lines(full, size)
                elif name.endswith(".stderr.jsonl"):
                    f = E.empty_facts()
                    meta = {"skipped": "stderr_log"}
                    f["extra"].append(meta)
                else:
                    f, meta = _summarize_jsonl(full, size)
            elif name.endswith(".json"):
                if size > JSON_MAX_BYTES:
                    meta = {"error": "too_large"}
                    continue
                obj, err = E.read_json_capped(full, cap=JSON_MAX_BYTES)
                if obj is None:
                    scan_errors.append({"path": rel, "error": err})
                    continue
                f = E.extract_json_facts(obj)
                meta = {"kind": "json"}
                low = name
                if low == "result.json":
                    f["result_summary"] = [E.result_summary(obj)]
                if low in ("result.json", "evaluation.json", "summary.json") and isinstance(obj, dict):
                    arms = obj.get("arms")
                    if isinstance(arms, dict):
                        f["arms"] = []
                        for aid, av in list(arms.items())[:40]:
                            if isinstance(av, dict):
                                f["arms"].append({
                                    "arm_id": str(aid),
                                    "sha256": E.norm_sha(av.get("sha256") or ""),
                                    "artifact_path": str(av.get("artifact_path") or "")[:300],
                                    "metrics": {k: v for k, v in av.items()
                                                if isinstance(v, (int, float))
                                                and not isinstance(v, bool)
                                                and E.METRIC_KEY_RE.match(str(k))},
                                })
                if low == "candidates.json" and isinstance(obj, (list, dict)):
                    items = obj if isinstance(obj, list) else obj.get("candidates") or []
                    f["cand_items"] = [
                        {"id": str(c.get("id") or c.get("candidate_id") or c.get("arm_id") or i),
                         "sha256": E.norm_sha(c.get("sha256") or c.get("artifact_sha256") or ""),
                         "metrics": {k: c[k] for k in list(c)[:0]},
                         "keys": list(c.keys())[:15] if isinstance(c, dict) else []}
                        for i, c in enumerate(items[:40]) if isinstance(c, dict)]
                if re.match(r"cand[-_].*\.json$", low) and isinstance(obj, dict):
                    f["cand_items"] = [{
                        "id": str(obj.get("id") or obj.get("candidate_id") or name[:-5]),
                        "sha256": E.norm_sha(obj.get("sha256") or obj.get("artifact_sha256") or ""),
                        "eligible": obj.get("eligible") if isinstance(obj.get("eligible"), bool) else None,
                        "promoted": obj.get("promoted") if isinstance(obj.get("promoted"), bool) else None,
                        "metrics": {k: v for k, v in obj.items()
                                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                                    and E.METRIC_KEY_RE.match(str(k))},
                    }]
            elif name.endswith(".md"):
                continue
            else:
                continue
        except (OSError, ValueError, TypeError) as exc:
            scan_errors.append({"path": rel, "error": f"{type(exc).__name__}:{exc}"[:200]})
            continue
        if f is None:
            continue
        if meta:
            f["extra"].append(meta)
        facts[rel] = f
        parsed += 1
        fact_bytes += len(json.dumps(f, ensure_ascii=False))
    # ledger sqlite summaries (read-only URI)
    sqlite_facts = {}
    n_sqlite = 0
    for rel, size, kind in files:
        if kind != "ledger":
            continue
        n_sqlite += 1
        if n_sqlite > SQLITE_MAX_PER_FAMILY:
            break
        sqlite_facts[rel] = E.sqlite_summary(fam / rel)
    shard = {
        "family": fam.name, "round": label, "round_index": idx,
        "protocol": E.protocol_for(label),
        "task_hint": E.TASK_BY_FAMILY.get(fam.name),
        "round_note": E.FAMILY_ROUND_NOTE.get(fam.name),
        "scanned_at": E.now_iso(),
        "n_files": n_files, "bytes": n_bytes, "n_sqlite": n_sqlite,
        "files": files,
        "sig": sig,
        "facts": facts,
        "sqlite": sqlite_facts,
        "mds": mds,
        "errors": scan_errors[:50],
    }
    SHARDS.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
        json.dump(shard, fh, ensure_ascii=False)
    tmp.replace(shard_path)
    return shard


JSONL_INTEREST2 = E.JSONL_INTEREST


# ---------------------------------------------------------------- container detection
def files_by_dir(files):
    out = defaultdict(list)
    for rel, size, kind in files:
        d = rel.rsplit("/", 1)[0] if "/" in rel else "."
        out[d].append((rel, size, kind))
    return out


ROUND_DIR_RE = re.compile(
    r"^(r\d{1,2}|round-\d{1,2}|event-\d{1,2}|iteration-\d{1,2}|iter-\d{1,2}|"
    r"step-\d{1,2})$", re.I)
EXP_GROUP_TAIL = {"out", "run", "runs", "training", "model", "workspace", "work", "state",
                  "state-out", "artifacts", "artifact", "outputs", "round", "rounds"}


def exp_unit(rel):
    parts = [p for p in rel.split("/") if p]
    if "state-out" in parts:
        parts = parts[:parts.index("state-out")]
    elif "host-state" in parts:
        parts = parts[:parts.index("host-state")]
    while parts and parts[-1].lower() in EXP_GROUP_TAIL:
        parts.pop()
    while parts and ROUND_DIR_RE.match(parts[-1]):
        parts.pop()
    return "/".join(parts) if parts else "."


def detect_containers(shard):
    sig = shard["sig"]
    fdirs = files_by_dir(shard["files"])
    containers = []
    TRAIN_ART = {"checkpoint.npz", "selection.json", "predictions.jsonl", "history.jsonl",
                 "worker_report.json", "worker_job.json", "training.json", "result.json",
                 "champion.npz", "candidate.npz", "predict_report.json", "fit-ids.json"}
    for rel_dir, names in sig.items():
        nameset = set(names)
        if any(p in ("node_modules", ".git", "__pycache__") for p in rel_dir.split("/")):
            continue
        tier1 = nameset & E.TIER1
        tier2 = nameset & E.TIER2
        direct_files = {r.rsplit("/", 1)[-1].lower() for r, _, _ in fdirs.get(rel_dir, [])}
        training_run_dir = ("training.json" in nameset
                            and bool(direct_files & TRAIN_ART)
                            and not (direct_files <= {"training.json"}))
        is_cont = (bool(tier1) or len(tier2) >= 2
                   or ("training.json" in nameset
                       and ("history.jsonl" in nameset or "decision.json" in nameset))
                   or training_run_dir)
        if not is_cont:
            continue
        basename = rel_dir.rsplit("/", 1)[-1].lower() if rel_dir != "." else "."
        if basename in E.SUBPART_NAMES and not tier1:
            continue
        if basename in ("ledgers", "ledger-export", "gas_history", "state", "artifacts") and not tier1:
            continue
        containers.append(rel_dir)
    # drop descendants of other containers
    cset = set(containers)
    final = []
    for c in sorted(containers):
        parts = c.split("/")
        has_anc = False
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in cset:
                has_anc = True
                break
        if not has_anc:
            final.append(c)
    return final


def container_files(rel_dir, fdirs):
    """Files directly in container dir plus non-container immediate subdirs (one level)."""
    out = list(fdirs.get(rel_dir, []))
    prefix = "" if rel_dir == "." else rel_dir + "/"
    for d, fl in fdirs.items():
        if d == rel_dir:
            continue
        if rel_dir == ".":
            if "/" not in d:
                out.extend(fl)
        elif d.startswith(prefix) and "/" not in d[len(prefix):]:
            out.extend(fl)
    return out


def classify_container_kind(family, rel, nameset, facts):
    blob = f"{family} {rel}".lower()
    if any(w in blob for w in ("mock", "fake", "synthetic-mock")):
        return "mock"
    if any(w in blob for w in ("smoke", "dryrun", "dry-run", "preflight", "rehearsal",
                               "connectivity", "format-check", "selfcheck", "selftest",
                               "_precheck", "probe", "demo")):
        return "smoke"
    if "ablation" in blob:
        return "ablation"
    if any(w in blob for w in ("eval-only", "evaluation-only", "score-only", "independent")):
        return "eval"
    acts = E.actions_set(facts)
    train_evidence = bool(facts.get("hyper")) or "training.json" in nameset or "history.jsonl" in nameset
    eval_evidence = "evaluation.json" in nameset or "metrics.json" in nameset
    if not train_evidence and eval_evidence:
        return "eval"
    if "rounds.jsonl" in nameset or "sdk-rounds.json" in nameset or "host-state" in rel:
        return "sdk_chain"
    if "state-out" in rel or "events.jsonl" in nameset and "result.json" not in nameset:
        return "sdk_round"
    if train_evidence:
        return "industrial_training"
    if "swanlab" in blob:
        return "swanlab_only"
    return "sdk_chain"


def quality_grade(has_training, has_shas, has_metrics, has_decision, has_hypothesis,
                  has_cost, has_data_rows):
    if has_training and has_shas and has_metrics and has_data_rows and (has_decision or has_hypothesis):
        return "Q3"
    if has_training and has_metrics and (has_data_rows or has_shas):
        return "Q2"
    if has_metrics or has_shas:
        return "Q1"
    return "Q0"


def facts_of(facts, rels):
    merged = E.empty_facts()
    for rel in rels:
        f = facts.get(rel)
        if f:
            E.merge_facts(merged, f)
    return merged


def build_container(shard):
    fam = shard["family"]
    files = shard["files"]
    fdirs = files_by_dir(files)
    facts_all = shard["facts"]
    containers = detect_containers(shard)
    out = []
    for rel_dir in containers:
        cfiles = container_files(rel_dir, fdirs)
        rels = [r for r, _, _ in cfiles]
        nameset = set(shard["sig"].get(rel_dir, []))
        # also treat immediately-listed filenames of the dir
        direct = {r.rsplit("/", 1)[-1].lower() for r, _, _ in fdirs.get(rel_dir, [])}
        nameset |= direct
        facts = facts_of(facts_all, rels)
        # shas that are not sha of a path -> artifact/config identity
        has_training = any(n in nameset for n in ("training.json", "history.jsonl")) or bool(facts["hyper"])
        has_shas = bool(facts["shas"])
        has_metrics = bool(facts["metrics"])
        has_decision = any(n in nameset for n in ("decision.json", "result.json", "completed.json",
                                                  "rounds.jsonl", "verdict.json", "selection.json"))
        has_hypothesis = any(t.get("key") in ("hypothesis", "change_summary") for t in facts["texts"])
        has_cost = bool(facts["cost"])
        rows = [r["value"] for r in facts["rows"]]
        has_data_rows = any(isinstance(v, (int, float)) and v > 0 for v in rows)
        grade = quality_grade(has_training, has_shas, has_metrics, has_decision, has_hypothesis,
                              has_cost, has_data_rows)
        is_copy = E.is_export_copy(rel_dir + "/")
        kind = classify_container_kind(fam, rel_dir, nameset, facts)
        scope = E.scope_from_facts(facts) or "A_SIMULATED"
        round_label, ridx = E.container_round(fam, rel_dir)
        protocol = E.protocol_from_facts(facts, round_label)
        task = E.first_label(facts, {"task", "track"})
        if task not in ("A", "B", "C"):
            task = E.infer_task_from_text(rel_dir, fam) or shard.get("task_hint") or "mixed"
        profile = E.first_label(facts, {"profile"})
        rounds_count = None
        for c in facts["counts"]:
            if c["key"] in ("rounds", "n_events", "round") and isinstance(c["value"], (int, float)):
                rounds_count = int(c["value"]) if c["key"] in ("rounds", "n_events") else rounds_count
        if rounds_count is None:
            rl = facts.get("round_lines") or []
            rounds_count = len(rl) if rl else None
        complete = None
        for a in facts["actions"]:
            if a["key"] == "status" and isinstance(a["value"], str):
                complete = a["value"].upper() in ("COMPLETED", "COMPLETE", "PASS", "SUCCESS", "OK")
                break
        if complete is None:
            for a in facts["actions"]:
                if a["key"] in ("complete", "completed", "finished") and isinstance(a["value"], bool):
                    complete = a["value"]
                    break
        expected = []
        missing = []
        if kind in ("industrial_training", "sdk_round", "sdk_chain", "ablation"):
            expected = ["training.json", "history.jsonl", "result.json", "checkpoint.npz"]
            present = {r.rsplit("/", 1)[-1].lower() for r in rels}
            for name in expected:
                if name not in present:
                    missing.append(name)
        primary_file = None
        for pref in ("result.json", "completed.json", "training.json", "rounds.jsonl",
                     "decision.json", "evaluation.json", "summary.json", "manifest.json"):
            for r, sz, k in cfiles:
                if r.rsplit("/", 1)[-1].lower() == pref:
                    primary_file = r
                    break
            if primary_file:
                break
        src_refs = []
        if primary_file:
            src_refs.append({"path": str(E.EXPERIMENTS_ROOT / fam / primary_file),
                             "note": "primary run record"})
        else:
            for r, sz, k in cfiles[:3]:
                src_refs.append({"path": str(E.EXPERIMENTS_ROOT / fam / r)})
        src_refs, n_invalid = E.existing_refs(
            src_refs, fallback_dir=E.EXPERIMENTS_ROOT / fam / rel_dir)
        INV["n_invalid_refs"] += n_invalid
        INV["n_ref_fallbacks"] += 1 if (n_invalid and src_refs) else 0
        config_snapshot = None
        for r in rels:
            if r.rsplit("/", 1)[-1].lower() in ("frozen-config.json", "config_snapshot.json",
                                               "preregistered.json", "config.json", "protocol.json"):
                config_snapshot = r
                break
        rec = C.record(
            "run_container",
            f"local_fs:run_container:{C.stable_uid(fam, rel_dir)}",
            source_system="local_fs",
            round=round_label, round_index=ridx, task=task,
            source_refs=src_refs, derivation=f"{DERIV}:scan+detect", derived_at=E.now_iso(),
            confidence=1.0 if grade in ("Q3", "Q2") else 0.8,
            container_path=str(E.EXPERIMENTS_ROOT / fam / rel_dir),
            family=fam, container_kind=kind, protocol=protocol, scope=scope, profile=profile,
            rounds_count=rounds_count, files_count=len(cfiles),
            complete_flag=complete,
            config_snapshot_path=str(E.EXPERIMENTS_ROOT / fam / config_snapshot) if config_snapshot else None,
            expected_artifacts=expected, missing_artifacts=missing,
            quality_grade=grade,
            notes=(shard.get("round_note") or "") +
                  ("; export copy (not a unique run)" if is_copy else ""),
            extra={
                "rel_dir": rel_dir,
                "sig_files_at_root": sorted(nameset & (E.SIG_FILES | E.TIER2)),
                "n_all_files_in_subtree": len([1 for r, _, _ in cfiles]),
                "is_export_copy": is_copy,
                "sqlite": shard["sqlite"].get(
                    next((r for r in rels if r.rsplit("/", 1)[-1].lower().endswith(".sqlite")), ""), None),
            },
        )
        out.append(rec)
    return out


# ---------------------------------------------------------------- experiments
def build_experiments(shard, containers):
    fam = shard["family"]
    facts_all = shard["facts"]
    fdirs = files_by_dir(shard["files"])
    units = defaultdict(list)
    for rec in containers:
        if rec["extra"].get("is_export_copy"):
            continue
        rel = rec["extra"]["rel_dir"]
        units[exp_unit(rel)].append(rec)
    out = []
    for unit, crecs in sorted(units.items()):
        crecs.sort(key=lambda r: r["extra"]["rel_dir"])
        all_rels = []
        for r in crecs:
            all_rels.extend(rel for rel, _, _ in container_files(r["extra"]["rel_dir"], fdirs))
        merged = facts_of(facts_all, all_rels)
        first = crecs[0]
        round_label = first["round"]
        protocol = first["protocol"]
        kind = "industrial_training_run"
        if any(r["container_kind"] == "mock" for r in crecs):
            kind = "mock_run"
        elif any(r["container_kind"] == "smoke" for r in crecs):
            kind = "mock_run"
        elif any(r["container_kind"] == "eval" for r in crecs):
            kind = "eval_run"
        elif any(r["container_kind"] in ("industrial_training", "sdk_chain", "sdk_round", "ablation")
                 for r in crecs):
            if merged["rows"] and merged["metrics"]:
                kind = "industrial_training_run"
            elif merged["hyper"]:
                kind = "candidate_experiment"
            else:
                kind = "sdk_round"
        # decision source
        blob = " ".join(r["extra"]["rel_dir"] for r in crecs).lower()
        acts = E.actions_set(merged)
        qwen_hits = [p for p in merged["paths"] if "qwen" in p["value"].lower()]
        runtime = {a["key"]: a["value"] for a in merged["actions"]}
        qwen_involved = bool(qwen_hits) or "qwen" in blob or any(
            "qwen" in (l["value"] or "").lower() for l in merged["labels"])
        decision_source = "none"
        if qwen_involved:
            decision_source = "hybrid" if (runtime or acts) else "qwen"
        elif acts:
            decision_source = "rule"
        if round_label in ("R14",) and "research" in blob:
            decision_source = decision_source if qwen_involved else "rule"
        # scope / data profile
        scope = E.scope_from_facts(merged) or first["scope"] or "A_SIMULATED"
        data_profile = E.first_label(merged, {"profile", "data_profile"}) or first["profile"]
        # rows / shas
        def _row(keys):
            for r in merged["rows"]:
                if r["path"].split(".")[-1].lower() in keys:
                    return int(r["value"]) if isinstance(r["value"], (int, float)) else None
            return None
        def _row(keys, prefer=()):
            hits = []
            for r in merged["rows"]:
                if r["path"].split(".")[-1].lower() in keys:
                    hits.append(r)
            for p in prefer:
                for r in hits:
                    if p in r["path"].lower():
                        return int(r["value"]) if isinstance(r["value"], (int, float)) else None
            return int(hits[0]["value"]) if hits and isinstance(hits[0]["value"], (int, float)) else None
        fit_rows = None
        for k in ("train_rows", "fit_rows", "eligible_rows", "new_fit_rows", "cumulative_fit_rows"):
            v = _row({k})
            if v is not None:
                fit_rows = v
                break
        # "source_checks.train_rows" is the upstream data pool, not the fitted rows: prefer init_fit
        fit_path = next((r["path"] for r in merged["rows"]
                         if r["path"].split(".")[-1].lower() in
                         ("train_rows", "fit_rows", "eligible_rows", "new_fit_rows",
                          "cumulative_fit_rows")), None)
        if fit_rows is None or (fit_path and "source_checks" in fit_path):
            v = _row({"n_samples"}, prefer=("init_fit", "fit", "train"))
            if v is not None:
                fit_rows = v
        validation_rows = None
        for k in ("validation_rows", "valid_rows", "validation_union_to_date"):
            v = _row({k})
            if v is not None:
                validation_rows = v
                break
        if validation_rows is None:
            validation_rows = _row({"n_samples"}, prefer=("aggregation", "last", "verdict"))
        # multi-round chains (rounds.jsonl): fit/validation rows are cumulative -> use final round
        round_lines = merged.get("round_lines") or []
        if round_lines:
            last_rl = round_lines[-1]
            v = last_rl.get("ev.cumulative_fit_rows")
            if isinstance(v, (int, float)) and v > 0:
                fit_rows = int(v)
            v = last_rl.get("ev.validation_union_to_date")
            if not isinstance(v, (int, float)) or v <= 0:
                v = last_rl.get("ev.validation_rows")
            if isinstance(v, (int, float)) and v > 0:
                validation_rows = int(v)
        fit_sha = None
        for s in merged["shas"]:
            if "train" in s["key"] or "fit" in s["key"]:
                fit_sha = s["value"]
                break
        val_sha = None
        for s in merged["shas"]:
            if "valid" in s["key"]:
                val_sha = s["value"]
                break
        protocol_sha = None
        for s in merged["shas"]:
            if "protocol" in s["key"]:
                protocol_sha = s["value"]
                break
        artifact_sha = None
        for s in merged["shas"]:
            if any(k in s["key"] for k in ("checkpoint", "artifact", "selected", "model_sha")):
                artifact_sha = s["value"]
                break
        if artifact_sha is None and merged["shas"]:
            artifact_sha = merged["shas"][0]["value"]
        # metrics: prefer last member (after) then first (before)
        last_facts = facts_of(facts_all, [r for r, _, _ in container_files(crecs[-1]["extra"]["rel_dir"], fdirs)])
        before_facts = facts_of(facts_all, [r for r, _, _ in container_files(crecs[0]["extra"]["rel_dir"], fdirs)])
        metrics = E.metrics_dict(last_facts) or E.metrics_dict(merged)
        metrics_before = E.metrics_dict(before_facts, prefer=("before",))
        # curated result.json summary (per-family schema drift: aggregation/headline/guard_summary)
        summ = {}
        for s in merged.get("result_summary", []) or []:
            if isinstance(s, dict):
                summ.update(s)
        after_sum, before_sum, extra_sum = {}, {}, {}
        SUMMARY_TOKENS = (
            ("macro_f1", "macro_f1"), ("accuracy", "accuracy"), ("rmse", "rmse"),
            ("mae", "mae"), ("overestimate", "overestimate_rate"),
            ("relative_delta", "mean_relative_delta"), ("mean_delta", "mean_delta"),
            ("improved", "n_improved"), ("degraded", "n_degraded"),
        )
        for k, v in summ.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            kl = k.lower()
            norm = None
            for token, name in SUMMARY_TOKENS:
                if token in kl:
                    norm = name
                    break
            if norm is None:
                continue
            if kl.startswith(("e0", "aggregation.e0", "headline.official_static")) or ".e0" in kl:
                before_sum.setdefault(norm, v)
            elif kl.startswith(("e2", "aggregation.e2", "verdict.e2")) or ".e2" in kl:
                after_sum.setdefault(norm, v)
            elif kl.startswith("last"):
                after_sum.setdefault(norm, v)
            else:
                extra_sum.setdefault(norm, v)
        if after_sum:
            metrics = dict(after_sum)
            for k, v in extra_sum.items():
                metrics.setdefault(k, v)
        if before_sum:
            metrics_before = dict(before_sum)
        if round_lines:
            last_rl = round_lines[-1]
            cand_m = {k[len("dec.cand."):]: v for k, v in last_rl.items()
                      if k.startswith("dec.cand.") and isinstance(v, (int, float))}
            parent_m = {k[len("dec.parent."):]: v for k, v in last_rl.items()
                        if k.startswith("dec.parent.") and isinstance(v, (int, float))}
            if cand_m:
                metrics = cand_m
                if parent_m:
                    metrics_before = parent_m
        if not metrics:
            metrics = E.metrics_dict(merged)
        primary_metric = None
        primary_direction = None
        task = first["task"]
        for lbl in merged["labels"]:
            if lbl["key"] == "primary_metric":
                primary_metric = lbl["value"]
        if primary_metric is None:
            if task == "A" or any(k in metrics for k in ("macro_f1", "macro_f1_fixed6")):
                primary_metric = "macro_f1"
            elif any(k in metrics for k in ("rmse", "mae")):
                primary_metric = "rmse"
        if primary_metric:
            primary_direction = "higher" if "f1" in primary_metric or "acc" in primary_metric else "lower"
        promotion = E.promotion_from_actions(acts)
        promotion_basis = "actions" if promotion != "unknown" else "none"
        verdict = summ.get("__verdict")
        if promotion == "unknown" and isinstance(verdict, str):
            vl = verdict.lower()
            if any(w in vl for w in ("improve", "pass", "accept", "promote", "eligible")):
                promotion = "promoted"
                promotion_basis = f"verdict:{verdict}"
            elif any(w in vl for w in ("insufficient", "hold", "wait", "partial")):
                promotion = "held"
                promotion_basis = f"verdict:{verdict}"
            elif any(w in vl for w in ("reject", "fail", "negative")):
                promotion = "rejected"
                promotion_basis = f"verdict:{verdict}"
            elif "stop" in vl:
                promotion = "stopped"
                promotion_basis = f"verdict:{verdict}"
        texts = {t["key"]: t["value"] for t in merged["texts"]}
        outcome = texts.get("change_summary") or texts.get("reason") or texts.get("outcome_summary")
        hypothesis = texts.get("hypothesis")
        risk = None
        for key in ("gate_reason", "reason", "rollback_reason", "failure_reason"):
            v = texts.get(key)
            if v and any(w in v.lower() for w in ("fail", "reject", "risk", "rollback", "gate", "budget")):
                risk = v
                break
        cost = {}
        for c in merged["cost"]:
            cost.setdefault(c["key"], c["value"])
        if "wall_seconds" not in cost:
            for c in merged["cost"]:
                if c["key"] == "training_seconds":
                    cost["wall_seconds"] = c["value"]
                    break
        hyper = {}
        for h in merged["hyper"]:
            hyper.setdefault(h["key"], h["value"])
        architecture = {k: hyper.pop(k) for k in ("input_features", "parameter_count",
                                                  "hidden", "layers", "dropout") if k in hyper}
        model_family = E.first_label(merged, {"model", "model_family", "schema"})
        # evidence flags
        real_training = bool(
            (fit_rows or 0) > 0 and metrics and kind == "industrial_training_run"
            and not any(w in blob for w in ("mock", "smoke", "dryrun", "preflight",
                                            "rehearsal", "connectivity")))
        evidence_flags = {
            "has_fit_rows": fit_rows is not None and (fit_rows or 0) > 0,
            "has_fit_sha": bool(fit_sha),
            "has_training_artifact": bool(artifact_sha),
            "has_training_record": any("training" in r["extra"]["rel_dir"] or "result" in r["extra"]["rel_dir"] for r in crecs) or bool(merged["hyper"]),
            "has_industrial_metrics": bool(metrics),
            "is_mock_marker": any(w in blob for w in ("mock", "fake")),
            "is_smoke_marker": any(w in blob for w in ("smoke", "dryrun", "dry-run",
                                                       "preflight", "rehearsal", "connectivity",
                                                       "selftest", "format-check")),
            "evidence_class": scope,
            "real_industrial_training": real_training,
        }
        grade = crecs[0]["quality_grade"]
        for r in crecs:
            order = {"Q3": 3, "Q2": 2, "Q1": 1, "Q0": 0}
            if order.get(r["quality_grade"], 0) > order.get(grade, 0):
                grade = r["quality_grade"]
        recoverability = "full" if grade in ("Q3", "Q2") else ("partial" if grade == "Q1" else "stub")
        src_refs = []
        for r in crecs[:4]:
            src_refs.extend(r["source_refs"][:1])
        src_refs, n_invalid = E.existing_refs(
            src_refs, fallback_dir=E.EXPERIMENTS_ROOT / fam / unit)
        INV["n_invalid_refs"] += n_invalid
        INV["n_ref_fallbacks"] += 1 if (n_invalid and src_refs) else 0
        if not src_refs:
            INV["n_records_no_refs"] += 1
        member_uids = [r["record_id"] for r in crecs]
        run_rounds = sum((r["rounds_count"] or 1) for r in crecs) if all(
            r["rounds_count"] is not None for r in crecs) else max(
            1, sum((r["rounds_count"] or 1) for r in crecs))
        rec = C.record(
            "experiment",
            f"local_fs:experiment:{C.stable_uid(fam, unit)}",
            source_system="local_fs",
            round=round_label, round_index=first["round_index"], task=task,
            source_refs=src_refs, derivation=f"{DERIV}:experiments", derived_at=E.now_iso(),
            confidence=0.9 if grade in ("Q3", "Q2") else 0.7,
            experiment_uid=f"exp:{fam}:{C.stable_uid(unit)}",
            parent_uids=[],
            phase=("ablation" if "ablation" in blob else
                   "evaluation" if kind == "eval_run" else
                   "mock" if kind == "mock_run" else "training"),
            experiment_kind=kind,
            decision_source=decision_source,
            scope=scope,
            protocol=protocol,
            data_profile=data_profile,
            model_family=model_family,
            architecture=architecture or None,
            hyperparams=hyper or None,
            hypothesis=hypothesis,
            expected_gain=None,
            fit_rows=fit_rows,
            validation_rows=validation_rows,
            fit_sha256=fit_sha,
            validation_sha256=val_sha,
            protocol_sha256=protocol_sha,
            metrics=metrics or None,
            primary_metric=primary_metric,
            metric_direction=primary_direction,
            promotion_result=promotion,
            outcome_summary=(outcome[:400] if outcome else None),
            risk_notes=(risk[:300] if risk else None),
            cost=cost or None,
            qwen_involved=qwen_involved,
            qwen_call_ids=[],
            artifact_sha256=artifact_sha,
            recoverability=recoverability,
            quality_grade=grade,
            tags=[fam] + ([kind] if kind else []) + (["export_copy"] if first["extra"].get("is_export_copy") else []),
            extra={
                "unit_rel": unit,
                "container_record_ids": member_uids,
                "container_kinds": [r["container_kind"] for r in crecs],
                "rounds_count": run_rounds,
                "metrics_before": metrics_before or None,
                "evidence_flags": evidence_flags,
                "round_note": shard.get("round_note"),
                "profile": data_profile,
                "verdict": verdict if isinstance(verdict, str) else None,
                "promotion_basis": promotion_basis,
                "result_summary": {k: v for k, v in summ.items() if not k.startswith("__")} or None,
            },
        )
        out.append(rec)
    return out


# ---------------------------------------------------------------- steps
STEP_FAMILY_PRIORITY = [
    "r4-20261118", "llm-harness-ablation", "r15-multitask-autonomy", "r16-trial2-root-cause",
    "r17-performance-efficiency", "r18-multimodel-autotrain", "r19-a-simulated",
    "r20-formal-dry-run", "r22-receipt-safe", "r23-formal", "r24-phase2-20261123",
    "r2-20261118", "r2b-20261118", "r3-20261118", "r5-batch9-incremental",
    "bc-paired-20261118", "bc-targeted-20261118", "next-stage-20261118-reviewed",
    "d1-dn", "d1-mlp-e0e2", "d2-unified", "d3-closedloop", "d4-stream", "d5-final",
]


def _step_from_decision(rel, facts, exp_uid, round_label, protocol):
    acts = E.actions_set(facts)
    texts = {t["key"]: t["value"] for t in facts["texts"]}
    labels = {l["key"]: l["value"] for l in facts["labels"]}
    action = acts.get("action") or acts.get("decision") or acts.get("training_action")
    promoted = None
    if isinstance(acts.get("promoted"), bool):
        promoted = acts["promoted"]
    elif isinstance(action, str):
        low = action.lower()
        if any(w in low for w in ("promote", "improve", "accept", "adopt")):
            promoted = True
        elif any(w in low for w in ("reject", "keep", "wait", "hold", "rollback")):
            promoted = False
    step_kind = "decision"
    if action and any(w in str(action).lower() for w in ("rollback", "revert")):
        step_kind = "rollback"
    if action and any(w in str(action).lower() for w in ("stop", "halt", "terminate")):
        step_kind = "stop"
    decided_by = "rule"
    blob = json.dumps(facts, ensure_ascii=False)[:4000].lower()
    if "qwen" in blob or "gateway" in blob or "model_call_id" in blob:
        decided_by = "qwen" if "qwen" in blob else "hybrid"
    if "frozen" in blob or labels.get("authority") == "Q27":
        decided_by = "frozen" if decided_by == "rule" and "frozen" in blob else decided_by
    before = {}
    after = {}
    for m in facts["metrics"]:
        p = m["path"].lower()
        if "parent" in p or "before" in p:
            before.setdefault(m["key"], m["value"])
        elif "candidate" in p or "after" in p:
            after.setdefault(m["key"], m["value"])
    cost = {c["key"]: c["value"] for c in facts["cost"]}
    gate = {}
    for a in facts["actions"]:
        k = a["key"]
        if k in ("deterministic_guard_passed", "eligible", "eligible_flag", "gate_ok",
                 "checks_pass", "promoted"):
            gate[k] = a["value"]
    for ch in facts["checks"][:3]:
        gate[f"checks:{ch['path']}"] = {"n": ch["n"], "n_true": ch["n_true"]}
    reason = (texts.get("reason") or texts.get("gate_reason") or texts.get("failure_reason"))
    ts = None
    for l in facts["labels"]:
        if l["key"] == "at":
            ts = l["value"]
    round_val = None
    for c in facts["counts"]:
        if c["key"] in ("round", "rounds") and isinstance(c["value"], (int, float)):
            round_val = int(c["value"])
            break
    return {
        "exp_rel": rel,
        "step_kind": step_kind,
        "decided_by": decided_by,
        "action": action if isinstance(action, (str, int, float, bool)) else None,
        "input_state": {},
        "metrics_before": before or None,
        "metrics_after": after or None,
        "gate": gate or None,
        "promoted": promoted,
        "reason": reason[:300] if isinstance(reason, str) else None,
        "cost": cost or None,
        "timestamp": ts,
        "round_rel": labels.get("round") or labels.get("experiment"),
        "source_file": rel,
        "step_index_raw": round_val,
        "protocol": protocol,
        "round": round_label,
    }


def _sdk_rounds_steps(fam, shard, exp_by_unit, round_label, protocol):
    """Steps from sdk-rounds.json fixture records (tasks.<t>.rounds[])."""
    out = []
    for rel, size, kind in shard["files"]:
        name = rel.rsplit("/", 1)[-1].lower()
        if name != "sdk-rounds.json" or size > 4_000_000:
            continue
        p = E.EXPERIMENTS_ROOT / fam / rel
        obj, err = E.read_json_capped(p, cap=4_000_000)
        if not isinstance(obj, dict):
            continue
        rel_dir = rel.rsplit("/", 1)[0] if "/" in rel else "."
        unit = exp_unit(rel_dir)
        exp = exp_by_unit.get(unit)
        if exp is None:
            parts = rel_dir.split("/")
            for i in range(len(parts) - 1, -1, -1):
                cand = "/".join(parts[:i]) if i else "."
                if cand in exp_by_unit:
                    exp = exp_by_unit[cand]
                    break
        exp_uid = exp["experiment_uid"] if exp else None
        tasks = obj.get("tasks") or {}
        idx = 0
        for tname, tdata in list(tasks.items())[:12]:
            rounds = (tdata or {}).get("rounds") if isinstance(tdata, dict) else None
            if not isinstance(rounds, list):
                continue
            for r in rounds[:20]:
                if not isinstance(r, dict):
                    continue
                idx += 1
                proj = r.get("projection") or {}
                parent = r.get("local_public_parent") or {}
                cand = r.get("local_public_candidate") or {}
                dec = r.get("decision") or r.get("parsed_action") or r.get("recommendation")
                promoted = None
                if isinstance(dec, str):
                    dl = dec.lower()
                    if any(w in dl for w in ("promote", "improve", "accept")):
                        promoted = True
                    elif any(w in dl for w in ("reject", "rollback", "keep", "wait", "hold")):
                        promoted = False
                rl = r.get("regression_layer_risk")
                gate = {}
                if isinstance(rl, dict):
                    gate["regression_layer_decision"] = rl.get("decision")
                if isinstance(r.get("deterministic_guard_passed"), bool):
                    gate["deterministic_guard_passed"] = r["deterministic_guard_passed"]
                step_kind = "decision"
                ts = r.get("training_steps")
                if isinstance(ts, dict) and ts.get("applied"):
                    step_kind = "training"
                if isinstance(dec, str) and "rollback" in dec.lower():
                    step_kind = "rollback"
                out.append({
                    "family": fam, "unit": unit, "exp_uid": exp_uid,
                    "round_label": round_label, "protocol": protocol,
                    "step_index": r.get("round") if isinstance(r.get("round"), int) else idx,
                    "step_kind": step_kind,
                    "decided_by": "qwen" if r.get("model_call_id") else "rule",
                    "input_state": {"dataset": r.get("dataset"),
                                    "history_records_read": r.get("history_records_read"),
                                    "parent_artifact_id": r.get("parent_artifact_id"),
                                    "parent_checkpoint_sha256": r.get("parent_checkpoint_sha256"),
                                    "fit_sha256": proj.get("train_sha256"),
                                    "validation_sha256": proj.get("validation_sha256"),
                                    "validation_rows": proj.get("validation_rows"),
                                    "stage_id": proj.get("stage_id")},
                    "action": {"decision": dec if isinstance(dec, str) else None,
                               "selected_artifact_id": r.get("selected_artifact_id"),
                               "effective_artifact_id": r.get("effective_artifact_id"),
                               "training_recipe": (r.get("training_recipe") or {}).get("recipe_id")
                               if isinstance(r.get("training_recipe"), dict) else None},
                    "metrics_before": {k: v for k, v in parent.items()
                                       if isinstance(v, (int, float))} or None,
                    "metrics_after": {k: v for k, v in cand.items()
                                      if isinstance(v, (int, float))} or None,
                    "gate": gate or None,
                    "promoted": promoted,
                    "reason": (r.get("reason") or r.get("candidate_guard_reason") or
                               (rl.get("decision_reason") if isinstance(rl, dict) else None)),
                    "cost": {"wall_seconds": r.get("wall_seconds")}
                            if isinstance(r.get("wall_seconds"), (int, float)) else None,
                    "timestamp": None,
                    "src": rel,
                })
    return out


STEP_PATH_PATTERNS = (
    (re.compile(r"/round-(\d{1,2})(?:/|$)"), 0),
    (re.compile(r"/event-(\d{1,2})(?:/|$)"), 0),
    (re.compile(r"/iteration-(\d{1,2})(?:/|$)"), 0),
    (re.compile(r"/(\d{1,2})-(\d{1,2})/state-out/"), 1),
    (re.compile(r"/r(\d{1,2})(?:/|$)"), 0),
    (re.compile(r"-r(\d{1,2})(?:/|\.|$)"), 0),
)


def _step_index_from_path(src):
    p = str(src or "").replace("\\", "/").lower()
    for pat, group in STEP_PATH_PATTERNS:
        m = pat.search(p)
        if m:
            try:
                return int(m.group(group))
            except (ValueError, IndexError):
                continue
    return None


def assign_step_indices(steps):
    """Fill step_index: explicit round > path-derived round > ordinal within experiment unit."""
    groups = defaultdict(list)
    for st in steps:
        groups[(st.get("family"), st.get("unit") or st.get("src"))].append(st)
    for key, sts in groups.items():
        sts.sort(key=lambda s: str(s.get("src", "")))
        explicit = [s["step_index"] for s in sts
                    if isinstance(s.get("step_index"), (int, float))]
        nxt = int(max(explicit)) + 1 if explicit else 1
        for st in sts:
            if isinstance(st.get("step_index"), (int, float)):
                continue
            pi = _step_index_from_path(st.get("src"))
            if pi is not None:
                st["step_index"] = pi
            else:
                st["step_index"] = nxt
                nxt += 1
    return steps


def build_steps(shard, experiments, per_exp_cap=80):
    fam = shard["family"]
    facts_all = shard["facts"]
    sig = shard["sig"]
    round_label = shard["round"]
    protocol = shard["protocol"]
    exp_by_unit = {}
    for exp in experiments:
        exp_by_unit[exp["extra"]["unit_rel"]] = exp
    steps = []
    steps.extend(_sdk_rounds_steps(fam, shard, exp_by_unit, round_label, protocol))
    # map each signature dir to an experiment unit
    for rel_dir in sorted(sig):
        names = set(sig[rel_dir])
        unit = exp_unit(rel_dir)
        exp = exp_by_unit.get(unit)
        if exp is None:
            # try ancestors
            parts = rel_dir.split("/")
            for i in range(len(parts) - 1, -1, -1):
                cand = "/".join(parts[:i]) if i else "."
                if cand in exp_by_unit:
                    exp = exp_by_unit[cand]
                    break
        exp_uid = exp["experiment_uid"] if exp else None
        # rounds.jsonl -> one step per round line
        rounds_rel = rel_dir + "/rounds.jsonl" if rel_dir != "." else "rounds.jsonl"
        rf = facts_all.get(rounds_rel)
        if rf and rf.get("round_lines"):
            for i, line in enumerate(rf["round_lines"]):
                if len(steps) > 0 and i > per_exp_cap:
                    break
                idx = line.get("round") if isinstance(line.get("round"), (int, float)) else i + 1
                fin_action = line.get("fin.training_action")
                promoted = None
                if line.get("fin.promoted") is True:
                    promoted = True
                step_kind = "training" if line.get("ev.new_fit_rows") else "decision"
                if fin_action and "WAIT" in str(fin_action):
                    step_kind = "decision"
                steps.append({
                    "family": fam, "unit": unit, "exp_uid": exp_uid,
                    "round_label": round_label, "protocol": protocol,
                    "step_index": idx, "step_kind": step_kind,
                    "decided_by": "rule",
                    "input_state": {k: v for k, v in line.items() if k.startswith("ev.")},
                    "action": {"training_action": fin_action,
                               "selection_action": line.get("fin.selection_action"),
                               "selected_artifact_id": line.get("fin.selected_artifact_id")},
                    "metrics_before": None, "metrics_after": None, "gate": None,
                    "promoted": promoted,
                    "reason": (line.get("fin.change_summary") or line.get("fin.reason") or "")[:300] or None,
                    "cost": None, "timestamp": None,
                    "src": rounds_rel,
                })
        # decision / training / evaluation single files
        for fname, skind in (("decision.json", "decision"), ("training.json", "training"),
                             ("evaluation.json", "evaluation"), ("completed.json", "promotion"),
                             ("verdict.json", "promotion"), ("selection.json", "promotion"),
                             ("gate.json", "promotion"), ("gate_results.json", "promotion")):
            rel = rel_dir + "/" + fname if rel_dir != "." else fname
            f = facts_all.get(rel)
            if not f:
                continue
            sd = _step_from_decision(rel, f, exp_uid, round_label, protocol)
            sd["family"] = fam
            sd["unit"] = unit
            sd["exp_uid"] = exp_uid
            sd["round_label"] = round_label
            sd["step_index"] = sd.pop("step_index_raw", None)
            sd["step_kind"] = skind if skind != "decision" or sd["step_kind"] == "decision" else sd["step_kind"]
            if fname == "completed.json":
                sd["step_kind"] = "promotion"
            sd["src"] = rel
            steps.append(sd)
    # de-dup + cap + assign uids
    out = []
    seen = set()
    for st in steps:
        key = (st.get("family"), st.get("src"), st.get("step_index"),
               json.dumps(st.get("action"), ensure_ascii=False, sort_keys=True)[:200])
        if key in seen:
            continue
        seen.add(key)
        out.append(st)
    return out[:6000]


# ---------------------------------------------------------------- candidates
def build_candidates(shard, experiments):
    fam = shard["family"]
    facts_all = shard["facts"]
    sig = shard["sig"]
    round_label = shard["round"]
    protocol = shard["protocol"]
    exp_by_unit = {e["extra"]["unit_rel"]: e for e in experiments}
    out = []
    # 1) arms from result.json facts
    for rel, f in sorted(facts_all.items()):
        if not f.get("arms"):
            continue
        unit = exp_unit(rel.rsplit("/", 1)[0] if "/" in rel else ".")
        exp = exp_by_unit.get(unit)
        for i, arm in enumerate(f["arms"][:40]):
            out.append({
                "family": fam, "unit": unit, "exp_uid": exp["experiment_uid"] if exp else None,
                "round": round_label, "protocol": protocol, "index": i,
                "candidate_uid_raw": arm.get("arm_id"),
                "config": {"arm_id": arm.get("arm_id"), "source": rel},
                "artifact_sha256": arm.get("sha256"),
                "artifact_path": arm.get("artifact_path"),
                "metrics": arm.get("metrics") or {}, "eligible": None, "promoted": None,
                "gate_reason": None,
                "cost": {}, "src": rel,
            })
    # 2) candidate json files
    for rel, f in sorted(facts_all.items()):
        items = f.get("cand_items")
        if not items:
            continue
        unit = exp_unit(rel.rsplit("/", 1)[0] if "/" in rel else ".")
        exp = exp_by_unit.get(unit)
        for i, it in enumerate(items[:60]):
            out.append({
                "family": fam, "unit": unit, "exp_uid": exp["experiment_uid"] if exp else None,
                "round": round_label, "protocol": protocol, "index": i,
                "candidate_uid_raw": it.get("id"),
                "config": {"keys": it.get("keys") or [], "source": rel},
                "artifact_sha256": it.get("sha256"),
                "artifact_path": None,
                "metrics": it.get("metrics") or {},
                "eligible": it.get("eligible"),
                "promoted": it.get("promoted"),
                "gate_reason": None, "cost": {}, "src": rel,
            })
    # 3) seal-* / freeze-* metadata (candidate identity evidence)
    for rel, f in sorted(facts_all.items()):
        name = rel.rsplit("/", 1)[-1].lower()
        if not (name.startswith("seal-") and name.endswith(".json")):
            continue
        unit = exp_unit(rel.rsplit("/", 1)[0] if "/" in rel else ".")
        exp = exp_by_unit.get(unit)
        sha = next((s["value"] for s in f["shas"]), None)
        if not sha:
            continue
        out.append({
            "family": fam, "unit": unit, "exp_uid": exp["experiment_uid"] if exp else None,
            "round": round_label, "protocol": protocol, "index": 0,
            "candidate_uid_raw": name[:-5],
            "config": {"source": rel},
            "artifact_sha256": sha,
            "artifact_path": None, "metrics": {}, "eligible": None, "promoted": None,
            "gate_reason": None, "cost": {}, "src": rel,
        })
    # de-dup by (unit, sha/candidate name)
    seen = set()
    final = []
    for c in out:
        key = (c["unit"], c["candidate_uid_raw"], c["artifact_sha256"])
        if key in seen:
            continue
        seen.add(key)
        final.append(c)
    return final[:12000]


# ---------------------------------------------------------------- writers
def write_stage1(only_families=None, force=False, rescan=None):
    fams = list_families()
    if only_families:
        fams = [f for f in fams if f.name in only_families]
    rescan_set = set(rescan or [])
    shards = []
    for i, fam in enumerate(fams, 1):
        do_force = force or (fam.name in rescan_set)
        shard = scan_family(fam, force=do_force)
        shards.append(shard)
        print(f"[{i}/{len(fams)}] scanned {fam.name} "
              f"({'rescan' if do_force else 'cache'}): files={shard['n_files']} "
              f"facts={len(shard['facts'])} md={len(shard['mds'])}", flush=True)
    all_containers, all_exps = [], []
    steps_by_fam = {}
    all_cands = []
    fam_order = {f.name: i for i, f in enumerate(fams)}
    for shard in shards:
        containers = build_container(shard)
        exps = build_experiments(shard, containers)
        all_containers.extend(containers)
        all_exps.extend(exps)
        steps_by_fam[shard["family"]] = build_steps(shard, exps)
        all_cands.extend(build_candidates(shard, exps))
    # steps: priority families first then cap; fill missing step_index
    for fam_key in list(steps_by_fam):
        steps_by_fam[fam_key] = assign_step_indices(steps_by_fam[fam_key])
    prio = {name: i for i, name in enumerate(STEP_FAMILY_PRIORITY)}
    ordered = sorted(steps_by_fam.items(), key=lambda kv: (prio.get(kv[0], 999), kv[0]))
    steps = []
    for fam, sts in ordered:
        for s in sts:
            if len(steps) >= 22000:
                break
            expire = next((x for x in all_exps if x["experiment_uid"] == s.get("exp_uid")), None)
            exp_uid = s.get("exp_uid")
            srefs, n_inv = E.existing_refs(
                [{"path": str(E.EXPERIMENTS_ROOT / fam / s["src"])}],
                fallback_dir=E.EXPERIMENTS_ROOT / fam)
            INV["n_invalid_refs"] += n_inv
            if not srefs:
                INV["n_records_no_refs"] += 1
            rec = C.record(
                "step",
                f"local_fs:step:{C.stable_uid(fam, s.get('src'), s.get('step_index'), s.get('step_kind'), s.get('action'))}",
                source_system="local_fs",
                round=s.get("round_label"), round_index=E.round_index(s.get("round_label")),
                task=(expire["task"] if expire else None)
                     or E.infer_task_from_text(s.get("unit", ""), fam) or "mixed",
                source_refs=srefs,
                derivation=f"{DERIV}:steps", derived_at=E.now_iso(),
                confidence=0.85,
                step_uid=f"step:{C.stable_uid(fam, s.get('src'), s.get('step_index'), s.get('step_kind'))}",
                experiment_uid=exp_uid,
                step_index=s.get("step_index"),
                step_kind=s.get("step_kind"),
                decided_by=s.get("decided_by"),
                input_state=s.get("input_state") or {},
                action=s.get("action"),
                metrics_before=s.get("metrics_before"),
                metrics_after=s.get("metrics_after"),
                gate=s.get("gate"),
                promoted=s.get("promoted"),
                reason=s.get("reason"),
                cost=s.get("cost"),
                timestamp=s.get("timestamp"),
                extra={"family": fam, "unit_rel": s.get("unit"), "protocol": s.get("protocol"),
                       "source_file": s.get("src")},
            )
            steps.append(rec)
        if len(steps) >= 22000:
            break
    exp_task_by_uid = {e["experiment_uid"]: e["task"] for e in all_exps}
    for rec in steps:
        if rec.get("task") in (None, "mixed"):
            t = exp_task_by_uid.get(rec.get("experiment_uid"))
            if t:
                rec["task"] = t
    cand_recs = []
    for c in all_cands:
        exp_uid = c.get("exp_uid")
        cref, n_inv = E.existing_refs(
            [{"path": str(E.EXPERIMENTS_ROOT / c["family"] / c["src"])}],
            fallback_dir=E.EXPERIMENTS_ROOT / c["family"])
        INV["n_invalid_refs"] += n_inv
        if not cref:
            INV["n_records_no_refs"] += 1
        cand_recs.append(C.record(
            "candidate",
            f"local_fs:candidate:{C.stable_uid(c['family'], c['src'], c['candidate_uid_raw'], c['artifact_sha256'])}",
            source_system="local_fs", round=c.get("round"),
            round_index=E.round_index(c.get("round")),
            task=E.infer_task_from_text(c.get("unit", ""), c["family"]),
            source_refs=cref,
            derivation=f"{DERIV}:candidates", derived_at=E.now_iso(), confidence=0.8,
            candidate_uid=f"cand:{c['family']}:{C.stable_uid(c['unit'], c['candidate_uid_raw'], c['artifact_sha256'])}",
            experiment_uid=exp_uid,
            candidate_index=c.get("index"),
            config=c.get("config") or {},
            artifact_sha256=c.get("artifact_sha256"),
            fit_sha256=None,
            metrics=c.get("metrics") or {},
            eligible=c.get("eligible"),
            promoted=c.get("promoted"),
            gate_reason=c.get("gate_reason"),
            cost=c.get("cost") or {},
            extra={"family": c["family"], "unit_rel": c["unit"], "src": c["src"],
                   "artifact_path": c.get("artifact_path"), "protocol": c.get("protocol")},
        ))
    n1 = E.dump_jsonl(OUT / "run_containers.jsonl", all_containers)
    n2 = E.dump_jsonl(OUT / "experiments.jsonl", all_exps)
    n3 = E.dump_jsonl(OUT / "steps.jsonl", steps)
    n4 = E.dump_jsonl(OUT / "candidates.jsonl", cand_recs)
    stats = {
        "generated_at": E.now_iso(),
        "n_families": len(shards),
        "n_run_containers": n1,
        "n_experiments": n2,
        "n_steps": n3,
        "n_candidates": n4,
        "n_real_industrial_training": sum(
            1 for e in all_exps
            if (e.get("extra") or {}).get("evidence_flags", {}).get("real_industrial_training")),
        "n_industrial_training_run": sum(1 for e in all_exps if e["experiment_kind"] == "industrial_training_run"),
        "by_kind": dict(Counter(e["experiment_kind"] for e in all_exps)),
        "by_quality": dict(Counter(e["quality_grade"] for e in all_exps)),
        "by_protocol": dict(Counter(e["protocol"] for e in all_exps)),
        "by_round": dict(Counter(str(e["round"]) for e in all_exps)),
        "by_container_kind": dict(Counter(c["container_kind"] for c in all_containers)),
        "by_task": dict(Counter(str(e["task"]) for e in all_exps)),
        "path_validation": dict(INV),
        "families": {
            s["family"]: {"n_files": s["n_files"], "bytes": s["bytes"],
                          "n_facts": len(s["facts"]), "n_md": len(s["mds"]),
                          "round": s["round"], "n_sqlite": s["n_sqlite"]}
            for s in shards},
    }
    E.write_json(CACHE / "stage1_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:4000])
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rescan all family shards")
    ap.add_argument("--families", nargs="*", help="only these family names")
    ap.add_argument("--rescan", nargs="*", help="force rescan only these families, cache others")
    ap.add_argument("--list-families", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.list_families:
        for f in list_families():
            print(f.name)
        return 0
    write_stage1(only_families=args.families, force=args.force, rescan=args.rescan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
