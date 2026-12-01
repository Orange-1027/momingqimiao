"""Rebuild R32-P1 evidence from frozen P0 indexes and referenced receipts."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

TASKS = ("A", "B", "C")
PROTOCOL = "8156c71a36c6582cd5e03da5bfd2623e6113ac63043606cf17aa121f2e778857"
METRICS = {"A": "macro_f1_fixed6", "B": "rmse", "C": "rmse"}
BLOCKED = {"terminal", "locked_terminal", "locked_final", "final_score_only"}
MODERN = ("r31-p2", "r31-p3", "r31-p4")


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def get_hash(value):
    return str(value or "").strip().lower().removeprefix("sha256:")


def real_hash(value):
    return bool(re.fullmatch(r"[a-f0-9]{64}", value or ""))


def write(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")


def one(con, sql):
    return con.execute(sql).fetchone()[0]


def indexed(con, historical, pattern):
    sql = """SELECT DISTINCT path FROM sources
             WHERE root='engine_outputs' AND lower(replace(path,char(92),'/')) LIKE ?
             ORDER BY path"""
    for (raw,) in con.execute(sql, (pattern,)):
        path = Path(raw.replace("\\", "/"))
        pieces = tuple(part.lower() for part in path.parts)
        if "experiments" not in pieces:
            continue
        relative = Path(*path.parts[pieces.index("experiments") + 1:])
        if set(part.lower() for part in relative.parts) & BLOCKED:
            continue
        yield relative.as_posix(), historical / relative


def numeric(row, key):
    value = row.get(key)
    return value if type(value) in (int, float) and math.isfinite(value) else None


def fit_key(row):
    return (
        str(row.get("profile") or row.get("task") or "?"),
        get_hash(row.get("train_sha256") or row.get("fit_sha256")),
        get_hash(row.get("validation_sha256")),
        get_hash(row.get("parent_checkpoint_sha256")),
        get_hash(row.get("checkpoint_sha256")),
        row.get("learning_rate"), row.get("final_steps") or row.get("steps"),
        row.get("final_epochs") or row.get("epochs"),
    )


def event_config(row):
    recipe = (row.get("training_recipe") or {}).get("identity") or {}
    sampler = row.get("sampling") or {}
    config = row.get("configuration") or {}
    return {key: value for key, value in {
        "hidden": config.get("hidden"), "activation": config.get("activation"), "optimizer": config.get("optimizer"),
        "input_features": row.get("input_features"), "seed": row.get("seed"), "batch_size": row.get("batch_size"),
        "learning_rate": row.get("learning_rate"), "requested_epochs": config.get("requested_epochs"),
        "recipe": recipe.get("recipe_id"), "recipe_mechanisms": recipe.get("mechanisms"),
        "sampling": sampler.get("mode"), "overestimate_weight": row.get("overestimate_weight"),
    }.items() if value is not None}


def event_records(con, historical):
    stats, groups = Counter(), defaultdict(list)
    for ref, path in indexed(con, historical, "%/training.json"):
        if not ref.endswith("/training.json"):
            continue
        stats["indexed_receipts"] += 1
        try:
            payload = path.read_bytes()
            row = json.loads(payload)
        except (OSError, ValueError):
            stats["receipt_unavailable"] += 1
            continue
        if not isinstance(row, dict):
            stats["receipt_bad_type"] += 1
            continue
        key = fit_key(row)
        if (not (key[4] or key[1]) or not row.get("train_rows")
                or not (key[4] or (numeric(row, "final_steps") or numeric(row, "steps") or 0) > 0
                        or (numeric(row, "training_seconds") or 0) > 0)):
            stats["no_fit_evidence"] += 1
            continue
        groups[key].append((ref, path, sha(payload), row))
    events = []
    for key, copies in sorted(groups.items(), key=lambda pair: canonical(pair[0])):
        task, fit, val, parent, checkpoint, lr, steps, epochs = key
        ref, path, file_sha, row = copies[0]
        artifact = None
        for other_ref, other_path, other_sha, other in copies:
            artifact_path = other_path.with_name("checkpoint.npz")
            if real_hash(checkpoint) and artifact_path.is_file() and digest(artifact_path) == checkpoint:
                artifact = str(Path(other_ref).with_name("checkpoint.npz")).replace("\\", "/")
                ref, path, file_sha, row = other_ref, other_path, other_sha, other
                break
        before, after = (row.get(f"validation_{when}") or {} for when in ("before", "after"))
        configs = {canonical(event_config(other)) for _, _, _, other in copies}
        outcomes = {canonical([other.get("validation_before"), other.get("validation_after")])
                    for _, _, _, other in copies}
        events.append({"event_id": "event:" + sha(canonical(key).encode())[:24], "task": task,
                       "fit_sha": fit or None, "validation_sha": val or None, "parent_sha": parent or None,
                       "checkpoint_sha": checkpoint or None, "lr": lr, "steps": steps, "epochs": epochs,
                       "train_rows": row["train_rows"], "validation_rows": row.get("validation_rows"),
                       "before": before, "candidate": after, "configuration": event_config(row),
                       "measurement_stage": "trainer_checkpoint_only", "artifact_verified_ref": artifact,
                       "source": ref, "source_sha256": file_sha, "source_count": len(copies),
                       "source_families": sorted({r.split("/")[0] for r, *_ in copies}),
                       "config_variants": len(configs), "metric_variants": len(outcomes),
                       "format": row.get("format"), "seconds": numeric(row, "training_seconds")})
    return events, stats


def round_records(con, historical, frozen):
    records = {}
    for ref, path in indexed(con, historical, "%/round-__.json"):
        if not ref.startswith(MODERN):
            continue
        try:
            row = load(path)
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        proof = row.get("projection") or {}
        task = row.get("task") or ("A" if ref.startswith(("r31-p2", "r31-p3")) else None)
        number = row.get("round")
        if (task not in TASKS or type(number) is not int or not 1 <= number <= 10
                or proof.get("protocol_sha256") != PROTOCOL or proof.get("terminal_rows_exposed_to_harness") != 0
                or proof.get("scope") != "A_SIMULATED" or proof.get("profile") != "high_utilization"):
            continue
        expected = frozen[task]["profiles"]["high_utilization"]["rounds"][number - 1]
        if any(proof.get(key) != expected[key] for key in ("fit_id_sha256", "valid_id_sha256",
                                                          "validation_groups", "validation_rows")):
            continue
        parent = get_hash(row.get("parent_sha256") or row.get("parent_checkpoint_sha256"))
        if real_hash(parent):
            records[source_ref(ref)] = (row, proof, task, parent, digest(path))
    return records


def source_ref(path):
    name = str(path or "").replace("\\", "/").lower()
    return name.split("/experiments/", 1)[-1]


def indexed_calls(con, historical, rounds):
    claims, strong = defaultdict(list), []
    for ref, (row, proof, task, parent, record_sha) in rounds.items():
        for call in row.get("calls", []):
            key = (call.get("messages_sha256"), call.get("text_sha256"), call.get("label"), call.get("at"))
            if all(key) and call.get("evidence_class") == "REAL_GATEWAY":
                claims[key].append((ref, task, parent, record_sha))
    skips = Counter()
    for uid, request, req_sha, resp_sha, extra in con.execute(
            """SELECT call_uid, request_path, request_sha256, response_sha256, extra_json FROM qwen_calls
               WHERE endpoint_kind='gateway' AND round LIKE 'R31%' ORDER BY call_uid"""):
        meta = json.loads(extra or "{}")
        links = claims.get((req_sha, resp_sha, meta.get("label"), meta.get("at")), [])
        if len(links) != 1 or not request or not real_hash(req_sha or "") or not real_hash(resp_sha or ""):
            skips["round_identity_unknown_or_ambiguous"] += 1
            continue
        raw_ref = source_ref(request)
        if not raw_ref.startswith(MODERN + ("r31-p12",)):
            skips["raw_receipt_outside_scope"] += 1
            continue
        actual_ref = re.split(r"[/\\]experiments[/\\]", request, maxsplit=1, flags=re.IGNORECASE)[-1]
        path = historical / Path(actual_ref.replace("\\", "/"))
        try:
            raw = load(path)
        except (OSError, ValueError):
            skips["raw_receipt_unavailable"] += 1
            continue
        text = (raw.get("gateway_result") or {}).get("text") or ""
        if sha(canonical(raw.get("messages")).encode()) != req_sha or sha(text.encode()) != resp_sha:
            skips["receipt_digest_mismatch"] += 1
            continue
        ref, task, parent, record_sha = links[0]
        row = rounds[ref][0]
        strong.append({"call_uid": uid, "source": raw_ref, "round_ref": ref, "round_sha256": record_sha,
                       "task": task, "parent_sha": parent, "request_sha": req_sha, "response_sha": resp_sha,
                       "candidate_id": row.get("candidate_artifact_id"), "selected_id": row.get("selected_artifact_id"),
                       "relation": "verified_round_membership_only"})
    return strong, skips


def released_cases(rounds):
    """Allow only scoped aggregate records from release-verified historical SDK rounds."""
    seen = set()
    for ref, (row, proof, task, parent, record_sha) in sorted(rounds.items()):
        trial = row.get("r31_experiment") or {}
        cap = trial.get("capability") or {}
        slot = trial.get("host_scored_slot")
        feature = (cap.get("features") or {}).get("id")
        if not row.get("completed") or not row.get("candidate_artifact_id") or not slot or not feature:
            continue
        for candidate in trial.get("candidates", []):
            if candidate.get("slot") != slot or candidate.get("artifact_id") != row["candidate_artifact_id"]:
                continue
            spec = candidate.get("spec") or {}
            family, sampling = spec.get("family"), spec.get("sampling")
            metric = METRICS[task]
            before = numeric(row.get("local_public_parent") or {}, metric)
            after = numeric(row.get("local_public_candidate") or {}, metric)
            deployed = numeric(row.get("selected_metrics") or {}, metric)
            promoted = row.get("promoted")
            key = (task, proof["valid_id_sha256"], parent, family, sampling, promoted)
            if None in (family, sampling, before, after, deployed, promoted) or key in seen:
                continue
            seen.add(key)
            yield {"id": "p1-case-" + record_sha[:14], "task": task, "protocol": PROTOCOL,
                   "release_event": proof["round"], "permission": "public_development_aggregate",
                   "validation_id": proof["valid_id_sha256"], "validation_groups": proof["validation_groups"],
                   "fit_id": proof["fit_id_sha256"], "source": ref, "source_sha256": record_sha,
                   "feature_contract": feature, "family": family, "sampling": sampling,
                   "promoted": promoted, "guard_reason": candidate.get("guard_reason"),
                   "comparison": {"metric": metric, "parent": before, "candidate": after, "in_service": deployed},
                   "work": (candidate.get("configuration") or {}).get("epochs")}


def count_database(con, kb, events, stats):
    db = {
        "integrity": one(con, "PRAGMA quick_check"), "knowledge_integrity": one(kb, "PRAGMA quick_check"),
        "units": one(con, "SELECT count(*) FROM experiments"),
        "industrial_units": one(con, "SELECT count(*) FROM experiments WHERE is_real_industrial_training=1"),
        "recoverable_trajectories": one(con, """SELECT count(*) FROM experiments e
            WHERE e.quality_grade IN ('Q2','Q3') AND EXISTS (SELECT 1 FROM steps s WHERE s.experiment_uid=e.experiment_uid)"""),
        "qwen_gateway_rows": one(con, "SELECT count(*) FROM qwen_calls WHERE endpoint_kind='gateway'"),
        "qwen_gateway_success": one(con, "SELECT count(*) FROM qwen_calls WHERE endpoint_kind='gateway' AND status='success'"),
        "candidate_rows": one(con, "SELECT count(*) FROM candidates"),
        "candidate_rows_without_experiment": one(con, "SELECT count(*) FROM candidates WHERE experiment_uid IS NULL"),
        "distinct_candidate_artifact_hashes": one(con, "SELECT count(DISTINCT nullif(artifact_sha256,'')) FROM candidates"),
        "knowledge_rows": one(kb, "SELECT count(*) FROM knowledge_items"),
        "knowledge_evidence_rows": one(kb, "SELECT count(*) FROM evidence"),
        "swanlab_rows": one(con, "SELECT count(*) FROM swanlab_runs"),
        "swanlab_referential_matches": one(con, """SELECT count(*) FROM swanlab_runs s JOIN experiments e
            ON s.linked_experiment_uid=e.experiment_uid"""),
        "missing_asset_rows": one(con, "SELECT count(*) FROM missing_assets"),
    }
    combos = {(e["task"], e["parent_sha"], e["validation_sha"]) for e in events if e["validation_sha"]}
    projections = {(t, v) for t, _, v in combos}
    db.update(stats, event_count=len(events), event_by_task=Counter(e["task"] for e in events),
              distinct_checkpoints=len({e["checkpoint_sha"] for e in events if e["checkpoint_sha"]}),
              parent_projection_combinations=len(combos),
              parent_projection_with_known_parent=sum(real_hash(p) for _, p, _ in combos),
              combinations_by_task=Counter(t for t, _, _ in combos),
              distinct_task_validation_hashes=len(projections), projections_by_task=Counter(t for t, _ in projections),
              independently_certified_generalization_states=0,
              verified_local_checkpoints=sum(bool(e["artifact_verified_ref"]) for e in events),
              conflicting_recorded_metrics=sum(e["metric_variants"] > 1 for e in events),
              conflicting_recorded_configuration=sum(e["config_variants"] > 1 for e in events))
    return db


def rerun_checks(kb, con):
    for row in kb.execute("SELECT id, claim, expected, observed, source_sql FROM crosscheck ORDER BY id"):
        key, claim, expected, observed, sql = row
        values = [v for result in con.execute(sql) for v in result] if sql and sql.lstrip().lower().startswith("select ") else None
        original = json.loads(observed)
        yield {"id": key, "claim": claim, "display_expected": expected, "observed": values,
               "same_as_recorded": values is not None and values == original}


def check_ref(ref, kind, expected):
    if kind == "sql":
        return "sql_crosscheck"
    path = Path(ref)
    if path.parts and {part.lower() for part in path.parts} & BLOCKED:
        return "excluded"
    if kind == "run_dir":
        return "directory_exists" if path.is_dir() else "unknown"
    if kind in ("doc", "report") and path.suffix.lower() in (".md", ".txt", ".json", ".yaml", ".toml", ".py"):
        if not path.is_file():
            return "unknown"
        return "digest_match" if expected and digest(path) == get_hash(expected) else "digest_unverified"
    return "unknown"


def audit_knowledge(kb, con):
    corrected = {
        "kb-A-018": "Audit membership needs an exact ID-set check. Equality to the selection union implies reuse.",
        "kb-A-016": "The tested cap is conditional on the recorded release, budget and risk gates.",
        "kb-B-014": "Long-life rows dominate this reported error. Label drift and an irreducible ceiling remain hypotheses.",
        "kb-C-001": "Observed development results are conditional on the recorded exposure. Independent generalization is unknown.",
        "kb-R-009": "Selection-set reuse limits generalization claims. Audit equality and subset relations require exact ID sets.",
        "kb-R-014": "Separate advisory replies from requests that changed an executed candidate or the retained artifact.",
    }
    for row in kb.execute("SELECT id, category, protocol_tag, available_at_basis, superseded_by FROM knowledge_items ORDER BY id"):
        key, category, protocol, timing, superseded = row
        refs = [dict(x) for x in kb.execute(
            "SELECT kind,ref,locator,independence,resolved,sha256 FROM evidence WHERE item_id=? ORDER BY evidence_id", (key,))]
        for ref in refs:
            ref["p1_ref_check"] = check_ref(ref["ref"], ref["kind"], ref["sha256"])
        hashes = [r["sha256"] for r in refs if r["sha256"]]
        status = "needs_revision" if key in corrected else "review_only" if category in ("success", "failure", "comparison") else "needs_review"
        yield {"id": key, "category": category, "protocol": protocol, "original_timing_basis": timing,
               "superseded_by": superseded, "source_count": len(refs), "duplicates_by_sha": len(hashes)-len(set(hashes)),
               "resolved_references": sum(bool(r["resolved"]) for r in refs), "sources": refs,
               "disposition": status, "correction": corrected.get(key),
               "runtime_raw_item": False, "causal_independence": "unknown",
               "runtime_permission": "unknown", "logical_release": "unknown"}


def backup(source, path):
    with closing(sqlite3.connect(path)) as target:
        source.backup(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("p0", "historical", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    from datasets import rebuild
    protocol = Path(__file__).resolve().parents[1] / "configs/data_protocols/r20-frozen-v2/r20_data_protocol.json"
    assert digest(protocol) == PROTOCOL
    frozen = load(protocol)["task"]
    p0, output = args.p0, args.output
    source = p0 / "data/r32p0_experiments.sqlite"
    knowledge = p0 / "kb/r32p0_kb.sqlite"
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as con, closing(
            sqlite3.connect(knowledge.resolve().as_uri() + "?mode=ro", uri=True)) as kb:
        con.row_factory = kb.row_factory = sqlite3.Row
        events, stats = event_records(con, args.historical)
        rounds = round_records(con, args.historical, frozen)
        calls, unresolved = indexed_calls(con, args.historical, rounds)
        audit = count_database(con, kb, events, stats)
        knowledge_review = list(audit_knowledge(kb, con))
        audit["knowledge_review"] = Counter(x["disposition"] for x in knowledge_review)
        audit["knowledge_reference_checks"] = Counter(ref["p1_ref_check"]
            for x in knowledge_review for ref in x["sources"])
        crosschecks = list(rerun_checks(kb, con))
        write(output / "knowledge_crosschecks.jsonl", crosschecks)
        audit["knowledge_crosschecks"] = Counter("same" if r["same_as_recorded"] else "different" for r in crosschecks)
        audit.update(verified_gateway_round_links=len(calls), uncovered_r31_call_links=unresolved,
                     legal_round_receipts=len(rounds), unique_verified_round_receipts=len({v[-1] for v in rounds.values()}))
        cases = list(released_cases(rounds))
        write(output / "released_cases.jsonl", cases)
        audit["released_case_rows"] = len(cases)
        relations = [dict(row) for row in con.execute("""SELECT s.run_id, s.name, s.linked_experiment_uid,
            CASE WHEN e.experiment_uid IS NOT NULL THEN 'referential_only' ELSE 'unknown' END AS strength
            FROM swanlab_runs s LEFT JOIN experiments e ON s.linked_experiment_uid=e.experiment_uid ORDER BY s.run_id""")]
        for name, data in (("events", events), ("gateway_round_links", calls), ("knowledge_review", knowledge_review),
                           ("swanlab_links", relations)):
            write(output / (name + ".jsonl"), data)
        audit["datasets"] = rebuild(p0, output, args.historical, events, rounds, calls, frozen)
        target = output / "experiments.sqlite"
        backup(con, target)
        with closing(sqlite3.connect(target)) as upgraded, upgraded:
            for name, data, key in (("events", events, "event_id"), ("gateway_round_links", calls, "call_uid"),
                                    ("swanlab_links", relations, "run_id")):
                upgraded.execute(f"CREATE TABLE p1_{name} (id TEXT PRIMARY KEY, evidence_json TEXT NOT NULL)")
                upgraded.executemany(f"INSERT INTO p1_{name} VALUES (?,?)",
                                     ((row[key], canonical(row)) for row in data))
            upgraded.execute("""CREATE VIEW p1_candidate_records AS SELECT candidate_uid, experiment_uid,
                artifact_sha256 AS unverified_declared_artifact_sha256, config_json, metrics_json, promoted
                FROM candidates""")
            assert one(upgraded, "PRAGMA quick_check") == "ok"
    audit["source_snapshot_sha256"] = {"experiments": digest(source), "knowledge": digest(knowledge)}
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf8")
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
