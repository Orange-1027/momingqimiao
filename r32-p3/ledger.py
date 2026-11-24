"""Portable preregistration, evidence bundle, and incremental R32 import."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/data_protocols/r20-frozen-v2/r20_data_protocol.json"
BASE = "e658784"
METRIC = {"A": "macro_f1_fixed6", "B": "rmse", "C": "rmse"}
ID = re.compile(r"r32p3-[a-z0-9-]{1,24}-[ABC]-r(?:0[1-9]|10)-[0-9a-f]{12}")
SHA256 = re.compile(r"(?:sha256:)?[0-9a-f]{64}")
SCOPE = "A_SIMULATED"
PARTITIONS = {"development", "source_holdout", "independent_review_pending"}


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def sha(content):
    return hashlib.sha256(content).hexdigest()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_new(path, obj):
    body = (canonical(obj) + "\n").encode("utf8")
    scratch = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    scratch.write_bytes(body)
    try:
        path.hardlink_to(scratch)
    finally:
        scratch.unlink()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf8").strip()


def protocol_identity(task, event, proof):
    require(task in METRIC and type(event) is int and 1 <= event <= 10, "Invalid task or event")
    frozen = load(PROTOCOL)["task"][task]["profiles"]["high_utilization"]["rounds"][event - 1]
    fields = ("fit_id_sha256", "valid_id_sha256", "validation_rows", "cumulative_fit_rows")
    require(proof.get("scope") == SCOPE and proof.get("profile") == "high_utilization"
            and proof.get("round") == event and proof.get("terminal_rows_exposed_to_harness") == 0
            and proof.get("protocol_sha256") == digest(PROTOCOL)
            and all(proof.get(key) == frozen[key] for key in fields)
            and all(SHA256.fullmatch(str(proof.get(key))) for key in
                    ("train_file_sha256", "validation_file_sha256")), "Unverified R20 public release")
    return (proof[key] for key in fields[:2])


def artifact_files(files):
    return sorted((item["path"], item["sha256"]) for item in files)


def validate_plan(plan):
    task, event, proof = (plan.get(k) for k in ("task", "event", "projection"))
    require(re.fullmatch(r"[a-z0-9-]{1,24}", str(plan.get("author"))), "Use a short stable author handle")
    require(plan.get("partition") in PARTITIONS, "Explicit partition required")
    for field in ("research_key", "diagnosis", "hypothesis", "rationale", "state", "intervention",
                  "source_groups", "budget", "parent_files"):
        require(plan.get(field), f"Registration field required: {field}")
    fit, validation = protocol_identity(task, event, proof)
    parents = artifact_files(plan["parent_files"])
    require(any(name == "checkpoint.npz" for name, _ in parents)
            and len({name for name, _ in parents}) == len(parents)
            and all(SHA256.fullmatch(value) for _, value in parents), "Parent file identities required")
    return parents, fit, validation


def register(runs, plan):
    validate_plan(plan)
    base = git("rev-parse", BASE)
    require(not subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=ROOT).returncode,
            "Branch must inherit the frozen P2 baseline")
    registration = {"schema": "zhixun.r32-p3.registration/1", "registered_at": stamp(),
                    "scope": SCOPE, "git": {"base": base, "head": git("rev-parse", "HEAD"),
                    "branch": git("branch", "--show-current"), "tracked_diff_sha256": sha(
                        subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT))},
                    "plan": plan}
    name = f'r32p3-{plan["author"]}-{plan["task"]}-r{plan["event"]:02d}-{uuid.uuid4().hex[:12]}'
    destination = runs / name
    destination.mkdir(parents=True)
    registration["id"] = name
    write_new(destination / "registration.json", registration)
    return destination


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_result(reg, receipt, conditions):
    plan = reg["plan"]
    parents, fit, validation = validate_plan(plan)
    task, event = plan["task"], plan["event"]
    require((receipt.get("task"), receipt.get("round")) == (task, event)
            and (conditions.get("task"), conditions.get("round")) == (task, event)
            and receipt.get("arm") == conditions.get("arm"), "Run identity mismatch")
    require(conditions["projection"] == plan["projection"] == receipt["projection"]
            and artifact_files(conditions["parent_files"]) == parents
            and conditions["limits"] == plan["budget"] and conditions["seed"] == plan["seed"],
            "Unmatched parent, data release, or budget")
    selected = receipt.get("selected_metrics") or {}
    trial = receipt.get("r31_experiment") or {}
    sequence = trial.get("sequence") or {}
    key = METRIC[task]
    parent = dict(parents)["checkpoint.npz"]
    if receipt["completed"]:
        require(numeric(selected.get(key)) and SHA256.fullmatch(str(selected.get("checkpoint_sha256"))),
                "Completed run requires actual selected predictor and score")
    if sequence.get("work_used") is not None:
        require(sequence["work_used"] <= plan["budget"]["work"]
                and len(trial["candidates"]) <= plan["budget"]["slots"], "Run exceeded declared budget")
    risk = ({k: selected[k] for k in ("worst_recall", "worst_group_rmse", "severe_overestimate_rate")
             if k in selected})
    raw_candidates = trial.get("candidates") or []
    candidates = []
    for row in raw_candidates:
        component = row.get("component") or {}
        candidates.append({"spec": row.get("spec"), "executed": row.get("configuration"),
                           "status": row.get("status"), "eligible": row.get("eligible_locally"),
                           "gate": row.get("guard_reason"), "risk": row.get("risk"),
                           "regression_feedback": row.get("regression_feedback"),
                           "candidate_scores": component.get("deployed"),
                           "candidate_checkpoint": (component.get("main") or {}).get("sha256"),
                           "candidate_components": component, "auxiliary": row.get("auxiliary_trial"),
                           "cpu_seconds": row.get("cpu_seconds"), "wall_seconds": row.get("wall_seconds")})
    calls = receipt.get("calls") or []
    exact_fit = plan["projection"]["train_file_sha256"]
    exact_validation = plan["projection"]["validation_file_sha256"]
    identity = {"task": task, "event": event, "parents": parents, "fit": fit, "validation": validation,
                "fit_file": exact_fit, "validation_file": exact_validation, "seed": conditions["seed"],
                "budget": conditions["limits"]}
    normalized = {"identity": identity, "commit": reg["git"]["head"],
                  "source_diff": reg["git"]["tracked_diff_sha256"],
                  "intervention": plan["intervention"], "completed": receipt["completed"],
                  "selected": selected.get("checkpoint_sha256"), "metric": selected.get(key),
                  "candidates": [{k: c[k] for k in ("spec", "executed", "candidate_checkpoint", "status")}
                                 for c in candidates]}
    return {"state_key": sha(canonical(identity).encode()), "comparison": identity,
            "signature": sha(canonical(normalized).encode()), "parent_checkpoint_sha256": parent,
            "selected_checkpoint_sha256": selected.get("checkpoint_sha256"),
            "metric": key, "in_service": selected.get(key),
            "incumbent": (receipt.get("local_public_parent") or {}).get(key),
            "promoted": receipt.get("promoted"), "risk": risk, "completed": receipt["completed"],
            "stop": sequence.get("stop_reason"), "work": sequence.get("work_used"),
            "stage_feedback": [{"stage": s["stage"], "outcome": s.get("outcome"),
                                "planning": (s.get("planning") or {}).get("plan")}
                               for s in sequence.get("stages", [])],
            "candidates": candidates, "error": receipt.get("error"),
            "cost": {"cpu": receipt.get("cpu_seconds"), "wall": receipt.get("wall_seconds"),
                     "industrial_candidate_cpu": sum(c["cpu_seconds"] or 0 for c in candidates),
                     "gateway_calls": len(calls),
                     "gateway_tokens": sum((c.get("usage") or {}).get("total_tokens") or 0 for c in calls)}}


def finish(directory, receipt, conditions, review, swanlab=None):
    record = load(directory / "registration.json")
    require(not (directory / "record.json").exists(), "Registration already sealed")
    def check_review(note):
        for key in ("analysis", "revision", "decision"):
            require(isinstance(note.get(key), str) and note[key].strip(), f"Review field required: {key}")
    check_review(review)
    outcome = validate_result(record, receipt, conditions)
    context_file = directory / "pre-execution.json"
    context = load(context_file) if context_file.exists() else None
    bundle = {"schema": "zhixun.r32-p3.bundle/1", "pre_execution": context, "registration": record, "receipt": receipt,
              "conditions": conditions, "review": review, "swanlab": swanlab,
              "sealed_at": stamp(), "outcome": outcome,
              "registration_sha256": digest(directory / "registration.json")}
    write_new(directory / "record.json", bundle)
    return bundle


def chronology(bundle):
    reg = datetime.fromisoformat(bundle["registration"]["registered_at"])
    seal = datetime.fromisoformat(bundle["sealed_at"])
    context = bundle.get("pre_execution") or {}
    captured = datetime.fromisoformat(context.get("captured_at", bundle["registration"]["registered_at"]))
    require(reg <= captured <= seal, "Invalid evidence chronology")
    trial = bundle["receipt"].get("r31_experiment") or {}
    candidates = trial.get("candidates") or []
    checked = 0
    for candidate in candidates:
        started, ended = candidate.get("started_at"), candidate.get("finished_at")
        if not started:
            continue
        start = datetime.fromisoformat(started)
        require(captured <= start <= seal, "Registration or context follows candidate fitting")
        if ended:
            require(start <= datetime.fromisoformat(ended) <= seal, "Candidate end is outside the seal")
        checked += 1
    return {"dated_candidates": checked, "all_candidates_dated": bool(candidates) and checked == len(candidates),
            "context_clock_recorded": bool(context.get("captured_at"))}


def verify_bundle(path):
    bundle = load(path)
    reg = bundle["registration"]
    require(bundle["schema"] == "zhixun.r32-p3.bundle/1" and ID.fullmatch(reg["id"])
            and reg["scope"] == SCOPE and reg["schema"] == "zhixun.r32-p3.registration/1", "Invalid bundle")
    require(sha((canonical(reg) + "\n").encode()) == bundle["registration_sha256"],
            "Registration changed after sealing")
    require(datetime.fromisoformat(reg["registered_at"]) <= datetime.fromisoformat(bundle["sealed_at"]),
            "Registration time follows result")
    # Source groups are bound to task and frozen release. Reports containing absolute paths travel separately.
    chronology(bundle)
    expected = validate_result(reg, bundle["receipt"], bundle["conditions"])
    require(canonical(expected) == canonical(bundle["outcome"]), "Bundle-derived result mismatch")
    return bundle, digest(path)


def connect(target, source):
    if source:
        require(target.resolve() != source.resolve(), "The imported DB must be a separate copy")
    con = sqlite3.connect(target, timeout=30)
    existing = {name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if existing and "p3_experiments" not in existing:
        con.close()
        raise ValueError("Write to a new DB initialized from the frozen source")
    if source and not existing:
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as old:
            old.backup(con)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS p3_experiments (
            id TEXT PRIMARY KEY, bundle_sha256 TEXT NOT NULL, signature TEXT NOT NULL,
            state_key TEXT NOT NULL, task TEXT NOT NULL, logical_event INTEGER NOT NULL,
            partition_name TEXT NOT NULL, data_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS p3_state ON p3_experiments(state_key);
        CREATE INDEX IF NOT EXISTS p3_signature ON p3_experiments(signature);
        CREATE VIEW IF NOT EXISTS p3_canonical AS
            SELECT p.* FROM p3_experiments p JOIN
                (SELECT min(id) AS id FROM p3_experiments GROUP BY signature) c USING(id);
    """)
    return con


def ingest(target, paths, source=None, *, check=None):
    incoming = [verify_bundle(path) for path in paths]
    summary = {"inserted": 0, "already_present": 0}
    with closing(connect(target, source)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        for bundle, checksum in incoming:
            reg, outcome = bundle["registration"], bundle["outcome"]
            key = reg["id"]
            actual = con.execute("SELECT bundle_sha256 FROM p3_experiments WHERE id=?", (key,)).fetchone()
            if actual:
                require(actual[0] == checksum, f"Conflicting payload for {key}")
                summary["already_present"] += 1
                continue
            plan = reg["plan"]
            con.execute("INSERT INTO p3_experiments VALUES (?,?,?,?,?,?,?,?)",
                        (key, checksum, outcome["signature"], outcome["state_key"], plan["task"],
                         plan["event"], plan["partition"], canonical(bundle)))
            summary["inserted"] += 1
        if check is not None:
            check(con)
        summary["runs"] = con.execute("SELECT count(*) FROM p3_experiments").fetchone()[0]
        summary["canonical"] = con.execute("SELECT count(*) FROM p3_canonical").fetchone()[0]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    command = cmds.add_parser("register")
    command.add_argument("plan", type=Path)
    command.add_argument("--runs", type=Path, required=True)
    command = cmds.add_parser("finish")
    for name in ("registration-dir", "receipt", "conditions", "review"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--swanlab")
    command = cmds.add_parser("ingest")
    command.add_argument("--db", type=Path, required=True)
    command.add_argument("--base-db", type=Path)
    command.add_argument("bundles", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "register":
        print(register(args.runs, load(args.plan)))
    elif args.command == "finish":
        finish(args.registration_dir, load(args.receipt), load(args.conditions), load(args.review), args.swanlab)
    else:
        print(canonical(ingest(args.db, args.bundles, args.base_db)))


if __name__ == "__main__":
    main()
