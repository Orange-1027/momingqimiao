"""Derive research candidates while preserving source partitions and P1 knowledge."""
import argparse
from collections import defaultdict
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import sqlite3

import ledger as l


def entries(db):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        return [json.loads(row[0]) for row in con.execute("SELECT data_json FROM p3_canonical ORDER BY id")]


def fit_view(bundle):
    context = bundle.get("pre_execution")
    if not context:
        return None
    cap = context["capability"]
    limits = {k: v for k, v in cap["limits"].items() if k != "remaining_wall_seconds"}
    normalized = {k: v for k, v in context.items() if k != "captured_at"}
    normalized["capability"] = {**cap, "limits": limits}
    return l.sha(l.canonical(normalized).encode())


def first_identity(bundle):
    candidates = bundle["outcome"]["candidates"]
    if candidates:
        first = candidates[0]
        if first["candidate_checkpoint"] and first["status"] == "validated":
            # Free-text risk/hypothesis can differ between operators. Execution must match.
            spec = {k: v for k, v in first["spec"].items()
                    if k not in ("risk", "expected_macro_f1_gain", "expected_rmse_reduction")}
            return {"checkpoint": first["candidate_checkpoint"], "executed": first["executed"],
                    "params": spec, "candidate_scores": first["candidate_scores"]}


def source(bundle):
    reg, outcome = bundle["registration"], bundle["outcome"]
    plan = reg["plan"]
    return {"run_id": reg["id"], "git": reg["git"], "task": plan["task"], "event": plan["event"],
            "partition": plan["partition"], "lineage_group": plan.get("lineage_group"),
            "source_groups": plan["source_groups"], "state_key": outcome["state_key"],
            "study_sha256": plan.get("study_sha256"), "research_key": plan["research_key"]}


def compare(a, b):
    left, right = a["outcome"], b["outcome"]
    pa, pb = a["registration"]["plan"], b["registration"]["plan"]
    if (not left["completed"] or not right["completed"] or left["state_key"] != right["state_key"]
        or pa["research_key"] != pb["research_key"] or not pa.get("study_sha256")
        or pa["study_sha256"] != pb.get("study_sha256") or pa["partition"] != pb["partition"]):
        return None
    left_view, right_view = fit_view(a), fit_view(b)
    if not left_view or left_view != right_view or left["in_service"] is None or right["in_service"] is None:
        return None
    sign = 1 if pa["task"] == "A" else -1
    evidence = {"scope": l.SCOPE, "same_legal_view_sha256": left_view, "left": source(a), "right": source(b),
                "left_score": left["in_service"], "right_score": right["in_service"],
                "left_cost": left["cost"], "right_cost": right["cost"],
                "left_risk": left["risk"], "right_risk": right["risk"],
                "positive_favors_left": sign * (left["in_service"] - right["in_service"]),
                "admission": "review_pending" if pa["partition"] == "development" else "holdout_only"}
    same_first = first_identity(a)
    if same_first and same_first == first_identity(b) and {len(left["candidates"]), len(right["candidates"])} == {1, 2}:
        continuing = left if len(left["candidates"]) == 2 else right
        stopped = right if continuing is left else left
        return "reward", {**evidence, "criterion": "actual_stop_continue", "first_candidate": same_first,
                          "continue_gain": sign * (continuing["in_service"] - stopped["in_service"]),
                          "additional_work": continuing["work"] - stopped["work"], "grpo_admitted": False}
    if (len(left["candidates"]) == len(right["candidates"]) == 1 and left["work"] == right["work"]
            and pa["intervention"] != pb["intervention"] and evidence["positive_favors_left"] != 0):
        winner = left if evidence["positive_favors_left"] > 0 else right
        if winner["promoted"] and all(x["candidates"][0]["status"] == "validated" for x in (left, right)):
            return "preference", {**evidence, "equal_candidate_work": left["work"],
                                  "single_execution": True,
                                  "winner": source(a if winner is left else b)["run_id"]}
    return None


def derive(rows):
    result = {"demonstrations": [], "preferences": [], "rewards": [], "knowledge": []}
    for bundle in rows:
        outcome, evidence = bundle["outcome"], bundle.get("pre_execution")
        if not outcome["completed"] or not evidence:
            continue
        info = source(bundle)
        legal = l.chronology(bundle)
        common = {**info, "admission": "review_pending" if info["partition"] == "development" else "holdout_only",
                  "chronology": legal}
        feedback = outcome["stage_feedback"]
        if feedback and feedback[0]["outcome"]:
            result["demonstrations"].append({**common, "kind": "measured_feedback",
                "input": {"phase": "after_first_candidate", "state": evidence, "first_candidate": feedback[0]["outcome"]},
                "supervision": {"observed_gate": feedback[0]["outcome"].get("gate"),
                                "eligible": feedback[0]["outcome"].get("eligible"),
                                "failed_checks": feedback[0]["outcome"].get("failed_checks"),
                                "interpretation": "This is candidate feedback. A remaining action requires a legal tool, work and risk assessment."}})
        if outcome["promoted"] and len(outcome["candidates"]) == 1:
            plan = bundle["registration"]["plan"]
            result["demonstrations"].append({**common, "kind": "prospective_expert_plan",
                "input": {"phase": "before_fitting", "state": evidence},
                "supervision": {k: plan[k] for k in ("diagnosis", "hypothesis", "rationale", "intervention")},
                "validation": {"candidate_promoted": True, "score": outcome["in_service"]}})
        result["knowledge"].append({**common, "kind": "development_case",
            "runtime_permission": "review_pending", "before_event_only": info["event"],
            "protocol_sha256": bundle["conditions"]["projection"]["protocol_sha256"],
            "condition": bundle["registration"]["plan"]["state"],
            "result": {"metric": outcome["metric"], "incumbent": outcome["incumbent"], "in_service": outcome["in_service"],
                       "promoted": outcome["promoted"], "risk": outcome["risk"]}})
    matched = defaultdict(list)
    for bundle in rows:
        plan = bundle["registration"]["plan"]
        matched[bundle["outcome"]["state_key"], plan["research_key"], plan.get("study_sha256")].append(bundle)
    for group in matched.values():
        for left, right in combinations(group, 2):
            label = compare(left, right)
            if label:
                kind, record = label
                result["preferences" if kind == "preference" else "rewards"].append(record)
    return result


def write_knowledge(base, output, cases):
    l.require(base.resolve() != output.resolve(), "The knowledge catalog needs a separate copy")
    with closing(sqlite3.connect(output)) as target, target:
        if not target.execute("SELECT 1 FROM sqlite_master WHERE name='knowledge_items'").fetchone():
            with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as original:
                original.backup(target)
        target.execute("""CREATE TABLE IF NOT EXISTS p3_knowledge_candidates (
            run_id TEXT PRIMARY KEY, status TEXT NOT NULL, evidence_json TEXT NOT NULL)""")
        target.executemany("INSERT OR IGNORE INTO p3_knowledge_candidates VALUES (?,?,?)",
            ((row["run_id"], row["runtime_permission"], l.canonical(row)) for row in cases))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("db", "base-kb", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True)
    result = derive(entries(args.db))
    for name, rows in result.items():
        (args.output / (name + ".jsonl")).write_bytes(
            "".join(l.canonical(row) + "\n" for row in rows).encode())
    write_knowledge(args.base_kb, args.output / "knowledge.sqlite", result["knowledge"])
    print(l.canonical({name: len(data) for name, data in result.items()}))


if __name__ == "__main__":
    main()
