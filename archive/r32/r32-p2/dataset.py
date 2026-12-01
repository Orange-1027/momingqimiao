"""Audit P1 isolation reasons and freeze an A/B-only supervised research corpus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from run import DESIGN, p1


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return p1.pilot.digest(path)


def write(path, rows):
    with path.open("x", encoding="utf8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def history_rows(prior, historical):
    for line in (prior / "expert_demonstrations.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row.get("category") == "historical_controlled_study" and row["task"] in ("A", "B"):
            source = historical / row["refs"][0]
            if digest(source) != row["source_sha256"]:
                raise ValueError("Historical controlled study changed")
            yield row


def messages(question, answer, plan=False):
    role = ("Plan a bounded industrial experiment. Use only the visible capability and legal FIT. "
            "Return one JSON experiment plan." if plan else
            "Explain and design industrial validation using only the supplied evidence. Do not infer unmeasured outcomes.")
    return [{"role": "system", "content": role}, {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]


def evidence_values(round_row):
    chosen = round_row["selected_metrics"]
    k = "macro_f1_fixed6" if round_row["task"] == "A" else "rmse"
    return {k: chosen[k], "promotion": bool(round_row.get("promoted")),
            "selected_artifact": chosen["checkpoint_sha256"]}


def expert_rows(output, state, event):
    root = output / "industrial" / state / f"r{event}"
    files = {arm: root / arm / f"round-{event:02d}.json" for arm in ("E", "X", "S")}
    if any(not path.is_file() for path in files.values()):
        return
    rows = {arm: load(path) for arm, path in files.items()}
    if any(not r["completed"] or r["projection"]["terminal_rows_exposed_to_harness"] != 0 for r in rows.values()):
        return
    same = [load(root / arm / "conditions.json") for arm in files]
    for key in ("parent_files", "projection", "limits", "seed"):
        if any(x[key] != same[0][key] for x in same[1:]):
            raise ValueError("Comparison source mismatch")
    reference = {arm: {"path": str(path.relative_to(output)), "sha256": digest(path)}
                 for arm, path in files.items()}
    group = [state, event, same[0]["projection"]["valid_id_sha256"]]
    score = {arm: evidence_values(row) for arm, row in rows.items()}
    trial = rows["E"]["r31_experiment"]
    stages = trial["sequence"]["stages"]
    candidates = trial["candidates"]
    first = candidates[0] if candidates else {}
    if not first or first.get("status") != "validated":
        return
    outcome = stages[0]["outcome"]
    first_limits = trial["capability"]["limits"]
    flags = outcome["failed_checks"]
    available = {family: details["aux_cost"] for family, details in trial["capability"]["registry"]["planner"].items()
                 if family not in trial["capability"]["unavailable"]}
    pre = {"dataset": state, "round": event, "current_parent_score": rows["S"]["local_public_parent"],
           "fit_rows": same[0]["projection"]["cumulative_fit_rows"], "tool_aux_cost": available,
           "feature_contract": trial["capability"]["features"]["id"], "limit": 5}
    key = "macro_f1_fixed6" if state == "A" else "rmse"
    # Only executed, promoted first-stage choices can supply a positive pre-action target.
    promoted = [arm for arm in ("S", "X") if score[arm]["promotion"]]
    if promoted:
        best = max(promoted, key=lambda a: (1 if state == "A" else -1) * score[a][key])
        plan = rows[best]["r31_experiment"]["sequence"]["stages"][0]["planning"]["plan"]
        if plan:
            yield {"id": f"new-{state}-{event}-plan", "task": state, "ability": "plan",
                   "source_group": group, "sources": reference, "label": "posthoc_validated_pre_action_target",
                   "messages": messages(json.dumps(pre, ensure_ascii=False), p1.pilot.canonical(plan), plan=True)}
    packet = p1.sequence.review_feedback(first, event)
    feedback = {k: packet[k] for k in ("outcome", "failed_checks", "hypothesis_signal", "executed", "classes",
                                       "scores", "rmse_reduction", "macro_f1_gain") if k in packet}
    feedback["candidate_work_units"] = stages[0]["planning"]["plan"]["estimated_work_units"]
    question = {**pre, "measured_first_experiment": feedback,
                "question": "State measured feedback and identify what is still unknown before taking a second action."}
    answer = (f"The first candidate is {packet['outcome']} with {packet['hypothesis_signal']}. "
              f"Failed checks: {', '.join(flags) or 'none'}. "
              f"{trial['sequence']['work_limit'] - feedback['candidate_work_units']} work units remain. "
              "A different legal candidate can be tested from the original round parent within the remaining envelope. "
              "Its outcome and final promotion are unknown at this step.")
    yield {"id": f"new-{state}-{event}-feedback", "task": state, "ability": "feedback",
           "source_group": group, "sources": reference, "label": "post_execution_before_revision",
           "messages": messages(json.dumps(question, ensure_ascii=False), answer)}
    if len(candidates) >= 2:
        gain = (1 if state == "A" else -1) * (score["E"][key] - score["S"][key])
        final = {"first_only_in_service": score["S"][key], "continue_in_service": score["E"][key],
                 "first_only_work": rows["S"]["r31_experiment"]["sequence"]["work_used"],
                 "continue_work": trial["sequence"]["work_used"], "metric": key}
        answer = (f"The measured incremental benefit of continuing in this state is {gain:+.8g}. "
                  "Account for the extra work and check the selected predictor's risk before making a policy claim.")
        yield {"id": f"new-{state}-{event}-opportunity", "task": state, "ability": "feedback",
               "source_group": group, "sources": reference, "label": "post_episode_retrospective",
               "messages": messages(json.dumps(final, ensure_ascii=False), answer)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--historical", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--minimum-fresh-states", type=int, default=3)
    args = ap.parse_args()
    study = {row["task"]: row for row in history_rows(args.prior, args.historical)}
    if set(study) != {"A", "B"}:
        raise ValueError("Expected the two scoped P1 study sources")
    source = Path(__file__).with_name("methods.json")
    all_experts = [json.loads(line) for line in (args.prior / "expert_demonstrations.jsonl").read_bytes().splitlines()]
    archived = [row for row in all_experts if row.get("state") or row.get("category") == "historical_controlled_study"]
    dispositions = Counter(flag for row in archived for flag in row["flags"])
    events = [json.loads(line) for line in (args.prior / "events.jsonl").read_bytes().splitlines()]
    fresh = [sample for t in DESIGN["training_tasks"] for event in DESIGN["stages"][t]
             for sample in (expert_rows(args.root, t, event) or [])]
    groups = {tuple(s["source_group"]) for s in fresh}
    if len(groups) < args.minimum_fresh_states:
        raise ValueError(f"Only {len(groups)} audited fresh states are ready")
    rows = []
    for i, (task, ability, question, answer, kind) in enumerate(load(source)):
        evidence = study[task]["refs"] if kind.startswith("study:") else {
            "data": ["configs/data_protocols/r20-frozen-v2/r20_data_protocol.json"],
            "rul": ["platform_sdk/baselines/r31_rul.py", "platform_sdk/baselines/r31_hybrid.py"],
            "gas": ["platform_sdk/baselines/r31_experiment.py", "platform_sdk/baselines/r31_sequence.py"],
        }[kind]
        rows.append({"id": f"method-{i:02d}", "task": task, "ability": ability,
                     "source_group": [task, kind], "sources": evidence,
                     "label": "reviewed_method_without_case_outcome", "messages": messages(question, answer)})
    rows.extend(fresh)
    messages_only = [row["messages"] for row in rows]
    if set(r["task"] for r in rows) != {"A", "B"} or len({json.dumps(m, sort_keys=True) for m in messages_only}) != len(rows):
        raise ValueError("Cross-task holdout or duplicate violation")
    args.output.mkdir(parents=True)
    write(args.output / "training.jsonl", rows)
    write(args.output / "prior-dispositions.jsonl", (
        {"source": r["id"], "task": r.get("task"), "old_disposition": r["disposition"], "flags": r["flags"],
         "p2_direct_admission": False,
         "p2_use": "reviewed_method_source" if r["id"] in {s["id"] for s in study.values()} else "archived"}
        for r in archived))
    seal = {"scope": "A_SIMULATED", "train_tasks": ["A", "B"], "heldout_tasks": ["C"],
            "independent_industrial_generalization": False, "history_count_reviewed": len(archived),
            "archive_flags": dispositions, "historical_events_considered": len(events),
            "history_direct_admission": 0, "method_sources_directly_refined": len(study),
            "rows": len(rows), "fresh_rows": len(fresh), "fresh_groups": sorted(groups),
            "ability_counts": Counter(r["ability"] for r in rows),
            "training_sha256": digest(args.output / "training.jsonl"),
            "heldout_spec_sha256": digest(Path(__file__).with_name("heldout.json")),
            "design_sha256": digest(Path(__file__).with_name("design.json"))}
    p1.pilot.json_file(args.output / "admission.json", seal)
    print(json.dumps(seal, ensure_ascii=False))


if __name__ == "__main__":
    main()
