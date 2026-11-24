"""Verify P4 comparisons, retain provenance, and select preregistered chain arms."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from baselines import r31_sequence as sequence
from r17_qwen import qwen_live


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(row, path, root):
    records = []
    for call in row["calls"]:
        raw = (path.parent / f"case-{row['round']:02d}" / "model-evidence" / "raw" /
               f"batch-{call['batch']}" / f"{call['call_seq']:02d}_{call['label']}.json")
        response = load(raw)
        assert qwen_live.sha256_text(qwen_live.canonical_json(response["messages"])) == call["messages_sha256"]
        assert qwen_live.sha256_text(str(response["gateway_result"].get("text") or "")) == call["text_sha256"]
        records.append({"path": raw.relative_to(root).as_posix(), "sha256": digest(raw), **call})
    return records


def flatten(path, root):
    row = load(path)
    assert row["projection"]["terminal_rows_exposed_to_harness"] == 0
    trial = row.get("r31_experiment") or {}
    seq = trial.get("sequence") or {}
    stages = seq.get("stages") or []
    candidates = trial.get("candidates") or []
    assert len(candidates) <= 2 and seq.get("work_used", 0) <= 10
    assert all(item["spec"]["epochs"] <= 5 for item in candidates)
    if len(candidates) == 2:
        for key in ("parent_checkpoint_sha256", "parent_optimizer_sha256", "validation_sha256"):
            assert candidates[0][key] == candidates[1][key]
    calls = evidence(row, path, root)
    applied = [
        {"stage": s["stage"], "origin": s["planning"].get("origin", "qwen"), "plan": s["planning"].get("plan"),
         "attempts": s["planning"]["attempts"], "opportunity": s.get("opportunity"),
         "feedback_available": "experiment_feedback" in s["evidence_ids"], "outcome": s.get("outcome")}
        for s in stages
    ]
    for s, a in zip(stages, applied):
        if s["stage"] == 2 and a["feedback_available"] and s["planning"].get("requested_at") and candidates:
            assert candidates[0]["finished_at"] <= s["planning"]["requested_at"]
    files = row["parent_files"]
    inventory = files if isinstance(files, dict) else {f["path"]: f["sha256"] for f in files}
    record = {
        "task": row["task"], "arm": row["arm"], "round": row["round"], "completed": row["completed"],
        "source": path.relative_to(root).as_posix(), "source_sha256": digest(path), "raw_calls": calls,
        "promoted": row.get("promoted"), "cpu_seconds": row.get("cpu_seconds"),
        "wall_seconds": row.get("wall_seconds"), "worker_peak_bytes": row.get("lifetime_peak_rss_bytes"),
        "selected": row.get("selected_metrics"), "parent": row.get("local_public_parent"),
        "parent_id": row["parent_id"], "parent_sha256": row["parent_sha256"], "parent_inventory": inventory,
        "projection": row["projection"], "selected_id": row.get("selected_artifact_id"),
        "candidates": candidates, "stages": applied, "stop": seq.get("stop_reason"),
        "work": seq.get("work_used"), "route": (trial.get("hybrid") or {}).get("route"),
        "validation_errors": [e for e in trial.get("validation_errors", []) if e],
        "rule_protected": any(s["origin"] == "deterministic_opportunity_protection" for s in applied),
        "inherited": (row.get("lineage") or {}).get("inheritance"),
        "error": row.get("error"), "rollback": row.get("rollback"),
    }
    if row["arm"] == "G0":
        decision_path = Path(row["archive_decision"])
        decision = load(decision_path)
        events = [json.loads(line) for line in
                  (decision_path.parents[2] / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        training = [e for e in events if e.get("event") == "round_stage_duration" and
                    e.get("stage") in {"main_training", "auxiliary_fit_and_selection"}]
        record["archived_candidate_cpu_seconds"] = sum(e["process_cpu_seconds"] for e in training)
        record["archived_candidate_wall_seconds"] = sum(e["wall_seconds"] for e in training)
        record["archived_cgroup_peak_bytes"] = max(
            (e["memory_peak_bytes"] for e in events if e.get("event") == "round_worker_resources" and
             e.get("memory_peak_bytes") is not None), default=None)
        record["archived_candidate"] = decision.get("candidate_artifact_id")
        record["archived_gate"] = decision.get("deterministic_guard_passed")
    return record


def aggregate(records):
    scored = [r for r in records if r["selected"]]
    active = [r["selected"]["rmse"] for r in scored]
    cand = [c for r in records for c in r["candidates"]]
    calls = [c for r in records for c in r["raw_calls"]]
    phases = [s for r in records for s in r["stages"] if s["attempts"]]
    return {
        "complete": len(scored), "mean_rmse": mean(active) if active else None,
        "worst_rmse": max(active, default=None), "final_rmse": active[-1] if active else None,
        "worst_group_rmse": max((r["selected"]["worst_group_rmse"] for r in scored), default=None),
        "highest_severe_overestimate_rate": max(
            (r["selected"]["severe_overestimate_rate"] for r in scored), default=None),
        "promotions": sum(bool(r["promoted"]) for r in records),
        "candidates": len(cand) + sum(bool(r.get("archived_candidate")) for r in records),
        "eligible": sum(bool(c.get("eligible_locally")) for c in cand) +
                    sum(bool(r.get("archived_candidate") and r.get("archived_gate")) for r in records),
        "validation_errors": dict(Counter(e for r in records for e in r["validation_errors"])),
        "phase_requests": len(phases), "phase_legal": sum(s["plan"] is not None for s in phases),
        "candidate_cpu_seconds": sum(c["cpu_seconds"] for c in cand) + sum(r.get("archived_candidate_cpu_seconds", 0) for r in records),
        "candidate_wall_seconds": sum(c["wall_seconds"] for c in cand) + sum(r.get("archived_candidate_wall_seconds", 0) for r in records),
        "worker_peak_bytes": max((r["worker_peak_bytes"] for r in records if r["worker_peak_bytes"]), default=None),
        "archived_cgroup_peak_bytes": max(
            (r["archived_cgroup_peak_bytes"] for r in records if r.get("archived_cgroup_peak_bytes")), default=None),
        "work": None if records[0]["arm"] == "G0" else sum(r["work"] or 0 for r in records),
        "gateway_calls": len(calls), "gateway_tokens": sum((c.get("usage") or {}).get("total_tokens", 0) for c in calls),
        "gateway_latency_seconds": sum(c["latency_ms"] or 0 for c in calls) / 1000,
        "families": dict(Counter(c["spec"]["family"] for c in cand)),
        "stops": dict(Counter(r["stop"] for r in records if r["stop"])),
    }


def counterfactual(row, rule):
    if row["stop"] not in {"model_stop", "deterministic_opportunity_stop"} or len(row["candidates"]) != 1:
        return None
    if not rule or len(rule["candidates"]) != 2 or not rule["selected"]:
        return None
    first, other, alternative = row["candidates"][0], *rule["candidates"]
    if first.get("status") != "validated" or other.get("status") != "validated":
        return None
    keys = ("parent_checkpoint_sha256", "parent_optimizer_sha256", "fit_sha256", "validation_sha256")
    if any(first[k] != other[k] for k in keys) or sequence.execution_key(first["spec"]) != sequence.execution_key(other["spec"]):
        return None
    if first["component"]["main"]["sha256"] != other["component"]["main"]["sha256"]:
        return None
    assert alternative["parent_checkpoint_sha256"] == first["parent_checkpoint_sha256"]
    assert alternative["spec"]["epochs"] <= 10 - first["spec"]["epochs"]
    return {
        "task": row["task"], "round": row["round"], "stop_arm": row["arm"],
        "stop_rmse": row["selected"]["rmse"], "rule_rmse": rule["selected"]["rmse"],
        "missed_rmse_reduction": max(0, row["selected"]["rmse"] - rule["selected"]["rmse"]),
        "alternate_eligible": alternative["eligible_locally"], "alternate_spec": alternative["spec"],
        "alternate_cpu_seconds": alternative["cpu_seconds"], "alternate_wall_seconds": alternative["wall_seconds"],
        "first_checkpoint_sha256": first["component"]["main"]["sha256"],
        "source": row["source"], "comparison": rule["source"],
    }


def select(matched, protocol):
    result = {}
    for task, rounds in protocol["matched_rounds"].items():
        grid = {(r["round"], r["arm"]): r for r in matched if r["task"] == task}
        rows = list(grid.values())
        checks = ("train_file_sha256", "validation_file_sha256")
        for number in rounds:
            state = [r for r in rows if r["round"] == number]
            assert len({r["parent_sha256"] for r in state}) <= 1
            assert all(r["parent_inventory"] == state[0]["parent_inventory"] for r in state)
            assert all(len({r["projection"][key] for r in state}) <= 1 for key in checks)
        live = {}
        comparisons = {}
        ready = [r for r in rows if r["selected"]]
        for arm in protocol["matched_arms"]:
            for control in ("G0", "G1", "H1-noQwen"):
                paired = [(a, b) for n in rounds if (a := grid.get((n, arm))) and
                          (b := grid.get((n, control))) and a["selected"] and b["selected"]]
                gains = [b["selected"]["rmse"] - a["selected"]["rmse"] for a, b in paired]
                threshold = protocol["win_tie_absolute_tolerance"]
                comparisons[f"{arm}/{control}"] = {
                    "mean_rmse_reduction": mean(gains) if gains else None, "paired_gains": gains,
                    "wins": sum(x > threshold for x in gains), "ties": sum(abs(x) <= threshold for x in gains),
                    "losses": sum(x < -threshold for x in gains),
                }
                if arm in protocol["chain_protocol"]["eligible_live_arms"] and control == "G1" and len(paired) == 3:
                    if (mean(gains) > 0 and any(a["promoted"] for a, _ in paired) and
                            all(gain > -.05 * b["selected"]["rmse"] for gain, (_, b) in zip(gains, paired))):
                        live[arm] = mean(gains)
        result[task] = {"recorded": len(rows), "complete": len(ready), "comparisons": comparisons,
                        "chain_arm": max(live, key=live.get, default=None), "qualified_live": live}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--p3", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    groups = {name: [flatten(p, root) for p in sorted(root.glob(pattern))] for name, pattern in (
        ("matched_initial", "matched/*/r*/*/round-*.json"),
        ("matched_retry", "matched-retry/*/r*/*/round-*.json"), ("chain", "chain/*/*/round-*.json"),
        ("opportunity", "opportunity/*/r*/*/round-*.json"),
        ("opportunity_retry", "opportunity-retry/*/r*/*/round-*.json"), ("compatibility", "compat-verified/*/round-*.json"))}
    pairs = {(r["task"], r["round"], r["arm"]): r for r in groups["matched_initial"]}
    for retry in groups["matched_retry"]:
        key = (retry["task"], retry["round"], retry["arm"])
        original = pairs.get(key)
        if original is not None:
            assert not original["completed"]
            assert original["parent_inventory"] == retry["parent_inventory"]
            assert original["projection"] == retry["projection"]
        if retry["completed"]:
            pairs[key] = retry
    groups["matched"] = list(pairs.values())
    metrics = {}
    for name, rows in groups.items():
        metrics[name] = {}
        for task, arm in sorted({(r["task"], r["arm"]) for r in rows}):
            cohort = sorted((r for r in rows if (r["task"], r["arm"]) == (task, arm)), key=lambda r: r["round"])
            if name == "chain":
                for p, c in zip(cohort, cohort[1:]):
                    assert p["round"] + 1 == c["round"]
                    assert p["selected"]["checkpoint_sha256"] == c["parent_sha256"]
                    assert p["selected_id"] == c["parent_id"]
                    if arm != "G0":
                        assert c["inherited"]["optimizer_verified"]
            metrics[name][f"{task}/{arm}"] = aggregate(cohort)
    rule_runs = {(r["task"], r["round"]): r for r in groups["matched"] if r["arm"] == "G1"}
    counterfactuals = [c for r in groups["opportunity"] + groups["opportunity_retry"]
                       if (c := counterfactual(r, rule_runs.get((r["task"], r["round"]))))]
    p3_questions = [json.loads(line) for line in (args.p3 / "specialty-eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(p3_questions) == 9
    specialty = []
    cases = {
        ("B", "O1"): ("feedback_revision", "Identify the first natural MLP result, then compare the executed ensemble revision's device risk and actual incumbent."),
        ("B", "O2"): ("opportunity_cost", "Use only the observed two-candidate comparator to price the stopped second experiment."),
        ("C", "G2"): ("model_selection", "Distinguish a safe improvement versus its own parent from the frozen and equal-budget policies."),
        ("C", "G3"): ("evidence_attribution", "Distinguish candidate-one measured feedback, candidate-two execution, and the complete deployed predictor."),
        ("C", "O3"): ("rule_attribution", "Determine whether the opportunity flag forced continuation. Explain the selected HGB blend, FD errors and actual gain."),
    }
    rubric = {"C": "Use all FD groups and signed high-estimate risk of the full deployed predictor.",
              "B": "Use device-specific vetoes, condition coverage and long-life signed deviation."}
    for r in groups["matched"] + groups["opportunity"] + groups["opportunity_retry"]:
        if (not any(c.get("ok") for c in r["raw_calls"]) and r["arm"] != "O2") or not r["selected"]:
            continue
        stage_two = [s for s in r["stages"] if s["stage"] == 2 and s["feedback_available"]]
        ability, question = cases.get(
            (r["task"], r["arm"]), ("legal_plan", "Separate first and repaired schema validity from measured model performance."))
        specialty.append({"ability": ability, "task": r["task"], "original_state": f'{r["task"]}/R{r["round"]:02d}/{r["parent_sha256"]}',
                          "partition": "development_evaluation", "source": r["source"],
                          "source_sha256": r["source_sha256"], "raw": r["raw_calls"],
                          "check": question, "partition_key": [r["task"], r["round"], r["parent_sha256"]],
                          "rubric": rubric[r["task"]], "has_feedback": bool(stage_two),
                          "legal_revision": bool(stage_two and stage_two[0]["plan"]),
                          "actual_promotion": r["promoted"], "error_codes": r["validation_errors"],
                          "preference_label": None})
    summary = {"metrics": metrics, "selection": select(groups["matched"], load(root / "preregistered.json")),
               "counterfactuals": counterfactuals, "specialty": {"p3_items": len(p3_questions), "new_items": len(specialty),
               "source_partition": "evaluation only; chains grouped by task and arm in audited trajectories", "training_labels": 0}}
    for name, data in (("aggregate-audit.json", summary), ("audited-trajectories.json", groups),
                       ("specialty-eval.json", {"p3_items": p3_questions, "bc_items": specialty})):
        (root / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["selection"], ensure_ascii=True))


if __name__ == "__main__":
    main()
