"""Export auditable R31-P2 development trajectories and matched comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

from r17_qwen import qwen_live
from baselines import r31_experiment as pilot, r31_sequence as sequence


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(qwen_live.canonical_json(value).encode("utf8")).hexdigest()


def gateway_calls(root, state_dir, row):
    for call in row["calls"]:
        path = (state_dir / "model-evidence" / "raw" / f"batch-{call['batch']}"
                / f"{call['call_seq']:02d}_{call['label']}.json")
        raw = read(path)
        result = raw["gateway_result"]
        assert digest(raw["messages"]) == call["messages_sha256"]
        assert hashlib.sha256((result.get("text") or "").encode("utf8")).hexdigest() == call["text_sha256"]
        assert call["evidence_class"] == "REAL_GATEWAY" and raw["call_seq"] == call["call_seq"]
        user_body = raw["messages"][1]["content"].rsplit("\n", 1)[1]
        packet = json.loads(user_body)
        if "experience" in packet:
            assert all(0 < item["round"] < row["round"] for item in packet["experience"]["matches"])
        yield {**call, "path": path.relative_to(root).as_posix(), "sha256": pilot.digest(path),
               "request": raw["messages"], "response": result.get("text")}


def trajectory(root, path):
    row = read(path)
    trial = row.get("r31_experiment") or {}
    stages = (trial.get("sequence") or {}).get("stages", [])
    active = row.get("selected_metrics")
    parent = row.get("local_public_parent")
    projection = row["projection"]
    assert projection["scope"] == "A_SIMULATED" and projection["terminal_rows_exposed_to_harness"] == 0
    calls = list(gateway_calls(root, path.parents[1], row))
    train_cpu = sum(c["cpu_seconds"] for c in trial.get("candidates", []))
    train_wall = sum(c["wall_seconds"] for c in trial.get("candidates", []))
    if row["arm"] == "G0" and (events := path.with_name("events.jsonl")).exists():
        for line in events.read_text(encoding="utf8").splitlines():
            if '"event": "round_stage_duration"' not in line:
                continue
            event = json.loads(line)
            if event.get("stage") == "main_training":
                train_cpu += event.get("process_cpu_seconds") or 0.
                train_wall += event.get("wall_seconds") or 0.
    raw_planning = next(iter(path.parent.glob("work/*/r31-planning.json")), None) if not stages else None
    result = {
        "schema": "zhixun.r31.p2.trajectory/1", "scope": "A_SIMULATED_PUBLIC_DEVELOPMENT",
        "round": row["round"], "task": row["task"], "arm": row["arm"], "retrieval": row["retrieval"],
        "source": {"path": path.relative_to(root).as_posix(), "sha256": pilot.digest(path)},
        "projection": projection, "parent_checkpoint": row["parent_checkpoint_sha256"],
        "stages": stages, "candidate_results": trial.get("candidates", []),
        "unfinished_planning": read(raw_planning) if raw_planning is not None else None,
        "fixed_policy_candidate": row.get("local_public_candidate") if row["arm"] == "G0" else None,
        "calls": calls, "eligibility": {"real_gateway": bool(calls) and all(x["ok"] for x in calls),
                                         "host_round_completed": row["completed"],
                                         "schema_validated": bool(trial.get("plan")),
                                         "has_executed_candidate": any(c["status"] == "validated"
                                                                       for c in trial.get("candidates", []))},
        "reward_evidence": {
            "parent": parent, "active": active,
            "active_delta_fixed6": active["macro_f1_fixed6"] - parent["macro_f1_fixed6"] if active and parent else None,
            "promoted": row.get("promoted"), "gate_passed": row.get("deterministic_guard_passed"),
            "gate_reason": row.get("candidate_guard_reason"), "error": row["error"],
            "work_used": (trial.get("sequence") or {}).get("work_used"),
            "candidate_cpu_seconds": train_cpu, "candidate_wall_seconds": train_wall,
            "worker_cpu_seconds": row["cpu_seconds"], "worker_wall_seconds": row["wall_seconds"],
            "worker_lifetime_peak_rss_bytes": row["lifetime_peak_rss_bytes"],
            "gateway_total_tokens": sum(c["usage"]["total_tokens"] for c in calls),
            "gateway_latency_ms": sum(c["latency_ms"] or 0 for c in calls),
        },
    }
    for candidate in result["candidate_results"]:
        assert "sha256:" + candidate["parent_checkpoint_sha256"] == row["parent_checkpoint_sha256"]
        assert candidate["fit_sha256"] != candidate["validation_sha256"]
        assert candidate["parent_optimizer_sha256"]
    return result


def stage_plan(row, slot):
    stages = row["stages"]
    if len(stages) < slot:
        return None
    return stages[slot - 1]["planning"]["plan"]


def action_key(plan):
    if plan is None:
        return None
    return tuple(sequence.execution_key(x) for x in plan["candidates"])


def comparison(blind, full):
    ids_equal = all(blind["projection"][key] == full["projection"][key]
                    for key in ("train_file_sha256", "validation_file_sha256"))
    assert ids_equal and blind["parent_checkpoint"] == full["parent_checkpoint"]
    a, b = stage_plan(blind, 1), stage_plan(full, 1)
    matching = (a is not None and b is not None and action_key(a) == action_key(b)
                and blind["candidate_results"] and full["candidate_results"]
                and blind["candidate_results"][0]["status"] == full["candidate_results"][0]["status"] == "validated"
                and blind["candidate_results"][0]["component"]["main"]["sha256"]
                == full["candidate_results"][0]["component"]["main"]["sha256"]
                and (blind["candidate_results"][0]["component"]["aux"] or {}).get("files")
                == (full["candidate_results"][0]["component"]["aux"] or {}).get("files"))
    follow_blind, follow_full = stage_plan(blind, 2), stage_plan(full, 2)
    b0 = full["stages"][0]["outcome"] if full["stages"] else None
    same_hypothesis = bool(a and b and a["hypothesis"] == b["hypothesis"])
    matched_work = blind["reward_evidence"]["work_used"] == full["reward_evidence"]["work_used"]
    return {
        "round": full["round"], "first_executed_artifact_match": bool(matching),
        "first_hypothesis_text_match": same_hypothesis,
        "feedback_cited": bool(follow_full and "experiment_feedback" in follow_full["evidence_ids"]),
        "valid_blind_followup": follow_blind is not None, "valid_full_followup": follow_full is not None,
        "feedback_changed_action_or_executed_config": (action_key(follow_blind) != action_key(follow_full)
                                                       if follow_blind is not None and follow_full is not None else None),
        "full_followup_trained": any(c["slot"] == 2 and c["status"] == "validated" for c in full["candidate_results"]),
        "first_outcome": b0,
        "blind_followup": follow_blind, "full_followup": follow_full,
        "matched_realized_work": matched_work,
        "preference_eligible": bool(matching and same_hypothesis and matched_work and follow_blind and follow_full
                                    and blind["eligibility"]["host_round_completed"]
                                    and full["eligibility"]["host_round_completed"]
                                    and blind["eligibility"]["real_gateway"] and full["eligibility"]["real_gateway"]),
        "blind_active_delta": blind["reward_evidence"]["active_delta_fixed6"],
        "full_active_delta": full["reward_evidence"]["active_delta_fixed6"],
        "blind_source": blind["source"], "full_source": full["source"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    root = args.run_root
    paths = sorted(root.glob("r[0-9][0-9]/*/round-*.json"))
    paths.extend(sorted(root.glob("r[0-9][0-9]/r[0-9][0-9]/*/round-*.json")))
    if not paths:
        raise ValueError("no run results")
    rows = [trajectory(root, path) for path in paths]
    index = {(row["round"], row["arm"]): row for row in rows}
    matched = [comparison(index[n, "G2"], index[n, "G3"])
               for n in sorted({row["round"] for row in rows}) if (n, "G2") in index and (n, "G3") in index]
    with (root / "trajectories.jsonl").open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(pilot.canonical(row) + "\n")
    pilot.json_file(root / "matched_feedback.json", matched)
    for number in sorted({r["round"] for r in rows}):
        peers = [r for r in rows if r["round"] == number]
        assert len({r["parent_checkpoint"] for r in peers}) == 1
        for key in ("train_file_sha256", "validation_file_sha256", "protocol_sha256"):
            assert len({r["projection"][key] for r in peers}) == 1
    pilot.json_file(root / "trajectory_quality.json", {
        "round_records": len(rows), "gateway_raw_records_hash_verified": sum(len(r["calls"]) for r in rows),
        "host_completed": sum(r["eligibility"]["host_round_completed"] for r in rows),
        "real_schema_validated_executions": sum(r["eligibility"]["real_gateway"]
                                               and r["eligibility"]["schema_validated"]
                                               and r["eligibility"]["has_executed_candidate"] for r in rows),
        "preference_eligible_pairs": sum(x["preference_eligible"] for x in matched),
        "terminal_rows": 0, "suggested_use": "review before training; preserve failed and rejected episodes",
        "reward": "observed components only; no preference or scalar reward label assigned",
    })


if __name__ == "__main__":
    main()
