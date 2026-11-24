"""Replay a G3 follow-up from its real first candidate with a fresh Gateway call."""
import argparse
import json
from pathlib import Path
import time

import psutil

from baselines import r31_experiment as pilot, r31_sequence as sequence
from baselines.data import read_dataset
from contest_harness.errors import HarnessError
from export_r31_p2_trajectories import trajectory
from run_r20_replay import Protocol
from run_r31_p2 import evidence_dirs, make_round, pair
import trial2_policy


def replay(root, path, args, protocol, provider):
    stored = trajectory(root, path)
    stages = stored["stages"]
    if len(stages) != 2 or not stages[1]["planning"]["plan"] or not stages[0]["outcome"]:
        return None
    original = stages[0]["planning"]["plan"]
    full = stages[1]["planning"]["plan"]
    call_id = next(x["call_id"] for x in stages[1]["planning"]["attempts"] if "call_id" in x)
    call_number = int(call_id.rsplit("-", 1)[1])
    observed = next(x for x in stored["calls"] if x["call_seq"] == call_number)
    request = observed["request"]
    before, data = request[1]["content"].rsplit("\n", 1)
    packet = json.loads(data)
    if "experiment_feedback" not in packet:
        raise ValueError("no full feedback block")
    expected = packet.pop("experiment_feedback")
    assert expected == stages[0]["outcome"] and packet["previous_experiment"]["hypothesis"] == original["hypothesis"]
    if args.with_feedback:
        packet["experiment_feedback"] = sequence.review_feedback(stored["candidate_results"][0], stored["round"])
    number = stored["round"]
    out = args.output / f"r{number:02d}"
    out.mkdir()
    projection_root = path.parents[2] / f"projection-{number:02d}"
    paths = {key: projection_root / f"{key}.jsonl" for key in ("train", "validation")}
    for key, value in paths.items():
        if not value.is_file():
            paths[key] = protocol.official[key]
        assert pilot.digest(paths[key]) == stored["projection"][f"{key}_file_sha256"]
    rnd = make_round(protocol, args.frozen_r30, out, number, paths, stored["projection"], "blind-replay", provider)
    assert rnd.parent.checkpoint_sha256 == stored["parent_checkpoint"]
    system_start = f"Task A round {number}. "
    system_end = " Only the current authorized FIT can be used to train. Public validation is for assessment."
    system_text = request[0]["content"]
    assert system_text.startswith(system_start) and system_text.endswith(system_end)
    rnd.prompt = system_text[len(system_start):-len(system_end)]
    cap = packet["capability"]
    first_key = sequence.execution_key(original["candidates"][0])

    def different(plan):
        if args.grounded and (problem := sequence.check_review(plan, packet)):
            return problem
        if plan["candidates"] and sequence.execution_key(plan["candidates"][0]) == first_key:
            return "duplicate_of_first_stage"
        return None

    path = out / "planning.json"
    started = time.monotonic()
    deadline = started + rnd.wall_seconds
    try:
        blind = pilot.planner_request(rnd, cap, packet, path, deadline=deadline,
                                      instruction=sequence.FORMAT + sequence.FOLLOWUP + (sequence.REVIEW if args.grounded else ""),
                                      neutral=True, extra_check=different, review=args.grounded)
    except HarnessError:
        blind = json.loads(path.read_bytes())
    plan = blind["plan"]
    extra = []
    if plan and plan["action"] == "TRAIN":
        checkpoint = rnd.parent.artifact.checkpoint_path()
        parent = pair.submission.r27_aux.load_checkpoint_predictor(checkpoint)
        prepared = tuple(read_dataset(paths[key], "classification", parent.meta["classes"], parent.meta["paths"])
                         for key in ("train", "validation"))
        extra, _ = pilot.run_candidates(rnd, checkpoint, parent, cap, plan, prepared, out,
                                        lambda: trial2_policy.training_window(rnd, started), start_slot=2)
    calls = rnd.shim.records if rnd.shim else []
    if calls and not args.grounded:
        first_call = calls[0]
        raw_path = (args.output / "model-evidence" / "raw" / f"batch-{first_call['batch']}"
                    / f"{first_call['call_seq']:02d}_{first_call['label']}.json")
        comparison = json.loads(raw_path.read_bytes())
        expected_prefix = before.replace(pilot.canonical(sorted([*packet, "experiment_feedback"])),
                                         pilot.canonical(sorted(packet)), 1)
        assert comparison["messages"] == [request[0], {**request[1], "content": expected_prefix + "\n" + pilot.canonical(packet)}]
    full_id = tuple(sequence.execution_key(x) for x in full["candidates"])
    blind_id = tuple(sequence.execution_key(x) for x in plan["candidates"]) if plan else None
    result = {"scope": "A_SIMULATED local followup replay", "round": number, "receipt_source": "fresh_real_gateway",
              "grounded": args.grounded, "treatment": "full_feedback" if args.with_feedback else "no_feedback",
              "replay_feedback": packet.get("experiment_feedback"),
              "anchor_source": stored["source"], "anchor_first_spec": original["candidates"][0],
              "anchor_hypothesis": original["hypothesis"], "anchor_artifact_sha256": (
                  stored["candidate_results"][0].get("component") or {}).get("main", {}).get("sha256"),
              "full_feedback_call": observed["messages_sha256"], "full_revision": full, "full_outcome": stages[1]["outcome"],
              "replay_planning_sha256": pilot.digest(path), "replay_revision": plan, "replay_outcomes": extra,
              "changed_action_or_config": blind_id != full_id if blind_id is not None else None,
              "same_realized_work": bool(plan and plan["estimated_work_units"] == full["estimated_work_units"]),
              "calls": calls}
    pilot.json_file(out / "result.json", result)
    print(number, result["treatment"], "grounded", args.grounded, bool(plan), result["changed_action_or_config"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "protocol-dir", "baseline", "data", "frozen-r30", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grounded", action="store_true")
    parser.add_argument("--with-feedback", action="store_true")
    parser.add_argument("--rounds", type=int, nargs="+")
    parser.add_argument("--cpu-pair", nargs=2, type=int)
    args = parser.parse_args()
    if args.with_feedback and not args.grounded:
        parser.error("--with-feedback requires --grounded")
    if args.cpu_pair:
        psutil.Process().cpu_affinity(args.cpu_pair)
    pair.cap_local_process()
    pair.qwen_live.assert_live_enabled()
    args.output.mkdir(parents=True)
    evidence_dirs(args.output)
    provider = pair.qwen_live.build_provider(pair.qwen_live.MODELS["27b"], max_tokens=1024, thinking=False,
                                             max_calls=12, timeout_s=95, total_tokens=60000)
    provider.config["bridge_overhead_s"] = 10
    protocol = Protocol(args.protocol_dir, "high_utilization", "A", args.baseline, args.data)
    paths = sorted(args.run_root.glob("r[0-9][0-9]/G3/round-*.json"))
    paths.extend(sorted(args.run_root.glob("r[0-9][0-9]/r[0-9][0-9]/G3/round-*.json")))
    results = [result for path in paths
               if (not args.rounds or int(path.stem[-2:]) in args.rounds)
               and (result := replay(args.run_root, path, args, protocol, provider)) is not None]
    pilot.json_file(args.output / "comparisons.json", results)


if __name__ == "__main__":
    main()
