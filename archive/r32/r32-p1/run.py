"""R32-P1 fixed-state research runner using the R31 SDK and PyTRiO."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for directory in ("scripts", "platform_sdk", "platform_sdk/sdk"):
    sys.path.insert(0, str(ROOT / directory))

import run_r31_p3 as gas
import run_r31_p4 as rul
from baselines import r31_hybrid, r31_sequence as sequence
from baselines.model import Model
from run_r20_replay import R20_PROTOCOL_SHA256, ReplayHost, id_sha
from knowledge import retrieve

STATES = {"A": 5, "B": 5, "C": 4}
ARMS = ("G0", "G1", "G2", "G3", "G4")
LIVE = ARMS[:3]
pilot, pair = gas.pilot, gas.p2.pair


def release(task, event, historical):
    folder = ROOT / "configs/data_protocols/r20-frozen-v2"
    protocol = folder / "r20_data_protocol.json"
    assert pilot.digest(protocol) == R20_PROTOCOL_SHA256
    spec = rul.read(protocol)["task"][task]
    frozen = spec["profiles"]["high_utilization"]["rounds"][event - 1]
    if task == "A":
        case = historical / f"r31-p3/matched/r{event:02d}/G2"
        proof = rul.read(case / f"round-{event:02d}.json")["projection"]
        directory = case / f"projection-{event:02d}"
    else:
        directory = historical / f"r31-p4/projections/{task}/r{event:02d}"
        proof = rul.read(directory / "release.json")["proof"]
    assert proof["terminal_rows_exposed_to_harness"] == 0
    assert proof["protocol_sha256"] == R20_PROTOCOL_SHA256
    assert proof["round"] == event and proof["scope"] == "A_SIMULATED"
    manifest = folder / spec["manifest"]
    assert pilot.digest(manifest) == spec["manifest_sha256"]
    with manifest.open(encoding="utf8", newline="") as handle:
        terminal = {row["sample_id"] for row in csv.DictReader(handle, delimiter="\t") if row["final_score"]}
    paths = {role: directory / f"{role}.jsonl" for role in ("train", "validation")}
    for role, key, size in (("train", "fit_id_sha256", "cumulative_fit_rows"),
                            ("validation", "valid_id_sha256", "validation_rows")):
        assert proof[key] == frozen[key] and proof[size] == frozen[size]
        assert pilot.digest(paths[role]) == proof[f"{role}_file_sha256"]
        with paths[role].open("rb") as handle:
            ids = {json.loads(line)["id"] for line in handle}
        assert len(ids) == frozen[size] and id_sha(ids) == frozen[key] and not ids & terminal
    return spec, paths, proof


def run(args):
    task, arm = args.task, args.arm
    event = STATES[task]
    spec, paths, proof = release(task, event, args.historical)
    archive = args.r30 / f"{task}-on"
    checkpoint = archive / "initial/checkpoint.npz"
    if pilot.digest(checkpoint) != spec["R1"]["checkpoint_sha256"]:
        raise ValueError("Frozen R20 initial artifact differs")
    root = args.output.resolve()
    root.mkdir(parents=True)
    resources = pair.cap_local_process()
    host = ReplayHost(SimpleNamespace(package=checkpoint.parent, checkpoint=checkpoint,
                                       task=task, model=Model.load(checkpoint)), root)
    if task == "A":
        gas.fixed_parent(host, archive, event)
    else:
        rul.seed_round(host, archive, task, event)
    pilot.json_file(root / "conditions.json", {
        "task": task, "arm": arm, "round": event, "scope": "A_SIMULATED",
        "parent_files": host.artifacts[host.parent_id].files,
        "projection": proof, "resources": resources, "limits": rul.BOUNDS, "seed": 0,
    })
    args.output = root
    args.retrieval_ids = []
    original = sequence.run
    def with_history(rnd, parent, parent_model, cap, evidence, *rest, **kwargs):
        if arm in LIVE:
            evidence = {**evidence, "history": {"legacy": [], "planning_feedback": []}}
            kwargs["retrieval"] = "similar" if arm == "G1" else "none"
            if arm == "G2":
                releases = spec["profiles"]["high_utilization"]["rounds"]
                matches = retrieve(args.knowledge, cap, proof, prior_releases=releases[:event - 1])
                args.retrieval_ids.extend(row["id"] for row in matches)
                evidence["experience"] = {"method": "audited_project_methods", "matches": matches}
        elif arm == "G4":
            # Control for the sequential execution route used by G0-G2.
            if task == "A":
                initial = r31_hybrid._rule_plan(r31_hybrid._fixed(cap, "natural"), "Registered natural baseline.")
                alternate = r31_hybrid._rule_plan(r31_hybrid._fixed(cap, "boundary_quota"),
                                                   "Registered distinct boundary-quota alternative.")
            else:
                initial, alternate = r31_hybrid.rul_plan(cap), r31_hybrid.rul_plan(cap, challenger=True)
            kwargs.update(retrieval="none", initial_plan=initial, followup="rule", rule_followup=alternate,
                          forbidden=(), expose_opportunity=False, inspect_fact=False)
        return original(rnd, parent, parent_model, cap, evidence, *rest, **kwargs)

    provider = None
    if arm in LIVE:
        pair.qwen_live.assert_live_enabled()
        provider = pair.qwen_live.build_provider(pair.qwen_live.MODELS["27b"], max_tokens=1536,
                                                  thinking=False, max_calls=8, timeout_s=85,
                                                  total_tokens=50000, seed=0)
        provider.config["bridge_overhead_s"] = 10
    runner_arm = "R32-G0" if arm == "G0" else arm
    args.arm = runner_arm
    if task == "A":
        gas.ARMS[runner_arm] = "sequence_full" if arm in LIVE else "rules_budget"
        gas.PLANNER_TOKEN_LIMIT = 1536
    else:
        rul.ARMS[runner_arm] = "sequence_full" if arm in LIVE else "rules_budget" if arm == "G3" else "rul_noqwen"
    sequence.run = with_history
    try:
        row = (gas.run_round(host, root, event, paths, proof, runner_arm, provider) if task == "A"
               else rul.run_round(args, host, event, paths, proof, provider))
    finally:
        sequence.run = original
    row["arm"] = arm
    row["r32_retrieval_ids"] = list(dict.fromkeys(args.retrieval_ids))
    pilot.json_file(root / f"round-{event:02d}.json", row)
    return 0 if row["completed"] and (arm not in LIVE or any(call["ok"] for call in row["calls"])) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "r30", "knowledge", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", choices=STATES, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
