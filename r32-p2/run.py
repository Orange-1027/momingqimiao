"""Run preregistered expert and matched R32-P2 policies with the frozen SDK."""
import argparse
import importlib.util
import os
import shutil
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "r32-p1"))
loader = importlib.util.spec_from_file_location("r32_p1_runner", ROOT / "r32-p1/run.py")
p1 = importlib.util.module_from_spec(loader)
loader.loader.exec_module(p1)
from baselines import r31_rul
from run_r20_replay import Protocol


DESIGN = p1.rul.read(Path(__file__).with_name("design.json"))
LIVE = ("Q0", "QK", "QL")
FIXED = ("E", "X", "S", "F")
ARMS = (*FIXED, "R", *LIVE)
ADAPTER_ENV = "ZHIXUN_R32_P2_ADAPTER"


def expert_plan(cap, key):
    task = cap["dataset"]
    registered = DESIGN["expert"][task]
    family, sampling, epochs, lr = registered[key]
    if "all" in cap["unavailable"] or sampling in cap["unavailable"] or family in cap["unavailable"]:
        return None
    gain_field = "expected_macro_f1_gain" if task == "A" else r31_rul.GAIN
    gain = {"A": .005, "B": 1.0, "C": .1}[task]
    spec = {"family": family, "features": cap["features"]["id"],
            "fit": "authorized_cumulative_fit" if task == "A" else r31_rul.TRAIN_SCOPE,
            "sampling": sampling, "epochs": epochs, "learning_rate": lr,
            "history_share": .35 if sampling == "batch_replay" else None, gain_field: gain,
            "risk": "Apply every existing paired risk guard and retain the incumbent on rejection."}
    work = epochs + cap["registry"]["planner"][family]["aux_cost"]
    hypothesis = registered["hypothesis"] if key == "first" else (
        f"Measure {family} with {sampling} against the same parent and quantify deployment risk.")
    return {"schema": p1.pilot.SCHEMA, "action": "TRAIN", "diagnosis": registered["diagnosis"],
            "hypothesis": hypothesis, "evidence_ids": ["incumbent", "capability"],
            "estimated_work_units": work, "candidates": [spec], "candidate_count": 1}


def stop(reason):
    return {"schema": p1.pilot.SCHEMA, "action": "WAIT", "diagnosis": reason,
            "hypothesis": "Preserve the feasible incumbent unless a distinct registered intervention is available.",
            "evidence_ids": ["incumbent", "capability"], "estimated_work_units": 0,
            "candidates": [], "candidate_count": 0}


def run(args):
    task, event, arm = args.task, args.event, args.arm
    if task == "A" and event == 2:
        if not args.a2_projection:
            raise ValueError("Prepare the pinned A round-2 projection first")
        spec, paths, proof = authorized_a2(args.a2_projection)
    else:
        spec, paths, proof = p1.release(task, event, args.historical)
    archive = args.r30 / f"{task}-on"
    initial = archive / "initial/checkpoint.npz"
    if p1.pilot.digest(initial) != spec["R1"]["checkpoint_sha256"]:
        raise ValueError("R20 initial checkpoint mismatch")
    root = args.output.resolve()
    root.mkdir(parents=True)
    resources = p1.pair.cap_local_process()
    host = p1.ReplayHost(SimpleNamespace(package=initial.parent, checkpoint=initial,
                                         task=task, model=p1.Model.load(initial)), root)
    if task == "A":
        p1.gas.fixed_parent(host, archive, event)
    else:
        p1.rul.seed_round(host, archive, task, event)
    p1.pilot.json_file(root / "conditions.json", {
        "task": task, "round": event, "arm": arm, "projection": proof, "resources": resources,
        "parent_files": host.artifacts[host.parent_id].files, "limits": p1.rul.BOUNDS, "seed": 0,
        "registration_sha256": p1.pilot.digest(Path(__file__).with_name("design.json")),
        "adapter_applied": arm == "QL",
        "development_extension": (p1.pilot.digest(Path(__file__).with_name("development.json"))
                                  if args.development_eval else None),
    })
    provider, retrieval_ids, sequence = None, [], p1.sequence
    if arm in LIVE:
        p1.pair.qwen_live.assert_live_enabled()
        provider = p1.pair.qwen_live.build_provider(p1.pair.qwen_live.MODELS["27b"], max_tokens=1536,
                                                    thinking=False, max_calls=8, timeout_s=85, seed=0)
        provider.config["bridge_overhead_s"] = 10
        if arm == "QL":
            if not os.environ.get(ADAPTER_ENV):
                raise ValueError("Set the R32-P2 sampler adapter URI")
            provider.config["adapter_path_env"] = ADAPTER_ENV
    original = sequence.run

    def execute(rnd, parent, model, cap, evidence, *rest, **kwargs):
        if arm in LIVE:
            evidence = {**evidence, "history": {"legacy": [], "planning_feedback": []}}
            kwargs["retrieval"] = "none"
            if arm == "QK":
                releases = spec["profiles"]["high_utilization"]["rounds"]
                matches = p1.retrieve(args.knowledge, cap, proof, prior_releases=releases[:event - 1])
                evidence["experience"] = {"method": "audited_project_methods", "matches": matches}
                retrieval_ids.extend(x["id"] for x in matches)
        elif arm in FIXED:
            key = "alternative" if arm == "X" else "revision" if arm == "F" else "first"
            primary = expert_plan(cap, key) or stop("Pre-registered action unavailable.")
            revision = expert_plan(cap, "revision") if arm == "E" else None
            kwargs.update(initial_plan=primary, followup="rule" if revision else "off",
                          rule_followup=revision, retrieval="none", forbidden=(),
                          expose_opportunity=False, inspect_fact=False)
        return original(rnd, parent, model, cap, evidence, *rest, **kwargs)

    args.output = root
    mode = "sequence_full" if arm in LIVE else "rules_budget"
    if task == "A":
        p1.gas.ARMS[arm] = mode
        p1.gas.PLANNER_TOKEN_LIMIT = 1536
    else:
        p1.rul.ARMS[arm] = mode
    sequence.run = execute
    try:
        row = (p1.gas.run_round(host, root, event, paths, proof, arm, provider) if task == "A"
               else p1.rul.run_round(args, host, event, paths, proof, provider))
    finally:
        sequence.run = original
    row["r32_retrieval_ids"] = list(dict.fromkeys(retrieval_ids))
    p1.pilot.json_file(root / f"round-{event:02d}.json", row)
    return 0 if row["completed"] and (arm not in LIVE or any(c["ok"] for c in row["calls"])) else 1


def authorized_a2(directory):
    from csv import DictReader

    folder = ROOT / "configs/data_protocols/r20-frozen-v2"
    source = folder / "r20_data_protocol.json"
    assert p1.pilot.digest(source) == p1.R20_PROTOCOL_SHA256
    spec = p1.rul.read(source)["task"]["A"]
    proof = p1.rul.read(directory / "release.json")
    frozen = spec["profiles"]["high_utilization"]["rounds"][1]
    assert proof["round"] == 2 and proof["terminal_rows_exposed_to_harness"] == 0
    assert proof["profile"] == "high_utilization" and proof["protocol_sha256"] == p1.R20_PROTOCOL_SHA256
    manifest = folder / spec["manifest"]
    assert p1.pilot.digest(manifest) == spec["manifest_sha256"]
    with manifest.open(encoding="utf8", newline="") as handle:
        terminal = {row["sample_id"] for row in DictReader(handle, delimiter="\t") if row["final_score"]}
    paths = {}
    for role, key in (("train", "fit_id_sha256"), ("validation", "valid_id_sha256")):
        path = directory / (role + ".jsonl")
        assert p1.pilot.digest(path) == proof[f"{role}_file_sha256"]
        ids = {row["id"] for row in p1.rul.p2.read_jsonl(path)}
        assert not ids & terminal and p1.id_sha(ids) == frozen[key] == proof[key]
        paths[role] = path
    return spec, paths, proof


def prepare_a2(directory, baseline, data):
    protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization", "A", baseline, data)
    for event in (1, 2):
        episode = directory / f"r{event:02d}"
        paths, proof = protocol.project(event, episode)
        for role, source in paths.items():
            destination = episode / (role + ".jsonl")
            if source.resolve() != destination.resolve():
                shutil.copyfile(source, destination)
        p1.pilot.json_file(episode / "release.json", proof)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for path in ("output", "historical", "r30", "knowledge"):
        ap.add_argument("--" + path, type=Path, required=True)
    ap.add_argument("--a2-projection", type=Path)
    ap.add_argument("--development-eval", action="store_true")
    ap.add_argument("--task", choices=DESIGN["stages"], required=True)
    ap.add_argument("--event", type=int, required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    args = ap.parse_args()
    if args.event not in DESIGN["stages"][args.task]:
        ap.error("This state is outside the pre-registered study")
    if args.development_eval and (args.task, args.event) != ("A", 6):
        ap.error("The additional development replay is registered only for A round 6")
    if args.arm in LIVE and args.task not in DESIGN["heldout_tasks"] and not args.development_eval:
        ap.error("A/B are assigned to development of demonstrations")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
