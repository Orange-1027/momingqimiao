"""Record a fixed-parent expert study through the frozen R32-P2 SDK entry point."""
import argparse
import importlib.metadata
import importlib.util
from pathlib import Path
import platform
from types import SimpleNamespace

import ledger as l


def module():
    loader = importlib.util.spec_from_file_location("r32_p2_runner", l.ROOT / "r32-p2/run.py")
    result = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(result)
    return result


def environment():
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "joblib", "psutil", "pytrio", "swanlab"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "platform": platform.system(),
            "machine": platform.machine(), "packages": versions}


def plan_for(p2, args, design):
    p1 = p2.p1
    spec, _, projection = (p2.authorized_a2(args.a2_projection) if args.task == "A" and args.event == 2
                           else p1.release(args.task, args.event, args.historical))
    archive = args.r30 / f"{args.task}-on"
    if args.event == 1:
        parents = {"checkpoint.npz": "sha256:" + spec["R1"]["checkpoint_sha256"]}
    else:
        parents = p1.rul.archive_round(archive, args.event - 1)["selected_files"]
    source = spec["profiles"]["high_utilization"]["rounds"][:args.event]
    groups = sorted({group for row in source for group in row["new_fit_groups"] + row["validation_groups"]})
    case = design["states"][f"{args.task}:{args.event}"]
    arm = case["arms"][args.arm]
    return {"author": args.author, "task": args.task, "event": args.event,
            "partition": case["partition"], "research_key": case["research_key"],
            "diagnosis": case["diagnosis"], "hypothesis": arm["hypothesis"], "rationale": arm["rationale"],
            "state": case["state"], "intervention": arm["intervention"],
            "projection": projection, "source_groups": groups,
            "lineage_group": {"task": args.task, "origin": spec["R1"]["checkpoint_sha256"]},
            "seed": 0, "budget": p1.rul.BOUNDS, "environment": environment(),
            "study_sha256": l.digest(args.design), "arm_label": args.arm, "negative_control": arm.get("control", False),
            "parent_files": [{"path": name, "sha256": digest} for name, digest in parents.items()]}


def prepare_context(directory, cap, evidence):
    path = directory / "pre-execution.json"
    if not path.exists():
        context = {key: evidence[key] for key in ("incumbent", "round_goal", "drift")}
        # This part is written on entry to the sequence, before any candidate is fitted.
        context["captured_at"] = l.stamp()
        context["capability"] = cap
        l.write_new(path, context)


def save_artifacts(directory, native, receipt):
    candidates = []
    # Only declared model code or weights are considered here. Host state and projections stay local.
    for entry in (receipt.get("selected_metrics") or {}).get("files", []):
        if isinstance(entry, dict) and {"path", "sha256"} <= entry.keys():
            candidates.append(entry)
    chosen = receipt.get("selected_artifact_id")
    candidates_path = native / "artifacts" / (chosen or "_none")
    if candidates_path.is_dir():
        for file in sorted(candidates_path.iterdir()):
            if file.is_file() and file.suffix.lower() in {".npz", ".json", ".joblib", ".py", ".pkl"}:
                candidates.append({"path": file.relative_to(directory).as_posix(), "sha256": l.digest(file),
                                   "bytes": file.stat().st_size, "transfer": "approval_required"})
    return candidates


def run(args):
    p2 = module()
    case = l.load(args.design)
    plan = plan_for(p2, args, case)
    directory = l.register(args.runs, plan)
    native = directory / "sdk"
    l.write_new(directory / "intent.json", {"registration_sha256": l.digest(directory / "registration.json"),
                                          "attempt_started_at": l.stamp()})
    spec = plan["intervention"]
    base_mode = "R" if spec["kind"] == "frozen_rules" else "E" if spec.get("followup") else "S"
    prior, prior_plan = p2.p1.sequence.run, p2.expert_plan

    def guarded_sequence(rnd, parent, model, cap, evidence, *rest, **kw):
        prepare_context(directory, cap, evidence)
        return prior(rnd, parent, model, cap, evidence, *rest, **kw)

    def registered_candidate(cap, key):
        selected = spec.get("followup") if key == "revision" else spec
        if not selected:
            return None
        family, sampling, epochs, rate = (selected[k] for k in ("family", "sampling", "epochs", "learning_rate"))
        # Reuse the P2 candidate builder for exact SDK plan schema and work accounting.
        target = p2.DESIGN["expert"][args.task]
        saved = dict(target)
        try:
            target.update({key: [family, sampling, epochs, rate]}, diagnosis=plan["diagnosis"],
                          hypothesis=plan["hypothesis"])
            return prior_plan(cap, key)
        finally:
            target.clear()
            target.update(saved)

    p2.p1.sequence.run, p2.expert_plan = guarded_sequence, registered_candidate
    try:
        status = p2.run(SimpleNamespace(task=args.task, event=args.event, arm=base_mode, output=native,
                       historical=args.historical, r30=args.r30, knowledge=None, development_eval=False,
                       a2_projection=args.a2_projection))
    except Exception as error:
        l.write_new(directory / "failure.json", {"stage": "sdk", "kind": type(error).__name__,
                                                 "at": l.stamp()})
        raise
    finally:
        p2.p1.sequence.run, p2.expert_plan = prior, prior_plan
    receipt = l.load(native / f"round-{args.event:02d}.json")
    conditions = l.load(native / "conditions.json")
    review = {"analysis": "Read the measured candidate fields, all gate checks and the SDK-selected predictor.",
              "revision": "Use the matched development control before choosing the next single-factor change.",
              "decision": "SDK selected the candidate." if receipt.get("promoted") else "SDK retained the available incumbent.",
              "analysis_status": "automatic_pending_expert_review",
              "model_files": save_artifacts(directory, native, receipt)}
    l.finish(directory, receipt, conditions, review)
    print(directory, flush=True)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("historical", "r30", "runs", "design"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--a2-projection", type=Path)
    ap.add_argument("--author", required=True)
    ap.add_argument("--task", choices=("A", "B", "C"), required=True)
    ap.add_argument("--event", type=int, required=True)
    ap.add_argument("--arm", required=True)
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
