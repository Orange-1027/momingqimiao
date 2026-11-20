"""Run the frozen A-package host simulation inside a 4 CPU / 8 GiB container."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platform_sdk"))
from baselines.model import Model
from baselines.train import continuation_options, metrics, train_run
from round_decision import public_gate
import trial2_policy
import numpy as np

PRIMARY = {"A": "macro_f1_fixed6", "B": "rmse", "C": "rmse"}
PHASES = ("load", "train", "score", "decision")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def elapsed(start):
    return {"wall": time.monotonic() - start[0], "cpu": time.process_time() - start[1]}


def now():
    return time.monotonic(), time.process_time()


def load_shard(root, manifest, rel, model):
    path = root / rel
    identity = digest(path)
    if manifest["files"].get(rel) != identity:
        raise ValueError(f"unverified projection: {rel}")
    with np.load(path, allow_pickle=False) as archive:
        return {**{key: archive[key] for key in ("ids", "x", "y", "groups")},
                "paths": model.meta["paths"], "sha256": "sha256:" + identity}


def join(parts):
    keys = ("ids", "x", "y", "groups")
    return {**{key: np.concatenate([p[key] for p in parts]) for key in keys},
            "paths": parts[0]["paths"], "sha256": "sha256:" + hashlib.sha256(
                "\n".join(p["sha256"] for p in parts).encode()).hexdigest()}


def detailed(task, model, data):
    result = metrics(model, data)
    if task != "A":
        predicted = model.predict(data["x"])
        delta = predicted - data["y"]
        limit = 25 if task == "C" else 120
        strata = {}
        for group in np.unique(data["groups"]):
            part = delta[data["groups"] == group]
            strata[group] = {"rows": len(part), "rmse": float(np.sqrt(np.mean(part ** 2))),
                             "severe_overestimate_rate": float(np.mean(part > limit)),
                             "bias": float(np.mean(part))}
        return {**result, "severe_overestimate_rate": float(np.mean(delta > limit)), "strata": strata}
    return result


def gate(task, arm, parent, candidate, fit, validation, before, after, *, rollback=False):
    if arm in ("teammate", "teammate_matched", "teammate_uniform"):
        delta = after[PRIMARY[task]] - before[PRIMARY[task]]
        return {"passed": delta > .0001 if task == "A" else delta < -.001, "kind": "teammate_primary"}
    if not public_gate(task, before, after):
        return {"passed": False, "kind": "public"}
    if arm == "current":
        return {"passed": True, "kind": "public"}
    if task == "A":
        risk = trial2_policy.gas_risk(None, parent, candidate, prepared=validation, fit_ids=fit["ids"].tolist())
        tradeoff = trial2_policy.gas_promotion_gate(risk, arm, rollback=rollback)
        return {"kind": "layered_classification", **tradeoff, "risk": risk}
    risk = trial2_policy.regression_risk(SimpleNamespace(dataset_key=task), parent, candidate, prepared=validation)
    tradeoff = (trial2_policy.bearing_promotion_gate(risk)
                if task == "B" and arm == "teammate_rmse" else {"passed": risk["passed"]})
    return {"kind": "layered_regression", "risk": risk, **tradeoff}


def run_task(task, root, output, protocol, manifest, arms, optimized, review_policy=None):
    initial = root / f"{task}/initial.npz"
    if digest(initial) != protocol["initial_checkpoint_sha256"][task]:
        raise ValueError(f"{task} initial identity changed")
    initial_model = Model.load(initial)
    validation_ids = set()
    fit_ids = set()
    fit_parts = []
    last_valid = None
    entries = {}
    profiles = {}
    for arm in arms:
        work = output / task / arm
        work.mkdir(parents=True)
        entries[arm] = []
        profiles[arm] = {"path": initial, "ancestors": [], "last_fit": None}

    for index in range(1, 11):
        loading = now()
        train_rel = f"{task}/fit/{index:02}.npz"
        valid_rel = f"{task}/valid/{index:02}.npz"
        if valid_rel in manifest["files"]:
            last_valid, validation_round = valid_rel, index
        new_valid = valid_rel == last_valid
        new_fit = train_rel in manifest["files"]
        if new_fit:
            current = load_shard(root, manifest, train_rel, initial_model)
            ids = set(current["ids"])
            if fit_ids & ids or validation_ids & ids:
                raise ValueError("FIT cohort overlaps an earlier role")
            fit_ids.update(ids)
            fit_parts.append(current)
        if new_valid or not optimized:
            validation = load_shard(root, manifest, last_valid, initial_model)
        validation_ids.update(validation["ids"])
        if fit_ids & validation_ids:
            raise ValueError("validation IDs may never enter FIT")
        if new_fit or not optimized:
            fit = join(fit_parts)
        load_time = elapsed(loading)
        static = detailed(task, initial_model, validation)
        for arm, profile in profiles.items():
            work = output / task / arm
            parent_path = profile["path"]
            parent_hash = digest(parent_path)
            if index > 1 and entries[arm][-1]["selected_sha256"] != parent_hash:
                raise ValueError("selected checkpoint was not inherited")
            parent = Model.load(parent_path)
            before = detailed(task, parent, validation)
            decision_phase = now()
            train = arm != "static"
            if arm == "opportunity":
                train = train and (new_fit or new_valid or profile["last_fit"] is None)
            review = None
            if review_policy and index in (2, 5):
                key = PRIMARY[task]
                context = {"task": task, "round": index, "recipe": arm, "fit_rows": len(fit["ids"]),
                           "current_parent_primary": before[key],
                           "prior_rounds": [{"round": entry["round"], "train": entry["training"],
                                             "selection": entry["action"], "parent": entry["parent"][key],
                                             "candidate": (entry.get("candidate") or {}).get(key)}
                                            for entry in entries[arm][-3:]]}
                print(json.dumps({"context": context, "parent_sha256": parent_hash,
                                  "fit_sha256": fit["sha256"], "validation_sha256": validation["sha256"]}),
                      flush=True)
                advice = json.loads(sys.stdin.readline())
                if advice["action"] not in ("TRAIN", "WAIT"):
                    raise ValueError("review response must be a valid action")
                train = train and (advice["action"] == "TRAIN" or
                                   (review_policy == "combined" and new_fit))
                review = {"action": advice["action"], "origin": advice["origin"],
                          "new_fit": new_fit, "ignored_wait": train and advice["action"] == "WAIT"}
            decision_time = elapsed(decision_phase)
            record = {"round": index, "validation_release_round": validation_round,
                      "fit_release_rounds": [i for i in range(1, index + 1)
                                             if f"{task}/fit/{i:02}.npz" in manifest["files"]],
                      "fit_rows": len(fit["ids"]), "validation_rows": len(validation["ids"]),
                      "fit_sha256": fit["sha256"], "validation_sha256": validation["sha256"],
                      "parent_sha256": parent_hash, "parent_steps": parent.meta["steps"],
                      "parent": before, "static": static, "action": "KEEP",
                      "training": "TRAIN" if train else "WAIT",
                      "review": review,
                      "timings": {"load": load_time, "decision": decision_time}}
            chosen = parent_path
            if train:
                begin = now()
                candidate = work / f"r{index:02}"
                report = train_run(task, None, None, candidate, resume=parent_path,
                                   prepared=(fit, validation), final_validation_only=optimized,
                                   stage_id=f"r19-{task}-{arm}-{index}",
                                   **continuation_options(task, arm))
                candidate_path = candidate / "checkpoint.npz"
                calibration = report.get("calibration")
                record["timings"]["train"] = elapsed(begin)
                if (report["parent_checkpoint_sha256"] != "sha256:" + parent_hash
                        or report["final_steps"] <= parent.meta["steps"]):
                    raise ValueError("candidate did not continue the selected parent")
                begin = now()
                candidate_model = Model.load(candidate_path)
                after = detailed(task, candidate_model, validation)
                result = gate(task, arm, parent, candidate_model, fit, validation, before, after)
                record["timings"]["score"] = elapsed(begin)
                record.update(candidate=after, candidate_sha256=digest(candidate_path),
                              candidate_steps=report["final_steps"], gate=result, calibration=calibration)
                profile["last_fit"] = fit["sha256"]
                if result["passed"] and record["timings"]["train"]["wall"] <= protocol["resource_limits"]["wall_seconds_per_candidate"]:
                    chosen = candidate_path
                    profile["ancestors"].append(parent_path)
                    record["action"] = "PROMOTE"
            if chosen == parent_path and profile["ancestors"] and task == "A" and new_valid:
                previous = profile["ancestors"][-1]
                old_model = Model.load(previous)
                old = detailed(task, old_model, validation)
                key = PRIMARY[task]
                if old[key] > before[key] + .02:
                    rollback_gate = gate(task, "opportunity", parent, old_model, fit,
                                         validation, before, old, rollback=True)
                    record["rollback_gate"] = rollback_gate
                    if rollback_gate["passed"]:
                        chosen = previous
                        profile["ancestors"].pop()
                        record["action"] = "ROLLBACK"
            profile["path"] = chosen
            record["selected_sha256"] = digest(chosen)
            record["selected_steps"] = Model.load(chosen).meta["steps"]
            record["selected"] = before if chosen == parent_path else (after if record["action"] == "PROMOTE" else old)
            write(work / f"round-{index:02}.json", record)
            entries[arm].append(record)
    for arm, profile in profiles.items():
        shutil.copyfile(profile["path"], output / task / arm / "selected.npz")
    return task, {arm: summarize(task, rounds) for arm, rounds in entries.items()}


def summarize(task, rows):
    key = PRIMARY[task]
    observed = [row for row in rows if row["round"] == row["validation_release_round"]]
    return {"initial_sha256": rows[0]["parent_sha256"], "final_sha256": rows[-1]["selected_sha256"],
            "final": rows[-1]["selected"], "static_final": rows[-1]["static"],
            "pre_update_delta": float(np.mean([row["parent"][key] - row["static"][key] for row in observed])),
            "actions": [row["action"] for row in rows], "trains": sum(row["training"] == "TRAIN" for row in rows),
            "phase_seconds": {phase: {key: sum(r["timings"].get(phase, {}).get(key, 0.) for r in rows)
                                      for key in ("wall", "cpu")} for phase in PHASES},
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def cg(name):
    path = Path("/sys/fs/cgroup") / name
    return path.read_text().strip() if path.is_file() else None


def matrix(args, protocol, manifest):
    if manifest["mode"] != "development":
        raise ValueError("matrix requires development-only projections")
    args.output.mkdir(parents=True)
    start = now()
    cpu_start = cg("cpu.stat")
    selected = read(args.selection) if args.selection else None
    if selected and selected["protocol_sha256"] != manifest["protocol_sha256"]:
        raise ValueError("benchmark selection and projections must share a protocol")
    task_arms = {task: [selected["tasks"][task]["arm"]] if selected else
                 protocol["arms"][task] if args.arm == "all" else [args.arm]
                 for task in (args.task or "ABC")}
    specs = [(task, args.data, args.output, protocol, manifest, arms, args.optimized, args.review)
             for task, arms in task_arms.items()]
    if args.parallel:
        with ProcessPoolExecutor(max_workers=3) as pool:
            results = [pool.submit(run_task, *spec) for spec in specs]
            scores = dict(job.result() for job in results)
    else:
        scores = dict(run_task(*spec) for spec in specs)
    write(args.output / "matrix.json", {"data": "A_SIMULATED", "rounds": 10, "tasks": scores,
          "protocol_sha256": manifest["protocol_sha256"], "review_policy": args.review,
          "wall_seconds": elapsed(start)["wall"], "python_main_cpu_seconds": elapsed(start)["cpu"],
          "cpu_stat_before": cpu_start, "cpu_stat_after": cg("cpu.stat"), "cpu_max": cg("cpu.max"),
          "memory_max": cg("memory.max"), "memory_peak_bytes": cg("memory.peak"),
          "threads": int(os.environ.get("BASELINE_CPU_THREADS", "1")),
          "parallel_tasks": args.parallel, "optimized": args.optimized})


def final(args, manifest):
    selection = read(args.selection)
    if (manifest["mode"] != "acceptance" or manifest["selection_sha256"] != digest(args.selection)):
        raise ValueError("acceptance projections do not match the frozen selection")
    scores = {}
    for task, choice in selection["tasks"].items():
        scores[task] = {}
        planned = {"selected": ("/selected", choice["arm"], choice["sha256"]),
                   "static": ("/selected", "static", choice["static_sha256"])}
        for role, (base, arm, identity) in planned.items():
            checkpoint = Path(base) / task / arm / "selected.npz"
            if digest(checkpoint) != identity:
                raise ValueError("acceptance checkpoint changed")
            model = Model.load(checkpoint)
            groups = {key: load_shard(args.data, manifest, key, model)
                      for key in sorted(manifest["files"]) if key.startswith(f"{task}/")}
            scores[task][role] = {"checkpoint_sha256": identity,
                                  "overall": detailed(task, model, join(list(groups.values()))),
                                  "groups": {Path(key).stem: detailed(task, model, value)
                                             for key, value in groups.items()}}
    args.output.mkdir(parents=True)
    write(args.output / "acceptance.json", {"scope": "A_SIMULATED reused acceptance",
                                            "selection_sha256": digest(args.selection), "tasks": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("matrix", "acceptance"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--arm", default="all")
    parser.add_argument("--task", choices=tuple("ABC"))
    parser.add_argument("--review", choices=("qwen", "combined"))
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()
    protocol = read(args.protocol)
    manifest = read(args.data / "manifest.json")
    if digest(args.protocol) != manifest["protocol_sha256"]:
        parser.error("projection is not from the frozen protocol")
    if args.review and (args.arm == "all" or not args.task or args.parallel or args.selection):
        parser.error("interactive review requires exactly one task and one recipe")
    if args.parallel and int(os.environ.get("BASELINE_CPU_THREADS", "1")) != 1:
        parser.error("parallel task mode requires a single BLAS thread")
    if args.mode == "acceptance":
        final(args, manifest)
    else:
        matrix(args, protocol, manifest)


if __name__ == "__main__":
    main()
