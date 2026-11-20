"""Publish verified aggregate-only R15 records to the configured SwanLab project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import swanlab

from r15_verify import ROOT, load, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    settings = load(ROOT / "configs/m0/manifest.v1.json")["swanlab"]
    workspace, project = settings["workspace"], settings["new_project"]
    target = f"{workspace}/{project}"
    out = args.verification.parent / "swanlab"
    out.mkdir(exist_ok=True)
    sdk_settings = swanlab.Settings(
        interactive=False,
        probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False, git=False,
                                     swanlab=False, monitor=False),
        terminal=swanlab.Settings.Terminal(proxy_type="none"))
    mode, reason = ("online", None) if args.online else ("offline", "ONLINE_NOT_REQUESTED")
    if args.online:
        try:
            api = swanlab.Api()
            remote = api.project(target)
            if not remote.project_id or remote.path != target or remote.visibility.upper() != "PUBLIC":
                raise ValueError("Approved public SwanLab project could not be verified")
        except Exception as error:
            mode, reason = "offline", type(error).__name__
    verification = load(args.verification)
    studies = {"continuity": {"C": verification["continuity"]}} if args.supplement else {
        "paired": verification["tasks"]}
    records = []
    for prefix, tasks in studies.items():
        for task, arms in tasks.items():
            for arm, row in arms.items():
                if row["status"] != "COMPLETE":
                    continue
                rules = arms["R0"]
                records.append((prefix, task, arm, row, {
                    "forward/primary": row["forward"], "static/primary": row["static"],
                    "comparison/benefit_vs_rule": row.get("benefit_vs_rule", rules["forward"] - row["forward"]),
                    "resources/cpu_seconds": row["cpu_seconds"], "resources/wall_seconds": row["wall_seconds"],
                    **{f"counts/{key.replace(':', '_')}": val for key, val in row["counts"].items()},
                }))
    if args.supplement:
        for identity, study in verification["targeted_shadow"].items():
            if not study.get("verified"):
                continue
            task, arm = identity.split("/")
            path = args.verification.parent / "targeted-shadow" / task / arm
            protocol = load(path / "protocol.json")
            parent, candidate = study["feedback"]["current_rmse"]
            records.append(("targeted-shadow", task, arm, {
                "metric": "rmse_minutes" if task == "B" else "rmse_cycles",
                "initial": protocol["initial"]["sha256"], "checkpoint": protocol["initial"]["sha256"],
                "result_sha256": sha(path / "result.json"), "experiments": [],
            }, {
                "shadow/parent_holdout_rmse": parent, "shadow/candidate_holdout_rmse": candidate,
                "counts/iterations": study["complete_iterations"], "counts/qwen_calls": study["budget"]["used"]["qwen_calls"],
                "resources/wall_seconds": study["wall_seconds"], "resources/cpu_seconds": study["cpu_seconds"],
            }))
    summary = {}
    for prefix, task, arm, row, metrics in records:
        study = "" if prefix == "paired" else f"{prefix}-"
        name = f"r15-{study}{task.lower()}-{arm.lower()}-{row['result_sha256'][:8]}"
        path = out / (name + ".json")
        if path.exists():
            summary[name] = load(path)
            continue
        protocol = load(args.verification.parent / prefix / task / arm / "protocol.json")
        config = {"task": task, "arm": arm, "evidence_class": "A_SIMULATED",
                  "study": prefix,
                  "metric": row["metric"], "budget": protocol["budget"]["limits"],
                  "training_settings": protocol.get("settings"),
                  "decision_model": protocol.get("model") or protocol["configuration"]["arms"].get(arm),
                  "initial_sha256": row["initial"], "checkpoint_sha256": row["checkpoint"],
                  "result_sha256": row["result_sha256"], "verification_sha256": sha(args.verification)}
        payload = {"target": target, "name": name, "mode": mode,
                   "configuration": config, "metrics": metrics, "url": None,
                   "status": "PENDING", "reason": reason}
        try:
            run = swanlab.init(workspace=workspace, project=project, name=name, mode=mode,
                               log_dir=str(out / "runs"), resume="never", on_online_error="raise",
                               config=config, tags=["R15", task, arm, "A_SIMULATED"],
                               group="R15-aggregate-forward", settings=sdk_settings)
            try:
                swanlab.log(metrics)
                for index, item in enumerate(row["experiments"], 1):
                    swanlab.log({"experiment/heldout_delta": item["heldout_delta"],
                                 "experiment/gate_passed": int(all(item["gate"].values())),
                                 "experiment/train_wall_seconds": item["wall_seconds"]}, step=index)
            finally:
                run.finish()
            if mode == "online":
                payload["status"] = "CLOUD_RECORDED"
                payload["url"] = f"https://swanlab.cn/@{target}/runs/{run.id}"
            else:
                payload["status"] = "OFFLINE_RECORDED"
        except Exception as error:
            payload["reason"] = type(error).__name__
        save(path, payload)
        summary[name] = payload
    filename = "supplement-receipts.json" if args.supplement else "swanlab-receipts.json"
    save(out / filename, {"runs": summary, "target": target})


if __name__ == "__main__":
    main()
