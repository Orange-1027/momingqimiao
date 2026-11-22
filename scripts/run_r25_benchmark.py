"""R25 paired benchmark over the frozen R20 replay and the production Harness.

Differences from the frozen R24 runner (which stays byte-identical):

* the continuation arm is either injected (``--policy fixed --arm NAME``), the
  submitted Harness default (``--policy fixed`` with no arm), the frozen static
  arm (``--policy static``) or the production R25 deterministic rule
  (``--policy rule``, no monkey patch: the real Harness branch is exercised);
* the audit is additionally recomputed on a *clean* row set: the validation
  union minus every row that has entered FIT at or before this round, so the
  reported generalisation number never includes a fitted row;
* richer strata are recorded (per class / per batch / per bearing / per FD /
  per RUL bin / per engine) for the R25 risk analysis.

All local host receipts are protocol fixtures.  Training, candidate generation,
production gates, selection and metrics are the real implementation, and the
locked terminal set is never opened.
"""
import argparse
from contextlib import redirect_stderr
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts"),
                str(ROOT / "platform_sdk"), str(ROOT / "src")]
from run_r20_replay import (ARMS, Protocol, ReplayHost, ReplayRound, encode,
                            id_sha, require, sha, submission)
from baselines.data import read_dataset
from baselines.model import Model
from baselines.train import classification_detail, metrics, continuation_options

RUL_BINS = {"B": (0, 100, 200, 300, 500, 1000, float("inf")),
            "C": (0, 25, 50, 75, 100, 125, 200, float("inf"))}


def score_rows(task, model, path, keep_ids=None):
    data = read_dataset(path, model.meta["task"], model.meta["classes"], model.meta["paths"])
    meta = data.get("meta") or [{} for _ in data["ids"]]
    groups = data.get("groups") or [None for _ in data["ids"]]
    ids = data["ids"]
    if keep_ids is not None:
        mask = np.asarray([identity in keep_ids for identity in ids])
        data = {**data, "x": data["x"][mask], "y": data["y"][mask]}
        ids = [identity for identity, flag in zip(ids, mask.tolist()) if flag]
        meta = [row for row, flag in zip(meta, mask.tolist()) if flag]
        groups = [row for row, flag in zip(groups, mask.tolist()) if flag]
    if not len(ids):
        return {"rows": 0, "id_sha256": None}
    result = {"rows": len(ids), "id_sha256": id_sha(set(ids))}
    result.update(metrics(model, data))
    predicted = model.predict(data["x"])
    if task == "A":
        result["class_detail"] = classification_detail(model, data)
        strata = ["batch%s" % row.get("source_batch", "MISSING") for row in meta]
        batches = {}
        for group in sorted(set(strata)):
            mask = np.asarray(strata) == group
            subset = {**data, "x": data["x"][mask], "y": data["y"][mask]}
            detail = classification_detail(model, subset)
            batches[group] = {"rows": int(mask.sum()), **metrics(model, subset),
                              "macro_f1_fixed6": detail["macro_f1_fixed6"]}
        result["strata"] = batches
        finite = {name: row["macro_f1_fixed6"] for name, row in batches.items() if row["rows"]}
        result["worst_batch_f1"] = min(finite.values()) if finite else None
        result["worst_batch"] = min(finite, key=finite.get) if finite else None
        classes = result["class_detail"]["classes"]
        result["class_recall"] = {name: row["recall"] for name, row in classes.items()}
        recalls = [row["recall"] for row in classes.values() if row["support"] >= 20]
        result["min_class_recall"] = min(recalls) if recalls else None
        result["confusion_matrix"] = result["class_detail"]["confusion_matrix"]
    elif task in ("B", "C"):
        if task == "B":
            strata = [str(row.get("bearing", "MISSING")) for row in meta]
        else:
            strata = [str(row.get("source_subset", "MISSING")) for row in meta]
        error = predicted - data["y"]
        per_group = {}
        for group in sorted(set(strata)):
            mask = np.asarray(strata) == group
            subset = {**data, "x": data["x"][mask], "y": data["y"][mask]}
            per_group[group] = {"rows": int(mask.sum()), **metrics(model, subset),
                                "severe_overestimate_rate": float(
                                    np.mean((predicted - data["y"])[mask] > (120 if task == "B" else 25)))}
        result["strata"] = per_group
        actual = np.asarray(data["y"], dtype=np.float64)
        edges = RUL_BINS[task]
        bins = {}
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (actual > low) & (actual <= high)
            if not mask.any():
                continue
            subset = {**data, "x": data["x"][mask], "y": data["y"][mask]}
            bins["(%g,%g]" % (low, high)] = {"rows": int(mask.sum()), **metrics(model, subset)}
        result["rul_bins"] = bins
        result["severe_overestimate_rate"] = float(np.mean(error > (120 if task == "B" else 25)))
        if task == "B":
            units = [str(row.get("bearing", "MISSING")) for row in meta]
        else:
            units = ["%s/u%s" % (row.get("source_subset", "MISSING"), row.get("unit", "MISSING"))
                     for row in meta]
        unit_rmse = {}
        for unit in sorted(set(units)):
            mask = np.asarray(units) == unit
            unit_rmse[unit] = float(np.sqrt(np.mean(error[mask] ** 2)))
        result["unit_rmse"] = unit_rmse
        result["unit_equal_mean_rmse"] = float(np.mean(list(unit_rmse.values())))
        if task == "B":
            result["device_equal_mean_rmse"] = float(np.mean(
                [row["rmse"] for row in per_group.values() if row["rows"]]))
    return result


def delta(selected, parent, metric):
    if not selected.get("rows") or parent.get(metric) is None or selected.get(metric) is None:
        return None
    return selected[metric] - parent[metric]


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = Protocol(args.protocol_dir, "high_utilization", args.task, args.baseline, args.data)
    config = json.loads(args.config.read_bytes())
    require(config["scope"] == "A_SIMULATED" and config["locked_terminal"] == "NEVER_OPEN", "Wrong scope")
    arm = args.arm if args.policy == "fixed" else None
    config.update(experiment=args.label, task=args.task, policy=args.policy, injected_arm=args.arm, guard=args.guard,
                  protocol_sha256=protocol.protocol_sha,
                  initial_checkpoint_sha256=sha(protocol.checkpoint),
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  invocation=sys.argv, config_sha256=sha(args.config),
                  runner_sha256=sha(Path(__file__)),
                  replay_sha256=sha(ROOT / "scripts/run_r20_replay.py"),
                  harness_sha256=sha(ROOT / "platform_sdk/contest_submission.py"),
                  strategy_sha256=sha(ROOT / "platform_sdk/r25_strategy.py"),
                  risk_sha256=sha(ROOT / "platform_sdk/r25-risk.json"),
                  train_sha256=sha(ROOT / "platform_sdk/baselines/train.py"),
                  python=sys.version, numpy=np.__version__)
    (out / "frozen-config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    host = ReplayHost(protocol, out)
    work = out / "work"
    work.mkdir()
    for name in list(os.environ):
        if name.startswith("CONTEST_"):
            del os.environ[name]
    os.environ.update(CONTEST_WORK=str(work), CONTEST_TRIAL2="1", CONTEST_GAS_HISTORY="off",
                      CONTEST_AUX_MODE="off", CONTEST_TRAINING_POLICY="legacy")
    if args.policy == "static":
        os.environ[f"CONTEST_R19_ARM_{args.task}"] = "static"
        os.environ["CONTEST_R25_MODE"] = "off"
    elif args.policy == "fixed":
        os.environ["CONTEST_R25_MODE"] = ("fixed" if args.guard
                                        else ("off" if args.arm is not None else "fixed"))
        if args.arm is not None:
            os.environ[f"CONTEST_R19_ARM_{args.task}"] = args.arm
    else:
        os.environ["CONTEST_R25_MODE"] = "rule"
    process = psutil.Process()
    cpu_start, wall_start = time.process_time(), time.monotonic()
    with (out / "rounds.jsonl").open("xb") as results, (out / "events.jsonl").open("x", encoding="utf-8") as events:
        for number in range(1, 11):
            started = time.monotonic()
            directory = out / f"projection-{number:02d}"
            paths, evidence = protocol.project(number, directory)
            parent = host.artifacts[host.parent_id]
            rnd = ReplayRound(host, round_index=number, parent_artifact=parent,
                              train_path=paths["train"], validation_path=paths["validation"],
                              state_source=host.state_source(number), reply="KEEP",
                              call_prefix=f"r25-{args.label}-{args.task}")
            rnd.dataset_key = args.task
            rnd.task = {"task": protocol.model.meta["task"]}
            rnd.r20_projection = evidence
            with redirect_stderr(events):
                submission.train(rnd)
            require(len(rnd.finish_calls) == 1 and rnd.state_saved is not None, "Incomplete round")
            finish = rnd.finish_calls[0]
            expected = [row["id"] for row in host.history]
            require(finish["history_ids"] == expected, "History reference mismatch")
            decision = json.loads((rnd.state_saved / f"{args.task}-r{number:02d}/decision.json").read_bytes())
            require(decision["experiment"]["hypothesis"] == finish["hypothesis"] and
                    decision["experiment"]["change_summary"] == finish["change_summary"], "Declaration mismatch")
            if number > 1:
                require(decision["lineage"]["inheritance"]["status"] == submission.lineage.MATCH, "Inheritance mismatch")
            if rnd.submission:
                require(decision["lineage"]["continuation"]["passed"], "Invalid continuation")
                for role in ("train", "validation"):
                    require(decision["projection"][f"{role}_sha256"] == "sha256:" + evidence[f"{role}_file_sha256"],
                            "Projection mismatch")
            elif args.policy in ("fixed", "static"):
                raise ValueError(f"{args.policy} round produced no candidate: {decision['reason']}")
            host.parent_id = finish["selected_artifact_id"]
            host.state_sources[number + 1] = rnd.state_saved
            host.history.append({"id": f"r25-{args.label}-{args.task}-r{number:02d}", "round": number,
                                 "accepted": True, **finish})
            selected = host.artifacts[host.parent_id].checkpoint_path()
            parent_path = parent.checkpoint_path()
            # Clean audit: validation union minus every row that entered FIT so
            # far (the R20 high-utilization stream may promote validation rows
            # into later FIT releases).  Never used for selection or tuning.
            audit_union = protocol.original_ids["validation"] if args.task == "B" else protocol.valid_union
            require(not audit_union & protocol.terminal, "Unauthorized audit")
            require(audit_union <= protocol.rows.keys(), "Unauthorized audit row")
            clean_ids = audit_union - protocol.fit
            audit_path = directory / "audit-union.jsonl"
            clean_path = directory / "audit-clean.jsonl"
            audit_path.write_bytes(b"".join(protocol.rows[sid] for sid in sorted(audit_union)))
            clean_path.write_bytes(b"".join(protocol.rows[sid] for sid in sorted(clean_ids)))
            review = {"union": {role: score_rows(args.task, Model.load(path), audit_path)
                                for role, path in {"parent": parent_path, "selected": selected,
                                                   **({"candidate": host.artifacts[rnd.candidate_id].checkpoint_path()}
                                                      if rnd.candidate_id else {})}.items()}}
            clean = {role: score_rows(args.task, Model.load(path), clean_path)
                     for role, path in {"parent": parent_path, "selected": selected,
                                        **({"candidate": host.artifacts[rnd.candidate_id].checkpoint_path()}
                                           if rnd.candidate_id else {})}.items()}
            public = {"parent": score_rows(args.task, Model.load(parent_path), paths["validation"]),
                      "selected": score_rows(args.task, Model.load(selected), paths["validation"])}
            if rnd.candidate_id:
                candidate_path = host.artifacts[rnd.candidate_id].checkpoint_path()
                public["candidate"] = score_rows(args.task, Model.load(candidate_path), paths["validation"])
            key = "macro_f1" if args.task == "A" else "rmse"
            record = {"experiment": args.label, "task": args.task, "round": number, "policy": args.policy,
                      "injected_arm": args.arm,
                      "effective_arm": decision.get("training_recipe", {}).get("recipe_id")
                      or (decision.get("r19_continuation") or {}).get("arm"),
                      "evidence": evidence, "finish": finish, "decision": decision,
                      "candidate_request": rnd.submission, "ack": "LOCAL_HOST_STUB_ACCEPTED",
                      "public": public, "audit": review["union"], "audit_clean": clean,
                      "deltas": {"public_selected": delta(public["selected"], public["parent"], key),
                                 "public_candidate": (delta(public["candidate"], public["parent"], key)
                                                      if rnd.candidate_id else None),
                                 "audit_clean_selected": delta(clean["selected"], clean["parent"], key),
                                 "audit_clean_candidate": (delta(clean["candidate"], clean["parent"], key)
                                                           if rnd.candidate_id else None)},
                      "local_calls": rnd.model_calls,
                      "selected_checkpoint": str(selected), "selected_sha256": sha(selected),
                      "resources": {"round_wall_seconds": time.monotonic() - started,
                                    "process_cpu_seconds_to_date": time.process_time() - cpu_start,
                                    "rss_bytes": process.memory_info().rss,
                                    "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset",
                                                                      process.memory_info().rss),
                                    "actual_model_tokens": 0, "host_receipts": "LOCAL_FIXTURES"}}
            results.write(encode(record)); results.flush()
            for path in set(paths.values()) | {audit_path, clean_path}:
                if path.parent == directory:
                    path.unlink()
            directory.rmdir()
            selection = decision["experiment"]["selection_action"]
            print(f"{args.label} {args.task} R{number}: {decision['experiment']['training_action']} / "
                  f"{selection} arm={record['effective_arm']}", flush=True)
    shutil.copyfile(host.artifacts[host.parent_id].checkpoint_path(), out / "selected.npz")
    (out / "completed.json").write_text(json.dumps({"rounds": 10, "selected_sha256": sha(out / "selected.npz"),
        "scope": "A_SIMULATED", "wall_seconds": time.monotonic() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start, "terminal_rows_scored": 0,
        "policy": args.policy, "injected_arm": args.arm, "guard": args.guard}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data", "output", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--task", choices=ARMS, required=True)
    parser.add_argument("--policy", choices=("static", "fixed", "rule"), required=True)
    parser.add_argument("--arm", default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--guard", choices=("on", "off"), default="off",
                        help="enable the pre-registered R25 B device guard")
    run(parser.parse_args())
