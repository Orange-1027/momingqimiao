"""R24 E0/E1/E2 orchestration over the frozen R20 replay and production Harness.

Local host receipts are protocol fixtures; training and metrics are real. Audit
uses only already-public validation, never terminal IDs, and is not fed back.
"""
import argparse
from contextlib import redirect_stderr
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform_sdk/sdk"))
from run_r20_replay import (ARMS, Protocol, ReplayHost, ReplayRound, encode,
                           id_sha, require, sha, submission)
from baselines.data import read_dataset
from baselines.train import metrics, classification_detail, continuation_options
from baselines.model import Model
import numpy as np
import psutil
import training_strategy

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("r17_strong_rule", ROOT / "scripts/r17_qwen/run_rule_baseline.py")
rule_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rule_module)


def rule_recommendation(rnd, parent_path, previous, learning_rate, *, recent_outcomes=(), fit_summary=None):
    evidence, allowed, snapshot, seed = training_strategy.public_evidence(rnd, parent_path, previous)
    require(all(row["round"] < rnd.round_index for row in recent_outcomes), "Future decision history")
    if recent_outcomes:
        evidence["history"] = {"observations": list(recent_outcomes), "paired_counterfactual": False}
    require(fit_summary is None, "Benchmark uses the frozen cumulative projection directly")
    answer, signals = rule_module.strong_rule_decision(evidence, allowed)
    validated, error = training_strategy.strategy_response(json.dumps(answer, ensure_ascii=False), evidence, allowed)
    require(error is None and validated == answer, f"Invalid rule answer: {error}")
    call_id = f"local-rule-{rnd.dataset_key}-r{rnd.round_index:02d}"
    rnd.model_calls.append({"call_id": call_id, "backend": "LOCAL_DETERMINISTIC_RULE",
                            "evidence": evidence, "allowed_drift_types": allowed, "response": answer})
    decision = {**answer, "origin": "deterministic_rule", "evidence": evidence,
                "signals": signals, "receipt": {"model_call_id": call_id, "output_tokens": 0,
                "backend": "LOCAL_DETERMINISTIC_RULE", "finish_reason": "local"}}
    return decision, snapshot, seed


def score(task, model, path):
    data = read_dataset(path, model.meta["task"], model.meta["classes"], model.meta["paths"])
    result = metrics(model, data)
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    if task == "A":
        result["class_detail"] = classification_detail(model, data)
        groups = [str(row.get("meta", {}).get("source_batch", row["id"].split("_")[0])) for row in rows]
    elif task == "B":
        groups = [str(row.get("meta", {}).get("bearing", "MISSING")) for row in rows]
    else:
        groups = [str(row.get("meta", {}).get("source_subset", "MISSING")) for row in rows]
    predicted = model.predict(data["x"])
    strata = {}
    for group in sorted(set(groups)):
        mask = np.asarray(groups) == group
        subset = {**data, "x": data["x"][mask], "y": data["y"][mask]}
        strata[group] = {"rows": int(mask.sum()), **metrics(model, subset)}
    result["strata"] = strata
    result["rows"] = len(rows)
    result["id_sha256"] = id_sha(set(data["ids"]))
    if task != "A":
        error = predicted - data["y"]
        result["severe_overestimate_rate"] = float(np.mean(error > (120 if task == "B" else 25)))
        units = np.asarray([str(row.get("meta", {}).get("bearing", "MISSING")) if task == "B"
                            else "/".join(row["id"].split("_")[:-1]) for row in rows])
        unit_rmse = [float(np.sqrt(np.mean(error[units == u] ** 2))) for u in sorted(set(units))]
        result["unit_equal_mean_rmse"] = float(np.mean(unit_rmse))
    return result


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = Protocol(args.protocol_dir, "high_utilization", args.task, args.baseline, args.data)
    config = json.loads(args.config.read_bytes())
    require(config["scope"] == "A_SIMULATED" and config["locked_terminal"] == "NEVER_OPEN", "Wrong scope")
    config.update(experiment=args.experiment, task=args.task,
                  protocol_sha256=protocol.protocol_sha, initial_checkpoint_sha256=sha(protocol.checkpoint),
                  recipe=ARMS[args.task], fit_options=continuation_options(args.task, ARMS[args.task]),
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  invocation=sys.argv, config_sha256=sha(args.config),
                  runner_sha256=sha(Path(__file__)),
                  replay_sha256=sha(ROOT / "scripts/run_r20_replay.py"),
                  harness_sha256=sha(ROOT / "platform_sdk/contest_submission.py"),
                  rule_source_sha256=sha(Path(rule_module.__file__)),
                  python=sys.version, numpy=np.__version__)
    (out / "frozen-config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    host = ReplayHost(protocol, out)
    work = out / "work"
    work.mkdir()
    # Remove inherited environment switches so every arm has the same clean setup.
    for name in list(os.environ):
        if name.startswith("CONTEST_"):
            del os.environ[name]
    os.environ.update(CONTEST_WORK=str(work), CONTEST_TRIAL2="1", CONTEST_GAS_HISTORY="off",
                      CONTEST_AUX_MODE="off", CONTEST_TRAINING_POLICY="qwen" if args.experiment == "E2" else "legacy")
    os.environ[f"CONTEST_R19_ARM_{args.task}"] = "static" if args.experiment == "E0" else ARMS[args.task]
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
                              call_prefix=f"r24-{args.experiment}-{args.task}")
            rnd.dataset_key = args.task
            rnd.task = {"task": protocol.model.meta["task"]}
            rnd.r20_projection = evidence
            # This adapter affects only training-before-decision. Production fitting,
            # risk gates, rollback, parent identity and persistence are unchanged.
            with redirect_stderr(events), patch.object(submission, "recommend_training", rule_recommendation):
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
                    require(decision["projection"][f"{role}_sha256"] == "sha256:" + evidence[f"{role}_file_sha256"], "Projection mismatch")
            elif args.experiment == "E1":
                raise ValueError(f"Fixed training failed: {decision['reason']}")
            host.parent_id = finish["selected_artifact_id"]
            host.state_sources[number + 1] = rnd.state_saved
            host.history.append({"id": f"r24-{args.experiment}-{args.task}-r{number:02d}",
                                 "round": number, "accepted": True, **finish})
            # Scoring starts AFTER selection. It cannot affect this or later rounds.
            selected = host.artifacts[host.parent_id].checkpoint_path()
            public = {"parent": score(args.task, Model.load(parent.checkpoint_path()), paths["validation"]),
                      "selected": score(args.task, Model.load(selected), paths["validation"])}
            if rnd.candidate_id:
                public["candidate"] = score(args.task, Model.load(host.artifacts[rnd.candidate_id].checkpoint_path()), paths["validation"])
            # Frozen B full-length guard; A/C validation union-to-date, no new split.
            audit_path = directory / "audit.jsonl"
            audit_ids = protocol.original_ids["validation"] if args.task == "B" else protocol.valid_union
            require(not audit_ids & protocol.terminal and audit_ids <= protocol.rows.keys(), "Unauthorized audit")
            audit_path.write_bytes(b"".join(protocol.rows[sid] for sid in sorted(audit_ids)))
            audit = {role: score(args.task, Model.load(path), audit_path) for role, path in
                     {"parent": parent.checkpoint_path(), "selected": selected,
                      **({"candidate": host.artifacts[rnd.candidate_id].checkpoint_path()} if rnd.candidate_id else {})}.items()}
            memory = process.memory_info()
            record = {"experiment": args.experiment, "task": args.task, "round": number,
                      "evidence": evidence, "finish": finish, "decision": decision,
                      "candidate_request": rnd.submission, "ack": "LOCAL_HOST_STUB_ACCEPTED",
                      "public": public, "audit": audit, "local_calls": rnd.model_calls,
                      "selected_checkpoint": str(selected), "selected_sha256": sha(selected),
                      "resources": {"round_wall_seconds": time.monotonic() - started,
                                    "process_cpu_seconds_to_date": time.process_time() - cpu_start,
                                    "rss_bytes": memory.rss, "peak_working_set_bytes": getattr(memory, "peak_wset", memory.rss),
                                    "actual_model_tokens": 0, "host_receipts": "LOCAL_FIXTURES"}}
            results.write(encode(record)); results.flush()
            for path in set(paths.values()) | {audit_path}:
                if path.parent == directory:
                    path.unlink()
            directory.rmdir()
            print(f"{args.experiment} {args.task} R{number}: {decision['experiment']['training_action']} / {decision['experiment']['selection_action']}", flush=True)
    shutil.copyfile(host.artifacts[host.parent_id].checkpoint_path(), out / "selected.npz")
    (out / "completed.json").write_text(json.dumps({"rounds": 10, "selected_sha256": sha(out / "selected.npz"),
        "scope": "A_SIMULATED", "wall_seconds": time.monotonic() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start, "terminal_rows_scored": 0}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data", "output", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--task", choices=ARMS, required=True)
    parser.add_argument("--experiment", choices=("E0", "E1", "E2"), required=True)
    run(parser.parse_args())
