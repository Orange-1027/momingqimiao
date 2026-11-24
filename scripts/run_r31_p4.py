"""Frozen B/C RUL transfer studies with matched states or independent SDK lineages."""
import argparse
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil
import run_r31_p2 as p2
from baselines import r31_experiment as pilot, r31_hybrid, r31_rul
from baselines.data import read_dataset
from contest_harness.errors import HarnessError
from contest_harness.predict import Sample, normalize_output
from offline_history_check import HostArtifact
from run_r20_replay import Protocol, ReplayHost, ReplayRound

STATES = {"B": (1, 5, 8), "C": (1, 4, 7)}
ARMS = {"G0": "frozen", "G1": "rules_budget", "G2": "history", "G3": "sequence_full",
        "H1": "hybrid_route", "H1-noQwen": "rul_noqwen", "compat": "rul_compat",
        "O0": "rul_opp_original", "O1": "rul_opp_evidence",
        "O2": "rul_opp_protect", "O3": "rul_opp_mixed"}
OFFLINE = {"G0", "G1", "H1-noQwen", "compat", "O2"}
BOUNDS = {"slots": 2, "work": 10, "per_candidate_work": 5, "aux": 1, "wall_s": 360}
read = p2.read


class RegressionRound(p2.pair.LocalRound):
    def model(self, messages, **options):
        if messages[-1]["content"].startswith(r31_hybrid.ACK):
            self._reply = "ACK"
            result = super(ReplayRound, self).model(messages, **options)
            self.policy_calls.append(result.call_id)
            return result
        return super().model(messages, **options)


def prepare(args, protocol):
    args.projections.mkdir(parents=True)
    for n in range(1, 11):
        paths, proof = protocol.project(n, args.projections / f"r{n:02d}")
        pilot.json_file(args.projections / f"r{n:02d}" / "release.json",
                        {"files": {k: str(p.resolve()) for k, p in paths.items()}, "proof": proof})
        print(args.task, n, proof["cumulative_fit_rows"], proof["validation_rows"], flush=True)


def archive_artifact(archive, selected, files):
    if selected.startswith("local-base-"):
        directory = archive / "initial"
    else:
        directory = archive / f"round-{int(selected.rsplit('-', 1)[1]):02d}" / "candidate"
    for name, digest in files.items():
        assert "sha256:" + pilot.digest(directory / name) == digest
    return HostArtifact(selected, directory, {"checkpoint_paths": ["checkpoint.npz"],
                        "code_paths": sorted(set(files) - {"checkpoint.npz"}),
                        "predict_argv": list(p2.pair.submission.PREDICT_ARGV)})


def archive_round(archive, number):
    return read(archive / f"round-{number:02d}" / "round-summary.json")


def seed_round(host, archive, dataset, number):
    if number == 1:
        return
    past = archive_round(archive, number - 1)
    state = archive / f"round-{number-1:02d}" / "state"
    artifact = archive_artifact(archive, past["selected"], past["selected_files"])
    host.artifacts[artifact.artifact_id] = artifact
    host.parent_id = artifact.artifact_id
    host.history = [{"id": f"r30/{dataset}/{n}", "round": n} for n in range(1, number)]
    host.state_sources[number] = state
    # Offer a verified predecessor if the archived chain has one.
    records = p2.pair.submission.lineage.prior_decisions(state, dataset, number)
    promotion = next((r for r in reversed(records) if r.get("candidate_artifact_id") == artifact.artifact_id
                      and r.get("selected_artifact_id") == artifact.artifact_id), None)
    if promotion:
        previous = archive_round(archive, promotion["round"] - 1) if promotion["round"] > 1 else None
        if previous and previous["selected"] == promotion["parent_artifact_id"]:
            predecessor = archive_artifact(archive, previous["selected"], previous["selected_files"])
            host.artifacts[predecessor.artifact_id] = predecessor


def active_score(dataset, artifact, path):
    checkpoint = artifact.checkpoint_path()
    predictor = p2.pair.submission.r27_aux.load_checkpoint_predictor(
        checkpoint, verify_file=lambda file: verify_sidecar(artifact, file))
    assert not getattr(predictor, "_degraded", False), "archived auxiliary load failed"
    data = read_dataset(path, "regression", [], predictor.meta["paths"])
    begin = time.monotonic()
    predicted = predictor.predict(data["x"])
    elapsed = time.monotonic() - begin
    context = {"artifact_id": artifact.artifact_id, "dataset_key": dataset,
               "task": "regression", "artifact": artifact.descriptor}
    os.environ["CONTEST_ARTIFACT_PATH"] = "checkpoint.npz"
    frames = p2.read_jsonl(path)
    indexes = set(np.linspace(0, len(frames) - 1, min(24, len(frames)), dtype=int))
    by_group = {}
    for i, key in enumerate(data["groups"]):
        by_group.setdefault(key, i)
    indexes.update(by_group.values())
    for index in sorted(indexes):
        sample = Sample("regression", frames[index]["inputs"], context)
        reply = normalize_output("regression", p2.pair.submission.predict(sample, artifact.directory))
        assert np.isclose(reply["outputs"]["value"], predicted[index], rtol=1e-8, atol=1e-8)
    detail = r31_rul.diagnostics(dataset, predictor, data, data)
    score = {**detail["overall"], "per_group": detail["per_group"], "life_stages": detail["life_stages"],
             "worst_group_rmse": max((v["rmse"] for v in detail["per_group"].values()), default=None),
             "sdk_prediction_rows_checked": len(indexes), "validation_rows": len(frames),
             "prediction_vector_wall_s": elapsed, "checkpoint_sha256": artifact.checkpoint_sha256,
             "files": artifact.files}
    if dataset == "B":
        score["long_life_over_300_minutes"] = detail["long_life_over_300_minutes"]
        score["per_condition"] = detail["per_condition"]
    return score


def verify_sidecar(artifact, path):
    declared = {item["path"]: item["sha256"] for item in artifact.files}
    if declared.get(path.name) != "sha256:" + pilot.digest(path):
        raise ValueError("sidecar digest mismatch")


def newest_record(rnd):
    return rnd.state_saved / f"{rnd.dataset_key}-r{rnd.round_index:02d}" / "decision.json"


def run_round(args, host, number, paths, projection, provider):
    dataset, arm, root = args.task, args.arm, args.output
    case = root / f"case-{number:02d}"
    case.mkdir()
    p2.evidence_dirs(case)
    os.environ.update(CONTEST_GAS_HISTORY="off", CONTEST_TRIAL2="1", CONTEST_R25_MODE="fixed",
                      CONTEST_R31_PLANNER="1", CONTEST_R31_RUL="1", CONTEST_R31_MODE=ARMS[arm],
                      CONTEST_R31_RETRIEVAL="similar" if arm != "G2" else "none",
                      CONTEST_R31_GROUNDED_REVIEW="1", CONTEST_AUX_MODE="off", CONTEST_OBSERVE_ROUNDS="0",
                      CONTEST_R27_MODE="default", CONTEST_TRAINING_POLICY="legacy")
    os.environ.pop(f"CONTEST_R19_ARM_{dataset}", None)
    calls, failures = [], []
    wall, cpu = time.monotonic(), time.process_time()
    for attempt in (1, 2):
        work = case / f"work-{attempt}"
        work.mkdir()
        os.environ["CONTEST_WORK"] = str(work)
        rnd = RegressionRound(host, round_index=number, parent_artifact=host.artifacts[host.parent_id],
                              train_path=paths["train"], validation_path=paths["validation"],
                              state_source=host.state_source(number), reply="KEEP",
                              call_prefix=f"r31-p4-{dataset}-{arm}")
        rnd.dataset_key, rnd.task = dataset, {"task": "regression"}
        rnd.r20_projection = projection
        rnd.max_output_tokens, rnd.wall_seconds = 16384, BOUNDS["wall_s"]
        rnd.model_name = p2.pair.qwen_live.MODELS["27b"]
        rnd.prompt = "Run a bounded RUL experiment against the full incumbent and preserve existing gates."
        rnd.prompt_version = "r31-p4-rul-task-objective"
        rnd.r31_planner_config = {"tokens": 1536}
        rnd.r31_candidate_slots = 2
        rnd.arm, rnd.provider, rnd.shim, rnd.policy_calls = arm, provider, None, []
        with (case / f"events-{attempt}.jsonl").open("x", encoding="utf8") as events:
            try:
                with redirect_stderr(events):
                    p2.pair.submission.train(rnd)
            except HarnessError as exc:
                failures.append(exc.code)
        if rnd.shim:
            calls.extend(rnd.shim.records)
        if rnd.finish_calls or not failures or failures[-1] not in ("PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE"):
            break
    result = {"task": dataset, "round": number, "arm": arm, "projection": projection,
              "parent_id": rnd.parent.artifact_id, "parent_sha256": rnd.parent.checkpoint_sha256,
              "parent_files": rnd.parent.receipt["files"], "sdk_policy_ack": rnd.policy_calls,
              "completed": bool(rnd.finish_calls), "calls": calls,
              "model_receipt_kind": "pytrio" if calls else "deterministic_local_host",
              "rpc_failures": failures, "error": failures[-1] if failures and not rnd.finish_calls else None,
              "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.monotonic() - wall,
              "lifetime_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)}
    if result["completed"]:
        decision = read(newest_record(rnd))
        for key in ("r31_experiment", "lineage", "predictors", "local_public_parent", "local_public_candidate",
                    "candidate_artifact_id", "selected_artifact_id", "deterministic_guard_passed",
                    "regression_layer_risk", "device_guard", "rollback"):
            result[key] = decision.get(key)
        selected = result["selected_artifact_id"]
        result["selected_metrics"] = active_score(dataset, host.artifacts[selected], paths["validation"])
        result["promoted"] = bool(result["candidate_artifact_id"] and selected == result["candidate_artifact_id"])
        reference = result["local_public_candidate"] if result["promoted"] else result["local_public_parent"]
        if selected in (result["candidate_artifact_id"], rnd.parent.artifact_id):
            assert np.isclose(reference["rmse"], result["selected_metrics"]["rmse"], rtol=1e-8)
        if number > 1:
            inheritance = result["lineage"]["inheritance"]
            assert inheritance["status"] == "MATCH" and inheritance.get("optimizer_verified"), inheritance
        result["decision_sha256"] = pilot.digest(newest_record(rnd))
        host.parent_id = selected
        host.state_sources[number + 1] = rnd.state_saved
        host.history.append({"id": f"r31-p4/{dataset}/{arm}/{number}", "round": number, **rnd.finish_calls[0]})
    pilot.json_file(root / f"round-{number:02d}.json", result)
    print(dataset, arm, number, result["completed"], result.get("selected_metrics", {}).get("rmse"), flush=True)
    return result


def frozen_round(args, archive, number, release):
    summary = archive_round(archive, number)
    artifact = archive_artifact(archive, summary["selected"], summary["selected_files"])
    score = active_score(args.task, artifact, release["files"]["validation"])
    assert np.isclose(score["rmse"], summary["selected_public"]["rmse"], rtol=1e-7)
    raw = read(archive / f"round-{number:02d}" / "state" / f"{args.task}-r{number:02d}" / "decision.json")
    result = {"task": args.task, "arm": "G0", "round": number, "projection": release["proof"],
              "parent_id": summary["parent"], "parent_sha256": summary["parent_files"]["checkpoint.npz"],
              "parent_files": summary["parent_files"], "selected_artifact_id": summary["selected"],
              "selected_metrics": score, "completed": True, "error": None, "calls": [],
              "promoted": summary["action"] == "PROMOTE", "model_receipt_kind": "frozen_r30_archive",
              "cpu_seconds": None, "wall_seconds": None, "lifetime_peak_rss_bytes": None,
              "archive_decision": str(archive / f"round-{number:02d}" / "state" / f"{args.task}-r{number:02d}" / "decision.json"),
              "local_public_parent": raw.get("local_public_parent"),
              "local_public_candidate": raw.get("local_public_candidate")}
    pilot.json_file(args.output / f"round-{number:02d}.json", result)
    print(args.task, "G0", number, True, score["rmse"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data", "r30", "output", "projections"):
        parser.add_argument("--" + key, required=key in ("protocol-dir", "baseline", "data", "projections"), type=Path)
    parser.add_argument("--task", choices=("B", "C"), required=True)
    parser.add_argument("--design", choices=("prepare", "matched", "chain"), required=True)
    parser.add_argument("--round", type=int)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--cpu-pair", nargs=2, type=int)
    args = parser.parse_args()
    if args.cpu_pair:
        psutil.Process().cpu_affinity(args.cpu_pair)
    caps = p2.pair.cap_local_process()
    protocol = Protocol(args.protocol_dir, "high_utilization", args.task, args.baseline, args.data)
    if args.design == "prepare":
        prepare(args, protocol)
        return
    if not args.output or not args.arm or not args.r30 or (args.design == "matched" and args.round not in STATES[args.task]):
        parser.error("specify the arm, output, R30 archive and frozen state for a matched run")
    root = args.output.resolve()
    args.output = root
    root.mkdir(parents=True)
    archive = args.r30 / f"{args.task}-on"
    pilot.json_file(root / "conditions.json", {"states": STATES[args.task], "bounds": BOUNDS, "resources": caps,
                                               "design": args.design, "dataset": args.task, "arm": args.arm,
                                               "scope": "A_SIMULATED", "model_seed": 17 if args.design == "chain" else 0})
    os.environ["CONTEST_AUX_MODE"] = "off"
    host = ReplayHost(protocol, root)
    provider = None
    if args.arm not in OFFLINE:
        p2.pair.qwen_live.assert_live_enabled()
        provider = p2.pair.qwen_live.build_provider(p2.pair.qwen_live.MODELS["27b"], max_tokens=1536, thinking=False,
                   max_calls=70, timeout_s=100, total_tokens=500000, seed=17 if args.design == "chain" else 0)
        provider.config["bridge_overhead_s"] = 10
    previous = None
    for number in ([args.round] if args.design == "matched" else range(1, 11)):
        release = read(args.projections / f"r{number:02d}" / "release.json")
        proofs = release["proof"]
        for key, path in release["files"].items():
            assert pilot.digest(path) == proofs[f"{key}_file_sha256"]
        assert proofs["terminal_rows_exposed_to_harness"] == 0
        if args.arm == "G0":
            result = frozen_round(args, archive, number, release)
        else:
            if args.design == "matched":
                seed_round(host, archive, args.task, number)
            result = run_round(args, host, number, release["files"], proofs, provider)
        if not result["completed"]:
            break
        if previous:
            assert result["parent_sha256"] == previous
        previous = result["selected_metrics"]["checkpoint_sha256"]


if __name__ == "__main__":
    main()
