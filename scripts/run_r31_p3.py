"""Execute fixed-parent P3 diagnostics or independent ten-round SDK lineages."""
import argparse
from contextlib import redirect_stderr
import os
from pathlib import Path
import shutil
import time

import psutil
import run_r31_p2 as p2
from baselines import r31_experiment as pilot, r31_hybrid
from contest_harness.errors import HarnessError
from offline_history_check import HostArtifact
from run_r20_replay import Protocol, ReplayHost, ReplayRound

ARMS = {
    "G0": "frozen_r30", "G1": "parallel", "G2": "sequence_full", "R2rules": "rules_budget",
    "H1": "hybrid_route", "H1a": "hybrid_assisted", "H2": "hybrid_compete",
    "H3": "hybrid_feedback", "H3-old": "hybrid_feedback",
}
DIAGNOSTIC = (2, 5, 6)
CAPS = {"candidate_slots": 2, "work_units": 10, "max_candidate_work_units": 5, "max_auxiliaries": 1}
PLANNER_TOKEN_LIMIT = 1024


class StudyRound(p2.pair.LocalRound):
    def model(self, messages, **options):
        if messages[-1]["content"].startswith(r31_hybrid.ACK):
            self._reply = "ACK"
            result = super(ReplayRound, self).model(messages, **options)
            self.policy_ack_calls.append(result.call_id)
            return result
        return super().model(messages, **options)


def fixed_parent(host, r30, number):
    selected, parent, state, history = p2.frozen_inputs(r30, number)
    target = host.scratch / "initial"
    for source in parent.iterdir():
        if source.is_file():
            shutil.copyfile(source, target / source.name)
    descriptor = {"checkpoint_paths": sorted(p.name for p in parent.glob("*.npz")),
                  "code_paths": sorted(p.name for p in parent.glob("*.json")),
                  "predict_argv": list(p2.pair.submission.PREDICT_ARGV)}
    host.artifacts = {selected: HostArtifact(selected, target, descriptor)}
    host.parent_id, host.history = selected, history
    host.state_sources[number] = state


def make_round(host, paths, projection, arm, provider, number):
    rnd = StudyRound(host, round_index=number, parent_artifact=host.artifacts[host.parent_id],
                     train_path=paths["train"], validation_path=paths["validation"],
                     state_source=host.state_source(number), reply="KEEP", call_prefix=f"r31-p3-{arm}")
    rnd.dataset_key, rnd.task = "A", {"task": "classification"}
    rnd.r20_projection = projection
    rnd.max_output_tokens, rnd.wall_seconds = 16384, 360
    rnd.model_name = p2.pair.qwen_live.MODELS["27b"]
    rnd.prompt = "Improve A on authorized public validation while preserving risk controls, parent lineage and SDK contract."
    rnd.prompt_version = "local-task-objective"
    rnd.r31_planner_config = {"tokens": PLANNER_TOKEN_LIMIT}
    rnd.r31_candidate_slots = 1 if arm == "G1" else 2
    rnd.arm, rnd.provider, rnd.shim = arm, provider, None
    rnd.policy_ack_calls = []
    return rnd


def run_round(host, root, number, paths, projection, arm, provider):
    round_path = root / f"case-{number:02d}"
    round_path.mkdir()
    p2.evidence_dirs(round_path)
    mode = ARMS[arm]
    os.environ.update(CONTEST_GAS_HISTORY="off", CONTEST_TRIAL2="1", CONTEST_R25_MODE="fixed",
                      CONTEST_R31_PLANNER="0" if arm == "G0" else "1",
                      CONTEST_R31_MODE="parallel" if arm == "G0" else mode,
                      CONTEST_R31_RETRIEVAL="similar" if arm == "G2" else "none",
                      CONTEST_R31_GROUNDED_REVIEW="1", CONTEST_R31_FACTS="0" if arm == "H3-old" else "1",
                      CONTEST_GAS_RECIPE="legacy", CONTEST_TRAINING_POLICY="legacy",
                      CONTEST_OBSERVE_ROUNDS="1", CONTEST_ON_DEMAND="1", CONTEST_AUX_MODE="off")
    os.environ.pop("CONTEST_R19_ARM_A", None)
    retry_history, calls = [], []
    started, cpu_started = time.monotonic(), time.process_time()
    for attempt in (1, 2):
        work = round_path / f"work-{attempt}"
        work.mkdir()
        os.environ["CONTEST_WORK"] = str(work)
        rnd = make_round(host, paths, projection, arm, provider, number)
        with (round_path / f"events-{attempt}.jsonl").open("x", encoding="utf8") as events:
            try:
                with redirect_stderr(events):
                    p2.pair.submission.train(rnd)
            except HarnessError as exc:
                retry_history.append({"attempt": attempt, "error": exc.code})
        if rnd.shim:
            calls.extend(rnd.shim.records)
        if rnd.finish_calls or not retry_history or retry_history[-1]["error"] not in (
                "PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE", "LOCAL_LIVE_CALL_FAILED"):
            break
    row = {"task": "A", "arm": arm, "round": number, "mode": mode, "projection": projection,
           "error": None if rnd.finish_calls else (retry_history[-1]["error"] if retry_history else "NO_FINISH"),
           "completed": bool(rnd.finish_calls), "rpc_failures": retry_history,
           "cpu_seconds": time.process_time() - cpu_started, "wall_seconds": time.monotonic() - started,
           "lifetime_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
           "parent_artifact_id": rnd.parent.artifact_id, "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
           "model_receipt_kind": ("pytrio" if calls else "deterministic_local_host"),
           "policy_ack_calls": rnd.policy_ack_calls, "calls": calls}
    if rnd.finish_calls:
        path = rnd.state_saved / f"A-r{number:02d}" / "decision.json"
        decision = p2.read(path)
        for key in ("selected_artifact_id", "candidate_artifact_id", "local_public_parent", "local_public_candidate",
                    "deterministic_guard_passed", "candidate_guard_reason", "gas_key_class_risk", "r31_experiment",
                    "training_recipe", "experiment", "lineage"):
            row[key] = decision.get(key)
        selected = row["selected_artifact_id"]
        row["selected_metrics"] = p2.verify_active(rnd, selected, paths["validation"])
        expected = row["local_public_candidate"] if selected == row["candidate_artifact_id"] else row["local_public_parent"]
        if selected in (row["candidate_artifact_id"], rnd.parent.artifact_id) and expected:
            assert abs(row["selected_metrics"]["macro_f1_fixed6"] - expected["macro_f1_fixed6"]) < 1e-12
        row["promoted"] = bool(row["candidate_artifact_id"] and selected == row["candidate_artifact_id"])
        row["state_sha256"] = pilot.digest(path)
        if number > 1:
            inheritance = row["lineage"]["inheritance"]
            assert inheritance["status"] == "MATCH" and inheritance.get("optimizer_verified") is True, inheritance
        host.parent_id = selected
        host.state_sources[number + 1] = rnd.state_saved
        host.history.append({"id": f"P3/{arm}/{number}", "round": number, **rnd.finish_calls[0]})
    pilot.json_file(root / f"round-{number:02d}.json", row)
    print(arm, number, row["completed"], row["error"], row.get("selected_metrics", {}).get("macro_f1_fixed6"), flush=True)
    return row


def frozen_reference(root, r30, release, number):
    archive = r30 / f"round-{number:02d}"
    historic = p2.read(archive / "round-summary.json")
    series = p2.read(archive / "state" / f"A-r{number:02d}" / "decision.json")
    parent = historic["parent_files"]["checkpoint.npz"]
    selected = historic["selected_files"]["checkpoint.npz"]
    selected_scores = historic["selected_public"]
    assert sum(item["support"] for item in historic["selected_classes"].values()) == release["validation_rows"]
    row = {"task": "A", "arm": "G0", "round": number, "mode": "frozen_r30",
           "projection": release, "measurement_source": str(archive),
           "parent_artifact_id": historic["parent"], "parent_checkpoint_sha256": parent,
           "selected_artifact_id": historic["selected"], "selected_checkpoint_sha256": selected,
           "local_public_parent": historic["parent_public"], "local_public_candidate": series.get("local_public_candidate"),
           "selected_metrics": {**selected_scores,
                                "class_recall": {label: info["recall"] for label, info in historic["selected_classes"].items()},
                                "worst_recall": min(info["recall"] for info in historic["selected_classes"].values())},
           "promoted": historic["action"] == "PROMOTE", "candidate_artifact_id": series.get("candidate_artifact_id"),
           "deterministic_guard_passed": series.get("deterministic_guard_passed"),
           "model_receipt_kind": "frozen_local_rule_reference", "calls": [], "error": None, "completed": True,
           "cpu_seconds": None, "wall_seconds": None, "lifetime_peak_rss_bytes": None,
           "archive_projection": series.get("projection"), "archive_sha256": pilot.digest(archive / "round-summary.json")}
    pilot.json_file(root / f"round-{number:02d}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data", "frozen-r30", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--design", choices=("chain", "matched"), required=True)
    parser.add_argument("--round", type=int, choices=DIAGNOSTIC)
    parser.add_argument("--cpu-pair", nargs=2, type=int)
    parser.add_argument("--gateway-seed", type=int, default=0)
    args = parser.parse_args()
    if (args.round is not None) != (args.design == "matched"):
        parser.error("matched requires one diagnostic round")
    if args.cpu_pair:
        psutil.Process().cpu_affinity(args.cpu_pair)
    caps = p2.pair.cap_local_process()
    root = args.output.resolve()
    root.mkdir(parents=True)
    pilot.json_file(root / "preregistered.json", {
        "design": args.design, "arm": args.arm, "budgets": CAPS, "resources": caps,
        "model_seed": args.gateway_seed, "training_seed": 42, "scope": "A_SIMULATED",
        "primary": "actual in-service fixed-six Macro-F1",
        "states": [args.round] if args.round else list(range(1, 11)),
        "r30_source": "frozen independent R30 production archive",
    })
    protocol = Protocol(args.protocol_dir, "high_utilization", "A", args.baseline, args.data)
    host = ReplayHost(protocol, root)
    provider = None
    if args.arm not in ("G0", "R2rules"):
        p2.pair.qwen_live.assert_live_enabled()
        provider = p2.pair.qwen_live.build_provider(p2.pair.qwen_live.MODELS["27b"], max_tokens=PLANNER_TOKEN_LIMIT,
                                                   thinking=False, max_calls=45, timeout_s=95,
                                                   total_tokens=240000, seed=args.gateway_seed)
        provider.config["bridge_overhead_s"] = 10
    previous = None
    for number in range(1, (args.round or 10) + 1):
        paths, projection = protocol.project(number, root / f"projection-{number:02d}")
        if args.round and number != args.round:
            continue
        if args.arm == "G0":
            row = frozen_reference(root, args.frozen_r30, projection, number)
            current = row["selected_checkpoint_sha256"]
        else:
            if args.round:
                fixed_parent(host, args.frozen_r30, number)
            row = run_round(host, root, number, paths, projection, args.arm, provider)
            if not row["completed"]:
                break
            current = row["selected_metrics"]["checkpoint_sha256"]
        if previous:
            assert previous == row["parent_checkpoint_sha256"]
        previous = current


if __name__ == "__main__":
    main()
