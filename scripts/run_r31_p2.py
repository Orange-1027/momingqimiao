"""Frozen R31-P2 diagnostic/forward ablation via the SDK entry and real Gateway."""
import argparse
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
import shutil
import time

import run_r31_pair as pair
from baselines import r31_experiment as pilot, r31_sequence
from contest_harness.errors import HarnessError
from offline_history_check import HostArtifact
from offline_smoke import dataset_classes, read_jsonl, score_image_outputs
from contest_harness import predict as sdk_predict
import io
import psutil
from run_r20_replay import Protocol, ReplayHost

DIAGNOSTIC = (5, 6)
FORWARD = (7, 8, 9)
DIAGNOSTIC_RECHECK = (2, 5, 6)
FORWARD_HOLDOUT = (10,)
EXPLORATION = (3, 5, 6)
ARMS = {
    "G0": ("rules", "none"),
    "G1": ("history", "none"),
    "G2": ("sequence_blind", "similar"),
    "G3": ("sequence_full", "similar"),
    "H-structured": ("history", "structured"),
    "H-similar": ("history", "similar"),
}
EXPLORATION_GOAL = (" A persistent class deficit with adequate validation support can justify a bounded experiment "
                    "even with no detected drift. Training an isolated candidate does not deploy it. "
                    "Judge whether a useful falsifiable test is available; explain a WAIT if none is justified.")
METRICS = ("fixed6_macro_f1_of_selected_artifact", "class_recall_and_worst_class",
           "promotion_and_gate_rejection", "valid_candidate_rate", "invalid_plan_rate",
           "candidate_cpu_wall", "worker_peak_rss", "qwen_tokens_latency")


def read(path):
    return json.loads(path.read_bytes())


def evidence_dirs(root):
    live = pair.qwen_live
    live.EVID = root / "model-evidence"
    live.LEDGER = live.EVID / "calls.jsonl"
    live.RAW_CALLS = live.EVID / "raw"
    live.PAYLOAD_DIR = live.EVID / "payloads"
    live.PROVIDER_AUDIT = live.EVID / "provider"


def frozen_inputs(r30, number):
    previous = r30 / f"round-{number-1:02d}"
    summary = read(previous / "round-summary.json")
    selected = summary["selected"]
    artifact = r30 / "initial" if selected == "local-base-A" else (
        r30 / f"round-{int(selected.rsplit('-', 1)[1]):02d}" / "candidate")
    for name, digest in summary["selected_files"].items():
        if "sha256:" + pilot.digest(artifact / name) != digest:
            raise ValueError("frozen parent digest mismatch")
    state = previous / "state"
    history = [{"id": f"R30/A/r{i:02d}", "round": i,
                "selection": read(state / f"A-r{i:02d}" / "decision.json")["selected_artifact_id"]}
               for i in range(1, number)]
    return selected, artifact, state, history


def make_round(protocol, r30, root, number, paths, projection, arm, provider):
    host = ReplayHost(protocol, root)
    selected, parent, state, history = frozen_inputs(r30, number)
    initial = root / "initial"
    for source in parent.iterdir():
        if source.is_file():
            shutil.copyfile(source, initial / source.name)
    descriptor = {"checkpoint_paths": sorted(p.name for p in parent.glob("*.npz")),
                  "code_paths": sorted(p.name for p in parent.glob("*.json")),
                  "predict_argv": list(pair.submission.PREDICT_ARGV)}
    host.artifacts = {selected: HostArtifact(selected, initial, descriptor)}
    host.parent_id, host.history = selected, history
    rnd = pair.LocalRound(host, round_index=number, parent_artifact=host.artifacts[selected],
                         train_path=paths["train"], validation_path=paths["validation"],
                         state_source=state, reply="KEEP", call_prefix=f"r31-p2-{arm}")
    rnd.dataset_key = "A"
    rnd.task = {"task": "classification"}
    rnd.r20_projection = projection
    rnd.max_output_tokens = 16384
    rnd.model_name = pair.qwen_live.MODELS["27b"]
    rnd.wall_seconds = 360
    rnd.prompt = "Improve A on authorized public validation while preserving risk controls, parent lineage and SDK contract."
    rnd.prompt_version = "local-task-objective"
    rnd.r31_planner_config = {**pair.MATRIX["G2-off-2048-compact"], "tokens": 1024}
    rnd.r31_candidate_slots = 2
    # LocalRound grants the deterministic SDK host receipt only to G0.
    rnd.arm, rnd.provider, rnd.shim = arm, provider, None
    return rnd


def verify_active(rnd, selected, validation):
    artifact = rnd.host.artifacts[selected]
    rows = read_jsonl(validation)
    os.environ["CONTEST_ARTIFACT_PATH"] = "checkpoint.npz"
    os.environ["CONTEST_PREDICTION_CONTEXT"] = json.dumps({
        "protocol": "contest.predict-context.v1", "dataset_key": "A", "task": "classification",
        "artifact": artifact.descriptor, "artifact_id": selected,
    })
    original_dir = sdk_predict.model_dir
    sdk_predict.model_dir = lambda: artifact.directory
    pair.submission.load_prediction_model.cache_clear()
    frames = io.StringIO("".join(json.dumps({"task": "classification", "inputs": row["inputs"]}) + "\n"
                                for row in rows))
    stream = io.StringIO()
    wall = time.monotonic()
    try:
        sdk_predict.serve_predictions(pair.submission.predict, frames, stream)
    finally:
        sdk_predict.model_dir = original_dir
    elapsed = time.monotonic() - wall
    predictions = [json.loads(l) for l in stream.getvalue().splitlines()]
    classes = dataset_classes("A")
    scores = score_image_outputs("A", rows, predictions, classes)
    support = dict.fromkeys(classes, 0)
    hits = dict.fromkeys(classes, 0)
    f1 = dict.fromkeys(classes, 0)
    predicted_support = dict.fromkeys(classes, 0)
    for row, result in zip(rows, predictions, strict=True):
        expected = row["answer"]
        chosen = max(result["outputs"], key=lambda value: value["score"])["label"]
        support[expected] += 1
        predicted_support[chosen] += 1
        hits[expected] += expected == chosen
    for label in classes:
        denominator = support[label] + predicted_support[label]
        f1[label] = 2 * hits[label] / denominator if denominator else 0
    recall = {name: hits[name] / n for name, n in support.items() if n}
    return {**scores, "macro_f1_fixed6": sum(f1.values()) / len(classes), "class_recall": recall,
            "class_f1": f1, "worst_recall": min(recall.values()), "seconds": elapsed, "rows": len(rows),
            "checkpoint_sha256": artifact.checkpoint_sha256}


def run_arm(protocol, r30, state_root, number, paths, projection, arm, provider, *, exploration=False):
    root = state_root / arm
    root.mkdir()
    (root / "work").mkdir()
    mode, retrieval = ARMS[arm]
    if exploration:
        retrieval = "none"
    os.environ.update(CONTEST_WORK=str(root / "work"), CONTEST_TRIAL2="1", CONTEST_R25_MODE="fixed",
                      CONTEST_GAS_HISTORY="off", CONTEST_R31_PLANNER="0" if arm == "G0" else "1",
                      CONTEST_R31_MODE="parallel" if arm == "G0" else mode, CONTEST_R31_RETRIEVAL=retrieval,
                      CONTEST_TRAINING_POLICY="legacy", CONTEST_OBSERVE_ROUNDS="1", CONTEST_ON_DEMAND="1",
                      CONTEST_AUX_MODE="off")
    os.environ.pop("CONTEST_R19_ARM_A", None)
    rnd = make_round(protocol, r30, root, number, paths, projection, arm, provider)
    if exploration:
        rnd.prompt += EXPLORATION_GOAL
    start_cpu, start_wall = time.process_time(), time.monotonic()
    error = None
    with (root / "events.jsonl").open("x", encoding="utf8") as events:
        try:
            with redirect_stderr(events):
                pair.submission.train(rnd)
        except HarnessError as exc:
            error = exc.code
    result = {"arm": arm, "round": number, "task": "A", "mode": mode, "retrieval": retrieval,
              "projection": projection, "error": error, "completed": len(rnd.finish_calls) == 1,
              "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
              "cpu_seconds": time.process_time() - start_cpu, "wall_seconds": time.monotonic() - start_wall,
              "lifetime_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
              "model_receipt_kind": "deterministic_local_host" if arm == "G0" else "pytrio",
              "calls": rnd.shim.records if rnd.shim else []}
    if result["completed"]:
        decision_path = rnd.state_saved / f"A-r{number:02d}" / "decision.json"
        decision = read(decision_path)
        for key in ("candidate_artifact_id", "selected_artifact_id", "parent_artifact_id",
                    "local_public_parent", "local_public_candidate", "deterministic_guard_passed",
                    "candidate_guard_reason", "gas_key_class_risk", "r31_experiment", "experiment"):
            result[key] = decision.get(key)
        selected = result["selected_artifact_id"]
        result["selected_metrics"] = verify_active(rnd, selected, paths["validation"])
        expected = decision["local_public_candidate"] if selected == decision["candidate_artifact_id"] else decision["local_public_parent"]
        if selected in (decision["candidate_artifact_id"], decision["parent_artifact_id"]):
            assert abs(expected["macro_f1_fixed6"] - result["selected_metrics"]["macro_f1_fixed6"]) < 1e-12
        result["promoted"] = bool(decision["candidate_artifact_id"] == selected)
        result["state_decision_sha256"] = pilot.digest(decision_path)
    pilot.json_file(root / f"round-{number:02d}.json", result)
    print(number, arm, result["completed"], error, result.get("selected_metrics", {}).get("macro_f1_fixed6"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data", "frozen-r30", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=("diagnostic", "forward", "diagnostic-recheck", "forward-holdout", "exploration-diagnostic", "all"), default="all")
    parser.add_argument("--round", type=int, choices=(2, 3, *DIAGNOSTIC, *FORWARD, *FORWARD_HOLDOUT))
    parser.add_argument("--cpu-pair", nargs=2, type=int)
    args = parser.parse_args()
    if args.cpu_pair:
        psutil.Process().cpu_affinity(args.cpu_pair)
    caps = pair.cap_local_process()
    pair.qwen_live.assert_live_enabled()
    root = args.output.resolve()
    root.mkdir(parents=True)
    design = {
        "diagnostic": DIAGNOSTIC, "forward": FORWARD, "diagnostic-recheck": DIAGNOSTIC_RECHECK,
        "forward-holdout": FORWARD_HOLDOUT, "exploration-diagnostic": EXPLORATION,
        "all": DIAGNOSTIC + FORWARD,
    }
    exploration = args.split == "exploration-diagnostic"
    pilot.json_file(root / "preregistered.json", {
        "scope": "A_SIMULATED", "design": args.split, "selected_rounds": design[args.split],
        "arms": {key: (ARMS[key][0], "none") for key in ("G2", "G3")} if exploration else ARMS,
        "round_objective_suffix": EXPLORATION_GOAL if exploration else None,
        "metrics": METRICS, "fixed_parent": "frozen R30 selection at the previous round",
        "pairing": "independent fixed-parent arms; sequence feedback compared only when first executed spec matches",
        "round_wall_seconds": 360, "max_slots": 2, "max_auxiliaries": 1, "max_work_units": r31_sequence.WORK,
        "max_work_units_per_candidate": r31_sequence.STAGE_WORK, "resource_caps": caps,
        "gateway": "Qwen/Qwen3.8-27B", "token_limit_per_call": 1024, "gateway_timeout_seconds": 95, "max_calls_per_state": 16,
        "winner": "selected macro-F1 difference > 1e-12 on same public validation",
    })
    numbers = design[args.split]
    if args.round is not None:
        if args.round not in numbers:
            parser.error("round does not match the requested split")
        numbers = (args.round,)
    protocol = Protocol(args.protocol_dir, "high_utilization", "A", args.baseline, args.data)
    for number in range(1, max(numbers) + 1):
        paths, projection = protocol.project(number, root / f"projection-{number:02d}")
        if number not in numbers:
            continue
        state_root = root / f"r{number:02d}"
        state_root.mkdir()
        evidence_dirs(state_root)
        provider = pair.qwen_live.build_provider(pair.qwen_live.MODELS["27b"], max_tokens=1024, thinking=False,
                                                 max_calls=16, timeout_s=95, total_tokens=100000)
        provider.config["bridge_overhead_s"] = 10
        arms = ("G2", "G3") if exploration else ARMS if number in DIAGNOSTIC else tuple(ARMS)[:4]
        for arm in arms:
            run_arm(protocol, args.frozen_r30, state_root, number, paths, projection, arm, provider,
                    exploration=exploration)


if __name__ == "__main__":
    main()
