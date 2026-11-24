"""Exercise the deployed SDK 1.0.4 train, predict and selection entry points offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk")]
from offline_smoke import (BASE_RUN, DOCKER_TIMEOUT, PACKAGES, execute, initial_artifact,
                           prediction_command, round_trip, stderr_events,
                           validation_matching, verify_lineage_chain)


def fixture(source, destination, limit, *, without_meta=False):
    rows = source.read_bytes().splitlines(keepends=True)
    size = min(limit, len(rows))
    selected = (rows[(len(rows) * index) // size] for index in range(size))
    if without_meta:
        records = (json.loads(row) for row in selected)
        selected = (json.dumps({key: record[key] for key in ("id", "inputs", "answer")}).encode() + b"\n"
                    for record in records)
    destination.write_bytes(b"".join(selected))


def verify_fixed_round(task, index, round_record, events):
    assert round_record["policy"]["r25_mode"] == "fixed"
    assert round_record["observed_drift"]["status"] == "OBSERVED"
    assert round_record["observed_drift"]["previous_round"] == (index - 1 if index > 1 else None)
    signals = round_record["observed_drift"]["signals"]
    assert ("INSUFFICIENT_EVIDENCE" in signals) == (index == 1), (task, index, signals)
    stages = {row["stage"] for row in events if row["event"] == "round_stage_duration" and row["succeeded"]}
    assert {"main_training", "candidate_upload_and_host_scoring", "model_selection",
            "drift_observation", "finish_ack"} <= stages, (task, index, stages)
    resource = next(row for row in events if row["event"] == "round_worker_resources")
    assert resource["cpu_quota_cores"] == 2 and resource["memory_limit_bytes"] == 4 * 1024**3, resource
    if task == "A":
        assert round_record["policy"]["gas_recipe_fallback"]["effective_arm"] == "r25_a_quota_mild"
    if task == "B":
        risk = round_record["regression_layer_risk"]
        assert risk["device_guard"]["status"] == "INSUFFICIENT_EVIDENCE", risk
        assert risk["decision_reason"] != "per_device_degradation", risk


def verify_final_prediction(image, task, validation, artifact_id, entry, log_path):
    checkpoint, receipt = entry
    kwargs = dict(input="".join(json.dumps({"task": "classification" if task == "A" else "regression",
                                           "inputs": row["inputs"]}) + "\n"
                                for row in (json.loads(line) for line in validation.read_bytes().splitlines())),
                  capture_output=True, encoding="utf-8", timeout=DOCKER_TIMEOUT)
    run = subprocess.run(BASE_RUN + prediction_command(image, task, checkpoint, receipt["artifact"], artifact_id),
                         **kwargs, check=True)
    log_path.write_text(run.stderr, encoding="utf-8")
    summary, = [row for row in stderr_events(log_path) if row["event"] == "prediction_worker_summary"]
    assert summary["artifact_id"] == artifact_id
    assert summary["rows"] == len(run.stdout.splitlines()) == len(validation.read_bytes().splitlines())
    return summary


def run_task(task, baseline, scratch, output, image, rounds, *, verify_fixes=False):
    root = scratch / task
    package = baseline / PACKAGES[task]
    parent_id, artifacts = initial_artifact(package, root, task)
    initial = artifacts[parent_id][1]["files"][0]["sha256"].removeprefix("sha256:")
    train_path, validation = root / "train.jsonl", root / "validation.jsonl"
    fixture(package / "public/train.jsonl", train_path, 2048, without_meta=verify_fixes)
    fixture(package / "public/validation.jsonl", validation, 1200, without_meta=verify_fixes)
    state = None, ""
    inherited_hgb = False
    history, decisions = [], []
    for index in range(1, rounds + 1):
        work = root / f"round-{index}"
        work.mkdir()
        stderr_path = output / f"{task}-{index:02}.stderr.jsonl"
        observed, state = round_trip(
            image, task, index, 512, validation, train_path, work, parent_id, artifacts,
            history, state, '{"action":"PROMOTE"}', None, None, stderr_path,
            score_via_prediction=True, observe_selection=True, sdk104=True, wall_seconds=60)
        if verify_fixes:
            events = stderr_events(stderr_path)
            verify_fixed_round(task, index, observed, events)
            if task == "C" and "aux_r28_hgb.joblib" in artifacts[parent_id][1]["artifact"]["code_paths"]:
                files = {row["file"] for row in events if row["event"] == "parent_aux_verified"}
                assert {"aux_r28_hgb.joblib", "aux_r28_hgb.json"} <= files
                inherited_hgb = True
        parent_id = observed["effective_artifact_id"]
        decisions.append(observed)
    chain = verify_lineage_chain(task, decisions, initial, expected_rounds=rounds)
    if not chain["passed"] or any(not row["prediction_rows"] for row in decisions):
        raise ValueError(f"SDK round chain failed: {task} {chain}")
    result = {"rounds": decisions, "lineage": chain, "selected_artifact_id": parent_id}
    if verify_fixes:
        if task == "C":
            assert inherited_hgb, "no promoted HGB auxiliary was verified on the next round"
        result["final_public_prediction"] = verify_final_prediction(
            image, task, validation, parent_id, artifacts[parent_id], output / f"{task}-final-predict.stderr.jsonl")
    return task, result


def verify_rollback_wait(baseline, root, output, image):
    """Use bounded protocol fixtures so both branches are deliberately exercised."""
    task = "C"
    package = baseline / PACKAGES[task]
    initial_id, artifacts = initial_artifact(package, root, task)
    initial_path, receipt = artifacts[initial_id]
    initial = receipt["files"][0]["sha256"].removeprefix("sha256:")
    train_path, validation = root / "train.jsonl", root / "validation.jsonl"
    fixture(package / "public/train.jsonl", train_path, 2048)
    fixture(package / "public/validation.jsonl", validation, 1200)

    def wait_reply(payload):
        assert "INSUFFICIENT_EVIDENCE" in payload["allowed_drift_types"]
        return json.dumps({"action": "WAIT", "drift_type": "INSUFFICIENT_EVIDENCE",
                           "evidence_ids": ["support"], "reason": "协议夹具等待新证据",
                           "comparisons": {"WAIT": "保留已恢复的父产物", "TRAIN": "等待新证据后再比较"}},
                          ensure_ascii=False)

    history, decisions, state = [], [], (None, "")
    parent = initial_id
    for index, action in enumerate(("PROMOTE", "ROLLBACK", "WAIT"), 1):
        work = root / f"action-{index}"
        work.mkdir()
        projection = validation
        if action == "ROLLBACK":
            projection = validation_matching(initial_path, validation, work / "synthetic-rollback.jsonl")
        wait = action == "WAIT"
        result, state = round_trip(
            image, task, index, 512, projection, train_path, work, parent, artifacts,
            history, state, json.dumps({"action": action}),
            f"local-{task}-candidate-1" if action == "PROMOTE" else initial_id, None,
            output / f"{action.lower()}.stderr.jsonl", score_via_prediction=True,
            sdk104=True, wall_seconds=60, should_train=not wait,
            training_policy="qwen" if wait else None, strategy_reply=wait_reply if wait else None)
        decisions.append(result)
        parent = result["effective_artifact_id"]
    chain = verify_lineage_chain(task, decisions, initial, expected_rounds=3)
    if not chain["passed"] or decisions[1]["lineage"]["selected"]["source"] != "rollback":
        raise ValueError(f"rollback lineage did not pass: {chain}")
    return {task: {"rounds": decisions, "lineage": chain, "selected_artifact_id": parent}}


def verify_selection_retry(baseline, root, output, image):
    """Reproduce a truncated reply with a successful RPC on the shipped image."""
    task = "C"
    package = baseline / PACKAGES[task]
    results = {}
    for label, retry_reply, promote in (
            ("retry-promotes", '{"action":"PROMOTE"}', True),
            ("retry-truncated", "reasoning_only", False)):
        scratch = root / label
        initial, artifacts = initial_artifact(package, scratch, task)
        initial_sha = artifacts[initial][1]["files"][0]["sha256"].removeprefix("sha256:")
        train_path, validation = scratch / "train.jsonl", scratch / "validation.jsonl"
        fixture(package / "public/train.jsonl", train_path, 2048)
        fixture(package / "public/validation.jsonl", validation, 1200)
        history = []
        for index in (1, 2):
            (scratch / f"round-{index}").mkdir()
        expected = "local-C-candidate-1" if promote else initial
        first, state = round_trip(
            image, task, 1, 512, validation, train_path, scratch / "round-1",
            initial, artifacts, history, (None, ""), "reasoning_only", expected, None,
            output / f"{label}-01.stderr.jsonl", score_via_prediction=True, sdk104=True,
            wall_seconds=60, retry_reply=retry_reply)
        assert first["first_selection_reply"]["parse_error"] == "output_truncated"
        assert first["candidate_artifact_id"] and first["deterministic_guard_passed"]
        second, _state = round_trip(
            image, task, 2, 512, validation, train_path, scratch / "round-2",
            expected, artifacts, history, state, '{"action":"KEEP"}', expected, None,
            output / f"{label}-02.stderr.jsonl", score_via_prediction=True, sdk104=True,
            wall_seconds=60)
        rounds = [first, second]
        chain = verify_lineage_chain(task, rounds, initial_sha, expected_rounds=2)
        assert chain["passed"], chain
        results[label] = {"rounds": rounds, "lineage": chain}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", default="zhixun-engine:r19-local")
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--actions-only", action="store_true")
    scenario.add_argument("--selection-retry", action="store_true")
    scenario.add_argument("--verify-trial-fixes", action="store_true",
                          help="check metadata-free projections, timing, and promoted C auxiliary inheritance")
    parser.add_argument("--rounds", type=int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    describe, = execute([args.image, "describe"])
    if describe["sdk_version"] != "1.0.4":
        raise ValueError("image must use pristine SDK 1.0.4")
    with tempfile.TemporaryDirectory(prefix="r19-offline-host-") as directory:
        if args.selection_retry:
            tasks = verify_selection_retry(args.baseline, Path(directory), args.output, args.image)
            scope = "offline SDK selection retry after successfully returned truncated replies"
        elif args.actions_only:
            tasks = verify_rollback_wait(args.baseline, Path(directory), args.output, args.image)
            scope = "offline protocol action fixture; rollback uses synthetic outcome labels"
        else:
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = [pool.submit(run_task, task, args.baseline, Path(directory), args.output,
                                    args.image, args.rounds, verify_fixes=args.verify_trial_fixes)
                        for task in PACKAGES]
                tasks = dict(job.result() for job in jobs)
            scope = ("offline SDK 1.0.4 metadata-free public fixtures"
                     if args.verify_trial_fixes else "offline SDK JSONL and chunked protocol fixtures")
    (args.output / "sdk-rounds.json").write_text(json.dumps(
        {"scope": scope, "real_qwen_calls": 0,
         "describe": describe, "tasks": tasks}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
