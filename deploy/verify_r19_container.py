"""Exercise the deployed SDK 1.0.4 train, predict and selection entry points offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk")]
from offline_smoke import (PACKAGES, execute, initial_artifact, round_trip,
                           validation_matching, verify_lineage_chain)


def fixture(source, destination, limit):
    rows = source.read_bytes().splitlines(keepends=True)
    indices = [(len(rows) * index) // min(limit, len(rows)) for index in range(min(limit, len(rows)))]
    destination.write_bytes(b"".join(rows[index] for index in indices))


def run_task(task, baseline, scratch, output, image, rounds):
    root = scratch / task
    package = baseline / PACKAGES[task]
    parent_id, artifacts = initial_artifact(package, root, task)
    initial = artifacts[parent_id][1]["files"][0]["sha256"].removeprefix("sha256:")
    train_path, validation = root / "train.jsonl", root / "validation.jsonl"
    fixture(package / "public/train.jsonl", train_path, 2048)
    fixture(package / "public/validation.jsonl", validation, 1200)
    state = None, ""
    history, decisions = [], []
    for index in range(1, rounds + 1):
        work = root / f"round-{index}"
        work.mkdir()
        observed, state = round_trip(
            image, task, index, 512, validation, train_path, work, parent_id, artifacts,
            history, state, '{"action":"PROMOTE"}', None, None,
            output / f"{task}-{index:02}.stderr.jsonl", score_via_prediction=True,
            observe_selection=True, sdk104=True, wall_seconds=60)
        parent_id = observed["effective_artifact_id"]
        decisions.append(observed)
    chain = verify_lineage_chain(task, decisions, initial, expected_rounds=rounds)
    if not chain["passed"] or any(not row["prediction_rows"] for row in decisions):
        raise ValueError(f"SDK round chain failed: {task} {chain}")
    return task, {"rounds": decisions, "lineage": chain,
                  "selected_artifact_id": parent_id}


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
                                    args.image, args.rounds) for task in PACKAGES]
                tasks = dict(job.result() for job in jobs)
            scope = "offline SDK JSONL and chunked protocol fixtures"
    (args.output / "sdk-rounds.json").write_text(json.dumps(
        {"scope": scope, "real_qwen_calls": 0,
         "describe": describe, "tasks": tasks}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
