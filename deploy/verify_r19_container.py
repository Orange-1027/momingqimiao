"""Exercise the deployed SDK 1.0.4 train, predict and selection entry points offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk")]
from offline_smoke import (PACKAGES, execute, initial_artifact, round_trip, verify_lineage_chain)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", default="zhixun-engine:r19-local")
    parser.add_argument("--rounds", type=int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    describe, = execute([args.image, "describe"])
    if describe["sdk_version"] != "1.0.4":
        raise ValueError("image must use pristine SDK 1.0.4")
    with tempfile.TemporaryDirectory(prefix="r19-offline-host-") as directory:
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(run_task, task, args.baseline, Path(directory), args.output,
                                args.image, args.rounds) for task in PACKAGES]
            tasks = dict(job.result() for job in jobs)
    (args.output / "sdk-rounds.json").write_text(json.dumps(
        {"scope": "offline SDK JSONL and chunked protocol fixtures", "real_qwen_calls": 0,
         "describe": describe, "tasks": tasks}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
