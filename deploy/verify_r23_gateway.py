"""Replay the production SDK entry on released projections or live Qwen cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in (ROOT / "src", ROOT / "platform_sdk", ROOT / "platform_sdk/sdk")]
from offline_smoke import PACKAGES, execute, initial_artifact, round_trip, verify_lineage_chain
from verify_r19_container import fixture
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider
import numpy as np

MODEL = "Qwen/Qwen3.8-27B"
CLASSES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


def live_responder(args, output):
    config = read(ROOT / "configs/llm/native_provider.json")
    config.update(model_id=MODEL, max_tokens=512, enable_thinking=False, timeout_s=65,
                  budget={"max_calls": 2, "max_total_tokens": 10000})
    provider = NativePyTrioProvider(config=config, interpreter=args.interpreter, evidence_dir=output)
    if not provider.readiness()["ready"]:
        raise RuntimeError("real PyTRiO Gateway is unavailable")
    responses = []

    def call(frame):
        # The production prompt contains aggregate validation metrics and histories.
        messages = frame["messages"]
        options = {k: frame[k] for k in ("max_tokens", "temperature", "enable_thinking")}
        response = provider.sample(messages, overrides=options)
        evidence = {"model": MODEL, "request": {"messages": messages, **options},
                    "gateway_reply": response, "local_sdk_bridge_id": "mock host namespace only"}
        responses.append(evidence)
        write(output / f"gateway-{len(responses):02}.json", evidence)
        if not response.get("ok"):
            raise RuntimeError("real Gateway returned no usable response")
        usage = response.get("usage", {})
        return {"model": MODEL, "choices": [{"finish_reason": response.get("finish_reason"),
                                           "message": {"role": "assistant", "content": response.get("text")}}],
                "usage": {"prompt_tokens": usage.get("input_tokens"),
                          "completion_tokens": usage.get("output_tokens"),
                          "total_tokens": usage.get("total_tokens")}}
    return call, responses


def gas_rows(shards, destination):
    with destination.open("w", encoding="utf-8") as stream:
        for shard in shards:
            with np.load(shard, allow_pickle=False) as data:
                for sid, x, y in zip(data["ids"], data["x"], data["y"]):
                    record = {"id": str(sid), "inputs": {"features": x.tolist()}, "answer": CLASSES[int(y)]}
                    stream.write(json.dumps(record) + "\n")


def run(args, task, workspace):
    work = workspace / task
    output = args.output / task
    output.mkdir()
    package = args.baseline / PACKAGES[task]
    initial, artifacts = initial_artifact(package, work, task)
    sha = artifacts[initial][1]["files"][0]["sha256"].removeprefix("sha256:")
    parent, state, history, decisions = initial, (None, ""), [], []
    provider, responses, source_rows = None, [], {}
    if args.live:
        provider, responses = live_responder(args, output)
    elif task != "A":
        source_rows = {json.loads(line)["id"]: line
                       for line in (package / "public/train.jsonl").read_bytes().splitlines(keepends=True)}
    if args.validation_limit and not args.live and task != "A":
        bounded_validation = work / "validation-bounded.jsonl"
        fixture(package / "public/validation.jsonl", bounded_validation, args.validation_limit)
    else:
        bounded_validation = None
    shards = []
    for index in range(1, 2 if args.live else 11):
        round_dir = work / f"r{index:02}"
        round_dir.mkdir()
        train = round_dir / "train.jsonl"
        valid = bounded_validation or package / "public/validation.jsonl"
        if args.live:
            fixture(package / "public/train.jsonl", train, 2048)
            held = round_dir / "validation.jsonl"
            fixture(valid, held, 1200)
            valid = held
        else:
            cohort = args.projections / task / "fit" / f"{index:02}.npz"
            if cohort.exists():
                shards.append(cohort)
            if task == "A":
                gas_rows(shards, train)
                valid = round_dir / "validation.jsonl"
                gas_rows([args.projections / task / "valid" / f"{min(index, 7):02}.npz"], valid)
            else:
                with train.open("wb") as stream:
                    for shard in shards:
                        with np.load(shard, allow_pickle=False) as data:
                            stream.writelines(source_rows[sid] for sid in data["ids"])
        row, state = round_trip(
            args.image, task, index, 512, valid, train, round_dir, parent, artifacts,
            history, state, '{"action":"PROMOTE"}' if not args.live else None, None, None,
            output / f"round-{index:02}.stderr.jsonl", score_via_prediction=not args.batch_host_score,
            observe_selection=True, sdk104=True, wall_seconds=110 if args.live else 90,
            selection_responder=provider, gateway_model_name=MODEL if args.live else "offline-stub")
        parent = row["effective_artifact_id"]
        decisions.append(row)
    chain = verify_lineage_chain(task, decisions, sha, expected_rounds=len(decisions))
    if not chain["passed"]:
        raise ValueError(chain)
    result = {"task": task, "lineage": chain, "rounds": decisions,
              "real_gateway_calls": len(responses), "gateway_audit": "per-call gateway JSON logs"}
    write(output / "result.json", result)
    return task, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--projections", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--task", choices=tuple("ABC"))
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--batch-host-score", action="store_true")
    parser.add_argument("--interpreter", default="python")
    args = parser.parse_args()
    if args.live and args.batch_host_score:
        parser.error("live cases require the actual image prediction entry")
    if not args.live and not args.projections:
        parser.error("development replay requires released projections")
    if args.validation_limit is not None and args.validation_limit < 1:
        parser.error("validation limit must be positive")
    args.output.mkdir(parents=True)
    describe, = execute([args.image, "describe"])
    if describe["sdk_version"] != "1.0.4":
        raise ValueError("wrong SDK")
    with tempfile.TemporaryDirectory(prefix="r23-sdk-") as directory:
        with ThreadPoolExecutor(max_workers=3) as workers:
            tasks = dict(workers.map(lambda t: run(args, t, Path(directory)), args.task or "ABC"))
    write(args.output / "summary.json", {"describe": describe, "tasks": tasks,
          "scope": "real PyTRiO responses through offline SDK host bridge" if args.live else
                   "released projections through offline SDK host with deterministic selection replies",
          "validation_limit": args.validation_limit,
          "scorer": "offline host batched Model.predict" if args.batch_host_score else "image predict JSONL",
          "official_platform_runs": 0})


if __name__ == "__main__":
    main()
