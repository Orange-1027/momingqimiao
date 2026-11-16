"""Test the actual image using public baseline data and a local RPC host."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

IMAGE = "zhixun-r11-sdk:1.0.2"
PROTOCOL = "contest.harness.workspace.v2"
PACKAGES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
BASE_RUN = ["docker", "run", "--rm", "-i", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--cpus", "4", "--memory", "8g",
            "--tmpfs", "/workspace:rw,mode=1777", "--tmpfs", "/tmp:rw,mode=1777"]


def json_rows(payloads):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in payloads)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mount(path, target):
    return ["--mount", f"type=bind,source={path},target={target},readonly"]


def execute(args, frames):
    result = subprocess.run(BASE_RUN + args, input=json_rows(frames), capture_output=True,
                            encoding="utf-8", timeout=150)
    if result.returncode:
        raise RuntimeError(result.stderr + "\n" + result.stdout[:500])
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def exercise_round(dataset, task, public, root, parent, history, state_in, index):
    root.mkdir()
    current = root / "previous"
    current.mkdir()
    checkpoint = current / "checkpoint.npz"
    checkpoint.write_bytes(parent["checkpoint"].read_bytes())
    sha = digest(checkpoint)
    candidate_id = f"local-candidate-{dataset}-{index}"
    call_id = f"local-stub-call-{dataset}-{index}"
    parent_receipt = {
        "artifact_id": parent["id"],
        "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                     "predict_argv": ["python3", "/app/harness.py", "predict"]},
        "files": [{"path": "checkpoint.npz", "sha256": "sha256:" + sha,
                   "size_bytes": checkpoint.stat().st_size}],
    }
    start = {"type": "start", "protocol": PROTOCOL, "prompt": "本地协议夹具",
             "prompt_version": "industrial-workspace-flexible-v3", "dataset_key": dataset,
             "round_index": index, "task_contract": {"task": task},
             "model_name": "offline-stub", "max_output_tokens": 256,
             "parent_artifact": parent_receipt, "parent_checkpoint_sha256": "sha256:" + sha,
             "artifacts": [parent_receipt]}
    args = mount(public, "/data") + mount(current, "/previous")
    if state_in is not None:
        args += mount(state_in, "/state")
        start.update(state_path="/state", state_sha256="sha256:" + "11" * 32)
    reply = [
        start,
        {"type": "history_response", "id": 0, "records": history},
        {"type": "candidate_response", "id": 1, "artifact_id": candidate_id, "summary": {"metrics": {}}},
        {"type": "model_response", "id": 2, "call_id": call_id,
         "response": {"choices": [{"message": {"content": '{"action":"PROMOTE"}'}}]}},
        {"type": "state_response", "id": 3, "state_sha256": "sha256:" + "11" * 32},
        {"type": "round_ack", "accepted": True},
    ]
    frames = execute(args + [IMAGE, "train"], reply)
    assert [f["type"] for f in frames] == ["history_request", "candidate_request",
                                           "model_request", "state_request", "round_complete"]
    _, candidate, model, state, complete = frames
    assert candidate["parent_artifact_id"] == parent["id"]
    assert candidate["parent_checkpoint_sha256"] == "sha256:" + sha
    assert candidate["artifact"]["checkpoint_paths"] == ["checkpoint.npz"]
    assert [row["path"] for row in candidate["files"]] == ["checkpoint.npz"]
    assert candidate["configuration"]["final_steps"] > candidate["configuration"]["initial_steps"]
    assert complete["record"]["model_call_ids"] == [call_id]
    assert complete["record"]["history_ids"] == [row["id"] for row in history][-3:]
    if index == 2:
        assert "recent_round_outcomes" in model["messages"][0]["content"]
        assert '"round": 1' in model["messages"][0]["content"]
    target = root / "candidate"
    target.mkdir()
    saved = target / "checkpoint.npz"
    saved.write_bytes(base64.b64decode(candidate["files"][0]["data_base64"], validate=True))
    assert digest(saved) == candidate["configuration"]["checkpoint_sha256"]
    state_out = root / "state-out"
    for f in state["files"]:
        file = state_out / f["path"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(base64.b64decode(f["data_base64"], validate=True))
    training = json.loads((state_out / f"{dataset}-r{index:02d}" / "training.json").read_text(encoding="utf-8"))
    assert training["parent_checkpoint_sha256"] == "sha256:" + sha
    assert training["checkpoint_sha256"] == "sha256:" + digest(saved)
    with (public / "validation.jsonl").open(encoding="utf-8") as handle:
        samples = [{"task": task, "inputs": json.loads(next(handle))["inputs"]} for _ in range(2)]
    context = {"protocol": "contest.predict-context.v1", "dataset_key": dataset, "task": task,
               "artifact": candidate["artifact"], "artifact_id": candidate_id}
    outputs = execute(mount(target, "/model") + [
        "-e", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz",
        "-e", "CONTEST_PREDICTION_CONTEXT=" + json.dumps(context),
        IMAGE, "predict"], samples)
    assert len(outputs) == 2
    if dataset == "A":
        assert all(len(row["outputs"]) == 6 for row in outputs)
    else:
        assert all(row["outputs"]["value"] >= 0 for row in outputs)
    selected = complete["record"]["selected_artifact_id"]
    assert selected in (parent["id"], candidate_id)
    return {
        "passed": True, "parent_id": parent["id"], "parent_sha256": sha,
        "candidate_id": candidate_id, "candidate_sha256": digest(saved), "selected_id": selected,
        "steps": [training["initial_steps"],training["final_steps"]],
        "validation_before": training["validation_before"], "validation_after": training["validation_after"],
        "history_ids": complete["record"]["history_ids"], "model_receipts": 1, "prediction_rows": len(outputs),
    }, {"id": candidate_id, "checkpoint": saved}, state_out


def task_smoke(baseline, temp, dataset):
    package = baseline / PACKAGES[dataset]
    task = "classification" if dataset == "A" else "regression"
    parent = {"id": "local-official-" + dataset, "checkpoint": package / "checkpoint.npz"}
    first, candidate, state = exercise_round(dataset, task, package / "public",
                                              temp / f"{dataset}-1", parent, [], None, 1)
    selected = candidate if first["selected_id"] == candidate["id"] else parent
    history = [{"id": f"local-record-{dataset}-1"}]
    second, _, _ = exercise_round(dataset, task, package / "public",
                                  temp / f"{dataset}-2", selected, history, state, 2)
    assert second["parent_sha256"] == digest(selected["checkpoint"])
    result = {"rounds": [first, second], "next_round_used_selected_artifact": True}
    if selected is parent:
        example, _, _ = exercise_round(dataset, task, package / "public",
                                        temp / f"{dataset}-mechanical", candidate, history, state, 2)
        assert example["steps"][0] == first["steps"][1]
        result["controlled_alternative_parent_probe"] = example
    else:
        assert second["steps"][0] == first["steps"][1]
    return dataset,result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args=p.parse_args()
    describe,=execute([IMAGE, "describe"], [])
    assert describe["protocol"] == PROTOCOL and describe["sdk_version"] == "1.0.2"
    with tempfile.TemporaryDirectory(prefix="zhixun-sdk-smoke-") as directory:
        with ThreadPoolExecutor(max_workers=3) as executor:
            tasks=dict(executor.map(lambda dataset: task_smoke(args.baseline.resolve(), Path(directory), dataset), PACKAGES))
    result={"describe":describe, "evidence":"LOCAL_OFFLINE_HOST_STUB",
            "platform_contacted":False,"real_model_calls":0,"tasks":tasks}
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({key:[r["steps"] for r in item["rounds"]] for key,item in tasks.items()}))


if __name__ == "__main__":
    main()
