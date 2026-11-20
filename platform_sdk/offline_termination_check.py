"""Container-termination recovery check for the formal platform SDK.

A real round is started through the built image with the JSONL host protocol.
After the SDK has produced a frame (candidate / model reply / state upload) the
container is killed instead of being acknowledged, so the host never receives
``round_complete``. The same round is then retried from the host's *confirmed*
parent state (the state of the last acknowledged round), which is what a real
host does after a participant crash.

Honest scope: this exercises the local host-stub semantics and the SDK's
no-false-ACK behaviour. The real host's crash/state-commit transaction is still
``REAL_GATEWAY_UNVERIFIED``; nothing here proves official platform recovery.
"""
import argparse
import base64
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
from threading import Timer
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import offline_smoke as smoke  # noqa: E402

PROTOCOL = smoke.PROTOCOL
PACKAGES = smoke.PACKAGES
LEARNING_RATES = smoke.LEARNING_RATES


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def manifest_digest(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def read_decision(state_dir, dataset, index):
    path = pathlib.Path(state_dir) / f"{dataset}-r{index:02d}" / "decision.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_round(image, dataset, index, limits, validation, train_path, root, parent_id, artifacts,
              history, parent_state, *, kill_after=None, reply='{"action":"KEEP"}', timeout=600):
    """One JSONL round; optionally kill the container after a chosen frame."""
    task = "classification" if dataset == "A" else "regression"
    parent, receipt = artifacts[parent_id]
    candidate_id = f"local-{dataset}-candidate-{index}"
    call_id = f"local-{dataset}-call-{index}"
    state_in, parent_state_digest = parent_state
    start = {"type": "start", "protocol": PROTOCOL, "prompt": "本地协议夹具",
             "prompt_version": "industrial-workspace-flexible-v3", "dataset_key": dataset,
             "round_index": index, "task_contract": {"task": task},
             "model_name": "offline-stub", "max_output_tokens": limits,
             "parent_artifact": receipt, "parent_checkpoint_sha256": receipt["files"][0]["sha256"],
             "artifacts": [entry[1] for entry in artifacts.values()]}
    args = smoke.mount(train_path, "/data/train.jsonl") + smoke.mount(validation, "/data/validation.jsonl")
    args += smoke.mount(parent.parent, "/previous")
    if state_in:
        args += smoke.mount(state_in, "/state")
        start.update(state_path="/state", state_sha256=parent_state_digest)
    started = time.perf_counter()
    frames, killed_frame = [], None
    state_digest = parent_state_digest
    root = pathlib.Path(root)
    state_out = root / "state"
    stderr_path = root / f"round-{index}-{kill_after or 'ok'}.stderr.jsonl"
    with stderr_path.open("x", encoding="utf-8") as stderr, subprocess.Popen(
            smoke.BASE_RUN + args + [image, "train"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, encoding="utf-8", bufsize=1) as process:
        def send(frame):
            process.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
            process.stdin.flush()

        timer = Timer(timeout, process.kill)
        timer.start()
        acknowledged = False
        decision = None
        try:
            send(start)
            sequence = 0
            for line in process.stdout:
                frame = json.loads(line)
                kind = frame["type"]
                frames.append(kind)
                if kind not in ("round_complete", "round_failed"):
                    assert frame["id"] == sequence, frame
                    sequence += 1
                answer = {"id": frame.get("id")}
                send_reply = True
                if kind == "history_request":
                    send({**answer, "type": "history_response", "records": history})
                elif kind == "candidate_request":
                    descriptor = frame["artifact"]
                    file, = frame["files"]
                    assert file["path"] == "checkpoint.npz"
                    blob = base64.b64decode(file["data_base64"], validate=True)
                    assert digest(blob) == "sha256:" + frame["configuration"]["checkpoint_sha256"]
                    candidate = root / "candidate" / "checkpoint.npz"
                    candidate.parent.mkdir()
                    candidate.write_bytes(blob)
                    scores = smoke.host_scores(dataset, candidate, validation)
                    send({**answer, "type": "candidate_response", "artifact_id": candidate_id,
                          "summary": {"metrics": scores}})
                elif kind == "artifact_read_request":
                    artifact_id = frame["artifact_id"]
                    raw = artifacts[artifact_id][0].read_bytes()
                    offset, length = frame["offset"], frame["length"]
                    chunk = raw[offset:offset + length]
                    send({**answer, "type": "artifact_read_response",
                          "data_base64": base64.b64encode(chunk).decode(),
                          "eof": offset + len(chunk) == len(raw)})
                elif kind == "model_request":
                    response = smoke.model_reply(reply, frame["max_tokens"])
                    send({**answer, "type": "model_response", "call_id": call_id,
                          "response": response})
                elif kind == "state_request":
                    for file in frame["files"]:
                        path = state_out / file["path"]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(base64.b64decode(file["data_base64"], validate=True))
                    state_digest = manifest_digest({"files": frame["files"]})
                    send({**answer, "type": "state_response",
                          "state_sha256": state_digest})
                elif kind == "round_complete":
                    acknowledged = True
                    decision = read_decision(state_out, dataset, index)
                    send({"type": "round_ack", "accepted": True})
                elif kind == "round_failed":
                    decision = read_decision(state_out, dataset, index) if state_out.exists() else None
                else:
                    raise AssertionError(frame)
                if kill_after is not None and kind == kill_after:
                    killed_frame = kind
                    process.kill()
                    break
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
        returncode = process.wait(timeout=30)
    elapsed = time.perf_counter() - started
    result = {"frames": frames, "acknowledged": acknowledged, "killed_after": killed_frame,
              "returncode": returncode, "elapsed_seconds": round(elapsed, 3),
              "stderr": str(stderr_path)}
    return result, decision, (state_out, state_digest)


def parent_identity(model):
    return {"steps": model.meta["steps"],
            "checkpoint_sha256": None,
            "optimizer_sha256": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=pathlib.Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--datasets", default="A,B")
    args = parser.parse_args()
    baseline_root = args.baseline.resolve()
    scenarios = [
        ("kill_after_candidate", "candidate_request"),
        ("kill_after_selection", "model_request"),
        ("kill_after_state_upload", "state_request"),
    ]
    report = {"format": "zhixun.offline-termination-recovery/1",
              "evidence_class": "LOCAL_OFFLINE_HOST_STUB", "platform_contacted": False,
              "real_model_calls": 0, "image": args.image,
              "image_id": smoke.docker_image_identity(args.image)["id"],
              "docker_run_options": smoke.BASE_RUN, "datasets": {},
              "scope_note": ("本地 host-stub 语义；真实宿主崩溃/状态提交事务仍 "
                             "REAL_GATEWAY_UNVERIFIED。")}
    with tempfile.TemporaryDirectory(prefix="termination-") as directory:
        for dataset in [item for item in args.datasets.split(",") if item]:
            package = baseline_root / PACKAGES[dataset]
            original = package / "public/validation.jsonl"
            train_path = package / "public/train.jsonl"
            scratch = pathlib.Path(directory) / dataset
            scratch.mkdir()
            baseline_id, artifacts = smoke.initial_artifact(package, scratch, dataset)
            history = []
            state = (None, "")
            task_report = {"scenarios": [], "recovery_rounds": []}
            for name, kill_after in scenarios:
                # Every interruption scenario starts from the same confirmed host
                # state (round 1 not yet acknowledged), then retries round 1.
                scenario_state = (None, "")
                scenario_history = []
                root = scratch / name
                root.mkdir()
                crashed, _, _ = run_round(
                    args.image, dataset, 1, 512, original, train_path, root, baseline_id,
                    artifacts, scenario_history, scenario_state, kill_after=kill_after)
                assert not crashed["acknowledged"], crashed
                assert crashed["killed_after"] == kill_after, crashed
                task_report["scenarios"].append({"name": name, **crashed})
                # The host keeps only the last acknowledged state; retry this round.
                retry_root = scratch / (name + "-retry")
                retry_root.mkdir()
                recovered, decision, retry_state = run_round(
                    args.image, dataset, 1, 512, original, train_path, retry_root, baseline_id,
                    artifacts, scenario_history, scenario_state)
                assert recovered["acknowledged"], recovered
                assert decision is not None, recovered
                lineage = decision.get("lineage") or {}
                assert lineage.get("format") == smoke.LINEAGE_FORMAT, lineage
                assert (lineage.get("inheritance") or {}).get("status") == \
                    smoke.UNVERIFIED_NO_PRIOR_RECORD, lineage
                assert decision["selected_artifact_id"] == baseline_id
                history = [{"id": f"local-{dataset}-record-1"}]
                state = retry_state
                task_report["recovery_rounds"].append({
                    "name": name, "acknowledged": True, "frames": recovered["frames"],
                    "selected_artifact_id": decision["selected_artifact_id"],
                    "inheritance": (lineage.get("inheritance") or {}).get("status"),
                    "expected_next_parent": lineage.get("expected_next_parent")})
            # A normal second round then proves the recovered state is the parent state.
            final_root = scratch / "round-2"
            final_root.mkdir()
            final, decision2, final_state = run_round(
                args.image, dataset, 2, 512, original, train_path, final_root, baseline_id,
                artifacts, history, state)
            assert final["acknowledged"], final
            lineage2 = decision2.get("lineage") or {}
            inheritance = lineage2.get("inheritance") or {}
            assert inheritance.get("status") == smoke.MATCH, lineage2
            assert inheritance.get("optimizer_verified") is True, lineage2
            task_report["second_round"] = {
                "inheritance": inheritance.get("status"),
                "optimizer_verified": inheritance.get("optimizer_verified"),
                "parent_steps": (lineage2.get("parent") or {}).get("steps"),
                "expected_steps": (inheritance.get("expected") or {}).get("steps"),
                "parent_sha": (lineage2.get("parent") or {}).get("checkpoint_sha256"),
                "confirmed_decisions": sorted(
                    path.parent.name for path in pathlib.Path(state[0]).glob(f"{dataset}-r*/decision.json")),
            }
            report["datasets"][dataset] = task_report
    report["passed"] = all(
        item["second_round"]["inheritance"] == smoke.MATCH
        and item["second_round"]["optimizer_verified"] is True
        and all(scenario["returncode"] != 0 for scenario in item["scenarios"])
        for item in report["datasets"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "passed": report["passed"],
                      "datasets": list(report["datasets"])}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
