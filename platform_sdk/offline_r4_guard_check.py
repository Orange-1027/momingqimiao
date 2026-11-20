"""Exercise the official SDK CLI against a synthetic host, natively or in Docker."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Timer

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from baselines.model import Model
from baselines.data import flatten
from baselines.history import load_pool
from offline_smoke import (BASE_RUN, PROTOCOL, digest, docker_env, host_scores, make_artifact_receipt,
                           manifest_digest, model_reply, mount, receive_candidate_files, stderr_events)

SDK = Path(__file__).resolve().parent
CLASSES = json.loads((SDK / "baselines/configs/A.json").read_bytes())["classes"]
ARGV = ["python3", "/app/harness.py", "predict"]
SYNTHETIC_ROWS = 144


def samples(prefix, offset=0, count=SYNTHETIC_ROWS):
    rng = np.random.default_rng(3519 + offset)
    rows = []
    for i in range(count):
        label = i % 6
        features = rng.uniform(-.035, .035, 128)
        features[label] += 2
        rows.append({"id": f"{prefix}-{i}", "inputs": {"features": features.tolist()},
                     "answer": CLASSES[label]})
    return rows


def write_projection(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def relabel(rows, checkpoint):
    model = Model.load(checkpoint)
    scores = model.predict(np.asarray([row["inputs"]["features"] for row in rows]))
    return [row | {"answer": CLASSES[label]} for row, label in zip(rows, scores.argmax(axis=1))]


class Host:
    def __init__(self, root, baseline, image, *, mode="incremental", source=SDK, legacy=False, probe=False):
        self.root = root
        root.mkdir()
        self.image, self.source, self.mode, self.legacy, self.probe = image, source, mode, legacy, probe
        self.artifacts = {"initial": (baseline, make_artifact_receipt("initial", {
            "checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": ARGV}, baseline))}
        self.records = []
        self.parent = "initial"
        self.state = None
        self.state_sha = ""
        self.attempt = 0

    def run(self, n, rows, valid, *, action="KEEP", accept=True, expected=None, deny=None,
            drop=False, limits=None, wait=False):
        self.attempt += 1
        root = self.root / f"{n}-{self.attempt}"
        root.mkdir()
        train_path, val_path = root / "train.jsonl", root / "validation.jsonl"
        write_projection(train_path, rows)
        write_projection(val_path, valid)
        parent, receipt = self.artifacts[self.parent]
        active_state = None if drop else self.state
        env = {"CONTEST_GAS_HISTORY": "off" if self.legacy else "state",
               "CONTEST_GAS_RECIPE": "legacy" if self.legacy else "r6_boundary_hard",
               "CONTEST_TRAINING_POLICY": "qwen" if wait else "legacy",
               "CONTEST_GAS_HISTORY_PROJECTION": self.mode, "CONTEST_SUBMISSION": "contest_submission"}
        if self.legacy:
            env.pop("CONTEST_GAS_HISTORY")
            env.pop("CONTEST_GAS_RECIPE")
        if self.probe:
            env.update(CONTEST_SUBMISSION="r3_host_probe", ZHIXUN_R3_PROBE_MODE="hosted",
                       ZHIXUN_R3_PROBE_CAMPAIGN=self.root.name, ZHIXUN_R3_FIRST_ROUND="1")
        projection = {"train_path": str(train_path), "validation_path": str(val_path)}
        if self.image:
            command = BASE_RUN + docker_env(env) + mount(parent, "/previous")
            command += mount(train_path, "/data/train.jsonl") + mount(val_path, "/data/validation.jsonl")
            if active_state:
                command += mount(active_state, "/state")
            command += [self.image, "train"]
            projection = {"train_path": "/data/train.jsonl", "validation_path": "/data/validation.jsonl"}
        else:
            # Adapt only the Linux parent mount for Windows. The SDK entry,
            # protocol and every training / prediction method are real.
            shim = ("import os, sys; from pathlib import Path; from contest_harness.round import ParentView; "
                    "init=ParentView.__init__; "
                    "ParentView.__init__=lambda self, frame: "
                    "(init(self, frame), setattr(self, 'root', Path(os.environ['R4_FIXTURE_PARENT'])))[1]; "
                    "from contest_harness.cli import main; sys.exit(main(['harness.py', 'train']))")
            command = [sys.executable, "-c", shim]
            env.update(PYTHONPATH=os.pathsep.join(map(str, (self.source, self.source / "sdk"))),
                       CONTEST_WORK=str(root), R4_FIXTURE_PARENT=str(parent))
        state_path = ("/state" if self.image else str(active_state)) if active_state else None
        start = {"type": "start", "protocol": PROTOCOL, "prompt": "Offline fixture",
                 "prompt_version": "offline", "run_id": self.root.name, "dataset_key": "A",
                 "round_index": n, "model_name": "SYNTHETIC_GATEWAY", "max_output_tokens": 256,
                 "resource_limits": limits or {},
                 "task_contract": {"task": "classification", "public_projection": projection},
                 "parent_artifact": receipt, "parent_checkpoint_sha256": receipt["files"][0]["sha256"],
                 "artifacts": [record for _, record in self.artifacts.values()],
                 "state_path": state_path, "state_sha256": self.state_sha if active_state else ""}
        state_out = root / "state-out"
        candidate_root = root / "candidate"
        candidate_id = f"candidate-{n}-{self.attempt}"
        events, completed, error, scores = [], None, None, None
        logs = root / "stderr.jsonl"
        host_env = os.environ.copy()
        if self.legacy:
            host_env.pop("CONTEST_GAS_HISTORY", None)
            host_env.pop("CONTEST_GAS_RECIPE", None)
        with logs.open("wb") as stderr, subprocess.Popen(
                command, env=host_env | env | {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                encoding="utf-8") as process:
            def send(frame):
                process.stdin.write(json.dumps(frame) + "\n")
                process.stdin.flush()
            timer = Timer(45, process.kill)
            timer.start()
            try:
                send(start)
                for line in process.stdout:
                    frame = json.loads(line)
                    kind = frame["type"]
                    events.append(kind)
                    reply = {"id": frame.get("id")}
                    if kind == "history_request":
                        send(reply | {"type": "history_response", "records": self.records})
                    elif kind == "candidate_request":
                        candidate_root.mkdir()
                        upload = frame
                        if self.probe:
                            assert frame["configuration"]["parent"]["checkpoint_sha256"] == (
                                start["parent_checkpoint_sha256"].removeprefix("sha256:"))
                            # The diagnostic checkpoint must equal the existing parent.
                            upload = frame | {"configuration": frame["configuration"] | {
                                "checkpoint_sha256": start["parent_checkpoint_sha256"].removeprefix("sha256:")}}
                        candidate = receive_candidate_files(upload, candidate_root)
                        self.artifacts[candidate_id] = (candidate_root, make_artifact_receipt(
                            candidate_id, candidate["descriptor"], candidate_root))
                        scores = host_scores("A", candidate["checkpoint"], val_path)
                        send(reply | {"type": "candidate_response", "artifact_id": candidate_id,
                                      "summary": {"metrics": scores}})
                    elif kind == "model_request":
                        response = action if self.probe else json.dumps({"action": action})
                        send(reply | {"type": "model_response", "call_id": f"mock-{self.attempt}",
                                      "response": model_reply(response, 256)})
                    elif kind == "artifact_read_request":
                        blob = (self.artifacts[frame["artifact_id"]][0] / frame["path"]).read_bytes()
                        chunk = blob[frame["offset"]:frame["offset"] + frame["length"]]
                        send(reply | {"type": "artifact_read_response", "data_base64": base64.b64encode(chunk).decode(),
                                      "eof": frame["offset"] + len(chunk) == len(blob)})
                    elif kind == "state_request":
                        assert frame["parent_state_sha256"] == start["state_sha256"]
                        digests = {}
                        for file in frame["files"]:
                            path = state_out / file["path"]
                            assert path.resolve().is_relative_to(state_out.resolve())
                            path.parent.mkdir(parents=True, exist_ok=True)
                            blob = base64.b64decode(file["data_base64"], validate=True)
                            path.write_bytes(blob)
                            digests[file["path"]] = digest(blob)
                        self.state_sha = manifest_digest(digests)
                        send(reply | {"type": "state_response", "state_sha256": self.state_sha})
                    elif kind == "round_complete":
                        completed = frame["record"]
                        send({"type": "round_ack", "accepted": accept})
                    elif kind == "round_failed":
                        error = frame["error"]
                    else:
                        raise AssertionError(frame)
                rc = process.wait(timeout=5)
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
        observed = stderr_events(logs)
        guard = [e["evidence"] for e in observed if e["event"] == "history_guard"]
        out = {"round": n, "attempt": self.attempt, "mock_action": action, "wire": events, "returncode": rc,
               "error": error, "parent": self.parent, "guard": guard, "finish": completed, "scores": scores}
        if self.probe:
            out["probe_events"] = [e for e in observed if e["event"].startswith("r3_")]
        (root / "evidence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        if deny:
            assert rc and error == "HISTORY_DEGRADED" and guard[-1]["reason"] == deny, out
            assert events == ["history_request", "round_failed"], out
            assert not list(root.glob("sdk-*/training")), out
        else:
            assert (rc == 0) == accept and completed, (out, logs.read_text(encoding="utf-8"))
            expect_id = candidate_id if expected == "candidate" else (expected or self.parent)
            assert completed["selected_artifact_id"] == expect_id, (out, logs.read_text(encoding="utf-8"))
            ack_event = "r3_ack" if self.probe else "decision_acknowledged"
            assert (ack_event in [e["event"] for e in observed]) == accept
            self.state = state_out   # Deliberately expose ahead-of-ACK state to subsequent tests.
            if accept:
                self.parent = expect_id
                self.records.append({"id": f"host-record-{n}", **completed})
        return out, candidate_root


def suite(root, image, old_source, probe_only=False):
    baseline = root / "initial"
    baseline.mkdir()
    first = samples("a", 1)
    neutral = samples("validation", 90, count=48)
    paths, _ = flatten(first[0]["inputs"])
    x = np.asarray([r["inputs"]["features"] for r in first])
    y = np.asarray([CLASSES.index(r["answer"]) for r in first])
    m = Model("classification", paths, CLASSES, x, y)
    m.meta["profile"] = "A"
    m.save(baseline / "checkpoint.npz")
    if probe_only:
        host = Host(root / "r3_probe", baseline, image, probe=True)
        a, _ = host.run(1, first[:12], neutral[:12], limits={"max_state_bytes": 2**20})
        b, _ = host.run(2, first[:18], neutral[:18], limits={"max_state_bytes": 2**20})
        left, right = ({e["event"]: e for e in round_["probe_events"]} for round_ in (a, b))
        receipt, readback = left["r3_state_receipt"], right["r3_state_readback"]
        assert receipt["probe_sha256"] == readback["prior_probe_sha256"]
        assert receipt["host_state_sha256"] == readback["mounted_host_state_sha256"]
        assert left["r3_ack"]["expected_next_parent"] == right["r3_projection"]["parent"]
        assert readback["comparison"]["train"]["common_ids"] == 12
        assert right["r3_gateway_receipt"]["call_id"] and right["r3_candidate_receipt"]["summary"]["metrics"]
        return {"state_sha_readback": True, "probe_file_sha_readback": True, "keep_parent_match": True,
                "candidate_and_gateway_recorded": True, "probe_metrics": right["r3_candidate_receipt"]["summary"]}
    one = first + [first[0], first[1] | {"id": "alias"}]
    two, three = samples("b", 2, 18), samples("c", 3, 18)
    collected = {}
    for mode in ("incremental", "cumulative"):
        h = Host(root / mode, baseline, image, mode=mode)
        a, _ = h.run(1, one, neutral)
        b_rows = two if mode == "incremental" else two + list(reversed(one))
        b, candidate = h.run(2, b_rows, neutral)
        pool, _ = load_pool(h.state)
        assert pool.ids_list() == [r["id"] for r in first + two]
        report = json.loads((h.state / "A-r02/training.json").read_bytes())
        fit_ids = json.dumps(pool.ids_list(), ensure_ascii=False, separators=(",", ":")).encode()
        assert report["history_fit"]["merged_ids_sha256"] == digest(fit_ids)
        assert report["history_fit"]["n_merged"] == len(pool)
        assert a["guard"][0]["projection"]["duplicate_id"] == 1
        assert a["guard"][0]["merge"]["dedupe"]["duplicate_content"] == 1
        h.run(3, three, neutral, drop=True, deny="no_recovered_pool_matches_committed_frontier")
        h.run(3, [first[1] | {"id": "alias", "answer": CLASSES[3]}] +
              (three if mode == "incremental" else first + two + three),
              neutral, deny="sample_id_content_conflict")
        if mode == "cumulative":
            h.run(3, three, neutral, deny="cumulative_projection_missing_prior_rows")
        collected[mode] = {"fit_ids_sha256": digest(fit_ids), "candidate_sha256": digest(
            (candidate / "checkpoint.npz").read_bytes())}
    assert collected["incremental"] == collected["cumulative"], collected
    h = Host(root / "ack_loss", baseline, image)
    h.run(1, first, neutral)
    h.run(2, two, neutral, accept=False)
    h.run(3, three, neutral, deny="missing_committed_prior_round")
    h.run(2, two, neutral, deny="no_recovered_pool_matches_committed_frontier")
    h = Host(root / "state_cap", baseline, image)
    h.run(1, first, neutral, limits={"max_state_bytes": 10}, deny="history_state_upload_over_capacity")
    h.run(1, samples("oversize", 321, 8001), neutral, deny="authorized_rows_pruned")
    h.run(1, first, [neutral[0] | {"id": first[0]["id"]}], deny="train_validation_id_overlap")

    h = Host(root / "wait_frontier", baseline, image)
    waited, _ = h.run(1, first, neutral, action="WAIT", wait=True)
    assert "candidate_request" not in waited["wire"] and waited["finish"]["configuration"]["history_commit"]
    h.run(2, two, neutral)
    assert len(load_pool(h.state)[0]) == len(first + two)

    # Calibrate the host fixture's labels from known synthetic model outputs.
    # The production gate still compares real predictions and host scores.
    calibration = Host(root / "fixture_gate_seed", baseline, image)
    _, trained = calibration.run(1, first, neutral)
    favor_candidate = relabel(neutral, trained / "checkpoint.npz")
    favor_parent = relabel(neutral, baseline / "checkpoint.npz")
    assert favor_candidate != favor_parent
    h = Host(root / "promotion_and_rollback", baseline, image)
    h.run(1, first, favor_candidate, action="PROMOTE", expected="candidate")
    (h.state / "gas_history/pool.npz").write_bytes(b"damaged")
    b, _ = h.run(2, two, favor_parent, action="ROLLBACK", expected="initial")
    assert b["guard"][0]["source"] == "parent_fallback"
    h.run(3, three, neutral)
    assert len(load_pool(h.state)[0]) == len(first + two + three)

    h = Host(root / "stale_promoted_parent", baseline, image)
    h.run(1, first, favor_candidate, action="PROMOTE", expected="candidate")
    h.run(2, two, neutral)
    h.run(3, three, neutral, drop=True, deny="no_recovered_pool_matches_committed_frontier")
    if old_source and not image:
        new = Host(root / "legacy_r4", baseline, None, legacy=True)
        old = Host(root / "legacy_r2b", baseline, None, source=old_source, legacy=True)
        _, new_candidate = new.run(1, first, neutral)
        _, old_candidate = old.run(1, first, neutral)
        assert (new_candidate / "checkpoint.npz").read_bytes() == (old_candidate / "checkpoint.npz").read_bytes()
        collected["legacy_checkpoint_identical"] = True
    return collected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image")
    parser.add_argument("--old-source", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir()
    result = suite(args.output, args.image, args.old_source, args.probe)
    (args.output / "summary.json").write_text(json.dumps({
        "evidence_class": "LOCAL_CONTAINER_HOST_STUB" if args.image else "LOCAL_SDK_CLI_HOST_STUB",
        "image": args.image, "result": result, "all_passed": True}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
