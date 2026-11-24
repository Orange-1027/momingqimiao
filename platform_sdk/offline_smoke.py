"""Run the actual image against an offline workspace-v2 host and public fixtures.

Evidence class is ``LOCAL_OFFLINE_HOST_STUB``: docker runs read-only and with
``--network none``, the host is this script, no platform is contacted, no real
model is called and no real Gateway receipt is claimed. The three gaps of the
previous strategy smoke are closed here:

1. ``CONTEST_STRATEGY_THINKING`` is no longer hard-coded to ``1``. Every round
   passes an explicit, recorded environment, and the mock host asserts the
   analysis request against the source default (unset -> requested ``False``)
   or the explicit ``0``/``1`` value.
2. ``task_strategy`` scores candidates through the image's real ``predict``
   entry (``score_via_prediction``), so ``prediction_rows`` is positive and has
   to equal the public projection row count for every round.
3. The same checkpoint is predicted twice through the image and the JSONL
   records must be identical (``predict_consistency_passed``).

Lineage assertions use only the interface frozen for the image: decision.json
carries a ``lineage`` block (parent/candidate/selected/expected_next_parent/
inheritance) and stderr carries ``round_policy``, ``decision_prepared``,
``decision_acknowledged`` / ``decision_ack_failed`` events. A chain mismatch is
written to the result instead of being silently ignored.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import tempfile
from threading import Timer
import time

from baselines.model import Model
from baselines.data import read_dataset
from baselines.train import train_run
import r17_budget
import numpy as np

PROTOCOL = "contest.harness.workspace.v2"
SDK_VERSION = "1.0.2"
PACKAGES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
LEARNING_RATES = {"A": .0003, "B": .0003, "C": .0002}
METRICS = {"A": ("macro_f1", "accuracy"), "B": ("rmse", "mae"),
           "C": ("rmse", "mae", "nasa_score")}
# The official R28 trial envelope is the current SDK 1.0.4 CCE sandbox:
# 2 CPU cores / 4 GiB RAM.  The defaults below keep the historical local
# 4 CPU / 8 GiB envelope; CONTEST_SMOKE_CPUS / CONTEST_SMOKE_MEMORY let the R28
# admission runs replay the official envelope (recorded in every evidence file).
RUN_CPUS = os.environ.get("CONTEST_SMOKE_CPUS", "4")
RUN_MEMORY = os.environ.get("CONTEST_SMOKE_MEMORY", "8g")
BASE_RUN = ["docker", "run", "--rm", "-i", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--cpus", RUN_CPUS, "--memory", RUN_MEMORY,
            "--tmpfs", "/workspace:rw,mode=1777", "--tmpfs", "/tmp:rw,mode=1777"]
EVIDENCE_CLASS = "LOCAL_OFFLINE_HOST_STUB"
DEFAULT_POLICY = "legacy"
POLICY_ENV = "CONTEST_TRAINING_POLICY"
THINKING_ENV = "CONTEST_STRATEGY_THINKING"
RECIPE_ENV = "CONTEST_GAS_RECIPE"
HISTORY_ENV = "CONTEST_GAS_HISTORY"
LINEAGE_FORMAT = "zhixun.platform-sdk.lineage/1"
UNVERIFIED_NO_PRIOR_RECORD = "UNVERIFIED_NO_PRIOR_RECORD"
MATCH = "MATCH"
RUN_LIMITS = {"platform": "linux/amd64", "cpus": int(RUN_CPUS), "memory": RUN_MEMORY,
              "network": "none", "read_only": True,
              "tmpfs": ["/workspace:rw,mode=1777", "/tmp:rw,mode=1777"]}
# Windows Docker Desktop prediction of the full C public projection measured
# ~165 s for 23,049 rows (4 CPU / 8 GiB container), so 180 s was too tight.
DOCKER_TIMEOUT = int(os.environ.get("CONTEST_SMOKE_DOCKER_TIMEOUT", "900"))
ROUND_TIMEOUT = int(os.environ.get("CONTEST_SMOKE_ROUND_TIMEOUT", "900"))
# Local mock gaps that are still real: recorded, never hidden.
KNOWN_DELTAS = [{
    "id": "host_candidate_metric_contract_unverified",
    "detail": ("真实宿主 candidate summary 的字段名/单位/精度/投影身份仍无脱敏样例 "
               "(REAL_GATEWAY_UNVERIFIED)；本地 mock 宿主使用 A observed-class "
               "macro_f1+accuracy、B/C rmse+mae(+C nasa_score)。A 的 fixed-six "
               "Macro-F1 由本地 baselines.train.metrics 同时提供，宿主是否提供该定义未验证。"),
}]


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def bare_digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest_digest(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def mount(path, target):
    return ["--mount", f"type=bind,source={path},target={target},readonly"]


def docker_env(environment):
    """Turn the recorded environment dict into explicit docker -e arguments."""
    arguments = []
    for key in sorted(environment):
        arguments += ["-e", f"{key}={environment[key]}"]
    return arguments


def execute(args, frames=()):
    rows = "".join(json.dumps(frame, ensure_ascii=False) + "\n" for frame in frames)
    result = subprocess.run(BASE_RUN + args, input=rows, capture_output=True,
                            encoding="utf-8", timeout=DOCKER_TIMEOUT, check=True)
    return [json.loads(line) for line in result.stdout.splitlines()]


def docker_image_identity(image):
    inspect = ["docker", "image", "inspect", "--format", "{{.Id}}", image]
    identifier = subprocess.check_output(inspect, text=True).strip()
    size = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Size}}", image], text=True).strip()
    return {"tag": image, "id": identifier, "size_bytes": int(size) if size.isdigit() else None}


def source_manifest():
    """SHA-256 of the generated delivery identity manifest when it exists."""
    path = Path(__file__).resolve().parent / "delivery-identity.json"
    if not path.is_file():
        return {"path": str(path.name), "present": False, "sha256": None}
    return {"path": str(path.name), "present": True, "sha256": digest(path.read_bytes())}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def count_rows(path):
    return len(read_jsonl(path))


def dataset_classes(dataset):
    config = Path(__file__).resolve().parent / "baselines" / "configs" / (dataset + ".json")
    return json.loads(config.read_text(encoding="utf-8"))["classes"]


def make_receipt(artifact_id, artifact, checkpoint):
    blob = checkpoint.read_bytes()
    files = [{"path": "checkpoint.npz", "size_bytes": len(blob), "sha256": digest(blob)}]
    return {"artifact_id": artifact_id, "artifact": artifact, "files": files,
            "artifact_sha256": manifest_digest({"files": files, "artifact": artifact})}


def artifact_root(value):
    """Directory that contains every declared file of one mock-host artifact."""
    path = Path(value)
    return path.parent if path.is_file() else path


def make_artifact_receipt(artifact_id, artifact, root):
    """Receipt for an artifact with one or more declared files beside the checkpoint.

    The round-2b history replay candidate carries ``checkpoint.npz`` plus the
    declared ``gas_history/{pool.npz,manifest.json}`` files.  The receipt lists
    *all* declared files (checkpoint_paths first, so the start frame's
    ``files[0]`` keeps being the checkpoint digest) because the official
    ``ParentView.path`` verifies the parent file list and declared paths on the
    next round.
    """
    root = Path(root)
    declared = list(artifact["checkpoint_paths"]) + list(artifact["code_paths"])
    files = []
    for name in declared:
        raw = (root / name).read_bytes()
        files.append({"path": name, "size_bytes": len(raw), "sha256": digest(raw)})
    return {"artifact_id": artifact_id, "artifact": artifact, "files": files,
            "artifact_sha256": manifest_digest({"files": files, "artifact": artifact})}


def receive_candidate_files(frame, root):
    """Write one candidate_request's declared files into ``root`` (multi-file aware).

    The mock host used to accept exactly one ``checkpoint.npz``.  A history replay
    candidate also carries its declared ``gas_history/*`` pool files, so the host
    now enforces: at least one checkpoint path; the declared set
    (``checkpoint_paths + code_paths``) is unique and exactly the sent file set;
    every payload decodes as strict base64; the sent checkpoint matches
    ``configuration.checkpoint_sha256``; a declared carried pool matches
    ``configuration.history.npz_sha256``.  The legacy single-file candidate is a
    subset of the same contract, so its behaviour is unchanged.
    """
    descriptor = frame["artifact"]
    checkpoint_paths = list(descriptor["checkpoint_paths"])
    code_paths = list(descriptor["code_paths"])
    declared = checkpoint_paths + code_paths
    assert checkpoint_paths, "candidate must declare at least one checkpoint path"
    assert declared and len(declared) == len(set(declared)), declared
    assert any(Path(name).name == "checkpoint.npz" for name in checkpoint_paths), \
        checkpoint_paths
    sent = {}
    for entry in frame["files"]:
        name = entry["path"]
        assert name not in sent, ("duplicate candidate file", name)
        assert name in declared, ("undeclared candidate file", name, declared)
        sent[name] = base64.b64decode(entry["data_base64"], validate=True)
    assert set(sent) == set(declared), (
        "candidate file set differs from its declaration", sorted(sent), sorted(declared))
    root = Path(root)
    for name, blob in sent.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    configuration = frame["configuration"]
    checkpoint = root / checkpoint_paths[0]
    assert digest(checkpoint.read_bytes()) == \
        "sha256:" + configuration["checkpoint_sha256"], "candidate checkpoint digest mismatch"
    history = configuration.get("history") or {}
    history_files = [name for name in (history.get("pool_files") or [])
                     if name in declared] or [name for name in code_paths
                                              if name.startswith("gas_history/")]
    pool_carried = False
    if history.get("npz_sha256") and history_files:
        pool_file = history_files[0]
        assert pool_file in sent, ("candidate history pool file missing", pool_file)
        assert digest(sent[pool_file]) == history["npz_sha256"], \
            "candidate history pool digest mismatch"
        pool_carried = True
    files = [{"path": name, "size_bytes": len(blob), "sha256": digest(blob)}
             for name, blob in sorted(sent.items())]
    return {"root": root, "checkpoint": checkpoint, "descriptor": descriptor,
            "files": files, "bytes": sum(item["size_bytes"] for item in files),
            "pool_carried": pool_carried}


def host_scores(dataset, checkpoint, validation):
    """Host fixture scorer independent of the submission's metrics function."""
    model = Model.load(checkpoint)
    data = read_dataset(validation, model.meta["task"], model.meta["classes"], model.meta["paths"])
    predicted = model.predict(data["x"])
    if dataset == "A":
        predicted = predicted.argmax(axis=1)
    return score_predictions(dataset, data["y"], predicted, len(model.meta["classes"]))


def score_predictions(dataset, expected, predicted, class_count):
    if not len(expected) or len(expected) != len(predicted):
        raise ValueError("prediction count must match the non-empty public projection")
    if dataset == "A":
        labels = set(expected) | set(predicted)
        confusion = np.zeros((class_count,) * 2, dtype=int)
        np.add.at(confusion, (expected, predicted), 1)
        f1 = [2 * confusion[k, k] / (confusion[k, :].sum() + confusion[:, k].sum()) for k in labels]
        return {"macro_f1": float(np.mean(f1)), "accuracy": float(np.trace(confusion) / len(predicted))}
    errors = predicted - expected
    result = {"rmse": float(np.linalg.norm(errors) / np.sqrt(len(errors))),
              "mae": float(np.abs(errors).sum() / len(errors))}
    if dataset == "C":
        result["nasa_score"] = float(np.expm1(-errors[errors < 0] / 13).sum()
                                     + np.expm1(errors[errors >= 0] / 10).sum())
    return result


def score_image_outputs(dataset, rows, outputs, classes):
    """Score labels kept by the host against prediction records from the image."""
    if len(outputs) != len(rows):
        raise ValueError(f"image predict returned {len(outputs)} records for {len(rows)} rows")
    if dataset == "A":
        expected = np.array([classes.index(row["answer"]) for row in rows])
        predicted = []
        for output in outputs:
            scores = output["outputs"]
            if len(scores) != len(classes) or {item["label"] for item in scores} != set(classes):
                raise ValueError("image prediction labels differ from the official task vocabulary")
            predicted.append(classes.index(max(scores, key=lambda item: item["score"])["label"]))
        predicted = np.array(predicted, dtype=int)
    else:
        expected = np.array([row["answer"] for row in rows], dtype=float)
        predicted = np.array([output["outputs"]["value"] for output in outputs], dtype=float)
    return score_predictions(dataset, expected, predicted, len(classes))


def prediction_context(dataset, task, artifact, artifact_id):
    return {"protocol": "contest.predict-context.v1", "dataset_key": dataset, "task": task,
            "artifact": artifact, "artifact_id": artifact_id}


def prediction_command(image, dataset, checkpoint, artifact, artifact_id):
    task = "classification" if dataset == "A" else "regression"
    predict_argv = artifact["predict_argv"]
    return mount(checkpoint.parent, "/model") + [
        "-e", "CONTEST_ARTIFACT_PATH=/model/" + checkpoint.name,
        "-e", "CONTEST_PREDICTION_CONTEXT=" + json.dumps(
            prediction_context(dataset, task, artifact, artifact_id)),
        "--entrypoint", predict_argv[0], image, *predict_argv[1:],
    ]


def predict_scores(image, dataset, checkpoint, validation, artifact_id, artifact):
    """Measure the real predict entry on the public projection, with labels held by the host."""
    task = "classification" if dataset == "A" else "regression"
    classes = dataset_classes(dataset)
    rows = read_jsonl(validation)
    outputs = execute(prediction_command(image, dataset, checkpoint, artifact, artifact_id),
                      ({"task": task, "inputs": row["inputs"]} for row in rows))
    return score_image_outputs(dataset, rows, outputs, classes), len(rows)


def predict_consistency(image, dataset, checkpoint, projection, artifact_id, artifact, *, limit=2):
    """Run the same checkpoint twice through the declared predict entry.

    The two JSONL record streams must be identical. ``rows`` counts the rows of
    one invocation; ``invocations`` is always 2.
    """
    task = "classification" if dataset == "A" else "regression"
    rows = read_jsonl(projection)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("predict consistency needs at least one public row")
    frames = [{"task": task, "inputs": row["inputs"]} for row in rows]
    command = prediction_command(image, dataset, checkpoint, artifact, artifact_id)
    first = execute(command, frames)
    second = execute(command, frames)
    if first != second:
        raise AssertionError(
            f"{dataset} predict is not deterministic for {artifact_id} on the same inputs")
    if len(first) != len(frames):
        raise ValueError(f"{dataset} predict returned {len(first)} records for {len(frames)} rows")
    return first, {"passed": True, "rows": len(frames), "invocations": 2,
                   "artifact_id": artifact_id, "source": str(Path(projection).name)}


def stderr_events(stderr_path):
    """Parse the JSON event lines written to stderr; tracebacks are ignored."""
    events = []
    for line in Path(stderr_path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("event"), str):
            events.append(value)
    return events


def event_named(events, name):
    for event in events:
        if event.get("event") == name:
            return event
    return None


def read_decision(state_dir, dataset, index):
    record = Path(state_dir) / f"{dataset}-r{index:02d}" / "decision.json"
    return json.loads(record.read_text(encoding="utf-8"))


def read_decisions(state_dir, dataset):
    pattern = re.compile(re.escape(dataset) + r"-r(\d{2,})$")
    records = []
    for path in Path(state_dir).glob(f"{dataset}-r*/decision.json"):
        matched = pattern.fullmatch(path.parent.name)
        if matched is None:
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record.setdefault("round", int(matched[1]))
        records.append(record)
    records.sort(key=lambda item: item["round"])
    return records


def verify_lineage_chain(dataset, decisions, first_parent_checkpoint_sha256, *, expected_rounds):
    """Check parent(N) == selected(N-1) and expected_next_parent(N-1) == parent(N)."""
    reports, problems = [], []
    previous = None
    for position, decision in enumerate(decisions, 1):
        round_index = decision.get("round", position)
        block = decision.get("lineage")
        if not isinstance(block, dict):
            problems.append({"round": round_index, "problem": "lineage_block_missing"})
            reports.append({"round": round_index, "lineage_present": False})
            previous = decision
            continue
        parent_block = block.get("parent") or {}
        selected = block.get("selected") or {}
        inheritance = block.get("inheritance") or {}
        expected_next = block.get("expected_next_parent") or {}
        expected_status = UNVERIFIED_NO_PRIOR_RECORD if position == 1 else MATCH
        report = {
            "round": round_index,
            "lineage_present": True,
            "inheritance_status": inheritance.get("status"),
            "inheritance_expected_status": expected_status,
            "inheritance_optimizer_verified": inheritance.get("optimizer_verified"),
            "parent_artifact_id": parent_block.get("artifact_id"),
            "parent_checkpoint_sha256": parent_block.get("checkpoint_sha256"),
            "parent_steps": parent_block.get("steps"),
            "parent_optimizer_sha256": parent_block.get("optimizer_sha256"),
            "selected_artifact_id": selected.get("selected_artifact_id"),
            "selected_checkpoint_sha256": selected.get("selected_checkpoint_sha256"),
            "selected_source": selected.get("source"),
            "expected_next_parent": expected_next,
        }
        if block.get("format") != LINEAGE_FORMAT:
            problems.append({"round": round_index, "problem": "lineage_format_mismatch",
                             "expected": LINEAGE_FORMAT, "actual": block.get("format")})
        if inheritance.get("status") != expected_status:
            problems.append({"round": round_index, "problem": "inheritance_status_mismatch",
                             "expected": expected_status, "actual": inheritance.get("status"),
                             "reason": inheritance.get("reason")})
        if decision.get("parent_checkpoint_sha256") != parent_block.get("checkpoint_sha256"):
            problems.append({"round": round_index, "problem": "parent_checkpoint_sha256_mismatch",
                             "decision": decision.get("parent_checkpoint_sha256"),
                             "lineage_parent": parent_block.get("checkpoint_sha256")})
        for key in ("artifact_id", "checkpoint_sha256"):
            if not parent_block.get(key):
                problems.append({"round": round_index, "problem": "parent_identity_incomplete",
                                 "field": key})
        if position == 1:
            if parent_block.get("checkpoint_sha256") != first_parent_checkpoint_sha256:
                problems.append({"round": round_index,
                                 "problem": "first_parent_checkpoint_sha256_mismatch",
                                 "expected": first_parent_checkpoint_sha256,
                                 "actual": parent_block.get("checkpoint_sha256")})
        else:
            prior_block = previous.get("lineage") or {}
            prior_selected = prior_block.get("selected") or {}
            prior_expected = prior_block.get("expected_next_parent") or {}
            if not prior_expected:
                problems.append({"round": round_index,
                                 "problem": "prior_expected_next_parent_missing"})
            if parent_block.get("checkpoint_sha256") != prior_selected.get("selected_checkpoint_sha256"):
                problems.append({"round": round_index,
                                 "problem": "parent_is_not_previous_selection",
                                 "previous_selected": prior_selected.get("selected_checkpoint_sha256"),
                                 "actual_parent": parent_block.get("checkpoint_sha256")})
            for key in ("artifact_id", "checkpoint_sha256", "steps", "optimizer_sha256"):
                if prior_expected.get(key) != parent_block.get(key):
                    problems.append({"round": round_index,
                                     "problem": "expected_next_parent_vs_parent_mismatch",
                                     "field": key, "expected": prior_expected.get(key),
                                     "actual": parent_block.get(key)})
            if prior_expected and inheritance.get("expected") != prior_expected:
                problems.append({"round": round_index,
                                 "problem": "inheritance_expected_mismatch",
                                 "expected": prior_expected,
                                 "actual": inheritance.get("expected")})
            if expected_status == MATCH and inheritance.get("optimizer_verified") is not True:
                problems.append({"round": round_index,
                                 "problem": "optimizer_identity_not_verified"})
        reports.append(report)
        previous = decision
    if len(decisions) != expected_rounds:
        problems.append({"problem": "unexpected_round_count", "expected": expected_rounds,
                         "actual": len(decisions)})
    return {"dataset": dataset, "format": "zhixun.offline-smoke.lineage-chain/1",
            "passed": not problems, "problems": problems, "rounds": reports,
            "first_parent_checkpoint_sha256": first_parent_checkpoint_sha256}


def validation_matching(checkpoint, original, destination, *, limit=None, rival=None):
    """Use public features with fixture answers derived from one checkpoint."""
    with original.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    priority = []
    if checkpoint is not None:
        model = Model.load(checkpoint)
        data = read_dataset(original, model.meta["task"], model.meta["classes"], model.meta["paths"])
        predictions = model.predict(data["x"])
        if model.meta["task"] == "classification":
            predicted_classes = predictions.argmax(axis=1)
            answers = [model.meta["classes"][index] for index in predicted_classes]
            if rival is not None:
                other = Model.load(rival).predict(data["x"]).argmax(axis=1)
                priority = np.flatnonzero(predicted_classes != other).tolist()
        else:
            answers = predictions.tolist()
        for row, answer in zip(rows, answers, strict=True):
            row["answer"] = answer
    indices = range(len(rows))
    if limit is not None and len(rows) > limit:
        # Controlled classification fixtures retain disagreements so gate cases stay testable.
        selected = set(priority[:limit // 2])
        selected.update(np.linspace(0, len(rows) - 1, limit, dtype=int)[:limit - len(selected)])
        indices = sorted(selected)
    with destination.open("x", encoding="utf-8") as output:
        for index in indices:
            row = rows[index]
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return destination


def model_reply(content, limit):
    if content == "reasoning_only":
        return {"choices": [{"finish_reason": "length",
                             "message": {"content": None, "reasoning_content": "fixture-private-reasoning"}}],
                "usage": {"completion_tokens": limit}}
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"completion_tokens": 8}}


def model_request_record(frame):
    """Record exactly the request options the SDK sent to the mock gateway host."""
    return {"enable_thinking": frame.get("enable_thinking"),
            "temperature": frame.get("temperature"),
            "max_tokens": frame.get("max_tokens"),
            "response_format_present": "response_format" in frame,
            "response_format": frame.get("response_format")}


class _StubHostLimits:
    """Minimal host view for the shared R17 output-budget policy."""

    def __init__(self, limits):
        self.max_output_tokens = limits


def expected_r17_tokens(limits, kind, model_name="offline-stub"):
    """The R17 effective output request for this fixture host.

    R17 replaced the frozen ``min(1024, …)`` / ``min(256, …)`` self-imposed caps
    with ``r17_budget``; the fixture asserts against the shared policy so the
    host stub cannot silently keep the old contract.
    """
    host = _StubHostLimits(limits)
    if kind == "analysis":
        return r17_budget.analysis_limit(host, model_name=model_name)["requested"]
    return r17_budget.decision_limit(host, model_name=model_name)["requested"]


def round_trip(image, dataset, index, limits, validation, train_path, root, parent_id,
               artifacts, history, parent_state, reply_text, expected_selection,
               metric_fault, stderr_path, *, score_via_prediction=False, accept_ack=True,
               strategy_reply=None, should_train=True, training_policy=None,
               strategy_thinking=None, gas_recipe=None, gas_history=None, trial2=False,
               wall_seconds=None, committed_history=True, save_state=True, observe_selection=False, sdk104=False,
               retry_reply=None, selection_responder=None, gateway_model_name="offline-stub", budget_wait=False):
    """One workspace-v2 round against the mock host; returns (result, next_state).

    The candidate contract is multi-file aware: the submission may declare extra
    files beside ``checkpoint.npz`` (the round-2b history replay carries
    ``gas_history/{pool.npz,manifest.json}``); every declared file is received,
    digest-checked and reflected in the artifact receipt so a later round can
    mount it as the parent artifact.  The legacy single-file candidate path is
    unchanged.
    """
    task = "classification" if dataset == "A" else "regression"
    parent, receipt = artifacts[parent_id]
    candidate_id = f"local-{dataset}-candidate-{index}"
    call_id = f"local-{dataset}-call-{index}"
    state_in, parent_state_digest = parent_state
    if state_in is not None:
        prior_records = len(list(Path(state_in).glob(f"{dataset}-r*/decision.json")))
    else:
        prior_records = 0
    environment = {}
    if training_policy is not None:
        environment[POLICY_ENV] = training_policy
    if strategy_thinking is not None:
        environment[THINKING_ENV] = str(strategy_thinking)
    if gas_recipe is not None:
        environment[RECIPE_ENV] = gas_recipe
    if gas_history is not None:
        environment[HISTORY_ENV] = gas_history
    expected_policy = DEFAULT_POLICY if training_policy is None else training_policy
    # The image Dockerfile injects CONTEST_TRAINING_POLICY as an ENV, so when this
    # fixture passes nothing the observed source is still "env", not "default".
    # We assert the effective value and record the observed source; only an
    # explicitly passed policy may be asserted as "env" by this fixture.
    expected_policy_source = "env" if training_policy is not None else None
    expected_thinking = str(strategy_thinking) == "1"
    expected_thinking_source = "default" if strategy_thinking is None else "env"
    expected_thinking_raw = None if strategy_thinking is None else str(strategy_thinking)
    expected_history = "off" if gas_history is None else gas_history
    expected_history_source = "default" if gas_history is None else "env"
    if trial2:
        assert not environment, "exercise the actual release image defaults"
        expected_policy, expected_policy_source = "qwen", "env"
        expected_thinking, expected_thinking_source, expected_thinking_raw = False, "env", "0"
        expected_history, expected_history_source = "state", "env"
    if strategy_reply is not None:
        assert expected_policy == "qwen", "a strategy analysis reply requires policy=qwen"
    start = {"type": "start", "protocol": PROTOCOL, "prompt": "本地协议夹具",
             "prompt_version": "industrial-workspace-flexible-v3", "dataset_key": dataset,
             "round_index": index, "task_contract": {"task": task},
             "model_name": gateway_model_name, "max_output_tokens": limits,
             "parent_artifact": receipt, "parent_checkpoint_sha256": receipt["files"][0]["sha256"],
             "artifacts": [entry[1] for entry in artifacts.values()]}
    chunked = trial2 or sdk104
    if chunked:
        start.update(resource_limits={"artifact_upload_protocol": "chunked-v1",
                    "artifact_bytes": 64*1024**2, "state_bytes": 64*1024**2,
                    "candidate_upload_bytes_per_round": 64*1024**2,
                    "state_upload_bytes_per_round": 64*1024**2, "upload_chunk_bytes": 65536})
        if wall_seconds is not None:
            start["wall_seconds"] = wall_seconds
    args = mount(train_path, "/data/train.jsonl") + mount(validation, "/data/validation.jsonl")
    args += mount(artifact_root(parent), "/previous") + docker_env(environment)
    if state_in:
        args += mount(state_in, "/state")
        start.update(state_path="/state", state_sha256=parent_state_digest)
    started = time.perf_counter()
    events, restored = [], []
    request_options = {"analysis": None, "selection": None, "wait": None}
    reasoning_present = False
    with stderr_path.open("x", encoding="utf-8") as stderr, subprocess.Popen(
        BASE_RUN + args + [image, "train"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, encoding="utf-8", bufsize=1,
    ) as process:
        def send(frame):
            process.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
            process.stdin.flush()

        timer = Timer(ROUND_TIMEOUT, process.kill)
        timer.start()
        try:
            send(start)
            selected, state_out, decision = None, root / "state", None
            scores, prediction_rows, history_call_ids = None, 0, []
            candidate_files, candidate_bytes = [], 0
            sent_scores, a_metric_evidence = {}, None
            sequence = 0
            uploads = {}
            receipts_consumed = set()
            state_sha = None
            for line in process.stdout:
                frame = json.loads(line)
                kind = frame["type"]
                events.append(kind)
                if kind not in ("round_complete", "round_failed"):
                    assert frame["id"] == sequence, frame
                    sequence += 1
                answer = {"id": frame.get("id")}
                if kind == "history_request":
                    send({**answer, "type": "history_response", "records": history})
                elif chunked and kind == "upload_begin_request":
                    key = f"upload-{len(uploads)}"
                    table = {f["path"]: (f, bytearray()) for f in frame["files"]}
                    assert len(table) == len(frame["files"]) <= 64
                    uploads[key] = {"kind":frame["kind"],"table":table,"done":False}
                    send({**answer, "type":"upload_begin_response", "upload_id":key})
                elif chunked and kind == "upload_chunk_request":
                    upload = uploads[frame["upload_id"]]
                    _, chunk = upload["table"][frame["path"]]
                    assert not upload["done"] and len(chunk) == frame["offset"]
                    value = base64.b64decode(frame["data_base64"], validate=True)
                    assert 0 < len(value) <= start["resource_limits"]["upload_chunk_bytes"]
                    chunk.extend(value)
                    send({**answer, "type":"upload_chunk_response", "offset":len(chunk)})
                elif chunked and kind == "upload_finish_request":
                    key = frame["upload_id"]
                    upload = uploads[key]
                    assert not upload["done"]
                    for item, blob in upload["table"].values():
                        assert len(blob) == item["size_bytes"] and digest(blob) == item["sha256"]
                    upload["done"] = True
                    send({**answer, "type":"upload_finish_response", "upload_id":key})
                elif kind == "candidate_request":
                    assert frame["parent_artifact_id"] == parent_id
                    assert frame["parent_checkpoint_sha256"] == start["parent_checkpoint_sha256"]
                    candidate_root = root / "candidate"
                    candidate_root.mkdir()
                    if chunked:
                        key = frame.pop("upload_id")
                        assert uploads[key]["done"] and uploads[key]["kind"] == "candidate" and key not in receipts_consumed
                        receipts_consumed.add(key)
                        frame["files"] = [{"path":item["path"],"data_base64":base64.b64encode(blob).decode()}
                                          for item,blob in uploads[key]["table"].values()]
                    received = receive_candidate_files(frame, candidate_root)
                    candidate_descriptor = received["descriptor"]
                    candidate = received["checkpoint"]
                    candidate_files = received["files"]
                    candidate_bytes = received["bytes"]
                    prediction_rows = 0
                    if score_via_prediction:
                        scores, prediction_rows = predict_scores(
                            image, dataset, candidate, validation, candidate_id, candidate_descriptor
                        )
                    else:
                        scores = host_scores(dataset, candidate, validation)
                    sent_scores = scores.copy()
                    if metric_fault == "missing":
                        sent_scores.clear()
                    elif metric_fault == "disagreement":
                        key = "accuracy" if dataset == "A" else "mae"
                        sent_scores[key] = 1.0 if scores[key] == 0 else 0.0
                    send({**answer, "type": "candidate_response", "artifact_id": candidate_id,
                          "summary": {"metrics": sent_scores}})
                elif kind == "artifact_read_request":
                    artifact_id = frame["artifact_id"]
                    assert artifact_id in artifacts and artifact_id != parent_id
                    artifact_value, artifact_receipt = artifacts[artifact_id]
                    artifact_descriptor = artifact_receipt.get("artifact") or {}
                    declared = (list(artifact_descriptor.get("checkpoint_paths") or [])
                                + list(artifact_descriptor.get("code_paths") or []))
                    relative = frame["path"]
                    assert relative in declared, ("undeclared artifact path", relative)
                    root_path = artifact_root(artifact_value)
                    assert root_path.is_dir(), root_path
                    raw = (root_path / relative).read_bytes()
                    offset, length = frame["offset"], frame["length"]
                    chunk = raw[offset:offset + length]
                    restored.append(artifact_id)
                    send({**answer, "type": "artifact_read_response",
                          "data_base64": base64.b64encode(chunk).decode(),
                          "eof": offset + len(chunk) == len(raw)})
                elif kind == "model_request":
                    request = model_request_record(frame)
                    prompt = frame["messages"][0]["content"]
                    analysis = strategy_reply is not None and not history_call_ids
                    safety_wait = (trial2 and not save_state) or budget_wait
                    if safety_wait:
                        assert not history_call_ids and request["max_tokens"] <= 32 and not request["enable_thinking"]
                        # Record the receipt-only WAIT request too: the R30
                        # on-demand rounds finish without a candidate, so the
                        # observed request is the evidence that the round asked
                        # the gateway for a real, bounded WAIT receipt.
                        request_options["wait"] = request
                        response = model_reply('{"action":"WAIT"}', frame["max_tokens"])
                        history_call_ids.append(call_id)
                        send({**answer, "type":"model_response","call_id":call_id,"response":response})
                        continue
                    if analysis:
                        # Analysis call: thinking follows the explicit env / source default,
                        # never a fixture hard-code.
                        assert request["enable_thinking"] is expected_thinking, (
                            dataset, index, "analysis thinking", request)
                        assert request["max_tokens"] == expected_r17_tokens(limits, "analysis", frame.get("model_name", gateway_model_name)), (
                            dataset, index, "analysis max_tokens", request)
                        request_options["analysis"] = request
                        evidence = json.loads(prompt.split("\n", 1)[1])
                        assert set(evidence["strategies"]) == {"TRAIN", "WAIT"}
                        response = model_reply(strategy_reply(evidence), frame["max_tokens"])
                        response_id = call_id + "-strategy"
                    else:
                        # Selection call: thinking is always off, temperature 0, no response_format.
                        assert request["enable_thinking"] is False, (dataset, index, request)
                        assert request["temperature"] == 0, (dataset, index, request)
                        assert request["max_tokens"] == expected_r17_tokens(limits, "decision", frame.get("model_name", gateway_model_name)), (dataset, index, request)
                        assert request["response_format_present"] is False, (dataset, index, request)
                        retrying = call_id in history_call_ids
                        if retrying:
                            assert (retry_reply is not None or selection_responder is not None) and call_id + "-retry" not in history_call_ids
                            assert "host_public_candidate" in prompt and "上次回复" in prompt
                        else:
                            assert "recent_round_outcomes" in prompt and "host_public_candidate" in prompt
                        request_options["selection_retry" if retrying else "selection"] = request
                        response = (selection_responder(frame) if selection_responder is not None else
                                    model_reply(retry_reply if retrying else reply_text, frame["max_tokens"]))
                        message = response["choices"][0]["message"]
                        reasoning_present = bool(message.get("reasoning_content"))
                        response_id = call_id + "-retry" if retrying else call_id
                    history_call_ids.append(response_id)
                    send({**answer, "type": "model_response", "call_id": response_id,
                          "response": response})
                elif kind == "state_request":
                    assert frame["parent_state_sha256"] == parent_state_digest
                    if chunked:
                        key = frame["upload_id"]
                        assert uploads[key]["done"] and uploads[key]["kind"] == "state" and key not in receipts_consumed
                        receipts_consumed.add(key)
                        files = [{"path":item["path"],"data_base64":base64.b64encode(blob).decode()}
                                 for item,blob in uploads[key]["table"].values()]
                    else:
                        files = frame["files"]
                    table = {}
                    for file in files:
                        path = state_out / file["path"]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        blob = base64.b64decode(file["data_base64"], validate=True)
                        path.write_bytes(blob)
                        table[file["path"]] = digest(blob)
                    state_sha = manifest_digest(table)
                    record = state_out / f"{dataset}-r{index:02d}"
                    decision = json.loads((record / "decision.json").read_text(encoding="utf-8"))
                    training = (json.loads((record / "training.json").read_text(encoding="utf-8"))
                                if should_train else None)
                    send({**answer, "type": "state_response", "state_sha256": state_sha})
                elif kind == "round_complete":
                    completed = frame["record"]
                    selected = completed["selected_artifact_id"]
                    if not observe_selection:
                        assert selected == expected_selection, (dataset, index, selected, decision)
                    assert completed["model_call_ids"] == history_call_ids
                    assert completed["history_ids"] == [row["id"] for row in history]
                    if not save_state:
                        assert trial2 and not should_train and selected == parent_id and not uploads
                        assert completed["configuration"]["training_decision"]["action"] == "WAIT"
                        send({"type": "round_ack", "accepted": accept_ack})
                        continue
                    assert selected == decision["selected_artifact_id"]
                    configuration = completed["configuration"]
                    encoded = json.dumps(configuration, ensure_ascii=False,
                                         allow_nan=False).encode("utf-8")
                    assert len(encoded) < 65536, (dataset, index, len(encoded))
                    lineage_block = decision.get("lineage") or {}
                    assert "lineage" in configuration, (dataset, index)
                    assert configuration["lineage"]["format"] == lineage_block.get("format")
                    assert configuration["lineage"]["expected_next_parent"] == \
                        lineage_block.get("expected_next_parent")
                    if should_train:
                        used_retry = call_id + "-retry" in history_call_ids
                        assert decision["model_call_id"] == (call_id + "-retry" if used_retry else call_id)
                    else:
                        assert decision.get("candidate_artifact_id") is None
                        assert "training_decision" in configuration
                    if strategy_reply is not None:
                        assert configuration.get("training_decision") == \
                            decision.get("training_decision")
                        assert "漂移归类" in completed["reason"] and "训练决定" in completed["reason"]
                    send({"type": "round_ack", "accepted": accept_ack})
                elif kind == "round_failed" and not accept_ack:
                    assert selected == expected_selection
                    assert frame["error"] == "ROUND_ACK_MISSING", frame
                else:
                    raise AssertionError(frame)
            assert (process.wait(timeout=5) == 0) == accept_ack, stderr_path
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
    frame_order = [kind for kind in events if kind != "artifact_read_request" and not kind.startswith("upload_")]
    expected_frames = ["history_request"]
    if strategy_reply is not None or not save_state or budget_wait:
        expected_frames.append("model_request")
    if should_train:
        expected_frames.extend(("candidate_request", "model_request"))
    if retry_reply is not None or (selection_responder is not None and call_id + "-retry" in history_call_ids):
        expected_frames.append("model_request")
    if save_state:
        expected_frames.append("state_request")
    expected_frames.append("round_complete")
    if not accept_ack:
        expected_frames.append("round_failed")
    assert frame_order == expected_frames
    if restored:
        first_restore = events.index("artifact_read_request")
        final_model = len(events) - 1 - events[::-1].index("model_request")
        assert events.index("candidate_request") < first_restore < final_model
    diagnostics = stderr_path.read_text(encoding="utf-8")
    events_detail = stderr_events(stderr_path)
    event_names = [event["event"] for event in events_detail]
    assert ("decision_acknowledged" in event_names) == accept_ack
    if not save_state:
        kept = event_named(events_detail, "trial2_parent_retained_without_state_upload")
        assert kept and kept["decision"]["selected_artifact_id"] == parent_id
        return {"completed":completed,"frames":events,"round_policy":event_named(events_detail,"round_policy"),
                "safety_wait":kept["decision"],"acknowledged":accept_ack},parent_state
    assert "fixture-private-reasoning" not in diagnostics
    policy_event = event_named(events_detail, "round_policy")
    assert policy_event is not None, (dataset, index, event_names)
    assert policy_event["training_policy"] == expected_policy, (dataset, index, policy_event)
    if expected_policy_source is not None:
        assert policy_event["training_policy_source"] == expected_policy_source, (
            dataset, index, policy_event)
    assert policy_event["decision_thinking_requested"] is False
    assert policy_event.get("gas_history") == expected_history, (dataset, index, policy_event)
    if gas_history is not None:
        assert policy_event.get("gas_history_source") == expected_history_source, (
            dataset, index, policy_event)
    if strategy_reply is not None:
        assert policy_event["strategy_thinking_requested"] is expected_thinking
        assert policy_event["strategy_thinking_source"] == expected_thinking_source
        assert policy_event["strategy_thinking_env_raw"] == expected_thinking_raw
    lineage_block = decision.get("lineage") or {}
    inheritance_event = event_named(events_detail, "round_lineage_inheritance")
    assert inheritance_event is not None and isinstance(lineage_block, dict)
    assert inheritance_event["status"] == (lineage_block.get("inheritance") or {}).get("status")
    assert lineage_block.get("format") == LINEAGE_FORMAT, (dataset, index, lineage_block.get("format"))
    assert (lineage_block.get("parent") or {}).get("checkpoint_sha256") == \
        start["parent_checkpoint_sha256"].removeprefix("sha256:")
    assert decision.get("parent_checkpoint_sha256") == \
        (lineage_block.get("parent") or {}).get("checkpoint_sha256")
    policy = decision.get("policy") or {}
    assert policy.get("training_policy") == expected_policy, (dataset, index, policy)
    assert policy.get("gas_history") == expected_history, (dataset, index, policy)
    if gas_history is not None:
        assert policy.get("gas_history_source") == expected_history_source, (
            dataset, index, policy)
    if expected_policy_source is not None:
        assert policy.get("training_policy_source") == expected_policy_source, (dataset, index, policy)
    if strategy_reply is not None:
        assert policy.get("strategy_thinking_requested") is expected_thinking
        assert policy.get("strategy_thinking_source") == expected_thinking_source
        decision_strategy = decision.get("training_decision") or {}
        assert decision_strategy.get("thinking_requested") is expected_thinking, decision_strategy
        assert decision_strategy.get("thinking_source") == expected_thinking_source
        assert (decision_strategy.get("receipt") or {}).get("sdk_requested", {}).get(
            "enable_thinking") is expected_thinking
    if accept_ack:
        acknowledged = event_named(events_detail, "decision_acknowledged")
        assert acknowledged is not None, (dataset, index)
        assert (acknowledged.get("ack") or {}).get("accepted") is True, acknowledged
        assert acknowledged.get("selected_artifact_id") == decision.get("selected_artifact_id")
        assert acknowledged.get("expected_next_parent") == \
            (decision.get("lineage") or {}).get("expected_next_parent")
        assert acknowledged.get("model_call_ids") == history_call_ids
    else:
        failure = event_named(events_detail, "decision_ack_failed")
        assert failure is not None, (dataset, index)
        assert failure.get("error") == "ROUND_ACK_MISSING", failure
        assert failure.get("selected_artifact_id") == decision.get("selected_artifact_id")
        assert failure.get("expected_next_parent") == \
            (decision.get("lineage") or {}).get("expected_next_parent")
        assert "decision_acknowledged" not in event_names
        assert '"accepted":true' not in diagnostics.replace(" ", "")
    if should_train:
        assert training["parent_checkpoint_sha256"] == start["parent_checkpoint_sha256"]
        assert training["checkpoint_sha256"] == digest(candidate.read_bytes())
        assert training["initial_steps"] == Model.load(parent).meta["steps"]
        assert training["final_steps"] == Model.load(candidate).meta["steps"]
        if dataset == "A":
            # The formal A contract must report both Macro-F1 definitions from the
            # image itself; a host/local comparison may never mix the two.
            local_parent = decision.get("local_public_parent") or {}
            local_candidate = decision.get("local_public_candidate") or {}
            assert "macro_f1_fixed6" in training["validation_after"], training["validation_after"]
            assert "macro_f1_fixed6" in local_parent, local_parent
            assert "macro_f1_fixed6" in local_candidate, local_candidate
            a_metric_evidence = {
                "local_parent": {"macro_f1": local_parent.get("macro_f1"),
                                 "macro_f1_fixed6": local_parent.get("macro_f1_fixed6"),
                                 "accuracy": local_parent.get("accuracy")},
                "local_candidate": {"macro_f1": local_candidate.get("macro_f1"),
                                    "macro_f1_fixed6": local_candidate.get("macro_f1_fixed6"),
                                    "accuracy": local_candidate.get("accuracy")},
                "host_keys_sent": sorted(sent_scores),
                "guard_passed": decision.get("deterministic_guard_passed"),
                "guard_reason": decision.get("candidate_guard_reason"),
            }
    else:
        assert decision["candidate_artifact_id"] is None
        assert not (state_out / f"{dataset}-r{index:02d}" / "training.json").exists()
    retained = 1 if trial2 and dataset == "A" else prior_records+1
    assert len(list(state_out.glob(f"{dataset}-r*/decision.json"))) == retained, (
        dataset, index, prior_records, sorted(path.parent.name for path in
                                              state_out.glob(f"{dataset}-r*/decision.json")))
    if (retry_reply if retry_reply is not None else reply_text) == "reasoning_only":
        assert decision["parse_error"] == "output_truncated"
        assert decision["output_tokens"] == expected_r17_tokens(
            limits, "decision", "offline-stub")
        assert decision["fallback_reason"] == "invalid_model_reply"
    if metric_fault:
        assert decision["fallback_reason"] == {"missing": "host_metrics_missing",
                                                "disagreement": "host_local_metrics_disagree"}[metric_fault]
    if accept_ack:
        if should_train:
            artifacts[candidate_id] = (
                candidate,
                make_artifact_receipt(candidate_id, candidate_descriptor, candidate.parent))
        history.append({"id": f"local-{dataset}-record-{index}", "round": index,
                        **(completed if chunked and committed_history else {})})
    model_fixture = {
        "thinking_requested": (request_options["analysis"] or
                               request_options["selection"] or {}).get("enable_thinking"),
        "analysis_thinking_requested": (request_options["analysis"] or {}).get("enable_thinking"),
        "selection_thinking_requested": (request_options["selection"] or {}).get("enable_thinking"),
        "reasoning_present": reasoning_present,
        "sent_metric_keys": sorted(sent_scores) if sent_scores is not None else [],
    }
    result = {**decision, "measured_fixture_candidate": scores, "prediction_rows": prediction_rows,
              "restored_artifact_ids": sorted(set(restored)), "model_fixture": model_fixture,
              "model_request_options": request_options,
              "a_metric_evidence": a_metric_evidence,
              "candidate_files": candidate_files, "candidate_bytes": candidate_bytes,
              "mode": {"training_policy": training_policy,
                       "strategy_thinking": strategy_thinking,
                       "gas_recipe": gas_recipe,
                       "gas_history": gas_history,
                       "docker_env": dict(environment)},
              "round_policy": {key: policy_event[key] for key in (
                  "training_policy", "training_policy_source",
                  "strategy_thinking_requested", "strategy_thinking_env_raw",
                  "strategy_thinking_source", "gas_recipe", "gas_recipe_source",
                  "gas_history", "gas_history_source") if key in policy_event},
              "wall_seconds": time.perf_counter() - started,
              "effective_artifact_id": selected if accept_ack else parent_id,
              "parent_state_sha256": parent_state_digest, "proposed_state_sha256": state_sha,
              "effective_state_sha256": state_sha if accept_ack else parent_state_digest,
              "frames": events, "acknowledged": accept_ack}
    return result, (state_out, state_sha) if accept_ack else parent_state


def compare_optimizer(reference_path, candidate_path):
    reference, candidate = Model.load(reference_path), Model.load(candidate_path)
    assert reference.meta == candidate.meta
    for group in ("params", "first", "second"):
        for key, value in getattr(reference, group).items():
            np.testing.assert_allclose(getattr(candidate, group)[key], value, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(candidate.mean, reference.mean)
    np.testing.assert_array_equal(candidate.scale, reference.scale)


def initial_artifact(package, scratch, dataset):
    baseline_id = f"local-base-{dataset}"
    checkpoint = scratch / "initial" / "checkpoint.npz"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes((package / "checkpoint.npz").read_bytes())
    descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                  "predict_argv": ["python3", "/app/harness.py", "predict"]}
    return baseline_id, {baseline_id: (checkpoint, make_receipt(baseline_id, descriptor, checkpoint))}


def baseline_checkpoint_sha256(artifacts, baseline_id):
    return artifacts[baseline_id][1]["files"][0]["sha256"].removeprefix("sha256:")


def task_smoke(image, baseline, scratch, evidence, dataset, *, report_reference=None):
    """Multi-round protocol scenarios, an ACK-rejection retry and predict consistency."""
    package = baseline / PACKAGES[dataset]
    original, train_path = package / "public/validation.jsonl", package / "public/train.jsonl"
    baseline_id, artifacts = initial_artifact(package, scratch, dataset)
    parent_prediction_rows = 0
    reference_metrics = None
    reference_passed = None
    if report_reference is not None:
        checkpoint, receipt = artifacts[baseline_id]
        parent_scores, parent_prediction_rows = predict_scores(
            image, dataset, checkpoint, original, baseline_id, receipt["artifact"]
        )
        parent_parity = compare_report_scores(dataset, parent_scores, report_reference["public_parent"])
        if not parent_parity:
            raise AssertionError(f"{dataset}: host parent parity is empty")
    first, second = f"local-{dataset}-candidate-1", f"local-{dataset}-candidate-2"
    history, results, state = [], [], (None, "")
    parent_id = baseline_id
    promote, keep = '{"action":"PROMOTE"}', '{"action":"KEEP"}'
    scenarios = [
        ("public", promote, first, None), ("reference", "```json\n" + promote + "\n```", second, None),
        ("reference", keep, second, None), ("reference", "reasoning_only", second, None),
        ("parent", promote, second, None), ("rollback", '{"action":"ROLLBACK"}', first, None),
        ("public", keep, first, None), ("public", promote, first, "missing"),
        ("public", promote, first, "disagreement"),
    ]
    for index, (projection, reply, expected, fault) in enumerate(scenarios, 1):
        root = scratch / f"round-{index}"
        root.mkdir()
        parent = artifacts[parent_id][0]
        reference = root / "reference"
        train_run(dataset, train_path, original, reference, resume=parent, epochs=1,
                  learning_rate=LEARNING_RATES[dataset])
        labelled_by = {"reference": reference / "checkpoint.npz", "parent": parent}
        if first in artifacts:
            labelled_by["rollback"] = artifacts[first][0]
        labelled_by = labelled_by.get(projection)
        if report_reference is not None and index > 1:
            validation = validation_matching(labelled_by, original, root / "validation.jsonl",
                                             limit=256, rival=parent)
        else:
            validation = validation_matching(labelled_by, original, root / "validation.jsonl") \
                if labelled_by else original
        expected_rows = count_rows(validation)
        rejected = None
        if report_reference is not None and index == 7:
            rejected_root = root / "rejected-attempt"
            rejected_root.mkdir()
            rejection_projection = validation_matching(reference / "checkpoint.npz", original,
                                                       rejected_root / "validation.jsonl",
                                                       limit=256, rival=parent)
            rejected_id = f"local-{dataset}-candidate-{index}"
            rejected_stderr = evidence / f"{dataset}-07-rejected.stderr.jsonl"
            rejected, retry_state = round_trip(
                image, dataset, index, 512, rejection_projection, train_path, rejected_root, parent_id,
                artifacts, history, state, promote, rejected_id, None, rejected_stderr,
                score_via_prediction=True, accept_ack=False,
            )
            # The rejected attempt must log an ACK failure, never a fake acknowledgement,
            # and the recovery must restart from the confirmed parent state.
            rejected_decision = read_decision(rejected_root / "state", dataset, index)
            rejected_events = stderr_events(rejected_stderr)
            rejected_names = [event["event"] for event in rejected_events]
            assert "decision_ack_failed" in rejected_names, rejected_names
            assert "decision_acknowledged" not in rejected_names, rejected_names
            assert '"accepted":true' not in rejected_stderr.read_text(
                encoding="utf-8").replace(" ", "")
            failure = event_named(rejected_events, "decision_ack_failed")
            assert failure["expected_next_parent"] == \
                rejected_decision["lineage"]["expected_next_parent"]
            assert failure["selected_artifact_id"] == rejected_decision["selected_artifact_id"]
            assert failure["model_call_ids"] == [rejected_decision["model_call_id"]]
            assert rejected["acknowledged"] is False
            assert rejected["effective_artifact_id"] == parent_id
            assert retry_state == state
            assert rejected_id not in artifacts and len(history) == index - 1
            assert rejected["deterministic_guard_passed"]
        observed, state = round_trip(
            image, dataset, index, 64 if index == 2 else 512, validation, train_path, root,
            parent_id, artifacts, history, state, reply, expected, fault,
            evidence / f"{dataset}-{index:02d}.stderr.jsonl",
            score_via_prediction=report_reference is not None,
        )
        compare_optimizer(reference / "checkpoint.npz", artifacts[f"local-{dataset}-candidate-{index}"][0])
        observed["optimizer_matches_reference"] = True
        observed["projection"] = projection
        observed["projection_rows_expected"] = expected_rows
        if report_reference is not None:
            assert observed["prediction_rows"] == expected_rows, (
                dataset, index, observed["prediction_rows"], expected_rows)
        else:
            assert observed["prediction_rows"] == 0
        if index in (3, 4):
            assert observed["deterministic_guard_passed"]
        if index == 5:
            assert observed["fallback_reason"] == "public_guard_rejected"
        if index == 6:
            assert observed["rollback"]["eligible"] and first in observed["restored_artifact_ids"]
        if index == 7:
            assert observed["parent_checkpoint_sha256"] == results[0]["checkpoint_sha256"]
            assert observed["initial_steps"] == results[0]["final_steps"]
            if rejected is not None:
                assert observed["parent_state_sha256"] == rejected["effective_state_sha256"]
                assert observed["parent_state_sha256"] != rejected["proposed_state_sha256"]
                assert observed["parent_artifact_id"] == rejected["effective_artifact_id"]
                # The recovery restarts from the confirmed parent state and re-trains the
                # same deterministic candidate; the rejected plan must not be effective.
                assert rejected_decision["parent_checkpoint_sha256"] == \
                    observed["parent_checkpoint_sha256"]
                rejected_expected = rejected_decision["lineage"]["expected_next_parent"]
                assert rejected_expected["checkpoint_sha256"] == observed["checkpoint_sha256"]
                assert rejected_expected["artifact_id"] == observed["candidate_artifact_id"]
                assert observed["lineage"]["inheritance"]["status"] == MATCH
                observed["prior_rejected_ack_attempt"] = rejected
        if results:
            prior_artifact = artifacts[results[-1]["effective_artifact_id"]][1]
            assert observed["parent_checkpoint_sha256"] == \
                prior_artifact["files"][0]["sha256"].removeprefix("sha256:")
            assert observed["parent_state_sha256"] == results[-1]["effective_state_sha256"]
        results.append(observed)
        parent_id = expected
    picked, receipt = artifacts[parent_id]
    records, consistency = predict_consistency(
        image, dataset, picked, original, receipt["artifact_id"], receipt["artifact"], limit=2)
    if dataset == "A":
        assert all(len(row["outputs"]) == 6 for row in records)
    else:
        assert all(row["outputs"]["value"] >= 0 for row in records)
    decisions = read_decisions(state[0], dataset)
    chain = verify_lineage_chain(dataset, decisions, baseline_checkpoint_sha256(artifacts, baseline_id),
                                 expected_rounds=len(scenarios))
    prediction_rows = sum(item["prediction_rows"] for item in results) + consistency["rows"]
    result = {"rounds": results,
              "predict_consistency": consistency,
              "predict_consistency_passed": consistency["passed"],
              "predict_consistency_rows": consistency["rows"],
              "lineage_chain": chain,
              "lineage_chain_passed": chain["passed"],
              "prediction_rows": prediction_rows}
    if report_reference is None:
        return result
    candidate_parity = compare_report_scores(dataset, results[0]["host_public_candidate"],
                                             report_reference["public_candidate"])
    result.update(
        prediction_rows=parent_prediction_rows + prediction_rows,
        public_rows_per_artifact=parent_prediction_rows,
        reference_metrics={"parent": parent_parity, "candidate": candidate_parity},
        reference_passed=all(metric["passed"] for group in (parent_parity, candidate_parity)
                             for metric in group.values()),
    )
    return result


def compare_report_scores(dataset, measured, reference):
    comparison = {}
    for key in METRICS[dataset]:
        expected = float(reference[key])
        if not math.isfinite(expected):
            raise ValueError(f"invalid report reference for {dataset}.{key}")
        actual = measured[key]
        comparison[key] = {"reference": expected, "measured": actual,
                           "delta": actual - expected,
                           "passed": math.isclose(actual, expected, abs_tol=5.1e-7, rel_tol=1e-12)}
    return comparison


def calibrate_task(image, baseline, scratch, evidence, dataset, reference):
    """Round-one official public projection calibration with the real predict entry."""
    package = baseline / PACKAGES[dataset]
    validation, training = package / "public/validation.jsonl", package / "public/train.jsonl"
    parent_id, artifacts = initial_artifact(package, scratch, dataset)
    parent, receipt = artifacts[parent_id]
    parent_scores, expected_rows = predict_scores(image, dataset, parent, validation, parent_id,
                                                  receipt["artifact"])
    _, consistency = predict_consistency(image, dataset, parent, validation, parent_id,
                                         receipt["artifact"], limit=2)
    observed, state = round_trip(image, dataset, 1, 512, validation, training, scratch, parent_id,
                                 artifacts, [], (None, ""), '{"action":"KEEP"}', parent_id, None,
                                 evidence / f"{dataset}-01.stderr.jsonl", score_via_prediction=True)
    assert observed["prediction_rows"] == expected_rows, (
        dataset, observed["prediction_rows"], expected_rows)
    assert observed["host_public_candidate"] == observed["measured_fixture_candidate"]
    decisions = read_decisions(state[0], dataset)
    chain = verify_lineage_chain(dataset, decisions, baseline_checkpoint_sha256(artifacts, parent_id),
                                 expected_rounds=1)
    parent_parity = compare_report_scores(dataset, parent_scores, reference["public_parent"])
    candidate_parity = compare_report_scores(dataset, observed["host_public_candidate"],
                                             reference["public_candidate"])
    return {"rounds": [observed], "prediction_rows": expected_rows + observed["prediction_rows"]
            + consistency["rows"], "public_rows_per_artifact": expected_rows,
            "predict_consistency": consistency,
            "predict_consistency_passed": consistency["passed"],
            "predict_consistency_rows": consistency["rows"],
            "lineage_chain": chain, "lineage_chain_passed": chain["passed"],
            "reference_metrics": {"parent": parent_parity, "candidate": candidate_parity},
            "reference_passed": all(metric["passed"] for group in (parent_parity, candidate_parity)
                                    for metric in group.values())}


def task_strategy(image, baseline, scratch, evidence, dataset):
    """Pre-training analysis, WAIT/TRAIN, real-predict candidate scoring and predict consistency.

    Rounds 1-4 leave ``CONTEST_STRATEGY_THINKING`` unset (source default requests
    ``False``); round 5 sets it to ``1`` so both branches of the switch are
    exercised. Every round scores through the image predict entry and predicts
    the selected checkpoint twice.
    """
    package = baseline / PACKAGES[dataset]
    validation, training = package / "public" / "validation.jsonl", package / "public" / "train.jsonl"
    parent, artifacts = initial_artifact(package, scratch, dataset)
    baseline_sha256 = baseline_checkpoint_sha256(artifacts, parent)
    previous = scratch / "previous-projection.jsonl"
    with validation.open(encoding="utf-8") as source, previous.open("x", encoding="utf-8") as target:
        for _, line in zip(range(64), (line for line in source if line.strip())):
            row = json.loads(line)
            row["answer"] = "Toluene" if dataset == "A" else 0
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    model = Model.load(artifacts[parent][0])
    changed = scratch / "feature-shift.jsonl"
    path = json.loads(model.meta["paths"][0])
    with previous.open(encoding="utf-8") as source, changed.open("x", encoding="utf-8") as target:
        for index, line in enumerate(source):
            row = json.loads(line)
            location = row["inputs"]
            for _, key in path[:-1]:
                location = location[key]
            location[path[-1][1]] = float(model.mean[0] + model.scale[0] * (9 if index % 2 else -9))
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    def plan(drift, ids, action, reason):
        def respond(evidence):
            assert drift in evidence["allowed_drift_types"]
            assert all(key in evidence["evidence"] for key in ids)
            return json.dumps({"drift_type": drift, "evidence_ids": ids, "action": action, "reason": reason,
                               "comparisons": {"WAIT": "保留现有产物，等待更多证据",
                                               "TRAIN": "可尝试小步续训，保留公开评估守卫"}}, ensure_ascii=False)
        return respond

    candidate = f"local-{dataset}-candidate-2"
    scenarios = [
        ("default-wait", previous, plan("INSUFFICIENT_EVIDENCE", ["support"], "WAIT",
                                        "首轮没有可比历史"), False, parent, None),
        ("train", validation, plan("LABEL_SHIFT", ["labels", "support"], "TRAIN",
                                   "标签边际变化，需要比较续训候选"), True, candidate, None),
        ("truncated-wait", previous, lambda evidence: "reasoning_only", False, candidate, None),
        ("feature-shift-wait", changed, plan("FEATURE_SHIFT", ["features", "history"], "WAIT",
                                             "特征分布改变，先核对工况"), False, candidate, None),
        ("thinking-env-wait", previous, plan("INSUFFICIENT_EVIDENCE", ["support"], "WAIT",
                                             "显式开启分析思考请求后仍保持等待"), False, candidate, "1"),
    ]
    history, state, results = [], (None, ""), []
    for index, (label, projection, reply, should_train, selected, thinking) in enumerate(scenarios, 1):
        root = scratch / str(index)
        root.mkdir()
        observed, state = round_trip(
            image, dataset, index, 512, projection, training, root, parent, artifacts, history, state,
            '{"action":"PROMOTE"}', selected, None, evidence / f"{dataset}-{index:02d}.stderr.jsonl",
            score_via_prediction=True, strategy_reply=reply, should_train=should_train,
            training_policy="qwen", strategy_thinking=thinking,
        )
        expected_rows = count_rows(projection)
        if observed["candidate_artifact_id"] is not None:
            # Candidate scoring came from the image predict entry, not the host model.
            assert observed["prediction_rows"] == expected_rows, (
                dataset, index, observed["prediction_rows"], expected_rows)
            round_rows = observed["prediction_rows"]
            rows_source = "candidate_predict"
            consistency_limit = 2
        else:
            assert observed["prediction_rows"] == 0
            round_rows = None
            rows_source = "parent_predict_consistency"
            consistency_limit = expected_rows
        checkpoint, receipt = artifacts[observed["effective_artifact_id"]]
        _, consistency = predict_consistency(
            image, dataset, checkpoint, projection, receipt["artifact_id"], receipt["artifact"],
            limit=consistency_limit)
        if round_rows is None:
            assert consistency["rows"] == expected_rows, (dataset, index, consistency)
            round_rows = consistency["rows"]
        entry = {**observed, "scenario": label, "strategy_thinking": thinking,
                 "strategy_thinking_source": "default" if thinking is None else "env",
                 "projection_rows_expected": expected_rows,
                 "candidate_prediction_rows": observed["prediction_rows"],
                 "prediction_rows": round_rows,
                 "prediction_rows_source": rows_source,
                 "predict_consistency": consistency}
        assert entry["prediction_rows"] == expected_rows and entry["prediction_rows"] > 0
        results.append(entry)
        parent = selected
    first, second, third, fourth, fifth = results
    assert first["training_decision"]["action"] == "WAIT" and first["training_decision"]["origin"] == "model"
    assert first["training_decision"]["thinking_requested"] is False
    assert first["training_decision"]["thinking_source"] == "default"
    assert first["round_policy"]["strategy_thinking_source"] == "default"
    assert first["model_request_options"]["analysis"]["enable_thinking"] is False
    assert second["training_decision"]["action"] == "TRAIN" and second["deterministic_guard_passed"]
    assert second["training_decision"]["thinking_requested"] is False
    assert second["model_request_options"]["analysis"]["enable_thinking"] is False
    assert third["training_decision"]["receipt"]["parse_error"] == "output_truncated"
    assert third["training_decision"]["origin"] == "rules_fallback"
    assert third["parent_checkpoint_sha256"] == second["checkpoint_sha256"]
    performance = third["training_decision"]["evidence"]["performance"]
    primary = performance["primary"]
    assert performance["comparable_parent"] and performance["previous_source"] == "previous_selected"
    assert performance["previous_score"] == second["local_public_candidate"][primary]
    history_records = third["training_decision"]["evidence"]["history"]
    assert history_records["paired_counterfactual"] is False
    assert [record["training_action"] for record in history_records["observations"]] == ["WAIT", "TRAIN"]
    shape = fourth["training_decision"]["evidence"]["features"]
    assert shape["top_total_variation"][0][1] >= shape["shape_threshold"]
    assert fourth["training_decision"]["evidence"]["labels"]["signal"] is False
    # Round 5: the explicit env switch must reach the model request and the decision.
    assert fifth["training_decision"]["action"] == "WAIT"
    assert fifth["training_decision"]["thinking_requested"] is True
    assert fifth["training_decision"]["thinking_source"] == "env"
    assert fifth["training_decision"]["thinking_env_raw"] == "1"
    assert fifth["round_policy"]["strategy_thinking_source"] == "env"
    assert fifth["model_request_options"]["analysis"]["enable_thinking"] is True
    decisions = read_decisions(state[0], dataset)
    chain = verify_lineage_chain(dataset, decisions, baseline_sha256, expected_rounds=len(scenarios))
    consistency_checks = [item["predict_consistency"] for item in results]
    return {"rounds": results,
            "prediction_rows": sum(item["prediction_rows"] for item in results),
            "candidate_prediction_rows": sum(item["candidate_prediction_rows"] for item in results),
            "predict_consistency": {
                "checks": len(consistency_checks),
                "passed": all(item["passed"] for item in consistency_checks),
                "rows": sum(item["rows"] for item in consistency_checks),
                "invocations": sum(item["invocations"] for item in consistency_checks)},
            "predict_consistency_passed": all(item["passed"] for item in consistency_checks),
            "predict_consistency_rows": sum(item["rows"] for item in consistency_checks),
            "lineage_chain": chain, "lineage_chain_passed": chain["passed"],
            "strategy_thinking_default": first["training_decision"]["thinking_requested"],
            "strategy_thinking_default_verified": bool(
                first["training_decision"]["thinking_source"] == "default"
                and fifth["training_decision"]["thinking_source"] == "env"
                and fifth["training_decision"]["thinking_requested"] is True),
            "strategy_thinking_rounds": [
                {"round": item["round"], "strategy_thinking": item["strategy_thinking"],
                 "requested": item["training_decision"]["thinking_requested"],
                 "source": item["training_decision"]["thinking_source"],
                 "action": item["training_decision"]["action"]}
                for item in results],
            "evidence_drift_types": [item["training_decision"]["drift_type"] for item in results]}


def observed_policy(tasks):
    """Aggregate the policy values the image actually reported per round."""
    observed = {}
    for dataset, task in tasks.items():
        rounds = task.get("rounds", [])
        observed[dataset] = {
            "training_policies": sorted({item["round_policy"]["training_policy"] for item in rounds}),
            "training_policy_sources": sorted({item["round_policy"]["training_policy_source"]
                                               for item in rounds}),
            "strategy_thinking_sources": sorted({item["round_policy"]["strategy_thinking_source"]
                                                 for item in rounds
                                                 if "strategy_thinking_source" in item["round_policy"]}),
            "strategy_thinking_requested": sorted({item["model_fixture"]["thinking_requested"]
                                                   for item in rounds}),
        }
    return {"training_policy_default": DEFAULT_POLICY,
            "strategy_thinking_default": False,
            "observed": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image", default="zhixun-r11-sdk:p0-offline")
    parser.add_argument("--official-reference", type=Path,
                        help="calibrate round 1 against the audited official public metrics JSON")
    parser.add_argument("--multiround", action="store_true",
                        help="run public calibration and controlled multi-round scenarios with image predictions")
    parser.add_argument("--strategy", action="store_true", help="exercise pre-training analysis, WAIT and TRAIN")
    args = parser.parse_args()
    if args.multiround and args.official_reference is None:
        parser.error("--multiround requires --official-reference")
    if args.strategy and args.official_reference:
        parser.error("--strategy uses controlled fixtures without a report reference")
    describe, = execute([args.image, "describe"])
    assert describe["protocol"] == PROTOCOL and describe["sdk_version"] == SDK_VERSION
    image_identity = docker_image_identity(args.image)
    manifest = source_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stderr = args.output.parent / (args.output.stem + "-stderr")
    stderr.mkdir()
    reference = None
    if args.official_reference:
        raw_reference = args.official_reference.read_bytes()
        reference = json.loads(raw_reference)
        if set(reference["tasks"]) != set(PACKAGES) or any(
            not rounds or rounds[0]["round"] != 1 for rounds in reference["tasks"].values()
        ):
            raise ValueError("official reference must provide round 1 for A, B and C")
    with tempfile.TemporaryDirectory(prefix="r11-p0-host-") as directory:
        baseline_root = args.baseline.resolve()
        if args.strategy:
            tasks = {dataset: task_strategy(args.image, baseline_root, Path(directory) / dataset,
                                            stderr, dataset) for dataset in PACKAGES}
        elif reference is None:
            tasks = {dataset: task_smoke(args.image, baseline_root, Path(directory) / dataset,
                                         stderr, dataset) for dataset in PACKAGES}
        elif args.multiround:
            tasks = {dataset: task_smoke(args.image, baseline_root, Path(directory) / dataset, stderr,
                                         dataset, report_reference=reference["tasks"][dataset][0])
                     for dataset in PACKAGES}
        else:
            tasks = {dataset: calibrate_task(args.image, baseline_root, Path(directory) / dataset,
                                             stderr, dataset, reference["tasks"][dataset][0])
                     for dataset in PACKAGES}
    failures = []
    for dataset, task in tasks.items():
        if not isinstance(task.get("prediction_rows"), int) or task["prediction_rows"] <= 0:
            failures.append(f"{dataset}: prediction_rows must be positive, got "
                            f"{task.get('prediction_rows')!r}")
        chain = task.get("lineage_chain")
        if isinstance(chain, dict) and not chain.get("passed"):
            failures.append(f"{dataset}: lineage chain mismatch "
                            f"({len(chain.get('problems', []))} problems)")
        if task.get("predict_consistency_passed") is False:
            failures.append(f"{dataset}: predict consistency failed")
    result = {"describe": describe, "image_describe": describe,
              "image_id": image_identity["id"], "image_size_bytes": image_identity["size_bytes"],
              "image": image_identity, "source_manifest": manifest,
              "source_manifest_sha256": manifest["sha256"],
              "evidence": EVIDENCE_CLASS, "evidence_class": EVIDENCE_CLASS,
              "platform_contacted": False, "real_model_calls": 0,
              "docker_run_options": BASE_RUN, "docker_run_options_summary": RUN_LIMITS,
              "known_deltas": KNOWN_DELTAS,
              "policy": observed_policy(tasks),
              "strategy_thinking_default": False,
              "predict_consistency_passed": all(
                  task.get("predict_consistency_passed") is not False for task in tasks.values()),
              "lineage_chain_passed": all(
                  task.get("lineage_chain_passed") is not False for task in tasks.values()),
              "data_scope": "official_public_round_1_projection_and_controlled_public_feature_fixtures",
              "tasks": tasks}
    if reference is not None:
        result.update(
            data_scope=("official_public_round_1_projection"
                        if not args.multiround else
                        "official_public_round_1_projection_and_controlled_public_feature_fixtures"),
            scorer="image_predict_jsonl", reference_sha256=digest(raw_reference),
            source_report_sha256=reference.get("source_sha256"),
            reference_passed=all(task["reference_passed"] for task in tasks.values()))
    if args.strategy:
        result["training_policy"] = "qwen"
        result["strategy_thinking_default_verified"] = all(
            task["strategy_thinking_default_verified"] for task in tasks.values())
    result["acceptance"] = {
        "passed": not failures and result.get("reference_passed") is not False,
        "failures": failures,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({key: {"rounds": len(item["rounds"]),
                            "prediction_rows": item["prediction_rows"],
                            "predict_consistency_passed": item.get("predict_consistency_passed"),
                            "lineage_chain_passed": item.get("lineage_chain_passed")}
                      for key, item in tasks.items()}, ensure_ascii=False))
    return 0 if result["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
