"""Workspace v2 bridge for the existing NumPy CPU continuation path."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from baselines.model import Model
from baselines.predict import predict as baseline_prediction
from baselines.train import train_run

TASKS = ("classification", "regression")
TASK_BY_DATASET = {"A": "classification", "B": "regression", "C": "regression"}
LEARNING_RATES = {"A": 0.0003, "B": 0.0003, "C": 0.0002}
PRIMARY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def summary_metrics(value):
    if not isinstance(value, dict):
        return {}
    return {key: number for key, number in value.items()
            if key in {"macro_f1", "accuracy", "rmse", "mae", "nasa_score"}
            and type(number) in (int, float) and math.isfinite(number)}


def decision_code(text):
    try:
        proposal = json.loads(text)
    except (TypeError, ValueError):
        return "INVALID"
    if isinstance(proposal, dict) and proposal.get("action") in ("KEEP", "PROMOTE"):
        return proposal["action"]
    return "INVALID"


def public_gate(dataset, before, after):
    if dataset == "A":
        return (after["macro_f1"] > before["macro_f1"] + 1e-9
                and after["accuracy"] >= before["accuracy"] - 1e-9)
    return after["rmse"] < before["rmse"] - 1e-9 and after["mae"] <= before["mae"] + 1e-9


def parent_checkpoint(rnd):
    paths = rnd.parent.descriptor["checkpoint_paths"]
    available = [name for name in paths if Path(name).name == "checkpoint.npz"]
    if len(available) != 1:
        raise ValueError("expected one declared checkpoint.npz")
    path = rnd.parent.path(available[0])
    if digest(path) != rnd.parent.checkpoint_sha256.removeprefix("sha256:"):
        raise ValueError("declared parent differs from this round's required digest")
    return path


def train(rnd):
    dataset = rnd.dataset_key
    task = TASK_BY_DATASET[dataset]
    declared = rnd.task.get("task", rnd.task.get("task_type", task))
    if declared != task:
        raise ValueError("dataset and task contract disagree")
    parent = parent_checkpoint(rnd)
    history = rnd.history()
    recent_ids = [item["id"] for item in history[-3:]]
    root = Path(tempfile.mkdtemp(prefix=f"sdk-{dataset}-r{rnd.round_index}-",
                                 dir=os.environ.get("CONTEST_WORK", "/workspace")))
    output = root / "training"
    report = train_run(
        dataset, rnd.data.train_path, rnd.data.validation_path, output,
        resume=parent, epochs=1, learning_rate=LEARNING_RATES[dataset],
        stage_id=f"sdk-{dataset}-r{rnd.round_index}",
    )
    state = rnd.state_workspace(root / "state")
    used_past = []
    for prior in sorted(state.glob(f"{dataset}-r[0-9][0-9]/decision.json"))[-3:]:
        entry = json.loads(prior.read_text(encoding="utf-8"))
        used_past.append({
            "round": entry["round"],
            "public_parent": summary_metrics(entry.get("local_public_parent")),
            "public_candidate": summary_metrics(entry.get("local_public_candidate")),
            "guard_passed": entry["deterministic_guard_passed"],
            "promoted": entry["selected_artifact_id"] == entry["candidate_artifact_id"],
        })
    checkpoint = output / "checkpoint.npz"
    parent_sha = rnd.parent.checkpoint_sha256.removeprefix("sha256:")
    candidate_sha = digest(checkpoint)
    if (report["parent_checkpoint_sha256"].removeprefix("sha256:") != parent_sha
            or report["checkpoint_sha256"].removeprefix("sha256:") != candidate_sha
            or report["final_steps"] <= report["initial_steps"]
            or candidate_sha == parent_sha):
        raise ValueError("continuation lineage is incomplete")
    before = summary_metrics(report["validation_before"])
    after = summary_metrics(report["validation_after"])
    passed = public_gate(dataset, before, after)
    config = {"epochs": 1, "learning_rate": LEARNING_RATES[dataset],
              "batch_size": report["batch_size"], "primary_metric": PRIMARY[dataset],
              "parent_checkpoint_sha256": parent_sha, "checkpoint_sha256": candidate_sha,
              "initial_steps": report["initial_steps"], "final_steps": report["final_steps"]}
    hypothesis = "小步续训可在当前获准公开验证集改善主指标并保持辅助指标。"
    changed = "从本轮平台父 checkpoint.npz 及 Adam 状态续训一轮，保持结构和初始缩放。"
    candidate = root / "candidate"
    candidate.mkdir()
    checkpoint.replace(candidate / "checkpoint.npz")
    submission = rnd.submit_candidate(
        candidate, hypothesis=hypothesis, change_summary=changed, configuration=config,
        seed=report["seed"], checkpoint_paths=["checkpoint.npz"], code_paths=[],
        predict_argv=PREDICT_ARGV,
    )
    host_metrics = summary_metrics((submission.get("summary") or {}).get("metrics"))
    evidence = {"dataset": dataset, "round": rnd.round_index,
                "primary_metric": PRIMARY[dataset], "history_records_read": len(history),
                "recent_round_outcomes": used_past,
                "local_public_parent": before, "local_public_candidate": after,
                "host_public_candidate": host_metrics, "deterministic_guard_passed": passed}
    receipt = rnd.model(
        [{"role": "user", "content": (
            '根据信息决定是否采用本轮候选。只有成功通过确定性守卫且证据支持采用才选 PROMOTE，'
            '否则选 KEEP。只返回 {"action":"PROMOTE"} 或 {"action":"KEEP"}。\n'
            + json.dumps(evidence, ensure_ascii=False, allow_nan=False)
        )}], max_tokens=min(128, rnd.max_output_tokens), temperature=0)
    action = decision_code(receipt.text)
    selected = submission["artifact_id"] if passed and action == "PROMOTE" else rnd.parent.artifact_id
    if not passed:
        reason = "候选未通过公开验证配对守卫，保留平台父模型。"
    elif action == "PROMOTE":
        reason = "候选通过本地公开验证配对守卫，训练师建议采纳候选。"
    elif action == "KEEP":
        reason = "候选通过本地公开验证配对守卫，训练师建议保留平台父模型。"
    else:
        reason = "训练师回复无法解析为允许动作，保留平台父模型。"
    record = state / f"{dataset}-r{rnd.round_index:02d}"
    record.mkdir()
    (output / "training.json").replace(record / "training.json")
    (output / "history.jsonl").replace(record / "history.jsonl")
    write_json(record / "decision.json", {
        **evidence, **config, "candidate_artifact_id": submission["artifact_id"],
        "selected_artifact_id": selected, "model_call_id": receipt.call_id,
        "recommendation": action, "used_history_ids": recent_ids, "reason": reason,
    })
    rnd.save_state(state)
    rnd.finish(
        selected_artifact_id=selected, hypothesis=hypothesis,
        change_summary=changed, reason=reason, configuration=config,
        seed=report["seed"], history_ids=recent_ids, model_call_ids=[receipt.call_id],
    )


@lru_cache(maxsize=1)
def load_prediction_model(path):
    return Model.load(path)


def predict(sample, model_dir):
    mount = Path(model_dir).resolve()
    raw = os.environ.get("CONTEST_ARTIFACT_PATH")
    if not raw:
        raise ValueError("CONTEST_ARTIFACT_PATH is required")
    path = Path(raw)
    if not path.is_absolute():
        path = mount / path
    path = path.resolve()
    if not path.is_relative_to(mount) or not path.is_file():
        raise ValueError("prediction checkpoint must be in the selected model mount")
    model = load_prediction_model(path)
    if model.meta["task"] != sample.task or (
            sample.dataset_key is not None and sample.dataset_key != model.meta.get("profile")):
        raise ValueError("prediction task or dataset differs from checkpoint")
    outputs = baseline_prediction(model, sample.inputs)["outputs"]
    if sample.task == "classification":
        scores = [row["score"] for row in outputs]
        top = max(range(len(scores)), key=scores.__getitem__)
        if scores.count(scores[top]) > 1:
            outputs[top]["score"] = math.nextafter(scores[top], 1.0)
    return outputs
