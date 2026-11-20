"""Round-eleven engine mechanism: zero-init, removable causal temporal branch on
the frozen official MLP parent, with real Adam gradient updates.

The mechanism is intentionally narrow (one hypothesis, pre-registered):

    candidate(x) = max(0, parent_mlp(x) + clip(branch(causal_191(x)), -10, +10))

- parent: official ``cpu-c-guide-20261110-v1`` checkpoint MLP, frozen.
- branch: 191-dim condition-aware 30-cycle causal summary (the R5-validated
  feature family) -> tanh(8) + zero-initialised linear skip/output, so the
  correction is exactly 0 before any gradient step (candidate == parent).
- training: real Adam updates (no closed-form fit) on the residual
  ``label - parent_prediction`` of the released fit samples only.

Two evidence paths are produced by this module:

1. ``screen``: offline causal grouped screen (3 folds identical to R9/R10) on the
   frozen engine-control released events, compared with the frozen incumbent
   (engine-control E2). Evidence class A_SIMULATED.
2. ``online``: the same mechanism as a custom trainer/predictor preset inside the
   real engine live stream (official worker for E0/E2, real frozen gate).

Boundaries: reads only released/frozen artefacts; never opens sealed
``test_FD00x``/``RUL_FD00x``; no src/ modifications; new output dirs only.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "src"))

import round9_engine as r9  # noqa: E402
from round9_harness import read_json, sha, write_json  # noqa: E402
from zhixun_engine.harness.live_stream import (  # noqa: E402
    ArmPrediction,
    CandidateArtifact,
    _peak_rss_mib,
    _sha256_file,
)
from zhixun_engine.tasks.engine_rul import round4, round5  # noqa: E402
from zhixun_engine.tasks.regression_stream_driver import EngineStreamDriver  # noqa: E402

OUT = ROOT / "outputs/experiments/d5r11/engine/mechanism"
REF = ROOT / "outputs/experiments/d5r8/runs/engine-control"
R1_CONFIG = ROOT / "configs/drift/engine_stream_r1.json"
PROTOCOL = OUT / "protocol.json"
MODULE = "round11_engine_mechanism"
KIND = "temporal_cond_residual_branch"
SCHEMA = "zxe-engine-r11-branch/1.0"
PRESET = "engine-temporal-cond-branch-r11"
CONTROL_POOLED = 50.396471681391915
CONTROL_FD003 = 71.9017475108254
DEFAULT_PARAMS = {
    "window": 30,
    "n_conditions": 6,
    "hidden": 8,
    "steps": 600,
    "batch_size": 256,
    "learning_rate": 0.005,
    "weight_decay": 0.001,
    "clip_cycles": 10.0,
    "gradient_clip": 5.0,
    "init_seed": 11,
    "train_seed": 191,
}
SCREEN_SEED = 91


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def normalize_digest(value):
    text = str(value)
    return text[len("sha256:"):] if text.startswith("sha256:") else text


def _as_features(features):
    matrix = np.asarray([[float(value) for value in row] for row in features],
                        dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 24:
        raise ValueError("engine features must be (n, 24): {}".format(matrix.shape))
    return matrix


def resolved_params(preset):
    params = dict(DEFAULT_PARAMS)
    for key, value in dict((preset or {}).get("params") or {}).items():
        if key in ("kind", "custom_trainer_module", "custom_predictor_module"):
            continue
        params[str(key)] = value
    for key in ("hidden", "steps", "batch_size"):
        params[key] = int(params[key])
    for key in ("learning_rate", "weight_decay", "clip_cycles", "gradient_clip"):
        params[key] = float(params[key])
    return params


def parent_arrays_from_artifact(path):
    """Load parent MLP arrays from an official checkpoint or a mechanism artifact."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        files = set(archive.files)
        arrays = {name: np.asarray(archive[name], dtype=np.float64)
                  for name in ("w1", "b1", "w2", "b2", "mean", "scale")}
        if "metadata" in files:
            meta = json.loads(str(archive["metadata"].item()))
            arrays["target_mean"] = np.asarray([float(meta["target_mean"])])
            arrays["target_scale"] = np.asarray([float(meta["target_scale"])])
            parent_format = "official_checkpoint.npz"
            parent_steps = int(meta["steps"])
            parent_epochs = int(meta["epochs"])
            manifest = {}
        elif {"target_mean", "target_scale"}.issubset(files):
            arrays["target_mean"] = np.asarray(
                archive["target_mean"], dtype=np.float64).reshape(-1)[:1].copy()
            arrays["target_scale"] = np.asarray(
                archive["target_scale"], dtype=np.float64).reshape(-1)[:1].copy()
            manifest = (json.loads(str(np.asarray(
                archive["manifest_json"]).reshape(-1)[0]))
                if "manifest_json" in files else {})
            parent_format = str(np.asarray(archive["kind"]).reshape(-1)[0]) \
                if "kind" in files else "custom"
            parent_steps = int((manifest.get("fit_summary") or {}).get(
                "candidate_steps") or manifest.get("candidate_steps") or 0)
            parent_epochs = 0
        else:
            raise ValueError("artifact is neither official nor mechanism format: "
                             "{}".format(path))
        if "branch_w_out" in files:
            branch = {name: np.asarray(archive[name], dtype=np.float64)
                      for name in ("branch_w_in", "branch_b_in", "branch_w_skip",
                                   "branch_b_skip", "branch_w_out", "branch_b_out")}
        else:
            branch = None
    return {"arrays": arrays, "format": parent_format,
            "steps": parent_steps, "epochs": parent_epochs,
            "sha256": _sha256_file(path), "branch": branch,
            "manifest": manifest}


# ---------------------------------------------------------------------------
# causal condition-aware features (reuses the validated R5 feature family)
# ---------------------------------------------------------------------------


def causal_summary(features, sample_ids, condition_model, *, window=30):
    matrix = _as_features(features)
    values = round5.condition_features(matrix, condition_model)
    return round5.window_summary_matrix(values, sample_ids, width=int(window))


def fit_condition_model(features, *, n_conditions=6):
    return round5.fit_condition_model(_as_features(features),
                                      n_conditions=int(n_conditions))


# ---------------------------------------------------------------------------
# zero-initialised residual branch + real Adam updates
# ---------------------------------------------------------------------------

BRANCH_NAMES = ("w_in", "b_in", "w_skip", "b_skip", "w_out", "b_out")


def init_branch(input_dim, hidden, seed, inherited=None):
    if inherited is not None:
        branch = {name: np.asarray(inherited["branch_" + name], dtype=np.float64).copy()
                  for name in BRANCH_NAMES}
        if branch["w_in"].shape != (input_dim, hidden):
            raise ValueError("inherited branch shape does not match the new preset")
        return branch
    rng = np.random.default_rng(int(seed))
    return {
        "w_in": rng.normal(0.0, 1.0 / np.sqrt(input_dim), (input_dim, hidden)),
        "b_in": np.zeros(hidden),
        "w_skip": np.zeros((input_dim, 1)),
        "b_skip": np.zeros(1),
        "w_out": np.zeros((hidden, 1)),
        "b_out": np.zeros(1),
    }


def branch_raw(branch, z):
    hidden = np.tanh(z @ branch["w_in"] + branch["b_in"])
    return z @ branch["w_skip"] + branch["b_skip"] + hidden @ branch["w_out"] + branch["b_out"]


def branch_parameter_count(branch):
    return int(sum(np.asarray(value).size for value in branch.values()))


def adam_train_branch(branch, z, residual, params, seed):
    """Real Adam gradient updates (fixed step budget, no closed-form fit)."""

    steps_budget = int(params["steps"])
    batch_size = int(params["batch_size"])
    learning_rate = float(params["learning_rate"])
    weight_decay = float(params["weight_decay"])
    grad_clip = float(params["gradient_clip"])
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    first = {name: np.zeros_like(branch[name]) for name in BRANCH_NAMES}
    second = {name: np.zeros_like(branch[name]) for name in BRANCH_NAMES}
    rng = np.random.default_rng(np.random.SeedSequence([int(seed)]))
    order = rng.permutation(len(z))
    cursor = 0
    step = 0
    epoch = 0
    losses = []
    while step < steps_budget:
        if cursor >= len(order):
            epoch += 1
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), epoch]))
            order = rng.permutation(len(z))
            cursor = 0
        index = order[cursor:cursor + batch_size]
        cursor += batch_size
        batch = z[index]
        target = residual[index]
        hidden = np.tanh(batch @ branch["w_in"] + branch["b_in"])
        raw = (batch @ branch["w_skip"] + branch["b_skip"]
               + hidden @ branch["w_out"] + branch["b_out"])
        error = raw[:, 0] - target
        loss = float(np.mean(error ** 2))
        losses.append(loss)
        delta = (2.0 * error / len(index))[:, None]
        gradients = {
            "w_out": hidden.T @ delta,
            "b_out": delta.sum(axis=0),
            "w_skip": batch.T @ delta,
            "b_skip": delta.sum(axis=0),
        }
        hidden_delta = (delta @ branch["w_out"].T) * (1.0 - hidden ** 2)
        gradients["w_in"] = batch.T @ hidden_delta
        gradients["b_in"] = hidden_delta.sum(axis=0)
        for name in BRANCH_NAMES:
            gradients[name] = gradients[name] + 2.0 * weight_decay * branch[name]
        norm = float(np.sqrt(sum(np.sum(value ** 2) for value in gradients.values())))
        if not np.isfinite(norm):
            raise ValueError("nonfinite branch gradient")
        scale = min(1.0, grad_clip / max(norm, 1e-12))
        step += 1
        for name in BRANCH_NAMES:
            gradient = gradients[name] * scale
            first[name] = beta1 * first[name] + (1.0 - beta1) * gradient
            second[name] = beta2 * second[name] + (1.0 - beta2) * gradient ** 2
            corrected_first = first[name] / (1.0 - beta1 ** step)
            corrected_second = second[name] / (1.0 - beta2 ** step)
            branch[name] = branch[name] - learning_rate * corrected_first / (
                np.sqrt(corrected_second) + epsilon)
        if not all(np.all(np.isfinite(value)) for value in branch.values()):
            raise ValueError("nonfinite branch state")
    return branch, {"steps": step, "epochs": epoch + 1,
                    "loss_first": losses[0] if losses else None,
                    "loss_last": losses[-1] if losses else None,
                    "loss_min": min(losses) if losses else None}


def fit_branch(*, features, labels, sample_ids, parent_arrays, params,
               seed, inherited_branch=None):
    """Fit the branch on released samples; returns (payload, init_payload, summary)."""

    started, cpu = time.perf_counter(), time.process_time()
    matrix = _as_features(features)
    target = np.asarray(labels, dtype=np.float64)
    condition_model = fit_condition_model(
        matrix, n_conditions=int(params["n_conditions"]))
    summary_matrix = causal_summary(
        matrix, sample_ids, condition_model, window=int(params["window"]))
    mu = summary_matrix.mean(axis=0)
    sd = summary_matrix.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    z = (summary_matrix - mu) / sd
    parent_prediction = round4.mlp_predict_from_arrays(parent_arrays, matrix)
    residual = target - parent_prediction
    branch = init_branch(z.shape[1], int(params["hidden"]),
                         int(params["init_seed"]), inherited=inherited_branch)
    zero_raw = branch_raw(branch, z[: min(1024, len(z))])
    init_equivalence = float(np.max(np.abs(zero_raw))) if len(zero_raw) else 0.0
    branch, log = adam_train_branch(branch, z, residual, params, seed)
    payload = {
        "kind": np.asarray([KIND]),
        "params_json": np.asarray([json.dumps(dict(params), ensure_ascii=False,
                                              sort_keys=True)]),
        "clip_cycles": np.asarray([float(params["clip_cycles"])]),
        "branch_mu": mu,
        "branch_sd": sd,
        **{"branch_" + name: branch[name] for name in BRANCH_NAMES},
        "branch_param_count": np.asarray([branch_parameter_count(branch)],
                                         dtype=np.int64),
    }
    payload.update({name: np.asarray(value, dtype=np.float64)
                    for name, value in condition_model.items()})
    payload.update({name: np.asarray(parent_arrays[name], dtype=np.float64)
                    for name in ("w1", "b1", "w2", "b2", "mean", "scale",
                                 "target_mean", "target_scale")})
    init_payload = dict(payload)
    init_payload.update({
        "branch_w_out": np.zeros_like(branch["w_out"]),
        "branch_b_out": np.zeros_like(branch["b_out"]),
        "branch_w_skip": np.zeros_like(branch["w_skip"]),
        "branch_b_skip": np.zeros_like(branch["b_skip"]),
    })
    train_raw = branch_raw(branch, z)
    correction = np.clip(train_raw[:, 0], -float(params["clip_cycles"]),
                         float(params["clip_cycles"]))
    fit_summary = {
        "kind": KIND,
        "preset_id": PRESET,
        "n_fit_samples": int(len(matrix)),
        "params": dict(params),
        "branch_parameter_count": branch_parameter_count(branch),
        "train_steps": int(log["steps"]),
        "train_epochs_seen": int(log["epochs"]),
        "loss_first": log["loss_first"],
        "loss_last": log["loss_last"],
        "loss_min": log["loss_min"],
        "init_branch_max_abs_raw": init_equivalence,
        "parent_train_rmse": float(np.sqrt(np.mean((parent_prediction - target) ** 2))),
        "candidate_train_rmse": float(np.sqrt(np.mean(
            (np.maximum(0.0, parent_prediction + correction) - target) ** 2))),
        "correction_std": float(np.std(correction)),
        "correction_abs_p95": float(np.quantile(np.abs(correction), 0.95)),
        "correction_clip_fraction": float(np.mean(
            np.abs(train_raw[:, 0]) > float(params["clip_cycles"]))),
        "n_conditions": int(np.asarray(
            payload["cond_n_clusters"]).reshape(-1)[0]),
        "fit_wall_seconds": time.perf_counter() - started,
        "fit_cpu_seconds": time.process_time() - cpu,
    }
    return payload, init_payload, fit_summary


def predict_from_payload(payload, features, sample_ids):
    matrix = _as_features(features)
    params = json.loads(str(np.asarray(payload["params_json"]).reshape(-1)[0]))
    summary_matrix = causal_summary(
        matrix, sample_ids, payload, window=int(params["window"]))
    z = (summary_matrix - np.asarray(payload["branch_mu"])) / np.asarray(
        payload["branch_sd"])
    branch = {name: np.asarray(payload["branch_" + name], dtype=np.float64)
              for name in BRANCH_NAMES}
    raw = branch_raw(branch, z)[:, 0]
    clip = float(np.asarray(payload["clip_cycles"]).reshape(-1)[0])
    correction = np.clip(raw, -clip, clip)
    parent = round4.mlp_predict_from_arrays(payload, matrix)
    values = np.maximum(0.0, parent + correction)
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite mechanism prediction")
    return values


# ---------------------------------------------------------------------------
# stream hooks (custom trainer / predictor)
# ---------------------------------------------------------------------------


def train_candidate(driver, *, base, fit_samples, preset, out_dir,
                    candidate_id, round_index):
    if not fit_samples:
        raise ValueError("mechanism candidate has no released fit samples")
    params = resolved_params(preset)
    features = np.asarray([[float(value) for value in sample.features]
                           for sample in fit_samples], dtype=np.float64)
    labels = np.asarray([float(sample.label) for sample in fit_samples],
                        dtype=np.float64)
    sample_ids = [str(sample.sample_id) for sample in fit_samples]
    parent = parent_arrays_from_artifact(base.artifact_path)
    payload, init_payload, fit_summary = fit_branch(
        features=features, labels=labels, sample_ids=sample_ids,
        parent_arrays=parent["arrays"], params=params,
        seed=int(params["train_seed"]) + int(round_index),
        inherited_branch=parent["branch"])
    payload.update({name: parent["arrays"][name] for name in
                    ("w1", "b1", "w2", "b2", "mean", "scale",
                     "target_mean", "target_scale")})
    fit_summary.update({
        "candidate_steps": int(fit_summary["train_steps"]),
        "parent_sha256": parent["sha256"],
        "parent_format": parent["format"],
        "parent_steps": parent["steps"],
        "parent_epochs": parent["epochs"],
        "fit_event_ids": sorted({str(sample.source_event_id)
                                 for sample in fit_samples}),
        "init_equivalence_on_fit_data": True,
        "evidence_class": "A_SIMULATED",
    })
    manifest = {
        "schema": SCHEMA,
        "module": MODULE,
        "kind": KIND,
        "preset": dict(preset),
        "params": dict(params),
        "fit_summary": fit_summary,
        "parent_sha256": parent["sha256"],
        "parent_format": parent["format"],
        "parent_steps": parent["steps"],
        "evidence_class": "A_SIMULATED",
        "init_parent_equivalence": (
            "zero-initialised output projection and skip: candidate == parent "
            "before the first gradient step"),
    }
    payload["manifest_json"] = np.asarray([json.dumps(
        manifest, ensure_ascii=False, sort_keys=True)])
    work = Path(out_dir) / candidate_id
    artifact_path = work / "model" / "candidate.npz"
    artifact_sha = round4.save_artifact(artifact_path, payload)
    meta = {
        "custom_predictor_module": MODULE,
        "kind": KIND,
        "schema": SCHEMA,
        "preset_id": preset.get("preset_id"),
        "params": params,
        "steps": int(fit_summary["candidate_steps"]),
        "epochs": 0,
        "branch_parameter_count": int(fit_summary["branch_parameter_count"]),
        "parent_sha256": parent["sha256"],
    }
    digests = {
        "parent_sha256": parent["sha256"],
        "trainer": MODULE + ".zeroinit_causal_branch",
        "kind": KIND,
        "artifact_format": SCHEMA,
        "branch_parameter_count": int(fit_summary["branch_parameter_count"]),
        "branch_steps": int(fit_summary["candidate_steps"]),
    }
    return CandidateArtifact(
        candidate_id=candidate_id, artifact_path=str(artifact_path),
        sha256=artifact_sha, steps=int(fit_summary["candidate_steps"]),
        digests=digests, fit_summary=fit_summary, meta=meta)


def predict(driver, *, model, features, sample_ids, scratch_dir):
    path = Path(model.artifact_path)
    if not path.is_file():
        raise ValueError("candidate artifact is missing: {}".format(path))
    actual = _sha256_file(path)
    if normalize_digest(str(model.sha256)) != actual:
        raise ValueError("candidate artifact sha256 mismatch")
    payload = round4.load_artifact(path)
    kind = str(np.asarray(payload["kind"]).reshape(-1)[0])
    if kind != KIND:
        raise ValueError("unexpected candidate kind: {}".format(kind))
    values = predict_from_payload(payload, features, sample_ids)
    return ArmPrediction(task_type="regression",
                         values=[float(value) for value in values],
                         unit=str(driver.unit_label),
                         extra={"rows": int(len(values)),
                                "sample_ids": [str(item) for item in sample_ids],
                                "artifact_sha256": actual,
                                "kind": KIND})


# ---------------------------------------------------------------------------
# offline causal grouped screen
# ---------------------------------------------------------------------------


def _extended_stats(error):
    error = np.asarray(error, dtype=np.float64)
    positive = error[error > 0]
    negative = error[error < 0]
    upper = np.maximum(error, 0.0)
    lower = np.maximum(-error, 0.0)
    return {
        "n": int(len(error)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_count": int(len(positive)),
        "positive_p95": float(np.quantile(positive, 0.95)) if len(positive) else 0.0,
        "positive_p99": float(np.quantile(positive, 0.99)) if len(positive) else 0.0,
        "positive_part_p95": float(np.quantile(upper, 0.95)),
        "underestimate_rate": float(np.mean(error < 0)),
        "negative_count": int(len(negative)),
        "negative_p95": float(np.quantile(-negative, 0.95)) if len(negative) else 0.0,
        "negative_part_p95": float(np.quantile(lower, 0.95)),
        "max_abs_error": float(np.max(np.abs(error))),
    }


def _masks(groups):
    import re

    subset = np.asarray([group.split("_")[0].upper() for group in groups])
    number = np.asarray([int(re.search(r"(\d+)$", group)[1]) for group in groups])
    dev = subset != "FD003"
    fit = ((subset == "FD002") & (number <= 182)) | \
          ((subset == "FD004") & (number <= 174))
    visible = ((subset == "FD002") & (number <= 221)) | \
              ((subset == "FD004") & (number <= 211))
    masks = {"pooled_dev": dev, "official_fit": fit,
             "official_validation": visible & ~fit,
             "outside_official_dev": dev & ~visible}
    masks.update({name: subset == name for name in np.unique(subset)})
    last = np.r_[groups[1:] != groups[:-1], True]
    masks["dev_endpoints"] = dev & last
    return masks, dev


def evaluate_r11(ids, y, e0, predictions, events):
    groups = r9.group_ids(ids)
    masks, dev = _masks(groups)
    units = np.asarray(groups)
    report = {}
    for name, prediction in predictions.items():
        error = np.asarray(prediction, dtype=np.float64) - np.asarray(y)
        metrics = {key: _extended_stats(error[mask])
                   for key, mask in masks.items()}
        metrics["event"] = {}
        for event, index, role, _ in events:
            row = _extended_stats(error[index])
            row["relative_e0"] = float(
                row["rmse"] / _extended_stats(
                    (np.asarray(e0) - np.asarray(y))[index])["rmse"] - 1.0)
            # worst single-unit rmse inside the event
            units_in_event = units[index]
            worst = None
            for unit in np.unique(units_in_event):
                unit_error = error[index][units_in_event == unit]
                value = float(np.sqrt(np.mean(unit_error ** 2)))
                worst = value if worst is None else max(worst, value)
            row["worst_unit_rmse"] = worst
            metrics["event"][event] = row
        metrics["worst_relative_e0"] = max(
            metrics["event"], key=lambda key: metrics["event"][key]["relative_e0"])
        report[name] = metrics
    return report


def _check_screen(control, candidate, init_equivalence, cost):
    pooled_gain = (control["pooled_dev"]["rmse"]
                   - candidate["pooled_dev"]["rmse"])
    checks = {
        "pooled_gain_ge_0.5": {
            "ok": bool(pooled_gain >= 0.5),
            "value": float(pooled_gain),
            "detail": "control - candidate pooled_dev rmse (cycles)"},
        "outside_official_same_direction": {
            "ok": bool(candidate["outside_official_dev"]["rmse"]
                       < control["outside_official_dev"]["rmse"]),
            "value": {"control": control["outside_official_dev"]["rmse"],
                      "candidate": candidate["outside_official_dev"]["rmse"]}},
        "fd003_guard": {
            "ok": bool(all(candidate["FD003"][key] <= control["FD003"][key]
                           for key in ("rmse", "overestimate_rate",
                                       "positive_p95", "positive_part_p95"))),
            "value": {key: {"control": control["FD003"][key],
                            "candidate": candidate["FD003"][key]}
                      for key in ("rmse", "overestimate_rate", "positive_p95",
                                  "positive_part_p95")}},
        "worst_event_guard": {
            "ok": bool(
                candidate["event"][candidate["worst_relative_e0"]]["relative_e0"]
                <= control["event"][control["worst_relative_e0"]]["relative_e0"]),
            "value": {
                "control": control["event"][control["worst_relative_e0"]],
                "candidate": candidate["event"][candidate["worst_relative_e0"]]}},
        "dev_endpoint_guard": {
            "ok": bool(candidate["dev_endpoints"]["rmse"]
                       <= control["dev_endpoints"]["rmse"]),
            "value": {"control": control["dev_endpoints"]["rmse"],
                      "candidate": candidate["dev_endpoints"]["rmse"]}},
        "init_equivalence": {
            "ok": bool(init_equivalence <= 1e-9),
            "value": float(init_equivalence)},
        "cost_guard": {
            "ok": bool(cost["branch_parameter_count"] <= 2048
                       and cost["total_train_steps"] <= 3 * 600
                       and cost["peak_rss_mib"] <= 2048),
            "value": cost},
    }
    return {"checks": checks, "all_pass": all(item["ok"] for item in checks.values()),
            "pooled_gain_cycles": float(pooled_gain)}


def screen(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = read_json(PROTOCOL)
    if protocol.get("status") != "PREREGISTERED_BEFORE_RUNS":
        raise RuntimeError("mechanism protocol is not pre-registered")
    started, cpu = time.perf_counter(), time.process_time()
    ids, x, y, e0, incumbent, events = r9.read_frozen(REF)
    groups = r9.group_ids(ids)
    dev = ~np.char.startswith(groups, "fd003")
    init = read_json(REF / "work/init_fit.json")["init_fit"]
    init_ids = np.asarray([row["sample_id"] for row in init])
    init_x = np.asarray([row["features"] for row in init], dtype=np.float64)
    init_y = np.asarray([row["label"] for row in init], dtype=np.float64)
    parent_path = REF / "arms/E0/checkpoint.npz"
    parent = parent_arrays_from_artifact(parent_path)
    if parent["format"] != "official_checkpoint.npz":
        raise RuntimeError("control E0 parent is not an official checkpoint")
    outer = r9.split_groups(groups, 3, SCREEN_SEED)
    candidate = incumbent.copy()
    fold_records = []
    init_equivalence = 0.0
    artifacts = out / "artifacts"
    artifacts.mkdir(parents=True)
    for fold, part in enumerate(outer):
        train = dev & ~part
        test = part
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("fold leakage")
        fit_features = np.concatenate((init_x, x[train]))
        fit_labels = np.concatenate((init_y, y[train]))
        fit_ids = np.concatenate((init_ids, ids[train]))
        params = resolved_params({"preset_id": PRESET, "params": {}})
        payload, init_payload, fit_summary = fit_branch(
            features=fit_features, labels=fit_labels, sample_ids=fit_ids,
            parent_arrays=parent["arrays"], params=params,
            seed=SCREEN_SEED + fold + 1)
        parent_test = round4.mlp_predict_from_arrays(parent["arrays"], x[test])
        zero_prediction = predict_from_payload(init_payload, x[test], ids[test])
        fold_init_delta = float(np.max(np.abs(zero_prediction - parent_test)))
        init_equivalence = max(init_equivalence, fold_init_delta)
        candidate[test] = predict_from_payload(payload, x[test], ids[test])
        artifact_path = artifacts / "fold{}-candidate.npz".format(fold)
        arrays = dict(payload)
        arrays.update({name: parent["arrays"][name] for name in
                       ("w1", "b1", "w2", "b2", "mean", "scale",
                        "target_mean", "target_scale")})
        arrays["manifest_json"] = np.asarray([json.dumps({
            "schema": SCHEMA, "module": MODULE, "kind": KIND,
            "fold": fold, "preset": {"preset_id": PRESET, "params": params},
            "fit_summary": fit_summary, "parent_sha256": parent["sha256"],
            "parent_format": parent["format"],
            "init_parent_equivalence_zero_delta": fold_init_delta,
            "evidence_class": "A_SIMULATED",
        }, ensure_ascii=False, sort_keys=True)])
        artifact_sha = round4.save_artifact(artifact_path, arrays)
        fold_records.append({
            "outer": fold,
            "train_devices": sorted(set(groups[train])),
            "test_devices": sorted(set(groups[test])),
            "fit_summary": fit_summary,
            "init_equivalence_max_abs_delta": fold_init_delta,
            "artifact_path": str(artifact_path),
            "artifact_sha256": artifact_sha,
            "test_correction_abs_p95": float(np.quantile(np.abs(
                candidate[test] - parent_test), 0.95)),
            "parent_test_rmse": float(np.sqrt(np.mean((parent_test - y[test]) ** 2))),
            "candidate_test_rmse": float(np.sqrt(np.mean(
                (candidate[test] - y[test]) ** 2))),
            "control_test_rmse": float(np.sqrt(np.mean(
                (incumbent[test] - y[test]) ** 2))),
        })
    predictions = {"control": incumbent, "candidate": candidate,
                   "parent": e0}
    metrics = evaluate_r11(ids, y, e0, predictions, events)
    control = metrics["control"]
    cand = metrics["candidate"]
    if abs(control["pooled_dev"]["rmse"] - CONTROL_POOLED) > 1e-6:
        raise RuntimeError("control pooled rmse no longer matches the frozen "
                           "engine-control reference")
    cost = {
        "branch_parameter_count": int(
            fold_records[0]["fit_summary"]["branch_parameter_count"]),
        "total_train_steps": int(sum(row["fit_summary"]["train_steps"]
                                     for row in fold_records)),
        "fit_wall_seconds": float(sum(row["fit_summary"]["fit_wall_seconds"]
                                      for row in fold_records)),
        "fit_cpu_seconds": float(sum(row["fit_summary"]["fit_cpu_seconds"]
                                     for row in fold_records)),
        "peak_rss_mib": float(_peak_rss_mib()),
        "control_increment_steps": 0,
    }
    checks = _check_screen(control, cand, init_equivalence, cost)
    np.savez_compressed(out / "predictions.npz", ids=ids, truth=y, e0=e0,
                        control=incumbent, candidate=candidate)
    # Failure localisation: per-event and per-subset deltas against control.
    localization = {
        "per_event": {
            event: {
                "control_rmse": control["event"][event]["rmse"],
                "candidate_rmse": cand["event"][event]["rmse"],
                "delta_cycles": cand["event"][event]["rmse"]
                - control["event"][event]["rmse"],
                "control_relative_e0": control["event"][event]["relative_e0"],
                "candidate_relative_e0": cand["event"][event]["relative_e0"],
                "control_overestimate_rate": control["event"][event]["overestimate_rate"],
                "candidate_overestimate_rate": cand["event"][event]["overestimate_rate"],
                "control_worst_unit_rmse": control["event"][event]["worst_unit_rmse"],
                "candidate_worst_unit_rmse": cand["event"][event]["worst_unit_rmse"],
            }
            for event, _, _, _ in events},
        "per_subset": {
            key: {"control_rmse": control[key]["rmse"],
                  "candidate_rmse": cand[key]["rmse"],
                  "delta_cycles": cand[key]["rmse"] - control[key]["rmse"]}
            for key in ("FD002", "FD004", "FD003", "outside_official_dev",
                        "official_fit", "official_validation", "dev_endpoints")},
    }
    result = {
        "schema": "zxe-r11-engine-mechanism-screen/1.0",
        "scope": "A_SIMULATED / offline causal grouped screen (R9/R10 partitions)",
        "protocol": {"path": str(PROTOCOL), "sha256": _sha256_file(PROTOCOL),
                     "status": protocol.get("status")},
        "mechanism": {"kind": KIND, "preset_id": PRESET,
                      "parent": {"path": str(parent_path),
                                 "sha256": parent["sha256"],
                                 "format": parent["format"]},
                      "params": resolved_params({"preset_id": PRESET}),
                      "branch_parameter_count": cost["branch_parameter_count"]},
        "folds": fold_records,
        "metrics": metrics,
        "checks": checks,
        "localization": localization,
        "cost": cost,
        "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_mib": _peak_rss_mib(),
        "prediction_sha256": _sha256_file(out / "predictions.npz"),
        "code_sha256": _sha256_file(Path(__file__)),
        "events": {event: digest for event, _, _, digest in events},
        "evidence_class": "A_SIMULATED",
        "note": ("no test/RUL files opened; FD003 only scored; fold partitions "
                 "identical to R9/R10; control = frozen engine-control E2"),
    }
    write_json(out / "result.json", result)
    print(json.dumps({
        "screen": str(out),
        "all_pass": checks["all_pass"],
        "pooled_gain_cycles": checks["pooled_gain_cycles"],
        "control_pooled": control["pooled_dev"]["rmse"],
        "candidate_pooled": cand["pooled_dev"]["rmse"],
        "control_fd003": control["FD003"]["rmse"],
        "candidate_fd003": cand["FD003"]["rmse"],
        "checks": {key: value["ok"] for key, value in checks["checks"].items()},
        "cost": cost,
    }, ensure_ascii=True, indent=2))
    return result


# ---------------------------------------------------------------------------
# online arm: same mechanism inside the real engine live stream
# ---------------------------------------------------------------------------


def _online_config():
    base = read_json(R1_CONFIG)
    config = copy.deepcopy(base)
    config["config_id"] = "engine-stream-r11-mechanism-online"
    config["description"] = (
        "Round-eleven engine mechanism online arm: zero-init causal temporal "
        "branch on the frozen official MLP parent, trained by real Adam gradient "
        "updates inside the live stream continuation path; frozen r1 gate/"
        "trigger/monitoring/rollback copied unchanged.")
    config["evidence_scope"] = "ENGINE_GROUP_ARRIVAL_STREAM/R11_MECHANISM_ONLINE"
    config["budget"] = {"max_total_candidates": 2, "max_promotions": 1,
                        "max_rollbacks": 1, "max_qwen_calls": 0,
                        "max_qwen_tokens": 0}
    config["fit_rule"]["presets"] = [{
        "preset_id": PRESET,
        "kind": KIND,
        "custom_trainer_module": MODULE,
        "description": ("Official MLP parent (frozen) + zero-init condition-aware "
                        "30-cycle causal branch; real Adam updates; +/-10 cycles "
                        "bounded correction"),
        "params": {"window": 30, "n_conditions": 6, "hidden": 8,
                   "steps": 300, "batch_size": 256, "learning_rate": 0.005,
                   "weight_decay": 0.001, "clip_cycles": 10.0,
                   "gradient_clip": 5.0, "init_seed": 11, "train_seed": 191},
    }]
    # Causal window construction needs contiguous whole-engine trajectories: the
    # r1 hash-ranked cap of 60000 rows would fragment units. The frozen R8
    # engine-control config already uses 130000 for the same reason; this is a
    # data-plumbing compatibility value, not a mechanism/threshold tuning.
    config["fit_rule"]["max_samples"] = 130000
    config["fit_rule"]["sample_policy"] = (
        "whole-engine trajectories from init_fit + released events; window "
        "construction requires contiguous per-unit cycles (130000 cap)")
    config["decision"]["menu_presets"] = [PRESET]
    config["round6"] = {"trigger_on_cohort_change": True}
    return config


def online(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = read_json(PROTOCOL)
    if protocol.get("status") != "PREREGISTERED_BEFORE_RUNS":
        raise RuntimeError("mechanism protocol is not pre-registered")
    config = _online_config()
    config_path = out / "config.json"
    write_json(config_path, config)
    from run_round6 import ShiftEngineDriver  # noqa: E402

    started, cpu = time.perf_counter(), time.process_time()
    driver = ShiftEngineDriver(config=config,
                               baseline_root=Path(os.environ["BASELINE_ROOT"]))
    run_dir = out / "runs" / "engine-stream-r11-mechanism-online"
    result = __import__(
        "zhixun_engine.harness.live_runner", fromlist=["run_live_stream"]
    ).run_live_stream(
        config_path=config_path, config=config,
        data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
        baseline_root=Path(os.environ["BASELINE_ROOT"]),
        out_root=out / "runs", experiment_id=run_dir.name,
        operator="engine-lineage", driver=driver)
    per_event = [{"event_id": row["event_id"], "role": row.get("role"),
                  "decision": row.get("decision"),
                  "reason_code": row.get("reason_code"),
                  "E0_primary": row.get("E0_primary"),
                  "E2_primary": row.get("E2_primary"),
                  "E2_model_sha256": row.get("E2_model_sha256"),
                  "candidate_id": row.get("candidate_id"),
                  "candidate_metrics": {
                      key: (row.get("candidate_metrics") or {}).get(key)
                      for key in ("rmse", "mae", "overestimate_rate",
                                  "positive_error_p95")},
                  "E0_display": (row.get("static_display") or {}).get("primary"),
                  "E2_display": (row.get("E2_display") or {}).get("primary")}
                 for row in result.get("per_event") or []]
    gates = []
    for block in result.get("independent_gates") or []:
        gates.append({"event_id": block.get("event_id"),
                      "candidate_id": block.get("candidate_id"),
                      "decision": (block.get("verdict") or {}).get("decision"),
                      "reason_code": (block.get("verdict") or {}).get("reason_code"),
                      "detail": (block.get("verdict") or {}).get("detail")})
    candidates = {}
    for candidate_id, record in (result.get("candidates") or {}).items():
        artifact_path = record.get("artifact_path")
        candidates[candidate_id] = {
            "artifact_path": artifact_path,
            "artifact_sha256": _sha256_file(artifact_path)
            if artifact_path and Path(artifact_path).is_file() else None,
            "recorded_sha256": normalize_digest(record.get("sha256") or ""),
            "steps": record.get("steps"),
            "digests": record.get("digests"),
            "fit_summary": record.get("fit_summary"),
            "gate_decision": record.get("gate_decision"),
            "gate_verdict": record.get("gate_verdict"),
            "status": record.get("status"),
            "trained_after_event": record.get("trained_after_event"),
            "effective_event_id": record.get("effective_event_id"),
            "error": record.get("error"),
        }
    failed_candidates = [path.name for path in
                         (run_dir / "candidates").glob("*-failed.json")]
    evidence = {
        "schema": "zxe-r11-engine-mechanism-online/1.0",
        "scope": "A_SIMULATED / real engine live stream (official worker + real gate)",
        "protocol": {"path": str(PROTOCOL), "sha256": _sha256_file(PROTOCOL)},
        "config": {"path": str(config_path), "sha256": _sha256_file(config_path),
                   "config_id": config["config_id"]},
        "run_dir": str(run_dir),
        "run_status": result.get("status"),
        "evidence_class": result.get("evidence_class"),
        "semantic_digest": result.get("semantic_digest"),
        "candidates": candidates,
        "failed_candidates": failed_candidates,
        "per_event": per_event,
        "independent_gates": gates,
        "promotions": result.get("promotions") or [],
        "rollbacks": result.get("rollbacks") or [],
        "verdict": result.get("verdict"),
        "aggregation": result.get("aggregation"),
        "resources": result.get("resources"),
        "checks_summary": result.get("checks_summary"),
        "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_mib": _peak_rss_mib(),
        "note": ("the real frozen gate is reported as-is; this run is evidence that "
                 "the mechanism is genuinely trained/predicted inside the live "
                 "stream continuation path"),
    }
    write_json(out / "evidence.json", evidence)
    print(json.dumps({
        "online": str(out),
        "run_dir": str(run_dir),
        "status": result.get("status"),
        "candidates": sorted(candidates),
        "promotions": [item.get("candidate_id") for item in
                       (result.get("promotions") or [])],
        "independent_gates": gates,
        "checks": result.get("checks_summary"),
        "resources": result.get("resources"),
    }, ensure_ascii=True, indent=2))
    return evidence


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    screen_parser = sub.add_parser("screen")
    screen_parser.add_argument("--out", type=Path, default=OUT / "screen")
    online_parser = sub.add_parser("online")
    online_parser.add_argument("--out", type=Path, default=OUT / "online")
    args = parser.parse_args(argv)
    if args.command == "screen":
        if args.out.exists():
            raise FileExistsError(args.out)
        screen(args.out)
        return 0
    if args.command == "online":
        if args.out.exists():
            raise FileExistsError(args.out)
        online(args.out)
        return 0
    raise SystemExit("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
