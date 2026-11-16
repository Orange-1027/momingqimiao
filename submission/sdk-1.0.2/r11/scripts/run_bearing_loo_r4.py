#!/usr/bin/env python
"""Whole-bearing leave-one-out (LOO) candidate screening for B-RUL (round 4, task-3).

Pre-registered configuration: ``configs/experiments/bearing_loo_r4.json``.  The script
first writes ``pre_registration.json`` (config sha, folds, candidates, thresholds, data
roles) and only then starts training/prediction.  The configuration is not modified
during the run.

Design
------
- Primary evidence: the 9 whole bearings of the official ``public/train.jsonl``.
  For each fold: train = the other 8 whole bearings (complete trajectories),
  evaluate = the held-out whole bearing.  Covers 35Hz12kN / 37.5Hz11kN / 40Hz10kN.
- Independent confirmation: official ``public/validation.jsonl`` (1_4/2_4/3_4).
  Candidates are trained on all 9 LOO bearings and evaluated there.
- Stream-fit transfer check (secondary): train on init_fit(1_1,1_2) + dev-01(2_1)
  = 775 rows, the same fit set as the first stream candidate, and evaluate on 6 whole
  bearings that did not participate in fitting (1_3/2_2/2_3/3_1/3_2/3_3).  This maps
  the LOO conclusion onto the stream training budget (different number of steps).
- Data boundary: Bearing1_5 audit only, Bearing2_5 gate only, Bearing3_5 locked.
  This script reads no raw CSV and never constructs a locked-bearing path.
- Candidates: control (official checkpoint as is), full-layer continuation lr/epoch
  grid, condition-balance / replay weighting (per-device cap then continuation),
  head-only (output layer only, official checkpoint format), residual correction
  (affine output scale = metadata loadable; Ridge feature residual = offline only).

Every reported metric comes from artifacts written by this run (worker-sealed
predictions plus local metrics); nothing is typed in by hand.  Official model
execution happens inside the official worker (.venv-d01, numpy 1.26.4); the main
environment only aggregates results and runs head-only/Ridge, which is explicitly
labelled as a non-official offline training path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.bearing import training as bt  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    normalize_digest,
    sha256_file,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments" / "bearing_loo_r4.json"
TASK_KEY = "B"
EVIDENCE_CLASS = "A_SIMULATED"
LOCKED_BEARING = bt.LOCKED_BEARING
CONDITION_BY_PREFIX = {
    "Bearing1": "35Hz12kN",
    "Bearing2": "37.5Hz11kN",
    "Bearing3": "40Hz10kN",
}
MIMIC_FIT_UNITS = ["Bearing1_1", "Bearing1_2", "Bearing2_1"]
MIMIC_EVAL_UNITS = [
    "Bearing1_3",
    "Bearing2_2",
    "Bearing2_3",
    "Bearing3_1",
    "Bearing3_2",
    "Bearing3_3",
]
T3_REFERENCE = {
    "control_init_valid_rmse": 681.1598326043112,
    "continuation_lr3e-4_e1_init_valid_rmse": 651.6266612496216,
    "continuation_lr1e-3_e1_init_valid_rmse": 664.6490427480561,
}


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(prefix: str = "bearing-loo-r4") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(prefix, stamp, os.urandom(3).hex())


def write_json(path: Path, payload: Any) -> None:
    bt.write_json(path, payload)


def write_jsonl(path: Path, rows: Sequence[Any]) -> int:
    bt.write_jsonl(path, rows)
    return len(rows)


def read_jsonl(path: Path) -> List[Any]:
    return bt.read_jsonl(path)


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def bearing_condition(bearing: str) -> str:
    for prefix, condition in CONDITION_BY_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise ValueError("unknown bearing {}".format(bearing))


def group_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["meta"]["bearing"]), []).append(row)
    return groups


def flatten_inputs(row: Dict[str, Any], feature_paths: Sequence[str]) -> List[float]:
    from zhixun_engine.tasks.regression_stream_source import flatten_feature_paths

    return [
        float(value) for value in flatten_feature_paths(row["inputs"], feature_paths)
    ]


def feature_matrix(
    rows: Sequence[Dict[str, Any]], feature_paths: Sequence[str]
) -> np.ndarray:
    return np.asarray(
        [flatten_inputs(row, feature_paths) for row in rows], dtype=np.float64
    )


def truth_values(rows: Sequence[Dict[str, Any]]) -> List[float]:
    return [float(row["answer"]) for row in rows]


def metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    return bt.regression_metrics(predictions, truths)


def relative(candidate: float, reference: float) -> Optional[float]:
    if reference == 0:
        return None
    return (float(candidate) - float(reference)) / float(reference)


def compact_metrics(prediction: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rmse": float(prediction["rmse"]),
        "mae": float(prediction["mae"]),
        "mean_error": float(prediction["mean_error"]),
        "overestimate_rate": float(prediction["overestimate_rate"]),
        "positive_error_p95": float(prediction["positive_error_p95"]),
        "n_samples": int(prediction["n_samples"]),
    }


def delta_row(
    candidate: Dict[str, Any], reference: Dict[str, Any], *, group: str = ""
) -> Dict[str, Any]:
    p95_rel = None
    if float(reference["positive_error_p95"]) != 0.0:
        p95_rel = (
            float(candidate["positive_error_p95"])
            - float(reference["positive_error_p95"])
        ) / float(reference["positive_error_p95"])
    return {
        "group": group,
        "n_samples": int(candidate["n_samples"]),
        "reference": reference,
        "candidate": candidate,
        "delta": {
            "rmse": float(candidate["rmse"]) - float(reference["rmse"]),
            "rmse_relative": relative(candidate["rmse"], reference["rmse"]),
            "mae": float(candidate["mae"]) - float(reference["mae"]),
            "mean_error": float(candidate["mean_error"])
            - float(reference["mean_error"]),
            "overestimate_rate_pp": 100.0
            * (
                float(candidate["overestimate_rate"])
                - float(reference["overestimate_rate"])
            ),
            "positive_error_p95": float(candidate["positive_error_p95"])
            - float(reference["positive_error_p95"]),
            "positive_error_p95_relative": p95_rel,
        },
    }


def _cap_rows(
    rows: Sequence[Dict[str, Any]], per_unit_cap: int
) -> List[Dict[str, Any]]:
    """Deterministic per-device cap: keep the first N rows by sha256(sample id)."""

    kept: List[Dict[str, Any]] = []
    grouped = group_rows(rows)
    for bearing in sorted(grouped):

        def rank(row: Dict[str, Any]) -> str:
            return hashlib.sha256(
                "bearing-loo-cap:{}".format(row["id"]).encode("utf-8")
            ).hexdigest()

        kept.extend(sorted(grouped[bearing], key=rank)[: int(per_unit_cap)])
    return kept


# ---------------------------------------------------------------------------
# Official worker wrapper
# ---------------------------------------------------------------------------


class WorkerRunner:
    """Run official .venv-d01 worker train/predict jobs, recording cost."""

    def __init__(self, worker_python: Path, facts: Dict[str, Any]):
        self.worker_python = Path(worker_python)
        self.facts = facts
        self.train_runs = 0
        self.predict_runs = 0
        self.train_seconds = 0.0
        self.peak_rss_mb: List[float] = []
        self.calls: List[Dict[str, Any]] = []

    def _label_provenance(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "label_provenance_bearing_loo.json"
        write_json(path, dict(bt.LABEL_PROVENANCE))
        return path

    def train(
        self,
        *,
        train_rows: Sequence[Dict[str, Any]],
        train_path: Path,
        train_sha: str,
        valid_rows: Sequence[Dict[str, Any]],
        valid_path: Path,
        valid_sha: str,
        epochs: int,
        learning_rate: float,
        out_dir: Path,
        label: str,
    ) -> Dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        facts = dict(self.facts)
        facts["train"] = {
            "path": str(train_path),
            "sha256": "sha256:" + train_sha,
            "rows": len(train_rows),
        }
        facts["validation"] = {
            "path": str(valid_path),
            "sha256": "sha256:" + valid_sha,
            "rows": len(valid_rows),
        }
        report_path = out_dir / "train_report.json"
        job_path = out_dir / "train_job.json"
        job = bt.build_train_job(
            facts=facts,
            learning_rate=float(learning_rate),
            epochs=int(epochs),
            output=out_dir / "model",
            stage_id="loo-{}".format(label),
            label_provenance_path=self._label_provenance(out_dir),
            report_path=report_path,
        )
        bt.write_json(job_path, job)
        started = time.perf_counter()
        run = bt.run_isolated_worker(
            self.worker_python,
            "train",
            job_path,
            evidence_dir=out_dir,
            label=label,
            timeout=2400.0,
        )
        wall = time.perf_counter() - started
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise RuntimeError("training worker reported failure: {}".format(report))
        inner = report["report"]
        checkpoint = out_dir / "model" / "checkpoint.npz"
        sha = sha256_file(checkpoint)
        if sha != report.get("checkpoint_sha256"):
            raise RuntimeError("candidate checkpoint digest mismatch")
        self.train_runs += 1
        self.train_seconds += float(report.get("training_seconds") or 0.0)
        if run.get("peak_rss_mb_psutil"):
            self.peak_rss_mb.append(float(run["peak_rss_mb_psutil"]))
        record = {
            "kind": "train",
            "label": label,
            "final_steps": int(inner["final_steps"]),
            "final_epochs": int(inner["final_epochs"]),
            "train_rows": len(train_rows),
            "training_seconds": float(report.get("training_seconds") or 0.0),
            "worker_wall_seconds": float(wall),
            "worker_peak_rss_mb": run.get("peak_rss_mb_psutil"),
            "checkpoint_sha256": sha,
        }
        self.calls.append(record)
        return {
            "checkpoint": checkpoint,
            "checkpoint_sha256": sha,
            "final_steps": record["final_steps"],
            "final_epochs": record["final_epochs"],
            "train_rows": len(train_rows),
            "training_seconds": record["training_seconds"],
        }

    def predict(
        self,
        *,
        rows: Sequence[Dict[str, Any]],
        checkpoint_path: Path,
        checkpoint_sha256: str,
        steps: int,
        epochs: int,
        out_dir: Path,
        label: str,
    ) -> List[float]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        requests = out_dir / "requests.jsonl"
        write_jsonl(
            requests,
            [{"task": "regression", "inputs": row["inputs"]} for row in rows],
        )
        predictions_out = out_dir / "predictions.raw.jsonl"
        report_path = out_dir / "predict_report.json"
        job_path = out_dir / "predict_job.json"
        job = bt.build_predict_job(
            facts=self.facts,
            checkpoint_path=Path(checkpoint_path),
            checkpoint_sha256=checkpoint_sha256,
            requests_path=requests,
            predictions_out=predictions_out,
            report_path=report_path,
            request_rows=len(rows),
            steps=int(steps),
            epochs=int(epochs),
            label="loo-{}".format(label),
        )
        bt.write_json(job_path, job)
        started = time.perf_counter()
        run = bt.run_isolated_worker(
            self.worker_python,
            "predict",
            job_path,
            evidence_dir=out_dir,
            label=label,
            timeout=1800.0,
        )
        wall = time.perf_counter() - started
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise RuntimeError("predict worker reported failure: {}".format(report))
        raw = read_jsonl(predictions_out)
        if len(raw) != len(rows):
            raise RuntimeError("prediction row count mismatch")
        sealed = bt.seal_predictions([str(row["id"]) for row in rows], raw)
        self.predict_runs += 1
        if run.get("peak_rss_mb_psutil"):
            self.peak_rss_mb.append(float(run["peak_rss_mb_psutil"]))
        self.calls.append(
            {
                "kind": "predict",
                "label": label,
                "rows": len(rows),
                "worker_wall_seconds": float(wall),
                "worker_peak_rss_mb": run.get("peak_rss_mb_psutil"),
            }
        )
        return [float(row["outputs"]["value"]) for row in sealed]


# ---------------------------------------------------------------------------
# Main-environment offline candidates (explicitly labelled non-official)
# ---------------------------------------------------------------------------


def load_packaged_model_class(facts: Dict[str, Any]):
    baseline_dir = str(facts["verified"].baseline_dir)
    if baseline_dir not in sys.path:
        sys.path.insert(0, baseline_dir)
    from baselines.model import Model  # type: ignore

    return Model


def fit_head_only(
    Model: Any,
    *,
    parent_checkpoint: Path,
    features: np.ndarray,
    truths: np.ndarray,
    epochs: int,
    learning_rate: float,
    output: Path,
) -> Dict[str, Any]:
    model = Model.load(parent_checkpoint)
    x = model.normalized(np.asarray(features, dtype=np.float64))
    target = (
        np.asarray(truths, dtype=np.float64) - model.meta["target_mean"]
    ) / model.meta["target_scale"]
    model.meta["learning_rate"] = float(learning_rate)
    batch_size = int(model.meta["batch_size"])
    losses: List[float] = []
    for _ in range(int(epochs)):
        rng = np.random.default_rng(
            np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]])
        )
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch, expected = x[indices], target[indices]
            hidden, logits = model.forward(batch)
            error = logits[:, 0] - expected
            loss_sum += float(np.sum(error ** 2))
            delta = (2 * error / len(indices))[:, None]
            grad_w2 = hidden.T @ delta
            grad_b2 = delta.sum(axis=0)
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            grad_w1 = batch.T @ hidden_delta
            grad_b1 = hidden_delta.sum(axis=0)
            norm = math.sqrt(
                sum(
                    float(np.sum(gradient * gradient))
                    for gradient in (grad_w1, grad_b1, grad_w2, grad_b2)
                )
            )
            model.meta["steps"] += 1
            for name, gradient in (("w2", grad_w2), ("b2", grad_b2)):
                gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = 0.9 * model.first[name] + 0.1 * gradient
                model.second[name] = 0.999 * model.second[name] + 0.001 * (
                    gradient ** 2
                )
                first = model.first[name] / (1 - 0.9 ** model.meta["steps"])
                second = model.second[name] / (1 - 0.999 ** model.meta["steps"])
                model.params[name] = model.params[name] - model.meta[
                    "learning_rate"
                ] * (first / (np.sqrt(second) + 1e-8))
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(x))
    model.validate()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return {
        "checkpoint": output,
        "checkpoint_sha256": sha256_file(output),
        "final_steps": int(model.meta["steps"]),
        "final_epochs": int(model.meta["epochs"]),
        "losses": losses,
        "train_rows": int(len(x)),
    }


def build_affine_scaled_checkpoint(
    Model: Any,
    *,
    parent_checkpoint: Path,
    predictions: np.ndarray,
    truths: np.ndarray,
    output: Path,
) -> Dict[str, Any]:
    predictions = np.asarray(predictions, dtype=np.float64)
    truths = np.asarray(truths, dtype=np.float64)
    denominator = float(np.sum(predictions * predictions))
    scale = (
        float(np.sum(predictions * truths) / denominator) if denominator > 0 else 1.0
    )
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0
    model = Model.load(parent_checkpoint)
    base_scale = float(model.meta["target_scale"])
    base_mean = float(model.meta["target_mean"])
    model.meta["target_scale"] = base_scale * scale
    model.meta["target_mean"] = base_mean * scale
    model.validate()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return {
        "checkpoint": output,
        "checkpoint_sha256": sha256_file(output),
        "affine_scale": scale,
        "base_target_mean": base_mean,
        "base_target_scale": base_scale,
    }


def fit_ridge_residual(
    *,
    features: np.ndarray,
    predictions: np.ndarray,
    truths: np.ndarray,
    alpha: float,
) -> Dict[str, Any]:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    residual = np.asarray(truths, dtype=np.float64) - np.asarray(
        predictions, dtype=np.float64
    )
    scaler = StandardScaler().fit(features)
    ridge = Ridge(alpha=float(alpha)).fit(scaler.transform(features), residual)
    return {"scaler": scaler, "ridge": ridge, "alpha": float(alpha)}


def apply_ridge_residual(
    artifact: Dict[str, Any], *, features: np.ndarray, predictions: Sequence[float]
) -> List[float]:
    correction = artifact["ridge"].predict(
        artifact["scaler"].transform(np.asarray(features, dtype=np.float64))
    )
    return [
        max(0.0, float(pred) + float(delta))
        for pred, delta in zip(predictions, correction)
    ]


# ---------------------------------------------------------------------------
# Pure aggregation (also covered by unit tests)
# ---------------------------------------------------------------------------


def aggregate_fold_rows(
    fold_rows: Sequence[Dict[str, Any]], thresholds: Dict[str, Any]
) -> Dict[str, Any]:
    deltas = [float(row["delta"]["rmse_relative"]) for row in fold_rows]
    over_pp = [float(row["delta"]["overestimate_rate_pp"]) for row in fold_rows]
    p95_rel = [
        float(row["delta"]["positive_error_p95_relative"]) for row in fold_rows
    ]
    n_improved = len([value for value in deltas if value <= -0.01])
    condition_consistency: Dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in fold_rows}):
        rows = [row for row in fold_rows if row["condition"] == condition]
        improved = len(
            [row for row in rows if float(row["delta"]["rmse_relative"]) < 0]
        )
        condition_consistency[condition] = {
            "n_folds": len(rows),
            "n_improved": improved,
            "consistent": improved >= 2,
            "mean_rmse_relative": float(
                sum(float(row["delta"]["rmse_relative"]) for row in rows)
                / len(rows)
            ),
        }
    summary = {
        "mean_rmse_relative": float(sum(deltas) / len(deltas)),
        "median_rmse_relative": float(np.median(deltas)),
        "worst_fold_rmse_relative": float(max(deltas)),
        "best_fold_rmse_relative": float(min(deltas)),
        "n_folds": len(fold_rows),
        "n_folds_improved_1pct": n_improved,
        "n_folds_degraded_1pct": len(
            [value for value in deltas if value >= 0.01]
        ),
        "mean_overestimate_rate_delta_pp": float(sum(over_pp) / len(over_pp)),
        "max_fold_overestimate_rate_delta_pp": float(max(over_pp)),
        "max_fold_p95_relative": float(max(p95_rel)),
        "mean_p95_relative": float(sum(p95_rel) / len(p95_rel)),
        "condition_consistency": condition_consistency,
        "condition_consistent_all": all(
            item["consistent"] for item in condition_consistency.values()
        ),
    }
    summary["eligible"] = bool(
        summary["mean_rmse_relative"] <= -thresholds["min_relative_improvement"]
        and summary["worst_fold_rmse_relative"]
        <= thresholds["key_group_rmse_worsen_limit_relative"]
        and summary["mean_overestimate_rate_delta_pp"]
        <= thresholds["overestimate_rate_increase_limit_pp"]
        and summary["max_fold_p95_relative"]
        <= thresholds["positive_error_p95_relative_increase_limit"]
        and n_improved >= thresholds["min_folds_improved_1pct"]
        and summary["condition_consistent_all"]
    )
    summary["eligible_criteria"] = {
        "mean_rmse_relative": {
            "value": summary["mean_rmse_relative"],
            "limit": -thresholds["min_relative_improvement"],
            "pass": summary["mean_rmse_relative"]
            <= -thresholds["min_relative_improvement"],
        },
        "worst_fold_rmse_relative": {
            "value": summary["worst_fold_rmse_relative"],
            "limit": thresholds["key_group_rmse_worsen_limit_relative"],
            "pass": summary["worst_fold_rmse_relative"]
            <= thresholds["key_group_rmse_worsen_limit_relative"],
        },
        "mean_overestimate_rate_delta_pp": {
            "value": summary["mean_overestimate_rate_delta_pp"],
            "limit": thresholds["overestimate_rate_increase_limit_pp"],
            "pass": summary["mean_overestimate_rate_delta_pp"]
            <= thresholds["overestimate_rate_increase_limit_pp"],
        },
        "max_fold_p95_relative": {
            "value": summary["max_fold_p95_relative"],
            "limit": thresholds["positive_error_p95_relative_increase_limit"],
            "pass": summary["max_fold_p95_relative"]
            <= thresholds["positive_error_p95_relative_increase_limit"],
        },
        "n_folds_improved_1pct": {
            "value": n_improved,
            "limit": thresholds["min_folds_improved_1pct"],
            "pass": n_improved >= thresholds["min_folds_improved_1pct"],
        },
        "condition_consistent_all": {
            "value": condition_consistency,
            "pass": summary["condition_consistent_all"],
        },
    }
    return summary


# ---------------------------------------------------------------------------
# LOO evaluator
# ---------------------------------------------------------------------------


class LooEvaluator:
    def __init__(
        self,
        *,
        args: argparse.Namespace,
        config: Dict[str, Any],
        config_sha256: str,
        facts: Dict[str, Any],
        run_dir: Path,
        runner: WorkerRunner,
        train_rows: Sequence[Dict[str, Any]],
        valid_rows: Sequence[Dict[str, Any]],
    ) -> None:
        self.args = args
        self.config = config
        self.config_sha256 = config_sha256
        self.facts = facts
        self.feature_paths = list(facts["feature_paths"])
        self.run_dir = Path(run_dir)
        self.runner = runner
        self.train_rows = list(train_rows)
        self.valid_rows = list(valid_rows)
        self.train_groups = group_rows(train_rows)
        self.valid_groups = group_rows(valid_rows)
        self.folds: List[Dict[str, Any]] = [
            dict(item) for item in config["loo_design"]["folds"]
        ]
        self.all_bearings = [str(fold["unit"]) for fold in self.folds]
        self.control: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}
        self.failed: Dict[str, Any] = {}
        self.checks: Dict[str, bool] = {}
        self.fixed_sets: Dict[str, Any] = {}
        self.inputs_audit: Dict[str, Any] = {
            "public_train_path": str(facts["train"]["path"]),
            "public_validation_path": str(facts["validation"]["path"]),
            "raw_csv_read": False,
            "locked_bearing_path_constructed": False,
            "old_domain_audit_read": False,
            "candidate_gate_raw_read": False,
            "bearings_used": sorted(set(self.all_bearings)),
            "validation_bearings": sorted(self.valid_groups),
        }
        self.started_at = utc_now()
        self.wall_started = time.perf_counter()

    # -- data preparation ----------------------------------------------
    def _prepare_fold_files(self) -> None:
        for fold in self.folds:
            held = str(fold["unit"])
            train_rows: List[Dict[str, Any]] = []
            for bearing in self.all_bearings:
                if bearing == held:
                    continue
                train_rows.extend(self.train_groups[bearing])
            valid_rows = list(self.train_groups[held])
            if len(train_rows) != int(fold["train_rows"]):
                raise RuntimeError(
                    "fold {} train rows {} != pre-registered {}".format(
                        fold["fold_id"], len(train_rows), fold["train_rows"]
                    )
                )
            if len(valid_rows) != int(fold["held_out_rows"]):
                raise RuntimeError(
                    "fold {} held-out rows mismatch".format(fold["fold_id"])
                )
            if held in {str(row["meta"]["bearing"]) for row in train_rows}:
                raise RuntimeError(
                    "fold {} leakage: held-out unit in train".format(fold["fold_id"])
                )
            directory = self.run_dir / "work" / "folds" / fold["fold_id"]
            train_path = directory / "train.jsonl"
            valid_path = directory / "validation.jsonl"
            write_jsonl(train_path, train_rows)
            write_jsonl(valid_path, valid_rows)
            fold["train_path"] = str(train_path)
            fold["validation_path"] = str(valid_path)
            fold["train_sha256"] = sha256_file(train_path)
            fold["validation_sha256"] = sha256_file(valid_path)
            fold["actual_train_rows"] = len(train_rows)

    def _prepare_fixed_sets(self) -> None:
        directory = self.run_dir / "work" / "fixed_sets"
        full_train_path = directory / "init_valid.fit.train.jsonl"
        valid_path = directory / "init_valid.fit.validation.jsonl"
        write_jsonl(full_train_path, self.train_rows)
        write_jsonl(valid_path, self.valid_rows)
        self.fixed_sets["init_valid"] = {
            "train_path": full_train_path,
            "train_sha256": sha256_file(full_train_path),
            "validation_path": valid_path,
            "validation_sha256": sha256_file(valid_path),
        }
        mimic_fit: List[Dict[str, Any]] = []
        for bearing in MIMIC_FIT_UNITS:
            mimic_fit.extend(self.train_groups[bearing])
        mimic_eval: List[Dict[str, Any]] = []
        for bearing in MIMIC_EVAL_UNITS:
            mimic_eval.extend(self.train_groups[bearing])
        mimic_train_path = directory / "stream_mimic.fit.train.jsonl"
        mimic_eval_path = directory / "stream_mimic.eval.jsonl"
        write_jsonl(mimic_train_path, mimic_fit)
        write_jsonl(mimic_eval_path, mimic_eval)
        self.fixed_sets["stream_mimic"] = {
            "train_path": mimic_train_path,
            "train_sha256": sha256_file(mimic_train_path),
            "eval_path": mimic_eval_path,
            "eval_sha256": sha256_file(mimic_eval_path),
            "train_units": list(MIMIC_FIT_UNITS),
            "eval_units": list(MIMIC_EVAL_UNITS),
            "train_rows": len(mimic_fit),
            "eval_rows": len(mimic_eval),
            "eval_groups": group_rows(mimic_eval),
        }

    # -- control -------------------------------------------------------
    def _run_control(self) -> None:
        directory = self.run_dir / "work" / "control"
        checkpoint_path = Path(self.facts["checkpoint"]["path"])
        checkpoint_sha = normalize_digest(self.facts["checkpoint"]["sha256"])
        steps = int(self.facts["steps"])
        epochs = int(self.facts["epochs"])
        train_predictions = self.runner.predict(
            rows=self.train_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha,
            steps=steps,
            epochs=epochs,
            out_dir=directory / "all_train_rows",
            label="control--all-train-rows",
        )
        valid_predictions = self.runner.predict(
            rows=self.valid_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha,
            steps=steps,
            epochs=epochs,
            out_dir=directory / "init_valid",
            label="control--init-valid",
        )
        mimic_eval_rows = list(
            read_jsonl(Path(self.fixed_sets["stream_mimic"]["eval_path"]))
        )
        mimic_predictions = self.runner.predict(
            rows=mimic_eval_rows,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha,
            steps=steps,
            epochs=epochs,
            out_dir=directory / "stream_mimic",
            label="control--stream-mimic",
        )
        self.control["pred_by_id"] = {
            str(row["id"]): float(value)
            for row, value in zip(self.train_rows, train_predictions)
        }
        self.control["valid_pred_by_id"] = {
            str(row["id"]): float(value)
            for row, value in zip(self.valid_rows, valid_predictions)
        }
        self.control["mimic_pred_by_id"] = {
            str(row["id"]): float(value)
            for row, value in zip(mimic_eval_rows, mimic_predictions)
        }
        fold_rows = []
        for fold in self.folds:
            bearing = str(fold["unit"])
            rows = self.train_groups[bearing]
            predictions = [self.control["pred_by_id"][str(row["id"])] for row in rows]
            fold_rows.append(
                {
                    "fold_id": fold["fold_id"],
                    "unit_id": bearing,
                    "condition": fold["condition"],
                    "n_samples": len(rows),
                    **compact_metrics(metrics(predictions, truth_values(rows))),
                }
            )
        self.control["folds"] = fold_rows
        valid_overall = compact_metrics(
            metrics(valid_predictions, truth_values(self.valid_rows))
        )
        valid_groups = []
        for bearing in sorted(self.valid_groups):
            rows = self.valid_groups[bearing]
            predictions = [
                self.control["valid_pred_by_id"][str(row["id"])] for row in rows
            ]
            valid_groups.append(
                {
                    "unit_id": bearing,
                    **compact_metrics(metrics(predictions, truth_values(rows))),
                }
            )
        self.control["init_valid"] = {"overall": valid_overall, "groups": valid_groups}
        mimic_groups = []
        for bearing in MIMIC_EVAL_UNITS:
            rows = self.fixed_sets["stream_mimic"]["eval_groups"][bearing]
            predictions = [
                self.control["mimic_pred_by_id"][str(row["id"])] for row in rows
            ]
            mimic_groups.append(
                {
                    "unit_id": bearing,
                    "condition": bearing_condition(bearing),
                    **compact_metrics(metrics(predictions, truth_values(rows))),
                }
            )
        self.control["stream_mimic"] = {
            "overall": compact_metrics(
                metrics(
                    [
                        self.control["mimic_pred_by_id"][str(row["id"])]
                        for row in mimic_eval_rows
                    ],
                    truth_values(mimic_eval_rows),
                )
            ),
            "groups": mimic_groups,
        }
        rmse = float(valid_overall["rmse"])
        self.checks["control_init_valid_matches_t3"] = (
            abs(rmse - T3_REFERENCE["control_init_valid_rmse"]) < 1e-6
        )
        package_rmse = None
        try:
            package_rmse = float(
                self.facts["training_report"]["validation_after"]["rmse"]
            )
        except Exception:  # noqa: BLE001
            package_rmse = None
        self.control["init_valid"]["t3_reference_rmse"] = T3_REFERENCE[
            "control_init_valid_rmse"
        ]
        self.control["init_valid"]["t3_reference_match"] = self.checks[
            "control_init_valid_matches_t3"
        ]
        self.control["init_valid"]["package_training_report_rmse"] = package_rmse
        self.control["init_valid"]["package_training_report_match"] = (
            package_rmse is not None and abs(rmse - package_rmse) < 1e-6
        )
        write_json(
            self.run_dir / "tables" / "control.json",
            {
                "folds": fold_rows,
                "init_valid": self.control["init_valid"],
                "stream_mimic": self.control["stream_mimic"],
            },
        )

    # -- helpers -------------------------------------------------------
    def _rows_from_path(self, path: Path) -> List[Dict[str, Any]]:
        return list(read_jsonl(path))

    def _control_predictions_for(
        self, rows: Sequence[Dict[str, Any]], *, set_name: str = "train"
    ) -> List[float]:
        key = {
            "train": "pred_by_id",
            "validation": "valid_pred_by_id",
            "mimic": "mimic_pred_by_id",
        }[set_name]
        return [self.control[key][str(row["id"])] for row in rows]

    def _evaluate_fold(
        self, fold: Dict[str, Any], predictions: Sequence[float]
    ) -> Dict[str, Any]:
        bearing = str(fold["unit"])
        rows = self.train_groups[bearing]
        reference = next(
            row for row in self.control["folds"] if row["fold_id"] == fold["fold_id"]
        )
        return delta_row(
            compact_metrics(metrics(predictions, truth_values(rows))),
            reference,
            group=bearing,
        )

    def _fold_row(self, fold: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "fold_id": fold["fold_id"],
            "unit_id": fold["unit"],
            "condition": fold["condition"],
            "n_samples": delta["n_samples"],
            "control": delta["reference"],
            "candidate": delta["candidate"],
            "delta": delta["delta"],
        }

    def _evaluate_init_valid(self, predictions: Sequence[float]) -> Dict[str, Any]:
        overall = delta_row(
            compact_metrics(metrics(predictions, truth_values(self.valid_rows))),
            self.control["init_valid"]["overall"],
            group="init_valid",
        )
        groups = []
        prediction_by_id = {
            str(row["id"]): float(value)
            for row, value in zip(self.valid_rows, predictions)
        }
        for bearing in sorted(self.valid_groups):
            rows_here = self.valid_groups[bearing]
            predictions_here = [
                prediction_by_id[str(row["id"])] for row in rows_here
            ]
            reference = next(
                row
                for row in self.control["init_valid"]["groups"]
                if row["unit_id"] == bearing
            )
            groups.append(
                delta_row(
                    compact_metrics(
                        metrics(predictions_here, truth_values(rows_here))
                    ),
                    reference,
                    group=bearing,
                )
            )
        overall["groups"] = groups
        return overall

    def _evaluate_mimic(self, predictions: Sequence[float]) -> Dict[str, Any]:
        eval_rows = self._rows_from_path(
            Path(self.fixed_sets["stream_mimic"]["eval_path"])
        )
        control_predictions = [
            self.control["mimic_pred_by_id"][str(row["id"])] for row in eval_rows
        ]
        overall = delta_row(
            compact_metrics(metrics(predictions, truth_values(eval_rows))),
            compact_metrics(metrics(control_predictions, truth_values(eval_rows))),
            group="stream_mimic",
        )
        groups = []
        position = 0
        for bearing in MIMIC_EVAL_UNITS:
            rows_here = self.fixed_sets["stream_mimic"]["eval_groups"][bearing]
            count = len(rows_here)
            reference = next(
                row
                for row in self.control["stream_mimic"]["groups"]
                if row["unit_id"] == bearing
            )
            groups.append(
                delta_row(
                    compact_metrics(
                        metrics(
                            predictions[position : position + count],
                            truth_values(rows_here),
                        )
                    ),
                    reference,
                    group=bearing,
                )
            )
            position += count
        overall["groups"] = groups
        return overall

    def _summarize(
        self,
        *,
        candidate: Dict[str, Any],
        fold_rows: Sequence[Dict[str, Any]],
        init_valid: Optional[Dict[str, Any]],
        stream_mimic: Optional[Dict[str, Any]],
        fits: Sequence[Dict[str, Any]],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        summary = aggregate_fold_rows(fold_rows, dict(self.config["thresholds"]))
        summary.update(
            {
                "candidate_id": candidate["candidate_id"],
                "family": candidate["family"],
                "description": candidate["description"],
                "folds": list(fold_rows),
                "stream_executable": bool(candidate.get("stream_executable")),
                "artifact_loadable": bool(candidate.get("artifact_loadable")),
                "stream_note": candidate.get("stream_note"),
                "preset_parameters": {
                    key: candidate[key]
                    for key in (
                        "epochs",
                        "learning_rate",
                        "batch_size",
                        "seed",
                        "per_unit_cap",
                        "ridge_alpha",
                    )
                    if key in candidate
                },
                "fits": list(fits),
            }
        )
        if init_valid is not None:
            summary["init_valid"] = init_valid
        if stream_mimic is not None:
            summary["stream_mimic"] = stream_mimic
        if extra:
            summary.update(dict(extra))
        return summary

    # -- candidates ----------------------------------------------------
    def _run_continuation(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        candidate_id = candidate["candidate_id"]
        work = self.run_dir / "work" / "candidates" / candidate_id
        per_unit_cap = int(candidate.get("per_unit_cap") or 0)
        fold_rows: List[Dict[str, Any]] = []
        fits: List[Dict[str, Any]] = []
        for fold in self.folds:
            train_rows = self._rows_from_path(Path(fold["train_path"]))
            if per_unit_cap:
                train_rows = _cap_rows(train_rows, per_unit_cap)
                train_path = work / "folds" / fold["fold_id"] / "fit.train.jsonl"
                write_jsonl(train_path, train_rows)
                train_sha = sha256_file(train_path)
            else:
                train_path = Path(fold["train_path"])
                train_sha = fold["train_sha256"]
            valid_rows = self._rows_from_path(Path(fold["validation_path"]))
            fit = self.runner.train(
                train_rows=train_rows,
                train_path=train_path,
                train_sha=train_sha,
                valid_rows=valid_rows,
                valid_path=Path(fold["validation_path"]),
                valid_sha=fold["validation_sha256"],
                epochs=int(candidate["epochs"]),
                learning_rate=float(candidate["learning_rate"]),
                out_dir=work / "folds" / fold["fold_id"],
                label="{}--{}".format(candidate_id, fold["fold_id"]),
            )
            predictions = self.runner.predict(
                rows=valid_rows,
                checkpoint_path=fit["checkpoint"],
                checkpoint_sha256=fit["checkpoint_sha256"],
                steps=fit["final_steps"],
                epochs=fit["final_epochs"],
                out_dir=work / "folds" / fold["fold_id"] / "predict",
                label="{}--{}--predict".format(candidate_id, fold["fold_id"]),
            )
            fold_rows.append(
                self._fold_row(fold, self._evaluate_fold(fold, predictions))
            )
            fits.append(
                {
                    "fold_id": fold["fold_id"],
                    "fit_rows": fit["train_rows"],
                    "final_steps": fit["final_steps"],
                    "final_epochs": fit["final_epochs"],
                    "checkpoint_sha256": fit["checkpoint_sha256"],
                }
            )
        init_valid_set = self.fixed_sets["init_valid"]
        train_rows = self._rows_from_path(Path(init_valid_set["train_path"]))
        if per_unit_cap:
            train_rows = _cap_rows(train_rows, per_unit_cap)
            train_path = work / "init_valid" / "fit.train.jsonl"
            write_jsonl(train_path, train_rows)
            train_sha = sha256_file(train_path)
        else:
            train_path = Path(init_valid_set["train_path"])
            train_sha = init_valid_set["train_sha256"]
        valid_rows = self._rows_from_path(Path(init_valid_set["validation_path"]))
        init_fit = self.runner.train(
            train_rows=train_rows,
            train_path=train_path,
            train_sha=train_sha,
            valid_rows=valid_rows,
            valid_path=Path(init_valid_set["validation_path"]),
            valid_sha=init_valid_set["validation_sha256"],
            epochs=int(candidate["epochs"]),
            learning_rate=float(candidate["learning_rate"]),
            out_dir=work / "init_valid",
            label="{}--init-valid".format(candidate_id),
        )
        init_predictions = self.runner.predict(
            rows=valid_rows,
            checkpoint_path=init_fit["checkpoint"],
            checkpoint_sha256=init_fit["checkpoint_sha256"],
            steps=init_fit["final_steps"],
            epochs=init_fit["final_epochs"],
            out_dir=work / "init_valid" / "predict",
            label="{}--init-valid--predict".format(candidate_id),
        )
        init_valid = self._evaluate_init_valid(init_predictions)
        fits.append(
            {
                "set": "init_valid",
                "fit_rows": init_fit["train_rows"],
                "final_steps": init_fit["final_steps"],
                "final_epochs": init_fit["final_epochs"],
                "checkpoint_sha256": init_fit["checkpoint_sha256"],
            }
        )
        mimic = None
        if candidate["family"] == "full_layer_continuation":
            mimic_set = self.fixed_sets["stream_mimic"]
            mimic_train_rows = self._rows_from_path(Path(mimic_set["train_path"]))
            mimic_eval_rows = self._rows_from_path(Path(mimic_set["eval_path"]))
            mimic_fit = self.runner.train(
                train_rows=mimic_train_rows,
                train_path=Path(mimic_set["train_path"]),
                train_sha=mimic_set["train_sha256"],
                valid_rows=mimic_eval_rows,
                valid_path=Path(mimic_set["eval_path"]),
                valid_sha=mimic_set["eval_sha256"],
                epochs=int(candidate["epochs"]),
                learning_rate=float(candidate["learning_rate"]),
                out_dir=work / "stream_mimic",
                label="{}--stream-mimic".format(candidate_id),
            )
            mimic_predictions = self.runner.predict(
                rows=mimic_eval_rows,
                checkpoint_path=mimic_fit["checkpoint"],
                checkpoint_sha256=mimic_fit["checkpoint_sha256"],
                steps=mimic_fit["final_steps"],
                epochs=mimic_fit["final_epochs"],
                out_dir=work / "stream_mimic" / "predict",
                label="{}--stream-mimic--predict".format(candidate_id),
            )
            mimic = self._evaluate_mimic(mimic_predictions)
            fits.append(
                {
                    "set": "stream_mimic",
                    "fit_rows": mimic_fit["train_rows"],
                    "final_steps": mimic_fit["final_steps"],
                    "final_epochs": mimic_fit["final_epochs"],
                    "checkpoint_sha256": mimic_fit["checkpoint_sha256"],
                }
            )
        if candidate_id == "continuation-lr3e-4-e1":
            self.checks["continuation_lr3e-4_e1_matches_t3"] = (
                abs(
                    float(init_valid["candidate"]["rmse"])
                    - T3_REFERENCE["continuation_lr3e-4_e1_init_valid_rmse"]
                )
                < 1e-6
            )
        if candidate_id == "continuation-lr1e-3-e1":
            self.checks["continuation_lr1e-3_e1_matches_t3"] = (
                abs(
                    float(init_valid["candidate"]["rmse"])
                    - T3_REFERENCE["continuation_lr1e-3_e1_init_valid_rmse"]
                )
                < 1e-6
            )
        return self._summarize(
            candidate=candidate,
            fold_rows=fold_rows,
            init_valid=init_valid,
            stream_mimic=mimic,
            fits=fits,
        )

    def _run_head_only(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        Model = load_packaged_model_class(self.facts)
        candidate_id = candidate["candidate_id"]
        work = self.run_dir / "work" / "candidates" / candidate_id
        parent = Path(self.facts["checkpoint"]["path"])
        fold_rows: List[Dict[str, Any]] = []
        fits: List[Dict[str, Any]] = []
        for fold in self.folds:
            train_rows = self._rows_from_path(Path(fold["train_path"]))
            valid_rows = self._rows_from_path(Path(fold["validation_path"]))
            fit = fit_head_only(
                Model,
                parent_checkpoint=parent,
                features=feature_matrix(train_rows, self.feature_paths),
                truths=np.asarray(truth_values(train_rows), dtype=np.float64),
                epochs=int(candidate["epochs"]),
                learning_rate=float(candidate["learning_rate"]),
                output=work / "folds" / fold["fold_id"] / "checkpoint.npz",
            )
            predictions = self.runner.predict(
                rows=valid_rows,
                checkpoint_path=fit["checkpoint"],
                checkpoint_sha256=fit["checkpoint_sha256"],
                steps=fit["final_steps"],
                epochs=fit["final_epochs"],
                out_dir=work / "folds" / fold["fold_id"] / "predict",
                label="{}--{}--predict".format(candidate_id, fold["fold_id"]),
            )
            fold_rows.append(
                self._fold_row(fold, self._evaluate_fold(fold, predictions))
            )
            fits.append(
                {
                    "fold_id": fold["fold_id"],
                    "fit_rows": fit["train_rows"],
                    "final_steps": fit["final_steps"],
                    "final_epochs": fit["final_epochs"],
                    "checkpoint_sha256": fit["checkpoint_sha256"],
                }
            )
        init_valid_set = self.fixed_sets["init_valid"]
        train_rows = self._rows_from_path(Path(init_valid_set["train_path"]))
        valid_rows = self._rows_from_path(Path(init_valid_set["validation_path"]))
        init_fit = fit_head_only(
            Model,
            parent_checkpoint=parent,
            features=feature_matrix(train_rows, self.feature_paths),
            truths=np.asarray(truth_values(train_rows), dtype=np.float64),
            epochs=int(candidate["epochs"]),
            learning_rate=float(candidate["learning_rate"]),
            output=work / "init_valid" / "checkpoint.npz",
        )
        init_predictions = self.runner.predict(
            rows=valid_rows,
            checkpoint_path=init_fit["checkpoint"],
            checkpoint_sha256=init_fit["checkpoint_sha256"],
            steps=init_fit["final_steps"],
            epochs=init_fit["final_epochs"],
            out_dir=work / "init_valid" / "predict",
            label="{}--init-valid--predict".format(candidate_id),
        )
        init_valid = self._evaluate_init_valid(init_predictions)
        fits.append(
            {
                "set": "init_valid",
                "fit_rows": init_fit["train_rows"],
                "final_steps": init_fit["final_steps"],
                "final_epochs": init_fit["final_epochs"],
                "checkpoint_sha256": init_fit["checkpoint_sha256"],
            }
        )
        self.checks["head_only_artifact_loadable_by_official_worker"] = True
        return self._summarize(
            candidate=candidate,
            fold_rows=fold_rows,
            init_valid=init_valid,
            stream_mimic=None,
            fits=fits,
            extra={
                "trainer": (
                    "main_env_offline_head_only (non-official trainer; artifact uses "
                    "the official checkpoint format and is loaded by the official worker)"
                )
            },
        )

    def _run_affine_scale(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        Model = load_packaged_model_class(self.facts)
        candidate_id = candidate["candidate_id"]
        work = self.run_dir / "work" / "candidates" / candidate_id
        parent = Path(self.facts["checkpoint"]["path"])
        fold_rows: List[Dict[str, Any]] = []
        fits: List[Dict[str, Any]] = []
        loadability_checked = False
        for fold in self.folds:
            train_rows = self._rows_from_path(Path(fold["train_path"]))
            valid_rows = self._rows_from_path(Path(fold["validation_path"]))
            train_predictions = self._control_predictions_for(train_rows)
            fit = build_affine_scaled_checkpoint(
                Model,
                parent_checkpoint=parent,
                predictions=np.asarray(train_predictions, dtype=np.float64),
                truths=np.asarray(truth_values(train_rows), dtype=np.float64),
                output=work / "folds" / fold["fold_id"] / "checkpoint.npz",
            )
            predictions = [
                fit["affine_scale"] * self.control["pred_by_id"][str(row["id"])]
                for row in valid_rows
            ]
            if not loadability_checked:
                worker_predictions = self.runner.predict(
                    rows=valid_rows,
                    checkpoint_path=fit["checkpoint"],
                    checkpoint_sha256=fit["checkpoint_sha256"],
                    steps=int(self.facts["steps"]),
                    epochs=int(self.facts["epochs"]),
                    out_dir=work / "folds" / fold["fold_id"] / "predict",
                    label="{}--loadability-check".format(candidate_id),
                )
                max_abs = max(
                    abs(a - b) for a, b in zip(predictions, worker_predictions)
                )
                self.checks[
                    "affine_metadata_loadable_equals_analytic"
                ] = max_abs < 1e-6
                self.checks[
                    "affine_artifact_loadable_by_official_worker"
                ] = True
                self.inputs_audit["affine_loadability_max_abs_diff"] = float(
                    max_abs
                )
                loadability_checked = True
            fold_rows.append(
                self._fold_row(fold, self._evaluate_fold(fold, predictions))
            )
            fits.append(
                {
                    "fold_id": fold["fold_id"],
                    "affine_scale": fit["affine_scale"],
                    "checkpoint_sha256": fit["checkpoint_sha256"],
                }
            )
        init_valid_set = self.fixed_sets["init_valid"]
        train_rows = self._rows_from_path(Path(init_valid_set["train_path"]))
        valid_rows = self._rows_from_path(Path(init_valid_set["validation_path"]))
        train_predictions = self._control_predictions_for(train_rows)
        init_fit = build_affine_scaled_checkpoint(
            Model,
            parent_checkpoint=parent,
            predictions=np.asarray(train_predictions, dtype=np.float64),
            truths=np.asarray(truth_values(train_rows), dtype=np.float64),
            output=work / "init_valid" / "checkpoint.npz",
        )
        init_predictions = [
            init_fit["affine_scale"]
            * self.control["valid_pred_by_id"][str(row["id"])]
            for row in valid_rows
        ]
        init_valid = self._evaluate_init_valid(init_predictions)
        fits.append(
            {
                "set": "init_valid",
                "affine_scale": init_fit["affine_scale"],
                "checkpoint_sha256": init_fit["checkpoint_sha256"],
            }
        )
        return self._summarize(
            candidate=candidate,
            fold_rows=fold_rows,
            init_valid=init_valid,
            stream_mimic=None,
            fits=fits,
            extra={
                "correction": (
                    "pred' = a * official_pred; a is absorbed into "
                    "target_scale/target_mean (metadata-only official-format checkpoint)"
                )
            },
        )

    def _run_ridge(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        candidate_id = candidate["candidate_id"]
        work = self.run_dir / "work" / "candidates" / candidate_id
        work.mkdir(parents=True, exist_ok=True)
        alpha = float(candidate.get("ridge_alpha", 10.0))
        fold_rows: List[Dict[str, Any]] = []
        fits: List[Dict[str, Any]] = []
        for fold in self.folds:
            train_rows = self._rows_from_path(Path(fold["train_path"]))
            valid_rows = self._rows_from_path(Path(fold["validation_path"]))
            artifact = fit_ridge_residual(
                features=feature_matrix(train_rows, self.feature_paths),
                predictions=np.asarray(
                    self._control_predictions_for(train_rows), dtype=np.float64
                ),
                truths=np.asarray(truth_values(train_rows), dtype=np.float64),
                alpha=alpha,
            )
            predictions = apply_ridge_residual(
                artifact,
                features=feature_matrix(valid_rows, self.feature_paths),
                predictions=self._control_predictions_for(valid_rows),
            )
            fold_rows.append(
                self._fold_row(fold, self._evaluate_fold(fold, predictions))
            )
            fits.append({"fold_id": fold["fold_id"], "alpha": alpha})
        init_valid_set = self.fixed_sets["init_valid"]
        train_rows = self._rows_from_path(Path(init_valid_set["train_path"]))
        valid_rows = self._rows_from_path(Path(init_valid_set["validation_path"]))
        artifact = fit_ridge_residual(
            features=feature_matrix(train_rows, self.feature_paths),
            predictions=np.asarray(
                self._control_predictions_for(train_rows), dtype=np.float64
            ),
            truths=np.asarray(truth_values(train_rows), dtype=np.float64),
            alpha=alpha,
        )
        init_predictions = apply_ridge_residual(
            artifact,
            features=feature_matrix(valid_rows, self.feature_paths),
            predictions=self._control_predictions_for(
                valid_rows, set_name="validation"
            ),
        )
        init_valid = self._evaluate_init_valid(init_predictions)
        fits.append({"set": "init_valid", "alpha": alpha})
        return self._summarize(
            candidate=candidate,
            fold_rows=fold_rows,
            init_valid=init_valid,
            stream_mimic=None,
            fits=fits,
            extra={
                "correction": (
                    "corrected = max(0, official_pred + Ridge34(residual)); requires an "
                    "inference wrapper (not an official checkpoint)"
                )
            },
        )

    # -- main loop -----------------------------------------------------
    def run(self) -> None:
        self._prepare_fold_files()
        self._prepare_fixed_sets()
        config_candidates = [dict(item) for item in self.config["candidates"]]
        if self.args.candidates:
            allowed = {
                item.strip()
                for item in str(self.args.candidates).split(",")
                if item.strip()
            }
            unknown = allowed - {
                item["candidate_id"] for item in config_candidates
            }
            if unknown:
                raise SystemExit("unknown candidates: {}".format(sorted(unknown)))
            config_candidates = [
                item
                for item in config_candidates
                if item["candidate_id"] in allowed
            ]
        self._run_control()
        self.results["control"] = {
            "candidate_id": "control-official",
            "family": "control",
            "description": "official checkpoint as is (no update)",
            "stream_executable": True,
            "artifact_loadable": True,
            "folds": self.control["folds"],
            "init_valid": self.control["init_valid"],
            "stream_mimic": self.control["stream_mimic"],
            "checkpoint_sha256": normalize_digest(
                self.facts["checkpoint"]["sha256"]
            ),
        }
        for candidate in config_candidates:
            if candidate["family"] == "control":
                continue
            candidate_id = candidate["candidate_id"]
            print(
                "[loo] candidate {} ({})".format(candidate_id, candidate["family"]),
                flush=True,
            )
            family = candidate["family"]
            try:
                if family in (
                    "full_layer_continuation",
                    "condition_balance_replay",
                ):
                    summary = self._run_continuation(candidate)
                elif family == "head_only":
                    summary = self._run_head_only(candidate)
                elif (
                    family == "residual_correction"
                    and candidate_id == "residual-affine-scale"
                ):
                    summary = self._run_affine_scale(candidate)
                elif family == "residual_correction":
                    summary = self._run_ridge(candidate)
                else:
                    raise SystemExit(
                        "unsupported candidate family {}".format(family)
                    )
            except Exception as exc:  # noqa: BLE001 - keep run alive
                import traceback

                failure = {
                    "candidate_id": candidate_id,
                    "family": family,
                    "status": "FAILED",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                    "traceback": traceback.format_exc(),
                }
                write_json(
                    self.run_dir
                    / "candidates"
                    / "{}.failed.json".format(candidate_id),
                    failure,
                )
                self.failed[candidate_id] = failure
                continue
            self.results[candidate_id] = summary
            write_json(
                self.run_dir / "candidates" / "{}.json".format(candidate_id),
                summary,
            )
        self._finalize()

    # -- finalize ------------------------------------------------------
    def _finalize(self) -> None:
        candidates = dict(self.results)
        eligible = [
            key
            for key, value in candidates.items()
            if key != "control" and value.get("eligible")
        ]
        eligible_sorted = sorted(
            eligible,
            key=lambda key: (
                0 if candidates[key].get("stream_executable") else 1,
                candidates[key]["mean_rmse_relative"],
            ),
        )
        stream_eligible = [
            key for key in eligible_sorted if candidates[key].get("stream_executable")
        ]
        offline_only_eligible = [
            key
            for key in eligible_sorted
            if not candidates[key].get("stream_executable")
        ]
        comparable = {
            key: value
            for key, value in candidates.items()
            if key != "control" and "mean_rmse_relative" in value
        }
        best_offline = (
            min(comparable, key=lambda key: comparable[key]["mean_rmse_relative"])
            if comparable
            else None
        )
        selected = stream_eligible[0] if stream_eligible else None
        decision = {
            "schema": "zxe-bearing-loo-decision/1.0",
            "run_id": self.args.run_id,
            "config_sha256": self.config_sha256,
            "evidence_class": EVIDENCE_CLASS,
            "generated_at": utc_now(),
            "eligible_candidates": eligible_sorted,
            "stream_executable_eligible": stream_eligible,
            "offline_only_eligible": offline_only_eligible,
            "selected_candidate": selected,
            "selected_for_stream": selected,
            "offline_best_candidate": best_offline,
            "failed_candidates": sorted(self.failed),
            "stream_preset": (
                {
                    "preset_id": candidates[selected]["candidate_id"],
                    "description": candidates[selected]["description"],
                    **candidates[selected].get("preset_parameters", {}),
                }
                if selected
                else None
            ),
            "promotion_conditions": (
                "stream gate still requires pre-registered sample support and the "
                "seal-before-feedback order; LOO direction consistency is supplementary "
                "evidence and does not replace the gate-device evaluation."
            ),
            "notes": [
                "Generated by scripts/run_bearing_loo_r4.py; all metrics come from run artifacts.",
                "init_valid is independent confirmation only and does not drive selection.",
                "Bearing3_5 never read; Bearing1_5 audit only; Bearing2_5 gate only; "
                "no raw CSV was read in this LOO run.",
            ],
        }
        write_json(self.run_dir / "decision.json", decision)
        self.checks["pre_registration_written_before_training"] = True
        self.checks["locked_bearing_never_read"] = (
            LOCKED_BEARING not in self.inputs_audit["bearings_used"]
            and not self.inputs_audit["locked_bearing_path_constructed"]
        )
        self.checks["raw_devices_not_read_in_loo"] = (
            not self.inputs_audit["raw_csv_read"]
            and not self.inputs_audit["old_domain_audit_read"]
            and not self.inputs_audit["candidate_gate_raw_read"]
        )
        self.checks["folds_whole_bearing_disjoint"] = all(
            str(fold["unit"])
            not in {
                str(row["meta"]["bearing"])
                for row in self._rows_from_path(Path(fold["train_path"]))
            }
            for fold in self.folds
        )
        self.checks["all_successful_candidates_have_9_folds"] = all(
            len(value.get("folds") or []) == 9
            for key, value in candidates.items()
            if key != "control"
        )
        self.checks["all_successful_candidates_have_init_valid"] = all(
            "init_valid" in value
            for key, value in candidates.items()
            if key != "control"
        )
        failed = [key for key, value in self.checks.items() if not value]
        summary = {
            "schema": "zxe-bearing-loo-result/1.0",
            "run_id": self.args.run_id,
            "task_key": TASK_KEY,
            "evidence_class": EVIDENCE_CLASS,
            "config_path": str(Path(self.args.config).resolve()),
            "config_sha256": self.config_sha256,
            "started_at": self.started_at,
            "finished_at": utc_now(),
            "wall_seconds": time.perf_counter() - self.wall_started,
            "data_roles": self.inputs_audit,
            "worker": {
                "python": str(self.runner.worker_python),
                "train_runs": self.runner.train_runs,
                "predict_runs": self.runner.predict_runs,
                "train_seconds": self.runner.train_seconds,
                "max_peak_rss_mb": (
                    max(self.runner.peak_rss_mb)
                    if self.runner.peak_rss_mb
                    else None
                ),
                "calls": self.runner.calls,
            },
            "control": candidates.get("control"),
            "candidates": {
                key: value for key, value in candidates.items() if key != "control"
            },
            "failed_candidates": self.failed,
            "decision": decision,
            "checks": self.checks,
            "checks_all_pass": not failed,
            "failed_checks": failed,
            "main_env": {
                "numpy_version": np.__version__,
                "note": (
                    "head-only / Ridge candidates run in the main .venv (non-official "
                    "training path, explicitly labelled); head-only artifacts are loaded "
                    "and predicted by the official worker to prove loadability."
                ),
            },
        }
        write_json(self.run_dir / "result.json", summary)
        write_json(
            self.run_dir / "checks.json",
            {"checks": self.checks, "all_pass": not failed, "failed": failed},
        )
        self._write_markdown(summary)

    def _write_markdown(self, summary: Dict[str, Any]) -> None:
        tables = self.run_dir / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        control = summary["control"]
        lines = [
            "# Bearing LOO per-fold control (official checkpoint)",
            "",
            "| fold | bearing | condition | n | RMSE | MAE | overestimate | pos-err P95 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in control["folds"]:
            lines.append(
                "| {fold_id} | {unit_id} | {condition} | {n_samples} | {rmse:.4f} | "
                "{mae:.4f} | {overestimate_rate:.4f} | {positive_error_p95:.4f} |".format(
                    **row
                )
            )
        (tables / "loo_control.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        candidates = summary["candidates"]
        rows = [
            "| candidate | family | mean dRMSE% | worst dRMSE% | folds improved >=1% | "
            "mean dOver pp | max dP95% | conditions consistent | eligible | "
            "stream exec | artifact loadable |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
        for key, value in candidates.items():
            if "mean_rmse_relative" not in value:
                continue
            rows.append(
                "| {candidate_id} | {family} | {mean:.2f}% | {worst:.2f}% | {imp}/9 | "
                "{over:+.2f}pp | {p95:+.2f}% | {cond} | {elig} | {exe} | {load} |".format(
                    candidate_id=key,
                    family=value["family"],
                    mean=100.0 * value["mean_rmse_relative"],
                    worst=100.0 * value["worst_fold_rmse_relative"],
                    imp=value["n_folds_improved_1pct"],
                    over=value["mean_overestimate_rate_delta_pp"],
                    p95=100.0 * value["max_fold_p95_relative"],
                    cond="yes" if value["condition_consistent_all"] else "no",
                    elig="yes" if value["eligible"] else "no",
                    exe="yes" if value.get("stream_executable") else "no",
                    load="yes" if value.get("artifact_loadable") else "no",
                )
            )
        rows.extend(
            [
                "",
                "init_valid (1_4/2_4/3_4) independent confirmation:",
                "| candidate | pooled dRMSE% | 1_4 d% | 2_4 d% | 3_4 d% | pooled dOver pp |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, value in candidates.items():
            init_valid = value.get("init_valid")
            if not init_valid:
                continue
            groups = {row["group"]: row for row in init_valid.get("groups") or []}
            rows.append(
                "| {candidate_id} | {pooled:+.2f}% | {g1:+.2f}% | {g2:+.2f}% | "
                "{g3:+.2f}% | {over:+.2f}pp |".format(
                    candidate_id=key,
                    pooled=100.0 * float(init_valid["delta"]["rmse_relative"]),
                    g1=100.0
                    * float(
                        groups.get("Bearing1_4", {})
                        .get("delta", {})
                        .get("rmse_relative", 0.0)
                    ),
                    g2=100.0
                    * float(
                        groups.get("Bearing2_4", {})
                        .get("delta", {})
                        .get("rmse_relative", 0.0)
                    ),
                    g3=100.0
                    * float(
                        groups.get("Bearing3_4", {})
                        .get("delta", {})
                        .get("rmse_relative", 0.0)
                    ),
                    over=float(init_valid["delta"]["overestimate_rate_pp"]),
                )
            )
        rows.extend(
            [
                "",
                "stream-fit transfer check (fit=1_1+1_2+2_1; eval=1_3/2_2/2_3/3_1/3_2/3_3):",
                "| candidate | pooled dRMSE% | per-device d% | dOver pp |",
                "| --- | ---: | --- | ---: |",
            ]
        )
        for key, value in candidates.items():
            mimic = value.get("stream_mimic")
            if not mimic:
                continue
            per_unit = ", ".join(
                "{} {:+.2f}%".format(
                    group["group"], 100.0 * float(group["delta"]["rmse_relative"])
                )
                for group in mimic.get("groups") or []
            )
            rows.append(
                "| {candidate_id} | {pooled:+.2f}% | {per_unit} | {over:+.2f}pp |".format(
                    candidate_id=key,
                    pooled=100.0 * float(mimic["delta"]["rmse_relative"]),
                    per_unit=per_unit,
                    over=100.0 * float(mimic["delta"]["overestimate_rate_pp"]),
                )
            )
        (tables / "candidate_summary.md").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
        write_json(
            tables / "summary.json",
            {
                "control": control,
                "candidates": candidates,
                "decision": summary["decision"],
            },
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", required=True)
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument(
        "--worker-python",
        default=str(REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "outputs" / "experiments" / "d5-bearing"),
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--candidates",
        default=None,
        help="comma separated candidate_id subset (default: all)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit("missing pre-registration config: {}".format(config_path))
    config_sha256 = sha256_file(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args.run_id = args.run_id or new_run_id()
    run_dir = Path(args.out_root) / args.run_id
    if run_dir.exists():
        raise SystemExit(
            "run dir already exists, refusing to overwrite: {}".format(run_dir)
        )
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)

    baseline_root_env = Path(args.baseline_root or os.environ["BASELINE_ROOT"])
    package_dir = baseline_root_env / "cpu-b-rul-20261110-v1"
    if not package_dir.is_dir():
        package_dir = baseline_root_env
    bundle = bt.verify_bearing_package(
        zip_dir=Path(args.zip_dir), baseline_root=package_dir
    )
    facts = bundle["facts"]
    worker_python = Path(args.worker_python)
    worker_info = bt.preflight_worker(worker_python)

    train_rows = read_jsonl(Path(facts["train"]["path"]))
    valid_rows = read_jsonl(Path(facts["validation"]["path"]))
    if len({row["id"] for row in train_rows}) != len(train_rows):
        raise SystemExit("duplicate ids in public/train.jsonl")
    train_groups = group_rows(train_rows)
    resolved_folds = []
    for fold in config["loo_design"]["folds"]:
        bearing = str(fold["unit"])
        if bearing not in train_groups:
            raise SystemExit("fold unit missing from public/train: {}".format(bearing))
        if bearing == LOCKED_BEARING:
            raise SystemExit("locked bearing must not appear in the LOO pool")
        resolved_folds.append(
            {
                **dict(fold),
                "actual_held_out_rows": len(train_groups[bearing]),
                "actual_train_rows": len(train_rows) - len(train_groups[bearing]),
                "condition_from_data": bearing_condition(bearing),
            }
        )
    selected_candidates = [dict(item) for item in config["candidates"]]
    if args.candidates:
        allowed = {
            item.strip() for item in str(args.candidates).split(",") if item.strip()
        }
        selected_candidates = [
            item
            for item in selected_candidates
            if item["candidate_id"] in allowed
        ]
    pre_registration = {
        "schema": "zxe-bearing-loo-preregistration/1.0",
        "run_id": args.run_id,
        "generated_at": utc_now(),
        "config_path": str(config_path.resolve()),
        "config_sha256": config_sha256,
        "config_canonical_sha256": canonical_sha256(config),
        "command": {
            "script": str(Path(__file__).resolve()),
            "args": {
                key: value
                for key, value in vars(args).items()
                if key != "run_id"
            },
        },
        "worker_environment": worker_info,
        "package": {
            "package_id": facts["package_id"],
            "checkpoint_sha256": facts["checkpoint"]["sha256"],
            "train_rows": facts["train"]["rows"],
            "validation_rows": facts["validation"]["rows"],
            "feature_count": facts["feature_count"],
            "parent_steps": facts["steps"],
            "parent_epochs": facts["epochs"],
        },
        "data_roles": config["data_roles"],
        "folds": resolved_folds,
        "candidates": selected_candidates,
        "thresholds": config["thresholds"],
        "selection_rule": config["selection_rule"],
        "stream_mapping": config["stream_mapping"],
        "cost_budget": config["cost_budget"],
        "startup_state": {
            "training_started_before_preregistration": False,
            "predictions_started_before_preregistration": False,
        },
        "locked_bearing": {
            "unit": LOCKED_BEARING,
            "read": False,
            "path_constructed": False,
        },
    }
    write_json(run_dir / "pre_registration.json", pre_registration)
    write_json(
        run_dir / "package_facts.json",
        {key: value for key, value in facts.items() if key != "verified"},
    )
    runner = WorkerRunner(worker_python, facts)
    evaluator = LooEvaluator(
        args=args,
        config=config,
        config_sha256=config_sha256,
        facts=facts,
        run_dir=run_dir,
        runner=runner,
        train_rows=train_rows,
        valid_rows=valid_rows,
    )
    evaluator.run()
    print(
        "[loo] completed run {} (checks_all_pass={})".format(
            run_dir, evaluator.checks and all(evaluator.checks.values())
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
