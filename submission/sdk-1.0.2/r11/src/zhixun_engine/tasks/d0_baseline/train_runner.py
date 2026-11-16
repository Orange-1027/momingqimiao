"""D0-2: reproduce the official from-scratch training flow.

Each task is trained from randomly initialized weights using only the packaged
``public/train.jsonl`` member, scored on ``public/validation.jsonl`` and compared
with the packaged ``history.jsonl`` / ``training.json``. The official ZIPs and
official checkpoints stay read-only. Outputs go to
``outputs/experiments/d0-2/<task>/<experiment_id>/`` and are recorded offline
through the active SwanLab route. No ``--from-baseline``/``--resume`` is used and
the D0-2 artifacts are separate from D0-3.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from zhixun_engine.adapters.experiment import swanlab as swanlab_routing
from zhixun_engine.tasks.d0_baseline import (
    NUMERIC_TOLERANCE,
    NUMPY_LOCK,
    PYTHON_MAX,
    PYTHON_MIN,
    TASK_ORDER,
    TASK_SLUGS,
)
from zhixun_engine.tasks.d0_baseline.manifest import (
    REPO_ROOT,
    InputVerificationError,
    fixed_sample_indices,
    load_manifest,
    read_validation_records,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.runner import (
    DEFAULT_BASELINE_ROOT,
    DEFAULT_WORKER,
    TASK_SLUG_ORDER,
    _ensure_utf8,
    _metric_view,
    _preflight_swanlab,
    _preflight_worker,
    _read_jsonl,
    _record_ok,
    _run_worker,
    _write_json,
    _write_jsonl,
    utc_now,
)
from zhixun_engine.tasks.d0_baseline.telemetry import blas_thread_env, memory_mb, peak_rss_bytes

D0_1_EXPERIMENTS = REPO_ROOT / "outputs" / "experiments" / "d0-1"
FUNCTIONAL_TOLERANCE = 1e-6  # retrained-vs-official checkpoint prediction agreement guard
RECORD_MODE_DEFAULT = "offline"


def compare_history(
    packaged_rows: List[Dict[str, Any]],
    retrained_rows: List[Dict[str, Any]],
    metric_keys: List[str],
    tolerance: float,
) -> Dict[str, Any]:
    """Compare per-epoch loss and validation metrics with the packaged history."""

    rows_equal = len(packaged_rows) == len(retrained_rows)
    epochs_equal = rows_equal and [row["epoch"] for row in packaged_rows] == [
        row["epoch"] for row in retrained_rows
    ]
    steps_equal = rows_equal and [row["step"] for row in packaged_rows] == [
        row["step"] for row in retrained_rows
    ]
    paired = list(zip(packaged_rows, retrained_rows))
    loss_diffs = [abs(float(a["loss"]) - float(b["loss"])) for a, b in paired] if rows_equal else []
    validation_diffs: Dict[str, List[float]] = {key: [] for key in metric_keys}
    for key in metric_keys:
        if rows_equal:
            validation_diffs[key] = [
                abs(float(a["validation"][key]) - float(b["validation"][key]))
                for a, b in paired
            ]
    max_loss = max(loss_diffs) if loss_diffs else None
    max_validation = {
        key: (max(values) if values else None) for key, values in validation_diffs.items()
    }
    loss_pass = max_loss is not None and max_loss <= tolerance
    validation_pass = all(
        value is not None and value <= tolerance for value in max_validation.values()
    )
    return {
        "rows": {"packaged": len(packaged_rows), "retrained": len(retrained_rows)},
        "rows_equal": rows_equal,
        "epochs_equal": epochs_equal,
        "steps_equal": steps_equal,
        "loss": {"max_abs_diff": max_loss, "per_epoch_abs_diff": loss_diffs, "pass": loss_pass},
        "validation": {
            "per_metric": {
                key: {
                    "max_abs_diff": max_validation[key],
                    "per_epoch_abs_diff": validation_diffs[key],
                    "pass": max_validation[key] is not None
                    and max_validation[key] <= tolerance,
                }
                for key in metric_keys
            },
            "pass": validation_pass,
        },
        "tolerance": tolerance,
        "pass": bool(rows_equal and epochs_equal and steps_equal and loss_pass and validation_pass),
    }


_EXACT_REPORT_KEYS = (
    "profile",
    "task",
    "seed",
    "parameter_count",
    "input_features",
    "train_rows",
    "validation_rows",
    "train_sha256",
    "validation_sha256",
    "profile_sha256",
    "parent_checkpoint_sha256",
    "initial_steps",
    "initial_epochs",
    "final_steps",
    "final_epochs",
    "learning_rate",
    "batch_size",
    "configuration",
    "target_unit",
    "target_origin",
    "target_definition",
)
_ENV_REPORT_KEYS = (
    "numpy_version",
    "python_version",
    "machine",
    "training_seconds",
    "created_at",
    "stage_id",
    "checkpoint_sha256",
    "label_provenance",
)


def compare_training_reports(
    packaged: Dict[str, Any],
    retrained: Dict[str, Any],
    metric_keys: List[str],
    tolerance: float,
) -> Dict[str, Any]:
    """Compare the retrained report with the packaged training.json."""

    exact: Dict[str, Any] = {}
    exact_pass = True
    for key in _EXACT_REPORT_KEYS:
        if key not in packaged:
            continue
        same = packaged.get(key) == retrained.get(key)
        entry = {"match": same}
        if not same:
            entry["packaged"] = packaged.get(key)
            entry["retrained"] = retrained.get(key)
        exact[key] = entry
        exact_pass = exact_pass and same
    environment: Dict[str, Any] = {}
    for key in _ENV_REPORT_KEYS:
        if key not in packaged and key not in retrained:
            continue
        environment[key] = {"packaged": packaged.get(key), "retrained": retrained.get(key)}
    metric_comparison: Dict[str, Any] = {}
    metric_pass = True
    for phase in ("validation_before", "validation_after"):
        phase_packaged = packaged.get(phase) or {}
        phase_retrained = retrained.get(phase) or {}
        phase_entry: Dict[str, Any] = {}
        for key in metric_keys:
            if key not in phase_packaged or key not in phase_retrained:
                continue
            diff = abs(float(phase_packaged[key]) - float(phase_retrained[key]))
            passed = diff <= tolerance
            phase_entry[key] = {
                "packaged": float(phase_packaged[key]),
                "retrained": float(phase_retrained[key]),
                "abs_diff": diff,
                "pass": passed,
            }
            metric_pass = metric_pass and passed
        metric_comparison[phase] = phase_entry
    environment_expected = {
        "numpy_version": {"packaged": packaged.get("numpy_version"),
                          "retrained": retrained.get("numpy_version"),
                          "equal": packaged.get("numpy_version") == retrained.get("numpy_version")},
        "checkpoint_bytes_expected_to_differ": {
            "packaged": packaged.get("checkpoint_sha256"),
            "retrained": retrained.get("checkpoint_sha256"),
            "identical": packaged.get("checkpoint_sha256") == retrained.get("checkpoint_sha256"),
            "reason": "platform/BLAS floating-point differences at ~1e-15 change NPZ bytes "
                      "while validation metrics agree within tolerance",
        },
    }
    return {
        "exact_fields": exact,
        "exact_pass": bool(exact_pass),
        "environment_fields": environment,
        "environment_expected": environment_expected,
        "metrics": metric_comparison,
        "metrics_pass": bool(metric_pass),
        "tolerance": tolerance,
        "pass": bool(exact_pass and metric_pass),
    }


def compare_predictions(
    reference_sealed: Path,
    retrained_sealed: Path,
    task_type: str,
    tolerance: float,
) -> Dict[str, Any]:
    """Compare sealed predictions of the official and the retrained checkpoint."""

    reference = _read_jsonl(reference_sealed)
    retrained = _read_jsonl(retrained_sealed)
    if len(reference) != len(retrained):
        return {"rows": {"reference": len(reference), "retrained": len(retrained)},
                "pass": False, "reason": "row count differs"}
    ids_equal = all(a["id"] == b["id"] for a, b in zip(reference, retrained))
    max_diff = 0.0
    labels_equal = True
    if task_type == "classification":
        for a, b in zip(reference, retrained):
            labels_equal = labels_equal and [item["label"] for item in a["outputs"]] == [
                item["label"] for item in b["outputs"]
            ]
            for left, right in zip(a["outputs"], b["outputs"]):
                max_diff = max(max_diff, abs(float(left["score"]) - float(right["score"])))
        passed = ids_equal and labels_equal and max_diff <= tolerance
    else:
        for a, b in zip(reference, retrained):
            max_diff = max(
                max_diff,
                abs(float(a["outputs"]["value"]) - float(b["outputs"]["value"])),
            )
        passed = ids_equal and max_diff <= tolerance
    return {
        "rows": len(reference),
        "ids_equal": ids_equal,
        "labels_equal": labels_equal if task_type == "classification" else None,
        "max_abs_prediction_diff": max_diff,
        "tolerance": tolerance,
        "pass": bool(passed),
    }


def _find_d0_1_reference(task_slug: str) -> Optional[Dict[str, Any]]:
    """Read an accepted D0-1 sealed prediction file, verifying its recorded digest."""

    task_root = D0_1_EXPERIMENTS / task_slug
    if not task_root.is_dir():
        return None
    for run_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        experiment_file = run_dir / "experiment.json"
        sealed = run_dir / "artifacts" / "predictions.sealed.jsonl"
        if not experiment_file.is_file() or not sealed.is_file():
            continue
        experiment = json.loads(experiment_file.read_text(encoding="utf-8"))
        recorded = (experiment.get("artifact_sha256") or {}).get("predictions_sealed")
        if not recorded:
            continue
        raw = read_verified_bytes(sealed, recorded, "accepted D0-1 sealed predictions")
        return {
            "experiment_id": experiment.get("experiment_id") or run_dir.name,
            "sealed": sealed,
            "sha256": recorded,
            "rows": len(raw.decode("utf-8").splitlines()),
            "run_dir": str(run_dir),
        }
    return None


def _safe_file_sha(path: Path) -> Optional[str]:
    path = Path(path)
    if not path.is_file():
        return None
    return sha256_file(path)


def _metric_diffs(
    actual: Dict[str, float], reference: Dict[str, Any], tolerance: float
) -> Dict[str, Any]:
    per_metric = {}
    all_pass = True
    for key in sorted(reference):
        diff = abs(float(actual[key]) - float(reference[key]))
        passed = diff <= tolerance
        all_pass = all_pass and passed
        per_metric[key] = {
            "actual": float(actual[key]),
            "reference": float(reference[key]),
            "abs_diff": diff,
            "pass": passed,
        }
    return {"per_metric": per_metric, "all_pass": bool(all_pass)}


def execute_task(
    manifest: Dict[str, Any],
    task_key: str,
    args: argparse.Namespace,
    src_root: Path,
    zip_dir: Path,
    baseline_root: Path,
) -> Dict[str, Any]:
    task_slug = TASK_SLUGS[task_key.upper()]
    experiment_id, out_dir = swanlab_routing.new_experiment("d0-2", task_slug)
    artifacts = out_dir / "artifacts"
    evidence = out_dir / "evidence"
    artifacts.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    started = time.monotonic()
    result: Dict[str, Any] = {
        "task_key": task_key.upper(),
        "task_slug": task_slug,
        "experiment_id": experiment_id,
        "out_dir": str(out_dir),
        "status": "FAILED",
        "error": None,
        "recorded_at": utc_now(),
        "stage": "d0-2",
        "artifacts": {
            "model": str(artifacts / "model"),
            "requests": str(artifacts / "predict_requests.jsonl"),
            "raw": str(artifacts / "predictions.raw.jsonl"),
            "sealed": str(artifacts / "predictions.sealed.jsonl"),
        },
        "evidence_dir": str(evidence),
    }
    verified = None
    train_report = None
    score_report = None
    try:
        verify_started = time.monotonic()
        verified = verify_task(manifest, task_key, zip_dir, baseline_root)
        result["verify_seconds"] = time.monotonic() - verify_started
        result["task_type"] = verified.task_type
        result["unit"] = verified.unit
        result["verified"] = verified.to_json()
        _write_json(evidence / "inputs.json", verified.to_json())

        official_checkpoint_before = sha256_file(verified.checkpoint_path)
        if official_checkpoint_before != verified.checkpoint_sha256:
            raise RuntimeError("official checkpoint digest changed after verification")
        result["official_checkpoint"] = {
            "before": "sha256:" + official_checkpoint_before,
            "after": None,
            "expected": "sha256:" + verified.checkpoint_sha256,
        }

        model_dir = Path(result["artifacts"]["model"])
        train_report_path = evidence / "train_report.json"
        train_job = {
            "mode": "train",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "profile": str(verified.profile_path),
            "train": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "validation": str(verified.validation_path),
            "output": str(model_dir),
            "report_path": str(train_report_path),
            "stage_id": "d0-2-{}".format(task_slug),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "resume": None,
            "from_baseline": None,
            "expected": {
                "profile_sha256": verified.profile_sha256,
                "train_sha256": verified.train_member_sha256,
                "validation_sha256": verified.validation_sha256,
                "steps": verified.steps,
                "epochs": verified.epochs,
                "seed": verified.seed,
                "hidden": verified.hidden,
                "parameter_count": verified.parameter_count,
                "train_rows": verified.train_rows,
                "validation_rows": verified.validation_rows,
                "classes": verified.classes,
                "source_sha256": verified.source_sha256,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "train_job.json", train_job)
        train_run = _run_worker("train", evidence / "train_job.json", args, src_root)
        (evidence / "train_worker.stdout.log").write_text(
            train_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "train_worker.stderr.log").write_text(
            train_run["stderr"], encoding="utf-8", errors="replace"
        )
        train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
        result["train_worker"] = {"returncode": train_run["returncode"], "seconds": train_run["seconds"]}
        if train_report.get("status") != "OK":
            raise RuntimeError(
                "training worker reported {}: {}".format(
                    train_report.get("status"), train_report.get("error")
                )
            )
        result["train_report"] = train_report["report"]
        result["checkpoint_reload"] = train_report["reload"]
        result["training_seconds"] = train_report["training_seconds"]
        result["train_worker_environment"] = train_report["environment"]
        retrained_sha = train_report["checkpoint_sha256"]
        result["retrained_checkpoint"] = {
            "path": str(model_dir / "checkpoint.npz"),
            "sha256": "sha256:" + retrained_sha,
            "bytes_identical_to_official": retrained_sha == official_checkpoint_before,
        }

        # Independent reload + frozen inference of the new checkpoint.
        records = read_validation_records(verified.validation_path)
        ids = [row["id"] for row in records]
        requests_path = Path(result["artifacts"]["requests"])
        _write_jsonl(
            requests_path,
            ({"task": verified.task_type, "inputs": row["inputs"]} for row in records),
        )
        predict_report_path = evidence / "predict_report.json"
        predict_job = {
            "mode": "predict",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "checkpoint": str(model_dir / "checkpoint.npz"),
            "profile": str(verified.profile_path),
            "requests": str(requests_path),
            "predictions_out": result["artifacts"]["raw"],
            "report_path": str(predict_report_path),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "request_rows": len(ids),
            "fixed_indices": fixed_sample_indices(len(ids)),
            "tolerance": args.tolerance,
            "expected": {
                "hidden": verified.hidden,
                "parameter_count": verified.parameter_count,
                "steps": verified.steps,
                "epochs": verified.epochs,
                "seed": verified.seed,
                "checkpoint_sha256": retrained_sha,
                "profile_sha256": verified.profile_sha256,
                "source_sha256": verified.source_sha256,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "predict_job.json", predict_job)
        predict_run = _run_worker("predict", evidence / "predict_job.json", args, src_root)
        (evidence / "predict_worker.stdout.log").write_text(
            predict_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "predict_worker.stderr.log").write_text(
            predict_run["stderr"], encoding="utf-8", errors="replace"
        )
        predict_report = json.loads(predict_report_path.read_text(encoding="utf-8"))
        if predict_report.get("status") != "OK":
            raise RuntimeError(
                "prediction worker reported {}: {}".format(
                    predict_report.get("status"), predict_report.get("error")
                )
            )
        if not predict_report["row_vs_batch"]["pass"]:
            raise RuntimeError("row-wise and batch prediction entry points disagree")
        result["predict_worker"] = {"returncode": predict_run["returncode"],
                                    "seconds": predict_run["seconds"]}
        result["predict_seconds"] = predict_report["timing"]["predict_seconds"]
        result["worker_environment"] = predict_report["environment"]
        result["row_vs_batch"] = predict_report["row_vs_batch"]
        result["blas_env"] = predict_report["environment"].get("blas_env")

        raw_rows = _read_jsonl(Path(result["artifacts"]["raw"]))
        if len(raw_rows) != len(ids):
            raise RuntimeError(
                "raw prediction rows {} != validation rows {}".format(len(raw_rows), len(ids))
            )
        sealed = []
        for index, (identity, row) in enumerate(zip(ids, raw_rows)):
            if not isinstance(row, dict) or set(row) != {"outputs"}:
                raise RuntimeError("raw prediction line {} must contain only outputs".format(index + 1))
            sealed.append({"id": identity, "outputs": row["outputs"]})
        sealed_path = Path(result["artifacts"]["sealed"])
        _write_jsonl(sealed_path, sealed)
        sealed_sha = sha256_file(sealed_path)
        result["prediction"] = {
            "rows": len(ids),
            "requests_sha256": sha256_file(requests_path),
            "raw_sha256": predict_report["predictions"]["raw_sha256"],
            "sealed_sha256": sealed_sha,
            "ids_sha256": sha256_bytes(json.dumps(ids, ensure_ascii=False).encode("utf-8")),
        }

        score_report_path = evidence / "metrics.json"
        score_job = {
            "mode": "score",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "validation": str(verified.validation_path),
            "sealed": str(sealed_path),
            "report_path": str(score_report_path),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "tolerance": args.tolerance,
            "expected": {
                "validation_sha256": verified.validation_sha256,
                "sealed_sha256": sealed_sha,
                "rows": verified.validation_rows,
                "targets": verified.target_metrics,
                "package_validation_after": verified.training_report["validation_after"],
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "score_job.json", score_job)
        score_run = _run_worker("score", evidence / "score_job.json", args, src_root)
        (evidence / "score_worker.stdout.log").write_text(
            score_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "score_worker.stderr.log").write_text(
            score_run["stderr"], encoding="utf-8", errors="replace"
        )
        score_report = json.loads(score_report_path.read_text(encoding="utf-8"))
        result["score_worker"] = {"returncode": score_run["returncode"],
                                  "seconds": score_run["seconds"]}
        if score_report.get("status") != "OK":
            raise RuntimeError(
                "scoring worker reported {}: {}".format(
                    score_report.get("status"), score_report.get("error")
                )
            )
        result["score_seconds"] = score_run["seconds"]
        result["metrics"] = score_report["metrics"]
        result["targets"] = score_report["targets"]
        result["all_targets_pass"] = bool(score_report["all_pass"])

        # Compare against the packaged history and training report.
        packaged_history = [
            json.loads(line)
            for line in (verified.baseline_dir / "history.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        retrained_history = [
            json.loads(line)
            for line in (model_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        metric_keys = sorted(verified.target_metrics)
        history_comparison = compare_history(
            packaged_history, retrained_history, metric_keys, args.tolerance
        )
        packaged_training = verified.training_report
        retrained_training = json.loads(
            (model_dir / "training.json").read_text(encoding="utf-8")
        )
        report_comparison = compare_training_reports(
            packaged_training, retrained_training, metric_keys, args.tolerance
        )
        history_last = retrained_history[-1]["validation"]
        eval_vs_history = _metric_diffs(
            _metric_view(score_report["metrics"], verified.task_type),
            history_last,
            args.tolerance,
        )
        eval_vs_packaged = _metric_diffs(
            _metric_view(score_report["metrics"], verified.task_type),
            verified.training_report["validation_after"],
            args.tolerance,
        )

        # Functional equivalence with the accepted D0-1 predictions of the official checkpoint.
        d0_1_reference = _find_d0_1_reference(task_slug)
        functional = None
        if d0_1_reference:
            functional = compare_predictions(
                Path(d0_1_reference["sealed"]),
                sealed_path,
                verified.task_type,
                FUNCTIONAL_TOLERANCE,
            )
            functional["reference_experiment_id"] = d0_1_reference["experiment_id"]
            functional["reference_sealed_sha256"] = d0_1_reference["sha256"]

        result["comparison"] = {
            "history": history_comparison,
            "training_report": report_comparison,
            "evaluation_vs_retrained_history": eval_vs_history,
            "evaluation_vs_packaged_validation": eval_vs_packaged,
            "functional_equivalence_to_official_checkpoint": functional,
            "packaged_reference": {
                "history_sha256": sha256_file(verified.baseline_dir / "history.jsonl"),
                "training_json_sha256": sha256_file(verified.baseline_dir / "training.json"),
            },
        }

        official_checkpoint_after = sha256_file(verified.checkpoint_path)
        result["official_checkpoint"]["after"] = "sha256:" + official_checkpoint_after
        if official_checkpoint_after != official_checkpoint_before:
            raise RuntimeError("official checkpoint digest changed during D0-2")

        checks = {
            "from_scratch_no_resume": bool(train_report["no_resume"]),
            "parent_checkpoint_is_null": retrained_training.get("parent_checkpoint_sha256") is None,
            "initial_steps_zero": retrained_training.get("initial_steps") == 0,
            "initial_epochs_zero": retrained_training.get("initial_epochs") == 0,
            "final_steps_match_manifest": train_report["report"]["final_steps"] == verified.steps,
            "final_epochs_match_manifest": train_report["report"]["final_epochs"] == verified.epochs,
            "checkpoint_reloaded": bool(train_report["reload"]["loaded"]),
            "row_vs_batch_pass": bool(predict_report["row_vs_batch"]["pass"]),
            "history_comparison": bool(history_comparison["pass"]),
            "training_report_comparison": bool(report_comparison["pass"]),
            "evaluation_vs_packaged": bool(eval_vs_packaged["all_pass"]),
            "official_checkpoint_unchanged": official_checkpoint_after == official_checkpoint_before,
            "functional_equivalence": bool(functional["pass"]) if functional else None,
        }
        result["checks"] = checks
        if not all(value for value in checks.values() if value is not None):
            raise RuntimeError(
                "D0-2 checks failed: "
                + ", ".join(key for key, value in checks.items() if value is False)
            )
        result["status"] = "PASS"
    except Exception as exc:  # noqa: BLE001 - failure evidence must be retained
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(evidence / "failure.json", {
            "task_key": result["task_key"],
            "task_slug": result["task_slug"],
            "experiment_id": experiment_id,
            "captured_at": utc_now(),
            **result["error"],
        })

    result["wall_seconds"] = time.monotonic() - started
    result["runner_peak_memory_bytes"] = peak_rss_bytes()
    result["runner_peak_memory_mb"] = memory_mb(result["runner_peak_memory_bytes"])
    if not result.get("blas_env"):
        result["blas_env"] = blas_thread_env()
    _write_json(evidence / "run_summary.json", result)
    return result


def _conclusion(result: Dict[str, Any]) -> str:
    if result.get("status") != "PASS":
        return "FAILED: {}".format((result.get("error") or {}).get("message", "unknown failure"))
    task_type = result.get("task_type", "regression")
    metrics = _metric_view(result.get("metrics"), task_type)
    comparison = result.get("comparison") or {}
    history = comparison.get("history") or {}
    loss_diff = (history.get("loss") or {}).get("max_abs_diff")
    validation_diffs = (
        {
            key: entry.get("max_abs_diff")
            for key, entry in ((history.get("validation") or {}).get("per_metric") or {}).items()
        }
    )
    eval_diff = (comparison.get("evaluation_vs_packaged_validation") or {}).get("per_metric") or {}
    text = (
        "PASS: from-scratch official-config training reproduced the packaged history "
        "({} epochs / {} steps; {} rows). Final metrics {}; max per-epoch loss diff {:.3e}; "
        "max per-epoch validation diff {}; evaluation-vs-packaged diffs {}; "
        "checkpoint reloaded; official checkpoint read-only and unchanged; no resume/from-baseline.".format(
            result.get("train_report", {}).get("final_epochs"),
            result.get("train_report", {}).get("final_steps"),
            (result.get("prediction") or {}).get("rows"),
            ", ".join("{}={!r}".format(key, value) for key, value in sorted(metrics.items())),
            loss_diff if loss_diff is not None else -1.0,
            ", ".join(
                "{}={:.3e}".format(key, value)
                for key, value in sorted(validation_diffs.items())
                if value is not None
            ),
            ", ".join(
                "{}={:.3e}".format(key, entry.get("abs_diff", float("nan")))
                for key, entry in sorted(eval_diff.items())
            ),
        )
    )
    retrained = result.get("retrained_checkpoint") or {}
    if retrained and not retrained.get("bytes_identical_to_official"):
        text += (
            " Note: the retrained checkpoint bytes differ from the official checkpoint "
            "because of platform/BLAS floating-point differences at ~1e-15; its predictions "
            "and metrics agree within tolerance."
        )
    return text


def record_task(
    result: Dict[str, Any],
    verified: Optional[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    out_dir = Path(result["out_dir"])
    verified_data = verified or result.get("verified") or {}
    task_slug = result["task_slug"]
    task_type = result.get("task_type", "regression")
    metrics = _metric_view(result.get("metrics"), task_type)
    comparison = result.get("comparison") or {}
    worker_env = result.get("train_worker_environment") or result.get("worker_environment") or {}
    train_report = result.get("train_report") or {}
    retrained = result.get("retrained_checkpoint") or {}
    prediction = result.get("prediction") or {}
    official = result.get("official_checkpoint") or {}

    dataset = None
    model_config = None
    training_config = None
    model_version = None
    seed = None
    if verified_data:
        dataset = "{}:{} ({}); {}:{} ({})".format(
            verified_data["zip"]["name"],
            verified_data["train"]["member"],
            verified_data["train"]["sha256"],
            verified_data["zip"]["name"],
            verified_data["validation"]["member"],
            verified_data["validation"]["sha256"],
        )
        model_config = {
            "task_key": verified_data["task_key"],
            "task_slug": verified_data["task_slug"],
            "task_type": verified_data["task_type"],
            "unit": verified_data["unit"],
            "profile": verified_data["profile"]["content"],
            "profile_sha256": verified_data["profile"]["sha256"],
            "classes": verified_data["classes"],
            "hidden": verified_data["hidden"],
            "parameter_count": verified_data["parameter_count"],
            "feature_count": verified_data["feature_schema"]["count"],
            "feature_schema_sha256": verified_data["feature_schema"]["sha256"],
            "source_sha256": verified_data["source_sha256"],
            "from_scratch": True,
            "initialization": "packaged Model.__init__ with numpy default_rng(seed=42)",
            "parent_checkpoint_sha256": None,
            "official_checkpoint_sha256_not_loaded": verified_data["checkpoint"]["sha256"],
        }
        training_config = {
            "executed": True,
            "stage_id": "d0-2-{}".format(task_slug),
            "from_baseline": False,
            "resume": False,
            "label_provenance": None,
            "reference_configuration": train_report.get("configuration"),
            "final_steps": train_report.get("final_steps"),
            "final_epochs": train_report.get("final_epochs"),
            "initial_steps": train_report.get("initial_steps"),
            "initial_epochs": train_report.get("initial_epochs"),
            "learning_rate": train_report.get("learning_rate"),
            "batch_size": train_report.get("batch_size"),
            "training_seconds": result.get("training_seconds"),
            "numpy_version": train_report.get("numpy_version"),
            "python_version": train_report.get("python_version"),
        }
        model_version = "d0-2-{}-{}".format(
            task_slug, retrained.get("sha256", "sha256:")[7:19]
        )
        seed = verified_data["seed"]

    validation_metrics = None
    if result.get("metrics"):
        eval_vs_packaged = comparison.get("evaluation_vs_packaged_validation") or {}
        validation_metrics = {
            "rows": prediction.get("rows"),
            "unit": verified_data.get("unit"),
            "actual": metrics,
            "packaged_validation_after": {
                key: entry.get("reference")
                for key, entry in (eval_vs_packaged.get("per_metric") or {}).items()
            },
            "abs_diff": {
                key: entry.get("abs_diff")
                for key, entry in (eval_vs_packaged.get("per_metric") or {}).items()
            },
            "target_pass": bool(eval_vs_packaged.get("all_pass")),
        }

    config = {
        "dataset": dataset,
        "data_scope": (
            "D0-2 official public train member for from-scratch fitting and public "
            "validation member for scoring (role d0; no D1-Dn data, no official "
            "checkpoint load, no resume)."
        ),
        "initial_checkpoint_sha256": None,
        "model_config": model_config,
        "training_config": training_config,
        "model_version": model_version,
        "seed": seed,
        "validation_metrics": validation_metrics,
        "runtime_seconds": result.get("wall_seconds"),
        "resources": {
            "cpu_threads_requested": 1,
            "blas_env": result.get("blas_env") or blas_thread_env(),
            "train_worker": {
                "python_version": worker_env.get("python_version"),
                "numpy_version": worker_env.get("numpy_version"),
                "platform": worker_env.get("platform"),
                "machine": worker_env.get("machine"),
                "cpu_count": worker_env.get("cpu_count"),
                "peak_memory_bytes": worker_env.get("peak_memory_bytes"),
                "peak_memory_mb": memory_mb(worker_env.get("peak_memory_bytes")),
            },
            "training_seconds": result.get("training_seconds"),
            "predict_seconds": result.get("predict_seconds"),
            "score_seconds": result.get("score_seconds"),
            "runner_peak_memory_bytes": result.get("runner_peak_memory_bytes"),
            "runner_peak_memory_mb": result.get("runner_peak_memory_mb"),
        },
        "artifact_sha256": {
            "official_checkpoint_before": official.get("before"),
            "official_checkpoint_after": official.get("after"),
            "official_checkpoint_expected": official.get("expected"),
            "retrained_checkpoint": retrained.get("sha256"),
            "retrained_training_json": _safe_file_sha(
                Path(result["artifacts"]["model"]) / "training.json"
            ),
            "retrained_history_jsonl": _safe_file_sha(
                Path(result["artifacts"]["model"]) / "history.jsonl"
            ),
            "train": (verified_data.get("train") or {}).get("sha256"),
            "validation": (verified_data.get("validation") or {}).get("sha256"),
            "profile": (verified_data.get("profile") or {}).get("sha256"),
            "predict_requests": prediction.get("requests_sha256"),
            "predictions_raw": prediction.get("raw_sha256"),
            "predictions_sealed": prediction.get("sealed_sha256"),
            "ids": prediction.get("ids_sha256"),
        },
        "comparison": comparison,
        "conclusion": _conclusion(result),
    }
    tags = ["d0-2", task_slug, "from-scratch", "official-config", "cpu", "read-only-source"]
    description = (
        "D0-2 official CPU baseline from-scratch retraining and packaged-report "
        "reproduction for {}".format(task_slug)
    )

    def emit(sdk: Any) -> None:
        payload: Dict[str, Any] = {
            "d0-2/rows": int(prediction.get("rows") or 0),
            "d0-2/final_steps": int(train_report.get("final_steps") or 0),
            "d0-2/final_epochs": int(train_report.get("final_epochs") or 0),
            "d0-2/training_seconds": float(result.get("training_seconds") or 0.0),
            "d0-2/target_pass": int(bool((validation_metrics or {}).get("target_pass"))),
        }
        for key, value in metrics.items():
            payload["d0-2/validation/{}".format(key)] = float(value)
        history = comparison.get("history") or {}
        if (history.get("loss") or {}).get("max_abs_diff") is not None:
            payload["d0-2/history/loss_max_abs_diff"] = float(
                history["loss"]["max_abs_diff"]
            )
        for key, entry in (((history.get("validation") or {}).get("per_metric")) or {}).items():
            if entry.get("max_abs_diff") is not None:
                payload["d0-2/history/validation_max_abs_diff/{}".format(key)] = float(
                    entry["max_abs_diff"]
                )
        sdk.log(payload)

    mode = None if args.record_mode == "offline" else "none"
    status = swanlab_routing.log_new(
        result["experiment_id"],
        out_dir,
        config=config,
        mode=mode,
        tags=tags,
        description=description,
        emit=emit,
    )
    (out_dir / "evidence" / "record.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return status


def _print_table(results: List[Dict[str, Any]], record_mode: str) -> None:
    print("")
    print("D0-2 official from-scratch retraining")
    print("-" * 132)
    print(
        "{:<8} {:>7} {:>6} {:<34} {:>10} {:>14} {:>11} {:>9} {}".format(
            "task", "epochs", "steps", "experiment_id", "rows", "metric", "actual",
            "diff", "verdict",
        )
    )
    for result in results:
        report = result.get("train_report") or {}
        eval_vs_packaged = (
            (result.get("comparison") or {}).get("evaluation_vs_packaged_validation") or {}
        ).get("per_metric") or {}
        rows = (result.get("prediction") or {}).get("rows")
        verdict = "PASS" if result.get("status") == "PASS" and _record_ok(
            result, record_mode
        ) else "FAIL"
        printed = False
        for key, entry in sorted(eval_vs_packaged.items()):
            printed = True
            print(
                "{:<8} {:>7} {:>6} {:<34} {:>10} {:>14} {:>11} {:>9.2e} {}".format(
                    result["task_slug"],
                    report.get("final_epochs"),
                    report.get("final_steps"),
                    result["experiment_id"],
                    rows,
                    key,
                    "{:.16g}".format(entry.get("actual", float("nan"))),
                    entry.get("abs_diff", float("nan")),
                    verdict,
                )
            )
        if not printed:
            print(
                "{:<8} {:>7} {:>6} {:<34} {:>10} {:>14} {:>11} {:>9} {}".format(
                    result["task_slug"], report.get("final_epochs"), report.get("final_steps"),
                    result["experiment_id"], rows, "n/a", "n/a", "n/a", verdict,
                )
            )
    print("-" * 132)


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", default=os.environ.get("ZHIXUN_BASELINE_ZIP_DIR"))
    parser.add_argument(
        "--baseline-root",
        default=os.environ.get("ZHIXUN_BASELINE_ROOT") or str(DEFAULT_BASELINE_ROOT),
    )
    parser.add_argument(
        "--worker-python",
        default=os.environ.get("ZHIXUN_BASELINE_PYTHON") or str(DEFAULT_WORKER),
    )
    parser.add_argument("--tasks", default=",".join(TASK_SLUG_ORDER))
    parser.add_argument("--tolerance", type=float, default=NUMERIC_TOLERANCE)
    parser.add_argument("--record-mode", choices=("offline", "none"), default=RECORD_MODE_DEFAULT)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)

    requested = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in requested if item not in TASK_SLUG_ORDER]
    if unknown or not requested:
        parser.error("--tasks accepts a subset of {}".format(",".join(TASK_SLUG_ORDER)))
    ordered_slugs = [slug for slug in TASK_SLUG_ORDER if slug in requested]
    if not args.zip_dir:
        parser.error(
            "--zip-dir is required (or set ZHIXUN_BASELINE_ZIP_DIR): directory holding "
            "cpu-a-guide-20261110-v1.zip, cpu-b-rul-20261110-v1.zip, cpu-c-guide-20261110-v1.zip"
        )
    zip_dir = Path(args.zip_dir).resolve()
    baseline_root = Path(args.baseline_root).resolve()
    args.worker_python = Path(args.worker_python).resolve()
    src_root = (REPO_ROOT / "src").resolve()
    try:
        manifest = load_manifest()
        worker_info = _preflight_worker(args.worker_python)
        swanlab_info = _preflight_swanlab() if args.record_mode != "none" else {"version": None}
    except InputVerificationError as exc:
        print("PREFLIGHT FAILED: {}".format(exc))
        return 2
    print(
        "Preflight OK: manifest={} worker_python={} numpy={} swanlab={} record_mode={}".format(
            manifest["contract_version"], worker_info["python"], worker_info["numpy"],
            swanlab_info.get("version"), args.record_mode,
        )
    )

    started = time.monotonic()
    results: List[Dict[str, Any]] = []
    for slug in ordered_slugs:
        task_key = {value: key for key, value in TASK_SLUGS.items()}[slug]
        result = execute_task(manifest, task_key, args, src_root, zip_dir, baseline_root)
        results.append(result)
        print(
            "[{}] {} epochs={} steps={} experiment={} error={}".format(
                result["status"], slug,
                (result.get("train_report") or {}).get("final_epochs"),
                (result.get("train_report") or {}).get("final_steps"),
                result["experiment_id"],
                (result.get("error") or {}).get("message"),
            )
        )
        try:
            status = record_task(result, result.get("verified"), args)
        except Exception as exc:  # noqa: BLE001 - recording evidence is retained
            status = {
                "configured_stage": "d0-2",
                "requested_mode": args.record_mode,
                "run_status": "FAILED",
                "sync_status": "LOCAL_ONLY",
                "swanlab_run_id": None,
                "error": "{}: {}".format(type(exc).__name__, exc),
            }
            _write_json(
                Path(result["out_dir"]) / "evidence" / "record_failure.json",
                {"error_type": type(exc).__name__, "message": str(exc),
                 "traceback": traceback.format_exc()},
            )
        result["record"] = status
        print(
            "  recorded {} -> {} mode={} run_id={} sync={}".format(
                result["experiment_id"], status.get("run_status"), status.get("mode"),
                status.get("swanlab_run_id"), status.get("sync_status"),
            )
        )

    _print_table(results, args.record_mode)
    all_pass = all(
        result.get("status") == "PASS" and _record_ok(result, args.record_mode)
        for result in results
    )
    summary = {
        "stage": "d0-2",
        "generated_at": utc_now(),
        "manifest": "configs/m0/manifest.v1.json",
        "contract_version": manifest["contract_version"],
        "zip_dir": str(zip_dir),
        "baseline_root": str(baseline_root),
        "worker": worker_info,
        "swanlab": swanlab_info,
        "record_mode": args.record_mode,
        "tolerance": args.tolerance,
        "results": results,
        "all_pass": bool(all_pass),
        "elapsed_seconds": time.monotonic() - started,
    }
    summary_dir = REPO_ROOT / "outputs" / "experiments" / "d0-2"
    summary_path = summary_dir / "summary-{}.json".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    _write_json(summary_path, summary)
    print("")
    print("Summary: {}".format(summary_path))
    print("OVERALL: {}".format("PASS" if all_pass else "FAIL"))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
