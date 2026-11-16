"""D0-1 unified entry: verify, frozen inference, sealed scoring, offline record.

The flow is intentionally narrow and read-only:

1. verify the official ZIP, every declared member, the profile and the packaged
   metric report against ``configs/m0/manifest.v1.json``;
2. hand only ``task`` and ``inputs`` to a fresh isolated worker process that
   loads the original checkpoint through the packaged ``Model.load`` and runs
   the packaged batch entry point;
3. seal the per-sample predictions with their IDs before the scoring side reads
   ``answer``, then re-score with the packaged metric definitions;
4. write the evidence and record the run offline through the active SwanLab
   route in ``outputs/experiments/d0-1/<task>/<experiment_id>/``.

Repeating a task uses a new experiment ID and a new worker process. Fitting,
resuming and writes to the frozen artifacts never happen here.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.telemetry import blas_thread_env, memory_mb, peak_rss_bytes

DEFAULT_BASELINE_ROOT = REPO_ROOT / "outputs" / "d0-1" / "baseline"
DEFAULT_WORKER = REPO_ROOT / (
    ".venv-d01/Scripts/python.exe" if os.name == "nt" else ".venv-d01/bin/python"
)
WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"
TASK_SLUG_ORDER = [slug for _key, slug in TASK_ORDER]
RECORD_MODE_DEFAULT = "offline"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _read_jsonl(path: Path) -> List[Any]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _ensure_utf8() -> None:
    """SwanLab prints Unicode banners; make sure the console can encode them."""

    if os.environ.get("ZHIXUN_D01_UTF8") == "1":
        return
    encoding = (sys.stdout.encoding or "").lower().replace("-", "")
    if encoding == "utf8":
        return
    os.environ["ZHIXUN_D01_UTF8"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


def _worker_env(src_root: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(src_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["BASELINE_CPU_THREADS"] = "1"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    return env


def _run_worker(
    mode: str,
    job_path: Path,
    args: argparse.Namespace,
    src_root: Path,
) -> Dict[str, Any]:
    """Run one isolated worker process (a fresh interpreter per call)."""

    command = [
        str(args.worker_python),
        "-X",
        "utf8",
        "-m",
        WORKER_MODULE,
        mode,
        "--job",
        str(job_path),
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=_worker_env(src_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "isolated {} worker exceeded {:.0f}s".format(mode, args.timeout)
        ) from exc
    seconds = time.monotonic() - started
    result = {
        "mode": mode,
        "command": command,
        "returncode": completed.returncode,
        "seconds": seconds,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError(
            "isolated {} worker failed (exit {}): {}".format(
                mode, completed.returncode, " | ".join(tail)
            )
        )
    return result


def _preflight_worker(worker_python: Path) -> Dict[str, Any]:
    if not worker_python.is_file():
        raise InputVerificationError(
            "Worker Python is missing: {}\nCreate the locked environment with "
            "`python -m venv .venv-d01` and `pip install numpy==1.26.4`.".format(worker_python)
        )
    probe = (
        "import json, platform, sys\n"
        "import numpy\n"
        "print(json.dumps({'python': platform.python_version(),"
        " 'numpy': numpy.__version__, 'implementation': platform.python_implementation()}))\n"
    )
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [str(worker_python), "-X", "utf8", "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )
    if completed.returncode != 0:
        raise InputVerificationError(
            "Cannot probe worker Python {}: {}".format(
                worker_python, (completed.stderr or "").strip().splitlines()[-4:]
            )
        )
    info = json.loads(completed.stdout.strip().splitlines()[-1])
    version = tuple(int(part) for part in info["python"].split(".")[:2])
    if not PYTHON_MIN <= version < PYTHON_MAX:
        raise InputVerificationError(
            "Worker Python {} outside the packaged range {}+..{}".format(
                info["python"], PYTHON_MIN, PYTHON_MAX
            )
        )
    if info["numpy"] != NUMPY_LOCK:
        raise InputVerificationError(
            "Worker NumPy {} must equal the packaged lock {}".format(info["numpy"], NUMPY_LOCK)
        )
    return info


def _preflight_swanlab() -> Dict[str, Any]:
    if importlib.util.find_spec("swanlab") is None:
        raise InputVerificationError(
            "SwanLab is not installed in the runner environment; offline recording is required."
        )
    module = importlib.import_module("swanlab")
    return {"version": getattr(module, "__version__", None)}


def _metric_view(metrics: Optional[Dict[str, Any]], task_type: str) -> Dict[str, float]:
    if not metrics:
        return {}
    keys = ("accuracy", "macro_f1", "macro_f1_fixed6") if task_type == "classification" else ("rmse", "mae")
    return {key: float(metrics[key]) for key in keys if key in metrics}


def _compare_sealed_predictions(
    first: Path, second: Path, task_type: str, tolerance: float
) -> Dict[str, Any]:
    rows_first = _read_jsonl(first)
    rows_second = _read_jsonl(second)
    if len(rows_first) != len(rows_second):
        return {"rows_equal": False, "pass": False,
                "actual_rows": len(rows_first), "repeat_rows": len(rows_second)}
    max_diff = 0.0
    labels_equal = True
    ids_equal = True
    for left, right in zip(rows_first, rows_second):
        if left["id"] != right["id"]:
            ids_equal = False
        if task_type == "classification":
            left_outputs = left["outputs"]
            right_outputs = right["outputs"]
            labels_equal = labels_equal and [item["label"] for item in left_outputs] == [
                item["label"] for item in right_outputs
            ]
            for a, b in zip(left_outputs, right_outputs):
                max_diff = max(max_diff, abs(float(a["score"]) - float(b["score"])))
        else:
            max_diff = max(
                max_diff,
                abs(float(left["outputs"]["value"]) - float(right["outputs"]["value"])),
            )
    passed = ids_equal and labels_equal and max_diff <= tolerance
    return {
        "rows_equal": True,
        "ids_equal": ids_equal,
        "labels_equal": labels_equal,
        "max_abs_value_diff": max_diff,
        "tolerance": tolerance,
        "pass": passed,
    }


def _numeric_metric_diffs(
    first: Optional[Dict[str, Any]], second: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    if not first or not second:
        return {"available": False, "max_abs_diff": None, "pass": False}
    keys = sorted(set(first).intersection(second))
    diffs = {}
    max_diff = 0.0
    for key in keys:
        left, right = first[key], second[key]
        if isinstance(left, (int, float)) and not isinstance(left, bool):
            diff = abs(float(left) - float(right))
            diffs[key] = diff
            max_diff = max(max_diff, diff)
    return {"available": True, "max_abs_diff": max_diff, "per_metric": diffs, "pass": max_diff == 0.0}


def compare_repeats(runs: List[Dict[str, Any]], task_type: str, tolerance: float) -> Dict[str, Any]:
    """Confirm an independent repeat reproduces IDs, predictions and metrics."""

    if len(runs) < 2:
        return {"performed": False, "consistent": None,
                "note": "single run; no independent repeat requested"}
    base = runs[0]
    comparisons = []
    all_consistent = base.get("status") == "PASS"
    for run in runs[1:]:
        entry: Dict[str, Any] = {
            "experiment_id": run["experiment_id"],
            "status": run.get("status"),
            "ids_equal": run.get("prediction", {}).get("ids_sha256")
            == base.get("prediction", {}).get("ids_sha256"),
            "checkpoint_equal": run.get("checkpoint", {}).get("before")
            == base.get("checkpoint", {}).get("before")
            and run.get("checkpoint", {}).get("after")
            == base.get("checkpoint", {}).get("after"),
            "metric_diffs": _numeric_metric_diffs(base.get("metrics"), run.get("metrics")),
        }
        if run.get("status") == "PASS" and base.get("status") == "PASS":
            sealed = _compare_sealed_predictions(
                Path(base["artifacts"]["sealed"]),
                Path(run["artifacts"]["sealed"]),
                task_type,
                tolerance,
            )
            entry["predictions"] = sealed
            entry["sealed_sha_equal"] = (
                base.get("prediction", {}).get("sealed_sha256")
                == run.get("prediction", {}).get("sealed_sha256")
            )
            passed = (
                bool(sealed["pass"])
                and bool(entry["ids_equal"])
                and bool(entry["checkpoint_equal"])
                and bool(entry["metric_diffs"]["pass"])
            )
        else:
            passed = False
            entry["predictions"] = {"pass": False, "reason": "a repeat did not reach PASS"}
        entry["pass"] = passed
        all_consistent = all_consistent and passed
        comparisons.append(entry)
    return {
        "performed": True,
        "consistent": bool(all_consistent),
        "tolerance": tolerance,
        "runs": [run["experiment_id"] for run in runs],
        "comparisons": comparisons,
    }


def _target_metric_summary(
    score_report: Optional[Dict[str, Any]], task_type: str
) -> Optional[Dict[str, Any]]:
    if not score_report:
        return None
    comparison = score_report.get("targets") or {}
    return {
        "actual": _metric_view(score_report.get("metrics"), task_type),
        "target": {key: value["target"] for key, value in comparison.get("per_metric", {}).items()},
        "abs_diff": {key: value["abs_diff"] for key, value in comparison.get("per_metric", {}).items()},
        "all_pass": bool(comparison.get("all_pass")),
        "tolerance": comparison.get("tolerance"),
    }


def execute_repeat(
    manifest: Dict[str, Any],
    task_key: str,
    repeat: int,
    args: argparse.Namespace,
    src_root: Path,
    zip_dir: Path,
    baseline_root: Path,
) -> Dict[str, Any]:
    """Run one isolated verification/prediction/scoring pass into a new run dir."""

    task_slug = TASK_SLUGS[task_key.upper()]
    experiment_id, out_dir = swanlab_routing.new_experiment("d0-1", task_slug)
    artifacts = out_dir / "artifacts"
    evidence = out_dir / "evidence"
    artifacts.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    started = time.monotonic()
    result: Dict[str, Any] = {
        "task_key": task_key.upper(),
        "task_slug": task_slug,
        "repeat": repeat,
        "experiment_id": experiment_id,
        "out_dir": str(out_dir),
        "status": "FAILED",
        "error": None,
        "manifest": str(Path("configs") / "m0" / "manifest.v1.json"),
        "recorded_at": utc_now(),
        "artifacts": {
            "requests": str(artifacts / "predict_requests.jsonl"),
            "raw": str(artifacts / "predictions.raw.jsonl"),
            "sealed": str(artifacts / "predictions.sealed.jsonl"),
        },
        "evidence_dir": str(evidence),
    }
    verified = None
    predict_report = None
    score_report = None
    try:
        verify_started = time.monotonic()
        verified = verify_task(manifest, task_key, zip_dir, baseline_root)
        result["verify_seconds"] = time.monotonic() - verify_started
        result["task_type"] = verified.task_type
        result["unit"] = verified.unit
        result["verified"] = verified.to_json()
        _write_json(evidence / "inputs.json", verified.to_json())

        checkpoint_before = sha256_file(verified.checkpoint_path)
        if checkpoint_before != verified.checkpoint_sha256:
            raise RuntimeError("checkpoint digest changed after verification")
        result["checkpoint"] = {
            "before": "sha256:" + checkpoint_before,
            "after": None,
            "expected": "sha256:" + verified.checkpoint_sha256,
        }

        records = read_validation_records(verified.validation_path)
        ids = [row["id"] for row in records]
        if len(ids) != verified.validation_rows:
            raise RuntimeError(
                "validation rows {} != manifest {}".format(len(ids), verified.validation_rows)
            )
        requests_path = Path(result["artifacts"]["requests"])
        _write_jsonl(
            requests_path,
            ({"task": verified.task_type, "inputs": row["inputs"]} for row in records),
        )
        result["prediction"] = {
            "rows": len(ids),
            "ids_sha256": sha256_bytes(json.dumps(ids, ensure_ascii=False).encode("utf-8")),
            "requests_sha256": sha256_file(requests_path),
            "raw_sha256": None,
            "sealed_sha256": None,
        }

        predict_job_path = evidence / "predict_job.json"
        predict_report_path = evidence / "predict_report.json"
        predict_job = {
            "mode": "predict",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "checkpoint": str(verified.checkpoint_path),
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
                "checkpoint_sha256": verified.checkpoint_sha256,
                "profile_sha256": verified.profile_sha256,
                "source_sha256": verified.source_sha256,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(predict_job_path, predict_job)
        predict_run = _run_worker("predict", predict_job_path, args, src_root)
        (evidence / "predict_worker.stdout.log").write_text(
            predict_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "predict_worker.stderr.log").write_text(
            predict_run["stderr"], encoding="utf-8", errors="replace"
        )
        predict_report = json.loads(predict_report_path.read_text(encoding="utf-8"))
        result["predict_worker"] = {
            "returncode": predict_run["returncode"],
            "seconds": predict_run["seconds"],
        }
        if predict_report.get("status") != "OK":
            raise RuntimeError(
                "prediction worker reported {}: {}".format(
                    predict_report.get("status"), predict_report.get("error")
                )
            )
        if not predict_report["row_vs_batch"]["pass"]:
            raise RuntimeError("row-wise and batch prediction entry points disagree")
        result["predict_seconds"] = predict_report["timing"]["predict_seconds"]
        result["worker"] = predict_report["environment"]
        result["worker"]["peak_memory_mb"] = memory_mb(
            predict_report["environment"].get("peak_memory_bytes")
        )
        result["blas_env"] = predict_report["environment"].get("blas_env")
        result["row_vs_batch"] = predict_report["row_vs_batch"]
        result["model_meta"] = predict_report["model_meta"]
        result["prediction"]["raw_sha256"] = predict_report["predictions"]["raw_sha256"]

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
        result["prediction"]["sealed_sha256"] = sha256_file(sealed_path)

        score_job_path = evidence / "score_job.json"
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
                "sealed_sha256": result["prediction"]["sealed_sha256"],
                "rows": verified.validation_rows,
                "targets": verified.target_metrics,
                "package_validation_after": verified.training_report["validation_after"],
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(score_job_path, score_job)
        score_run = _run_worker("score", score_job_path, args, src_root)
        (evidence / "score_worker.stdout.log").write_text(
            score_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "score_worker.stderr.log").write_text(
            score_run["stderr"], encoding="utf-8", errors="replace"
        )
        score_report = json.loads(score_report_path.read_text(encoding="utf-8"))
        result["score_worker"] = {
            "returncode": score_run["returncode"],
            "seconds": score_run["seconds"],
        }
        if score_report.get("status") != "OK":
            raise RuntimeError(
                "scoring worker reported {}: {}".format(
                    score_report.get("status"), score_report.get("error")
                )
            )
        result["score_seconds"] = score_run["seconds"]
        result["metrics"] = score_report["metrics"]
        result["targets"] = score_report["targets"]
        result["package_validation_after"] = score_report.get("package_validation_after")
        result["all_targets_pass"] = bool(score_report["all_pass"])

        checkpoint_after = sha256_file(verified.checkpoint_path)
        result["checkpoint"]["after"] = "sha256:" + checkpoint_after
        if checkpoint_after != checkpoint_before:
            raise RuntimeError("checkpoint digest changed during the run")
        if not score_report["all_pass"]:
            raise RuntimeError(
                "recomputed metrics differ from the packaged targets by more than {}".format(
                    args.tolerance
                )
            )
        result["status"] = "PASS"
    except Exception as exc:  # noqa: BLE001 - failure evidence is retained
        result["status"] = "FAILED"
        result["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
        _write_json(evidence / "failure.json", {
            "task_key": result["task_key"],
            "task_slug": result["task_slug"],
            "repeat": repeat,
            "experiment_id": experiment_id,
            "captured_at": utc_now(),
            **result["error"],
        })
        if predict_report:
            _write_json(evidence / "predict_report.json", predict_report)
        if score_report:
            _write_json(evidence / "metrics.json", score_report)

    result["wall_seconds"] = time.monotonic() - started
    result["runner_peak_memory_bytes"] = peak_rss_bytes()
    result["runner_peak_memory_mb"] = memory_mb(result["runner_peak_memory_bytes"])
    if not result.get("blas_env"):
        result["blas_env"] = blas_thread_env()
    result["target_summary"] = _target_metric_summary(
        score_report, result.get("task_type", "regression")
    )
    _write_json(out_dir / "evidence" / "run_summary.json", result)
    return result


def _training_report_sha(verified: Dict[str, Any]) -> Optional[str]:
    path = Path(verified["baseline_dir"]) / "training.json"
    return "sha256:" + sha256_file(path) if path.is_file() else None


def _conclusion(run: Dict[str, Any], consistency: Optional[Dict[str, Any]]) -> str:
    if run.get("status") != "PASS":
        message = (run.get("error") or {}).get("message", "unknown failure")
        return "FAILED: {}".format(message)
    metrics = _metric_view(run.get("metrics"), run.get("task_type", "regression"))
    targets = run.get("target_summary") or {}
    metric_text = ", ".join(
        "{}={!r}".format(key, value) for key, value in sorted(metrics.items())
    )
    text = (
        "PASS: read-only frozen inference reproduced the packaged public validation metrics "
        "({} rows; {}); checkpoint unchanged; no fitting or D1-Dn data.".format(
            run["prediction"]["rows"], metric_text
        )
    )
    if targets:
        text += " Absolute target diffs: {}.".format(
            ", ".join(
                "{}={:.3e}".format(key, value)
                for key, value in sorted(targets.get("abs_diff", {}).items())
            )
        )
    if consistency and consistency.get("performed"):
        verdict = "consistent" if consistency.get("consistent") else "INCONSISTENT"
        text += " Independent repeat {}: {}.".format(verdict, ", ".join(consistency["runs"]))
    return text


def record_run(
    run: Dict[str, Any],
    verified: Optional[Dict[str, Any]],
    args: argparse.Namespace,
    consistency: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Write evidence and record the run through the active offline route."""

    out_dir = Path(run["out_dir"])
    verified_data = verified or run.get("verified") or {}
    task_slug = run["task_slug"]
    task_type = run.get("task_type") or (
        "classification" if task_slug == "gas" else "regression"
    )
    metrics = _metric_view(run.get("metrics"), task_type)
    targets = run.get("target_summary") or {}
    worker = run.get("worker") or {}
    prediction = run.get("prediction") or {}
    checkpoint = run.get("checkpoint") or {}
    dataset = None
    if verified_data:
        dataset = "{}:{} ({})".format(
            verified_data["zip"]["name"],
            verified_data["validation"].get("member", "public/validation.jsonl"),
            verified_data["validation"]["sha256"],
        )
    model_config = None
    training_config = None
    model_version = None
    seed = None
    profile_sha = None
    if verified_data:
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
            "checkpoint_sha256": verified_data["checkpoint"]["sha256"],
            "source_sha256": verified_data["source_sha256"],
            "format": (run.get("model_meta") or {}).get("format"),
        }
        report = verified_data.get("training_report") or {}
        training_config = {
            "trained_in_d0_1": False,
            "note": "frozen official reference checkpoint; no fit, resume or optimizer step executed",
            "package_training_report_sha256": _training_report_sha(verified_data),
            "reference_configuration": report.get("configuration"),
            "reference_final_steps": report.get("final_steps"),
            "reference_final_epochs": report.get("final_epochs"),
            "reference_validation_after": report.get("validation_after"),
        }
        model_version = verified_data["model_version"]
        seed = verified_data["seed"]
        profile_sha = verified_data["profile"]["sha256"]

    validation_metrics_payload = None
    if run.get("metrics"):
        validation_metrics_payload = {
            "rows": prediction.get("rows"),
            "unit": verified_data.get("unit"),
            "actual": metrics,
            "target": targets.get("target"),
            "abs_diff": targets.get("abs_diff"),
            "target_pass": bool(targets.get("all_pass")),
        }

    config = {
        "dataset": dataset,
        "data_scope": (
            "D0-1 official public validation member only (role d0_validation; "
            "fit=false, replay=false). No D1-Dn data, no training data fit, "
            "checkpoint read-only."
        ),
        "initial_checkpoint_sha256": checkpoint.get("before"),
        "model_config": model_config,
        "training_config": training_config,
        "model_version": model_version,
        "seed": seed,
        "validation_metrics": validation_metrics_payload,
        "runtime_seconds": run.get("wall_seconds"),
        "resources": {
            "cpu_threads_requested": 1,
            "blas_env": run.get("blas_env") or blas_thread_env(),
            "worker": {
                "python_version": worker.get("python_version"),
                "numpy_version": worker.get("numpy_version"),
                "implementation": worker.get("python_implementation"),
                "platform": worker.get("platform"),
                "machine": worker.get("machine"),
                "cpu_count": worker.get("cpu_count"),
                "peak_memory_bytes": worker.get("peak_memory_bytes"),
                "peak_memory_mb": worker.get("peak_memory_mb"),
            },
            "runner_peak_memory_bytes": run.get("runner_peak_memory_bytes"),
            "runner_peak_memory_mb": run.get("runner_peak_memory_mb"),
            "verify_seconds": run.get("verify_seconds"),
            "predict_seconds": run.get("predict_seconds"),
            "score_seconds": run.get("score_seconds"),
        },
        "artifact_sha256": {
            "checkpoint_before": checkpoint.get("before"),
            "checkpoint_after": checkpoint.get("after"),
            "checkpoint_expected": checkpoint.get("expected"),
            "validation": (verified_data.get("validation") or {}).get("sha256"),
            "profile": profile_sha,
            "predict_requests": prediction.get("requests_sha256"),
            "predictions_raw": prediction.get("raw_sha256"),
            "predictions_sealed": prediction.get("sealed_sha256"),
            "ids": prediction.get("ids_sha256"),
        },
        "conclusion": _conclusion(run, consistency),
        "consistency": consistency,
    }
    tags = ["d0-1", task_slug, "frozen-inference", "cpu", "official-baseline", "read-only"]
    description = (
        "D0-1 frozen official CPU baseline inference and metric recomputation "
        "for {} (repeat {})".format(task_slug, run.get("repeat"))
    )

    def emit(sdk: Any) -> None:
        payload: Dict[str, Any] = {
            "d0-1/rows": int(prediction.get("rows") or 0),
            "d0-1/target_pass": int(bool(targets.get("all_pass"))),
            "d0-1/seconds": float(run.get("wall_seconds") or 0.0),
            "d0-1/worker_peak_memory_mb": float(worker.get("peak_memory_mb") or 0.0),
        }
        for key, value in metrics.items():
            payload["d0-1/validation/{}".format(key)] = float(value)
        for key, value in (targets.get("abs_diff") or {}).items():
            payload["d0-1/target_abs_diff/{}".format(key)] = float(value)
        if consistency and consistency.get("performed"):
            payload["d0-1/repeat/consistent"] = int(bool(consistency.get("consistent")))
        sdk.log(payload)

    mode = None if args.record_mode == "offline" else "none"
    status = swanlab_routing.log_new(
        run["experiment_id"],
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


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else "{:.16g}".format(value)


def _record_ok(run: Dict[str, Any], record_mode: str) -> bool:
    status = (run.get("record") or {}).get("run_status")
    if record_mode == "none":
        return status in (None, "COMPLETED", "SKIPPED_BY_REQUEST")
    return status == "COMPLETED"


def _print_task_table(task_results: List[Dict[str, Any]], record_mode: str) -> None:
    print("")
    print("D0-1 frozen official baseline reproduction")
    print("-" * 118)
    print(
        "{:<8} {:>9} {:>6} {:<34} {:>11} {:>11} {:>7} {}".format(
            "task", "rows", "rep", "experiment_id", "metric", "actual", "diff", "verdict"
        )
    )
    for task in task_results:
        for run in task["runs"]:
            summary = run.get("target_summary") or {}
            actual = (summary.get("actual") or {})
            diffs = (summary.get("abs_diff") or {})
            rows = (run.get("prediction") or {}).get("rows")
            rows_text = "n/a" if rows is None else str(rows)
            verdict = "PASS" if run.get("status") == "PASS" and _record_ok(
                run, record_mode
            ) else "FAIL"
            for metric, value in sorted(actual.items()):
                diff_text = (
                    "{:.2e}".format(diffs[metric]) if metric in diffs else "n/a"
                )
                print(
                    "{:<8} {:>9} {:>6} {:<34} {:>11} {:>11} {:>7} {}".format(
                        run["task_slug"],
                        rows_text,
                        run["repeat"],
                        run["experiment_id"],
                        metric,
                        _fmt(value),
                        diff_text,
                        verdict,
                    )
                )
            if not actual:
                print(
                    "{:<8} {:>9} {:>6} {:<34} {:>11} {:>11} {:>7} {}".format(
                        run["task_slug"], rows_text, run["repeat"],
                        run["experiment_id"], "n/a", "n/a", "n/a", verdict,
                    )
                )
    print("-" * 118)


def _collect_flags(
    task_results: List[Dict[str, Any]], repeat_count: int, record_mode: str
) -> bool:
    all_pass = True
    for task in task_results:
        for run in task["runs"]:
            all_pass = all_pass and run.get("status") == "PASS" and _record_ok(
                run, record_mode
            )
        if repeat_count > 1:
            consistency = task.get("consistency") or {}
            all_pass = all_pass and bool(consistency.get("consistent"))
    return bool(all_pass)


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
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=NUMERIC_TOLERANCE)
    parser.add_argument("--record-mode", choices=("offline", "none"), default=RECORD_MODE_DEFAULT)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args(argv)

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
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
        print("PREFLIGHT FAILED: {}".format(exc), file=sys.stderr)
        return 2
    print(
        "Preflight OK: manifest={} worker_python={} numpy={} swanlab={} record_mode={}".format(
            manifest["contract_version"],
            worker_info["python"],
            worker_info["numpy"],
            swanlab_info.get("version"),
            args.record_mode,
        )
    )

    started = time.monotonic()
    task_results: List[Dict[str, Any]] = []
    for slug in ordered_slugs:
        task_key = {value: key for key, value in TASK_SLUGS.items()}[slug]
        executions: List[Dict[str, Any]] = []
        for repeat in range(1, args.repeats + 1):
            run = execute_repeat(
                manifest, task_key, repeat, args, src_root, zip_dir, baseline_root
            )
            executions.append(run)
            print(
                "[{}] {} repeat {} experiment={} rows={} error={}".format(
                    run["status"],
                    slug,
                    repeat,
                    run["experiment_id"],
                    (run.get("prediction") or {}).get("rows"),
                    (run.get("error") or {}).get("message"),
                )
            )
        consistency = compare_repeats(
            executions,
            "classification" if slug == "gas" else "regression",
            args.tolerance,
        )
        for run in executions:
            Path(run["out_dir"], "consistency.json").write_text(
                json.dumps(consistency, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            try:
                status = record_run(run, run.get("verified"), args, consistency)
            except Exception as exc:  # noqa: BLE001 - recording evidence is retained
                status = {
                    "configured_stage": "d0-1",
                    "requested_mode": args.record_mode,
                    "run_status": "FAILED",
                    "sync_status": "LOCAL_ONLY",
                    "swanlab_run_id": None,
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
                _write_json(
                    Path(run["out_dir"]) / "evidence" / "record_failure.json",
                    {"error_type": type(exc).__name__, "message": str(exc),
                     "traceback": traceback.format_exc()},
                )
            run["record"] = status
            print(
                "  recorded {} -> {} mode={} run_id={} sync={}".format(
                    run["experiment_id"],
                    status.get("run_status"),
                    status.get("mode"),
                    status.get("swanlab_run_id"),
                    status.get("sync_status"),
                )
            )
        pass_flag = (
            all(run.get("status") == "PASS" for run in executions)
            and all(_record_ok(run, args.record_mode) for run in executions)
            and (args.repeats == 1 or bool(consistency.get("consistent")))
        )
        task_results.append({
            "task_key": task_key,
            "task_slug": slug,
            "runs": executions,
            "consistency": consistency,
            "pass": bool(pass_flag),
        })

    _print_task_table(task_results, args.record_mode)
    all_pass = _collect_flags(task_results, args.repeats, args.record_mode)
    summary = {
        "stage": "d0-1",
        "generated_at": utc_now(),
        "manifest": "configs/m0/manifest.v1.json",
        "contract_version": manifest["contract_version"],
        "zip_dir": str(zip_dir),
        "baseline_root": str(baseline_root),
        "worker": worker_info,
        "swanlab": swanlab_info,
        "record_mode": args.record_mode,
        "tolerance": args.tolerance,
        "repeats": args.repeats,
        "tasks": task_results,
        "all_pass": bool(all_pass),
        "elapsed_seconds": time.monotonic() - started,
    }
    summary_dir = REPO_ROOT / "outputs" / "experiments" / "d0-1"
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
