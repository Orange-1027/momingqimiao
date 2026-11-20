"""Isolated NumPy 1.26.4 worker for D0-1 frozen inference and re-scoring.

This module is executed as its own process (one per task and per repeat), so the
three official packages -- whose reference modules share the same names -- never
share an import namespace. The predictor half receives only ``task`` and
``inputs`` requests; the scoring half receives the sealed predictions plus the
public validation file that holds ``answer``. No training step exists here.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REQUESTED_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _REQUESTED_THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_REQUESTED_THREADS)

import numpy as np  # noqa: E402  (thread limits must be set before this import)

from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    compare_metric_block,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
)
from zhixun_engine.tasks.d0_baseline.sampling import (  # noqa: E402
    balanced_weights,
    expected_counts,
    expected_duplication,
    group_counts,
    sample_probabilities,
    summarize_sampling,
)
from zhixun_engine.tasks.d0_baseline.telemetry import (  # noqa: E402
    blas_thread_env,
    peak_rss_bytes,
)


def environment_snapshot() -> Dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "baseline_cpu_threads": _REQUESTED_THREADS,
        "blas_env": blas_thread_env(),
        "peak_memory_bytes": peak_rss_bytes(),
    }


def _check_python_range(job: Dict[str, Any]) -> None:
    expected = job["expected"]
    version = tuple(sys.version_info[:2])
    low = tuple(expected["python_min"])
    high = tuple(expected["python_max"])
    if not low <= version < high:
        raise RuntimeError(
            "Python {}.{} outside locked range {}+..{}".format(
                version[0], version[1], low, high
            )
        )


def _check_numpy(job: Dict[str, Any]) -> None:
    expected = job["expected"].get("numpy_version", "1.26.4")
    if np.__version__ != expected:
        raise RuntimeError(
            "NumPy {} does not match the packaged lock {}".format(np.__version__, expected)
        )


def _load_package(baseline_dir: Path, job: Dict[str, Any]):
    baseline_dir = Path(baseline_dir).resolve()
    if not baseline_dir.is_dir():
        raise RuntimeError("baseline directory is missing: {}".format(baseline_dir))
    resolved = str(baseline_dir)
    if resolved in sys.path:
        sys.path.remove(resolved)
    sys.path.insert(0, resolved)
    try:
        from baselines import data as baseline_data
        from baselines import predict as baseline_predict
        from baselines.model import Model
    except Exception as exc:  # noqa: BLE001 - report the concrete import failure
        raise RuntimeError("cannot import the official baseline package: {}".format(exc))
    for module in (baseline_data, baseline_predict, Model):
        if isinstance(module, type):
            module_file = Path(sys.modules[module.__module__].__file__).resolve()
        else:
            module_file = Path(sys.modules[module.__name__].__file__).resolve()
        if baseline_dir not in module_file.parents:
            raise RuntimeError(
                "loaded module outside the isolated package: {}".format(module_file)
            )
    wanted = job["expected"].get("source_sha256", {})
    loaded = {
        "model.py": Path(sys.modules[Model.__module__].__file__),
        "data.py": Path(baseline_data.__file__),
        "predict.py": Path(baseline_predict.__file__),
    }
    for name, path in loaded.items():
        expected = wanted.get(name)
        if expected and sha256_file(path) != expected:
            raise RuntimeError("loaded {} digest differs from the manifest".format(name))
    return baseline_data, baseline_predict, Model


def _read_requests(path: Path, baseline_data, task_type: str) -> List[Dict[str, Any]]:
    requests: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            request = baseline_data.json_value(line)
            if not isinstance(request, dict) or set(request) - {"task", "inputs"}:
                raise RuntimeError(
                    "request line {} must contain only task and inputs".format(number)
                )
            if "inputs" not in request:
                raise RuntimeError("request line {} misses inputs".format(number))
            if request.get("task", task_type) != task_type:
                raise RuntimeError("request line {} task mismatch".format(number))
            requests.append(request["inputs"])
    return requests


def _batch_outputs(model, matrix) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    scores = model.predict(matrix)
    task = model.meta["task"]
    if task == "classification":
        classes = list(model.meta["classes"])
        if scores.ndim != 2 or scores.shape != (len(matrix), len(classes)):
            raise RuntimeError("unexpected classification output shape {}".format(scores.shape))
        if not np.all(np.isfinite(scores)):
            raise RuntimeError("non-finite classification scores")
        sums = scores.sum(axis=1)
        sum_error = float(np.max(np.abs(sums - 1.0)))
        if sum_error > 1e-9:
            raise RuntimeError("classification probabilities do not sum to one")
        outputs = [
            {"outputs": [{"label": label, "score": float(score)}
                         for label, score in zip(classes, row)]}
            for row in scores
        ]
        checks = {
            "probability_sum_max_abs_error": sum_error,
            "probability_min": float(scores.min()),
            "probability_max": float(scores.max()),
            "classes": classes,
            "column_order": classes,
        }
        return outputs, checks
    if task != "regression":
        raise RuntimeError("unsupported checkpoint task {!r}".format(task))
    values = scores
    if values.ndim != 1:
        raise RuntimeError("unexpected regression output shape {}".format(values.shape))
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite regression predictions")
    if np.any(values < 0):
        raise RuntimeError("regression predictions must be nonnegative")
    outputs = [{"outputs": {"value": float(value)}} for value in values]
    checks = {
        "value_min": float(values.min()),
        "value_max": float(values.max()),
        "value_mean": float(values.mean()),
    }
    return outputs, checks


def _row_vs_batch(model, requests, outputs, indices, baseline_predict, tolerance: float):
    rows = []
    all_pass = True
    task = model.meta["task"]
    classes = list(model.meta["classes"])
    for index in indices:
        row = baseline_predict.predict(model, requests[index])
        batch = outputs[index]["outputs"]
        if task == "classification":
            expected_labels = [item["label"] for item in batch]
            row_labels = [item["label"] for item in row["outputs"]]
            max_diff = max(
                abs(float(a["score"]) - float(b["score"]))
                for a, b in zip(row["outputs"], batch)
            )
            labels_equal = row_labels == expected_labels
            row_argmax = classes[int(np.argmax([item["score"] for item in row["outputs"]]))]
            batch_argmax = classes[int(np.argmax([item["score"] for item in batch]))]
            passed = labels_equal and row_argmax == batch_argmax and max_diff <= tolerance
            rows.append({
                "index": index,
                "labels_equal": labels_equal,
                "argmax_equal": row_argmax == batch_argmax,
                "max_abs_score_diff": max_diff,
                "pass": bool(passed),
            })
        else:
            diff = abs(float(row["outputs"]["value"]) - float(batch["value"]))
            passed = diff <= tolerance
            rows.append({"index": index, "max_abs_value_diff": diff, "pass": bool(passed)})
        all_pass = all_pass and passed
    return {
        "entry_points": {
            "row": "baselines.predict.predict(model, inputs)",
            "batch": "Model.predict(FeatureMatrix)",
        },
        "indices": list(indices),
        "tolerance": tolerance,
        "rows": rows,
        "pass": bool(all_pass),
    }


def run_predict(job: Dict[str, Any]) -> Dict[str, Any]:
    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    baseline_dir = Path(job["baseline_dir"])
    checkpoint = Path(job["checkpoint"])
    profile_path = Path(job["profile"])

    checkpoint_before = sha256_file(checkpoint)
    if checkpoint_before != expected["checkpoint_sha256"]:
        raise RuntimeError("checkpoint digest differs from the manifest before load")

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if sha256_file(profile_path) != expected["profile_sha256"]:
        raise RuntimeError("profile digest differs from the manifest")

    baseline_data, baseline_predict, Model = _load_package(baseline_dir, job)
    started = time.perf_counter()
    model = Model.load(checkpoint)
    load_seconds = time.perf_counter() - started

    meta = model.meta
    if meta["task"] != job["task_type"]:
        raise RuntimeError("checkpoint task mismatch")
    if meta["paths"] != job["feature_paths"]:
        raise RuntimeError("checkpoint feature schema differs from the manifest")
    if meta["classes"] != job["classes"]:
        raise RuntimeError("checkpoint classes differ from the manifest")
    for name in ("hidden", "steps", "epochs", "seed", "parameter_count"):
        if meta.get(name) != expected[name]:
            raise RuntimeError(
                "checkpoint {} mismatch: actual={!r} expected={!r}".format(
                    name, meta.get(name), expected[name]
                )
            )
    if profile.get("hidden") != meta["hidden"] or profile.get("seed") != meta["seed"]:
        raise RuntimeError("profile and checkpoint architecture/seed disagree")
    if job["task_type"] == "classification":
        if meta.get("target_scale") != 1.0 or meta.get("target_mean") != 0.0:
            raise RuntimeError("unexpected classification target scaling")
    else:
        if not (meta.get("target_scale", 0) > 0) or meta.get("target_mean") is None:
            raise RuntimeError("regression target scaling is not checkpointed")

    requests = _read_requests(Path(job["requests"]), baseline_data, job["task_type"])
    if len(requests) != int(job["request_rows"]):
        raise RuntimeError(
            "request row count mismatch: {} != {}".format(len(requests), job["request_rows"])
        )

    rows = []
    reference_paths = None
    for number, inputs in enumerate(requests, 1):
        paths, values = baseline_data.flatten(inputs)
        if reference_paths is None:
            reference_paths = paths
            if paths != meta["paths"]:
                raise RuntimeError(
                    "input feature schema differs from the checkpoint at line {}".format(number)
                )
        elif paths != reference_paths:
            raise RuntimeError("input feature schema changed at line {}".format(number))
        rows.append(values)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.dtype != np.dtype("float64") or not np.all(np.isfinite(matrix)):
        raise RuntimeError("invalid feature matrix")

    predict_started = time.perf_counter()
    outputs, output_checks = _batch_outputs(model, matrix)
    predict_seconds = time.perf_counter() - predict_started

    predictions_path = Path(job["predictions_out"])
    with predictions_path.open("w", encoding="utf-8", newline="\n") as handle:
        for output in outputs:
            handle.write(json.dumps(output, ensure_ascii=False, allow_nan=False) + "\n")

    indices = [int(index) for index in job.get("fixed_indices", [])]
    row_vs_batch = _row_vs_batch(
        model, requests, outputs, indices, baseline_predict, float(job.get("tolerance", 1e-9))
    )
    checkpoint_after = sha256_file(checkpoint)
    if checkpoint_after != checkpoint_before:
        raise RuntimeError("checkpoint was modified during inference")

    return {
        "status": "OK",
        "environment": environment_snapshot(),
        "checkpoint_sha256_before": checkpoint_before,
        "checkpoint_sha256_after": checkpoint_after,
        "model_meta": {
            "format": meta["format"],
            "task": meta["task"],
            "classes": meta["classes"],
            "hidden": meta["hidden"],
            "steps": meta["steps"],
            "epochs": meta["epochs"],
            "seed": meta["seed"],
            "parameter_count": meta["parameter_count"],
            "feature_count": len(meta["paths"]),
            "feature_schema_sha256": sha256_bytes(
                json.dumps(meta["paths"], ensure_ascii=False).encode("utf-8")
            ),
            "target_mean": meta["target_mean"],
            "target_scale": meta["target_scale"],
        },
        "requests": {"rows": len(requests), "feature_schema_sha256": sha256_bytes(
            json.dumps(reference_paths, ensure_ascii=False).encode("utf-8"))},
        "predictions": {
            "rows": len(outputs),
            "raw_sha256": sha256_file(predictions_path),
            **output_checks,
        },
        "row_vs_batch": row_vs_batch,
        "timing": {
            "load_seconds": load_seconds,
            "predict_seconds": predict_seconds,
            "worker_total_seconds": load_seconds + predict_seconds,
        },
    }


def _macro_f1_present(expected: np.ndarray, predicted: np.ndarray, labels: List[str]):
    observed = sorted(set(int(v) for v in expected.tolist()) | set(int(v) for v in predicted.tolist()))
    values = {}
    for label in observed:
        true_positive = np.sum((predicted == label) & (expected == label))
        denominator = np.sum(predicted == label) + np.sum(expected == label)
        values[label] = float(2 * true_positive / denominator) if denominator else 0.0
    return float(np.mean(list(values.values()))) if values else 0.0, values


def run_score(job: Dict[str, Any]) -> Dict[str, Any]:
    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]

    # Hash the exact sealed bytes that will be parsed below, before any metric
    # is computed. A swapped or modified sealed file aborts scoring.
    sealed_raw = read_verified_bytes(
        Path(job["sealed"]), expected["sealed_sha256"], "sealed predictions"
    )
    sealed_sha256 = sha256_bytes(sealed_raw)

    baseline_data, _baseline_predict, _Model = _load_package(Path(job["baseline_dir"]), job)

    validation_path = Path(job["validation"])
    data = baseline_data.read_dataset(
        validation_path, job["task_type"], list(job["classes"])
    )
    if data["paths"] != job["feature_paths"]:
        raise RuntimeError("validation feature schema differs from the manifest")
    if data["sha256"] != "sha256:" + expected["validation_sha256"]:
        raise RuntimeError("validation digest differs from the manifest")
    if len(data["ids"]) != int(expected["rows"]):
        raise RuntimeError("validation row count differs from the manifest")

    sealed: List[Dict[str, Any]] = []
    seen = set()
    for number, line in enumerate(sealed_raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "outputs"}:
            raise RuntimeError("sealed line {} must contain only id and outputs".format(number))
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise RuntimeError("sealed line {} has an invalid or duplicate id".format(number))
        seen.add(identity)
        sealed.append(row)

    ids = list(data["ids"])
    if len(sealed) != len(ids):
        raise RuntimeError(
            "sealed prediction count {} != validation count {}".format(len(sealed), len(ids))
        )
    for index, (row, identity) in enumerate(zip(sealed, ids)):
        if row["id"] != identity:
            raise RuntimeError(
                "sealed prediction id mismatch at position {}: {!r} != {!r}".format(
                    index, row["id"], identity
                )
            )
    alignment = {
        "n_samples": len(ids),
        "predictions": len(sealed),
        "labels": len(ids),
        "ids_ordered_equal": True,
        "ids_sha256": sha256_bytes(json.dumps(ids, ensure_ascii=False).encode("utf-8")),
        "sealed_sha256": sealed_sha256,
        "sealed_sha256_verified_from_read_bytes": True,
        "validation_sha256": data["sha256"],
        "source": "sealed predictions aligned by sample id and original order",
    }

    if job["task_type"] == "classification":
        classes = list(job["classes"])
        scores = []
        for index, row in enumerate(sealed):
            outputs = row["outputs"]
            if not isinstance(outputs, list) or len(outputs) != len(classes):
                raise RuntimeError("sealed line {} has the wrong class column count".format(index + 1))
            labels = [item.get("label") for item in outputs]
            if labels != classes:
                raise RuntimeError("sealed line {} class column order changed".format(index + 1))
            values = [item.get("score") for item in outputs]
            if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
                raise RuntimeError("sealed line {} has non-numeric scores".format(index + 1))
            scores.append([float(value) for value in values])
        matrix = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(matrix)):
            raise RuntimeError("non-finite sealed scores")
        if np.max(np.abs(matrix.sum(axis=1) - 1.0)) > 1e-9:
            raise RuntimeError("sealed probabilities do not sum to one")
        if matrix.min() < 0 or matrix.max() > 1:
            raise RuntimeError("sealed scores outside [0, 1]")
        predicted = np.argmax(matrix, axis=1).astype(np.int64)
        expected_labels = data["y"].astype(np.int64)
        label_field = np.asarray(
            [classes[int(np.argmax([item["score"] for item in row["outputs"]]))] for row in sealed]
        )
        argmax_labels = np.asarray([classes[index] for index in predicted])
        if not np.array_equal(label_field, argmax_labels):
            raise RuntimeError("top label field disagrees with probability argmax")
        accuracy = float(np.mean(predicted == expected_labels))
        present_macro_f1, per_class_f1 = _macro_f1_present(expected_labels, predicted, classes)
        fixed_values = []
        for label_index in range(len(classes)):
            true_positive = np.sum((predicted == label_index) & (expected_labels == label_index))
            denominator = np.sum(predicted == label_index) + np.sum(expected_labels == label_index)
            fixed_values.append(float(2 * true_positive / denominator) if denominator else 0.0)
        fixed_macro_f1 = float(np.mean(fixed_values))
        support = {classes[i]: int(np.sum(expected_labels == i)) for i in range(len(classes))}
        predicted_support = {classes[i]: int(np.sum(predicted == i)) for i in range(len(classes))}
        confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
        for truth, guess in zip(expected_labels.tolist(), predicted.tolist()):
            confusion[truth, guess] += 1
        incomplete = [classes[i] for i in range(len(classes)) if support[classes[i]] == 0]
        metrics = {
            "accuracy": accuracy,
            "macro_f1": present_macro_f1,
            "macro_f1_present_classes": present_macro_f1,
            "macro_f1_fixed6": fixed_macro_f1,
            "per_class_f1_present": {classes[i]: per_class_f1.get(i, 0.0) for i in range(len(classes))},
            "class_support": support,
            "predicted_support": predicted_support,
            "incomplete_classes": incomplete,
            "confusion_matrix": {
                "labels": classes,
                "matrix": confusion.tolist(),
                "row_true_col_pred": True,
            },
            "probability_sum_max_abs_error": float(np.max(np.abs(matrix.sum(axis=1) - 1.0))),
        }
        policy = (
            "Package metric definition: macro-F1 over classes observed in truth or prediction, "
            "accuracy over all rows. Fixed six-class Macro-F1 is also reported for the M0 contract."
        )
    elif job["task_type"] == "regression":
        values = []
        for index, row in enumerate(sealed):
            output = row["outputs"]
            if not isinstance(output, dict) or set(output) != {"value"}:
                raise RuntimeError("sealed line {} must contain outputs.value".format(index + 1))
            value = output["value"]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError("sealed line {} value is not numeric".format(index + 1))
            values.append(float(value))
        predicted = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(predicted)) or np.any(predicted < 0):
            raise RuntimeError("sealed regression values must be finite and nonnegative")
        expected_values = data["y"].astype(np.float64)
        error = predicted - expected_values
        metrics = {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "prediction_min": float(predicted.min()),
            "prediction_max": float(predicted.max()),
            "error_max_abs": float(np.max(np.abs(error))),
            "target_unit": job.get("unit"),
        }
        policy = "Package metric definition: MAE and RMSE in the packaged target unit."
    else:
        raise RuntimeError("unsupported task type {!r}".format(job["task_type"]))

    targets = {name: float(value) for name, value in expected["targets"].items()}
    comparison = compare_metric_block(metrics, targets, float(job["tolerance"]))
    package_validation = expected.get("package_validation_after")
    package_comparison = None
    if package_validation:
        package_comparison = compare_metric_block(
            metrics, {name: float(value) for name, value in package_validation.items()},
            float(job["tolerance"]),
        )

    return {
        "status": "OK",
        "task_key": job["task_key"],
        "task_slug": job["task_slug"],
        "task_type": job["task_type"],
        "unit": job.get("unit"),
        "metric_policy": policy,
        "alignment": alignment,
        "metrics": metrics,
        "targets": comparison,
        "package_validation_after": package_comparison,
        "all_pass": bool(comparison["all_pass"]
                         and (package_comparison is None or package_comparison["all_pass"])),
        "environment": environment_snapshot(),
    }


def _load_train_module(baseline_dir: Path, job: Dict[str, Any]):
    """Import the packaged training module and prove it comes from the task copy."""

    baseline_data, baseline_predict, Model = _load_package(baseline_dir, job)
    try:
        from baselines import train as baseline_train
    except Exception as exc:  # noqa: BLE001 - report the concrete import failure
        raise RuntimeError("cannot import the official training module: {}".format(exc))
    module_file = Path(sys.modules[baseline_train.__name__].__file__).resolve()
    if Path(baseline_dir).resolve() not in module_file.parents:
        raise RuntimeError(
            "training module outside the isolated package: {}".format(module_file)
        )
    expected = job["expected"].get("source_sha256", {}).get("train.py")
    if expected and sha256_file(module_file) != expected:
        raise RuntimeError("loaded train.py digest differs from the manifest")
    return baseline_train, baseline_data, baseline_predict, Model


_SUMMARY_KEYS = ("format", "profile", "task", "numpy_version", "python_version", "machine",
                 "seed", "parameter_count", "input_features", "final_steps", "final_epochs")


def _checkpoint_state(model) -> Dict[str, Any]:
    """Summarize the resumable state that a controlled continuation must preserve."""

    return {
        "steps": int(model.meta["steps"]),
        "epochs": int(model.meta["epochs"]),
        "seed": int(model.meta["seed"]),
        "hidden": int(model.meta["hidden"]),
        "parameter_count": int(model.meta["parameter_count"]),
        "mean_sha256": sha256_bytes(
            np.ascontiguousarray(model.mean, dtype=np.float64).tobytes()
        ),
        "scale_sha256": sha256_bytes(
            np.ascontiguousarray(model.scale, dtype=np.float64).tobytes()
        ),
        "adam_first_abs_sum": float(
            sum(float(np.sum(np.abs(value))) for value in model.first.values())
        ),
        "adam_second_abs_sum": float(
            sum(float(np.sum(np.abs(value))) for value in model.second.values())
        ),
        "target_mean": float(model.meta["target_mean"]),
        "target_scale": float(model.meta["target_scale"]),
    }


def run_train(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run the packaged trainer from scratch (D0-2) or as a controlled continuation (D0-3)."""

    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    continuation = bool(job.get("continuation"))
    epochs = int(job.get("epochs", expected["epochs"] if not continuation else 1))
    if epochs < 1:
        raise RuntimeError("epochs must be positive")
    resume_path = Path(job["resume"]) if job.get("resume") else None
    if continuation:
        if resume_path is None:
            raise RuntimeError("continuation requires the official parent checkpoint")
        if job.get("from_baseline") is not None:
            raise RuntimeError("continuation uses the packaged resume path only")
        if not resume_path.is_file():
            raise RuntimeError("parent checkpoint is missing: {}".format(resume_path))
    elif resume_path is not None or job.get("from_baseline") is not None:
        raise RuntimeError("D0-2 must train from scratch; resume/from-baseline is forbidden")
    output = Path(job["output"])
    if output.exists() or output.is_symlink():
        raise RuntimeError("training output must be a new directory: {}".format(output))
    profile_path = Path(job["profile"])
    train_path = Path(job["train"])
    validation_path = Path(job["validation"])
    if sha256_file(profile_path) != expected["profile_sha256"]:
        raise RuntimeError("profile digest differs from the manifest")
    # Verify the exact bytes the packaged trainer is about to read.
    read_verified_bytes(train_path, expected["train_sha256"], "train dataset")
    read_verified_bytes(validation_path, expected["validation_sha256"], "validation dataset")

    baseline_train, _baseline_data, _baseline_predict, Model = _load_train_module(
        Path(job["baseline_dir"]), job
    )
    parent_state = None
    parent_sha = None
    if continuation:
        parent_sha = sha256_file(resume_path)
        if parent_sha != expected["parent_checkpoint_sha256"]:
            raise RuntimeError(
                "parent checkpoint digest mismatch: actual sha256:{} expected sha256:{}".format(
                    parent_sha, expected["parent_checkpoint_sha256"]
                )
            )
        parent_model = Model.load(resume_path)
        if parent_model.meta["task"] != job["task_type"]:
            raise RuntimeError("parent checkpoint task mismatch")
        if job.get("feature_paths") and parent_model.meta["paths"] != job["feature_paths"]:
            raise RuntimeError("parent checkpoint feature schema differs from the manifest")
        if list(parent_model.meta["classes"]) != list(job.get("classes", [])):
            raise RuntimeError("parent checkpoint classes differ from the profile")
        parent_state = _checkpoint_state(parent_model)
        if (
            parent_state["steps"] != expected["parent_steps"]
            or parent_state["epochs"] != expected["parent_epochs"]
            or parent_state["seed"] != expected["seed"]
            or parent_state["hidden"] != expected["hidden"]
            or parent_state["parameter_count"] != expected["parameter_count"]
        ):
            raise RuntimeError(
                "parent checkpoint metadata differs from the manifest: {}".format(parent_state)
            )
        if parent_state["adam_first_abs_sum"] <= 0 or parent_state["adam_second_abs_sum"] <= 0:
            raise RuntimeError("parent checkpoint is missing Adam moments")
        started = time.perf_counter()
        report = baseline_train.train_run(
            str(profile_path),
            str(train_path),
            str(validation_path),
            output,
            resume=str(resume_path),
            epochs=epochs,
            learning_rate=float(job["learning_rate"]),
            stage_id=job["stage_id"],
            label_provenance=job.get("label_provenance"),
        )
    else:
        started = time.perf_counter()
        report = baseline_train.train_run(
            str(profile_path),
            str(train_path),
            str(validation_path),
            output,
            epochs=epochs,
            stage_id=job["stage_id"],
            label_provenance=job.get("label_provenance"),
        )
    training_seconds = time.perf_counter() - started

    for key, value in (
        ("final_steps", expected["steps"]),
        ("final_epochs", expected["epochs"]),
        ("seed", expected["seed"]),
        ("parameter_count", expected["parameter_count"]),
        ("train_rows", expected["train_rows"]),
        ("validation_rows", expected["validation_rows"]),
        ("profile_sha256", "sha256:" + expected["profile_sha256"]),
        ("train_sha256", "sha256:" + expected["train_sha256"]),
        ("validation_sha256", "sha256:" + expected["validation_sha256"]),
    ):
        if report.get(key) != value:
            raise RuntimeError(
                "training report {} mismatch: actual={!r} expected={!r}".format(
                    key, report.get(key), value
                )
            )
    if continuation:
        for key, value in (
            ("initial_steps", expected["parent_steps"]),
            ("initial_epochs", expected["parent_epochs"]),
            ("parent_checkpoint_sha256", "sha256:" + parent_sha),
            ("learning_rate", float(job["learning_rate"])),
            ("batch_size", expected["batch_size"]),
        ):
            if report.get(key) != value:
                raise RuntimeError(
                    "continuation report {} mismatch: actual={!r} expected={!r}".format(
                        key, report.get(key), value
                    )
                )
    else:
        for key, value in (
            ("initial_steps", 0),
            ("initial_epochs", 0),
            ("parent_checkpoint_sha256", None),
        ):
            if report.get(key) != value:
                raise RuntimeError(
                    "training report {} mismatch: actual={!r} expected={!r}".format(
                        key, report.get(key), value
                    )
                )
        if "learning_rate" in expected and report.get("learning_rate") != expected["learning_rate"]:
            raise RuntimeError("training report learning_rate mismatch")
        if "batch_size" in expected and report.get("batch_size") != expected["batch_size"]:
            raise RuntimeError("training report batch_size mismatch")
    configuration = report.get("configuration") or {}
    if configuration.get("hidden") != expected["hidden"]:
        raise RuntimeError("training report hidden width mismatch")
    if configuration.get("requested_epochs") != epochs:
        raise RuntimeError("training report requested_epochs mismatch")
    if list(configuration.get("classes", [])) != list(expected.get("classes", [])):
        raise RuntimeError("training report classes mismatch")
    if report.get("source_sha256") != {
        name: "sha256:" + value for name, value in sorted(expected["source_sha256"].items())
    }:
        raise RuntimeError("training report source digests differ from the manifest")

    checkpoint = output / "checkpoint.npz"
    if not checkpoint.is_file():
        raise RuntimeError("training did not produce checkpoint.npz")
    checkpoint_sha256 = sha256_file(checkpoint)
    if report.get("checkpoint_sha256") != "sha256:" + checkpoint_sha256:
        raise RuntimeError("training report checkpoint digest does not match the saved file")
    reloaded = Model.load(checkpoint)
    if (
        reloaded.meta["steps"] != expected["steps"]
        or reloaded.meta["epochs"] != expected["epochs"]
        or reloaded.meta["seed"] != expected["seed"]
        or reloaded.meta["task"] != job["task_type"]
    ):
        raise RuntimeError("reloaded checkpoint metadata differs from the training report")
    if job.get("feature_paths") and reloaded.meta["paths"] != job["feature_paths"]:
        raise RuntimeError("reloaded checkpoint feature schema differs from the manifest")
    if list(reloaded.meta["classes"]) != list(job.get("classes", [])):
        raise RuntimeError("reloaded checkpoint classes differ from the profile")
    if job["task_type"] == "regression" and not reloaded.meta.get("target_scale", 0) > 0:
        raise RuntimeError("reloaded regression checkpoint misses target scaling")
    candidate_state = _checkpoint_state(reloaded)
    if continuation:
        if candidate_state["mean_sha256"] != parent_state["mean_sha256"] or (
            candidate_state["scale_sha256"] != parent_state["scale_sha256"]
        ):
            raise RuntimeError("continuation changed the fitted normalization state")
        if (
            candidate_state["target_mean"] != parent_state["target_mean"]
            or candidate_state["target_scale"] != parent_state["target_scale"]
        ):
            raise RuntimeError("continuation changed the target scaling")
        if reloaded.meta["learning_rate"] != float(job["learning_rate"]):
            raise RuntimeError("reloaded checkpoint learning rate differs from the request")
        if reloaded.meta["batch_size"] != expected["batch_size"]:
            raise RuntimeError("continuation must keep the packaged batch size")
        if candidate_state["adam_first_abs_sum"] <= 0 or candidate_state["adam_second_abs_sum"] <= 0:
            raise RuntimeError("candidate checkpoint is missing Adam moments")

    history_path = output / "history.jsonl"
    history_rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(history_rows) != epochs:
        raise RuntimeError(
            "history rows {} != executed epochs {}".format(len(history_rows), epochs)
        )

    return {
        "status": "OK",
        "report": report,
        "checkpoint_sha256": checkpoint_sha256,
        "training_seconds": training_seconds,
        "environment": environment_snapshot(),
        "continuation": continuation,
        "no_resume": not continuation,
        "executed_epochs": epochs,
        "label_provenance": report.get("label_provenance"),
        "parent": {
            "used": continuation,
            "path": str(resume_path) if resume_path else None,
            "sha256": "sha256:" + parent_sha if parent_sha else None,
            "state": parent_state,
        },
        "candidate_state": candidate_state,
        "reload": {
            "loaded": True,
            "checkpoint": str(checkpoint),
            "sha256": checkpoint_sha256,
            "meta": {
                "format": reloaded.meta["format"],
                "task": reloaded.meta["task"],
                "classes": reloaded.meta["classes"],
                "hidden": reloaded.meta["hidden"],
                "steps": reloaded.meta["steps"],
                "epochs": reloaded.meta["epochs"],
                "seed": reloaded.meta["seed"],
                "parameter_count": reloaded.meta["parameter_count"],
                "feature_count": len(reloaded.meta["paths"]),
                "target_mean": reloaded.meta["target_mean"],
                "target_scale": reloaded.meta["target_scale"],
                "learning_rate": reloaded.meta["learning_rate"],
                "batch_size": reloaded.meta["batch_size"],
            },
        },
        "history_rows": len(history_rows),
        "artifacts": {
            "checkpoint": str(checkpoint),
            "training_json": str(output / "training.json"),
            "history_jsonl": str(history_path),
        },
    }


def _train_groups(job: Dict[str, Any], data: Dict[str, Any]) -> List[str]:
    """Derive the sampling groups from the packaged train file only."""

    task_type = job["task_type"]
    if task_type == "classification":
        classes = list(job["classes"])
        return [classes[int(value)] for value in data["y"]]
    if job["task_slug"] != "bearing":
        raise RuntimeError("no sampling groups registered for {}".format(job["task_slug"]))
    train_path = Path(job["train"])
    raw = read_verified_bytes(train_path, job["expected"]["train_sha256"], "train dataset")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if [row.get("id") for row in rows] != list(data["ids"]):
        raise RuntimeError("train row order differs from the parsed dataset")
    groups = []
    for row in rows:
        meta = row.get("meta") or {}
        bearing = meta.get("bearing")
        if not isinstance(bearing, str) or not bearing:
            raise RuntimeError("bearing group missing in train meta")
        groups.append(bearing)
    return groups


def _draw_sampling(
    spec: Dict[str, Any], groups: List[str], training_rows: int
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply the registered sampling formula deterministically."""

    strategy = spec.get("strategy")
    seed = int(spec["seed"])
    draws = int(spec.get("draws", training_rows))
    if draws != training_rows:
        raise RuntimeError(
            "registered per-epoch sample count {} must equal the packaged train rows {} "
            "to keep the update budget identical".format(draws, training_rows)
        )
    if strategy == "none":
        indices = np.arange(training_rows, dtype=np.int64)
        counts = group_counts(groups)
        summary = {
            "strategy": "none",
            "seed": seed,
            "cap": None,
            "draws": draws,
            "training_rows": training_rows,
            "groups": len(counts),
            "unique_rows_sampled": training_rows,
            "sampled_rows": training_rows,
            "duplicate_draws": 0,
            "coverage": 1.0,
            "effective_sample_size": float(training_rows),
            "group_table": {
                name: {
                    "train_rows": counts[name],
                    "sampled_draws": counts[name],
                    "sampled_share": counts[name] / training_rows,
                    "sampled_duplication": 1.0,
                }
                for name in sorted(counts)
            },
        }
    else:
        if strategy not in ("class_balanced", "bearing_balanced"):
            raise RuntimeError("unknown sampling strategy {!r}".format(strategy))
        cap = float(spec["cap"])
        counts = group_counts(groups)
        weights = balanced_weights(counts, cap)
        probabilities = sample_probabilities(groups, weights)
        rng = np.random.default_rng(seed)
        indices = rng.choice(
            training_rows, size=draws, replace=True, p=np.asarray(probabilities)
        ).astype(np.int64)
        summary = summarize_sampling(
            strategy=strategy,
            seed=seed,
            cap=cap,
            draws=draws,
            groups=groups,
            sampled_indices=indices.tolist(),
            training_rows=training_rows,
        )
        summary["expected_counts"] = expected_counts(counts, weights, draws)
        summary["expected_duplication"] = expected_duplication(counts, weights, draws)
    summary["per_epoch_samples"] = draws
    summary["indices_sha256"] = sha256_bytes(
        np.asarray(indices, dtype=np.int64).tobytes()
    )
    return indices, summary


def run_sample_plan(job: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic sampling plan without training (cross-process comparison)."""

    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    baseline_data, _baseline_predict, _Model = _load_package(Path(job["baseline_dir"]), job)
    train_path = Path(job["train"])
    data = baseline_data.read_dataset(train_path, job["task_type"], list(job["classes"]))
    if data["sha256"] != "sha256:" + expected["train_sha256"]:
        raise RuntimeError("train digest differs from the manifest")
    if len(data["ids"]) != int(expected["train_rows"]):
        raise RuntimeError("train row count differs from the manifest")
    groups = _train_groups(job, data)
    _indices, summary = _draw_sampling(job["sampling"], groups, len(data["ids"]))
    return {
        "status": "OK",
        "sampling": summary,
        "indices_sha256": summary["indices_sha256"],
        "environment": environment_snapshot(),
    }


def run_sampled_train(job: Dict[str, Any]) -> Dict[str, Any]:
    """Controlled continuation with the registered capped balanced sampler.

    The packaged ``Model.fit`` / normalization / Adam state and the packaged
    metric function are used unchanged; only the per-epoch training array is
    drawn by the registered sampler.
    """

    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    if not job.get("continuation"):
        raise RuntimeError("sampled_train requires a continuation from the official checkpoint")
    resume_path = Path(job["resume"])
    output = Path(job["output"])
    if output.exists() or output.is_symlink():
        raise RuntimeError("training output must be a new directory: {}".format(output))
    profile_path = Path(job["profile"])
    train_path = Path(job["train"])
    validation_path = Path(job["validation"])
    if sha256_file(profile_path) != expected["profile_sha256"]:
        raise RuntimeError("profile digest differs from the manifest")
    read_verified_bytes(train_path, expected["train_sha256"], "train dataset")
    read_verified_bytes(validation_path, expected["validation_sha256"], "validation dataset")

    baseline_train, baseline_data, _baseline_predict, Model = _load_train_module(
        Path(job["baseline_dir"]), job
    )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    train_data = baseline_data.read_dataset(train_path, job["task_type"], list(job["classes"]))
    if train_data["sha256"] != "sha256:" + expected["train_sha256"]:
        raise RuntimeError("train digest differs from the manifest")
    if len(train_data["ids"]) != int(expected["train_rows"]):
        raise RuntimeError("train row count differs from the manifest")
    validation = baseline_data.read_dataset(
        validation_path, job["task_type"], list(job["classes"]), train_data["paths"]
    )
    if validation["sha256"] != "sha256:" + expected["validation_sha256"]:
        raise RuntimeError("validation digest differs from the manifest")
    if len(validation["ids"]) != int(expected["validation_rows"]):
        raise RuntimeError("validation row count differs from the manifest")

    groups = _train_groups(job, train_data)
    plan_started = time.perf_counter()
    indices, sampling_summary = _draw_sampling(
        job["sampling"], groups, len(train_data["ids"])
    )
    sampling_seconds = time.perf_counter() - plan_started

    parent_sha = sha256_file(resume_path)
    if parent_sha != expected["parent_checkpoint_sha256"]:
        raise RuntimeError(
            "parent checkpoint digest mismatch: actual sha256:{} expected sha256:{}".format(
                parent_sha, expected["parent_checkpoint_sha256"]
            )
        )
    model = Model.load(resume_path)
    if (
        model.meta["task"] != job["task_type"]
        or model.meta["steps"] != expected["parent_steps"]
        or model.meta["epochs"] != expected["parent_epochs"]
        or model.meta["seed"] != expected["seed"]
        or model.meta["hidden"] != expected["hidden"]
        or model.meta["parameter_count"] != expected["parameter_count"]
    ):
        raise RuntimeError("parent checkpoint metadata differs from the manifest")
    if job.get("feature_paths") and model.meta["paths"] != job["feature_paths"]:
        raise RuntimeError("parent checkpoint feature schema differs from the manifest")
    if list(model.meta["classes"]) != list(job["classes"]):
        raise RuntimeError("parent checkpoint classes differ from the profile")
    if model.meta["batch_size"] != expected["batch_size"]:
        raise RuntimeError("parent checkpoint batch size differs from the packaged profile")
    parent_state = _checkpoint_state(model)
    if parent_state["adam_first_abs_sum"] <= 0 or parent_state["adam_second_abs_sum"] <= 0:
        raise RuntimeError("parent checkpoint is missing Adam moments")
    model.meta["profile"] = profile["profile"]
    if job["task_slug"] == "bearing":
        model.meta["target_unit"] = "minutes"
    model.meta["learning_rate"] = float(job["learning_rate"])
    model.validate()

    validation_before = baseline_train.metrics(model, validation)
    started = time.perf_counter()
    loss = model.fit(
        train_data["x"][indices], train_data["y"][indices], 1
    )[0]
    training_seconds = time.perf_counter() - started
    expected_increment = int(
        np.ceil(len(train_data["ids"]) / model.meta["batch_size"])
    )
    if model.meta["steps"] != expected["parent_steps"] + expected_increment:
        raise RuntimeError(
            "sampled training step increment mismatch: {} != {}".format(
                model.meta["steps"], expected["parent_steps"] + expected_increment
            )
        )
    if model.meta["epochs"] != expected["parent_epochs"] + 1:
        raise RuntimeError("sampled training epoch increment mismatch")
    validation_after = baseline_train.metrics(model, validation)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sampled-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        checkpoint_sha256 = sha256_file(checkpoint)
        source_sha256 = {
            name: "sha256:" + value for name, value in sorted(expected["source_sha256"].items())
        }
        report = {
            "format": "contest.cpu-baseline-report.v1",
            "profile": profile["profile"],
            "task": job["task_type"],
            "purpose": "development_reference",
            "official_scoring_ready": False,
            "device": "cpu",
            "cpu_threads_requested": _REQUESTED_THREADS,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "stage_id": job["stage_id"],
            "seed": model.meta["seed"],
            "parameter_count": model.meta["parameter_count"],
            "input_features": len(model.meta["paths"]),
            "train_rows": len(train_data["ids"]),
            "validation_rows": len(validation["ids"]),
            "train_sha256": train_data["sha256"],
            "validation_sha256": validation["sha256"],
            "profile_sha256": "sha256:" + sha256_file(profile_path),
            "parent_checkpoint_sha256": "sha256:" + parent_sha,
            "checkpoint_sha256": "sha256:" + checkpoint_sha256,
            "initial_steps": expected["parent_steps"],
            "initial_epochs": expected["parent_epochs"],
            "final_steps": model.meta["steps"],
            "final_epochs": model.meta["epochs"],
            "training_seconds": training_seconds,
            "learning_rate": model.meta["learning_rate"],
            "batch_size": model.meta["batch_size"],
            "validation_before": validation_before,
            "validation_after": validation_after,
            "configuration": {
                "hidden": model.meta["hidden"],
                "activation": "tanh",
                "optimizer": "Adam",
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_epsilon": 1e-8,
                "gradient_clip_norm": 5.0,
                "feature_clip": [-10.0, 10.0],
                "normalization": "initial_training_mean_std",
                "learning_rate": model.meta["learning_rate"],
                "batch_size": model.meta["batch_size"],
                "requested_epochs": 1,
                "classes": model.meta["classes"],
            },
            "source_sha256": source_sha256,
            "sampler": "capped_balanced_v1",
            "sampling": sampling_summary,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (staging / "training.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with (staging / "history.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(
                json.dumps({
                    "stage_id": job["stage_id"],
                    "seed": model.meta["seed"],
                    "epoch": model.meta["epochs"],
                    "step": model.meta["steps"],
                    "loss": loss,
                    "validation": validation_after,
                }, allow_nan=False) + "\n"
            )
        os.replace(staging, output)

    checkpoint = output / "checkpoint.npz"
    reloaded = Model.load(checkpoint)
    candidate_state = _checkpoint_state(reloaded)
    if candidate_state["mean_sha256"] != parent_state["mean_sha256"] or (
        candidate_state["scale_sha256"] != parent_state["scale_sha256"]
    ):
        raise RuntimeError("sampled continuation changed the fitted normalization state")
    if (
        candidate_state["target_mean"] != parent_state["target_mean"]
        or candidate_state["target_scale"] != parent_state["target_scale"]
    ):
        raise RuntimeError("sampled continuation changed the target scaling")
    if reloaded.meta["batch_size"] != expected["batch_size"]:
        raise RuntimeError("sampled continuation must keep the packaged batch size")
    if candidate_state["adam_first_abs_sum"] <= 0 or candidate_state["adam_second_abs_sum"] <= 0:
        raise RuntimeError("candidate checkpoint is missing Adam moments")

    return {
        "status": "OK",
        "report": report,
        "checkpoint_sha256": checkpoint_sha256,
        "training_seconds": training_seconds,
        "sampling_seconds": sampling_seconds,
        "sampling": sampling_summary,
        "environment": environment_snapshot(),
        "continuation": True,
        "executed_epochs": 1,
        "parent": {
            "used": True,
            "path": str(resume_path),
            "sha256": "sha256:" + parent_sha,
            "state": parent_state,
        },
        "candidate_state": candidate_state,
        "reload": {
            "loaded": True,
            "checkpoint": str(checkpoint),
            "sha256": checkpoint_sha256,
            "meta": dict(reloaded.meta),
        },
        "artifacts": {
            "checkpoint": str(checkpoint),
            "training_json": str(output / "training.json"),
            "history_jsonl": str(output / "history.jsonl"),
        },
    }


def _parse_sealed_predictions(
    sealed_raw: bytes, ids: List[str], task_type: str, classes: List[str], tolerance: float
) -> Dict[str, Any]:
    """Parse a digest-verified sealed prediction file and align it by sample id."""

    sealed: List[Dict[str, Any]] = []
    seen = set()
    for number, line in enumerate(sealed_raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "outputs"}:
            raise RuntimeError("sealed line {} must contain only id and outputs".format(number))
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise RuntimeError("sealed line {} has an invalid or duplicate id".format(number))
        seen.add(identity)
        sealed.append(row)
    if len(sealed) != len(ids):
        raise RuntimeError(
            "sealed prediction count {} != validation count {}".format(len(sealed), len(ids))
        )
    for index, (row, identity) in enumerate(zip(sealed, ids)):
        if row["id"] != identity:
            raise RuntimeError(
                "sealed prediction id mismatch at position {}: {!r} != {!r}".format(
                    index, row["id"], identity
                )
            )
    if task_type == "classification":
        scores = []
        for index, row in enumerate(sealed):
            outputs = row["outputs"]
            if not isinstance(outputs, list) or len(outputs) != len(classes):
                raise RuntimeError("sealed line {} has the wrong class column count".format(index + 1))
            if [item.get("label") for item in outputs] != list(classes):
                raise RuntimeError("sealed line {} class column order changed".format(index + 1))
            values = [item.get("score") for item in outputs]
            if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
                raise RuntimeError("sealed line {} has non-numeric scores".format(index + 1))
            scores.append([float(value) for value in values])
        matrix = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(matrix)):
            raise RuntimeError("non-finite sealed scores")
        if np.any(matrix < 0) or np.any(matrix > 1):
            raise RuntimeError("sealed scores outside [0, 1]")
        if float(np.max(np.abs(matrix.sum(axis=1) - 1.0))) > tolerance:
            raise RuntimeError("sealed probabilities do not sum to one")
        return {
            "kind": "classification",
            "matrix": matrix,
            "predicted": np.argmax(matrix, axis=1).astype(np.int64),
            "rows": len(sealed),
        }
    if task_type != "regression":
        raise RuntimeError("unsupported task type {!r}".format(task_type))
    values = []
    for index, row in enumerate(sealed):
        output = row["outputs"]
        if not isinstance(output, dict) or set(output) != {"value"}:
            raise RuntimeError("sealed line {} must contain outputs.value".format(index + 1))
        value = output["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError("sealed line {} value is not numeric".format(index + 1))
        values.append(float(value))
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise RuntimeError("sealed regression values must be finite and nonnegative")
    return {"kind": "regression", "values": array, "rows": len(sealed)}


def _classification_metrics(
    expected_labels: np.ndarray, predicted: np.ndarray, classes: List[str]
) -> Dict[str, Any]:
    expected_labels = expected_labels.astype(np.int64)
    predicted = predicted.astype(np.int64)
    n = len(expected_labels)
    fixed_f1 = []
    per_class: Dict[str, Any] = {}
    for index, label in enumerate(classes):
        true_positive = int(np.sum((predicted == index) & (expected_labels == index)))
        predicted_positive = int(np.sum(predicted == index))
        support = int(np.sum(expected_labels == index))
        denominator = predicted_positive + support
        false_negative = support - true_positive
        precision = true_positive / predicted_positive if predicted_positive else None
        recall = true_positive / support if support else None
        f1 = float(2 * true_positive / denominator) if denominator else 0.0
        fixed_f1.append(f1)
        per_class[label] = {
            "support": support,
            "predicted_support": predicted_positive,
            "true_positive": true_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    present = [label for label in classes if per_class[label]["support"] > 0]
    present_macro = float(np.mean([per_class[label]["f1"] for label in present])) if present else 0.0
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for truth, guess in zip(expected_labels.tolist(), predicted.tolist()):
        confusion[truth, guess] += 1
    return {
        "n_samples": n,
        "n_correct": int(np.sum(predicted == expected_labels)),
        "accuracy": float(np.mean(predicted == expected_labels)),
        "macro_f1_fixed6": float(np.mean(fixed_f1)),
        "macro_f1_present_classes": present_macro,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(classes),
            "matrix": confusion.tolist(),
            "row_true_col_pred": True,
        },
    }


def _regression_metrics(values: np.ndarray, expected: np.ndarray) -> Dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    error = values - expected
    positive = np.maximum(error, 0.0)
    return {
        "n_samples": int(len(values)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "max_abs_error": float(np.max(np.abs(error))),
        "overestimate_count": int(np.sum(error > 0)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_error_p95": float(np.percentile(positive, 95)),
        "positive_error_p99": float(np.percentile(positive, 99)),
    }


def _extract_groups(
    job: Dict[str, Any], rows: List[Dict[str, Any]]
) -> List[Dict[str, Optional[str]]]:
    """Extract pre-registered comparison groups from the public validation rows."""

    task_type = job["task_type"]
    groups: List[Dict[str, Optional[str]]] = []
    if task_type == "classification":
        for row in rows:
            answer = row.get("answer")
            groups.append({"group": answer, "condition": None, "unit": None})
        return groups
    condition_map = {
        "Bearing1": "35Hz12kN",
        "Bearing2": "37.5Hz11kN",
        "Bearing3": "40Hz10kN",
    }
    for row in rows:
        meta = row.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError("validation row {} misses meta".format(row.get("id")))
        if job["task_slug"] == "bearing":
            bearing = meta.get("bearing")
            if not isinstance(bearing, str) or not bearing:
                raise RuntimeError("bearing group missing in meta")
            condition = None
            for prefix, value in condition_map.items():
                if bearing.startswith(prefix):
                    condition = value
                    break
            groups.append({"group": bearing, "condition": condition, "unit": bearing})
        elif job["task_slug"] == "engine":
            subset = meta.get("source_subset")
            unit = meta.get("unit")
            if not isinstance(subset, str) or not subset:
                raise RuntimeError("engine source_subset missing in meta")
            groups.append({
                "group": subset,
                "condition": None,
                "unit": "{}_u{}".format(subset, unit),
            })
        else:
            raise RuntimeError("unsupported task slug {!r}".format(job["task_slug"]))
    return groups


def _group_regression(
    reference: np.ndarray,
    candidate: np.ndarray,
    expected: np.ndarray,
    group_values: List[Optional[str]],
    *,
    with_risk: bool,
) -> List[Dict[str, Any]]:
    blocks = []
    for key in sorted({value for value in group_values if value is not None}):
        mask = np.asarray([value == key for value in group_values], dtype=bool)
        if not np.any(mask):
            continue
        ref_block = _regression_metrics(reference[mask], expected[mask])
        cand_block = _regression_metrics(candidate[mask], expected[mask])
        delta = {
            "rmse": cand_block["rmse"] - ref_block["rmse"],
            "rmse_relative": (cand_block["rmse"] - ref_block["rmse"]) / ref_block["rmse"]
            if ref_block["rmse"] else None,
            "mae": cand_block["mae"] - ref_block["mae"],
            "mae_relative": (cand_block["mae"] - ref_block["mae"]) / ref_block["mae"]
            if ref_block["mae"] else None,
        }
        block = {
            "group": key,
            "count": int(np.sum(mask)),
            "reference": ref_block,
            "candidate": cand_block,
            "delta": delta,
        }
        if with_risk:
            block["delta"].update({
                "overestimate_rate_pp": 100.0
                * (cand_block["overestimate_rate"] - ref_block["overestimate_rate"]),
                "positive_error_p95": cand_block["positive_error_p95"]
                - ref_block["positive_error_p95"],
                "positive_error_p95_relative": (
                    cand_block["positive_error_p95"] - ref_block["positive_error_p95"]
                )
                / ref_block["positive_error_p95"]
                if ref_block["positive_error_p95"]
                else None,
            })
        blocks.append(block)
    return blocks


def run_paired(job: Dict[str, Any]) -> Dict[str, Any]:
    """Paired comparison of a candidate against the accepted D0-1 frozen reference."""

    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    tolerance = float(job.get("tolerance", 1e-9))
    reference_raw = read_verified_bytes(
        Path(job["reference_sealed"]), expected["reference_sealed_sha256"],
        "reference sealed predictions",
    )
    candidate_raw = read_verified_bytes(
        Path(job["candidate_sealed"]), expected["candidate_sealed_sha256"],
        "candidate sealed predictions",
    )
    validation_raw = read_verified_bytes(
        Path(job["validation"]), expected["validation_sha256"], "validation dataset"
    )
    baseline_data, _baseline_predict, _Model = _load_package(Path(job["baseline_dir"]), job)
    data = baseline_data.read_dataset(job["validation"], job["task_type"], list(job["classes"]))
    if data["paths"] != job["feature_paths"]:
        raise RuntimeError("validation feature schema differs from the manifest")
    if data["sha256"] != "sha256:" + expected["validation_sha256"]:
        raise RuntimeError("validation digest differs from the manifest")
    if len(data["ids"]) != int(expected["rows"]):
        raise RuntimeError("validation row count differs from the manifest")
    rows = [json.loads(line) for line in validation_raw.decode("utf-8").splitlines() if line.strip()]
    ids = list(data["ids"])
    if [row.get("id") for row in rows] != ids:
        raise RuntimeError("validation row order differs from the parsed dataset")
    groups = _extract_groups(job, rows)
    expected_values = data["y"]

    reference = _parse_sealed_predictions(reference_raw, ids, job["task_type"], list(job["classes"]), tolerance)
    candidate = _parse_sealed_predictions(candidate_raw, ids, job["task_type"], list(job["classes"]), tolerance)

    alignment = {
        "n_samples": len(ids),
        "ids_ordered_equal": True,
        "ids_sha256": sha256_bytes(json.dumps(ids, ensure_ascii=False).encode("utf-8")),
        "reference_sealed_sha256": sha256_bytes(reference_raw),
        "candidate_sealed_sha256": sha256_bytes(candidate_raw),
        "sealed_sha256_verified_from_read_bytes": True,
        "validation_sha256": data["sha256"],
    }

    if job["task_type"] == "classification":
        ref_metrics = _classification_metrics(expected_values, reference["predicted"], list(job["classes"]))
        cand_metrics = _classification_metrics(expected_values, candidate["predicted"], list(job["classes"]))
        ref_correct = reference["predicted"] == expected_values.astype(np.int64)
        cand_correct = candidate["predicted"] == expected_values.astype(np.int64)
        groups_out = []
        for label in job["classes"]:
            ref_block = ref_metrics["per_class"][label]
            cand_block = cand_metrics["per_class"][label]
            groups_out.append({
                "group": label,
                "support": ref_block["support"],
                "reference": {
                    "recall": ref_block["recall"],
                    "precision": ref_block["precision"],
                    "f1": ref_block["f1"],
                },
                "candidate": {
                    "recall": cand_block["recall"],
                    "precision": cand_block["precision"],
                    "f1": cand_block["f1"],
                },
                "delta": {
                    "recall": None if ref_block["recall"] is None or cand_block["recall"] is None
                    else cand_block["recall"] - ref_block["recall"],
                    "f1": cand_block["f1"] - ref_block["f1"],
                },
            })
        paired = {
            "n_correct_reference": int(np.sum(ref_correct)),
            "n_correct_candidate": int(np.sum(cand_correct)),
            "n_became_correct": int(np.sum(~ref_correct & cand_correct)),
            "n_became_wrong": int(np.sum(ref_correct & ~cand_correct)),
            "n_unchanged_correct": int(np.sum(ref_correct & cand_correct)),
            "n_unchanged_wrong": int(np.sum(~ref_correct & ~cand_correct)),
        }
        overall_delta = {
            "accuracy": cand_metrics["accuracy"] - ref_metrics["accuracy"],
            "macro_f1_fixed6": cand_metrics["macro_f1_fixed6"] - ref_metrics["macro_f1_fixed6"],
            "macro_f1_present_classes": cand_metrics["macro_f1_present_classes"]
            - ref_metrics["macro_f1_present_classes"],
        }
        reference_block = ref_metrics
        candidate_block = cand_metrics
        metric_policy = (
            "Classification: fixed six-class Macro-F1 (labels fixed, average=macro, "
            "zero_division=0), Accuracy, per-class recall and support. Macro-F1 over "
            "present classes is auxiliary."
        )
    elif job["task_type"] == "regression":
        values_ref = reference["values"]
        values_cand = candidate["values"]
        expected_values = expected_values.astype(np.float64)
        ref_metrics = _regression_metrics(values_ref, expected_values)
        cand_metrics = _regression_metrics(values_cand, expected_values)
        group_keys = [
            ("group", [item["group"] for item in groups]),
            ("condition", [item["condition"] for item in groups]),
        ]
        if job["task_slug"] == "engine":
            group_keys.append(("unit", [item["unit"] for item in groups]))
        group_tables = {
            name: _group_regression(
                values_ref, values_cand, expected_values, values,
                with_risk=(job["task_slug"] == "engine"),
            )
            for name, values in group_keys
        }
        ref_abs = np.abs(values_ref - expected_values)
        cand_abs = np.abs(values_cand - expected_values)
        paired = {
            "mean_abs_error_delta": float(np.mean(cand_abs) - np.mean(ref_abs)),
            "n_abs_error_improved": int(np.sum(cand_abs < ref_abs)),
            "n_abs_error_worsened": int(np.sum(cand_abs > ref_abs)),
            "n_abs_error_equal": int(np.sum(cand_abs == ref_abs)),
        }
        overall_delta = {
            "rmse": cand_metrics["rmse"] - ref_metrics["rmse"],
            "rmse_relative": (cand_metrics["rmse"] - ref_metrics["rmse"]) / ref_metrics["rmse"]
            if ref_metrics["rmse"] else None,
            "mae": cand_metrics["mae"] - ref_metrics["mae"],
            "mae_relative": (cand_metrics["mae"] - ref_metrics["mae"]) / ref_metrics["mae"]
            if ref_metrics["mae"] else None,
            "overestimate_rate_pp": 100.0
            * (cand_metrics["overestimate_rate"] - ref_metrics["overestimate_rate"]),
            "positive_error_p95": cand_metrics["positive_error_p95"]
            - ref_metrics["positive_error_p95"],
            "positive_error_p95_relative": (
                cand_metrics["positive_error_p95"] - ref_metrics["positive_error_p95"]
            ) / ref_metrics["positive_error_p95"]
            if ref_metrics["positive_error_p95"]
            else None,
        }
        reference_block = ref_metrics
        candidate_block = cand_metrics
        groups_out = group_tables
        metric_policy = (
            "Regression: RMSE primary, MAE auxiliary, in the packaged unit; groups as "
            "pre-registered; overestimate rate and positive-error P95 reported for the "
            "engine lifetime overestimation risk."
        )
    else:
        raise RuntimeError("unsupported task type {!r}".format(job["task_type"]))

    return {
        "status": "OK",
        "task_key": job["task_key"],
        "task_slug": job["task_slug"],
        "task_type": job["task_type"],
        "unit": job.get("unit"),
        "metric_policy": metric_policy,
        "alignment": alignment,
        "reference": reference_block,
        "candidate": candidate_block,
        "groups": groups_out,
        "delta": {"overall": overall_delta, "groups": groups_out},
        "paired": paired,
        "environment": environment_snapshot(),
    }


def run_inspect(job: Dict[str, Any]) -> Dict[str, Any]:
    """Digest-gate and load one artifact with the packaged ``Model.load``."""

    _check_python_range(job)
    _check_numpy(job)
    expected = job["expected"]
    checkpoint = Path(job["checkpoint"])
    checkpoint_sha256 = sha256_file(checkpoint)
    # Digest gate: the wrong-digest rejection check uses this same path.
    read_verified_bytes(checkpoint, expected["checkpoint_sha256"], "checkpoint")
    _baseline_data, _baseline_predict, Model = _load_package(
        Path(job["baseline_dir"]), job
    )
    model = Model.load(checkpoint)
    meta = model.meta
    feature_schema_sha256 = sha256_bytes(
        json.dumps(meta["paths"], ensure_ascii=False).encode("utf-8")
    )
    checks = {
        "task": meta["task"] == expected["task_type"],
        "classes": list(meta["classes"]) == list(expected.get("classes", [])),
        "steps": meta["steps"] == expected["steps"],
        "epochs": meta["epochs"] == expected["epochs"],
        "seed": meta["seed"] == expected.get("seed"),
        "parameter_count": meta["parameter_count"] == expected.get("parameter_count"),
        "feature_count": len(meta["paths"]) == expected.get("feature_count"),
        "feature_schema": expected.get("feature_schema_sha256") is None
        or feature_schema_sha256 == expected["feature_schema_sha256"],
        "paths": expected.get("feature_paths") is None
        or meta["paths"] == expected["feature_paths"],
        "format": meta["format"] == "contest.cpu-mlp.v1",
        "unit": expected.get("unit") is None
        or (
            expected["unit"] == "minutes" and meta.get("target_unit") == "minutes"
        )
        or (expected["unit"] == "class" and meta["task"] == "classification")
        or (
            expected["unit"] == "cycles"
            and meta["task"] == "regression"
            and float(meta.get("target_scale", 0)) > 0
        ),
        "finite_state": bool(
            np.all(np.isfinite(model.mean))
            and np.all(np.isfinite(model.scale))
            and all(np.all(np.isfinite(value)) for value in model.params.values())
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(
            "artifact metadata checks failed: "
            + ", ".join(key for key, value in checks.items() if not value)
        )
    return {
        "status": "OK",
        "checkpoint_sha256": checkpoint_sha256,
        "bytes": checkpoint.stat().st_size,
        "checks": checks,
        "meta": {
            "format": meta["format"],
            "task": meta["task"],
            "classes": meta["classes"],
            "hidden": meta["hidden"],
            "steps": meta["steps"],
            "epochs": meta["epochs"],
            "seed": meta["seed"],
            "parameter_count": meta["parameter_count"],
            "feature_count": len(meta["paths"]),
            "feature_schema_sha256": feature_schema_sha256,
            "target_unit": meta.get("target_unit"),
            "target_mean": meta["target_mean"],
            "target_scale": meta["target_scale"],
            "learning_rate": meta.get("learning_rate"),
            "batch_size": meta.get("batch_size"),
            "profile": meta.get("profile"),
        },
        "environment": environment_snapshot(),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("predict", "score", "train", "paired", "sample_plan", "sampled_train", "inspect"),
    )
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    report_path = Path(job["report_path"])
    started = time.monotonic()
    try:
        if args.mode == "predict":
            report = run_predict(job)
        elif args.mode == "train":
            report = run_train(job)
        elif args.mode == "sampled_train":
            report = run_sampled_train(job)
        elif args.mode == "sample_plan":
            report = run_sample_plan(job)
        elif args.mode == "inspect":
            report = run_inspect(job)
        elif args.mode == "paired":
            report = run_paired(job)
        else:
            report = run_score(job)
    except Exception as exc:  # noqa: BLE001 - failure evidence must be retained
        report = {
            "status": "FAILED",
            "mode": args.mode,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "environment": environment_snapshot(),
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": "FAILED", "error": str(exc)}), flush=True)
        return 1
    report["elapsed_seconds"] = time.monotonic() - started
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "OK", "mode": args.mode, "report": str(report_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
