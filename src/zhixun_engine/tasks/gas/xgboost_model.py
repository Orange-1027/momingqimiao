"""气体 XGBoost 异构对照模型（DEV_CONTROL / A_SIMULATED）。

职责：
- 读取官方 A 包气体原始 ``batch{n}.dat``（每行 token[0]=类别 1..6，token[1..128]=``i:value``），
  只允许 batch1–8（batch9/10 为 locked_final，禁止读取）；
- 固定 CPU 预算（``nthread=1``）、固定 seed 与预注册超参训练 XGBoost 多分类；
- 输出与 Lead 冻结口径一致的气体指标：``support_share_c4`` / ``precision_c4`` /
  ``false_alarm_rate_c4`` / ``recall_c4`` / ``class1_recall`` / 固定六类 ``macro_f1``；
- 记录训练/推理耗时与 psutil 峰值内存、可复跑确定性检查。

本模块只用于开发期对照（不是官方制品、不晋升、不写云端）。
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GAS_CLASSES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
FEATURE_COUNT = 128
ALLOWED_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8)
FORBIDDEN_BATCHES = (9, 10)
SOURCE_SUBDIR = "gas+sensor+array+drift+dataset/Dataset"

# 预注册超参（运行前写入 pre_registration.json，运行期不得改）
XGB_PARAMS: Dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": len(GAS_CLASSES),
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 42,
    "eval_metric": "mlogloss",
}
SEED = 42
CPU_THREADS = 1


class GasModelError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_identity() -> Dict[str, Any]:
    import xgboost

    return {
        "library": "xgboost",
        "version": xgboost.__version__,
        "params": dict(XGB_PARAMS),
        "seed": SEED,
        "cpu_threads": CPU_THREADS,
        "device": "cpu",
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_CONTROL",
    }


def batch_path(data_root: Path, batch_number: int) -> Path:
    if batch_number not in ALLOWED_BATCHES or batch_number in FORBIDDEN_BATCHES:
        raise GasModelError(
            "batch {} is outside the allowed read set {}".format(
                batch_number, ALLOWED_BATCHES
            )
        )
    return Path(data_root) / SOURCE_SUBDIR / "batch{}.dat".format(batch_number)


def load_batch(data_root: Path, batch_number: int) -> Dict[str, Any]:
    """Parse one allowed gas batch into 128-dim features and 1..6 labels."""

    path = batch_path(data_root, batch_number)
    if not path.is_file():
        raise GasModelError("missing gas batch file: {}".format(path))
    features: List[List[float]] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, 1):
            tokens = line.strip().split()
            if not tokens:
                continue
            try:
                label = int(tokens[0])
            except ValueError as exc:
                raise GasModelError("line {} has a non-integer label".format(line_number)) from exc
            if label not in GAS_CLASSES:
                raise GasModelError(
                    "line {} label {} outside classes {}".format(line_number, label, GAS_CLASSES)
                )
            row = [float("nan")] * FEATURE_COUNT
            for token in tokens[1:]:
                index_text, value_text = token.split(":", 1)
                index = int(index_text)
                if not 1 <= index <= FEATURE_COUNT:
                    raise GasModelError(
                        "line {} feature index {} out of range".format(line_number, index)
                    )
                if not math.isnan(row[index - 1]):
                    raise GasModelError(
                        "line {} duplicate feature index {}".format(line_number, index)
                    )
                row[index - 1] = float(value_text)
            if any(math.isnan(value) for value in row):
                raise GasModelError("line {} is missing feature values".format(line_number))
            features.append(row)
            labels.append(label)
    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    return {
        "batch": int(batch_number),
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(len(target)),
        "x": matrix,
        "y": target,
        "route_sha256": hashlib.sha256(path.name.encode("utf-8")).hexdigest(),
    }


class RssSampler:
    """Sample this process's RSS in a background thread during fit/predict."""

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            import psutil
        except Exception:  # pragma: no cover
            return
        process = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak_bytes = max(self.peak_bytes, process.memory_info().rss)
            except Exception:
                return
            time.sleep(self.interval)

    def __enter__(self) -> "RssSampler":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def normalize_training_labels(y: np.ndarray) -> np.ndarray:
    """Accept 1..6 official labels or 0..5 class indices; return 0-based indices."""

    values = np.asarray(y, dtype=np.int64)
    unique = sorted(set(int(value) for value in values.tolist()))
    if set(unique).issubset(set(range(len(GAS_CLASSES)))):
        return values
    if set(unique).issubset(set(GAS_CLASSES)):
        return values - 1
    raise GasModelError("training labels must be 0..5 or 1..6, got {}".format(unique))


def train_xgb(
    x: np.ndarray, y: np.ndarray, *, params: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    import xgboost

    matrix = np.asarray(x, dtype=np.float32)
    target = normalize_training_labels(np.asarray(y, dtype=np.int64))
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT or len(matrix) != len(target):
        raise GasModelError("invalid training matrix")
    configured = dict(XGB_PARAMS if params is None else params)
    model = xgboost.XGBClassifier(**configured)
    sampler = RssSampler()
    started = time.perf_counter()
    with sampler:
        model.fit(matrix, target)
    fit_seconds = time.perf_counter() - started
    return {
        "model": model,
        "fit_seconds": fit_seconds,
        "peak_rss_bytes": sampler.peak_bytes or None,
        "n_train": int(len(target)),
        "params": configured,
    }


def predict_proba(model: Any, x: np.ndarray) -> np.ndarray:
    matrix = np.asarray(x, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise GasModelError("invalid prediction matrix")
    probabilities = model.predict_proba(matrix)
    if probabilities.shape != (len(matrix), len(GAS_CLASSES)):
        raise GasModelError("unexpected probability shape {}".format(probabilities.shape))
    if not np.all(np.isfinite(probabilities)) or np.max(np.abs(probabilities.sum(axis=1) - 1)) > 1e-6:
        raise GasModelError("invalid class probabilities")
    return probabilities


def predict_labels(model: Any, x: np.ndarray) -> np.ndarray:
    probabilities = predict_proba(model, x)
    return np.asarray(GAS_CLASSES, dtype=np.int64)[np.argmax(probabilities, axis=1)]


def frozen_gas_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], *, batch: str
) -> Dict[str, Any]:
    """Lead 冻结口径：support_share_c4 / precision_c4 / false_alarm_rate_c4 等。"""

    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != predicted.shape or not len(truth):
        raise GasModelError("metric input shape mismatch")
    n = int(len(truth))
    confusion = np.zeros((len(GAS_CLASSES), len(GAS_CLASSES)), dtype=np.int64)
    for actual, guess in zip(truth.tolist(), predicted.tolist()):
        confusion[GAS_CLASSES.index(actual), GAS_CLASSES.index(guess)] += 1
    support = {str(c): int(np.sum(truth == c)) for c in GAS_CLASSES}
    support4 = support["4"]
    support_share_c4 = support4 / n
    predicted_support4 = int(np.sum(predicted == 4))
    precision_c4 = (
        float(confusion[3, 3]) / predicted_support4 if predicted_support4 else 0.0
    )
    false_alarm_count = int(np.sum((truth != 4) & (predicted == 4)))
    denominator = n - support4
    false_alarm_rate_c4: Optional[float] = (
        false_alarm_count / denominator if denominator else None
    )
    recall_c4: Optional[float] = (
        float(confusion[3, 3]) / support4 if support4 else None
    )
    support1 = support["1"]
    class1_recall: Optional[float] = (
        float(confusion[0, 0]) / support1 if support1 else None
    )
    f1_values = []
    per_class = {}
    for index, label in enumerate(GAS_CLASSES):
        true_positive = int(confusion[index, index])
        predicted_positive = int(np.sum(predicted == label))
        class_support = int(np.sum(truth == label))
        denominator_f1 = predicted_positive + class_support
        f1 = 2.0 * true_positive / denominator_f1 if denominator_f1 else 0.0
        f1_values.append(f1)
        per_class[str(label)] = {
            "support": class_support,
            "predicted_support": predicted_positive,
            "true_positive": true_positive,
            "recall": true_positive / class_support if class_support else None,
            "precision": true_positive / predicted_positive
            if predicted_positive
            else None,
            "f1": f1,
        }
    return {
        "batch": batch,
        "n": n,
        "metric_policy_id": "gas-fixed6-r2",
        "support_share_c4": support_share_c4,
        "precision_c4": precision_c4,
        "false_alarm_rate_c4": false_alarm_rate_c4,
        "recall_c4": recall_c4,
        "class1_recall": class1_recall,
        "macro_f1": float(np.mean(f1_values)),
        "accuracy": float(np.mean(truth == predicted)),
        "support_class4": support4,
        "predicted_support_class4": predicted_support4,
        "false_alarm_count_c4": false_alarm_count,
        "cm_4_4": int(confusion[3, 3]),
        "cm_4_1": int(confusion[3, 0]),
        "cm_1_4": int(confusion[0, 3]),
        "confusion_matrix": {
            "labels": list(GAS_CLASSES),
            "matrix": confusion.tolist(),
            "row_true_col_pred": True,
        },
        "per_class": per_class,
    }


def determinism_check(
    x: np.ndarray, y: np.ndarray, *, repeats: int = 2
) -> Dict[str, Any]:
    """Refit with the same seed/params and require byte-identical predictions."""

    runs = []
    for _ in range(repeats):
        trained = train_xgb(x, y)
        labels = predict_labels(trained["model"], x)
        runs.append(labels)
    equal = all(np.array_equal(runs[0], run) for run in runs[1:])
    return {
        "repeats": repeats,
        "predictions_equal": bool(equal),
        "labels_sha256": hashlib.sha256(runs[0].astype(np.int64).tobytes()).hexdigest(),
    }


__all__ = [
    "GAS_CLASSES",
    "FEATURE_COUNT",
    "ALLOWED_BATCHES",
    "FORBIDDEN_BATCHES",
    "SOURCE_SUBDIR",
    "XGB_PARAMS",
    "GasModelError",
    "model_identity",
    "batch_path",
    "load_batch",
    "train_xgb",
    "predict_proba",
    "predict_labels",
    "frozen_gas_metrics",
    "determinism_check",
    "sha256_file",
]
