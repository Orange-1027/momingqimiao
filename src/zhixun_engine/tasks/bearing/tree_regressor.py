"""轴承 B-RUL 树回归对照（A_SIMULATED / DEV_CONTROL；不晋升、不改正式模型）。

官方 B 包冻结为 34 维 → 分钟 RUL 回归（与 T3 一致）；本模块用 XGBoost 回归器作
异构对照：同一官方切分（按整根轴承分组的 public train 拟合 / public validation 评估，
另有 Bearing1_5 审计、Bearing2_5 门控作为独立设备评估；Bearing3_5 锁定不读）。
指标口径与 T3 一致：RMSE/MAE/overestimate_rate/positive_error_p95，单位分钟。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from zhixun_engine.tasks.bearing import training as btrain

TREE_PARAMS: Dict[str, Any] = {
    "objective": "reg:squarederror",
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 42,
}
SEED = 42
FEATURE_COUNT = 34
# 官方 flatten 顺序：features.horizontal(sorted fields) 然后 features.vertical(sorted fields)
FIELD_ORDER = tuple(sorted(btrain.BEARING_FIELDS))
LOCKED_BEARING = "Bearing3_5"


class BearingTreeError(RuntimeError):
    pass


def model_identity() -> Dict[str, Any]:
    import xgboost

    return {
        "library": "xgboost",
        "version": xgboost.__version__,
        "params": dict(TREE_PARAMS),
        "seed": SEED,
        "cpu_threads": 1,
        "task": "bearing",
        "unit": "minutes",
        "features": FEATURE_COUNT,
        "target": "RUL_minutes = (last_snapshot - snapshot) * 1 minute (frozen regression)",
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_CONTROL",
    }


def feature_vector(record: Any) -> List[float]:
    """Official 34-dim order: horizontal fields (sorted) then vertical fields (sorted)."""

    features = record["inputs"]["features"] if "inputs" in record else record["features"]
    values: List[float] = []
    for channel in btrain.BEARING_CHANNELS:
        channel_features = features[channel]
        for field in FIELD_ORDER:
            values.append(float(channel_features[field]))
    if len(values) != FEATURE_COUNT:
        raise BearingTreeError("expected {} features".format(FEATURE_COUNT))
    return values


def records_to_matrix(records: Sequence[Any]) -> tuple:
    matrix = np.asarray([feature_vector(record) for record in records], dtype=np.float64)
    labels = np.asarray([float(record["answer"]) for record in records], dtype=np.float64)
    return matrix, labels


def train_tree(x: np.ndarray, y: np.ndarray, *,
               params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import xgboost

    matrix = np.asarray(x, dtype=np.float32)
    target = np.asarray(y, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT or len(matrix) != len(target):
        raise BearingTreeError("invalid training matrix")
    configured = dict(TREE_PARAMS if params is None else params)
    model = xgboost.XGBRegressor(**configured)
    started = time.perf_counter()
    model.fit(matrix, target)
    fit_seconds = time.perf_counter() - started
    predictions = np.maximum(0.0, np.asarray(model.predict(matrix), dtype=np.float64))
    return {
        "model": model,
        "fit_seconds": fit_seconds,
        "n_train": int(len(target)),
        "params": configured,
        "train_predictions_min": float(predictions.min()),
        "train_predictions_max": float(predictions.max()),
    }


def predict_nonneg(model: Any, x: np.ndarray) -> np.ndarray:
    matrix = np.asarray(x, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise BearingTreeError("invalid prediction matrix")
    predictions = np.asarray(model.predict(matrix), dtype=np.float64)
    if not np.all(np.isfinite(predictions)):
        raise BearingTreeError("non-finite tree predictions")
    return np.maximum(0.0, predictions)


def metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    return btrain.regression_metrics(predictions, truths)


def determinism_check(x: np.ndarray, y: np.ndarray, *, repeats: int = 2) -> Dict[str, Any]:
    runs = []
    for _ in range(repeats):
        trained = train_tree(x, y)
        runs.append(predict_nonneg(trained["model"], x))
    equal = all(np.array_equal(runs[0], run) for run in runs[1:])
    import hashlib

    return {
        "repeats": repeats,
        "predictions_equal": bool(equal),
        "predictions_sha256": hashlib.sha256(runs[0].astype(np.float64).tobytes()).hexdigest(),
    }


def condition_for_bearing(bearing: str) -> str:
    return btrain.condition_dir_for(bearing)


__all__ = [
    "TREE_PARAMS",
    "SEED",
    "FEATURE_COUNT",
    "FIELD_ORDER",
    "LOCKED_BEARING",
    "BearingTreeError",
    "model_identity",
    "feature_vector",
    "records_to_matrix",
    "train_tree",
    "predict_nonneg",
    "metrics",
    "determinism_check",
    "condition_for_bearing",
]
