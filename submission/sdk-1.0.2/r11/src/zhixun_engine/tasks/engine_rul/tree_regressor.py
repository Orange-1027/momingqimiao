"""发动机 C-RUL 树回归对照（A_SIMULATED / DEV_CONTROL；不晋升、不改正式模型）。

官方 C 包冻结为 24 维 → 循环 RUL 回归；本模块提供 XGBoost 回归器异构对照：
- 单周期输入：24 维官方顺序（sensors[0..20] 然后 settings[0..2]）；
- 30 周期历史摘要：复用 ``tasks/engine_rul/window.py`` 的 170 维摘要（24 特征×7 统计
  + valid_len + is_short），用于单周期 vs 30 周期表示的模型对照（T11）。
指标口径与 T3/T10 一致：RMSE/MAE/overestimate_rate/positive_error_p95，单位 cycles。
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from zhixun_engine.tasks.engine_rul import training as etrain
from zhixun_engine.tasks.engine_rul import window as wd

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
SINGLE_FEATURE_COUNT = 24
SUMMARY_FEATURE_COUNT = wd.SUMMARY_DIM


class EngineTreeError(RuntimeError):
    pass


def model_identity(*, representation: str) -> Dict[str, Any]:
    import xgboost

    features = SUMMARY_FEATURE_COUNT if representation == "window_30_summary" else SINGLE_FEATURE_COUNT
    return {
        "library": "xgboost",
        "version": xgboost.__version__,
        "params": dict(TREE_PARAMS),
        "seed": SEED,
        "cpu_threads": 1,
        "task": "engine",
        "unit": "cycles",
        "representation": representation,
        "features": int(features),
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_CONTROL",
    }


def single_cycle_vector(record: Any) -> List[float]:
    inputs = record["inputs"]
    values = [float(value) for value in inputs["sensors"]] + [
        float(value) for value in inputs["settings"]
    ]
    if len(values) != SINGLE_FEATURE_COUNT:
        raise EngineTreeError("expected 24 single-cycle features")
    return values


def records_to_single_matrix(records: Sequence[Any]) -> tuple:
    matrix = np.asarray([single_cycle_vector(record) for record in records], dtype=np.float64)
    labels = np.asarray([float(record["answer"]) for record in records], dtype=np.float64)
    return matrix, labels


def windows_from_records(
    records: Sequence[Any], *, role: str
) -> Dict[str, Any]:
    """Build causal 30-cycle windows grouped by whole engine (no cross-unit mixing)."""

    grouped: Dict[str, List[wd.EngineCycle]] = {}
    truth_by_engine: Dict[str, Dict[int, float]] = {}
    meta_by_engine: Dict[str, Dict[str, Any]] = {}
    for record in records:
        meta = record["meta"]
        key = wd.unit_key(meta["source_subset"], meta["source_split"], meta["unit"])
        inputs = record["inputs"]
        cycle = int(meta["cycle"])
        grouped.setdefault(key, []).append(
            wd.EngineCycle(
                cycle=cycle,
                features=tuple(float(v) for v in inputs["sensors"])
                + tuple(float(v) for v in inputs["settings"]),
                settings=tuple(float(v) for v in inputs["settings"]),
            )
        )
        truth_by_engine.setdefault(key, {})[cycle] = float(record["answer"])
        meta_by_engine.setdefault(
            key,
            {
                "unit_key": key,
                "subset": meta["source_subset"],
                "unit": int(meta["unit"]),
                "role": meta.get("role") or role,
                "event_id": (meta or {}).get("event_id"),
            },
        )
    features = np.empty((len(records), SUMMARY_FEATURE_COUNT), dtype=np.float64)
    labels = np.empty(len(records), dtype=np.float64)
    row_meta: List[Dict[str, Any]] = []
    position = 0
    for key in sorted(grouped):
        cycles = sorted(grouped[key], key=lambda cycle: cycle.cycle)
        for window in wd.build_windows_full(key, cycles):
            features[position, :] = wd.summary_vector(window)
            labels[position] = float(truth_by_engine[key][window.end_cycle])
            row_meta.append(
                {
                    **meta_by_engine[key],
                    "end_cycle": window.end_cycle,
                    "valid_len": window.valid_len,
                    "is_short": window.is_short,
                }
            )
            position += 1
    if position != len(records):
        raise EngineTreeError(
            "window count {} != eval cycle rows {}".format(position, len(records))
        )
    matrix = features
    if matrix.shape[1] != SUMMARY_FEATURE_COUNT:
        raise EngineTreeError("unexpected summary dimension {}".format(matrix.shape))
    return {
        "x": matrix,
        "y": np.asarray(labels, dtype=np.float64),
        "rows": row_meta,
        "units": sorted(grouped),
    }


def train_tree(x: np.ndarray, y: np.ndarray, *,
               params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import xgboost

    matrix = np.asarray(x, dtype=np.float32)
    target = np.asarray(y, dtype=np.float64)
    if matrix.ndim != 2 or len(matrix) != len(target):
        raise EngineTreeError("invalid training matrix")
    configured = dict(TREE_PARAMS if params is None else params)
    model = xgboost.XGBRegressor(**configured)
    started = time.perf_counter()
    model.fit(matrix, target)
    fit_seconds = time.perf_counter() - started
    return {
        "model": model,
        "fit_seconds": fit_seconds,
        "n_train": int(len(target)),
        "params": configured,
    }


def predict_nonneg(model: Any, x: np.ndarray) -> np.ndarray:
    matrix = np.asarray(x, dtype=np.float32)
    predictions = np.asarray(model.predict(matrix), dtype=np.float64)
    if not np.all(np.isfinite(predictions)):
        raise EngineTreeError("non-finite tree predictions")
    return np.maximum(0.0, predictions)


def metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    return etrain.regression_metrics(predictions, truths)


def group_metrics(
    predictions: Sequence[float],
    truths: Sequence[float],
    groups: Sequence[str],
) -> List[Dict[str, Any]]:
    blocks: Dict[str, List[int]] = {}
    for index, group in enumerate(groups):
        blocks.setdefault(group, []).append(index)
    table = []
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
    for group in sorted(blocks):
        indices = np.asarray(blocks[group], dtype=np.int64)
        table.append({"group": group, "count": int(len(indices)),
                      **metrics(predicted[indices], expected[indices])})
    return table


def determinism_check(x: np.ndarray, y: np.ndarray, *, repeats: int = 2) -> Dict[str, Any]:
    runs = []
    for _ in range(repeats):
        trained = train_tree(x, y)
        runs.append(predict_nonneg(trained["model"], x))
    equal = all(np.array_equal(runs[0], run) for run in runs[1:])
    return {
        "repeats": repeats,
        "predictions_equal": bool(equal),
        "predictions_sha256": hashlib.sha256(runs[0].astype(np.float64).tobytes()).hexdigest(),
    }


__all__ = [
    "TREE_PARAMS",
    "SEED",
    "SINGLE_FEATURE_COUNT",
    "SUMMARY_FEATURE_COUNT",
    "EngineTreeError",
    "model_identity",
    "single_cycle_vector",
    "records_to_single_matrix",
    "windows_from_records",
    "train_tree",
    "predict_nonneg",
    "metrics",
    "group_metrics",
    "determinism_check",
]
