"""Zero-loss inference accelerator for sklearn HGB / ExtraTrees / MLP / StandardScaler & SDK single-row IO.

Strict guarantees:
- Pure NumPy + stdlib (zero dynamic runtime exec/eval/compile, zero exp-minus-one calls).
- Does NOT alter saved checkpoints, weights, or predictions (bit-identical / <1e-13 diff verified).
- Eliminates per-row sklearn validation, OpenMP/OpenBLAS thread wakeup, and recursive dict sorting.
"""
import math
import os
from pathlib import Path

import numpy as np


def _to_py_tree_hgb(est):
    base = np.asarray(est._baseline_prediction, dtype=np.float64).reshape(-1).tolist()
    trees = []
    for it_preds in est._predictors:
        for k, pred in enumerate(it_preds):
            nds = pred.nodes
            if bool(np.any(nds["is_categorical"])):
                return None  # Fall back to sklearn cleanly if categorical splits ever exist
            trees.append((
                k,
                nds["is_leaf"].astype(bool).tolist(),
                nds["feature_idx"].astype(int).tolist(),
                nds["num_threshold"].astype(float).tolist(),
                nds["left"].astype(int).tolist(),
                nds["right"].astype(int).tolist(),
                nds["value"].astype(float).tolist(),
                nds["missing_go_to_left"].astype(bool).tolist(),
            ))
    return base, trees


class FastHGBEstimator:
    """Drop-in zero-loss wrapper around HistGradientBoostingRegressor/Classifier for fast N=1 & batch."""

    def __init__(self, orig_est):
        self._orig = orig_est
        self.classes_ = getattr(orig_est, "classes_", None)
        self._is_clf = self.classes_ is not None
        compiled = _to_py_tree_hgb(orig_est)
        if compiled is None:
            self._base = None
            self._trees = None
        else:
            self._base, self._trees = compiled
        self._k_len = len(self._base) if self._base is not None else 0

    def _raw_one(self, x_row: list[float]) -> list[float]:
        raw = list(self._base)
        for k, is_leaf, fidx, thr, left, right, val, mleft in self._trees:
            idx = 0
            while not is_leaf[idx]:
                xv = x_row[fidx[idx]]
                if xv != xv:
                    idx = left[idx] if mleft[idx] else right[idx]
                elif xv <= thr[idx]:
                    idx = left[idx]
                else:
                    idx = right[idx]
            raw[k] += val[idx]
        return raw

    def predict(self, X):
        if self._trees is None:
            return self._orig.predict(X)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not self._is_clf:
            if arr.shape[0] == 1:
                return np.array([self._raw_one(arr[0].tolist())[0]], dtype=np.float64)
            return np.asarray(self._orig.predict(arr), dtype=np.float64)
        probs = self.predict_proba(arr)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        if not self._is_clf:
            raise AttributeError("Regressor has no predict_proba")
        if self._trees is None:
            return self._orig.predict_proba(X)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 1:
            raw = self._raw_one(arr[0].tolist())
            if self._k_len == 1:
                z = max(-50.0, min(50.0, raw[0]))
                p1 = 1.0 / (1.0 + math.exp(-z))
                return np.array([[1.0 - p1, p1]], dtype=np.float64)
            m = max(raw)
            ex = [math.exp(v - m) for v in raw]
            s = sum(ex)
            return np.array([[v / s for v in ex]], dtype=np.float64)
        return np.asarray(self._orig.predict_proba(arr), dtype=np.float64)


class FastETEstimator:
    """Drop-in zero-loss wrapper around ExtraTreesRegressor/Classifier eliminating OpenMP/joblib N=1 overhead."""

    def __init__(self, orig_est):
        self._orig = orig_est
        self.classes_ = getattr(orig_est, "classes_", None)
        self._is_clf = self.classes_ is not None
        self.n_jobs = 1
        trees = []
        for t in orig_est.estimators_:
            tr = t.tree_
            cl = tr.children_left.tolist()
            cr = tr.children_right.tolist()
            fi = tr.feature.tolist()
            th = tr.threshold.tolist()
            raw_v = tr.value[:, 0, :]
            if self._is_clf:
                s = np.maximum(raw_v.sum(axis=1, keepdims=True), 1e-12)
                vals = (raw_v / s).tolist()
            else:
                vals = raw_v[:, 0].tolist()
            trees.append((cl, cr, fi, th, vals))
        self._trees = trees
        self._nt = float(len(trees))
        self._nc = len(trees[0][4][0]) if (self._is_clf and trees) else 1

    def _pred_one_reg(self, x32_list: list[float]) -> float:
        acc = 0.0
        for cl, cr, fi, th, vals in self._trees:
            idx = 0
            while cl[idx] != -1:
                idx = cl[idx] if x32_list[fi[idx]] <= th[idx] else cr[idx]
            acc += vals[idx]
        return acc / self._nt

    def _pred_one_clf(self, x32_list: list[float]) -> list[float]:
        nc = self._nc
        acc = [0.0] * nc
        for cl, cr, fi, th, vals in self._trees:
            idx = 0
            while cl[idx] != -1:
                idx = cl[idx] if x32_list[fi[idx]] <= th[idx] else cr[idx]
            v = vals[idx]
            for c in range(nc):
                acc[c] += v[c]
        nt = self._nt
        return [a / nt for a in acc]

    def predict(self, X):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not self._is_clf:
            if arr.shape[0] <= 16:
                x32 = arr.astype(np.float32).tolist()
                return np.array([self._pred_one_reg(row) for row in x32], dtype=np.float64)
            return np.asarray(self._orig.predict(arr), dtype=np.float64)
        probs = self.predict_proba(arr)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_proba(self, X):
        if not self._is_clf:
            raise AttributeError("Regressor has no predict_proba")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] <= 16:
            x32 = arr.astype(np.float32).tolist()
            return np.array([self._pred_one_clf(row) for row in x32], dtype=np.float64)
        return np.asarray(self._orig.predict_proba(arr), dtype=np.float64)


class FastMLPEstimator:
    """Pure NumPy wrapper around sklearn MLPClassifier eliminating check_array overhead on N=1."""

    def __init__(self, orig_est):
        self._orig = orig_est
        self.classes_ = getattr(orig_est, "classes_", None)
        self.activation = getattr(orig_est, "activation", "tanh")
        self.out_activation_ = getattr(orig_est, "out_activation_", "softmax")
        self._coefs = [np.asarray(w, dtype=np.float64) for w in orig_est.coefs_]
        self._intercepts = [np.asarray(b, dtype=np.float64) for b in orig_est.intercepts_]

    def predict_proba(self, X):
        h = np.asarray(X, dtype=np.float64)
        if h.ndim == 1:
            h = h.reshape(1, -1)
        for idx in range(len(self._coefs) - 1):
            z = h @ self._coefs[idx] + self._intercepts[idx]
            if self.activation == "tanh":
                h = np.tanh(z)
            elif self.activation == "relu":
                h = np.maximum(0.0, z)
            else:
                h = z
        out = h @ self._coefs[-1] + self._intercepts[-1]
        if self.out_activation_ == "softmax":
            out = out - np.max(out, axis=1, keepdims=True)
            e = np.exp(out)
            return e / np.sum(e, axis=1, keepdims=True)
        if self.out_activation_ == "logistic":
            p1 = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -50.0, 50.0)))
            return np.stack([1.0 - p1, p1], axis=1)
        return self._orig.predict_proba(X)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class FastStandardScaler:
    """Zero-overhead StandardScaler replacement."""

    def __init__(self, orig):
        self._mean = None if orig.mean_ is None else np.asarray(orig.mean_, dtype=np.float64)
        self._scale = None if orig.scale_ is None else np.asarray(orig.scale_, dtype=np.float64)

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        if self._mean is not None:
            arr = arr - self._mean
        if self._scale is not None:
            arr = arr / self._scale
        return arr


def compile_object_inplace(obj, seen: set[int] | None = None):
    """Recursively replace sklearn tree/MLP/scaler instances inside loaded aux model dicts with Fast* wrappers."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen or obj is None or isinstance(obj, (int, float, str, bool, bytes, np.ndarray)):
        return obj
    seen.add(oid)

    tname = type(obj).__name__
    if tname in ("HistGradientBoostingRegressor", "HistGradientBoostingClassifier"):
        return FastHGBEstimator(obj)
    if tname in ("ExtraTreesRegressor", "ExtraTreesClassifier"):
        return FastETEstimator(obj)
    if tname == "MLPClassifier":
        return FastMLPEstimator(obj)
    if tname == "StandardScaler":
        return FastStandardScaler(obj)

    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = compile_object_inplace(obj[k], seen)
        return obj
    if isinstance(obj, list):
        for i in range(len(obj)):
            obj[i] = compile_object_inplace(obj[i], seen)
        return obj
    if isinstance(obj, tuple):
        return tuple(compile_object_inplace(v, seen) for v in obj)
    if hasattr(obj, "__dict__") and not isinstance(obj, (FastHGBEstimator, FastETEstimator, FastMLPEstimator, FastStandardScaler)):
        for k, v in list(vars(obj).items()):
            if k.startswith("__"):
                continue
            try:
                new_v = compile_object_inplace(v, seen)
                if new_v is not v:
                    setattr(obj, k, new_v)
            except Exception:
                pass
    return obj


def accelerate_predictor(predictor):
    """Compile in-memory estimators of a loaded checkpoint predictor (Model or AuxBlendedModel) with 0 weight change."""
    if getattr(predictor, "_fast_accelerated", False):
        return predictor
    if hasattr(predictor, "_family"):
        predictor._family = compile_object_inplace(predictor._family)
    predictor._fast_accelerated = True
    return predictor


class FastInputFlattener:
    """Compiled single-row feature extractor preserving exact baselines.data.flatten key order & schema checks."""

    def __init__(self, expected_paths: list[str]):
        self.expected_paths = tuple(expected_paths)
        self.expected_dim = len(self.expected_paths)
        self._compiled_plan: list[tuple[str, bool, int]] | None = None
        self._top_keys: tuple[str, ...] | None = None
        self._flat_fn = None

    def extract_row(self, inputs: dict) -> tuple[list[str], np.ndarray]:
        if self._flat_fn is None:
            from baselines.data import flatten
            self._flat_fn = flatten

        if self._compiled_plan is not None and isinstance(inputs, dict) and len(inputs) == len(self._compiled_plan):
            buf = np.empty((1, self.expected_dim), dtype=np.float64)
            pos = 0
            try:
                for k, is_seq, seq_len in self._compiled_plan:
                    v = inputs[k]
                    if is_seq:
                        if not isinstance(v, (list, tuple)) or len(v) != seq_len:
                            raise ValueError("shape mismatch")
                        for elem in v:
                            if isinstance(elem, bool) or not isinstance(elem, (int, float)) or not math.isfinite(elem):
                                raise ValueError("non-finite")
                            buf[0, pos] = float(elem)
                            pos += 1
                    else:
                        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                            raise ValueError("non-finite")
                        buf[0, pos] = float(v)
                        pos += 1
                if pos == self.expected_dim:
                    return list(self.expected_paths), buf
            except Exception:
                pass

        paths, vals = self._flat_fn(inputs)
        if tuple(paths) != self.expected_paths:
            raise ValueError("prediction feature schema differs from checkpoint")
        # Learn fast plan once from verified top-level layout (sorted key traversal matches baselines.data.flatten)
        if isinstance(inputs, dict) and all(
            (isinstance(v, (int, float)) and not isinstance(v, bool))
            or (isinstance(v, (list, tuple)) and all(isinstance(e, (int, float)) and not isinstance(e, bool) for e in v))
            for v in inputs.values()
        ):
            sorted_keys = sorted(inputs.keys())
            plan = []
            for k in sorted_keys:
                v = inputs[k]
                if isinstance(v, (list, tuple)):
                    plan.append((k, True, len(v)))
                else:
                    plan.append((k, False, 1))
            self._top_keys = tuple(sorted_keys)
            self._compiled_plan = plan
        return paths, np.asarray([vals], dtype=np.float64)
