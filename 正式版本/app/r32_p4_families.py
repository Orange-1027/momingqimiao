"""R32-P4 pluggable single-row domain-invariant auxiliary model families.

All families strictly respect the single-row inference contract (no cross-row
test leakage, all feature scalers / regime centroids / class weights fitted on
authorized FIT rows only) and strip fit-time RNG state from sklearn estimators
for NumPy 1.26 / 2.x portability.
"""
import copy
import json
import math
import os
from pathlib import Path

import numpy as np


def _tree_n_jobs():
    raw = os.environ.get("BASELINE_CPU_THREADS", "2")
    try:
        return max(1, min(2, int(raw)))
    except ValueError:
        return 2

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# Pure-NumPy single-row domain-invariant feature transforms
# ---------------------------------------------------------------------------
def gas_drift_features(x):
    """Single-row drift-invariant gas features (128 -> 528 dims)."""
    x = np.asarray(x, dtype=np.float64)
    slog = np.sign(x) * np.log1p(np.abs(x))
    norm = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    x_l2 = x / norm
    n_rows = x.shape[0]
    if x.shape[1] == 128:
        blocks = x.reshape(n_rows, 16, 8)
        b_norm = np.maximum(np.linalg.norm(blocks, axis=2, keepdims=True), 1e-8)
        x_blk = (blocks / b_norm).reshape(n_rows, 128)
        f_mean = blocks.mean(axis=1)
        f_std = blocks.std(axis=1)
        return np.hstack([x, slog, x_l2, x_blk, f_mean, f_std])
    return np.hstack([x, slog, x_l2])


def bearing_physics_features(x):
    """Single-row physics-transformed bearing features (34 -> 102 dims)."""
    x = np.asarray(x, dtype=np.float64)
    slog = np.sign(x) * np.log1p(np.abs(x))
    half = x.shape[1] // 2
    if half >= 1:
        h_part = x[:, :half]
        v_part = x[:, half:2 * half]
        hv_diff = np.sign(h_part - v_part) * np.log1p(np.abs(h_part - v_part))
        hv_mag = np.log1p(np.sqrt(h_part ** 2 + v_part ** 2))
        return np.hstack([x, slog, hv_diff, hv_mag])
    return np.hstack([x, slog])


def _fit_regime_normalizer(x, n_regimes=6, seed=42):
    """Fit KMeans on 3 operating settings + per-regime sensor mean/std on FIT."""
    from sklearn.cluster import KMeans

    x = np.asarray(x, dtype=np.float64)
    settings = x[:, :3]
    sensors = x[:, 3:]
    global_mean = sensors.mean(axis=0)
    global_std = np.maximum(sensors.std(axis=0), 1e-6)
    unique_settings = len(np.unique(np.round(settings, 2), axis=0))
    k = min(int(n_regimes), max(1, unique_settings))
    km = KMeans(n_clusters=k, random_state=int(seed) & 0xFFFFFFFF, n_init=10).fit(settings)
    labels = km.predict(settings)
    means = np.zeros((k, sensors.shape[1]), dtype=np.float64)
    stds = np.ones((k, sensors.shape[1]), dtype=np.float64)
    for c in range(k):
        mask = labels == c
        if mask.sum() >= 5:
            means[c] = sensors[mask].mean(axis=0)
            stds[c] = np.maximum(sensors[mask].std(axis=0), 1e-6)
        else:
            means[c] = global_mean
            stds[c] = global_std
    return {
        "centers": np.asarray(km.cluster_centers_, dtype=np.float64),
        "means": means,
        "stds": stds,
    }


def _transform_regime(norm_state, x):
    """Pure-NumPy regime assignment, per-regime z-score, and centroid distances."""
    x = np.asarray(x, dtype=np.float64)
    settings = x[:, :3]
    sensors = x[:, 3:]
    centers = norm_state["centers"]
    # Squared Euclidean distance to each center: (N, K)
    diff = settings[:, None, :] - centers[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    labels = np.argmin(dists, axis=1)
    z = (sensors - norm_state["means"][labels]) / norm_state["stds"][labels]
    z = np.clip(z, -10.0, 10.0)
    return np.hstack([x, z, dists])


# ---------------------------------------------------------------------------
# Portability helpers (strip RNG state for NumPy 1.26 / 2.x compatibility)
# ---------------------------------------------------------------------------
def _strip_rng(estimator):
    if estimator is None or not hasattr(estimator, "__dict__"):
        return estimator
    stripped = []
    for key, value in list(vars(estimator).items()):
        if key == "_feature_subsample_rng" or isinstance(
                value, (np.random.Generator, np.random.RandomState)):
            stripped.append(key)
    if not stripped:
        return estimator
    est_copy = copy.copy(estimator)
    for key in stripped:
        est_copy.__dict__.pop(key, None)
    return est_copy


def _save_joblib(path, payload):
    import joblib

    if path.is_symlink():
        raise ValueError("payload must not be a symlink")
    joblib.dump(payload, path, compress=3)
    if path.stat().st_size > MAX_PAYLOAD_BYTES:
        path.unlink()
        raise ValueError("payload exceeds 64 MiB cap")


def _load_joblib(path, expected_format, expected_family):
    import joblib

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{expected_family} payload missing")
    if path.stat().st_size > MAX_PAYLOAD_BYTES:
        raise ValueError(f"{expected_family} payload exceeds cap")
    model = joblib.load(path)
    if (not isinstance(model, dict) or model.get("format") != expected_format
            or model.get("family") != expected_family):
        raise ValueError(f"{expected_family} payload format mismatch")
    return model


def _device_balanced_weights(y, groups):
    n = len(y)
    if groups is None or len(groups) != n:
        return np.ones(n, dtype=np.float64)
    arr = np.asarray([str(g) if g is not None else "unknown" for g in groups])
    uniq, inv, cnts = np.unique(arr, return_inverse=True, return_counts=True)
    if len(uniq) <= 1:
        return np.ones(n, dtype=np.float64)
    return (n / len(uniq)) / cnts[inv]


# ---------------------------------------------------------------------------
# Task A: Gas Sensor Drift backends
# ---------------------------------------------------------------------------
class GasHgbCalBackend:
    """Drift-invariant features + class-weighted HistGradientBoostingClassifier."""

    name = "gas_hgb_cal"
    declaration_names = ("aux_r32_gas_hgb.json",)
    model_files = ("aux_r32_gas_hgb.joblib",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"

    _FORMAT = "zhixun.r32-gas-hgb/1"
    _DEFAULTS = {
        "max_iter": 150,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 15,
        "l2_regularization": 0.5,
    }

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params):
        if task != "classification":
            raise ValueError("gas_hgb_cal is classification-only")
        from sklearn.ensemble import HistGradientBoostingClassifier

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.int64)
        x_feat = gas_drift_features(x_raw)
        n_classes = max(6, int(y.max()) + 1)
        counts = np.bincount(y, minlength=n_classes)
        cw = np.array([math.sqrt(len(y) / (n_classes * max(c, 1))) for c in counts])
        sw = cw[y]
        clf = HistGradientBoostingClassifier(
            max_iter=int(resolved["max_iter"]),
            learning_rate=float(resolved["learning_rate"]),
            max_leaf_nodes=int(resolved["max_leaf_nodes"]),
            min_samples_leaf=int(resolved["min_samples_leaf"]),
            l2_regularization=float(resolved["l2_regularization"]),
            random_state=int(seed) & 0xFFFFFFFF,
        )
        clf.fit(x_feat, y, sample_weight=sw)
        return {
            "format": self._FORMAT,
            "family": self.name,
            "task": task,
            "feature_count": int(x_raw.shape[1]),
            "n_classes": n_classes,
            "params": resolved,
            "seed": int(seed),
            "train_rows": int(len(y)),
            "estimator": clf,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("gas_hgb_cal feature count mismatch")
        x_feat = gas_drift_features(x_raw)
        probs = np.asarray(model["estimator"].predict_proba(x_feat), dtype=np.float64)
        classes = model["estimator"].classes_
        n_classes = int(model.get("n_classes", 6))
        if probs.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
            return probs
        full = np.full((len(x_raw), n_classes), 1e-6, dtype=np.float64)
        for idx, cls in enumerate(classes):
            if 0 <= int(cls) < n_classes:
                full[:, int(cls)] = probs[:, idx]
        return full / full.sum(axis=1, keepdims=True)

    def save(self, directory, model):
        payload = dict(model)
        payload["estimator"] = _strip_rng(model["estimator"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "params": model.get("params"),
        }


class GasDriftMlpBackend:
    """Pure-NumPy 3-seed wide MLP on drift-invariant gas features."""

    name = "gas_drift_mlp"
    declaration_names = ("aux_r32_gas_mlp.json",)
    model_files = ("aux_r32_gas_mlp.npz",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"

    _FORMAT = "zhixun.r32-gas-mlp/1"
    _DEFAULTS = {"hidden": 96, "members": 3, "max_iter": 250, "learning_rate_init": 0.001, "alpha": 1e-3}

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params):
        if task != "classification":
            raise ValueError("gas_drift_mlp is classification-only")
        from sklearn.neural_network import MLPClassifier

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.int64)
        x_feat = gas_drift_features(x_raw)
        mean = x_feat.mean(axis=0)
        scale = np.maximum(x_feat.std(axis=0), 1e-12)
        x_s = np.clip((x_feat - mean) / scale, -10.0, 10.0)
        n_classes = max(6, int(y.max()) + 1)
        w1, b1, w2, b2 = [], [], [], []
        base = int(seed)
        for i in range(int(resolved["members"])):
            clf = MLPClassifier(
                hidden_layer_sizes=(int(resolved["hidden"]),),
                activation="tanh",
                alpha=float(resolved["alpha"]),
                learning_rate_init=float(resolved["learning_rate_init"]),
                max_iter=int(resolved["max_iter"]),
                early_stopping=True,
                n_iter_no_change=15,
                random_state=(base + i) & 0xFFFFFFFF,
            )
            clf.fit(x_s, y)
            w1.append(np.asarray(clf.coefs_[0], dtype=np.float64))
            b1.append(np.asarray(clf.intercepts_[0], dtype=np.float64))
            cw2 = np.asarray(clf.coefs_[1], dtype=np.float64)
            cb2 = np.asarray(clf.intercepts_[1], dtype=np.float64)
            if cw2.shape[1] != n_classes:
                full_w2 = np.zeros((cw2.shape[0], n_classes), dtype=np.float64)
                full_b2 = np.full(n_classes, -20.0, dtype=np.float64)
                for j, cls in enumerate(clf.classes_):
                    full_w2[:, int(cls)] = cw2[:, j]
                    full_b2[int(cls)] = cb2[j]
                cw2, cb2 = full_w2, full_b2
            w2.append(cw2)
            b2.append(cb2)
        arrays = {
            "mean": mean, "scale": scale,
            "w1": np.stack(w1), "b1": np.stack(b1),
            "w2": np.stack(w2), "b2": np.stack(b2),
        }
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "n_classes": n_classes,
            "params": resolved, "seed": base, "train_rows": int(len(y)),
            "arrays": arrays,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("gas_drift_mlp feature count mismatch")
        arr = model["arrays"]
        x_feat = gas_drift_features(x_raw)
        x_s = np.clip((x_feat - arr["mean"]) / arr["scale"], -10.0, 10.0)
        probs = []
        for i in range(arr["w1"].shape[0]):
            h = np.tanh(x_s @ arr["w1"][i] + arr["b1"][i])
            logits = h @ arr["w2"][i] + arr["b2"][i]
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            probs.append(p / p.sum(axis=1, keepdims=True))
        return np.mean(probs, axis=0)

    def save(self, directory, model):
        arr = dict(model["arrays"])
        arr["meta_json"] = np.array(json.dumps({
            "format": self._FORMAT, "family": self.name, "task": model["task"],
            "feature_count": int(model["feature_count"]), "n_classes": int(model["n_classes"]),
            "params": model["params"], "seed": int(model["seed"]), "train_rows": int(model["train_rows"]),
        }, sort_keys=True))
        path = Path(directory) / self.model_files[0]
        with path.open("wb") as f:
            np.savez_compressed(f, **arr)
        return [self.model_files[0]]

    def load(self, directory):
        path = Path(directory) / self.model_files[0]
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            if meta.get("format") != self._FORMAT or meta.get("family") != self.name:
                raise ValueError("gas_drift_mlp format mismatch")
            arrays = {k: data[k].copy() for k in data.files if k != "meta_json"}
        return {**meta, "arrays": arrays}

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


class GasHeteroBackend:
    """50/50 logit-space ensemble of gas_hgb_cal + gas_drift_mlp."""

    name = "gas_hetero"
    declaration_names = ("aux_r32_gas_hetero.json",)
    model_files = ("aux_r32_gas_hetero.joblib",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"

    _FORMAT = "zhixun.r32-gas-hetero/1"
    _hgb = GasHgbCalBackend()
    _mlp = GasDriftMlpBackend()

    def default_params(self, task):
        return {"hgb_weight": 0.5}

    def train(self, task, x, y_fit, seed, params):
        resolved = {**self.default_params(task), **dict(params or {})}
        m_hgb = self._hgb.train(task, x, y_fit, seed, {})
        m_mlp = self._mlp.train(task, x, y_fit, seed, {})
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": m_hgb["feature_count"], "train_rows": m_hgb["train_rows"],
            "params": resolved, "hgb": m_hgb, "mlp": m_mlp,
        }

    def predict(self, model, x):
        w = float(model["params"].get("hgb_weight", 0.5))
        p_hgb = np.clip(self._hgb.predict(model["hgb"], x), 1e-12, 1.0)
        p_mlp = np.clip(self._mlp.predict(model["mlp"], x), 1e-12, 1.0)
        lp = w * np.log(p_hgb) + (1.0 - w) * np.log(p_mlp)
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(axis=1, keepdims=True)

    def save(self, directory, model):
        payload = dict(model)
        payload["hgb"] = dict(model["hgb"])
        payload["hgb"]["estimator"] = _strip_rng(model["hgb"]["estimator"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


# ---------------------------------------------------------------------------
# Task B: Bearing RUL backends (device-balanced + physics features)
# ---------------------------------------------------------------------------
class BearingHgbBalBackend:
    """Device-balanced HistGradientBoostingRegressor on physics bearing features."""

    name = "bearing_hgb_bal"
    declaration_names = ("aux_r32_bearing_hgb.json",)
    model_files = ("aux_r32_bearing_hgb.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"

    _FORMAT = "zhixun.r32-bearing-hgb/1"
    _DEFAULTS = {
        "max_iter": 150,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "internal_sqrt": True,
    }

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params, groups=None):
        if task != "regression":
            raise ValueError("bearing_hgb_bal is regression-only")
        from sklearn.ensemble import HistGradientBoostingRegressor

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        x_feat = bearing_physics_features(x_raw)
        sw = _device_balanced_weights(y, groups)
        target = np.sqrt(np.maximum(y, 0.0)) if resolved.get("internal_sqrt", True) else y
        reg = HistGradientBoostingRegressor(
            max_iter=int(resolved["max_iter"]),
            learning_rate=float(resolved["learning_rate"]),
            max_leaf_nodes=int(resolved["max_leaf_nodes"]),
            min_samples_leaf=int(resolved["min_samples_leaf"]),
            l2_regularization=float(resolved["l2_regularization"]),
            random_state=int(seed) & 0xFFFFFFFF,
        )
        reg.fit(x_feat, target, sample_weight=sw)
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "params": resolved,
            "seed": int(seed), "train_rows": int(len(y)), "estimator": reg,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("bearing_hgb_bal feature count mismatch")
        pred = np.asarray(model["estimator"].predict(bearing_physics_features(x_raw)), dtype=np.float64)
        if model["params"].get("internal_sqrt", True):
            return np.square(np.maximum(pred, 0.0))
        return np.maximum(pred, 0.0)

    def save(self, directory, model):
        payload = dict(model)
        payload["estimator"] = _strip_rng(model["estimator"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


class BearingPhysMlpBackend:
    """Pure-NumPy device-balanced 3-seed wide MLP on physics bearing features."""

    name = "bearing_phys_mlp"
    declaration_names = ("aux_r32_bearing_mlp.json",)
    model_files = ("aux_r32_bearing_mlp.npz",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"

    _FORMAT = "zhixun.r32-bearing-mlp/1"
    _DEFAULTS = {"hidden": 96, "members": 3, "max_iter": 350, "learning_rate_init": 0.001, "alpha": 1e-3}

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params, groups=None):
        if task != "regression":
            raise ValueError("bearing_phys_mlp is regression-only")
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import RobustScaler

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        x_feat = bearing_physics_features(x_raw)
        sc = RobustScaler().fit(x_feat)
        center = np.asarray(sc.center_, dtype=np.float64)
        scale = np.where(np.asarray(sc.scale_, dtype=np.float64) < 1e-12, 1.0, np.asarray(sc.scale_, dtype=np.float64))
        x_s = np.clip((x_feat - center) / scale, -10.0, 10.0)
        y_sqrt = np.sqrt(np.maximum(y, 0.0))
        ym, ys = float(y_sqrt.mean()), max(float(y_sqrt.std()), 1.0)
        y_norm = (y_sqrt - ym) / ys

        sw = _device_balanced_weights(y, groups)
        p_draw = sw / sw.sum()
        base = int(seed)
        rng = np.random.default_rng(base)
        idx = rng.choice(len(y), size=len(y), replace=True, p=p_draw)

        w1, b1, w2, b2 = [], [], [], []
        for i in range(int(resolved["members"])):
            reg = MLPRegressor(
                hidden_layer_sizes=(int(resolved["hidden"]),),
                activation="tanh",
                alpha=float(resolved["alpha"]),
                learning_rate_init=float(resolved["learning_rate_init"]),
                batch_size=128,
                max_iter=int(resolved["max_iter"]),
                early_stopping=True,
                n_iter_no_change=15,
                random_state=(base + i) & 0xFFFFFFFF,
            )
            reg.fit(x_s[idx], y_norm[idx])
            w1.append(np.asarray(reg.coefs_[0], dtype=np.float64))
            b1.append(np.asarray(reg.intercepts_[0], dtype=np.float64))
            w2.append(np.asarray(reg.coefs_[1], dtype=np.float64))
            b2.append(np.asarray(reg.intercepts_[1], dtype=np.float64))
        arrays = {
            "center": center, "scale": scale,
            "target_mean": np.array([ym], dtype=np.float64),
            "target_scale": np.array([ys], dtype=np.float64),
            "w1": np.stack(w1), "b1": np.stack(b1),
            "w2": np.stack(w2), "b2": np.stack(b2),
        }
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "params": resolved,
            "seed": base, "train_rows": int(len(y)), "arrays": arrays,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("bearing_phys_mlp feature count mismatch")
        arr = model["arrays"]
        x_s = np.clip((bearing_physics_features(x_raw) - arr["center"]) / arr["scale"], -10.0, 10.0)
        ym, ys = float(arr["target_mean"][0]), float(arr["target_scale"][0])
        preds = []
        for i in range(arr["w1"].shape[0]):
            h = np.tanh(x_s @ arr["w1"][i] + arr["b1"][i])
            out = (h @ arr["w2"][i] + arr["b2"][i])[:, 0] * ys + ym
            preds.append(np.square(np.maximum(out, 0.0)))
        return np.mean(preds, axis=0)

    def save(self, directory, model):
        arr = dict(model["arrays"])
        arr["meta_json"] = np.array(json.dumps({
            "format": self._FORMAT, "family": self.name, "task": model["task"],
            "feature_count": int(model["feature_count"]), "params": model["params"],
            "seed": int(model["seed"]), "train_rows": int(model["train_rows"]),
        }, sort_keys=True))
        path = Path(directory) / self.model_files[0]
        with path.open("wb") as f:
            np.savez_compressed(f, **arr)
        return [self.model_files[0]]

    def load(self, directory):
        path = Path(directory) / self.model_files[0]
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            if meta.get("format") != self._FORMAT or meta.get("family") != self.name:
                raise ValueError("bearing_phys_mlp format mismatch")
            arrays = {k: data[k].copy() for k in data.files if k != "meta_json"}
        return {**meta, "arrays": arrays}

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


class BearingHeteroBackend:
    """50/50 sqrt-space ensemble of bearing_phys_mlp + bearing_hgb_bal."""

    name = "bearing_hetero"
    declaration_names = ("aux_r32_bearing_hetero.json",)
    model_files = ("aux_r32_bearing_hetero.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"

    _FORMAT = "zhixun.r32-bearing-hetero/1"
    _hgb = BearingHgbBalBackend()
    _mlp = BearingPhysMlpBackend()

    def default_params(self, task):
        return {"hgb_weight": 0.5}

    def train(self, task, x, y_fit, seed, params, groups=None):
        resolved = {**self.default_params(task), **dict(params or {})}
        m_hgb = self._hgb.train(task, x, y_fit, seed, {}, groups=groups)
        m_mlp = self._mlp.train(task, x, y_fit, seed, {}, groups=groups)
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": m_hgb["feature_count"], "train_rows": m_hgb["train_rows"],
            "params": resolved, "hgb": m_hgb, "mlp": m_mlp,
        }

    def predict(self, model, x):
        w = float(model["params"].get("hgb_weight", 0.5))
        p_hgb = np.sqrt(np.maximum(self._hgb.predict(model["hgb"], x), 0.0))
        p_mlp = np.sqrt(np.maximum(self._mlp.predict(model["mlp"], x), 0.0))
        return np.square(np.maximum(w * p_hgb + (1.0 - w) * p_mlp, 0.0))

    def save(self, directory, model):
        payload = dict(model)
        payload["hgb"] = dict(model["hgb"])
        payload["hgb"]["estimator"] = _strip_rng(model["hgb"]["estimator"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


# ---------------------------------------------------------------------------
# Task C: Engine RUL backends (FIT-only operating-regime z-score + NASA guard)
# ---------------------------------------------------------------------------
class EngineRegimeHgbBackend:
    """FIT-only KMeans operating-regime sensor z-score + regularized HGB (+ optional quantile tail guard)."""

    name = "engine_regime_hgb"
    declaration_names = ("aux_r32_engine_hgb.json",)
    model_files = ("aux_r32_engine_hgb.joblib",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"

    _FORMAT = "zhixun.r32-engine-hgb/1"
    _DEFAULTS = {
        "n_regimes": 6,
        "max_iter": 180,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 5.0,
        "quantile_weight": 0.15,
        "quantile_alpha": 0.40,
    }

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params):
        if task != "regression":
            raise ValueError("engine_regime_hgb is regression-only")
        from sklearn.ensemble import HistGradientBoostingRegressor

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        norm_state = _fit_regime_normalizer(x_raw, n_regimes=int(resolved["n_regimes"]), seed=seed)
        x_feat = _transform_regime(norm_state, x_raw)
        est_mse = HistGradientBoostingRegressor(
            max_iter=int(resolved["max_iter"]),
            learning_rate=float(resolved["learning_rate"]),
            max_leaf_nodes=int(resolved["max_leaf_nodes"]),
            min_samples_leaf=int(resolved["min_samples_leaf"]),
            l2_regularization=float(resolved["l2_regularization"]),
            random_state=int(seed) & 0xFFFFFFFF,
        ).fit(x_feat, y)
        qw = float(resolved.get("quantile_weight", 0.0))
        est_q = None
        if qw > 0:
            est_q = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(resolved.get("quantile_alpha", 0.40)),
                max_iter=max(80, int(resolved["max_iter"]) // 2),
                learning_rate=float(resolved["learning_rate"]),
                max_leaf_nodes=int(resolved["max_leaf_nodes"]),
                min_samples_leaf=int(resolved["min_samples_leaf"]),
                l2_regularization=float(resolved["l2_regularization"]),
                random_state=(int(seed) + 1) & 0xFFFFFFFF,
            ).fit(x_feat, y)
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "params": resolved,
            "seed": int(seed), "train_rows": int(len(y)),
            "norm_state": norm_state, "estimator": est_mse, "estimator_q": est_q,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("engine_regime_hgb feature count mismatch")
        x_feat = _transform_regime(model["norm_state"], x_raw)
        pred = np.asarray(model["estimator"].predict(x_feat), dtype=np.float64)
        qw = float(model["params"].get("quantile_weight", 0.0))
        est_q = model.get("estimator_q")
        if qw > 0 and est_q is not None:
            pq = np.asarray(est_q.predict(x_feat), dtype=np.float64)
            pred = (1.0 - qw) * pred + qw * pq
        return pred

    def save(self, directory, model):
        payload = dict(model)
        payload["estimator"] = _strip_rng(model["estimator"])
        if model.get("estimator_q") is not None:
            payload["estimator_q"] = _strip_rng(model["estimator_q"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


class EngineRegimeHeteroBackend:
    """Regime-normalized HGB + ExtraTrees ensemble for C-MAPSS."""

    name = "engine_regime_hetero"
    declaration_names = ("aux_r32_engine_hetero.json",)
    model_files = ("aux_r32_engine_hetero.joblib",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"

    _FORMAT = "zhixun.r32-engine-hetero/1"
    _hgb = EngineRegimeHgbBackend()

    def default_params(self, task):
        return {"et_weight": 0.25, "n_estimators": 80, "max_depth": 14}

    def train(self, task, x, y_fit, seed, params):
        from sklearn.ensemble import ExtraTreesRegressor

        resolved = {**self.default_params(task), **dict(params or {})}
        m_hgb = self._hgb.train(task, x, y_fit, seed, {})
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        x_feat = _transform_regime(m_hgb["norm_state"], x_raw)
        et = ExtraTreesRegressor(
            n_estimators=int(resolved["n_estimators"]),
            max_depth=int(resolved["max_depth"]),
            min_samples_leaf=15,
            random_state=int(seed) & 0xFFFFFFFF,
            n_jobs=_tree_n_jobs(),
        ).fit(x_feat, y)
        # Tree accumulation order must be stable across repeated predictions.
        et.set_params(n_jobs=1)
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": m_hgb["feature_count"], "train_rows": m_hgb["train_rows"],
            "params": resolved, "hgb": m_hgb, "et": et,
        }

    def predict(self, model, x):
        p_hgb = self._hgb.predict(model["hgb"], x)
        x_feat = _transform_regime(model["hgb"]["norm_state"], np.asarray(x, dtype=np.float64))
        p_et = np.asarray(model["et"].predict(x_feat), dtype=np.float64)
        w = float(model["params"].get("et_weight", 0.25))
        return (1.0 - w) * p_hgb + w * p_et

    def save(self, directory, model):
        payload = dict(model)
        payload["hgb"] = dict(model["hgb"])
        payload["hgb"]["estimator"] = _strip_rng(model["hgb"]["estimator"])
        if model["hgb"].get("estimator_q") is not None:
            payload["hgb"]["estimator_q"] = _strip_rng(model["hgb"]["estimator_q"])
        _save_joblib(Path(directory) / self.model_files[0], payload)
        return [self.model_files[0]]

    def load(self, directory):
        model = _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)
        model["et"].set_params(n_jobs=1)
        return model

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


BACKENDS = (
    GasHgbCalBackend(),
    GasDriftMlpBackend(),
    GasHeteroBackend(),
    BearingHgbBalBackend(),
    BearingPhysMlpBackend(),
    BearingHeteroBackend(),
    EngineRegimeHgbBackend(),
    EngineRegimeHeteroBackend(),
)


def register(_registry):
    import aux_family

    names = []
    for backend in BACKENDS:
        names.append(aux_family.register(backend))
    return names
