"""R32-P6 industrial model breakthrough families for A (Gas), B (Bearing), and C (Engine).

Compliance notes:
- Uses pure NumPy + scikit-learn only (zero external runtime deps).
- Strictly avoids dynamic runtime code patterns and unstable exp-minus-one calls.
- Uses dual-core fit (`_tree_n_jobs`), resets `n_jobs=1` after fit, and strips sklearn RNG state.
"""
import gzip
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler

ENGINE_BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90, 1.00)
BEARING_BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90, 1.00)
GAS_BLEND_WEIGHTS = (0.05, 0.15, 0.30, 0.50, 0.75, 0.90, 1.00)


def _tree_n_jobs() -> int:
    return max(1, min(2, os.cpu_count() or 1))


def _strip_rng(obj, seen=None):
    """Recursively replace numpy RandomState/Generator attributes for deterministic inference."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen or obj is None or isinstance(obj, (int, float, str, bool, bytes, np.ndarray)):
        return obj
    seen.add(oid)
    if isinstance(obj, dict):
        return {k: _strip_rng(v, seen) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        items = [_strip_rng(v, seen) for v in obj]
        return tuple(items) if isinstance(obj, tuple) else items
    if hasattr(obj, "n_jobs"):
        try:
            obj.n_jobs = 1
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        for k, v in list(vars(obj).items()):
            if "rng" in k or "random_state" in k:
                if isinstance(v, np.random.RandomState) or type(v).__name__ == "Generator":
                    setattr(obj, k, None)
                    continue
            if hasattr(v, "__dict__") or isinstance(v, (list, tuple, dict)):
                _strip_rng(v, seen)
    return obj


def _safe_probs(probs: np.ndarray, n_classes: int) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = np.stack([1.0 - p, p], axis=1)
    if p.shape[1] != n_classes:
        out = np.full((p.shape[0], n_classes), 1e-6, dtype=np.float64)
        k = min(n_classes, p.shape[1])
        out[:, :k] = p[:, :k]
        p = out
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return p / np.sum(p, axis=1, keepdims=True)


def _align_clf_probs(clf, x_feat: np.ndarray, n_classes: int) -> np.ndarray:
    raw = np.asarray(clf.predict_proba(x_feat), dtype=np.float64)
    classes = getattr(clf, "classes_", None)
    if classes is None or (len(classes) == n_classes and list(classes) == list(range(n_classes))):
        return _safe_probs(raw, n_classes)
    out = np.full((x_feat.shape[0], n_classes), 1e-6, dtype=np.float64)
    for col_idx, cls_val in enumerate(classes):
        ci = int(cls_val)
        if 0 <= ci < n_classes:
            out[:, ci] = raw[:, col_idx]
    return _safe_probs(out, n_classes)


# ===========================================================================
# Task C: True Operating-Setting Regime Normalization + Health Index + Stack
# baselines.data.flatten() sorts keys alphabetically -> sensors[0:21], settings[21:24].
# ===========================================================================
def _split_c_raw(x: np.ndarray):
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[1] >= 24:
        sensors = arr[:, :21]
        settings = arr[:, 21:24]
    elif arr.shape[1] > 3:
        sensors = arr[:, :-3]
        settings = arr[:, -3:]
    else:
        sensors = arr
        settings = np.zeros((arr.shape[0], 3), dtype=np.float64)
    return sensors, settings


def _fit_true_c_regime(x: np.ndarray, max_clusters: int = 6, seed: int = 42) -> dict:
    sensors, settings = _split_c_raw(x)
    set_mean = np.mean(settings, axis=0)
    set_std = np.where(np.std(settings, axis=0) > 1e-6, np.std(settings, axis=0), 1.0)
    set_z = (settings - set_mean) / set_std

    n = x.shape[0]
    k = min(max_clusters, max(1, n // 150))
    if k > 1 and float(np.max(np.std(set_z, axis=0))) > 1e-3:
        fit_in = set_z
        if n > 24000:
            sub = np.random.RandomState(int(seed)).choice(n, size=24000, replace=False)
            fit_in = set_z[sub]
        km = KMeans(n_clusters=k, random_state=int(seed), n_init=5)
        km.fit(fit_in)
        centers = np.asarray(km.cluster_centers_, dtype=np.float64)
        dists = np.sum((set_z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
    else:
        k = 1
        labels = np.zeros(n, dtype=np.int64)
        centers = np.zeros((1, set_z.shape[1]), dtype=np.float64)

    g_mean = np.mean(sensors, axis=0)
    g_std = np.where(np.std(sensors, axis=0) > 1e-6, np.std(sensors, axis=0), 1.0)

    c_means = np.zeros((k, sensors.shape[1]), dtype=np.float64)
    c_stds = np.zeros((k, sensors.shape[1]), dtype=np.float64)
    for c in range(k):
        mask = labels == c
        cnt = int(np.sum(mask))
        if cnt < 10:
            c_means[c] = g_mean
            c_stds[c] = g_std
        else:
            alpha = cnt / (cnt + 25.0)
            local_m = np.mean(sensors[mask], axis=0)
            local_s = np.where(np.std(sensors[mask], axis=0) > 1e-6, np.std(sensors[mask], axis=0), g_std)
            c_means[c] = alpha * local_m + (1.0 - alpha) * g_mean
            c_stds[c] = alpha * local_s + (1.0 - alpha) * g_std

    return {
        "set_mean": set_mean,
        "set_std": set_std,
        "centers": centers,
        "g_mean": g_mean,
        "g_std": g_std,
        "c_means": c_means,
        "c_stds": c_stds,
    }


def _transform_true_c_features(x: np.ndarray, reg: dict, health_model: dict | None = None) -> np.ndarray:
    sensors, settings = _split_c_raw(x)
    set_z = (settings - reg["set_mean"]) / reg["set_std"]
    centers = reg["centers"]
    if centers.shape[0] > 1:
        dists = np.sum((set_z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        cid = np.argmin(dists, axis=1)
        min_d = np.sqrt(np.min(dists, axis=1))[:, None]
    else:
        cid = np.zeros(x.shape[0], dtype=np.int64)
        min_d = np.zeros((x.shape[0], 1), dtype=np.float64)

    reg_z = np.clip((sensors - reg["c_means"][cid]) / reg["c_stds"][cid], -10.0, 10.0)
    glob_z = np.clip((sensors - reg["g_mean"]) / reg["g_std"], -10.0, 10.0)

    s_mean = np.mean(reg_z, axis=1, keepdims=True)
    s_std = np.std(reg_z, axis=1, keepdims=True)
    s_abs_mean = np.mean(np.abs(reg_z), axis=1, keepdims=True)
    s_l2 = np.sqrt(np.mean(reg_z ** 2, axis=1, keepdims=True))
    s_max = np.max(np.abs(reg_z), axis=1, keepdims=True)
    s_qdiff = np.percentile(reg_z, 85, axis=1, keepdims=True) - np.percentile(reg_z, 15, axis=1, keepdims=True)
    active_energy = np.clip(reg_z ** 2, 0.0, 25.0)
    base_feats = np.hstack([reg_z, glob_z, set_z, min_d, s_mean, s_std, s_abs_mean, s_l2, s_max, s_qdiff, active_energy[:, :10]])
    if health_model is not None:
        w = health_model["coef"]
        b = float(health_model["intercept"])
        hi_in = np.hstack([reg_z, set_z, s_l2])
        hi_pred = (hi_in @ w + b)[:, None]
        hi_quad = np.clip(hi_pred, 0.0, 30.0) ** 2
        return np.hstack([base_feats, hi_pred, hi_quad])
    return base_feats


def _fit_oof_health_index(x: np.ndarray, y_fit: np.ndarray, reg: dict, seed: int = 42):
    sensors, settings = _split_c_raw(x)
    set_z = (settings - reg["set_mean"]) / reg["set_std"]
    centers = reg["centers"]
    if centers.shape[0] > 1:
        dists = np.sum((set_z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        cid = np.argmin(dists, axis=1)
    else:
        cid = np.zeros(x.shape[0], dtype=np.int64)
    reg_z = np.clip((sensors - reg["c_means"][cid]) / reg["c_stds"][cid], -10.0, 10.0)
    s_l2 = np.sqrt(np.mean(reg_z ** 2, axis=1, keepdims=True))
    hi_in = np.hstack([reg_z, set_z, s_l2])

    oof_hi = np.zeros(len(y_fit), dtype=np.float64)
    if len(y_fit) >= 30:
        kf = KFold(n_splits=3, shuffle=True, random_state=int(seed))
        for tr_i, va_i in kf.split(hi_in):
            mdl = Ridge(alpha=50.0)
            mdl.fit(hi_in[tr_i], y_fit[tr_i])
            oof_hi[va_i] = mdl.predict(hi_in[va_i])
    final_mdl = Ridge(alpha=50.0)
    final_mdl.fit(hi_in, y_fit)
    health_model = {"coef": np.asarray(final_mdl.coef_, dtype=np.float64), "intercept": float(final_mdl.intercept_)}
    return health_model, oof_hi


def _train_numpy_resmlp(x_tr: np.ndarray, y_tr: np.ndarray, sample_w: np.ndarray | None,
                        seed: int = 42, hidden: int = 48, epochs: int = 40, lr: float = 0.008) -> dict:
    """Lightweight deterministic NumPy 2-layer ResMLP with linear skip."""
    rng = np.random.RandomState(int(seed))
    mean = np.mean(x_tr, axis=0)
    std = np.where(np.std(x_tr, axis=0) > 1e-6, np.std(x_tr, axis=0), 1.0)
    xz_all = np.clip((x_tr - mean) / std, -8.0, 8.0)
    n_all, d = xz_all.shape

    y_mean = float(np.mean(y_tr))
    y_std = float(max(np.std(y_tr), 1e-3))
    yz_all = (y_tr - y_mean) / y_std
    sw_all = np.ones(n_all, dtype=np.float64) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    sw_all = sw_all / np.mean(sw_all)

    ridge = Ridge(alpha=25.0)
    ridge.fit(xz_all, yz_all, sample_weight=sw_all)
    w_skip = np.asarray(ridge.coef_, dtype=np.float64)
    b_skip = float(ridge.intercept_)

    # Cap mini-batch SGD training pool at 40,000 rows for bounded runtime while skip layer uses 100%
    if n_all > 40000:
        sub_idx = rng.choice(n_all, size=40000, replace=False)
        xz, yz, sw = xz_all[sub_idx], yz_all[sub_idx], sw_all[sub_idx]
        eff_epochs = min(25, epochs)
    else:
        xz, yz, sw = xz_all, yz_all, sw_all
        eff_epochs = epochs
    n = xz.shape[0]

    w1 = rng.normal(0.0, np.sqrt(1.0 / max(d, 1)), size=(d, hidden))
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / max(hidden, 1)) * 0.25, size=(hidden,))
    b2 = 0.0

    params = [w1, b1, w2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    mb2, vb2, b2_step = 0.0, 0.0, 0
    batch_size = min(256, max(32, n // 12))
    l2 = 1e-3
    step = 0
    for _ in range(eff_epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb, wb = xz[idx], yz[idx], sw[idx]
            nb = float(len(idx))

            h1 = np.tanh(xb @ w1 + b1)
            pred = h1 @ w2 + b2 + xb @ w_skip + b_skip
            g_out = (2.0 / nb) * ((pred - yb) * wb)

            gw2 = h1.T @ g_out + l2 * w2
            gb2 = float(np.sum(g_out))
            gz1 = (g_out[:, None] * w2[None, :]) * (1.0 - h1 ** 2)
            gw1 = xb.T @ gz1 + l2 * w1
            gb1 = np.sum(gz1, axis=0)

            step += 1
            b1_c = 1.0 - (0.9 ** step)
            b2_c = 1.0 - (0.999 ** step)
            for pi, g in enumerate((gw1, gb1, gw2)):
                m[pi] = 0.9 * m[pi] + 0.1 * g
                v[pi] = 0.999 * v[pi] + 0.001 * (g ** 2)
                params[pi] -= lr * (m[pi] / b1_c) / (np.sqrt(v[pi] / b2_c) + 1e-8)

            b2_step += 1
            mb2 = 0.9 * mb2 + 0.1 * gb2
            vb2 = 0.999 * vb2 + 0.001 * (gb2 ** 2)
            b2 -= lr * (mb2 / (1.0 - 0.9 ** b2_step)) / (np.sqrt(vb2 / (1.0 - 0.999 ** b2_step)) + 1e-8)

    return {
        "x_mean": mean, "x_std": std, "y_mean": y_mean, "y_std": y_std,
        "w1": params[0], "b1": params[1], "w2": params[2], "b2": float(b2),
        "w_skip": w_skip, "b_skip": b_skip,
    }


def _predict_numpy_resmlp(net: dict, x_feat: np.ndarray) -> np.ndarray:
    xz = np.clip((x_feat - net["x_mean"]) / net["x_std"], -8.0, 8.0)
    h1 = np.tanh(xz @ net["w1"] + net["b1"])
    yz = h1 @ net["w2"] + net["b2"] + xz @ net["w_skip"] + net["b_skip"]
    return yz * net["y_std"] + net["y_mean"]


def _oof_subsample_indices(n: int, seed: int, max_rows: int = 24000) -> np.ndarray:
    if n <= max_rows:
        return np.arange(n)
    rng = np.random.RandomState(int(seed))
    return np.sort(rng.choice(n, size=max_rows, replace=False))


_COMPRESSED_MAGIC = b"ZXP1"


def _dump_family_model(path, model):
    """Pickle a family payload, compressing large blobs under the artifact cap.

    The candidate byte cap is a protocol constant (64 MiB).  The engine stacks are
    a few hundred MB of raw pickle but the same object compresses well below the
    cap; the magic prefix keeps older uncompressed payloads loadable.
    """
    raw = pickle.dumps(_strip_rng(model), protocol=pickle.HIGHEST_PROTOCOL)
    if len(raw) >= 1 << 20:
        Path(path).write_bytes(_COMPRESSED_MAGIC + gzip.compress(raw, 6))
    else:
        Path(path).write_bytes(raw)


def _load_family_model(path):
    raw = Path(path).read_bytes()
    if raw[:4] == _COMPRESSED_MAGIC:
        raw = gzip.decompress(raw[4:])
    return _strip_rng(pickle.loads(raw))


class EngineTrueRegimeAsymHGBBackend:
    """Task C: True settings[21:24]/sensors[0:21] regime norm + HGB/ET + quantile NASA guard."""

    name = "engine_true_regime_asym_hgb"
    declaration_names = ("aux_r32p6_engine_asym_hgb.json",)
    model_files = ("engine_true_regime_asym_hgb.pkl",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"
    blend_weights = ENGINE_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 260,
            "learning_rate": 0.04,
            "max_leaf_nodes": 47,
            "min_samples_leaf": 24,
            "l2_regularization": 1.5,
            "low_rul_weight": 0.30,
            "n_estimators_et": 80,
            "max_depth_et": 16,
            "quantile_alpha": 0.38,
            "quantile_weight": 0.16,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.float64)

        reg = _fit_true_c_regime(x_arr, max_clusters=6, seed=int(seed))
        health_mdl, oof_hi = _fit_oof_health_index(x_arr, y_arr, reg, seed=int(seed))
        base_feats = _transform_true_c_features(x_arr, reg, health_model=None)
        hi_col = oof_hi[:, None]
        feats = np.hstack([base_feats, hi_col, np.clip(hi_col, 0.0, 30.0) ** 2])

        y_raw_est = np.maximum(0.0, y_arr) ** 2
        sw = 1.0 + float(cfg["low_rul_weight"]) * np.exp(-y_raw_est / 85.0)
        sw = sw / np.mean(sw)

        # Deterministic <=24k subsample for 3-fold OOF blend-weight search; full data used for final estimators
        sub_idx = _oof_subsample_indices(len(y_arr), int(seed), max_rows=24000)
        feats_sub, y_sub, sw_sub = feats[sub_idx], y_arr[sub_idx], sw[sub_idx]
        n_et = int(cfg["n_estimators_et"])
        max_d = int(cfg["max_depth_et"])
        if len(y_sub) >= 60:
            oof_hgb = np.zeros(len(y_sub), dtype=np.float64)
            oof_et = np.zeros(len(y_sub), dtype=np.float64)
            kf = KFold(n_splits=3, shuffle=True, random_state=int(seed))
            for fold_i, (tr_i, va_i) in enumerate(kf.split(feats_sub)):
                h = HistGradientBoostingRegressor(
                    max_iter=min(160, int(cfg["max_iter"])),
                    learning_rate=float(cfg["learning_rate"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    random_state=int(seed) + fold_i,
                )
                h.fit(feats_sub[tr_i], y_sub[tr_i], sample_weight=sw_sub[tr_i])
                oof_hgb[va_i] = h.predict(feats_sub[va_i])

                et = ExtraTreesRegressor(
                    n_estimators=max(32, n_et // 2),
                    max_depth=max_d,
                    min_samples_leaf=10,
                    max_features=0.65,
                    n_jobs=_tree_n_jobs(),
                    random_state=int(seed) + 10 + fold_i,
                )
                et.fit(feats_sub[tr_i], y_sub[tr_i], sample_weight=sw_sub[tr_i])
                et.set_params(n_jobs=1)
                oof_et[va_i] = et.predict(feats_sub[va_i])

            best_alpha, best_err = 0.75, float("inf")
            for alpha in (0.0, 0.25, 0.5, 0.65, 0.8, 0.9, 1.0):
                blend = alpha * oof_hgb + (1.0 - alpha) * oof_et
                mse = float(np.mean((blend - y_sub) ** 2))
                if mse < best_err:
                    best_err = mse
                    best_alpha = alpha
        else:
            best_alpha = 0.75

        hgb_full = HistGradientBoostingRegressor(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        )
        hgb_full.fit(feats, y_arr, sample_weight=sw)

        et_full = ExtraTreesRegressor(
            n_estimators=n_et,
            max_depth=max_d,
            min_samples_leaf=10,
            max_features=0.65,
            n_jobs=_tree_n_jobs(),
            random_state=int(seed) + 101,
        )
        et_full.fit(feats, y_arr, sample_weight=sw)
        et_full.set_params(n_jobs=1)

        q_est = None
        qw = float(cfg.get("quantile_weight", 0.16))
        if qw > 0.0:
            q_est = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(cfg.get("quantile_alpha", 0.38)),
                max_iter=max(100, int(cfg["max_iter"]) // 2),
                learning_rate=float(cfg["learning_rate"]),
                max_leaf_nodes=min(31, int(cfg["max_leaf_nodes"])),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                random_state=int(seed) + 202,
            )
            q_est.fit(feats, y_arr, sample_weight=sw)

        return _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "regime": reg,
            "health_model": health_mdl,
            "hgb": hgb_full,
            "et": et_full,
            "q_est": q_est,
            "quantile_weight": qw,
            "alpha_hgb": float(best_alpha),
            "params": cfg,
        })

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        feats = _transform_true_c_features(np.asarray(x, dtype=np.float64), model["regime"], model["health_model"])
        p_hgb = np.asarray(model["hgb"].predict(feats), dtype=np.float64)
        p_et = np.asarray(model["et"].predict(feats), dtype=np.float64)
        a = float(model["alpha_hgb"])
        main_p = a * p_hgb + (1.0 - a) * p_et
        q_est = model.get("q_est")
        qw = float(model.get("quantile_weight", 0.0))
        if q_est is not None and qw > 0.0:
            p_q = np.asarray(q_est.predict(feats), dtype=np.float64)
            return (1.0 - qw) * main_p + qw * p_q
        return main_p

    def save(self, directory: Path, model: dict) -> list[str]:
        _dump_family_model(Path(directory) / self.model_files[0], model)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _load_family_model(Path(directory) / self.model_files[0])

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "alpha_hgb": model.get("alpha_hgb"),
            "quantile_weight": model.get("quantile_weight"),
            "n_regimes": int(model["regime"]["centers"].shape[0]),
            "params": model.get("params", {}),
        }


class EngineTrueRegimeHeteroStackBackend:
    """Task C: Hetero HGB + ExtraTrees + ResMLP + quantile=0.38 NASA tail guard."""

    name = "engine_true_regime_hetero_stack"
    declaration_names = ("aux_r32p6_engine_hetero_stack.json",)
    model_files = ("engine_true_regime_hetero_stack.pkl",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"
    blend_weights = ENGINE_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 260,
            "learning_rate": 0.04,
            "max_leaf_nodes": 47,
            "min_samples_leaf": 24,
            "l2_regularization": 1.5,
            "low_rul_weight": 0.25,
            "n_estimators_et": 80,
            "max_depth_et": 16,
            "mlp_hidden": 48,
            "mlp_epochs": 40,
            "quantile_alpha": 0.38,
            "quantile_weight": 0.16,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.float64)

        reg = _fit_true_c_regime(x_arr, max_clusters=6, seed=int(seed))
        health_mdl, oof_hi = _fit_oof_health_index(x_arr, y_arr, reg, seed=int(seed))
        base_feats = _transform_true_c_features(x_arr, reg, health_model=None)
        hi_col = oof_hi[:, None]
        feats = np.hstack([base_feats, hi_col, np.clip(hi_col, 0.0, 30.0) ** 2])

        y_raw_est = np.maximum(0.0, y_arr) ** 2
        sw = 1.0 + float(cfg["low_rul_weight"]) * np.exp(-y_raw_est / 90.0)
        sw = sw / np.mean(sw)

        sub_idx = _oof_subsample_indices(len(y_arr), int(seed), max_rows=24000)
        feats_sub, y_sub, sw_sub = feats[sub_idx], y_arr[sub_idx], sw[sub_idx]
        max_d = int(cfg["max_depth_et"])
        if len(y_sub) >= 80:
            oof_mat = np.zeros((len(y_sub), 3), dtype=np.float64)
            kf = KFold(n_splits=3, shuffle=True, random_state=int(seed))
            for fold_i, (tr_i, va_i) in enumerate(kf.split(feats_sub)):
                h = HistGradientBoostingRegressor(
                    max_iter=min(160, int(cfg["max_iter"])),
                    learning_rate=float(cfg["learning_rate"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    random_state=int(seed) + fold_i,
                )
                h.fit(feats_sub[tr_i], y_sub[tr_i], sample_weight=sw_sub[tr_i])
                oof_mat[va_i, 0] = h.predict(feats_sub[va_i])

                et = ExtraTreesRegressor(
                    n_estimators=max(32, int(cfg["n_estimators_et"]) // 2),
                    max_depth=max_d,
                    min_samples_leaf=10,
                    max_features=0.65,
                    n_jobs=_tree_n_jobs(),
                    random_state=int(seed) + 20 + fold_i,
                )
                et.fit(feats_sub[tr_i], y_sub[tr_i], sample_weight=sw_sub[tr_i])
                et.set_params(n_jobs=1)
                oof_mat[va_i, 1] = et.predict(feats_sub[va_i])

                mlp = _train_numpy_resmlp(
                    feats_sub[tr_i],
                    y_sub[tr_i],
                    sw_sub[tr_i],
                    seed=int(seed) + 40 + fold_i,
                    hidden=int(cfg["mlp_hidden"]),
                    epochs=min(24, int(cfg["mlp_epochs"])),
                )
                oof_mat[va_i, 2] = _predict_numpy_resmlp(mlp, feats_sub[va_i])

            best_w = (0.5, 0.25, 0.25)
            best_mse = float("inf")
            for w0 in (0.2, 0.35, 0.5, 0.65, 0.8):
                for w1 in (0.0, 0.15, 0.3, 0.45):
                    w2 = 1.0 - w0 - w1
                    if w2 < -1e-9 or w2 > 0.6:
                        continue
                    w_vec = np.asarray([w0, w1, max(0.0, w2)], dtype=np.float64)
                    mse = float(np.mean((oof_mat @ w_vec - y_sub) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_w = (float(w0), float(w1), float(max(0.0, w2)))
        else:
            best_w = (0.5, 0.25, 0.25)

        hgb_full = HistGradientBoostingRegressor(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        )
        hgb_full.fit(feats, y_arr, sample_weight=sw)

        et_full = ExtraTreesRegressor(
            n_estimators=int(cfg["n_estimators_et"]),
            max_depth=max_d,
            min_samples_leaf=10,
            max_features=0.65,
            n_jobs=_tree_n_jobs(),
            random_state=int(seed) + 201,
        )
        et_full.fit(feats, y_arr, sample_weight=sw)
        et_full.set_params(n_jobs=1)

        mlp_full = _train_numpy_resmlp(
            feats, y_arr, sw, seed=int(seed) + 301, hidden=int(cfg["mlp_hidden"]), epochs=int(cfg["mlp_epochs"]),
        )

        q_est = None
        qw = float(cfg.get("quantile_weight", 0.16))
        if qw > 0.0:
            q_est = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(cfg.get("quantile_alpha", 0.38)),
                max_iter=max(100, int(cfg["max_iter"]) // 2),
                learning_rate=float(cfg["learning_rate"]),
                max_leaf_nodes=min(31, int(cfg["max_leaf_nodes"])),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                random_state=int(seed) + 401,
            )
            q_est.fit(feats, y_arr, sample_weight=sw)

        return _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "regime": reg,
            "health_model": health_mdl,
            "hgb": hgb_full,
            "et": et_full,
            "mlp": mlp_full,
            "q_est": q_est,
            "quantile_weight": qw,
            "stack_weights": best_w,
            "params": cfg,
        })

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        feats = _transform_true_c_features(np.asarray(x, dtype=np.float64), model["regime"], model["health_model"])
        p0 = np.asarray(model["hgb"].predict(feats), dtype=np.float64)
        p1 = np.asarray(model["et"].predict(feats), dtype=np.float64)
        p2 = _predict_numpy_resmlp(model["mlp"], feats)
        w0, w1, w2 = model["stack_weights"]
        main_p = float(w0) * p0 + float(w1) * p1 + float(w2) * p2
        q_est = model.get("q_est")
        qw = float(model.get("quantile_weight", 0.0))
        if q_est is not None and qw > 0.0:
            p_q = np.asarray(q_est.predict(feats), dtype=np.float64)
            return (1.0 - qw) * main_p + qw * p_q
        return main_p

    def save(self, directory: Path, model: dict) -> list[str]:
        _dump_family_model(Path(directory) / self.model_files[0], model)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _load_family_model(Path(directory) / self.model_files[0])

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "stack_weights": list(model.get("stack_weights", ())),
            "quantile_weight": model.get("quantile_weight"),
            "n_regimes": int(model["regime"]["centers"].shape[0]),
            "params": model.get("params", {}),
        }


# ===========================================================================
# Task B (Bearing): Dimensionless Physics + Device Balancing + OOD Soft Routing
# ===========================================================================
def _extract_condition_key(group_name) -> str | None:
    if not group_name:
        return None
    s = str(group_name)
    for token in ("35Hz12kN", "37.5Hz11kN", "40Hz10kN"):
        if token in s:
            return token
    return None


def _device_balanced_weights(groups, n: int) -> np.ndarray:
    if not groups:
        return np.ones(n, dtype=np.float64)
    counts: dict[str, int] = {}
    keys = []
    for g in groups:
        k = "__none__" if g is None else str(g)
        keys.append(k)
        counts[k] = counts.get(k, 0) + 1
    w = np.asarray([1.0 / max(1, counts[k]) for k in keys], dtype=np.float64)
    return w / max(float(np.mean(w)), 1e-8)


def _bearing_physics_features(x: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    sign_log = np.sign(arr) * np.log1p(np.abs(arr))
    robust = np.clip((arr - stats["med"]) / stats["iqr"], -8.0, 8.0)
    l2_norm = np.sqrt(np.mean(sign_log ** 2, axis=1, keepdims=True))
    abs_mean = np.mean(np.abs(sign_log), axis=1, keepdims=True)
    max_abs = np.max(np.abs(sign_log), axis=1, keepdims=True)

    d = arr.shape[1]
    half = max(1, d // 2)
    h_energy = np.sqrt(np.mean(arr[:, :half] ** 2, axis=1, keepdims=True) + 1e-8)
    v_energy = np.sqrt(np.mean(arr[:, half:] ** 2, axis=1, keepdims=True) + 1e-8)
    hv_ratio = np.clip(h_energy / (v_energy + 1e-4), 0.0, 20.0)
    hv_log_diff = np.log1p(h_energy) - np.log1p(v_energy)

    ratios = []
    for i in range(0, min(d - 1, 8), 2):
        num = np.abs(arr[:, i:i + 1]) + 1e-4
        den = np.abs(arr[:, i + 1:i + 2]) + 1e-4
        ratios.append(np.clip(np.log(num / den), -6.0, 6.0))
    ratio_blk = np.hstack(ratios) if ratios else np.zeros((arr.shape[0], 1), dtype=np.float64)

    ood_dist = np.mean(robust ** 2, axis=1)
    # Keep tree inputs free of FIT-mean/std shifts; reserve ood_dist strictly for shrinkage gate
    feats = np.hstack([sign_log, l2_norm, abs_mean, max_abs, hv_ratio, hv_log_diff, ratio_blk])
    return feats, ood_dist


def _fit_bearing_stats(x: np.ndarray) -> dict:
    arr = np.asarray(x, dtype=np.float64)
    med = np.median(arr, axis=0)
    q75 = np.percentile(arr, 75, axis=0)
    q25 = np.percentile(arr, 25, axis=0)
    iqr = np.where((q75 - q25) > 1e-6, q75 - q25, np.where(np.std(arr, axis=0) > 1e-6, np.std(arr, axis=0), 1.0))
    mean = np.mean(arr, axis=0)
    std = np.where(np.std(arr, axis=0) > 1e-6, np.std(arr, axis=0), 1.0)
    return {"med": med, "iqr": iqr, "mean": mean, "std": std}


class BearingOODHeteroCalBackend:
    """Task B: Dimensionless physics + device-balanced + OOD-shrunk condition soft router."""

    name = "bearing_ood_hetero_cal"
    declaration_names = ("aux_r32p6_bearing_ood_cal.json",)
    model_files = ("bearing_ood_hetero_cal.pkl",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = BEARING_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 180,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 3.0,
            "n_estimators_et": 80,
            "max_depth_et": 14,
            "ood_shrink": 0.65,
            "max_conditions": 3,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict, groups=None) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.float64)
        sw = _device_balanced_weights(groups, len(y_arr))
        stats = _fit_bearing_stats(x_arr)
        feats, ood_fit = _bearing_physics_features(x_arr, stats)
        ood_q90 = float(np.percentile(ood_fit, 90)) if len(ood_fit) else 4.0

        hgb_global = HistGradientBoostingRegressor(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        )
        hgb_global.fit(feats, y_arr, sample_weight=sw)

        et_global = ExtraTreesRegressor(
            n_estimators=int(cfg["n_estimators_et"]),
            max_depth=int(cfg["max_depth_et"]),
            min_samples_leaf=8,
            max_features=0.75,
            n_jobs=_tree_n_jobs(),
            random_state=int(seed) + 17,
        )
        et_global.fit(feats, y_arr, sample_weight=sw)
        et_global.set_params(n_jobs=1)

        route_in = np.clip((x_arr - stats["med"]) / stats["iqr"], -8.0, 8.0)
        cond_keys = [_extract_condition_key(g) for g in (groups or [None] * len(y_arr))]
        valid_conds = sorted({k for k in cond_keys if k is not None})
        experts = []
        centers = None
        route_temp = 1.0
        if len(valid_conds) >= 2 and all(k is not None for k in cond_keys):
            cmap = {k: i for i, k in enumerate(valid_conds)}
            c_labels = np.asarray([cmap[k] for k in cond_keys], dtype=np.int64)
            centers = np.vstack([np.mean(route_in[c_labels == c], axis=0) for c in range(len(valid_conds))])
        else:
            n_cond = min(int(cfg["max_conditions"]), max(1, len(y_arr) // 180))
            if n_cond >= 2:
                km = KMeans(n_clusters=n_cond, random_state=int(seed) + 33, n_init=5)
                c_labels = km.fit_predict(route_in)
                centers = np.asarray(km.cluster_centers_, dtype=np.float64)
            else:
                c_labels = np.zeros(len(y_arr), dtype=np.int64)

        if centers is not None and centers.shape[0] >= 2:
            dists = np.sum((route_in[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            route_temp = float(max(0.5, np.median(np.min(dists, axis=1)) + 1.0))
            for cid in range(centers.shape[0]):
                mask = c_labels == cid
                if int(np.sum(mask)) >= 50:
                    ehgb = HistGradientBoostingRegressor(
                        max_iter=min(140, int(cfg["max_iter"])),
                        learning_rate=float(cfg["learning_rate"]),
                        max_leaf_nodes=max(15, int(cfg["max_leaf_nodes"]) // 2),
                        min_samples_leaf=max(12, int(cfg["min_samples_leaf"]) // 2),
                        l2_regularization=float(cfg["l2_regularization"]) * 1.5,
                        random_state=int(seed) + 50 + cid,
                    )
                    ehgb.fit(feats[mask], y_arr[mask], sample_weight=sw[mask])
                    experts.append((cid, ehgb))

        return _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "stats": stats,
            "ood_q90": ood_q90,
            "hgb_global": hgb_global,
            "et_global": et_global,
            "centers": centers,
            "route_temp": route_temp,
            "experts": experts,
            "params": cfg,
        })

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        feats, ood_dist = _bearing_physics_features(x_arr, model["stats"])
        p_hgb = np.asarray(model["hgb_global"].predict(feats), dtype=np.float64)
        p_et = np.asarray(model["et_global"].predict(feats), dtype=np.float64)

        ood_ratio = np.clip((ood_dist - model["ood_q90"]) / max(model["ood_q90"], 1.0), 0.0, 2.0)
        shrink = float(model["params"].get("ood_shrink", 0.60)) * (ood_ratio / (1.0 + ood_ratio))
        conservative_anchor = (1.0 - shrink) * (0.65 * p_hgb + 0.35 * p_et) + shrink * p_et

        if model["centers"] is not None and model["experts"]:
            route_in = np.clip((x_arr - model["stats"]["med"]) / model["stats"]["iqr"], -8.0, 8.0)
            dists = np.sum((route_in[:, None, :] - model["centers"][None, :, :]) ** 2, axis=2)
            logits = -dists / max(float(model["route_temp"]), 1e-3)
            logits -= np.max(logits, axis=1, keepdims=True)
            weights_all = np.exp(logits)
            weights_all /= np.sum(weights_all, axis=1, keepdims=True)

            expert_pred = np.zeros(len(x_arr), dtype=np.float64)
            weight_sum = np.zeros(len(x_arr), dtype=np.float64)
            for cid, ehgb in model["experts"]:
                w_c = weights_all[:, cid]
                expert_pred += w_c * np.asarray(ehgb.predict(feats), dtype=np.float64)
                weight_sum += w_c
            expert_pred = np.where(weight_sum > 1e-6, expert_pred / np.maximum(weight_sum, 1e-6), p_hgb)
            local_w = 0.30 * (1.0 - np.clip(ood_ratio, 0.0, 1.0))
            return (1.0 - local_w) * conservative_anchor + local_w * expert_pred
        return conservative_anchor

    def save(self, directory: Path, model: dict) -> list[str]:
        _dump_family_model(Path(directory) / self.model_files[0], model)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _load_family_model(Path(directory) / self.model_files[0])

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "n_experts": len(model.get("experts", [])),
            "ood_q90": model.get("ood_q90"),
            "params": model.get("params", {}),
        }


# ===========================================================================
# Task A (Gas): Strictly Drift-Invariant 16x8 Array Fingerprints + Hetero Cal
# ===========================================================================
def _gas_array_features(x: np.ndarray) -> np.ndarray:
    """Strictly drift-invariant row-normalized & 16x8 relative fingerprints (drops raw arr)."""
    arr = np.asarray(x, dtype=np.float64)
    n, d = arr.shape
    row_norm = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-6)
    l2_rel = np.clip(arr / row_norm, -6.0, 6.0)
    row_m = np.mean(arr, axis=1, keepdims=True)
    row_s = np.maximum(np.std(arr, axis=1, keepdims=True), 1e-4)
    row_z = np.clip((arr - row_m) / row_s, -8.0, 8.0)

    if d == 128:
        grid = arr.reshape(n, 16, 8)
        ch_mean = np.mean(grid, axis=1, keepdims=True)
        ch_std = np.maximum(np.std(grid, axis=1, keepdims=True), 1e-4)
        rel_grid = np.clip((grid - ch_mean) / ch_std, -8.0, 8.0).reshape(n, 128)

        ss_norm = np.sqrt(np.mean(grid[:, :, 0:2] ** 2, axis=2) + 1e-6)
        dyn_norm = np.sqrt(np.mean(grid[:, :, 2:8] ** 2, axis=2) + 1e-6)
        ratio_16 = np.clip(dyn_norm / (ss_norm + 1e-4), 0.0, 15.0)

        s_energy = np.sqrt(np.mean(grid ** 2, axis=2) + 1e-8)
        s_energy_rel = s_energy / (np.sum(s_energy, axis=1, keepdims=True) + 1e-6)
        return np.hstack([l2_rel, row_z, rel_grid, ratio_16, s_energy_rel])

    return np.hstack([l2_rel, row_z])


class GasHeteroCondCalBackend:
    """Task A: Strictly drift-invariant 16x8 fingerprints + HGB/ExtraTrees/MLP + OOF cal."""

    name = "gas_hetero_cond_cal"
    declaration_names = ("aux_r32p6_gas_cond_cal.json",)
    model_files = ("gas_hetero_cond_cal.pkl",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"
    blend_weights = GAS_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 180,
            "learning_rate": 0.06,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 18,
            "l2_regularization": 0.6,
            "n_estimators_et": 100,
            "max_depth_et": 18,
            "mlp_hidden": 80,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.int64)
        n_classes = int(np.max(y_arr) + 1)
        feats = _gas_array_features(x_arr)

        counts = np.bincount(y_arr, minlength=n_classes).astype(np.float64)
        inv_freq = np.where(counts > 0, np.sqrt(np.mean(counts[counts > 0]) / np.maximum(counts, 1.0)), 1.0)
        sw = np.clip(inv_freq[y_arr], 0.7, 1.8)

        n = len(y_arr)
        min_cls = int(np.min(counts[counts > 0])) if np.any(counts > 0) else 0
        oof_p = [np.full((n, n_classes), 1.0 / n_classes, dtype=np.float64) for _ in range(3)]
        if n >= 60 and min_cls >= 2:
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
            for fold_i, (tr_i, va_i) in enumerate(skf.split(feats, y_arr)):
                h = HistGradientBoostingClassifier(
                    max_iter=min(120, int(cfg["max_iter"])),
                    learning_rate=float(cfg["learning_rate"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    random_state=int(seed) + fold_i,
                )
                h.fit(feats[tr_i], y_arr[tr_i], sample_weight=sw[tr_i])
                oof_p[0][va_i] = _align_clf_probs(h, feats[va_i], n_classes)

                et = ExtraTreesClassifier(
                    n_estimators=max(50, int(cfg["n_estimators_et"]) // 2),
                    max_depth=int(cfg["max_depth_et"]),
                    min_samples_leaf=4,
                    max_features="sqrt",
                    n_jobs=_tree_n_jobs(),
                    random_state=int(seed) + 10 + fold_i,
                )
                et.fit(feats[tr_i], y_arr[tr_i], sample_weight=sw[tr_i])
                et.set_params(n_jobs=1)
                oof_p[1][va_i] = _align_clf_probs(et, feats[va_i], n_classes)

                sc = StandardScaler()
                xz_tr = np.clip(sc.fit_transform(feats[tr_i]), -8.0, 8.0)
                xz_va = np.clip(sc.transform(feats[va_i]), -8.0, 8.0)
                mlp = MLPClassifier(
                    hidden_layer_sizes=(int(cfg["mlp_hidden"]),),
                    activation="tanh",
                    alpha=1e-2,
                    learning_rate_init=1e-3,
                    max_iter=120,
                    early_stopping=True,
                    random_state=int(seed) + 20 + fold_i,
                )
                mlp.fit(xz_tr, y_arr[tr_i])
                oof_p[2][va_i] = _align_clf_probs(mlp, xz_va, n_classes)

            best_score = -1e9
            best_cfg = ((0.5, 0.3, 0.2), 1.0)
            logs = [np.log(np.clip(p, 1e-6, 1.0)) for p in oof_p]
            for w0, w1, w2 in ((0.6, 0.2, 0.2), (0.5, 0.3, 0.2), (0.45, 0.3, 0.25), (0.4, 0.3, 0.3), (0.7, 0.15, 0.15)):
                mix_l = w0 * logs[0] + w1 * logs[1] + w2 * logs[2]
                for temp in (0.85, 1.0, 1.15):
                    scaled = mix_l / temp
                    scaled -= np.max(scaled, axis=1, keepdims=True)
                    probs = np.exp(scaled)
                    probs /= np.sum(probs, axis=1, keepdims=True)
                    pred_cls = np.argmax(probs, axis=1)
                    acc = float(np.mean(pred_cls == y_arr))
                    recalls = [float(np.mean(pred_cls[y_arr == c] == c)) for c in range(n_classes) if np.any(y_arr == c)]
                    min_rec = min(recalls) if recalls else acc
                    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_arr], 1e-6, 1.0))))
                    score = acc + 0.15 * min_rec - 0.05 * nll
                    if score > best_score:
                        best_score = score
                        best_cfg = ((w0, w1, w2), temp)
            ens_weights, temp = best_cfg
        else:
            ens_weights, temp = (0.5, 0.3, 0.2), 1.0

        hgb_full = HistGradientBoostingClassifier(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        )
        hgb_full.fit(feats, y_arr, sample_weight=sw)

        et_full = ExtraTreesClassifier(
            n_estimators=int(cfg["n_estimators_et"]),
            max_depth=int(cfg["max_depth_et"]),
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=_tree_n_jobs(),
            random_state=int(seed) + 101,
        )
        et_full.fit(feats, y_arr, sample_weight=sw)
        et_full.set_params(n_jobs=1)

        sc_full = StandardScaler()
        xz_full = np.clip(sc_full.fit_transform(feats), -8.0, 8.0)
        mlp_full = MLPClassifier(
            hidden_layer_sizes=(int(cfg["mlp_hidden"]),),
            activation="tanh",
            alpha=1e-2,
            learning_rate_init=1e-3,
            max_iter=120,
            early_stopping=True,
            random_state=int(seed) + 201,
        )
        mlp_full.fit(xz_full, y_arr)

        return _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "n_classes": n_classes,
            "hgb": hgb_full,
            "et": et_full,
            "scaler": sc_full,
            "mlp": mlp_full,
            "ens_weights": ens_weights,
            "temp": float(temp),
            "params": cfg,
        })

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        feats = _gas_array_features(np.asarray(x, dtype=np.float64))
        nc = int(model["n_classes"])
        p0 = _align_clf_probs(model["hgb"], feats, nc)
        p1 = _align_clf_probs(model["et"], feats, nc)
        xz = np.clip(model["scaler"].transform(feats), -8.0, 8.0)
        p2 = _align_clf_probs(model["mlp"], xz, nc)
        w0, w1, w2 = model["ens_weights"]
        logits = (
            float(w0) * np.log(p0)
            + float(w1) * np.log(p1)
            + float(w2) * np.log(p2)
        ) / max(float(model["temp"]), 1e-3)
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        return _safe_probs(probs / np.sum(probs, axis=1, keepdims=True), nc)

    def save(self, directory: Path, model: dict) -> list[str]:
        _dump_family_model(Path(directory) / self.model_files[0], model)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _load_family_model(Path(directory) / self.model_files[0])

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "ens_weights": list(model.get("ens_weights", ())),
            "temp": model.get("temp"),
            "params": model.get("params", {}),
        }


BACKENDS = (
    EngineTrueRegimeAsymHGBBackend(),
    EngineTrueRegimeHeteroStackBackend(),
    BearingOODHeteroCalBackend(),
    GasHeteroCondCalBackend(),
)


def register(_registry):
    import aux_family

    return [aux_family.register(backend) for backend in BACKENDS]
