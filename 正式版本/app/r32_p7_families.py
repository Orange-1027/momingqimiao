"""R32-P7 CPU-efficient industrial breakthrough families for A (Gas), B (Bearing), and C (Engine).

Compliance guarantees:
- Pure NumPy + scikit-learn only (zero external deps).
- Strictly avoids forbidden runtime patterns and exp-minus-one calls.
- Returns and describes `task` and `feature_count` cleanly for `r27_aux.load_checkpoint_predictor`.
- Accelerates loaded/trained sklearn estimators cleanly via `fast_infer` when available.
"""
import gzip
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold

try:
    import fast_infer
except ImportError:
    fast_infer = None

ENGINE_BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90, 1.00)
BEARING_BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90, 1.00)
GAS_BLEND_WEIGHTS = (0.05, 0.15, 0.30, 0.50, 0.75, 0.90, 1.00)


def _strip_rng(obj, seen=None):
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
            if ("rng" in k or "random_state" in k) and (
                isinstance(v, np.random.RandomState) or type(v).__name__ == "Generator"
            ):
                setattr(obj, k, None)
                continue
            if hasattr(v, "__dict__") or isinstance(v, (list, tuple, dict)):
                _strip_rng(v, seen)
    return obj


def _wrap_fast(model: dict) -> dict:
    if fast_infer is not None:
        return fast_infer.compile_object_inplace(model)
    return model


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
# Task C: EngineTrueRegime Stage-Residual HGB (Fast, Zero-ET, True [0:21]/[21:24])
# ===========================================================================
def _split_c_raw(x: np.ndarray):
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[1] >= 24:
        return arr[:, :21], arr[:, 21:24]
    if arr.shape[1] > 3:
        return arr[:, :-3], arr[:, -3:]
    return arr, np.zeros((arr.shape[0], 3), dtype=np.float64)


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
        km = KMeans(n_clusters=k, random_state=int(seed), n_init=5).fit(fit_in)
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
            c_means[c], c_stds[c] = g_mean, g_std
        else:
            alpha = cnt / (cnt + 25.0)
            lm = np.mean(sensors[mask], axis=0)
            ls = np.where(np.std(sensors[mask], axis=0) > 1e-6, np.std(sensors[mask], axis=0), g_std)
            c_means[c] = alpha * lm + (1.0 - alpha) * g_mean
            c_stds[c] = alpha * ls + (1.0 - alpha) * g_std

    return {"set_mean": set_mean, "set_std": set_std, "centers": centers, "g_mean": g_mean, "g_std": g_std, "c_means": c_means, "c_stds": c_stds}


def _c_stage_features(x: np.ndarray, reg: dict, health_model: dict | None = None) -> np.ndarray:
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
    s_l2 = np.sqrt(np.mean(reg_z ** 2, axis=1, keepdims=True))
    s_max = np.max(np.abs(reg_z), axis=1, keepdims=True)
    s_qdiff = np.percentile(reg_z, 85, axis=1, keepdims=True) - np.percentile(reg_z, 15, axis=1, keepdims=True)
    active_sq = np.clip(reg_z ** 2, 0.0, 25.0)[:, :10]
    base_feats = np.hstack([reg_z, glob_z, set_z, min_d, s_mean, s_std, s_l2, s_max, s_qdiff, active_sq])
    if health_model is not None:
        w = health_model["coef"]
        b = float(health_model["intercept"])
        hi_in = np.hstack([reg_z, set_z, s_l2])
        hi = (hi_in @ w + b)[:, None]
        h6 = np.maximum(0.0, hi - 6.0)
        h10 = np.maximum(0.0, hi - 10.0)
        h14 = np.maximum(0.0, hi - 14.0)
        return np.hstack([base_feats, hi, np.clip(hi, 0.0, 30.0) ** 2, h6, h10, h14])
    return base_feats


def _fit_oof_hi_and_hinges(x: np.ndarray, y_fit: np.ndarray, reg: dict, seed: int = 42):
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
            mdl = Ridge(alpha=50.0).fit(hi_in[tr_i], y_fit[tr_i])
            oof_hi[va_i] = mdl.predict(hi_in[va_i])
    final_mdl = Ridge(alpha=50.0).fit(hi_in, y_fit)
    hm = {"coef": np.asarray(final_mdl.coef_, dtype=np.float64), "intercept": float(final_mdl.intercept_)}
    return hm, oof_hi


_COMPRESSED_MAGIC = b"ZXP1"


def _dump_family_model(path, model):
    """Pickle a family payload, compressing large blobs under the artifact cap.

    The candidate byte cap is a protocol constant (64 MiB).  Large engine stacks
    compress well below it; the magic prefix keeps older raw payloads loadable.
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


class EngineRegimeStageResidHGBBackend:
    """Task C P7 family: True layout [0:21]/[21:24] + stage-hinged Health Index + OOF residual HGB + quantile guard."""

    name = "engine_regime_stage_resid_hgb"
    declaration_names = ("aux_r32p7_engine_stage_resid.json",)
    model_files = ("engine_regime_stage_resid_hgb.pkl",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"
    blend_weights = ENGINE_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 230,
            "learning_rate": 0.045,
            "max_leaf_nodes": 47,
            "min_samples_leaf": 24,
            "l2_regularization": 1.6,
            "resid_iter": 110,
            "resid_shrink": 0.55,
            "low_rul_weight": 0.25,
            "quantile_alpha": 0.37,
            "quantile_weight": 0.15,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.float64)

        reg = _fit_true_c_regime(x_arr, max_clusters=6, seed=int(seed))
        hm, oof_hi = _fit_oof_hi_and_hinges(x_arr, y_arr, reg, seed=int(seed))
        base_feats = _c_stage_features(x_arr, reg, health_model=None)
        hi_col = oof_hi[:, None]
        feats = np.hstack([
            base_feats, hi_col, np.clip(hi_col, 0.0, 30.0) ** 2,
            np.maximum(0.0, hi_col - 6.0), np.maximum(0.0, hi_col - 10.0), np.maximum(0.0, hi_col - 14.0),
        ])

        y_raw_est = np.maximum(0.0, y_arr) ** 2
        sw = 1.0 + float(cfg["low_rul_weight"]) * np.exp(-y_raw_est / 90.0)
        sw = sw / np.mean(sw)

        # 2-fold OOF residual target fitting capped at 24k rows for bounded speed
        n = len(y_arr)
        sub_idx = np.arange(n) if n <= 24000 else np.sort(np.random.RandomState(int(seed)).choice(n, 24000, replace=False))
        f_sub, y_sub, sw_sub = feats[sub_idx], y_arr[sub_idx], sw[sub_idx]
        oof_base = np.zeros(len(sub_idx), dtype=np.float64)
        if len(sub_idx) >= 60:
            kf = KFold(n_splits=2, shuffle=True, random_state=int(seed))
            for fi, (tr_i, va_i) in enumerate(kf.split(f_sub)):
                hb = HistGradientBoostingRegressor(
                    max_iter=min(160, int(cfg["max_iter"])),
                    learning_rate=float(cfg["learning_rate"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    random_state=int(seed) + fi,
                ).fit(f_sub[tr_i], y_sub[tr_i], sample_weight=sw_sub[tr_i])
                oof_base[va_i] = hb.predict(f_sub[va_i])
            resid_sub = y_sub - oof_base
            hgb_resid = HistGradientBoostingRegressor(
                max_iter=int(cfg["resid_iter"]),
                learning_rate=0.04,
                max_leaf_nodes=23,
                min_samples_leaf=30,
                l2_regularization=3.5,
                random_state=int(seed) + 33,
            ).fit(f_sub, resid_sub, sample_weight=sw_sub)
        else:
            hgb_resid = None

        hgb_full = HistGradientBoostingRegressor(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        ).fit(feats, y_arr, sample_weight=sw)

        q_est = None
        qw = float(cfg.get("quantile_weight", 0.15))
        if qw > 0.0:
            q_est = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(cfg.get("quantile_alpha", 0.37)),
                max_iter=max(100, int(cfg["max_iter"]) // 2),
                learning_rate=float(cfg["learning_rate"]),
                max_leaf_nodes=min(31, int(cfg["max_leaf_nodes"])),
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                l2_regularization=float(cfg["l2_regularization"]),
                random_state=int(seed) + 77,
            ).fit(feats, y_arr, sample_weight=sw)

        mdl = _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "regime": reg,
            "health_model": hm,
            "hgb": hgb_full,
            "hgb_resid": hgb_resid,
            "q_est": q_est,
            "quantile_weight": qw,
            "resid_shrink": float(cfg.get("resid_shrink", 0.55)),
            "params": cfg,
        })
        return _wrap_fast(mdl)

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        feats = _c_stage_features(np.asarray(x, dtype=np.float64), model["regime"], model["health_model"])
        p = np.asarray(model["hgb"].predict(feats), dtype=np.float64)
        if model.get("hgb_resid") is not None:
            p = p + float(model.get("resid_shrink", 0.55)) * np.asarray(model["hgb_resid"].predict(feats), dtype=np.float64)
        q_est = model.get("q_est")
        qw = float(model.get("quantile_weight", 0.0))
        if q_est is not None and qw > 0.0:
            pq = np.asarray(q_est.predict(feats), dtype=np.float64)
            return (1.0 - qw) * p + qw * pq
        return p

    def save(self, directory: Path, model: dict) -> list[str]:
        # Unwrap fast estimators before pickling cleanly
        clean = dict(model)
        for k in ("hgb", "hgb_resid", "q_est"):
            if clean.get(k) is not None and hasattr(clean[k], "_orig"):
                clean[k] = clean[k]._orig
        _dump_family_model(Path(directory) / self.model_files[0], clean)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _wrap_fast(_load_family_model(Path(directory) / self.model_files[0]))

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "n_regimes": int(model["regime"]["centers"].shape[0]),
            "params": model.get("params", {}),
        }


# ===========================================================================
# Task B: BearingOOD Device-Balanced Closed-Form RandomFeature + HGB Fusion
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


def _fit_bearing_stats(x: np.ndarray) -> dict:
    arr = np.asarray(x, dtype=np.float64)
    med = np.median(arr, axis=0)
    q75, q25 = np.percentile(arr, 75, axis=0), np.percentile(arr, 25, axis=0)
    iqr = np.where((q75 - q25) > 1e-6, q75 - q25, np.where(np.std(arr, axis=0) > 1e-6, np.std(arr, axis=0), 1.0))
    return {"med": med, "iqr": iqr}


def _bearing_physics_features(x: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    sign_log = np.sign(arr) * np.log1p(np.abs(arr))
    robust = np.clip((arr - stats["med"]) / stats["iqr"], -8.0, 8.0)
    l2_norm = np.sqrt(np.mean(sign_log ** 2, axis=1, keepdims=True))
    abs_mean = np.mean(np.abs(sign_log), axis=1, keepdims=True)
    max_abs = np.max(np.abs(sign_log), axis=1, keepdims=True)

    d = arr.shape[1]
    half = max(1, d // 2)
    h_en = np.sqrt(np.mean(arr[:, :half] ** 2, axis=1, keepdims=True) + 1e-8)
    v_en = np.sqrt(np.mean(arr[:, half:] ** 2, axis=1, keepdims=True) + 1e-8)
    hv_ratio = np.clip(h_en / (v_en + 1e-4), 0.0, 20.0)
    hv_log_diff = np.log1p(h_en) - np.log1p(v_en)

    ratios = []
    for i in range(0, min(d - 1, 8), 2):
        num = np.abs(arr[:, i:i + 1]) + 1e-4
        den = np.abs(arr[:, i + 1:i + 2]) + 1e-4
        ratios.append(np.clip(np.log(num / den), -6.0, 6.0))
    ratio_blk = np.hstack(ratios) if ratios else np.zeros((arr.shape[0], 1), dtype=np.float64)
    ood_dist = np.mean(robust ** 2, axis=1)
    feats = np.hstack([sign_log, l2_norm, abs_mean, max_abs, hv_ratio, hv_log_diff, ratio_blk])
    return feats, robust, ood_dist


class BearingOODDeviceFusionFastBackend:
    """Task B P7 family: Fast device-balanced HGB + closed-form nonlinear basis Ridge + OOD soft routing."""

    name = "bearing_ood_device_fusion_fast"
    declaration_names = ("aux_r32p7_bearing_fast.json",)
    model_files = ("bearing_ood_device_fusion_fast.pkl",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = BEARING_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 200,
            "learning_rate": 0.045,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 18,
            "l2_regularization": 3.0,
            "rf_hidden": 48,
            "ridge_alpha": 40.0,
            "in_dist_ridge_w": 0.28,
            "ood_ridge_w": 0.08,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict, groups=None) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.float64)
        sw = _device_balanced_weights(groups, len(y_arr))
        stats = _fit_bearing_stats(x_arr)
        feats, robust, ood_fit = _bearing_physics_features(x_arr, stats)
        ood_q90 = float(np.percentile(ood_fit, 90)) if len(ood_fit) else 4.0

        hgb = HistGradientBoostingRegressor(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        ).fit(feats, y_arr, sample_weight=sw)

        # Deterministic random tanh basis + closed-form Ridge (replaces slow MLPRegressor!)
        rng = np.random.RandomState(int(seed) + 19)
        f_mu = np.mean(feats, axis=0)
        f_sd = np.where(np.std(feats, axis=0) > 1e-6, np.std(feats, axis=0), 1.0)
        fz = np.clip((feats - f_mu) / f_sd, -8.0, 8.0)
        W_rf = rng.normal(0.0, 0.35 / np.sqrt(max(1, fz.shape[1])), size=(fz.shape[1], int(cfg["rf_hidden"])))
        b_rf = rng.uniform(-0.3, 0.3, size=(int(cfg["rf_hidden"]),))
        basis = np.hstack([fz, np.tanh(fz @ W_rf + b_rf)])

        ridge_global = Ridge(alpha=float(cfg["ridge_alpha"])).fit(basis, y_arr, sample_weight=sw)

        cond_keys = [_extract_condition_key(g) for g in (groups or [None] * len(y_arr))]
        valid_conds = sorted({k for k in cond_keys if k is not None})
        centers, experts, route_temp = None, [], 1.0
        if len(valid_conds) >= 2 and all(k is not None for k in cond_keys):
            cmap = {k: i for i, k in enumerate(valid_conds)}
            c_labels = np.asarray([cmap[k] for k in cond_keys], dtype=np.int64)
            centers = np.vstack([np.mean(robust[c_labels == c], axis=0) for c in range(len(valid_conds))])
        else:
            n_cond = min(3, max(1, len(y_arr) // 180))
            if n_cond >= 2:
                km = KMeans(n_clusters=n_cond, random_state=int(seed) + 31, n_init=5).fit(robust)
                c_labels = km.labels_
                centers = np.asarray(km.cluster_centers_, dtype=np.float64)
            else:
                c_labels = np.zeros(len(y_arr), dtype=np.int64)

        if centers is not None and centers.shape[0] >= 2:
            dists = np.sum((robust[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            route_temp = float(max(0.5, np.median(np.min(dists, axis=1)) + 1.0))
            for cid in range(centers.shape[0]):
                mask = c_labels == cid
                if int(np.sum(mask)) >= 50:
                    rd = Ridge(alpha=float(cfg["ridge_alpha"]) * 1.25).fit(basis[mask], y_arr[mask], sample_weight=sw[mask])
                    experts.append((cid, (np.asarray(rd.coef_, dtype=np.float64), float(rd.intercept_))))

        mdl = _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "stats": stats,
            "ood_q90": ood_q90,
            "hgb": hgb,
            "f_mu": f_mu,
            "f_sd": f_sd,
            "W_rf": W_rf,
            "b_rf": b_rf,
            "ridge_global": (np.asarray(ridge_global.coef_, dtype=np.float64), float(ridge_global.intercept_)),
            "centers": centers,
            "route_temp": route_temp,
            "experts": experts,
            "params": cfg,
        })
        return _wrap_fast(mdl)

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        feats, robust, ood_dist = _bearing_physics_features(x_arr, model["stats"])
        p_hgb = np.maximum(np.asarray(model["hgb"].predict(feats), dtype=np.float64), 0.0)

        fz = np.clip((feats - model["f_mu"]) / model["f_sd"], -8.0, 8.0)
        basis = np.hstack([fz, np.tanh(fz @ model["W_rf"] + model["b_rf"])])
        wg, bg = model["ridge_global"]
        p_glob = np.maximum(basis @ wg + bg, 0.0)

        ood_ratio = np.clip((ood_dist - model["ood_q90"]) / max(model["ood_q90"], 1.0), 0.0, 2.0)
        conf = np.exp(-ood_ratio)
        if model["centers"] is not None and model["experts"]:
            dists = np.sum((robust[:, None, :] - model["centers"][None, :, :]) ** 2, axis=2)
            logits = -dists / max(float(model["route_temp"]), 1e-3)
            logits -= np.max(logits, axis=1, keepdims=True)
            w_all = np.exp(logits)
            w_all /= np.sum(w_all, axis=1, keepdims=True)
            p_exp = np.zeros(len(x_arr), dtype=np.float64)
            w_sum = np.zeros(len(x_arr), dtype=np.float64)
            for cid, (wc, bc) in model["experts"]:
                w_c = w_all[:, cid]
                p_exp += w_c * np.maximum(basis @ wc + bc, 0.0)
                w_sum += w_c
            p_exp = np.where(w_sum > 1e-6, p_exp / np.maximum(w_sum, 1e-6), p_glob)
            p_lin = conf * p_exp + (1.0 - conf) * p_glob
        else:
            p_lin = p_glob

        w_in = float(model["params"].get("in_dist_ridge_w", 0.28))
        w_ood = float(model["params"].get("ood_ridge_w", 0.08))
        w_l = w_ood + (w_in - w_ood) * conf
        return (1.0 - w_l) * p_hgb + w_l * p_lin

    def save(self, directory: Path, model: dict) -> list[str]:
        clean = dict(model)
        if clean.get("hgb") is not None and hasattr(clean["hgb"], "_orig"):
            clean["hgb"] = clean["hgb"]._orig
        _dump_family_model(Path(directory) / self.model_files[0], clean)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _wrap_fast(_load_family_model(Path(directory) / self.model_files[0]))

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "n_experts": len(model.get("experts", [])),
            "params": model.get("params", {}),
        }


# ===========================================================================
# Task A: Gas Array Multi-Class Ridge LDA Subspace + HGB + Temp Cal (Zero-ET)
# ===========================================================================
def _gas_array_features(x: np.ndarray) -> np.ndarray:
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


def _fit_ridge_lda_proj(feats: np.ndarray, y_arr: np.ndarray, n_classes: int, sw: np.ndarray) -> dict:
    mu = np.mean(feats, axis=0)
    sd = np.where(np.std(feats, axis=0) > 1e-6, np.std(feats, axis=0), 1.0)
    xz = np.clip((feats - mu) / sd, -8.0, 8.0)
    y_oh = np.eye(n_classes, dtype=np.float64)[y_arr]
    rd = Ridge(alpha=35.0).fit(xz, y_oh, sample_weight=sw)
    return {
        "mu": mu,
        "sd": sd,
        "W": np.asarray(rd.coef_, dtype=np.float64).T,
        "b": np.asarray(rd.intercept_, dtype=np.float64),
    }


def _apply_ridge_lda_proj(feats: np.ndarray, lda: dict) -> np.ndarray:
    xz = np.clip((feats - lda["mu"]) / lda["sd"], -8.0, 8.0)
    logits = xz @ lda["W"] + lda["b"]
    return logits


class GasArrayLdaHgbCalBackend:
    """Task A P7 family: Fast 16x8 array drift-invariant + Ridge-LDA discriminant margin + HGB + OOF temp cal."""

    name = "gas_array_lda_hgb_cal"
    declaration_names = ("aux_r32p7_gas_lda_hgb.json",)
    model_files = ("gas_array_lda_hgb_cal.pkl",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"
    blend_weights = GAS_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "max_iter": 180,
            "learning_rate": 0.055,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 16,
            "l2_regularization": 0.8,
            "lda_logit_weight": 0.22,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y_fit, dtype=np.int64)
        n_classes = max(6, int(np.max(y_arr) + 1))
        base_feats = _gas_array_features(x_arr)

        counts = np.bincount(y_arr, minlength=n_classes).astype(np.float64)
        inv_freq = np.where(counts > 0, np.sqrt(np.mean(counts[counts > 0]) / np.maximum(counts, 1.0)), 1.0)
        sw = np.clip(inv_freq[y_arr], 0.7, 1.8)

        n = len(y_arr)
        min_cls = int(np.min(counts[counts > 0])) if np.any(counts > 0) else 0
        oof_lda = np.zeros((n, n_classes), dtype=np.float64)
        oof_hgb = np.full((n, n_classes), 1.0 / n_classes, dtype=np.float64)

        if n >= 60 and min_cls >= 2:
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
            for fold_i, (tr_i, va_i) in enumerate(skf.split(base_feats, y_arr)):
                lda_f = _fit_ridge_lda_proj(base_feats[tr_i], y_arr[tr_i], n_classes, sw[tr_i])
                oof_lda[va_i] = _apply_ridge_lda_proj(base_feats[va_i], lda_f)

                f_tr = np.hstack([base_feats[tr_i], _apply_ridge_lda_proj(base_feats[tr_i], lda_f)])
                f_va = np.hstack([base_feats[va_i], oof_lda[va_i]])
                h = HistGradientBoostingClassifier(
                    max_iter=min(120, int(cfg["max_iter"])),
                    learning_rate=float(cfg["learning_rate"]),
                    max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    l2_regularization=float(cfg["l2_regularization"]),
                    random_state=int(seed) + fold_i,
                ).fit(f_tr, y_arr[tr_i], sample_weight=sw[tr_i])
                oof_hgb[va_i] = _align_clf_probs(h, f_va, n_classes)

            # Tune LDA blend weight + temperature on OOF
            best_score, best_cfg = -1e9, (0.20, 1.0)
            log_hgb = np.log(np.clip(oof_hgb, 1e-6, 1.0))
            log_lda = oof_lda * 3.0
            log_lda -= np.max(log_lda, axis=1, keepdims=True)
            log_lda = log_lda - np.log(np.sum(np.exp(log_lda), axis=1, keepdims=True))
            for wl in (0.10, 0.20, 0.30, 0.40):
                mix = (1.0 - wl) * log_hgb + wl * log_lda
                for temp in (0.85, 1.0, 1.15):
                    sc = mix / temp
                    sc -= np.max(sc, axis=1, keepdims=True)
                    pr = np.exp(sc)
                    pr /= np.sum(pr, axis=1, keepdims=True)
                    pred_cls = np.argmax(pr, axis=1)
                    acc = float(np.mean(pred_cls == y_arr))
                    recs = [float(np.mean(pred_cls[y_arr == c] == c)) for c in range(n_classes) if np.any(y_arr == c)]
                    min_r = min(recs) if recs else acc
                    nll = float(-np.mean(np.log(np.clip(pr[np.arange(n), y_arr], 1e-6, 1.0))))
                    score = acc + 0.15 * min_r - 0.05 * nll
                    if score > best_score:
                        best_score = score
                        best_cfg = (wl, temp)
            wl_opt, temp_opt = best_cfg
        else:
            wl_opt, temp_opt = float(cfg["lda_logit_weight"]), 1.0

        lda_full = _fit_ridge_lda_proj(base_feats, y_arr, n_classes, sw)
        lda_tr = _apply_ridge_lda_proj(base_feats, lda_full)
        feats_full = np.hstack([base_feats, lda_tr])
        hgb_full = HistGradientBoostingClassifier(
            max_iter=int(cfg["max_iter"]),
            learning_rate=float(cfg["learning_rate"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            random_state=int(seed),
        ).fit(feats_full, y_arr, sample_weight=sw)

        mdl = _strip_rng({
            "task": task,
            "feature_count": int(x_arr.shape[1]),
            "train_rows": int(len(y_arr)),
            "n_classes": n_classes,
            "lda": lda_full,
            "hgb": hgb_full,
            "wl": float(wl_opt),
            "temp": float(temp_opt),
            "params": cfg,
        })
        return _wrap_fast(mdl)

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        base_feats = _gas_array_features(np.asarray(x, dtype=np.float64))
        nc = int(model["n_classes"])
        lda_logits = _apply_ridge_lda_proj(base_feats, model["lda"])
        feats = np.hstack([base_feats, lda_logits])
        p_hgb = _align_clf_probs(model["hgb"], feats, nc)

        l_lda = lda_logits * 3.0
        l_lda -= np.max(l_lda, axis=1, keepdims=True)
        l_lda = l_lda - np.log(np.sum(np.exp(l_lda), axis=1, keepdims=True))

        wl = float(model.get("wl", 0.20))
        mix = ((1.0 - wl) * np.log(p_hgb) + wl * l_lda) / max(float(model.get("temp", 1.0)), 1e-3)
        mix -= np.max(mix, axis=1, keepdims=True)
        probs = np.exp(mix)
        return _safe_probs(probs / np.sum(probs, axis=1, keepdims=True), nc)

    def save(self, directory: Path, model: dict) -> list[str]:
        clean = dict(model)
        if clean.get("hgb") is not None and hasattr(clean["hgb"], "_orig"):
            clean["hgb"] = clean["hgb"]._orig
        _dump_family_model(Path(directory) / self.model_files[0], clean)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        return _wrap_fast(_load_family_model(Path(directory) / self.model_files[0]))

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "wl": model.get("wl"),
            "temp": model.get("temp"),
            "params": model.get("params", {}),
        }


BACKENDS = (
    EngineRegimeStageResidHGBBackend(),
    BearingOODDeviceFusionFastBackend(),
    GasArrayLdaHgbCalBackend(),
)


def register(_registry):
    import aux_family

    return [aux_family.register(backend) for backend in BACKENDS]
