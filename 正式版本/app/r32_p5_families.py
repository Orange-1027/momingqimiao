"""R32-P5 pluggable single-row domain-invariant and teammate-fusion auxiliary backends.

Strictly respects the single-row inference contract, strips fit-time sklearn RNG
state for NumPy 1.26 / 2.x portability, uses safe exp(x)-1 arithmetic,
and never leaks validation/terminal rows into fit-time normalizers or routers.
"""
import json
import os
from pathlib import Path

import numpy as np

from r32_p4_families import (
    BearingHgbBalBackend,
    GasDriftMlpBackend,
    GasHgbCalBackend,
    _device_balanced_weights,
    _fit_regime_normalizer,
    _load_joblib,
    _save_joblib,
    _strip_rng,
    _transform_regime,
    _tree_n_jobs,
    gas_drift_features,
)

OPTIN_BLEND_WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 1.00)


def _extract_condition_key(group_name):
    """Extract operating condition token if present in bearing group string."""
    if not group_name:
        return None
    s = str(group_name)
    for token in ("35Hz12kN", "37.5Hz11kN", "40Hz10kN"):
        if token in s:
            return token
    return None


def _fit_bearing_cond_mlp(x_raw, y_fit, seed, groups=None, jitters=(0.05, 0.06), k_clusters=3):
    """Fit scale-jittered conditional MLP experts + confidence/OOD router purely on FIT."""
    from sklearn.cluster import KMeans
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import RobustScaler

    x_raw = np.asarray(x_raw, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    sc = RobustScaler().fit(x_raw)
    center = np.asarray(sc.center_, dtype=np.float64)
    scale = np.where(np.asarray(sc.scale_, dtype=np.float64) < 1e-12, 1.0, np.asarray(sc.scale_, dtype=np.float64))
    x_s = np.clip((x_raw - center) / scale, -10.0, 10.0)

    y_sqrt = np.sqrt(np.maximum(y, 0.0))
    ym, ys = float(y_sqrt.mean()), max(float(y_sqrt.std()), 1.0)
    y_norm = (y_sqrt - ym) / ys

    # Determine cluster assignments from condition tokens if available, else KMeans on FIT
    cond_keys = [_extract_condition_key(g) for g in (groups or [None] * len(y))]
    valid_conds = sorted({k for k in cond_keys if k is not None})
    if len(valid_conds) >= 2 and all(k is not None for k in cond_keys):
        cond_map = {k: i for i, k in enumerate(valid_conds)}
        labels = np.asarray([cond_map[k] for k in cond_keys], dtype=np.int64)
        k_eff = len(valid_conds)
        centroids = np.vstack([x_s[labels == c].mean(axis=0) for c in range(k_eff)])
    else:
        k_eff = min(int(k_clusters), max(1, len(x_s) // 100))
        km = KMeans(n_clusters=k_eff, random_state=int(seed) & 0xFFFFFFFF, n_init=10).fit(x_s)
        labels = km.labels_
        centroids = np.asarray(km.cluster_centers_, dtype=np.float64)

    # Compute p95 FIT distance to assigned centroid for OOD confidence scaling
    assigned_dists = np.linalg.norm(x_s - centroids[labels], axis=1)
    ood_p95 = max(float(np.percentile(assigned_dists, 95)), 1e-6)

    rng = np.random.default_rng(int(seed))

    def _fit_one_mlp(x_in, y_in, r_seed):
        # Augment with multiplicative scale jitter (0.05 and 0.06)
        x_parts = [x_in]
        y_parts = [y_in]
        for s_jit in jitters:
            noise = 1.0 + rng.uniform(-float(s_jit), float(s_jit), size=x_in.shape)
            x_parts.append(np.clip(x_in * noise, -10.0, 10.0))
            y_parts.append(y_in)
        x_aug = np.vstack(x_parts)
        y_aug = np.concatenate(y_parts)
        reg = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="tanh",
            alpha=1e-3,
            learning_rate_init=3e-4,
            batch_size=min(128, max(16, len(x_aug) // 4)),
            max_iter=260,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=int(r_seed) & 0xFFFFFFFF,
        )
        reg.fit(x_aug, y_aug)
        return [np.asarray(w, dtype=np.float64) for w in reg.coefs_], [
            np.asarray(b, dtype=np.float64) for b in reg.intercepts_
        ]

    # Global fallback MLP (device-balanced)
    sw = _device_balanced_weights(y, groups)
    p_draw = sw / sw.sum()
    g_idx = rng.choice(len(y), size=len(y), replace=True, p=p_draw)
    global_mlp = _fit_one_mlp(x_s[g_idx], y_norm[g_idx], int(seed) + 17)

    experts = []
    for c in range(k_eff):
        mask = labels == c
        if mask.sum() >= 60:
            experts.append(_fit_one_mlp(x_s[mask], y_norm[mask], int(seed) + 100 + c))
        else:
            experts.append(global_mlp)

    return {
        "center": center,
        "scale": scale,
        "target_mean": ym,
        "target_scale": ys,
        "centroids": centroids,
        "ood_p95": ood_p95,
        "global_mlp": global_mlp,
        "experts": experts,
    }


def _eval_mlp_weights(x_s, mlp_wb):
    coefs, intercepts = mlp_wb
    h = x_s
    for idx in range(len(coefs) - 1):
        h = np.tanh(h @ coefs[idx] + intercepts[idx])
    out = (h @ coefs[-1] + intercepts[-1])[:, 0]
    return out


def _predict_bearing_cond_mlp(state, x_raw):
    x_raw = np.asarray(x_raw, dtype=np.float64)
    x_s = np.clip((x_raw - state["center"]) / state["scale"], -10.0, 10.0)
    centroids = state["centroids"]
    dists = np.linalg.norm(x_s[:, None, :] - centroids[None, :, :], axis=2)
    best_c = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(len(x_s)), best_c]
    # Confidence in (0, 1]: drops smoothly when distance exceeds 0.85 * ood_p95
    ratio = min_dist / state["ood_p95"]
    conf = np.exp(-np.maximum(0.0, ratio - 0.85))

    ym, ys = state["target_mean"], state["target_scale"]
    g_pred = np.maximum(_eval_mlp_weights(x_s, state["global_mlp"]) * ys + ym, 0.0)

    exp_pred = np.empty(len(x_s), dtype=np.float64)
    for c, expert_wb in enumerate(state["experts"]):
        mask = best_c == c
        if np.any(mask):
            exp_pred[mask] = np.maximum(_eval_mlp_weights(x_s[mask], expert_wb) * ys + ym, 0.0)

    sqrt_pred = conf * exp_pred + (1.0 - conf) * g_pred
    return np.square(sqrt_pred), conf


class BearingCondMlpJitterBackend:
    """Teammate-inspired conditional MLP experts + scale jitter + OOD confidence router."""

    name = "bearing_cond_mlp_jitter"
    declaration_names = ("aux_r32p5_bearing_cond_mlp.json",)
    model_files = ("aux_r32p5_bearing_cond_mlp.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = OPTIN_BLEND_WEIGHTS

    _FORMAT = "zhixun.r32p5-bearing-cond-mlp/1"
    _DEFAULTS = {"jitters": [0.05, 0.06], "k_clusters": 3}

    def default_params(self, task):
        return {"jitters": [0.05, 0.06], "k_clusters": 3}

    def train(self, task, x, y_fit, seed, params, groups=None):
        if task != "regression":
            raise ValueError("bearing_cond_mlp_jitter is regression-only")
        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        state = _fit_bearing_cond_mlp(
            x_raw, y_fit, seed, groups=groups,
            jitters=tuple(resolved["jitters"]), k_clusters=int(resolved["k_clusters"]),
        )
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "train_rows": int(len(y_fit)),
            "params": resolved, "state": state,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("bearing_cond_mlp_jitter feature count mismatch")
        preds, _ = _predict_bearing_cond_mlp(model["state"], x_raw)
        return preds

    def save(self, directory, model):
        _save_joblib(Path(directory) / self.model_files[0], model)
        return [self.model_files[0]]

    def load(self, directory):
        return _load_joblib(Path(directory) / self.model_files[0], self._FORMAT, self.name)

    def describe(self, model):
        return {
            "family": self.name, "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"), "params": model.get("params"),
        }


class BearingCondHgbFusionBackend:
    """OOD-confidence-routed fusion of scale-jittered conditional MLP experts + global bearing_hgb_bal."""

    name = "bearing_cond_hgb_fusion"
    declaration_names = ("aux_r32p5_bearing_fusion.json",)
    model_files = ("aux_r32p5_bearing_fusion.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = OPTIN_BLEND_WEIGHTS

    _FORMAT = "zhixun.r32p5-bearing-cond-hgb-fusion/1"
    _hgb = BearingHgbBalBackend()

    def default_params(self, task):
        return {"in_dist_mlp_w": 0.35, "ood_mlp_w": 0.10, "jitters": [0.05, 0.06], "k_clusters": 3}

    def train(self, task, x, y_fit, seed, params, groups=None):
        if task != "regression":
            raise ValueError("bearing_cond_hgb_fusion is regression-only")
        resolved = {**self.default_params(task), **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        m_hgb = self._hgb.train(task, x_raw, y_fit, seed, {}, groups=groups)
        m_cond = _fit_bearing_cond_mlp(
            x_raw, y_fit, seed, groups=groups,
            jitters=tuple(resolved["jitters"]), k_clusters=int(resolved["k_clusters"]),
        )
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "train_rows": int(len(y_fit)),
            "params": resolved, "hgb": m_hgb, "cond_state": m_cond,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("bearing_cond_hgb_fusion feature count mismatch")
        p_hgb = np.sqrt(np.maximum(self._hgb.predict(model["hgb"], x_raw), 0.0))
        p_cond_sq, conf = _predict_bearing_cond_mlp(model["cond_state"], x_raw)
        p_cond = np.sqrt(np.maximum(p_cond_sq, 0.0))
        w_in = float(model["params"].get("in_dist_mlp_w", 0.35))
        w_ood = float(model["params"].get("ood_mlp_w", 0.10))
        w_mlp = w_ood + (w_in - w_ood) * conf
        return np.square(np.maximum((1.0 - w_mlp) * p_hgb + w_mlp * p_cond, 0.0))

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


class EngineRegimeNasaHgbBackend:
    """Regime-normalized HGB with RUL<=75 tail weighting, FD balancing & NASA quantile suppression."""

    name = "engine_regime_nasa_hgb"
    declaration_names = ("aux_r32p5_engine_nasa_hgb.json",)
    model_files = ("aux_r32p5_engine_nasa_hgb.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = OPTIN_BLEND_WEIGHTS

    _FORMAT = "zhixun.r32p5-engine-nasa-hgb/1"
    _DEFAULTS = {
        "n_regimes": 6,
        "max_iter": 200,
        "learning_rate": 0.055,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 5.0,
        "quantile_weight": 0.18,
        "quantile_alpha": 0.38,
        "tail_boost": 1.15,
    }

    def default_params(self, task):
        return dict(self._DEFAULTS)

    def train(self, task, x, y_fit, seed, params, groups=None):
        if task != "regression":
            raise ValueError("engine_regime_nasa_hgb is regression-only")
        from sklearn.ensemble import HistGradientBoostingRegressor

        resolved = {**self._DEFAULTS, **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        norm_state = _fit_regime_normalizer(x_raw, n_regimes=int(resolved["n_regimes"]), seed=seed)
        x_feat = _transform_regime(norm_state, x_raw)

        # Gentle RUL<=75 tail emphasis without distorting main operating-regime proportions
        y_orig = np.square(np.maximum(y, 0.0))
        sw = np.where(y_orig <= 75.0, float(resolved.get("tail_boost", 1.15)), 1.0)

        est_mse = HistGradientBoostingRegressor(
            max_iter=int(resolved["max_iter"]),
            learning_rate=float(resolved["learning_rate"]),
            max_leaf_nodes=int(resolved["max_leaf_nodes"]),
            min_samples_leaf=int(resolved["min_samples_leaf"]),
            l2_regularization=float(resolved["l2_regularization"]),
            random_state=int(seed) & 0xFFFFFFFF,
        ).fit(x_feat, y, sample_weight=sw)

        qw = float(resolved.get("quantile_weight", 0.22))
        est_q = None
        if qw > 0:
            est_q = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(resolved.get("quantile_alpha", 0.36)),
                max_iter=max(90, int(resolved["max_iter"]) // 2),
                learning_rate=float(resolved["learning_rate"]),
                max_leaf_nodes=int(resolved["max_leaf_nodes"]),
                min_samples_leaf=int(resolved["min_samples_leaf"]),
                l2_regularization=float(resolved["l2_regularization"]),
                random_state=(int(seed) + 1) & 0xFFFFFFFF,
            ).fit(x_feat, y, sample_weight=sw)
        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": int(x_raw.shape[1]), "params": resolved,
            "seed": int(seed), "train_rows": int(len(y)),
            "norm_state": norm_state, "estimator": est_mse, "estimator_q": est_q,
        }

    def predict(self, model, x):
        x_raw = np.asarray(x, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != int(model["feature_count"]):
            raise ValueError("engine_regime_nasa_hgb feature count mismatch")
        x_feat = _transform_regime(model["norm_state"], x_raw)
        pred = np.asarray(model["estimator"].predict(x_feat), dtype=np.float64)
        qw = float(model["params"].get("quantile_weight", 0.22))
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


class EngineRegimeNasaHeteroBackend:
    """Regime-normalized NASA-HGB + ExtraTrees ensemble."""

    name = "engine_regime_nasa_hetero"
    declaration_names = ("aux_r32p5_engine_nasa_hetero.json",)
    model_files = ("aux_r32p5_engine_nasa_hetero.joblib",)
    tasks = ("regression",)
    records_params = True
    accepts_groups = True
    default_blend_space = "sqrt"
    blend_weights = OPTIN_BLEND_WEIGHTS

    _FORMAT = "zhixun.r32p5-engine-nasa-hetero/1"
    _hgb = EngineRegimeNasaHgbBackend()

    def default_params(self, task):
        return {"et_weight": 0.20, "n_estimators": 80, "max_depth": 14}

    def train(self, task, x, y_fit, seed, params, groups=None):
        from sklearn.ensemble import ExtraTreesRegressor

        resolved = {**self.default_params(task), **dict(params or {})}
        m_hgb = self._hgb.train(task, x, y_fit, seed, {}, groups=groups)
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
        # Keep fit parallel while preserving a fixed tree summation order at inference.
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
        w = float(model["params"].get("et_weight", 0.20))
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


class GasHeteroCalBackend:
    """Gas drift-invariant HGB + DriftMLP + FIT-internal OOF temperature calibration."""

    name = "gas_hetero_cal"
    declaration_names = ("aux_r32p5_gas_hetero_cal.json",)
    model_files = ("aux_r32p5_gas_hetero_cal.joblib",)
    tasks = ("classification",)
    records_params = True
    default_blend_space = "logit"
    blend_weights = OPTIN_BLEND_WEIGHTS

    _FORMAT = "zhixun.r32p5-gas-hetero-cal/1"
    _hgb = GasHgbCalBackend()
    _mlp = GasDriftMlpBackend()

    def default_params(self, task):
        return {"hgb_weight": 0.55, "temp_grid": [0.85, 0.95, 1.0, 1.15]}

    def train(self, task, x, y_fit, seed, params):
        if task != "classification":
            raise ValueError("gas_hetero_cal is classification-only")
        from sklearn.model_selection import StratifiedKFold

        resolved = {**self.default_params(task), **dict(params or {})}
        x_raw = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.int64)
        m_hgb = self._hgb.train(task, x_raw, y, seed, {})
        m_mlp = self._mlp.train(task, x_raw, y, seed, {})

        best_temp = 0.95
        uniq, cnts = np.unique(y, return_counts=True)
        if len(uniq) >= 2 and int(cnts.min()) >= 6:
            rng = np.random.default_rng(int(seed))
            if len(y) > 2500:
                sub_idx = rng.choice(len(y), size=2500, replace=False)
                x_cal, y_cal = x_raw[sub_idx], y[sub_idx]
            else:
                x_cal, y_cal = x_raw, y
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed) & 0xFFFFFFFF)
            hgb_classes = list(m_hgb["estimator"].classes_)
            oof_probs = np.zeros((len(y_cal), len(hgb_classes)), dtype=np.float64)
            cls_to_col = {int(c): j for j, c in enumerate(hgb_classes)}
            for tr_idx, va_idx in skf.split(x_cal, y_cal):
                sub_m = self._hgb.train(task, x_cal[tr_idx], y_cal[tr_idx], int(seed) + 7, {"max_iter": 80})
                sub_p = self._hgb.predict(sub_m, x_cal[va_idx])
                for j, c in enumerate(sub_m["estimator"].classes_):
                    if int(c) in cls_to_col:
                        oof_probs[va_idx, cls_to_col[int(c)]] = sub_p[:, j]
            oof_probs = np.clip(oof_probs, 1e-9, 1.0)
            oof_logits = np.log(oof_probs)
            y_cols = np.asarray([cls_to_col.get(int(v), 0) for v in y_cal], dtype=np.int64)
            best_nll = float("inf")
            for temp in resolved.get("temp_grid", [0.85, 0.95, 1.0, 1.15]):
                scaled = oof_logits / float(temp)
                scaled -= scaled.max(axis=1, keepdims=True)
                p_t = np.exp(scaled)
                p_t /= p_t.sum(axis=1, keepdims=True)
                nll = -float(np.mean(np.log(np.clip(p_t[np.arange(len(y_cal)), y_cols], 1e-9, 1.0))))
                if nll < best_nll:
                    best_nll = nll
                    best_temp = float(temp)

        return {
            "format": self._FORMAT, "family": self.name, "task": task,
            "feature_count": m_hgb["feature_count"], "train_rows": m_hgb["train_rows"],
            "params": resolved, "temperature": best_temp, "hgb": m_hgb, "mlp": m_mlp,
        }

    def predict(self, model, x):
        w = float(model["params"].get("hgb_weight", 0.65))
        temp = float(model.get("temperature", 1.0))
        p_hgb = np.clip(self._hgb.predict(model["hgb"], x), 1e-9, 1.0)
        p_mlp = np.clip(self._mlp.predict(model["mlp"], x), 1e-9, 1.0)
        logits = (w * np.log(p_hgb) + (1.0 - w) * np.log(p_mlp)) / max(temp, 0.5)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)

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


BACKENDS = (
    BearingCondMlpJitterBackend(),
    BearingCondHgbFusionBackend(),
    EngineRegimeNasaHgbBackend(),
    EngineRegimeNasaHeteroBackend(),
    GasHeteroCalBackend(),
)


def register(_registry):
    import aux_family

    names = []
    for backend in BACKENDS:
        names.append(aux_family.register(backend))
    return names
