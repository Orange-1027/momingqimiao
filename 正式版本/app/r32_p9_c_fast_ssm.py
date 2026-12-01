"""Stage 2 P7 CPU Acceleration Engine for P9-C Temporal & Physics Models (Zero-Loss).

Strictly preserves model weights, predictions (<1e-9 parity vs reference), and single-row N=1 SDK contract:
- Eliminates `_det_matmul` Python loops in N=1 & single-thread batch transforms and Polyak-ResNet forward passes.
- Precompiles regime lookup tables, contiguous C-order projection matrices, and inverse std scalers at load time.
- Fuses multi-head FastHGB tree evaluations (single x_row Python list conversion across MSE/MAE/Quantile heads).
- Replaces 3x np.median(list), 3x3 np.linalg.solve, and per-row np.concatenate allocations in causal filters.
- Skips mathematically unused Track A base when v1 coh_gate == 1.0 and skips main MLP when blend_weight == 1.0
  (preserving exact fail-safe fallback to main MLP on any exception).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import aux_family
import fast_infer
import r32_p9_c_families as ref_fam

_ACTIVE_IDX_TUPLE = tuple(int(v) for v in ref_fam._ACTIVE_IDX.tolist())
_DEG_POS_TUPLE = tuple(int(v) for v in ref_fam._DEG_POS.tolist())
_LAT8_IDX_TUPLE = tuple(int(v) for v in ref_fam._LAT8_IDX.tolist())
_G_KEY_IDX = (1, 2, 7, 10, 13, 25, 26, 29)
_REGIME_CENTERS_LIST = ref_fam._REGIME_CENTERS.tolist()
_REGIME_INV_VAR = [1.0 / (s * s) for s in ref_fam._REGIME_SCALES.tolist()]
_ALPHAS_4 = tuple(1.0 - math.exp(-1.0 / h) for h in (5, 15, 45, 120))
_BETAS_8 = np.geomspace(0.32, 2.50, 8)
_G_EXP = 0.4 / 1.4


def _py_median_sorted(vals: list[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    mid = n >> 1
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _assign_regime_n1(s0: float, s1: float, s2: float) -> int:
    best_r = 0
    best_d = float("inf")
    iv0, iv1, iv2 = _REGIME_INV_VAR[0], _REGIME_INV_VAR[1], _REGIME_INV_VAR[2]
    for r in range(6):
        c = _REGIME_CENTERS_LIST[r]
        d0 = s0 - c[0]
        d1 = s1 - c[1]
        d2 = s2 - c[2]
        d = d0 * d0 * iv0 + d1 * d1 * iv1 + d2 * d2 * iv2
        if d < best_d:
            best_d = d
            best_r = r
    return best_r


def _assign_regime_and_soft_v2_n1(s0: float, s1: float, s2: float) -> tuple[int, list[float]]:
    best_r = 0
    best_d = float("inf")
    iv0, iv1, iv2 = _REGIME_INV_VAR[0], _REGIME_INV_VAR[1], _REGIME_INV_VAR[2]
    d2s = [0.0] * 6
    for r in range(6):
        c = _REGIME_CENTERS_LIST[r]
        d0 = s0 - c[0]
        d1 = s1 - c[1]
        d2 = s2 - c[2]
        d = d0 * d0 * iv0 + d1 * d1 * iv1 + d2 * d2 * iv2
        d2s[r] = d
        if d < best_d:
            best_d = d
            best_r = r
    soft = [0.0] * 6
    wsum = 0.0
    for r in range(6):
        w = math.exp(-min(0.5 * (d2s[r] - best_d), 30.0))
        soft[r] = w
        wsum += w
    inv_w = 1.0 / max(wsum, 1e-12)
    for r in range(6):
        soft[r] *= inv_w
    return best_r, soft


def _fill_targets_50_n1(row: np.ndarray, out_targets: np.ndarray) -> tuple[float, float, float, float]:
    """Compute 17 active sensors + 33 thermodynamic invariants in scalar math into out_targets[0:50].
    Returns (s0, s1, s2, far_b).
    """
    r0 = float(row[0])
    r1 = float(row[1])
    r2 = float(row[2])
    r3 = float(row[3])
    r4 = float(row[4])
    r5 = float(row[5])
    r6 = float(row[6])
    r7 = float(row[7])
    r8 = float(row[8])
    r9 = float(row[9])
    r10 = float(row[10])
    r11 = float(row[11])
    r12 = float(row[12])
    r13 = float(row[13])
    r14 = float(row[14])
    r15 = float(row[15])
    r16 = float(row[16])
    r19 = float(row[19])
    r20 = float(row[20])
    s0 = float(row[21])
    s1 = float(row[22])
    s2 = float(row[23])

    # 17 active sensors (_ACTIVE_IDX)
    out_targets[0] = r1
    out_targets[1] = r2
    out_targets[2] = r3
    out_targets[3] = r5
    out_targets[4] = r6
    out_targets[5] = r7
    out_targets[6] = r8
    out_targets[7] = r9
    out_targets[8] = r10
    out_targets[9] = r11
    out_targets[10] = r12
    out_targets[11] = r13
    out_targets[12] = r14
    out_targets[13] = r15
    out_targets[14] = r16
    out_targets[15] = r19
    out_targets[16] = r20

    # 33 gas-path physics invariants
    p2_safe = r4 if r4 > 0.1 else 0.1
    p15_safe = r5 if r5 > 0.1 else 0.1
    p30_safe = r6 if r6 > 0.1 else 0.1
    ps30_safe = r10 if r10 > 0.1 else 0.1
    t2_safe = r0 if r0 > 1.0 else 1.0
    t24_safe = r1 if r1 > 1.0 else 1.0
    t30_safe = r2 if r2 > 1.0 else 1.0

    pr_fan = r5 / p2_safe
    pr_hpc = r6 / p15_safe
    pr_tot = r6 / p2_safe
    pr_static = r10 / p30_safe
    tr_lpc = r1 / t2_safe
    tr_hpc = r2 / t24_safe
    tr_core = r3 / t30_safe
    tr_tot = r3 / t2_safe

    pr_fan_c = pr_fan if pr_fan > 1.001 else 1.001
    pr_hpc_c = pr_hpc if pr_hpc > 1.001 else 1.001
    tr_lpc_d = tr_lpc - 1.0
    tr_hpc_d = tr_hpc - 1.0
    eta_lpc = (pr_fan_c ** _G_EXP - 1.0) / (tr_lpc_d if tr_lpc_d > 0.02 else 0.02)
    eta_hpc = (pr_hpc_c ** _G_EXP - 1.0) / (tr_hpc_d if tr_hpc_d > 0.05 else 0.05)

    ent_lpc = math.log(tr_lpc if tr_lpc > 0.1 else 0.1) - _G_EXP * math.log(pr_fan if pr_fan > 0.1 else 0.1)
    ent_hpc = math.log(tr_hpc if tr_hpc > 0.1 else 0.1) - _G_EXP * math.log(pr_hpc if pr_hpc > 0.1 else 0.1)
    ent_tot = math.log(tr_tot if tr_tot > 0.1 else 0.1) - _G_EXP * math.log(r9 if r9 > 0.1 else 0.1)

    wf = r11 * r10
    comb_dT = r3 - r2
    abs_comb = abs(comb_dT)
    fuel_dT = wf / (abs_comb if abs_comb > 10.0 else 10.0)
    hpc_w = r2 - r1
    abs_lpc_w = abs(r1 - r0)
    w_ratio = hpc_w / (abs_lpc_w if abs_lpc_w > 5.0 else 5.0)

    t2_norm = r0 / 518.67
    sq_th = math.sqrt(t2_norm if t2_norm > 0.2 else 0.2)
    nf_slip = r12 - (r7 / sq_th)
    nc_slip = r13 - (r8 / sq_th)
    sp_ratio = r8 / (r7 if r7 > 100.0 else 100.0)
    csp_ratio = r13 / (r12 if r12 > 100.0 else 100.0)
    nc_diff = r8 - r13
    nf_diff = r7 - r12

    cool_tot = r19 + r20
    cool_rat = r19 / (r20 if r20 > 0.1 else 0.1)
    cool_p30 = cool_tot / p30_safe
    cool_ps30 = cool_tot / ps30_safe
    epr_safe = r9 if r9 > 0.1 else 0.1
    bpr_epr = r14 / epr_safe
    bpr_phi_p = r14 * r11
    bpr_phi_r = r14 / (r11 if r11 > 0.1 else 0.1)
    t50_ps30 = r3 / ps30_safe
    bleed_t30 = r16 / (r2 if r2 > 100.0 else 100.0)

    out_targets[17] = pr_fan
    out_targets[18] = pr_hpc
    out_targets[19] = pr_tot
    out_targets[20] = pr_static
    out_targets[21] = tr_lpc
    out_targets[22] = tr_hpc
    out_targets[23] = tr_core
    out_targets[24] = tr_tot
    out_targets[25] = eta_lpc
    out_targets[26] = eta_hpc
    out_targets[27] = ent_lpc
    out_targets[28] = ent_hpc
    out_targets[29] = ent_tot
    out_targets[30] = wf
    out_targets[31] = comb_dT
    out_targets[32] = fuel_dT
    out_targets[33] = hpc_w
    out_targets[34] = w_ratio
    out_targets[35] = nf_slip
    out_targets[36] = nc_slip
    out_targets[37] = sp_ratio
    out_targets[38] = csp_ratio
    out_targets[39] = nc_diff
    out_targets[40] = nf_diff
    out_targets[41] = cool_tot
    out_targets[42] = cool_rat
    out_targets[43] = cool_p30
    out_targets[44] = cool_ps30
    out_targets[45] = bpr_epr
    out_targets[46] = bpr_phi_p
    out_targets[47] = bpr_phi_r
    out_targets[48] = t50_ps30
    out_targets[49] = bleed_t30

    return s0, s1, s2, r15


def _compile_regime_entry(rm: dict, is_fb: bool, is_v2: bool) -> dict:
    jr = np.ascontiguousarray(rm["J_r"], dtype=np.float64)
    entry = {
        "is_fb": bool(is_fb),
        "s_mu": np.ascontiguousarray(rm["s_mu"], dtype=np.float64),
        "inv_s_sd": np.ascontiguousarray(1.0 / rm["s_sd"], dtype=np.float64),
        "fb_mu": float(rm["fb_mu"]),
        "inv_fb_sd": 1.0 / float(rm["fb_sd"]),
        "W": np.ascontiguousarray(rm["W"], dtype=np.float64),
        "b": np.ascontiguousarray(rm["b"], dtype=np.float64),
        "inv_r_sd": np.ascontiguousarray(1.0 / rm["r_sd"], dtype=np.float64),
        "base_r": np.ascontiguousarray(rm["base_r"], dtype=np.float64),
        "jr0": np.ascontiguousarray(jr[:, 0], dtype=np.float64),
        "jr1": np.ascontiguousarray(jr[:, 1], dtype=np.float64),
        "J_r_T": np.ascontiguousarray(jr.T, dtype=np.float64),
        "inv_sqrt_noise": np.ascontiguousarray(rm["inv_sqrt_noise"], dtype=np.float64),
        "inv_sigma_noise": np.ascontiguousarray(rm["inv_sigma_noise"], dtype=np.float64),
        "ged_noise_proj": np.ascontiguousarray(rm["ged_noise_proj"], dtype=np.float64),
        "var_h_hpc": float(rm["var_h_hpc"]),
        "var_h_fan": float(rm["var_h_fan"]),
    }
    if not is_v2:
        entry["G_2d_T"] = np.ascontiguousarray(rm["G_2d"].T, dtype=np.float64)
        entry["w_hpc_1d"] = np.ascontiguousarray(rm["w_hpc_1d"], dtype=np.float64)
        entry["w_fan_1d"] = np.ascontiguousarray(rm["w_fan_1d"], dtype=np.float64)
    else:
        entry["G_2d_T"] = np.ascontiguousarray(rm["G_2d_noise"].T, dtype=np.float64)
        entry["w_hpc_1d"] = np.ascontiguousarray(rm["w_hpc_noise"], dtype=np.float64)
        entry["w_fan_1d"] = np.ascontiguousarray(rm["w_fan_noise"], dtype=np.float64)
        entry["G_2d_tot_T"] = np.ascontiguousarray(rm["G_2d_tot"].T, dtype=np.float64)
        entry["w_hpc_tot"] = np.ascontiguousarray(rm["w_hpc_tot"], dtype=np.float64)
        entry["w_fan_tot"] = np.ascontiguousarray(rm["w_fan_tot"], dtype=np.float64)
        entry["inv_sqrt_tot"] = np.ascontiguousarray(rm["inv_sqrt_tot"], dtype=np.float64)
        entry["ged_tot_proj"] = np.ascontiguousarray(rm["ged_tot_proj"], dtype=np.float64)
    return entry


def compile_env(env: dict, is_v2: bool) -> dict:
    if env.get("_fast_compiled") and bool(env.get("_fast_is_v2")) == bool(is_v2):
        return env
    lut = [None] * 6
    first_rm = None
    for r in range(6):
        rm, is_fb = ref_fam._nearest_rm(env, r)
        if rm is not None:
            comp = _compile_regime_entry(rm, is_fb, is_v2=is_v2)
            lut[r] = comp
            if first_rm is None:
                first_rm = comp
    env["_fast_lut"] = lut
    env["_fast_default_rm"] = first_rm
    env["_fast_is_v2"] = bool(is_v2)
    env["_fast_inv_cov_cross"] = np.ascontiguousarray(env["inv_cov_cross"], dtype=np.float64)
    if not is_v2:
        env["_fast_g_mu"] = np.ascontiguousarray(env["g_mu"], dtype=np.float64)
        env["_fast_inv_g_sd"] = np.ascontiguousarray(1.0 / env["g_sd"], dtype=np.float64)
    else:
        gs = env["global_surface"]
        env["_fast_gs"] = {
            "s_mu": np.ascontiguousarray(gs["s_mu"], dtype=np.float64),
            "inv_s_sd": np.ascontiguousarray(1.0 / gs["s_sd"], dtype=np.float64),
            "fb_mu": float(gs["fb_mu"]),
            "inv_fb_sd": 1.0 / float(gs["fb_sd"]),
            "W": np.ascontiguousarray(gs["W"], dtype=np.float64),
            "b": np.ascontiguousarray(gs["b"], dtype=np.float64),
            "inv_r_sd": np.ascontiguousarray(1.0 / gs["r_sd"], dtype=np.float64),
        }
    env["_fast_compiled"] = True
    return env


def compile_resnet(net: dict) -> dict:
    if net.get("_fast_compiled"):
        return net
    net["_inv_sd"] = np.ascontiguousarray(1.0 / net["sd"], dtype=np.float64)
    net["_mu"] = np.ascontiguousarray(net["mu"], dtype=np.float64)
    for k in ("W0", "b0", "W1a", "b1a", "W1b", "b1b", "W2a", "b2a", "W2b", "b2b", "W_main"):
        net[k] = np.ascontiguousarray(net[k], dtype=np.float64)
    net["_fast_compiled"] = True
    return net


def predict_resnet_1d(net: dict, x_feat_1d: np.ndarray) -> float:
    compile_resnet(net)
    z = np.clip((x_feat_1d - net["_mu"]) * net["_inv_sd"], -6.0, 6.0)
    u0 = z @ net["W0"] + net["b0"]
    h0 = u0 / (1.0 + np.exp(-np.clip(u0, -25.0, 25.0)))
    u1 = h0 @ net["W1a"] + net["b1a"]
    a1 = u1 / (1.0 + np.exp(-np.clip(u1, -25.0, 25.0)))
    h1 = h0 + 0.5 * (a1 @ net["W1b"] + net["b1b"])
    u2 = h1 @ net["W2a"] + net["b2a"]
    a2 = u2 / (1.0 + np.exp(-np.clip(u2, -25.0, 25.0)))
    h2 = h1 + 0.5 * (a2 @ net["W2b"] + net["b2b"])
    val = (float(np.dot(h2, net["W_main"])) + float(net["b_main"])) * float(net["y_sd"]) + float(net["y_mu"])
    return val if val > 0.0 else 0.0


def predict_resnet_batch(net: dict, x_feat: np.ndarray) -> np.ndarray:
    compile_resnet(net)
    z = np.clip((x_feat - net["_mu"]) * net["_inv_sd"], -6.0, 6.0)
    u0 = z @ net["W0"] + net["b0"]
    h0 = u0 / (1.0 + np.exp(-np.clip(u0, -25.0, 25.0)))
    u1 = h0 @ net["W1a"] + net["b1a"]
    a1 = u1 / (1.0 + np.exp(-np.clip(u1, -25.0, 25.0)))
    h1 = h0 + 0.5 * (a1 @ net["W1b"] + net["b1b"])
    u2 = h1 @ net["W2a"] + net["b2a"]
    a2 = u2 / (1.0 + np.exp(-np.clip(u2, -25.0, 25.0)))
    h2 = h1 + 0.5 * (a2 @ net["W2b"] + net["b2b"])
    return np.maximum(0.0, (h2 @ net["W_main"] + net["b_main"]) * net["y_sd"] + net["y_mu"])


class FusedFastHGBGroup:
    """Single-pass tree traversal across multiple weighted HGB regressors for N=1."""

    def __init__(self, estimators: list[Any], weights: tuple[float, ...], cast_float32: bool = False):
        self.weights = tuple(float(w) for w in weights)
        self.cast_float32 = bool(cast_float32)
        self.orig_estimators = [getattr(e, "_orig", e) for e in estimators]
        self.bases: list[float] = []
        self.trees: list[tuple[int, list[bool], list[int], list[float], list[int], list[int], list[float], list[bool]]] = []
        self._can_fuse = True

        for hi, est in enumerate(self.orig_estimators):
            compiled = fast_infer._to_py_tree_hgb(est)
            if compiled is None:
                self._can_fuse = False
                break
            base, tlist = compiled
            if len(base) != 1:
                self._can_fuse = False
                break
            self.bases.append(float(base[0]))
            for _, is_leaf, fidx, thr, left, right, val, mleft in tlist:
                self.trees.append((hi, is_leaf, fidx, thr, left, right, val, mleft))

        self.n_heads = len(self.orig_estimators)

    def predict_n1(self, x_1d: np.ndarray) -> float:
        if not self._can_fuse:
            x2 = np.asarray(x_1d, dtype=np.float32 if self.cast_float32 else np.float64).reshape(1, -1)
            acc = 0.0
            for w, est in zip(self.weights, self.orig_estimators):
                p = float(est.predict(x2)[0])
                if p > 0.0:
                    acc += w * p
            return acc

        if self.cast_float32:
            x_list = x_1d.astype(np.float32).tolist()
        else:
            x_list = x_1d.tolist()
        raws = list(self.bases)
        for hi, is_leaf, fidx, thr, left, right, val, mleft in self.trees:
            idx = 0
            while not is_leaf[idx]:
                xv = x_list[fidx[idx]]
                if xv != xv:
                    idx = left[idx] if mleft[idx] else right[idx]
                elif xv <= thr[idx]:
                    idx = left[idx]
                else:
                    idx = right[idx]
            raws[hi] += val[idx]
        acc = 0.0
        for w, r in zip(self.weights, raws):
            if r > 0.0:
                acc += w * r
        return acc

    def predict_batch(self, x_2d: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_2d, dtype=np.float32 if self.cast_float32 else np.float64)
        out = np.zeros(arr.shape[0], dtype=np.float64)
        for w, est in zip(self.weights, self.orig_estimators):
            p = np.asarray(est.predict(arr), dtype=np.float64)
            out += w * np.maximum(0.0, p)
        return out


class FastN1Workspace:
    """Reusable N=1 preallocated buffers to eliminate per-row array allocations."""

    def __init__(self):
        self.targets = np.empty(50, dtype=np.float64)
        self.des = np.empty(9, dtype=np.float64)
        self.g_des = np.empty(4, dtype=np.float64)
        self.f82 = np.empty(82, dtype=np.float64)
        self.f104 = np.empty(104, dtype=np.float64)
        self.x_ssm_v1 = np.empty(180, dtype=np.float64)
        self.x_ssm_v2 = np.empty(202, dtype=np.float64)
        self.lat16 = np.empty(16, dtype=np.float64)
        self.z16 = np.empty(16, dtype=np.float64)


def transform_physics_n1_v1(row: np.ndarray, env: dict, ws: FastN1Workspace) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    compile_env(env, is_v2=False)
    s0, s1, s2, far_b = _fill_targets_50_n1(row, ws.targets)
    reg = _assign_regime_n1(s0, s1, s2)
    rm = env["_fast_lut"][reg]

    f82 = ws.f82
    z_all = f82[:50]
    gls = f82[50:66]
    ged_n = f82[66:72]
    reg_oh = f82[72:78]

    if rm is None:
        np.clip((ws.targets - env["_fast_g_mu"]) * env["_fast_inv_g_sd"], -12.0, 12.0, out=z_all)
        gls.fill(0.0)
        ged_n.fill(0.0)
    else:
        smu = rm["s_mu"]
        isd = rm["inv_s_sd"]
        sz0 = min(max((s0 - float(smu[0])) * float(isd[0]), -3.5), 3.5)
        sz1 = min(max((s1 - float(smu[1])) * float(isd[1]), -3.5), 3.5)
        sz2 = min(max((s2 - float(smu[2])) * float(isd[2]), -3.5), 3.5)
        fbz = min(max((far_b - rm["fb_mu"]) * rm["inv_fb_sd"], -3.5), 3.5)
        des = ws.des
        des[0] = sz0
        des[1] = sz1
        des[2] = sz2
        if rm["is_fb"]:
            des[3] = 0.0
            des[4] = 0.0
            des[5] = 0.0
            des[6] = 0.0
            des[7] = 0.0
        else:
            des[3] = sz0 * sz0
            des[4] = sz1 * sz1
            des[5] = sz0 * sz1
            des[6] = sz0 * sz2
            des[7] = sz1 * sz2
        des[8] = fbz
        np.clip((ws.targets - (des @ rm["W"] + rm["b"])) * rm["inv_r_sd"], -12.0, 12.0, out=z_all)

        z16 = ws.z16
        for j, idx in enumerate(_DEG_POS_TUPLE):
            z16[j] = z_all[idx]
        z16_c = z16 - rm["base_r"]
        h_2d = z16_c @ rm["G_2d_T"]
        h0 = float(h_2d[0])
        h1 = float(h_2d[1])
        err_2d = z16_c - (h0 * rm["jr0"] + h1 * rm["jr1"])
        v_2d = err_2d @ rm["inv_sqrt_noise"]
        chi2_2d = float(np.dot(v_2d, v_2d))

        h_hpc = float(np.dot(z16_c, rm["w_hpc_1d"]))
        h_fan = float(np.dot(z16_c, rm["w_fan_1d"]))
        err_hpc = z16_c - h_hpc * rm["jr0"]
        err_fan = z16_c - h_fan * rm["jr1"]
        vh = err_hpc @ rm["inv_sqrt_noise"]
        vf = err_fan @ rm["inv_sqrt_noise"]
        vz = z16_c @ rm["inv_sqrt_noise"]
        chi2_hpc = float(np.dot(vh, vh))
        chi2_fan = float(np.dot(vf, vf))
        chi2_zero = float(np.dot(vz, vz))

        llr_fan = 0.5 * (chi2_hpc - chi2_fan)
        z_pf = llr_fan * 0.25
        if z_pf > 25.0:
            z_pf = 25.0
        elif z_pf < -25.0:
            z_pf = -25.0
        p_fan = 1.0 / (1.0 + math.exp(-z_pf))
        llr_deg = 0.5 * (chi2_zero - chi2_2d)

        gls[0] = h0
        gls[1] = h1
        gls[2] = h_hpc
        gls[3] = h_fan
        gls[4] = h0 if h0 > h1 else h1
        gls[5] = h0 + h1
        gls[6] = math.sqrt(h0 * h0 + h1 * h1)
        gls[7] = math.sqrt(chi2_zero if chi2_zero > 0.0 else 0.0)
        gls[8] = math.sqrt(chi2_2d if chi2_2d > 0.0 else 0.0)
        gls[9] = math.sqrt(chi2_hpc if chi2_hpc > 0.0 else 0.0)
        gls[10] = math.sqrt(chi2_fan if chi2_fan > 0.0 else 0.0)
        gls[11] = min(max(llr_fan, -50.0), 50.0)
        gls[12] = p_fan
        gls[13] = math.sqrt(llr_deg if llr_deg > 0.0 else 0.0)
        gls[14] = math.log(h_hpc + 0.3 if (h_hpc + 0.3) > 0.05 else 0.05)
        gls[15] = math.log(h_fan + 0.3 if (h_fan + 0.3) > 0.05 else 0.05)
        ged_n[:] = z16_c @ rm["ged_noise_proj"]

    for r_i in range(6):
        reg_oh[r_i] = 1.0 if r_i == reg else 0.0
    f82[78] = 1.0 if far_b < 0.025 else 0.0
    f82[79] = s0
    f82[80] = s1
    f82[81] = s2

    if rm is None:
        for j, idx in enumerate(_DEG_POS_TUPLE):
            ws.z16[j] = z_all[idx]
    ws.lat16[:7] = gls[:7]
    ws.lat16[7:13] = ged_n
    ws.lat16[13:16] = gls[11:14]
    return f82, ws.z16, ws.lat16, reg


def transform_physics_n1_v2(row: np.ndarray, env: dict, ws: FastN1Workspace) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    compile_env(env, is_v2=True)
    s0, s1, s2, far_b = _fill_targets_50_n1(row, ws.targets)
    reg, soft_reg = _assign_regime_and_soft_v2_n1(s0, s1, s2)
    rm = env["_fast_lut"][reg]

    gs = env["_fast_gs"]
    g_smu = gs["s_mu"]
    g_isd = gs["inv_s_sd"]
    ws.g_des[0] = min(max((s0 - float(g_smu[0])) * float(g_isd[0]), -3.5), 3.5)
    ws.g_des[1] = min(max((s1 - float(g_smu[1])) * float(g_isd[1]), -3.5), 3.5)
    ws.g_des[2] = min(max((s2 - float(g_smu[2])) * float(g_isd[2]), -3.5), 3.5)
    ws.g_des[3] = min(max((far_b - gs["fb_mu"]) * gs["inv_fb_sd"], -3.5), 3.5)
    z_glob = np.clip((ws.targets - (ws.g_des @ gs["W"] + gs["b"])) * gs["inv_r_sd"], -12.0, 12.0)

    f104 = ws.f104
    z_all = f104[:50]
    gls_n = f104[50:66]
    gls_t = f104[66:80]
    ged_n = f104[80:86]
    g_key = f104[86:94]
    soft_out = f104[94:100]

    if rm is None:
        z_all[:] = z_glob
        gls_n.fill(0.0)
        gls_t.fill(0.0)
        ged_n.fill(0.0)
    else:
        if rm["is_fb"]:
            z_all[:] = z_glob
        else:
            smu = rm["s_mu"]
            isd = rm["inv_s_sd"]
            sz0 = min(max((s0 - float(smu[0])) * float(isd[0]), -3.5), 3.5)
            sz1 = min(max((s1 - float(smu[1])) * float(isd[1]), -3.5), 3.5)
            sz2 = min(max((s2 - float(smu[2])) * float(isd[2]), -3.5), 3.5)
            fbz = min(max((far_b - rm["fb_mu"]) * rm["inv_fb_sd"], -3.5), 3.5)
            des = ws.des
            des[0] = sz0
            des[1] = sz1
            des[2] = sz2
            des[3] = sz0 * sz0
            des[4] = sz1 * sz1
            des[5] = sz0 * sz1
            des[6] = sz0 * sz2
            des[7] = sz1 * sz2
            des[8] = fbz
            np.clip((ws.targets - (des @ rm["W"] + rm["b"])) * rm["inv_r_sd"], -12.0, 12.0, out=z_all)

        z16 = ws.z16
        for j, idx in enumerate(_DEG_POS_TUPLE):
            z16[j] = z_all[idx]
        z16_c = z16 - rm["base_r"]

        h_2d = z16_c @ rm["G_2d_T"]
        h0, h1 = float(h_2d[0]), float(h_2d[1])
        err_2d = z16_c - (h0 * rm["jr0"] + h1 * rm["jr1"])
        v2d = err_2d @ rm["inv_sqrt_noise"]
        chi2_2d = float(np.dot(v2d, v2d))

        h_hpc = float(np.dot(z16_c, rm["w_hpc_1d"]))
        h_fan = float(np.dot(z16_c, rm["w_fan_1d"]))
        vh = (z16_c - h_hpc * rm["jr0"]) @ rm["inv_sqrt_noise"]
        vf = (z16_c - h_fan * rm["jr1"]) @ rm["inv_sqrt_noise"]
        vz = z16_c @ rm["inv_sqrt_noise"]
        chi2_hpc = float(np.dot(vh, vh))
        chi2_fan = float(np.dot(vf, vf))
        chi2_zero = float(np.dot(vz, vz))

        llr_fan = 0.5 * (chi2_hpc - chi2_fan)
        z_pf = min(max(llr_fan * 0.25, -25.0), 25.0)
        p_fan = 1.0 / (1.0 + math.exp(-z_pf))
        llr_deg = 0.5 * (chi2_zero - chi2_2d)

        gls_n[0] = h0
        gls_n[1] = h1
        gls_n[2] = h_hpc
        gls_n[3] = h_fan
        gls_n[4] = h0 if h0 > h1 else h1
        gls_n[5] = h0 + h1
        gls_n[6] = math.sqrt(h0 * h0 + h1 * h1)
        gls_n[7] = math.sqrt(chi2_zero if chi2_zero > 0.0 else 0.0)
        gls_n[8] = math.sqrt(chi2_2d if chi2_2d > 0.0 else 0.0)
        gls_n[9] = math.sqrt(chi2_hpc if chi2_hpc > 0.0 else 0.0)
        gls_n[10] = math.sqrt(chi2_fan if chi2_fan > 0.0 else 0.0)
        gls_n[11] = min(max(llr_fan, -50.0), 50.0)
        gls_n[12] = p_fan
        gls_n[13] = math.sqrt(llr_deg if llr_deg > 0.0 else 0.0)
        gls_n[14] = math.log(h_hpc + 0.3 if (h_hpc + 0.3) > 0.05 else 0.05)
        gls_n[15] = math.log(h_fan + 0.3 if (h_fan + 0.3) > 0.05 else 0.05)
        ged_n[:] = z16_c @ rm["ged_noise_proj"]

        ht_2d = z16_c @ rm["G_2d_tot_T"]
        ht0, ht1 = float(ht_2d[0]), float(ht_2d[1])
        ht_hpc = float(np.dot(z16_c, rm["w_hpc_tot"]))
        ht_fan = float(np.dot(z16_c, rm["w_fan_tot"]))
        vt2 = (z16_c - (ht0 * rm["jr0"] + ht1 * rm["jr1"])) @ rm["inv_sqrt_tot"]
        vt0 = z16_c @ rm["inv_sqrt_tot"]
        chi2_t2 = float(np.dot(vt2, vt2))
        chi2_t0 = float(np.dot(vt0, vt0))
        gls_t[0] = ht0
        gls_t[1] = ht1
        gls_t[2] = ht_hpc
        gls_t[3] = ht_fan
        gls_t[4] = ht0 if ht0 > ht1 else ht1
        gls_t[5] = math.sqrt(chi2_t0 if chi2_t0 > 0.0 else 0.0)
        gls_t[6] = math.sqrt(chi2_t2 if chi2_t2 > 0.0 else 0.0)
        d_t = 0.5 * (chi2_t0 - chi2_t2)
        gls_t[7] = math.sqrt(d_t if d_t > 0.0 else 0.0)
        gls_t[8:14] = z16_c @ rm["ged_tot_proj"]

    for j, idx in enumerate(_G_KEY_IDX):
        g_key[j] = z_glob[idx]
    for r_i in range(6):
        soft_out[r_i] = soft_reg[r_i]
    f104[100] = 1.0 if far_b < 0.025 else 0.0
    f104[101] = s0
    f104[102] = s1
    f104[103] = s2

    if rm is None:
        for j, idx in enumerate(_DEG_POS_TUPLE):
            ws.z16[j] = z_all[idx]
    ws.lat16[:7] = gls_n[:7]
    ws.lat16[7:13] = ged_n
    ws.lat16[13:16] = gls_n[11:14]
    return f104, ws.z16, ws.lat16, reg


class FastBOCPDRBPFFilterV1:
    """Drop-in fast causal replacement for _BOCPDRBPFFilter (exact same state & outputs)."""

    def __init__(self, env: dict, use_bocpd: bool = True):
        compile_env(env, is_v2=False)
        self.env = env
        self.use_bocpd = bool(use_bocpd)
        self.betas = _BETAS_8
        self.K = 8
        self.alphas = _ALPHAS_4
        self.prior_life_mean = float(env.get("prior_life_mean", 215.0))
        self.prior_life_std = float(env.get("prior_life_std", 55.0))
        self.h_fail = (
            min(max(float(env.get("h_fail_hpc", 1.20)), 0.7), 1.4),
            min(max(float(env.get("h_fail_fan", 1.25)), 0.7), 1.4),
        )
        self.inv_cov_cross = env["_fast_inv_cov_cross"]
        self.prior_prec = np.diag([1.0 / (0.28 ** 2), 1.0 / (0.14 ** 2)])
        self.prior_mean = np.array([0.0, 0.10], dtype=np.float64)
        self.prior_eta = self.prior_prec @ self.prior_mean
        self._feat_buf = np.empty(98, dtype=np.float64)
        self._lut = env["_fast_lut"]
        self._default_rm = env["_fast_default_rm"]
        self.reset_all()

    def reset_all(self):
        self._init = False
        self.resets = 0
        self.stream_steps = 0
        self.prev_z16 = None
        self.prev_h2_0 = 0.0
        self.prev_h2_1 = 0.0
        self.prev_reg = -1
        self.win_cos: list[float] = []
        self.win_dh: list[float] = []
        self.win_maha: list[float] = []
        self._reset_unit(None, None, 0.0, 0.0, 0)

    def _reset_unit(self, z16, lat8, h0: float, h1: float, reg_id: int):
        self.t_step = 0
        if lat8 is None:
            self.emas = np.zeros((4, 8), dtype=np.float64)
            self.init_sum = np.zeros(8, dtype=np.float64)
            self.init_cnt = 0
            self.z16_ema = np.zeros(16, dtype=np.float64)
            self.h_ema0 = 0.0
            self.h_ema1 = 0.0
        else:
            self.emas = np.repeat(lat8[None, :], 4, axis=0)
            self.init_sum = lat8.copy()
            self.init_cnt = 1
            self.z16_ema = z16.copy()
            self.h_ema0 = h0
            self.h_ema1 = h1

        self.seen_non_r0 = (reg_id != 0) if z16 is not None else False
        self.r0_streak = 1 if (z16 is not None and reg_id == 0) else 0
        self.non_r0_count = 1 if (z16 is not None and reg_id != 0) else 0
        self.pending_jump = 0.0
        self.cum_llr_fan = 0.0

        self.prec = np.broadcast_to(self.prior_prec[None, None, :, :], (2, 8, 2, 2)).copy()
        self.eta = np.broadcast_to(self.prior_eta[None, None, :], (2, 8, 2)).copy()
        self.loglik = np.zeros((2, 8), dtype=np.float64)

        self.S_t = np.zeros(5, dtype=np.float64)
        self.S_ty = np.zeros((3, 3), dtype=np.float64)
        self.cum_pos3 = np.zeros(3, dtype=np.float64)
        self.run_max3 = np.full(3, -1e9, dtype=np.float64)
        self.run_min3 = np.full(3, 1e9, dtype=np.float64)
        self.ewm_var3 = np.zeros(3, dtype=np.float64)

    def _detect_boundary(self, z16: np.ndarray, h0: float, h1: float, reg_id: int, rm: dict) -> bool:
        if self.t_step < 5:
            return False
        inv_s = rm["inv_sigma_noise"] if (reg_id == self.prev_reg) else self.inv_cov_cross
        dz = z16 - self.z16_ema
        maha_ema = float(dz @ (inv_s @ dz)) * 0.0625
        h_prev = self.h_ema0 if self.h_ema0 > self.h_ema1 else self.h_ema1
        h_cur = h0 if h0 > h1 else h1
        h_drop = h_prev - h_cur

        if (not self.seen_non_r0) and self.r0_streak >= 30 and reg_id != 0:
            return True
        if self.seen_non_r0 and self.non_r0_count >= 12 and self.r0_streak >= 22 and reg_id == 0:
            return True
        if h_prev > 0.45 and h_cur < 0.16 and h_drop > 0.35 and maha_ema > 2.4:
            return True
        if h_prev > 0.62 and h_drop > 0.46 and maha_ema > 2.0:
            return True

        jump_ev = 0.0
        if h_drop > 0.28 and h_prev > 0.28 and maha_ema > 2.0:
            jump_ev = 1.2
        elif maha_ema > 4.2 and abs(h_drop) > 0.20:
            jump_ev = 1.1
        elif maha_ema > 5.8:
            jump_ev = 1.0

        if jump_ev > 0.0:
            self.pending_jump += jump_ev
            if self.pending_jump >= 2.0:
                return True
        else:
            self.pending_jump = max(0.0, self.pending_jump - 0.6)
        return False

    def _update_coherence(self, z16: np.ndarray, h0: float, h1: float, reg_id: int, rm: dict) -> float:
        if self.prev_z16 is None:
            self.prev_z16 = z16.copy()
            self.prev_h2_0 = h0
            self.prev_h2_1 = h1
            self.prev_reg = reg_id
            return 0.0
        n1 = math.sqrt(float(np.dot(z16, z16)))
        n0 = math.sqrt(float(np.dot(self.prev_z16, self.prev_z16)))
        denom = n1 * n0
        cos1 = float(np.dot(z16, self.prev_z16)) / (denom if denom > 1e-6 else 1e-6)
        dh0 = abs(h0 - self.prev_h2_0)
        dh1 = abs(h1 - self.prev_h2_1)
        dh = dh0 if dh0 > dh1 else dh1
        inv_s = rm["inv_sigma_noise"] if (reg_id == self.prev_reg) else self.inv_cov_cross
        dz = z16 - self.prev_z16
        step_maha = float(dz @ (inv_s @ dz)) * 0.0625

        self.prev_z16[:] = z16
        self.prev_h2_0 = h0
        self.prev_h2_1 = h1
        self.prev_reg = reg_id
        self.stream_steps += 1

        self.win_cos.append(cos1)
        self.win_dh.append(dh)
        self.win_maha.append(step_maha)
        if len(self.win_cos) > 20:
            self.win_cos.pop(0)
            self.win_dh.pop(0)
            self.win_maha.pop(0)

        if self.stream_steps < 4:
            return 0.0
        med_cos = _py_median_sorted(self.win_cos)
        med_dh = _py_median_sorted(self.win_dh)
        med_maha = _py_median_sorted(self.win_maha)
        g_cos = min(max((med_cos - 0.14) / 0.10, 0.0), 1.0)
        g_dh = min(max((0.22 - med_dh) / 0.06, 0.0), 1.0)
        g_maha = min(max((4.2 - med_maha) / 0.8, 0.0), 1.0)
        len_ok = min(max(self.t_step * 0.25, 0.0), 1.0)
        return g_cos * g_dh * g_maha * len_ok

    def step(self, z16: np.ndarray, lat: np.ndarray, reg_id: int, force_reset: bool | None = None) -> tuple[np.ndarray, float]:
        rm = self._lut[reg_id] if 0 <= reg_id < 6 else None
        if rm is None:
            rm = self._default_rm
        h0, h1 = float(lat[2]), float(lat[3])
        obs_vars = np.array([max(rm["var_h_hpc"], 0.01), max(rm["var_h_fan"], 0.01)], dtype=np.float64)

        if not self._init:
            do_reset = True
            self._init = True
        elif force_reset is not None:
            do_reset = bool(force_reset)
        elif self.use_bocpd:
            do_reset = self._detect_boundary(z16, h0, h1, reg_id, rm)
        else:
            do_reset = False

        coh_gate = self._update_coherence(z16, h0, h1, reg_id, rm)

        lat8 = lat[_LAT8_IDX_TUPLE,]
        y3_0, y3_1, y3_2 = float(lat8[2]), float(lat8[3]), float(lat8[5])
        y3 = np.array([y3_0, y3_1, y3_2], dtype=np.float64)

        if do_reset:
            self.resets += 1
            self._reset_unit(z16, lat8, h0, h1, reg_id)
        else:
            self.t_step += 1
            if self.t_step < 8:
                self.init_sum += lat8
                self.init_cnt += 1
            for hi in range(4):
                al = self.alphas[hi]
                self.emas[hi] = al * lat8 + (1.0 - al) * self.emas[hi]
            self.z16_ema = 0.20 * z16 + 0.80 * self.z16_ema
            self.h_ema0 = 0.20 * h0 + 0.80 * self.h_ema0
            self.h_ema1 = 0.20 * h1 + 0.80 * self.h_ema1
            if reg_id == 0:
                self.r0_streak += 1
            else:
                self.seen_non_r0 = True
                self.non_r0_count += 1
                self.r0_streak = 0
            e1 = self.emas[1]
            d0 = y3_0 - float(e1[2])
            d1 = y3_1 - float(e1[3])
            d2 = y3_2 - float(e1[5])
            self.ewm_var3[0] = 0.1 * d0 * d0 + 0.9 * self.ewm_var3[0]
            self.ewm_var3[1] = 0.1 * d1 * d1 + 0.9 * self.ewm_var3[1]
            self.ewm_var3[2] = 0.1 * d2 * d2 + 0.9 * self.ewm_var3[2]

        if y3_0 > self.run_max3[0]: self.run_max3[0] = y3_0
        if y3_1 > self.run_max3[1]: self.run_max3[1] = y3_1
        if y3_2 > self.run_max3[2]: self.run_max3[2] = y3_2
        if y3_0 < self.run_min3[0]: self.run_min3[0] = y3_0
        if y3_1 < self.run_min3[1]: self.run_min3[1] = y3_1
        if y3_2 < self.run_min3[2]: self.run_min3[2] = y3_2
        self.cum_llr_fan += float(lat[13])

        # Exact 2-mode loop matching _BOCPDRBPFFilter arithmetic order to eliminate 1-ULP tree-threshold flips
        tau = self.t_step / 100.0
        phi_k = np.exp(np.minimum(self.betas * tau, 5.5)) - 1.0
        rbpf_stats = [0.0] * 16
        mode_rul0, mode_rul1 = 0.0, 0.0
        mode_std0, mode_std1 = 0.0, 0.0
        mode_evid0, mode_evid1 = 0.0, 0.0

        for m in range(2):
            obs = h0 if m == 0 else h1
            r_var = float(obs_vars[m])
            inv_r = 1.0 / r_var

            p00, p01, p11 = self.prec[m, :, 0, 0], self.prec[m, :, 0, 1], self.prec[m, :, 1, 1]
            det = np.maximum(p00 * p11 - p01 * p01, 1e-9)
            c00, c01, c11 = p11 / det, -p01 / det, p00 / det
            mu_d = c00 * self.eta[m, :, 0] + c01 * self.eta[m, :, 1]
            mu_a = c01 * self.eta[m, :, 0] + c11 * self.eta[m, :, 1]
            pred_mu = mu_d + mu_a * phi_k
            pred_var = np.maximum(r_var + c00 + 2.0 * c01 * phi_k + c11 * (phi_k ** 2), 1e-4)
            self.loglik[m] += -0.5 * (np.log(pred_var) + ((obs - pred_mu) ** 2) / pred_var)

            self.prec[m, :, 0, 0] += inv_r
            self.prec[m, :, 0, 1] += inv_r * phi_k
            self.prec[m, :, 1, 0] += inv_r * phi_k
            self.prec[m, :, 1, 1] += inv_r * (phi_k ** 2)
            self.eta[m, :, 0] += inv_r * obs
            self.eta[m, :, 1] += inv_r * obs * phi_k

            p00, p01, p11 = self.prec[m, :, 0, 0], self.prec[m, :, 0, 1], self.prec[m, :, 1, 1]
            det = np.maximum(p00 * p11 - p01 * p01, 1e-9)
            c00, c01, c11 = p11 / det, -p01 / det, p00 / det
            post_d = c00 * self.eta[m, :, 0] + c01 * self.eta[m, :, 1]
            post_a = c01 * self.eta[m, :, 0] + c11 * self.eta[m, :, 1]

            ll = self.loglik[m]
            ll_max = float(np.max(ll))
            w_k = np.exp(np.clip(ll - ll_max, -30.0, 0.0))
            w_sum = max(float(np.sum(w_k)), 1e-12)
            evid_m = ll_max + math.log(w_sum)
            w_k /= w_sum

            d_filt = float(np.dot(w_k, post_d))
            h_em = self.h_ema0 if m == 0 else self.h_ema1
            delta_h = max(0.0, h_em - d_filt)
            post_a_safe = np.maximum(post_a, 0.04)
            hf = self.h_fail[m]
            T_hat_k = np.log(1.0 + hf / post_a_safe) / self.betas
            rul_k_raw = np.clip(100.0 * (T_hat_k - tau), 0.0, 320.0)
            z_surv = (float(self.t_step) - self.prior_life_mean) / self.prior_life_std
            prior_rem = float(np.maximum(25.0, self.prior_life_mean - float(self.t_step) + self.prior_life_std * math.log(1.0 + math.exp(min(max(z_surv, -8.0), 8.0)))))
            cred = float(np.clip((delta_h - 0.08) / 0.45, 0.0, 0.92)) * float(np.clip(self.t_step / 25.0, 0.15, 1.0))
            rul_k = cred * rul_k_raw + (1.0 - cred) * prior_rem
            e_rul = float(np.dot(w_k, rul_k))
            std_rul = float(np.sqrt(np.clip(np.dot(w_k, (rul_k - e_rul) ** 2) + ((1.0 - cred) * self.prior_life_std) ** 2, 16.0, 100.0 ** 2)))

            exp_bt = np.exp(np.minimum(self.betas * tau, 5.5))
            pa_pos = np.maximum(post_a, 0.0)
            h_filt = float(np.dot(w_k, post_d + pa_pos * phi_k))
            v_filt = float(np.dot(w_k, pa_pos * self.betas * exp_bt))
            a_filt = float(np.dot(w_k, pa_pos * (self.betas ** 2) * exp_bt))
            beta_mean = float(np.dot(w_k, self.betas))
            off = 8 * m
            rbpf_stats[off] = h_filt; rbpf_stats[off + 1] = d_filt; rbpf_stats[off + 2] = delta_h; rbpf_stats[off + 3] = v_filt
            rbpf_stats[off + 4] = a_filt; rbpf_stats[off + 5] = beta_mean; rbpf_stats[off + 6] = e_rul; rbpf_stats[off + 7] = std_rul
            if m == 0:
                mode_rul0, mode_std0, mode_evid0 = e_rul, std_rul, evid_m
            else:
                mode_rul1, mode_std1, mode_evid1 = e_rul, std_rul, evid_m

        z_pf = min(max(self.cum_llr_fan / max(10.0, 2.0 * math.sqrt(self.t_step + 1)), -20.0), 20.0)
        p_fan_post = 1.0 / (1.0 + math.exp(-z_pf))
        rul_phys_mix = (1.0 - p_fan_post) * mode_rul0 + p_fan_post * mode_rul1
        rul_phys_min = mode_rul0 if mode_rul0 < mode_rul1 else mode_rul1
        rul_phys_std = math.sqrt((1.0 - p_fan_post) * (mode_std0 * mode_std0) + p_fan_post * (mode_std1 * mode_std1))

        tau2 = tau * tau
        self.S_t[0] += 1.0
        self.S_t[1] += tau
        self.S_t[2] += tau2
        self.S_t[3] += tau * tau2
        self.S_t[4] += tau2 * tau2
        self.S_ty[0] += y3
        self.S_ty[1] += tau * y3
        self.S_ty[2] += tau2 * y3
        inv_ic = 1.0 / max(1, self.init_cnt)
        init_anchor = self.init_sum * inv_ic
        init3 = np.array([init_anchor[2], init_anchor[3], init_anchor[5]], dtype=np.float64)
        self.cum_pos3 += np.maximum(y3 - init3, 0.0)

        a00, a01, a02 = self.S_t[0] + 0.5, self.S_t[1], self.S_t[2]
        a11, a12, a22 = self.S_t[2] + 0.25, self.S_t[3], self.S_t[4] + 0.25
        m00, m01, m02 = a11 * a22 - a12 * a12, a01 * a22 - a02 * a12, a01 * a12 - a02 * a11
        m11, m12, m22 = a00 * a22 - a02 * a02, a00 * a12 - a01 * a02, a00 * a11 - a01 * a01
        detA = a00 * m00 - a01 * m01 + a02 * m02
        c0 = (m00 * self.S_ty[0] - m01 * self.S_ty[1] + m02 * self.S_ty[2]) / detA
        c1 = (-m01 * self.S_ty[0] + m11 * self.S_ty[1] - m12 * self.S_ty[2]) / detA
        c2 = (m02 * self.S_ty[0] - m12 * self.S_ty[1] + m22 * self.S_ty[2]) / detA
        h_p2 = c0 + c1 * tau + c2 * tau2
        v_p2 = c1 + 2.0 * c2 * tau
        a_p2 = 2.0 * c2
        t_rem_p2 = np.clip(np.maximum(1.0 - (h_p2 - c0), 0.0) / np.maximum(v_p2, 0.08), 0.0, 5.0)

        feat = self._feat_buf
        feat[0:32] = self.emas.ravel()
        feat[32:40] = self.emas[2] - init_anchor
        feat[40:48] = self.emas[0] - self.emas[3]
        feat[48] = float(self.t_step)
        feat[49] = math.log1p(self.t_step)
        feat[50:66] = rbpf_stats
        feat[66] = p_fan_post
        feat[67] = rul_phys_mix
        feat[68] = rul_phys_min
        feat[69] = rul_phys_std
        feat[70] = float(mode_evid1 - mode_evid0)
        feat[71:74] = h_p2
        feat[74:77] = v_p2
        feat[77:80] = a_p2
        feat[80:83] = t_rem_p2
        feat[83:86] = self.run_max3 - init3
        feat[86:89] = y3 - self.run_min3
        feat[89:92] = np.sqrt(np.maximum(self.ewm_var3, 0.0))
        feat[92:95] = self.cum_pos3 / 100.0
        feat[95] = 1.0 if self.seen_non_r0 else 0.0
        feat[96] = float(self.non_r0_count) / max(1.0, float(self.t_step + 1))
        feat[97] = float(self.r0_streak) / 100.0
        return feat, coh_gate


class FastCleanGatedFilterV2:
    """Drop-in fast causal replacement for _CleanGatedFastFilterV2 (exact same state & outputs)."""

    def __init__(self, env: dict, thr_shift: float = 1.20):
        compile_env(env, is_v2=True)
        self.env = env
        self.thr_shift = float(thr_shift)
        self.betas = _BETAS_8
        self.K = 8
        self.alphas = _ALPHAS_4
        self.prior_life_mean = float(env.get("prior_life_mean", 215.0))
        self.prior_life_std = float(env.get("prior_life_std", 55.0))
        self.h_fail = np.array([min(max(float(env.get("h_fail_hpc", 1.20)), 0.7), 1.4),
                                min(max(float(env.get("h_fail_fan", 1.25)), 0.7), 1.4)], dtype=np.float64)
        self.inv_cov_cross = env["_fast_inv_cov_cross"]
        self.prior_prec = np.diag([1.0 / (0.28 ** 2), 1.0 / (0.14 ** 2)])
        self.prior_mean = np.array([0.0, 0.10], dtype=np.float64)
        self.prior_eta = self.prior_prec @ self.prior_mean
        self._feat_buf = np.empty(98, dtype=np.float64)
        self._lut = env["_fast_lut"]
        self._default_rm = env["_fast_default_rm"]
        self.reset_all()

    def reset_all(self):
        self._init = False
        self.resets = 0
        self.stream_steps = 0
        self.prev_z16 = None
        self.prev_h2_0 = 0.0
        self.prev_h2_1 = 0.0
        self.prev_reg = -1
        self.slot_prev_reg = -1
        self.win_cos: list[float] = []
        self.win_dh: list[float] = []
        self.win_maha: list[float] = []
        self.ring = np.zeros((16, 16), dtype=np.float64)
        self.ring_idx = 0
        self.ring_count = 0
        self.sum16 = np.zeros(16, dtype=np.float64)
        self.sum6 = np.zeros(16, dtype=np.float64)
        self.win_burst: list[int] = []
        self.shift_gaps: list[int] = []
        self.cur_since_shift = 999
        self._reset_slot(None, None, 0.0, 0.0, 0)

    def _reset_slot(self, z16, lat8, h0: float, h1: float, reg_id: int):
        self.t_step = 0
        if lat8 is None:
            self.emas = np.zeros((4, 8), dtype=np.float64)
            self.init_sum = np.zeros(8, dtype=np.float64)
            self.init_cnt = 0
            self.z16_ema = np.zeros(16, dtype=np.float64)
            self.h_ema0 = 0.0
            self.h_ema1 = 0.0
        else:
            self.emas = np.repeat(lat8[None, :], 4, axis=0)
            self.init_sum = lat8.copy()
            self.init_cnt = 1
            self.z16_ema = z16.copy()
            self.h_ema0 = h0
            self.h_ema1 = h1

        self.seen_non_r0 = (reg_id != 0) if z16 is not None else False
        self.r0_streak = 1 if (z16 is not None and reg_id == 0) else 0
        self.non_r0_count = 1 if (z16 is not None and reg_id != 0) else 0
        self.pending_jump = 0.0
        self.cum_llr_fan = 0.0

        self.prec = np.broadcast_to(self.prior_prec[None, None, :, :], (2, 8, 2, 2)).copy()
        self.eta = np.broadcast_to(self.prior_eta[None, None, :], (2, 8, 2)).copy()
        self.loglik = np.zeros((2, 8), dtype=np.float64)

        self.S_t = np.zeros(5, dtype=np.float64)
        self.S_ty = np.zeros((3, 3), dtype=np.float64)
        self.cum_pos3 = np.zeros(3, dtype=np.float64)
        self.run_max3 = np.full(3, -1e9, dtype=np.float64)
        self.run_min3 = np.full(3, 1e9, dtype=np.float64)
        self.ewm_var3 = np.zeros(3, dtype=np.float64)

    def _slot_break_check(self, z16: np.ndarray, h0: float, h1: float, reg_id: int, rm: dict) -> tuple[bool, float]:
        if self.t_step < 5:
            return False, 0.0
        inv_s = rm["inv_sigma_noise"] if (reg_id == self.slot_prev_reg) else self.inv_cov_cross
        dz = z16 - self.z16_ema
        maha_ema = float(dz @ (inv_s @ dz)) * 0.0625
        h_prev = self.h_ema0 if self.h_ema0 > self.h_ema1 else self.h_ema1
        h_cur = h0 if h0 > h1 else h1
        h_drop = h_prev - h_cur

        if (not self.seen_non_r0) and self.r0_streak >= 30 and reg_id != 0:
            return True, 0.0
        if self.seen_non_r0 and self.non_r0_count >= 12 and self.r0_streak >= 22 and reg_id == 0:
            return True, 0.0
        if h_prev > 0.45 and h_cur < 0.16 and h_drop > 0.35 and maha_ema > 2.4:
            return True, 0.0
        if h_prev > 0.62 and h_drop > 0.46 and maha_ema > 2.0:
            return True, 0.0

        jump_ev = 0.0
        if h_drop > 0.28 and h_prev > 0.28 and maha_ema > 2.0:
            jump_ev = 1.2
        elif maha_ema > 4.2 and abs(h_drop) > 0.20:
            jump_ev = 1.1
        elif maha_ema > 5.8:
            jump_ev = 1.0
        return False, jump_ev

    def step(self, z16: np.ndarray, lat: np.ndarray, reg_id: int) -> tuple[np.ndarray, float]:
        rm = self._lut[reg_id] if 0 <= reg_id < 6 else None
        if rm is None:
            rm = self._default_rm
        if rm is None:
            obs_vars = np.array([0.05, 0.05], dtype=np.float64)
            inv_s_cur = self.inv_cov_cross
        else:
            obs_vars = np.array([max(rm["var_h_hpc"], 0.01), max(rm["var_h_fan"], 0.01)], dtype=np.float64)
            inv_s_cur = rm["inv_sigma_noise"]

        h0, h1 = float(lat[2]), float(lat[3])
        lat8 = lat[_LAT8_IDX_TUPLE,]

        if not self._init:
            self._init = True
            self.resets += 1
            self._reset_slot(z16, lat8, h0, h1, reg_id)
            self.slot_prev_reg = reg_id
            did_reset = True
            jev = 0.0
        else:
            brk, jev = (False, 0.0) if rm is None else self._slot_break_check(z16, h0, h1, reg_id, rm)
            if not brk and jev > 0.0 and (self.pending_jump + jev) >= 2.0:
                brk = True
            if brk:
                self.resets += 1
                self._reset_slot(z16, lat8, h0, h1, reg_id)
                self.slot_prev_reg = reg_id
                did_reset = True
            else:
                if jev > 0.0:
                    self.pending_jump += jev
                else:
                    self.pending_jump = max(0.0, self.pending_jump - 0.6)
                self.t_step += 1
                if self.t_step < 8:
                    self.init_sum += lat8
                    self.init_cnt += 1
                for hi in range(4):
                    al = self.alphas[hi]
                    self.emas[hi] = al * lat8 + (1.0 - al) * self.emas[hi]
                self.z16_ema = 0.20 * z16 + 0.80 * self.z16_ema
                self.h_ema0 = 0.20 * h0 + 0.80 * self.h_ema0
                self.h_ema1 = 0.20 * h1 + 0.80 * self.h_ema1
                if reg_id == 0:
                    self.r0_streak += 1
                else:
                    self.seen_non_r0 = True
                    self.non_r0_count += 1
                    self.r0_streak = 0
                self.slot_prev_reg = reg_id
                e1 = self.emas[1]
                d0 = float(lat8[2]) - float(e1[2])
                d1 = float(lat8[3]) - float(e1[3])
                d2 = float(lat8[5]) - float(e1[5])
                self.ewm_var3[0] = 0.1 * d0 * d0 + 0.9 * self.ewm_var3[0]
                self.ewm_var3[1] = 0.1 * d1 * d1 + 0.9 * self.ewm_var3[1]
                self.ewm_var3[2] = 0.1 * d2 * d2 + 0.9 * self.ewm_var3[2]
                did_reset = False

        if self.ring_count == 16:
            self.sum16 -= self.ring[self.ring_idx]
        if self.ring_count >= 6:
            self.sum6 -= self.ring[(self.ring_idx - 6) & 15]
        self.ring[self.ring_idx] = z16
        self.sum16 += z16
        self.sum6 += z16
        self.ring_idx = (self.ring_idx + 1) & 15
        if self.ring_count < 16:
            self.ring_count += 1

        if self.ring_count == 16:
            dz_win = self.sum6 * (1.0 / 6.0) - (self.sum16 - self.sum6) * 0.1
            shift_maha = float(dz_win @ (self.inv_cov_cross @ dz_win)) * 0.0625
        else:
            shift_maha = 0.0

        self.win_burst.append(1 if did_reset else 0)
        if len(self.win_burst) > 16:
            self.win_burst.pop(0)

        sev = did_reset or (shift_maha > self.thr_shift)
        if sev and self.cur_since_shift >= 20:
            if self.cur_since_shift < 999:
                self.shift_gaps.append(self.cur_since_shift)
                if len(self.shift_gaps) > 4:
                    self.shift_gaps.pop(0)
            self.cur_since_shift = 1
        else:
            self.cur_since_shift = min(999, self.cur_since_shift + 1)

        if self.prev_z16 is None:
            self.prev_z16 = z16.copy()
            self.prev_h2_0, self.prev_h2_1, self.prev_reg = h0, h1, reg_id
            coh_gate = 0.0
        else:
            n1 = math.sqrt(float(np.dot(z16, z16)))
            n0 = math.sqrt(float(np.dot(self.prev_z16, self.prev_z16)))
            denom = n1 * n0
            cos1 = float(np.dot(z16, self.prev_z16)) / (denom if denom > 1e-6 else 1e-6)
            dh0 = abs(h0 - self.prev_h2_0)
            dh1 = abs(h1 - self.prev_h2_1)
            dh = dh0 if dh0 > dh1 else dh1
            inv_s = inv_s_cur if (reg_id == self.prev_reg) else self.inv_cov_cross
            dz = z16 - self.prev_z16
            step_maha = float(dz @ (inv_s @ dz)) * 0.0625
            self.prev_z16[:] = z16
            self.prev_h2_0, self.prev_h2_1, self.prev_reg = h0, h1, reg_id
            self.stream_steps += 1
            self.win_cos.append(cos1)
            self.win_dh.append(dh)
            self.win_maha.append(step_maha)
            if len(self.win_cos) > 20:
                self.win_cos.pop(0)
                self.win_dh.pop(0)
                self.win_maha.pop(0)

            periodic_churn = (len(self.shift_gaps) >= 3 and max(self.shift_gaps[-3:]) <= 76 and self.cur_since_shift <= 76)
            if self.stream_steps < 4 or sum(self.win_burst) >= 2 or periodic_churn:
                coh_gate = 0.0
            else:
                med_cos = _py_median_sorted(self.win_cos)
                med_dh = _py_median_sorted(self.win_dh)
                med_maha = _py_median_sorted(self.win_maha)
                g_cos = min(max((med_cos - 0.14) / 0.10, 0.0), 1.0)
                g_dh = min(max((0.22 - med_dh) / 0.06, 0.0), 1.0)
                g_maha = min(max((4.2 - med_maha) / 0.8, 0.0), 1.0)
                inst_ok = 0.0 if (did_reset or self.pending_jump >= 0.7 or step_maha > 3.6 or jev >= 0.9) else 1.0
                len_ok = min(max((self.t_step - 3) * 0.125, 0.0), 1.0)
                coh_gate = g_cos * g_dh * g_maha * inst_ok * len_ok

        y3_0, y3_1, y3_2 = float(lat8[2]), float(lat8[3]), float(lat8[5])
        y3 = np.array([y3_0, y3_1, y3_2], dtype=np.float64)
        if y3_0 > self.run_max3[0]: self.run_max3[0] = y3_0
        if y3_1 > self.run_max3[1]: self.run_max3[1] = y3_1
        if y3_2 > self.run_max3[2]: self.run_max3[2] = y3_2
        if y3_0 < self.run_min3[0]: self.run_min3[0] = y3_0
        if y3_1 < self.run_min3[1]: self.run_min3[1] = y3_1
        if y3_2 < self.run_min3[2]: self.run_min3[2] = y3_2
        self.cum_llr_fan += float(lat[13])

        tau = self.t_step * 0.01
        exp_bt = np.exp(np.minimum(self.betas * tau, 5.5))
        phi_k = exp_bt - 1.0
        inv_r = 1.0 / obs_vars[:, None]
        obs_m = np.array([[h0], [h1]], dtype=np.float64)

        p00, p01, p11 = self.prec[:, :, 0, 0], self.prec[:, :, 0, 1], self.prec[:, :, 1, 1]
        det = np.maximum(p00 * p11 - p01 * p01, 1e-9)
        c00, c01, c11 = p11 / det, -p01 / det, p00 / det
        e0, e1 = self.eta[:, :, 0], self.eta[:, :, 1]
        pred_mu = (c00 * e0 + c01 * e1) + (c01 * e0 + c11 * e1) * phi_k[None, :]
        pred_var = np.maximum(obs_vars[:, None] + c00 + 2.0 * c01 * phi_k[None, :] + c11 * (phi_k[None, :] ** 2), 1e-4)
        self.loglik += -0.5 * (np.log(pred_var) + ((obs_m - pred_mu) ** 2) / pred_var)

        self.prec[:, :, 0, 0] += inv_r
        self.prec[:, :, 0, 1] += inv_r * phi_k[None, :]
        self.prec[:, :, 1, 0] += inv_r * phi_k[None, :]
        self.prec[:, :, 1, 1] += inv_r * (phi_k[None, :] ** 2)
        self.eta[:, :, 0] += inv_r * obs_m
        self.eta[:, :, 1] += inv_r * obs_m * phi_k[None, :]

        p00, p01, p11 = self.prec[:, :, 0, 0], self.prec[:, :, 0, 1], self.prec[:, :, 1, 1]
        det = np.maximum(p00 * p11 - p01 * p01, 1e-9)
        c00, c01, c11 = p11 / det, -p01 / det, p00 / det
        e0, e1 = self.eta[:, :, 0], self.eta[:, :, 1]
        post_d, post_a = c00 * e0 + c01 * e1, c01 * e0 + c11 * e1

        ll = self.loglik
        ll_max = np.max(ll, axis=1, keepdims=True)
        w_k = np.exp(np.clip(ll - ll_max, -30.0, 0.0))
        w_sum = np.maximum(np.sum(w_k, axis=1, keepdims=True), 1e-12)
        mode_evid = ll_max[:, 0] + np.log(w_sum[:, 0])
        w_k /= w_sum

        d_filt = np.sum(w_k * post_d, axis=1)
        h_ema_arr = np.array([self.h_ema0, self.h_ema1], dtype=np.float64)
        delta_h = np.maximum(0.0, h_ema_arr - d_filt)
        T_hat_k = np.log(1.0 + self.h_fail[:, None] / np.maximum(post_a, 0.04)) / self.betas[None, :]
        rul_k_raw = np.clip(100.0 * (T_hat_k - tau), 0.0, 320.0)
        z_surv = (float(self.t_step) - self.prior_life_mean) / self.prior_life_std
        prior_rem = max(25.0, self.prior_life_mean - float(self.t_step) + self.prior_life_std * math.log(1.0 + math.exp(min(max(z_surv, -8.0), 8.0))))
        cred = np.clip((delta_h - 0.08) / 0.45, 0.0, 0.92) * min(max(self.t_step / 25.0, 0.15), 1.0)
        rul_k = cred[:, None] * rul_k_raw + (1.0 - cred[:, None]) * prior_rem
        e_rul = np.sum(w_k * rul_k, axis=1)
        std_rul = np.sqrt(np.clip(np.sum(w_k * ((rul_k - e_rul[:, None]) ** 2), axis=1) + ((1.0 - cred) * self.prior_life_std) ** 2, 16.0, 10000.0))

        pa_pos = np.maximum(post_a, 0.0)
        h_filt = np.sum(w_k * (post_d + pa_pos * phi_k[None, :]), axis=1)
        v_filt = np.sum(w_k * (pa_pos * self.betas[None, :] * exp_bt[None, :]), axis=1)
        a_filt = np.sum(w_k * (pa_pos * (self.betas[None, :] ** 2) * exp_bt[None, :]), axis=1)
        beta_mean = np.sum(w_k * self.betas[None, :], axis=1)

        z_pf = min(max(self.cum_llr_fan / max(10.0, 2.0 * math.sqrt(self.t_step + 1)), -20.0), 20.0)
        p_fan_post = 1.0 / (1.0 + math.exp(-z_pf))
        er0, er1 = float(e_rul[0]), float(e_rul[1])
        sr0, sr1 = float(std_rul[0]), float(std_rul[1])
        rul_phys_mix = (1.0 - p_fan_post) * er0 + p_fan_post * er1
        rul_phys_min = er0 if er0 < er1 else er1
        rul_phys_std = math.sqrt((1.0 - p_fan_post) * (sr0 * sr0) + p_fan_post * (sr1 * sr1))

        tau2 = tau * tau
        self.S_t[0] += 1.0; self.S_t[1] += tau; self.S_t[2] += tau2; self.S_t[3] += tau * tau2; self.S_t[4] += tau2 * tau2
        self.S_ty[0] += y3; self.S_ty[1] += tau * y3; self.S_ty[2] += tau2 * y3
        init_anchor = self.init_sum / max(1, self.init_cnt)
        init3 = np.array([init_anchor[2], init_anchor[3], init_anchor[5]], dtype=np.float64)
        self.cum_pos3 += np.maximum(y3 - init3, 0.0)
        a00, a01, a02 = self.S_t[0] + 0.5, self.S_t[1], self.S_t[2]
        a11, a12, a22 = self.S_t[2] + 0.25, self.S_t[3], self.S_t[4] + 0.25
        m00, m01, m02 = a11 * a22 - a12 * a12, a01 * a22 - a02 * a12, a01 * a12 - a02 * a11
        m11, m12, m22 = a00 * a22 - a02 * a02, a00 * a12 - a01 * a02, a00 * a11 - a01 * a01
        detA = max(a00 * m00 - a01 * m01 + a02 * m02, 1e-12)
        c0 = (m00 * self.S_ty[0] - m01 * self.S_ty[1] + m02 * self.S_ty[2]) / detA
        c1 = (-m01 * self.S_ty[0] + m11 * self.S_ty[1] - m12 * self.S_ty[2]) / detA
        c2 = (m02 * self.S_ty[0] - m12 * self.S_ty[1] + m22 * self.S_ty[2]) / detA
        h_p2 = c0 + c1 * tau + c2 * tau2
        v_p2 = c1 + 2.0 * c2 * tau
        a_p2 = 2.0 * c2
        t_rem_p2 = np.clip(np.maximum(1.0 - (h_p2 - c0), 0.0) / np.maximum(v_p2, 0.08), 0.0, 5.0)

        feat = self._feat_buf
        feat[0:32] = self.emas.ravel()
        feat[32:40] = self.emas[2] - init_anchor
        feat[40:48] = self.emas[0] - self.emas[3]
        feat[48] = float(self.t_step)
        feat[49] = math.log1p(self.t_step)
        feat[50] = float(h_filt[0]); feat[51] = float(d_filt[0]); feat[52] = float(delta_h[0]); feat[53] = float(v_filt[0])
        feat[54] = float(a_filt[0]); feat[55] = float(beta_mean[0]); feat[56] = er0; feat[57] = sr0
        feat[58] = float(h_filt[1]); feat[59] = float(d_filt[1]); feat[60] = float(delta_h[1]); feat[61] = float(v_filt[1])
        feat[62] = float(a_filt[1]); feat[63] = float(beta_mean[1]); feat[64] = er1; feat[65] = sr1
        feat[66] = p_fan_post
        feat[67] = rul_phys_mix
        feat[68] = rul_phys_min
        feat[69] = rul_phys_std
        feat[70] = float(mode_evid[1] - mode_evid[0])
        feat[71:74] = h_p2
        feat[74:77] = v_p2
        feat[77:80] = a_p2
        feat[80:83] = t_rem_p2
        feat[83:86] = self.run_max3 - init3
        feat[86:89] = y3 - self.run_min3
        feat[89:92] = np.sqrt(np.maximum(self.ewm_var3, 0.0))
        feat[92:95] = self.cum_pos3 / 100.0
        feat[95] = 1.0 if self.seen_non_r0 else 0.0
        feat[96] = float(self.non_r0_count) / max(1.0, float(self.t_step + 1))
        feat[97] = float(self.r0_streak) / 100.0
        return feat, coh_gate


def compile_ssm_model_inplace(model: dict, family_name: str) -> dict:
    """Attach fused HGB evaluators, precompiled env/resnets, and N=1 workspace."""
    if model.get("_stage3_fast_compiled"):
        return model
    model = fast_infer.compile_object_inplace(model)
    core = model.get("core")
    if not isinstance(core, dict) or "env" not in core:
        return model

    is_v2 = family_name in ("engine_p9_lupi_physics_v2", "engine_p9_gated_rbpf_ssm_v2")
    compile_env(core["env"], is_v2=is_v2)
    for k in ("net1", "net2"):
        if k in core and isinstance(core[k], dict):
            compile_resnet(core[k])

    if family_name == "engine_p9_bocpd_rbpf_ssm_v1":
        wn, wh, wq = core["weights"]
        model["_fast_base_hgb"] = FusedFastHGBGroup([core["h_mse"], core["h_q"]], (wh, wq), cast_float32=False)
        model["_fast_base_wn"] = float(wn)
        model["_fast_ssm_hgb"] = FusedFastHGBGroup(
            [model["ssm_mse"], model["ssm_mae"], model["ssm_q"]],
            tuple(float(v) for v in model["ssm_weights"]),
            cast_float32=False,
        )
    elif family_name == "engine_p9_gated_rbpf_ssm_v2":
        model["_fast_ssm_hgb"] = FusedFastHGBGroup(
            [model["ssm_mse"], model["ssm_q"]],
            tuple(float(v) for v in model["ssm_weights"]),
            cast_float32=True,
        )

    model["_fast_ws"] = FastN1Workspace()
    model["_stage3_fast_compiled"] = True
    return model


def predict_fast_v1(model: dict, x: np.ndarray) -> np.ndarray:
    compile_ssm_model_inplace(model, "engine_p9_bocpd_rbpf_ssm_v1")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n = arr.shape[0]
    core = model["core"]
    env = core["env"]

    if n == 1:
        ws: FastN1Workspace = model["_fast_ws"]
        f82, z16, lat, reg = transform_physics_n1_v1(arr[0], env, ws)
        flt = model.get("_stream_filter")
        if flt is None or not isinstance(flt, FastBOCPDRBPFFilterV1):
            flt = FastBOCPDRBPFFilterV1(env, use_bocpd=True)
            model["_stream_filter"] = flt
        cf, g = flt.step(z16, lat, reg, force_reset=None)

        if g <= 1e-9:
            p_nn = 0.5 * (predict_resnet_1d(core["net1"], f82) + predict_resnet_1d(core["net2"], f82))
            p_st = model["_fast_base_wn"] * p_nn + model["_fast_base_hgb"].predict_n1(f82)
            return np.array([p_st], dtype=np.float64)

        x_ssm = ws.x_ssm_v1
        x_ssm[:82] = f82
        x_ssm[82:180] = cf
        p_ssm = model["_fast_ssm_hgb"].predict_n1(x_ssm)
        if g >= 1.0 - 1e-12:
            return np.array([p_ssm], dtype=np.float64)

        p_nn = 0.5 * (predict_resnet_1d(core["net1"], f82) + predict_resnet_1d(core["net2"], f82))
        p_st = model["_fast_base_wn"] * p_nn + model["_fast_base_hgb"].predict_n1(f82)
        return np.array([g * p_ssm + (1.0 - g) * p_st], dtype=np.float64)

    # Batch path: exact sequential causal parity
    f_82, z16, lat, reg = ref_fam._transform_physics_env(arr, env)
    p_nn = 0.5 * (predict_resnet_batch(core["net1"], f_82) + predict_resnet_batch(core["net2"], f_82))
    p_st = model["_fast_base_wn"] * p_nn + model["_fast_base_hgb"].predict_batch(f_82)

    flt = FastBOCPDRBPFFilterV1(env, use_bocpd=True)
    cf_all = np.zeros((n, 98), dtype=np.float64)
    g_all = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cf_all[i], g_all[i] = flt.step(z16[i], lat[i], int(reg[i]), force_reset=None)
    out = p_st.copy()
    active = g_all > 1e-9
    if np.any(active):
        x_in = np.hstack([f_82[active], cf_all[active]])
        p_ssm = model["_fast_ssm_hgb"].predict_batch(x_in)
        out[active] = g_all[active] * p_ssm + (1.0 - g_all[active]) * p_st[active]
    return out


def predict_fast_v2(model: dict, x: np.ndarray) -> np.ndarray:
    compile_ssm_model_inplace(model, "engine_p9_gated_rbpf_ssm_v2")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n = arr.shape[0]
    core = model["core"]
    env = core["env"]

    if n == 1:
        ws: FastN1Workspace = model["_fast_ws"]
        f104, z16, lat, reg = transform_physics_n1_v2(arr[0], env, ws)
        p_sq = 0.5 * (predict_resnet_1d(core["net1"], f104) + predict_resnet_1d(core["net2"], f104))
        if env["regime_models"].get(reg) is None:
            p_sq = 0.10 * min(max(p_sq, 0.0), 20.0) + 0.90 * float(env["y_mu_sqrt"])

        flt = model.get("_stream_filter")
        if flt is None or not isinstance(flt, FastCleanGatedFilterV2):
            flt = FastCleanGatedFilterV2(env, thr_shift=float(model.get("thr_shift", 1.20)))
            model["_stream_filter"] = flt
        cf, g = flt.step(z16, lat, reg)
        if g <= 1e-9:
            return np.array([p_sq], dtype=np.float64)

        x_ssm = ws.x_ssm_v2
        x_ssm[:104] = f104
        x_ssm[104:202] = cf
        p_ssm = model["_fast_ssm_hgb"].predict_n1(x_ssm)
        d_sq = p_ssm - p_sq
        hi_neg = (p_sq > float(model.get("guard2_hi_pst", 12.5))) and (d_sq < 0.0)
        if hi_neg:
            cap = float(model.get("guard2_hi_neg_cap", 0.65))
            scale = float(model.get("guard2_hi_scale", 0.50))
        else:
            cap = float(model.get("guard2_pos_cap", 2.6)) if d_sq > 0.0 else float(model.get("guard2_neg_cap", 3.4))
            scale = float(model.get("guard2_scale", 1.6))
        excess = abs(d_sq) - cap
        if excess < 0.0:
            excess = 0.0
        g_eff = g / (1.0 + (excess / scale) ** 2)
        return np.array([g_eff * p_ssm + (1.0 - g_eff) * p_sq], dtype=np.float64)

    # Batch path
    f_104, z16, lat, reg = ref_fam._transform_physics_env_v2(arr, env)
    p_st = 0.5 * (predict_resnet_batch(core["net1"], f_104) + predict_resnet_batch(core["net2"], f_104))
    rm_map = env["regime_models"]
    fb_m = np.asarray([rm_map.get(int(r)) is None for r in reg], dtype=bool)
    if np.any(fb_m):
        p_st[fb_m] = 0.10 * np.clip(p_st[fb_m], 0.0, 20.0) + 0.90 * float(env["y_mu_sqrt"])

    flt = FastCleanGatedFilterV2(env, thr_shift=float(model.get("thr_shift", 1.20)))
    cf_all = np.zeros((n, 98), dtype=np.float64)
    g_all = np.zeros(n, dtype=np.float64)
    for i in range(n):
        cf_all[i], g_all[i] = flt.step(z16[i], lat[i], int(reg[i]))
    out = p_st.copy()
    active = g_all > 1e-9
    if np.any(active):
        x_in = np.hstack([f_104[active], cf_all[active]])
        p_ssm = model["_fast_ssm_hgb"].predict_batch(x_in)
        d_sq = p_ssm - p_st[active]
        hi_neg = (p_st[active] > float(model.get("guard2_hi_pst", 12.5))) & (d_sq < 0.0)
        base_cap = np.where(d_sq > 0.0, float(model.get("guard2_pos_cap", 2.6)), float(model.get("guard2_neg_cap", 3.4)))
        cap = np.where(hi_neg, float(model.get("guard2_hi_neg_cap", 0.65)), base_cap)
        scale = np.where(hi_neg, float(model.get("guard2_hi_scale", 0.50)), float(model.get("guard2_scale", 1.6)))
        excess = np.maximum(0.0, np.abs(d_sq) - cap)
        g_eff = g_all[active] / (1.0 + (excess / scale) ** 2)
        out[active] = g_eff * p_ssm + (1.0 - g_eff) * p_st[active]
    return out


def predict_fast_track_a_v2(model: dict, x: np.ndarray) -> np.ndarray:
    compile_ssm_model_inplace(model, "engine_p9_lupi_physics_v2")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    core = model["core"]
    env = core["env"]
    if arr.shape[0] == 1:
        ws: FastN1Workspace = model["_fast_ws"]
        f104, _, _, reg = transform_physics_n1_v2(arr[0], env, ws)
        p_sq = 0.5 * (predict_resnet_1d(core["net1"], f104) + predict_resnet_1d(core["net2"], f104))
        if env["regime_models"].get(reg) is None:
            p_sq = 0.10 * min(max(p_sq, 0.0), 20.0) + 0.90 * float(env["y_mu_sqrt"])
        return np.array([p_sq], dtype=np.float64)
    f_104, _, _, reg = ref_fam._transform_physics_env_v2(arr, env)
    p_sq = 0.5 * (predict_resnet_batch(core["net1"], f_104) + predict_resnet_batch(core["net2"], f_104))
    rm_map = env["regime_models"]
    fb_m = np.asarray([rm_map.get(int(r)) is None for r in reg], dtype=bool)
    if np.any(fb_m):
        p_sq[fb_m] = 0.10 * np.clip(p_sq[fb_m], 0.0, 20.0) + 0.90 * float(env["y_mu_sqrt"])
    return p_sq


class FastAuxBlendedPredictor:
    """Zero-loss accelerated wrapper around r27_aux.AuxBlendedModel for Stage 3."""

    def __init__(self, orig_blended):
        self._orig = orig_blended
        self._main = orig_blended._main
        self._family = orig_blended._family
        self._weight = float(orig_blended._weight)
        self._declaration = orig_blended._declaration
        self._backend = orig_blended._backend
        self._target_transform = orig_blended._target_transform
        self._blend_space = orig_blended._blend_space
        self.meta = dict(orig_blended.meta)
        self.fallback_count = 0
        self.degraded_reasons: list[str] = []
        self.active_backend = str(self._declaration.get("family") or "unknown")
        self._fam_name = self.active_backend
        compile_ssm_model_inplace(self._family, self._fam_name)

    def _call_family_native(self, x: np.ndarray) -> np.ndarray:
        if self._fam_name == "engine_p9_bocpd_rbpf_ssm_v1":
            return predict_fast_v1(self._family, x)
        if self._fam_name == "engine_p9_gated_rbpf_ssm_v2":
            return predict_fast_v2(self._family, x)
        if self._fam_name == "engine_p9_lupi_physics_v2":
            return predict_fast_track_a_v2(self._family, x)
        if hasattr(self._backend, "predict_fast"):
            return self._backend.predict_fast(self._family, x)
        return np.asarray(self._backend.predict(self._family, x), dtype=np.float64)

    def predict(self, x) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self._weight <= 0.0:
            return np.asarray(self._main.predict(arr), dtype=np.float64)
        try:
            native = self._call_family_native(arr)
            if self._target_transform == "sqrt":
                family = np.square(np.maximum(native, 0.0))
            elif self._target_transform in ("raw", "identity"):
                family = native
            else:
                family = aux_family.target_inverse(native, self._target_transform)
            if self._weight >= 1.0 - 1e-12:
                if not np.all(np.isfinite(family)):
                    raise ValueError("non-finite auxiliary prediction")
                return family
            main = np.asarray(self._main.predict(arr), dtype=np.float64)
            blended = aux_family.blend(main, family, self._weight, self._blend_space)
            if not np.all(np.isfinite(blended)):
                raise ValueError("non-finite auxiliary blend")
            return blended
        except Exception as exc:
            self.fallback_count += 1
            reason = f"{type(exc).__name__}: {exc}"
            if reason not in self.degraded_reasons:
                self.degraded_reasons.append(reason)
            self.active_backend = "fallback_mlp"
            return np.asarray(self._main.predict(arr), dtype=np.float64)

    def validate(self):
        return self._main.validate()

    @property
    def mean(self):
        return self._main.mean

    @property
    def scale(self):
        return self._main.scale

    def __getattr__(self, name: str):
        return getattr(self._orig, name)


def accelerate_ssm_predictor(predictor):
    """Wrap AuxBlendedModel (or pass through plain Model) with zero-loss fast SSM runtime."""
    if hasattr(predictor, "_family") and hasattr(predictor, "_declaration"):
        return FastAuxBlendedPredictor(predictor)
    return fast_infer.accelerate_predictor(predictor)
