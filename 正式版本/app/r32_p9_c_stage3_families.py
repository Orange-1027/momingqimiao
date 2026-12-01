"""Stage 3 Lightweight Temporal Models: StreamSSM-Lite (Track A) & Track B-Lite (Track B).

Strictly additive module (does NOT alter Stage 2 `r32_p9_c_families.py` or `r27_aux.DEFAULT_FAMILIES`).
Features:
- Pure-Python scalar/list `LiteSSMFilter` (~6-8x faster FIT loop & ~5x faster N=1 filter step than NumPy-per-row).
- Configurable particle count (K=4 vs K=8), compact causal feature pruning, and fast batch transforms.
- Track A (`engine_p9_streamssm_lite_v1`): configurable base (1-seed ResNet / physics-HGB), compact 2-head or
  distilled 1-head student, and optional zero-loss S3 interleave burst guard.
- Track B (`engine_p9_trackb_lite_v1`): compact 6-vs-10 causal window gate, pruned features, lightweight base,
  and calibrated credibility/Guardrail-2 decision.
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import r32_p9_c_families as ref_fam
import r32_p9_c_fast_ssm as fast_ssm

_DEG_POS = ref_fam._DEG_POS
_LAT8_IDX = ref_fam._LAT8_IDX
_ALPHAS_4 = tuple(1.0 - math.exp(-1.0 / h) for h in (5, 15, 45, 120))


def _compact_v1_phys_indices() -> np.ndarray:
    # From 82D: 50 targets + 16 gls + 6 ged + 6 reg_oh + 1 farb_low + 3 settings
    # Keep top-SNR 28 targets (16 deg sensors + 12 key gaspath) + 16 gls + 6 ged + 6 reg_oh + 1 farb + 3 settings = 60D
    t_idx = list(range(17)) + [17, 18, 19, 25, 26, 27, 28, 29, 30, 31, 35, 36]
    return np.asarray(t_idx + list(range(50, 82)), dtype=np.int64)


_COMPACT_61D_V1_IDX = _compact_v1_phys_indices()  # length 61
_COMPACT_74D_V2_IDX = np.asarray(
    list(range(17)) + [17, 18, 19, 25, 26, 27, 28, 29, 30, 31, 35, 36]
    + list(range(50, 66))   # gls_noise 16
    + list(range(66, 74))   # key gls_tot 8
    + list(range(80, 86))   # ged_n 6
    + list(range(86, 94))   # g_key 8
    + list(range(94, 104)), # soft_reg 6 + farb 1 + settings 3
    dtype=np.int64,
)


class LiteSSMFilter:
    """Pure-Python scalar causal SSM filter supporting K=4/8 particles, optional poly2, and optional 6-vs-10 interleave guard."""

    def __init__(
        self,
        env: dict,
        *,
        k_particles: int = 4,
        include_poly2: bool = True,
        interleave_guard: bool = False,
        thr_shift: float = 1.25,
        warmup_offset: int = 0,
        warmup_denom: float = 4.0,
        use_inst_damp: bool = False,
    ):
        is_v2 = bool(env.get("global_surface") is not None)
        fast_ssm.compile_env(env, is_v2=is_v2)
        self.env = env
        self.K = int(k_particles)
        self.betas = [float(v) for v in np.geomspace(0.32, 2.50, self.K).tolist()]
        self.betas_sq = [b * b for b in self.betas]
        self.include_poly2 = bool(include_poly2)
        self.interleave_guard = bool(interleave_guard)
        self.thr_shift = float(thr_shift)
        self.warmup_offset = int(warmup_offset)
        self.warmup_denom = float(warmup_denom)
        self.use_inst_damp = bool(use_inst_damp)
        self.prior_life_mean = float(env.get("prior_life_mean", 215.0))
        self.prior_life_std = float(env.get("prior_life_std", 55.0))
        self.h_fail = (
            min(max(float(env.get("h_fail_hpc", 1.20)), 0.7), 1.4),
            min(max(float(env.get("h_fail_fan", 1.25)), 0.7), 1.4),
        )
        self._lut = env["_fast_lut"]
        self._default_rm = env["_fast_default_rm"]
        self.inv_cov_cross = env["_fast_inv_cov_cross"].tolist()
        self.p00_init = 1.0 / (0.28 * 0.28)
        self.p11_init = 1.0 / (0.14 * 0.14)
        self.e1_init = self.p11_init * 0.10
        self.feat_dim = 98 if self.include_poly2 else 74
        self._feat_buf = np.empty(self.feat_dim, dtype=np.float64)
        self.reset_all()

    def reset_all(self):
        self._init = False
        self.resets = 0
        self.stream_steps = 0
        self.prev_z16 = None
        self.prev_h0 = 0.0
        self.prev_h1 = 0.0
        self.prev_reg = -1
        self.slot_prev_reg = -1
        self.win_cos: list[float] = []
        self.win_dh: list[float] = []
        self.win_maha: list[float] = []
        if self.interleave_guard:
            self.ring = [[0.0] * 16 for _ in range(16)]
            self.ring_idx = 0
            self.ring_count = 0
            self.sum16 = [0.0] * 16
            self.sum6 = [0.0] * 16
            self.win_burst: list[int] = []
            self.shift_gaps: list[int] = []
            self.cur_since_shift = 999
        self._reset_unit(None, None, 0.0, 0.0, 0)

    def _reset_unit(self, z16_list: list[float] | None, lat8: list[float] | None, h0: float, h1: float, reg_id: int):
        self.t_step = 0
        if lat8 is None:
            self.emas = [[0.0] * 8 for _ in range(4)]
            self.init_sum = [0.0] * 8
            self.init_cnt = 0
            self.z16_ema = [0.0] * 16
            self.h_ema0 = 0.0
            self.h_ema1 = 0.0
        else:
            self.emas = [list(lat8), list(lat8), list(lat8), list(lat8)]
            self.init_sum = list(lat8)
            self.init_cnt = 1
            self.z16_ema = list(z16_list)
            self.h_ema0 = h0
            self.h_ema1 = h1

        self.seen_non_r0 = (reg_id != 0) if z16_list is not None else False
        self.r0_streak = 1 if (z16_list is not None and reg_id == 0) else 0
        self.non_r0_count = 1 if (z16_list is not None and reg_id != 0) else 0
        self.pending_jump = 0.0
        self.cum_llr_fan = 0.0

        K = self.K
        self.p00 = [[self.p00_init] * K, [self.p00_init] * K]
        self.p01 = [[0.0] * K, [0.0] * K]
        self.p11 = [[self.p11_init] * K, [self.p11_init] * K]
        self.e0 = [[0.0] * K, [0.0] * K]
        self.e1 = [[self.e1_init] * K, [self.e1_init] * K]
        self.ll = [[0.0] * K, [0.0] * K]

        self.st0 = 0.0; self.st1 = 0.0; self.st2 = 0.0; self.st3 = 0.0; self.st4 = 0.0
        self.sty = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.cum_pos3 = [0.0, 0.0, 0.0]
        self.run_max3 = [-1e9, -1e9, -1e9]
        self.run_min3 = [1e9, 1e9, 1e9]
        self.ewm_var3 = [0.0, 0.0, 0.0]

    @staticmethod
    def _quad_form_16(dz: list[float], mat: list[list[float]]) -> float:
        acc = 0.0
        for i in range(16):
            row = mat[i]
            s = 0.0
            for j in range(16):
                s += row[j] * dz[j]
            acc += dz[i] * s
        return acc * 0.0625

    def _break_check(self, z16_l: list[float], h0: float, h1: float, reg_id: int, rm_inv_list: list[list[float]], prev_reg: int) -> tuple[bool, float]:
        if self.t_step < 5:
            return False, 0.0
        inv_s = rm_inv_list if (reg_id == prev_reg) else self.inv_cov_cross
        ze = self.z16_ema
        dz = [z16_l[i] - ze[i] for i in range(16)]
        maha_ema = self._quad_form_16(dz, inv_s)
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

        jev = 0.0
        if h_drop > 0.28 and h_prev > 0.28 and maha_ema > 2.0:
            jev = 1.2
        elif maha_ema > 4.2 and abs(h_drop) > 0.20:
            jev = 1.1
        elif maha_ema > 5.8:
            jev = 1.0
        return False, jev

    def step(self, z16: np.ndarray, lat: np.ndarray, reg_id: int) -> tuple[np.ndarray, float]:
        rm = self._lut[reg_id] if 0 <= reg_id < 6 else None
        if rm is None:
            rm = self._default_rm
        if rm is None:
            ov0, ov1 = 0.05, 0.05
            rm_inv_list = self.inv_cov_cross
        else:
            ov0 = rm["var_h_hpc"] if rm["var_h_hpc"] > 0.01 else 0.01
            ov1 = rm["var_h_fan"] if rm["var_h_fan"] > 0.01 else 0.01
            rm_inv_list = rm.get("_inv_sn_list")
            if rm_inv_list is None:
                rm_inv_list = rm["inv_sigma_noise"].tolist()
                rm["_inv_sn_list"] = rm_inv_list

        z16_l = z16.tolist()
        lat_l = lat.tolist()
        h0, h1 = lat_l[2], lat_l[3]
        lat8 = [lat_l[0], lat_l[1], h0, h1, lat_l[4], lat_l[7], lat_l[8], lat_l[13]]

        if not self._init:
            self._init = True
            self.resets += 1
            self._reset_unit(z16_l, lat8, h0, h1, reg_id)
            self.slot_prev_reg = reg_id
            did_reset = True
            jev = 0.0
        else:
            brk, jev = self._break_check(z16_l, h0, h1, reg_id, rm_inv_list, self.slot_prev_reg)
            if not brk and jev > 0.0 and (self.pending_jump + jev) >= 2.0:
                brk = True
            if brk:
                self.resets += 1
                self._reset_unit(z16_l, lat8, h0, h1, reg_id)
                self.slot_prev_reg = reg_id
                did_reset = True
            else:
                if jev > 0.0:
                    self.pending_jump += jev
                else:
                    self.pending_jump = max(0.0, self.pending_jump - 0.6)
                self.t_step += 1
                if self.t_step < 8:
                    isum = self.init_sum
                    for j in range(8):
                        isum[j] += lat8[j]
                    self.init_cnt += 1
                for hi in range(4):
                    al = _ALPHAS_4[hi]
                    om = 1.0 - al
                    eh = self.emas[hi]
                    for j in range(8):
                        eh[j] = al * lat8[j] + om * eh[j]
                ze = self.z16_ema
                for j in range(16):
                    ze[j] = 0.20 * z16_l[j] + 0.80 * ze[j]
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
                d0 = lat8[2] - e1[2]
                d1 = lat8[3] - e1[3]
                d2 = lat8[5] - e1[5]
                self.ewm_var3[0] = 0.1 * d0 * d0 + 0.9 * self.ewm_var3[0]
                self.ewm_var3[1] = 0.1 * d1 * d1 + 0.9 * self.ewm_var3[1]
                self.ewm_var3[2] = 0.1 * d2 * d2 + 0.9 * self.ewm_var3[2]
                did_reset = False

        shift_maha = 0.0
        if self.interleave_guard:
            r_idx = self.ring_idx
            if self.ring_count == 16:
                old = self.ring[r_idx]
                s16 = self.sum16
                for j in range(16):
                    s16[j] -= old[j]
            if self.ring_count >= 6:
                old6 = self.ring[(r_idx - 6) & 15]
                s6 = self.sum6
                for j in range(16):
                    s6[j] -= old6[j]
            self.ring[r_idx] = z16_l
            s16, s6 = self.sum16, self.sum6
            for j in range(16):
                v = z16_l[j]
                s16[j] += v
                s6[j] += v
            self.ring_idx = (r_idx + 1) & 15
            if self.ring_count < 16:
                self.ring_count += 1
            if self.ring_count == 16:
                dz_w = [s6[j] * (1.0 / 6.0) - (s16[j] - s6[j]) * 0.1 for j in range(16)]
                shift_maha = self._quad_form_16(dz_w, self.inv_cov_cross)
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
            self.prev_z16 = z16_l
            self.prev_h0, self.prev_h1, self.prev_reg = h0, h1, reg_id
            coh_gate = 0.0
        else:
            pz = self.prev_z16
            dot_zz, n1s, n0s = 0.0, 0.0, 0.0
            for j in range(16):
                a, b = z16_l[j], pz[j]
                dot_zz += a * b
                n1s += a * a
                n0s += b * b
            denom = math.sqrt(n1s) * math.sqrt(n0s)
            cos1 = dot_zz / (denom if denom > 1e-6 else 1e-6)
            dh0, dh1 = abs(h0 - self.prev_h0), abs(h1 - self.prev_h1)
            dh = dh0 if dh0 > dh1 else dh1
            inv_s = rm_inv_list if (reg_id == self.prev_reg) else self.inv_cov_cross
            dz_step = [z16_l[j] - pz[j] for j in range(16)]
            step_maha = self._quad_form_16(dz_step, inv_s)
            self.prev_z16 = z16_l
            self.prev_h0, self.prev_h1, self.prev_reg = h0, h1, reg_id
            self.stream_steps += 1
            self.win_cos.append(cos1)
            self.win_dh.append(dh)
            self.win_maha.append(step_maha)
            if len(self.win_cos) > 20:
                self.win_cos.pop(0)
                self.win_dh.pop(0)
                self.win_maha.pop(0)

            blocked = self.stream_steps < 4
            if self.interleave_guard and not blocked:
                periodic_churn = (len(self.shift_gaps) >= 3 and max(self.shift_gaps[-3:]) <= 76 and self.cur_since_shift <= 76)
                if sum(self.win_burst) >= 2 or periodic_churn:
                    blocked = True
            if blocked:
                coh_gate = 0.0
            else:
                med_cos = fast_ssm._py_median_sorted(self.win_cos)
                med_dh = fast_ssm._py_median_sorted(self.win_dh)
                med_maha = fast_ssm._py_median_sorted(self.win_maha)
                g_cos = min(max((med_cos - 0.14) / 0.10, 0.0), 1.0)
                g_dh = min(max((0.22 - med_dh) / 0.06, 0.0), 1.0)
                g_maha = min(max((4.2 - med_maha) / 0.8, 0.0), 1.0)
                inst_ok = 1.0
                if self.use_inst_damp and (did_reset or self.pending_jump >= 0.7 or step_maha > 3.6 or jev >= 0.9):
                    inst_ok = 0.0
                len_ok = min(max((self.t_step - self.warmup_offset) / self.warmup_denom, 0.0), 1.0)
                coh_gate = g_cos * g_dh * g_maha * inst_ok * len_ok

        y3 = (lat8[2], lat8[3], lat8[5])
        for j in range(3):
            v = y3[j]
            if v > self.run_max3[j]: self.run_max3[j] = v
            if v < self.run_min3[j]: self.run_min3[j] = v
        self.cum_llr_fan += lat8[7]

        # Scalar K-particle RBPF update
        K = self.K
        tau = self.t_step / 100.0
        exp_bt = [math.exp(min(self.betas[k] * tau, 5.5)) for k in range(K)]
        phi_k = [e - 1.0 for e in exp_bt]
        z_surv = (float(self.t_step) - self.prior_life_mean) / self.prior_life_std
        prior_rem = max(25.0, self.prior_life_mean - float(self.t_step) + self.prior_life_std * math.log(1.0 + math.exp(min(max(z_surv, -8.0), 8.0))))
        step_cred = min(max(self.t_step / 25.0, 0.15), 1.0)

        rbpf_stats = [0.0] * 16
        mode_rul = [0.0, 0.0]
        mode_std = [0.0, 0.0]
        mode_evid = [0.0, 0.0]

        for m in range(2):
            obs = h0 if m == 0 else h1
            r_var = ov0 if m == 0 else ov1
            inv_r = 1.0 / r_var
            p00_m, p01_m, p11_m = self.p00[m], self.p01[m], self.p11[m]
            e0_m, e1_m, ll_m = self.e0[m], self.e1[m], self.ll[m]

            post_d = [0.0] * K
            post_a = [0.0] * K
            ll_max = -1e30
            for k in range(K):
                pk = phi_k[k]
                a00, a01, a11 = p00_m[k], p01_m[k], p11_m[k]
                det = a00 * a11 - a01 * a01
                if det < 1e-9: det = 1e-9
                inv_d = 1.0 / det
                c00, c01, c11 = a11 * inv_d, -a01 * inv_d, a00 * inv_d
                ev0, ev1 = e0_m[k], e1_m[k]
                pred_mu = (c00 * ev0 + c01 * ev1) + (c01 * ev0 + c11 * ev1) * pk
                pred_var = r_var + c00 + 2.0 * c01 * pk + c11 * pk * pk
                if pred_var < 1e-4: pred_var = 1e-4
                diff = obs - pred_mu
                ll_val = ll_m[k] - 0.5 * (math.log(pred_var) + diff * diff / pred_var)
                ll_m[k] = ll_val
                if ll_val > ll_max: ll_max = ll_val

                na00 = a00 + inv_r
                na01 = a01 + inv_r * pk
                na11 = a11 + inv_r * pk * pk
                ne0 = ev0 + inv_r * obs
                ne1 = ev1 + inv_r * obs * pk
                p00_m[k], p01_m[k], p11_m[k] = na00, na01, na11
                e0_m[k], e1_m[k] = ne0, ne1

                det2 = na00 * na11 - na01 * na01
                if det2 < 1e-9: det2 = 1e-9
                inv_d2 = 1.0 / det2
                nc00, nc01, nc11 = na11 * inv_d2, -na01 * inv_d2, na00 * inv_d2
                post_d[k] = nc00 * ne0 + nc01 * ne1
                post_a[k] = nc01 * ne0 + nc11 * ne1

            wk = [math.exp(min(max(ll_m[k] - ll_max, -30.0), 0.0)) for k in range(K)]
            wsum = sum(wk)
            if wsum < 1e-12: wsum = 1e-12
            mode_evid[m] = ll_max + math.log(wsum)
            inv_w = 1.0 / wsum
            for k in range(K):
                wk[k] *= inv_w

            d_filt = sum(wk[k] * post_d[k] for k in range(K))
            h_em = self.h_ema0 if m == 0 else self.h_ema1
            delta_h = max(0.0, h_em - d_filt)
            hf = self.h_fail[m]
            cred = min(max((delta_h - 0.08) / 0.45, 0.0), 0.92) * step_cred
            rul_k = [0.0] * K
            for k in range(K):
                pa_s = post_a[k] if post_a[k] > 0.04 else 0.04
                t_hat = math.log(1.0 + hf / pa_s) / self.betas[k]
                raw_r = min(max(100.0 * (t_hat - tau), 0.0), 320.0)
                rul_k[k] = cred * raw_r + (1.0 - cred) * prior_rem
            e_rul = sum(wk[k] * rul_k[k] for k in range(K))
            var_rul = sum(wk[k] * ((rul_k[k] - e_rul) ** 2) for k in range(K)) + ((1.0 - cred) * self.prior_life_std) ** 2
            std_rul = math.sqrt(min(max(var_rul, 16.0), 10000.0))

            h_f, v_f, a_f, b_m = 0.0, 0.0, 0.0, 0.0
            for k in range(K):
                pa_p = post_a[k] if post_a[k] > 0.0 else 0.0
                w = wk[k]
                h_f += w * (post_d[k] + pa_p * phi_k[k])
                v_f += w * (pa_p * self.betas[k] * exp_bt[k])
                a_f += w * (pa_p * self.betas_sq[k] * exp_bt[k])
                b_m += w * self.betas[k]
            off = 8 * m
            rbpf_stats[off] = h_f; rbpf_stats[off + 1] = d_filt; rbpf_stats[off + 2] = delta_h; rbpf_stats[off + 3] = v_f
            rbpf_stats[off + 4] = a_f; rbpf_stats[off + 5] = b_m; rbpf_stats[off + 6] = e_rul; rbpf_stats[off + 7] = std_rul
            mode_rul[m] = e_rul
            mode_std[m] = std_rul

        z_pf = min(max(self.cum_llr_fan / max(10.0, 2.0 * math.sqrt(self.t_step + 1)), -20.0), 20.0)
        p_fan_post = 1.0 / (1.0 + math.exp(-z_pf))
        rul_phys_mix = (1.0 - p_fan_post) * mode_rul[0] + p_fan_post * mode_rul[1]
        rul_phys_min = mode_rul[0] if mode_rul[0] < mode_rul[1] else mode_rul[1]
        rul_phys_std = math.sqrt((1.0 - p_fan_post) * (mode_std[0] ** 2) + p_fan_post * (mode_std[1] ** 2))

        inv_ic = 1.0 / max(1, self.init_cnt)
        init_anchor = [v * inv_ic for v in self.init_sum]
        init3 = (init_anchor[2], init_anchor[3], init_anchor[5])
        for j in range(3):
            if y3[j] > init3[j]:
                self.cum_pos3[j] += (y3[j] - init3[j])

        feat = self._feat_buf
        p = 0
        for hi in range(4):
            eh = self.emas[hi]
            for j in range(8):
                feat[p] = eh[j]
                p += 1
        e2 = self.emas[2]
        for j in range(8):
            feat[p] = e2[j] - init_anchor[j]
            p += 1
        e0, e3 = self.emas[0], self.emas[3]
        for j in range(8):
            feat[p] = e0[j] - e3[j]
            p += 1
        feat[p] = float(self.t_step); p += 1
        feat[p] = math.log1p(self.t_step); p += 1
        for j in range(16):
            feat[p] = rbpf_stats[j]; p += 1
        feat[p] = p_fan_post; p += 1
        feat[p] = rul_phys_mix; p += 1
        feat[p] = rul_phys_min; p += 1
        feat[p] = rul_phys_std; p += 1
        feat[p] = mode_evid[1] - mode_evid[0]; p += 1

        if self.include_poly2:
            tau2 = tau * tau
            self.st0 += 1.0; self.st1 += tau; self.st2 += tau2; self.st3 += tau * tau2; self.st4 += tau2 * tau2
            for j in range(3):
                self.sty[0][j] += y3[j]
                self.sty[1][j] += tau * y3[j]
                self.sty[2][j] += tau2 * y3[j]
            a00, a01, a02 = self.st0 + 0.5, self.st1, self.st2
            a11, a12, a22 = self.st2 + 0.25, self.st3, self.st4 + 0.25
            m00, m01, m02 = a11 * a22 - a12 * a12, a01 * a22 - a02 * a12, a01 * a12 - a02 * a11
            m11, m12, m22 = a00 * a22 - a02 * a02, a00 * a12 - a01 * a02, a00 * a11 - a01 * a01
            detA = max(a00 * m00 - a01 * m01 + a02 * m02, 1e-12)
            for j in range(3):
                s0y, s1y, s2y = self.sty[0][j], self.sty[1][j], self.sty[2][j]
                c0 = (m00 * s0y - m01 * s1y + m02 * s2y) / detA
                c1 = (-m01 * s0y + m11 * s1y - m12 * s2y) / detA
                c2 = (m02 * s0y - m12 * s1y + m22 * s2y) / detA
                hp = c0 + c1 * tau + c2 * tau2
                vp = c1 + 2.0 * c2 * tau
                feat[p + j] = hp
                feat[p + 3 + j] = vp
                feat[p + 6 + j] = 2.0 * c2
                feat[p + 9 + j] = min(max(max(1.0 - (hp - c0), 0.0) / max(vp, 0.08), 0.0), 5.0)
            p += 12
            for j in range(3): feat[p + j] = self.run_max3[j] - init3[j]
            p += 3
            for j in range(3): feat[p + j] = y3[j] - self.run_min3[j]
            p += 3
            for j in range(3): feat[p + j] = math.sqrt(max(self.ewm_var3[j], 0.0))
            p += 3
            for j in range(3): feat[p + j] = self.cum_pos3[j] / 100.0
            p += 3

        feat[p] = 1.0 if self.seen_non_r0 else 0.0
        feat[p + 1] = float(self.non_r0_count) / max(1.0, float(self.t_step + 1))
        feat[p + 2] = float(self.r0_streak) / 100.0
        return feat, coh_gate


def _train_stateless_base_lite(
    env: dict,
    f_tr: np.ndarray,
    lat_tr: np.ndarray,
    reg_tr: np.ndarray,
    y_sqrt: np.ndarray,
    uid: np.ndarray,
    cyc: np.ndarray,
    umin: np.ndarray,
    *,
    base_type: str,
    is_v2: bool,
    seed: int,
    cfg: dict,
) -> dict:
    """Train lightweight stateless fallback base: 1-seed LUPI-ResNet OR zero-NN physics-HGB."""
    n = len(y_sqrt)
    if base_type == "hgb_only":
        cap = min(n, int(cfg.get("max_fit_rows_base", 90000)))
        idx = np.sort(np.random.RandomState(seed + 17).choice(n, size=cap, replace=False)) if n > cap else np.arange(n)
        y_raw = np.square(np.maximum(0.0, y_sqrt[idx]))
        sw = 1.0 + 0.12 * np.exp(-y_raw / 90.0)
        sw /= np.mean(sw)
        h_base = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.055,
            max_iter=int(cfg.get("base_hgb_iter", 130)),
            max_leaf_nodes=int(cfg.get("base_hgb_leaves", 31)),
            max_bins=64,
            min_samples_leaf=30,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            random_state=seed,
        ).fit(f_tr[idx].astype(np.float32), y_sqrt[idx], sample_weight=sw)
        return {"type": "hgb_only", "env": env, "h_base": h_base}

    # 1-seed lightweight LUPI-ResNet (saves ~60-75% of base training cost)
    cap_nn = min(n, int(cfg.get("max_fit_rows_nn", 100000)))
    idx = np.sort(np.random.RandomState(seed + 999).choice(n, size=cap_nn, replace=False)) if n > cap_nn else np.arange(n)
    if is_v2:
        t_sq, priv = ref_fam._build_fit_lupi_teacher_v2(f_tr, lat_tr, y_sqrt, uid, cyc, seed=seed)
        sw = np.where(umin <= 1.5, 1.0, float(cfg.get("trunc_weight_nn", 0.72)))
        net = ref_fam._train_polyak_lupi_resnet_v2(
            f_tr[idx], y_sqrt[idx], t_sq[idx], priv[idx], sw[idx],
            kd_alpha=float(cfg.get("kd_alpha", 0.42)),
            aux_weight=float(cfg.get("aux_weight", 0.26)),
            hidden=int(cfg.get("hidden", 80)),
            epochs=int(cfg.get("epochs", 12)),
            seed=seed,
        )
    else:
        t_sq, priv = ref_fam._build_fit_lupi_teacher(env, f_tr, f_tr[:, :16], lat_tr, reg_tr, y_sqrt, uid, cyc, seed=seed)
        sw = np.where(umin <= 1.5, 1.0, float(cfg.get("trunc_weight_nn", 0.50)))
        net = ref_fam._train_lupi_resnet_fast32(
            f_tr[idx], y_sqrt[idx], t_sq[idx], priv[idx], sw[idx],
            kd_alpha=float(cfg.get("kd_alpha", 0.42)),
            aux_weight=float(cfg.get("aux_weight", 0.26)),
            hidden=int(cfg.get("hidden", 80)),
            epochs=int(cfg.get("epochs", 12)),
            seed=seed,
        )
    fast_ssm.compile_resnet(net)
    return {"type": "resnet1", "env": env, "net": net}


def _predict_base_lite_n1(base: dict, feat_1d: np.ndarray, reg: int, is_v2: bool) -> float:
    if base["type"] == "hgb_only":
        return float(base["_fast_h"].predict_n1(feat_1d))
    p_sq = fast_ssm.predict_resnet_1d(base["net"], feat_1d)
    if is_v2 and base["env"]["regime_models"].get(reg) is None:
        p_sq = 0.10 * min(max(p_sq, 0.0), 20.0) + 0.90 * float(base["env"]["y_mu_sqrt"])
    return p_sq


def _predict_base_lite_batch(base: dict, feat_2d: np.ndarray, reg: np.ndarray, is_v2: bool) -> np.ndarray:
    if base["type"] == "hgb_only":
        return np.maximum(0.0, np.asarray(base["h_base"].predict(feat_2d.astype(np.float32)), dtype=np.float64))
    p_sq = fast_ssm.predict_resnet_batch(base["net"], feat_2d)
    if is_v2:
        rm_map = base["env"]["regime_models"]
        fb_m = np.asarray([rm_map.get(int(r)) is None for r in reg], dtype=bool)
        if np.any(fb_m):
            p_sq[fb_m] = 0.10 * np.clip(p_sq[fb_m], 0.0, 20.0) + 0.90 * float(base["env"]["y_mu_sqrt"])
    return p_sq


def _fit_teacher_oof_distill(
    x_ssm: np.ndarray, y_sqrt: np.ndarray, uid: np.ndarray, sw: np.ndarray, seed: int, alpha_distill: float
) -> np.ndarray:
    """FIT-only 3-fold unit-isolated StreamSSM teacher producing legal OOF soft target for student distillation."""
    n = len(y_sqrt)
    uniq_u = np.unique(uid)
    if len(uniq_u) < 6 or n < 300:
        return y_sqrt.copy()
    u_fold = (uniq_u * 2654435761 + int(seed)) % 3
    row_fold = u_fold[np.searchsorted(uniq_u, uid)]
    oof_t = np.zeros(n, dtype=np.float64)
    rng = np.random.RandomState(int(seed) + 123)
    for fi in range(3):
        va_m = row_fold == fi
        tr_idx = np.flatnonzero(~va_m)
        if len(tr_idx) < 50 or not np.any(va_m):
            oof_t[va_m] = y_sqrt[va_m]
            continue
        if len(tr_idx) > 85000:
            tr_idx = np.sort(rng.choice(tr_idx, size=85000, replace=False))
        t_mse = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, max_iter=200, max_leaf_nodes=63,
            max_bins=64, min_samples_leaf=28, l2_regularization=2.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=14, random_state=int(seed) + fi,
        ).fit(x_ssm[tr_idx], y_sqrt[tr_idx], sample_weight=sw[tr_idx])
        t_q = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.38, learning_rate=0.05, max_iter=120, max_leaf_nodes=47,
            max_bins=64, min_samples_leaf=30, l2_regularization=2.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=12, random_state=int(seed) + 50 + fi,
        ).fit(x_ssm[tr_idx], y_sqrt[tr_idx], sample_weight=sw[tr_idx])
        oof_t[va_m] = 0.85 * np.maximum(0.0, t_mse.predict(x_ssm[va_m])) + 0.15 * np.maximum(0.0, t_q.predict(x_ssm[va_m]))
    return (1.0 - alpha_distill) * y_sqrt + alpha_distill * oof_t


def _compile_lite_model(mdl: dict) -> dict:
    if mdl.get("_lite_compiled"):
        return mdl
    fast_ssm.compile_env(mdl["env"], is_v2=bool(mdl["is_v2"]))
    if mdl["base"]["type"] == "hgb_only":
        mdl["base"]["_fast_h"] = fast_ssm.FusedFastHGBGroup([mdl["base"]["h_base"]], (1.0,), cast_float32=True)
    else:
        fast_ssm.compile_resnet(mdl["base"]["net"])
    mdl["_fast_ssm"] = fast_ssm.FusedFastHGBGroup(
        mdl["ssm_heads"], tuple(float(w) for w in mdl["ssm_weights"]), cast_float32=True
    )
    mdl["_ws"] = fast_ssm.FastN1Workspace()
    mdl["_lite_compiled"] = True
    return mdl


class EngineP9StreamSsmLiteBackend:
    """Track A Stage 3: StreamSSM-Lite (high-accuracy sequential + fast training & N=1 inference)."""

    name = "engine_p9_streamssm_lite_v1"
    declaration_names = ("aux_r32p9_engine_streamssm_lite_v1.json",)
    model_files = ("engine_p9_streamssm_lite_v1.pkl",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"
    blend_weights = ref_fam.ENGINE_P9_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "base_type": "hgb_only",
            "hidden": 80,
            "epochs": 12,
            "max_fit_rows_base": 90000,
            "max_fit_rows_nn": 100000,
            "max_fit_rows_ssm": 100000,
            "base_hgb_iter": 130,
            "base_hgb_leaves": 31,
            "k_particles": 4,
            "include_poly2": True,
            "prune_phys": True,
            "interleave_guard": True,
            "thr_shift": 1.35,
            "warmup_offset": 0,
            "warmup_denom": 4.0,
            "use_inst_damp": False,
            "ssm_heads": "2head",  # "2head" (mse+q38) or "1head" (student mse)
            "ssm_mse_iter": 180,
            "ssm_mse_leaves": 47,
            "ssm_q_iter": 90,
            "ssm_q_leaves": 31,
            "ssm_q_alpha": 0.38,
            "ssm_weights": (0.85, 0.15),
            "distill_alpha": 0.0,
            "trunc_weight_ssm": 0.72,
            "use_guard2": False,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        y_arr = np.asarray(y_fit, dtype=np.float64)
        env, f_tr, z16_tr, lat_tr, reg_tr, uid, cyc, umin = ref_fam._fit_physics_env(x, y_arr)
        fast_ssm.compile_env(env, is_v2=False)

        base = _train_stateless_base_lite(
            env, f_tr, lat_tr, reg_tr, y_arr, uid, cyc, umin,
            base_type=str(cfg["base_type"]), is_v2=False, seed=int(seed), cfg=cfg,
        )

        flt = LiteSSMFilter(
            env,
            k_particles=int(cfg["k_particles"]),
            include_poly2=bool(cfg["include_poly2"]),
            interleave_guard=bool(cfg["interleave_guard"]),
            thr_shift=float(cfg["thr_shift"]),
            warmup_offset=int(cfg["warmup_offset"]),
            warmup_denom=float(cfg["warmup_denom"]),
            use_inst_damp=bool(cfg["use_inst_damp"]),
        )
        n = len(y_arr)
        cf_tr = np.zeros((n, flt.feat_dim), dtype=np.float64)
        for i in range(n):
            cf_tr[i], _ = flt.step(z16_tr[i], lat_tr[i], int(reg_tr[i]))

        f_sel = f_tr[:, _COMPACT_61D_V1_IDX] if cfg["prune_phys"] else f_tr
        x_full = np.hstack([f_sel, cf_tr]).astype(np.float32)

        sw_full = np.where(umin <= 1.5, 1.0, float(cfg["trunc_weight_ssm"]))
        y_raw_full = np.square(np.maximum(0.0, y_arr))
        sw_full = sw_full * (1.0 + 0.10 * np.exp(-y_raw_full / 90.0))
        sw_full /= np.mean(sw_full)

        distill_alpha = float(cfg.get("distill_alpha", 0.0))
        if distill_alpha > 0.0:
            y_target_all = _fit_teacher_oof_distill(x_full, y_arr, uid, sw_full, seed=int(seed), alpha_distill=distill_alpha)
        else:
            y_target_all = y_arr

        cap_ssm = min(n, int(cfg["max_fit_rows_ssm"]))
        sub = np.sort(np.random.RandomState(int(seed) + 777).choice(n, size=cap_ssm, replace=False)) if n > cap_ssm else np.arange(n)
        x_sub = x_full[sub]
        y_sub = y_target_all[sub]
        sw_sub = sw_full[sub]

        ssm_mse = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.055,
            max_iter=int(cfg["ssm_mse_iter"]),
            max_leaf_nodes=int(cfg["ssm_mse_leaves"]),
            max_bins=64,
            min_samples_leaf=28,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=14,
            random_state=int(seed),
        ).fit(x_sub, y_sub, sample_weight=sw_sub)

        if cfg["ssm_heads"] == "1head":
            heads = [ssm_mse]
            weights = (1.0,)
        else:
            ssm_q = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(cfg["ssm_q_alpha"]),
                learning_rate=0.055,
                max_iter=int(cfg["ssm_q_iter"]),
                max_leaf_nodes=int(cfg["ssm_q_leaves"]),
                max_bins=64,
                min_samples_leaf=30,
                l2_regularization=2.5,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=12,
                random_state=int(seed) + 77,
            ).fit(x_sub, y_sub, sample_weight=sw_sub)
            heads = [ssm_mse, ssm_q]
            weights = tuple(float(v) for v in cfg["ssm_weights"])

        mdl = ref_fam._strip_rng({
            "task": task,
            "feature_count": int(np.asarray(x).shape[1]),
            "train_rows": int(n),
            "is_v2": False,
            "env": env,
            "base": base,
            "ssm_heads": heads,
            "ssm_weights": weights,
            "fit_resets": int(flt.resets),
            "params": cfg,
        })
        return _compile_lite_model(mdl)

    def _new_filter(self, model: dict) -> LiteSSMFilter:
        cfg = model["params"]
        return LiteSSMFilter(
            model["env"],
            k_particles=int(cfg["k_particles"]),
            include_poly2=bool(cfg["include_poly2"]),
            interleave_guard=bool(cfg["interleave_guard"]),
            thr_shift=float(cfg["thr_shift"]),
            warmup_offset=int(cfg["warmup_offset"]),
            warmup_denom=float(cfg["warmup_denom"]),
            use_inst_damp=bool(cfg["use_inst_damp"]),
        )

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        _compile_lite_model(model)
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        cfg = model["params"]
        prune = bool(cfg["prune_phys"])

        if n == 1:
            ws = model["_ws"]
            f82, z16, lat, reg = fast_ssm.transform_physics_n1_v1(arr[0], model["env"], ws)
            flt = model.get("_stream_filter")
            if flt is None:
                flt = self._new_filter(model)
                model["_stream_filter"] = flt
            cf, g = flt.step(z16, lat, reg)
            if g <= 1e-9:
                return np.array([_predict_base_lite_n1(model["base"], f82, reg, is_v2=False)], dtype=np.float64)

            f_part = f82[_COMPACT_61D_V1_IDX] if prune else f82
            x_in = np.concatenate([f_part, cf])
            p_ssm = model["_fast_ssm"].predict_n1(x_in)
            if g >= 1.0 - 1e-12 and not cfg.get("use_guard2"):
                return np.array([p_ssm], dtype=np.float64)
            p_st = _predict_base_lite_n1(model["base"], f82, reg, is_v2=False)
            if cfg.get("use_guard2"):
                d_sq = p_ssm - p_st
                hi_neg = (p_st > 12.5) and (d_sq < 0.0)
                cap = 0.85 if hi_neg else (3.0 if d_sq > 0.0 else 3.8)
                scale = 0.70 if hi_neg else 2.0
                ex = max(0.0, abs(d_sq) - cap)
                g = g / (1.0 + (ex / scale) ** 2)
            return np.array([g * p_ssm + (1.0 - g) * p_st], dtype=np.float64)

        f82, z16, lat, reg = ref_fam._transform_physics_env(arr, model["env"])
        p_st = _predict_base_lite_batch(model["base"], f82, reg, is_v2=False)
        flt = self._new_filter(model)
        cf_all = np.zeros((n, flt.feat_dim), dtype=np.float64)
        g_all = np.zeros(n, dtype=np.float64)
        for i in range(n):
            cf_all[i], g_all[i] = flt.step(z16[i], lat[i], int(reg[i]))
        out = p_st.copy()
        active = g_all > 1e-9
        if np.any(active):
            f_part = f82[active][:, _COMPACT_61D_V1_IDX] if prune else f82[active]
            x_in = np.hstack([f_part, cf_all[active]])
            p_ssm = model["_fast_ssm"].predict_batch(x_in)
            g_act = g_all[active]
            if cfg.get("use_guard2"):
                d_sq = p_ssm - p_st[active]
                hi_neg = (p_st[active] > 12.5) & (d_sq < 0.0)
                base_cap = np.where(d_sq > 0.0, 3.0, 3.8)
                cap = np.where(hi_neg, 0.85, base_cap)
                scale = np.where(hi_neg, 0.70, 2.0)
                ex = np.maximum(0.0, np.abs(d_sq) - cap)
                g_act = g_act / (1.0 + (ex / scale) ** 2)
            out[active] = g_act * p_ssm + (1.0 - g_act) * p_st[active]
        return out

    def save(self, directory: Path, model: dict) -> list[str]:
        clean = {k: v for k, v in model.items() if k not in ("_stream_filter", "_fast_ssm", "_ws", "_lite_compiled")}
        clean["base"] = {k: v for k, v in model["base"].items() if k != "_fast_h"}
        path = Path(directory) / self.model_files[0]
        with path.open("wb") as f:
            pickle.dump(ref_fam._strip_rng(clean), f)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        path = Path(directory) / self.model_files[0]
        with path.open("rb") as f:
            mdl = pickle.load(f)
        mdl.pop("_stream_filter", None)
        return _compile_lite_model(ref_fam._strip_rng(mdl))

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "stateless": False,
            "fit_resets": model.get("fit_resets"),
            "params": model.get("params", {}),
        }


class EngineP9TrackBLiteBackend:
    """Track B Stage 3: Track B-Lite (6-vs-10 interleave protection + pruned features + fast base & heads)."""

    name = "engine_p9_trackb_lite_v1"
    declaration_names = ("aux_r32p9_engine_trackb_lite_v1.json",)
    model_files = ("engine_p9_trackb_lite_v1.pkl",)
    tasks = ("regression",)
    records_params = True
    default_blend_space = "sqrt"
    blend_weights = ref_fam.ENGINE_P9_BLEND_WEIGHTS

    def default_params(self, task: str) -> dict:
        return {
            "base_type": "resnet1",
            "hidden": 80,
            "epochs": 12,
            "max_fit_rows_base": 90000,
            "max_fit_rows_nn": 100000,
            "max_fit_rows_ssm": 95000,
            "base_hgb_iter": 130,
            "base_hgb_leaves": 31,
            "k_particles": 4,
            "include_poly2": True,
            "prune_phys": True,
            "interleave_guard": True,
            "thr_shift": 1.20,
            "warmup_offset": 3,
            "warmup_denom": 6.0,
            "use_inst_damp": True,
            "ssm_mse_iter": 160,
            "ssm_mse_leaves": 47,
            "ssm_q_iter": 80,
            "ssm_q_leaves": 31,
            "ssm_q_alpha": 0.38,
            "ssm_weights": (0.86, 0.14),
            "trunc_weight_ssm": 0.72,
            "guard2_pos_cap": 2.8,
            "guard2_neg_cap": 3.6,
            "guard2_scale": 1.8,
            "guard2_hi_pst": 12.5,
            "guard2_hi_neg_cap": 0.75,
            "guard2_hi_scale": 0.55,
        }

    def train(self, task: str, x: np.ndarray, y_fit: np.ndarray, seed: int, params: dict) -> dict:
        cfg = {**self.default_params(task), **(params or {})}
        y_arr = np.asarray(y_fit, dtype=np.float64)
        env, f_tr, z16_tr, lat_tr, reg_tr, uid, cyc, umin = ref_fam._fit_physics_env_v2(x, y_arr)
        fast_ssm.compile_env(env, is_v2=True)

        base = _train_stateless_base_lite(
            env, f_tr, lat_tr, reg_tr, y_arr, uid, cyc, umin,
            base_type=str(cfg["base_type"]), is_v2=True, seed=int(seed), cfg=cfg,
        )

        flt = LiteSSMFilter(
            env,
            k_particles=int(cfg["k_particles"]),
            include_poly2=bool(cfg["include_poly2"]),
            interleave_guard=bool(cfg["interleave_guard"]),
            thr_shift=float(cfg["thr_shift"]),
            warmup_offset=int(cfg["warmup_offset"]),
            warmup_denom=float(cfg["warmup_denom"]),
            use_inst_damp=bool(cfg["use_inst_damp"]),
        )
        n = len(y_arr)
        cf_tr = np.zeros((n, flt.feat_dim), dtype=np.float64)
        for i in range(n):
            cf_tr[i], _ = flt.step(z16_tr[i], lat_tr[i], int(reg_tr[i]))

        cap_ssm = min(n, int(cfg["max_fit_rows_ssm"]))
        sub = np.sort(np.random.RandomState(int(seed) + 777).choice(n, size=cap_ssm, replace=False)) if n > cap_ssm else np.arange(n)
        f_sel = f_tr[sub][:, _COMPACT_74D_V2_IDX] if cfg["prune_phys"] else f_tr[sub]
        x_sub = np.hstack([f_sel, cf_tr[sub]]).astype(np.float32)

        sw_base = np.where(umin[sub] <= 1.5, 1.0, float(cfg["trunc_weight_ssm"]))
        y_raw_sub = np.square(np.maximum(0.0, y_arr[sub]))
        sw_sub = sw_base * (1.0 + 0.10 * np.exp(-y_raw_sub / 90.0))
        sw_sub /= np.mean(sw_sub)

        ssm_mse = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.055,
            max_iter=int(cfg["ssm_mse_iter"]),
            max_leaf_nodes=int(cfg["ssm_mse_leaves"]),
            max_bins=64,
            min_samples_leaf=28,
            l2_regularization=1.5,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=14,
            random_state=int(seed),
        ).fit(x_sub, y_arr[sub], sample_weight=sw_sub)

        ssm_q = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=float(cfg["ssm_q_alpha"]),
            learning_rate=0.055,
            max_iter=int(cfg["ssm_q_iter"]),
            max_leaf_nodes=int(cfg["ssm_q_leaves"]),
            max_bins=64,
            min_samples_leaf=30,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            random_state=int(seed) + 77,
        ).fit(x_sub, y_arr[sub], sample_weight=sw_sub)

        mdl = ref_fam._strip_rng({
            "task": task,
            "feature_count": int(np.asarray(x).shape[1]),
            "train_rows": int(n),
            "is_v2": True,
            "env": env,
            "base": base,
            "ssm_heads": [ssm_mse, ssm_q],
            "ssm_weights": tuple(float(v) for v in cfg["ssm_weights"]),
            "fit_resets": int(flt.resets),
            "params": cfg,
        })
        return _compile_lite_model(mdl)

    def _new_filter(self, model: dict) -> LiteSSMFilter:
        cfg = model["params"]
        return LiteSSMFilter(
            model["env"],
            k_particles=int(cfg["k_particles"]),
            include_poly2=bool(cfg["include_poly2"]),
            interleave_guard=bool(cfg["interleave_guard"]),
            thr_shift=float(cfg["thr_shift"]),
            warmup_offset=int(cfg["warmup_offset"]),
            warmup_denom=float(cfg["warmup_denom"]),
            use_inst_damp=bool(cfg["use_inst_damp"]),
        )

    def _guard2_scalar(self, cfg: dict, p_ssm: float, p_st: float, g: float) -> float:
        d_sq = p_ssm - p_st
        hi_neg = (p_st > float(cfg["guard2_hi_pst"])) and (d_sq < 0.0)
        if hi_neg:
            cap = float(cfg["guard2_hi_neg_cap"])
            scale = float(cfg["guard2_hi_scale"])
        else:
            cap = float(cfg["guard2_pos_cap"]) if d_sq > 0.0 else float(cfg["guard2_neg_cap"])
            scale = float(cfg["guard2_scale"])
        excess = max(0.0, abs(d_sq) - cap)
        g_eff = g / (1.0 + (excess / scale) ** 2)
        return g_eff * p_ssm + (1.0 - g_eff) * p_st

    def predict(self, model: dict, x: np.ndarray) -> np.ndarray:
        _compile_lite_model(model)
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        cfg = model["params"]
        prune = bool(cfg["prune_phys"])

        if n == 1:
            ws = model["_ws"]
            f104, z16, lat, reg = fast_ssm.transform_physics_n1_v2(arr[0], model["env"], ws)
            p_st = _predict_base_lite_n1(model["base"], f104, reg, is_v2=True)
            flt = model.get("_stream_filter")
            if flt is None:
                flt = self._new_filter(model)
                model["_stream_filter"] = flt
            cf, g = flt.step(z16, lat, reg)
            if g <= 1e-9:
                return np.array([p_st], dtype=np.float64)
            f_part = f104[_COMPACT_74D_V2_IDX] if prune else f104
            x_in = np.concatenate([f_part, cf])
            p_ssm = model["_fast_ssm"].predict_n1(x_in)
            return np.array([self._guard2_scalar(cfg, p_ssm, p_st, g)], dtype=np.float64)

        f104, z16, lat, reg = ref_fam._transform_physics_env_v2(arr, model["env"])
        p_st = _predict_base_lite_batch(model["base"], f104, reg, is_v2=True)
        flt = self._new_filter(model)
        cf_all = np.zeros((n, flt.feat_dim), dtype=np.float64)
        g_all = np.zeros(n, dtype=np.float64)
        for i in range(n):
            cf_all[i], g_all[i] = flt.step(z16[i], lat[i], int(reg[i]))
        out = p_st.copy()
        active = g_all > 1e-9
        if np.any(active):
            f_part = f104[active][:, _COMPACT_74D_V2_IDX] if prune else f104[active]
            x_in = np.hstack([f_part, cf_all[active]])
            p_ssm = model["_fast_ssm"].predict_batch(x_in)
            d_sq = p_ssm - p_st[active]
            hi_neg = (p_st[active] > float(cfg["guard2_hi_pst"])) & (d_sq < 0.0)
            base_cap = np.where(d_sq > 0.0, float(cfg["guard2_pos_cap"]), float(cfg["guard2_neg_cap"]))
            cap = np.where(hi_neg, float(cfg["guard2_hi_neg_cap"]), base_cap)
            scale = np.where(hi_neg, float(cfg["guard2_hi_scale"]), float(cfg["guard2_scale"]))
            excess = np.maximum(0.0, np.abs(d_sq) - cap)
            g_eff = g_all[active] / (1.0 + (excess / scale) ** 2)
            out[active] = g_eff * p_ssm + (1.0 - g_eff) * p_st[active]
        return out

    def save(self, directory: Path, model: dict) -> list[str]:
        clean = {k: v for k, v in model.items() if k not in ("_stream_filter", "_fast_ssm", "_ws", "_lite_compiled")}
        clean["base"] = {k: v for k, v in model["base"].items() if k != "_fast_h"}
        path = Path(directory) / self.model_files[0]
        with path.open("wb") as f:
            pickle.dump(ref_fam._strip_rng(clean), f)
        return [self.model_files[0]]

    def load(self, directory: Path) -> dict:
        path = Path(directory) / self.model_files[0]
        with path.open("rb") as f:
            mdl = pickle.load(f)
        mdl.pop("_stream_filter", None)
        return _compile_lite_model(ref_fam._strip_rng(mdl))

    def describe(self, model: dict) -> dict:
        return {
            "family": self.name,
            "task": model.get("task"),
            "feature_count": int(model.get("feature_count", -1)),
            "train_rows": model.get("train_rows"),
            "stateless": False,
            "fit_resets": model.get("fit_resets"),
            "params": model.get("params", {}),
        }


STAGE3_BACKENDS = (
    EngineP9StreamSsmLiteBackend(),
    EngineP9TrackBLiteBackend(),
)


def register(_registry=None):
    import aux_family

    return [aux_family.register(b) for b in STAGE3_BACKENDS]
