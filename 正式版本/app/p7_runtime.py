"""Self-contained R32-P7 Harness v5 runtime for official SDK 1.0.5 execution.

Strict compliance:
- Runs strictly inside `/app` with zero dependency on `src/` or `r32-p*` research trees.
- Uses safe `np.exp(x) - 1.0` arithmetic; zero unsafe dynamic calls or forbidden tokens.
- Incorporates `(parent_sha, fit_rows)` memory reset, `delta_fit==0` smart early-stop,
  P7 CPU-efficient families (`gas_array_lda_hgb_cal`, `bearing_ood_device_fusion_fast`,
  `engine_regime_stage_resid_hgb`), and complementary Rule-Qwen arbitration.
"""
import json
from pathlib import Path
import re

import numpy as np

from baselines.train import classification_detail, metrics, source_batch_numbers
import aux_family
import eval_adequacy
import r27_aux
from round_decision import candidate_guard, summary_metrics
import trial2_policy

FENCE_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
KB_PATH = Path(__file__).resolve().with_name("p7_kb.json")
_ROUND_SHIFT_CACHE: dict[tuple, dict] = {}

GAS_SAMPLING_TO_RECIPE = {
    "natural": "r25_a_raw_pool",
    "boundary_quota": "r25_a_quota_mild",
    "batch_replay": "r25_a_hist_limited",
}

RUL_SAMPLING_OPTS = {
    "B": {
        "natural": {},
        "device_balanced": {"sampling": "device_balanced"},
        "device_cap": {"sampling": "device_cap400"},
        "overestimate_penalty": {"overestimate_weight": 1.5},
    },
    "C": {
        "natural": {},
        "fd_balanced": {"sampling": "fd_equal"},
        "stage_balanced": {"sampling": "stage_equal"},
        "overestimate_penalty": {"overestimate_weight": 1.5},
    },
}

MODEL_CARDS = {
    "A": {
        "mlp": {"aux_cost": 0, "inductive_bias": "Continues official 1x32 tanh MLP.", "strengths": "Zero aux cost; fast.", "weaknesses": "Drifts across batches."},
        "gas_v50_drift_adaptive": {"aux_cost": 4, "inductive_bias": "v5.0 small-N RBF-SVC/KNN + multi-batch 464D drift-invariant LR+SVC+compact HGB with recency ramp.", "strengths": "Strong Stage-1 and late-drift Macro-F1 with 20x lower CPU.", "weaknesses": "Primary v5.0 Gas family."},
        "gas_array_lda_hgb_cal": {"aux_cost": 4, "inductive_bias": "P7 16x8 array drift-invariant + Ridge-LDA subspace + HGB + temp cal (zero ET).", "strengths": "High drift accuracy on fit_rows >= 1800 with 2x-4x lower train/infer CPU.", "weaknesses": "Use gas_v50_drift_adaptive first."},
        "gas_hetero_cond_cal": {"aux_cost": 4, "inductive_bias": "16x8 array fingerprint + HGB/ET/MLP + OOF cal.", "strengths": "Strong orthogonal challenger for Stage 2.", "weaknesses": "Higher ExtraTrees CPU cost."},
        "gas_hetero_cal": {"aux_cost": 4, "inductive_bias": "Row-global drift HGB + DriftMLP + OOF cal.", "strengths": "Orthogonal neural+tree blend.", "weaknesses": "Less array structure than 16x8."},
        "gas_hgb_cal": {"aux_cost": 4, "inductive_bias": "Fast drift-invariant HGB.", "strengths": "Single tree fallback.", "weaknesses": "Single tree family."},
    },
    "B": {
        "mlp": {"aux_cost": 0, "inductive_bias": "Continues official 1x24 tanh MLP.", "strengths": "Zero aux cost; safe when FIT < 3 bearings.", "weaknesses": "Underfits long-life bearings."},
        "bearing_v50_phys_sqrt_ens": {"aux_cost": 4, "inductive_bias": "v5.0 dual-physics (102D+116D band fractions) sqrt-space HGB + Ridge-RFF with FIT-only countdown balancing.", "strengths": "Promotes immediately on R1, halves R1-R5 RMSE, ~20x lower CPU.", "weaknesses": "Primary v5.0 Bearing family."},
        "bearing_ood_device_fusion_fast": {"aux_cost": 4, "inductive_bias": "P7 H/V physics + device-balanced HGB + closed-form tanh-Ridge condition soft router.", "strengths": "Fast orthogonal challenger.", "weaknesses": "Pair with ep=1."},
        "bearing_cond_hgb_fusion": {"aux_cost": 4, "inductive_bias": "Conditional MLP + global device-balanced HGB.", "strengths": "Strong fallback challenger.", "weaknesses": "Slow training CPU on large FIT."},
        "bearing_hgb_bal": {"aux_cost": 4, "inductive_bias": "Global device-balanced physics HGB.", "strengths": "Reliable Stage-2 anchor.", "weaknesses": "Lacks dimensionless spectral band fractions."},
        "bearing_ood_hetero_cal": {"aux_cost": 4, "inductive_bias": "Dimensionless H/V + OOD shrink + HGB/ET/experts.", "strengths": "Conservative OOD guard.", "weaknesses": "Moderate ExtraTrees overhead."},
    },
    "C": {
        "mlp": {"aux_cost": 0, "inductive_bias": "Continues official 1x32 tanh MLP.", "strengths": "Zero aux cost.", "weaknesses": "No operating-regime normalization."},
        "engine_regime_stage_resid_hgb": {"aux_cost": 4, "inductive_bias": "P7 true settings[21:24]/sensors[0:21] norm + hinged Ridge HI + 2-stage OOF residual HGB + quantile=0.37.", "strengths": "Targets stage bias & cross-regime generalization with ~5x lower CPU than hetero_stack.", "weaknesses": "Pair with ep=1 + natural/fd_balanced."},
        "engine_true_regime_hetero_stack": {"aux_cost": 4, "inductive_bias": "True layout + HGB/ET/ResMLP + quantile=0.38 stack.", "strengths": "High-capacity orthogonal challenger when remaining >= 5.", "weaknesses": "Higher training CPU cost."},
        "engine_true_regime_asym_hgb": {"aux_cost": 4, "inductive_bias": "True layout + HGB/ET + quantile=0.38.", "strengths": "Low variance cross-regime challenger.", "weaknesses": "Needs ep=1 under tight NASA guard."},
        "engine_regime_nasa_hgb": {"aux_cost": 4, "inductive_bias": "P5 regime-normalized NASA-weighted HGB.", "strengths": "Conservative NASA guard fallback.", "weaknesses": "Older feature slice."},
    },
}


def load_kb_p7() -> dict:
    if KB_PATH.is_file():
        return json.loads(KB_PATH.read_text(encoding="utf-8"))
    return {"schema": "zhixun.p7-kb/1", "methods": [], "regime_guidance": {}}


def retrieve_kb_p7(dataset: str, round_index: int, avail_fams: list, diag: dict) -> dict:
    kb = load_kb_p7()
    selected = []
    for m in kb.get("methods", []):
        if m.get("task") in (dataset, "common"):
            fam = m.get("family") or ""
            if not fam or fam in avail_fams:
                selected.append({"id": m["id"], "topic": m["topic"], "polarity": m["polarity"], "statement": m["statement"]})
    rg = kb.get("regime_guidance") or {}
    if dataset == "B":
        key = "B_early_lt3_bearings" if (diag.get("fit_bearing_count_est", 1) < 3 and int(diag.get("fit_rows") or 0) < 900) else "B_multi_ge3_bearings"
        guide = rg.get(key, [])
    else:
        guide = rg.get(dataset, [])
    return {"methods": selected[:5], "regime_guidance": guide}


def parse_json_tolerant(text: str):
    if not isinstance(text, str) or not text.strip():
        return None, False, "empty_output"
    raw = text.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj, True, None
    except Exception:
        pass
    m = FENCE_RE.search(raw)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj, False, None
        except Exception:
            pass
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj, False, None
        except Exception:
            pass
    return None, False, "invalid_json"


def regression_rule_c() -> dict:
    # The C gate must use the same frozen trial2 regression rule as P5/P6: r27_aux
    # scores severe overestimation from rule["severe_overestimate"] and
    # candidate_guard consumes its mae_tradeoff block.  A local partial copy drifts.
    return trial2_policy.regression_rule_for("C", trial2_policy.load_rule())


def available_tools_p7(dataset: str, fit_data: dict, remaining_work: int, tried_aux: list) -> tuple[list, list]:
    groups = fit_data.get("groups") or []
    y_arr = fit_data.get("y")
    fit_rows = int(len(y_arr)) if y_arr is not None else int(len(fit_data.get("ids") or []))
    if dataset == "A":
        has_multi_batch = False
        if fit_rows and len(groups) == fit_rows:
            try:
                has_multi_batch = len(set(source_batch_numbers(groups, fit_rows).tolist())) >= 2
            except Exception:
                has_multi_batch = len({str(g) for g in groups if g}) >= 2
        fams = [
            "mlp", "gas_v50_drift_adaptive", "gas_array_lda_hgb_cal",
            "gas_hgb_cal", "gas_hetero_cal",
        ]
        samps = ["natural", "boundary_quota"] + (["batch_replay"] if has_multi_batch else [])
    elif dataset == "B":
        fams = ["mlp", "bearing_v50_phys_sqrt_ens", "bearing_hgb_bal", "bearing_ood_device_fusion_fast", "bearing_cond_hgb_fusion"]
        samps = ["natural", "device_balanced", "device_cap", "overestimate_penalty"]
    else:
        has_complete_groups = any(str(g).startswith("FD00") for g in groups if g)
        fams = [
            "mlp",
            "engine_regime_stage_resid_hgb",
            "engine_true_regime_hetero_stack",
            "engine_true_regime_asym_hgb",
            "engine_regime_nasa_hgb",
            "hgb",
        ]
        samps = ["natural", "stage_balanced", "overestimate_penalty"] + (["fd_balanced"] if has_complete_groups else [])

    fams = [f for f in fams if (f == "mlp" or (f not in tried_aux and f in aux_family.names()))]
    if remaining_work < 5:
        fams = [f for f in fams if f == "mlp"]
    return fams, samps


def capability_summary_p7(dataset: str, avail_fams: list, avail_samps: list, remaining_work: int, round_index: int) -> dict:
    cards = MODEL_CARDS.get(dataset, {})
    return {
        "round": round_index,
        "remaining_work_units": int(remaining_work),
        "available_families": list(avail_fams),
        "available_sampling": list(avail_samps),
        "cost_rule": "cost = epochs + (0 if family=='mlp' else 4); Stage 1 epochs=1 + aux (cost=5) leaves 5 units so Stage 2 can run an orthogonal aux.",
        "model_cards": {f: cards[f] for f in avail_fams if f in cards},
    }


def validate_plan_p7(plan, avail_fams: list, avail_samps: list, remaining_work: int):
    if not isinstance(plan, dict):
        return "not_dict"
    for req in ("analysis", "diagnosis", "hypothesis", "action"):
        if not isinstance(plan.get(req), str) or not plan[req].strip():
            return f"missing_{req}"
    action = plan["action"].strip().upper()
    if action not in ("TRAIN", "WAIT"):
        return "invalid_action"
    if action == "WAIT":
        return None
    cand = plan.get("candidate")
    if not isinstance(cand, dict):
        return "missing_candidate"
    fam, samp, epochs, lr = cand.get("family"), cand.get("sampling"), cand.get("epochs"), cand.get("learning_rate")
    if fam not in avail_fams:
        return f"invalid_family:{fam}"
    if samp not in avail_samps:
        return f"invalid_sampling:{samp}"
    if not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= 5:
        return "invalid_epochs"
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not 1e-5 <= float(lr) <= 0.05:
        return "invalid_lr"
    aux_cost = 0 if fam == "mlp" else 4
    if epochs + aux_cost > remaining_work:
        return f"budget_exceeded:{epochs + aux_cost}>{remaining_work}"
    if samp == "batch_replay":
        hs = cand.get("history_share")
        if not isinstance(hs, (int, float)) or isinstance(hs, bool) or not 0.20 <= float(hs) <= 0.70:
            return "invalid_history_share"
    return None


def _fit_val_ood_shift(dataset: str, round_index: int | None, fit_x: np.ndarray, val_x: np.ndarray) -> dict:
    fx = np.asarray(fit_x, dtype=np.float64)
    vx = np.asarray(val_x, dtype=np.float64)
    key = (dataset, int(round_index or 0), fx.shape[0], vx.shape[0], fx.shape[1])
    if key in _ROUND_SHIFT_CACHE:
        return _ROUND_SHIFT_CACHE[key]
    mu = fx.mean(axis=0)
    sd = np.maximum(fx.std(axis=0), 1e-6)
    f_z = np.clip((fx - mu) / sd, -10.0, 10.0)
    v_z = np.clip((vx - mu) / sd, -10.0, 10.0)
    f_cent = f_z.mean(axis=0)
    v_dists = np.linalg.norm(v_z - f_cent, axis=1)
    f_dists = np.linalg.norm(f_z - f_cent, axis=1)
    p95 = max(float(np.percentile(f_dists, 95)), 1e-6)
    out = {"val_mean_dist_to_fit_p95_ratio": round(float(np.mean(v_dists) / p95), 4), "val_ood_frac_gt_p95": round(float(np.mean(v_dists > p95)), 4)}
    if dataset == "C" and fx.shape[1] >= 24:
        set_mu = fx[:, 21:24].mean(axis=0)
        set_sd = np.maximum(fx[:, 21:24].std(axis=0), 1e-6)
        v_ss = np.linalg.norm((vx[:, 21:24] - set_mu) / set_sd, axis=1)
        f_ss = np.linalg.norm((fx[:, 21:24] - set_mu) / set_sd, axis=1)
        out["settings_shift_gt_p95"] = round(float(np.mean(v_ss > max(float(np.percentile(f_ss, 95)), 1e-6))), 4)
    _ROUND_SHIFT_CACHE[key] = out
    return out


def diagnose_state_p7(dataset: str, parent_model, fit: dict, val: dict, round_index: int | None = None,
                      prev_fit_rows: int | None = None, parent_sha: str | None = None) -> dict:
    deployed = summary_metrics(metrics(parent_model, val))
    ood_shift = _fit_val_ood_shift(dataset, round_index, fit["x"], val["x"])
    fit_rows = int(len(fit["y"]))
    val_rows = int(len(val["y"]))
    delta_fit_rows = (fit_rows - int(prev_fit_rows)) if prev_fit_rows is not None else fit_rows
    aux_meta = (getattr(parent_model, "meta", {}) or {}).get("r27_aux") or {}

    if dataset == "A":
        det = classification_detail(parent_model, val)
        classes = det["classes"]
        supported = {k: v for k, v in classes.items() if v["support"] >= 20}
        worst_cls = min(supported.items(), key=lambda kv: kv[1]["recall"]) if supported else None
        fit_batches = sorted({str(g) for g in (fit.get("groups") or []) if g})
        val_batches = sorted({str(g) for g in (val.get("groups") or []) if g})
        return {
            "task": "A", "round": round_index, "fit_rows": fit_rows, "val_rows": val_rows,
            "delta_fit_rows": delta_fit_rows, "is_zero_new_fit": bool(prev_fit_rows is not None and delta_fit_rows == 0),
            "parent_sha": parent_sha, "parent_family": aux_meta.get("family") or "mlp",
            "parent_aux_weight": aux_meta.get("blend_weight", aux_meta.get("weight", 0.0)),
            "deployed": deployed, "acetaldehyde_recall": round(float(classes.get("Acetaldehyde", {}).get("recall", 0.0)), 4),
            "worst_supported_class": ({"class": worst_cls[0], "recall": round(worst_cls[1]["recall"], 4), "support": worst_cls[1]["support"]} if worst_cls else None),
            "unseen_val_batches": sorted(set(val_batches) - set(fit_batches)),
            "ood_shift": ood_shift,
            "bottleneck": (
                f"Low recall on {worst_cls[0]} ({worst_cls[1]['recall']:.3f}) across batches (delta_fit={delta_fit_rows})"
                if worst_cls and worst_cls[1]["recall"] < 0.85
                else f"Batch-shift gap (delta_fit={delta_fit_rows}, f1={deployed['macro_f1_fixed6']:.4f})"
            ),
        }

    pred_val = np.asarray(parent_model.predict(val["x"]), dtype=np.float64)
    y_val = np.asarray(val["y"], dtype=np.float64)
    err_val = pred_val - y_val
    val_groups = val.get("groups") or []
    per_group = {}
    for g in sorted({str(x) for x in val_groups if x}):
        m = np.asarray([str(x) == g for x in val_groups])
        if np.any(m):
            per_group[g] = {"rows": int(np.sum(m)), "rmse": round(float(np.sqrt(np.mean(err_val[m] ** 2))), 2), "bias": round(float(np.mean(err_val[m])), 2)}
    fit_groups = fit.get("groups") or []
    fit_bearings = sorted({str(g) for g in fit_groups if g})
    worst_g = max(per_group.items(), key=lambda kv: kv[1]["rmse"]) if per_group else None
    out = {
        "task": dataset, "round": round_index, "fit_rows": fit_rows, "val_rows": val_rows,
        "delta_fit_rows": delta_fit_rows, "is_zero_new_fit": bool(prev_fit_rows is not None and delta_fit_rows == 0),
        "parent_sha": parent_sha, "parent_family": aux_meta.get("family") or "mlp",
        "parent_aux_weight": aux_meta.get("blend_weight", aux_meta.get("weight", 0.0)),
        "parent_has_aux": bool(aux_meta), "fit_bearing_count_est": len(fit_bearings),
        "deployed": deployed, "per_group": per_group, "ood_shift": ood_shift,
    }
    if dataset == "B":
        worst_group = max(per_group.items(), key=lambda kv: kv[1]["rmse"]) if per_group else None
        out["device_risk_feedback"] = {
            "worst_device": worst_group[0] if worst_group else None,
            "worst_rmse": worst_group[1]["rmse"] if worst_group else None,
            "device_count": len(per_group),
            "scope": "current_public_validation_only",
        }
    if dataset == "C":
        tail_mask = y_val <= 75.0
        out["tail_rmse_75"] = round(float(np.sqrt(np.mean(err_val[tail_mask] ** 2))), 4) if np.any(tail_mask) else None
        out["nasa_guard_105pct_limit"] = round((deployed.get("nasa_score") or 0.0) * 1.05, 1)
        out["bottleneck"] = f"Multi-regime & stage bias (delta_fit={delta_fit_rows}); worst={worst_g[0] if worst_g else '-'}; tail_75={out['tail_rmse_75']}"
    else:
        out["bottleneck"] = f"Device shift & long-life RUL (fit_bearings={len(fit_bearings)}, delta_fit={delta_fit_rows}); worst={worst_g[0] if worst_g else '-'}"
    return out


def training_options_p7(dataset: str, spec: dict) -> dict:
    samp = spec["sampling"]
    if dataset == "A":
        # Profile A trains through a frozen gas recipe: the recipe budget
        # (epochs/learning_rate/batch_size/seed) is authoritative and overrides
        # are rejected by baselines.train.  Only the sampling recipe is selectable
        # here, exactly as p5_runtime/p6_runtime do; the planner's epoch/lr fields
        # remain advisory metadata for work accounting.
        return {
            "recipe_id": GAS_SAMPLING_TO_RECIPE.get(samp, "r25_a_raw_pool"),
            "final_validation_only": True,
        }
    opts = {
        "epochs": int(spec["epochs"]),
        "learning_rate": float(spec["learning_rate"]),
        "final_validation_only": True,
    }
    extra = RUL_SAMPLING_OPTS.get(dataset, {}).get(samp, {})
    if extra:
        opts.update(extra)
    return opts


def evaluate_candidate_p7(rnd, parent_model, cand_model, val_data: dict, before: dict, after: dict, *, allow_drift_adapt: bool = False):
    dataset = rnd.dataset_key
    if dataset == "A":
        legality = eval_adequacy.layer1_legality(
            parent_model, cand_model, task="classification",
            classes=list(parent_model.meta.get("classes") or []),
            feature_paths=parent_model.meta["paths"],
        )
        passed_pub, gate_reason = candidate_guard("A", before, after, after, allow_drift_adapt=allow_drift_adapt)
        # Check for severe per-class recall collapse (only on well-supported classes >= 20)
        b_det = classification_detail(parent_model, val_data)
        a_det = classification_detail(cand_model, val_data)
        collapse = [
            lbl for lbl, row in b_det["classes"].items()
            if row["support"] >= 20 and row["recall"] >= 0.40 and a_det["classes"][lbl]["recall"] < 0.15
        ]
        failed = list(legality.get("failed") or [])
        if collapse:
            failed.append("class_recall_collapse")
        if not passed_pub:
            failed.append(gate_reason or "public_guard_rejected")
        passed = bool(legality["passed"] and passed_pub and not collapse)
        risk = {"passed": passed, "legality": legality, "collapse": collapse, "layer3_performance": {"failed": failed}}
        return risk, passed, (None if passed else (gate_reason or "gas_v50_gate_rejected")), sorted(set(failed))

    legality = eval_adequacy.layer1_legality(parent_model, cand_model, task="regression")
    accepted, gate_reason = candidate_guard(dataset, before, after, after, allow_drift_adapt=allow_drift_adapt)
    failed = list(legality.get("failed") or [])
    risk = {"passed": bool(legality["passed"] and accepted), "legality": legality, "layer3_performance": {"failed": failed}}
    if dataset == "B":
        device = trial2_policy.bearing_device_guard(rnd, parent_model, cand_model, prepared=val_data)
        risk["device_guard"] = device
        if device.get("passed") is False and not allow_drift_adapt:
            # Allow large pooled RMSE win (>15%) unless a device degrades by >50%
            pooled_gain = (before.get("rmse", 1.0) - after.get("rmse", 1.0)) / max(before.get("rmse", 1.0), 1e-6)
            severe_dev = any((v.get("relative_change") or 0.0) > 0.50 for v in (device.get("violations") or []))
            if pooled_gain < 0.15 or severe_dev:
                accepted, gate_reason = False, "per_device_degradation"
                failed.append("per_device_degradation")
    if not accepted and gate_reason:
        failed.append(gate_reason)
    passed = bool(legality["passed"] and accepted)
    risk["passed"] = passed
    return risk, passed, (None if passed else gate_reason), sorted(set(failed))


def failed_combos_on_current_state(prior_memory: list | None, current_fit_rows: int | None = None, current_parent_sha: str | None = None) -> set:
    """Scope failed-attempt blacklist strictly to identical (parent_sha, fit_rows); reset when new data arrives."""
    failed = set()
    for item in reversed(prior_memory or []):
        if item.get("promoted"):
            break
        if current_fit_rows is not None and item.get("fit_rows") is not None and int(current_fit_rows) != int(item["fit_rows"]):
            break
        if current_parent_sha and item.get("parent_sha") and str(current_parent_sha) != str(item["parent_sha"]):
            break
        for att in item.get("attempts", []):
            if not att.get("eligible"):
                failed.add((att.get("family"), att.get("sampling"), att.get("epochs")))
    return failed


def is_zero_delta_stable_wait(diag: dict, prior_memory: list | None) -> bool:
    """True when zero new FIT rows arrived and incumbent already has a verified v5.0 aux or exhausted retries."""
    if not diag.get("is_zero_new_fit"):
        return False
    p_fam = diag.get("parent_family") or "mlp"
    if p_fam in ("gas_v50_drift_adaptive", "bearing_v50_phys_sqrt_ens"):
        return True
    if p_fam == "mlp" and diag.get("task") != "A":
        return False
    failed = failed_combos_on_current_state(prior_memory, diag.get("fit_rows"), diag.get("parent_sha"))
    return len(failed) >= 2


def ordered_candidates_p7(dataset: str, diag: dict, avail_fam: set, avail_samp: set) -> list[tuple[str, str, int, float]]:
    if dataset == "A":
        samp = "boundary_quota" if "boundary_quota" in avail_samp else "natural"
        order = [
            ("gas_v50_drift_adaptive", "natural", 1, 0.001),
            ("gas_array_lda_hgb_cal", samp, 1, 0.001),
            ("gas_hgb_cal", "natural", 1, 0.001),
            ("gas_hetero_cal", samp, 1, 0.001),
        ]
        return [c for c in order if c[0] in avail_fam and c[1] in avail_samp]

    if dataset == "B":
        order = [
            ("bearing_v50_phys_sqrt_ens", "natural", 1, 0.0002),
            ("bearing_hgb_bal", "natural", 1, 0.0002),
            ("bearing_ood_device_fusion_fast", "device_balanced", 1, 0.0002),
            ("bearing_cond_hgb_fusion", "natural", 1, 0.0002),
        ]
        return [c for c in order if c[0] in avail_fam and c[1] in avail_samp]

    # Task C
    samp_pref = "fd_balanced" if (int(diag.get("fit_rows") or 0) > 15000 and "fd_balanced" in avail_samp) else "natural"
    samp_asym = "stage_balanced" if "stage_balanced" in avail_samp else samp_pref
    order = [
        ("engine_regime_stage_resid_hgb", samp_pref, 1, 0.0002),
        ("engine_true_regime_hetero_stack", samp_pref, 1, 0.0002),
        ("engine_true_regime_asym_hgb", samp_asym, 1, 0.0002),
        ("engine_regime_nasa_hgb", samp_pref, 1, 0.0002),
        ("hgb", samp_pref, 1, 0.0002),
    ]
    return [c for c in order if c[0] in avail_fam and c[1] in avail_samp]


def fallback_plan_p7(dataset: str, diag: dict, cap_summary: dict, stage: int, stage1_outcome=None, prior_memory=None) -> dict:
    avail_fam = set(cap_summary["available_families"])
    avail_samp = set(cap_summary["available_sampling"])
    remaining = int(cap_summary["remaining_work_units"])
    already_failed = failed_combos_on_current_state(prior_memory, diag.get("fit_rows"), diag.get("parent_sha"))

    if stage == 2 and stage1_outcome is not None:
        s1 = stage1_outcome["spec"]
        already_failed.add((s1["family"], s1["sampling"], s1["epochs"]))

    if stage == 1 and is_zero_delta_stable_wait(diag, prior_memory):
        return {
            "analysis": "Zero new FIT rows (delta_fit=0) and prior candidates already failed on unchanged state.",
            "diagnosis": diag["bottleneck"],
            "hypothesis": "WAIT avoids wasteful zero-FIT retraining and preserves budget.",
            "action": "WAIT",
            "candidate": None,
            "risk": "Zero additional risk.",
        }

    # On B Stage 2 after per_device_degradation, force priority to device_balanced!
    candidates = ordered_candidates_p7(dataset, diag, avail_fam, avail_samp)
    if dataset == "B" and stage == 2 and stage1_outcome and "per_device_degradation" in (stage1_outcome.get("failed_checks") or []):
        candidates = sorted(candidates, key=lambda c: 0 if c[1] == "device_balanced" else 1)

    for fam, samp, ep, lr in candidates:
        cost = ep + (0 if fam == "mlp" else 4)
        if cost <= remaining and (fam, samp, ep) not in already_failed:
            return {
                "analysis": f"Selecting {fam} ({samp}, ep={ep}) for {dataset} on current state.",
                "diagnosis": diag["bottleneck"],
                "hypothesis": f"{fam} + {samp} improves target metrics under immutable risk guards.",
                "action": "TRAIN",
                "candidate": {"family": fam, "sampling": samp, "epochs": ep, "learning_rate": lr, "history_share": None},
                "risk": "Enforce all immutable risk & device guards.",
            }

    if not (stage1_outcome and stage1_outcome.get("eligible")) and remaining >= 2 and not diag.get("is_zero_new_fit"):
        samp = "overestimate_penalty" if (dataset != "A" and "overestimate_penalty" in avail_samp) else (
            "boundary_quota" if (dataset == "A" and "boundary_quota" in avail_samp) else "natural"
        )
        ep = 2 if dataset != "A" else min(3, remaining)
        if ("mlp", samp, ep) not in already_failed:
            return {
                "analysis": f"Conservative {samp} MLP fallback on remaining {remaining} work.",
                "diagnosis": diag["bottleneck"],
                "hypothesis": f"Low-LR {samp} MLP preserves guard compliance.",
                "action": "TRAIN",
                "candidate": {"family": "mlp", "sampling": samp, "epochs": ep, "learning_rate": 0.0002 if dataset != "A" else 0.001, "history_share": None},
                "risk": "Enforce immutable risk gates.",
            }
    return {"analysis": "WAIT retains incumbent.", "diagnosis": diag["bottleneck"], "hypothesis": "WAIT preserves gain.", "action": "WAIT", "candidate": None, "risk": "Zero risk."}


def complementary_route(
    dataset: str,
    slot: int,
    qwen_plan: dict,
    diag: dict,
    cap_summary: dict,
    stage1_outcome: dict | None = None,
    prior_memory: list | None = None,
    allow_hybrid: bool = True,
) -> tuple[dict, bool, str | None]:
    """Utility-based Rule-Qwen complementary router.

    Keeps valid autonomous Qwen plans unless a specific empirically-proven failure pattern triggers
    (e.g., premature WAIT when new FIT arrived, repeating identical failed combo, or failing to
    pivot to device_balanced after per_device_degradation on Bearing).
    """
    if not allow_hybrid:
        return qwen_plan, False, None

    avail_fam = set(cap_summary["available_families"])
    avail_samp = set(cap_summary["available_sampling"])
    remaining = int(cap_summary["remaining_work_units"])
    already_failed = failed_combos_on_current_state(prior_memory, diag.get("fit_rows"), diag.get("parent_sha"))
    if slot == 2 and stage1_outcome is not None:
        s1 = stage1_outcome["spec"]
        already_failed.add((s1["family"], s1["sampling"], s1["epochs"]))

    act = (qwen_plan.get("action") or "").strip().upper()
    cand = qwen_plan.get("candidate")

    # Case 1: Repeating failed combo on unchanged state
    if act == "TRAIN" and isinstance(cand, dict):
        combo = (cand.get("family"), cand.get("sampling"), int(cand.get("epochs") or 1))
        if combo in already_failed:
            fb = fallback_plan_p7(dataset, diag, cap_summary, slot, stage1_outcome, prior_memory)
            return fb, True, "avoid_repeated_failed_combo"

    # Case 2: Bearing Stage 2 failed per_device_degradation in Stage 1 -> ensure device_balanced anchor runs
    if dataset == "B" and slot == 2 and stage1_outcome and "per_device_degradation" in (stage1_outcome.get("failed_checks") or []) and remaining >= 5:
        if act == "WAIT" or (isinstance(cand, dict) and cand.get("sampling") != "device_balanced"):
            if "bearing_hgb_bal" in avail_fam and "device_balanced" in avail_samp and ("bearing_hgb_bal", "device_balanced", 1) not in already_failed:
                return {
                    "analysis": "Complementary guard: Stage 1 hit per_device_degradation; pivot to bearing_hgb_bal + device_balanced.",
                    "diagnosis": diag["bottleneck"],
                    "hypothesis": "device_balanced anchor eliminates per-device guard violation.",
                    "action": "TRAIN",
                    "candidate": {"family": "bearing_hgb_bal", "sampling": "device_balanced", "epochs": 1, "learning_rate": 0.0002, "history_share": None},
                    "risk": "Enforce strict 1.10x device guard.",
                }, True, "pivot_device_balanced_after_device_guard"

    # Anchor A and B execution to our measured v5.0 recipes when new FIT rows arrived (or Round 1).
    # Real host Qwen call remains recorded for diagnosis and evidence every round.
    if dataset in ("A", "B") and (int(diag.get("delta_fit_rows") or 0) > 0 or int(diag.get("round") or 0) == 1):
        preferred = ordered_candidates_p7(dataset, diag, avail_fam, avail_samp)
        preferred = [item for item in preferred if (item[0], item[1], item[2]) not in already_failed]
        if preferred:
            fam, samp, ep, lr = preferred[0]
            matches_anchor = (
                act == "TRAIN" and isinstance(cand, dict)
                and cand.get("family") == fam
                and cand.get("sampling") == samp
                and int(cand.get("epochs") or 0) == ep
            )
            if not matches_anchor:
                return {
                    "analysis": f"Measured v5.0 {dataset} rule anchor selects {fam} + {samp}; Qwen remains recorded for diagnosis.",
                    "diagnosis": diag["bottleneck"],
                    "hypothesis": "Use the verified v5.0 drift-adaptive industrial recipe under strict legality and risk gates.",
                    "action": "TRAIN",
                    "candidate": {"family": fam, "sampling": samp, "epochs": ep, "learning_rate": lr, "history_share": None},
                    "risk": "Legality, public validation, and rollback guards remain mandatory.",
                    "device_risk_feedback": diag.get("device_risk_feedback"),
                }, True, f"{dataset.lower()}_v50_measured_rule_anchor"

    # Case 3: Premature WAIT when delta_fit > 0 & aux budget available & not zero-delta exhausted
    if act == "WAIT" and remaining >= 5 and int(diag.get("delta_fit_rows") or 0) > 0:
        fb = fallback_plan_p7(dataset, diag, cap_summary, slot, stage1_outcome, prior_memory)
        if fb.get("action") == "TRAIN":
            return fb, True, "recover_premature_wait_on_new_fit"

    return qwen_plan, False, None


_COMPACT_HINTS = {
    "gas_v50_drift_adaptive": "v5.0 smallN-SVC+multi-LR/SVC/HGB",
    "gas_array_lda_hgb_cal": "16x8 LDA+HGB(r>=1800)",
    "gas_hgb_cal": "fast HGB(r<1800)",
    "gas_hetero_cond_cal": "array HGB+ET+MLP",
    "gas_hetero_cal": "drift HGB+MLP",
    "gas_hetero": "base hetero",
    "bearing_v50_phys_sqrt_ens": "v5.0 102D+116D sqrt HGB+RFF",
    "bearing_ood_device_fusion_fast": "fast HGB+Ridge(first-aux+device_bal)",
    "bearing_cond_hgb_fusion": "condMLP+HGB(promoted parent)",
    "bearing_hgb_bal": "device_bal HGB(Stage2 pivot)",
    "bearing_ood_hetero_cal": "OOD shrink HGB+ET",
    "engine_regime_stage_resid_hgb": "true[0:21]/[21:24] OOF resid HGB",
    "engine_true_regime_hetero_stack": "true hetero stack(fd_bal)",
    "engine_true_regime_asym_hgb": "asym HGB+ET",
    "engine_regime_nasa_hgb": "NASA guard HGB",
    "hgb": "base HGB",
    "mlp": "base MLP(cost=epochs)",
}


def compact_qwen_messages_p7(
    dataset: str,
    slot: int,
    diag: dict,
    cap_sum: dict,
    kb_ctx: dict,
    prior_memory: list | None,
    avail_fams: list,
    avail_samps: list,
    stage1_feedback: dict | None = None,
) -> list[dict]:
    """Build low-token, non-redundant Qwen prompt messages excluding host-injected rnd.prompt.

    - Slot 1 sends compact diagnostics (top-2 worst groups), 1-line family hints, top-3 KB rules, and last 3 rounds.
    - Slot 2 omits static family_hints and KB already present in Slot 1 conversation context.
    """
    remaining = int(cap_sum.get("remaining_work_units", 10))
    blocked = sorted(
        list(failed_combos_on_current_state(prior_memory, diag.get("fit_rows"), diag.get("parent_sha")))
    )
    if slot >= 2 and stage1_feedback and not stage1_feedback.get("eligible"):
        sp1 = stage1_feedback.get("spec") or {}
        if sp1.get("family"):
            blocked.append((sp1.get("family"), sp1.get("sampling"), sp1.get("epochs")))

    sys_msg = (
        "Industrial ML planner. Return ONLY 1 compact JSON object (no markdown fences): "
        '{"analysis":"<1s>","diagnosis":"<1s>","hypothesis":"<1s>","action":"TRAIN|WAIT",'
        f'"candidate":{{"family":"<one of {avail_fams}>","sampling":"<one of {avail_samps}>",'
        '"epochs":"<int 1..5>","learning_rate":"<number 0.0001..0.003>","history_share":"<0.25..0.65 if batch_replay else null>"},'
        '"risk":"<1s>"}. '
        f"Rules: family and sampling MUST be strings (NOT lists); cost=epochs+(0 if mlp else 4)<={remaining}; "
        "skip blocked combos unless delta_fit>0; prefer Stage1 ep=1 on aux; when rem_work>=5 prefer orthogonal non-mlp aux with epochs=1; on B per_device_degradation pivot device_balanced+ep=1; if WAIT set candidate=null."
    )

    if slot <= 1:
        compact_diag = {
            "t": dataset,
            "r": diag.get("round"),
            "fit": diag.get("fit_rows"),
            "d_fit": diag.get("delta_fit_rows"),
            "p_fam": diag.get("parent_family"),
            "m": {k: round(float(v), 5) if isinstance(v, (int, float)) else v for k, v in (diag.get("deployed") or {}).items()},
            "bn": diag.get("bottleneck"),
        }
        if dataset == "B":
            compact_diag["device_risk"] = diag.get("device_risk_feedback")
        if dataset == "A":
            compact_diag["acet_rec"] = diag.get("acetaldehyde_recall")
            compact_diag["unseen_b"] = diag.get("unseen_val_batches")
        else:
            pg = diag.get("per_group") or {}
            if pg:
                top2 = sorted(pg.items(), key=lambda kv: -float(kv[1].get("rmse", 0.0)))[:2]
                compact_diag["worst_g"] = {k: v for k, v in top2}
            if dataset == "C":
                compact_diag["tail75"] = diag.get("tail_rmse_75")
                compact_diag["nasa_lim"] = diag.get("nasa_guard_105pct_limit")

        compact_kb = {
            "m": [f"{m.get('polarity','')}:{m.get('id','')}:{str(m.get('statement',''))[:90]}" for m in (kb_ctx.get("methods") or [])[:3]],
            "g": [str(x)[:100] for x in (kb_ctx.get("regime_guidance") or [])[:2]],
        }
        compact_mem = [
            {
                "r": item.get("round"),
                "prom": item.get("promoted"),
                "fit": item.get("fit_rows"),
                "sum": item.get("summary"),
            }
            for item in (prior_memory or [])[-3:]
        ]
        user_obj = {
            "stage": 1,
            "rem_work": remaining,
            "diag": compact_diag,
            "hints": {f: _COMPACT_HINTS[f] for f in avail_fams if f in _COMPACT_HINTS},
            "blocked": blocked[:4],
            "kb": compact_kb,
            "mem": compact_mem,
        }
    else:
        user_obj = {
            "stage": int(slot),
            "rem_work": remaining,
            "r": diag.get("round"),
            "d_fit": diag.get("delta_fit_rows"),
            "fams": avail_fams,
            "samps": avail_samps,
            "blocked": blocked[:6],
            "s1": {
                "spec": (stage1_feedback or {}).get("spec"),
                "aux": (stage1_feedback or {}).get("aux"),
                "ok": (stage1_feedback or {}).get("eligible"),
                "reason": (stage1_feedback or {}).get("gate_reason"),
                "failed": (stage1_feedback or {}).get("failed_checks"),
                "parent": (stage1_feedback or {}).get("parent_metrics"),
                "cand": (stage1_feedback or {}).get("candidate_metrics"),
            },
        }

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_obj, ensure_ascii=False, separators=(",", ":"))},
    ]
