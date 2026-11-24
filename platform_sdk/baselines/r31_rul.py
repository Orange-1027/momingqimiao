"""RUL capability, diagnostics, training options and the existing task risk gates."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

import aux_family
import eval_adequacy
import r27_aux
import trial2_policy
from round_decision import candidate_guard

FAMILY = {"B": "mlp_sqrt_ens3", "C": "hgb"}
GROUP = {"B": "bearing", "C": "source_subset"}
UNITS = {"B": "minutes", "C": "cycles"}
BOUNDS = {"B": 8000, "C": 220000}
TRAIN_SCOPE = "authorized_cumulative_fit"
UNCENSORED_SCOPE = "authorized_uncensored_fit"
GAIN = "expected_rmse_reduction"
CONDITIONS = {"1": "35Hz12kN", "2": "37.5Hz11kN", "3": "40Hz10kN"}
SAMPLING = {
    "B": {"natural": {}, "device_balanced": {"sampling": "device_balanced"},
          "device_cap": {"sampling": "device_cap400"}, "overestimate_penalty": {"overestimate_weight": 1.5}},
    "C": {"natural": {}, "fd_balanced": {"sampling": "fd_equal"},
          "stage_balanced": {"sampling": "stage_equal"}, "overestimate_penalty": {"overestimate_weight": 1.5}},
}


def registry(dataset):
    family = FAMILY[dataset]
    available = family in r27_aux.families() and (family != "hgb" or aux_family.sklearn_hgb_available())
    return {"production": ["mlp", family],
            "planner": {"mlp": {"migration": "continue_checkpoint_and_adam", "aux_cost": 0},
                        **({family: {"migration": "continue_mlp_and_fit_compatible_auxiliary", "aux_cost": 4}}
                           if available else {})},
            "unavailable": {} if available else {family: "backend unavailable"}}


def planning(dataset, fit, meta, valid, reasons):
    profile = json.loads((Path(__file__).with_name("configs") / f"{dataset}.json").read_bytes())
    for key in ("hidden", "seed", "batch_size", "task", "classes"):
        if profile[key] != meta.get(key):
            reasons["all"] = "parent training contract mismatch"
    if (meta.get("profile") != dataset or fit["paths"] != meta["paths"] or valid["paths"] != meta["paths"]
            or dataset == "B" and meta.get("target_unit") != "minutes"):
        reasons["all"] = "parent profile, units or input contract mismatch"
    groups = fit["groups"]
    if not groups or None in groups:
        for scheme in ("device_balanced", "device_cap", "fd_balanced"):
            if scheme in SAMPLING[dataset]:
                reasons[scheme] = "verified FIT groups required on every row"
    scopes = [TRAIN_SCOPE]
    if dataset == "C" and set(fit["splits"]) == {"train", "test"}:
        scopes.append(UNCENSORED_SCOPE)
    return {"metric": "rmse", "unit": UNITS[dataset], "gain_field": GAIN, "gain_range": [-1000000, 1000000],
            "sampling": SAMPLING[dataset], "fit_scopes": scopes,
            "aux_fit": "selected FIT scope, no MLP-specific resampling applied to the auxiliary backend",
            "target": "minimize RMSE versus the full in-service predictor; report signed prediction minus true RUL",
            "sequence_contract": "one prediction record per call; temporal history, new features and architecture replacement unavailable"}


def group_names(dataset, data):
    return [row.get(GROUP[dataset]) for row in data["meta"]]


def condition(bearing):
    match = re.fullmatch(r"(?i)bearing([123])_[1-5]", str(bearing))
    return CONDITIONS.get(match[1]) if match else None


def composition(dataset, data):
    labels = group_names(dataset, data)
    assessment = {"rows": len(labels), "projection_sha256": data["sha256"],
                  "known_groups": dict(sorted(Counter(x for x in labels if x).items())),
                  "missing_group_rows": sum(x is None for x in labels)}
    if dataset == "B":
        assessment["known_conditions"] = dict(sorted(Counter(x for d in labels if (x := condition(d))).items()))
    else:
        assessment["fd_coverage"] = {fd: labels.count(fd) for fd in ("FD001", "FD002", "FD003", "FD004")}
        assessment["authorized_label_sources"] = dict(sorted(Counter(x for x in data["splits"] if x).items()))
    return assessment


def _errors(expected, predicted, mask, rule):
    error = predicted[mask] - expected[mask]
    if not len(error):
        return {"rows": 0}
    severe = np.maximum(rule["abs"], rule["rel"] * np.abs(expected[mask]))
    return {"rows": len(error), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))), "signed_bias": float(np.mean(error)),
            "overestimate_rate": float(np.mean(error > 0)), "underestimate_rate": float(np.mean(error < 0)),
            "severe_overestimate_rate": float(np.mean(error > severe))}


def diagnostics(dataset, model, fit, validation):
    expected = validation["y"]
    predicted = model.predict(validation["x"])
    settings = trial2_policy.regression_rule_for(dataset, trial2_policy.load_rule())
    over = settings["severe_overestimate"]
    keys = group_names(dataset, validation)
    masks = np.asarray(keys, dtype=object)
    strata = {name: _errors(expected, predicted, masks == name, over) for name in sorted(set(keys) - {None})}
    low, high = eval_adequacy.regression_stage_edges(expected)
    stages = {name: _errors(expected, predicted, mask, over) for name, mask in
              (("early_long", expected > high), ("middle", (expected > low) & (expected <= high)),
               ("late_short", expected <= low))}
    current = composition(dataset, validation)
    training = composition(dataset, fit)
    result = {"fit_coverage": training, "validation_coverage": current, "per_group": strata,
              "life_stages": stages, "stage_rul_edges": [float(low), float(high)],
              "overall": _errors(expected, predicted, np.ones(len(expected), dtype=bool), over),
              "validation_groups_absent_from_fit": sorted(set(current["known_groups"]) - set(training["known_groups"])),
              "ood_meaning": "observed coverage difference, not proof of deployment-domain drift"}
    if dataset == "B":
        regimes = np.asarray([condition(key) for key in keys], dtype=object)
        result["per_condition"] = {name: _errors(expected, predicted, regimes == name, over)
                                   for name in sorted(set(regimes) - {None})}
        result["validation_conditions_absent_from_fit"] = sorted(
            set(current["known_conditions"]) - set(training["known_conditions"]))
        result["long_life_over_300_minutes"] = _errors(expected, predicted, expected > 300, over)
    return result


def selected_fit(fit, scope):
    if scope == TRAIN_SCOPE:
        return fit
    positions = np.flatnonzero(np.asarray(fit["splits"]) == "train")
    if not len(positions):
        raise ValueError("no verified uncensored FIT")
    return {**fit, **{key: fit[key][positions] for key in ("x", "y")},
            **{key: [fit[key][i] for i in positions] for key in ("ids", "groups", "splits", "meta")}}


def training_options(dataset, spec):
    return {"epochs": spec["epochs"], "learning_rate": spec["learning_rate"], "final_validation_only": True,
            **SAMPLING[dataset][spec["sampling"]]}


def regression_rule(dataset):
    return trial2_policy.regression_rule_for(dataset, trial2_policy.load_rule()) if dataset == "C" else None


def assess(rnd, parent, candidate, validation, before, after):
    risk = trial2_policy.regression_risk(rnd, parent, candidate, prepared=validation)
    rule = regression_rule(rnd.dataset_key) or {}
    accepted, reason = candidate_guard(rnd.dataset_key, before, after, after,
                                       mae_tradeoff=rule.get("mae_tradeoff"))
    if rnd.dataset_key == "B":
        device = trial2_policy.bearing_device_guard(rnd, parent, candidate, prepared=validation)
        risk["device_guard"] = device
        if device["passed"] is False:
            accepted, reason = False, "per_device_degradation"
    return risk, accepted and risk["passed"], reason


def compact_risk(risk):
    performance = risk.get("layer3_performance") or {}
    statistics = performance.get("statistics") or {}
    checks = list(performance.get("failed") or [])
    device = risk.get("device_guard") or {}
    if device.get("passed") is False:
        checks.append("per_device_degradation")
    return {"failed_checks": sorted(set(checks)), "groups": performance.get("strata", {}),
            "life_stages": performance.get("stages", {}), "device_guard": device,
            "paired_delta_interval": (statistics.get("bootstrap") or {}).get("delta_rmse"),
            "candidate": performance.get("candidate", {}), "parent": performance.get("parent", {})}


def opportunity(cap, evidence, first, remaining, alternative):
    first_gain = first.get("gain")
    rmse = evidence["incumbent"]["deployed"]["rmse"]
    groups = (evidence["incumbent"].get("rul") or {}).get("validation_coverage", {})
    measurable = sum(n >= 100 for n in groups.get("known_groups", {}).values()) >= 2
    remaining_ok = remaining >= alternative["estimated_work_units"] > 0
    low_realized_gain = first_gain is not None and 0 < first_gain < .003 * rmse
    risk_blocked_gain = (first_gain is not None and first_gain > 0 and not first.get("eligible_locally"))
    return {"first_rmse_reduction": first_gain, "first_eligible": first.get("eligible_locally", False),
            "first_industrial_cpu_seconds": first.get("cpu_seconds"), "remaining_work": remaining,
            "distinct_rule_alternative": alternative["candidates"][0],
            "supported_groups": measurable, "small_positive_gain": low_realized_gain,
            "positive_but_risk_rejected": risk_blocked_gain,
            "protected": bool(measurable and remaining_ok and (low_realized_gain or risk_blocked_gain)),
            "alternative_evidence": "legal bounded mechanism; its outcome is unobserved"}
