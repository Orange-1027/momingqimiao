"""State-dependent rule and model policies over the common R31 candidate runner."""
import os

from baselines import r31_experiment as pilot, r31_sequence as sequence

MODES = ("hybrid_route", "hybrid_compete", "hybrid_feedback", "rules_budget", "hybrid_assisted")
ACK = "R31 contract acknowledgement only."


def _fixed(cap, sampling):
    if sampling in cap["unavailable"]:
        sampling = "boundary_quota"
    return {
        "family": "mlp", "features": cap["features"]["id"], "fit": "authorized_cumulative_fit",
        "sampling": sampling, "epochs": 5, "learning_rate": 0.003,
        "history_share": 0.35 if sampling == "batch_replay" else None,
        "expected_macro_f1_gain": 0.005,
        "risk": "Check each supported class for recall degradation and apply the existing gate.",
    }


def _rule_plan(spec, reason):
    return {
        "schema": pilot.SCHEMA, "action": "TRAIN" if spec else "WAIT",
        "diagnosis": reason, "hypothesis": ("Improve fixed-six Macro-F1 by at least 0.005 while passing all guard checks."
                                          if spec else "No supported training experiment is selected."),
        "evidence_ids": ["capability", "state_route"], "candidate_count": int(spec is not None),
        "estimated_work_units": spec["epochs"] if spec else 0, "candidates": [spec] if spec else [],
    }


def candidate_context(cap, records, fixed):
    matched, failures, exact = [], [], []
    for row in records:
        number = row.get("round")
        if type(number) is not int or not 0 < number < cap["round"]:
            continue
        trial = row.get("r31_experiment") or {}
        projection = row.get("projection") or {}
        same_parent = (row.get("parent_checkpoint_sha256") or "").removeprefix("sha256:") == cap["checkpoint"]["sha256"]
        same_fit = projection.get("train_sha256") == cap["fit"]["projection_sha256"]
        same_validation = projection.get("validation_sha256") == cap["validation"]["projection_sha256"]
        for item in trial.get("candidates", []):
            if item.get("status") != "validated":
                continue
            spec = item["spec"]
            if same_parent and same_fit and same_validation and not item.get("eligible_locally"):
                exact.append(spec)
            if sequence.execution_key(spec) == sequence.execution_key(fixed):
                (matched if item.get("eligible_locally") else failures).append(number)
        recipe = ((row.get("training_recipe") or {}).get("recipe_id") or
                  (row.get("r19_continuation") or {}).get("arm"))
        if not trial and recipe == pilot.SAMPLING[fixed["sampling"]] and row.get("candidate_artifact_id"):
            (matched if row.get("deterministic_guard_passed") else failures).append(number)
            if same_parent and same_fit and same_validation and not row.get("deterministic_guard_passed"):
                exact.append(fixed)
    return sorted(set(matched)), sorted(set(failures)), exact


def choose(cap, evidence, records):
    """A-specific routing using only capabilities, observed public evidence and past state."""
    fixed = _fixed(cap, "batch_replay")
    good, bad, exact = candidate_context(cap, records, fixed)
    gap = sequence.deficits(evidence["incumbent"]["per_class"])
    drift = evidence["drift"]
    shifted = bool(drift.get("feature_shift") or drift.get("label_shift") or
                   (drift.get("relative_performance_deterioration") or 0) >= .02)
    proposal = {"supported_gaps": gap, "drift_signal": shifted, "fixed_candidate": fixed,
                "prior_fixed_eligible_rounds": good, "prior_fixed_rejected_rounds": bad,
                "same_state_failed_specs": exact, "fit_groups": len(cap["fit"]["groups"]),
                "applicability": "public state evidence only; prior qualification does not guarantee promotion"}
    if "all" in cap["unavailable"] or cap["limits"]["slots"] < 1:
        return {**proposal, "action": "WAIT", "reason": "no_legal_candidate"}
    if exact and not shifted:
        return {**proposal, "action": "EXPLORE" if gap else "WAIT", "reason": "unchanged_state_known_rejection"}
    if good and len(good) >= len(bad) and (gap or shifted):
        return {**proposal, "action": "EXPLOIT", "reason": "prior_eligible_strategy_relevant_to_opportunity"}
    if "batch_replay" not in cap["unavailable"] and gap and not shifted:
        return {**proposal, "action": "EXPLOIT", "reason": "supported_class_gap_and_legal_history_baseline"}
    if gap or shifted or drift.get("status") != "OBSERVED":
        return {**proposal, "action": "EXPLORE", "reason": "candidate_opportunity_without_applicable_success"}
    return {**proposal, "action": "WAIT", "reason": "stable_state_without_supported_gap"}


def _ack(rnd, action):
    receipt = rnd.model([{"role": "user", "content": f"{ACK} Fixed policy action={action}. Return ACK. Do not select a candidate."}],
                        max_tokens=min(16, rnd.max_output_tokens), enable_thinking=False, temperature=0)
    return {"call_id": receipt.call_id, "response": receipt.response, "validation_error": None, "origin": "contract_only"}


def _assist(rnd, route):
    packet = {key: route[key] for key in ("action", "reason", "supported_gaps", "drift_signal",
                                        "prior_fixed_eligible_rounds", "prior_fixed_rejected_rounds",
                                        "fit_groups", "same_state_failed_specs")}
    receipt = rnd.model([{"role": "user", "content": (
        "Choose EXPLOIT, EXPLORE or WAIT for a bounded legal experiment. Return only {\"action\":\"<enum>\"}. "
        "EXPLOIT uses the known fixed policy, EXPLORE starts Qwen planning, WAIT retains the incumbent. "
        "Past success does not guarantee promotion. " + pilot.canonical(packet))}],
        max_tokens=min(96, rnd.max_output_tokens), enable_thinking=False, temperature=0)
    picked, error = pilot.parse_plan(receipt.text)
    action = picked.get("action") if isinstance(picked, dict) and set(picked) == {"action"} else None
    if not isinstance(action, str) or action not in ("EXPLOIT", "EXPLORE", "WAIT"):
        error = error or "route_schema"
    return (action if not error else route["action"],
            {"call_id": receipt.call_id, "response": receipt.response, "validation_error": error,
             "origin": "model_route" if not error else "deterministic_route_fallback"})


def run(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records, *, deadline, mode):
    route = choose(cap, evidence, records)
    evidence["state_route"] = route
    supplements = []
    if mode == "hybrid_assisted" and route["reason"] != "no_legal_candidate":
        action, receipt = _assist(rnd, route)
        supplements.append(receipt)
        route.update(heuristic_action=route["action"], action=action, assistance=receipt["origin"])
    if mode in ("hybrid_route", "hybrid_assisted"):
        action = route["action"]
        followup = "off"
    else:
        action = "WAIT" if route["reason"] == "no_legal_candidate" else "EXPLOIT"
        followup = {"hybrid_compete": "competition", "hybrid_feedback": "model", "rules_budget": "rule"}[mode]
    route["applied_action"] = action
    start = None
    if action != "EXPLORE":
        start = _rule_plan(route["fixed_candidate"] if action == "EXPLOIT" else None, route["reason"])
        if not supplements:
            supplements.append(_ack(rnd, action))
    alternate = _rule_plan(_fixed(cap, "natural"), "Rule-only comparator uses a distinct legal sampling policy.")
    summary, pick = sequence.run(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records,
                                     deadline=deadline, mode="sequence_full", retrieval="similar", grounded=True,
                                     initial_plan=start, followup=followup, rule_followup=alternate,
                                     extra_attempts=supplements, forbidden=route["same_state_failed_specs"],
                                     inspect_fact=os.environ.get("CONTEST_R31_FACTS", "1") == "1")
    summary["hybrid"] = {"mode": mode, "route": route}
    return summary, pick


RUL_MODES = ("rul_noqwen", "rul_opp_original", "rul_opp_evidence", "rul_opp_protect", "rul_opp_mixed", "rul_compat")


def rul_plan(cap, *, challenger=False):
    from baselines import r31_rul
    dataset = cap["dataset"]
    alternate = "device_balanced" if dataset == "B" else "fd_balanced"
    family = r31_rul.FAMILY[dataset] if challenger and r31_rul.FAMILY[dataset] in cap["registry"]["planner"] else "mlp"
    sampling = (alternate if alternate not in cap["unavailable"] else "overestimate_penalty") if challenger else "natural"
    epochs = 1 if family != "mlp" else 2
    cost = epochs + cap["registry"]["planner"][family]["aux_cost"]
    action = "TRAIN" if "all" not in cap["unavailable"] else "WAIT"
    spec = {"family": family, "features": cap["features"]["id"], "fit": r31_rul.TRAIN_SCOPE,
            "sampling": sampling, "epochs": epochs, "learning_rate": .0002, "history_share": None,
            r31_rul.GAIN: 1.0 if dataset == "B" else .1,
            "risk": "Evaluate the full deployed predictor and all supported risks."}
    return {"schema": pilot.SCHEMA, "action": action, "diagnosis": "Predeclared compatible RUL rule.",
            "hypothesis": "Reduce paired in-service RMSE at the current public projection and pass all gates.",
            "evidence_ids": ["capability", "state_route"], "candidate_count": int(action == "TRAIN"),
            "estimated_work_units": cost if action == "TRAIN" else 0, "candidates": [spec] if action == "TRAIN" else []}


def rul_route(cap, evidence, records):
    diagnostic = evidence["incumbent"]["rul"]
    drift = evidence["drift"]
    severe = diagnostic["overall"].get("severe_overestimate_rate", 0)
    group_rate = diagnostic["validation_coverage"]["missing_group_rows"] / diagnostic["validation_coverage"]["rows"]
    approvals = [row["round"] for row in records if 0 < row.get("round", 0) < cap["round"]
                 and row.get("deterministic_guard_passed") and row.get("candidate_artifact_id")]
    condition_gap = diagnostic.get("validation_conditions_absent_from_fit", [])
    if "all" in cap["unavailable"]:
        action, reason = "WAIT", "no_legal_candidate"
    elif group_rate < .2 and (condition_gap or severe >= .08):
        action, reason = "EXPLORE", "supported_domain_or_overestimation_opportunity"
    elif approvals:
        action, reason = "EXPLOIT", "prior_guarded_candidate_in_same_task"
    elif (drift.get("relative_performance_deterioration") or 0) >= .02:
        action, reason = "EXPLORE", "degraded_incumbent"
    else:
        action, reason = "EXPLOIT", "registered_rule_while_transfer_evidence_is_sparse"
    return {"action": action, "reason": reason, "prior_eligible_rounds": approvals,
            "severe_overestimation": severe, "validation_missing_group_rate": group_rate,
            "unseen_conditions": condition_gap}


def run_rul(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records, *, deadline, mode):
    route = rul_route(cap, evidence, records)
    evidence["state_route"] = route
    primary, alternate = rul_plan(cap), rul_plan(cap, challenger=True)
    followup, expose, protect = "model", True, False
    action = route["action"]
    if mode == "rules_budget":
        action, followup = "EXPLOIT", "rule"
    elif mode == "rul_compat":
        action, followup, primary = "EXPLOIT", "off", alternate
    elif mode == "rul_noqwen":
        followup = "protect"
        if action == "EXPLORE":
            primary, alternate = alternate, primary
    elif mode.startswith("rul_opp_"):
        action = "EXPLOIT"
        expose = mode != "rul_opp_original"
        if mode == "rul_opp_protect":
            followup = "protect"
        protect = mode == "rul_opp_mixed"
    else:
        protect = True
    if route["action"] == "WAIT":
        action, followup = "WAIT", "off"
    route["applied_action"] = action
    start = None if mode == "hybrid_route" and action == "EXPLORE" else primary
    receipts = [] if start is None else [_ack(rnd, action)]
    summary, pick = sequence.run(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records,
                                 deadline=deadline, mode="sequence_full", retrieval="similar", grounded=True,
                                 initial_plan=start, followup=followup, rule_followup=alternate,
                                 extra_attempts=receipts, inspect_fact=expose,
                                 expose_opportunity=expose, protect_opportunity=protect)
    summary["hybrid"] = {"mode": mode, "route": route}
    return summary, pick
