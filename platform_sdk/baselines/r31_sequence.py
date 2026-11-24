"""Bounded feedback-driven experiments over the existing SDK candidate path."""
from copy import deepcopy
import json
import time

from contest_harness.errors import HarnessError
from baselines import r31_experiment as pilot, r31_rul

MODES = ("history", "sequence_blind", "sequence_full")
RETRIEVALS = ("none", "structured", "similar")
WORK = 10
STAGE_WORK = 5
INHERITANCE = "independent_from_original_round_parent_checkpoint_and_optimizer"
FORMAT = (" Write diagnosis, hypothesis and each risk as ONE short sentence each, "
          "aiming for under 200 characters per field. Hard limits are 800, 800 and 500 characters. "
          "State only the decision-critical class or metric. Use the unmodified gates and "
          "treat validation only as evaluation.")
FIRST = (" This is the first experiment in a sequence. If evidence supports testing a "
         "candidate, state a measurable hypothesis with the likely class tradeoff. Up to one "
         "distinct follow-up may be considered after this stage. A WAIT is valid.")
FOLLOWUP = (" This is the final planning stage. Use the observed result if supplied to judge "
            "the previous hypothesis and name the specific metric or risk behind your judgment. "
            "Without a result, state that its support is unknown. Explain in diagnosis how the "
            "decision follows from the evidence. Propose a materially different configuration "
            "and measurable hypothesis, or WAIT to end experimentation. All candidates restart "
            "from the original parent and Adam. Do not assume that a candidate was promoted.")
REVIEW = (" Review only the just-executed candidate from capability.round. Match feedback_review "
          "to the actual fields outcome, failed_checks and hypothesis_signal from experiment_feedback. "
          "When that block is absent use unobserved, an empty failed_checks array and no_measurement. "
          "Use experiment_feedback as an evidence ID when provided. Use the class metrics as labeled: "
          "recall is distinct from precision. Rejection blocks promotion, while another legal experiment "
          "may still be justified. If a defensible revised hypothesis exists, test it. WAIT is allowed.")


def execution_key(spec):
    return tuple(spec[key] for key in
                 ("family", "features", "fit", "sampling", "epochs", "learning_rate", "history_share"))


def compact_outcome(candidate):
    risk = candidate.get("risk") or {}
    regression = candidate.get("primary_metric") == "rmse"
    detail = candidate.get("regression_feedback") or {}
    failure = detail.get("failed_checks", []) if regression else risk.get("decision_failed", [])
    return {
        "slot": candidate["slot"], "status": candidate["status"], "planned": candidate["spec"],
        "executed": {key: candidate["configuration"][key] for key in ("epochs", "learning_rate", "steps")}
                    if "configuration" in candidate else None,
        "scores": (candidate.get("component") or {}).get("deployed"),
        **({"rmse_reduction": candidate.get("gain"), "regression": detail,
            "cpu_seconds": candidate.get("cpu_seconds"), "wall_seconds": candidate.get("wall_seconds")}
           if regression else {"macro_f1_gain": candidate.get("macro_f1_gain")}),
        "expected_gain_met": candidate.get("expected_gain_met"),
        "eligible": candidate.get("eligible_locally", False), "gate": candidate.get("guard_reason"),
        "failed_checks": failure, "execution_failure": candidate.get("error_type"),
        "paired_delta_interval": (risk.get("layer3_performance", {}).get("statistics", {})
                                  .get("bootstrap_delta_macro_f1_fixed6")),
        "classes": {
            name: {"support": row["support"], "parent_recall": risk["parent"][name]["recall"],
                   "candidate_recall": row["recall"], "parent_f1": risk["parent"][name]["f1"],
                   "candidate_f1": row["f1"]}
            for name, row in risk.get("candidate", {}).items()
        },
        "auxiliary": ({key: candidate["auxiliary_trial"].get(key) for key in ("attached", "weight", "reason")}
                      if "auxiliary_trial" in candidate else None),
    }



def review_feedback(candidate, round_index):
    evidence = compact_outcome(candidate)
    stats = ((candidate.get("risk") or {}).get("layer3_performance", {}).get("statistics", {}))
    risk = candidate.get("risk") or {}
    for name, metrics in evidence["classes"].items():
        metrics.update(parent_precision=risk["parent"][name]["precision"], candidate_precision=risk["candidate"][name]["precision"])
    return {**evidence, "round": round_index,
            "outcome": ("failed" if evidence["status"] == "failed"
                        else "eligible" if evidence["eligible"] else "rejected"),
            "hypothesis_signal": ("no_measurement" if evidence["expected_gain_met"] is None
                                  else "met_target" if evidence["expected_gain_met"] else "below_target"),
            "significant_recall_degradation": stats.get("significant_class_degradation", [])}


def check_review(plan, packet):
    feedback = packet.get("experiment_feedback")
    rule = feedback if feedback is not None else {"outcome": "unobserved", "failed_checks": [],
                                                   "hypothesis_signal": "no_measurement"}
    expected = {key: rule[key] for key in ("outcome", "failed_checks", "hypothesis_signal")}
    expected["round"] = packet["capability"]["round"]
    review = plan.get("feedback_review")
    if (not isinstance(review, dict) or type(review.get("round")) is not int or review != expected
            or (feedback is not None and "experiment_feedback" not in plan["evidence_ids"])):
        return "feedback_review_mismatch"
    return None

def deficits(classes):
    return sorted(name for name, row in classes.items()
                  if row.get("support", 0) >= 20 and row.get("recall", 1) < .5)


def retrieve(records, cap, evidence, mode, limit=3):
    """Read committed prior SDK decisions, scoped to task, time and public evidence."""
    if mode == "none":
        return []
    current = cap["round"]
    target = cap["dataset"]
    task = cap["checkpoint"]["identity"]["task"]
    regression = target in ("B", "C")
    focus = (list((evidence["incumbent"].get("rul") or {}).get("validation_groups_absent_from_fit", []))
             if regression else deficits(evidence["incumbent"]["per_class"]))
    target_rows = cap["fit"]["rows"]
    target_drift = evidence["drift"].get("category") or evidence["drift"].get("status")
    entries = []
    for row in records:
        number = row.get("round")
        if type(number) is not int or not 0 < number < current:
            continue
        identity = (row.get("lineage") or {}).get("parent") or {}
        identity = identity.get("identity", identity)
        if identity.get("profile") not in (None, target) or identity.get("task") not in (None, task):
            continue
        trial = row.get("r31_experiment") or {}
        items = trial.get("candidates") or []
        risk = row.get("regression_layer_risk" if regression else "gas_key_class_risk") or {}
        if not items and not risk:
            continue
        training = row.get("training_recipe") or {}
        observed = row.get("observed_drift") or {}
        prev_drift = observed.get("category") or observed.get("status")
        previous_fit = trial.get("capability", {}).get("fit", {})
        scope = row.get("projection") or {}
        row_count = previous_fit.get("rows") or scope.get("train_rows")
        previous_focus = (list(((row.get("r31_experiment") or {}).get("capability") or {})
                               .get("validation", {}).get("groups", {})) if regression else
                          deficits(risk.get("parent", {})))
        score = (3 * len(set(previous_focus) & set(focus)) + int(bool(prev_drift and prev_drift == target_drift))
                 + (min(row_count, target_rows) / max(row_count, target_rows) if row_count and target_rows else 0))
        selected = row.get("selected_artifact_id")
        slots = []
        for item in items:
            outcome = compact_outcome(item)
            outcome["disposition"] = ("promoted" if item.get("artifact_id") and item["artifact_id"] == selected
                                      else "failed" if item["status"] == "failed" else "not_selected")
            # Cross-round memory is compact. The full paired class evidence remains in decision.json.
            outcome["classes"] = {name: value for name, value in outcome["classes"].items()
                                  if value["candidate_recall"] < value["parent_recall"] or name in previous_focus}
            slots.append(outcome)
        entry = {
            "id": f"{target}/r{number:02d}", "round": number, "dataset": target, "task": task,
            "data": {"fit_rows": row_count, "fit_sha256": previous_fit.get("projection_sha256") or scope.get("train_sha256"),
                     "validation_sha256": scope.get("validation_sha256")},
            "deficits": previous_focus, "drift": prev_drift,
            "hypothesis": ((trial.get("plan") or {}).get("hypothesis") or
                           (row.get("experiment") or {}).get("hypothesis")),
            "candidates": slots if items else [{
                "family": ((row.get("predictors") or {}).get("candidate") or {}).get("main", {}).get("family", "mlp"),
                "configuration": {"recipe": training.get("recipe_id"), "epochs": row.get("epochs"),
                                  "learning_rate": (training.get("budget") or {}).get("learning_rate")},
                "scores": row.get("local_public_candidate"),
                "failed_checks": (risk.get("layer3_performance") or {}).get("failed", []) if regression else
                                 risk.get("decision_failed", []),
                "decision_reason": row.get("candidate_guard_reason"), "promoted": selected == row.get("candidate_artifact_id"),
            }],
            "revision": ((trial.get("sequence") or {}).get("stages") or [{}, {}])[-1].get("revision"),
            "applicability": {"feature_contract": cap["features"]["id"], "state_similarity": round(score, 3),
                              "uncertainty": "historical public projection; effect may not transfer"},
        }
        entries.append((score if mode == "similar" else 0, number, entry))
    return [entry for _, _, entry in sorted(entries, key=lambda item: item[:2], reverse=True)[:limit]]


def stage_cap(cap, remaining):
    current = deepcopy(cap)
    current["limits"].update(slots=1, work_units=min(STAGE_WORK, remaining))
    return current


def run(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records, *,
        deadline, mode, retrieval, grounded=False, initial_plan=None, followup="model",
        rule_followup=None, extra_attempts=(), forbidden=(), inspect_fact=False,
        expose_opportunity=False, protect_opportunity=False):
    """Run at most two stages, then send the existing host only the ranked candidate."""
    state_path = root / "r31-planning.json"
    if retrieval != "none":
        evidence["experience"] = {"method": retrieval, "prior_round_only": True,
                                  "matches": retrieve(records, cap, evidence, retrieval)}
    pilot.json_file(root / "r31-evidence.json", evidence)
    history_only = mode == "history"
    is_rul = bool(cap.get("planning"))
    first_cap = deepcopy(cap) if history_only else stage_cap(cap, WORK)
    if history_only:
        first_cap["limits"].update(slots=2, work_units=WORK, candidate_work_units=STAGE_WORK)
    first_input = {**evidence, "capability": public_capability(first_cap)}
    first_instruction = FORMAT if history_only else FORMAT + FIRST
    avoided = {execution_key(spec) for spec in forbidden}

    def novel(plan, first_key=None):
        for spec in plan["candidates"]:
            key = execution_key(spec)
            if key == first_key:
                return "duplicate_of_first_stage"
            if key in avoided:
                return "repeat_of_same_state_failed_candidate"
        return None

    if initial_plan is None:
        first = pilot.planner_request(rnd, first_cap, first_input, state_path, deadline=deadline,
                                      instruction=first_instruction, neutral=not history_only,
                                      extra_check=novel if avoided else None)
    else:
        first = rule_decision(initial_plan, first_cap, first_input)
    initial = first["plan"]
    attempts = [*extra_attempts, *first["attempts"]]
    stages = [{"stage": 1, "planning": first, "evidence_ids": list(first_input), "outcome": None}]
    outcomes, choices = [], []
    remaining = WORK
    initial_train = initial is not None and initial["action"] == "TRAIN"

    def next_decision():
        second_cap = stage_cap(cap, remaining)
        if initial["candidates"][0]["family"] != "mlp":
            second_cap["limits"]["aux_candidates"] = 0
            second_cap["unavailable"].update({family: "round auxiliary budget consumed"
                                             for family in cap["registry"]["planner"] if family != "mlp"})
        second_input = {**evidence, "capability": public_capability(second_cap),
                        "previous_experiment": {"hypothesis": initial["hypothesis"],
                                                "spec": initial["candidates"][0],
                                                "budget_charged": initial["estimated_work_units"],
                                                "inheritance": INHERITANCE}}
        with_result = mode == "sequence_full" and bool(outcomes) and followup == "model"
        if with_result:
            second_input["experiment_feedback"] = (review_feedback(outcomes[0], cap["round"])
                                                    if grounded else stages[0]["outcome"])
        opportunity = (r31_rul.opportunity(cap, evidence, outcomes[0], remaining, rule_followup)
                       if is_rul and rule_followup and outcomes else None)
        if opportunity and expose_opportunity:
            second_input["experiment_opportunity"] = opportunity
        if followup in ("rule", "protect"):
            chosen = rule_followup if followup == "rule" or opportunity["protected"] else None
            decision = rule_decision(chosen, second_cap, second_input) if chosen else {
                "origin": "deterministic_opportunity_stop", "plan": None, "attempts": []}
        else:
            first_key = execution_key(initial["candidates"][0])
            review = grounded and followup != "competition"
            fact_check = inspect_fact and with_result
            if fact_check:
                second_input["verified_facts"] = fact_catalog(second_input["experiment_feedback"], remaining)

            def check(revised):
                if review and (problem := check_review(revised, second_input)):
                    return problem
                if fact_check and (problem := check_fact(revised, second_input["verified_facts"], remaining)):
                    return problem
                return novel(revised, first_key)

            instruction = FORMAT + (FOLLOWUP if followup != "competition" else
                                    " This is a pre-training challenger. The fixed experiment has no result yet. "
                                    "Propose a materially distinct legal candidate or WAIT.")
            if review:
                instruction += (REVIEW if not is_rul else
                                " Review the just-executed CURRENT round candidate, not a past candidate. "
                                "Copy the actual feedback_review outcome, failed_checks and hypothesis_signal. "
                                "Cite experiment_feedback. Positive signed error is overestimation; lower RMSE is better. "
                                "Eligibility is not promotion. Rejection does not prohibit a different legal experiment.")
            if opportunity and expose_opportunity:
                instruction += (" Weigh experiment_opportunity, actual first experiment cost and distinct legal options. "
                                "Continue only with a measurable proposal or give evidence for stopping. "
                                "There is no measured outcome for an unexecuted alternative.")
            if fact_check:
                allowed_facts = sorted(key for key in second_input["verified_facts"] if key != "remaining_budget")
                instruction += (" In decision_basis.fact_id use exactly one key from "
                                + pilot.canonical(allowed_facts) + ", not the container name. "
                                + f"Copy decision_basis.remaining_work={remaining} before your action. "
                                "It is available for a different legal candidate and is not exhausted. "
                                "Set mechanism to your candidate's sampling enum or none for WAIT. "
                                "An eligible candidate has not yet been promoted.")
            second_path = root / "r31-stage-2.json"
            try:
                decision = pilot.planner_request(rnd, second_cap, second_input, second_path, deadline=deadline,
                                                 instruction=instruction, neutral=True, extra_check=check,
                                                 review=review, fact_check=fact_check)
            except HarnessError:
                decision = json.loads(second_path.read_bytes())
        if (protect_opportunity and opportunity and opportunity["protected"] and decision["plan"] is not None
                and decision["plan"]["action"] == "WAIT"
                and not novel(rule_followup, execution_key(initial["candidates"][0]))):
            protected = rule_decision(rule_followup, second_cap, second_input)
            if protected["plan"] is not None:
                decision = {**protected, "attempts": decision["attempts"], "model_stop": decision["plan"],
                            "origin": "deterministic_opportunity_protection"}
        return second_cap, second_input, decision, opportunity

    second = None
    if initial_train:
        remaining -= initial["estimated_work_units"]
        if followup == "competition" and enough_time(deadline):
            second = next_decision()
        outcomes, best = pilot.run_candidates(rnd, parent, parent_model, first_cap, initial,
                                               prepared, root, training_window)
        if best:
            choices.append(best)
        stages[0]["outcome"] = ([compact_outcome(item) for item in outcomes] if history_only else compact_outcome(outcomes[0]))
    reason = ("history_single" if history_only else "first_stage_no_training" if not outcomes
              else "single_policy" if followup == "off" else "wall_budget" if not enough_time(deadline) else None)
    if second is not None or reason is None:
        second_cap, second_input, decision, opportunity = second if second is not None else next_decision()
        revised = decision["plan"]
        attempts.extend(decision["attempts"])
        stage = {"stage": 2, "planning": decision, "evidence_ids": list(second_input), "outcome": None,
                 "revision": ({key: revised[key] for key in ("diagnosis", "hypothesis", "evidence_ids", "action",
                                                            "feedback_review", "decision_basis") if key in revised}
                              if revised is not None else None)}
        if opportunity is not None:
            stage["opportunity"] = opportunity
        stages.append(stage)
        reason = ("deterministic_opportunity_stop" if decision.get("origin") == "deterministic_opportunity_stop"
                  else "followup_rpc_failure" if any("error" in reply for reply in decision["attempts"])
                  else "invalid_revision" if revised is None else "model_stop" if revised["action"] == "WAIT"
                  else "stage_limit")
        if revised is not None and revised["action"] == "TRAIN":
            extra, best = pilot.run_candidates(rnd, parent, parent_model, second_cap, revised,
                                                prepared, root, training_window, start_slot=2)
            outcomes.extend(extra)
            remaining -= revised["estimated_work_units"]
            stage["outcome"] = compact_outcome(extra[0])
            if best:
                choices.append(best)
    pick = max(choices, key=pilot.ranking, default=None)
    selected_plan = first if history_only or pick is None else stages[pick[0]["slot"] - 1]["planning"]
    record = {"mode": mode, "retrieval": retrieval, "inheritance": INHERITANCE, "followup": followup,
              "work_limit": WORK, "work_used": WORK - remaining, "max_candidates": 2, "grounded_review": grounded,
              "stop_reason": reason, "stages": stages}
    if reason == "model_stop":
        record["stop_decision"] = {"remaining_work": remaining, "first_eligible": outcomes[0]["eligible_locally"],
                                   "first_gain": outcomes[0].get("gain", outcomes[0].get("macro_f1_gain")),
                                   "legal_mechanisms": [key for key in (cap.get("planning") or {}).get("sampling", pilot.SAMPLING)
                                                        if key not in cap["unavailable"]],
                                   "legal_families": [key for key in cap["registry"]["planner"]
                                                      if key not in cap["unavailable"]],
                                   "offline_missed_gain": None}
    pilot.json_file(state_path, {"sequence": record, "plan": selected_plan["plan"],
                                "plan_sha256": selected_plan.get("plan_sha256"), "attempts": attempts})
    summary = {"capability": cap, "plan": selected_plan["plan"], "plan_sha256": selected_plan.get("plan_sha256"),
               "validation_errors": [reply.get("validation_error") or reply.get("error") for reply in attempts],
               "call_ids": [reply["call_id"] for reply in attempts if "call_id" in reply],
               "candidates": outcomes, "fallback": None, "sequence": record}
    return summary, pick


def public_capability(cap):
    public = deepcopy(cap)
    public["limits"].pop("remaining_wall_seconds", None)
    return public


def enough_time(deadline):
    return deadline is None or time.monotonic() + 25 < deadline


def rule_decision(plan, cap, evidence):
    import hashlib
    problem = pilot.validate_plan(plan, cap, evidence)
    return {"origin": "deterministic_rule", "plan": plan if problem is None else None,
            "plan_sha256": hashlib.sha256(pilot.canonical(plan).encode()).hexdigest() if problem is None else None,
            "attempts": [{"validation_error": problem}] if problem else []}


def fact_catalog(feedback, remaining):
    if "rmse_reduction" in feedback:
        return {"candidate_gate": {"current_round": feedback["round"], "outcome": feedback["outcome"],
                                   "failed_checks": feedback["failed_checks"]},
                "gain_target": {"positive_rmse_reduction": feedback["rmse_reduction"],
                                "status": feedback["hypothesis_signal"]},
                "stratum_risk": {"metric": "regression RMSE / signed bias / severe overestimation",
                                 "failed_checks": feedback["failed_checks"]},
                "remaining_budget": remaining}
    return {
        "candidate_gate": {"current_round": feedback["round"], "outcome": feedback["outcome"],
                           "failed_checks": feedback["failed_checks"]},
        "gain_target": {"value": feedback["macro_f1_gain"], "status": feedback["hypothesis_signal"]},
        "supported_recall_degradation": {"classes": feedback["significant_recall_degradation"],
                                         "metric": "recall, proportion of true class recovered"},
        "remaining_budget": remaining,
    }


def check_fact(plan, facts, remaining):
    value = plan.get("decision_basis")
    if not isinstance(value, dict) or set(value) != {"fact_id", "remaining_work", "mechanism"}:
        return "decision_basis_schema"
    key, units, mechanism = value["fact_id"], value["remaining_work"], value["mechanism"]
    expected = "none" if plan["action"] == "WAIT" else plan["candidates"][0]["sampling"]
    if (not isinstance(key, str) or key not in facts or key == "remaining_budget"
            or type(units) is not int or units != remaining
            or mechanism != expected):
        return "decision_basis_mismatch"
    return None
