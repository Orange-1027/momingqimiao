"""Bounded feedback-driven experiments over the existing SDK candidate path."""
from copy import deepcopy
import json
import time

from contest_harness.errors import HarnessError
from baselines import r31_experiment as pilot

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
    failure = risk.get("decision_failed", [])
    return {
        "slot": candidate["slot"], "status": candidate["status"], "planned": candidate["spec"],
        "executed": {key: candidate["configuration"][key] for key in ("epochs", "learning_rate", "steps")}
                    if "configuration" in candidate else None,
        "scores": (candidate.get("component") or {}).get("deployed"),
        "macro_f1_gain": candidate.get("macro_f1_gain"),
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
    focus = deficits(evidence["incumbent"]["per_class"])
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
        risk = row.get("gas_key_class_risk") or {}
        if not items and not risk:
            continue
        training = row.get("training_recipe") or {}
        observed = row.get("observed_drift") or {}
        prev_drift = observed.get("category") or observed.get("status")
        previous_fit = trial.get("capability", {}).get("fit", {})
        scope = row.get("projection") or {}
        row_count = previous_fit.get("rows") or scope.get("train_rows")
        previous_focus = deficits(risk.get("parent", {}))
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
                "scores": row.get("local_public_candidate"), "failed_checks": risk.get("decision_failed", []),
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


def run(rnd, parent, parent_model, cap, evidence, root, prepared, training_window, records, *, deadline, mode, retrieval, grounded=False):
    """Run at most two stages, then send the existing host only the ranked candidate."""
    state_path = root / "r31-planning.json"
    if retrieval != "none":
        evidence["experience"] = {"method": retrieval, "prior_round_only": True,
                                  "matches": retrieve(records, cap, evidence, retrieval)}
    pilot.json_file(root / "r31-evidence.json", evidence)
    history_only = mode == "history"
    first_cap = deepcopy(cap) if history_only else stage_cap(cap, WORK)
    if history_only:
        first_cap["limits"].update(slots=2, work_units=WORK, candidate_work_units=STAGE_WORK)
    public_cap = deepcopy(first_cap)
    public_cap["limits"].pop("remaining_wall_seconds", None)
    first_input = {**evidence, "capability": public_cap}
    first_instruction = FORMAT if history_only else FORMAT + FIRST
    first = pilot.planner_request(rnd, first_cap, first_input, state_path, deadline=deadline,
                                  instruction=first_instruction, neutral=not history_only)
    initial = first["plan"]
    attempts = list(first["attempts"])
    stages = [{"stage": 1, "planning": first, "evidence_ids": list(first_input), "outcome": None}]
    outcomes, choices = [], []
    remaining = WORK
    if initial is not None and initial["action"] == "TRAIN":
        outcomes, best = pilot.run_candidates(rnd, parent, parent_model, first_cap, initial,
                                               prepared, root, training_window)
        remaining -= initial["estimated_work_units"]
        if best:
            choices.append(best)
        stages[0]["outcome"] = ([compact_outcome(item) for item in outcomes] if history_only else compact_outcome(outcomes[0]))
    reason = ("history_single" if history_only else "first_stage_no_training" if not outcomes
              else "wall_budget" if deadline is not None and time.monotonic() + 25 >= deadline else None)
    if reason is None:
        second_cap = stage_cap(cap, remaining)
        if initial["candidates"][0]["family"] != "mlp":
            second_cap["limits"]["aux_candidates"] = 0
            second_cap["unavailable"].update({family: "round auxiliary budget consumed"
                                             for family in pilot.GAS_FAMILIES if family != "mlp"})
        public_second_cap = deepcopy(second_cap)
        public_second_cap["limits"].pop("remaining_wall_seconds", None)
        second_input = {**evidence, "capability": public_second_cap,
                        "previous_experiment": {"hypothesis": initial["hypothesis"],
                                                "spec": initial["candidates"][0],
                                                "budget_charged": initial["estimated_work_units"],
                                                "inheritance": INHERITANCE}}
        if mode == "sequence_full":
            second_input["experiment_feedback"] = (review_feedback(outcomes[0], cap["round"])
                                                    if grounded else stages[0]["outcome"])
        first_key = execution_key(initial["candidates"][0])

        def different(plan):
            if grounded and (problem := check_review(plan, second_input)):
                return problem
            if plan["candidates"] and execution_key(plan["candidates"][0]) == first_key:
                return "duplicate_of_first_stage"
            return None

        second_path = root / "r31-stage-2.json"
        try:
            second = pilot.planner_request(rnd, second_cap, second_input, second_path, deadline=deadline,
                                           instruction=FORMAT + FOLLOWUP + (REVIEW if grounded else ""),
                                           neutral=True, extra_check=different, review=grounded)
        except HarnessError:
            # Preserve the RPC failure and finish using only the valid first-stage call ID.
            second = json.loads(second_path.read_bytes())
        revised = second["plan"]
        attempts.extend(second["attempts"])
        stage = {"stage": 2, "planning": second, "evidence_ids": list(second_input), "outcome": None,
                 "revision": ({key: revised[key] for key in
                               ("diagnosis", "hypothesis", "evidence_ids", "action", "feedback_review") if key in revised}
                              if revised is not None else None)}
        stages.append(stage)
        reason = ("followup_rpc_failure" if any("error" in reply for reply in second["attempts"])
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
    sequence = {"mode": mode, "retrieval": retrieval, "inheritance": INHERITANCE,
                "work_limit": WORK, "work_used": WORK - remaining, "max_candidates": 2, "grounded_review": grounded,
                "stop_reason": reason, "stages": stages}
    pilot.json_file(state_path, {"sequence": sequence, "plan": selected_plan["plan"],
                                "plan_sha256": selected_plan.get("plan_sha256"), "attempts": attempts})
    summary = {"capability": cap, "plan": selected_plan["plan"], "plan_sha256": selected_plan.get("plan_sha256"),
               "validation_errors": [reply.get("validation_error") or reply.get("error") for reply in attempts],
               "call_ids": [reply["call_id"] for reply in attempts if "call_id" in reply],
               "candidates": outcomes, "fallback": None, "sequence": sequence}
    return summary, pick
