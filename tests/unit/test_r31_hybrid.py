from contextlib import nullcontext
from types import SimpleNamespace

from baselines import r31_hybrid as hybrid, r31_sequence as sequence
from test_r31_experiment import plan, spec


def capability(groups, unavailable):
    return {"round": 5, "dataset": "A", "limits": {"slots": 2, "work_units": 5, "aux_candidates": 1,
             "epochs": [1, 5], "learning_rate": [.0001, .003], "history_share": [.25, .65]},
            "features": {"id": "checkpoint_features_v1"}, "registry": {"planner": {"mlp": {"aux_cost": 0}}},
            "checkpoint": {"sha256": "parent"}, "fit": {"groups": groups, "projection_sha256": "fit"},
            "validation": {"projection_sha256": "eval"}, "unavailable": unavailable}


def test_hybrid_routes_from_state_and_excludes_future():
    evidence = {"incumbent": {"per_class": {"Ethanol": {"support": 50, "recall": .1}}}, "drift": {"status": "OBSERVED"}}
    eligible_future = {"round": 6, "training_recipe": {"recipe_id": "r25_a_hist_limited"},
                       "candidate_artifact_id": "future", "deterministic_guard_passed": True}
    cap = capability({"1": 60, "2": 50}, {})
    assert hybrid.choose(cap, evidence, [eligible_future])["action"] == "EXPLOIT"
    assert hybrid.choose(cap, evidence, [eligible_future])["prior_fixed_eligible_rounds"] == []
    assert hybrid.choose(capability({"1": 60}, {"batch_replay": "one group"}), evidence, [])["action"] == "EXPLORE"
    assert hybrid.choose(capability({}, {"all": "no data"}), evidence, [])["action"] == "WAIT"
    evidence["incumbent"]["per_class"]["Ethanol"]["recall"] = .9
    assert hybrid.choose(cap, evidence, [])["action"] == "WAIT"


def test_competition_plans_before_training_without_first_score(tmp_path, monkeypatch):
    cap = capability({"1": 60, "2": 50}, {})
    trace = []
    fixed, challenger = spec(), spec(sampling="natural")
    initial = hybrid._rule_plan(fixed, "candidate from rule")
    evidence = {"state_route": {}, "incumbent": {}}

    def request(rnd, candidates, packet, path, **options):
        assert "experiment_feedback" not in packet
        assert packet["previous_experiment"]["spec"] == fixed
        trace.append("plan")
        return {"plan": plan(challenger), "attempts": [{"call_id": "real", "validation_error": None}]}

    def train(rnd, parent, model, cap, planned, prepared, path, window, *, start_slot=1):
        trace.append(("train", start_slot))
        candidate = {"slot": start_slot, "spec": planned["candidates"][0], "status": "validated",
                     "eligible_locally": start_slot == 1, "macro_f1_gain": .1, "guard_reason": None}
        return [candidate], (candidate, None, None, None)

    monkeypatch.setattr(sequence.pilot, "planner_request", request)
    monkeypatch.setattr(sequence.pilot, "run_candidates", train)
    summary, chosen = sequence.run(SimpleNamespace(), None, None, cap, evidence, tmp_path, (),
                                   nullcontext, [], deadline=None, mode="sequence_full", retrieval="none",
                                   initial_plan=initial, followup="competition")
    assert trace == ["plan", ("train", 1), ("train", 2)]
    assert summary["sequence"]["work_used"] == 2
    assert chosen[0]["slot"] == 1


def test_fact_reference_uses_specific_fact_and_available_work():
    facts = {"candidate_gate": {"outcome": "eligible"}, "remaining_budget": 5}
    decision = {"action": "WAIT", "candidates": [],
                "decision_basis": {"fact_id": "candidate_gate", "remaining_work": 5, "mechanism": "none"}}
    assert sequence.check_fact(decision, facts, 5) is None
    decision["decision_basis"]["fact_id"] = "verified_facts"
    assert sequence.check_fact(decision, facts, 5) == "decision_basis_mismatch"
    decision["decision_basis"]["fact_id"] = "remaining_budget"
    assert sequence.check_fact(decision, facts, 5) == "decision_basis_mismatch"
