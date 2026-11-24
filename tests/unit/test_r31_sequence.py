from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from baselines import r31_sequence as sequence
from test_r31_experiment import plan, spec


@pytest.mark.parametrize("mode", ["sequence_full", "sequence_blind"])
def test_two_real_path_stages_keep_original_parent_and_scope_feedback(tmp_path, monkeypatch, mode):
    cap = {"limits": {"slots": 2, "work_units": 5, "aux_candidates": 1},
           "unavailable": {}}
    first_spec = spec(epochs=2)
    second_spec = spec(sampling="natural", epochs=1)
    training = []
    requests = []
    parent, model, prepared = object(), object(), object()

    def request(rnd, stage_cap, evidence, path, **options):
        requests.append(evidence)
        slot = len(requests)
        chosen = plan(first_spec, work=2) if slot == 1 else plan(second_spec)
        if slot == 2:
            assert options["extra_check"](plan(first_spec, work=2)) == "duplicate_of_first_stage"
            assert options["extra_check"](chosen) is None
        return {"plan": chosen, "plan_sha256": str(slot),
                "attempts": [{"call_id": str(slot), "validation_error": None}]}

    def candidates(rnd, source, deployed, stage_cap, chosen, data, root, window, *, start_slot=1):
        assert (source, deployed, data) == (parent, model, prepared)
        training.append((start_slot, chosen["candidates"][0], stage_cap["limits"]["work_units"]))
        out = {"slot": start_slot, "spec": chosen["candidates"][0], "status": "validated",
               "macro_f1_gain": .20 if start_slot == 1 else .01,
               "eligible_locally": start_slot == 2, "guard_reason": "none"}
        return [out], (out, None, None, None)

    monkeypatch.setattr(sequence.pilot, "planner_request", request)
    monkeypatch.setattr(sequence.pilot, "run_candidates", candidates)
    summary, pick = sequence.run(SimpleNamespace(), parent, model, cap, {}, tmp_path, prepared,
                                 nullcontext, [], deadline=None, mode=mode, retrieval="none")
    assert training == [(1, first_spec, 5), (2, second_spec, 5)]
    assert "experiment_feedback" not in requests[0]
    assert ("experiment_feedback" in requests[1]) == (mode == "sequence_full")
    assert summary["sequence"]["work_used"] == 3
    assert summary["sequence"]["inheritance"] == sequence.INHERITANCE
    assert summary["call_ids"] == ["1", "2"]
    assert summary["plan_sha256"] == "2"
    assert pick[0]["slot"] == 2  # An eligible lower-score candidate outranks a rejected one.


def test_retrieval_filters_time_and_task_and_ranks_similarity():
    def record(number, label, profile="A"):
        return {"round": number, "lineage": {"parent": {"identity": {"profile": profile, "task": "classification"}}},
                "gas_key_class_risk": {"parent": {label: {"recall": .1, "support": 50}}},
                "candidate_artifact_id": "candidate", "selected_artifact_id": "parent",
                "local_public_candidate": {"macro_f1_fixed6": .3}}

    cap = {"round": 7, "dataset": "A", "checkpoint": {"identity": {"task": "classification"}},
           "fit": {"rows": 2000}, "features": {"id": "checkpoint_features_v1"}}
    evidence = {"incumbent": {"per_class": {"Ethanol": {"support": 50, "recall": .1}}}, "drift": {}}
    past = [record(3, "Ethanol"), record(5, "Acetone"), record(6, "Ethanol", "B"),
            record(7, "Ethanol"), record(8, "Ethanol")]
    assert sequence.retrieve(past, cap, evidence, "none") == []
    assert [x["round"] for x in sequence.retrieve(past, cap, evidence, "structured")] == [5, 3]
    assert [x["round"] for x in sequence.retrieve(past, cap, evidence, "similar")] == [3, 5]


def test_review_rejects_historical_round_and_invented_result():
    packet = {"capability": {"round": 6},
              "experiment_feedback": {"outcome": "eligible", "failed_checks": [], "hypothesis_signal": "met_target"}}
    response = {"evidence_ids": ["experiment_feedback"],
                "feedback_review": {"round": 6, "outcome": "eligible", "failed_checks": [],
                                    "hypothesis_signal": "met_target"}}
    assert sequence.check_review(response, packet) is None
    response["feedback_review"]["round"] = 5
    assert sequence.check_review(response, packet) == "feedback_review_mismatch"
    response["feedback_review"]["round"] = 6
    response["feedback_review"]["outcome"] = "rejected"
    assert sequence.check_review(response, packet) == "feedback_review_mismatch"
    del packet["experiment_feedback"]
    response["evidence_ids"] = ["incumbent"]
    response["feedback_review"].update(outcome="unobserved", hypothesis_signal="no_measurement")
    assert sequence.check_review(response, packet) is None
