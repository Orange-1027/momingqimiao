import numpy as np

from baselines import r31_experiment as pilot, r31_rul, r31_hybrid, r31_sequence


def test_rul_tools_use_rmse_and_enforce_auxiliary_budget():
    registry = r31_rul.registry("B")
    assert "mlp_sqrt_ens3" in registry["planner"]
    cap = {"dataset": "B", "features": {"id": pilot.FEATURES}, "registry": registry, "unavailable": {},
           "planning": {"sampling": r31_rul.SAMPLING["B"], "gain_field": r31_rul.GAIN,
                        "gain_range": [-1000, 1000], "fit_scopes": [r31_rul.TRAIN_SCOPE]},
           "limits": {"slots": 1, "work_units": 5, "aux_candidates": 1, "epochs": [1, 5],
                      "learning_rate": [.0001, .003]}}
    plan = r31_hybrid.rul_plan(cap, challenger=True)
    assert pilot.validate_plan(plan, cap, {"state_route", "capability"}) is None
    plan["candidates"][0]["epochs"] = 2
    plan["estimated_work_units"] = 6
    assert pilot.validate_plan(plan, cap, {"state_route", "capability"}) == "resource_budget"
    plan["candidates"][0]["fit"] = "sealed_test"
    assert pilot.validate_plan(plan, cap, {"state_route", "capability"}) == "feature_or_data_scope"


def test_narrow_c_scope_subset_and_missing_groups_stay_missing():
    data = {"splits": ["train", "test", "train"], "ids": ["x", "y", "z"], "groups": ["FD001", None, "FD004"],
            "meta": [{"source_subset": "FD001"}, {}, {"source_subset": "FD004"}], "x": np.ones((3, 2)),
            "y": np.arange(3), "sha256": "release"}
    assert r31_rul.composition("C", data)["missing_group_rows"] == 1
    selected = r31_rul.selected_fit(data, r31_rul.UNCENSORED_SCOPE)
    assert selected["ids"] == ["x", "z"] and selected["groups"] == ["FD001", "FD004"]
    assert data["ids"] == ["x", "y", "z"]


def test_rul_opportunity_requires_evidence_and_retains_risk_boundary():
    evidence = {"incumbent": {"deployed": {"rmse": 100},
                              "rul": {"validation_coverage": {"known_groups": {"D1": 100, "D2": 100}}}}}
    alternate = {"estimated_work_units": 5, "candidates": [{"family": "hgb"}]}
    assert r31_rul.opportunity({}, evidence, {"gain": 1., "eligible_locally": False}, 5, alternate)["protected"]
    assert not r31_rul.opportunity({}, evidence, {"gain": 1., "eligible_locally": True}, 5, alternate)["protected"]
    assert not r31_rul.opportunity({}, evidence, {"gain": 0., "eligible_locally": False}, 5, alternate)["protected"]
    assert not r31_rul.opportunity({}, evidence, {"gain": 1., "eligible_locally": False}, 4, alternate)["protected"]


def test_rul_feedback_includes_rmse_and_not_classification_values():
    block = r31_sequence.review_feedback({"dataset": "B", "primary_metric": "rmse", "slot": 1, "status": "validated",
                                         "spec": {}, "gain": -1.0, "expected_gain_met": False,
                                         "eligible_locally": False, "regression_feedback": {"failed_checks": ["device"]}}, 7)
    assert block["rmse_reduction"] == -1.0 and "macro_f1_gain" not in block
    assert block["failed_checks"] == ["device"] and block["outcome"] == "rejected"
