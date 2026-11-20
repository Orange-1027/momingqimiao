"""Pooled RMSE promotion may trade off group risk within a bounded policy."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platform_sdk"))
from trial2_policy import bearing_promotion_gate


def evidence():
    return {"passed": False, "legal_layer1": {"passed": True},
            "layer2_adequacy": {"passed": True}, "layer3_performance": {
                "parent": {"rmse": 681.0, "severe_overestimate_rate": .25},
                "candidate": {"rmse": 613.0, "severe_overestimate_rate": .32},
                "checks": {"mae_not_worse": True, "no_per_stratum_mae_collapse": False},
                "statistics": {"bootstrap": {"delta_rmse": {"hi": -40.0}}},
            }}


def test_large_supported_pooled_gain_can_promote():
    result = bearing_promotion_gate(evidence())
    assert result["passed"]
    assert result["route"] == "pooled_rmse_tradeoff"


@pytest.mark.parametrize("failure", ("legality", "adequacy", "rmse", "mae", "bootstrap", "severe"))
def test_pooled_route_rejects_inadequate_or_risky_candidate(failure):
    risk = evidence()
    perf = risk["layer3_performance"]
    if failure == "legality":
        risk["legal_layer1"]["passed"] = False
    elif failure == "adequacy":
        risk["layer2_adequacy"]["passed"] = False
    elif failure == "rmse":
        perf["candidate"]["rmse"] = 673
    elif failure == "mae":
        perf["checks"]["mae_not_worse"] = False
    elif failure == "bootstrap":
        perf["statistics"]["bootstrap"]["delta_rmse"] = None
    else:
        perf["candidate"]["severe_overestimate_rate"] = .36
    assert not bearing_promotion_gate(risk)["passed"]


def test_pooled_support_does_not_require_two_powered_regimes():
    import numpy as np
    from eval_adequacy import layer2_adequacy_regression

    strategy = {"min_total": 100, "min_stratum_rows": 100,
                "min_stage_rows": 100, "min_powered_strata": 2}
    evidence = layer2_adequacy_regression(
        np.arange(1200), {"counts": {"one": 88, "two": 30, "three": 1082}},
        strategy=strategy)
    assert evidence["passed"]
    assert evidence["checks"]["powered_strata"] is False
    assert evidence["reported"]["measurable_strata"] == ["three"]
    assert not layer2_adequacy_regression(
        np.arange(90), {"counts": {"one": 90}}, strategy=strategy)["passed"]


def test_serious_device_regression_still_blocks_pooled_override():
    risk = evidence()
    risk["layer3_performance"]["strata"] = {
        "Bearing1_4": {"parent": {"n": 88, "rmse": 245.}, "candidate": {"rmse": 420.}},
    }
    result = bearing_promotion_gate(risk)
    assert not result["passed"]
    assert result["emergency_group_veto"] == ["Bearing1_4"]
