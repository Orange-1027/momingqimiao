"""Regression coverage for the opt-in Macro-F1 promotion route."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platform_sdk"))
from trial2_policy import gas_promotion_gate


def evidence():
    return {
        "passed": False,
        "parent": {class_name: {"support": 40, "recall": .70}
                   for class_name in ("gas", "gas_2", "gas_3")},
        "candidate": {class_name: {"recall": .40}
                      for class_name in ("gas", "gas_2", "gas_3")},
        "macro_f1_gain": .040,
        "layer1_legality": {"passed": True},
        "layer2_adequacy": {"passed": True, "total_support": 120, "identifiable_classes": 4,
                            "checks": {"no_fit_validation_id_overlap": True,
                                       "projection_identity_consistent": True}},
        "layer3_performance": {"passed": False, "checks": {"fixed6_gain_ci_positive": True}},
    }


def test_significant_f1_can_override_a_recall_drop():
    risk = evidence()
    assert not gas_promotion_gate(risk, "historical")["passed"]
    relaxed = gas_promotion_gate(risk, "teammate_f1")
    assert relaxed["passed"] and relaxed["route"] == "f1_tradeoff"
    assert not relaxed["strict_5pp"]


@pytest.mark.parametrize("failure", ("collapse", "overlap", "unverified", "legality", "small_gain", "ci"))
def test_tradeoff_keeps_hard_rejections(failure):
    risk = evidence()
    if failure == "collapse":
        risk["candidate"]["gas"]["recall"] = .025
    elif failure in ("overlap", "unverified"):
        risk["layer2_adequacy"]["checks"]["no_fit_validation_id_overlap"] = (
            False if failure == "overlap" else None)
    elif failure == "legality":
        risk["layer1_legality"]["passed"] = False
    elif failure == "small_gain":
        risk["macro_f1_gain"] = .019
    else:
        risk["layer3_performance"]["checks"]["fixed6_gain_ci_positive"] = False
    assert not gas_promotion_gate(risk, "teammate_f1")["passed"]
