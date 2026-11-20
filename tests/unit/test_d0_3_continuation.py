"""D0-3 pre-registered decision rules and step-increment checks.

These tests exercise the pure decision logic only. The end-to-end candidates are
run by ``scripts/run_d0_3.py`` against the official packages and the accepted
D0-1 sealed predictions.
"""

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.d0_baseline.continuation_runner import (  # noqa: E402
    CANDIDATE_MATRIX,
    THRESHOLDS,
    _task_recommendation,
    decide_candidate,
    expected_step_increment,
)

PROTOCOL_SHA = "a" * 64


def _gas_paired(candidate_f1=0.705, recall_deltas=None, toluene_support=5):
    labels = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
    supports = [164, 334, 100, 109, 532, toluene_support]
    deltas = recall_deltas or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    groups = []
    for label, support, delta in zip(labels, supports, deltas):
        groups.append({
            "group": label,
            "support": support,
            "reference": {"recall": 0.8, "precision": 0.8, "f1": 0.8},
            "candidate": {"recall": 0.8 + delta, "precision": 0.8, "f1": 0.8},
            "delta": {"recall": delta, "f1": 0.0},
        })
    return {
        "reference": {"macro_f1_fixed6": 0.70, "accuracy": 0.87,
                      "macro_f1_present_classes": 0.70},
        "candidate": {"macro_f1_fixed6": candidate_f1, "accuracy": 0.875,
                      "macro_f1_present_classes": candidate_f1},
        "delta": {"overall": {"macro_f1_fixed6": candidate_f1 - 0.70}},
        "groups": groups,
    }


def _regression_paired(reference_rmse=100.0, candidate_rmse=98.0, group_relative=0.0,
                       overestimate_rate_pp=0.0, p95_relative=0.0):
    relative = (candidate_rmse - reference_rmse) / reference_rmse
    return {
        "reference": {"rmse": reference_rmse, "mae": reference_rmse * 0.8},
        "candidate": {"rmse": candidate_rmse, "mae": candidate_rmse * 0.8},
        "delta": {
            "overall": {
                "rmse": candidate_rmse - reference_rmse,
                "rmse_relative": relative,
                "mae": candidate_rmse * 0.8 - reference_rmse * 0.8,
                "overestimate_rate_pp": overestimate_rate_pp,
                "positive_error_p95_relative": p95_relative,
            }
        },
        "groups": {
            "group": [
                {"group": "Bearing1_4", "count": 560,
                 "reference": {"rmse": reference_rmse}, "candidate": {"rmse": candidate_rmse},
                 "delta": {"rmse_relative": group_relative}},
                {"group": "Bearing2_4", "count": 559,
                 "reference": {"rmse": reference_rmse}, "candidate": {"rmse": candidate_rmse},
                 "delta": {"rmse_relative": 0.0}},
                {"group": "Bearing3_4", "count": 560,
                 "reference": {"rmse": reference_rmse}, "candidate": {"rmse": candidate_rmse},
                 "delta": {"rmse_relative": 0.0}},
            ],
            "condition": [],
        },
    }


class StepIncrementTest(unittest.TestCase):
    def test_registered_increments_match_ceil_train_rows_over_batch(self):
        self.assertEqual(expected_step_increment(445, 128), 4)
        self.assertEqual(expected_step_increment(7032, 128), 55)
        self.assertEqual(expected_step_increment(113089, 256), 442)
        for slug, spec in CANDIDATE_MATRIX.items():
            self.assertEqual(spec["expected_increment"],
                             expected_step_increment(
                                 {"gas": 445, "bearing": 7032, "engine": 113089}[slug],
                                 {"gas": 128, "bearing": 128, "engine": 256}[slug],
                             ))


class GasDecisionTest(unittest.TestCase):
    def test_improved_when_primary_gain_and_no_key_group_regression(self):
        decision = decide_candidate(
            "gas", _gas_paired(candidate_f1=0.706), THRESHOLDS["gas"], PROTOCOL_SHA
        )
        self.assertEqual(decision["status"], "IMPROVED")
        self.assertEqual(decision["flags"]["key_group_regressions"], [])
        self.assertEqual(decision["flags"]["evidence_insufficient"][0]["group"], "Toluene")
        self.assertEqual(decision["conclusion"], "IMPROVED_BUT_EVIDENCE_INSUFFICIENT_KEEP_ORIGINAL")

    def test_key_group_recall_drop_overrides_primary_improvement(self):
        deltas = [-0.10, 0.0, 0.0, 0.0, 0.0, 0.0]
        decision = decide_candidate(
            "gas", _gas_paired(candidate_f1=0.71, recall_deltas=deltas),
            THRESHOLDS["gas"], PROTOCOL_SHA,
        )
        self.assertEqual(decision["status"], "REGRESSED")
        self.assertTrue(decision["flags"]["key_group_regressions"])

    def test_no_material_change_within_threshold(self):
        decision = decide_candidate(
            "gas", _gas_paired(candidate_f1=0.7005), THRESHOLDS["gas"], PROTOCOL_SHA
        )
        self.assertEqual(decision["status"], "NO_MATERIAL_CHANGE")
        self.assertEqual(decision["conclusion"], "KEEP_ORIGINAL")


class RegressionDecisionTest(unittest.TestCase):
    def test_bearing_improved_below_minus_one_percent(self):
        decision = decide_candidate(
            "bearing", _regression_paired(candidate_rmse=98.0),
            THRESHOLDS["bearing"], PROTOCOL_SHA,
        )
        self.assertEqual(decision["status"], "IMPROVED")
        self.assertLess(decision["primary"]["relative_delta"], 0)
        self.assertEqual(decision["conclusion"], "CANDIDATE_BETTER_RETAIN_FOR_NEXT_ROUND")

    def test_bearing_key_group_regression_flags(self):
        paired = _regression_paired(candidate_rmse=98.0, group_relative=0.03)
        decision = decide_candidate("bearing", paired, THRESHOLDS["bearing"], PROTOCOL_SHA)
        self.assertEqual(decision["status"], "REGRESSED")
        self.assertTrue(decision["flags"]["key_group_regressions"])

    def test_engine_improved_but_overestimate_risk_flags(self):
        paired = _regression_paired(candidate_rmse=98.0, overestimate_rate_pp=3.0)
        decision = decide_candidate("engine", paired, THRESHOLDS["engine"], PROTOCOL_SHA)
        self.assertEqual(decision["status"], "REGRESSED")
        self.assertTrue(decision["flags"]["risk_flags"])

    def test_engine_positive_error_p95_risk_flags(self):
        paired = _regression_paired(candidate_rmse=98.0, p95_relative=0.10)
        decision = decide_candidate("engine", paired, THRESHOLDS["engine"], PROTOCOL_SHA)
        self.assertEqual(decision["status"], "REGRESSED")


class RecommendationTest(unittest.TestCase):
    def _candidate(self, experiment_id, status, delta, relative=None):
        primary = {"delta": delta}
        if relative is not None:
            primary["relative_delta"] = relative
        return {
            "experiment_id": experiment_id,
            "learning_rate": 0.001,
            "decision": {"status": status, "primary": primary,
                         "flags": {"key_group_regressions": [], "risk_flags": [],
                                   "evidence_insufficient": []}},
        }

    def test_improved_candidate_recommends_extension(self):
        candidates = [self._candidate("c1", "IMPROVED", 0.003),
                      self._candidate("c2", "NO_MATERIAL_CHANGE", 0.0005)]
        recommendation = _task_recommendation(
            "gas", candidates, {"thresholds": {"gas": THRESHOLDS["gas"]}}
        )
        self.assertEqual(recommendation["recommendation"], "EXTEND_TO_3_EPOCHS")
        self.assertEqual(recommendation["best_candidate"], "c1")

    def test_weak_signal_requires_both_directions(self):
        candidates = [self._candidate("c1", "NO_MATERIAL_CHANGE", 0.0006),
                      self._candidate("c2", "NO_MATERIAL_CHANGE", 0.0007)]
        recommendation = _task_recommendation(
            "gas", candidates, {"thresholds": {"gas": THRESHOLDS["gas"]}}
        )
        self.assertEqual(recommendation["recommendation"], "WEAK_SIGNAL_CONFIRM_WITH_3_EPOCHS")

    def test_no_signal_keeps_original(self):
        candidates = [self._candidate("c1", "NO_MATERIAL_CHANGE", -0.001),
                      self._candidate("c2", "REGRESSED", -0.003)]
        recommendation = _task_recommendation(
            "gas", candidates, {"thresholds": {"gas": THRESHOLDS["gas"]}}
        )
        self.assertEqual(recommendation["recommendation"], "KEEP_ORIGINAL")


if __name__ == "__main__":
    unittest.main()
