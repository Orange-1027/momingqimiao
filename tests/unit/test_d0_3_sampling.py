"""D0-3 supplement sampling formula, distribution and decision-rule tests.

The end-to-end candidates are executed by ``scripts/run_d0_3_supplement.py``
against the official packages and the accepted first-round controls.
"""

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.d0_baseline.sampling import (  # noqa: E402
    balanced_weights,
    expected_counts,
    expected_duplication,
    group_counts,
    sample_probabilities,
    summarize_sampling,
)
from zhixun_engine.tasks.d0_baseline.sampling_runner import (  # noqa: E402
    _bearing_contributions,
    _equal_weight_mean_rmse,
    decide_sampling,
)


class SamplingFormulaTest(unittest.TestCase):
    def test_capped_balanced_weights(self):
        counts = {"rare": 10, "common": 90}
        weights = balanced_weights(counts, cap=2.0)
        # raw rare = 100 / (2 * 10) = 5.0 -> capped to 2.0; raw common = 0.5556.
        self.assertEqual(weights["rare"], 2.0)
        self.assertAlmostEqual(weights["common"], 100 / (2 * 90), places=12)

    def test_probabilities_and_expected_counts(self):
        groups = ["rare"] * 10 + ["common"] * 90
        counts = group_counts(groups)
        weights = balanced_weights(counts, cap=2.0)
        probabilities = sample_probabilities(groups, weights)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
        expected = expected_counts(counts, weights, 100)
        self.assertAlmostEqual(sum(expected.values()), 100, places=9)
        self.assertGreater(expected["rare"], counts["rare"])
        self.assertLess(expected["common"], counts["common"])
        self.assertGreater(expected_duplication(counts, weights, 100)["rare"], 1.0)

    def test_summarize_sampling_reports_actual_draws_and_unique_rows(self):
        groups = ["a", "a", "b"]
        summary = summarize_sampling(
            strategy="class_balanced",
            seed=7,
            cap=2.0,
            draws=4,
            groups=groups,
            sampled_indices=[0, 0, 1, 2],
            training_rows=3,
        )
        self.assertEqual(summary["sampled_rows"], 4)
        self.assertEqual(summary["unique_rows_sampled"], 3)
        self.assertEqual(summary["duplicate_draws"], 1)
        self.assertEqual(summary["group_table"]["a"]["sampled_draws"], 3)
        self.assertEqual(summary["group_table"]["b"]["sampled_draws"], 1)
        self.assertEqual(
            sum(item["sampled_draws"] for item in summary["group_table"].values()), 4
        )
        probabilities = sample_probabilities(
            groups, balanced_weights(group_counts(groups), 2.0)
        )
        self.assertAlmostEqual(
            summary["effective_sample_size"],
            1 / sum(p * p for p in probabilities),
            places=12,
        )


def _gas_pair(candidate_f1=0.714, acetaldehyde_delta=0.10, other_delta=0.0, toluene_support=5):
    labels = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
    supports = [164, 334, 100, 109, 532, toluene_support]
    deltas = [other_delta, other_delta, other_delta, acetaldehyde_delta, other_delta, 0.0]
    groups = []
    for label, support, delta in zip(labels, supports, deltas):
        groups.append({
            "group": label, "support": support,
            "reference": {"recall": 0.5},
            "candidate": {"recall": 0.5 + delta},
            "delta": {"recall": delta},
        })
    return {
        "reference": {"macro_f1_fixed6": 0.714, "accuracy": 0.8786},
        "candidate": {"macro_f1_fixed6": candidate_f1, "accuracy": 0.88},
        "delta": {"overall": {"macro_f1_fixed6": candidate_f1 - 0.714}},
        "groups": groups,
    }


def _bearing_pair():
    table = [
        {"group": "Bearing1_4", "count": 122, "reference": {"rmse": 242.0},
         "candidate": {"rmse": 238.0}, "delta": {"rmse_relative": -0.0165}},
        {"group": "Bearing2_4", "count": 42, "reference": {"rmse": 390.8},
         "candidate": {"rmse": 380.0}, "delta": {"rmse_relative": -0.0277}},
        {"group": "Bearing3_4", "count": 1515, "reference": {"rmse": 710.8},
         "candidate": {"rmse": 650.0}, "delta": {"rmse_relative": -0.0856}},
    ]
    return {
        "reference": {"rmse": 680.0, "mae": 560.0},
        "candidate": {"rmse": 645.0, "mae": 540.0},
        "delta": {"overall": {"rmse_relative": -0.0515, "mae": -20.0}},
        "groups": {"group": table, "condition": []},
    }


class DecisionRuleTest(unittest.TestCase):
    def test_gas_balanced_recipe_beneficial_but_toluene_insufficient(self):
        decision = decide_sampling(
            "gas", _gas_pair(candidate_f1=0.716, acetaldehyde_delta=0.10),
            _gas_pair(), {},
        )
        self.assertTrue(decision["beneficial"])
        self.assertEqual(decision["carry_forward"], "YES_WORTH_LATER_SIMULATION")
        self.assertEqual(decision["d0_start"], "KEEP_OFFICIAL_ORIGINAL")
        self.assertTrue(any(item["group"] == "Toluene" for item in decision["flags"]["evidence_insufficient"]))
        self.assertGreater(decision["acetaldehyde_recall"]["delta_recall"], 0.09)

    def test_gas_no_benefit_when_f1_and_acetaldehyde_flat(self):
        decision = decide_sampling(
            "gas", _gas_pair(candidate_f1=0.714, acetaldehyde_delta=0.0),
            _gas_pair(), {},
        )
        self.assertFalse(decision["beneficial"])
        self.assertEqual(decision["carry_forward"], "NO")

    def test_gas_key_group_regression_blocks_benefit(self):
        decision = decide_sampling(
            "gas",
            _gas_pair(candidate_f1=0.717, acetaldehyde_delta=0.10, other_delta=-0.10),
            _gas_pair(), {},
        )
        self.assertFalse(decision["beneficial"])
        self.assertTrue(decision["flags"]["key_group_regressions"])

    def test_bearing_balanced_recipe_beneficial_but_small_groups_insufficient(self):
        decision = decide_sampling("bearing", _bearing_pair(), _bearing_pair(), {})
        self.assertTrue(decision["beneficial"])
        self.assertEqual(decision["carry_forward"], "YES_WORTH_LATER_SIMULATION")
        self.assertEqual(decision["d0_start"], "KEEP_OFFICIAL_ORIGINAL")
        self.assertLess(decision["equal_weight_mean_rmse"]["relative_delta"], 0)
        self.assertTrue(decision["contributions"]["gain_dominated_by_bearing3_4"])
        self.assertTrue(any(item["group"] == "Bearing1_4" for item in decision["flags"]["evidence_insufficient"]))

    def test_bearing_bearing1_4_worsening_blocks_benefit(self):
        pair = _bearing_pair()
        pair["groups"]["group"][0]["candidate"]["rmse"] = 260.0
        pair["groups"]["group"][0]["delta"]["rmse_relative"] = 0.074
        decision = decide_sampling("bearing", pair, _bearing_pair(), {})
        self.assertFalse(decision["beneficial"])


class BearingMetricHelperTest(unittest.TestCase):
    def test_equal_weight_mean_and_contributions(self):
        pair = _bearing_pair()
        table = pair["groups"]["group"]
        self.assertAlmostEqual(
            _equal_weight_mean_rmse(table, "reference"),
            (242.0 + 390.8 + 710.8) / 3,
            places=9,
        )
        contributions = _bearing_contributions(pair)
        self.assertEqual(contributions["total_rows"], 122 + 42 + 1515)
        self.assertEqual(contributions["largest_contributor"], "Bearing3_4")
        self.assertGreater(abs(contributions["largest_relative_share"]), 0.5)
        self.assertTrue(contributions["gain_dominated_by_bearing3_4"])


if __name__ == "__main__":
    unittest.main()
