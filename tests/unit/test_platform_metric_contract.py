"""Mock coverage for the A/B/C candidate scoring and promotion contract.

No training, Gateway or network is involved: these tests pin the metric
definitions, the paired public gates and the host/local consistency rule.
"""
import math
from pathlib import Path
import sys
import unittest

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

from round_decision import (a_metric_definition, candidate_guard, metric_diagnostic,
                            public_gate, summary_metrics)


def nasa_score(errors):
    """C score from error e = prediction - target (underestimate is cheaper)."""
    return sum(math.expm1(-error / 13) if error < 0 else math.expm1(error / 10)
               for error in errors)


def observed_macro_f1(f1_by_class, present):
    """Observed-class mean: denominator is the classes seen in truth or prediction."""
    return sum(f1_by_class[index] for index in present) / len(present)


def fixed6_macro_f1(f1_by_class):
    """Fixed-six mean: denominator is always six; absent classes contribute zero."""
    return sum(f1_by_class) / 6


class SummaryMetricsTests(unittest.TestCase):
    def test_keeps_observed_and_fixed6_macro_f1(self):
        summary = summary_metrics({"macro_f1": 0.7, "macro_f1_fixed6": 0.6,
                                   "accuracy": 0.8, "severe_miss_rate": 0.1})
        self.assertEqual(summary, {"macro_f1": 0.7, "macro_f1_fixed6": 0.6, "accuracy": 0.8})

    def test_boundary_values_are_kept(self):
        value = {"macro_f1": 1, "macro_f1_fixed6": 0, "accuracy": 1.0,
                 "rmse": 0, "mae": 0.0, "nasa_score": 4.2e10}
        self.assertEqual(summary_metrics(value), value)

    def test_out_of_range_probabilities_are_dropped(self):
        for key in ("macro_f1", "macro_f1_fixed6", "accuracy"):
            with self.subTest(key=key):
                self.assertEqual(summary_metrics({key: 1.0001}), {})
                self.assertEqual(summary_metrics({key: -0.001}), {})

    def test_non_numeric_and_boolean_values_are_dropped(self):
        self.assertEqual(summary_metrics({"macro_f1": "0.5", "accuracy": True,
                                          "macro_f1_fixed6": None}), {})

    def test_non_finite_and_huge_values_are_dropped(self):
        value = {"rmse": 10**400, "mae": -1, "nasa_score": float("inf"),
                 "macro_f1": float("nan"), "macro_f1_fixed6": float("-inf")}
        self.assertEqual(summary_metrics(value), {})

    def test_non_mapping_returns_empty(self):
        self.assertEqual(summary_metrics(None), {})
        self.assertEqual(summary_metrics([("macro_f1", 0.6)]), {})


class ALocalGateTests(unittest.TestCase):
    def test_fixed6_is_used_when_both_sides_have_it(self):
        before = {"macro_f1": 0.700, "macro_f1_fixed6": 0.600, "accuracy": 0.800}
        after = {"macro_f1": 0.702, "macro_f1_fixed6": 0.610, "accuracy": 0.800}
        self.assertTrue(public_gate("A", before, after))

    def test_fixed6_regression_is_rejected_even_if_observed_improves(self):
        before = {"macro_f1": 0.700, "macro_f1_fixed6": 0.600, "accuracy": 0.800}
        after = {"macro_f1": 0.800, "macro_f1_fixed6": 0.599, "accuracy": 0.800}
        self.assertFalse(public_gate("A", before, after))

    def test_observed_regression_is_rejected_when_fixed6_improves(self):
        before = {"macro_f1": 0.700, "macro_f1_fixed6": 0.600, "accuracy": 0.800}
        after = {"macro_f1": 0.690, "macro_f1_fixed6": 0.610, "accuracy": 0.800}
        self.assertFalse(public_gate("A", before, after))

    def test_accuracy_drop_is_rejected(self):
        before = {"macro_f1": 0.700, "macro_f1_fixed6": 0.600, "accuracy": 0.800}
        after = {"macro_f1": 0.720, "macro_f1_fixed6": 0.620, "accuracy": 0.799}
        self.assertFalse(public_gate("A", before, after))

    def test_accuracy_may_hold_but_not_drop(self):
        before = {"macro_f1": 0.70, "accuracy": 0.80}
        after = {"macro_f1": 0.71, "accuracy": 0.80}
        self.assertTrue(public_gate("A", before, after))

    def test_falls_back_to_observed_when_fixed6_is_missing_on_one_side(self):
        before = {"macro_f1": 0.60, "accuracy": 0.70}
        after = {"macro_f1": 0.61, "macro_f1_fixed6": 0.55, "accuracy": 0.70}
        self.assertTrue(public_gate("A", before, after))
        self.assertFalse(public_gate("A", after, before))

    def test_equal_metrics_are_not_an_improvement(self):
        before = {"macro_f1": 0.60, "accuracy": 0.70}
        self.assertFalse(public_gate("A", before, dict(before)))

    def test_incomplete_or_invalid_metrics_are_rejected(self):
        complete = {"macro_f1": 0.60, "accuracy": 0.70}
        self.assertFalse(public_gate("A", complete, {"macro_f1": 0.61}))
        self.assertFalse(public_gate("A", complete, {"macro_f1": float("nan"), "accuracy": 0.70}))
        self.assertFalse(public_gate("A", complete, None))


class FixedSixDefinitionTests(unittest.TestCase):
    def test_missing_class_keeps_fixed6_denominator_at_six(self):
        # Class 0 is absent from this validation split, so its F1 is zero.
        f1_by_class = [0.0, 0.8, 0.7, 0.6, 0.5, 0.4]
        present = (1, 2, 3, 4, 5)
        observed = observed_macro_f1(f1_by_class, present)
        fixed6 = fixed6_macro_f1(f1_by_class)
        self.assertAlmostEqual(observed, 0.6)   # denominator five
        self.assertAlmostEqual(fixed6, 0.5)     # denominator six, absent class counts zero
        self.assertLess(fixed6, observed)

    def test_both_sides_use_the_same_definition_across_a_missing_class(self):
        before = {"macro_f1": 0.60, "macro_f1_fixed6": 0.50, "accuracy": 0.75}
        after = {"macro_f1": 0.61, "macro_f1_fixed6": 0.55, "accuracy": 0.75}
        self.assertTrue(public_gate("A", before, after))

    def test_fixed6_is_stricter_than_observed_for_an_absent_class(self):
        before = {"macro_f1": 0.60, "macro_f1_fixed6": 0.50, "accuracy": 0.75}
        after = {"macro_f1": 0.62, "macro_f1_fixed6": 0.49, "accuracy": 0.75}
        self.assertFalse(public_gate("A", before, after))


class RegressionGateTests(unittest.TestCase):
    def test_b_requires_strict_rmse_drop_and_no_mae_rise(self):
        before = {"rmse": 10.0, "mae": 8.0}
        self.assertTrue(public_gate("B", before, {"rmse": 9.9, "mae": 8.0}))
        self.assertTrue(public_gate("B", before, {"rmse": 9.9, "mae": 7.0}))
        self.assertFalse(public_gate("B", before, {"rmse": 10.0, "mae": 8.0}))
        self.assertFalse(public_gate("B", before, {"rmse": 10.1, "mae": 7.0}))
        self.assertFalse(public_gate("B", before, {"rmse": 9.9, "mae": 8.1}))
        self.assertFalse(public_gate("B", before, {"rmse": 9.9}))

    def test_c_requires_nasa_not_to_rise(self):
        before = {"rmse": 56.2, "mae": 41.3, "nasa_score": 50.0}
        self.assertTrue(public_gate("C", before, {"rmse": 50.0, "mae": 40.0, "nasa_score": 49.0}))
        self.assertTrue(public_gate("C", before, {"rmse": 50.0, "mae": 40.0, "nasa_score": 50.0}))
        self.assertFalse(public_gate("C", before, {"rmse": 50.0, "mae": 40.0, "nasa_score": 51.0}))
        self.assertFalse(public_gate("C", before, {"rmse": 50.0, "mae": 40.0}))

    def test_c_rmse_improvement_with_nasa_regression_is_rejected(self):
        # The report records this C pattern: RMSE improves while NASA grows.
        before = {"rmse": 56.225925, "mae": 41.286567, "nasa_score": 8.5206e9}
        after = {"rmse": 55.9, "mae": 41.0, "nasa_score": 8.9600e9}
        self.assertFalse(public_gate("C", before, after))
        self.assertTrue(public_gate("C", before, {**after, "nasa_score": 8.5206e9}))

    def test_c_nasa_formula_penalises_overestimation_more(self):
        self.assertAlmostEqual(nasa_score([-10.0]), math.expm1(10 / 13))
        self.assertAlmostEqual(nasa_score([10.0]), math.expm1(10 / 10))
        self.assertGreater(nasa_score([10.0]), nasa_score([-10.0]))
        # A 13-cycle underestimate costs exactly the same as a 10-cycle overestimate.
        self.assertAlmostEqual(nasa_score([-13.0]), nasa_score([10.0]))
        self.assertAlmostEqual(nasa_score([-13.0, 10.0]), 2 * math.expm1(1.0))

    def test_non_finite_regression_metrics_are_rejected(self):
        before = {"rmse": 10.0, "mae": 8.0}
        self.assertFalse(public_gate("B", before, {"rmse": float("nan"), "mae": 7.0}))
        self.assertFalse(public_gate("B", before, {"rmse": float("inf"), "mae": 7.0}))


class HostLocalConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.parent = {"macro_f1": 0.60, "accuracy": 0.70}
        self.local = {"macro_f1": 0.61, "accuracy": 0.71}

    def test_host_observed_definition_is_accepted(self):
        self.assertEqual(candidate_guard("A", self.parent, self.local, self.local), (True, None))
        self.assertEqual(a_metric_definition(self.local, self.local), "macro_f1")

    def test_host_fixed6_definition_is_accepted(self):
        local = {"macro_f1": 0.68, "macro_f1_fixed6": 0.61, "accuracy": 0.71}
        host = {"macro_f1": 0.61, "accuracy": 0.71}
        self.assertEqual(a_metric_definition(host, local), "macro_f1_fixed6")
        self.assertEqual(candidate_guard("A", self.parent, local, host), (True, None))

    def test_true_host_local_disagreement_is_rejected(self):
        local = {"macro_f1": 0.68, "macro_f1_fixed6": 0.61, "accuracy": 0.71}
        host = {"macro_f1": 0.62, "accuracy": 0.71}
        self.assertIsNone(a_metric_definition(host, local))
        self.assertEqual(candidate_guard("A", self.parent, local, host),
                         (False, "host_local_metrics_disagree"))

    def test_accuracy_disagreement_is_rejected(self):
        host = {"macro_f1": 0.61, "accuracy": 0.72}
        self.assertEqual(candidate_guard("A", self.parent, self.local, host),
                         (False, "host_local_metrics_disagree"))

    def test_host_metrics_missing(self):
        for host in ({}, {"macro_f1": 0.61}, {"accuracy": 0.71},
                     {"macro_f1": "0.61", "accuracy": 0.71}):
            with self.subTest(host=host):
                self.assertEqual(candidate_guard("A", self.parent, self.local, host),
                                 (False, "host_metrics_missing"))

    def test_local_metrics_missing(self):
        for parent, local in (({}, self.local), (self.parent, {}),
                              (self.parent, {"macro_f1": 0.61}),
                              (self.parent, None)):
            with self.subTest(parent=parent, local=local):
                self.assertEqual(candidate_guard("A", parent, local, self.local),
                                 (False, "local_metrics_missing"))

    def test_public_guard_rejected_reason_is_preserved(self):
        equal = {"macro_f1": 0.60, "accuracy": 0.70}
        self.assertEqual(candidate_guard("A", equal, equal, equal),
                         (False, "public_guard_rejected"))

    def test_b_and_c_consistency(self):
        parent = {"rmse": 10.0, "mae": 8.0}
        local = {"rmse": 9.0, "mae": 8.0}
        self.assertEqual(candidate_guard("B", parent, local, local), (True, None))
        self.assertEqual(candidate_guard("B", parent, local, {"rmse": 9.0, "mae": 8.5}),
                         (False, "host_local_metrics_disagree"))
        parent_c = {"rmse": 10.0, "mae": 8.0, "nasa_score": 50.0}
        local_c = {"rmse": 9.0, "mae": 8.0, "nasa_score": 49.0}
        self.assertEqual(candidate_guard("C", parent_c, local_c, local_c), (True, None))
        self.assertEqual(candidate_guard("C", parent_c, local_c,
                                         {"rmse": 9.0, "mae": 8.0, "nasa_score": 50.1}),
                         (False, "host_local_metrics_disagree"))

    def test_definition_helper_tolerates_non_mappings(self):
        self.assertIsNone(a_metric_definition(None, {}))
        self.assertIsNone(a_metric_definition({"macro_f1": 0.6}, None))


class MetricDiagnosticTests(unittest.TestCase):
    def test_preserves_existing_keys(self):
        raw = {"macro_f1": 0.6, "accuracy": 0.7, "unknown": 3, "bad key!": 1}
        diagnostic = metric_diagnostic("A", raw, summary_metrics(raw))
        self.assertEqual(diagnostic["host_metrics_type"], "dict")
        self.assertEqual(diagnostic["host_metric_fields"],
                         {"accuracy": "float", "macro_f1": "float", "unknown": "int"})
        self.assertEqual(diagnostic["missing_or_invalid_host_metrics"], [])

    def test_reports_metric_definitions_and_projection(self):
        projection = {"sha256": "abc", "rows": 128, "source": "host"}
        local = {"macro_f1": 0.61, "accuracy": 0.71}
        raw = {"macro_f1": 0.6, "accuracy": 0.7}
        diagnostic = metric_diagnostic("A", raw, summary_metrics(raw),
                                       local_metrics=local, projection=projection)
        self.assertEqual(diagnostic["official_metric_keys"], ["macro_f1", "accuracy"])
        self.assertEqual(diagnostic["local_metric_keys_present"], ["macro_f1", "accuracy"])
        self.assertEqual(diagnostic["projection"], projection)
        self.assertIs(diagnostic["host_projection_verifiable"], False)
        definitions = diagnostic["metric_definitions"]
        self.assertEqual(definitions["observed_class_macro_f1"], "macro_f1")
        self.assertEqual(definitions["fixed6_macro_f1"], "macro_f1_fixed6")
        self.assertEqual(definitions["primary"], "macro_f1")
        self.assertFalse(definitions["fixed6_available_in_host"])

    def test_detects_a_fixed6_host_definition(self):
        raw = {"macro_f1": 0.62, "macro_f1_fixed6": 0.62, "accuracy": 0.7}
        local = {"macro_f1": 0.68, "macro_f1_fixed6": 0.62, "accuracy": 0.71}
        diagnostic = metric_diagnostic("A", raw, summary_metrics(raw), local_metrics=local)
        self.assertEqual(diagnostic["local_metric_keys_present"],
                         ["macro_f1", "macro_f1_fixed6", "accuracy"])
        definitions = diagnostic["metric_definitions"]
        self.assertEqual(definitions["primary"], "macro_f1_fixed6")
        self.assertTrue(definitions["fixed6_available_in_host"])
        self.assertTrue(definitions["observed_class_available_in_host"])

    def test_missing_host_metrics_are_named(self):
        diagnostic = metric_diagnostic("A", None, summary_metrics(None))
        self.assertEqual(diagnostic["host_metrics_type"], "NoneType")
        self.assertEqual(diagnostic["host_metric_fields"], {})
        self.assertEqual(diagnostic["missing_or_invalid_host_metrics"],
                         ["macro_f1", "accuracy"])
        self.assertIsNone(diagnostic["projection"])
        self.assertIs(diagnostic["host_projection_verifiable"], False)

    def test_legacy_three_argument_call_is_supported(self):
        raw = {"rmse": 9.5, "mae": 7.5, "nasa_score": 50.0}
        diagnostic = metric_diagnostic("C", raw, summary_metrics(raw))
        self.assertEqual(diagnostic["official_metric_keys"],
                         ["rmse", "mae", "nasa_score"])
        self.assertEqual(diagnostic["local_metric_keys_present"], [])
        self.assertIsNone(diagnostic["projection"])
        self.assertEqual(diagnostic["metric_definitions"]["primary"], "rmse")
        self.assertEqual(diagnostic["metric_definitions"]["auxiliary"], ["mae", "nasa_score"])
        self.assertFalse(diagnostic["metric_definitions"]["fixed6_available_in_host"])

    def test_host_metric_fields_are_bounded_names_only(self):
        raw = {f"field_{index}": index for index in range(40)}
        diagnostic = metric_diagnostic("B", raw, summary_metrics(raw))
        self.assertEqual(len(diagnostic["host_metric_fields"]), 24)
        self.assertTrue(all(isinstance(value, str)
                            for value in diagnostic["host_metric_fields"].values()))


if __name__ == "__main__":
    unittest.main()
