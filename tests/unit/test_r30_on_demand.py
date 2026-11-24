"""R30 on-demand continuation: switch, applicability and pre-training policy.

The policy is a pure function of the round's own records and measured parent
evidence, so every branch is exercised here without Docker or the host.
"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

import on_demand

PARENT_SHA = "a" * 64
OTHER_SHA = "b" * 64
PARENT_FILES = {"checkpoint.npz": "sha256:" + PARENT_SHA}
FIT = "sha256:" + "1" * 64
OTHER_FIT = "sha256:" + "3" * 64
VALIDATION = "sha256:" + "2" * 64
OTHER_VALIDATION = "sha256:" + "4" * 64
RECIPE = {"arm": "r25_b_rul_stratified", "options": {"epochs": 2},
          "final_validation_only": True, "gas_recipe": "legacy", "r25_mode": "fixed",
          "training_steps": "off", "history": "off", "r27_mode": "fixed",
          "aux_enabled": False, "aux_family": "mlp_sqrt_ens3", "aux_space": "raw"}
OBSERVED = {"status": "OBSERVED", "signals": ["NO_CLEAR_SHIFT"]}
INHERITANCE = {"status": "MATCH", "optimizer_verified": True}
CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def metrics(dataset, **overrides):
    base = {"A": {"macro_f1": 0.71, "macro_f1_fixed6": 0.71, "accuracy": 0.88},
            "B": {"rmse": 655.3, "mae": 540.4, "severe_overestimate_rate": 0.1537},
            "C": {"rmse": 47.0, "mae": 33.0, "nasa_score": 1.5e9,
                  "severe_overestimate_rate": 0.12}}[dataset]
    return {**base, **overrides}


def classes(recall=0.9, support=100):
    return {name: {"support": support, "predicted_support": support, "true_positive": 90,
                   "precision": 0.9, "recall": recall, "f1": 0.9} for name in CLASSES}


def rejection(dataset, **overrides):
    """One completed round that trained from ``parent`` and was guard-rejected."""
    reason = {"A": "gas_performance_risk", "B": "per_device_degradation",
              "C": "regression_performance_risk"}[dataset]
    record = {
        "round": 1, "candidate_artifact_id": "cand-1", "parent_artifact_id": "parent",
        "selected_artifact_id": "parent", "parent_checkpoint_sha256": PARENT_SHA,
        "deterministic_guard_passed": False, "candidate_guard_reason": reason,
        "experiment": {"training_action": "TRAIN", "selection_action": "KEEP"},
        "on_demand": {"action": "TRAIN", "reason": "first_round", "fit_sha256": FIT,
                      "validation_sha256": VALIDATION, "parent_files": dict(PARENT_FILES),
                      "parent_metrics": metrics(dataset),
                      "parent_classes": classes() if dataset == "A" else None,
                      "recipe": RECIPE},
    }
    if dataset == "A":
        record["gas_key_class_risk"] = {"decision": "PERFORMANCE_REJECT"}
    else:
        record["regression_layer_risk"] = {
            "decision": "PERFORMANCE_REJECT",
            "layer3_performance": {"parent": metrics(dataset), "candidate": metrics(dataset)}}
    record.update(overrides)
    return record


def promotion(dataset, **overrides):
    """One completed round whose candidate became the current parent."""
    record = rejection(dataset, candidate_artifact_id="cand-9",
                       selected_artifact_id="cand-9", checkpoint_sha256=PARENT_SHA,
                       parent_checkpoint_sha256=OTHER_SHA,
                       deterministic_guard_passed=True, candidate_guard_reason=None,
                       experiment={"training_action": "TRAIN", "selection_action": "PROMOTE"})
    record["on_demand"] = {**record["on_demand"], "parent_sha256": OTHER_SHA,
                           "parent_files": {"checkpoint.npz": "sha256:" + OTHER_SHA}}
    record.update(overrides)
    return record


def wait_record(dataset, round_index=2, **overrides):
    """A round this policy skipped: parent kept, its own assessment said WAIT."""
    record = rejection(dataset, round=round_index, candidate_artifact_id=None,
                       selected_artifact_id="parent",
                       deterministic_guard_passed=False, candidate_guard_reason=None,
                       wait_no_candidate=True, recommendation="WAIT",
                       experiment={"training_action": "WAIT", "selection_action": "KEEP"})
    record.pop("gas_key_class_risk", None)
    record.pop("regression_layer_risk", None)
    record["on_demand"] = {**record["on_demand"], "action": "WAIT",
                           "reason": on_demand.WAIT_REASONS[dataset]}
    record.update(overrides)
    return record


def aborted_record(dataset, round_index=2, **overrides):
    """A round whose training attempt was aborted; the parent was retained."""
    record = rejection(dataset, round=round_index, candidate_artifact_id=None,
                       selected_artifact_id="parent", candidate_guard_reason=None,
                       wait_no_candidate=True, recommendation="WAIT",
                       experiment={"training_action": "TRAIN_ABORTED",
                                   "selection_action": "KEEP",
                                   "training_attempt": {"recipe": RECIPE["arm"],
                                                        "fit_options": {"epochs": 1}}})
    record.pop("gas_key_class_risk", None)
    record.pop("regression_layer_risk", None)
    record["on_demand"] = {**record["on_demand"], "action": "TRAIN",
                           "reason": "first_round"}
    record.update(overrides)
    return record


def assess(dataset, records, **overrides):
    arguments = {"dataset": dataset, "observation": dict(OBSERVED), "prior_records": records,
                 "inheritance": dict(INHERITANCE), "fit_sha256": FIT,
                 "validation_sha256": VALIDATION, "parent_sha256": PARENT_SHA,
                 "parent_files": dict(PARENT_FILES), "parent_metrics": metrics(dataset),
                 "parent_classes": classes() if dataset == "A" else None,
                 "recipe": dict(RECIPE)}
    arguments.update(overrides)
    return on_demand.assess(**arguments)


class SwitchTests(unittest.TestCase):
    def test_default_is_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(on_demand.ENV, None)
            self.assertEqual({"on_demand": False, "on_demand_source": "default",
                              "on_demand_raw": None}, on_demand.switch())

    def test_explicit_values(self):
        for raw, expected in (("1", True), ("on", True), (" TRUE ", True),
                              ("0", False), ("off", False), ("False", False)):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {on_demand.ENV: raw}):
                state = on_demand.switch()
                self.assertIs(state["on_demand"], expected)
                self.assertEqual("env", state["on_demand_source"])
                self.assertEqual(raw, state["on_demand_raw"])

    def test_unknown_value_fails_fast(self):
        with mock.patch.dict(os.environ, {on_demand.ENV: "maybe"}):
            with self.assertRaises(ValueError):
                on_demand.switch()


class PlanTests(unittest.TestCase):
    policy = {"training_policy": "legacy", "r25_mode": "fixed"}
    r25 = {"r25_applied": True}

    def test_each_precondition(self):
        cases = {
            "switch_off": (False, "legacy", "fixed", {"r25_applied": True}, "arm", None),
            "training_policy_not_legacy": (True, "qwen", "fixed", {"r25_applied": True}, "arm", None),
            "r25_mode_not_fixed": (True, "legacy", "rule", {"r25_applied": True}, "arm", None),
            "continuation_arm_not_frozen_default": (True, "legacy", "fixed", {}, "arm", None),
            "no_frozen_continuation_arm": (True, "legacy", "fixed", {"r25_applied": True}, "static", None),
            "history_replay_active": (True, "legacy", "fixed", {"r25_applied": True}, "arm", {"pool": 1}),
        }
        for reason, (enabled, training, mode, r25, arm, history) in cases.items():
            with self.subTest(reason=reason), \
                    mock.patch.dict(os.environ, {on_demand.ENV: "1" if enabled else "0"}):
                result = on_demand.plan("C", {"training_policy": training, "r25_mode": mode},
                                        r25, arm, history)
                self.assertEqual(reason, result["reason"])
                self.assertIs(result["applicable"], reason == "enabled")

    def test_enabled_echoes_policy_family(self):
        with mock.patch.dict(os.environ, {on_demand.ENV: "1"}):
            self.assertEqual("prior_normal_rejection",
                             on_demand.plan("A", self.policy, self.r25, "arm", None)["on_demand_policy"])
            self.assertEqual("stable_parent",
                             on_demand.plan("C", self.policy, self.r25, "arm", None)["on_demand_policy"])
            self.assertTrue(on_demand.plan("B", self.policy, self.r25, "arm", None)["applicable"])


class PriorNormalRejectionTests(unittest.TestCase):
    """A and B: skip only a re-verified, already measured normal rejection."""

    def test_first_round_trains(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                self.assertEqual("first_round", assess(dataset, [])["reason"])

    def test_unverified_parent_identity_trains(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                result = assess(dataset, [rejection(dataset)],
                                inheritance={"status": "MISMATCH"})
                self.assertEqual("parent_identity_unverified", result["reason"])

    def test_no_prior_training_record(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                result = assess(dataset, [wait_record(dataset)])
                self.assertEqual("no_prior_training_record", result["reason"])

    def test_promotion_reference_always_trains(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                self.assertEqual("no_prior_normal_rejection",
                                 assess(dataset, [promotion(dataset)])["reason"])

    def test_insufficient_evidence_rejection_is_not_a_reason_to_skip(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                record = rejection(dataset)
                record["candidate_guard_reason"] = (
                    "gas_evidence_insufficient" if dataset == "A" else "regression_evidence_insufficient")
                self.assertEqual("no_prior_normal_rejection", assess(dataset, [record])["reason"])

    def test_abnormal_previous_round_forces_training(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                aborted = wait_record(dataset, experiment={"training_action": "TRAIN_ABORTED",
                                                           "selection_action": "KEEP"})
                self.assertEqual("previous_round_training_aborted",
                                 assess(dataset, [rejection(dataset), aborted])["reason"])

    def test_aborted_training_attempt_forces_retraining(self):
        """An aborted attempt ends with the parent retained, but it is not a skip."""
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                result = assess(dataset, [rejection(dataset), aborted_record(dataset)])
                self.assertEqual(("TRAIN", "previous_round_training_aborted"),
                                 (result["action"], result["reason"]))

    def test_abnormal_fallback_wait_forces_retraining(self):
        """A safety fallback also keeps the parent, but proves nothing about the next try."""
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                fallback = wait_record(dataset)
                fallback.pop("on_demand")
                result = assess(dataset, [rejection(dataset), fallback])
                self.assertEqual(("TRAIN", "previous_round_not_clean_wait"),
                                 (result["action"], result["reason"]))

    def test_parent_change_forces_training(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                self.assertEqual("parent_changed",
                                 assess(dataset, [rejection(dataset)],
                                        parent_sha256=OTHER_SHA,
                                        parent_files={"checkpoint.npz": "sha256:" + OTHER_SHA})["reason"])

    def test_missing_reference_assessment_forces_training(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                record = rejection(dataset)
                record["on_demand"] = {}
                self.assertEqual("reference_assessment_missing",
                                 assess(dataset, [record])["reason"])

    def test_projection_and_recipe_changes_force_training(self):
        cases = {"training_projection_changed": {"fit_sha256": OTHER_FIT},
                 "validation_projection_changed": {"validation_sha256": OTHER_VALIDATION},
                 "effective_recipe_changed": {"recipe": {**RECIPE, "options": {"epochs": 5}}},
                 "parent_validation_insufficient": {
                     "observation": {"status": "UNAVAILABLE"},
                     "parent_metrics": {"rmse": 1.0}},
                 "drift_or_insufficient_comparison": {
                     "observation": {"status": "OBSERVED", "signals": ["FEATURE_SHIFT"]}}}
        for dataset in ("A", "B"):
            for reason, overrides in cases.items():
                with self.subTest(dataset=dataset, reason=reason):
                    self.assertEqual(reason, assess(dataset, [rejection(dataset)], **overrides)["reason"])

    def test_aux_enablement_is_part_of_the_recipe(self):
        enabled = {**RECIPE, "aux_enabled": True}
        record = rejection("B")
        with self.subTest("changed aux plan"):
            # The reference round ran without the auxiliary family; this round
            # would run with it, so the recipe is new and the round trains.
            self.assertEqual("effective_recipe_changed",
                             assess("B", [record], recipe=enabled)["reason"])
        reference = {**record, "on_demand": {**record["on_demand"], "recipe": enabled}}
        with self.subTest("planned aux build failed"):
            reference["r27"] = {"plan": {"enabled": True}, "attached": False,
                                "reason": "aux_build_failed:MemoryError"}
            self.assertEqual("previous_aux_training_not_verified",
                             assess("B", [reference], recipe=enabled)["reason"])
        with self.subTest("aux was not planned at all"):
            reference["r27"] = {"plan": {"enabled": False}, "attached": False,
                                "reason": "before_registered_start_round"}
            self.assertEqual("previous_aux_training_not_verified",
                             assess("B", [reference], recipe=enabled)["reason"])
        with self.subTest("verified aux training"):
            reference["r27"] = {"plan": {"enabled": True}, "attached": True, "reason": None}
            result = assess("B", [reference], recipe=enabled)
            self.assertEqual(("WAIT", "stable_parent_prior_normal_rejection"),
                             (result["action"], result["reason"]))

    def test_degraded_parent_trains(self):
        for dataset, worse in (("A", {"macro_f1": 0.70}), ("B", {"rmse": 700.0}),
                               ("C", {"rmse": 50.0}), ("C", {"nasa_score": 2e9})):
            with self.subTest(dataset=dataset, worse=worse):
                self.assertEqual("parent_performance_degraded",
                                 assess(dataset, [rejection(dataset)],
                                        parent_metrics=metrics(dataset, **worse))["reason"])

    def test_a_class_recall_protection_trains(self):
        for reason, current in (
                ("class_recall_degraded:Ethanol", {**classes(), "Ethanol": {**classes()["Ethanol"], "recall": 0.80}}),
                ("class_support_changed:Toluene", {**classes(), "Toluene": {**classes()["Toluene"], "support": 5}}),
                ("class_set_changed", {name: row for name, row in list(classes().items())[:5]})):
            with self.subTest(reason=reason):
                result = assess("A", [rejection("A")], parent_classes=current)
                self.assertEqual("parent_performance_degraded", result["reason"])
                self.assertEqual(reason, result["degraded"])

    def test_stable_parent_waits(self):
        for dataset in ("A", "B"):
            with self.subTest(dataset=dataset):
                result = assess(dataset, [rejection(dataset)])
                self.assertEqual("WAIT", result["action"])
                self.assertEqual("stable_parent_prior_normal_rejection", result["reason"])
                self.assertEqual(1, result["reference_round"])

    def test_consecutive_wait_after_a_rejection_still_waits(self):
        result = assess("B", [rejection("B"), wait_record("B", round_index=2)])
        self.assertEqual(("WAIT", "stable_parent_prior_normal_rejection"),
                         (result["action"], result["reason"]))

    def test_unmodified_parent_beyond_tolerance_waits(self):
        result = assess("B", [rejection("B")],
                        parent_metrics=metrics("B", rmse=655.3 + 1e-12))
        self.assertEqual("WAIT", result["action"])


class StableParentTests(unittest.TestCase):
    """C: the verified stable-parent strategy."""

    def test_first_round_trains(self):
        self.assertEqual("first_round", assess("C", [])["reason"])

    def test_identical_data_after_promotion_waits(self):
        result = assess("C", [promotion("C")])
        self.assertEqual(("WAIT", "stable_parent_unchanged_data",
                          "previous_promoted_candidate"),
                         (result["action"], result["reason"], result["reference_source"]))

    def test_clean_wait_after_promotion_still_waits(self):
        """The verified C behaviour must survive the abort/fallback guards."""
        result = assess("C", [promotion("C"), wait_record("C", round_index=2)])
        self.assertEqual(("WAIT", "stable_parent_unchanged_data"),
                         (result["action"], result["reason"]))
        self.assertEqual("previous_round_parent", result["reference_source"])

    def test_training_abort_on_c_forces_retry(self):
        result = assess("C", [promotion("C"), aborted_record("C")])
        self.assertEqual(("TRAIN", "previous_round_training_aborted"),
                         (result["action"], result["reason"]))

    def test_abnormal_fallback_on_c_forces_retry(self):
        fallback = wait_record("C", round_index=2)
        fallback.pop("on_demand")
        result = assess("C", [promotion("C"), fallback])
        self.assertEqual(("TRAIN", "previous_round_not_clean_wait"),
                         (result["action"], result["reason"]))

    def test_wait_after_wait_waits(self):
        result = assess("C", [promotion("C"), wait_record("C", round_index=2)])
        self.assertEqual(("WAIT", "previous_round_parent"),
                         (result["action"], result["reference_source"]))

    def test_changed_data_trains(self):
        for overrides in ({"fit_sha256": OTHER_FIT}, {"validation_sha256": OTHER_VALIDATION},
                          {"recipe": {**RECIPE, "arm": "r25_c_ep2"}}):
            with self.subTest(overrides=sorted(overrides)):
                self.assertIn(assess("C", [promotion("C")], **overrides)["reason"],
                              ("training_projection_changed", "validation_projection_changed",
                               "effective_recipe_changed"))

    def test_promotion_after_the_reference_trains(self):
        # The reference round kept its parent, but the host parent is now a
        # different artifact: the promotion record is missing, so re-train.
        self.assertEqual("parent_changed",
                         assess("C", [rejection("C")], parent_sha256=OTHER_SHA)["reason"])

    def test_degraded_metric_trains(self):
        self.assertEqual("parent_performance_degraded",
                         assess("C", [promotion("C")],
                                parent_metrics=metrics("C", severe_overestimate_rate=0.2))["reason"])

    def test_missing_nasa_score_is_insufficient(self):
        self.assertEqual("parent_validation_insufficient",
                         assess("C", [promotion("C")],
                                parent_metrics={"rmse": 47.0, "mae": 33.0})["reason"])

    def test_aux_recipe_is_checked(self):
        enabled = {**RECIPE, "aux_enabled": True}
        record = promotion("C")
        record["on_demand"] = {**record["on_demand"], "recipe": enabled}
        record["r27"] = {"plan": {"enabled": True}, "attached": True, "reason": None}
        self.assertEqual("WAIT", assess("C", [record], recipe=enabled)["action"])
        record["r27"] = {"plan": {"enabled": False}, "attached": False,
                         "reason": "mode_off"}
        self.assertEqual("previous_aux_training_not_verified",
                         assess("C", [record], recipe=enabled)["reason"])

    def test_aux_evidence_comes_from_the_last_trained_round(self):
        """A WAIT round keeps the parent and has no aux record of its own."""
        enabled = {**RECIPE, "aux_enabled": True}
        trained = promotion("C")
        trained["on_demand"] = {**trained["on_demand"], "recipe": enabled}
        trained["r27"] = {"plan": {"enabled": True}, "attached": True, "reason": None}
        waiting = wait_record("C", round_index=2)
        waiting["on_demand"] = {**waiting["on_demand"], "recipe": enabled}
        self.assertNotIn("r27", waiting)
        result = assess("C", [trained, waiting], recipe=enabled)
        self.assertEqual(("WAIT", "stable_parent_unchanged_data"),
                         (result["action"], result["reason"]))


class RecipeFingerprintTests(unittest.TestCase):
    def test_recipe_covers_every_effective_switch(self):
        policy = {"gas_recipe": "legacy", "r25_mode": "fixed", "training_steps": "off",
                  "gas_history": "off"}
        aux = {"r27_mode": "fixed", "enabled": True, "family": "hgb", "blend_space": "sqrt"}
        recipe = on_demand.recipe_for("C", "r25_c_ep5", policy, aux)
        self.assertEqual({"arm": "r25_c_ep5", "options": {"epochs": 5, "learning_rate": 0.0002},
                          "final_validation_only": True, "gas_recipe": "legacy",
                          "r25_mode": "fixed", "training_steps": "off", "history": "off",
                          "r27_mode": "fixed", "aux_enabled": True, "aux_family": "hgb",
                          "aux_space": "sqrt"}, recipe)
        changed = on_demand.recipe_for("C", "r25_c_ep5", policy,
                                       {**aux, "enabled": False})
        self.assertNotEqual(recipe, changed)

    def test_wait_prompt_names_the_reference_record(self):
        assessment = {"reference_round": 3, "reason": "stable_parent_unchanged_data"}
        prompt = on_demand.wait_prompt("C", assessment)
        self.assertIn("第 3 轮", prompt)
        self.assertIn("WAIT", prompt)
        self.assertIn("stable_parent_unchanged_data", prompt)


if __name__ == "__main__":
    unittest.main()
