"""R25 unit contracts: recipe registration, sampling composition, risk guard, rule."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

from baselines.data import read_dataset
from baselines.train import (CLASS_WEIGHT_POWERS, R25_ARMS, boundary_hard_fit_indices,
                             class_weight_vector, continuation_options, continuation_sample,
                             recipe_identity, select_recipe)
import r25_strategy
import trial2_policy


def gas_config():
    return json.loads((ROOT / "platform_sdk/baselines/configs/A.json").read_text(encoding="utf-8"))


class FakeModel:
    def __init__(self, probabilities, seed=42, epochs=0, classes=None):
        self._probabilities = np.asarray(probabilities, dtype=np.float64)
        self.meta = {"seed": seed, "epochs": epochs,
                     "classes": classes or ["c0", "c1", "c2", "c3", "c4", "c5"]}

    def predict(self, x):
        return self._probabilities[:len(x)]


@pytest.mark.parametrize("arm", sorted(R25_ARMS["A"]))
def test_a_arm_options_resolve_to_a_registered_frozen_recipe(arm):
    options = continuation_options("A", arm)
    assert set(options) == {"recipe_id"}
    recipe = select_recipe(gas_config(), options["recipe_id"])
    identity = recipe_identity(recipe)
    assert identity["recipe_id"] == options["recipe_id"]
    assert identity["budget"]["seed"] == 42


@pytest.mark.parametrize("arm,profile", [(arm, profile) for profile in "BC" for arm in sorted(R25_ARMS[profile])])
def test_bc_arm_options_are_numbers_and_registered_sampling_only(arm, profile):
    options = continuation_options(profile, arm)
    assert options["epochs"] >= 1 and options["learning_rate"] > 0
    if "sampling" in options:
        from baselines.train import R25_SAMPLING_MODES
        assert options["sampling"] in R25_SAMPLING_MODES
    if "fit_filter" in options:
        assert options["fit_filter"] == "drop_censored"


def test_frozen_anchors_are_unchanged():
    assert continuation_options("A", "historical_f1") == {"recipe_id": "r6_boundary_hard_nocalib"}
    assert continuation_options("B", "teammate_rmse") == {"epochs": 2, "learning_rate": .0002,
                                                          "sampling": "matched"}
    assert continuation_options("C", "guarded_current") == {"epochs": 1, "learning_rate": .0002}


def test_class_weight_inverse_sqrt_is_bit_identical_to_research_definition():
    labels = np.asarray([0] * 10 + [1] * 30 + [2] * 60 + [3] * 20 + [4] * 50 + [5] * 5)
    vector, record = class_weight_vector(labels, {"formula": "inverse_sqrt"})
    counts = [10, 30, 60, 20, 50, 5]
    total = sum(counts)
    raw = [math.sqrt(total / (6 * count)) for count in counts]
    mean = sum(raw) / 6
    assert vector == [round(value / mean, 12) for value in raw]
    assert record["power"] == 0.5


def test_gentle_and_uniform_class_weights_are_bounded_single_factor_changes():
    labels = np.asarray([0] * 10 + [1] * 30 + [2] * 60 + [3] * 20 + [4] * 50 + [5] * 5)
    gentle, record = class_weight_vector(labels, {"formula": "inverse_sqrt_gentle"})
    uniform, _ = class_weight_vector(labels, {"formula": "uniform"})
    assert record["power"] == 0.25
    assert uniform == [1.0] * 6
    # The rare class is upweighted less by the gentle formula than by inverse-sqrt.
    strict, _ = class_weight_vector(labels, {"formula": "inverse_sqrt"})
    assert gentle[5] < strict[5]


def _balance_labels_and_groups():
    # Two old batches, one newest batch; labels balanced inside every batch.
    labels = np.asarray([0, 1] * 60 + [0, 1] * 20 + [0, 1] * 10)
    groups = ["batch2"] * 120 + ["batch3"] * 40 + ["batch4"] * 20
    probabilities = np.full((len(labels), 6), 1 / 6)
    probabilities[np.arange(len(labels)), labels] += .1
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return labels, groups, probabilities


@pytest.mark.parametrize("balance", [
    {"enabled": True, "mode": "batch_equal", "causal_note": "test"},
    {"enabled": True, "mode": "batch_decay", "decay": .6, "causal_note": "test"},
    {"enabled": True, "mode": "batch_decay", "decay": 1.0, "history_share": .35, "causal_note": "test"},
])
def test_history_balance_keeps_sample_count_and_is_deterministic(balance):
    labels, groups, probabilities = _balance_labels_and_groups()
    model = FakeModel(probabilities)
    boundary = {"temperature": .5, "quota_policy": "class46_heavy"}
    selected, record = boundary_hard_fit_indices(model, np.zeros((len(labels), 2)), labels,
                                                 boundary, groups=groups, balance=balance)
    selected_again, _ = boundary_hard_fit_indices(model, np.zeros((len(labels), 2)), labels,
                                                  boundary, groups=groups, balance=balance)
    assert selected == selected_again
    assert len(selected) == len(labels)
    assert record["history_balance"]["mode"] == balance["mode"]
    if balance.get("history_share") is not None:
        share = record["history_balance"]["history_share_after"]
        assert share is not None and abs(share - .35) < 1e-9


def test_history_balance_requires_source_batches():
    labels, groups, probabilities = _balance_labels_and_groups()
    with pytest.raises(ValueError):
        boundary_hard_fit_indices(FakeModel(probabilities), np.zeros((len(labels), 2)), labels,
                                  {"temperature": .5, "quota_policy": "class46_heavy"},
                                  groups=None,
                                  balance={"enabled": True, "mode": "batch_equal",
                                           "causal_note": "test"})


def test_raw_pool_recipe_disables_boundary_resample_only():
    recipe = select_recipe(gas_config(), "r25_a_raw_pool")
    assert recipe["mechanisms"]["boundary_hard"]["enabled"] is False
    assert recipe["mechanisms"]["raw_pool"] is True
    assert recipe_identity(recipe)["mechanisms"]["boundary_hard"] == {"enabled": False, "kind": "raw_pool"}


def test_r25_sampling_modes_keep_row_count_and_are_deterministic():
    rng = np.random.default_rng(7)
    targets = rng.uniform(0, 1200, 500)
    groups = [f"B{i % 7}" for i in range(500)]
    for mode in ("matched_r2", "matched_r4", "stratified_rul"):
        selected, record = continuation_sample("B", FakeModel(np.zeros((500, 6))), targets, mode)
        selected_again, _ = continuation_sample("B", FakeModel(np.zeros((500, 6))), targets, mode)
        assert len(selected) == 500 and selected.tolist() == selected_again.tolist()
        assert record["effective_rows"] == 500
    selected, record = continuation_sample("B", FakeModel(np.zeros((500, 6))), targets,
                                           "device_balanced", groups=groups)
    assert len(selected) == 500
    assert len(record["strata"]) == 7


def test_c_life_stage_sampling_keeps_row_count():
    rng = np.random.default_rng(11)
    targets = rng.uniform(0, 300, 900)
    for mode in ("stage_equal", "fd_equal"):
        groups = [f"FD00{i % 4 + 1}" for i in range(900)] if mode == "fd_equal" else None
        selected, record = continuation_sample("C", FakeModel(np.zeros((900, 6))), targets,
                                               mode, groups=groups)
        assert len(selected) == 900
        assert record["effective_rows"] == 900


def test_c_unknown_sampling_mode_is_rejected():
    with pytest.raises(ValueError):
        continuation_sample("C", FakeModel(np.zeros((4, 6))), np.zeros(4), "not-a-mode")


def test_read_dataset_exposes_metadata_without_using_it_as_features(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"id": "a", "inputs": {"f": [1.0]}, "answer": 10.0,
         "meta": {"bearing": "Bearing1_1", "source_split": "train"}},
        {"id": "b", "inputs": {"f": [2.0]}, "answer": 5.0,
         "meta": {"bearing": "Bearing2_1", "source_split": "test"}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    data = read_dataset(path, "regression")
    assert data["groups"] == ["Bearing1_1", "Bearing2_1"]
    assert data["splits"] == ["train", "test"]
    assert data["x"].shape == (2, 1)


class _Rnd:
    def __init__(self, validation_path, dataset_key="B"):
        self.dataset_key = dataset_key
        self.data = type("Data", (), {"validation_path": validation_path, "train_path": None})()


class _Regression:
    meta = {"task": "regression",
            "paths": [json.dumps([["key", "f"], ["index", 0]], separators=(",", ":"))]}
    classes = []

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def predict(self, x):
        return self.values[:len(x)]


def test_bearing_device_guard_vetoes_a_degraded_device(tmp_path):
    rows = []
    expected = []
    for bearing in ("Bearing1_4", "Bearing2_4", "Bearing3_4"):
        for index in range(40):
            answer = float(100 + index)
            expected.append(answer)
            rows.append({"id": f"{bearing}-{index}", "inputs": {"f": [0.0]}, "answer": answer,
                         "meta": {"bearing": bearing}})
    path = tmp_path / "validation.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    parent_values = [value + (1.0 if index % 2 else -1.0) for index, value in enumerate(expected)]
    parent = _Regression(parent_values)
    # Only Bearing1_4 rows (the first 40) are pushed far above the parent.
    candidate = _Regression([value + (80.0 if index < 40 else 0.0)
                             for index, value in enumerate(parent_values)])
    guard = trial2_policy.bearing_device_guard(_Rnd(path), parent, candidate)
    assert guard["applicable"] is True and guard["passed"] is False
    assert [row["device"] for row in guard["violations"]] == ["Bearing1_4"]


def test_bearing_device_guard_ignores_small_or_below_support_devices(tmp_path):
    rows, expected = [], []
    for bearing, count in (("Bearing1_4", 40), ("Bearing2_4", 5)):
        for index in range(count):
            answer = float(100 + index)
            expected.append(answer)
            rows.append({"id": f"{bearing}-{index}", "inputs": {"f": [0.0]}, "answer": answer,
                         "meta": {"bearing": bearing}})
    path = tmp_path / "validation.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    parent_values = [value + (1.0 if index % 2 else -1.0) for index, value in enumerate(expected)]
    # Bearing1_4 improves; Bearing2_4 has too few rows to be measured.
    candidate = _Regression(expected)
    guard = trial2_policy.bearing_device_guard(_Rnd(path), _Regression(parent_values), candidate)
    assert guard["passed"] is True
    assert [row["device"] for row in guard["unmeasurable_devices"]] == ["Bearing2_4"]


def test_bearing_device_guard_distinguishes_missing_metadata_from_degradation(tmp_path):
    path = tmp_path / "validation.jsonl"
    rows = [{"id": str(index), "inputs": {"f": [0.0]}, "answer": 100.0,
             "meta": {"source_subset": "not-a-device"}} for index in range(40)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    guard = trial2_policy.bearing_device_guard(
        _Rnd(path), _Regression([101.0] * 40), _Regression([103.0] * 40))
    assert guard["status"] == "INSUFFICIENT_EVIDENCE"
    assert guard["passed"] is None and guard["violations"] == []


def test_r25_mode_and_arm_resolution(monkeypatch):
    monkeypatch.delenv("CONTEST_R25_MODE", raising=False)
    assert r25_strategy.mode()["r25_mode"] == "off"
    assert r25_strategy.resolve_arm("A", None)["arm"] is None
    assert r25_strategy.resolve_arm("A", "historical_f1")["arm"] == "historical_f1"
    monkeypatch.setenv("CONTEST_R25_MODE", "fixed")
    assert r25_strategy.resolve_arm("A", None)["arm"] == r25_strategy.DEFAULT_ARMS["A"]
    monkeypatch.setenv("CONTEST_R25_MODE", "nonsense")
    with pytest.raises(ValueError):
        r25_strategy.mode()


def empty_evidence(**overrides):
    evidence = {"support": {"validation_rows": 100}, "comparison": {"identical_projection": False},
                "features": {"signal": False}, "labels": {"signal": False},
                "performance": {"relative_deterioration": None}}
    evidence.update(overrides)
    return evidence


def outcome(round_index, *, gain, action="TRAIN", promoted=False, recipe="r25_a_hist_equal"):
    return {"round": round_index, "training_action": action, "promoted": promoted,
            "public_parent": {"macro_f1": .8}, "public_candidate": {"macro_f1": .85 if gain else .79},
            "recipe": recipe}


def test_rule_trains_on_new_authorized_fit_even_without_drift():
    action, reason, code = r25_strategy.rule_decision(
        "A", 3, empty_evidence(**{"fit_coverage": {"new_rows": 120}}),
        ["NO_CLEAR_SHIFT"], [outcome(1, gain=True), outcome(2, gain=False)],
        learning_rate=.003, allowed_recipes=["r25_a_hist_equal"])
    assert action == "TRAIN" and code["code"] == "new_authorized_fit"


def test_rule_waits_on_duplicate_ineffective_training():
    evidence = empty_evidence(comparison={"identical_projection": True},
                              fit_coverage={"new_rows": 0})
    action, reason, code = r25_strategy.rule_decision(
        "A", 4, evidence, ["NO_CLEAR_SHIFT"],
        [outcome(1, gain=True), outcome(2, gain=False), outcome(3, gain=False)],
        learning_rate=.003, allowed_recipes=["r25_a_hist_equal"])
    assert action == "WAIT" and code["code"] == "duplicate_ineffective_training"


def test_rule_trains_on_first_round():
    action, reason, code = r25_strategy.rule_decision(
        "B", 1, empty_evidence(), ["INSUFFICIENT_EVIDENCE"], [],
        learning_rate=.0002, allowed_recipes=["r25_b_matched_r2"])
    assert action == "TRAIN" and code["code"] == "first_round_authorized_fit"


def test_rule_recipe_falls_back_after_two_gainless_default_attempts():
    # The menu is the frozen module constant; the test must follow it instead of
    # pinning a stale arm name (the R25 default arm is now r25_a_hist_limited).
    menu = r25_strategy.RULE_RECIPE_MENUS["A"]
    assert len(menu) >= 2
    default, fallback = menu[0], menu[1]
    outcomes = [outcome(1, gain=False, recipe=default),
                outcome(2, gain=False, recipe=default)]
    recipe, record = r25_strategy.select_recipe("A", outcomes)
    assert recipe == fallback
    assert record["reason"] == "default_failed_twice_without_promotion"


def test_rule_recipe_keeps_default_on_a_promotion():
    menu = r25_strategy.RULE_RECIPE_MENUS["A"]
    outcomes = [outcome(1, gain=False, recipe=menu[0]),
                outcome(2, gain=True, promoted=True, recipe=menu[0])]
    recipe, record = r25_strategy.select_recipe("A", outcomes)
    assert recipe == menu[0]
    assert record["reason"] == "default_recipe"
