"""R26 unit contracts: single-factor recipe/sampling additions on top of R25."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

from baselines.train import (ALL_SAMPLING_MODES, DEVICE_CAP_ROWS, QUOTA_POLICIES,
                             R26_ARMS, continuation_options, continuation_sample,
                             recipe_identity, replay_fit_indices, select_recipe)


def gas_config():
    return json.loads((ROOT / "platform_sdk/baselines/configs/A.json").read_text(encoding="utf-8"))


class FakeModel:
    def __init__(self, seed=42, epochs=0):
        self.meta = {"seed": seed, "epochs": epochs}


@pytest.mark.parametrize("arm", sorted(R26_ARMS["A"]))
def test_r26_gas_arms_are_registered_single_factor_recipes(arm):
    options = continuation_options("A", arm)
    assert set(options) == {"recipe_id"}
    recipe = select_recipe(gas_config(), options["recipe_id"])
    identity = recipe_identity(recipe)
    base = select_recipe(gas_config(), "r25_a_hist_limited")
    base_identity = recipe_identity(base)
    assert identity["budget"] == base_identity["budget"]
    assert identity["mechanisms"]["class_weights"] == base_identity["mechanisms"]["class_weights"]
    assert identity["mechanisms"]["label_smoothing"] == base_identity["mechanisms"]["label_smoothing"]


def test_class46_mid_quota_is_registered_and_between_frozen_and_mild():
    assert "class46_mid" in QUOTA_POLICIES
    sizes = [500, 500, 500, 20, 500, 20]
    by_class, classes, offset = {}, [], 0
    for label, size in enumerate(sizes):
        rows = list(range(offset, offset + size))
        by_class[label] = rows
        classes.extend([label] * size)
        offset += size
    classes = np.asarray(classes)
    total = sum(sizes)
    for policy, expected in (("class46_heavy", 0.34), ("class46_mid", 0.27), ("class46_mild", 0.20)):
        selected = replay_fit_indices(by_class, policy)
        share = np.mean((classes[selected] == 3) | (classes[selected] == 5))
        assert share == pytest.approx(expected, abs=0.01), policy
        assert len(selected) == total


@pytest.mark.parametrize("arm", sorted(R26_ARMS["B"]))
def test_r26_b_arms_are_registered_sampling_arms(arm):
    options = continuation_options("B", arm)
    assert options["epochs"] == 2 and options["learning_rate"] == .0002
    assert options["sampling"] in ALL_SAMPLING_MODES


@pytest.mark.parametrize("arm", sorted(R26_ARMS["C"]))
def test_r26_c_arms_are_registered(arm):
    options = continuation_options("C", arm)
    assert options["epochs"] == 5 and options["learning_rate"] == .0002
    assert "sampling" in options or "overestimate_weight" in options


def _b_targets():
    rng = np.random.default_rng(5)
    return rng.uniform(0, 1200, 600)


def test_long_life_boost_increases_long_bin_mass_at_fixed_n():
    targets = _b_targets()
    plain, record = continuation_sample("B", FakeModel(), targets, "stratified_rul")
    boosted, boosted_record = continuation_sample("B", FakeModel(), targets,
                                                  "stratified_rul_long15")
    assert len(plain) == len(boosted) == len(targets)
    long_mask = targets >= 300
    plain_share = np.mean([long_mask[index] for index in plain])
    boosted_share = np.mean([long_mask[index] for index in boosted])
    assert boosted_share > plain_share
    assert boosted_record["long_life_boost"] == 1.5


def test_device_cap_limits_each_device_contribution():
    rng = np.random.default_rng(9)
    targets = rng.uniform(0, 900, 3000)
    groups = [f"B{i}" for i in range(3000 // 30)] * 30
    selected, record = continuation_sample("B", FakeModel(), targets, "device_cap400",
                                           groups=groups)
    assert len(selected) == len(targets)
    for name, row in record["strata"].items():
        assert row["capped"] <= DEVICE_CAP_ROWS


def test_censored_halve_reduces_test_split_share():
    rng = np.random.default_rng(11)
    targets = rng.uniform(0, 300, 2000)
    splits = ["test" if index % 2 else "train" for index in range(2000)]
    selected, record = continuation_sample("C", FakeModel(), targets, "censored_halve",
                                           splits=splits)
    assert len(selected) == len(targets)
    after = np.mean([splits[index] == "test" for index in selected])
    assert after < 0.5
    assert record["test_split_weight"] == 0.5


def test_new_sampling_modes_require_their_metadata():
    with pytest.raises(ValueError):
        continuation_sample("C", FakeModel(), np.zeros(5), "censored_halve")
    with pytest.raises(ValueError):
        continuation_sample("B", FakeModel(), np.zeros(5), "device_cap400")
