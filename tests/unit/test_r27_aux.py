"""R27 unit contracts: nested multi-model mode plan, blend constraints, artifact load."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

import r27_aux
import numpy_family
from baselines.model import Model


def test_mode_and_family_are_strict(monkeypatch):
    monkeypatch.delenv(r27_aux.MODE_ENV, raising=False)
    monkeypatch.delenv(r27_aux.FAMILY_ENV, raising=False)
    assert r27_aux.mode()["r27_mode"] == "default"
    # R28 delivered defaults: A off, B/C fixed (family + start round + blend
    # space are registered per dataset; see test_r28_aux_family.py).
    assert r27_aux.dataset_mode("A")["r27_mode"] == "off"
    assert r27_aux.dataset_mode("B")["r27_mode"] == "fixed"
    assert r27_aux.dataset_mode("C")["r27_mode"] == "fixed"
    assert r27_aux.family("A") == {"r27_family": "random_forest", "r27_family_source": "default"}
    monkeypatch.setenv(r27_aux.MODE_ENV, "bogus")
    with pytest.raises(ValueError):
        r27_aux.mode()
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    assert r27_aux.dataset_mode("A")["r27_mode"] == "auto"
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "bogus")
    with pytest.raises(ValueError):
        r27_aux.family("B")


def test_round_plan_fixed_always_enables(monkeypatch):
    monkeypatch.setenv(r27_aux.MODE_ENV, "fixed")
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "extra_trees")
    # B's delivered start round is 5 (R28 CB3); the R27 arm sets round 10 so the
    # fixed-mode contract is asserted above the registered start round.
    monkeypatch.setenv(r27_aux.ROUND_ENV, "10")
    plan = r27_aux.round_plan("B", [])
    assert plan["enabled"] is True and plan["family"] == "extra_trees"
    assert plan["reason"] == "mode_fixed"


def test_round_plan_auto_switch_is_deterministic(monkeypatch):
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "extra_trees")
    monkeypatch.setenv(r27_aux.ROUND_ENV, "10")  # above B's registered start round 5
    # first round: capability test
    assert r27_aux.round_plan("B", [])["reason"] == "first_round_capability_test"
    # History rounds must not precede B's registered start round (5): rounds
    # before it are excluded from the auto switch evidence.
    enabled_fail = {"round": 6, "r27": {"enabled": True, "attached": True, "promoted": False}}
    disabled_fail = {"round": 6, "r27": {"enabled": False, "attached": False, "promoted": False}}
    keep = r27_aux.round_plan("B", [enabled_fail])
    assert keep["reason"] == "keep_previous_family_state" and keep["enabled"] is True
    switch_off = r27_aux.round_plan("B", [{"round": 6, "r27": {"enabled": True, "promoted": False}},
                                           {"round": 7, "r27": {"enabled": True, "promoted": False}}])
    assert switch_off["reason"] == "family_failed_twice_switch_back" and switch_off["enabled"] is False
    switch_on = r27_aux.round_plan("B", [disabled_fail, {"round": 7, "r27": {"enabled": False, "promoted": False}}])
    assert switch_on["reason"] == "plain_failed_twice_retry_family" and switch_on["enabled"] is True


def _regression_main(seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(60, 3))
    y = x[:, 0] * 10 + x[:, 1] * 3 + 5
    return Model("regression", ["f0", "f1", "f2"], [], x, y, hidden=8, seed=seed, learning_rate=.001,
                 batch_size=16)


def _family():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(80, 3))
    y = x[:, 0] * 10 + x[:, 1] * 3 + 5
    model = numpy_family.train_family("random_forest", "regression", x, y, seed=7,
                                      params={"n_estimators": 6, "max_depth": 3})
    return model, x


def test_blend_weight_zero_is_main_and_half_is_average():
    main = _regression_main()
    family, x = _family()
    blended_half = r27_aux.AuxBlendedModel(main, family, 0.5, {"family": "random_forest"})
    plain = main.predict(x).reshape(-1)
    fam = numpy_family.predict_family(family, x).reshape(-1)
    assert np.allclose(blended_half.predict(x), 0.5 * plain + 0.5 * fam, atol=1e-9)
    zero = r27_aux.AuxBlendedModel(main, family, 0.0, {"family": "random_forest"})
    assert np.allclose(zero.predict(x), plain, atol=1e-12)


def test_save_and_load_deployable_predictor(tmp_path):
    main = _regression_main()
    main.save(tmp_path / "checkpoint.npz")
    family, x = _family()
    declaration = {"format": r27_aux.DECLARATION_FORMAT, "attached": True,
                   "family": "random_forest", "blend_weight": 0.5,
                   "task": "regression", "dataset": "B"}
    aux = r27_aux.AuxBlendedModel(main, family, 0.5, declaration)
    r27_aux.save_aux(tmp_path, {"family_model": family, "declaration": declaration})
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, r27_aux.AuxBlendedModel)
    assert np.allclose(loaded.predict(x), aux.predict(x), atol=1e-9)
    inventory = r27_aux.aux_inventory(tmp_path)
    assert set(inventory) == {r27_aux.AUX_NPZ, r27_aux.AUX_JSON}


def test_load_without_aux_returns_plain_model(tmp_path):
    main = _regression_main()
    main.save(tmp_path / "checkpoint.npz")
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)
    x = np.zeros((2, 3))
    assert loaded.predict(x).shape == main.predict(x).shape


def test_load_with_broken_aux_falls_back_to_main(tmp_path):
    main = _regression_main()
    main.save(tmp_path / "checkpoint.npz")
    (tmp_path / r27_aux.AUX_JSON).write_text("{}", encoding="utf-8")
    (tmp_path / r27_aux.AUX_NPZ).write_bytes(b"not-a-model")
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)


def test_blend_selection_uses_parent_reference_and_risk_constraints():
    rng = np.random.default_rng(5)
    expected = rng.uniform(0, 400, 300)
    groups = ["B0", "B1"] * 150
    parent = expected.reshape(-1, 1) + rng.normal(0, 30, (300, 1))
    candidate = expected.reshape(-1, 1) + rng.normal(0, 25, (300, 1))
    family = expected.reshape(-1, 1) + rng.normal(0, 20, (300, 1))
    selection = r27_aux._select_weight("B", candidate, family, expected, groups, [],
                                       parent_predictions=parent)
    assert "selected_weight" in selection
    # a family that is badly worse than the parent on one device must not attach
    bad_family = family.copy()
    bad_family[:150] += 2000.0
    blocked = r27_aux._select_weight("B", candidate, bad_family, expected, groups, [],
                                     parent_predictions=parent)
    assert blocked["selected_weight"] == 0.0


def test_new_modules_have_no_forbidden_dependencies():
    for name in ("r27_aux.py", "numpy_family.py"):
        text = (ROOT / "platform_sdk" / name).read_text(encoding="utf-8")
        for forbidden in ("import sklearn", "import pandas", "import xgboost", "import torch"):
            assert forbidden not in text, (name, forbidden)
