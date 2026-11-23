"""R28 unit contracts: pluggable aux-family backends + R27 backward compatibility.

Covers the ``platform_sdk/aux_family.py`` seam that R28 added under the frozen
R27 nested-aux mechanism: backend registry, the R27 NumPy families moved behind
it (params/files/declaration bytes unchanged), the legacy ``"identity"`` target
transform alias, start-round gating, params/``blend-space`` env overrides, the
optional extension-module hook and real R27 artifact load parity.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

import aux_family
import numpy_family
import r27_aux
from baselines.model import Model

R27_FINAL = ROOT / "outputs/experiments/r27-final-20261123"
R27_SCREEN = ROOT / "outputs/experiments/r27-screening/cache"


def _regression_main(seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(60, 3))
    y = x[:, 0] * 10 + x[:, 1] * 3 + 5
    return Model("regression", ["f0", "f1", "f2"], [], x, y, hidden=8, seed=seed,
                 learning_rate=.001, batch_size=16)


def _clear_r27_env(monkeypatch):
    for name in (r27_aux.MODE_ENV, r27_aux.FAMILY_ENV, r27_aux.PARAMS_ENV,
                 r27_aux.BLEND_SPACE_ENV, r27_aux.START_ROUND_ENV, r27_aux.ROUND_ENV):
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def test_registry_contains_r27_families_and_r28_hgb():
    names = aux_family.names()
    for name in ("extra_trees", "random_forest", "ridge", "hgb"):
        assert name in names, names
    for name in names:
        backend = aux_family.get(name)
        assert backend.name == name
        assert backend.declaration_names and backend.model_files
        assert callable(backend.train) and callable(backend.predict)
        assert callable(backend.save) and callable(backend.load)
        assert callable(backend.default_params) and callable(backend.describe)


def test_registry_rejects_unknown_and_duplicate():
    with pytest.raises(ValueError):
        aux_family.get("no_such_family")
    duplicate = type("Duplicate", (object,), {
        "name": "extra_trees", "declaration_names": ("x.json",), "model_files": ("x.npz",)})()
    with pytest.raises(ValueError):
        aux_family.register(duplicate)
    # Re-registering the identical object stays idempotent (extension imports).
    existing = aux_family.get("extra_trees")
    assert aux_family.register(existing) == "extra_trees"


def test_inventory_and_status_are_json_ready():
    inventory = aux_family.inventory()
    assert set(inventory) == set(aux_family.names())
    assert inventory["extra_trees"]["declaration_names"] == [aux_family.NUMPY_DECLARATION]
    assert inventory["hgb"]["model_files"] == ["aux_r28_hgb.joblib"]
    json.dumps(aux_family.status(), allow_nan=False)


def test_numpy_backends_keep_r27_files_and_params():
    for name in ("extra_trees", "random_forest"):
        backend = aux_family.get(name)
        assert backend.declaration_names == ("aux_r27.json",)
        assert backend.model_files == ("aux_r27.npz",)
        assert backend.default_params("regression") == {"n_estimators": 40, "max_depth": 8}
    assert aux_family.get("ridge").default_params("regression") == {
        "alpha": 1.0, "fit_intercept": True, "standardize": True}


# ---------------------------------------------------------------------------
# R27 numpy behaviour parity through the backend seam
# ---------------------------------------------------------------------------
def test_numpy_backend_train_predict_parity_with_r27_module():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 4))
    y = x[:, 0] * 8 + x[:, 1] * 2 + rng.normal(0, .1, 120)
    backend = aux_family.get("random_forest")
    params = backend.default_params("regression")
    direct = numpy_family.train_family("random_forest", "regression", x, y,
                                       seed=99, params=dict(params))
    through = backend.train("regression", x, y, seed=99, params=dict(params))
    assert np.allclose(backend.predict(direct, x), numpy_family.predict_family(direct, x), atol=0)
    assert np.allclose(backend.predict(through, x), backend.predict(direct, x), atol=0)
    assert backend.describe(through)["feature_count"] == 4
    assert backend.describe(through)["task"] == "regression"


def test_numpy_backend_save_is_byte_identical_to_r27_and_loads(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 3))
    y = rng.normal(size=80)
    backend = aux_family.get("extra_trees")
    model = backend.train("regression", x, y, seed=5,
                          params={"n_estimators": 6, "max_depth": 3})
    direct_path = tmp_path / "direct.npz"
    numpy_family.save_family(direct_path, model)
    written = backend.save(tmp_path, model)
    assert written == ["aux_r27.npz"]
    assert (tmp_path / "aux_r27.npz").read_bytes() == direct_path.read_bytes()
    loaded = backend.load(tmp_path)
    assert np.allclose(backend.predict(loaded, x), backend.predict(model, x), atol=0)


def test_identity_is_a_frozen_alias_of_raw():
    values = np.asarray([0.0, 4.0, 9.0])
    assert np.array_equal(aux_family.target_forward(values, "identity"),
                          aux_family.target_forward(values, "raw"))
    assert np.array_equal(aux_family.target_inverse(values, "identity"),
                          aux_family.target_inverse(values, "raw"))
    with pytest.raises(ValueError):
        aux_family.target_forward(values, "log2")


# ---------------------------------------------------------------------------
# declaration / artifact compatibility
# ---------------------------------------------------------------------------
def test_default_numpy_declaration_keeps_the_exact_r27_key_set(monkeypatch, tmp_path):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.START_ROUND_ENV, "1")
    main = _regression_main()
    rng = np.random.default_rng(2)
    x_train = rng.normal(size=(80, 3))
    train_data = {"x": x_train, "y": x_train[:, 0] * 10 + 5, "ids": ["t%d" % i for i in range(80)]}
    x_val = rng.normal(size=(40, 3))
    validation = {"x": x_val, "y": x_val[:, 0] * 10 + 5,
                  "groups": ["B0"] * 40, "sha256": "sha256:test"}
    plan = {"enabled": True, "family": "random_forest",
            "r27_mode": "fixed", "r27_family": "random_forest",
            "reason": "mode_fixed", "switch": "fixed"}
    built = r27_aux.build_candidate("B", "regression", train_data, validation, main,
                                    family_name="random_forest", seed=7, round_index=1,
                                    plan=plan)
    declaration = built["declaration"]
    expected = {"format", "enabled", "attached", "family", "task", "dataset", "round",
                "seed", "blend_weight", "target_transform", "plan", "train_rows",
                "train_ids_sha256", "validation_rows", "validation_sha256", "selection",
                "selection_reference", "causal_note"}
    assert set(declaration) == expected
    assert declaration["target_transform"] == "identity"
    files = r27_aux.save_aux(tmp_path, {"family_model": built["family_model"],
                                        "declaration": declaration})
    assert files == ["aux_r27.npz", "aux_r27.json"]
    assert set(r27_aux.aux_inventory(tmp_path)) == {"aux_r27.npz", "aux_r27.json"}


def test_loaded_r27_numpy_artifact_roundtrips(tmp_path):
    main = _regression_main()
    main.save(tmp_path / "checkpoint.npz")
    backend = aux_family.get("random_forest")
    rng = np.random.default_rng(4)
    x = rng.normal(size=(90, 3))
    model = backend.train("regression", x, rng.normal(size=90), seed=1,
                          params={"n_estimators": 5, "max_depth": 2})
    declaration = {"format": r27_aux.DECLARATION_FORMAT, "attached": True,
                   "family": "random_forest", "blend_weight": 0.5,
                   "task": "regression", "dataset": "B", "target_transform": "identity"}
    r27_aux.save_aux(tmp_path, {"family_model": model, "declaration": declaration})
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, r27_aux.AuxBlendedModel)
    expected = 0.5 * main.predict(x) + 0.5 * backend.predict(model, x)
    assert np.allclose(loaded.predict(x), expected, atol=1e-12)


@pytest.mark.skipif(not (R27_FINAL / "E2-B").is_dir(), reason="R27 evidence tree not present")
def test_real_r27_e2b_artifact_reproduces_636_599():
    """The frozen R27 B control must load and score exactly as recorded."""
    rows = [json.loads(line) for line in
            (R27_FINAL / "E2-B" / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    selected_sha = rows[-1]["selected_sha256"]
    import hashlib
    artifact = None
    for candidate in (R27_FINAL / "E2-B" / "artifacts").iterdir():
        checkpoint = candidate / "checkpoint.npz"
        if checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == selected_sha:
            artifact = candidate
            break
    assert artifact is not None, "R27 E2-B final artifact not found"
    assert (artifact / "aux_r27.json").is_file(), "R27 E2-B aux declaration missing"
    cache = R27_SCREEN / "task-B.r01.npz"
    if not cache.is_file():
        pytest.skip("R27 screening cache not present")
    arrays = np.load(cache)
    model = r27_aux.load_checkpoint_predictor(artifact / "checkpoint.npz")
    assert isinstance(model, r27_aux.AuxBlendedModel)
    predictions = model.predict(arrays["x_clean"])
    rmse = float(np.sqrt(np.mean((predictions - arrays["y_clean"]) ** 2)))
    assert abs(rmse - 636.599181) < 1e-3, rmse


# ---------------------------------------------------------------------------
# start-round / params / blend-space switches
# ---------------------------------------------------------------------------
def test_start_round_blocks_early_rounds_in_every_enabled_mode(monkeypatch):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.START_ROUND_ENV, "5")
    monkeypatch.setenv(r27_aux.ROUND_ENV, "4")
    monkeypatch.setenv(r27_aux.MODE_ENV, "fixed")
    plan = r27_aux.round_plan("C", [])
    assert plan["enabled"] is False
    assert plan["reason"] == "before_registered_start_round"
    assert plan["start_round"] == 5 and plan["round_index"] == 4
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    assert r27_aux.round_plan("C", [])["enabled"] is False
    monkeypatch.setenv(r27_aux.ROUND_ENV, "5")
    monkeypatch.setenv(r27_aux.MODE_ENV, "fixed")
    assert r27_aux.round_plan("C", [])["enabled"] is True
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    after = r27_aux.round_plan("C", [])
    assert after["enabled"] is True and after["reason"] == "first_round_capability_test"


def test_round_index_falls_back_to_prior_records(monkeypatch):
    _clear_r27_env(monkeypatch)
    assert r27_aux.current_round([]) == 1
    prior = [{"round": 1}, {"round": 2}, {"round": 3}]
    assert r27_aux.current_round(prior) == 4
    # Pre-start-round history is excluded from the auto switch evidence.
    monkeypatch.setenv(r27_aux.START_ROUND_ENV, "5")
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    records = [{"round": number, "r27": {"enabled": True, "attached": False, "promoted": False}}
               for number in (1, 2, 3, 4)]
    plan = r27_aux.round_plan("C", records)
    assert plan["enabled"] is True and plan["reason"] == "first_round_capability_test"


def test_params_override_and_blend_space_are_strict(monkeypatch):
    _clear_r27_env(monkeypatch)
    assert r27_aux.params_override() == {}
    monkeypatch.setenv(r27_aux.PARAMS_ENV, '{"n_estimators": 3, "max_depth": 2}')
    assert r27_aux.params_override() == {"n_estimators": 3, "max_depth": 2}
    monkeypatch.setenv(r27_aux.PARAMS_ENV, "{not json")
    with pytest.raises(ValueError):
        r27_aux.params_override()
    monkeypatch.setenv(r27_aux.PARAMS_ENV, "[1, 2]")
    with pytest.raises(ValueError):
        r27_aux.params_override()
    monkeypatch.delenv(r27_aux.PARAMS_ENV)
    assert r27_aux.blend_space() == "raw"
    monkeypatch.setenv(r27_aux.BLEND_SPACE_ENV, "sqrt")
    assert r27_aux.blend_space() == "sqrt"
    monkeypatch.setenv(r27_aux.BLEND_SPACE_ENV, "cube")
    with pytest.raises(ValueError):
        r27_aux.blend_space()
    monkeypatch.setenv(r27_aux.START_ROUND_ENV, "0")
    with pytest.raises(ValueError):
        r27_aux.start_round()


def test_sqrt_blend_space_matches_the_declared_arithmetic(monkeypatch):
    _clear_r27_env(monkeypatch)
    main = np.asarray([100.0, 400.0, 900.0])
    family = np.asarray([121.0, 324.0, 961.0])
    raw = aux_family.blend(main, family, 0.5, "raw")
    assert np.allclose(raw, [110.5, 362.0, 930.5])
    squared = aux_family.blend(main, family, 0.5, "sqrt")
    expected = np.square(0.5 * np.sqrt(main) + 0.5 * np.sqrt(family))
    assert np.allclose(squared, expected)
    assert np.allclose(aux_family.blend(main, family, 0.0, "sqrt"), main)
    assert np.allclose(aux_family.blend(main, family, 1.0, "sqrt"), family)
    with pytest.raises(ValueError):
        aux_family.blend(np.ones((2, 2)), np.ones((2, 2)), 0.5, "sqrt")


def test_extension_hook_is_optional_and_best_effort(tmp_path):
    status = aux_family.EXTENSION_STATUS
    assert status.get("module") == aux_family.EXTENSION_MODULE
    if not (ROOT / "platform_sdk" / (aux_family.EXTENSION_MODULE + ".py")).is_file():
        assert status["loaded"] is False and status["reason"] == "absent"
    # a missing module is recorded, never propagated
    saved = dict(aux_family.EXTENSION_STATUS)
    missing = tmp_path / "does-not-exist.py"
    aux_family._load_extension(missing)
    assert aux_family.EXTENSION_STATUS["loaded"] is False
    assert aux_family.EXTENSION_STATUS["reason"] == "absent"
    # a raising hook is recorded, never propagated
    import types
    module = types.ModuleType(aux_family.EXTENSION_MODULE)
    module.register = lambda backends: 1 / 0
    path = tmp_path / (aux_family.EXTENSION_MODULE + ".py")
    path.write_text("# fake extension module for the failure-path test\n", encoding="utf-8")
    previous = sys.modules.get(aux_family.EXTENSION_MODULE)
    sys.modules[aux_family.EXTENSION_MODULE] = module
    try:
        aux_family._load_extension(path)
        assert aux_family.EXTENSION_STATUS["loaded"] is False
        assert aux_family.EXTENSION_STATUS["reason"] == "register_failed"
    finally:
        if previous is None:
            sys.modules.pop(aux_family.EXTENSION_MODULE, None)
        else:
            sys.modules[aux_family.EXTENSION_MODULE] = previous
        aux_family.EXTENSION_STATUS.clear()
        aux_family.EXTENSION_STATUS.update(saved)


# ---------------------------------------------------------------------------
# R28 delivered defaults + auto switch-history opt-in
# ---------------------------------------------------------------------------
def test_delivered_defaults_without_any_aux_env(monkeypatch):
    """A delivered run exports no aux env: the registered per-dataset defaults apply."""
    _clear_r27_env(monkeypatch)
    assert r27_aux.mode()["r27_mode"] == "default"
    assert r27_aux.dataset_mode("A")["r27_mode"] == "off"
    assert r27_aux.dataset_mode("B")["r27_mode"] == "fixed"
    assert r27_aux.dataset_mode("C")["r27_mode"] == "fixed"
    assert r27_aux.family("A")["r27_family"] == "random_forest"
    assert r27_aux.family("B")["r27_family"] == "mlp_sqrt_ens3"
    assert r27_aux.family("C")["r27_family"] == "hgb"
    assert r27_aux.start_round("A") == 1 and r27_aux.start_round("C") == 1
    assert r27_aux.start_round("B") == 5
    assert r27_aux.blend_space("A") == "raw" and r27_aux.blend_space("B") == "raw"
    assert r27_aux.blend_space("C") == "sqrt"
    assert r27_aux.switch_history() == "legacy"
    # C is fixed hgb from round 1: enabled on round 1, no env needed
    plan = r27_aux.round_plan("C", [])
    assert plan["enabled"] is True and plan["family"] == "hgb"
    assert plan["start_round"] == 1 and plan["blend_space"] == "sqrt"
    assert plan["start_round_source"] == "registered_default"
    # B is fixed mlp_sqrt_ens3 from round 5: protected before round 5
    plan = r27_aux.round_plan("B", [])
    assert plan["enabled"] is False
    assert plan["reason"] == "before_registered_start_round" and plan["start_round"] == 5


def _decision_record(number, *, plan_enabled, promoted, family="mlp_sqrt_ens3"):
    """Prior decision record as the platform stores it (artifact ids at top level)."""
    candidate = "candidate-r%02d" % number
    record = {"round": number, "dataset": "B",
              "candidate_artifact_id": candidate,
              "selected_artifact_id": candidate if promoted else "older-artifact",
              "r27": {"plan": {"enabled": plan_enabled, "r27_mode": "auto",
                               "r27_family": family, "reason": "plan", "switch": "on"},
                      "attached": plan_enabled, "weight": 0.5 if plan_enabled else 0.0,
                      "family": family if plan_enabled else None,
                      "reason": None if plan_enabled else "no_feasible_blend_gain"}}
    return record


def test_switch_history_legacy_reproduces_r27_oscillation(monkeypatch):
    """Legacy reads only the result record's top-level enabled/promoted (R27 parity)."""
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "mlp_sqrt_ens3")
    monkeypatch.setenv(r27_aux.ROUND_ENV, "6")
    prior = [_decision_record(5, plan_enabled=True, promoted=True)]
    legacy = r27_aux.round_plan("B", prior)
    # R27 stored no top-level "enabled", so the plan always reads it as False.
    assert legacy["enabled"] is False
    assert legacy["reason"] == "keep_previous_family_state"
    monkeypatch.setenv(r27_aux.SWITCH_HISTORY_ENV, "fixed")
    fixed = r27_aux.round_plan("B", prior)
    assert fixed["enabled"] is True
    assert fixed["reason"] == "keep_previous_family_state"
    assert fixed["switch_history"] == "fixed"


def test_switch_history_fixed_implements_designed_two_strike_rules(monkeypatch):
    """Fixed reads plan.enabled + the promotion outcome, so the designed switch works."""
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.MODE_ENV, "auto")
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "mlp_sqrt_ens3")
    monkeypatch.setenv(r27_aux.SWITCH_HISTORY_ENV, "fixed")
    monkeypatch.setenv(r27_aux.ROUND_ENV, "8")
    prior = [_decision_record(5, plan_enabled=True, promoted=True),
             _decision_record(6, plan_enabled=True, promoted=False),
             _decision_record(7, plan_enabled=True, promoted=False)]
    plan = r27_aux.round_plan("B", prior)
    assert plan["enabled"] is False
    assert plan["reason"] == "family_failed_twice_switch_back"
    # two disabled non-promoted rounds afterwards -> retry the family
    monkeypatch.setenv(r27_aux.ROUND_ENV, "10")
    prior = [_decision_record(8, plan_enabled=False, promoted=False),
             _decision_record(9, plan_enabled=False, promoted=False)]
    plan = r27_aux.round_plan("B", prior)
    assert plan["enabled"] is True
    assert plan["reason"] == "plain_failed_twice_retry_family"
    # legacy cannot see the promotion, so the same records read as two disabled rounds
    monkeypatch.setenv(r27_aux.ROUND_ENV, "8")
    monkeypatch.setenv(r27_aux.SWITCH_HISTORY_ENV, "legacy")
    legacy = r27_aux.round_plan("B", prior)
    assert legacy["enabled"] is True and legacy["reason"] == "plain_failed_twice_retry_family"


def test_switch_history_env_is_strict(monkeypatch):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.SWITCH_HISTORY_ENV, "smart")
    with pytest.raises(ValueError):
        r27_aux.switch_history()
