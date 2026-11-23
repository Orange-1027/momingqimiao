"""R28 unit contracts: the sklearn HistGradientBoosting aux backend (task C).

Covers the real-sklearn HGB backend that R28 adds to the frozen R27 aux
mechanism: train/predict determinism, joblib save/load parity, declaration
recording, sqrt-target + sqrt-blend-space plumbing, start-round gating and every
fail-safe path the formal predict worker relies on (missing sklearn/payload,
tampered declaration, feature mismatch, raising predict -> main MLP).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

sklearn = pytest.importorskip("sklearn")

import aux_family
import r27_aux
from baselines.model import Model


def _clear_r27_env(monkeypatch):
    for name in (r27_aux.MODE_ENV, r27_aux.FAMILY_ENV, r27_aux.PARAMS_ENV,
                 r27_aux.BLEND_SPACE_ENV, r27_aux.START_ROUND_ENV, r27_aux.ROUND_ENV):
        monkeypatch.delenv(name, raising=False)


def _regression_main(seed=3, features=3):
    rng = np.random.default_rng(seed)
    names = ["f%d" % index for index in range(features)]
    x = rng.normal(size=(60, features))
    y = x[:, 0] * 10 + x[:, 1] * 3 + 5
    return Model("regression", names, [], x, y, hidden=8, seed=seed,
                 learning_rate=.001, batch_size=16)


def _synthetic(rows=300, features=4, seed=13):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, features))
    y = np.abs(x[:, 0] * 60 + x[:, 1] * 20 + 90 + rng.normal(0, 2, rows))
    return x, y


def _small_params():
    return {"max_iter": 12, "learning_rate": 0.2,
            "max_leaf_nodes": 7, "min_samples_leaf": 5, "early_stopping": False}


def test_backend_metadata_and_defaults():
    backend = aux_family.get("hgb")
    assert backend.declaration_names == ("aux_r28_hgb.json",)
    assert backend.model_files == ("aux_r28_hgb.joblib",)
    assert backend.tasks == ("regression",)
    assert backend.records_params is True
    defaults = backend.default_params("regression")
    assert defaults["max_iter"] == 100 and defaults["learning_rate"] == 0.1
    assert defaults["max_leaf_nodes"] == 31 and defaults["early_stopping"] is False
    assert aux_family.sklearn_hgb_available() is True


def test_train_predict_is_deterministic_and_scale_correct():
    backend = aux_family.get("hgb")
    x, y = _synthetic()
    first = backend.train("regression", x, y, seed=11, params=_small_params())
    second = backend.train("regression", x, y, seed=11, params=_small_params())
    third = backend.train("regression", x, y, seed=12, params=_small_params())
    predictions = backend.predict(first, x)
    assert predictions.shape == (len(x),) and predictions.dtype == np.float64
    assert np.array_equal(predictions, backend.predict(second, x))
    # HGB without early stopping is deterministic in the data/binning, so a
    # different random_state is still expected to reproduce the same fit; the
    # declaration records the seed for identity, not for variance reduction.
    assert np.array_equal(predictions, backend.predict(third, x))
    assert abs(float(np.mean(predictions - y))) < 5.0
    described = backend.describe(first)
    assert described["task"] == "regression" and described["feature_count"] == 4
    assert described["sklearn_version"] == sklearn.__version__


def test_rejects_classification_and_unknown_params():
    backend = aux_family.get("hgb")
    x, y = _synthetic(rows=40)
    with pytest.raises(ValueError):
        backend.train("classification", x, y, seed=1, params=_small_params())
    with pytest.raises(ValueError):
        backend.train("regression", x, y, seed=1, params={"n_estimators": 10})
    with pytest.raises(ValueError):
        backend.train("regression", x, y, seed=1, params={"max_iter": 0})
    with pytest.raises(ValueError):
        backend.train("regression", x, y, seed=1, params={"early_stopping": "yes"})
    with pytest.raises(ValueError):
        backend.train("regression", x[:, :0], y, seed=1, params=_small_params())


def test_save_load_parity_and_small_payload(tmp_path):
    backend = aux_family.get("hgb")
    x, y = _synthetic()
    model = backend.train("regression", x, y, seed=5, params=_small_params())
    assert backend.save(tmp_path, model) == ["aux_r28_hgb.joblib"]
    payload = tmp_path / "aux_r28_hgb.joblib"
    assert payload.is_file() and payload.stat().st_size < 8 * 1024 * 1024
    loaded = backend.load(tmp_path)
    assert np.array_equal(backend.predict(loaded, x), backend.predict(model, x))
    assert loaded["params"]["max_iter"] == 12


def test_load_rejects_tampered_or_missing_payload(tmp_path):
    backend = aux_family.get("hgb")
    with pytest.raises(ValueError):
        backend.load(tmp_path)  # missing
    (tmp_path / "aux_r28_hgb.joblib").write_bytes(b"not-a-joblib-payload")
    with pytest.raises(Exception):
        backend.load(tmp_path)


# ---------------------------------------------------------------------------
# build_candidate / declaration / deploy roundtrip
# ---------------------------------------------------------------------------
def _build_hgb_candidate(monkeypatch, tmp_path, *, dataset="C", start_round=1):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "hgb")
    monkeypatch.setenv(r27_aux.PARAMS_ENV, json.dumps(_small_params()))
    if start_round != 1:
        monkeypatch.setenv(r27_aux.START_ROUND_ENV, str(start_round))
    monkeypatch.setenv(r27_aux.ROUND_ENV, str(start_round))
    main = _regression_main(features=4)
    rng = np.random.default_rng(21)
    x_train = rng.normal(size=(240, 4))
    y_train = np.abs(x_train[:, 0] * 70 + 120 + rng.normal(0, 2, 240))
    train_data = {"x": x_train, "y": y_train, "ids": ["fit%d" % i for i in range(240)]}
    x_val = rng.normal(size=(120, 4))
    y_val = np.abs(x_val[:, 0] * 70 + 120 + rng.normal(0, 2, 120))
    validation = {"x": x_val, "y": y_val, "groups": ["FD001"] * 60 + ["FD002"] * 60,
                  "sha256": "sha256:candidate"}
    plan = r27_aux.round_plan(dataset, [])
    built = r27_aux.build_candidate(dataset, "regression", train_data, validation, main,
                                    family_name="hgb", seed=17, round_index=start_round,
                                    plan=plan)
    return main, built, validation, plan


def test_build_candidate_writes_r28_declaration_and_artifact(monkeypatch, tmp_path):
    _clear_r27_env(monkeypatch)
    main, built, validation, plan = _build_hgb_candidate(monkeypatch, tmp_path)
    declaration = built["declaration"]
    assert built["attached"] is True and built["weight"] > 0
    assert declaration["family"] == "hgb"
    assert declaration["target_transform"] == "sqrt"
    assert declaration["family_params"]["max_iter"] == 12
    assert "start_round" not in declaration or declaration["start_round"] != 1
    assert declaration["plan"]["r27_family"] == "hgb"
    main.save(tmp_path / "checkpoint.npz")
    files = r27_aux.save_aux(tmp_path, {"family_model": built["family_model"],
                                        "declaration": declaration})
    assert files == ["aux_r28_hgb.joblib", "aux_r28_hgb.json"]
    assert set(r27_aux.aux_inventory(tmp_path)) == {"aux_r28_hgb.joblib", "aux_r28_hgb.json"}
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, r27_aux.AuxBlendedModel)
    # end-to-end: the deployed predictor equals the selection-time arithmetic
    backend = aux_family.get("hgb")
    native = aux_family.target_inverse(backend.predict(built["family_model"], validation["x"]),
                                       "sqrt")
    stacked = main.predict(validation["x"])
    expected = aux_family.blend(stacked, native, built["weight"], "raw")
    assert np.allclose(loaded.predict(validation["x"]), expected, atol=1e-9)


def test_start_round_prevents_hgb_before_the_registered_round(monkeypatch, tmp_path):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "hgb")
    monkeypatch.setenv(r27_aux.MODE_ENV, "fixed")
    monkeypatch.setenv(r27_aux.START_ROUND_ENV, "5")
    monkeypatch.setenv(r27_aux.ROUND_ENV, "2")
    plan = r27_aux.round_plan("C", [{"round": 1}])
    assert plan["enabled"] is False
    assert plan["reason"] == "before_registered_start_round"
    monkeypatch.setenv(r27_aux.ROUND_ENV, "5")
    plan = r27_aux.round_plan("C", [{"round": n} for n in range(1, 5)])
    assert plan["enabled"] is True and plan["family"] == "hgb"
    assert plan["start_round"] == 5


def test_sqrt_blend_space_is_selected_and_declared(monkeypatch, tmp_path):
    _clear_r27_env(monkeypatch)
    monkeypatch.setenv(r27_aux.FAMILY_ENV, "hgb")
    monkeypatch.setenv(r27_aux.PARAMS_ENV, json.dumps(_small_params()))
    monkeypatch.setenv(r27_aux.BLEND_SPACE_ENV, "sqrt")
    main = _regression_main(features=4)
    rng = np.random.default_rng(31)
    x_train = rng.normal(size=(200, 4))
    y_train = np.abs(x_train[:, 0] * 60 + 100 + rng.normal(0, 2, 200))
    train_data = {"x": x_train, "y": y_train, "ids": ["fit%d" % i for i in range(200)]}
    x_val = rng.normal(size=(100, 4))
    y_val = np.abs(x_val[:, 0] * 60 + 100 + rng.normal(0, 2, 100))
    validation = {"x": x_val, "y": y_val, "groups": ["FD001"] * 50 + ["FD002"] * 50,
                  "sha256": "sha256:blendspace"}
    plan = r27_aux.round_plan("C", [])
    built = r27_aux.build_candidate("C", "regression", train_data, validation, main,
                                    family_name="hgb", seed=19, round_index=1, plan=plan)
    declaration = built["declaration"]
    assert declaration["blend_space"] == "sqrt"
    assert declaration["selection"]["blend_space"] == "sqrt"
    # candidates in the record are scored in the sqrt blend space
    weight = built["weight"]
    native = aux_family.target_inverse(
        aux_family.get("hgb").predict(built["family_model"], x_val), "sqrt")
    _, family_row = None, next(row for row in declaration["selection"]["candidates"]
                               if abs(row["weight"] - weight) < 1e-12)
    assert np.isfinite(family_row["rmse"])
    stacked = main.predict(x_val)
    blended = aux_family.blend(stacked, native, weight, "sqrt")
    assert abs(np.sqrt(np.mean((blended - y_val) ** 2)) - family_row["rmse"]) < 1e-6


# ---------------------------------------------------------------------------
# fail-safes: the formal predict worker must never crash
# ---------------------------------------------------------------------------
def _deployable_hgb(tmp_path, monkeypatch):
    main, built, validation, plan = _build_hgb_candidate(monkeypatch, tmp_path)
    main.save(tmp_path / "checkpoint.npz")
    r27_aux.save_aux(tmp_path, {"family_model": built["family_model"],
                                "declaration": built["declaration"]})
    return main, built, validation


def test_missing_payload_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    (tmp_path / "aux_r28_hgb.joblib").unlink()
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)
    assert np.array_equal(loaded.predict(validation["x"]), main.predict(validation["x"]))


def test_tampered_declaration_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    (tmp_path / "aux_r28_hgb.json").write_text("{}", encoding="utf-8")
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)


def test_missing_sklearn_at_load_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    backend = aux_family.get("hgb")

    def unavailable(directory):
        raise ImportError("No module named 'sklearn'")

    monkeypatch.setattr(backend, "load", unavailable)
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)
    assert np.array_equal(loaded.predict(validation["x"]), main.predict(validation["x"]))


def test_feature_count_mismatch_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    declaration_path = tmp_path / "aux_r28_hgb.json"
    declaration = json.loads(declaration_path.read_text(encoding="utf-8"))
    import joblib
    payload = joblib.load(tmp_path / "aux_r28_hgb.joblib")
    payload["feature_count"] = 99
    joblib.dump(payload, tmp_path / "aux_r28_hgb.joblib", compress=3)
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, Model)
    assert np.array_equal(loaded.predict(validation["x"]), main.predict(validation["x"]))
    assert declaration["blend_weight"] > 0  # declaration itself was valid


def test_raising_predict_at_runtime_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    assert isinstance(loaded, r27_aux.AuxBlendedModel)

    def broken(model, x):
        raise RuntimeError("simulated estimator failure")

    monkeypatch.setattr(loaded._backend, "predict", broken)
    predictions = loaded.predict(validation["x"])
    assert np.array_equal(predictions, main.predict(validation["x"]))
    assert loaded._degraded is not None


def test_nonfinite_blend_falls_back_to_main(tmp_path, monkeypatch):
    main, built, validation = _deployable_hgb(tmp_path, monkeypatch)
    loaded = r27_aux.load_checkpoint_predictor(tmp_path / "checkpoint.npz")
    backend = loaded._backend
    monkeypatch.setattr(backend, "predict",
                        lambda model, x: np.full(len(x), np.nan))
    predictions = loaded.predict(validation["x"])
    assert np.array_equal(predictions, main.predict(validation["x"]))


def test_saved_payload_is_numpy_version_portable(tmp_path):
    """R28 trial-delivery compatibility: the saved payload must not carry numpy
    random-state objects that numpy 1.x (the official env) cannot unpickle.

    sklearn keeps the fit-time ``_feature_subsample_rng`` on the estimator; that
    attribute is never read by ``predict``.  ``save`` strips it from the
    serialised copy only, records what was stripped, and predictions stay
    bit-identical.  This is a serialisation-only fix, not a model change.
    """
    import joblib

    backend = aux_family.get("hgb")
    x, y = _synthetic()
    model = backend.train("regression", x, y, seed=7, params=_small_params())
    predictions = backend.predict(model, x)
    backend.save(tmp_path, model)
    payload = joblib.load(tmp_path / "aux_r28_hgb.joblib")
    stripped = payload["serialization"]["stripped_estimator_state"]
    assert "_feature_subsample_rng" in stripped
    estimator_state = vars(payload["estimator"])
    assert not any(isinstance(value, (np.random.Generator, np.random.RandomState))
                   for value in estimator_state.values()), estimator_state.keys()
    # The live model is not mutated by the save path.
    assert hasattr(model["estimator"], "_feature_subsample_rng")
    assert np.array_equal(backend.predict(payload, x), predictions)
    reloaded = backend.load(tmp_path)
    assert np.array_equal(backend.predict(reloaded, x), predictions)
