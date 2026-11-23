"""Unit tests for the R28-B nested MLP family backend (platform_sdk/r28_bearing_family.py).

Run:  .venv\\Scripts\\python.exe -m pytest tests/unit/test_r28_bearing_family.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT / "src", ROOT / "platform_sdk", ROOT / "platform_sdk" / "sdk"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import aux_family  # noqa: E402
import r27_aux  # noqa: E402
import r28_bearing_family as family_module  # noqa: E402
from baselines.model import Model  # noqa: E402

BACKEND_NAME = "mlp_sqrt_ens3"


def synthetic(rows=80, features=6, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, features))
    y = np.clip(50.0 + 120.0 * x[:, 0] + 20.0 * rng.normal(size=rows), 0.0, 400.0)
    return x, y


def small_params():
    return {"hidden": 8, "members": 2, "max_iter": 50, "learning_rate_init": 0.01,
            "batch_size": 16, "validation_fraction": 0.2, "n_iter_no_change": 2}


def test_extension_registered():
    assert aux_family.EXTENSION_STATUS.get("loaded") is True, aux_family.EXTENSION_STATUS
    assert BACKEND_NAME in aux_family.names()
    backend = aux_family.get(BACKEND_NAME)
    assert backend.declaration_names == (family_module.DECLARATION_NAME,)
    assert backend.model_files == (family_module.MODEL_FILE,)
    assert backend.tasks == ("regression",)
    inventory = aux_family.inventory()[BACKEND_NAME]
    assert inventory["records_params"] is True
    # TARGET_TRANSFORMS keeps the frozen R27 spellings working after the R28 rename.
    assert "identity" in aux_family.TARGET_TRANSFORMS
    assert "raw" in aux_family.TARGET_TRANSFORMS


def test_default_params_and_validation():
    backend = aux_family.get(BACKEND_NAME)
    params = backend.default_params("regression")
    assert params["hidden"] == 64 and params["members"] == 3
    with pytest.raises(ValueError):
        backend.default_params("classification")
    with pytest.raises(ValueError):
        backend.train("regression", *synthetic(), seed=1, params={"unknown": 1})


def test_train_predict_shape_and_range():
    backend = aux_family.get(BACKEND_NAME)
    x, y = synthetic()
    model = backend.train("regression", x, y, seed=20261166, params=small_params())
    description = backend.describe(model)
    assert description["task"] == "regression"
    assert description["feature_count"] == x.shape[1]
    assert description["target_transform"] == "sqrt"
    prediction = backend.predict(model, x)
    assert prediction.shape == (len(x),)
    assert np.all(np.isfinite(prediction)) and np.all(prediction >= 0)
    with pytest.raises(ValueError):
        backend.predict(model, x[:, : x.shape[1] - 1])


def test_save_load_roundtrip(tmp_path):
    backend = aux_family.get(BACKEND_NAME)
    x, y = synthetic()
    model = backend.train("regression", x, y, seed=20261166, params=small_params())
    prediction = backend.predict(model, x)
    files = backend.save(tmp_path, model)
    assert files == [family_module.MODEL_FILE]
    payload = tmp_path / family_module.MODEL_FILE
    assert payload.is_file() and payload.stat().st_size < family_module.MAX_PAYLOAD_BYTES
    reloaded = backend.load(tmp_path)
    assert np.array_equal(prediction, backend.predict(reloaded, x))
    assert backend.describe(reloaded)["feature_count"] == x.shape[1]
    # payload is plain numpy: no sklearn objects / pickles
    with np.load(payload, allow_pickle=False) as arrays:
        assert "w1" in arrays.files and "scaler_mean" in arrays.files


def test_bad_payload_rejected(tmp_path):
    backend = aux_family.get(BACKEND_NAME)
    with pytest.raises(ValueError):
        backend.load(tmp_path)  # missing payload
    payload = tmp_path / family_module.MODEL_FILE
    np.savez_compressed(payload, meta_json=np.array(json.dumps(
        {"format": "wrong", "family": BACKEND_NAME})))
    with pytest.raises(ValueError):
        backend.load(tmp_path)


def _regression_checkpoint(tmp_path, x, y, features):
    model = Model("regression", ["p%d" % index for index in range(features)], [], x, y,
                  hidden=8, seed=42)
    model.fit(x, y, 2)
    path = tmp_path / "checkpoint.npz"
    model.save(path)
    return path, model


def test_aux_layer_end_to_end(tmp_path):
    """train -> save_aux -> load_checkpoint_predictor -> exact blend arithmetic."""
    backend = aux_family.get(BACKEND_NAME)
    x, y = synthetic()
    checkpoint, main = _regression_checkpoint(tmp_path, x, y, x.shape[1])
    train_data = {"x": x, "y": y, "ids": ["fit-%03d" % index for index in range(len(x))]}
    validation_data = {"x": x, "y": y, "ids": ["val-%03d" % index for index in range(len(x))],
                       "groups": ["device-%d" % (index % 2) for index in range(len(x))],
                       "sha256": "test"}
    plan = {"enabled": True, "family": BACKEND_NAME, "r27_mode": "fixed"}
    built = r27_aux.build_candidate("B", "regression", train_data, validation_data, main,
                                    family_name=BACKEND_NAME, seed=42, round_index=5,
                                    plan=plan, parent_model=main)
    declaration = built["declaration"]
    assert declaration["family"] == BACKEND_NAME
    assert declaration["target_transform"] == "identity"
    assert declaration["family_params"]["hidden"] == 64
    weight = declaration["blend_weight"]
    assert 0.0 <= weight <= 1.0
    r27_aux.save_aux(tmp_path, built)
    assert (tmp_path / family_module.DECLARATION_NAME).is_file()
    assert (tmp_path / family_module.MODEL_FILE).is_file()
    deployable = r27_aux.load_checkpoint_predictor(checkpoint)
    main_prediction = main.predict(x)
    family_prediction = backend.predict(built["family_model"], x)
    expected = (1.0 - weight) * main_prediction + weight * family_prediction
    assert np.allclose(deployable.predict(x), expected, atol=1e-12)
    # inventory sees both aux files and stays inside the platform cap
    inventory = r27_aux.aux_inventory(tmp_path)
    assert set(inventory) == {family_module.DECLARATION_NAME, family_module.MODEL_FILE}
    assert inventory[family_module.MODEL_FILE]["bytes"] < 64 * 1024 * 1024
