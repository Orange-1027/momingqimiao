"""R27 unit contracts: pure-NumPy model families (ExtraTrees/RandomForest/Ridge).

No sklearn / pandas / xgboost / torch, no network, no raw A-package data.
Run from the repository root:

    $env:PYTHONUTF8='1'
    $env:PYTHONPATH='D:\\zhixun-engine\\src;D:\\zhixun-engine\\platform_sdk;D:\\zhixun-engine\\platform_sdk\\sdk'
    & .venv/Scripts/python.exe -m pytest tests/unit/test_r27_numpy_family.py -q --tb=short

Covered contracts (task R27 / task-10):
* public surface, defaults (trees <= 40, depth <= 8) and pure-NumPy sourcing;
* classification probability matrix (rows sum to 1) / regression (n,);
* learning on separable classification and near-linear regression data;
* determinism for a fixed seed, and a different seed changing the model;
* single-file .npz save/load: identical predictions, JSON metadata, basic
  dtypes, allow_pickle=False, deterministic bytes, corrupt artifacts rejected;
* single-row == batched prediction (bit-identical) and single-row latency;
* blend weight=0 byte-identical boundary, weight=1, midpoint semantics;
* parameter overrides/validation, A-style (6 classes, 128 features) and
  C-style (24 features) interfaces, and a large-input/chunked training smoke.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "platform_sdk"), str(ROOT / "platform_sdk/sdk"), str(ROOT / "src")]

from numpy_family import (  # noqa: E402
    DEFAULT_PARAMS, FAMILIES, FORMAT, TASKS, blend, load_family, predict_family,
    predict_family_one, save_family, train_family,
)

CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
MODULE_PATH = ROOT / "platform_sdk/numpy_family.py"


# ---------------------------------------------------------------------------
# synthetic helpers / fixtures
# ---------------------------------------------------------------------------
def classification_data(rows=900, features=12, classes=6, seed=7):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.0, size=(classes, features))
    labels = rng.integers(0, classes, size=rows)
    matrix = centers[labels] + rng.normal(0.0, 0.7, size=(rows, features))
    return matrix, labels


def regression_data(rows=800, features=8, seed=11):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 1.0, size=(rows, features))
    target = (3.0 * matrix[:, 0] - 2.0 * matrix[:, 1] + 0.5 * matrix[:, 2]
              + 5.0 + rng.normal(0.0, 0.05, size=rows))
    return matrix, target


@pytest.fixture(scope="module")
def classification():
    return classification_data()


@pytest.fixture(scope="module")
def regression():
    return regression_data()


@pytest.fixture(scope="module")
def classifiers(classification):
    matrix, labels = classification
    common = {"classes": list(CLASSES), "n_estimators": 24, "max_depth": 6}
    return {
        "extra_trees": train_family("extra_trees", "classification", matrix, labels,
                                    seed=42, params=dict(common)),
        "random_forest": train_family("random_forest", "classification", matrix, labels,
                                      seed=42, params=dict(common, n_estimators=16)),
    }


@pytest.fixture(scope="module")
def regressors(regression):
    matrix, target = regression
    tree_params = {"n_estimators": 16, "max_depth": 5}
    return {
        "extra_trees": train_family("extra_trees", "regression", matrix, target,
                                    seed=42, params=dict(tree_params)),
        "random_forest": train_family("random_forest", "regression", matrix, target,
                                      seed=42, params=dict(tree_params)),
        "ridge": train_family("ridge", "regression", matrix, target, seed=42),
    }


# ---------------------------------------------------------------------------
# public surface / purity
# ---------------------------------------------------------------------------
def test_public_constants_and_defaults():
    assert FAMILIES == ("extra_trees", "random_forest", "ridge")
    assert TASKS == ("classification", "regression")
    assert FORMAT == "r27.numpy-family/1.0"
    for family in ("extra_trees", "random_forest"):
        defaults = DEFAULT_PARAMS[family]
        assert 1 <= defaults["n_estimators"] <= 40
        assert 1 <= defaults["max_depth"] <= 8
        assert defaults["min_samples_split"] >= 2 * defaults["min_samples_leaf"]
        assert defaults["bootstrap"] is (family == "random_forest")
    assert set(DEFAULT_PARAMS["ridge"]) == {"alpha", "standardize", "fit_intercept"}


def test_module_is_pure_numpy_and_stdlib():
    source = MODULE_PATH.read_text(encoding="utf-8")
    forbidden = re.compile(
        r"(?m)^\s*(?:import|from)\s+"
        r"(?:sklearn|scipy|pandas|xgboost|lightgbm|catboost|torch|tensorflow)\b")
    assert forbidden.search(source) is None
    assert "import numpy as np" in source
    for stdlib in ("hashlib", "io", "json", "math", "zipfile", "pathlib"):
        assert stdlib in source


# ---------------------------------------------------------------------------
# prediction contracts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["extra_trees", "random_forest"])
def test_classification_probability_contract(classifiers, family):
    model = classifiers[family]
    matrix, labels = classification_data()
    predictions = predict_family(model, matrix)
    assert predictions.shape == (len(matrix), 6)
    assert predictions.dtype == np.float64
    assert np.all(predictions >= 0.0)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-9)
    one = predict_family_one(model, matrix[0])
    assert isinstance(one, np.ndarray) and one.shape == (6,)
    assert np.allclose(one.sum(), 1.0, atol=1e-9)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_regression_output_contract(regressors, family):
    model = regressors[family]
    matrix, _ = regression_data()
    predictions = predict_family(model, matrix)
    assert predictions.shape == (len(matrix),)
    assert predictions.dtype == np.float64
    assert np.all(np.isfinite(predictions))
    assert isinstance(predict_family_one(model, matrix[0]), np.float64)


def test_classification_learns_separable_data(classifiers):
    matrix, labels = classification_data()
    for family, model in classifiers.items():
        accuracy = float((predict_family(model, matrix).argmax(axis=1) == labels).mean())
        assert accuracy > 0.95, family
    # honest held-out check: train on the first 700 rows, evaluate on the rest.
    split = 700
    model = train_family("extra_trees", "classification", matrix[:split], labels[:split],
                         seed=42, params={"classes": list(CLASSES),
                                          "n_estimators": 24, "max_depth": 6})
    accuracy = float((predict_family(model, matrix[split:]).argmax(axis=1)
                      == labels[split:]).mean())
    assert accuracy > 0.85


@pytest.mark.parametrize("family", list(FAMILIES))
def test_regression_learns_near_linear_data(regressors, family):
    matrix, target = regression_data()
    predictions = predict_family(regressors[family], matrix)
    correlation = float(np.corrcoef(predictions, target)[0, 1])
    assert correlation > 0.90, family


def test_predict_rejects_wrong_shape_and_nonfinite(classifiers):
    model = classifiers["extra_trees"]
    with pytest.raises(ValueError):
        predict_family(model, np.zeros((5, 3)))
    with pytest.raises(ValueError):
        predict_family(model, np.zeros((5, 12)) + np.nan)
    with pytest.raises(ValueError):
        predict_family_one(model, np.zeros(3))
    empty = predict_family(model, np.zeros((0, 12)))
    assert empty.shape == (0, 6) and empty.dtype == np.float64


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
def test_same_seed_is_bit_identical(classification):
    matrix, labels = classification
    params = {"classes": list(CLASSES), "n_estimators": 12, "max_depth": 5}
    first = train_family("extra_trees", "classification", matrix, labels,
                         seed=2026, params=dict(params))
    second = train_family("extra_trees", "classification", matrix, labels,
                          seed=2026, params=dict(params))
    assert set(first["arrays"]) == set(second["arrays"])
    for name in first["arrays"]:
        assert np.array_equal(first["arrays"][name], second["arrays"][name]), name
    assert np.array_equal(predict_family(first, matrix), predict_family(second, matrix))
    assert first["meta"]["train_ids_sha256"] == second["meta"]["train_ids_sha256"]


def test_different_seed_changes_the_model(classification):
    matrix, labels = classification
    params = {"classes": list(CLASSES), "n_estimators": 8, "max_depth": 4}
    first = train_family("extra_trees", "classification", matrix, labels,
                         seed=1, params=dict(params))
    second = train_family("extra_trees", "classification", matrix, labels,
                          seed=2, params=dict(params))
    assert not np.array_equal(first["arrays"]["node_threshold"],
                              second["arrays"]["node_threshold"])
    assert not np.array_equal(predict_family(first, matrix),
                              predict_family(second, matrix))


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", [("classification", "extra_trees"),
                                  ("classification", "random_forest"),
                                  ("regression", "extra_trees"),
                                  ("regression", "random_forest"),
                                  ("regression", "ridge")])
def test_save_load_roundtrip(tmp_path, classifiers, regressors, case):
    task, family = case
    if task == "classification":
        model = classifiers[family]
        matrix, _ = classification_data()
    else:
        model = regressors[family]
        matrix, _ = regression_data()
    directory = tmp_path / "artifact"
    directory.mkdir()
    path = save_family(directory / "family.npz", model)
    assert path.is_file() and path.suffix == ".npz"
    assert [entry.name for entry in directory.iterdir()] == ["family.npz"]
    filesize = path.stat().st_size
    assert 0 < filesize < 16 * 1024 * 1024
    with np.load(path, allow_pickle=False) as archive:
        assert "meta" in archive.files
        meta_member = archive["meta"]
        assert meta_member.dtype.kind == "U"
        meta = json.loads(str(meta_member.reshape(-1)[0]))
        for key in ("format", "family", "task", "params", "classes",
                    "feature_count", "seed", "train_rows", "train_ids_sha256"):
            assert key in meta
        for name in archive.files:
            if name != "meta":
                assert archive[name].dtype.kind in "if"
    loaded = load_family(path)
    assert loaded["meta"] == model["meta"]
    assert loaded["family"] == family and loaded["task"] == task
    expected = predict_family(model, matrix)
    assert np.array_equal(predict_family(loaded, matrix), expected)
    assert np.array_equal(predict_family_one(loaded, matrix[0]),
                          predict_family_one(model, matrix[0]))


def test_saved_bytes_are_deterministic(tmp_path, classifiers):
    model = classifiers["extra_trees"]
    first = save_family(tmp_path / "a.npz", model)
    second = save_family(tmp_path / "b.npz", model)
    assert first.read_bytes() == second.read_bytes()


def test_load_rejects_malformed_artifacts(tmp_path, classifiers):
    model = classifiers["extra_trees"]
    good = save_family(tmp_path / "good.npz", model)

    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"this is not a numpy archive")
    with pytest.raises(ValueError):
        load_family(garbage)

    missing_meta = tmp_path / "missing_meta.npz"
    np.savez(missing_meta, node_feature=model["arrays"]["node_feature"],
             node_threshold=model["arrays"]["node_threshold"],
             node_left=model["arrays"]["node_left"],
             node_right=model["arrays"]["node_right"],
             node_value=model["arrays"]["node_value"],
             tree_offsets=model["arrays"]["tree_offsets"])
    with pytest.raises(ValueError):
        load_family(missing_meta)

    bad_meta = tmp_path / "bad_meta.npz"
    np.savez(bad_meta, meta=np.asarray("{not json"),
             **{name: value for name, value in model["arrays"].items()})
    with pytest.raises(ValueError):
        load_family(bad_meta)

    with pytest.raises(ValueError):
        load_family(tmp_path / "does_not_exist.npz")
    with pytest.raises(ValueError):
        load_family(tmp_path)
    assert load_family(good)["family"] == "extra_trees"


def test_training_identity_digest(classification):
    matrix, labels = classification
    identifiers = ["row-%05d" % index for index in range(len(matrix))]
    model = train_family("extra_trees", "classification", matrix, labels, seed=42,
                         params={"classes": list(CLASSES), "n_estimators": 4,
                                 "max_depth": 3, "train_ids": identifiers})
    expected = hashlib.sha256("\n".join(sorted(identifiers)).encode("utf-8")).hexdigest()
    assert model["meta"]["train_ids_sha256"] == expected
    assert model["meta"]["train_ids_source"] == "params.train_ids"
    fallback = train_family("extra_trees", "classification", matrix, labels, seed=42,
                            params={"classes": list(CLASSES), "n_estimators": 4,
                                    "max_depth": 3})
    digest = fallback["meta"]["train_ids_sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert fallback["meta"]["train_ids_source"] == "features"
    assert fallback["meta"]["train_rows"] == len(matrix)


# ---------------------------------------------------------------------------
# single-row path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["extra_trees", "random_forest"])
def test_single_row_is_bit_identical_to_batch(classifiers, family):
    model = classifiers[family]
    matrix, _ = classification_data()
    batched = predict_family(model, matrix[:16])
    singles = np.stack([predict_family_one(model, row) for row in matrix[:16]])
    assert np.array_equal(singles, batched)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_single_row_regression_is_bit_identical_to_batch(regressors, family):
    model = regressors[family]
    matrix, _ = regression_data()
    batched = predict_family(model, matrix[:16])
    singles = np.array([predict_family_one(model, row) for row in matrix[:16]])
    assert np.array_equal(singles, batched)


def test_single_row_latency_is_under_ten_milliseconds(tmp_path):
    matrix, labels = classification_data(rows=1200, features=128, classes=6)
    model = train_family("extra_trees", "classification", matrix, labels, seed=42,
                         params={"classes": list(CLASSES)})
    assert model["meta"]["params"]["n_estimators"] == 40
    assert model["meta"]["params"]["max_depth"] == 8
    row = matrix[0]
    for _ in range(20):
        predict_family_one(model, row)
    samples = []
    for _ in range(300):
        start = time.perf_counter()
        predict_family_one(model, row)
        samples.append(time.perf_counter() - start)
    median = float(np.median(samples))
    assert median < 0.010, "single-row inference must stay under 10 ms (got %.4f)" % median
    assert np.array_equal(predict_family_one(model, row), predict_family(model, row[None])[0])


# ---------------------------------------------------------------------------
# blending
# ---------------------------------------------------------------------------
def test_blend_weight_zero_is_byte_identical(classifiers, regressors):
    matrix, _ = classification_data()
    probabilities = predict_family(classifiers["extra_trees"], matrix)
    candidate = predict_family(classifiers["random_forest"], matrix) * 0.5
    blended = blend(probabilities, candidate, 0.0)
    assert blended.dtype == probabilities.dtype
    assert np.array_equal(blended, probabilities)
    regression_matrix, _ = regression_data()
    main = predict_family(regressors["ridge"], regression_matrix)
    family = predict_family(regressors["extra_trees"], regression_matrix)
    assert np.array_equal(blend(main, family, 0.0), main)


def test_blend_boundaries_and_midpoint(classifiers, regressors):
    matrix, _ = classification_data()
    main = predict_family(classifiers["extra_trees"], matrix)
    family = predict_family(classifiers["random_forest"], matrix)
    assert np.array_equal(blend(main, family, 1.0), family)
    middle = blend(main, family, 0.25)
    assert np.array_equal(middle, 0.75 * main + 0.25 * family)
    assert np.all(middle >= 0.0)
    assert np.allclose(middle.sum(axis=1), 1.0, atol=1e-9)
    regression_matrix, _ = regression_data()
    main = predict_family(regressors["ridge"], regression_matrix)
    family = predict_family(regressors["extra_trees"], regression_matrix)
    expected = 0.6 * main + 0.4 * family
    assert np.array_equal(blend(main, family, 0.4), expected)


def test_blend_rejects_invalid_inputs(classifiers):
    matrix, _ = classification_data()
    predictions = predict_family(classifiers["extra_trees"], matrix[:10])
    for weight in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            blend(predictions, predictions, weight)
    with pytest.raises(ValueError):
        blend(predictions, predictions, True)
    with pytest.raises(ValueError):
        blend(predictions, predictions[:5], 0.5)
    with pytest.raises(ValueError):
        blend(predictions[0], predictions, 0.5)
    with pytest.raises(ValueError):
        blend(predictions, np.full_like(predictions, np.inf), 0.5)


# ---------------------------------------------------------------------------
# parameters / A-style and C-style interfaces
# ---------------------------------------------------------------------------
def test_parameter_overrides_are_recorded_and_validated(classification):
    matrix, labels = classification
    model = train_family("extra_trees", "classification", matrix, labels, seed=42,
                         params={"classes": list(CLASSES), "n_estimators": 3,
                                 "max_depth": 3, "max_features": 2,
                                 "min_samples_leaf": 4, "max_leaf_nodes": 8})
    resolved = model["meta"]["params"]
    assert resolved["n_estimators"] == 3 and resolved["max_depth"] == 3
    assert resolved["max_features"] == 2 and resolved["min_samples_leaf"] == 4
    assert int(model["arrays"]["tree_offsets"].size - 1) == 3
    leaves = int(np.sum(model["arrays"]["node_feature"] < 0))
    assert leaves <= 3 * 8, "max_leaf_nodes budget must bound the leaf count"
    invalid = [
        {"classes": list(CLASSES), "unknown_key": 1},
        {"classes": list(CLASSES), "max_leaf_nodes": 1},
        {"classes": list(CLASSES), "min_samples_leaf": 5, "min_samples_split": 4},
        {"classes": list(CLASSES), "bootstrap": "yes"},
        {"classes": list(CLASSES)[:3]},
    ]
    for params in invalid:
        with pytest.raises(ValueError):
            train_family("extra_trees", "classification", matrix, labels, params=params)
    with pytest.raises(ValueError):
        train_family("gradient_boosting", "classification", matrix, labels)
    with pytest.raises(ValueError):
        train_family("extra_trees", "ranking", matrix, labels)
    with pytest.raises(ValueError):
        train_family("ridge", "classification", matrix, labels)
    with pytest.raises(ValueError):
        train_family("extra_trees", "classification", matrix, labels, seed=-1)
    with pytest.raises(ValueError):
        train_family("extra_trees", "classification", matrix[:-1], labels)
    with pytest.raises(ValueError):
        train_family("extra_trees", "classification", matrix, labels.astype(np.float64) + 0.5)
    bad = matrix.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        train_family("extra_trees", "classification", bad, labels)


def test_parameter_aliases_and_shared_call_site_tolerance(classification, regression):
    matrix, labels = classification
    # ``n_trees`` is the alias used by the R27 aux wrapper call site.
    model = train_family("extra_trees", "classification", matrix, labels, seed=42,
                         params={"classes": list(CLASSES), "n_trees": 5,
                                 "max_depth": 4})
    assert model["meta"]["params"]["n_estimators"] == 5
    assert int(model["arrays"]["tree_offsets"].size - 1) == 5
    with pytest.raises(ValueError):
        train_family("extra_trees", "classification", matrix, labels,
                     params={"n_trees": 5, "n_estimators": 5})
    # A shared parameter dict may carry tree knobs into the ridge branch; ridge
    # records and ignores them instead of rejecting the whole round.
    regression_matrix, target = regression
    ridge = train_family("ridge", "regression", regression_matrix, target, seed=42,
                         params={"n_trees": 24, "max_depth": 6})
    assert ridge["meta"]["params"]["alpha"] == 1.0
    assert ridge["meta"]["params"]["n_estimators"] == 24
    predictions = predict_family(ridge, regression_matrix)
    assert predictions.shape == (len(regression_matrix),)
    assert np.all(np.isfinite(predictions))


def test_a_style_interface_six_classes_128_features(tmp_path):
    matrix, labels = classification_data(rows=2500, features=128, classes=6, seed=3)
    model = train_family("extra_trees", "classification", matrix, labels, seed=42,
                         params={"classes": list(CLASSES), "n_estimators": 20,
                                 "max_depth": 6})
    predictions = predict_family(model, matrix)
    assert predictions.shape == (2500, 6)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-9)
    assert float((predictions.argmax(axis=1) == labels).mean()) > 0.90
    artifact = save_family(tmp_path / "a.npz", model)
    assert artifact.stat().st_size < 16 * 1024 * 1024
    assert np.array_equal(predict_family(load_family(artifact), matrix), predictions)


def test_c_style_interface_24_features():
    matrix, target = regression_data(rows=6000, features=24, seed=5)
    for family in ("extra_trees", "random_forest", "ridge"):
        params = None if family == "ridge" else {"n_estimators": 10, "max_depth": 5}
        model = train_family(family, "regression", matrix, target, seed=42, params=params)
        predictions = predict_family(model, matrix)
        assert predictions.shape == (6000,)
        correlation = float(np.corrcoef(predictions, target)[0, 1])
        assert correlation > 0.70, family


def test_large_input_and_row_subsample_are_bounded():
    rng = np.random.default_rng(21)
    matrix = rng.normal(size=(20000, 24))
    target = 2.0 * matrix[:, 0] - matrix[:, 1] + rng.normal(0.0, 0.1, size=20000)
    sampled = train_family("extra_trees", "regression", matrix, target, seed=42,
                           params={"n_estimators": 3, "max_depth": 3,
                                   "max_train_rows": 800})
    assert sampled["meta"]["train_rows"] == 800
    assert sampled["meta"]["source_train_rows"] == 20000
    predictions = predict_family(sampled, matrix)
    assert predictions.shape == (20000,) and np.all(np.isfinite(predictions))
    full = train_family("random_forest", "regression", matrix, target, seed=42,
                        params={"n_estimators": 2, "max_depth": 2,
                                "min_samples_split": 16, "min_samples_leaf": 8})
    assert full["meta"]["train_rows"] == 20000
    assert np.all(np.isfinite(predict_family(full, matrix)))


def test_batch_chunking_matches_single_rows(regressors):
    rng = np.random.default_rng(33)
    matrix = rng.normal(size=(70000, 8))
    model = regressors["extra_trees"]
    predictions = predict_family(model, matrix)
    assert predictions.shape == (70000,)
    for index in (0, 65535, 65536, 69999):
        assert predictions[index] == predict_family_one(model, matrix[index])


# ---------------------------------------------------------------------------
# ridge specifics
# ---------------------------------------------------------------------------
def test_ridge_matches_least_squares_and_shrinks():
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(600, 5))
    target = matrix @ np.array([1.5, -2.0, 0.5, 3.0, 0.0]) + 7.0 + rng.normal(0.0, 0.01, 600)
    design = np.column_stack([np.ones(len(matrix)), matrix])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    # Raw-feature fit with a negligible penalty reproduces ordinary least squares.
    near_ols = train_family("ridge", "regression", matrix, target, seed=42,
                            params={"alpha": 1e-10, "standardize": False})
    assert float(near_ols["arrays"]["intercept"]) == pytest.approx(coefficients[0], abs=1e-6)
    assert np.allclose(near_ols["arrays"]["coef"], coefficients[1:], atol=1e-6)
    # Standardised fit keeps centred features, so its intercept is mean(target)
    # while its predictions still match the OLS fit.
    standardised = train_family("ridge", "regression", matrix, target, seed=42,
                                params={"alpha": 1e-10})
    assert float(standardised["arrays"]["intercept"]) == pytest.approx(
        float(target.mean()), abs=1e-6)
    assert np.allclose(predict_family(standardised, matrix), design @ coefficients,
                       atol=1e-4)
    weak = train_family("ridge", "regression", matrix, target, seed=42,
                        params={"alpha": 1e-12})
    strong = train_family("ridge", "regression", matrix, target, seed=42,
                          params={"alpha": 1000.0})
    assert np.linalg.norm(strong["arrays"]["coef"]) < np.linalg.norm(weak["arrays"]["coef"])


def test_ridge_standardize_false_and_no_intercept_are_honest():
    rng = np.random.default_rng(6)
    matrix = rng.normal(size=(300, 3)) * 3.0 + 4.0
    target = matrix @ np.array([0.5, -1.0, 2.0]) + rng.normal(0.0, 0.01, 300)
    model = train_family("ridge", "regression", matrix, target, seed=42,
                         params={"alpha": 1e-8, "standardize": False,
                                 "fit_intercept": False})
    arrays = model["arrays"]
    assert np.all(arrays["mean"] == 0.0) and np.all(arrays["scale"] == 1.0)
    assert float(arrays["intercept"]) == 0.0
    manual = matrix @ arrays["coef"]
    assert np.allclose(predict_family(model, matrix), manual, atol=1e-12)
