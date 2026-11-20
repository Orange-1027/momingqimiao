"""Tests for the nested auxiliary model slot (platform_sdk/aux_models.py).

The test suite builds its own synthetic bundles so it never depends on research
artifacts; one optional parity case against the R18 engine reference runs only
when the repro artifact is present on this machine and is explicitly marked as
research evidence (it is NOT shipped in the image).
"""
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PLATFORM = ROOT / "platform_sdk"
for extra in (str(ROOT), str(PLATFORM), str(PLATFORM / "sdk")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import aux_models  # noqa: E402

REPRO_ENGINE = (ROOT / "outputs" / "experiments" / "r18-multimodel-autotrain"
                / "repro" / "engine")
REAL_AUX_NPZ = REPRO_ENGINE / "models" / "cand_E3p_aux.npz"
C_PATHS = list(aux_models._C_EXPECTED_PATHS)


# ---------------------------------------------------------------------------
# synthetic bundle helpers
# ---------------------------------------------------------------------------
def _stump(feature, threshold, left_value, right_value):
    """Three-node stump (root internal + two leaves) in the exported format."""
    return {
        "value": np.asarray([0.0, left_value, right_value], dtype=np.float64),
        "feature_idx": np.asarray([feature, 0, 0], dtype=np.int64),
        "num_threshold": np.asarray([threshold, 0.0, 0.0]),
        "missing_go_to_left": np.asarray([True, False, False], dtype=np.int8),
        "left": np.asarray([1, 0, 0], dtype=np.int64),
        "right": np.asarray([2, 0, 0], dtype=np.int64),
        "is_leaf": np.asarray([False, True, True], dtype=np.int8),
    }


def _write_c_bundle(directory, *, n_trees=3, seed=7, clip=15.0, override=None,
                    corrupt_tree=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    slots = 6
    arrays = {
        "baseline": np.asarray([0.5]),
        "n_trees": np.asarray([n_trees], dtype=np.int64),
        "cond_centroids": rng.normal(size=(slots, 3)).astype(np.float64),
        "cond_sensor_mean": rng.normal(size=(slots, 21)).astype(np.float64),
        "cond_sensor_scale": (1.0 + rng.random(size=(slots, 21))).astype(np.float64),
        "cond_n_slots": np.asarray([slots], dtype=np.int64),
        "cond_n_clusters": np.asarray([slots], dtype=np.int64),
        "meta_json": np.asarray([json.dumps({
            "arm": "synthetic-test", "clip_cycles": clip,
            "predict_feasible_from_single_sample": True,
            "features": "synthetic 27+1"})]),
    }
    for index in range(n_trees):
        tree = _stump(index % 28, float(rng.normal()),
                      float(rng.normal() * 2), float(rng.normal() * 2))
        if corrupt_tree and index == 0:
            tree["value"] = tree["value"].copy()
            tree["value"][1] = np.nan
        for suffix, value in tree.items():
            arrays["t%04d_%s" % (index, suffix)] = value
    npz_path = directory / "_synthetic_c.npz"
    np.savez_compressed(npz_path, **arrays)
    artifact = directory / "synthetic_c.bin"
    artifact.write_bytes(npz_path.read_bytes())
    npz_path.unlink()
    manifest = {
        "schema": aux_models.SCHEMA,
        "artifacts": {
            "C": {
                "enabled": True, "file": artifact.name,
                "format": aux_models.C_FORMAT,
                "bytes": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        },
    }
    if override:
        manifest["artifacts"]["C"].update(override)
    (directory / aux_models.MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return directory


def _write_a_bundle(directory, *, classes=("a", "b"), weight=0.5, corrupt=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n_classes = len(classes)
    arrays = {
        "baseline": np.zeros(n_classes, dtype=np.float64),
        "n_trees": np.asarray([1], dtype=np.int64),
        "meta_json": np.asarray([json.dumps({
            "kind": "histgb_classifier", "feature_dim": 4,
            "classes": list(classes), "fusion_weight": weight})]),
    }
    tree = {
        "value": np.zeros((3, n_classes)),
        "feature_idx": np.asarray([0, 0, 0], dtype=np.int64),
        "num_threshold": np.asarray([0.0, 0.0, 0.0]),
        "missing_go_to_left": np.asarray([False, False, False], dtype=np.int8),
        "left": np.asarray([1, 0, 0], dtype=np.int64),
        "right": np.asarray([2, 0, 0], dtype=np.int64),
        "is_leaf": np.asarray([False, True, True], dtype=np.int8),
    }
    tree["value"][1] = np.asarray([1.0, -1.0])
    tree["value"][2] = np.asarray([-1.0, 1.0])
    if corrupt:
        tree["value"][1] = np.asarray([np.nan, -1.0])
    for suffix, value in tree.items():
        arrays["t0000_" + suffix] = value
    npz_path = directory / "_synthetic_a.npz"
    np.savez_compressed(npz_path, **arrays)
    artifact = directory / "synthetic_a.bin"
    artifact.write_bytes(npz_path.read_bytes())
    npz_path.unlink()
    manifest = {
        "schema": aux_models.SCHEMA,
        "artifacts": {
            "A": {"enabled": True, "file": artifact.name,
                  "format": aux_models.A_FORMAT,
                  "bytes": artifact.stat().st_size,
                  "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
        },
    }
    (directory / aux_models.MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return directory


# ---------------------------------------------------------------------------
# independent reference implementation (verbatim mirror of the repro scalar path)
# ---------------------------------------------------------------------------
def _reference_correction(arrays, raw, mlp_prediction, clip):
    settings = np.asarray(raw, dtype=np.float64)[21:24]
    centroids = np.asarray(arrays["cond_centroids"], dtype=np.float64)
    labels = np.argmin(((settings[None, :] - centroids) ** 2).sum(axis=1))
    mean = np.asarray(arrays["cond_sensor_mean"], dtype=np.float64)[labels]
    scale = np.asarray(arrays["cond_sensor_scale"], dtype=np.float64)[labels]
    sensors = (np.asarray(raw, dtype=np.float64)[0:21] - mean) / scale
    slots = int(np.asarray(arrays["cond_n_slots"]).reshape(-1)[0])
    onehot = np.zeros(slots)
    onehot[min(labels, slots - 1)] = 1.0
    features = np.concatenate([sensors, onehot])
    design = np.concatenate([features, [float(mlp_prediction) / 100.0]])
    prediction = float(np.asarray(arrays["baseline"]).reshape(-1)[0])
    for index in range(int(np.asarray(arrays["n_trees"]).reshape(-1)[0])):
        prefix = "t%04d_" % index
        value = arrays[prefix + "value"]
        feature_idx = arrays[prefix + "feature_idx"]
        threshold = arrays[prefix + "num_threshold"]
        missing_left = arrays[prefix + "missing_go_to_left"].astype(bool)
        left = arrays[prefix + "left"]
        right = arrays[prefix + "right"]
        is_leaf = arrays[prefix + "is_leaf"].astype(bool)
        node = 0
        while not is_leaf[node]:
            if not np.isfinite(design[int(feature_idx[node])]):
                go_left = bool(missing_left[node])
            else:
                go_left = design[int(feature_idx[node])] <= threshold[node]
            node = int(left[node]) if go_left else int(right[node])
        prediction += float(value[node])
    return float(np.clip(prediction, -clip, clip))


def _load_arrays(path):
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


@pytest.fixture(autouse=True)
def _clean_aux_env(monkeypatch):
    monkeypatch.delenv(aux_models.MODE_ENV, raising=False)
    monkeypatch.delenv(aux_models.DIR_ENV, raising=False)
    aux_models.reset_cache()
    yield
    aux_models.reset_cache()


# ---------------------------------------------------------------------------
# default / manifest / delivery safety
# ---------------------------------------------------------------------------
def test_release_default_is_off():
    mode, source = aux_models.aux_mode()
    assert (mode, source) == ("off", "default")
    bundle, status = aux_models.load_bundle()
    assert bundle is None
    assert status["reason"] == "aux_off"


def test_unknown_mode_fails_closed(monkeypatch):
    monkeypatch.setenv(aux_models.MODE_ENV, "on")
    mode, source = aux_models.aux_mode()
    assert mode == "off"
    assert source.startswith("invalid:")
    bundle, status = aux_models.load_bundle()
    assert bundle is None and status["reason"] == "aux_off"


def test_shipped_aux_dir_has_no_enabled_artifact_and_no_npz():
    aux_dir = PLATFORM / "aux"
    manifest = json.loads((aux_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == aux_models.SCHEMA
    assert manifest["release_defaults"]["CONTEST_AUX_MODE"] == "off"
    assert all(entry.get("enabled") is False for entry in manifest["artifacts"].values())
    assert sorted(manifest["artifacts"]) == ["A", "B", "C"]
    assert not any(path.suffix == ".npz" for path in aux_dir.rglob("*"))
    total = sum(path.stat().st_size for path in aux_dir.rglob("*") if path.is_file())
    assert total < aux_models.AUX_TOTAL_BYTE_CAP


def test_module_dependencies_are_numpy_only():
    source = (PLATFORM / "aux_models.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"sklearn", "pandas", "torch", "scipy", "joblib", "xgboost", "lightgbm"}
    assert not (imported & forbidden), imported & forbidden
    assert "numpy" in imported


# ---------------------------------------------------------------------------
# C residual: numeric parity, fusion, fallback
# ---------------------------------------------------------------------------
def test_c_aux_numeric_parity_with_reference(tmp_path, monkeypatch):
    bundle_dir = _write_c_bundle(tmp_path / "bundle", n_trees=5, seed=11)
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    arrays = _load_arrays(bundle_dir / "synthetic_c.bin")
    rng = np.random.default_rng(3)
    component = aux_models.load_bundle()[0].components["C"]
    for _ in range(12):
        raw = rng.normal(scale=5.0, size=24)
        mlp = float(rng.uniform(1.0, 400.0))
        expected_correction = _reference_correction(arrays, raw, mlp, clip=15.0)
        outputs, meta = aux_models.fuse(
            dataset="C", task="regression", feature_paths=C_PATHS,
            raw_values=raw.tolist(), model_classes=[], mlp_outputs={"value": mlp})
        assert meta["applied"] is True
        assert meta["aux"] == "C"
        assert outputs["value"] == pytest.approx(max(0.0, mlp + expected_correction), abs=1e-12)
        assert component.point_features(raw)[0].shape == (27,)


def test_c_aux_fallback_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(tmp_path / "absent"))
    aux_models.reset_cache()
    original = {"value": 123.0}
    outputs, meta = aux_models.fuse(
        dataset="C", task="regression", feature_paths=C_PATHS,
        raw_values=[0.0] * 24, model_classes=[], mlp_outputs=original)
    assert outputs is original
    assert meta["applied"] is False
    assert meta["reason"] == "manifest_missing"


def test_c_aux_rejects_bad_input_without_raising(tmp_path, monkeypatch):
    bundle_dir = _write_c_bundle(tmp_path / "bundle", n_trees=2)
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    cases = [
        ([0.0] * 23, "c_feature_nonfinite"),   # wrong dimension
        ([0.0] * 23 + [float("nan")], "c_feature_dim_mismatch"),
    ]
    for raw, _reason in cases:
        outputs, meta = aux_models.fuse(
            dataset="C", task="regression", feature_paths=C_PATHS,
            raw_values=raw, model_classes=[], mlp_outputs={"value": 50.0})
        assert outputs == {"value": 50.0}
        assert meta["applied"] is False
        assert isinstance(meta["reason"], str) and meta["reason"]
    # a malformed feature schema must also fall back, not raise
    outputs, meta = aux_models.fuse(
        dataset="C", task="regression", feature_paths=["bad"] * 24,
        raw_values=[0.0] * 24, model_classes=[], mlp_outputs={"value": 7.0})
    assert outputs == {"value": 7.0}
    assert meta["reason"] == "c_feature_schema_mismatch"


def test_bundle_integrity_failures_fall_back(tmp_path, monkeypatch):
    # SHA mismatch
    bundle_dir = _write_c_bundle(tmp_path / "sha", override={"sha256": "0" * 64})
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    outputs, meta = aux_models.fuse(
        dataset="C", task="regression", feature_paths=C_PATHS,
        raw_values=[0.0] * 24, model_classes=[], mlp_outputs={"value": 9.0})
    assert outputs == {"value": 9.0}
    assert meta["reason"] == "artifact_sha256_mismatch"
    # non-finite tree value is rejected at load time
    corrupt_dir = _write_c_bundle(tmp_path / "corrupt", corrupt_tree=True)
    monkeypatch.setenv(aux_models.DIR_ENV, str(corrupt_dir))
    aux_models.reset_cache()
    outputs, meta = aux_models.fuse(
        dataset="C", task="regression", feature_paths=C_PATHS,
        raw_values=[0.0] * 24, model_classes=[], mlp_outputs={"value": 9.0})
    assert outputs == {"value": 9.0}
    assert meta["reason"] in ("tree_value_nonfinite", "aux_load_failed")


def test_real_repro_artifact_parity_research_only(tmp_path, monkeypatch):
    """Optional: parity against the R18 engine artifact if present (not shipped)."""
    if not REAL_AUX_NPZ.is_file():
        pytest.skip("R18 engine repro artifact not present on this machine")
    bundle_dir = tmp_path / "real_bundle"
    bundle_dir.mkdir()
    artifact = bundle_dir / "cand_E3p_aux.bin"
    artifact.write_bytes(REAL_AUX_NPZ.read_bytes())
    manifest = {
        "schema": aux_models.SCHEMA,
        "artifacts": {"C": {
            "enabled": True, "file": artifact.name, "format": aux_models.C_FORMAT,
            "bytes": artifact.stat().st_size,
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }},
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    arrays = _load_arrays(artifact)
    rng = np.random.default_rng(20261120)
    for _ in range(8):
        raw = rng.normal(scale=1.0, size=24)
        mlp = float(rng.uniform(5.0, 180.0))
        expected = max(0.0, mlp + _reference_correction(arrays, raw, mlp, clip=15.0))
        outputs, meta = aux_models.fuse(
            dataset="C", task="regression", feature_paths=C_PATHS,
            raw_values=raw.tolist(), model_classes=[], mlp_outputs={"value": mlp})
        assert meta["applied"] is True
        assert outputs["value"] == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# A classifier interface (artifact NOT shipped; synthetic model proves plumbing)
# ---------------------------------------------------------------------------
def test_a_classifier_interface_fusion(tmp_path, monkeypatch):
    bundle_dir = _write_a_bundle(tmp_path / "gas", weight=0.5)
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    mlp = [{"label": "a", "score": 0.6}, {"label": "b", "score": 0.4}]
    outputs, meta = aux_models.fuse(
        dataset="A", task="classification", feature_paths=["p"] * 4,
        raw_values=[1.0, 0.0, 0.0, 0.0], model_classes=["a", "b"], mlp_outputs=mlp)
    assert meta["applied"] is True and meta["fusion_weight"] == 0.5
    scores = [row["score"] for row in outputs]
    assert [row["label"] for row in outputs] == ["a", "b"]
    logits = np.asarray([-1.0, 1.0])  # raw[0]=1.0 > 0 -> right leaf value [-1, 1]
    aux = np.exp(logits - logits.max())
    aux = aux / aux.sum()
    expected = 0.5 * np.asarray([0.6, 0.4]) + 0.5 * aux
    assert scores == pytest.approx(list(expected), abs=1e-12)
    assert sum(scores) == pytest.approx(1.0)


def test_a_classifier_missing_artifact_is_not_applied(tmp_path, monkeypatch):
    bundle_dir = _write_a_bundle(tmp_path / "gas")
    (bundle_dir / "synthetic_a.bin").unlink()
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    mlp = [{"label": "a", "score": 0.7}, {"label": "b", "score": 0.3}]
    outputs, meta = aux_models.fuse(
        dataset="A", task="classification", feature_paths=["p"] * 4,
        raw_values=[0.0] * 4, model_classes=["a", "b"], mlp_outputs=mlp)
    assert outputs is mlp
    assert meta["applied"] is False
    assert meta["reason"] == "artifact_missing"


def test_dataset_not_enabled_is_a_no_op(tmp_path, monkeypatch):
    bundle_dir = _write_c_bundle(tmp_path / "bundle")
    monkeypatch.setenv(aux_models.MODE_ENV, "auto")
    monkeypatch.setenv(aux_models.DIR_ENV, str(bundle_dir))
    aux_models.reset_cache()
    mlp = {"value": 11.0}
    outputs, meta = aux_models.fuse(
        dataset="B", task="regression", feature_paths=["p"] * 34,
        raw_values=[0.0] * 34, model_classes=[], mlp_outputs=mlp)
    assert outputs is mlp
    assert meta["reason"] == "dataset_not_enabled"


def test_declaration_is_bounded_and_off_by_default():
    declaration = aux_models.declaration(current_round_train_sha256="a" * 64, dataset="C")
    assert declaration["schema"] == aux_models.SCHEMA
    assert declaration["mode"] == "off"
    assert len(json.dumps(declaration, ensure_ascii=False)) < 8192


# ---------------------------------------------------------------------------
# B checkpoint-native tempered calibration
# ---------------------------------------------------------------------------
def _tiny_regression_checkpoint(directory):
    from baselines.model import Model
    from baselines.data import read_dataset

    paths = [json.dumps([["key", "a"], ["index", index]], separators=(",", ":"))
             for index in range(4)]
    x = np.asarray([[0.1, 0.2, 0.3, 0.4], [1.0, 0.5, -0.2, 0.3],
                    [0.4, -0.1, 0.8, 0.2], [0.9, 0.7, 0.1, -0.4]], dtype=np.float64)
    y = np.asarray([120.0, 340.0, 210.0, 400.0], dtype=np.float64)
    model = Model("regression", paths, [], x, y, hidden=3, seed=5,
                  learning_rate=0.01, batch_size=2)
    model.meta["profile"] = "B"
    model.fit(x, y, epochs=5)
    checkpoint = directory / "checkpoint.npz"
    model.save(checkpoint)
    validation = directory / "validation.jsonl"
    rows = []
    for index in range(len(x)):
        rows.append(json.dumps({"id": "v%d" % index,
                                "inputs": {"a": [float(value) for value in x[index]]},
                                "answer": float(y[index])}))
    validation.write_text("\n".join(rows) + "\n", encoding="utf-8")
    data = read_dataset(validation, "regression", [], paths)
    return model, checkpoint, validation, x, y, data


def test_b_temper_value_env(monkeypatch):
    import contest_submission

    monkeypatch.delenv(contest_submission.B_TEMPER_ENV, raising=False)
    assert contest_submission.b_temper_value() == (0.995, "default")
    monkeypatch.setenv(contest_submission.B_TEMPER_ENV, "0.98")
    assert contest_submission.b_temper_value() == (0.98, "env")
    for value in ("off", "0", "disabled", "not-a-number", "3.0"):
        monkeypatch.setenv(contest_submission.B_TEMPER_ENV, value)
        scale, _source = contest_submission.b_temper_value()
        assert scale is None


def test_b_attach_calibration_roundtrip(tmp_path, monkeypatch):
    import contest_submission
    from baselines.model import Model
    from baselines.train import metrics

    monkeypatch.setenv(contest_submission.B_TEMPER_ENV, "0.995")
    model, checkpoint, validation, x, y, data = _tiny_regression_checkpoint(tmp_path)
    uncalibrated = metrics(model, data)
    report = {"validation_after": dict(uncalibrated),
              "checkpoint_sha256": "sha256:" + hashlib.sha256(
                  checkpoint.read_bytes()).hexdigest()}
    updated, evidence = contest_submission.attach_b_prediction_calibration(
        checkpoint, validation, report)
    assert evidence["applied"] is True
    loaded = Model.load(checkpoint)
    calibration = loaded.meta.get("predict_calibration")
    assert calibration["scale"] == pytest.approx(0.995)
    assert calibration["kind"] == "regression_affine" or calibration["kind"] == "affine"
    calibrated_metrics = metrics(loaded, data)
    assert updated["validation_after"]["rmse"] == pytest.approx(
        calibrated_metrics["rmse"])
    predictions = np.maximum(0.0, model.predict(x) * 0.995)
    expected_rmse = float(np.sqrt(np.mean((predictions - y) ** 2)))
    assert updated["validation_after"]["rmse"] == pytest.approx(expected_rmse, abs=1e-9)
    assert updated["checkpoint_sha256"].startswith("sha256:")
    assert updated["post_training_calibration"]["scale"] == pytest.approx(0.995)
    # disabling removes the calibration again (parity image path)
    monkeypatch.setenv(contest_submission.B_TEMPER_ENV, "off")
    second_report = dict(updated)
    removed, evidence = contest_submission.attach_b_prediction_calibration(
        checkpoint, validation, second_report)
    assert evidence["applied"] is False
    assert Model.load(checkpoint).meta.get("predict_calibration") is None
    assert removed["validation_after"]["rmse"] == pytest.approx(uncalibrated["rmse"])
