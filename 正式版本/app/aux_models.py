"""Nested auxiliary models for the formal workspace-v2 predict entry.

Contract (organiser clarification ORG-20261120, recorded in
``outputs/experiments/r18-multimodel-autotrain/repro/engine/C_online_legal.json``):

* model nesting and pre-trained auxiliary weights may travel with the image;
* the main checkpoint must still be a real continuation of the platform parent
  every round -- an auxiliary may never replace it or bypass platform scoring;
* every auxiliary must be declared (purpose, training data, legal fit time);
* only legally released labels may fit any component;
* the formal predict entry receives one sample per call (no unit id, cycle or
  history), so only single-row auxiliaries are deployable.

Deployment status (R18 P4, after the Lead's leakage correction): the release
default is ``CONTEST_AUX_MODE=off``. The C aux harvested from the R18 engine
repro was the *final-round refit* and would leak later-event labels if frozen
into the image; a legal C deployment needs a per-round in-round refit plus a
verified host channel that carries the aux artifact into predict. Both are
NOT deployed by default. ``auto`` exists only for that conditional path.

This module is pure NumPy (no sklearn/pandas/torch). Every failure path returns
a reason and falls back to the plain MLP prediction: a missing or malformed
auxiliary must never make ``predict`` raise.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

MODE_ENV = "CONTEST_AUX_MODE"
DIR_ENV = "CONTEST_AUX_DIR"
DEFAULT_MODE = "off"
DEFAULT_AUX_DIR = "/app/aux"
MODES = ("auto", "off")
SCHEMA = "r18-nested-aux/1.0"
MANIFEST_NAME = "manifest.json"
AUX_TOTAL_BYTE_CAP = 5 * 1024 * 1024
C_FORMAT = "r18.c-aux-histgb-residual/1.0"
C_FEATURE_DIM = 24
C_SENSOR_DIM = 21
C_CLIP_CYCLES = 15.0
C_MAX_TREES = 512
A_FORMAT = "r18.a-aux-histgb-classifier/1.0"
A_MAX_TREES = 512
MAX_FEATURE_DIM = 4096
_TREE_SUFFIXES = ("value", "feature_idx", "num_threshold",
                  "missing_go_to_left", "left", "right", "is_leaf")
#: Checkpoint feature order for dataset C (sensors[0..20] then settings[0..2]).
_C_EXPECTED_PATHS = tuple(
    json.dumps([["key", "sensors"], ["index", index]], separators=(",", ":"))
    for index in range(C_SENSOR_DIM)
) + tuple(
    json.dumps([["key", "settings"], ["index", index]], separators=(",", ":"))
    for index in range(3)
)


class AuxError(Exception):
    """Auxiliary validation failure carrying a bounded reason code."""

    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = str(detail)[:400]


# ---------------------------------------------------------------------------
# environment / manifest
# ---------------------------------------------------------------------------
def aux_mode():
    """Return ``(mode, source)``. Unset/unknown values fail closed to ``off``.

    Default is ``off`` (R18 P4 release default after the C leak correction);
    ``auto`` enables every auxiliary marked enabled in the manifest and exists
    only for the conditional online path. An unknown value is treated as
    ``off`` so a typo can never enable an unvetted component.
    """
    raw = os.environ.get(MODE_ENV)
    if raw is None or not str(raw).strip():
        return DEFAULT_MODE, "default"
    value = str(raw).strip().lower()
    if value not in MODES:
        return "off", "invalid:%s" % value[:32]
    return value, "env"


def aux_dir():
    raw = os.environ.get(DIR_ENV)
    return Path(raw) if raw else Path(DEFAULT_AUX_DIR)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bare_sha256(value):
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("sha256:"):
        text = text[7:]
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        return None
    return text


def _load_manifest(directory):
    path = Path(directory) / MANIFEST_NAME
    if not path.is_file():
        raise AuxError("manifest_missing", str(path))
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuxError("manifest_invalid", str(exc)) from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise AuxError("manifest_schema_mismatch")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise AuxError("manifest_artifacts_invalid")
    return manifest


def _verify_artifact(directory, entry, dataset):
    """Validate one declared artifact and return ``(path, sha256, bytes)``."""
    if not isinstance(entry, dict):
        raise AuxError("artifact_entry_invalid", dataset)
    name = entry.get("file")
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise AuxError("artifact_filename_invalid", dataset)
    relative = Path(name)
    if relative.name != name:
        raise AuxError("artifact_filename_invalid", dataset)
    path = Path(directory) / name
    if not path.is_file() or path.is_symlink():
        raise AuxError("artifact_missing", dataset)
    size = path.stat().st_size
    declared = entry.get("bytes")
    if type(declared) is not int or declared < 0 or declared != size:
        raise AuxError("artifact_bytes_mismatch", dataset)
    expected = _bare_sha256(entry.get("sha256"))
    if expected is None:
        raise AuxError("artifact_sha256_invalid", dataset)
    actual = _sha256_file(path)
    if actual != expected:
        raise AuxError("artifact_sha256_mismatch", dataset)
    return path, actual, size


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
class _Arrays:
    """Tiny ``npz``-like view over an already materialised array mapping."""

    def __init__(self, arrays):
        self._arrays = arrays
        self.files = list(arrays)

    def __getitem__(self, key):
        return self._arrays[key]

    def __contains__(self, key):
        return key in self._arrays


def _tree_arrays(npz, index, *, n_classes=None):
    prefix = "t%04d_" % index
    missing = [suffix for suffix in _TREE_SUFFIXES if prefix + suffix not in npz.files]
    if missing:
        raise AuxError("tree_arrays_missing", missing[0])
    value = np.asarray(npz[prefix + "value"], dtype=np.float64)
    feature_idx = np.asarray(npz[prefix + "feature_idx"])
    threshold = np.asarray(npz[prefix + "num_threshold"], dtype=np.float64)
    left = np.asarray(npz[prefix + "left"])
    right = np.asarray(npz[prefix + "right"])
    is_leaf = np.asarray(npz[prefix + "is_leaf"]).astype(bool)
    missing_left = np.asarray(npz[prefix + "missing_go_to_left"]).astype(bool)
    if value.ndim != 1 and n_classes is None:
        raise AuxError("tree_value_shape")
    if value.ndim != 2 and n_classes is not None:
        raise AuxError("tree_value_shape")
    nodes = value.shape[0]
    if nodes < 1 or feature_idx.shape != (nodes,) or threshold.shape != (nodes,) \
            or left.shape != (nodes,) or right.shape != (nodes,) \
            or is_leaf.shape != (nodes,) or missing_left.shape != (nodes,):
        raise AuxError("tree_array_shape")
    if not np.all(np.isfinite(value)):
        raise AuxError("tree_value_nonfinite")
    if not np.all(np.isfinite(feature_idx)) or not np.all(feature_idx >= 0):
        raise AuxError("tree_feature_idx_invalid")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)) \
            or not np.all(left >= 0) or not np.all(right >= 0) \
            or not np.all(left < nodes) or not np.all(right < nodes):
        raise AuxError("tree_child_idx_invalid")
    return {"value": value, "feature_idx": feature_idx.astype(np.int64),
            "threshold": threshold, "left": left.astype(np.int64),
            "right": right.astype(np.int64), "is_leaf": is_leaf,
            "missing_go_to_left": missing_left}


def _tree_predict(tree, row):
    node = 0
    is_leaf = tree["is_leaf"]
    for _ in range(256):
        if bool(is_leaf[node]):
            break
        value = row[int(tree["feature_idx"][node])]
        if not np.isfinite(value):
            go_left = bool(tree["missing_go_to_left"][node])
        else:
            go_left = value <= tree["threshold"][node]
        node = int(tree["left"][node]) if go_left else int(tree["right"][node])
    else:
        raise AuxError("tree_depth_limit")
    return tree["value"][node]


# ---------------------------------------------------------------------------
# task C: single-row condition HistGB residual
# ---------------------------------------------------------------------------
class CAuxResidual:
    """``clip(histgb(condition_features(sample) + mlp/100), +/-15)`` residual."""

    format = C_FORMAT

    def __init__(self, npz, *, name, sha256, size):
        self.name = name
        self.sha256 = sha256
        self.size = size
        if "baseline" not in npz.files or "n_trees" not in npz.files:
            raise AuxError("c_meta_missing")
        self.baseline = float(np.asarray(npz["baseline"], dtype=np.float64).reshape(-1)[0])
        n_trees = np.asarray(npz["n_trees"]).reshape(-1)[0]
        if not np.isfinite(self.baseline) or int(n_trees) != float(n_trees):
            raise AuxError("c_meta_invalid")
        self.n_trees = int(n_trees)
        if not 1 <= self.n_trees <= C_MAX_TREES:
            raise AuxError("c_n_trees_invalid", str(self.n_trees))
        self.centroids = np.asarray(npz["cond_centroids"], dtype=np.float64)
        self.cond_mean = np.asarray(npz["cond_sensor_mean"], dtype=np.float64)
        self.cond_scale = np.asarray(npz["cond_sensor_scale"], dtype=np.float64)
        slots = int(np.asarray(npz["cond_n_slots"]).reshape(-1)[0])
        if self.centroids.ndim != 2 or self.centroids.shape[1] != 3:
            raise AuxError("c_centroid_shape")
        if self.cond_mean.shape != (self.centroids.shape[0], C_SENSOR_DIM):
            raise AuxError("c_condition_mean_shape")
        if self.cond_scale.shape != self.cond_mean.shape:
            raise AuxError("c_condition_scale_shape")
        if not (np.all(np.isfinite(self.centroids)) and np.all(np.isfinite(self.cond_mean))
                and np.all(np.isfinite(self.cond_scale))):
            raise AuxError("c_condition_nonfinite")
        if not np.all(self.cond_scale > 0):
            raise AuxError("c_condition_scale_invalid")
        if slots != self.centroids.shape[0] or slots < 1 or slots > 16:
            raise AuxError("c_condition_slots_mismatch")
        self.slots = slots
        try:
            meta = json.loads(str(np.asarray(npz["meta_json"]).reshape(-1)[0]))
        except (ValueError, IndexError) as exc:
            raise AuxError("c_meta_json_invalid", str(exc)) from exc
        if not isinstance(meta, dict) or meta.get("predict_feasible_from_single_sample") is not True:
            raise AuxError("c_meta_json_contract_missing")
        clip = meta.get("clip_cycles", C_CLIP_CYCLES)
        if isinstance(clip, bool) or not isinstance(clip, (int, float)) \
                or not np.isfinite(clip) or not 0 < float(clip) <= 100:
            raise AuxError("c_clip_invalid")
        self.clip = float(clip)
        self.meta = meta
        self.trees = [_tree_arrays(npz, index, n_classes=None) for index in range(self.n_trees)]

    # -- feature design (verbatim from repro/engine/scripts/deploy_interface.py) --
    def point_features(self, raw):
        raw = np.asarray(raw, dtype=np.float64).reshape(-1)
        if raw.shape != (C_FEATURE_DIM,):
            raise AuxError("c_feature_dim_mismatch", str(raw.shape))
        if not np.all(np.isfinite(raw)):
            raise AuxError("c_feature_nonfinite")
        settings = raw[C_SENSOR_DIM:C_FEATURE_DIM]
        distance = ((settings[None, :] - self.centroids) ** 2).sum(axis=1)
        condition = int(np.argmin(distance))
        mean = self.cond_mean[condition]
        scale = self.cond_scale[condition]
        sensors = (raw[:C_SENSOR_DIM] - mean) / scale
        onehot = np.zeros(self.slots, dtype=np.float64)
        onehot[min(condition, self.slots - 1)] = 1.0
        return np.concatenate([sensors, onehot]), condition

    def correction(self, raw, mlp_prediction):
        features, _ = self.point_features(raw)
        design = np.concatenate([features, [float(mlp_prediction) / 100.0]])
        value = self.baseline
        for tree in self.trees:
            value += float(_tree_predict(tree, design))
        return float(np.clip(value, -self.clip, self.clip))

    def predict(self, raw, mlp_prediction):
        base = float(mlp_prediction)
        if not np.isfinite(base):
            raise AuxError("c_mlp_nonfinite")
        correction = self.correction(raw, base)
        return max(0.0, base + correction), correction


# ---------------------------------------------------------------------------
# task A: single-row HistGB classifier (interface contract; artifact NOT_RUN)
# ---------------------------------------------------------------------------
class ClassHistGBAux:
    """Multiclass HistGB auxiliary: fused probabilities ``(1-w)*p_mlp + w*p_aux``."""

    format = A_FORMAT

    def __init__(self, npz, *, name, sha256, size):
        self.name = name
        self.sha256 = sha256
        self.size = size
        if "meta_json" not in npz.files or "baseline" not in npz.files or "n_trees" not in npz.files:
            raise AuxError("a_meta_missing")
        try:
            meta = json.loads(str(np.asarray(npz["meta_json"]).reshape(-1)[0]))
        except (ValueError, IndexError) as exc:
            raise AuxError("a_meta_json_invalid", str(exc)) from exc
        if not isinstance(meta, dict) or meta.get("kind") != "histgb_classifier":
            raise AuxError("a_meta_kind_mismatch")
        feature_dim = meta.get("feature_dim")
        if type(feature_dim) is not int or not 1 <= feature_dim <= MAX_FEATURE_DIM:
            raise AuxError("a_feature_dim_invalid")
        classes = meta.get("classes")
        if (not isinstance(classes, list) or len(classes) < 2
                or any(not isinstance(item, str) or not item for item in classes)
                or len(set(classes)) != len(classes)):
            raise AuxError("a_classes_invalid")
        weight = meta.get("fusion_weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) \
                or not np.isfinite(weight) or not 0.0 <= float(weight) <= 1.0:
            raise AuxError("a_fusion_weight_invalid")
        self.feature_dim = feature_dim
        self.classes = list(classes)
        self.weight = float(weight)
        self.baseline = np.asarray(npz["baseline"], dtype=np.float64).reshape(-1)
        if self.baseline.shape != (len(self.classes),) or not np.all(np.isfinite(self.baseline)):
            raise AuxError("a_baseline_invalid")
        n_trees = int(np.asarray(npz["n_trees"]).reshape(-1)[0])
        if not 1 <= n_trees <= A_MAX_TREES:
            raise AuxError("a_n_trees_invalid")
        self.n_trees = n_trees
        self.trees = [_tree_arrays(npz, index, n_classes=len(self.classes)) for index in range(n_trees)]
        self.meta = meta

    def logits(self, raw):
        raw = np.asarray(raw, dtype=np.float64).reshape(-1)
        if raw.shape != (self.feature_dim,):
            raise AuxError("a_feature_dim_mismatch", str(raw.shape))
        if not np.all(np.isfinite(raw)):
            raise AuxError("a_feature_nonfinite")
        logits = np.array(self.baseline, dtype=np.float64, copy=True)
        for tree in self.trees:
            logits += _tree_predict(tree, raw)
        return logits

    def probabilities(self, raw):
        logits = self.logits(raw)
        logits -= logits.max()
        exp = np.exp(logits)
        total = float(exp.sum())
        if not np.isfinite(total) or total <= 0:
            raise AuxError("a_probability_invalid")
        return exp / total

    def fuse(self, raw, mlp_scores, model_classes):
        if list(model_classes) != self.classes:
            raise AuxError("a_classes_order_mismatch")
        scores = np.asarray(mlp_scores, dtype=np.float64).reshape(-1)
        if scores.shape != (len(self.classes),) or not np.all(np.isfinite(scores)):
            raise AuxError("a_mlp_scores_invalid")
        aux = self.probabilities(raw)
        fused = (1.0 - self.weight) * scores + self.weight * aux
        total = float(fused.sum())
        if not np.isfinite(total) or total <= 0:
            raise AuxError("a_fused_invalid")
        return fused / total


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------
class Bundle:
    def __init__(self, *, mode, source, directory, manifest, components, artifacts):
        self.mode = mode
        self.source = source
        self.directory = directory
        self.manifest = manifest
        self.components = components
        self.artifacts = artifacts

    def enabled(self, dataset):
        entry = self.components.get(dataset)
        return entry is not None

    def declaration(self):
        return {
            "schema": SCHEMA,
            "mode": self.mode,
            "mode_source": self.source,
            "aux_dir": str(self.directory),
            "main_checkpoint_rule": ("main checkpoint is the platform parent continuation; "
                                     "aux only post-processes its prediction"),
            "artifacts": dict(sorted(self.artifacts.items())),
            "disabled_datasets": [key for key in sorted(self.components)
                                  if not self.manifest["artifacts"][key].get("enabled")],
            "fit_policy": ("auxiliaries are frozen at build/fit time from legally released "
                           "labels only; validation/hidden labels never fit any component"),
        }


def _build_bundle(mode, source, directory):
    manifest = _load_manifest(directory)
    declared = manifest["artifacts"]
    enabled = {key for key, entry in declared.items()
               if isinstance(entry, dict) and entry.get("enabled") is True}
    total = 0
    components, artifacts = {}, {}
    for dataset in sorted(declared):
        entry = declared[dataset]
        if dataset not in enabled:
            artifacts[dataset] = {"enabled": False,
                                  "status": entry.get("status", "DISABLED") if isinstance(entry, dict) else "DISABLED"}
            continue
        path, sha, size = _verify_artifact(directory, entry, dataset)
        total += size
        if total > AUX_TOTAL_BYTE_CAP:
            raise AuxError("aux_total_bytes_exceeded", str(total))
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        view = _Arrays(arrays)
        fmt = entry.get("format")
        if dataset == "C":
            if fmt != C_FORMAT:
                raise AuxError("c_format_mismatch", str(fmt))
            components["C"] = CAuxResidual(view, name=path.name, sha256=sha, size=size)
        elif dataset == "A":
            if fmt != A_FORMAT:
                raise AuxError("a_format_mismatch", str(fmt))
            components["A"] = ClassHistGBAux(view, name=path.name, sha256=sha, size=size)
        else:
            raise AuxError("dataset_not_supported", dataset)
        artifacts[dataset] = {"enabled": True, "file": path.name, "sha256": sha,
                              "bytes": size, "format": fmt}
    return Bundle(mode=mode, source=source, directory=str(directory), manifest=manifest,
                  components=components, artifacts=artifacts)


@lru_cache(maxsize=4)
def _cached_bundle(mode, source, directory):
    return _build_bundle(mode, source, directory)


def load_bundle():
    """Load the auxiliary bundle, or return ``(None, reason)``; never raises."""
    mode, source = aux_mode()
    if mode != "auto":
        return None, {"reason": "aux_off" if mode == "off" else "aux_mode_invalid",
                      "mode": mode, "mode_source": source}
    directory = aux_dir()
    try:
        bundle = _cached_bundle(mode, source, str(directory))
    except AuxError as exc:
        return None, {"reason": exc.reason, "detail": exc.detail, "mode": mode,
                      "mode_source": source, "aux_dir": str(directory)}
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return None, {"reason": "aux_load_failed", "detail": str(exc)[:400],
                      "mode": mode, "mode_source": source, "aux_dir": str(directory)}
    return bundle, {"reason": None, "mode": mode, "mode_source": source,
                    "aux_dir": str(directory)}


def reset_cache():
    _cached_bundle.cache_clear()


def _c_paths_ok(feature_paths):
    return isinstance(feature_paths, (list, tuple)) and tuple(feature_paths) == _C_EXPECTED_PATHS


def fuse(*, dataset, task, feature_paths, raw_values, model_classes, mlp_outputs):
    """Fuse one sample's auxiliary into the MLP output.

    Returns ``(outputs, meta)``. ``meta["applied"]`` is False on every failure
    path and the original ``mlp_outputs`` is returned unchanged.
    """
    meta = {"applied": False, "reason": None, "dataset": dataset}
    try:
        bundle, status = load_bundle()
        meta.update({key: value for key, value in status.items() if key != "reason"})
        if bundle is None:
            meta["reason"] = status.get("reason") or "aux_unavailable"
            return mlp_outputs, meta
        if not bundle.enabled(dataset):
            meta["reason"] = "dataset_not_enabled"
            return mlp_outputs, meta
        raw = [float(value) for value in raw_values]
        if dataset == "C":
            if task != "regression" or not isinstance(mlp_outputs, dict):
                meta["reason"] = "c_task_mismatch"
                return mlp_outputs, meta
            if not _c_paths_ok(feature_paths):
                meta["reason"] = "c_feature_schema_mismatch"
                return mlp_outputs, meta
            component = bundle.components["C"]
            base = float(mlp_outputs.get("value"))
            value, correction = component.predict(raw, base)
            if not np.isfinite(value) or value < 0:
                meta["reason"] = "c_value_invalid"
                return mlp_outputs, meta
            meta.update(applied=True, aux="C", artifact=component.name,
                        artifact_sha256=component.sha256, correction=round(correction, 9),
                        clip_cycles=component.clip)
            return {"value": value}, meta
        if dataset == "A":
            if task != "classification" or not isinstance(mlp_outputs, list):
                meta["reason"] = "a_task_mismatch"
                return mlp_outputs, meta
            labels = [row.get("label") for row in mlp_outputs if isinstance(row, dict)]
            scores = [row.get("score") for row in mlp_outputs if isinstance(row, dict)]
            if len(labels) != len(model_classes) or any(not isinstance(score, (int, float)) for score in scores):
                meta["reason"] = "a_output_shape_invalid"
                return mlp_outputs, meta
            component = bundle.components["A"]
            fused = component.fuse(raw, scores, model_classes)
            meta.update(applied=True, aux="A", artifact=component.name,
                        artifact_sha256=component.sha256,
                        fusion_weight=component.weight)
            return [{"label": label, "score": float(score)} for label, score in zip(model_classes, fused)], meta
        meta["reason"] = "dataset_unavailable"
        return mlp_outputs, meta
    except AuxError as exc:
        meta["reason"] = exc.reason
        meta["detail"] = exc.detail
        return mlp_outputs, meta
    except (ValueError, TypeError, IndexError, KeyError, FloatingPointError) as exc:
        meta["reason"] = "aux_inference_failed"
        meta["detail"] = str(exc)[:400]
        return mlp_outputs, meta


def declaration(current_round_train_sha256=None, dataset=None):
    """Bounded declaration for the finish configuration and the round state."""
    try:
        bundle, status = load_bundle()
    except Exception as exc:  # never let a declaration failure abort a round
        return {"schema": SCHEMA, "mode": "unknown", "error": str(exc)[:200]}
    if bundle is None:
        return {"schema": SCHEMA, "mode": status.get("mode"), "reason": status.get("reason"),
                "main_checkpoint_rule": "platform parent continuation"}
    record = bundle.declaration()
    record["dataset"] = dataset
    record["current_round_train_sha256"] = current_round_train_sha256
    return record
