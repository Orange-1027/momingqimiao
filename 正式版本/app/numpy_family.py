"""R27 pure-NumPy multi-family models: ExtraTrees / RandomForest / Ridge.

Why this module exists
----------------------
The organiser clarification ORG-20261120 (recorded in the header of
``platform_sdk/aux_models.py``) allows *nested auxiliary models* inside the
formal ``predict`` entry: pre-trained auxiliary weights may travel with the
image as long as

* the main checkpoint is still a real per-round continuation of the platform
  parent (an auxiliary may never replace it or bypass platform scoring),
* every auxiliary is declared (purpose, training data, legal fit time), and
* only legally released labels may fit any component.

R27 needs a pool of additional candidate model families for the nested
multi-model harness.  The official worker ships NumPy only, therefore every
family here is implemented in **pure NumPy + the Python standard library**
(no sklearn / pandas / xgboost / torch / scipy).  **Boundary**: this module
never trains, replaces or scores the main MLP checkpoint.  It only produces
auxiliary candidates (and a bounded blender) that the Lead may wire into the
harness; the main checkpoint remains the MLP continuation and the platform's
own scoring stays authoritative.  Any per-round fit must use only the current
round's authorised FIT pool (see ``CONTEST_AUX_MODE`` in ``aux_models.py``).

What is implemented
-------------------
``extra_trees``   extremely random trees: random split thresholds, random
                  feature subsets per node, optional bootstrap; gini/entropy
                  for classification, variance reduction for regression.
``random_forest`` the same forest, but each split scans quantile-binned
                  candidate thresholds and keeps the best one (histogram
                  implementation of "best split").
``ridge``         closed-form ridge regression with unpenalised intercept and
                  optional per-feature standardisation (regression only).

Public API
----------
``train_family(family, task, x, y, *, seed=42, params=None) -> model dict``
``predict_family(model, x) -> (n, n_classes) probabilities | (n,) values``
``predict_family_one(model, values) -> (n_classes,) | float``
``blend(main_predictions, family_predictions, weight) -> ndarray``
``save_family(path, model) -> Path`` / ``load_family(path) -> model dict``
``FORMAT`` / ``FAMILIES`` / ``TASKS`` / ``DEFAULT_PARAMS`` are integration
constants; every artifact carries a JSON ``meta`` block with the keys
``format, family, task, params, classes, feature_count, seed, train_rows,
train_ids_sha256``.

Serialisation / numpy compatibility
-----------------------------------
``save_family`` writes a **single** ``.npz`` (a deterministic zip of ``.npy``
members, no timestamps) holding basic numeric arrays (float64 / int32 /
int64) plus one 0-d unicode ``meta`` array with the JSON metadata.
``load_family`` reads it with ``allow_pickle=False`` and only basic dtypes, so
a NumPy 2.x writer (local .venv, 2.1.3) produces files the official NumPy 1.26
worker can read.  No pickles, no object arrays, no NumPy 2-only dtypes.

Determinism
-----------
Training seeds ``numpy.random.default_rng`` per tree from the user seed, so the
same ``(family, task, x, y, seed, params)`` yields bit-identical model arrays.
Prediction is bit-identical too: the single-row and batched code paths
accumulate the same leaf values in the same order (see
``tests/unit/test_r27_numpy_family.py``).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

#: Serialisation schema of the single-file artifact.
FORMAT = "r27.numpy-family/1.0"
#: Implemented model families.
FAMILIES = ("extra_trees", "random_forest", "ridge")
#: Implemented tasks.
TASKS = ("classification", "regression")
#: Families whose predictions are an ensemble of axis-aligned trees.
TREE_FAMILIES = ("extra_trees", "random_forest")

MAX_FEATURES = 4096
MAX_CLASSES = 64
MAX_TREES = 200
MAX_DEPTH = 16
MAX_FILE_BYTES = 64 * 1024 * 1024
#: Hard safety budget on the total number of forest nodes (bounded artifact).
MAX_NODES = 2_000_000
#: Rows per internal prediction chunk; keeps a 200k-row batch memory bounded.
_PREDICT_CHUNK_ROWS = 65536
#: Max rows used to estimate quantile bin edges (keeps large-node cost linear).
_MAX_EDGE_SAMPLE = 20000
#: Prefix conventions for parameter keys are explicit, no **kwargs magic.
_DEFAULT_PARAMS = {
    "extra_trees": {
        "n_estimators": 40,
        "max_depth": 8,
        "max_leaf_nodes": 0,
        "min_samples_split": 8,
        "min_samples_leaf": 2,
        "max_features": None,
        "bootstrap": False,
        "n_bins": 16,
        "leaf_smoothing": 1.0,
        "criterion": "gini",
        "max_train_rows": 0,
    },
    "random_forest": {
        "n_estimators": 40,
        "max_depth": 8,
        "max_leaf_nodes": 0,
        "min_samples_split": 8,
        "min_samples_leaf": 2,
        "max_features": None,
        "bootstrap": True,
        "n_bins": 16,
        "leaf_smoothing": 1.0,
        "criterion": "gini",
        "max_train_rows": 0,
    },
    "ridge": {
        "alpha": 1.0,
        "standardize": True,
        "fit_intercept": True,
    },
}
#: Frozen readable copy of the per-family defaults (integration reference).
DEFAULT_PARAMS = {family: dict(values) for family, values in _DEFAULT_PARAMS.items()}

_TREE_KEYS = ("n_estimators", "max_depth", "max_leaf_nodes", "min_samples_split",
              "min_samples_leaf", "max_features", "bootstrap", "n_bins",
              "leaf_smoothing", "criterion", "max_train_rows")
_RIDGE_KEYS = ("alpha", "standardize", "fit_intercept")
#: Accepted tree-only keys for ``ridge`` too: one shared call site may pass one
#: parameter dict to every family; ridge records and ignores the tree knobs.
_RIDGE_IGNORED_KEYS = _TREE_KEYS
_ALLOWED_PARAM_KEYS = {
    ("extra_trees", "classification"): frozenset(_TREE_KEYS),
    ("extra_trees", "regression"): frozenset(_TREE_KEYS),
    ("random_forest", "classification"): frozenset(_TREE_KEYS),
    ("random_forest", "regression"): frozenset(_TREE_KEYS),
    ("ridge", "regression"): frozenset(_RIDGE_KEYS + _RIDGE_IGNORED_KEYS),
}
#: Integration-friendly aliases for parameter names used by call sites.
_PARAM_ALIASES = {"n_trees": "n_estimators"}
#: Reserved ``params`` keys carried into the artifact metadata.
_RESERVED_PARAM_KEYS = ("classes", "train_ids")
_MODEL_KEYS = frozenset(("format", "family", "task", "classes",
                         "feature_count", "params", "meta", "arrays"))
_TREE_ARRAY_KEYS = frozenset(("node_feature", "node_threshold", "node_left",
                              "node_right", "node_value", "tree_offsets"))
_RIDGE_ARRAY_KEYS = frozenset(("coef", "intercept", "mean", "scale"))
_META_KEYS = ("format", "family", "task", "params", "classes", "feature_count",
              "seed", "train_rows", "train_ids_sha256")


# ---------------------------------------------------------------------------
# small validation helpers
# ---------------------------------------------------------------------------
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_int(name, value, low, high):
    _require(type(value) is int, "%s must be an integer" % name)
    _require(low <= value <= high, "%s must be in [%d, %d]" % (name, low, high))
    return value


def _require_number(name, value, low, high):
    _require(not isinstance(value, bool) and isinstance(value, (int, float)),
             "%s must be a number" % name)
    number = float(value)
    _require(math.isfinite(number) and low <= number <= high,
             "%s must be finite and in [%s, %s]" % (name, low, high))
    return number


def _require_bool(name, value):
    _require(isinstance(value, (bool, np.bool_)), "%s must be a boolean" % name)
    return bool(value)


def _plain_number(name, value):
    """Canonical JSON number for accepted-but-ignored knobs (never bool)."""
    _require(not isinstance(value, (bool, np.bool_))
             and isinstance(value, (int, float, np.integer, np.floating)),
             "%s must be a number" % name)
    number = float(value)
    _require(math.isfinite(number), "%s must be finite" % name)
    return int(number) if number.is_integer() else number


def _as_matrix(x, name="x"):
    array = np.asarray(x, dtype=np.float64)
    _require(array.ndim == 2, "%s must be a 2-D feature matrix" % name)
    _require(1 <= array.shape[1] <= MAX_FEATURES,
             "%s must have 1..%d features" % (name, MAX_FEATURES))
    _require(np.all(np.isfinite(array)), "%s must contain finite values only" % name)
    return np.ascontiguousarray(array)


def _as_row(values):
    row = np.asarray(values, dtype=np.float64)
    if row.ndim == 2 and row.shape[0] == 1:
        row = row[0]
    _require(row.ndim == 1, "single row must be a 1-D numeric vector")
    _require(np.all(np.isfinite(row)), "single row must contain finite values only")
    return row


def _as_class_target(y, rows):
    array = np.asarray(y)
    _require(array.ndim == 1 and array.shape[0] == rows,
             "classification target must be a 1-D vector matching x rows")
    if array.dtype.kind == "b":
        raise ValueError("classification target must contain integer class codes")
    if array.dtype.kind in "iu":
        codes = array.astype(np.int64)
    elif array.dtype.kind == "f":
        _require(np.all(np.isfinite(array)), "classification target must be finite")
        rounded = np.rint(array)
        _require(np.array_equal(rounded, array),
                 "classification target must contain integer class codes")
        codes = rounded.astype(np.int64)
    else:
        raise ValueError("classification target must contain integer class codes")
    if codes.size:
        _require(int(codes.min()) >= 0, "classification class codes must be >= 0")
        _require(int(codes.max()) < MAX_CLASSES,
                 "classification needs at most %d class codes" % MAX_CLASSES)
    return codes, int(codes.max()) + 1 if codes.size else 0


def _as_regression_target(y, rows):
    array = np.asarray(y, dtype=np.float64)
    _require(array.ndim == 1 and array.shape[0] == rows,
             "regression target must be a 1-D vector matching x rows")
    _require(np.all(np.isfinite(array)), "regression target must be finite")
    return array


def _resolve_classes(classes, num_classes):
    if classes is None:
        return ["class_%d" % index for index in range(num_classes)]
    _require(isinstance(classes, (list, tuple)), "params['classes'] must be a list")
    resolved = list(classes)
    _require(all(isinstance(item, str) and item for item in resolved),
             "params['classes'] must contain non-empty strings")
    _require(len(resolved) == num_classes,
             "params['classes'] length must equal the number of class codes")
    _require(len(set(resolved)) == len(resolved),
             "params['classes'] must be distinct")
    return resolved


def _training_digest(x, y, train_ids):
    """Return ``(sha256, source)`` for the training-sample identity metadata."""
    if train_ids is None:
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(x, dtype=np.float64).tobytes())
        digest.update(b"\x00y\x00")
        digest.update(np.ascontiguousarray(y).tobytes())
        return digest.hexdigest(), "features"
    _require(isinstance(train_ids, (list, tuple)) and len(train_ids) == len(x),
             "params['train_ids'] must list one id per training row")
    _require(all(isinstance(item, str) and item for item in train_ids),
             "params['train_ids'] must contain non-empty strings")
    payload = "\n".join(sorted(train_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), "params.train_ids"


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
def _resolve_params(family, task, params, rows, features):
    _require(params is None or isinstance(params, dict), "params must be a dict or None")
    raw = {} if params is None else dict(params)
    classes = raw.pop("classes", None)
    train_ids = raw.pop("train_ids", None)
    for alias, canonical in _PARAM_ALIASES.items():
        if alias in raw:
            if canonical in raw:
                raise ValueError("params must set only one of %r / %r"
                                 % (alias, canonical))
            raw[canonical] = raw.pop(alias)
    allowed = _ALLOWED_PARAM_KEYS[(family, task)]
    unknown = sorted(set(raw) - allowed)
    _require(not unknown,
             "unsupported params for %s/%s: %s" % (family, task, ", ".join(unknown)))
    resolved = dict(_DEFAULT_PARAMS[family])
    resolved.update(raw)
    if family == "ridge":
        resolved["alpha"] = _require_number("params['alpha']", resolved["alpha"], 1e-12, 1e12)
        resolved["standardize"] = _require_bool("params['standardize']", resolved["standardize"])
        resolved["fit_intercept"] = _require_bool("params['fit_intercept']",
                                                  resolved["fit_intercept"])
        for key in _RIDGE_IGNORED_KEYS:
            if key in resolved:
                resolved[key] = _plain_number(key, resolved[key])
        return resolved, classes, train_ids
    resolved["n_estimators"] = _require_int("params['n_estimators']",
                                            resolved["n_estimators"], 1, MAX_TREES)
    resolved["max_depth"] = _require_int("params['max_depth']", resolved["max_depth"], 1, MAX_DEPTH)
    resolved["max_leaf_nodes"] = _require_int("params['max_leaf_nodes']",
                                              resolved["max_leaf_nodes"], 0, 1 << 20)
    _require(resolved["max_leaf_nodes"] == 0 or resolved["max_leaf_nodes"] >= 2,
             "params['max_leaf_nodes'] must be 0 (unlimited) or >= 2")
    resolved["min_samples_split"] = _require_int("params['min_samples_split']",
                                                 resolved["min_samples_split"], 2, 1 << 20)
    resolved["min_samples_leaf"] = _require_int("params['min_samples_leaf']",
                                                resolved["min_samples_leaf"], 1, 1 << 20)
    _require(resolved["min_samples_split"] >= 2 * resolved["min_samples_leaf"],
             "params['min_samples_split'] must be >= 2 * min_samples_leaf")
    resolved["bootstrap"] = _require_bool("params['bootstrap']", resolved["bootstrap"])
    resolved["n_bins"] = _require_int("params['n_bins']", resolved["n_bins"], 2, 64)
    resolved["leaf_smoothing"] = _require_number("params['leaf_smoothing']",
                                                 resolved["leaf_smoothing"], 0.0, 10.0)
    _require(resolved["criterion"] in ("gini", "entropy"),
             "params['criterion'] must be 'gini' or 'entropy'")
    resolved["max_train_rows"] = _require_int("params['max_train_rows']",
                                              resolved["max_train_rows"], 0, 1 << 30)
    _require(resolved["max_train_rows"] == 0 or resolved["max_train_rows"] >= 2,
             "params['max_train_rows'] must be 0 (all rows) or >= 2")
    max_features = resolved["max_features"]
    if max_features is None:
        if task == "classification":
            max_features = max(1, int(round(math.sqrt(features))))
        else:
            max_features = max(1, int(round(features / 3.0)))
    else:
        max_features = _require_int("params['max_features']", max_features, 1, features)
    resolved["max_features"] = int(max_features)
    return resolved, classes, train_ids


# ---------------------------------------------------------------------------
# impurity quality (all "maximise" quantities)
# ---------------------------------------------------------------------------
def _quality_scalar(counts, size, criterion):
    if criterion == "gini":
        return float(np.dot(counts, counts) / max(size, 1))
    safe = np.where(counts > 0, counts, 1.0)
    return float(np.dot(counts, np.log(safe)))


def _quality_rows(counts, sizes, criterion):
    if criterion == "gini":
        return (counts * counts).sum(axis=1) / np.maximum(sizes, 1.0)
    safe = np.where(counts > 0, counts, 1.0)
    return (counts * np.log(safe)).sum(axis=1)


def _regression_sse(total, total_squares, rows):
    return total_squares - total * total / rows


# ---------------------------------------------------------------------------
# split search
# ---------------------------------------------------------------------------
def _bin_edges(values, probabilities):
    """Quantile bin edges for one feature; ``None`` when the feature is constant."""
    if values.size > _MAX_EDGE_SAMPLE:
        stride = int(math.ceil(values.size / float(_MAX_EDGE_SAMPLE)))
        sample = values[::stride]
    else:
        sample = values
    edges = np.unique(np.quantile(sample, probabilities))
    if edges.size < 3:
        return None
    return edges


def _extra_split(x, y_node, rows, features, task, num_classes, params, rng, criterion):
    """Extremely-random split: one random threshold per sampled feature."""
    rows_count = int(rows.size)
    min_leaf = params["min_samples_leaf"]
    best = None
    if task == "classification":
        total = np.bincount(y_node, minlength=num_classes).astype(np.float64)
        best_quality = _quality_scalar(total, rows_count, criterion)
        for feature in features:
            values = x[rows, feature]
            low = float(values.min())
            high = float(values.max())
            if not high > low:
                continue
            for _ in range(3):
                threshold = low + (high - low) * float(rng.random())
                mask = values <= threshold
                left_count = int(mask.sum())
                if left_count < min_leaf or rows_count - left_count < min_leaf:
                    continue
                left = np.bincount(y_node[mask], minlength=num_classes).astype(np.float64)
                right = total - left
                quality = (_quality_scalar(left, left_count, criterion)
                           + _quality_scalar(right, rows_count - left_count, criterion))
                if quality > best_quality + 1e-12 * max(1.0, abs(best_quality)):
                    best_quality = quality
                    best = (int(feature), float(threshold))
                break
        return best
    target = y_node
    total_sum = float(target.sum())
    total_squares = float(np.dot(target, target))
    best_quality = -_regression_sse(total_sum, total_squares, rows_count)
    for feature in features:
        values = x[rows, feature]
        low = float(values.min())
        high = float(values.max())
        if not high > low:
            continue
        for _ in range(3):
            threshold = low + (high - low) * float(rng.random())
            mask = values <= threshold
            left_count = int(mask.sum())
            if left_count < min_leaf or rows_count - left_count < min_leaf:
                continue
            left_target = target[mask]
            right_target = target[~mask]
            sse = (_regression_sse(float(left_target.sum()),
                                   float(np.dot(left_target, left_target)), left_count)
                   + _regression_sse(float(right_target.sum()),
                                     float(np.dot(right_target, right_target)),
                                     rows_count - left_count))
            quality = -sse
            if quality > best_quality + 1e-12 * (1.0 + abs(best_quality)):
                best_quality = quality
                best = (int(feature), float(threshold))
            break
    return best


def _hist_split(x, y_node, rows, features, task, num_classes, params, criterion):
    """Best quantile-binned split per sampled feature (simplified random forest)."""
    rows_count = int(rows.size)
    min_leaf = params["min_samples_leaf"]
    probabilities = np.linspace(0.0, 1.0, params["n_bins"] + 1)
    best = None
    if task == "classification":
        total = np.bincount(y_node, minlength=num_classes).astype(np.float64)
        best_quality = _quality_scalar(total, rows_count, criterion)
        for feature in features:
            values = x[rows, feature]
            edges = _bin_edges(values, probabilities)
            if edges is None:
                continue
            internal = edges[1:-1]
            bins = np.searchsorted(internal, values, side="left")
            bin_count = int(edges.size - 1)
            flat = bins * num_classes + y_node
            counts = np.bincount(flat, minlength=bin_count * num_classes)
            counts = counts.astype(np.float64).reshape(bin_count, num_classes)
            left = np.cumsum(counts, axis=0)[:-1]
            left_sizes = left.sum(axis=1)
            right_sizes = rows_count - left_sizes
            valid = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
            if not valid.any():
                continue
            right = total[None, :] - left
            quality = (_quality_rows(left, left_sizes, criterion)
                       + _quality_rows(right, right_sizes, criterion))
            quality = np.where(valid, quality, -np.inf)
            index = int(np.argmax(quality))
            if quality[index] > best_quality + 1e-12 * max(1.0, abs(best_quality)):
                best_quality = float(quality[index])
                best = (int(feature), float(edges[index + 1]))
        return best
    target = y_node
    total_sum = float(target.sum())
    total_squares = float(np.dot(target, target))
    best_quality = -_regression_sse(total_sum, total_squares, rows_count)
    for feature in features:
        values = x[rows, feature]
        edges = _bin_edges(values, probabilities)
        if edges is None:
            continue
        internal = edges[1:-1]
        bins = np.searchsorted(internal, values, side="left")
        bin_count = int(edges.size - 1)
        sizes = np.bincount(bins, minlength=bin_count).astype(np.float64)
        sums = np.bincount(bins, weights=target, minlength=bin_count)
        squares = np.bincount(bins, weights=target * target, minlength=bin_count)
        left_sizes = np.cumsum(sizes)[:-1]
        left_sums = np.cumsum(sums)[:-1]
        left_squares = np.cumsum(squares)[:-1]
        right_sizes = rows_count - left_sizes
        valid = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
        if not valid.any():
            continue
        left_sse = left_squares - left_sums * left_sums / np.maximum(left_sizes, 1.0)
        right_sse = ((total_squares - left_squares)
                     - (total_sum - left_sums) ** 2 / np.maximum(right_sizes, 1.0))
        quality = -(left_sse + right_sse)
        quality = np.where(valid, quality, -np.inf)
        index = int(np.argmax(quality))
        if quality[index] > best_quality + 1e-12 * (1.0 + abs(best_quality)):
            best_quality = float(quality[index])
            best = (int(feature), float(edges[index + 1]))
    return best


# ---------------------------------------------------------------------------
# tree growth
# ---------------------------------------------------------------------------
def _node_value(y_node, task, num_classes, params):
    if task == "classification":
        counts = np.bincount(y_node, minlength=num_classes).astype(np.float64)
        smoothing = params["leaf_smoothing"]
        return (counts + smoothing) / (counts.sum() + smoothing * num_classes)
    return np.float64(y_node.mean())


def _grow_tree(x, y, rows, task, num_classes, family, params, rng):
    """Grow one tree; returns local node arrays (children ids > parent id)."""
    features = params["max_features"]
    min_leaf = params["min_samples_leaf"]
    min_split = params["min_samples_split"]
    max_depth = params["max_depth"]
    leaf_budget = params["max_leaf_nodes"]
    max_samples = int(rows.size)
    feature_ids = []
    thresholds = []
    left_ids = []
    right_ids = []
    values = []

    def create(value):
        index = len(feature_ids)
        feature_ids.append(-1)
        thresholds.append(0.0)
        left_ids.append(-1)
        right_ids.append(-1)
        values.append(value)
        return index

    root = create(_node_value(y[rows], task, num_classes, params))
    stack = [(root, rows, 0)]
    leaves_used = 0
    while stack:
        node, node_rows, depth = stack.pop()
        rows_count = int(node_rows.size)
        if depth >= max_depth or rows_count < min_split or rows_count < 2 * min_leaf:
            leaves_used += 1
            continue
        y_node = y[node_rows]
        if task == "classification":
            if int(y_node.min()) == int(y_node.max()):
                leaves_used += 1
                continue
        else:
            variance = float(np.var(y_node))
            if variance <= 1e-15 * (1.0 + float(np.mean(y_node)) ** 2):
                leaves_used += 1
                continue
        if leaf_budget and leaves_used + len(stack) + 2 > leaf_budget:
            leaves_used += 1
            continue
        sampled = rng.choice(x.shape[1], size=features, replace=False)
        if family == "extra_trees":
            split = _extra_split(x, y_node, node_rows, sampled, task, num_classes,
                                 params, rng, params["criterion"])
        else:
            split = _hist_split(x, y_node, node_rows, sampled, task, num_classes,
                                params, params["criterion"])
        if split is None:
            leaves_used += 1
            continue
        split_feature, split_threshold = split
        mask = x[node_rows, split_feature] <= split_threshold
        left_count = int(mask.sum())
        if left_count < min_leaf or rows_count - left_count < min_leaf:
            leaves_used += 1
            continue
        left_rows = node_rows[mask]
        right_rows = node_rows[~mask]
        left_id = create(_node_value(y[left_rows], task, num_classes, params))
        right_id = create(_node_value(y[right_rows], task, num_classes, params))
        feature_ids[node] = split_feature
        thresholds[node] = split_threshold
        left_ids[node] = left_id
        right_ids[node] = right_id
        stack.append((right_id, right_rows, depth + 1))
        stack.append((left_id, left_rows, depth + 1))
    return feature_ids, thresholds, left_ids, right_ids, values


def _train_forest(family, task, x, y, params, seed, num_classes):
    total_rows = int(x.shape[0])
    max_rows = params["max_train_rows"]
    if max_rows and max_rows < total_rows:
        sampler = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5253]))
        keep = np.sort(sampler.choice(total_rows, size=max_rows, replace=False))
        x_train = x[keep]
        y_train = y[keep]
        train_rows = int(max_rows)
    else:
        x_train, y_train = x, y
        train_rows = total_rows
    _require(train_rows >= 2, "training needs at least 2 rows")
    tree_features = []
    tree_thresholds = []
    tree_left = []
    tree_right = []
    tree_values = []
    node_counts = []
    for tree_index in range(params["n_estimators"]):
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x2754, int(tree_index)]))
        if params["bootstrap"]:
            rows = rng.integers(0, train_rows, size=train_rows, dtype=np.int64)
        else:
            rows = np.arange(train_rows, dtype=np.int64)
        arrays = _grow_tree(x_train, y_train, rows, task, num_classes, family,
                            params, rng)
        feature_ids, thresholds, left_ids, right_ids, values = arrays
        node_counts.append(len(feature_ids))
        tree_features.append(np.asarray(feature_ids, dtype=np.int32))
        tree_thresholds.append(np.asarray(thresholds, dtype=np.float64))
        tree_left.append(np.asarray(left_ids, dtype=np.int32))
        tree_right.append(np.asarray(right_ids, dtype=np.int32))
        tree_values.append(np.asarray(values, dtype=np.float64))
    if sum(node_counts) > MAX_NODES:
        raise ValueError("forest node budget exceeded; reduce max_depth/n_estimators")
    bases = np.concatenate(([0], np.cumsum(node_counts))).astype(np.int64)
    node_feature = np.concatenate(tree_features).astype(np.int32)
    node_threshold = np.concatenate(tree_thresholds)
    left_parts = []
    right_parts = []
    for part, base in zip(tree_left, bases[:-1]):
        shifted = part.astype(np.int32).copy()
        internal = shifted >= 0
        shifted[internal] += int(base)
        left_parts.append(shifted)
    for part, base in zip(tree_right, bases[:-1]):
        shifted = part.astype(np.int32).copy()
        internal = shifted >= 0
        shifted[internal] += int(base)
        right_parts.append(shifted)
    node_left = np.concatenate(left_parts).astype(np.int32)
    node_right = np.concatenate(right_parts).astype(np.int32)
    if task == "classification":
        node_value = np.concatenate(tree_values, axis=0)
    else:
        node_value = np.concatenate(tree_values).astype(np.float64)
    arrays = {
        "node_feature": node_feature,
        "node_threshold": node_threshold,
        "node_left": node_left,
        "node_right": node_right,
        "node_value": node_value,
        "tree_offsets": bases.astype(np.int32),
    }
    return arrays, train_rows, total_rows


def _train_ridge(x, y, params):
    total_rows, features = x.shape
    if params["standardize"]:
        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        standardized = (x - mean) / scale
    else:
        mean = np.zeros(features, dtype=np.float64)
        scale = np.ones(features, dtype=np.float64)
        standardized = x
    alpha = float(params["alpha"])
    gram = standardized.T @ standardized
    rhs = standardized.T @ y
    if params["fit_intercept"]:
        # Centring the design (in prediction space) is what makes the
        # unpenalised intercept equal the ordinary-least-squares intercept;
        # standardised data is already centred, raw data is not.
        feature_mean = standardized.mean(axis=0)
        target_mean = float(y.mean())
        gram = gram - total_rows * np.outer(feature_mean, feature_mean)
        rhs = rhs - total_rows * feature_mean * target_mean
        coef = np.linalg.solve(gram + alpha * np.eye(features), rhs)
        intercept = target_mean - float(feature_mean @ coef)
    else:
        coef = np.linalg.solve(gram + alpha * np.eye(features), rhs)
        intercept = 0.0
    _require(np.all(np.isfinite(coef)), "ridge solution is not finite")
    arrays = {
        "coef": np.ascontiguousarray(coef, dtype=np.float64),
        "intercept": np.asarray(intercept, dtype=np.float64),
        "mean": np.ascontiguousarray(mean, dtype=np.float64),
        "scale": np.ascontiguousarray(scale, dtype=np.float64),
    }
    return arrays, total_rows, total_rows


# ---------------------------------------------------------------------------
# training entry point
# ---------------------------------------------------------------------------
def train_family(family, task, x, y, *, seed=42, params=None):
    """Train one pure-NumPy model family and return a serialisable model dict.

    ``family`` is one of :data:`FAMILIES`, ``task`` one of :data:`TASKS`
    (``ridge`` is regression-only).  ``x`` is an ``(n, features)`` finite
    float matrix; ``y`` carries integer class codes (0..n_classes-1) for
    classification or finite floats for regression.  ``params`` overrides
    :data:`DEFAULT_PARAMS` and may additionally carry the reserved keys
    ``classes`` (class names, classification) and ``train_ids`` (training
    sample ids for the artifact identity digest).  ``n_trees`` is accepted as an
    alias of ``n_estimators`` (one shared call site may use either name), and
    ``ridge`` records but ignores the tree-only knobs so a single parameter dict
    can be passed to every family.

    The returned dict has keys ``format, family, task, classes,
    feature_count, params, meta, arrays``; ``meta`` is JSON-ready and holds
    the artifact identity fields.  Training is deterministic in ``seed``.
    """
    _require(family in FAMILIES, "unsupported family: %r" % (family,))
    _require(task in TASKS, "unsupported task: %r" % (task,))
    _require(isinstance(seed, (int, np.integer)) and not isinstance(seed, bool),
             "seed must be an integer")
    seed = int(seed)
    _require(0 <= seed < 2 ** 32, "seed must fit an unsigned 32-bit integer")
    matrix = _as_matrix(x)
    rows_count, feature_count = matrix.shape
    _require(rows_count >= 2, "training needs at least 2 rows")
    if family == "ridge":
        _require(task == "regression", "ridge is regression-only")
    resolved, classes, train_ids = _resolve_params(
        family, task, params, rows_count, feature_count)
    if task == "classification":
        target, num_classes = _as_class_target(y, rows_count)
        _require(num_classes >= 2, "classification needs at least 2 classes")
        class_names = _resolve_classes(classes, num_classes)
        class_target = target.astype(np.int64)
        regression_target = None
    else:
        _require(classes is None, "params['classes'] is classification-only")
        num_classes = 0
        class_names = []
        class_target = None
        regression_target = _as_regression_target(y, rows_count)
    digest, digest_source = _training_digest(matrix, y, train_ids)
    if family == "ridge":
        arrays, train_rows, source_rows = _train_ridge(matrix, regression_target, resolved)
    else:
        target = class_target if task == "classification" else regression_target
        arrays, train_rows, source_rows = _train_forest(
            family, task, matrix, target, resolved, seed, num_classes)
    meta = {
        "format": FORMAT,
        "family": family,
        "task": task,
        "params": resolved,
        "classes": class_names,
        "feature_count": int(feature_count),
        "seed": seed,
        "train_rows": int(train_rows),
        "train_ids_sha256": digest,
        "train_ids_source": digest_source,
        "produced_by": "platform_sdk.numpy_family",
        "numpy_version": np.__version__,
        "boundary": "nested auxiliary candidate only; the main checkpoint stays "
                    "the platform MLP continuation",
    }
    if source_rows != train_rows:
        meta["source_train_rows"] = int(source_rows)
    model = {
        "format": FORMAT,
        "family": family,
        "task": task,
        "classes": list(class_names),
        "feature_count": int(feature_count),
        "params": resolved,
        "meta": meta,
        "arrays": arrays,
    }
    _check_arrays(model["arrays"], family, task, feature_count, num_classes)
    return model


# ---------------------------------------------------------------------------
# model validation
# ---------------------------------------------------------------------------
def _check_arrays(arrays, family, task, feature_count, num_classes):
    _require(isinstance(arrays, dict), "model['arrays'] must be a dict")
    if family == "ridge":
        _require(set(arrays) == _RIDGE_ARRAY_KEYS,
                 "ridge model arrays must be exactly %s" % sorted(_RIDGE_ARRAY_KEYS))
        coef = np.asarray(arrays["coef"], dtype=np.float64)
        intercept = np.asarray(arrays["intercept"], dtype=np.float64)
        mean = np.asarray(arrays["mean"], dtype=np.float64)
        scale = np.asarray(arrays["scale"], dtype=np.float64)
        _require(coef.shape == (feature_count,), "ridge coef shape mismatch")
        _require(intercept.size == 1 and intercept.ndim <= 1, "ridge intercept shape mismatch")
        _require(mean.shape == (feature_count,) and scale.shape == (feature_count,),
                 "ridge scaler shape mismatch")
        _require(np.all(np.isfinite(coef)) and np.all(np.isfinite(intercept))
                 and np.all(np.isfinite(mean)) and np.all(np.isfinite(scale))
                 and np.all(scale > 0), "ridge model arrays must be finite (scale > 0)")
        return
    _require(set(arrays) == _TREE_ARRAY_KEYS,
             "tree model arrays must be exactly %s" % sorted(_TREE_ARRAY_KEYS))
    node_feature = np.asarray(arrays["node_feature"])
    node_threshold = np.asarray(arrays["node_threshold"])
    node_left = np.asarray(arrays["node_left"])
    node_right = np.asarray(arrays["node_right"])
    node_value = np.asarray(arrays["node_value"])
    offsets = np.asarray(arrays["tree_offsets"])
    _require(node_feature.ndim == node_threshold.ndim == node_left.ndim == 1
             and node_right.ndim == 1 and offsets.ndim == 1,
             "tree model arrays must be 1-D node vectors")
    nodes = int(node_feature.size)
    _require(nodes >= 1, "forest must contain at least one node")
    _require(node_threshold.size == nodes and node_left.size == nodes
             and node_right.size == nodes, "tree model node arrays disagree in length")
    _require(node_feature.dtype == np.int32 and node_left.dtype == np.int32
             and node_right.dtype == np.int32, "tree index arrays must be int32")
    _require(node_threshold.dtype == np.float64, "tree thresholds must be float64")
    _require(offsets.dtype == np.int32, "tree offsets must be int32")
    _require(offsets.size >= 2 and int(offsets[0]) == 0
             and int(offsets[-1]) == nodes, "tree offsets must span every node")
    _require(np.all(np.diff(offsets.astype(np.int64)) >= 1),
             "every tree needs at least one node")
    _require(np.all(np.isfinite(node_threshold)), "tree thresholds must be finite")
    _require(np.all(node_feature >= -1) and np.all(node_feature < feature_count),
             "tree node feature index out of range")
    leaves = node_feature < 0
    internal = ~leaves
    _require(np.all(node_threshold[leaves] == 0.0),
             "leaf nodes must carry a zero threshold")
    _require(np.all(node_left[leaves] == -1) and np.all(node_right[leaves] == -1),
             "leaf nodes must not carry children")
    if internal.any():
        _require(np.all(node_left[internal] > np.nonzero(internal)[0])
                 and np.all(node_right[internal] > np.nonzero(internal)[0]),
                 "tree child ids must be greater than the parent id")
        _require(np.all(node_left[internal] < nodes) and np.all(node_right[internal] < nodes),
                 "tree child id out of range")
        _require(np.all(node_left[internal] != node_right[internal]),
                 "tree split must have two distinct children")
    if task == "classification":
        _require(num_classes >= 2, "classification model needs >= 2 classes")
        _require(node_value.shape == (nodes, num_classes),
                 "leaf probability matrix shape mismatch")
        _require(node_value.dtype == np.float64 and np.all(np.isfinite(node_value))
                 and np.all(node_value >= 0), "leaf probabilities must be finite and >= 0")
        sums = node_value.sum(axis=1)
        _require(np.all(sums > 0) and np.allclose(sums, 1.0, atol=1e-9),
                 "leaf probability rows must sum to 1")
    else:
        _require(node_value.shape == (nodes,), "regression leaf value shape mismatch")
        _require(node_value.dtype == np.float64 and np.all(np.isfinite(node_value)),
                 "regression leaf values must be finite")


def _check_meta(meta, model):
    _require(isinstance(meta, dict), "model['meta'] must be a dict")
    missing = [key for key in _META_KEYS if key not in meta]
    _require(not missing, "model metadata missing keys: %s" % ", ".join(missing))
    _require(meta["format"] == FORMAT, "unsupported model format")
    _require(meta["family"] == model["family"] and meta["task"] == model["task"],
             "model metadata does not match the model family/task")
    _require(meta["classes"] == model["classes"],
             "model metadata classes disagree with the model")
    _require(meta["feature_count"] == model["feature_count"],
             "model metadata feature count disagrees with the model")
    _require(meta["params"] == model["params"],
             "model metadata params disagree with the model")
    _require(type(meta["seed"]) is int and 0 <= meta["seed"] < 2 ** 32,
             "model metadata seed is invalid")
    _require(type(meta["train_rows"]) is int and meta["train_rows"] >= 2,
             "model metadata train_rows is invalid")
    digest = meta["train_ids_sha256"]
    _require(isinstance(digest, str) and len(digest) == 64
             and all(character in "0123456789abcdef" for character in digest),
             "model metadata train_ids_sha256 is invalid")
    if "source_train_rows" in meta:
        _require(type(meta["source_train_rows"]) is int
                 and meta["source_train_rows"] >= meta["train_rows"],
                 "model metadata source_train_rows is invalid")


def _check_model(model, *, require_meta=False):
    _require(isinstance(model, dict), "model must be a dict")
    _require(set(model) == _MODEL_KEYS, "model must have exactly the keys %s"
             % sorted(_MODEL_KEYS))
    _require(model["format"] == FORMAT, "unsupported model format")
    family = model["family"]
    task = model["task"]
    _require(family in FAMILIES, "unsupported model family: %r" % (family,))
    _require(task in TASKS, "unsupported model task: %r" % (task,))
    _require(family != "ridge" or task == "regression", "ridge is regression-only")
    feature_count = model["feature_count"]
    _require(type(feature_count) is int and 1 <= feature_count <= MAX_FEATURES,
             "model feature_count is invalid")
    classes = model["classes"]
    _require(isinstance(classes, list)
             and all(isinstance(item, str) and item for item in classes),
             "model classes must be a list of non-empty strings")
    if task == "classification":
        _require(2 <= len(classes) <= MAX_CLASSES, "classification model classes are invalid")
    else:
        _require(classes == [], "regression model classes must be empty")
    _require(isinstance(model["params"], dict), "model params must be a dict")
    _require(isinstance(model["meta"], dict), "model meta must be a dict")
    _check_arrays(model["arrays"], family, task, feature_count, len(classes))
    if require_meta:
        _check_meta(model["meta"], model)


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------
def _forest_predict_batch(model, matrix):
    arrays = model["arrays"]
    node_feature = arrays["node_feature"]
    node_threshold = arrays["node_threshold"]
    node_left = arrays["node_left"]
    node_right = arrays["node_right"]
    node_value = arrays["node_value"]
    offsets = arrays["tree_offsets"]
    tree_count = int(offsets.size - 1)
    rows_count = int(matrix.shape[0])
    classification = model["task"] == "classification"
    if rows_count == 0:
        if classification:
            return np.zeros((0, len(model["classes"])), dtype=np.float64)
        return np.zeros(0, dtype=np.float64)
    if classification:
        result = np.zeros((rows_count, node_value.shape[1]), dtype=np.float64)
    else:
        result = np.zeros(rows_count, dtype=np.float64)
    row_index = np.arange(_PREDICT_CHUNK_ROWS, dtype=np.int64)
    for start in range(0, rows_count, _PREDICT_CHUNK_ROWS):
        chunk = matrix[start:start + _PREDICT_CHUNK_ROWS]
        chunk_rows = int(chunk.shape[0])
        index = row_index[:chunk_rows]
        accumulated = result[start:start + chunk_rows]
        for tree in range(tree_count):
            node = np.full(chunk_rows, int(offsets[tree]), dtype=np.int32)
            features = node_feature[node]
            while True:
                internal = features >= 0
                if not internal.any():
                    break
                safe_features = np.where(internal, features, 0)
                values = chunk[index, safe_features]
                going_left = values <= node_threshold[node]
                children = np.where(going_left, node_left[node], node_right[node])
                node = np.where(internal, children, node)
                features = node_feature[node]
            accumulated += node_value[node]
    if classification:
        result /= float(tree_count)
        sums = result.sum(axis=1, keepdims=True)
        result = result / np.maximum(sums, 1e-300)
    else:
        result /= float(tree_count)
    return result


def _forest_predict_one(model, row):
    arrays = model["arrays"]
    node_feature = arrays["node_feature"]
    node_threshold = arrays["node_threshold"]
    node_left = arrays["node_left"]
    node_right = arrays["node_right"]
    node_value = arrays["node_value"]
    offsets = arrays["tree_offsets"]
    tree_count = int(offsets.size - 1)
    classification = model["task"] == "classification"
    if classification:
        accumulated = np.zeros(node_value.shape[1], dtype=np.float64)
    else:
        accumulated = np.float64(0.0)
    for tree in range(tree_count):
        node = int(offsets[tree])
        while node_feature[node] >= 0:
            if row[node_feature[node]] <= node_threshold[node]:
                node = node_left[node]
            else:
                node = node_right[node]
        accumulated += node_value[node]
    if classification:
        accumulated /= float(tree_count)
        total = float(accumulated.sum())
        return accumulated / max(total, 1e-300)
    return accumulated / float(tree_count)


def _ridge_predict(model, matrix):
    arrays = model["arrays"]
    coef = arrays["coef"]
    mean = arrays["mean"]
    scale = arrays["scale"]
    intercept = float(arrays["intercept"])
    # Explicit multiply-then-row-sum keeps the summation order per row
    # independent of the batch size (a BLAS gemv may pick a different kernel
    # for an n-row matrix than for one row and lose bit-identity between the
    # single-row and batched paths).
    standardized = (matrix - mean) / scale
    return np.sum(standardized * coef, axis=1) + intercept


def predict_family(model, x):
    """Predict with a trained/loaded family model.

    Classification returns an ``(n, n_classes)`` float64 probability matrix
    whose rows sum to 1; regression returns an ``(n,)`` float64 vector.  The
    row order is preserved.  Invalid feature counts or non-finite inputs raise
    ``ValueError`` instead of silently guessing.
    """
    _check_model(model)
    matrix = _as_matrix(x)
    _require(matrix.shape[1] == model["feature_count"],
             "feature count mismatch: model expects %d, got %d"
             % (model["feature_count"], matrix.shape[1]))
    if model["family"] in TREE_FAMILIES:
        return _forest_predict_batch(model, matrix)
    return _ridge_predict(model, matrix)


def predict_family_one(model, values):
    """Single-row inference path.

    Returns the same ``(n_classes,)`` probabilities (classification) or the
    same scalar (``numpy.float64``, regression) as ``predict_family(model,
    values[None, :])[0]`` -- bit-identical by construction (same leaf
    accumulation order), which keeps the formal one-sample-per-call predict
    entry consistent with batched offline evaluation.
    """
    _check_model(model)
    row = _as_row(values)
    _require(row.shape[0] == model["feature_count"],
             "feature count mismatch: model expects %d, got %d"
             % (model["feature_count"], row.shape[0]))
    if model["family"] in TREE_FAMILIES:
        return _forest_predict_one(model, row)
    return np.float64(_ridge_predict(model, row[None, :])[0])


# ---------------------------------------------------------------------------
# blending
# ---------------------------------------------------------------------------
def blend(main_predictions, family_predictions, weight):
    """Bounded convex blend of the main model and one family candidate.

    ``weight == 0`` returns a float64 copy that is byte-identical to
    ``main_predictions`` (the family candidate cannot perturb the incumbent);
    ``weight == 1`` returns ``family_predictions``.  Classification inputs are
    ``(n, n_classes)`` probability matrices, regression inputs are ``(n,)``
    vectors; the two arrays must have the same shape.
    """
    _require(not isinstance(weight, (bool, np.bool_))
             and isinstance(weight, (int, float, np.integer, np.floating)),
             "weight must be a number")
    weight = float(weight)
    _require(math.isfinite(weight) and 0.0 <= weight <= 1.0,
             "weight must be finite and in [0, 1]")
    main = np.asarray(main_predictions, dtype=np.float64)
    family = np.asarray(family_predictions, dtype=np.float64)
    _require(main.ndim in (1, 2) and main.shape == family.shape,
             "main and family predictions must share a 1-D/2-D shape")
    _require(main.size > 0, "predictions must not be empty")
    _require(np.all(np.isfinite(main)) and np.all(np.isfinite(family)),
             "predictions must be finite")
    if weight == 0.0:
        return np.array(main, dtype=np.float64, copy=True)
    if weight == 1.0:
        return np.array(family, dtype=np.float64, copy=True)
    return (1.0 - weight) * main + weight * family


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
def save_family(path, model):
    """Write ``model`` as one deterministic single-file ``.npz`` artifact.

    The archive contains the family arrays plus a 0-d unicode ``meta`` member
    with the JSON metadata.  Zip member timestamps are fixed, so saving the
    same model twice yields byte-identical files.
    """
    _check_model(model, require_meta=True)
    meta_json = json.dumps(model["meta"], sort_keys=True, separators=(",", ":"),
                           allow_nan=False)
    payload = dict(model["arrays"])
    payload["meta"] = np.asarray(meta_json)
    target = Path(path)
    _require(not target.is_dir(), "family artifact path must be a file path")
    with target.open("wb") as stream, zipfile.ZipFile(
            stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(payload):
            buffer = io.BytesIO()
            # np.save canonicalises layout itself; asarray keeps 0-d members
            # (JSON meta, ridge intercept) 0-d instead of widening them to (1,).
            np.save(buffer, np.asarray(payload[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())
    return target


def load_family(path):
    """Read a single-file ``.npz`` family artifact written by :func:`save_family`.

    Only basic dtypes are read, always with ``allow_pickle=False``; this keeps
    artifacts written by the local NumPy 2.x readable on the NumPy 1.26
    official worker.  Malformed or tampered artifacts raise ``ValueError``.
    """
    target = Path(path)
    if target.is_symlink():
        raise ValueError("family artifact must not be a symlink")
    if not target.is_file():
        raise ValueError("family artifact must be a regular file")
    if target.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("family artifact exceeds the %d-byte cap" % MAX_FILE_BYTES)
    try:
        with np.load(target, allow_pickle=False) as data:
            names = list(data.files)
            if "meta" not in names:
                raise ValueError("family artifact has no metadata member")
            meta_raw = data["meta"]
            if meta_raw.dtype.kind != "U" or meta_raw.size != 1:
                raise ValueError("family artifact metadata must be one unicode string")
            meta = json.loads(str(meta_raw.reshape(-1)[0]))
            if not isinstance(meta, dict):
                raise ValueError("family artifact metadata must be a JSON object")
            family = meta.get("family")
            task = meta.get("task")
            if family not in FAMILIES or task not in TASKS:
                raise ValueError("family artifact declares an unsupported family/task")
            if family == "ridge":
                expected = set(_RIDGE_ARRAY_KEYS) | {"meta"}
            else:
                expected = set(_TREE_ARRAY_KEYS) | {"meta"}
            if set(names) != expected:
                raise ValueError("family artifact member set is invalid")
            if family == "ridge":
                arrays = {name: np.array(data[name], dtype=np.float64, copy=True)
                          for name in _RIDGE_ARRAY_KEYS}
            else:
                arrays = {
                    "node_feature": np.array(data["node_feature"], dtype=np.int32, copy=True),
                    "node_threshold": np.array(data["node_threshold"], dtype=np.float64, copy=True),
                    "node_left": np.array(data["node_left"], dtype=np.int32, copy=True),
                    "node_right": np.array(data["node_right"], dtype=np.int32, copy=True),
                    "node_value": np.array(data["node_value"], dtype=np.float64, copy=True),
                    "tree_offsets": np.array(data["tree_offsets"], dtype=np.int32, copy=True),
                }
    except ValueError:
        raise
    except Exception as exc:  # corrupt zip / unsupported npy header / bad JSON
        raise ValueError("unreadable family artifact: %s" % exc) from exc
    model = {
        "format": meta.get("format"),
        "family": family,
        "task": task,
        "classes": meta.get("classes"),
        "feature_count": meta.get("feature_count"),
        "params": meta.get("params"),
        "meta": meta,
        "arrays": arrays,
    }
    _check_model(model, require_meta=True)
    return model
