"""Pluggable auxiliary model-family backends for the R27/R28 nested aux mechanism.

R27 hard-wired the pure-NumPy ``numpy_family`` training/prediction calls inside
``platform_sdk/r27_aux.py``.  R28 needs a *second* implementation -- the real
scikit-learn ``HistGradientBoostingRegressor`` that won the C (C-MAPSS engine
RUL) screening -- without touching the frozen blend selection, the frozen risk
constraints, the declaration format, or the candidate-artifact contract.  This
module is that seam: one small backend protocol, one registry, and the R27
NumPy families moved behind it unchanged.

Backend protocol
----------------
``name``              registry key; it is also the ``family`` recorded in the
                      augmented declaration and therefore the dispatch key at
                      load time.
``declaration_names`` frozen declaration JSON file names that identify this
                      backend inside a candidate artifact.  The NumPy backends
                      keep R27's ``aux_r27.json`` so every R27 artifact stays
                      readable (and R27 saves stay byte-compatible).
``model_files``       payload file names written by :meth:`save`.
``tasks``             task kinds the backend supports.
``default_params``    frozen defaults for one task (R27's hard-coded choices for
                      the NumPy families; the screened HGB configuration for
                      the HGB backend).  ``CONTEST_R27_PARAMS`` may override.
``train``             ``train(task, x, y_fit, seed, params) -> model``.  ``y_fit``
                      is already in the *declared target-transform scale*; the
                      backend never applies the target transform itself (that
                      belongs to the frozen aux layer, exactly as in R27).
``predict``           ``predict(model, x) -> ndarray`` in that same native
                      (target-transform) scale; the aux layer applies the frozen
                      inverse transform before blending.
``save`` / ``load``   one artifact directory <-> model object.  ``save`` returns
                      the payload file names it wrote.
``describe``          JSON-ready identity ``{"task", "feature_count", ...}`` used
                      by the loader to reject a mismatched artifact.

Target transforms (raw / sqrt / log1p) and blend spaces (raw / sqrt) live here as
pure functions so selection-time and predict-time arithmetic cannot drift apart
(R27 applied the sqrt inverse at selection time only; R28 fixes that by having a
single :func:`target_inverse` used by both paths -- see ``r27_aux.py``).

Extension modules
-----------------
If ``platform_sdk/r28_bearing_family.py`` exists it is imported once at the end
of this module and its ``register(BACKENDS)`` hook is called.  Registration is
strictly optional and best-effort: a missing module, an import error or a
raising hook is recorded in :data:`EXTENSION_STATUS` and never breaks the frozen
NumPy families or the predict worker.
"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

#: R27 declaration format id.  R28 keeps the same id: the HGB declaration adds
#: optional fields but stays the same schema family, and every stored R27
#: artifact must keep loading.
DECLARATION_FORMAT = "zhixun.r27-nested-family/1"

#: R27 NumPy family payload + declaration file names (frozen).
NUMPY_DECLARATION = "aux_r27.json"
NUMPY_MODEL_FILE = "aux_r27.npz"

#: The target transforms of the aux layer.  ``identity`` is R27's spelling for
#: the raw scale and is kept as a first-class alias so every stored R27
#: declaration (which wrote ``"identity"`` outside C) keeps loading and new R27
#: NumPy declarations stay byte-compatible.
TARGET_TRANSFORMS = ("raw", "sqrt", "log1p", "identity")
_RW_TRANSFORMS = ("raw", "identity")
BLEND_SPACES = ("raw", "sqrt", "logit")

#: Optional extension module owned by the R28 bearings workstream.
EXTENSION_MODULE = "r28_bearing_family"

#: Model payload cap mirrors the platform artifact contract (64 MiB / 64 files).
MAX_MODEL_BYTES = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# frozen target transforms and blend spaces (shared by selection and predict)
# ---------------------------------------------------------------------------
def target_forward(y, transform):
    """Map an original-scale target vector into the backend training scale."""
    values = np.asarray(y, dtype=np.float64)
    if transform in _RW_TRANSFORMS:
        return values
    if transform == "sqrt":
        return np.sqrt(np.maximum(values, 0.0))
    if transform == "log1p":
        return np.log1p(np.maximum(values, 0.0))
    raise ValueError("unknown auxiliary target transform: %r" % (transform,))


def target_inverse(values, transform):
    """Map native-scale family predictions back to the original target scale."""
    values = np.asarray(values, dtype=np.float64)
    if transform in _RW_TRANSFORMS:
        return values
    if transform == "sqrt":
        return np.square(np.maximum(values, 0.0))
    if transform == "log1p":
        return np.expm1(np.maximum(values, 0.0))
    raise ValueError("unknown auxiliary target transform: %r" % (transform,))


def blend(main, family, weight, space="raw"):
    """Bounded convex blend of main and family in the declared blend space.

    ``weight == 0`` returns a float64 copy of ``main`` (byte-identical, so an
    unattached family cannot perturb the incumbent); ``weight == 1`` returns the
    family prediction.  ``space == "sqrt"`` blends ``sqrt(p)`` and squares back,
    which keeps large-RUL rows from dominating the coarse weight grid.
    """
    weight = float(weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("auxiliary blend weight must be finite and in [0, 1]")
    main_array = np.asarray(main, dtype=np.float64)
    family_array = np.asarray(family, dtype=np.float64)
    if main_array.shape != family_array.shape:
        raise ValueError("auxiliary blend operands must share one shape")
    if space == "raw":
        if weight == 0.0:
            return np.array(main_array, dtype=np.float64, copy=True)
        if weight == 1.0:
            return np.array(family_array, dtype=np.float64, copy=True)
        return (1.0 - weight) * main_array + weight * family_array
    if space == "sqrt":
        if main_array.ndim != 1:
            raise ValueError("sqrt blend space is regression-only")
        left = np.sqrt(np.maximum(main_array, 0.0))
        right = np.sqrt(np.maximum(family_array, 0.0))
        if weight == 0.0:
            return np.array(main_array, dtype=np.float64, copy=True)
        if weight == 1.0:
            return np.array(family_array, dtype=np.float64, copy=True)
        return np.square(np.maximum((1.0 - weight) * left + weight * right, 0.0))
    if space == "logit":
        if main_array.ndim != 2:
            raise ValueError("logit blend space is classification-only")
        if weight == 0.0:
            return np.array(main_array, dtype=np.float64, copy=True)
        if weight == 1.0:
            p = np.clip(family_array, 1e-12, 1.0)
            return p / p.sum(axis=1, keepdims=True)
        left = np.log(np.clip(main_array, 1e-12, 1.0))
        right = np.log(np.clip(family_array, 1e-12, 1.0))
        logits = (1.0 - weight) * left + weight * right
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)
    raise ValueError("unknown auxiliary blend space: %r" % (space,))


# ---------------------------------------------------------------------------
# backend protocol + registry
# ---------------------------------------------------------------------------
class Backend:
    """One auxiliary model family behind the frozen R27/R28 aux mechanism."""

    name = ""
    declaration_names = ()
    model_files = ()
    tasks = ("classification", "regression")
    #: ``True`` when the resolved family params are recorded in the declaration
    #: (R28 HGB does; the R27 NumPy backends keep R27's exact declaration bytes).
    records_params = False

    def default_params(self, task):
        return {}

    def train(self, task, x, y_fit, seed, params):
        raise NotImplementedError

    def predict(self, model, x):
        raise NotImplementedError

    def save(self, directory, model):
        raise NotImplementedError

    def load(self, directory):
        raise NotImplementedError

    def describe(self, model):
        raise NotImplementedError


#: Ordered registry (dict keeps insertion order): R27 NumPy families, then the
#: R28 sklearn HGB backend, then any extension backends.
BACKENDS = {}

#: Result of the optional extension import, exposed for evidence/diagnostics.
EXTENSION_STATUS = {}


def register(backend):
    """Register ``backend`` under ``backend.name``; returns the registered name.

    Re-registering the *same* object is idempotent (extension modules may be
    imported more than once by tests); a name collision with a different object
    is rejected loudly so a family can never be silently swapped.
    """
    name = getattr(backend, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError("auxiliary backend needs a non-empty string name")
    if not getattr(backend, "declaration_names", None):
        raise ValueError("auxiliary backend %r needs declaration names" % name)
    if not getattr(backend, "model_files", None):
        raise ValueError("auxiliary backend %r needs model file names" % name)
    existing = BACKENDS.get(name)
    if existing is not None:
        if existing is backend:
            return name
        raise ValueError("auxiliary backend %r is already registered" % name)
    BACKENDS[name] = backend
    return name


def get(name):
    """Return the registered backend for ``name`` (ValueError when unknown)."""
    backend = BACKENDS.get(name)
    if backend is None:
        raise ValueError("unsupported auxiliary family: %r (registered: %s)"
                         % (name, ", ".join(BACKENDS) or "none"))
    return backend


def names():
    return tuple(BACKENDS)


def backends():
    return tuple(BACKENDS.values())


# ---------------------------------------------------------------------------
# R27 NumPy families (moved behind the backend protocol, behaviour frozen)
# ---------------------------------------------------------------------------
#: R27's hard-coded family params; unchanged so R27 artifacts/tests reproduce.
NUMPY_TREE_PARAMS = {"n_estimators": 40, "max_depth": 8}
NUMPY_RIDGE_PARAMS = {"alpha": 1.0, "fit_intercept": True, "standardize": True}


class NumpyFamilyBackend(Backend):
    """R27 pure-NumPy family (``platform_sdk/numpy_family.py``) behind a backend.

    The files stay ``aux_r27.npz`` + ``aux_r27.json`` and the parameters are the
    exact R27 defaults, so R27 saves/loads remain byte-compatible.
    """

    declaration_names = (NUMPY_DECLARATION,)
    model_files = (NUMPY_MODEL_FILE,)
    tasks = ("classification", "regression")

    def __init__(self, name):
        self.name = name

    @staticmethod
    def _module():
        return _import_numpy_family()

    def default_params(self, task):
        return dict(NUMPY_RIDGE_PARAMS if self.name == "ridge" else NUMPY_TREE_PARAMS)

    def train(self, task, x, y_fit, seed, params):
        return self._module().train_family(self.name, task, x, y_fit,
                                           seed=int(seed), params=dict(params or {}))

    def predict(self, model, x):
        return self._module().predict_family(model, x)

    def save(self, directory, model):
        path = Path(directory) / NUMPY_MODEL_FILE
        self._module().save_family(path, model)
        return [NUMPY_MODEL_FILE]

    def load(self, directory):
        return self._module().load_family(Path(directory) / NUMPY_MODEL_FILE)

    def describe(self, model):
        meta = model.get("meta") or {}
        return {"family": model.get("family"), "task": model.get("task"),
                "feature_count": int(model.get("feature_count", -1)),
                "train_rows": meta.get("train_rows"),
                "train_ids_sha256": meta.get("train_ids_sha256")}


def _import_numpy_family():
    try:
        return importlib.import_module("numpy_family")
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        return importlib.import_module("numpy_family")


# ---------------------------------------------------------------------------
# R28 sklearn HistGradientBoosting regression backend (C-MAPSS RUL)
# ---------------------------------------------------------------------------
#: Screened/registered HGB configuration: the R27-screening winner
#: (``hgb:sqrt_target``) plus the small grid the R28 pre-registration selects
#: from.  Only these keys are accepted so a typo fails loudly instead of being
#: silently ignored by scikit-learn.
HGB_DEFAULT_PARAMS = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31,
                      "min_samples_leaf": 20, "l2_regularization": 0.0,
                      "early_stopping": False, "max_bins": 255}
HGB_ALLOWED_PARAMS = frozenset((*HGB_DEFAULT_PARAMS,
                                "validation_fraction", "n_iter_no_change",
                                "min_samples_split", "tol", "loss"))
HGB_FORMAT = "zhixun.r28-hgb-family/1"


class HistGradientBoostingBackend(Backend):
    """Real scikit-learn ``HistGradientBoostingRegressor`` (regression only).

    The official training and prediction environments both ship scikit-learn
    (confirmed by the organiser), so the R27-screening winner is deployed as the
    real sklearn model instead of a hand-written NumPy port.  Every load/predict
    failure path still falls back to the main MLP: ``r27_aux`` catches a missing
    sklearn/joblib, a missing or tampered payload and a raising ``predict`` and
    returns the plain MLP prediction, so the formal predict worker never crashes.
    """

    name = "hgb"
    declaration_names = ("aux_r28_hgb.json",)
    model_files = ("aux_r28_hgb.joblib",)
    tasks = ("regression",)
    records_params = True

    def default_params(self, task):
        return dict(HGB_DEFAULT_PARAMS)

    @staticmethod
    def _sklearn_available():
        try:
            return importlib.util.find_spec("sklearn") is not None
        except (ImportError, ValueError):
            return False

    def _resolve_params(self, params):
        resolved = dict(HGB_DEFAULT_PARAMS)
        for key, value in dict(params or {}).items():
            if key not in HGB_ALLOWED_PARAMS:
                raise ValueError("unsupported HGB parameter: %r (allowed: %s)"
                                 % (key, ", ".join(sorted(HGB_ALLOWED_PARAMS))))
            resolved[key] = value
        if not isinstance(resolved["early_stopping"], bool):
            raise ValueError("HGB early_stopping must be a bool")
        if not isinstance(resolved["max_iter"], (int, np.integer)) or resolved["max_iter"] < 1:
            raise ValueError("HGB max_iter must be a positive integer")
        for key in ("learning_rate", "l2_regularization"):
            resolved[key] = float(resolved[key])
        for key in ("max_leaf_nodes", "min_samples_leaf", "max_bins"):
            resolved[key] = int(resolved[key])
        return resolved

    def train(self, task, x, y_fit, seed, params):
        if task not in self.tasks:
            raise ValueError("hgb backend is regression-only, got task %r" % (task,))
        from sklearn.ensemble import HistGradientBoostingRegressor
        import sklearn

        resolved = self._resolve_params(params)
        matrix = np.asarray(x, dtype=np.float64)
        target = np.asarray(y_fit, dtype=np.float64)
        if matrix.ndim != 2 or not len(matrix) or len(matrix) != len(target):
            raise ValueError("hgb training matrix/target shape mismatch")
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(target)):
            raise ValueError("hgb training inputs must be finite")
        estimator = HistGradientBoostingRegressor(
            random_state=int(seed) & 0xFFFFFFFF, **resolved).fit(matrix, target)
        return {"format": HGB_FORMAT, "family": self.name, "task": task,
                "feature_count": int(matrix.shape[1]), "params": resolved,
                "seed": int(seed), "train_rows": int(len(target)),
                "sklearn_version": sklearn.__version__, "estimator": estimator}

    def predict(self, model, x):
        matrix = np.asarray(x, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != int(model["feature_count"]):
            raise ValueError("hgb feature count mismatch: model expects %d, got %r"
                             % (int(model["feature_count"]),
                                None if matrix.ndim != 2 else matrix.shape[1]))
        return np.asarray(model["estimator"].predict(matrix), dtype=np.float64)

    def save(self, directory, model):
        """Persist the trained HGB payload in a numpy-version-portable form.

        Compatibility fix for the official trial delivery: sklearn keeps the
        fit-time ``_feature_subsample_rng`` (a ``numpy.random.Generator``) on
        the estimator.  numpy 2.x pickles that object with module paths that
        numpy 1.x cannot resolve, so a payload written under the research
        environment (numpy 2.1.3) cannot be unpickled by the official
        numpy 1.26.4 prediction environment -- ``r27_aux`` would then fall
        back to the plain main MLP (safe but lossy).  The attribute is never
        read by ``predict``, so it is removed from the serialised copy only
        (the live model is not mutated) and the stripped state is recorded in
        the payload for provenance.  Predictions are numerically unchanged;
        this is a serialisation-only change, not a model-recipe change.
        """
        import copy
        import joblib

        path = Path(directory) / self.model_files[0]
        payload = model
        estimator = model.get("estimator")
        stripped = []
        if estimator is not None and hasattr(estimator, "__dict__"):
            portable_state = dict(vars(estimator))
            for key, value in list(portable_state.items()):
                if key == "_feature_subsample_rng" or isinstance(
                        value, (np.random.Generator, np.random.RandomState)):
                    portable_state.pop(key, None)
                    stripped.append(key)
            if stripped:
                estimator_copy = copy.copy(estimator)
                for key in stripped:
                    estimator_copy.__dict__.pop(key, None)
                payload = dict(model)
                payload["estimator"] = estimator_copy
                payload["serialization"] = {
                    "format": "zhixun.r28-hgb-numpy-portable/1",
                    "stripped_estimator_state": stripped,
                    "note": "predict-time irrelevant fit state removed so the "
                            "payload loads under both numpy 1.26 and numpy 2.x",
                }
        joblib.dump(payload, path, compress=3)
        return [self.model_files[0]]

    def load(self, directory):
        target = Path(directory) / self.model_files[0]
        if target.is_symlink():
            raise ValueError("hgb payload must not be a symlink")
        if not target.is_file():
            raise ValueError("hgb payload is missing")
        if target.stat().st_size > MAX_MODEL_BYTES:
            raise ValueError("hgb payload exceeds the %d-byte cap" % MAX_MODEL_BYTES)
        import joblib

        model = joblib.load(target)
        if not isinstance(model, dict) or model.get("format") != HGB_FORMAT:
            raise ValueError("hgb payload format mismatch")
        if model.get("family") != self.name or not hasattr(model.get("estimator"), "predict"):
            raise ValueError("hgb payload is not a usable estimator")
        if int(model.get("feature_count", -1)) < 1:
            raise ValueError("hgb payload has no feature count")
        return model

    def describe(self, model):
        return {"family": model.get("family"), "task": model.get("task"),
                "feature_count": int(model.get("feature_count", -1)),
                "train_rows": model.get("train_rows"),
                "sklearn_version": model.get("sklearn_version"),
                "params": model.get("params")}


def sklearn_hgb_available():
    """True when this environment can train/load the sklearn HGB backend."""
    return HistGradientBoostingBackend._sklearn_available()


# ---------------------------------------------------------------------------
# registry bootstrap (R27 families, R28 HGB, optional extension backends)
# ---------------------------------------------------------------------------
def _register_builtin_backends():
    for name in ("extra_trees", "random_forest", "ridge"):
        register(NumpyFamilyBackend(name))
    register(HistGradientBoostingBackend())


def _load_extension(module_path=None, *, update_status=True):
    """Best-effort import of an optional backend extension module."""
    path = (Path(module_path) if module_path is not None
            else Path(__file__).resolve().with_name(EXTENSION_MODULE + ".py"))
    mod_name = path.stem
    status_target = EXTENSION_STATUS if update_status else {}
    if not path.is_file():
        status_target.update({"module": mod_name, "loaded": False,
                              "reason": "absent"})
        return
    try:
        try:
            module = importlib.import_module(mod_name)
        except ImportError:
            sys.path.insert(0, str(path.parent))
            module = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001 - optional hook must never break the aux
        status_target.update({"module": mod_name, "loaded": False,
                              "reason": "import_failed",
                              "error": "%s: %s" % (type(exc).__name__, exc)})
        return
    hook = getattr(module, "register", None)
    if not callable(hook):
        status_target.update({"module": mod_name, "loaded": False,
                              "reason": "no_register_hook"})
        return
    try:
        result = hook(BACKENDS)
    except Exception as exc:  # noqa: BLE001 - extension hook must never break the aux
        status_target.update({"module": mod_name, "loaded": False,
                              "reason": "register_failed",
                              "error": "%s: %s" % (type(exc).__name__, exc)})
        return
    status_target.update({"module": mod_name, "loaded": True,
                          "reason": "registered", "hook_result": _jsonable(result)})


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return [str(item) for item in value] if isinstance(value, (list, tuple, set)) else str(value)


_register_builtin_backends()
_load_extension()
_load_extension(Path(__file__).resolve().with_name("r32_p4_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("r32_p5_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("r32_p6_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("r32_p7_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("r32_p8_c_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("r32_p9_c_families.py"), update_status=False)
_load_extension(Path(__file__).resolve().with_name("v50_families.py"), update_status=False)


# ---------------------------------------------------------------------------
# diagnostics / inventory
# ---------------------------------------------------------------------------
def inventory():
    """JSON-ready description of the registry (evidence for the declaration)."""
    return {backend.name: {"declaration_names": list(backend.declaration_names),
                           "model_files": list(backend.model_files),
                           "tasks": list(backend.tasks),
                           "records_params": bool(backend.records_params)}
            for backend in backends()}


def status():
    return {"backends": list(names()), "sklearn_hgb_available": sklearn_hgb_available(),
            "extension": dict(EXTENSION_STATUS)}
