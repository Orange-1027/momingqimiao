"""R28-B nested-family backend: wide MLP on a square-root RUL target.

Why this family
---------------
The R28-B diagnosis (``outputs/experiments/r28-b/DIAGNOSIS.md``) shows the B
full-length error is dominated by two effects on the frozen 1679-row union:

* 99% of the total MSE comes from the RUL bins (500,1000] and (1000,inf];
* the official 1x24 tanh MLP is under-fitted on the short/medium-life rows
  (FIT RMSE ~296 at its own data) and collapses to a near-constant ~240 on the
  long-life rows of ``Bearing3_4`` (bias -989, per-device Spearman -0.445).

A wide single-hidden-layer MLP trained with a square-root target and a properly
standardised input/target fit is dramatically better on the short/medium RUL
bands (the sqrt loss stops the 500-2500 RUL rows from dominating the gradient)
while keeping the long-life rows no worse.  Three members with consecutive
seeds are averaged to remove the optimizer's seed variance, which was measured
at -0.7%..-5.1% on the union for single seeds (all better than the R27 baseline
but too unstable to pre-register a single draw).

Deployability
-------------
Training uses scikit-learn (present in both the competition training and
prediction environments), but the saved payload contains *plain NumPy arrays*:

    scaler_mean (34,), scaler_scale (34,)
    w1 (M,34,H), b1 (M,H), w2 (M,H,1), b2 (M,1)
    target_mean (M,), target_scale (M,)

Prediction is a pure-NumPy tanh forward pass, so the formal predict worker needs
only NumPy (no sklearn/joblib version sensitivity).  One ``.npz`` payload +
the declaration JSON written by ``platform_sdk/r27_aux.py`` stays far below the
64-file / 64-MiB candidate-artifact cap.

Contract
--------
Registered through ``platform_sdk/aux_family.py``; it honours the frozen
``Backend`` protocol and never touches the main MLP, the blend selection or the
risk constraints.  ``train`` receives raw RUL targets (the aux layer's declared
target transform is the frozen R27 ``identity`` for B); the sqrt transform and
the target standardisation are internal to this backend.
"""
from pathlib import Path

import numpy as np

FORMAT = "zhixun.r28-bearing-mlp-family/1"
DECLARATION_NAME = "aux_r28_bearing.json"
MODEL_FILE = "aux_r28_bearing.npz"
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
TARGET_TRANSFORM = "sqrt"

#: Frozen architecture/pre-registered hyper-parameters (see PREREGISTRATION.md).
DEFAULT_PARAMS = {
    "hidden": 64,
    "members": 3,
    "max_iter": 300,
    "learning_rate_init": 0.001,
    "batch_size": 128,
    "validation_fraction": 0.1,
    "n_iter_no_change": 15,
}
PARAM_BOUNDS = {
    "hidden": (8, 128),
    "members": (1, 5),
    "max_iter": (50, 600),
    "batch_size": (16, 1024),
    "n_iter_no_change": (1, 100),
}


def _positive_float(name, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be numeric" % name)
    if not np.isfinite(number) or number <= 0:
        raise ValueError("%s must be finite and positive" % name)
    return number


class _Encoder:
    """Fit/predict standardisation for inputs and the sqrt target."""

    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)

    @classmethod
    def fit(cls, x, y):
        mean = np.mean(x, axis=0)
        scale = np.std(x, axis=0)
        scale[scale < 1e-12] = 1.0
        encoded = np.sqrt(np.maximum(np.asarray(y, dtype=np.float64), 0.0))
        return cls(mean, scale), float(encoded.mean()), max(float(encoded.std()), 1.0)

    def transform_x(self, x):
        matrix = np.asarray(x, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.scale):
            raise ValueError("feature count mismatch")
        return (matrix - self.mean) / self.scale


def _forward(arrays, x):
    """Pure-NumPy prediction: average the member MLPs in raw RUL scale."""
    matrix = (np.asarray(x, dtype=np.float64) - arrays["scaler_mean"]) / arrays["scaler_scale"]
    predictions = []
    for index in range(arrays["w1"].shape[0]):
        hidden = np.tanh(matrix @ arrays["w1"][index] + arrays["b1"][index])
        out = hidden @ arrays["w2"][index] + arrays["b2"][index]
        raw = out[:, 0] * arrays["target_scale"][index] + arrays["target_mean"][index]
        predictions.append(np.square(np.maximum(raw, 0.0)))
    return np.mean(predictions, axis=0)


class BearingMlpFamily:
    """Wide-tanh-MLP, sqrt-target, seed-averaged nested family for B (RUL)."""

    name = "mlp_sqrt_ens3"
    declaration_names = (DECLARATION_NAME,)
    model_files = (MODEL_FILE,)
    tasks = ("regression",)
    records_params = True

    # ------------------------------------------------------------------
    def default_params(self, task):
        if task != "regression":
            raise ValueError("B MLP aux family is regression-only")
        return dict(DEFAULT_PARAMS)

    def _resolve_params(self, params):
        resolved = dict(DEFAULT_PARAMS)
        for key, value in dict(params or {}).items():
            if key not in resolved:
                raise ValueError("unsupported B MLP family parameter: %r" % (key,))
            resolved[key] = value
        for key, (low, high) in PARAM_BOUNDS.items():
            try:
                resolved[key] = int(resolved[key])
            except (TypeError, ValueError):
                raise ValueError("%s must be an integer" % key)
            if not low <= resolved[key] <= high:
                raise ValueError("%s must be in [%d, %d]" % (key, low, high))
        for key in ("learning_rate_init",):
            resolved[key] = _positive_float(key, resolved[key])
        resolved["validation_fraction"] = float(resolved["validation_fraction"])
        if not 0.0 < resolved["validation_fraction"] < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")
        return resolved

    # ------------------------------------------------------------------
    def train(self, task, x, y_fit, seed, params):
        if task != "regression":
            raise ValueError("B MLP aux family is regression-only")
        from sklearn.neural_network import MLPRegressor

        settings = self._resolve_params(params)
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        if x.ndim != 2 or not len(x) or len(x) != len(y):
            raise ValueError("training matrix/target shape mismatch")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("training inputs must be finite")
        if np.any(y < 0):
            raise ValueError("RUL targets must be nonnegative")
        encoder, target_mean, target_scale = _Encoder.fit(x, y)
        encoded_x = encoder.transform_x(x)
        encoded_y = (np.sqrt(np.maximum(y, 0.0)) - target_mean) / target_scale
        base = int(seed)
        arrays = {"scaler_mean": encoder.mean, "scaler_scale": encoder.scale,
                  "target_mean": np.empty(settings["members"], dtype=np.float64),
                  "target_scale": np.empty(settings["members"], dtype=np.float64),
                  "w1": [], "b1": [], "w2": [], "b2": []}
        for index in range(settings["members"]):
            estimator = MLPRegressor(
                hidden_layer_sizes=(settings["hidden"],), activation="tanh",
                solver="adam", learning_rate_init=settings["learning_rate_init"],
                batch_size=settings["batch_size"], max_iter=settings["max_iter"],
                early_stopping=True,
                validation_fraction=settings["validation_fraction"],
                n_iter_no_change=settings["n_iter_no_change"],
                random_state=(base + index) & 0xFFFFFFFF)
            estimator.fit(encoded_x, encoded_y)
            arrays["w1"].append(np.asarray(estimator.coefs_[0], dtype=np.float64))
            arrays["b1"].append(np.asarray(estimator.intercepts_[0], dtype=np.float64))
            arrays["w2"].append(np.asarray(estimator.coefs_[1], dtype=np.float64))
            arrays["b2"].append(np.asarray(estimator.intercepts_[1], dtype=np.float64))
            arrays["target_mean"][index] = target_mean
            arrays["target_scale"][index] = target_scale
        saved = {key: (np.stack(value) if isinstance(value, list) else np.asarray(value))
                 for key, value in arrays.items()}
        model = {"format": FORMAT, "family": self.name, "task": task,
                 "feature_count": int(x.shape[1]), "params": settings,
                 "seed": base, "train_rows": int(len(y)),
                 "target_transform": TARGET_TRANSFORM, "arrays": saved}
        model["describe"] = self.describe(model)
        return model

    # ------------------------------------------------------------------
    def predict(self, model, x):
        arrays = model.get("arrays") if isinstance(model, dict) else None
        if not isinstance(arrays, dict):
            raise ValueError("invalid B MLP family payload")
        return _forward(arrays, x)

    def save(self, directory, model):
        import json

        directory = Path(directory)
        arrays = dict(model["arrays"])
        arrays["meta_json"] = np.array(json.dumps({
            "format": FORMAT, "family": self.name, "task": model["task"],
            "feature_count": int(model["feature_count"]),
            "params": model["params"], "seed": int(model["seed"]),
            "train_rows": int(model["train_rows"]),
            "target_transform": TARGET_TRANSFORM,
        }, sort_keys=True))
        path = directory / MODEL_FILE
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        if path.stat().st_size > MAX_PAYLOAD_BYTES:
            path.unlink()
            raise ValueError("B MLP family payload exceeds the cap")
        return [MODEL_FILE]

    def load(self, directory):
        directory = Path(directory)
        path = directory / MODEL_FILE
        if path.is_symlink() or not path.is_file():
            raise ValueError("B MLP family payload missing")
        if path.stat().st_size > MAX_PAYLOAD_BYTES:
            raise ValueError("B MLP family payload exceeds the cap")
        import io
        import json

        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(str(payload["meta_json"]))
            if meta.get("format") != FORMAT or meta.get("family") != self.name:
                raise ValueError("B MLP family payload format mismatch")
            arrays = {key: payload[key].copy() for key in payload.files if key != "meta_json"}
        model = {"format": FORMAT, "family": self.name, "task": meta["task"],
                 "feature_count": int(meta["feature_count"]), "params": meta["params"],
                 "seed": int(meta["seed"]), "train_rows": int(meta.get("train_rows", 0)),
                 "target_transform": TARGET_TRANSFORM, "arrays": arrays}
        self.describe(model)
        return model

    def describe(self, model):
        arrays = model.get("arrays") if isinstance(model, dict) else None
        if not isinstance(arrays, dict):
            raise ValueError("invalid B MLP family model")
        w1 = np.asarray(arrays["w1"])
        if w1.ndim != 3 or w1.shape[1] < 1 or w1.shape[2] < 1:
            raise ValueError("invalid B MLP weight shape")
        if int(w1.shape[1]) != int(model.get("feature_count", -1)):
            raise ValueError("B MLP feature count mismatch")
        if not np.all(np.isfinite(w1)):
            raise ValueError("non-finite B MLP weights")
        return {"family": self.name, "task": model.get("task"),
                "feature_count": int(model["feature_count"]),
                "members": int(w1.shape[0]), "hidden": int(w1.shape[2]),
                "target_transform": TARGET_TRANSFORM,
                "params": model.get("params")}


#: The single backend instance registered for this module.
BACKEND = BearingMlpFamily()


def register(backends):
    """Extension hook called by ``platform_sdk/aux_family.py`` at import."""
    import aux_family

    aux_family.register(BACKEND)
    return [BACKEND.name]
