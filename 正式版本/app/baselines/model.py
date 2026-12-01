"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
# Frozen prediction-time calibration carried inside the checkpoint metadata.
# Legacy official checkpoints have no such key and are unchanged byte for byte.
CALIBRATION_FORMAT = "contest.prior-boost.v1"
CALIBRATION_KIND = "prior_boost"
# R18: regression prediction-time affine calibration (scale/offset), fitted only
# on the current round's authorised FIT pool and carried inside the checkpoint so
# the formal predict entry, local metrics and every reload share one definition.
REGRESSION_CALIBRATION_FORMAT = "contest.affine-calib.v1"
REGRESSION_CALIBRATION_KIND = "affine"


def _finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def _validate_regression_calibration(calibration):
    """Affine regression calibration fitted on the current FIT pool only."""
    if calibration.get("format") != REGRESSION_CALIBRATION_FORMAT:
        raise ValueError("unsupported checkpoint calibration format")
    if calibration.get("kind") != REGRESSION_CALIBRATION_KIND:
        raise ValueError("unsupported checkpoint calibration kind")
    scale = calibration.get("scale")
    offset = calibration.get("offset", 0.0)
    if not _finite_number(scale) or scale <= 0:
        raise ValueError("checkpoint calibration scale must be finite and positive")
    if not _finite_number(offset):
        raise ValueError("checkpoint calibration offset must be finite")
    fit = calibration.get("fit")
    if fit is not None:
        if not isinstance(fit, dict):
            raise ValueError("checkpoint calibration fit block must be an object")
        rows = fit.get("rows")
        if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0):
            raise ValueError("checkpoint calibration fit rows invalid")
        ids = fit.get("fit_ids_sha256")
        if ids is not None and (not isinstance(ids, str) or not ids):
            raise ValueError("checkpoint calibration fit_ids_sha256 invalid")
        source = fit.get("source")
        if source is not None and not isinstance(source, str):
            raise ValueError("checkpoint calibration fit source invalid")
    note = calibration.get("causal_note")
    if note is not None and not isinstance(note, str):
        raise ValueError("checkpoint calibration causal_note must be a string")


def validate_calibration(metadata, classes):
    """Reject malformed prediction-time calibration instead of guessing.

    The migration keeps the calibration inside the checkpoint so the formal
    ``predict`` entry, the local metrics and every reload use one definition.
    Regression checkpoints (R18) carry an affine scale/offset calibrated on the
    current round's authorised FIT pool instead of a class prior boost.
    """
    calibration = metadata.get("predict_calibration")
    if calibration is None:
        return
    if not isinstance(calibration, dict):
        raise ValueError("checkpoint calibration must be an object")
    if metadata.get("task") == "regression":
        _validate_regression_calibration(calibration)
        return
    if calibration.get("format") != CALIBRATION_FORMAT:
        raise ValueError("unsupported checkpoint calibration format")
    if calibration.get("kind") != CALIBRATION_KIND:
        raise ValueError("unsupported checkpoint calibration kind")
    boost = calibration.get("boost")
    if not isinstance(boost, list) or len(boost) != len(classes):
        raise ValueError("checkpoint calibration boost dimension mismatch")
    if any(not _finite_number(value) or value <= 0 for value in boost):
        raise ValueError("checkpoint calibration boost must be finite and positive")
    tau = calibration.get("tau")
    if tau is not None and (not _finite_number(tau) or tau < 0):
        raise ValueError("checkpoint calibration tau must be a finite non-negative number")
    for key in ("per_class_tau", "extra_boost"):
        value = calibration.get(key)
        if value is not None and not isinstance(value, dict):
            raise ValueError("checkpoint calibration %s must be an object" % key)
        for item_key, item_value in (value or {}).items():
            if not isinstance(item_key, str) or not item_key.isdigit():
                raise ValueError("checkpoint calibration %s keys must be class numbers" % key)
            if not _finite_number(item_value):
                raise ValueError("checkpoint calibration %s values must be finite" % key)
    prior = calibration.get("fit_prior")
    if prior is not None:
        if not isinstance(prior, list) or len(prior) != len(classes):
            raise ValueError("checkpoint calibration fit_prior dimension mismatch")
        if any(not _finite_number(value) or value < 0 for value in prior):
            raise ValueError("checkpoint calibration fit_prior must be finite and non-negative")
    note = calibration.get("causal_note")
    if note is not None and not isinstance(note, str):
        raise ValueError("checkpoint calibration causal_note must be a string")


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        input_size, hidden = len(m["paths"]), m["hidden"]
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")
        validate_calibration(m, classes)

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, *, overestimate_weight=1.0):
        if not _finite_number(overestimate_weight) or not 1 <= overestimate_weight <= 4:
            raise ValueError("overestimate weight must be between 1 and 4")
        if overestimate_weight != 1 and self.meta["task"] != "regression":
            raise ValueError("overestimate weight is regression-only")
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    if overestimate_weight != 1:
                        weights = np.where(error > 0, overestimate_weight, 1.0)
                        loss_sum += float(np.sum(weights * error ** 2))
                        error = weights * error
                    else:
                        loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            result = result / result.sum(axis=1, keepdims=True)
            calibration = self.meta.get("predict_calibration")
            if calibration is not None:
                # Same multiplicative prior-boost definition as the research
                # predictor: p'_c = p_c b_c / sum_j p_j b_j, evaluated in log
                # space for numerical parity.
                boost = np.asarray(calibration["boost"], dtype=np.float64)
                calibrated = np.log(np.maximum(result, 1e-300)) + np.log(boost)[None, :]
                calibrated -= calibrated.max(axis=1, keepdims=True)
                result = np.exp(calibrated)
                result = result / result.sum(axis=1, keepdims=True)
            return result
        values = logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
        calibration = self.meta.get("predict_calibration")
        if calibration is not None:
            # R18 affine calibration: applied after the target-scale inverse
            # transform so ``scale`` is expressed in task units (minutes/cycles).
            values = values * float(calibration["scale"]) + float(calibration.get("offset", 0.0))
        return np.maximum(0, values)

    def fit_recipe(self, x, y, epochs, *, class_weights=None, label_smoothing=0.0):
        """R6-migrated weighted continuation; the legacy ``fit`` is untouched.

        Byte-faithful port of the research full-layer weighted fit
        (``mlp_head_strategy.fit_full_layer_weighted``): same epoch-indexed
        shuffle, same Adam state accumulation, gradient clip 5.0, frozen
        mean/scale, weighted loss with optional label smoothing.  Only the loss
        term changes; the official MLP structure and optimizer contract stay.
        """
        if self.meta["task"] != "classification":
            raise ValueError("recipe training is only defined for classification")
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError("label_smoothing must be in [0,1)")
        classes = len(self.meta["classes"])
        weight_vector = None
        if class_weights is not None:
            weight_vector = np.asarray([float(v) for v in class_weights], dtype=np.float64)
            if weight_vector.shape != (classes,) or not np.all(np.isfinite(weight_vector)) or np.any(weight_vector <= 0):
                raise ValueError("class weight vector is invalid")
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if np.any(y < 0) or np.any(y >= classes):
            raise ValueError("unknown class")
        target_index = y.astype(np.int64)
        before = {"steps": int(self.meta["steps"]), "epochs": int(self.meta["epochs"])}
        epoch_losses = []
        for _ in range(epochs):
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            weight_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target_index[indices]
                hidden, logits = self.forward(batch)
                logits = logits - logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                onehot = np.zeros_like(probabilities)
                onehot[np.arange(len(indices)), expected] = 1.0
                sample_weights = (weight_vector[expected] if weight_vector is not None
                                  else np.ones(len(indices)))
                if float(label_smoothing) > 0:
                    target = onehot * (1.0 - float(label_smoothing)) + (float(label_smoothing) / classes)
                    loss_sum -= float(np.sum(sample_weights * np.log(np.maximum(
                        probabilities[np.arange(len(indices)), expected], 1e-300))))
                    weight_sum += float(sample_weights.sum())
                    delta = (probabilities - target) / len(indices)
                else:
                    loss_sum -= float(np.sum(sample_weights * np.log(np.maximum(
                        probabilities[np.arange(len(indices)), expected], 1e-300))))
                    weight_sum += float(sample_weights.sum())
                    delta = (probabilities - onehot) / len(indices)
                if weight_vector is not None:
                    delta = delta * sample_weights[:, None] / max(float(sample_weights.mean()), 1e-12)
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                beta1, beta2, epsilon = 0.9, 0.999, 1e-8
                for name, gradient in gradients.items():
                    gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = beta1 * self.first[name] + (1 - beta1) * gradient
                    self.second[name] = beta2 * self.second[name] + (1 - beta2) * gradient ** 2
                    first = self.first[name] / (1 - beta1 ** self.meta["steps"])
                    second = self.second[name] / (1 - beta2 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + epsilon)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / max(weight_sum, 1e-12))
        self.validate()
        return {"epoch_losses": epoch_losses,
                "steps_before": before["steps"], "steps_after": int(self.meta["steps"]),
                "epochs_before": before["epochs"], "epochs_after": int(self.meta["epochs"]),
                "class_weights": ([float(v) for v in weight_vector]
                                  if weight_vector is not None else None),
                "label_smoothing": float(label_smoothing)}

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
