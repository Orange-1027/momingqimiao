"""Independent gas six-class prediction entry (round eleven, task B).

Reads a self-contained ``checkpoint.npz``-convention artifact and emits one JSON
line per input row with the complete six-class probability vector and the
predicted class.  No ``zhixun_engine`` import is used: the artifact is loaded
with plain NumPy so the entry can run without the Harness source tree.

Artifact contract (``contest.cpu-mlp.v1`` + optional frozen prior calibration)
------------------------------------------------------------------------------
Required arrays (official layout, float64): ``w1`` (128,32), ``b1`` (32,),
``w2`` (32,6), ``b2`` (6,), ``mean`` (128,), ``scale`` (128,), ``metadata``
(0-d unicode JSON) plus the six ``adam_first_*`` / ``adam_second_*`` arrays.

Two equivalent ways to carry the frozen prior calibration (``prior_boost``):

1. a ``zxe_predict_calibration`` key inside the official ``metadata`` JSON
   (this is what round eleven ships; official ``Model.load`` still accepts the
   artifact because official validation ignores unknown metadata keys), or
2. a separate 0-d unicode array named ``zxe_predict_calibration`` in the npz,
   or
3. a companion JSON file passed with ``--calibration``.

Calibration record schema (v1)::

    {"schema": "zxe-prior-boost/1.0",
     "kind": "prior_boost",
     "tau": 0.3,
     "per_class_tau": {"4": 0.15},
     "extra_boost": {"6": 1.5},
     "fit_prior": [6 floats],
     "boost": [6 positive floats],
     "causal_note": "prior 仅来自本候选拟合池的已获准历史标签"}

``boost`` is authoritative.  When it is absent but ``fit_prior`` is present the
vector is recomputed exactly as the Harness does:
``boost[c] = prior[c] ** (-tau_c)`` with per-class tau overrides and
``extra_boost[c]`` multipliers.

Prediction semantics (bit-for-bit equivalent to the Harness path)
-----------------------------------------------------------------
1. ``z = clip((x - mean) / scale, -10, 10)``
2. ``h = tanh(z @ w1 + b1)``
3. ``logits = h @ w2 + b2``; ``p = softmax(logits)`` (official ``Model.predict``)
4. if calibrated: ``q = softmax(log(p) + log(boost))``
5. ``label = argmax(q) + 1`` (class order Ethanol..Toluene, labels 1..6)

Input JSONL
-----------
One JSON object per line.  Accepted shapes::

    {"sample_id": "gas.batch4#row00001", "features": [128 floats]}
    {"id": "gas_b04_000002", "inputs": {"features": [128 floats]}}
    {"features": [128 floats]}

``sample_id``/``id`` is optional and is echoed back when present.

Output JSONL (one line per input row, keys sorted, no NaN)::

    {"checkpoint_sha256": "...",
     "label": 4,
     "label_name": "Acetaldehyde",
     "probabilities": [6 floats],
     "probabilities_sum": 1.0,
     "row": 0,
     "sample_id": "gas.batch4#row00001",
     "schema": "zxe-gas-predict/1.0"}

Usage::

    python scripts/round11_gas_predict.py \
        --checkpoint BUNDLE.npz --input INPUT.jsonl --output OUTPUT.jsonl

Exit codes: 0 success, 2 validation/usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

# Match the official worker's single-threaded BLAS configuration before NumPy
# is imported so independent predictions line up with the sealed Harness path.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import hashlib  # noqa: E402

import numpy as np  # noqa: E402

SCHEMA = "zxe-gas-predict/1.0"
FORMAT = "contest.cpu-mlp.v1"
CLASS_NAMES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
LABELS = (1, 2, 3, 4, 5, 6)
FEATURE_COUNT = 128
PARAMETERS = ("w1", "b1", "w2", "b2")
ADAM_PARAMETERS = tuple(
    "adam_{}_{}".format(order, name)
    for order in ("first", "second")
    for name in PARAMETERS)
REQUIRED_ARRAYS = (*PARAMETERS, "mean", "scale", "metadata", *ADAM_PARAMETERS)
BOOST_KEY = "zxe_predict_calibration"


class PredictError(ValueError):
    """Artifact/input contract violation (exit code 2)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_zip_names(path: Path):
    with zipfile.ZipFile(path) as archive:
        return [entry.filename for entry in archive.infolist()]


def load_artifact(path: Path):
    """Load the official-format prediction artifact and its calibration."""
    path = Path(path)
    if not path.is_file():
        raise PredictError("checkpoint artifact not found: {}".format(path))
    names = _load_zip_names(path)
    try:
        with np.load(path, allow_pickle=False) as arrays:
            missing = [name for name in REQUIRED_ARRAYS
                       if name + ".npy" not in names]
            if missing:
                raise PredictError(
                    "artifact is not a contest.cpu-mlp.v1 checkpoint; missing "
                    "arrays: {}".format(missing))
            data = {name: arrays[name] for name in REQUIRED_ARRAYS}
            extra_calibration = None
            if BOOST_KEY + ".npy" in names:
                extra_calibration = json.loads(str(arrays[BOOST_KEY]))
    except PredictError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PredictError("cannot read artifact {}: {}".format(path, exc)) from exc

    metadata = data["metadata"]
    if metadata.ndim != 0 or metadata.dtype.kind != "U":
        raise PredictError("artifact metadata is not a JSON string")
    try:
        meta = json.loads(str(metadata))
    except json.JSONDecodeError as exc:
        raise PredictError("artifact metadata is not valid JSON: {}".format(exc)) from exc
    if meta.get("format") != FORMAT:
        raise PredictError("artifact format {!r} != {!r}".format(meta.get("format"), FORMAT))
    if meta.get("task") != "classification":
        raise PredictError("artifact task {!r} is not classification".format(meta.get("task")))
    if list(meta.get("paths") or []) and len(meta["paths"]) != FEATURE_COUNT:
        raise PredictError("artifact feature schema is not 128-wide")
    if len(meta.get("classes") or []) != len(LABELS):
        raise PredictError("artifact classes are not the six gas classes")

    shapes = {"w1": (FEATURE_COUNT, 32), "b1": (32,), "w2": (32, 6), "b2": (6,),
              "mean": (FEATURE_COUNT,), "scale": (FEATURE_COUNT,)}
    arrays = {}
    for name in PARAMETERS:
        array = np.asarray(data[name], dtype=np.float64)
        if array.shape != shapes[name]:
            raise PredictError(
                "artifact array {} shape {} != {}".format(name, array.shape, shapes[name]))
        if not np.all(np.isfinite(array)):
            raise PredictError("artifact array {} is not finite".format(name))
        arrays[name] = array
    for name in ("mean", "scale"):
        array = np.asarray(data[name], dtype=np.float64)
        if array.shape != shapes[name] or not np.all(np.isfinite(array)):
            raise PredictError("artifact normalization array {} invalid".format(name))
        arrays[name] = array
    if np.any(arrays["scale"] <= 0):
        raise PredictError("artifact scale must be positive")
    if any(np.any(np.asarray(data[name]) < 0) for name in ADAM_PARAMETERS if name.startswith("adam_second_")):
        raise PredictError("artifact Adam second moments must be non-negative")

    calibration = extra_calibration
    if calibration is None:
        calibration = meta.get(BOOST_KEY)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "meta": meta,
        "arrays": arrays,
        "calibration": calibration,
    }


def _boost_from_record(calibration) -> np.ndarray:
    """Resolve the frozen per-class boost vector from a calibration record."""
    if calibration is None:
        return np.ones(len(LABELS), dtype=np.float64)
    if isinstance(calibration, str):
        calibration = json.loads(calibration)
    if not isinstance(calibration, dict):
        raise PredictError("calibration record must be a JSON object")
    if calibration.get("kind") != "prior_boost":
        raise PredictError("unsupported calibration kind {!r}".format(calibration.get("kind")))
    boost = calibration.get("boost")
    if boost is None:
        prior = calibration.get("fit_prior")
        if prior is None:
            raise PredictError("calibration record has neither boost nor fit_prior")
        tau = float(calibration.get("tau", 1.0))
        per_class_tau = {int(key): float(value)
                         for key, value in (calibration.get("per_class_tau") or {}).items()}
        extra_boost = {int(key): float(value)
                       for key, value in (calibration.get("extra_boost") or {}).items()}
        boost = []
        for index, value in enumerate(prior):
            exponent = per_class_tau.get(index + 1, tau)
            boost.append(float(np.power(max(float(value), 1e-12), -exponent)))
        for key, value in extra_boost.items():
            boost[key - 1] *= value
    vector = np.asarray(boost, dtype=np.float64)
    if vector.shape != (len(LABELS),):
        raise PredictError("calibration boost vector must have six entries")
    if not np.all(np.isfinite(vector)) or np.any(vector <= 0):
        raise PredictError("calibration boost vector must be finite and positive")
    return vector


def predict_matrix(artifact, features: np.ndarray) -> np.ndarray:
    """Official forward pass followed by the frozen prior-boost calibration."""
    arrays = artifact["arrays"]
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise PredictError(
            "features must be a 2-D matrix with {} columns, got {}".format(
                FEATURE_COUNT, matrix.shape))
    if not np.all(np.isfinite(matrix)):
        raise PredictError("features contain non-finite values")
    hidden = np.tanh(
        np.clip((matrix - arrays["mean"]) / arrays["scale"], -10.0, 10.0)
        @ arrays["w1"] + arrays["b1"])
    logits = hidden @ arrays["w2"] + arrays["b2"]
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    calibration = artifact["calibration"]
    if calibration is not None:
        boost = _boost_from_record(calibration)
        logp = np.log(np.maximum(probabilities, 1e-300)) + np.log(boost)[None, :]
        logp -= logp.max(axis=1, keepdims=True)
        calibrated = np.exp(logp)
        probabilities = calibrated / calibrated.sum(axis=1, keepdims=True)
    return probabilities


def read_input_rows(path: Path):
    path = Path(path)
    if not path.is_file():
        raise PredictError("input JSONL not found: {}".format(path))
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise PredictError("input line {} is not JSON: {}".format(number, exc)) from exc
            if not isinstance(payload, dict):
                raise PredictError("input line {} must be a JSON object".format(number))
            features = payload.get("features")
            inputs = payload.get("inputs")
            if features is None and isinstance(inputs, dict):
                features = inputs.get("features")
            if features is None:
                raise PredictError("input line {} has no features".format(number))
            sample_id = payload.get("sample_id")
            if sample_id is None:
                sample_id = payload.get("id")
            rows.append({"row": len(rows), "sample_id": sample_id,
                         "features": features, "line": number})
    if not rows:
        raise PredictError("input JSONL is empty: {}".format(path))
    return rows


def write_output(path, artifact, rows, probabilities) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def emit(handle):
        for row, vector in zip(rows, probabilities, strict=True):
            record = {
                "schema": SCHEMA,
                "row": row["row"],
                "label": int(np.argmax(vector)) + 1,
                "label_name": CLASS_NAMES[int(np.argmax(vector))],
                "probabilities": [float(value) for value in vector],
                "probabilities_sum": float(vector.sum()),
                "checkpoint_sha256": artifact["sha256"],
                "calibration_applied": artifact["calibration"] is not None,
            }
            if row["sample_id"] is not None:
                record["sample_id"] = str(row["sample_id"])
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False))
            handle.write("\n")

    if str(path) == "-":
        emit(sys.stdout)
    else:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            emit(handle)
    return str(path)


def run(checkpoint, input_path, output_path, calibration_path=None) -> dict:
    artifact = load_artifact(Path(checkpoint))
    if calibration_path is not None:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        artifact["calibration"] = calibration
    rows = read_input_rows(Path(input_path))
    features = np.asarray([row["features"] for row in rows], dtype=np.float64)
    probabilities = predict_matrix(artifact, features)
    written = write_output(output_path, artifact, rows, probabilities)
    return {
        "schema": "zxe-gas-predict-report/1.0",
        "checkpoint": artifact["path"],
        "checkpoint_sha256": artifact["sha256"],
        "checkpoint_bytes": artifact["bytes"],
        "calibration_applied": artifact["calibration"] is not None,
        "calibration": artifact["calibration"],
        "input": str(Path(input_path)),
        "output": written,
        "n_rows": len(rows),
        "output_sha256": sha256_file(Path(written)) if written != "-" else None,
        "mean_sum": float(probabilities.sum(axis=1).mean()),
        "labels": [int(value) + 1 for value in probabilities.argmax(axis=1)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="contest.cpu-mlp.v1 npz artifact (optionally carrying "
                             "zxe_predict_calibration in metadata)")
    parser.add_argument("--input", required=True,
                        help="input JSONL; each line carries features[128]")
    parser.add_argument("--output", default=None,
                        help="output JSONL path; omit to write to stdout")
    parser.add_argument("--calibration", default=None,
                        help="optional companion calibration JSON overriding the "
                             "artifact-embedded record")
    parser.add_argument("--report", default=None,
                        help="optional JSON report path (artifact/input/output digests)")
    args = parser.parse_args()
    try:
        report = run(args.checkpoint, args.input, args.output, args.calibration)
    except PredictError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2
    except OSError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    summary = {key: report[key] for key in
               ("checkpoint_sha256", "calibration_applied", "n_rows",
                "output", "output_sha256", "mean_sum")}
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
