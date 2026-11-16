"""轴承第四轮（round4 / task-3）stream 扩展：预注册 custom trainer / predictor / gate。

本模块是 ``src/zhixun_engine/tasks/regression_stream_driver.py``（Lead 所有）中三个通用
hook 的任务实现；不修改共享 driver / harness / live_stages。仅在 r4 配置显式引用时生效，
旧配置/其他任务零行为变化：

1. ``train_candidate(driver, *, base, fit_samples, preset, out_dir, candidate_id,
   round_index)``：当 preset 带 ``custom_trainer_module`` 且模块有该函数时由 driver 调用。
   本模块按 ``preset["custom_family"]`` 分派：
   - ``head_only``：只训练输出层 w2/b2（冻结 24 隐单元），产出官方格式 checkpoint；
   - ``affine_scale``：拟合标量 a 校正官方预测（a 吸收进 target_scale/target_mean 的
     等价 metadata 制品或独立校准制品），产出校准 JSON（预测时走 custom predictor）；
   - ``ridge_residual``：34 维官方特征 Ridge 拟合官方预测残差，产出校准 JSON；
   - 其他/缺省：返回 None → driver 走官方 worker 全层续训（零行为变化）。
2. ``predict(driver, *, model, features, sample_ids, scratch_dir)``：当候选 ``meta`` 带
   ``custom_predictor_module`` 时由 driver 调用；先取 ``driver._official_predict`` 的
   官方 MLP 输出，再应用校准。
3. ``gate(driver, *, candidate, incumbent, static, support, gate_rule)``：替代证据门控。
   当 ``gate_rule.substitute_evidence.enabled`` 时：本事件支持数不足/指标不可判 → 返回
   None（交默认逻辑记 DEFER，保持“本事件可判”证据链）；实质退化 → REJECT；前向守卫通过
   且预注册整根 LOO 证据校验通过（报告 sha + 逐设备方向/阈值）→ 返回
   ``PASS_SUBSTITUTE_LOO``。返回 None 时行为与旧默认门控完全一致。

证据口径：本模块不训练官方模型、不读原始 CSV、不读取锁定轴承；所有阈值/路径来自
运行前冻结的 r4 配置；LOO 报告由 ``scripts/run_bearing_loo_r4.py`` 产出并先落 sha。
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

CUSTOM_MODULE = "zhixun_engine.tasks.bearing.round4"
ARTIFACT_SCHEMA = "zxe-bearing-round4-calibration/1.0"
CUSTOM_FAMILIES = (
    "head_only",
    "affine_scale",
    "ridge_residual",
    "condition_affine",
    "segmented_affine",
)
PREDICTOR_KINDS = (
    "affine_scale",
    "ridge_residual",
    "condition_affine",
    "segmented_affine",
)
CALIBRATION_META_KEY = "round4_calibration"
CALIBRATION_KIND_KEY = "round4_predictor"


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_hex(digest: Any) -> str:
    """把 ``sha256:<hex>`` 或裸 hex 归一为裸 hex。"""

    text = str(digest or "")
    return text.split(":", 1)[1] if text.startswith("sha256:") else text


def _write_json(path: Any, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Any) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _packaged_model_class(driver: Any):
    baseline_dir = str(driver.facts()["verified"].baseline_dir)
    if baseline_dir not in sys.path:
        sys.path.insert(0, baseline_dir)
    from baselines.model import Model  # type: ignore

    return Model


def _official_checkpoint_of(driver: Any, model: Any) -> Dict[str, Any]:
    """把当前 base 制品解析成官方 MLP checkpoint 引用（含 steps/epochs）。"""

    path = Path(str(model.artifact_path))
    sha = _sha_hex(model.sha256)
    steps = int((model.meta or {}).get("steps") or 0)
    epochs = int((model.meta or {}).get("epochs") or 0)
    if path.suffix == ".npz":
        if steps <= 0 or epochs <= 0:
            facts = driver.facts()
            steps = int(facts["steps"])
            epochs = int(facts["epochs"])
        return {
            "checkpoint_path": str(path),
            "sha256": sha,
            "steps": steps,
            "epochs": epochs,
            "kind": "official_checkpoint",
        }
    artifact = _read_json(path)
    base = dict(artifact.get("base") or {})
    if not base:
        raise RuntimeError(
            "cannot resolve official checkpoint from custom artifact {}".format(path)
        )
    return {
        "checkpoint_path": str(base["checkpoint_path"]),
        "sha256": _sha_hex(base["sha256"]),
        "steps": int(base.get("steps") or steps or driver.facts()["steps"]),
        "epochs": int(base.get("epochs") or epochs or driver.facts()["epochs"]),
        "kind": "resolved_from_custom_artifact",
    }


def _base_arm_for_official(driver: Any, resolved: Mapping[str, Any]):
    from zhixun_engine.harness.live_stream import ArmModel

    return ArmModel(
        arm_id="round4-base-official",
        artifact_path=str(resolved["checkpoint_path"]),
        sha256=str(resolved["sha256"]),
        digests={"checkpoint_sha256": str(resolved["sha256"])},
        meta={
            "steps": int(resolved["steps"]),
            "epochs": int(resolved["epochs"]),
            "kind": "official_base_for_round4_custom_predictor",
        },
    )


def _official_values(
    driver: Any,
    resolved: Mapping[str, Any],
    *,
    features: Sequence[Sequence[float]],
    sample_ids: Sequence[str],
    scratch_dir: Any,
) -> List[float]:
    base = _base_arm_for_official(driver, resolved)
    prediction = driver._official_predict(
        model=base,
        features=features,
        sample_ids=sample_ids,
        scratch_dir=scratch_dir,
    )
    return [float(value) for value in prediction.values]


# ---------------------------------------------------------------------------
# 候选算法（与 scripts/run_bearing_loo_r4.py 的预注册实现一致）
# ---------------------------------------------------------------------------


def fit_head_only(
    Model: Any,
    *,
    parent_checkpoint: Path,
    features: np.ndarray,
    truths: np.ndarray,
    epochs: int,
    learning_rate: float,
    output: Path,
) -> Dict[str, Any]:
    """只训练输出层 w2/b2（冻结 w1/b1），保留官方 Adam/裁剪/标准化语义。"""

    model = Model.load(parent_checkpoint)
    x = model.normalized(np.asarray(features, dtype=np.float64))
    target = (
        np.asarray(truths, dtype=np.float64) - model.meta["target_mean"]
    ) / model.meta["target_scale"]
    model.meta["learning_rate"] = float(learning_rate)
    batch_size = int(model.meta["batch_size"])
    losses: List[float] = []
    for _ in range(int(epochs)):
        rng = np.random.default_rng(
            np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]])
        )
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch, expected = x[indices], target[indices]
            hidden, logits = model.forward(batch)
            error = logits[:, 0] - expected
            loss_sum += float(np.sum(error ** 2))
            delta = (2 * error / len(indices))[:, None]
            grad_w2 = hidden.T @ delta
            grad_b2 = delta.sum(axis=0)
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            grad_w1 = batch.T @ hidden_delta
            grad_b1 = hidden_delta.sum(axis=0)
            norm = math.sqrt(
                sum(
                    float(np.sum(gradient * gradient))
                    for gradient in (grad_w1, grad_b1, grad_w2, grad_b2)
                )
            )
            model.meta["steps"] += 1
            for name, gradient in (("w2", grad_w2), ("b2", grad_b2)):
                gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = 0.9 * model.first[name] + 0.1 * gradient
                model.second[name] = 0.999 * model.second[name] + 0.001 * (
                    gradient ** 2
                )
                first = model.first[name] / (1 - 0.9 ** model.meta["steps"])
                second = model.second[name] / (1 - 0.999 ** model.meta["steps"])
                model.params[name] = model.params[name] - model.meta[
                    "learning_rate"
                ] * (first / (np.sqrt(second) + 1e-8))
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(x))
    model.validate()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return {
        "checkpoint": str(output),
        "checkpoint_sha256": _sha256_file(output),
        "final_steps": int(model.meta["steps"]),
        "final_epochs": int(model.meta["epochs"]),
        "losses": losses,
        "train_rows": int(len(x)),
    }


def fit_affine_scale(predictions: Sequence[float], truths: Sequence[float]) -> float:
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
    denominator = float(np.sum(predicted * predicted))
    scale = float(np.sum(predicted * expected) / denominator) if denominator > 0 else 1.0
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0
    return scale


def fit_ridge_residual(
    *,
    features: np.ndarray,
    predictions: Sequence[float],
    truths: Sequence[float],
    alpha: float,
) -> Dict[str, Any]:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    residual = np.asarray(truths, dtype=np.float64) - np.asarray(
        predictions, dtype=np.float64
    )
    scaler = StandardScaler().fit(np.asarray(features, dtype=np.float64))
    ridge = Ridge(alpha=float(alpha)).fit(scaler.transform(features), residual)
    return {
        "coefficients": [float(value) for value in ridge.coef_.tolist()],
        "intercept": float(ridge.intercept_),
        "scaler_mean": [float(value) for value in scaler.mean_.tolist()],
        "scaler_scale": [float(value) for value in scaler.scale_.tolist()],
        "alpha": float(alpha),
        "fit_rows": int(len(residual)),
    }


def _build_scaled_checkpoint(
    driver: Any,
    *,
    resolved: Mapping[str, Any],
    scale: float,
    output: Any,
) -> Dict[str, Any]:
    """Copy the official checkpoint and absorb ``scale`` into its output scaling.

    Official regression prediction is ``max(0, logit * target_scale + target_mean)``;
    for ``scale > 0`` multiplying both target_scale and target_mean by ``scale`` makes
    the loaded model predict ``scale * original_prediction`` exactly, while the artifact
    stays a valid official-format checkpoint (no wrapper needed at inference time).
    """

    Model = _packaged_model_class(driver)
    model = Model.load(Path(str(resolved["checkpoint_path"])))
    model.meta["target_scale"] = float(model.meta["target_scale"]) * float(scale)
    model.meta["target_mean"] = float(model.meta["target_mean"]) * float(scale)
    model.validate()
    output = Path(str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return {
        "checkpoint": output,
        "checkpoint_sha256": _sha256_file(output),
        "affine_scale": float(scale),
    }


# -- condition-aware / segmented output calibration (round4b) ----------------


def _softmax_rows(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def fit_condition_affine(
    *,
    features: np.ndarray,
    predictions: Sequence[float],
    truths: Sequence[float],
    unit_conditions: Sequence[str],
) -> Dict[str, Any]:
    """Fit per-condition output scales, a condition classifier and an OOD identity rule."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
    matrix = np.asarray(features, dtype=np.float64)
    labels = np.asarray([str(item) for item in unit_conditions], dtype=object)
    conditions = sorted(set(labels.tolist()))
    if not conditions:
        raise ValueError("condition_affine requires at least one condition in the fit pool")
    a_by_condition: Dict[str, float] = {}
    for condition in conditions:
        mask = labels == condition
        a_by_condition[condition] = fit_affine_scale(
            predicted[mask], expected[mask]
        )
    scaler = StandardScaler().fit(matrix)
    standardized = scaler.transform(matrix)
    if len(conditions) == 1:
        classifier = {"classes": conditions, "coef": [], "intercept": [0.0]}
        assignment = np.zeros(len(labels), dtype=np.int64)
    else:
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=42).fit(
            standardized, labels
        )
        classifier = {
            "classes": [str(item) for item in clf.classes_],
            "coef": [
                [float(value) for value in row] for row in np.atleast_2d(clf.coef_)
            ],
            "intercept": [
                float(value) for value in np.atleast_1d(clf.intercept_)
            ],
        }
        assignment = np.asarray(
            [classifier["classes"].index(value) for value in labels.tolist()]
        )
    centroids: Dict[str, Dict[str, Any]] = {}
    for index, condition in enumerate(classifier["classes"]):
        mask = assignment == index
        if not np.any(mask):
            continue
        centroid = standardized[mask].mean(axis=0)
        distances = np.linalg.norm(standardized[mask] - centroid, axis=1)
        centroids[condition] = {
            "centroid": [float(value) for value in centroid.tolist()],
            "distance_threshold": float(np.max(distances)) * 1.10 + 1e-9,
            "n_fit_samples": int(np.sum(mask)),
        }
    return {
        "kind": "condition_affine",
        "conditions": conditions,
        "a_by_condition": a_by_condition,
        "classifier": classifier,
        "scaler_mean": [float(value) for value in scaler.mean_.tolist()],
        "scaler_scale": [float(value) for value in scaler.scale_.tolist()],
        "centroids": centroids,
        "fallback_scale": 1.0,
        "fit_rows": int(len(labels)),
    }


def _classifier_scores(
    params: Mapping[str, Any], standardized: np.ndarray
) -> np.ndarray:
    classifier = dict(params["classifier"])
    classes = list(classifier["classes"])
    coef = np.asarray(classifier["coef"], dtype=np.float64)
    intercept = np.asarray(classifier["intercept"], dtype=np.float64)
    if len(classes) == 1:
        return np.zeros((len(standardized), 1))
    if coef.shape[0] == 1:  # binary logistic regression
        decision = (standardized @ coef[0] + intercept[0])[:, None]
        return np.hstack([-decision, decision])
    return standardized @ coef.T + intercept[None, :]


def apply_condition_affine(
    params: Mapping[str, Any],
    *,
    features: np.ndarray,
    predictions: Sequence[float],
) -> List[float]:
    matrix = np.asarray(features, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    mean = np.asarray(params["scaler_mean"], dtype=np.float64)
    scale = np.asarray(params["scaler_scale"], dtype=np.float64)
    standardized = (matrix - mean) / scale
    classes = list(dict(params["classifier"])["classes"])
    if len(classes) == 1:
        return [float(value) for value in predicted.tolist()]
    scores = _classifier_scores(params, standardized)
    probabilities = _softmax_rows(scores)
    indexes = np.argmax(probabilities, axis=1)
    centroids = dict(params.get("centroids") or {})
    a_by_condition = dict(params["a_by_condition"])
    fallback = float(params.get("fallback_scale", 1.0))
    values: List[float] = []
    for position, index in enumerate(indexes.tolist()):
        condition = classes[index]
        centroid = dict(centroids.get(condition) or {})
        centre = np.asarray(centroid.get("centroid") or [], dtype=np.float64)
        threshold = centroid.get("distance_threshold")
        apply_scale = float(a_by_condition.get(condition, fallback))
        if centre.size and threshold is not None:
            distance = float(np.linalg.norm(standardized[position] - centre))
            if distance > float(threshold):
                apply_scale = fallback  # out-of-distribution -> keep official output
        values.append(apply_scale * float(predicted[position]))
    return values


def fit_segmented_affine(
    *,
    predictions: Sequence[float],
    truths: Sequence[float],
    segments: int = 2,
) -> Dict[str, Any]:
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
    if segments != 2:
        raise ValueError("segmented_affine supports segments=2")
    threshold = float(np.median(predicted))
    low_mask = predicted <= threshold
    return {
        "kind": "segmented_affine",
        "threshold": threshold,
        "a_low": fit_affine_scale(predicted[low_mask], expected[low_mask]),
        "a_high": fit_affine_scale(predicted[~low_mask], expected[~low_mask]),
        "fit_rows": int(len(predicted)),
        "low_rows": int(np.sum(low_mask)),
        "high_rows": int(np.sum(~low_mask)),
    }


def apply_segmented_affine(
    params: Mapping[str, Any], *, predictions: Sequence[float]
) -> List[float]:
    threshold = float(params["threshold"])
    a_low = float(params["a_low"])
    a_high = float(params["a_high"])
    return [
        (a_low if float(value) <= threshold else a_high) * float(value)
        for value in predictions
    ]


def _read_checkpoint_meta(path: Any) -> Dict[str, Any]:
    with np.load(str(path), allow_pickle=False) as arrays:
        metadata = arrays["metadata"]
    return json.loads(str(metadata))


def build_calibrated_checkpoint(
    *,
    model_class: Any,
    source_checkpoint: Any,
    calibration: Mapping[str, Any],
    predictor_kind: str,
    output: Any,
) -> Dict[str, Any]:
    """Copy an official checkpoint and embed calibration params into its metadata.

    The artifact is a valid official checkpoint (official worker can load/predict it); the
    per-sample conditional correction is applied by the round4 custom predictor hook.
    """

    model = model_class.load(Path(str(source_checkpoint)))
    model.meta[CALIBRATION_META_KEY] = dict(calibration)
    model.meta[CALIBRATION_KIND_KEY] = str(predictor_kind)
    model.validate()
    output = Path(str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return {
        "checkpoint": output,
        "checkpoint_sha256": _sha256_file(output),
        "predictor_kind": str(predictor_kind),
        "calibration": dict(calibration),
    }


def _bearing_of_sample_id(sample_id: str) -> str:
    text = str(sample_id)
    if text.startswith("xjtu_"):
        text = text[len("xjtu_") :]
    return text.split("_s")[0] if "_s" in text else text


def _condition_of_bearing(bearing: str) -> str:
    if bearing.startswith("Bearing1"):
        return "35Hz12kN"
    if bearing.startswith("Bearing2"):
        return "37.5Hz11kN"
    if bearing.startswith("Bearing3"):
        return "40Hz10kN"
    raise ValueError("unknown bearing {}".format(bearing))


def _artifact_common(    *,
    driver: Any,
    candidate_id: str,
    family: str,
    base: Any,
    resolved: Mapping[str, Any],
    fit_rows: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    artifact: Dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "candidate_id": candidate_id,
        "family": family,
        "custom_module": CUSTOM_MODULE,
        "evidence_class": "A_SIMULATED",
        "base": {
            "checkpoint_path": str(resolved["checkpoint_path"]),
            "sha256": str(resolved["sha256"]),
            "steps": int(resolved["steps"]),
            "epochs": int(resolved["epochs"]),
            "resolution": str(resolved["kind"]),
            "parent_artifact_sha256": _sha_hex(base.sha256),
        },
        "fit_rows": int(fit_rows),
        "label_provenance": "draft",
        "note": (
            "round4 custom calibration artifact; official MLP output is obtained via the "
            "official worker (.venv-d01) and corrected by pre-registered calibration"
        ),
    }
    if extra:
        artifact.update(dict(extra))
    return artifact


# ---------------------------------------------------------------------------
# Hook 1: 候选训练
# ---------------------------------------------------------------------------


def train_candidate(
    driver: Any,
    *,
    base: Any,
    fit_samples: Sequence[Any],
    preset: Mapping[str, Any],
    out_dir: Any,
    candidate_id: str,
    round_index: int,
) -> Optional[Any]:
    """driver custom trainer hook；返回 None → 官方 worker 全层续训。"""

    from zhixun_engine.harness.live_stream import CandidateArtifact

    preset = dict(preset or {})
    family = str(preset.get("custom_family") or "")
    if family not in CUSTOM_FAMILIES:
        return None
    if not fit_samples:
        raise ValueError("round4 custom trainer requires fit samples")
    work = Path(out_dir) / str(candidate_id)
    work.mkdir(parents=True, exist_ok=True)
    features = np.asarray(
        [[float(value) for value in sample.features] for sample in fit_samples],
        dtype=np.float64,
    )
    truths = np.asarray([float(sample.label) for sample in fit_samples], dtype=np.float64)
    sample_ids = [str(sample.sample_id) for sample in fit_samples]
    resolved = _official_checkpoint_of(driver, base)
    fit_event_ids = sorted({str(sample.source_event_id) for sample in fit_samples})
    Model = _packaged_model_class(driver)
    parent_sha = _sha_hex(base.sha256)
    common_meta = {
        "parent_sha256": parent_sha,
        "custom_family": family,
        "preset_id": preset.get("preset_id"),
        "fit_event_ids": fit_event_ids,
        "fit_rows": int(len(fit_samples)),
        "official_base_sha256": str(resolved["sha256"]),
        "trainer": "round4_custom_trainer_main_env",
        "numpy_version": np.__version__,
        "label_provenance": "draft",
    }
    if family == "head_only":
        fit = fit_head_only(
            Model,
            parent_checkpoint=Path(resolved["checkpoint_path"]),
            features=features,
            truths=truths,
            epochs=int(preset.get("epochs", 3)),
            learning_rate=float(preset.get("learning_rate", 0.001)),
            output=work / "checkpoint.npz",
        )
        meta = dict(common_meta)
        meta.update(
            {
                "steps": int(fit["final_steps"]),
                "epochs": int(fit["final_epochs"]),
                "artifact_format": "contest.cpu-mlp.v1",
                "artifact_kind": "official_checkpoint_head_only",
            }
        )
        return CandidateArtifact(
            candidate_id=str(candidate_id),
            artifact_path=str(fit["checkpoint"]),
            sha256=str(fit["checkpoint_sha256"]),
            steps=int(fit["final_steps"]),
            digests={
                "parent_sha256": parent_sha,
                "checkpoint_sha256": str(fit["checkpoint_sha256"]),
                "format": "contest.cpu-mlp.v1",
                "trainer": "round4_head_only",
                "fit_rows": int(len(fit_samples)),
            },
            fit_summary={
                "n_fit_samples": int(len(fit_samples)),
                "fit_event_ids": fit_event_ids,
                "preset_id": preset.get("preset_id"),
                "custom_family": family,
                "epochs": int(fit["final_epochs"]),
                "learning_rate": float(preset.get("learning_rate", 0.001)),
                "steps_after": int(fit["final_steps"]),
                "losses": fit["losses"],
                "note": "head_only: w1/b1 frozen; w2/b2 trained with official Adam/clip semantics",
            },
            meta=meta,
        )
    # affine_scale: absorb the fitted scalar into target_scale/target_mean and emit a
    # valid official-format checkpoint (official worker can load/predict it directly).
    baseline_predictions = _official_values(
        driver,
        resolved,
        features=[list(row) for row in features],
        sample_ids=sample_ids,
        scratch_dir=work / "baseline_predict",
    )
    if family == "affine_scale":
        scale = fit_affine_scale(baseline_predictions, truths)
        scaled_checkpoint = _build_scaled_checkpoint(
            driver,
            resolved=resolved,
            scale=scale,
            output=work / "checkpoint.npz",
        )
        meta = dict(common_meta)
        meta.update(
            {
                "steps": int(resolved["steps"]),
                "epochs": int(resolved["epochs"]),
                "artifact_format": "contest.cpu-mlp.v1",
                "artifact_kind": "official_checkpoint_affine_scale_calibrated",
                "affine_scale": float(scale),
                "calibration_sha256": str(
                    scaled_checkpoint["checkpoint_sha256"]
                ),
            }
        )
        return CandidateArtifact(
            candidate_id=str(candidate_id),
            artifact_path=str(scaled_checkpoint["checkpoint"]),
            sha256=str(scaled_checkpoint["checkpoint_sha256"]),
            steps=int(resolved["steps"]),
            digests={
                "parent_sha256": parent_sha,
                "official_base_sha256": str(resolved["sha256"]),
                "checkpoint_sha256": str(scaled_checkpoint["checkpoint_sha256"]),
                "format": "contest.cpu-mlp.v1",
                "trainer": "round4_affine_scale",
                "fit_rows": int(len(fit_samples)),
                "affine_scale": float(scale),
            },
            fit_summary={
                "n_fit_samples": int(len(fit_samples)),
                "fit_event_ids": fit_event_ids,
                "preset_id": preset.get("preset_id"),
                "custom_family": family,
                "affine_scale": float(scale),
                "note": (
                    "affine_scale: pred' = a * official_pred; a is absorbed into "
                    "target_scale/target_mean of a copied official checkpoint "
                    "(metadata-only, official worker loadable)"
                ),
            },
            meta=meta,
        )
    if family in ("condition_affine", "segmented_affine"):
        if family == "condition_affine":
            conditions = [
                _condition_of_bearing(_bearing_of_sample_id(sample.sample_id))
                for sample in fit_samples
            ]
            calibration = fit_condition_affine(
                features=features,
                predictions=baseline_predictions,
                truths=truths,
                unit_conditions=conditions,
            )
            calibration_summary = {
                "conditions": calibration["conditions"],
                "a_by_condition": calibration["a_by_condition"],
                "ood_identity_fallback": True,
            }
        else:
            calibration = fit_segmented_affine(
                predictions=baseline_predictions, truths=truths
            )
            calibration_summary = {
                "threshold": calibration["threshold"],
                "a_low": calibration["a_low"],
                "a_high": calibration["a_high"],
            }
        calibrated = build_calibrated_checkpoint(
            model_class=Model,
            source_checkpoint=Path(str(resolved["checkpoint_path"])),
            calibration=calibration,
            predictor_kind=family,
            output=work / "checkpoint.npz",
        )
        meta = dict(common_meta)
        meta.update(
            {
                "steps": int(resolved["steps"]),
                "epochs": int(resolved["epochs"]),
                "custom_predictor_module": CUSTOM_MODULE,
                "custom_predictor": family,
                "artifact_format": "contest.cpu-mlp.v1",
                "artifact_kind": (
                    "official_checkpoint_with_embedded_round4_calibration"
                ),
                "calibration_sha256": str(calibrated["checkpoint_sha256"]),
                "calibration_summary": calibration_summary,
            }
        )
        return CandidateArtifact(
            candidate_id=str(candidate_id),
            artifact_path=str(calibrated["checkpoint"]),
            sha256=str(calibrated["checkpoint_sha256"]),
            steps=int(resolved["steps"]),
            digests={
                "parent_sha256": parent_sha,
                "official_base_sha256": str(resolved["sha256"]),
                "checkpoint_sha256": str(calibrated["checkpoint_sha256"]),
                "format": "contest.cpu-mlp.v1",
                "trainer": "round4_{}".format(family),
                "fit_rows": int(len(fit_samples)),
            },
            fit_summary={
                "n_fit_samples": int(len(fit_samples)),
                "fit_event_ids": fit_event_ids,
                "preset_id": preset.get("preset_id"),
                "custom_family": family,
                "calibration": calibration_summary,
                "note": (
                    "official checkpoint copy with embedded calibration params; "
                    "per-sample correction is applied by the round4 custom predictor"
                ),
            },
            meta=meta,
        )
    if family == "ridge_residual":
        alpha = float(preset.get("ridge_alpha", 10.0))
        ridge = fit_ridge_residual(
            features=features,
            predictions=baseline_predictions,
            truths=truths,
            alpha=alpha,
        )
        artifact = _artifact_common(
            driver=driver,
            candidate_id=str(candidate_id),
            family=family,
            base=base,
            resolved=resolved,
            fit_rows=len(fit_samples),
            extra={
                "calibration": {"kind": "ridge_residual", **ridge},
                "fit_event_ids": fit_event_ids,
                "preset_id": preset.get("preset_id"),
            },
        )
        predictor = "ridge_residual"
        steps = int(resolved["steps"])
        epochs = int(resolved["epochs"])
        loss_note = {"ridge_alpha": alpha}
    else:  # pragma: no cover - 已在上方过滤
        raise ValueError("unsupported custom family {}".format(family))
    artifact_path = work / "calibration.json"
    _write_json(artifact_path, artifact)
    artifact_sha = _sha256_file(artifact_path)
    meta = dict(common_meta)
    meta.update(
        {
            "steps": steps,
            "epochs": epochs,
            "custom_predictor_module": CUSTOM_MODULE,
            "custom_predictor": predictor,
            "artifact_format": ARTIFACT_SCHEMA,
            "artifact_kind": "calibration_json_plus_official_base",
            "calibration_sha256": artifact_sha,
        }
    )
    return CandidateArtifact(
        candidate_id=str(candidate_id),
        artifact_path=str(artifact_path),
        sha256=artifact_sha,
        steps=steps,
        digests={
            "parent_sha256": parent_sha,
            "official_base_sha256": str(resolved["sha256"]),
            "calibration_sha256": artifact_sha,
            "format": ARTIFACT_SCHEMA,
            "trainer": "round4_{}".format(family),
            "fit_rows": int(len(fit_samples)),
        },
        fit_summary={
            "n_fit_samples": int(len(fit_samples)),
            "fit_event_ids": fit_event_ids,
            "preset_id": preset.get("preset_id"),
            "custom_family": family,
            "calibration": loss_note,
            "note": "校准类候选：官方 MLP 输出 + 预注册校准；预测经 custom predictor hook",
        },
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Hook 2: 候选预测
# ---------------------------------------------------------------------------


def _ridge_correction(artifact: Mapping[str, Any], features: np.ndarray) -> List[float]:
    calibration = dict(artifact.get("calibration") or {})
    coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
    mean = np.asarray(calibration["scaler_mean"], dtype=np.float64)
    scale = np.asarray(calibration["scaler_scale"], dtype=np.float64)
    matrix = np.asarray(features, dtype=np.float64)
    standardized = (matrix - mean) / scale
    raw = standardized @ coefficients + float(calibration["intercept"])
    return [float(value) for value in raw.tolist()]


def predict(
    driver: Any,
    *,
    model: Any,
    features: Sequence[Sequence[float]],
    sample_ids: Sequence[str],
    scratch_dir: Any,
) -> Optional[Any]:
    """driver custom predictor hook；返回 None → 官方 worker 预测。"""

    from zhixun_engine.harness.live_stream import ArmPrediction

    meta = dict(model.meta or {})
    kind = str(meta.get("custom_predictor") or "")
    if kind not in PREDICTOR_KINDS:
        return None
    if kind in ("condition_affine", "segmented_affine"):
        checkpoint_meta = _read_checkpoint_meta(model.artifact_path)
        calibration = dict(checkpoint_meta.get(CALIBRATION_META_KEY) or {})
        if not calibration:
            raise RuntimeError(
                "round4 checkpoint misses embedded calibration: {}".format(
                    model.artifact_path
                )
            )
        base_prediction = driver._official_predict(
            model=model,
            features=features,
            sample_ids=sample_ids,
            scratch_dir=Path(scratch_dir) / "official_base",
        )
        baseline = [float(value) for value in base_prediction.values]
        feature_rows = [[float(value) for value in row] for row in features]
        if kind == "condition_affine":
            values = apply_condition_affine(
                calibration,
                features=np.asarray(feature_rows, dtype=np.float64),
                predictions=baseline,
            )
        else:
            values = apply_segmented_affine(calibration, predictions=baseline)
        return ArmPrediction(
            task_type="regression",
            values=values,
            unit=str(getattr(driver, "unit_label", "minutes")),
            extra={
                "rows": len(values),
                "sample_ids": [str(item) for item in sample_ids],
                "custom_predictor": kind,
                "artifact_sha256": _sha_hex(model.sha256),
                "checkpoint_meta_calibration": True,
            },
        )
    artifact = _read_json(model.artifact_path)
    if not isinstance(artifact, dict) or artifact.get("schema") != ARTIFACT_SCHEMA:
        raise RuntimeError(
            "round4 custom artifact schema mismatch: {}".format(model.artifact_path)
        )
    base = dict(artifact.get("base") or {})
    resolved = {
        "checkpoint_path": str(base["checkpoint_path"]),
        "sha256": _sha_hex(base["sha256"]),
        "steps": int(base["steps"]),
        "epochs": int(base["epochs"]),
        "kind": "resolved_from_calibration_artifact",
    }
    feature_rows = [[float(value) for value in row] for row in features]
    baseline = _official_values(
        driver,
        resolved,
        features=feature_rows,
        sample_ids=[str(item) for item in sample_ids],
        scratch_dir=Path(scratch_dir) / "official_base",
    )
    if kind == "affine_scale":
        calibration = dict(artifact.get("calibration") or {})
        scale = float(calibration["affine_scale"])
        values = [max(0.0, scale * value) for value in baseline]
    elif kind == "ridge_residual":
        correction = _ridge_correction(artifact, np.asarray(feature_rows))
        values = [
            max(0.0, float(base_value) + float(delta))
            for base_value, delta in zip(baseline, correction)
        ]
    else:  # pragma: no cover - 已过滤
        return None
    return ArmPrediction(
        task_type="regression",
        values=values,
        unit=str(getattr(driver, "unit_label", "minutes")),
        extra={
            "rows": len(values),
            "sample_ids": [str(item) for item in sample_ids],
            "custom_predictor": kind,
            "artifact_sha256": _sha_hex(model.sha256),
            "official_base_sha256": resolved["sha256"],
        },
    )


# ---------------------------------------------------------------------------
# Hook 3: 替代证据门控（PASS_SUBSTITUTE_LOO）
# ---------------------------------------------------------------------------


def _metric_view(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = dict(metrics or {})
    display = dict(metrics.get("display") or {})
    groups = list(metrics.get("groups") or [])
    n = display.get("support")
    if n is None:
        n = metrics.get("n_samples")
    rmse = display.get("primary")
    if rmse is None:
        rmse = metrics.get("rmse")
    over = display.get("overestimate_rate")
    if over is None:
        over = metrics.get("overestimate_rate")
    p95 = display.get("overestimate_p95")
    if p95 is None:
        p95 = metrics.get("positive_error_p95")
    if p95 is None:
        p95 = metrics.get("overestimate_p95")
    units = display.get("n_groups")
    if units is None:
        units = metrics.get("n_units")
    if units is None:
        units = len(groups) if groups else None
    return {
        "n_samples": int(n) if n is not None else 0,
        "n_units": int(units) if units is not None else None,
        "rmse": float(rmse) if rmse is not None else None,
        "overestimate_rate": float(over) if over is not None else None,
        "positive_error_p95": float(p95) if p95 is not None else None,
    }


def _resolve_repo_path(driver: Any, path: Any) -> Path:
    candidate = Path(str(path))
    if candidate.is_absolute():
        return candidate
    repo = Path(getattr(driver, "repo", Path.cwd()))
    return repo / candidate


def verify_loo_evidence(
    driver: Any, substitute: Mapping[str, Any]
) -> Dict[str, Any]:
    """校验预注册整根 LOO 报告：文件 sha + preset 级方向/阈值。"""

    result: Dict[str, Any] = {
        "ok": False,
        "checks": {},
        "thresholds": {},
        "report_path": None,
        "report_sha256_expected": None,
        "report_sha256_actual": None,
    }
    report_path_value = substitute.get("loo_report_path")
    expected_sha = str(substitute.get("loo_report_sha256") or "")
    candidate_id = str(substitute.get("loo_candidate_id") or "")
    result["report_path"] = str(report_path_value)
    result["report_sha256_expected"] = expected_sha
    result["loo_candidate_id"] = candidate_id
    if not report_path_value or not expected_sha or not candidate_id:
        result["checks"]["config_complete"] = False
        result["reason"] = "substitute_evidence 配置缺少 loo_report_path/loo_report_sha256/loo_candidate_id"
        return result
    report_path = _resolve_repo_path(driver, report_path_value)
    if not report_path.is_file():
        result["checks"]["report_exists"] = False
        result["reason"] = "LOO 报告不存在: {}".format(report_path)
        return result
    actual_sha = _sha256_file(report_path)
    result["report_sha256_actual"] = actual_sha
    sha_ok = actual_sha == expected_sha
    result["checks"]["report_sha_matches_preregistration"] = sha_ok
    if not sha_ok:
        result["reason"] = "LOO 报告 sha 与预注册不一致（证据文件被改动或配置过期）"
        return result
    report = _read_json(report_path)
    candidates = dict(report.get("candidates") or {})
    summary = candidates.get(candidate_id)
    if not isinstance(summary, dict):
        result["checks"]["candidate_present"] = False
        result["reason"] = "LOO 报告中缺少候选 {}".format(candidate_id)
        return result
    result["checks"]["candidate_present"] = True
    folds = list(summary.get("folds") or [])
    held_out_units = sorted({str(row.get("unit_id")) for row in folds})
    conditions = sorted({str(row.get("condition")) for row in folds})
    deltas = [float(row["delta"]["rmse_relative"]) for row in folds]
    over_pp = [float(row["delta"]["overestimate_rate_pp"]) for row in folds]
    p95_rel = [float(row["delta"]["positive_error_p95_relative"]) for row in folds]
    direction_consistent = len([value for value in deltas if value < 0])
    required_units = int(substitute.get("required_held_out_units", 2))
    min_conditions = int(substitute.get("min_conditions", 2))
    worst_limit = float(
        substitute.get("worst_device_rmse_worsen_limit_relative", 0.02)
    )
    over_limit_pp = float(
        substitute.get("overestimate_rate_increase_limit_pp", 2.0)
    )
    p95_limit = float(
        substitute.get("positive_error_p95_relative_increase_limit", 0.05)
    )
    require_eligible = bool(substitute.get("require_loo_eligible", True))
    worst_delta = max(deltas)
    mean_over_pp = sum(over_pp) / len(over_pp)
    max_p95_rel = max(p95_rel)
    checks = {
        "held_out_units_at_least_required": len(held_out_units) >= required_units,
        "conditions_at_least_required": len(conditions) >= min_conditions,
        "direction_consistent_units_at_least_required": direction_consistent
        >= required_units,
        "worst_device_rmse_worsen_within_limit": worst_delta <= worst_limit,
        "mean_overestimate_rate_increase_within_limit": mean_over_pp
        <= over_limit_pp,
        "max_positive_error_p95_increase_within_limit": max_p95_rel <= p95_limit,
        "loo_eligible": bool(summary.get("eligible")) or not require_eligible,
        "condition_consistent_all": bool(
            summary.get("condition_consistent_all")
        ),
    }
    result["checks"].update(checks)
    result["held_out_units"] = held_out_units
    result["conditions"] = conditions
    result["n_folds"] = len(folds)
    result["direction_consistent_units"] = direction_consistent
    result["worst_fold_rmse_relative"] = worst_delta
    result["mean_overestimate_rate_delta_pp"] = mean_over_pp
    result["max_fold_p95_relative"] = max_p95_rel
    result["loo_mean_rmse_relative"] = summary.get("mean_rmse_relative")
    result["loo_n_folds_improved_1pct"] = summary.get("n_folds_improved_1pct")
    result["thresholds"] = {
        "required_held_out_units": required_units,
        "min_conditions": min_conditions,
        "worst_device_rmse_worsen_limit_relative": worst_limit,
        "overestimate_rate_increase_limit_pp": over_limit_pp,
        "positive_error_p95_relative_increase_limit": p95_limit,
        "require_loo_eligible": require_eligible,
    }
    result["per_fold_delta"] = [
        {
            "unit_id": row.get("unit_id"),
            "condition": row.get("condition"),
            "n_samples": row.get("n_samples"),
            "rmse_relative": float(row["delta"]["rmse_relative"]),
            "overestimate_rate_pp": float(row["delta"]["overestimate_rate_pp"]),
            "positive_error_p95_relative": float(
                row["delta"]["positive_error_p95_relative"]
            ),
        }
        for row in folds
    ]
    result["ok"] = all(bool(value) for key, value in checks.items() if key in (
        "held_out_units_at_least_required",
        "conditions_at_least_required",
        "direction_consistent_units_at_least_required",
        "worst_device_rmse_worsen_within_limit",
        "mean_overestimate_rate_increase_within_limit",
        "max_positive_error_p95_increase_within_limit",
        "loo_eligible",
        "condition_consistent_all",
        "report_sha_matches_preregistration",
        "candidate_present",
    ))
    result["reason"] = (
        "预注册整根 LOO 替代证据通过" if result["ok"] else "预注册整根 LOO 替代证据未通过"
    )
    return result


def gate(
    driver: Any,
    *,
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
    static: Mapping[str, Any],
    support: Mapping[str, Any],
    gate_rule: Mapping[str, Any],
) -> Optional[Any]:
    """driver custom gate hook：预注册 LOO 替代证据 + 流内前向守卫。

    返回 None → 交默认门控逻辑（旧配置/证据不足时零行为变化）。
    """

    from zhixun_engine.harness.live_stream import GateVerdict

    rule = dict(gate_rule or {})
    substitute = dict(rule.get("substitute_evidence") or {})
    if not bool(substitute.get("enabled")):
        return None
    cand = _metric_view(candidate)
    inc = _metric_view(incumbent)
    min_samples = int(rule.get("min_support_samples", 200))
    reject_rel = float(rule.get("reject_rmse_relative", 0.01))
    reject_over_fraction = float(
        rule.get("reject_overestimate_rate_delta", 0.02)
    )
    detail: Dict[str, Any] = {
        "gate_kind": "substitute_loo",
        "certifying_evidence": "pre_registered_whole_bearing_loo",
        "support": {
            "n_samples": cand["n_samples"],
            "n_units": cand["n_units"],
            "min_support_samples": min_samples,
        },
        "candidate": cand,
        "incumbent": inc,
        "thresholds": {
            "min_support_samples": min_samples,
            "reject_rmse_relative": reject_rel,
            "reject_overestimate_rate_delta": reject_over_fraction,
        },
        "loose_evidence_note": (
            "PASS 的依据是预注册整根 LOO 替代证据（多根留出整轴承、跨工况方向一致），"
            "不是 2 设备同批门控；本事件指标仅作前向不退化守卫。"
        ),
    }
    if cand["n_samples"] < min_samples:
        detail["reason"] = "本事件支持不足（{}< {}），交默认门控记 DEFER".format(
            cand["n_samples"], min_samples
        )
        return None
    if (
        cand["rmse"] is None
        or inc["rmse"] is None
        or not inc["rmse"]
        or cand["overestimate_rate"] is None
        or inc["overestimate_rate"] is None
    ):
        detail["reason"] = "本事件指标不可判，交默认门控"
        return None
    relative = (cand["rmse"] - inc["rmse"]) / inc["rmse"]
    over_pp = 100.0 * (cand["overestimate_rate"] - inc["overestimate_rate"])
    p95_relative = None
    if cand["positive_error_p95"] is not None and inc["positive_error_p95"]:
        p95_relative = (
            cand["positive_error_p95"] - inc["positive_error_p95"]
        ) / inc["positive_error_p95"]
    detail["event_metrics"] = {
        "rmse": cand["rmse"],
        "incumbent_rmse": inc["rmse"],
        "relative_rmse_delta": relative,
        "overestimate_rate_delta_pp": over_pp,
        "positive_error_p95_relative": p95_relative,
    }
    # 1) 实质退化：与默认门控同阈值，直接 REJECT（单设备也拒绝，避免悬空重试）
    if relative >= reject_rel or over_pp > 100.0 * reject_over_fraction:
        detail["reason"] = "流内前向门控实质退化（RMSE {:+.4f} / 高估 {:+.2f}pp）".format(
            relative, over_pp
        )
        return GateVerdict(
            decision="REJECT", reason_code="GATE_REGRESSED", detail=detail
        )
    # 2) 流内前向守卫（Lead 预注册：RMSE ≤ +1%、高估 ≤ +2pp）
    forward = dict(substitute.get("forward_guard") or {})
    guard_rmse = float(forward.get("rmse_relative_max", 0.01))
    guard_over_pp = 100.0 * float(
        forward.get("overestimate_rate_delta_max", 0.02)
    )
    guard_ok = relative <= guard_rmse and over_pp <= guard_over_pp
    detail["forward_guard"] = {
        "rmse_relative": relative,
        "rmse_relative_max": guard_rmse,
        "overestimate_rate_delta_pp": over_pp,
        "overestimate_rate_delta_max_pp": guard_over_pp,
        "positive_error_p95_relative": p95_relative,
        "pass": bool(guard_ok),
    }
    if not guard_ok:
        detail["reason"] = (
            "流内前向守卫未通过（ΔRMSE {:+.2%} > {:+.2%} 或 Δ高估 {:+.2f}pp > "
            "{:+.2f}pp），记 DEFER 不晋升".format(
                relative,
                guard_rmse,
                over_pp,
                guard_over_pp,
            )
        )
        return GateVerdict(
            decision="DEFER",
            reason_code="GATE_SUBSTITUTE_FORWARD_GUARD_FAILED",
            detail=detail,
        )
    # 3) 预注册整根 LOO 替代证据
    loo = verify_loo_evidence(driver, substitute)
    detail["loo_evidence"] = loo
    if not loo["ok"]:
        detail["reason"] = "预注册 LOO 替代证据未通过：{}".format(
            loo.get("reason")
        )
        return GateVerdict(
            decision="DEFER",
            reason_code="GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET",
            detail=detail,
        )
    detail["decision_basis"] = {
        "promotion_evidence": "PASS_SUBSTITUTE_LOO",
        "loo_report_path": loo["report_path"],
        "loo_report_sha256": loo["report_sha256_actual"],
        "loo_candidate_id": loo["loo_candidate_id"],
        "held_out_units": loo["held_out_units"],
        "conditions": loo["conditions"],
        "direction_consistent_units": loo["direction_consistent_units"],
        "worst_fold_rmse_relative": loo["worst_fold_rmse_relative"],
        "mean_overestimate_rate_delta_pp": loo[
            "mean_overestimate_rate_delta_pp"
        ],
        "max_fold_p95_relative": loo["max_fold_p95_relative"],
    }
    detail["reason"] = (
        "预注册整根 LOO 替代证据通过且流内前向守卫通过："
        "{} 根留出整轴承 / {} 工况方向一致（最差 ΔRMSE {:+.2%}，折均 Δ高估 {:+.2f}pp，"
        "P95 {:+.2%}）；本事件 ΔRMSE {:+.2%}、Δ高估 {:+.2f}pp".format(
            len(loo["held_out_units"]),
            len(loo["conditions"]),
            loo["worst_fold_rmse_relative"],
            loo["mean_overestimate_rate_delta_pp"],
            loo["max_fold_p95_relative"],
            relative,
            over_pp,
        )
    )
    return GateVerdict(
        decision="PASS", reason_code="PASS_SUBSTITUTE_LOO", detail=detail
    )


__all__ = [
    "CUSTOM_MODULE",
    "ARTIFACT_SCHEMA",
    "CUSTOM_FAMILIES",
    "train_candidate",
    "predict",
    "gate",
    "fit_head_only",
    "fit_affine_scale",
    "fit_ridge_residual",
    "verify_loo_evidence",
]
