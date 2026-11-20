"""第四轮发动机 C-RUL 候选族（官方 MLP 残差校正 / 30 周期轻量时序）。

本模块是 ``tasks/regression_stream_driver`` 第四轮扩展钩子的发动机实现，也可被
离线预注册对照脚本直接复用（同一份训练/预测代码，避免“离线好看、流内变样”）：

候选族（``preset.kind``）
-------------------------
- ``residual_ridge``  : 官方 MLP 输出 + 24 维线性残差校正（Ridge 闭式解，alpha=10）
- ``residual_histgb`` : 官方 MLP 输出 + 24 维 HistGB 残差校正
- ``temporal_ridge``  : 30 周期因果窗口摘要（170 维）+ Ridge
- ``temporal_histgb`` : 30 周期因果窗口摘要（170 维）+ HistGB

制品：单个 ``.npz``（float64 数组 + 元数据 JSON 字符串；HistGB 以受控 pickle 字节
存储并登记 sklearn 版本）。制品内嵌官方 MLP 权重与归一化，自包含、可审计；
``HistGB`` 制品加载前先核对文件 sha256，失败即拒绝。

预测恒为非负 cycles（RUL 口径），残差族为 ``max(0, mlp(x) + shrink*corr(x))``。

stream 钩子约定（见 ``regression_stream_driver._custom_train_candidate``）：
- preset 里 ``custom_trainer_module = "zhixun_engine.tasks.engine_rul.round4"``；
- 候选 ``meta.custom_predictor_module`` 指向本模块；
- ``train_candidate(driver, *, base, fit_samples, preset, out_dir, candidate_id, round_index)``
- ``predict(driver, *, model, features, sample_ids, scratch_dir)``
钩子只使用 ``driver`` 的公开事实接口（``facts()``/``unit_label``），不读未授权数据。

证据类别：``A_SIMULATED``；官方 test/RUL_FD00x 从不读取；所有候选只作开发期候选，
不替换官方制品（是否晋升由 stream 门控决定）。
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.core.task_contract import OfficialMlpArtifact

SCHEMA = "zxe-engine-round4-candidate/1.0"
MODULE = "zhixun_engine.tasks.engine_rul.round4"

FEATURE_COUNT = 24
WINDOW_WIDTH = 30
SUMMARY_STATS = ("mean", "std", "min", "max", "last", "slope", "delta_first_last")
SUMMARY_DIM = FEATURE_COUNT * len(SUMMARY_STATS) + 2

KIND_RESIDUAL_RIDGE = "residual_ridge"
KIND_RESIDUAL_HISTGB = "residual_histgb"
KIND_RESIDUAL_UNITREL = "residual_ridge_unitrel"
KIND_TEMPORAL_RIDGE = "temporal_ridge"
KIND_TEMPORAL_HISTGB = "temporal_histgb"
KINDS = (KIND_RESIDUAL_RIDGE, KIND_RESIDUAL_HISTGB, KIND_RESIDUAL_UNITREL,
         KIND_TEMPORAL_RIDGE, KIND_TEMPORAL_HISTGB)

# 预注册超参（候选族默认值；preset 可显式覆盖并会写进制品元数据）
DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
    KIND_RESIDUAL_RIDGE: {"alpha": 10.0, "shrink": 1.0},
    KIND_RESIDUAL_HISTGB: {"max_iter": 200, "max_depth": 4, "learning_rate": 0.1,
                           "min_samples_leaf": 100, "l2_regularization": 1.0,
                           "random_state": 42, "shrink": 1.0},
    # 与工况/故障模式无关的“整机相对特征”残差校正：早期寿命基线差分 + 预测通道；
    # clip_cycles 限制单样本校正幅度，避免跨工况外推放大。
    KIND_RESIDUAL_UNITREL: {"alpha": 10.0, "shrink": 1.0, "clip_cycles": 5.0,
                            "baseline_cycles": 10},
    KIND_TEMPORAL_RIDGE: {"alpha": 10.0},
    KIND_TEMPORAL_HISTGB: {"max_iter": 200, "max_depth": 6, "learning_rate": 0.1,
                           "min_samples_leaf": 50, "l2_regularization": 1.0,
                           "random_state": 42},
}
UNITREL_PREDICTION_SCALE = 100.0

_SAMPLE_ID_RE = re.compile(r"^(?P<unit>.*)_c(?P<cycle>\d+)$")


class Round4Error(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 官方 MLP 前向（与 OfficialMlpArtifact.predict 数值一致的 numpy 实现）
# ---------------------------------------------------------------------------


def official_artifact(driver: Any) -> OfficialMlpArtifact:
    """从 driver 的官方事实装载官方 checkpoint（带官方 sha256 校验）。"""

    facts = driver.facts()
    checkpoint = dict(facts["checkpoint"])
    artifact = OfficialMlpArtifact.load(Path(checkpoint["path"]),
                                        checkpoint["sha256"])
    if artifact.meta.get("task") != "regression":
        raise Round4Error("官方 C 制品任务不是 regression")
    return artifact


def normalize_digest(value: str) -> str:
    text = str(value)
    return text[len("sha256:"):] if text.startswith("sha256:") else text


def _official_arrays(artifact: OfficialMlpArtifact) -> Dict[str, np.ndarray]:
    return {
        "w1": np.asarray(artifact.params["w1"], dtype=np.float64),
        "b1": np.asarray(artifact.params["b1"], dtype=np.float64),
        "w2": np.asarray(artifact.params["w2"], dtype=np.float64),
        "b2": np.asarray(artifact.params["b2"], dtype=np.float64),
        "mean": np.asarray(artifact.mean, dtype=np.float64),
        "scale": np.asarray(artifact.scale, dtype=np.float64),
        "target_mean": np.asarray([float(artifact.meta["target_mean"])]),
        "target_scale": np.asarray([float(artifact.meta["target_scale"])]),
        "official_meta_json": np.asarray([json.dumps(
            artifact.meta, ensure_ascii=False, sort_keys=True)]),
    }


def mlp_predict_from_arrays(arrays: Mapping[str, np.ndarray],
                            features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise Round4Error("特征矩阵形状非法: {}".format(x.shape))
    normalized = np.clip((x - arrays["mean"]) / arrays["scale"], -10.0, 10.0)
    hidden = np.tanh(normalized @ arrays["w1"] + arrays["b1"])
    logits = hidden @ arrays["w2"] + arrays["b2"]
    values = logits[:, 0] * float(arrays["target_scale"][0]) + \
        float(arrays["target_mean"][0])
    return np.maximum(0.0, values)


def mlp_predict(artifact: OfficialMlpArtifact,
                features: Sequence[Sequence[float]]) -> np.ndarray:
    x = np.asarray([[float(v) for v in row] for row in features],
                   dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise Round4Error("特征矩阵形状非法: {}".format(x.shape))
    return np.asarray(artifact.predict(x), dtype=np.float64)


# ---------------------------------------------------------------------------
# 残差校正模型
# ---------------------------------------------------------------------------


def _ridge_fit(x: np.ndarray, target: np.ndarray, alpha: float = 10.0) -> Dict[str, np.ndarray]:
    matrix = np.asarray(x, dtype=np.float64)
    mu = matrix.mean(axis=0)
    sd = matrix.std(axis=0) + 1e-9
    z = (matrix - mu) / sd
    design = np.hstack([z, np.ones((len(z), 1))])
    gram = design.T @ design + float(alpha) * np.eye(design.shape[1])
    coef = np.linalg.solve(gram, design.T @ np.asarray(target, dtype=np.float64))
    return {"mu": mu, "scale": sd, "coef": coef, "alpha": np.asarray([float(alpha)])}


def _ridge_predict(model: Mapping[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    z = (np.asarray(x, dtype=np.float64) - model["mu"]) / model["scale"]
    design = np.hstack([z, np.ones((len(z), 1))])
    return design @ model["coef"]


def _histgb(params: Mapping[str, Any]):
    from sklearn.ensemble import HistGradientBoostingRegressor

    kwargs = {key: params[key] for key in (
        "max_iter", "max_depth", "learning_rate", "min_samples_leaf",
        "l2_regularization", "random_state") if key in params}
    kwargs.setdefault("early_stopping", False)
    return HistGradientBoostingRegressor(**kwargs)


def _sklearn_version() -> str:
    import sklearn

    return str(sklearn.__version__)


def _pickle_array(model: Any) -> np.ndarray:
    payload = pickle.dumps(model, protocol=4)
    return np.frombuffer(payload, dtype=np.uint8).copy()


def _unpickle(array: np.ndarray) -> Any:
    import sklearn  # noqa: F401  确保加载环境有同一族依赖

    return pickle.loads(np.asarray(array, dtype=np.uint8).tobytes())


def fit_residual_model(*, kind: str, features: np.ndarray,
                       residual: np.ndarray,
                       params: Mapping[str, Any]) -> Dict[str, Any]:
    """拟合残差模型；返回制品数组片段（不含官方权重）。"""

    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(residual, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT \
            or len(matrix) != len(target):
        raise Round4Error("残差训练矩阵形状非法")
    payload: Dict[str, Any] = {"kind": np.asarray([kind]),
                               "params_json": np.asarray([json.dumps(
                                   dict(params), ensure_ascii=False,
                                   sort_keys=True)])}
    if kind == KIND_RESIDUAL_RIDGE:
        model = _ridge_fit(matrix, target, alpha=float(params.get("alpha", 10.0)))
        payload["res_mu"] = model["mu"]
        payload["res_scale"] = model["scale"]
        payload["res_coef"] = model["coef"]
    elif kind == KIND_RESIDUAL_HISTGB:
        model = _histgb(params)
        model.fit(matrix, target)
        payload["model_pickle"] = _pickle_array(model)
        payload["sklearn_version"] = np.asarray([_sklearn_version()])
    else:
        raise Round4Error("未知残差候选族: {}".format(kind))
    return payload


def _ridge_subset(artifact: Mapping[str, np.ndarray],
                  prefix: str = "res_") -> Dict[str, np.ndarray]:
    return {"mu": artifact[prefix + "mu"],
            "scale": artifact[prefix + "scale"],
            "coef": artifact[prefix + "coef"]}


def residual_correction(artifact: Mapping[str, np.ndarray],
                        features: Sequence[Sequence[float]]) -> np.ndarray:
    x = np.asarray([[float(v) for v in row] for row in features],
                   dtype=np.float64)
    kind = str(np.asarray(artifact["kind"]).reshape(-1)[0])
    if kind == KIND_RESIDUAL_RIDGE:
        return _ridge_predict(_ridge_subset(artifact), x)
    if kind == KIND_RESIDUAL_HISTGB:
        model = _unpickle(artifact["model_pickle"])
        return np.asarray(model.predict(x), dtype=np.float64)
    raise Round4Error("未知残差候选族: {}".format(kind))


def residual_predict(artifact: Mapping[str, np.ndarray],
                     features: Sequence[Sequence[float]]) -> np.ndarray:
    """官方 MLP + 残差校正（非负 cycles）。"""

    base = mlp_predict_from_arrays(artifact, np.asarray(features, dtype=np.float64))
    correction = residual_correction(artifact, features)
    shrink = float(np.asarray(artifact["shrink"]).reshape(-1)[0])
    return np.maximum(0.0, base + shrink * correction)


# ---------------------------------------------------------------------------
# 30 周期因果窗口摘要（170 维；与 tasks/engine_rul/window.py 语义一致）
# ---------------------------------------------------------------------------


def _unit_summaries(matrix: np.ndarray) -> np.ndarray:
    """一台整机完整轨迹的逐周期窗口摘要，(T, 170)，因果且不跨机。"""

    values = np.asarray(matrix, dtype=np.float64)
    count = len(values)
    if not count:
        raise Round4Error("空轨迹无法构窗")
    width = np.minimum(WINDOW_WIDTH, np.arange(1, count + 1))
    start = np.arange(1, count + 1) - width  # 0-based 窗口首行
    padded = np.vstack([np.zeros((WINDOW_WIDTH - 1, FEATURE_COUNT)), values])
    padded_min = np.vstack([np.full((WINDOW_WIDTH - 1, FEATURE_COUNT), np.inf),
                            values])
    padded_max = np.vstack([np.full((WINDOW_WIDTH - 1, FEATURE_COUNT), -np.inf),
                            values])
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, WINDOW_WIDTH, axis=0)  # (T, F, 30)
    windows_min = np.lib.stride_tricks.sliding_window_view(
        padded_min, WINDOW_WIDTH, axis=0)
    windows_max = np.lib.stride_tricks.sliding_window_view(
        padded_max, WINDOW_WIDTH, axis=0)
    # 有效位掩码：窗口内位置 >= 30-width(t) 的才是真实已观测周期
    positions = np.arange(WINDOW_WIDTH)[None, :]
    mask = positions >= (WINDOW_WIDTH - width)[:, None]  # (T, 30)
    mask3 = mask[:, None, :]  # (T, 1, 30)
    valid_minimum = windows_min.min(axis=2)
    valid_maximum = windows_max.max(axis=2)
    last = values
    first = values[start]
    delta = last - first
    masked = windows * mask3
    sums = masked.sum(axis=2)
    mean = sums / width[:, None]
    deviations = (windows - mean[:, :, None]) * mask3
    variance = (deviations * deviations).sum(axis=2) / width[:, None]
    std = np.sqrt(np.maximum(0.0, variance))
    # 斜率：相对窗口内序号 u=0..w-1 的最小二乘斜率（单点窗口定义 0）
    relative_index = np.maximum(
        0.0, positions - (WINDOW_WIDTH - width)[:, None]).astype(np.float64)
    relative_index3 = relative_index[:, None, :]
    sum_uv = (relative_index3 * windows * mask3).sum(axis=2)
    sum_u = (relative_index * mask).sum(axis=1)
    sum_u2 = ((relative_index * relative_index) * mask).sum(axis=1)
    denominator = sum_u2 - sum_u * sum_u / width
    slope = np.zeros_like(mean)
    usable = width > 1
    numerator = sum_uv - sum_u[:, None] * mean
    slope[usable] = numerator[usable] / denominator[usable][:, None]
    output = np.empty((count, SUMMARY_DIM), dtype=np.float64)
    for feature in range(FEATURE_COUNT):
        base = feature * len(SUMMARY_STATS)
        output[:, base + 0] = mean[:, feature]
        output[:, base + 1] = std[:, feature]
        output[:, base + 2] = valid_minimum[:, feature]
        output[:, base + 3] = valid_maximum[:, feature]
        output[:, base + 4] = last[:, feature]
        output[:, base + 5] = slope[:, feature]
        output[:, base + 6] = delta[:, feature]
    output[:, 7 * FEATURE_COUNT] = width.astype(np.float64)
    output[:, 7 * FEATURE_COUNT + 1] = (width < WINDOW_WIDTH).astype(np.float64)
    return output


def parse_sample_id(sample_id: str) -> Tuple[str, int]:
    match = _SAMPLE_ID_RE.match(str(sample_id))
    if match is None:
        raise Round4Error("样本 id 无法解析整机/周期: {}".format(sample_id))
    return match.group("unit"), int(match.group("cycle"))


def summary_matrix(features: Sequence[Sequence[float]],
                   sample_ids: Sequence[str]) -> np.ndarray:
    """按整机分组构建 170 维摘要矩阵；要求每台整机轨迹从 cycle 1 连续。"""

    matrix = np.asarray([[float(v) for v in row] for row in features],
                        dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise Round4Error("特征矩阵形状非法: {}".format(matrix.shape))
    if len(matrix) != len(sample_ids):
        raise Round4Error("样本 id 数与特征行数不一致")
    groups: Dict[str, List[Tuple[int, int]]] = {}
    for index, sample_id in enumerate(sample_ids):
        unit, cycle = parse_sample_id(sample_id)
        groups.setdefault(unit, []).append((cycle, index))
    output = np.empty((len(matrix), SUMMARY_DIM), dtype=np.float64)
    for unit in sorted(groups):
        items = sorted(groups[unit], key=lambda item: item[0])
        cycles = [item[0] for item in items]
        if cycles != list(range(1, len(cycles) + 1)):
            raise Round4Error(
                "整机 {} 周期不是从 1 连续（{}..{}），拒绝构窗".format(
                    unit, cycles[0], cycles[-1]))
        indices = [item[1] for item in items]
        summaries = _unit_summaries(matrix[indices])
        output[indices] = summaries
    return output


def unit_relative_features(features: Sequence[Sequence[float]],
                           sample_ids: Sequence[str],
                           baseline_cycles: int = 10) -> np.ndarray:
    """整机相对特征：当前周期特征减去该整机早期寿命基线（工况无关、因果）。

    对 cycle t 的样本，基线 = 该整机第 1..min(baseline_cycles, t) 周期的均值，
    只使用 cycle <= t 的已观测周期（不读未来周期、不跨整机）。
    """

    matrix = np.asarray([[float(v) for v in row] for row in features],
                        dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise Round4Error("特征矩阵形状非法: {}".format(matrix.shape))
    if len(matrix) != len(sample_ids):
        raise Round4Error("样本 id 数与特征行数不一致")
    groups: Dict[str, List[Tuple[int, int]]] = {}
    for index, sample_id in enumerate(sample_ids):
        unit, cycle = parse_sample_id(sample_id)
        groups.setdefault(unit, []).append((cycle, index))
    relative = np.empty_like(matrix)
    limit = max(1, int(baseline_cycles))
    for unit in sorted(groups):
        items = sorted(groups[unit], key=lambda item: item[0])
        indices = [item[1] for item in items]
        cycles = [item[0] for item in items]
        if cycles != list(range(1, len(cycles) + 1)):
            raise Round4Error(
                "整机 {} 周期不是从 1 连续（{}..{}），拒绝构造相对特征".format(
                    unit, cycles[0], cycles[-1]))
        values = matrix[indices]
        running = np.cumsum(values, axis=0)
        output = np.empty_like(values)
        for position, cycle in enumerate(cycles):
            count = min(limit, cycle)
            baseline = running[count - 1] / count
            output[position] = values[position] - baseline
        relative[indices] = output
    return relative


def unitrel_design(features: Sequence[Sequence[float]],
                   sample_ids: Sequence[str],
                   predictions: Sequence[float],
                   baseline_cycles: int = 10) -> np.ndarray:
    """相对特征 + 预测通道 → 残差模型设计矩阵。"""

    relative = unit_relative_features(features, sample_ids, baseline_cycles)
    scaled = np.asarray([[float(value) for value in predictions]],
                        dtype=np.float64).reshape(-1, 1) / UNITREL_PREDICTION_SCALE
    return np.hstack([relative, scaled])


def fit_temporal_model(*, kind: str, features: np.ndarray, labels: np.ndarray,
                       sample_ids: Sequence[str],
                       params: Mapping[str, Any]) -> Dict[str, Any]:
    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    summary = summary_matrix(matrix, sample_ids)
    payload: Dict[str, Any] = {"kind": np.asarray([kind]),
                               "params_json": np.asarray([json.dumps(
                                   dict(params), ensure_ascii=False,
                                   sort_keys=True)])}
    if kind == KIND_TEMPORAL_RIDGE:
        model = _ridge_fit(summary, target, alpha=float(params.get("alpha", 10.0)))
        payload["t_mu"] = model["mu"]
        payload["t_scale"] = model["scale"]
        payload["t_coef"] = model["coef"]
    elif kind == KIND_TEMPORAL_HISTGB:
        model = _histgb(params)
        model.fit(summary, target)
        payload["model_pickle"] = _pickle_array(model)
        payload["sklearn_version"] = np.asarray([_sklearn_version()])
    else:
        raise Round4Error("未知时序候选族: {}".format(kind))
    return payload


def temporal_predict(artifact: Mapping[str, np.ndarray],
                     features: Sequence[Sequence[float]],
                     sample_ids: Sequence[str]) -> np.ndarray:
    summary = summary_matrix(features, sample_ids)
    kind = str(np.asarray(artifact["kind"]).reshape(-1)[0])
    if kind == KIND_TEMPORAL_RIDGE:
        values = _ridge_predict(_ridge_subset(artifact, prefix="t_"), summary)
    elif kind == KIND_TEMPORAL_HISTGB:
        model = _unpickle(artifact["model_pickle"])
        values = np.asarray(model.predict(summary), dtype=np.float64)
    else:
        raise Round4Error("未知时序候选族: {}".format(kind))
    if not np.all(np.isfinite(values)):
        raise Round4Error("时序候选预测含非有限值")
    return np.maximum(0.0, values)


# ---------------------------------------------------------------------------
# 制品读写
# ---------------------------------------------------------------------------


def _manifest_json(kind: str, *, official: OfficialMlpArtifact,
                   official_checkpoint_sha256: str,
                   preset: Mapping[str, Any],
                   params: Mapping[str, Any],
                   extra: Optional[Mapping[str, Any]] = None) -> str:
    return json.dumps({
        "schema": SCHEMA,
        "module": MODULE,
        "kind": kind,
        "official_checkpoint_sha256": normalize_digest(official_checkpoint_sha256),
        "official_architecture": {
            "hidden": int(official.meta["hidden"]),
            "steps": int(official.meta["steps"]),
            "epochs": int(official.meta["epochs"]),
            "target_mean": float(official.meta["target_mean"]),
            "target_scale": float(official.meta["target_scale"]),
        },
        "preset": dict(preset),
        "params": dict(params),
        "evidence_class": "A_SIMULATED",
        **(dict(extra or {})),
    }, ensure_ascii=False, sort_keys=True)


def save_artifact(path: Path, payload: Mapping[str, Any]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    for key, value in payload.items():
        array = np.asarray(value)
        if array.dtype == object:
            raise Round4Error("制品数组不允许 object dtype: {}".format(key))
        arrays[str(key)] = array
    temp = target.with_name(target.name + ".tmp-{}".format(id(payload)))
    with temp.open("wb") as handle:
        np.savez(handle, **arrays)
    temp.replace(target)
    return sha256_file(target)


def load_artifact(path: Path) -> Dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def artifact_kind(path: Path) -> str:
    arrays = load_artifact(path)
    return str(np.asarray(arrays["kind"]).reshape(-1)[0])


def artifact_manifest(path: Path) -> Dict[str, Any]:
    arrays = load_artifact(path)
    return json.loads(str(np.asarray(arrays["manifest_json"]).reshape(-1)[0]))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read((1 << 20)), b""):
            digest.update(block)
    return digest.hexdigest()


def unitrel_predict(artifact: Mapping[str, np.ndarray],
                    features: Sequence[Sequence[float]],
                    sample_ids: Sequence[str]) -> np.ndarray:
    """官方 MLP + 整机相对特征残差校正（有界裁剪、非负 cycles）。"""

    base = mlp_predict_from_arrays(artifact, np.asarray(features, dtype=np.float64))
    baseline_cycles = int(np.asarray(artifact["baseline_cycles"]).reshape(-1)[0])
    design = unitrel_design(features, sample_ids, base,
                            baseline_cycles=baseline_cycles)
    correction = _ridge_predict(_ridge_subset(artifact), design)
    clip = float(np.asarray(artifact["clip_cycles"]).reshape(-1)[0])
    correction = np.clip(correction, -clip, clip)
    shrink = float(np.asarray(artifact["shrink"]).reshape(-1)[0])
    return np.maximum(0.0, base + shrink * correction)


def predict_with_artifact(path: Path,
                          features: Sequence[Sequence[float]],
                          sample_ids: Sequence[str]) -> np.ndarray:
    arrays = load_artifact(path)
    kind = str(np.asarray(arrays["kind"]).reshape(-1)[0])
    if kind in (KIND_RESIDUAL_RIDGE, KIND_RESIDUAL_HISTGB):
        return residual_predict(arrays, features)
    if kind == KIND_RESIDUAL_UNITREL:
        return unitrel_predict(arrays, features, sample_ids)
    if kind in (KIND_TEMPORAL_RIDGE, KIND_TEMPORAL_HISTGB):
        return temporal_predict(arrays, features, sample_ids)
    raise Round4Error("未知候选族: {}".format(kind))


# ---------------------------------------------------------------------------
# stream 扩展钩子
# ---------------------------------------------------------------------------


def _preset_kind(preset: Mapping[str, Any]) -> str:
    kind = str(preset.get("kind") or "")
    if kind not in KINDS:
        raise Round4Error("preset 缺少合法 kind: {!r}".format(preset.get("kind")))
    return kind


def _resolved_params(kind: str, preset: Mapping[str, Any]) -> Dict[str, Any]:
    params = dict(DEFAULT_PARAMS[kind])
    overrides = preset.get("params") or {}
    for key, value in dict(overrides).items():
        if key in ("kind", "custom_trainer_module", "custom_predictor_module"):
            continue
        params[str(key)] = value
    return params


def _fit_artifact(*, kind: str, preset: Mapping[str, Any],
                  features: np.ndarray, labels: np.ndarray,
                  sample_ids: Sequence[str],
                  official: OfficialMlpArtifact,
                  official_sha256: str) -> Tuple[Path, Dict[str, Any],
                                                 Dict[str, Any]]:
    """训练一个候选族，返回 (制品数组载荷, fit 摘要)。"""

    params = _resolved_params(kind, preset)
    base = official.predict(np.asarray(features, dtype=np.float64))
    labels = np.asarray(labels, dtype=np.float64)
    payload: Dict[str, Any] = dict(_official_arrays(official))
    payload["kind"] = np.asarray([kind])
    fit_summary: Dict[str, Any] = {
        "kind": kind,
        "n_fit_samples": int(len(features)),
        "fit_event_ids": None,
        "params": params,
        "official_mlp_train_rmse": float(np.sqrt(np.mean((base - labels) ** 2))),
    }
    if kind in (KIND_RESIDUAL_RIDGE, KIND_RESIDUAL_HISTGB):
        residual = labels - base
        payload.update(fit_residual_model(kind=kind, features=features,
                                          residual=residual, params=params))
        payload["shrink"] = np.asarray([float(params.get("shrink", 1.0))])
        candidate = np.maximum(0.0, base + float(params.get("shrink", 1.0)) *
                               _residual_from_payload(payload, features))
        fit_summary["train_rmse"] = float(np.sqrt(np.mean((candidate - labels) ** 2)))
        fit_summary["residual_target_std"] = float(np.std(residual))
    elif kind == KIND_RESIDUAL_UNITREL:
        residual = labels - base
        baseline_cycles = int(params.get("baseline_cycles", 10))
        design = unitrel_design(features, sample_ids, base,
                                baseline_cycles=baseline_cycles)
        model = _ridge_fit(design, residual, alpha=float(params.get("alpha", 10.0)))
        payload["res_mu"] = model["mu"]
        payload["res_scale"] = model["scale"]
        payload["res_coef"] = model["coef"]
        payload["shrink"] = np.asarray([float(params.get("shrink", 1.0))])
        payload["clip_cycles"] = np.asarray([float(params.get("clip_cycles", 5.0))])
        payload["baseline_cycles"] = np.asarray([float(baseline_cycles)])
        correction = _ridge_predict(_ridge_subset(payload), design)
        clip = float(params.get("clip_cycles", 5.0))
        correction = np.clip(correction, -clip, clip)
        candidate = np.maximum(0.0, base +
                               float(params.get("shrink", 1.0)) * correction)
        fit_summary["train_rmse"] = float(np.sqrt(np.mean((candidate - labels) ** 2)))
        fit_summary["residual_target_std"] = float(np.std(residual))
        fit_summary["clip_cycles"] = clip
        fit_summary["baseline_cycles"] = baseline_cycles
    elif kind in (KIND_TEMPORAL_RIDGE, KIND_TEMPORAL_HISTGB):
        payload.update(fit_temporal_model(kind=kind, features=features,
                                          labels=labels,
                                          sample_ids=sample_ids, params=params))
        candidate = predict_temporal_payload(payload, features, sample_ids)
        fit_summary["train_rmse"] = float(np.sqrt(np.mean((candidate - labels) ** 2)))
    else:
        raise Round4Error("未知候选族: {}".format(kind))
    payload["manifest_json"] = np.asarray([_manifest_json(
        kind, official=official, official_checkpoint_sha256=official_sha256,
        preset=preset, params=params, extra={"fit_summary": fit_summary})])
    return payload, fit_summary


def _residual_from_payload(payload: Mapping[str, np.ndarray],
                           features: np.ndarray) -> np.ndarray:
    kind = str(np.asarray(payload["kind"]).reshape(-1)[0])
    x = np.asarray(features, dtype=np.float64)
    if kind == KIND_RESIDUAL_RIDGE:
        return _ridge_predict(_ridge_subset(payload), x)
    if kind == KIND_RESIDUAL_HISTGB:
        return np.asarray(_unpickle(payload["model_pickle"]).predict(x),
                          dtype=np.float64)
    raise Round4Error("未知残差候选族: {}".format(kind))


def predict_temporal_payload(payload: Mapping[str, np.ndarray],
                             features: Sequence[Sequence[float]],
                             sample_ids: Sequence[str]) -> np.ndarray:
    summary = summary_matrix(features, sample_ids)
    kind = str(np.asarray(payload["kind"]).reshape(-1)[0])
    if kind == KIND_TEMPORAL_RIDGE:
        values = _ridge_predict(_ridge_subset(payload, prefix="t_"), summary)
    elif kind == KIND_TEMPORAL_HISTGB:
        values = np.asarray(_unpickle(payload["model_pickle"]).predict(summary),
                            dtype=np.float64)
    else:
        raise Round4Error("未知时序候选族: {}".format(kind))
    return np.maximum(0.0, values)


def train_candidate(driver: Any, *, base: Any,
                    fit_samples: Sequence[Any],
                    preset: Mapping[str, Any], out_dir: Any,
                    candidate_id: str, round_index: int) -> Any:
    """stream 扩展训练钩子：训练残差/时序候选并落盘自包含制品。"""

    from zhixun_engine.harness.live_stream import CandidateArtifact

    kind = _preset_kind(preset)
    official = official_artifact(driver)
    facts = driver.facts()
    official_sha = str(facts["checkpoint"]["sha256"])
    if not fit_samples:
        raise Round4Error("候选训练缺少获准拟合样本")
    features = np.asarray([[float(v) for v in sample.features]
                           for sample in fit_samples], dtype=np.float64)
    labels = np.asarray([float(sample.label) for sample in fit_samples],
                        dtype=np.float64)
    sample_ids = [str(sample.sample_id) for sample in fit_samples]
    if features.shape[1] != FEATURE_COUNT:
        raise Round4Error("拟合特征维度不是 24")
    payload, fit_summary = _fit_artifact(
        kind=kind, preset=preset, features=features, labels=labels,
        sample_ids=sample_ids, official=official,
        official_sha256=official_sha)
    fit_summary["fit_event_ids"] = sorted({sample.source_event_id
                                           for sample in fit_samples})
    payload["manifest_json"] = np.asarray([_manifest_json(
        kind, official=official, official_checkpoint_sha256=official_sha,
        preset=preset, params=_resolved_params(kind, preset),
        extra={"fit_summary": fit_summary})])
    work = Path(out_dir) / candidate_id
    artifact_path = work / "model" / "candidate.npz"
    sha = save_artifact(artifact_path, payload)
    digests = {
        "parent_sha256": normalize_digest(str(base.sha256)),
        "trainer": "engine_rul.round4.{}.{}".format(kind, MODULE),
        "kind": kind,
        "official_checkpoint_sha256": normalize_digest(official_sha),
        "artifact_format": SCHEMA,
    }
    if kind in (KIND_RESIDUAL_HISTGB, KIND_TEMPORAL_HISTGB):
        digests["sklearn_version"] = _sklearn_version()
    meta = {
        "custom_predictor_module": MODULE,
        "kind": kind,
        "round4_schema": SCHEMA,
        "preset_id": preset.get("preset_id"),
        "params": _resolved_params(kind, preset),
        "steps": 0,
        "epochs": 0,
    }
    return CandidateArtifact(
        candidate_id=candidate_id,
        artifact_path=str(artifact_path),
        sha256=sha,
        steps=0,
        digests=digests,
        fit_summary=fit_summary,
        meta=meta,
    )


def predict(driver: Any, *, model: Any,
            features: Sequence[Sequence[float]],
            sample_ids: Sequence[str], scratch_dir: Any) -> Any:
    """stream 扩展预测钩子：按制品自描述加载并预测（非负 cycles）。"""

    from zhixun_engine.harness.live_stream import ArmPrediction

    path = Path(model.artifact_path)
    if not path.is_file():
        raise Round4Error("候选制品不存在: {}".format(path))
    actual = sha256_file(path)
    if normalize_digest(str(model.sha256)) != actual:
        raise Round4Error("候选制品 sha256 与状态机记录不一致: {} != {}".format(
            actual, model.sha256))
    manifest = artifact_manifest(path)
    if manifest.get("module") != MODULE:
        raise Round4Error("候选制品模块标识非法: {}".format(manifest.get("module")))
    values = predict_with_artifact(path, features, sample_ids)
    if len(values) != len(features):
        raise Round4Error("候选预测行数与输入不一致")
    if not np.all(np.isfinite(values)):
        raise Round4Error("候选预测含非有限值")
    return ArmPrediction(
        task_type="regression",
        values=[float(value) for value in values],
        unit=str(driver.unit_label),
        extra={"rows": int(len(values)),
               "sample_ids": [str(item) for item in sample_ids],
               "round4_kind": manifest.get("kind")},
    )


__all__ = [
    "SCHEMA", "MODULE", "FEATURE_COUNT", "WINDOW_WIDTH", "SUMMARY_DIM",
    "KINDS", "DEFAULT_PARAMS",
    "KIND_RESIDUAL_RIDGE", "KIND_RESIDUAL_HISTGB", "KIND_RESIDUAL_UNITREL",
    "KIND_TEMPORAL_RIDGE", "KIND_TEMPORAL_HISTGB",
    "Round4Error",
    "official_artifact", "mlp_predict", "mlp_predict_from_arrays",
    "fit_residual_model", "residual_predict", "residual_correction",
    "summary_matrix", "fit_temporal_model", "temporal_predict",
    "unit_relative_features", "unitrel_design", "unitrel_predict",
    "save_artifact", "load_artifact", "artifact_kind", "artifact_manifest",
    "predict_with_artifact", "train_candidate", "predict",
    "predict_temporal_payload", "sha256_file", "normalize_digest",
]
