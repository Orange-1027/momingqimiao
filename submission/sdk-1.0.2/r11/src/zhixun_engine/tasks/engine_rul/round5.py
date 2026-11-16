"""第五轮发动机 C-RUL 候选族（工况感知特征 + 30 周期 HistGB 在线化）。

本模块是 ``tasks/regression_stream_driver`` 第五轮扩展钩子的发动机实现，
与离线因果回放脚本 ``scripts/run_engine_round5_replay.py`` **共用同一份**
拟合/预测代码（``fit_candidate_payload`` / ``predict_payload``），避免
“离线好看、流内变样”。

第五轮新增候选族（``preset.kind``）
-----------------------------------
- ``temporal_histgb_cond``：**工况感知** 30 周期因果窗口摘要 + HistGB。
  工况识别只用推理时可得 ``settings[0..2]``（原始第 3-5 列）在**拟合侧**
  （init_fit + 已评分事件）做确定性 k-means（k<=6，random_state=42）；
  逐周期分配到最近工况中心，21 个传感器按**该工况**的拟合侧均值/尺度归一化，
  再拼 6 维工况 one-hot（固定 6 槽，保证维度稳定），最后按整机构因果 30 周期
  摘要（27 特征 × 7 统计 + valid_len + is_short = 191 维）→ HistGB。
  只使用推理时可得信息，不使用任何标签做工况识别/归一化，不使用 test/RUL。
- ``residual_ridge_unitrel_cond``：第四轮整机相对特征残差 Ridge（clip5）+
  工况 one-hot（24 维相对特征 + 6 工况 + 预测通道 = 31 维设计矩阵），
  有界校正幅度不变（clip_cycles）。

既有族（``temporal_histgb`` / ``temporal_ridge`` / ``residual_*_unitrel``）
通过本模块的 ``fit_candidate_payload`` 委托给 ``round4`` 实现（同一套因果
窗口/制品语义），因此 r5 stream 配置可以把 ``fit_rule.custom_trainer_module``
统一指向本模块，再由 preset ``kind`` 分派。

边界（与第四轮一致）：只读 raw ``train_FD00x.txt``；官方 ``test_FD00x`` /
``RUL_FD00x`` 从不打开；FD003 86-100 只做门控；证据类别 ``A_SIMULATED``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.core.task_contract import OfficialMlpArtifact
from zhixun_engine.tasks.engine_rul import round4

SCHEMA = "zxe-engine-round5-candidate/1.0"
MODULE = "zhixun_engine.tasks.engine_rul.round5"

FEATURE_COUNT = round4.FEATURE_COUNT
SETTINGS_SLICE = slice(21, 24)
SENSOR_SLICE = slice(0, 21)
WINDOW_WIDTH = round4.WINDOW_WIDTH
N_CONDITION_SLOTS = 6
COND_SEED = 42

KIND_TEMPORAL_HISTGB_COND = "temporal_histgb_cond"
KIND_RESIDUAL_UNITREL_COND = "residual_ridge_unitrel_cond"
KIND_TEMPORAL_HISTGB_COND_RESIDUAL = "temporal_histgb_cond_residual"
COND_KINDS = (KIND_TEMPORAL_HISTGB_COND, KIND_RESIDUAL_UNITREL_COND,
              KIND_TEMPORAL_HISTGB_COND_RESIDUAL)
ALL_KINDS = tuple(round4.KINDS) + COND_KINDS

# 工况感知 27 特征（21 归一化传感器 + 6 工况 one-hot）的 30 周期摘要维度
COND_FEATURE_COUNT = 21 + N_CONDITION_SLOTS
COND_SUMMARY_DIM = COND_FEATURE_COUNT * len(round4.SUMMARY_STATS) + 2  # 191

DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
    # 与 r4 temporal_histgb 完全同参，唯一改动=输入特征（工况感知 191 维）
    KIND_TEMPORAL_HISTGB_COND: {"max_iter": 200, "max_depth": 6,
                                "learning_rate": 0.1, "min_samples_leaf": 50,
                                "l2_regularization": 1.0, "random_state": 42,
                                "window": WINDOW_WIDTH,
                                "n_conditions": N_CONDITION_SLOTS},
    # 与 r4 unitrel clip5 同参，唯一改动=设计矩阵增加工况 one-hot（31 维）
    KIND_RESIDUAL_UNITREL_COND: {"alpha": 10.0, "shrink": 1.0,
                                 "clip_cycles": 5.0, "baseline_cycles": 10,
                                 "n_conditions": N_CONDITION_SLOTS},
    # 推理侧工况内校正（不改 base）：官方 MLP 输出 + 工况感知 30 周期摘要
    # HistGB 残差校正（有界 clip_cycles）；base 恒为官方 checkpoint。
    KIND_TEMPORAL_HISTGB_COND_RESIDUAL: {
        "max_iter": 200, "max_depth": 6, "learning_rate": 0.1,
        "min_samples_leaf": 50, "l2_regularization": 1.0, "random_state": 42,
        "window": WINDOW_WIDTH, "n_conditions": N_CONDITION_SLOTS,
        "clip_cycles": 25.0,
    },
}
COND_RESIDUAL_AUG_DIM = COND_SUMMARY_DIM + 1  # + base_pred/100 通道


class Round5Error(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 工况识别（只用 settings，无标签）
# ---------------------------------------------------------------------------


def _as_features(features: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray([[float(v) for v in row] for row in features],
                        dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise Round5Error("特征矩阵形状非法: {}".format(matrix.shape))
    return matrix


def settings_matrix(features: Sequence[Sequence[float]]) -> np.ndarray:
    return _as_features(features)[:, SETTINGS_SLICE]


def fit_condition_model(features: Sequence[Sequence[float]], *,
                        n_conditions: int = N_CONDITION_SLOTS,
                        ) -> Dict[str, np.ndarray]:
    """拟合侧（init_fit + 已评分事件）工况识别模型；只用 settings。

    返回制品数组：``cond_centroids``(K,3)、``cond_sensor_mean``(K,21)、
    ``cond_sensor_scale``(K,21)、``cond_n_slots``(1,)。K<=n_conditions，
    单工况拟合时 K=1（one-hot 仍占 6 槽，其余槽为 0）。
    """

    matrix = _as_features(features)
    settings = matrix[:, SETTINGS_SLICE]
    rounded = np.unique(np.round(settings, 1), axis=0)
    k = int(min(max(1, int(n_conditions)), max(1, len(rounded))))
    if k <= 1:
        centroids = settings.mean(axis=0, keepdims=True)
        labels = np.zeros(len(settings), dtype=np.int64)
    else:
        from sklearn.cluster import KMeans

        model = KMeans(n_clusters=k, random_state=COND_SEED, n_init=10)
        labels = np.asarray(model.fit_predict(settings), dtype=np.int64)
        centroids = np.asarray(model.cluster_centers_, dtype=np.float64)
        # 确定性排序：按 altitude/Mach/TRA 字典序重排，保证 one-hot 槽位稳定
        order = np.lexsort((centroids[:, 2], centroids[:, 1], centroids[:, 0]))
        remap = {int(old): int(new) for new, old in enumerate(order)}
        centroids = centroids[order]
        labels = np.asarray([remap[int(value)] for value in labels], dtype=np.int64)
    sensors = matrix[:, SENSOR_SLICE]
    mean = np.zeros((k, 21), dtype=np.float64)
    scale = np.zeros((k, 21), dtype=np.float64)
    for index in range(k):
        rows = sensors[labels == index]
        if not len(rows):
            raise Round5Error("工况簇 {} 为空，无法拟合归一化统计".format(index))
        mean[index] = rows.mean(axis=0)
        scale[index] = rows.std(axis=0)
    scale = np.maximum(scale, 1e-9)
    return {
        "cond_centroids": centroids,
        "cond_sensor_mean": mean,
        "cond_sensor_scale": scale,
        "cond_n_slots": np.asarray([N_CONDITION_SLOTS], dtype=np.int64),
        "cond_n_clusters": np.asarray([k], dtype=np.int64),
    }


def assign_conditions(features: Sequence[Sequence[float]],
                      condition_model: Mapping[str, np.ndarray]) -> np.ndarray:
    matrix = _as_features(features)
    settings = matrix[:, SETTINGS_SLICE]
    centroids = np.asarray(condition_model["cond_centroids"],
                           dtype=np.float64)
    distance = ((settings[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(distance, axis=1).astype(np.int64)


def condition_features(features: Sequence[Sequence[float]],
                       condition_model: Mapping[str, np.ndarray]
                       ) -> np.ndarray:
    """逐周期工况特征：21 归一化传感器 + 6 槽工况 one-hot（只读 settings）。"""

    matrix = _as_features(features)
    labels = assign_conditions(matrix, condition_model)
    mean = np.asarray(condition_model["cond_sensor_mean"], dtype=np.float64)
    scale = np.asarray(condition_model["cond_sensor_scale"], dtype=np.float64)
    sensors = (matrix[:, SENSOR_SLICE] - mean[labels]) / scale[labels]
    onehot = np.zeros((len(matrix), N_CONDITION_SLOTS), dtype=np.float64)
    slots = np.minimum(labels, N_CONDITION_SLOTS - 1)
    onehot[np.arange(len(matrix)), slots] = 1.0
    return np.hstack([sensors, onehot])


# ---------------------------------------------------------------------------
# 通用 30 周期因果窗口摘要（特征数可参数化；语义与 round4/window.py 一致）
# ---------------------------------------------------------------------------


def unit_summaries_generic(values: np.ndarray, *,
                           width: int = WINDOW_WIDTH) -> np.ndarray:
    """一台整机完整轨迹的逐周期因果窗口摘要，(T, F*7+2)。

    与 ``round4._unit_summaries`` 同一算法，仅把特征维数参数化以便
    工况感知特征（27 维）复用；24 维输入时与 round4 实现逐元素一致。
    """

    matrix = np.asarray(values, dtype=np.float64)
    count, feature_count = matrix.shape
    if not count:
        raise Round5Error("空轨迹无法构窗")
    stats = len(round4.SUMMARY_STATS)
    dim = feature_count * stats + 2
    window = np.minimum(width, np.arange(1, count + 1))
    start = np.arange(1, count + 1) - window
    padded = np.vstack([np.zeros((width - 1, feature_count)), matrix])
    padded_min = np.vstack([np.full((width - 1, feature_count), np.inf),
                            matrix])
    padded_max = np.vstack([np.full((width - 1, feature_count), -np.inf),
                            matrix])
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, width, axis=0)  # (T, F, width)
    windows_min = np.lib.stride_tricks.sliding_window_view(
        padded_min, width, axis=0)
    windows_max = np.lib.stride_tricks.sliding_window_view(
        padded_max, width, axis=0)
    positions = np.arange(width)[None, :]
    mask = positions >= (width - window)[:, None]
    mask3 = mask[:, None, :]
    valid_minimum = windows_min.min(axis=2)
    valid_maximum = windows_max.max(axis=2)
    last = matrix
    first = matrix[start]
    delta = last - first
    masked = windows * mask3
    mean = masked.sum(axis=2) / window[:, None]
    deviations = (windows - mean[:, :, None]) * mask3
    variance = (deviations * deviations).sum(axis=2) / window[:, None]
    std = np.sqrt(np.maximum(0.0, variance))
    relative_index = np.maximum(
        0.0, positions - (width - window)[:, None]).astype(np.float64)
    relative_index3 = relative_index[:, None, :]
    sum_uv = (relative_index3 * windows * mask3).sum(axis=2)
    sum_u = (relative_index * mask).sum(axis=1)
    sum_u2 = ((relative_index * relative_index) * mask).sum(axis=1)
    denominator = sum_u2 - sum_u * sum_u / window
    numerator = sum_uv - sum_u[:, None] * mean
    slope = np.zeros_like(mean)
    usable = window > 1
    slope[usable] = numerator[usable] / denominator[usable][:, None]
    output = np.empty((count, dim), dtype=np.float64)
    for feature in range(feature_count):
        base = feature * stats
        output[:, base + 0] = mean[:, feature]
        output[:, base + 1] = std[:, feature]
        output[:, base + 2] = valid_minimum[:, feature]
        output[:, base + 3] = valid_maximum[:, feature]
        output[:, base + 4] = last[:, feature]
        output[:, base + 5] = slope[:, feature]
        output[:, base + 6] = delta[:, feature]
    output[:, stats * feature_count] = window.astype(np.float64)
    output[:, stats * feature_count + 1] = (window < width).astype(np.float64)
    return output


def parse_sample_id(sample_id: str) -> Tuple[str, int]:
    return round4.parse_sample_id(sample_id)


def window_summary_matrix(values: np.ndarray, sample_ids: Sequence[str],
                          *, width: int = WINDOW_WIDTH) -> np.ndarray:
    if len(values) != len(sample_ids):
        raise Round5Error("样本 id 数与特征行数不一致")
    groups: Dict[str, List[Tuple[int, int]]] = {}
    for index, sample_id in enumerate(sample_ids):
        unit, cycle = parse_sample_id(sample_id)
        groups.setdefault(unit, []).append((cycle, index))
    feature_count = values.shape[1]
    output = np.empty((len(values), feature_count * len(round4.SUMMARY_STATS) + 2),
                      dtype=np.float64)
    for unit in sorted(groups):
        items = sorted(groups[unit], key=lambda item: item[0])
        cycles = [item[0] for item in items]
        if cycles != list(range(1, len(cycles) + 1)):
            raise Round5Error(
                "整机 {} 周期不是从 1 连续（{}..{}），拒绝构窗".format(
                    unit, cycles[0], cycles[-1]))
        indices = [item[1] for item in items]
        output[indices] = unit_summaries_generic(values[indices], width=width)
    return output


# ---------------------------------------------------------------------------
# 工况感知候选：拟合 / 预测
# ---------------------------------------------------------------------------


def _histgb(params: Mapping[str, Any]):
    return round4._histgb(params)


def _pickle_array(model: Any) -> np.ndarray:
    return round4._pickle_array(model)


def _unpickle(array: np.ndarray) -> Any:
    return round4._unpickle(array)


def fit_cond_temporal(*, features: np.ndarray, labels: np.ndarray,
                      sample_ids: Sequence[str],
                      params: Mapping[str, Any]) -> Dict[str, Any]:
    condition_model = fit_condition_model(
        features, n_conditions=int(params.get("n_conditions",
                                               N_CONDITION_SLOTS)))
    values = condition_features(features, condition_model)
    summary = window_summary_matrix(
        values, sample_ids, width=int(params.get("window", WINDOW_WIDTH)))
    if summary.shape[1] != COND_SUMMARY_DIM:
        raise Round5Error("工况感知摘要维度异常: {}".format(summary.shape))
    model = _histgb(params)
    model.fit(summary, np.asarray(labels, dtype=np.float64))
    payload: Dict[str, Any] = {
        "kind": np.asarray([KIND_TEMPORAL_HISTGB_COND]),
        "params_json": np.asarray([json.dumps(dict(params), ensure_ascii=False,
                                              sort_keys=True)]),
        "model_pickle": _pickle_array(model),
        "sklearn_version": np.asarray([round4._sklearn_version()]),
    }
    payload.update(condition_model)
    return payload


def predict_cond_temporal(payload: Mapping[str, np.ndarray],
                          features: Sequence[Sequence[float]],
                          sample_ids: Sequence[str],
                          ) -> np.ndarray:
    matrix = _as_features(features)
    params = json.loads(str(np.asarray(payload["params_json"]).reshape(-1)[0]))
    values = condition_features(matrix, payload)
    summary = window_summary_matrix(
        values, sample_ids, width=int(params.get("window", WINDOW_WIDTH)))
    model = _unpickle(payload["model_pickle"])
    predicted = np.asarray(model.predict(summary), dtype=np.float64)
    if not np.all(np.isfinite(predicted)):
        raise Round5Error("工况感知时序候选预测含非有限值")
    return np.maximum(0.0, predicted)


def _cond_summary_with_base(features: np.ndarray,
                            sample_ids: Sequence[str],
                            condition_model: Mapping[str, np.ndarray],
                            base: np.ndarray,
                            *, width: int = WINDOW_WIDTH) -> np.ndarray:
    """工况感知摘要（191 维）+ 官方 base 预测通道（base/100）= 192 维。"""

    values = condition_features(features, condition_model)
    summary = window_summary_matrix(values, sample_ids, width=width)
    scaled = np.asarray(base, dtype=np.float64).reshape(-1, 1) / \
        round4.UNITREL_PREDICTION_SCALE
    augmented = np.hstack([summary, scaled])
    if augmented.shape[1] != COND_RESIDUAL_AUG_DIM:
        raise Round5Error("工况感知残差设计维度异常: {}".format(
            augmented.shape))
    return augmented


def fit_cond_temporal_residual(*, features: np.ndarray, labels: np.ndarray,
                               sample_ids: Sequence[str],
                               official: OfficialMlpArtifact,
                               params: Mapping[str, Any]) -> Dict[str, Any]:
    """推理侧工况内校正：官方 MLP 输出 + 工况感知摘要 HistGB 残差（有界）。"""

    matrix = _as_features(features)
    base = np.asarray(official.predict(matrix), dtype=np.float64)
    condition_model = fit_condition_model(
        matrix, n_conditions=int(params.get("n_conditions",
                                            N_CONDITION_SLOTS)))
    design = _cond_summary_with_base(
        matrix, sample_ids, condition_model, base,
        width=int(params.get("window", WINDOW_WIDTH)))
    model = _histgb(params)
    model.fit(design, np.asarray(labels, dtype=np.float64) - base)
    payload: Dict[str, Any] = dict(round4._official_arrays(official))
    payload.update({
        "kind": np.asarray([KIND_TEMPORAL_HISTGB_COND_RESIDUAL]),
        "params_json": np.asarray([json.dumps(dict(params), ensure_ascii=False,
                                              sort_keys=True)]),
        "model_pickle": _pickle_array(model),
        "sklearn_version": np.asarray([round4._sklearn_version()]),
        "clip_cycles": np.asarray([float(params.get("clip_cycles", 25.0))]),
    })
    payload.update(condition_model)
    return payload


def predict_cond_temporal_residual(payload: Mapping[str, np.ndarray],
                                   features: Sequence[Sequence[float]],
                                   sample_ids: Sequence[str]) -> np.ndarray:
    matrix = _as_features(features)
    params = json.loads(str(np.asarray(payload["params_json"]).reshape(-1)[0]))
    base = round4.mlp_predict_from_arrays(payload, matrix)
    design = _cond_summary_with_base(
        matrix, sample_ids, payload, base,
        width=int(params.get("window", WINDOW_WIDTH)))
    correction = np.asarray(_unpickle(payload["model_pickle"]).predict(design),
                            dtype=np.float64)
    clip = float(np.asarray(payload["clip_cycles"]).reshape(-1)[0])
    correction = np.clip(correction, -clip, clip)
    values = np.maximum(0.0, base + correction)
    if not np.all(np.isfinite(values)):
        raise Round5Error("工况感知残差候选预测含非有限值")
    return values


def unitrel_cond_design(features: Sequence[Sequence[float]],
                        sample_ids: Sequence[str],
                        predictions: Sequence[float],
                        condition_model: Mapping[str, np.ndarray],
                        baseline_cycles: int = 10) -> np.ndarray:
    matrix = _as_features(features)
    relative = round4.unit_relative_features(matrix, sample_ids,
                                             baseline_cycles)
    labels = assign_conditions(matrix, condition_model)
    onehot = np.zeros((len(matrix), N_CONDITION_SLOTS), dtype=np.float64)
    slots = np.minimum(labels, N_CONDITION_SLOTS - 1)
    onehot[np.arange(len(matrix)), slots] = 1.0
    scaled = np.asarray([[float(value) for value in predictions]],
                        dtype=np.float64).reshape(-1, 1) / round4.UNITREL_PREDICTION_SCALE
    return np.hstack([relative, onehot, scaled])


def fit_cond_residual(*, features: np.ndarray, labels: np.ndarray,
                      sample_ids: Sequence[str], official: OfficialMlpArtifact,
                      params: Mapping[str, Any]) -> Dict[str, Any]:
    matrix = _as_features(features)
    base = np.asarray(official.predict(matrix), dtype=np.float64)
    condition_model = fit_condition_model(
        matrix, n_conditions=int(params.get("n_conditions",
                                            N_CONDITION_SLOTS)))
    design = unitrel_cond_design(
        matrix, sample_ids, base, condition_model,
        baseline_cycles=int(params.get("baseline_cycles", 10)))
    residual = np.asarray(labels, dtype=np.float64) - base
    model = round4._ridge_fit(design, residual,
                              alpha=float(params.get("alpha", 10.0)))
    payload: Dict[str, Any] = dict(round4._official_arrays(official))
    payload.update({
        "kind": np.asarray([KIND_RESIDUAL_UNITREL_COND]),
        "params_json": np.asarray([json.dumps(dict(params), ensure_ascii=False,
                                              sort_keys=True)]),
        "res_mu": model["mu"],
        "res_scale": model["scale"],
        "res_coef": model["coef"],
        "shrink": np.asarray([float(params.get("shrink", 1.0))]),
        "clip_cycles": np.asarray([float(params.get("clip_cycles", 5.0))]),
        "baseline_cycles": np.asarray([float(params.get("baseline_cycles", 10))]),
    })
    payload.update(condition_model)
    return payload


def predict_cond_residual(payload: Mapping[str, np.ndarray],
                          features: Sequence[Sequence[float]],
                          sample_ids: Sequence[str]) -> np.ndarray:
    matrix = _as_features(features)
    base = round4.mlp_predict_from_arrays(payload, matrix)
    baseline_cycles = int(np.asarray(
        payload["baseline_cycles"]).reshape(-1)[0])
    design = unitrel_cond_design(matrix, sample_ids, base, payload,
                                 baseline_cycles=baseline_cycles)
    correction = round4._ridge_predict(round4._ridge_subset(payload), design)
    clip = float(np.asarray(payload["clip_cycles"]).reshape(-1)[0])
    correction = np.clip(correction, -clip, clip)
    shrink = float(np.asarray(payload["shrink"]).reshape(-1)[0])
    return np.maximum(0.0, base + shrink * correction)


# ---------------------------------------------------------------------------
# 统一 拟合/预测 分发（离线回放与流内共用）
# ---------------------------------------------------------------------------


def resolved_params(kind: str, preset: Mapping[str, Any]) -> Dict[str, Any]:
    if kind in round4.KINDS:
        return round4._resolved_params(kind, preset)
    if kind not in COND_KINDS:
        raise Round5Error("未知候选族: {}".format(kind))
    params = dict(DEFAULT_PARAMS[kind])
    for key, value in dict(preset.get("params") or {}).items():
        if key in ("kind", "custom_trainer_module", "custom_predictor_module"):
            continue
        params[str(key)] = value
    return params


def fit_candidate_payload(*, kind: str, features: np.ndarray,
                          labels: np.ndarray, sample_ids: Sequence[str],
                          official: OfficialMlpArtifact,
                          official_sha256: str,
                          preset: Mapping[str, Any]
                          ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """拟合一个候选族，返回 (制品载荷, fit 摘要)。

    第四轮既有族委托 ``round4._fit_artifact``（同一实现）；第五轮工况感知族
    在本模块实现。两条路径都只使用传入的获批拟合样本（init_fit + 已评分事件）。
    """

    params = resolved_params(kind, preset)
    matrix = _as_features(features)
    target = np.asarray(labels, dtype=np.float64)
    if kind in round4.KINDS:
        delegate_preset = dict(preset)
        delegate_preset["params"] = dict(params)
        payload, fit_summary = round4._fit_artifact(
            kind=kind, preset=delegate_preset, features=matrix, labels=target,
            sample_ids=sample_ids, official=official,
            official_sha256=official_sha256)
        return payload, fit_summary
    if kind == KIND_TEMPORAL_HISTGB_COND:
        payload = fit_cond_temporal(features=matrix, labels=target,
                                    sample_ids=sample_ids, params=params)
        predicted = predict_payload(payload, matrix, sample_ids)
        fit_summary = {
            "kind": kind,
            "n_fit_samples": int(len(matrix)),
            "params": params,
            "train_rmse": float(np.sqrt(np.mean((predicted - target) ** 2))),
            "feature_dim": int(COND_SUMMARY_DIM),
            "n_conditions": int(np.asarray(
                payload["cond_n_clusters"]).reshape(-1)[0]),
        }
        return payload, fit_summary
    if kind == KIND_RESIDUAL_UNITREL_COND:
        payload = fit_cond_residual(features=matrix, labels=target,
                                    sample_ids=sample_ids, official=official,
                                    params=params)
        base = np.asarray(official.predict(matrix), dtype=np.float64)
        predicted = predict_payload(payload, matrix, sample_ids)
        fit_summary = {
            "kind": kind,
            "n_fit_samples": int(len(matrix)),
            "params": params,
            "train_rmse": float(np.sqrt(np.mean((predicted - target) ** 2))),
            "official_mlp_train_rmse": float(
                np.sqrt(np.mean((base - target) ** 2))),
            "residual_target_std": float(np.std(target - base)),
            "clip_cycles": float(params.get("clip_cycles", 5.0)),
            "baseline_cycles": int(params.get("baseline_cycles", 10)),
            "n_conditions": int(np.asarray(
                payload["cond_n_clusters"]).reshape(-1)[0]),
        }
        return payload, fit_summary
    if kind == KIND_TEMPORAL_HISTGB_COND_RESIDUAL:
        payload = fit_cond_temporal_residual(
            features=matrix, labels=target, sample_ids=sample_ids,
            official=official, params=params)
        base = np.asarray(official.predict(matrix), dtype=np.float64)
        predicted = predict_payload(payload, matrix, sample_ids)
        fit_summary = {
            "kind": kind,
            "n_fit_samples": int(len(matrix)),
            "params": params,
            "train_rmse": float(np.sqrt(np.mean((predicted - target) ** 2))),
            "official_mlp_train_rmse": float(
                np.sqrt(np.mean((base - target) ** 2))),
            "residual_target_std": float(np.std(target - base)),
            "clip_cycles": float(params.get("clip_cycles", 25.0)),
            "feature_dim": int(COND_RESIDUAL_AUG_DIM),
            "n_conditions": int(np.asarray(
                payload["cond_n_clusters"]).reshape(-1)[0]),
        }
        return payload, fit_summary
    raise Round5Error("未知候选族: {}".format(kind))


def predict_payload(payload: Mapping[str, np.ndarray],
                    features: Sequence[Sequence[float]],
                    sample_ids: Sequence[str]) -> np.ndarray:
    kind = str(np.asarray(payload["kind"]).reshape(-1)[0])
    if kind == KIND_TEMPORAL_HISTGB_COND:
        return predict_cond_temporal(payload, features, sample_ids)
    if kind == KIND_RESIDUAL_UNITREL_COND:
        return predict_cond_residual(payload, features, sample_ids)
    if kind == KIND_TEMPORAL_HISTGB_COND_RESIDUAL:
        return predict_cond_temporal_residual(payload, features, sample_ids)
    if kind in (round4.KIND_RESIDUAL_RIDGE, round4.KIND_RESIDUAL_HISTGB):
        return round4.residual_predict(payload, features)
    if kind == round4.KIND_RESIDUAL_UNITREL:
        return round4.unitrel_predict(payload, features, sample_ids)
    if kind in (round4.KIND_TEMPORAL_RIDGE, round4.KIND_TEMPORAL_HISTGB):
        return round4.predict_temporal_payload(payload, features, sample_ids)
    raise Round5Error("未知候选族: {}".format(kind))


def _manifest_json(kind: str, *, preset: Mapping[str, Any],
                   params: Mapping[str, Any],
                   fit_summary: Mapping[str, Any],
                   official_sha256: Optional[str] = None) -> str:
    return json.dumps({
        "schema": SCHEMA,
        "module": MODULE,
        "kind": kind,
        "official_checkpoint_sha256": (round4.normalize_digest(official_sha256)
                                       if official_sha256 else None),
        "preset": dict(preset),
        "params": dict(params),
        "fit_summary": dict(fit_summary),
        "evidence_class": "A_SIMULATED",
    }, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# stream 扩展钩子
# ---------------------------------------------------------------------------


def train_candidate(driver: Any, *, base: Any,
                    fit_samples: Sequence[Any],
                    preset: Mapping[str, Any], out_dir: Any,
                    candidate_id: str, round_index: int) -> Any:
    """stream 扩展训练钩子：按 preset kind 分派。"""

    from zhixun_engine.harness.live_stream import CandidateArtifact

    kind = str(preset.get("kind") or "")
    if kind in round4.KINDS:
        # 既有族完全委托 round4（制品/manifest/predict 钩子都不变）
        return round4.train_candidate(
            driver, base=base, fit_samples=fit_samples, preset=preset,
            out_dir=out_dir, candidate_id=candidate_id,
            round_index=round_index)
    if kind not in COND_KINDS:
        raise Round5Error("preset 缺少合法 kind: {!r}".format(kind))
    official = round4.official_artifact(driver)
    facts = driver.facts()
    official_sha = str(facts["checkpoint"]["sha256"])
    if not fit_samples:
        raise Round5Error("候选训练缺少获准拟合样本")
    features = np.asarray([[float(v) for v in sample.features]
                           for sample in fit_samples], dtype=np.float64)
    labels = np.asarray([float(sample.label) for sample in fit_samples],
                        dtype=np.float64)
    sample_ids = [str(sample.sample_id) for sample in fit_samples]
    payload, fit_summary = fit_candidate_payload(
        kind=kind, features=features, labels=labels, sample_ids=sample_ids,
        official=official, official_sha256=official_sha, preset=preset)
    fit_summary["fit_event_ids"] = sorted({sample.source_event_id
                                           for sample in fit_samples})
    params = resolved_params(kind, preset)
    payload["manifest_json"] = np.asarray([_manifest_json(
        kind, preset=preset, params=params, fit_summary=fit_summary,
        official_sha256=official_sha)])
    work = Path(out_dir) / candidate_id
    artifact_path = work / "model" / "candidate.npz"
    sha = round4.save_artifact(artifact_path, payload)
    digests = {
        "parent_sha256": round4.normalize_digest(str(base.sha256)),
        "trainer": "engine_rul.round5.{}.{}".format(kind, MODULE),
        "kind": kind,
        "official_checkpoint_sha256": round4.normalize_digest(official_sha),
        "artifact_format": SCHEMA,
        "sklearn_version": round4._sklearn_version(),
    }
    meta = {
        "custom_predictor_module": MODULE,
        "kind": kind,
        "round5_schema": SCHEMA,
        "preset_id": preset.get("preset_id"),
        "params": params,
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
    """stream 扩展预测钩子（仅第五轮工况感知族）。"""

    from zhixun_engine.harness.live_stream import ArmPrediction

    path = Path(model.artifact_path)
    if not path.is_file():
        raise Round5Error("候选制品不存在: {}".format(path))
    actual = round4.sha256_file(path)
    if round4.normalize_digest(str(model.sha256)) != actual:
        raise Round5Error(
            "候选制品 sha256 与状态机记录不一致: {} != {}".format(
                actual, model.sha256))
    manifest = round4.artifact_manifest(path)
    if manifest.get("module") != MODULE:
        raise Round5Error("候选制品模块标识非法: {}".format(
            manifest.get("module")))
    payload = round4.load_artifact(path)
    values = predict_payload(payload, features, sample_ids)
    if len(values) != len(features):
        raise Round5Error("候选预测行数与输入不一致")
    if not np.all(np.isfinite(values)):
        raise Round5Error("候选预测含非有限值")
    return ArmPrediction(
        task_type="regression",
        values=[float(value) for value in values],
        unit=str(driver.unit_label),
        extra={"rows": int(len(values)),
               "sample_ids": [str(item) for item in sample_ids],
               "round5_kind": manifest.get("kind")},
    )


__all__ = [
    "SCHEMA", "MODULE", "FEATURE_COUNT", "WINDOW_WIDTH",
    "N_CONDITION_SLOTS", "COND_FEATURE_COUNT", "COND_SUMMARY_DIM",
    "COND_RESIDUAL_AUG_DIM",
    "KIND_TEMPORAL_HISTGB_COND", "KIND_RESIDUAL_UNITREL_COND",
    "KIND_TEMPORAL_HISTGB_COND_RESIDUAL",
    "COND_KINDS", "ALL_KINDS", "DEFAULT_PARAMS",
    "Round5Error",
    "settings_matrix", "fit_condition_model", "assign_conditions",
    "condition_features", "unit_summaries_generic", "window_summary_matrix",
    "fit_cond_temporal", "predict_cond_temporal",
    "fit_cond_temporal_residual", "predict_cond_temporal_residual",
    "unitrel_cond_design", "fit_cond_residual", "predict_cond_residual",
    "resolved_params", "fit_candidate_payload", "predict_payload",
    "train_candidate", "predict",
]
