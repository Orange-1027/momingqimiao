# -*- coding: utf-8 -*-
"""输入通道漂移统计与漂移证据组装（任务无关）。

设计依据（手册 7.1/7.2.1/7.2.2 与气体 6.1.4，经 Lead 核对）：

- **三通道分离**：质量通道（语法/单位/缺失/异常/重复）失败只进异常处置与标记，不触发训练；
  输入通道（本模块）与性能通道（任务侧，获准反馈后）分开记录，
  各自给 status / 支撑数，不用一个布尔量把"输入变化"与"性能退化"混在一起。
- 漂移统计量落地顺序：等频分箱 → **JS（自然对数，固定箱 + 预注册平滑）为默认** →
  **PSI（同一套箱，仅作对照）** → KS（可比工况，本轮不做）→ ADWIN/CUSUM（需标定，本轮不做）
  → MMD（默认关闭）。
- 阈值**不采用**"0.1/0.2 即漂移"的通用经验数；阈值来自参照冻结时的零假设校准
  （``learning.reference``），随 ref_id 一起冻结。判定为族级规则：
  "超过每特征阈值的特征数 >= K 判 DRIFT"。
- 状态枚举（message-3 字段契约）：``NO_DRIFT | WATCH | DRIFT | NOT_COMPUTABLE``；
  同时给出与原始 diagnosis 契约兼容的三值投影（DRIFT/STABLE/INSUFFICIENT）。
- 稳定证据 ID：``ev-<batch>-<kind>-<sha256(canonical_payload)[:12]>``；
  ``computed_at`` 不进 ID payload，重复计算的 ID 必须逐字节稳定。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.learning.reference import (
    FrozenReference,
    ReferenceError,
    assign_bins,
    bin_counts,
    canonical_json,
    feature_names,
    sha256_json,
    sha256_text,
    smoothed_probabilities,
    to_jsonable,
)

INPUT_STATUSES: Tuple[str, ...] = ("NO_DRIFT", "WATCH", "DRIFT", "NOT_COMPUTABLE")
ORIGINAL_INPUT_STATUS_MAP: Dict[str, str] = {
    "DRIFT": "DRIFT",
    "WATCH": "STABLE",
    "NO_DRIFT": "STABLE",
    "NOT_COMPUTABLE": "INSUFFICIENT",
}


# ---------------------------------------------------------------------------
# 散度
# ---------------------------------------------------------------------------


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen–Shannon 散度，自然对数；p/q 形状 (n_bins, F)，返回 (F,)。"""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2:
        raise ReferenceError("JS 输入形状不一致: {} vs {}".format(p.shape, q.shape))
    midpoint = 0.5 * (p + q)
    return (0.5 * np.sum(p * np.log(p / midpoint), axis=0)
            + 0.5 * np.sum(q * np.log(q / midpoint), axis=0))


def psi_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Population Stability Index（同一固定箱，仅作对照），返回 (F,)。"""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2:
        raise ReferenceError("PSI 输入形状不一致: {} vs {}".format(p.shape, q.shape))
    return np.sum((p - q) * np.log(p / q), axis=0)


def feature_divergences(reference: FrozenReference, current_counts: np.ndarray,
                        smoothing: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """当前批箱计数 vs 冻结参照箱概率：返回 (js, psi) 两个 (F,) 数组。"""
    probs_ref = reference.reference_probabilities()
    probs_cur = smoothed_probabilities(current_counts,
                                       reference.smoothing if smoothing is None else smoothing)
    return js_divergence(probs_cur, probs_ref), psi_divergence(probs_cur, probs_ref)


# ---------------------------------------------------------------------------
# 输入通道诊断
# ---------------------------------------------------------------------------


def _direction(current_mean: float, reference_mean: float) -> str:
    if not (np.isfinite(current_mean) and np.isfinite(reference_mean)):
        return "unknown"
    if current_mean > reference_mean:
        return "increase"
    if current_mean < reference_mean:
        return "decrease"
    return "flat"


def analyze_input_drift(
    reference: FrozenReference,
    features: np.ndarray,
    *,
    top_k: int = 5,
    ks_note: Optional[str] = None,
) -> Dict[str, Any]:
    """输入通道：冻结参照分箱下的 JS（默认）/ PSI（对照）+ 族级判定 + top-K 变化特征。

    只使用特征值；不接触标签。非有限值记为该特征缺失，含缺失的行不进入分箱统计
    （不插补、不伪造），缺失率单独记录。
    """
    data = np.asarray(features, dtype=np.float64)
    if data.ndim != 2:
        raise ReferenceError("特征矩阵必须是二维 (n, F)，实际 {}".format(data.shape))
    if data.shape[1] != reference.feature_count:
        raise ReferenceError("特征维数 {} 与参照 {} 不一致".format(
            data.shape[1], reference.feature_count))
    n_current = int(data.shape[0])
    finite = np.isfinite(data)
    missing_by_feature = 1.0 - finite.mean(axis=0) if n_current else np.ones(data.shape[1])
    valid_rows = finite.all(axis=1)
    n_valid = int(valid_rows.sum())
    ref_stats = reference.feature_stats()
    ref_mean = ref_stats["mean"]
    ref_iqr = ref_stats["iqr"]

    base: Dict[str, Any] = {
        "method": reference.method,
        "cross_check": reference.cross_check,
        "reference_version": reference.ref_id,
        "ref_hash": reference.ref_hash,
        "n_reference": reference.reference_n,
        "n_current": n_current,
        "n_valid_rows": n_valid,
        "missing_rate": float(1.0 - finite.mean()) if n_current else None,
        "ks_note": ks_note if ks_note is not None else reference.payload.get("ks_note", ""),
        "top_features": [],
    }

    if n_valid < reference.min_samples:
        base.update({
            "status": "NOT_COMPUTABLE",
            "original_status": "INSUFFICIENT",
            "reason": "有效样本 {} < min_samples {}（预注册），输入漂移不可判".format(
                n_valid, reference.min_samples),
            "per_feature": [],
            "aggregate": {
                "rule": "family_count_rule",
                "score": None,
                "topk_hits": None,
                "k": None,
                "n_grid_used": None,
                "reference_min_samples": reference.min_samples,
            },
        })
        return base

    interior = reference.interior_edges()
    bins = assign_bins(data[valid_rows], interior)
    counts = bin_counts(bins, reference.n_bins)
    js_values, psi_values = feature_divergences(reference, counts)
    thresholds = reference.thresholds_for(n_valid)
    js_thresholds = thresholds["js_thresholds"]
    psi_thresholds = thresholds["psi_thresholds"]
    js_hits = int((js_values > js_thresholds).sum())
    psi_hits = int((psi_values > psi_thresholds).sum())
    k_js = int(thresholds["k_js"])
    k_psi = int(thresholds["k_psi"])

    if js_hits >= k_js:
        status = "DRIFT"
    elif js_hits >= 1:
        status = "WATCH"
    else:
        status = "NO_DRIFT"
    original_status = ORIGINAL_INPUT_STATUS_MAP[status]

    current_mean = data[valid_rows].mean(axis=0)
    shift_iqr = np.where(ref_iqr > 0, (current_mean - ref_mean) / ref_iqr, np.nan)
    names = reference.payload.get("feature_names") or feature_names(reference.feature_count)

    per_feature: List[Dict[str, Any]] = []
    for index in range(reference.feature_count):
        per_feature.append({
            "feature_index": index + 1,
            "name": str(names[index]),
            "n_ref": reference.reference_n,
            "n_cur": n_valid,
            "stat": float(js_values[index]),
            "stat_cross": float(psi_values[index]),
            "threshold": float(js_thresholds[index]),
            "threshold_cross": float(psi_thresholds[index]),
            "status": "DRIFT" if js_values[index] > js_thresholds[index] else "STABLE",
            "status_cross": "DRIFT" if psi_values[index] > psi_thresholds[index] else "STABLE",
            "bin_counts_cur": to_jsonable(counts[:, index]),
            "missing_rate_cur": float(missing_by_feature[index]),
            "mean_ref": float(ref_mean[index]),
            "mean_cur": float(current_mean[index]),
            "mean_shift_iqr": None if not np.isfinite(shift_iqr[index]) else float(shift_iqr[index]),
            "direction": _direction(float(current_mean[index]), float(ref_mean[index])),
        })

    order = sorted(range(reference.feature_count),
                   key=lambda index: (-float(js_values[index]), index))
    top_features = [
        {
            "feature_index": int(index + 1),
            "name": str(names[index]),
            "metric": "js",
            "value": float(js_values[index]),
            "support": int(n_valid),
            "direction": _direction(float(current_mean[index]), float(ref_mean[index])),
            "psi": float(psi_values[index]),
            "threshold": float(js_thresholds[index]),
            "mean_shift_iqr": per_feature[index]["mean_shift_iqr"],
        }
        for index in order[:max(1, int(top_k))]
    ]

    base.update({
        "status": status,
        "original_status": original_status,
        "per_feature": per_feature,
        "top_features": top_features,
        "aggregate": {
            "rule": ("family_count_rule: count(feature stat > per-feature threshold) >= K "
                     "=> DRIFT; 1 <= count < K => WATCH; 0 => NO_DRIFT"),
            "score": js_hits,
            "topk_hits": js_hits,
            "k": k_js,
            "n_grid_used": int(thresholds["n_grid_used"]),
            "alpha_feature": reference.alpha_feature,
            "alpha_family": reference.alpha_family,
            "reference_min_samples": reference.min_samples,
            "threshold_source": "reference_null_calibration",
            "cross_check_metric": "PSI",
            "cross_check_score": psi_hits,
            "cross_check_k": k_psi,
            "cross_check_agrees": bool((js_hits >= k_js) == (psi_hits >= k_psi)),
            "feature_count_drift": int((js_values > js_thresholds).sum()),
            "js_median": float(np.median(js_values)),
            "js_max": float(np.max(js_values)),
            "psi_median": float(np.median(psi_values)),
            "psi_max": float(np.max(psi_values)),
        },
    })
    return base


# ---------------------------------------------------------------------------
# 分类相关的通用事实（类条件剖面 / 分数分布）
# ---------------------------------------------------------------------------


def class_conditional_profile_drift(
    reference: FrozenReference,
    features: np.ndarray,
    labels: Sequence[int],
    *,
    class_ids: Sequence[int],
    min_support: int = 10,
) -> Dict[str, Any]:
    """逐真值类别：当前批该类特征剖面 vs 冻结参照**同类**剖面的 JS（中位/均值）。"""
    data = np.asarray(features, dtype=np.float64)
    label_array = np.asarray([int(value) for value in labels], dtype=np.int64)
    if len(label_array) != data.shape[0]:
        raise ReferenceError("标签数与特征行数不一致")
    interior = reference.interior_edges()
    result: Dict[str, Any] = {}
    for class_id in class_ids:
        mask = label_array == int(class_id)
        support = int(mask.sum())
        reference_profile = reference.class_profile_probabilities(int(class_id))
        if support < min_support or reference_profile is None:
            result[str(int(class_id))] = {
                "support": support,
                "status": "INSUFFICIENT_SUPPORT" if support < min_support and support > 0
                          else "NO_SUPPORT",
                "js_median": None,
                "js_mean": None,
                "per_feature": [],
            }
            continue
        bins = assign_bins(data[mask], interior)
        counts = bin_counts(bins, reference.n_bins)
        probs = smoothed_probabilities(counts, reference.smoothing)
        js_values = js_divergence(probs, reference_profile)
        order = sorted(range(reference.feature_count),
                       key=lambda index: (-float(js_values[index]), index))
        result[str(int(class_id))] = {
            "support": support,
            "status": "COMPUTED",
            "js_median": float(np.median(js_values)),
            "js_mean": float(np.mean(js_values)),
            "per_feature_top": [
                {"feature_index": int(index + 1),
                 "name": str((reference.payload.get("feature_names") or
                              feature_names(reference.feature_count))[index]),
                 "js": float(js_values[index])}
                for index in order[:10]
            ],
        }
    return result


def closest_reference_class_profile(
    reference: FrozenReference,
    features: np.ndarray,
    labels: Sequence[int],
    *,
    source_class_id: int,
    candidate_class_ids: Sequence[int],
    min_support: int = 10,
) -> Dict[str, Any]:
    """当前批某一真值类别的特征剖面，与各参照类别剖面的 JS（中位）距离排序。"""
    data = np.asarray(features, dtype=np.float64)
    label_array = np.asarray([int(value) for value in labels], dtype=np.int64)
    mask = label_array == int(source_class_id)
    support = int(mask.sum())
    if support < min_support:
        return {"source_class": int(source_class_id), "support": support,
                "status": "INSUFFICIENT_SUPPORT", "distances": {}, "closest": None}
    bins = assign_bins(data[mask], reference.interior_edges())
    probs = smoothed_probabilities(bin_counts(bins, reference.n_bins), reference.smoothing)
    distances: Dict[str, float] = {}
    for class_id in candidate_class_ids:
        profile = reference.class_profile_probabilities(int(class_id))
        if profile is None:
            continue
        distances[str(int(class_id))] = float(np.median(js_divergence(probs, profile)))
    if not distances:
        return {"source_class": int(source_class_id), "support": support,
                "status": "NO_REFERENCE_PROFILE", "distances": {}, "closest": None}
    closest = min(sorted(distances), key=lambda key: distances[key])
    return {
        "source_class": int(source_class_id),
        "support": support,
        "status": "COMPUTED",
        "distances": distances,
        "closest": int(closest),
        "same_class_rank": sorted(distances, key=lambda key: distances[key]).index(
            str(int(source_class_id))) + 1 if str(int(source_class_id)) in distances else None,
    }


def probability_distribution_by_true_class(
    probabilities: np.ndarray,
    labels: Sequence[int],
    *,
    target_probability_index: int,
) -> Dict[str, Any]:
    """某一预测概率（如乙醛 class4 概率）按真值类别分组的分布统计。"""
    probs = np.asarray(probabilities, dtype=np.float64)
    label_array = np.asarray([int(value) for value in labels], dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] != label_array.shape[0]:
        raise ReferenceError("概率矩阵/标签形状不一致")
    if not (0 <= int(target_probability_index) < probs.shape[1]):
        raise ReferenceError("目标概率列越界")
    column = probs[:, int(target_probability_index)]
    result: Dict[str, Any] = {}
    for class_id in sorted(set(int(value) for value in label_array)):
        mask = label_array == class_id
        values = column[mask]
        result[str(class_id)] = {
            "support": int(mask.sum()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return result


# ---------------------------------------------------------------------------
# 稳定证据 ID 与 drift_evidence
# ---------------------------------------------------------------------------


def _safe_token(text: str) -> str:
    token = str(text)
    for source, target in (("/", "."), ("\\", "."), (" ", "_"), ("|", "_")):
        token = token.replace(source, target)
    return token


def evidence_id_for(batch_id: str, kind: str, payload: Any) -> str:
    """稳定证据 ID：``ev-<batch>-<kind>-<sha256(payload)[:12]>``（与时间戳无关）。"""
    digest = sha256_json(payload)[:12]
    return "ev-{}-{}-{}".format(_safe_token(batch_id), _safe_token(kind), digest)


def make_registry_entry(
    *,
    batch_id: str,
    kind: str,
    value: Any,
    support: Optional[int],
    reference_version: str,
    flags: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """生成 (evidence_id, registry_entry)；registry_entry 字段按冻结契约。"""
    entry_value = to_jsonable(value)
    flags_list = sorted({str(flag) for flag in (flags or [])})
    payload = {
        "kind": kind,
        "batch": batch_id,
        "support": None if support is None else int(support),
        "value": entry_value,
        "reference_version": reference_version,
        "flags": flags_list,
    }
    evidence_id = evidence_id_for(batch_id, kind, payload)
    entry = dict(payload)
    entry["batch"] = batch_id
    return evidence_id, entry


def build_drift_evidence(
    *,
    task: str,
    batch_id: str,
    event_id: Optional[str],
    quality: Dict[str, Any],
    reference: Dict[str, Any],
    input_block: Dict[str, Any],
    performance: Dict[str, Any],
    support: Dict[str, Any],
    trigger_hint: Dict[str, Any],
    computed_at: Optional[str] = None,
) -> Dict[str, Any]:
    """组装 message-3 字段契约中的 drift_evidence（含稳定 evidence_id）。"""
    payload = {
        "task": task,
        "batch_id": batch_id,
        "event_id": event_id,
        "quality": quality,
        "reference": reference,
        "input": input_block,
        "performance": performance,
        "support": support,
        "trigger_hint": trigger_hint,
    }
    evidence_id = evidence_id_for(batch_id, "drift_evidence", payload)
    result = {"evidence_id": evidence_id}
    result.update(payload)
    result["computed_at"] = computed_at
    return result
