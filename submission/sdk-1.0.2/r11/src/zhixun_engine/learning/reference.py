# -*- coding: utf-8 -*-
"""冻结参照（等频分箱）与参照版本管理（任务无关）。

设计依据（《完整技术实施手册》第七部分 7.1/7.2.1/7.2.2 与气体 6.1.4，并经 Lead 核对）：

- 输入通道比较"训练侧或冻结历史参照"与当前特征；参照一旦冻结，只能用 ref_id 引用，
  告警后**不得静默重置参照**；参照变更必须新建 ref_id 并记录 ``superseded_ref_id``。
- JS 与 PSI 使用同一套固定边界；空箱加入**预注册平滑 epsilon** 后重新归一化。
  JS 默认自然对数（``log_base="e"``），不得与 log2 版本阈值混用。
- 阈值不得使用"0.1/0.2 即漂移"这类通用经验数：本模块在**参照自身的分箱概率**上做
  多项分布零假设模拟（fixed box + smoothing），在参照冻结时校准出
  "每特征阈值（alpha_feature）"与"族级命中数阈值 K（alpha_family）"，一并写入冻结文件。
  原则：阈值只来自参照数据与预注册参数，当前批/验收批数据不参与阈值选择。
- 拟合侧等频分箱：分位点固定为 ``quantiles``（默认 0,10,...,100），只保留内部边界
  （n_bins-1 条/特征），值域外自动落入首/末箱，因此边界全为有限浮点数、可逐位序列化。

本模块不做任务判定，也不读取任何数据文件；只接受调用方传入的特征矩阵与标签。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "zxe-diagnostic-reference/1.0"
DEFAULT_QUANTILES: Tuple[float, ...] = tuple(float(i * 10) for i in range(11))
DEFAULT_N_BINS = 10
DEFAULT_SMOOTHING = 1e-6
DEFAULT_CALIBRATION_GRID: Tuple[int, ...] = (100, 197, 500, 1000, 2300)
DEFAULT_CALIBRATION_REPLICAS = 2000
DEFAULT_ALPHA_FEATURE = 0.01
DEFAULT_ALPHA_FAMILY = 0.01
DEFAULT_CALIBRATION_SEED = 20261112

# ref_hash 覆盖字段：分箱边界、平滑、缺失规则、方法参数与参照身份（联合 hash）。
REF_HASH_FIELDS: Tuple[str, ...] = (
    "schema",
    "ref_id",
    "task",
    "reference_units",
    "reference_roles",
    "reference_row_selection",
    "n_bins",
    "quantile_rule",
    "quantiles",
    "smoothing",
    "log_base",
    "method",
    "cross_check",
    "missing_rule",
    "min_samples",
    "alpha_feature",
    "alpha_family",
    "calibration_seed",
    "calibration_replicas",
    "calibration_n_grid",
    "bins",
    "reference_bin_counts",
    "reference_feature_stats",
    "reference_class_bin_counts",
    "reference_class_counts",
    "quality_rules",
    "performance_rules",
)


class ReferenceError(RuntimeError):
    """参照不合法、不可复算或被改动时抛出（禁止静默降级）。"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_text(canonical_json(payload))


def sha256_file(path: Any, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def to_jsonable(value: Any) -> Any:
    """把 numpy 数组/标量递归转换为可 JSON 序列化的 Python 对象（保持浮点原值）。"""
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def feature_names(count: int) -> List[str]:
    return ["f{:03d}".format(index + 1) for index in range(count)]


# ---------------------------------------------------------------------------
# 等频分箱
# ---------------------------------------------------------------------------


def quantile_interior_edges(matrix: np.ndarray, n_bins: int = DEFAULT_N_BINS,
                            quantiles: Sequence[float] = DEFAULT_QUANTILES) -> np.ndarray:
    """拟合侧等频分箱：返回内部边界 (n_bins-1, F)；值域外自动落入首/末箱。"""
    data = np.asarray(matrix, dtype=np.float64)
    if data.ndim != 2:
        raise ReferenceError("参照矩阵必须是二维 (n, F)，实际 {}".format(data.shape))
    if data.shape[0] < 2:
        raise ReferenceError("参照行数不足：{}".format(data.shape[0]))
    if n_bins < 2:
        raise ReferenceError("n_bins 必须 >= 2：{}".format(n_bins))
    if len(quantiles) != n_bins + 1:
        raise ReferenceError("quantiles 长度 {} 与 n_bins {} 不一致".format(len(quantiles), n_bins))
    if not np.isfinite(data).all():
        raise ReferenceError("参照特征含非有限值，不得冻结参照")
    edges = np.percentile(data, np.asarray(quantiles, dtype=np.float64), axis=0)
    interior = np.asarray(edges[1:-1, :], dtype=np.float64)
    return interior


def assign_bins(matrix: np.ndarray, interior_edges: np.ndarray) -> np.ndarray:
    """按冻结内部边界分箱；返回 (n, F) 的整数箱号，取值 0..n_bins-1。"""
    data = np.asarray(matrix, dtype=np.float64)
    edges = np.asarray(interior_edges, dtype=np.float64)
    if data.ndim != 2:
        raise ReferenceError("待分箱矩阵必须是二维，实际 {}".format(data.shape))
    if edges.ndim != 2 or edges.shape[1] != data.shape[1]:
        raise ReferenceError("分箱边界形状 {} 与特征数 {} 不一致".format(edges.shape, data.shape[1]))
    bins = np.empty(data.shape, dtype=np.int64)
    for column in range(data.shape[1]):
        bins[:, column] = np.searchsorted(edges[:, column], data[:, column], side="right")
    return bins


def bin_counts(bins: np.ndarray, n_bins: int) -> np.ndarray:
    """统计每特征各箱样本数，返回 (n_bins, F) int64。"""
    bins = np.asarray(bins, dtype=np.int64)
    if bins.ndim != 2:
        raise ReferenceError("箱号矩阵必须是二维")
    out = np.zeros((n_bins, bins.shape[1]), dtype=np.int64)
    for column in range(bins.shape[1]):
        out[:, column] = np.bincount(bins[:, column], minlength=n_bins)
    return out


def smoothed_probabilities(counts: np.ndarray, smoothing: float = DEFAULT_SMOOTHING) -> np.ndarray:
    """空箱处理：先按列归一化，再对每个箱加预注册平滑 epsilon 并重新归一化。"""
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 2:
        raise ReferenceError("箱计数必须是二维 (n_bins, F)")
    if smoothing <= 0:
        raise ReferenceError("smoothing 必须为正：{}".format(smoothing))
    totals = values.sum(axis=0, keepdims=True)
    n_bins = values.shape[0]
    probs = np.full(values.shape, 1.0 / n_bins, dtype=np.float64)
    valid = totals[0] > 0
    if valid.any():
        probs[:, valid] = values[:, valid] / totals[0, valid][None, :]
    probs = probs + float(smoothing)
    return probs / probs.sum(axis=0, keepdims=True)


# ---------------------------------------------------------------------------
# 零假设校准（只使用参照箱概率，不接触当前批数据）
# ---------------------------------------------------------------------------


def _js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    midpoint = 0.5 * (p + q)
    return (0.5 * np.sum(p * np.log(p / midpoint), axis=0)
            + 0.5 * np.sum(q * np.log(q / midpoint), axis=0))


def _psi_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sum((p - q) * np.log(p / q), axis=0)


def _null_statistics(reference_probs: np.ndarray, n: int, replicas: int,
                     smoothing: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """在参照分箱概率上做多项分布零假设模拟，返回 (replicas, F) 的 JS / PSI 数组。"""
    feature_bins = np.asarray(reference_probs, dtype=np.float64).T  # (F, n_bins)
    feature_count = feature_bins.shape[0]
    js_null = np.empty((replicas, feature_count), dtype=np.float64)
    psi_null = np.empty((replicas, feature_count), dtype=np.float64)
    for replica in range(replicas):
        counts_a = rng.multinomial(n, feature_bins).T  # (n_bins, F)
        counts_b = rng.multinomial(n, feature_bins).T
        probs_a = smoothed_probabilities(counts_a, smoothing)
        probs_b = smoothed_probabilities(counts_b, smoothing)
        js_null[replica] = _js_divergence(probs_a, probs_b)
        psi_null[replica] = _psi_divergence(probs_a, probs_b)
    return js_null, psi_null


def calibrate_null_thresholds(
    reference_probs: np.ndarray,
    *,
    n_grid: Sequence[int] = DEFAULT_CALIBRATION_GRID,
    replicas: int = DEFAULT_CALIBRATION_REPLICAS,
    alpha_feature: float = DEFAULT_ALPHA_FEATURE,
    alpha_family: float = DEFAULT_ALPHA_FAMILY,
    seed: int = DEFAULT_CALIBRATION_SEED,
    smoothing: float = DEFAULT_SMOOTHING,
) -> List[Dict[str, Any]]:
    """校准"每特征阈值 + 族级命中数阈值 K"，只使用参照分箱概率。

    - 每特征阈值：同一零假设下 ``replicas`` 次模拟的 ``1 - alpha_feature`` 分位；
    - 族级 K：用**另一批**独立模拟复算命中数，取 ``1 - alpha_family`` 分位，
      规则为 "命中特征数 >= K 判 DRIFT"，从而控制多重比较的族级假阳性。
    """
    if not n_grid:
        raise ReferenceError("calibration n_grid 不能为空")
    rng = np.random.default_rng(int(seed))
    results: List[Dict[str, Any]] = []
    for n in n_grid:
        if int(n) < 2:
            raise ReferenceError("校准样本量必须 >= 2：{}".format(n))
        js_null, psi_null = _null_statistics(reference_probs, int(n), int(replicas),
                                             float(smoothing), rng)
        js_thresholds = np.quantile(js_null, 1.0 - float(alpha_feature), axis=0)
        psi_thresholds = np.quantile(psi_null, 1.0 - float(alpha_feature), axis=0)
        # 族级 K 用独立模拟，避免用同一批样本既定阈值又定命中数（循环论证）。
        js_null2, psi_null2 = _null_statistics(reference_probs, int(n), int(replicas),
                                               float(smoothing), rng)
        js_counts = (js_null2 > js_thresholds[None, :]).sum(axis=1)
        psi_counts = (psi_null2 > psi_thresholds[None, :]).sum(axis=1)
        k_js = int(np.quantile(js_counts, 1.0 - float(alpha_family)))
        k_psi = int(np.quantile(psi_counts, 1.0 - float(alpha_family)))
        results.append({
            "n": int(n),
            "js_thresholds": to_jsonable(js_thresholds),
            "psi_thresholds": to_jsonable(psi_thresholds),
            "k_js": max(int(k_js), 1),
            "k_psi": max(int(k_psi), 1),
            "js_null_mean": float(js_null.mean()),
            "js_null_max": float(js_null.max()),
            "psi_null_mean": float(psi_null.mean()),
            "psi_null_max": float(psi_null.max()),
        })
    return results


# ---------------------------------------------------------------------------
# 参照冻结与校验
# ---------------------------------------------------------------------------


def compute_feature_stats(matrix: np.ndarray) -> Dict[str, Any]:
    data = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ReferenceError("参照特征含非有限值，不得冻结参照")
    median = np.median(data, axis=0)
    q25 = np.percentile(data, 25, axis=0)
    q75 = np.percentile(data, 75, axis=0)
    mad = np.median(np.abs(data - median[None, :]), axis=0)
    return {
        "mean": to_jsonable(data.mean(axis=0)),
        "median": to_jsonable(median),
        "q25": to_jsonable(q25),
        "q75": to_jsonable(q75),
        "iqr": to_jsonable(q75 - q25),
        "mad": to_jsonable(mad),
        "min": to_jsonable(data.min(axis=0)),
        "max": to_jsonable(data.max(axis=0)),
    }


def build_reference(
    *,
    task: str,
    ref_id: str,
    reference_matrix: np.ndarray,
    reference_labels: Sequence[int],
    reference_units: Sequence[str],
    reference_roles: Sequence[str],
    reference_row_selection: Dict[str, Any],
    frozen_at: str,
    class_ids: Sequence[int],
    n_bins: int = DEFAULT_N_BINS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    smoothing: float = DEFAULT_SMOOTHING,
    method: str = "JS",
    cross_check: str = "PSI",
    ks_note: str = "",
    missing_rule: str = "",
    min_samples: int = 100,
    alpha_feature: float = DEFAULT_ALPHA_FEATURE,
    alpha_family: float = DEFAULT_ALPHA_FAMILY,
    calibration_n_grid: Sequence[int] = DEFAULT_CALIBRATION_GRID,
    calibration_replicas: int = DEFAULT_CALIBRATION_REPLICAS,
    calibration_seed: int = DEFAULT_CALIBRATION_SEED,
    quality_rules: Optional[Dict[str, Any]] = None,
    performance_rules: Optional[Dict[str, Any]] = None,
    notes: Optional[Sequence[str]] = None,
    superseded_ref_id: Optional[str] = None,
) -> Dict[str, Any]:
    """构建冻结参照 payload（可直接写 JSON；含 ref_hash 与整体 sha256）。"""
    matrix = np.asarray(reference_matrix, dtype=np.float64)
    labels = [int(value) for value in reference_labels]
    if matrix.ndim != 2:
        raise ReferenceError("参照矩阵必须是二维 (n, F)")
    if len(labels) != matrix.shape[0]:
        raise ReferenceError("参照标签数与行数不一致: {} vs {}".format(len(labels), matrix.shape[0]))
    if not ref_id:
        raise ReferenceError("ref_id 不能为空")
    if not frozen_at:
        raise ReferenceError("frozen_at 不能为空")

    interior = quantile_interior_edges(matrix, n_bins=n_bins, quantiles=quantiles)
    bins = assign_bins(matrix, interior)
    counts = bin_counts(bins, n_bins)
    probs = smoothed_probabilities(counts, smoothing)
    calibration = calibrate_null_thresholds(
        probs,
        n_grid=calibration_n_grid,
        replicas=calibration_replicas,
        alpha_feature=alpha_feature,
        alpha_family=alpha_family,
        seed=calibration_seed,
        smoothing=smoothing,
    )

    class_counts: Dict[str, int] = {}
    class_bin_counts: Dict[str, Any] = {}
    label_array = np.asarray(labels, dtype=np.int64)
    for class_id in class_ids:
        mask = label_array == int(class_id)
        class_counts[str(int(class_id))] = int(mask.sum())
        if mask.sum() == 0:
            continue
        class_bin_counts[str(int(class_id))] = to_jsonable(bin_counts(bins[mask], n_bins).T)

    payload: Dict[str, Any] = {
        "schema": SCHEMA,
        "ref_id": ref_id,
        "task": task,
        "method": method,
        "cross_check": cross_check,
        "ks_note": ks_note,
        "missing_rule": missing_rule,
        "reference_units": list(reference_units),
        "reference_roles": list(reference_roles),
        "reference_row_selection": dict(reference_row_selection),
        "reference_n": int(matrix.shape[0]),
        "feature_count": int(matrix.shape[1]),
        "feature_names": feature_names(int(matrix.shape[1])),
        "n_bins": int(n_bins),
        "quantile_rule": "equal_frequency",
        "quantiles": to_jsonable(quantiles),
        "smoothing": float(smoothing),
        "log_base": "e",
        "min_samples": int(min_samples),
        "alpha_feature": float(alpha_feature),
        "alpha_family": float(alpha_family),
        "calibration_seed": int(calibration_seed),
        "calibration_replicas": int(calibration_replicas),
        "calibration_n_grid": [int(n) for n in calibration_n_grid],
        "calibration": {
            "null_model": "multinomial_from_reference_bin_probabilities",
            "threshold_rule": "per-feature quantile(1-alpha_feature); family K = quantile(1-alpha_family) of hit count under independent null replicas",
            "limitation": "零假设以参照自身分箱概率为真值，未额外计入参照概率估计误差（ref_n 越大越轻微）。",
            "per_n": calibration,
        },
        "bins": {
            "interior_edges": to_jsonable(interior.T),  # (F, n_bins-1)
            "bin_index_rule": "searchsorted(interior_edges[j], x, side='right') -> 0..n_bins-1；值域外落首/末箱",
        },
        "reference_bin_counts": to_jsonable(counts.T),  # (F, n_bins)
        "reference_feature_stats": compute_feature_stats(matrix),
        "reference_class_counts": dict(sorted(class_counts.items())),
        "reference_class_bin_counts": class_bin_counts,
        "quality_rules": dict(quality_rules or {}),
        "performance_rules": dict(performance_rules or {}),
        "frozen_at": frozen_at,
        "superseded_ref_id": superseded_ref_id,
        "notes": list(notes or []),
    }
    payload["ref_hash"] = sha256_json({key: payload[key] for key in REF_HASH_FIELDS if key in payload})
    payload["sha256"] = sha256_json({key: value for key, value in payload.items() if key != "sha256"})
    return payload


def verify_reference_payload(payload: Dict[str, Any]) -> List[str]:
    """校验冻结参照：schema、版本 hash、形状、阈值长度、分箱边界单调性。"""
    problems: List[str] = []
    if not isinstance(payload, dict):
        return ["参照 payload 不是对象"]
    if payload.get("schema") != SCHEMA:
        problems.append("schema 不是 {}".format(SCHEMA))
    stored_hash = payload.get("sha256")
    recomputed = sha256_json({key: value for key, value in payload.items() if key != "sha256"})
    if stored_hash != recomputed:
        problems.append("参照 sha256 不一致（文件被改动或未按规则计算）")
    stored_ref_hash = payload.get("ref_hash")
    recomputed_ref = sha256_json({key: payload[key] for key in REF_HASH_FIELDS if key in payload})
    if stored_ref_hash != recomputed_ref:
        problems.append("参照 ref_hash 不一致（分箱/平滑/方法参数被改动）")
    try:
        frozen = FrozenReference(payload, verify=False)
    except ReferenceError as exc:
        return problems + ["参照结构非法: {}".format(exc)]
    feature_count = frozen.feature_count
    n_bins = frozen.n_bins
    interior = frozen.interior_edges()
    if interior.shape != (n_bins - 1, feature_count):
        problems.append("分箱边界形状 {} 与 ({}, {}) 不一致".format(
            interior.shape, n_bins - 1, feature_count))
    else:
        if not np.isfinite(interior).all():
            problems.append("分箱边界含非有限值")
        if (np.diff(interior, axis=0) < 0).any():
            problems.append("分箱边界非单调")
    if frozen.reference_counts().shape != (n_bins, feature_count):
        problems.append("参照箱计数形状不符")
    for entry in frozen.calibration_per_n():
        if len(entry.get("js_thresholds", [])) != feature_count:
            problems.append("校准 n={} 的 js_thresholds 长度不符".format(entry.get("n")))
        if len(entry.get("psi_thresholds", [])) != feature_count:
            problems.append("校准 n={} 的 psi_thresholds 长度不符".format(entry.get("n")))
    if not payload.get("reference_n"):
        problems.append("reference_n 缺失")
    if not payload.get("ref_id"):
        problems.append("ref_id 缺失")
    return problems


class FrozenReference:
    """冻结参照的只读视图；构造时默认校验 ref_hash / sha256。"""

    def __init__(self, payload: Dict[str, Any], verify: bool = True) -> None:
        if not isinstance(payload, dict):
            raise ReferenceError("参照 payload 不是对象")
        if verify:
            problems = verify_reference_payload(payload)
            if problems:
                raise ReferenceError("参照校验失败: {}".format("; ".join(problems)))
        self.payload = payload
        self._interior: Optional[np.ndarray] = None
        self._counts: Optional[np.ndarray] = None
        self._probs: Optional[np.ndarray] = None

    # -- 基础字段 ---------------------------------------------------------
    @property
    def ref_id(self) -> str:
        return str(self.payload.get("ref_id") or "")

    @property
    def ref_hash(self) -> str:
        return str(self.payload.get("ref_hash") or "")

    @property
    def sha256(self) -> str:
        return str(self.payload.get("sha256") or "")

    @property
    def frozen_at(self) -> str:
        return str(self.payload.get("frozen_at") or "")

    @property
    def superseded_ref_id(self) -> Optional[str]:
        value = self.payload.get("superseded_ref_id")
        return None if value in (None, "") else str(value)

    @property
    def n_bins(self) -> int:
        return int(self.payload["n_bins"])

    @property
    def smoothing(self) -> float:
        return float(self.payload["smoothing"])

    @property
    def feature_count(self) -> int:
        return int(self.payload["feature_count"])

    @property
    def reference_n(self) -> int:
        return int(self.payload["reference_n"])

    @property
    def min_samples(self) -> int:
        return int(self.payload.get("min_samples") or 1)

    @property
    def method(self) -> str:
        return str(self.payload.get("method") or "JS")

    @property
    def cross_check(self) -> str:
        return str(self.payload.get("cross_check") or "PSI")

    @property
    def alpha_feature(self) -> float:
        return float(self.payload.get("alpha_feature", DEFAULT_ALPHA_FEATURE))

    @property
    def alpha_family(self) -> float:
        return float(self.payload.get("alpha_family", DEFAULT_ALPHA_FAMILY))

    @property
    def quality_rules(self) -> Dict[str, Any]:
        return dict(self.payload.get("quality_rules") or {})

    @property
    def performance_rules(self) -> Dict[str, Any]:
        return dict(self.payload.get("performance_rules") or {})

    @property
    def reference_units(self) -> List[str]:
        return list(self.payload.get("reference_units") or [])

    # -- 数值视图 ---------------------------------------------------------
    def interior_edges(self) -> np.ndarray:
        if self._interior is None:
            edges = np.asarray(self.payload["bins"]["interior_edges"], dtype=np.float64)
            self._interior = edges.T  # -> (n_bins-1, F)
        return self._interior

    def reference_counts(self) -> np.ndarray:
        if self._counts is None:
            counts = np.asarray(self.payload["reference_bin_counts"], dtype=np.float64)
            self._counts = counts.T  # -> (n_bins, F)
        return self._counts

    def reference_probabilities(self, smoothing: Optional[float] = None) -> np.ndarray:
        if smoothing is None and self._probs is not None:
            return self._probs
        probs = smoothed_probabilities(self.reference_counts(),
                                       self.smoothing if smoothing is None else smoothing)
        if smoothing is None:
            self._probs = probs
        return probs

    def feature_stats(self) -> Dict[str, np.ndarray]:
        stats = self.payload["reference_feature_stats"]
        return {key: np.asarray(value, dtype=np.float64) for key, value in stats.items()}

    def class_support(self) -> Dict[str, int]:
        return {str(key): int(value)
                for key, value in (self.payload.get("reference_class_counts") or {}).items()}

    def class_profile_probabilities(self, class_id: int) -> Optional[np.ndarray]:
        counts = (self.payload.get("reference_class_bin_counts") or {}).get(str(int(class_id)))
        if not counts:
            return None
        array = np.asarray(counts, dtype=np.float64).T  # (n_bins, F)
        return smoothed_probabilities(array, self.smoothing)

    def class_profile_counts(self, class_id: int) -> Optional[np.ndarray]:
        counts = (self.payload.get("reference_class_bin_counts") or {}).get(str(int(class_id)))
        if not counts:
            return None
        return np.asarray(counts, dtype=np.float64).T

    # -- 校准阈值 ---------------------------------------------------------
    def calibration_per_n(self) -> List[Dict[str, Any]]:
        return list((self.payload.get("calibration") or {}).get("per_n") or [])

    def grid_n(self) -> List[int]:
        return [int(entry["n"]) for entry in self.calibration_per_n()]

    def resolve_grid_n(self, n_current: int) -> int:
        """取覆盖当前样本量的最小校准网格 n（无覆盖时取最大网格）。"""
        grid = sorted(self.grid_n())
        if not grid:
            raise ReferenceError("参照缺少零假设校准网格")
        for candidate in grid:
            if n_current <= candidate:
                return candidate
        return grid[-1]

    def thresholds_for(self, n_current: int) -> Dict[str, Any]:
        grid_n = self.resolve_grid_n(int(n_current))
        for entry in self.calibration_per_n():
            if int(entry["n"]) == grid_n:
                return {
                    "n_grid_used": grid_n,
                    "js_thresholds": np.asarray(entry["js_thresholds"], dtype=np.float64),
                    "psi_thresholds": np.asarray(entry["psi_thresholds"], dtype=np.float64),
                    "k_js": int(entry["k_js"]),
                    "k_psi": int(entry["k_psi"]),
                }
        raise ReferenceError("校准网格中找不到 n={}".format(grid_n))

    # -- 输出块 -----------------------------------------------------------
    def bin_edges_sha256(self) -> str:
        return sha256_json(self.payload["bins"]["interior_edges"])

    def method_params_sha256(self) -> str:
        return sha256_json({
            "n_bins": self.n_bins,
            "quantiles": self.payload.get("quantiles"),
            "smoothing": self.smoothing,
            "log_base": self.payload.get("log_base"),
            "method": self.method,
            "cross_check": self.cross_check,
            "missing_rule": self.payload.get("missing_rule"),
            "min_samples": self.min_samples,
            "alpha_feature": self.alpha_feature,
            "alpha_family": self.alpha_family,
            "calibration_seed": self.payload.get("calibration_seed"),
            "calibration_replicas": self.payload.get("calibration_replicas"),
            "calibration_n_grid": self.payload.get("calibration_n_grid"),
            "null_model": (self.payload.get("calibration") or {}).get("null_model"),
        })

    def reference_block(self) -> Dict[str, Any]:
        """message-3 字段契约中的 reference 块。"""
        return {
            "ref_id": self.ref_id,
            "ref_hash": self.ref_hash,
            "ref_frozen_at": self.frozen_at,
            "ref_roles": list(self.payload.get("reference_roles") or []),
            "ref_batches": list(self.payload.get("reference_units") or []),
            "ref_n": self.reference_n,
            "bin_edges_sha256": self.bin_edges_sha256(),
            "method_params_sha256": self.method_params_sha256(),
            "superseded_ref_id": self.superseded_ref_id,
        }

    def to_payload(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self.payload))

    @classmethod
    def from_payload(cls, payload: Dict[str, Any], verify: bool = True) -> "FrozenReference":
        return cls(payload, verify=verify)

    @classmethod
    def load(cls, path, verify: bool = True) -> "FrozenReference":
        from pathlib import Path

        config_path = Path(path)
        if not config_path.is_file():
            raise ReferenceError("缺少冻结参照文件: {}".format(config_path))
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(payload, verify=verify)
