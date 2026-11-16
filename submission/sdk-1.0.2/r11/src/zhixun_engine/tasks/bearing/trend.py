"""轴承跨快照趋势诊断（同整根轴承、可比工况内；冻结目标=RUL 回归，分钟）。

数据边界与语义
--------------
- 本轮冻结：官方 B 包 ``cpu-b-rul-*`` 是 **34 维 → 分钟 RUL 回归**（与 T3 一致），
  不把"正常/早期退化/严重退化"三分类健康标签放进正式路径；本模块只做趋势事实，
  不训练、不预测、不晋升。
- 趋势只在**同一根轴承内部**跨快照计算（按整根分组，不跨轴承拼接）；不同轴承只做
  同工况内的并列统计比较，不混合成一条序列。
- 工况来自包内 ``meta.source`` 的目录名（35Hz12kN / 37.5Hz11kN / 40Hz10kN）；
  聚合按工况分别进行，不跨工况汇池。
- ``Bearing3_5`` 锁定：不读取（本模块只消费包内公开 JSONL，包内本就不含 _5 轴承）。
- 特征直接取官方包 JSONL 的 34 维（双通道×17）；"包络指标"用 ``spectral_rms`` 与
  ``band3_energy_6k_12k`` 作为高频/包络能量代理（包内未提供显式包络特征，
  这一点在产物与文档中显式标注）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BEARING_CHANNELS = ("horizontal", "vertical")
# 官方包 34 维字段（与任务 T3 的 BEARING_FIELDS 一致）
BEARING_FIELDS = (
    "band1_energy_0_2k",
    "band2_energy_2k_6k",
    "band3_energy_6k_12k",
    "crest_factor",
    "dominant_freq",
    "impulse_factor",
    "kurtosis",
    "margin_factor",
    "mean_abs",
    "peak",
    "peak_to_peak",
    "rms",
    "shape_factor",
    "skewness",
    "spectral_centroid",
    "spectral_kurtosis",
    "spectral_rms",
)
# 趋势诊断使用的字段（每通道）；包络代理字段单独标注
TREND_FIELDS = (
    "rms",
    "kurtosis",
    "crest_factor",
    "margin_factor",
    "spectral_centroid",
    "spectral_rms",
    "band3_energy_6k_12k",
)
ENVELOPE_PROXY_FIELDS = ("spectral_rms", "band3_energy_6k_12k")
MIN_SUPPORT_SNAPSHOTS = 50
TREND_EPS = 1e-12
CONDITION_BY_PREFIX = {
    "Bearing1": "35Hz12kN",
    "Bearing2": "37.5Hz11kN",
    "Bearing3": "40Hz10kN",
}
LOCKED_BEARING = "Bearing3_5"
SUPPORT_NOTE = (
    "趋势统计只在同一根轴承内部跨快照计算；不同轴承不拼接；"
    "快照数 < {} 的轴承标记 INSUFFICIENT_SUPPORT，其趋势数值只作记录、不进入工况汇池统计".format(
        MIN_SUPPORT_SNAPSHOTS
    )
)


class TrendError(RuntimeError):
    """Raised when trend inputs violate whole-bearing grouping or schema."""


def condition_for_bearing(bearing: str) -> str:
    if bearing == LOCKED_BEARING:
        raise TrendError("locked bearing {} must never be read".format(LOCKED_BEARING))
    for prefix, condition in CONDITION_BY_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise TrendError("unknown bearing {}".format(bearing))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    position = 0
    while position < len(values):
        end = position + 1
        while end < len(values) and sorted_values[end] == sorted_values[position]:
            end += 1
        average = (position + 1 + end) / 2.0
        ranks[order[position:end]] = average
        position = end
    return ranks


def spearman_tau(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation; None when either series is constant."""

    left = np.asarray(x, dtype=np.float64)
    right = np.asarray(y, dtype=np.float64)
    if left.shape != right.shape or len(left) < 3:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if left_ranks.std() == 0.0 or right_ranks.std() == 0.0:
        return None
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def linear_trend(snapshots: Sequence[int], values: Sequence[float]) -> Dict[str, Any]:
    """OLS/rank trend facts for one bearing series (no cross-bearing concatenation)."""

    x = np.asarray([float(snapshot) for snapshot in snapshots], dtype=np.float64)
    y = np.asarray([float(value) for value in values], dtype=np.float64)
    if x.shape != y.shape or not len(x):
        raise TrendError("snapshot/value shape mismatch")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise TrendError("non-finite trend input")
    n = int(len(y))
    first = float(y[0])
    last = float(y[-1])
    drift = last - first
    relative_drift = drift / abs(first) if abs(first) > TREND_EPS else None
    if n >= 2:
        x_mean = float(x.mean())
        y_mean = float(y.mean())
        sxx = float(np.sum((x - x_mean) ** 2))
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx) if sxx > 0 else 0.0
        intercept = y_mean - slope * x_mean
        residual = y - (slope * x + intercept)
        ss_res = float(np.sum(residual ** 2))
        ss_tot = float(np.sum((y - y_mean) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    else:
        slope = 0.0
        r2 = None
    if n >= 2:
        differences = np.diff(y)
        monotonic_fraction = float(np.mean(differences >= 0.0))
        positive_fraction = float(np.mean(differences > 0.0))
        negative_fraction = float(np.mean(differences < 0.0))
    else:
        monotonic_fraction = None
        positive_fraction = None
        negative_fraction = None
    head = max(1, int(math.floor(n * 0.2)))
    tail = max(1, int(math.floor(n * 0.2)))
    early_mean = float(y[:head].mean())
    late_mean = float(y[-tail:].mean())
    late_early_delta = late_mean - early_mean
    direction = "UP" if slope > TREND_EPS else "DOWN" if slope < -TREND_EPS else "FLAT"
    return {
        "n_snapshots": n,
        "snapshot_min": int(x[0]),
        "snapshot_max": int(x[-1]),
        "first": first,
        "last": last,
        "drift": drift,
        "relative_drift": relative_drift,
        "ols_slope_per_snapshot": slope,
        "ols_r2": r2,
        "spearman_tau": spearman_tau(list(x), list(y)),
        "up_fraction": positive_fraction,
        "down_fraction": negative_fraction,
        "non_decreasing_fraction": monotonic_fraction,
        "early_mean_20pct": early_mean,
        "late_mean_20pct": late_mean,
        "late_minus_early": late_early_delta,
        "relative_late_minus_early": late_early_delta / abs(early_mean)
        if abs(early_mean) > TREND_EPS
        else None,
        "direction": direction,
        "support": "OK" if n >= MIN_SUPPORT_SNAPSHOTS else "INSUFFICIENT_SUPPORT",
        "support_note": SUPPORT_NOTE,
    }


def rows_by_bearing(rows: Iterable[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    """Group package rows by whole bearing; validates ids and drops nothing."""

    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        meta = row.get("meta") or {}
        bearing = meta.get("bearing")
        if not isinstance(bearing, str) or not bearing:
            raise TrendError("row {} misses meta.bearing".format(row.get("id")))
        if row.get("id") != "xjtu_{}_s{:06d}".format(bearing, int(meta["snapshot"])):
            raise TrendError("row id/meta mismatch: {}".format(row.get("id")))
        grouped.setdefault(bearing, []).append(row)
    for bearing, items in grouped.items():
        items.sort(key=lambda row: int(row["meta"]["snapshot"]))
        snapshots = [int(row["meta"]["snapshot"]) for row in items]
        if snapshots != list(range(1, len(items) + 1)):
            raise TrendError("{} snapshots are not contiguous 1..N".format(bearing))
    return grouped


def bearing_series(
    rows: Sequence[Mapping[str, Any]], channel: str, field: str
) -> Tuple[List[int], List[float]]:
    """Extract one bearing's series; refuses to mix snapshots from another bearing."""

    if channel not in BEARING_CHANNELS or field not in BEARING_FIELDS:
        raise TrendError("unknown channel/field {}.{}".format(channel, field))
    bearings = {(row.get("meta") or {}).get("bearing") for row in rows}
    if len(bearings) != 1:
        raise TrendError("series must come from exactly one bearing, got {}".format(bearings))
    snapshots: List[int] = []
    values: List[float] = []
    for row in sorted(rows, key=lambda item: int(item["meta"]["snapshot"])):
        snapshots.append(int(row["meta"]["snapshot"]))
        values.append(float(row["inputs"]["features"][channel][field]))
    return snapshots, values


def compute_trends(
    rows: Iterable[Mapping[str, Any]],
    *,
    fields: Sequence[str] = TREND_FIELDS,
    channels: Sequence[str] = BEARING_CHANNELS,
) -> Dict[str, Any]:
    """Per-bearing trend table (never concatenates different bearings)."""

    grouped = rows_by_bearing(rows)
    table: Dict[str, Any] = {}
    for bearing in sorted(grouped):
        grouped_rows = grouped[bearing]
        condition = condition_for_bearing(bearing)
        entry: Dict[str, Any] = {
            "bearing": bearing,
            "condition": condition,
            "snapshots": len(grouped_rows),
            "series": {},
        }
        for channel in channels:
            for field in fields:
                snapshots, values = bearing_series(grouped_rows, channel, field)
                entry["series"]["{}.{}".format(channel, field)] = {
                    "envelope_proxy": field in ENVELOPE_PROXY_FIELDS,
                    **linear_trend(snapshots, values),
                }
        table[bearing] = entry
    return table


def aggregate_by_condition(trend_table: Mapping[str, Any]) -> Dict[str, Any]:
    """Condition-scoped aggregates; no cross-condition pooling."""

    conditions: Dict[str, List[Mapping[str, Any]]] = {}
    for bearing, entry in trend_table.items():
        conditions.setdefault(entry["condition"], []).append(entry)
    aggregates: Dict[str, Any] = {}
    for condition in sorted(conditions):
        entries = conditions[condition]
        series_names = sorted(entries[0]["series"]) if entries else []
        series_summary: Dict[str, Any] = {}
        for name in series_names:
            metric_names = (
                "drift",
                "relative_drift",
                "ols_slope_per_snapshot",
                "ols_r2",
                "spearman_tau",
            )
            summary: Dict[str, Any] = {}
            for metric in metric_names:
                values = [
                    entry["series"][name][metric]
                    for entry in entries
                    if entry["series"][name].get("support") == "OK"
                    and entry["series"][name][metric] is not None
                ]
                summary[metric] = {
                    "count": len(values),
                    "median": float(np.median(values)) if values else None,
                    "min": float(min(values)) if values else None,
                    "max": float(max(values)) if values else None,
                }
            summary["bearings_with_trend_support"] = sum(
                1 for entry in entries if entry["series"][name]["support"] == "OK"
            )
            series_summary[name] = summary
        aggregates[condition] = {
            "condition": condition,
            "bearings": [entry["bearing"] for entry in entries],
            "bearing_count": len(entries),
            "series": series_summary,
            "pooling_rule": "aggregates computed within one condition only; no cross-condition pooling",
        }
    return aggregates


def trend_summary_facts(trend_table: Mapping[str, Any]) -> Dict[str, Any]:
    """Compact diagnostics used in run result/checks."""

    bearings = sorted(trend_table)
    full_support = [
        bearing for bearing in bearings if trend_table[bearing]["snapshots"] >= MIN_SUPPORT_SNAPSHOTS
    ]
    insufficient = [
        bearing
        for bearing in bearings
        if trend_table[bearing]["snapshots"] < MIN_SUPPORT_SNAPSHOTS
    ]
    rms_directions = {}
    kurtosis_directions = {}
    for bearing in bearings:
        rms = trend_table[bearing]["series"]["horizontal.rms"]
        kurt = trend_table[bearing]["series"]["horizontal.kurtosis"]
        rms_directions[bearing] = rms["direction"]
        kurtosis_directions[bearing] = kurt["direction"]
    return {
        "bearing_count": len(bearings),
        "bearings_with_trend_support": len(full_support),
        "insufficient_support_bearings": insufficient,
        "min_support_snapshots": MIN_SUPPORT_SNAPSHOTS,
        "horizontal_rms_direction": rms_directions,
        "horizontal_kurtosis_direction": kurtosis_directions,
        "conditions": sorted({trend_table[bearing]["condition"] for bearing in bearings}),
        "support_note": SUPPORT_NOTE,
    }


__all__ = [
    "BEARING_CHANNELS",
    "BEARING_FIELDS",
    "TREND_FIELDS",
    "ENVELOPE_PROXY_FIELDS",
    "MIN_SUPPORT_SNAPSHOTS",
    "CONDITION_BY_PREFIX",
    "LOCKED_BEARING",
    "SUPPORT_NOTE",
    "TrendError",
    "condition_for_bearing",
    "spearman_tau",
    "linear_trend",
    "rows_by_bearing",
    "bearing_series",
    "compute_trends",
    "aggregate_by_condition",
    "trend_summary_facts",
]
