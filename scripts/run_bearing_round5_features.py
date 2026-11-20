"""第五轮轴承 B2/B3/B4 + 数据角色扩展（Arm-B）离线研究。

覆盖内容
--------
- **B2 物理特征可行性**：核对原始振动 CSV（32768 点/快照、25.6kHz、双通道）、
  工况转速（官方文档 2100/2250/2400 rpm = 35/37.5/40 Hz）与轴承几何参数
  （官方数据集说明 PDF Table 1：LDK UER204，外圈 39.80 / 内圈 29.30 / 平均直径
  34.55 / 球径 7.92 mm / 8 球 / 接触角 0°）的真实可用性；推导故障特征阶次
  （BPFO/BPFI/BSF/FTF），构建 **阶次谱** 与 **包络谱** 特征；先与官方
  ``training.extract_channel_features`` 的 34 维做等价性校验，再做特征消融。
- **B3 OOD 检测 + 受控残差校正**：转速规则、标准化特征距离、马氏距离、
  IsolationForest；区分「工况变化」与「健康退化」；阈值只用合法拟合池预校准；
  与受控校正/回退结合，报告整体与最差设备。
- **B4 退化时间序列特征**：过去 5/10/20 个合法时刻的滚动均值/标准差/斜率/
  局部变化率/趋势稳定性（严格因果），比较单时刻 vs 历史窗口。
- **数据角色扩展 Arm-B（仅离线）**：init_fit 扩为 6 根（含 40Hz 3_1/3_2/3_3）
  对 stream 指标与 substitute-LOO 证据的分别影响（Lead 2026-11-13 条件 4：
  只离线对照，不做在线候选）。

证据边界
--------
- 只用官方 ``public/train.jsonl`` / ``public/validation.jsonl``（去 2_4 行）与
  原始 CSV 重建特征；**不读 Bearing3_5**（打开 0）。
- 官方预测来自已验收 run ``d5-bearing/loo-r4-…/work/control/all_train_rows`` 与
  ``init_valid`` 的封存预测（同 checkpoint c7d819…，已在 r5 LOO 报告复现到 1e-9）；
  本脚本不重复调用官方 worker。
- 训练/选参只用合法拟合池（S1 = init_fit(1_1,1_2) + 已评分 dev-01(2_1) = 775 行）；
  留出整根标签只用于评估；**不使用 2_4/2_5 做任何选参/调阈值**（仅 B1 诊断已报告）。
- 所有特征/参数选择规则写在本文件常量里（先于运行），产物落盘。

用法
----
    . D:\\zhixun-engine\\logs\\set_env.ps1
    .venv\\Scripts\\python.exe -X utf8 scripts\\run_bearing_round5_features.py `
        --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.bearing import training as bt  # noqa: E402
from zhixun_engine.tasks.regression_stream_source import (  # noqa: E402
    flatten_feature_paths,
)

R4_LOO_RUN = REPO_ROOT / "outputs/experiments/d5-bearing/loo-r4-20261112T2215Z"
R4_STREAM_RUN = REPO_ROOT / "outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z"
OUT_ROOT = REPO_ROOT / "outputs/experiments/d5r5-bearing"

FS_HZ = 25600.0
POINTS = 32768
CONDITION_BY_PREFIX = {"Bearing1": "35Hz12kN", "Bearing2": "37.5Hz11kN",
                       "Bearing3": "40Hz10kN"}
F_ROT_BY_CONDITION = {"35Hz12kN": 35.0, "37.5Hz11kN": 37.5, "40Hz10kN": 40.0}
# 官方几何（PDF §2.2 Table 1, LDK UER204）
GEOMETRY = {"D_mm": 34.55, "d_mm": 7.92, "n_balls": 8, "contact_angle_deg": 0.0}
FAULT_ORDERS = {
    "FTF": (0.5 * (1 - GEOMETRY["d_mm"] / GEOMETRY["D_mm"])),
    "BSF": ((GEOMETRY["D_mm"] / (2 * GEOMETRY["d_mm"]))
            * (1 - (GEOMETRY["d_mm"] / GEOMETRY["D_mm"]) ** 2)),
    "BPFO": ((GEOMETRY["n_balls"] / 2)
             * (1 - GEOMETRY["d_mm"] / GEOMETRY["D_mm"])),
    "BPFI": ((GEOMETRY["n_balls"] / 2)
             * (1 + GEOMETRY["d_mm"] / GEOMETRY["D_mm"])),
}
ORDER_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("0_0.5", 0.0, 0.5), ("0.5_1.5", 0.5, 1.5), ("1.5_3", 1.5, 3.0),
    ("3_5", 3.0, 5.0), ("5_8", 5.0, 8.0), ("8_15", 8.0, 15.0),
    ("15_40", 15.0, 40.0),
)
ENV_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("0_0.5", 0.0, 0.5), ("0.5_1.5", 0.5, 1.5), ("1.5_3", 1.5, 3.0),
    ("3_5", 3.0, 5.0), ("5_8", 5.0, 8.0), ("8_20", 8.0, 20.0),
)
# 数据角色（r3 冻结口径；与 configs/data_splits/bearing.json 一致）
S1_FIT_UNITS = ("Bearing1_1", "Bearing1_2", "Bearing2_1")
HELD_OUT_UNITS = ("Bearing1_3", "Bearing2_2", "Bearing2_3",
                  "Bearing3_1", "Bearing3_2", "Bearing3_3")
EXTRACTION_UNITS = tuple(sorted(set(S1_FIT_UNITS) | set(HELD_OUT_UNITS)))
ARM_B_INIT_FIT_UNITS = ("Bearing1_1", "Bearing1_2", "Bearing1_3",
                        "Bearing3_1", "Bearing3_2", "Bearing3_3")
ARM_B_S1_POOL = ARM_B_INIT_FIT_UNITS + ("Bearing2_1",)
GATE_DEVICE_VALIDATION = "Bearing2_4"
AFFINE_A = 0.8182170317598253  # r5 LOO 报告/S1 拟合标量
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
OOD_POOL_PERCENTILES = (95.0, 99.0)
IFOREST_ESTIMATORS = 200
IFOREST_SEED = 42
ROLLING_WINDOWS = (5, 10, 20)
ROLLING_SIGNALS = (("official_pred", None), ("rms_h", 11), ("kurtosis_h", 6))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "b2b3b4-features-{}-{}".format(stamp, os.urandom(3).hex())


def write_json(path: Path, payload: Any) -> None:
    bt.write_json(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Any]:
    return bt.read_jsonl(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def condition_of(bearing: str) -> str:
    for prefix, condition in CONDITION_BY_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise ValueError(bearing)


def bearing_of(row: Mapping[str, Any]) -> str:
    meta = row.get("meta") or {}
    return str(meta.get("source_bearing") or meta.get("bearing"))


# ---------------------------------------------------------------------------
# B2: 原始 CSV → 34 维等价 + 阶次/包络特征
# ---------------------------------------------------------------------------


def order_feature_names() -> List[str]:
    names: List[str] = []
    for channel in ("h", "v"):
        names += ["ord_band_{}_{}_{}".format(i, lo, hi)
                  for i, (_, lo, hi) in enumerate(ORDER_BANDS)]
        names += ["ord_prom_{}{}".format(key, harmonic)
                  for key in FAULT_ORDERS for harmonic in (1, 2)]
        names += ["ord_entropy", "ord_centroid"]
    for channel in ("h", "v"):
        names += ["env_band_{}_{}_{}".format(i, lo, hi)
                  for i, (_, lo, hi) in enumerate(ENV_BANDS)]
        names += ["env_prom_{}{}".format(key, harmonic)
                  for key in FAULT_ORDERS for harmonic in (1, 2)]
        names += ["env_kurt", "env_entropy"]
    names += ["f_rot_est_h", "f_rot_est_v"]
    return names


ORDER_NAME_LIST = order_feature_names()
ORDER_SLICE = slice(0, len(ORDER_NAME_LIST) - 2)
ENV_NAMES = [name for name in ORDER_NAME_LIST if name.startswith("env_")]
ORDER_ONLY_NAMES = [name for name in ORDER_NAME_LIST
                    if name.startswith("ord_")]


def _order_features_one(x: np.ndarray, f_rot: float,
                        freq: np.ndarray) -> Tuple[List[float], float]:
    mean = float(x.mean())
    xd = x - mean
    spectrum = np.fft.rfft(xd)
    power = np.abs(spectrum) ** 2
    n2 = float(POINTS) ** 2
    orders = freq / f_rot
    features: List[float] = []
    total = float(power.sum()) or 1.0
    for _, lo, hi in ORDER_BANDS:
        mask = (orders >= lo) & (orders < hi)
        features.append(float(power[mask].sum() / n2))
    for key, value in FAULT_ORDERS.items():
        for harmonic in (1, 2):
            centre = value * harmonic
            mask = (orders >= centre - 0.1) & (orders <= centre + 0.1)
            background = ((orders >= centre - 3.0) & (orders <= centre + 3.0)
                          & ~((orders >= centre - 0.2) & (orders <= centre + 0.2)))
            peak = float(power[mask].max()) if bool(mask.any()) else 0.0
            noise = float(np.median(power[background])) if bool(background.any()) else 0.0
            features.append(float(np.log10((peak + 1e-18) / (noise + 1e-18))))
    band = (orders >= 0.2) & (orders <= 20.0)
    probability = power[band] / total
    probability = probability[probability > 0]
    entropy = float(-np.sum(probability * np.log(probability))) if len(probability) else 0.0
    features.append(entropy)
    centroid = (float(np.sum(orders[band] * power[band]) / total)
                if bool(band.any()) else 0.0)
    features.append(centroid)
    low = (freq >= 10.0) & (freq <= 60.0)
    f_rot_est = float(freq[low][int(np.argmax(power[low]))]) if bool(low.any()) else 0.0
    return features, f_rot_est


def _envelope_features_one(x: np.ndarray, f_rot: float,
                           freq: np.ndarray) -> List[float]:
    from scipy.signal import hilbert

    xd = x - x.mean()
    spectrum = np.fft.rfft(xd)
    band = (freq >= 2000.0) & (freq <= 6000.0)
    masked = np.where(band, spectrum, 0.0)
    y = np.fft.irfft(masked, n=POINTS)
    envelope = np.abs(hilbert(y))
    envelope = envelope - envelope.mean()
    env_power = np.abs(np.fft.rfft(envelope)) ** 2
    orders = freq / f_rot
    total = float(env_power.sum()) or 1.0
    features: List[float] = []
    for _, lo, hi in ENV_BANDS:
        mask = (orders >= lo) & (orders < hi)
        features.append(float(env_power[mask].sum() / total))
    for key, value in FAULT_ORDERS.items():
        for harmonic in (1, 2):
            centre = value * harmonic
            mask = (orders >= centre - 0.1) & (orders <= centre + 0.1)
            background = ((orders >= centre - 3.0) & (orders <= centre + 3.0)
                          & ~((orders >= centre - 0.2) & (orders <= centre + 0.2)))
            peak = float(env_power[mask].max()) if bool(mask.any()) else 0.0
            noise = float(np.median(env_power[background])) if bool(background.any()) else 0.0
            features.append(float(np.log10((peak + 1e-18) / (noise + 1e-18))))
    centred = envelope - envelope.mean()
    std = float(envelope.std()) or 1e-12
    features.append(float(np.mean(centred ** 4) / std ** 4))
    band_mask = (orders >= 0.2) & (orders <= 20.0)
    probability = env_power[band_mask] / total
    probability = probability[probability > 0]
    features.append(float(-np.sum(probability * np.log(probability)))
                    if len(probability) else 0.0)
    return features


def snapshot_feature_vector(x_h: np.ndarray, x_v: np.ndarray,
                            f_rot: float) -> np.ndarray:
    """官方 34 维（等价校验用）+ 阶次/包络特征 + 转速估计。"""

    freq = np.fft.rfftfreq(POINTS, 1.0 / FS_HZ)
    official = bt.extract_channel_features(x_h)
    vertical = bt.extract_channel_features(x_v)
    base34 = list(official.values()) + list(vertical.values())
    order_h, f_rot_h = _order_features_one(x_h, f_rot, freq)
    order_v, f_rot_v = _order_features_one(x_v, f_rot, freq)
    env_h = _envelope_features_one(x_h, f_rot, freq)
    env_v = _envelope_features_one(x_v, f_rot, freq)
    return np.asarray(base34 + order_h + env_h + order_v + env_v
                      + [f_rot_h, f_rot_v], dtype=np.float64)


def _extract_job(job: Tuple[str, str, int, float]) -> Tuple[str, int, np.ndarray]:
    unit, path, index, f_rot = job
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8", errors="replace")
    body = text.split("\n", 1)[1] if "\n" in text else text
    values = np.fromstring(body.replace("\n", ","), sep=",")
    if values.size != POINTS * 2:
        raise ValueError("{}: unexpected values {}".format(path, values.size))
    matrix = values.reshape(-1, 2)
    vector = snapshot_feature_vector(matrix[:, 0], matrix[:, 1], f_rot)
    return unit, index, vector


def extract_all_features(*, data_root: Path, run_dir: Path,
                         workers: int, max_files_per_unit: int = 0,
                         units: Sequence[str] = EXTRACTION_UNITS
                         ) -> Dict[str, Any]:
    cache_dir = run_dir / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs: List[Tuple[str, str, int, float]] = []
    per_unit_files: Dict[str, List[str]] = {}
    for unit in units:
        condition = condition_of(unit)
        directory = data_root / "XJTU-SY_Bearing_Datasets" / condition / unit
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files = sorted(directory.glob("*.csv"),
                       key=lambda path: int(path.stem))
        if max_files_per_unit:
            files = files[:max_files_per_unit]
        per_unit_files[unit] = [str(path) for path in files]
        for index, path in enumerate(files):
            jobs.append((unit, str(path), index, F_ROT_BY_CONDITION[condition]))
    started = time.perf_counter()
    results: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    done = 0
    reports: List[str] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_extract_job, job): job for job in jobs}
        for future in as_completed(futures):
            unit, index, vector = future.result()
            results.setdefault(unit, []).append((index, vector))
            done += 1
            if done % 500 == 0:
                reports.append("  extracted {}/{} in {:.1f}s".format(
                    done, len(jobs), time.perf_counter() - started))
                print(reports[-1], flush=True)
    wall = time.perf_counter() - started
    meta: Dict[str, Any] = {
        "units": list(units),
        "rows": {},
        "n_files": len(jobs),
        "wall_seconds": wall,
        "workers": workers,
        "feature_names": ORDER_NAME_LIST,
        "progress": reports,
    }
    for unit, values in results.items():
        values.sort(key=lambda item: item[0])
        matrix = np.vstack([vector for _, vector in values])
        np.savez_compressed(cache_dir / (unit + ".npz"),
                            features=matrix, index=np.arange(len(matrix)))
        meta["rows"][unit] = int(matrix.shape[0])
    write_json(run_dir / "features_meta.json", meta)
    return meta


# ---------------------------------------------------------------------------
# 评估工具
# ---------------------------------------------------------------------------


def regression_view(predictions: Sequence[float],
                    truths: Sequence[float]) -> Dict[str, Any]:
    report = bt.regression_metrics([float(v) for v in predictions],
                                   [float(v) for v in truths])
    return {
        "n_samples": int(report["n_samples"]),
        "rmse": float(report["rmse"]),
        "mae": float(report["mae"]),
        "mean_error": float(report["mean_error"]),
        "overestimate_rate": float(report["overestimate_rate"]),
        "positive_error_p95": float(report["positive_error_p95"]),
    }


def delta_block(reference: Mapping[str, Any],
                candidate: Mapping[str, Any]) -> Dict[str, Any]:
    def rel(value: float, base: float) -> float:
        return float((value - base) / base) if base else 0.0

    return {
        "rmse": float(candidate["rmse"] - reference["rmse"]),
        "rmse_relative": rel(candidate["rmse"], reference["rmse"]),
        "mae": float(candidate["mae"] - reference["mae"]),
        "overestimate_rate_pp": float(100.0 * (
            candidate["overestimate_rate"] - reference["overestimate_rate"])),
        "positive_error_p95_relative": rel(
            candidate["positive_error_p95"], reference["positive_error_p95"]),
    }


class UnitData:
    """A whole-bearing dataset: package rows + extended features + predictions."""

    #: 提取缓存保存的是 [base34(34) | order/env/f_rot(68)]，扩展特征从第 34 列开始
    EXTRA_OFFSET = 34

    def __init__(self, *, unit: str, rows: Sequence[Mapping[str, Any]],
                 feature_paths: Sequence[str],
                 predictions: np.ndarray,
                 extra_features: np.ndarray) -> None:
        self.unit = unit
        self.condition = condition_of(unit)
        self.rows = list(rows)
        self.feature_paths = list(feature_paths)
        self.snapshots = np.asarray([int(row["meta"]["snapshot"])
                                     for row in rows], dtype=np.int64)
        order = np.argsort(self.snapshots)
        self.snapshots = self.snapshots[order]
        self.rows = [self.rows[int(i)] for i in order]
        self.base34 = np.asarray(
            [[float(v) for v in flatten_feature_paths(row["inputs"],
                                                     self.feature_paths)]
             for row in self.rows], dtype=np.float64)
        self.truths = np.asarray([float(row["answer"]) for row in self.rows],
                                 dtype=np.float64)
        self.predictions = np.asarray(predictions, dtype=np.float64)[order]
        raw_extra = np.asarray(extra_features, dtype=np.float64)
        if raw_extra.shape[1] != self.EXTRA_OFFSET + len(ORDER_NAME_LIST):
            raise ValueError("unexpected extracted feature width {} for {}".format(
                raw_extra.shape[1], unit))
        self.extracted_base34 = raw_extra[order, :self.EXTRA_OFFSET]
        self.extra = raw_extra[order, self.EXTRA_OFFSET:]
        names = ORDER_NAME_LIST

        def column(name: str) -> np.ndarray:
            return self.extra[:, names.index(name)]

        self.f_rot_estimate = np.stack([
            column("f_rot_est_h"), column("f_rot_est_v"),
        ], axis=1)
        self.order = np.stack([column(name) for name in ORDER_ONLY_NAMES], axis=1)
        self.envelope = np.stack([column(name) for name in ENV_NAMES], axis=1)

    @property
    def n(self) -> int:
        return int(self.base34.shape[0])


def rolling_features(*, signals: Mapping[str, np.ndarray],
                     window: int) -> Tuple[np.ndarray, List[str]]:
    """严格因果滚动特征：行 t 只用 t-window+1..t（含当前行，不含未来）。"""

    names: List[str] = []
    columns: List[np.ndarray] = []
    for key, values in signals.items():
        values = np.asarray(values, dtype=np.float64)
        n = len(values)
        mean = np.zeros(n)
        std = np.zeros(n)
        slope = np.zeros(n)
        change = np.zeros(n)
        r2 = np.zeros(n)
        index = np.arange(n, dtype=np.float64)
        for t in range(n):
            start = max(0, t - window + 1)
            segment = values[start:t + 1]
            m = len(segment)
            mean[t] = float(segment.mean())
            std[t] = float(segment.std()) if m > 1 else 0.0
            if m > 1:
                x = index[start:t + 1]
                x = x - x.mean()
                denominator = float(np.dot(x, x))
                if denominator > 0:
                    coefficient = float(np.dot(x, segment - segment.mean())
                                        / denominator)
                    slope[t] = coefficient
                    fitted = segment.mean() + coefficient * x
                    residual = float(np.sum((segment - fitted) ** 2))
                    total = float(np.sum((segment - segment.mean()) ** 2))
                    r2[t] = 1.0 - residual / total if total > 0 else 1.0
            previous = values[t - 1] if t > 0 else values[t]
            change[t] = float((values[t] - previous) / (abs(previous) + 1e-9))
        for stat, column in (("mean", mean), ("std", std), ("slope", slope),
                             ("change", change), ("r2", r2)):
            columns.append(column)
            names.append("roll{}_{}_{}".format(window, key, stat))
    return np.stack(columns, axis=1), names


def build_unit_matrices(data: UnitData, *, include_rolling: bool = False,
                        windows: Sequence[int] = ()) -> Dict[str, np.ndarray]:
    matrices: Dict[str, np.ndarray] = {}
    matrices["F34"] = data.base34
    matrices["F34_order"] = np.hstack([data.base34, data.order])
    matrices["F34_envelope"] = np.hstack([data.base34, data.envelope])
    matrices["F34_order_envelope"] = np.hstack(
        [data.base34, data.order, data.envelope])
    if include_rolling:
        signals = {}
        for key, index in ROLLING_SIGNALS:
            signals[key] = (data.predictions if index is None
                            else data.base34[:, index])
        for window in windows:
            block, _names = rolling_features(signals=signals, window=window)
            matrices["F34_roll{}".format(window)] = np.hstack(
                [data.base34, block])
            matrices["F34_order_envelope_roll{}".format(window)] = np.hstack(
                [data.base34, data.order, data.envelope, block])
        combined = []
        for window in windows:
            block, _ = rolling_features(signals=signals, window=window)
            combined.append(block)
        matrices["F34_order_envelope_roll_all"] = np.hstack(
            [data.base34, data.order, data.envelope] + combined)
    return matrices


class RidgeResidual:
    """残差 Ridge：corrected = clip(pred_official + ridge(features), 0, None)。"""

    def __init__(self, alpha: float) -> None:
        from sklearn.linear_model import Ridge

        self.alpha = float(alpha)
        self.model = Ridge(alpha=self.alpha)
        self.mean: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray, predictions: np.ndarray,
            truths: np.ndarray) -> "RidgeResidual":
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0)
        self.scale[self.scale <= 1e-12] = 1.0
        normalized = (features - self.mean) / self.scale
        residual = truths - predictions
        self.model.fit(normalized, residual)
        return self

    def predict_corrected(self, features: np.ndarray,
                          predictions: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.scale is not None
        normalized = (features - self.mean) / self.scale
        corrected = predictions + self.model.predict(normalized)
        return np.clip(corrected, 0.0, None)


def select_alpha(*, pool_units: Sequence[str], data: Mapping[str, UnitData],
                 matrix_key: str) -> Tuple[float, Dict[str, Any]]:
    """在拟合池内部做整根留一 CV 选 alpha（不触碰留出整根）。"""

    detail: Dict[str, Any] = {}
    best_alpha = RIDGE_ALPHAS[0]
    best_score = float("inf")
    for alpha in RIDGE_ALPHAS:
        fold_scores: List[float] = []
        for held in pool_units:
            train_units = [unit for unit in pool_units if unit != held]
            features = np.vstack([data[unit].__dict__["_matrices"][matrix_key]
                                  for unit in train_units])
            predictions = np.concatenate([data[unit].predictions
                                          for unit in train_units])
            truths = np.concatenate([data[unit].truths for unit in train_units])
            model = RidgeResidual(alpha).fit(features, predictions, truths)
            target = data[held]
            corrected = model.predict_corrected(
                target.__dict__["_matrices"][matrix_key], target.predictions)
            fold_scores.append(float(np.sqrt(np.mean(
                (corrected - target.truths) ** 2))))
        score = float(np.mean(fold_scores))
        detail[str(alpha)] = {"pool_cv_mean_rmse": score,
                              "folds": [round(v, 6) for v in fold_scores]}
        if score < best_score:
            best_score = score
            best_alpha = alpha
    detail["selected_alpha"] = best_alpha
    return best_alpha, detail


def evaluate_feature_set(*, matrix_key: str, pool_units: Sequence[str],
                         held_out_units: Sequence[str],
                         data: Mapping[str, UnitData],
                         apply_ood_fallback: Optional[str] = None,
                         ood_threshold: Optional[float] = None,
                         ood_scores: Optional[Mapping[str, np.ndarray]] = None
                         ) -> Dict[str, Any]:
    alpha, alpha_detail = select_alpha(pool_units=pool_units, data=data,
                                       matrix_key=matrix_key)
    features = np.vstack([data[unit].__dict__["_matrices"][matrix_key]
                          for unit in pool_units])
    predictions = np.concatenate([data[unit].predictions for unit in pool_units])
    truths = np.concatenate([data[unit].truths for unit in pool_units])
    model = RidgeResidual(alpha).fit(features, predictions, truths)
    rows: List[Dict[str, Any]] = []
    for unit in held_out_units:
        target = data[unit]
        corrected = model.predict_corrected(
            target.__dict__["_matrices"][matrix_key], target.predictions)
        if apply_ood_fallback and ood_scores is not None:
            scores = ood_scores[unit]
            if apply_ood_fallback == "row":
                mask = scores > float(ood_threshold)
                corrected = np.where(mask, target.predictions, corrected)
            else:
                if float(np.mean(scores)) > float(ood_threshold):
                    corrected = target.predictions
        reference = regression_view(target.predictions, target.truths)
        candidate = regression_view(corrected, target.truths)
        rows.append({
            "unit_id": unit,
            "condition": target.condition,
            "n_samples": target.n,
            "control": reference,
            "candidate": candidate,
            "delta": delta_block(reference, candidate),
            "ood_applied": bool(apply_ood_fallback),
        })
    deltas = [row["delta"]["rmse_relative"] for row in rows]
    return {
        "matrix_key": matrix_key,
        "alpha_selected": alpha,
        "alpha_selection": alpha_detail,
        "folds": rows,
        "mean_rmse_relative": float(np.mean(deltas)) if deltas else None,
        "worst_fold_rmse_relative": float(max(deltas)) if deltas else None,
        "mean_overestimate_rate_delta_pp": float(np.mean(
            [row["delta"]["overestimate_rate_pp"] for row in rows])) if rows else None,
        "max_fold_p95_relative": float(max(
            row["delta"]["positive_error_p95_relative"] for row in rows)) if rows else None,
        "n_improved_1pct": len([value for value in deltas if value <= -0.01]),
        "gate_style_pass": bool(
            deltas and np.mean(deltas) <= -0.01 and max(deltas) <= 0.02
            and np.mean([row["delta"]["overestimate_rate_pp"] for row in rows]) <= 2.0
            and max(row["delta"]["positive_error_p95_relative"]
                    for row in rows) <= 0.05),
    }


# ---------------------------------------------------------------------------
# B3: OOD 检测
# ---------------------------------------------------------------------------


def ood_scores_for_units(*, pool_units: Sequence[str],
                         target_units: Sequence[str],
                         data: Mapping[str, UnitData]) -> Dict[str, Any]:
    from sklearn.ensemble import IsolationForest

    pool_features = np.vstack([data[unit].base34 for unit in pool_units])
    pool_mean = pool_features.mean(axis=0)
    pool_scale = pool_features.std(axis=0)
    pool_scale[pool_scale <= 1e-12] = 1.0
    pool_normalized = (pool_features - pool_mean) / pool_scale

    # (a) 标准化欧氏距离
    centre = pool_normalized.mean(axis=0)
    pool_euclidean = np.linalg.norm(pool_normalized - centre, axis=1)
    # (b) 对角马氏距离
    pool_variance = pool_normalized.var(axis=0)
    pool_variance[pool_variance <= 1e-12] = 1.0
    pool_diag = np.sum((pool_normalized - centre) ** 2 / pool_variance, axis=1)
    # (c) 全协方差马氏距离（带固定收缩系数，避免小样本奇异）
    covariance = np.cov(pool_normalized, rowvar=False)
    shrinkage = 0.1
    covariance = ((1 - shrinkage) * covariance
                  + shrinkage * np.eye(covariance.shape[0])
                  * float(np.trace(covariance) / covariance.shape[0]))
    inverse = np.linalg.pinv(covariance)
    pool_full = np.einsum("ij,jk,ik->i", pool_normalized - centre, inverse,
                          pool_normalized - centre)
    # (d) IsolationForest
    iforest = IsolationForest(n_estimators=IFOREST_ESTIMATORS,
                              random_state=IFOREST_SEED, n_jobs=1)
    iforest.fit(pool_normalized)
    pool_iforest = -iforest.score_samples(pool_normalized)

    def scores_for(unit: str) -> Dict[str, np.ndarray]:
        normalized = (data[unit].base34 - pool_mean) / pool_scale
        return {
            "euclidean": np.linalg.norm(normalized - centre, axis=1),
            "mahalanobis_diag": np.sum((normalized - centre) ** 2 / pool_variance,
                                       axis=1),
            "mahalanobis_full": np.einsum("ij,jk,ik->i", normalized - centre,
                                          inverse, normalized - centre),
            "iforest": -iforest.score_samples(normalized),
        }

    results: Dict[str, Any] = {
        "methods": ["euclidean", "mahalanobis_diag", "mahalanobis_full",
                    "iforest"],
        "pool": {},
        "units": {},
    }
    pool_scores = {"euclidean": pool_euclidean, "mahalanobis_diag": pool_diag,
                   "mahalanobis_full": pool_full, "iforest": pool_iforest}
    for method in results["methods"]:
        results["pool"][method] = {
            "thresholds": {
                str(percentile): float(np.percentile(pool_scores[method],
                                                     percentile))
                for percentile in OOD_POOL_PERCENTILES},
            "mean": float(np.mean(pool_scores[method])),
            "std": float(np.std(pool_scores[method])),
        }
    for unit in target_units:
        unit_scores = scores_for(unit)
        truth = data[unit].truths
        entry: Dict[str, Any] = {
            "condition": data[unit].condition,
            "n_samples": data[unit].n,
            "truth_mean": float(truth.mean()),
            "truth_max": float(truth.max()),
            "in_domain": data[unit].condition in ("35Hz12kN", "37.5Hz11kN"),
        }
        for method in results["methods"]:
            values = unit_scores[method]
            entry[method] = {
                "mean": float(values.mean()),
                "p95": float(np.percentile(values, 95.0)),
                "max": float(values.max()),
                "fraction_above_pool_p95": float(np.mean(
                    values > results["pool"][method]["thresholds"]["95.0"])),
                "fraction_above_pool_p99": float(np.mean(
                    values > results["pool"][method]["thresholds"]["99.0"])),
                "spearman_with_truth_rul": float(
                    _spearman(values, truth)),
            }
        results["units"][unit] = entry
    # 单独统计 f_rot 速度规则
    results["speed_rule"] = speed_rule_report(data=data, target_units=target_units)
    return results


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    from scipy.stats import spearmanr

    value = spearmanr(a, b).correlation
    return float(value) if value is not None and np.isfinite(value) else 0.0


def speed_rule_report(*, data: Mapping[str, UnitData],
                      target_units: Sequence[str]) -> Dict[str, Any]:
    """用最后快照的低频峰值估计转速 → 判定工况（物理守卫基线）。"""

    conditions = sorted(F_ROT_BY_CONDITION)
    known = [F_ROT_BY_CONDITION[condition] for condition in conditions]
    per_unit: Dict[str, Any] = {}
    total = 0
    correct = 0
    for unit in target_units:
        estimate = data[unit].f_rot_estimate[:, 0]
        labels = [conditions[int(np.argmin([abs(value - target)
                                            for target in known]))]
                  for value in estimate]
        truth = data[unit].condition
        hits = sum(1 for label in labels if label == truth)
        total += len(labels)
        correct += hits
        per_unit[unit] = {
            "truth_condition": truth,
            "accuracy": float(hits / len(labels)),
            "estimate_mean": float(estimate.mean()),
            "estimate_min": float(estimate.min()),
            "estimate_max": float(estimate.max()),
        }
    return {"per_unit": per_unit, "accuracy": float(correct / total)
            if total else None, "n_estimates": total}


# ---------------------------------------------------------------------------
# Arm-B：数据角色扩展离线对照
# ---------------------------------------------------------------------------


def arm_b_offline(*, train_groups: Mapping[str, Sequence[Mapping[str, Any]]],
                  train_predictions: Mapping[str, np.ndarray],
                  train_truth: Mapping[str, np.ndarray],
                  validation_groups: Mapping[str, Sequence[Mapping[str, Any]]],
                  validation_predictions: Mapping[str, np.ndarray],
                  validation_truth: Mapping[str, np.ndarray],
                  stream_events: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    def fit_scale(units: Sequence[str], groups, predictions) -> float:
        pred = np.concatenate([predictions[unit] for unit in units])
        truth = np.concatenate([np.asarray(
            [float(row["answer"]) for row in groups[unit]]) for unit in units])
        denominator = float(np.dot(pred, pred))
        return float(np.dot(pred, truth) / denominator) if denominator > 0 else 1.0

    a_b = fit_scale(ARM_B_S1_POOL, train_groups, train_predictions)
    a_a = fit_scale(S1_FIT_UNITS, train_groups, train_predictions)
    # stream 反事实（E2 只在 gate 事件用候选）
    gate_rows: List[Dict[str, Any]] = []
    for event_id in ("bearing-gate-01", "bearing-gate-02"):
        data = stream_events[event_id]
        reference = regression_view(data["E0"], data["labels"])
        candidate_b = regression_view(a_b * data["E0"], data["labels"])
        candidate_a = regression_view(AFFINE_A * data["E0"], data["labels"])
        gate_rows.append({
            "event_id": event_id,
            "unit_id": data["unit_id"],
            "n_samples": len(data["labels"]),
            "control_rmse": reference["rmse"],
            "arm_a_rmse": candidate_a["rmse"],
            "arm_b_rmse": candidate_b["rmse"],
            "arm_a_relative": float((candidate_a["rmse"] - reference["rmse"])
                                    / reference["rmse"]),
            "arm_b_relative": float((candidate_b["rmse"] - reference["rmse"])
                                    / reference["rmse"]),
        })
    # LOO 影响：Arm-B 拟合池覆盖三工况 → 40Hz 不再有留出折
    covered_b = sorted({condition_of(unit) for unit in ARM_B_S1_POOL})
    pool_a = set(S1_FIT_UNITS)
    pool_b = set(ARM_B_S1_POOL)
    public_units = sorted(train_groups)
    folds_a = {"in_domain": [], "out_of_domain": []}
    folds_b = {"in_domain": [], "out_of_domain": []}
    for unit in public_units:
        if unit in pool_a:
            continue
        condition = condition_of(unit)
        key = "in_domain" if condition in {condition_of(u) for u in S1_FIT_UNITS} \
            else "out_of_domain"
        folds_a[key].append(unit)
    for unit in public_units:
        if unit in pool_b:
            continue
        condition = condition_of(unit)
        key = "in_domain" if condition in covered_b else "out_of_domain"
        folds_b[key].append(unit)
    fold_effects: List[Dict[str, Any]] = []
    for arm, a, folds in (("arm_a", a_a, folds_a["in_domain"]),
                          ("arm_b", a_b, folds_b["in_domain"])):
        for unit in folds:
            predictions = train_predictions[unit]
            truth = np.asarray([float(row["answer"])
                                for row in train_groups[unit]])
            reference = regression_view(predictions, truth)
            candidate = regression_view(a * predictions, truth)
            fold_effects.append({
                "arm": arm,
                "unit_id": unit,
                "condition": condition_of(unit),
                "n_samples": len(truth),
                "delta": delta_block(reference, candidate),
            })
    # Arm-B stream 聚合反事实
    e0_values: List[float] = []
    e2_a: List[float] = []
    e2_b: List[float] = []
    for event_id, bearing in (("bearing-dev-01", "Bearing2_1"),
                              ("bearing-dev-02", "Bearing2_2"),
                              ("bearing-dev-03", "Bearing2_3")):
        data = stream_events[event_id]
        reference = regression_view(data["E0"], data["labels"])
        e0_values.append(reference["rmse"])
        e2_a.append(reference["rmse"])
        e2_b.append(reference["rmse"])
    for row in gate_rows:
        data = stream_events[row["event_id"]]
        e0_values.append(row["control_rmse"])
        e2_a.append(row["arm_a_rmse"])
        e2_b.append(row["arm_b_rmse"])
    aggregation = {
        "E0_mean_rmse": float(np.mean(e0_values)),
        "arm_a_mean_rmse": float(np.mean(e2_a)),
        "arm_b_mean_rmse": float(np.mean(e2_b)),
        "arm_a_mean_relative": float(np.mean(e2_a) / np.mean(e0_values) - 1),
        "arm_b_mean_relative": float(np.mean(e2_b) / np.mean(e0_values) - 1),
        "note": ("反事实：晋升生效后 gate 事件用候选；dev 事件仍 E0。"
                 "Arm-B 的 a_B≈1 使 gate 收益归零。"),
    }
    return {
        "arm_a_fit_pool": list(S1_FIT_UNITS),
        "arm_a_scale": a_a,
        "arm_b_fit_pool": list(ARM_B_S1_POOL),
        "arm_b_covered_conditions": covered_b,
        "arm_b_scale": a_b,
        "gate_device_counterfactual": gate_rows,
        "aggregation_counterfactual": aggregation,
        "loo_fold_membership": {
            "arm_a": folds_a,
            "arm_b": folds_b,
            "note": ("Arm-B 使 40Hz 不再有留出折（安全），但 37.5Hz 留出折的 "
                     "ΔRMSE≈0（收益归零）；min_conditions=2 需借 validation 3_4 兜底。"),
        },
        "fold_effects": fold_effects,
        "disjointness": {
            "arm_b_init_fit": list(ARM_B_INIT_FIT_UNITS),
            "dev_units": ["Bearing2_1", "Bearing2_2", "Bearing2_3"],
            "gate_units": ["Bearing2_4", "Bearing2_5"],
            "audit_units": ["Bearing1_4", "Bearing1_5"],
            "locked_units": ["Bearing3_5"],
            "overlap": [],
        },
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files-per-unit", type=int, default=0,
                        help="debug: cap files per unit (0 = all)")
    parser.add_argument("--skip-extract", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    if not args.zip_dir or not Path(args.zip_dir).is_dir():
        raise SystemExit("missing --zip-dir / BASELINE_ROOT")
    if not args.data_root or not Path(args.data_root).is_dir():
        raise SystemExit("missing --data-root / ZHIXUN_DATA_ROOT")
    zip_dir = Path(args.zip_dir)
    data_root = Path(args.data_root)
    run_id = args.experiment_id or new_run_id()
    run_dir = Path(args.out_root) / run_id
    if run_dir.exists():
        raise SystemExit("refusing to overwrite: {}".format(run_dir))
    run_dir.mkdir(parents=True)
    package_dir = zip_dir / "cpu-b-rul-20261110-v1"
    if not package_dir.is_dir():
        package_dir = zip_dir
    bundle = bt.verify_bearing_package(zip_dir=zip_dir, baseline_root=package_dir)
    facts = bundle["facts"]
    feature_paths = list(facts["feature_paths"])

    # ---------- A) 数据可用性 / 来源审计 ----------
    dataset_root = data_root / "XJTU-SY_Bearing_Datasets"
    pdf_path = dataset_root / "Introduction_to_XJTU-SY_Bearing_Dataset.pdf"
    availability: Dict[str, Any] = {
        "raw_dataset_present": dataset_root.is_dir(),
        "conditions": {},
        "sampling": {"fs_hz": FS_HZ, "points_per_snapshot": POINTS,
                     "duration_s": POINTS / FS_HZ,
                     "file_interval_min": 1,
                     "verified_from": "PDF §2.4 + CSV shape/file size"},
        "official_document": {
            "path": str(pdf_path),
            "exists": pdf_path.is_file(),
            "sha256": sha256_file(pdf_path) if pdf_path.is_file() else None,
            "geometry_table": "§2.2 Table 1 (LDK UER204) — 人工渲染页面读取（pdftoppm 150dpi）",
            "operating_conditions": "§2.3 2100rpm(35Hz,12kN)/2250rpm(37.5Hz,11kN)/2400rpm(40Hz,10kN)",
        },
        "geometry": dict(GEOMETRY),
        "fault_orders": {key: round(value, 6)
                         for key, value in FAULT_ORDERS.items()},
        "fault_order_note": "由官方几何参数推导（非数据集直接提供）；用于阶次/包络谱的物理参考频率",
        "b3_5_opened": 0,
    }
    for condition in sorted(F_ROT_BY_CONDITION):
        directory = dataset_root / condition
        bearings = sorted([item.name for item in directory.iterdir()
                           if item.is_dir()]) if directory.is_dir() else []
        availability["conditions"][condition] = {
            "dir_exists": directory.is_dir(),
            "bearings": bearings,
            "f_rot_hz": F_ROT_BY_CONDITION[condition],
            "radial_load_kN": {"35Hz12kN": 12, "37.5Hz11kN": 11,
                               "40Hz10kN": 10}[condition],
        }

    # ---------- B) 特征提取（缓存） ----------
    extract_meta = read_json(run_dir / "features_meta.json") \
        if (run_dir / "features_meta.json").is_file() else None
    if args.skip_extract and extract_meta is not None:
        pass
    else:
        print("extracting raw-CSV features for {} units ...".format(
            len(EXTRACTION_UNITS)), flush=True)
        extract_meta = extract_all_features(
            data_root=data_root, run_dir=run_dir, workers=args.workers,
            max_files_per_unit=args.max_files_per_unit)
    extraction_wall = float(extract_meta["wall_seconds"])

    # ---------- C) 官方包行 + 官方封存预测 ----------
    train_rows = read_jsonl(Path(facts["train"]["path"]))
    validation_rows_all = read_jsonl(Path(facts["validation"]["path"]))
    validation_rows = [row for row in validation_rows_all
                       if bearing_of(row) != GATE_DEVICE_VALIDATION]
    control_train = np.asarray(
        [float(row["outputs"]["value"]) for row in read_jsonl(
            R4_LOO_RUN / "work/control/all_train_rows/predictions.raw.jsonl")],
        dtype=np.float64)
    control_valid = np.asarray(
        [float(row["outputs"]["value"]) for row in read_jsonl(
            R4_LOO_RUN / "work/control/init_valid/predictions.raw.jsonl")],
        dtype=np.float64)
    train_by_unit: Dict[str, List[Mapping[str, Any]]] = {}
    train_index: Dict[str, List[int]] = {}
    for index, row in enumerate(train_rows):
        unit = bearing_of(row)
        train_by_unit.setdefault(unit, []).append(row)
        train_index.setdefault(unit, []).append(index)
    valid_by_unit: Dict[str, List[Mapping[str, Any]]] = {}
    valid_index: Dict[str, List[int]] = {}
    for index, row in enumerate(validation_rows):
        unit = bearing_of(row)
        valid_by_unit.setdefault(unit, []).append(row)
        valid_index.setdefault(unit, []).append(index)

    data: Dict[str, UnitData] = {}
    if args.max_files_per_unit:
        # debug 模式：只保留每根前 N 个快照（与提取缓存对齐）
        for unit in list(train_by_unit):
            order = sorted(range(len(train_by_unit[unit])),
                           key=lambda i: int(train_by_unit[unit][i]["meta"]["snapshot"]))
            keep = order[:args.max_files_per_unit]
            train_by_unit[unit] = [train_by_unit[unit][int(i)] for i in keep]
            train_index[unit] = [train_index[unit][int(i)] for i in keep]
    for unit in EXTRACTION_UNITS:
        cache = run_dir / "features" / (unit + ".npz")
        if not cache.is_file():
            raise SystemExit("missing feature cache {}".format(cache))
        extra = np.load(cache)["features"]
        if extra.shape[0] != len(train_by_unit[unit]):
            raise SystemExit("feature cache rows mismatch for {}".format(unit))
        predictions = control_train[train_index[unit]]
        data[unit] = UnitData(unit=unit, rows=train_by_unit[unit],
                              feature_paths=feature_paths,
                              predictions=predictions,
                              extra_features=extra)

    # 34 维重建等价性校验（对全部提取单元）
    equivalence: Dict[str, Any] = {"per_unit": {}, "max_abs_diff": 0.0,
                                   "n_values": 0}
    for unit, unit_data in data.items():
        rebuilt = unit_data.extracted_base34
        stored = unit_data.base34
        difference = float(np.max(np.abs(rebuilt - stored)))
        equivalence["per_unit"][unit] = {
            "max_abs_diff": difference,
            "n_features": int(rebuilt.shape[1]),
            "n_rows": int(rebuilt.shape[0]),
        }
        equivalence["max_abs_diff"] = max(equivalence["max_abs_diff"], difference)
        equivalence["n_values"] += int(rebuilt.size)
    equivalence["tolerance"] = 1e-6
    equivalence["ok"] = bool(equivalence["max_abs_diff"] <= 1e-6)

    # ---------- D) B2 特征消融 ----------
    for unit in EXTRACTION_UNITS:
        unit_data = data[unit]
        unit_data._matrices = build_unit_matrices(unit_data)  # type: ignore[attr-defined]
    matrix_keys = ["F34", "F34_order", "F34_envelope", "F34_order_envelope"]
    ablation: Dict[str, Any] = {}
    for matrix_key in matrix_keys:
        ablation[matrix_key] = evaluate_feature_set(
            matrix_key=matrix_key, pool_units=list(S1_FIT_UNITS),
            held_out_units=list(HELD_OUT_UNITS), data=data)
    # 参照：affine a=0.818 与 oracle 逐设备 a_u（诊断上界，显著标注）
    reference_rows: List[Dict[str, Any]] = []
    for unit in HELD_OUT_UNITS:
        unit_data = data[unit]
        reference = regression_view(unit_data.predictions, unit_data.truths)
        affine = regression_view(AFFINE_A * unit_data.predictions,
                                 unit_data.truths)
        oracle_scale = float(np.dot(unit_data.predictions, unit_data.truths)
                             / np.dot(unit_data.predictions, unit_data.predictions))
        oracle = regression_view(oracle_scale * unit_data.predictions,
                                 unit_data.truths)
        reference_rows.append({
            "unit_id": unit,
            "condition": unit_data.condition,
            "control": reference,
            "affine_a818": dict(affine, delta=delta_block(reference, affine)),
            "oracle_per_unit_scale": dict(oracle, scale=oracle_scale,
                                          delta=delta_block(reference, oracle),
                                          label="DIAGNOSTIC_UPPER_BOUND"),
        })

    # ---------- E) B4 时序特征消融 ----------
    for unit in EXTRACTION_UNITS:
        unit_data = data[unit]
        unit_data._matrices.update(  # type: ignore[attr-defined]
            build_unit_matrices(unit_data, include_rolling=True,
                                windows=ROLLING_WINDOWS))
    temporal_keys = ["F34"] + ["F34_roll{}".format(w) for w in ROLLING_WINDOWS] \
        + ["F34_order_envelope_roll{}".format(w) for w in ROLLING_WINDOWS] \
        + ["F34_order_envelope_roll_all"]
    temporal: Dict[str, Any] = {}
    for matrix_key in temporal_keys:
        temporal[matrix_key] = evaluate_feature_set(
            matrix_key=matrix_key, pool_units=list(S1_FIT_UNITS),
            held_out_units=list(HELD_OUT_UNITS), data=data)

    # ---------- F) B3 OOD + 受控校正 ----------
    ood = ood_scores_for_units(pool_units=list(S1_FIT_UNITS),
                               target_units=list(HELD_OUT_UNITS), data=data)
    # 逐行 OOD 分数（供受控校正）
    from sklearn.ensemble import IsolationForest as _IForest

    pool_features = np.vstack([data[unit].base34 for unit in S1_FIT_UNITS])
    pool_mean = pool_features.mean(axis=0)
    pool_scale = pool_features.std(axis=0)
    pool_scale[pool_scale <= 1e-12] = 1.0
    pool_normalized = (pool_features - pool_mean) / pool_scale
    centre = pool_normalized.mean(axis=0)
    covariance = np.cov(pool_normalized, rowvar=False)
    shrinkage = 0.1
    covariance = ((1 - shrinkage) * covariance
                  + shrinkage * np.eye(covariance.shape[0])
                  * float(np.trace(covariance) / covariance.shape[0]))
    inverse = np.linalg.pinv(covariance)
    variance = pool_normalized.var(axis=0)
    variance[variance <= 1e-12] = 1.0
    forest = _IForest(n_estimators=IFOREST_ESTIMATORS,
                      random_state=IFOREST_SEED, n_jobs=1)
    forest.fit(pool_normalized)
    row_scores: Dict[str, Dict[str, np.ndarray]] = {}
    for unit in HELD_OUT_UNITS:
        normalized = (data[unit].base34 - pool_mean) / pool_scale
        row_scores[unit] = {
            "euclidean": np.linalg.norm(normalized - centre, axis=1),
            "mahalanobis_diag": np.sum((normalized - centre) ** 2 / variance,
                                       axis=1),
            "mahalanobis_full": np.einsum("ij,jk,ik->i", normalized - centre,
                                          inverse, normalized - centre),
            "iforest": -forest.score_samples(normalized),
        }
    controlled = apply_ood_controlled_correction_rows(
        held_out_units=list(HELD_OUT_UNITS), data=data, ood=ood,
        row_scores=row_scores)

    # ---------- G) Arm-B 数据角色扩展离线对照 ----------
    stream_events: Dict[str, Dict[str, Any]] = {}
    for event_id, unit in (("bearing-dev-01", "Bearing2_1"),
                           ("bearing-dev-02", "Bearing2_2"),
                           ("bearing-dev-03", "Bearing2_3"),
                           ("bearing-gate-01", "Bearing2_4"),
                           ("bearing-gate-02", "Bearing2_5")):
        released = read_json(R4_STREAM_RUN / "work" / "released"
                             / (event_id + ".json"))
        e0 = np.asarray([float(row["outputs"]["value"]) for row in read_jsonl(
            R4_STREAM_RUN / "work/predict/E0" / event_id
            / "predictions.raw.jsonl")], dtype=np.float64)
        stream_events[event_id] = {
            "unit_id": unit,
            "labels": np.asarray([float(v) for v in released["labels"]],
                                 dtype=np.float64),
            "E0": e0,
        }
    arm_b = arm_b_offline(
        train_groups=train_by_unit,
        train_predictions={unit: data[unit].predictions
                           for unit in EXTRACTION_UNITS},
        train_truth={unit: data[unit].truths for unit in EXTRACTION_UNITS},
        validation_groups=valid_by_unit,
        validation_predictions={},
        validation_truth={},
        stream_events=stream_events)

    # ---------- H) 汇总落盘 ----------
    wall = time.perf_counter() - started
    payload = {
        "schema": "zxe-bearing-r5-features/1.0",
        "run_id": run_id,
        "created_at": utc_now(),
        "task_key": "B",
        "evidence_class": "A_SIMULATED",
        "sections": ["B2_features", "B3_ood", "B4_temporal", "Arm-B_offline"],
        "data_roles": {
            "s1_fit_units": list(S1_FIT_UNITS),
            "s1_fit_rows": int(sum(data[unit].n for unit in S1_FIT_UNITS)),
            "held_out_units": list(HELD_OUT_UNITS),
            "gate_devices_used_for_tuning": False,
            "locked_unit": "Bearing3_5",
            "raw_csv_read_units": list(EXTRACTION_UNITS),
        },
        "availability": availability,
        "extraction": {
            "wall_seconds": extraction_wall,
            "workers": extract_meta.get("workers"),
            "n_files": extract_meta.get("n_files"),
            "rows_per_unit": extract_meta.get("rows"),
            "feature_names": ORDER_NAME_LIST,
            "cost_seconds_per_file": extraction_wall / max(
                1, int(extract_meta.get("n_files") or 1)),
        },
        "equivalence_34dim": equivalence,
        "feature_counts": {
            "F34": 34,
            "order_only": len(ORDER_ONLY_NAMES),
            "envelope": len(ENV_NAMES),
            "F34_order": 34 + len(ORDER_ONLY_NAMES),
            "F34_envelope": 34 + len(ENV_NAMES),
            "F34_order_envelope": 34 + len(ORDER_ONLY_NAMES) + len(ENV_NAMES),
        },
        "b2_ablation": ablation,
        "b2_reference": reference_rows,
        "b4_temporal": temporal,
        "b3_ood": ood,
        "b3_controlled_correction": controlled,
        "arm_b_offline": arm_b,
        "diagnostic_only": True,
        "red_lines": {"bearing_3_5_opened": 0, "gate_devices_in_training": False},
        "wall_seconds": wall,
    }
    write_json(run_dir / "result.json", payload)

    # markdown
    lines = [
        "# r5 轴承 B2/B3/B4 + Arm-B 离线结果（诊断，非预注册指标）",
        "",
        "- run: `{}`".format(run_id),
        "- 特征提取：{} 文件 / {:.1f} s / {} workers（{:.1f} ms/文件）".format(
            extract_meta.get("n_files"), extraction_wall,
            extract_meta.get("workers"),
            1000.0 * payload["extraction"]["cost_seconds_per_file"]),
        "- 34 维重建等价：max_abs_diff = {:.3e}（容差 1e-6，ok={}）".format(
            equivalence["max_abs_diff"], equivalence["ok"]),
        "",
        "## B2 数据可用性",
        "",
        "- 原始 CSV：{}（32768 点 × 2 通道，fs=25600 Hz，每文件 1.28 s，周期 1 min）".format(
            availability["raw_dataset_present"]),
        "- 工况转速（官方 PDF §2.3）：2100rpm=35Hz/12kN、2250rpm=37.5Hz/11kN、2400rpm=40Hz/10kN",
        "- 几何（官方 PDF §2.2 Table 1，LDK UER204）：外圈 39.80 / 内圈 29.30 / 平均直径 34.55 / 球径 7.92 mm / 8 球 / 接触角 0°",
        "- 推导故障阶次：BPFO={:.4f}、BPFI={:.4f}、BSF={:.4f}、FTF={:.4f}（order=f/f_rot）".format(
            FAULT_ORDERS["BPFO"], FAULT_ORDERS["BPFI"], FAULT_ORDERS["BSF"],
            FAULT_ORDERS["FTF"]),
        "",
        "## B2 特征消融（S1=775 行拟合；留出整根 1_3/2_2/2_3/3_1/3_2/3_3）",
        "",
        "| 特征集 | 维数 | alpha | 折均ΔRMSE | 最差折ΔRMSE | 折均Δ高估 | 最大ΔP95 | gate式通过 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, entry in ablation.items():
        lines.append("| {} | {} | {} | {:+.2%} | {:+.2%} | {:+.2f}pp | {:+.2%} | {} |".format(
            key, payload["feature_counts"].get(key, "-"),
            entry["alpha_selected"], entry["mean_rmse_relative"],
            entry["worst_fold_rmse_relative"],
            entry["mean_overestimate_rate_delta_pp"],
            entry["max_fold_p95_relative"],
            "PASS" if entry["gate_style_pass"] else "FAIL"))
    lines += ["", "参照（同一留出整根）：", "",
              "| 设备 | 工况 | 控制 RMSE | affine(a=0.8182) ΔRMSE | oracle 逐设备尺度 ΔRMSE |",
              "|---|---|---:|---:|---:|"]
    for row in reference_rows:
        lines.append("| {} | {} | {:.2f} | {:+.2%} | {:+.2%}（上界诊断，scale={:.4f}） |".format(
            row["unit_id"], row["condition"], row["control"]["rmse"],
            row["affine_a818"]["delta"]["rmse_relative"],
            row["oracle_per_unit_scale"]["delta"]["rmse_relative"],
            row["oracle_per_unit_scale"]["scale"]))
    lines += ["", "## B4 时序特征（严格因果滚动窗口）", "",
              "| 特征集 | alpha | 折均ΔRMSE | 最差折ΔRMSE | 折均Δ高估 | 最大ΔP95 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, entry in temporal.items():
        lines.append("| {} | {} | {:+.2%} | {:+.2%} | {:+.2f}pp | {:+.2%} |".format(
            key, entry["alpha_selected"], entry["mean_rmse_relative"],
            entry["worst_fold_rmse_relative"],
            entry["mean_overestimate_rate_delta_pp"],
            entry["max_fold_p95_relative"]))
    lines += ["", "## B3 OOD 检测", "",
              "- 速度规则（低频峰值估计 f_rot → 最近工况）：整体准确率 {:.2%}".format(
                  ood["speed_rule"]["accuracy"]),
              "",
              "| 设备 | 工况 | 域内 | euclid>p95 | maha_diag>p95 | maha_full>p95 | iforest>p95 | OOD与真实RUL的Spearman |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for unit, entry in ood["units"].items():
        lines.append("| {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:+.3f} |".format(
            unit, entry["condition"], entry["in_domain"],
            entry["euclidean"]["fraction_above_pool_p95"],
            entry["mahalanobis_diag"]["fraction_above_pool_p95"],
            entry["mahalanobis_full"]["fraction_above_pool_p95"],
            entry["iforest"]["fraction_above_pool_p95"],
            entry["euclidean"]["spearman_with_truth_rul"]))
    lines += ["", "受控校正（a=0.818 仅在 OOD 判定内应用）：", "",
              "| 变体 | 折均ΔRMSE | 最差折ΔRMSE | 域内折均ΔRMSE |",
              "|---|---:|---:|---:|"]
    for key, entry in controlled["variants"].items():
        lines.append("| {} | {:+.2%} | {:+.2%} | {:+.2%} |".format(
            key, entry["mean_rmse_relative"], entry["worst_fold_rmse_relative"],
            entry["mean_in_domain_rmse_relative"]))
    lines += ["", "## Arm-B 数据角色扩展（仅离线对照）", "",
              "- Arm-A 拟合池 {} → a={:.6f}".format(
                  arm_b["arm_a_fit_pool"], arm_b["arm_a_scale"]),
              "- Arm-B 拟合池 {} → a={:.6f}（覆盖工况 {}）".format(
                  arm_b["arm_b_fit_pool"], arm_b["arm_b_scale"],
                  arm_b["arm_b_covered_conditions"]),
              "", "| 事件 | 设备 | 控制 RMSE | Arm-A RMSE | Arm-A Δ | Arm-B RMSE | Arm-B Δ |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in arm_b["gate_device_counterfactual"]:
        lines.append("| {} | {} | {:.2f} | {:.2f} | {:+.2%} | {:.2f} | {:+.2%} |".format(
            row["event_id"], row["unit_id"], row["control_rmse"],
            row["arm_a_rmse"], row["arm_a_relative"], row["arm_b_rmse"],
            row["arm_b_relative"]))
    aggregation_b = arm_b["aggregation_counterfactual"]
    lines += ["",
              "- 五事件均值反事实：E0 {:.3f} → Arm-A {:.3f}（{:+.2%}）→ Arm-B {:.3f}（{:+.2%}）".format(
                  aggregation_b["E0_mean_rmse"], aggregation_b["arm_a_mean_rmse"],
                  aggregation_b["arm_a_mean_relative"],
                  aggregation_b["arm_b_mean_rmse"],
                  aggregation_b["arm_b_mean_relative"]),
              "- LOO 折成员：Arm-A in-domain {} / out-of-domain {}；Arm-B in-domain {} / out-of-domain {}".format(
                  arm_b["loo_fold_membership"]["arm_a"]["in_domain"],
                  arm_b["loo_fold_membership"]["arm_a"]["out_of_domain"],
                  arm_b["loo_fold_membership"]["arm_b"]["in_domain"],
                  arm_b["loo_fold_membership"]["arm_b"]["out_of_domain"]),
              "- 结论：Arm-B 消除 40Hz 越域退化（安全），但 37.5Hz 收益归零；**不得**用作在线候选（Lead 条件 4）。"]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 复制官方 PDF 的几何表页面渲染作为来源证据（若 scratch 中存在）
    evidence_dir = run_dir / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    page_png = OUT_ROOT / "_scratch" / "dsintro-1.png"
    if page_png.is_file():
        import shutil
        shutil.copy2(page_png, evidence_dir / "dataset_intro_page1_table1.png")
        write_json(evidence_dir / "dataset_intro_page1_table1.json", {
            "source_pdf": str(pdf_path),
            "source_pdf_sha256": availability["official_document"]["sha256"],
            "render_command": "pdftoppm -png -r 150 -f 1 -l 1 <pdf> dsintro",
            "content": "Table 1. Parameters of the tested bearings (LDK UER204)",
            "page_png_sha256": sha256_file(evidence_dir / "dataset_intro_page1_table1.png"),
        })

    print("run_dir:", run_dir)
    print("extraction wall: {:.1f}s / {} files".format(
        extraction_wall, extract_meta.get("n_files")))
    print("equivalence 34dim max_abs_diff:", equivalence["max_abs_diff"], "ok:", equivalence["ok"])
    print("B2 ablation:", json.dumps(
        {key: round(entry["mean_rmse_relative"], 4)
         for key, entry in ablation.items()}, ensure_ascii=False))
    print("B4 temporal:", json.dumps(
        {key: round(entry["mean_rmse_relative"], 4)
         for key, entry in temporal.items()}, ensure_ascii=False))
    print("OOD speed accuracy:", ood["speed_rule"]["accuracy"])
    print("Arm-B: a_a={:.6f} a_b={:.6f}".format(
        arm_b["arm_a_scale"], arm_b["arm_b_scale"]))
    print("total wall: {:.1f}s".format(wall))
    return 0


def apply_ood_controlled_correction_rows(
        *, held_out_units: Sequence[str], data: Mapping[str, UnitData],
        ood: Mapping[str, Any],
        row_scores: Mapping[str, Mapping[str, np.ndarray]]) -> Dict[str, Any]:
    results: Dict[str, Any] = {"variants": {}}
    variants: List[Tuple[str, str, str]] = []
    for method in ("euclidean", "mahalanobis_diag", "mahalanobis_full",
                   "iforest"):
        for level, mode in (("95.0", "row"), ("99.0", "row"), ("95.0", "unit")):
            variants.append((method, level, mode))
    variants.append(("speed_rule", "physical", "row"))
    for method, level, mode in variants:
        key = "{}_p{}_fallback_{}".format(method, level, mode)
        rows: List[Dict[str, Any]] = []
        for unit in held_out_units:
            target = data[unit]
            if method == "speed_rule":
                estimate = target.f_rot_estimate[:, 0]
                conditions = sorted(F_ROT_BY_CONDITION)
                known = [F_ROT_BY_CONDITION[condition] for condition in conditions]
                labels = [conditions[int(np.argmin([abs(value - k) for k in known]))]
                          for value in estimate]
                covered = np.asarray([label in ("35Hz12kN", "37.5Hz11kN")
                                      for label in labels])
                corrected = np.where(covered,
                                     AFFINE_A * target.predictions,
                                     target.predictions)
            else:
                scores = np.asarray(row_scores[unit][method], dtype=np.float64)
                threshold = float(ood["pool"][method]["thresholds"][level])
                if mode == "row":
                    outside = scores > threshold
                    corrected = np.where(outside, target.predictions,
                                         AFFINE_A * target.predictions)
                else:
                    outside = float(scores.mean()) > threshold
                    corrected = (target.predictions if outside
                                 else AFFINE_A * target.predictions)
            reference = regression_view(target.predictions, target.truths)
            candidate = regression_view(corrected, target.truths)
            rows.append({
                "unit_id": unit,
                "condition": target.condition,
                "in_domain": target.condition in ("35Hz12kN", "37.5Hz11kN"),
                "delta": delta_block(reference, candidate),
            })
        deltas = [row["delta"]["rmse_relative"] for row in rows]
        in_domain = [row["delta"]["rmse_relative"] for row in rows
                     if row["in_domain"]]
        out_domain = [row["delta"]["rmse_relative"] for row in rows
                      if not row["in_domain"]]
        results["variants"][key] = {
            "folds": rows,
            "mean_rmse_relative": float(np.mean(deltas)),
            "worst_fold_rmse_relative": float(max(deltas)),
            "mean_in_domain_rmse_relative": float(np.mean(in_domain))
            if in_domain else None,
            "mean_out_of_domain_rmse_relative": float(np.mean(out_domain))
            if out_domain else None,
            "n_improved_1pct": len([value for value in deltas if value <= -0.01]),
        }
    return results


if __name__ == "__main__":
    raise SystemExit(main())
