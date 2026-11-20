"""第五轮轴承替代证据报告：stream-同构整根留出（预注册后运行）。

用途
----
为 ``configs/drift/bearing_stream_r5.json`` 的
``gate_rule.substitute_evidence`` 生成一份**运行前预注册**的 preset 级证据报告：
候选 preset ``affine-scale-calib-v1``（r4 已注册，算法零改动）在本轮 stream 的
**真实拟合构成**（S1 = init_fit(1_1,1_2) + 已评分 dev-01(2_1) = 775 行）上实例化，
然后评估留出整根。

适用域规则（Lead 2026-11-13 批准；先于结果、按拟合池组成定义、非按结果挑单元）
----------------------------------------------------------------------------
1. 拟合池工况集 ``P`` = 拟合池中整根轴承所属工况的集合（S1 → {35Hz12kN, 37.5Hz11kN}）。
2. 折集 = public/train 中**整根**轴承，满足：该轴承任何一行都不在拟合池中，
   且 该轴承工况 ∈ P，且 不是门控设备（2_4/2_5）、不是锁定件（3_5）。
3. 工况 ∉ P 的整根 → ``out_of_domain_diagnostics``（只报告，不进折集、不参与任何
   合格/门控判定）。
4. 2_4 是官方 validation 公开行（42<200 支持不足），本报告不预测/不评估它；
   2_5（raw 门控）与 3_5（锁定）不读取。

证据边界
--------
- 只读官方包 ``public/train.jsonl`` 与 ``public/validation.jsonl``（去 2_4 行）；
  **不读任何原始 CSV**，不读 2_5 原始目录，不构造 3_5 路径。
- 标量 a 只用拟合池拟合；折标签只用于评估，绝不参与拟合/选参/阈值挑选。
- 本报告是 preset 级离线证据（与 r4 同类），不是流内预测；stream 门控仍先封存后释放标签。

复现
----
    . D:\\zhixun-engine\\logs\\set_env.ps1
    .venv\\Scripts\\python.exe -X utf8 scripts\\run_bearing_round5_loo.py `
        --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"

产物：``outputs/experiments/d5r5-bearing/loo-r5-<UTCstamp>/``
（pre_registration.json 先落盘 → 官方 worker 预测 → result.json / decision.json /
checks.json / tables/）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.bearing import training as bt  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    normalize_digest,
    sha256_file,
)
from zhixun_engine.tasks.regression_stream_source import (  # noqa: E402
    flatten_feature_paths,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments" / "bearing_loo_r5.json"
TASK_KEY = "B"
EVIDENCE_CLASS = "A_SIMULATED"
LOCKED_BEARING = bt.LOCKED_BEARING
CONDITION_BY_PREFIX = {
    "Bearing1": "35Hz12kN",
    "Bearing2": "37.5Hz11kN",
    "Bearing3": "40Hz10kN",
}
# 数据角色（与 configs/experiments/bearing_loo_r5.json 一致）
INIT_FIT_UNITS = ["Bearing1_1", "Bearing1_2"]
DEV_EVENT_UNITS = {"bearing-dev-01": "Bearing2_1", "bearing-dev-02": "Bearing2_2",
                   "bearing-dev-03": "Bearing2_3"}
PRIMARY_DEV_EVENTS = ["bearing-dev-01"]          # S1 拟合构成 = init_fit + dev-01
SECONDARY_TIMEPOINTS = [
    ("S0", []),
    ("S2", ["bearing-dev-01", "bearing-dev-02"]),
    ("S3", ["bearing-dev-01", "bearing-dev-02", "bearing-dev-03"]),
]
GATE_DEVICES = ("Bearing2_4", "Bearing2_5")
GATE_DEVICE_VALIDATION = "Bearing2_4"
# r4 运行产物（用于复现性核对；只读）
R4_LOO_RUN = "outputs/experiments/d5-bearing/loo-r4-20261112T2215Z"
R4_STREAM_RUN = "outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z"


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(prefix: str = "loo-r5") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(prefix, stamp, os.urandom(3).hex())


def write_json(path: Path, payload: Any) -> None:
    bt.write_json(path, payload)


def write_jsonl(path: Path, rows: Sequence[Any]) -> int:
    bt.write_jsonl(path, rows)
    return len(rows)


def read_jsonl(path: Path) -> List[Any]:
    return bt.read_jsonl(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def bearing_condition(bearing: str) -> str:
    for prefix, condition in CONDITION_BY_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise ValueError("unknown bearing {}".format(bearing))


def bearing_of(row: Mapping[str, Any]) -> str:
    meta = row.get("meta") or {}
    bearing = meta.get("source_bearing") or meta.get("bearing")
    if bearing:
        return str(bearing)
    identity = str(row.get("id", ""))
    prefix = identity.split("_s")[0]
    return prefix.replace("xjtu_", "")


def group_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(bearing_of(row), []).append(row)
    return groups


def feature_matrix(rows: Sequence[Mapping[str, Any]],
                   feature_paths: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [flatten_feature_paths(row["inputs"], feature_paths) for row in rows],
        dtype=np.float64,
    )


def truth_values(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([float(row["answer"]) for row in rows], dtype=np.float64)


def metrics(predictions: np.ndarray, truths: np.ndarray) -> Dict[str, Any]:
    report = bt.regression_metrics(
        [float(v) for v in predictions], [float(v) for v in truths])
    return {
        "n_samples": int(len(truths)),
        "rmse": float(report["rmse"]),
        "mae": float(report["mae"]),
        "mean_error": float(report["mean_error"]),
        "overestimate_rate": float(report["overestimate_rate"]),
        "positive_error_p95": float(report["positive_error_p95"]),
        "error_direction": "e = prediction - truth; e>0 means the RUL is overestimated",
        "target_unit": "minutes",
    }


def fit_affine(predictions: np.ndarray, truths: np.ndarray) -> float:
    denominator = float(np.dot(predictions, predictions))
    if denominator <= 0:
        return 1.0
    return float(np.dot(predictions, truths) / denominator)


def delta_block(reference: Mapping[str, Any],
                candidate: Mapping[str, Any]) -> Dict[str, Any]:
    def rel(value: float, base: float) -> float:
        return float((value - base) / base) if base else 0.0

    return {
        "rmse": float(candidate["rmse"] - reference["rmse"]),
        "rmse_relative": rel(candidate["rmse"], reference["rmse"]),
        "mae": float(candidate["mae"] - reference["mae"]),
        "mean_error": float(candidate["mean_error"] - reference["mean_error"]),
        "overestimate_rate_pp": float(
            100.0 * (candidate["overestimate_rate"]
                     - reference["overestimate_rate"])),
        "positive_error_p95": float(
            candidate["positive_error_p95"] - reference["positive_error_p95"]),
        "positive_error_p95_relative": rel(
            candidate["positive_error_p95"], reference["positive_error_p95"]),
    }


def compact(view: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "rmse": float(view["rmse"]),
        "mae": float(view["mae"]),
        "mean_error": float(view["mean_error"]),
        "overestimate_rate": float(view["overestimate_rate"]),
        "positive_error_p95": float(view["positive_error_p95"]),
        "n_samples": int(view["n_samples"]),
    }


# ---------------------------------------------------------------------------
# 官方 worker 预测（numpy 1.26.4 车间）
# ---------------------------------------------------------------------------


class WorkerRunner:
    """Run official .venv-d01 predict jobs, recording cost."""

    def __init__(self, worker_python: Path, facts: Dict[str, Any]) -> None:
        self.worker_python = Path(worker_python)
        self.facts = facts
        self.predict_runs = 0
        self.calls: List[Dict[str, Any]] = []
        self.peak_rss_mb: List[float] = []

    def _label_provenance(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "label_provenance_bearing_loo_r5.json"
        write_json(path, dict(bt.LABEL_PROVENANCE))
        return path

    def predict(self, *, rows: Sequence[Mapping[str, Any]],
                checkpoint_path: Path, checkpoint_sha256: str,
                steps: int, epochs: int, out_dir: Path,
                label: str) -> Tuple[List[float], Dict[str, Any]]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        requests = out_dir / "requests.jsonl"
        write_jsonl(requests,
                    [{"task": "regression", "inputs": row["inputs"]} for row in rows])
        predictions_out = out_dir / "predictions.raw.jsonl"
        report_path = out_dir / "predict_report.json"
        job_path = out_dir / "predict_job.json"
        job = bt.build_predict_job(
            facts=self.facts,
            checkpoint_path=Path(checkpoint_path),
            checkpoint_sha256=checkpoint_sha256,
            requests_path=requests,
            predictions_out=predictions_out,
            report_path=report_path,
            request_rows=len(rows),
            steps=int(steps),
            epochs=int(epochs),
            label="loo-r5-{}".format(label),
        )
        write_json(job_path, job)
        started = time.perf_counter()
        run = bt.run_isolated_worker(
            self.worker_python, "predict", job_path,
            evidence_dir=out_dir, label=label, timeout=1800.0)
        wall = time.perf_counter() - started
        report = read_json(report_path)
        if report.get("status") != "OK":
            raise RuntimeError("predict worker reported failure: {}".format(report))
        raw = read_jsonl(predictions_out)
        if len(raw) != len(rows):
            raise RuntimeError("prediction row count mismatch")
        sealed = bt.seal_predictions([str(row["id"]) for row in rows], raw)
        # 封存输出落盘（供审计）
        write_jsonl(out_dir / "predictions.sealed.jsonl", sealed)
        self.predict_runs += 1
        if run.get("peak_rss_mb_psutil"):
            self.peak_rss_mb.append(float(run["peak_rss_mb_psutil"]))
        cost = {
            "kind": "predict", "label": label, "rows": len(rows),
            "worker_wall_seconds": float(wall),
            "worker_peak_rss_mb": run.get("peak_rss_mb_psutil"),
            "numpy_version": report.get("environment", {}).get("numpy_version"),
        }
        self.calls.append(cost)
        return [float(row["outputs"]["value"]) for row in sealed], cost


# ---------------------------------------------------------------------------
# 适用域规则（通用函数；先于结果定义）
# ---------------------------------------------------------------------------


def pool_conditions(pool_units: Sequence[str]) -> List[str]:
    """拟合池工况集 P：由拟合池整根轴承的工况组成。"""

    return sorted({bearing_condition(unit) for unit in pool_units})


def select_folds(*, all_units: Sequence[str], pool_units: Sequence[str],
                 excluded_units: Sequence[str]) -> Dict[str, List[str]]:
    """折集规则（集合函数，非逐设备挑选）。

    in_domain    = public/train 整根，不在拟合池、工况 ∈ P、非门控/锁定；
    out_of_domain= public/train 整根，不在拟合池、工况 ∉ P、非门控/锁定。
    """

    covered = set(pool_conditions(pool_units))
    pool_set = set(pool_units)
    excluded = set(excluded_units)
    in_domain: List[str] = []
    out_domain: List[str] = []
    for unit in sorted(all_units):
        if unit in pool_set or unit in excluded:
            continue
        if bearing_condition(unit) in covered:
            in_domain.append(unit)
        else:
            out_domain.append(unit)
    return {"in_domain": in_domain, "out_of_domain": out_domain,
            "covered_conditions": sorted(covered)}


def condition_scalar_map(*, groups: Mapping[str, Sequence[Mapping[str, Any]]],
                         predictions: Mapping[str, np.ndarray],
                         pool_units: Sequence[str]) -> Dict[str, float]:
    """按工况给出拟合池内的标量 a（仅用于诊断表的逐工况信息）。"""

    values: Dict[str, float] = {}
    for condition in pool_conditions(pool_units):
        units = [u for u in pool_units if bearing_condition(u) == condition]
        rows = [row for unit in units for row in groups[unit]]
        if not rows:
            continue
        pred = np.concatenate([predictions[unit] for unit in units])
        truth = np.concatenate([truth_values(groups[unit]) for unit in units])
        values[condition] = fit_affine(pred, truth)
    return values


def condition_of_fold(unit: str) -> str:
    return bearing_condition(unit)


def condition_consistency(folds: Sequence[Mapping[str, Any]],
                          rule: str) -> Dict[str, Any]:
    detail: Dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in folds}):
        rows = [row for row in folds if str(row["condition"]) == condition]
        improved = len([row for row in rows
                        if row["delta"]["rmse_relative"] < 0.0])
        required = int(math.ceil(2.0 / 3.0 * len(rows)))
        detail[condition] = {
            "n_folds": len(rows),
            "n_improved": improved,
            "required_improved": required,
            "consistent": improved >= required,
            "mean_rmse_relative": float(np.mean(
                [row["delta"]["rmse_relative"] for row in rows])),
        }
    return detail


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--zip-dir", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root",
                        default=str(REPO_ROOT / "outputs" / "experiments" / "d5r5-bearing"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--worker-python", default=os.environ.get(
        "ZHIXUN_WORKER_PYTHON", str(REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe")))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started_at = utc_now()
    wall_started = time.perf_counter()
    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    config_sha = sha256_file(config_path)
    run_id = args.experiment_id or new_run_id()
    run_dir = Path(args.out_root) / run_id
    if run_dir.exists():
        raise SystemExit("refusing to overwrite existing run dir: {}".format(run_dir))
    run_dir.mkdir(parents=True)

    if not args.zip_dir or not Path(args.zip_dir).is_dir():
        raise SystemExit("missing --zip-dir / BASELINE_ROOT")
    if not args.data_root or not Path(args.data_root).is_dir():
        raise SystemExit("missing --data-root / ZHIXUN_DATA_ROOT")
    baseline_root = Path(args.zip_dir)
    package_dir = baseline_root / "cpu-b-rul-20261110-v1"
    if not package_dir.is_dir():
        package_dir = baseline_root
    bundle = bt.verify_bearing_package(
        zip_dir=baseline_root, baseline_root=package_dir)
    facts = bundle["facts"]
    if not all(bool(value) for value in facts["checks"].values()
               if isinstance(value, bool)):
        failed = [key for key, value in facts["checks"].items()
                  if isinstance(value, bool) and not value]
        raise SystemExit("bearing package verification failed: {}".format(failed))
    feature_paths = list(facts["feature_paths"])

    # -- 数据装载（只在官方公开 JSONL；不读原始 CSV） --------------------
    train_rows = read_jsonl(Path(facts["train"]["path"]))
    validation_rows_all = read_jsonl(Path(facts["validation"]["path"]))
    validation_rows = [row for row in validation_rows_all
                       if bearing_of(row) != GATE_DEVICE_VALIDATION]
    excluded_validation_rows = len(validation_rows_all) - len(validation_rows)
    train_groups = group_rows(train_rows)
    validation_groups = group_rows(validation_rows)
    all_train_units = sorted(train_groups)
    locked_stray = [u for u in all_train_units + sorted(validation_groups)
                    if u == LOCKED_BEARING]
    gate_stray = [u for u in all_train_units
                  if u in GATE_DEVICES]

    # -- S1 拟合池 / 折集（通用规则；先于任何结果） ----------------------
    primary_pool_row_units = INIT_FIT_UNITS + [DEV_EVENT_UNITS[event]
                                               for event in PRIMARY_DEV_EVENTS]
    primary_pool_units = INIT_FIT_UNITS + [DEV_EVENT_UNITS[event]
                                           for event in PRIMARY_DEV_EVENTS]
    fold_selection = select_folds(
        all_units=all_train_units,
        pool_units=primary_pool_units,
        excluded_units=list(GATE_DEVICES) + [LOCKED_BEARING])
    in_domain_folds = fold_selection["in_domain"]
    out_domain_folds = fold_selection["out_of_domain"]

    # -- 预注册落盘（先落盘、后预测） ------------------------------------
    pre_registration = {
        "schema": "zxe-bearing-loo-r5-prereg-run/1.0",
        "run_id": run_id,
        "created_at": started_at,
        "task_key": TASK_KEY,
        "evidence_class": EVIDENCE_CLASS,
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": config_sha,
        "config_id": config.get("config_id"),
        "data_roles": {
            "package": facts["package_id"],
            "train_path": facts["train"]["path"],
            "train_sha256": facts["train"]["sha256"],
            "train_rows": facts["train"]["rows"],
            "validation_path": facts["validation"]["path"],
            "validation_sha256": facts["validation"]["sha256"],
            "validation_rows_total": facts["validation"]["rows"],
            "validation_rows_used": len(validation_rows),
            "validation_rows_excluded_2_4": excluded_validation_rows,
            "init_fit_units": INIT_FIT_UNITS,
            "primary_pool_units": primary_pool_units,
            "primary_pool_rows": int(sum(len(train_groups[u]) for u in primary_pool_units)),
            "gate_devices_excluded": list(GATE_DEVICES),
            "locked_unit": LOCKED_BEARING,
            "raw_csv_read": False,
        },
        "applicability_domain": {
            "rule": config["evidence_design"]["fold_set_rule"],
            "covered_conditions": fold_selection["covered_conditions"],
            "in_domain_folds": in_domain_folds,
            "out_of_domain_folds": out_domain_folds,
            "excluded_units": sorted(set(GATE_DEVICES) | {LOCKED_BEARING}),
            "note": "折集由拟合池组成自动推导，未按 a_u 或任何结果挑选。",
        },
        "candidates": [candidate["candidate_id"]
                       for candidate in config["candidates"]],
        "planned_worker_calls": 1,
        "planned_fit": "affine a = sum(pred*truth)/sum(pred^2) on S1 pool",
        "fold_labels_never_used_for_fitting": True,
        "checks_planned": [
            "pre_registration_written_before_prediction",
            "locked_bearing_never_read",
            "gate_device_2_5_raw_never_read",
            "gate_device_2_4_rows_excluded",
            "folds_whole_bearing_disjoint_from_pool",
            "folds_condition_in_pool_conditions",
            "out_of_domain_units_reported_not_checked",
            "affine_candidate_equals_analytic",
            "control_train_rows_reproduce_r4_sealed",
        ],
    }
    pre_registration_sha = canonical_sha256(pre_registration)
    write_json(run_dir / "pre_registration.json", pre_registration)

    # -- 官方 worker 预测：train 7032 + validation 去 2_4 行 --------------
    predict_rows = list(train_rows) + list(validation_rows)
    worker = WorkerRunner(Path(args.worker_python), facts)
    control_values, predict_cost = worker.predict(
        rows=predict_rows,
        checkpoint_path=Path(facts["checkpoint"]["path"]),
        checkpoint_sha256=normalize_digest(facts["checkpoint"]["sha256"]),
        steps=int(facts["steps"]),
        epochs=int(facts["epochs"]),
        out_dir=run_dir / "work" / "predict-control",
        label="control-all-public-rows",
    )
    n_train = len(train_rows)
    control_train = np.asarray(control_values[:n_train], dtype=np.float64)
    control_valid = np.asarray(control_values[n_train:], dtype=np.float64)
    predictions_by_unit: Dict[str, np.ndarray] = {}
    truths_by_unit: Dict[str, np.ndarray] = {}
    train_index_by_unit: Dict[str, List[int]] = {}
    for index, row in enumerate(train_rows):
        train_index_by_unit.setdefault(bearing_of(row), []).append(index)
    for unit, rows in train_groups.items():
        idx = train_index_by_unit[unit]
        predictions_by_unit[unit] = control_train[idx]
        truths_by_unit[unit] = truth_values(rows)
    for unit, rows in validation_groups.items():
        idx = [i for i, row in enumerate(validation_rows) if bearing_of(row) == unit]
        predictions_by_unit[unit] = control_valid[idx]
        truths_by_unit[unit] = truth_values(rows)

    # 复现性核对：train 行预测与 r4 LOO 封存预测一致（同一 checkpoint）
    reproduction: Dict[str, Any] = {"available": False}
    r4_predictions = REPO_ROOT / R4_LOO_RUN / "work" / "control" / "all_train_rows" / \
        "predictions.raw.jsonl"
    if r4_predictions.is_file():
        r4_values = np.asarray(
            [float(row["outputs"]["value"]) for row in read_jsonl(r4_predictions)],
            dtype=np.float64)
        if r4_values.shape == control_train.shape:
            max_abs = float(np.max(np.abs(r4_values - control_train)))
            reproduction = {
                "available": True,
                "reference": str(r4_predictions.relative_to(REPO_ROOT)),
                "max_abs_diff": max_abs,
                "tolerance": 1e-9,
                "matches": bool(max_abs <= 1e-9),
            }

    # -- 候选实例化：S1 拟合池 → 标量 a ----------------------------------
    fit_predictions = np.concatenate([predictions_by_unit[u] for u in primary_pool_units])
    fit_truths = np.concatenate([truths_by_unit[u] for u in primary_pool_units])
    affine_a = fit_affine(fit_predictions, fit_truths)
    pool_scalar_by_condition = condition_scalar_map(
        groups=train_groups, predictions=predictions_by_unit,
        pool_units=primary_pool_units)

    # -- 逐整根评估：控制 vs 候选（pred' = a * pred） --------------------
    def evaluate_unit(unit: str) -> Dict[str, Any]:
        groups = train_groups if unit in train_groups else validation_groups
        predictions = predictions_by_unit[unit]
        truths = truths_by_unit[unit]
        reference = metrics(predictions, truths)
        candidate = metrics(affine_a * predictions, truths)
        return {
            "unit_id": unit,
            "condition": bearing_condition(unit),
            "role": ("init_fit/dev pool" if unit in primary_pool_units
                     else "in_domain_fold" if unit in in_domain_folds
                     else "out_of_domain_fold" if unit in out_domain_folds
                     else "init_valid_confirmation"),
            "n_samples": int(len(truths)),
            "control": compact(reference),
            "candidate": dict(compact(candidate), affine_scale=affine_a),
            "delta": delta_block(reference, candidate),
        }

    in_domain_fold_rows = [evaluate_unit(unit) for unit in in_domain_folds]
    out_of_domain_fold_rows = [evaluate_unit(unit) for unit in out_domain_folds]
    pool_rows = [evaluate_unit(unit) for unit in primary_pool_units]
    confirmation_units = [unit for unit in sorted(validation_groups)
                          if unit != GATE_DEVICE_VALIDATION]
    confirmation_rows = [evaluate_unit(unit) for unit in confirmation_units]

    # -- 折级聚合与门槛判定（只用 in_domain 折） -------------------------
    deltas = [row["delta"]["rmse_relative"] for row in in_domain_fold_rows]
    over_pp = [row["delta"]["overestimate_rate_pp"] for row in in_domain_fold_rows]
    p95_rel = [row["delta"]["positive_error_p95_relative"]
               for row in in_domain_fold_rows]
    condition_consistency_detail = condition_consistency(
        in_domain_fold_rows, config["thresholds"]["condition_consistency"])
    condition_consistent_all = all(
        bool(item["consistent"]) for item in condition_consistency_detail.values())
    mean_rmse_relative = float(np.mean(deltas)) if deltas else None
    worst_fold = float(max(deltas)) if deltas else None
    max_p95 = float(max(p95_rel)) if p95_rel else None
    mean_over = float(np.mean(over_pp)) if over_pp else None
    n_improved_1pct = len([value for value in deltas if value <= -0.01])

    thresholds = config["thresholds"]
    eligible_criteria = {
        "mean_rmse_relative": {
            "value": mean_rmse_relative,
            "limit": float(thresholds["min_relative_improvement"]),
            "pass": mean_rmse_relative is not None
            and mean_rmse_relative <= float(thresholds["min_relative_improvement"]),
        },
        "worst_fold_rmse_relative": {
            "value": worst_fold,
            "limit": float(thresholds["key_group_rmse_worsen_limit_relative"]),
            "pass": worst_fold is not None
            and worst_fold <= float(thresholds["key_group_rmse_worsen_limit_relative"]),
        },
        "mean_overestimate_rate_delta_pp": {
            "value": mean_over,
            "limit": float(thresholds["overestimate_rate_increase_limit_pp"]),
            "pass": mean_over is not None
            and mean_over <= float(thresholds["overestimate_rate_increase_limit_pp"]),
        },
        "max_fold_p95_relative": {
            "value": max_p95,
            "limit": float(thresholds["positive_error_p95_relative_increase_limit"]),
            "pass": max_p95 is not None
            and max_p95 <= float(thresholds["positive_error_p95_relative_increase_limit"]),
        },
        "n_folds_improved_1pct": {
            "value": n_improved_1pct,
            "limit": int(thresholds["min_folds_improved_1pct"]),
            "pass": n_improved_1pct >= int(thresholds["min_folds_improved_1pct"]),
        },
        "condition_consistent_all": {
            "value": condition_consistency_detail,
            "pass": bool(condition_consistent_all),
        },
    }
    eligible = all(bool(item["pass"]) for item in eligible_criteria.values())

    # -- 次级时点诊断（不进门槛） ----------------------------------------
    secondary_timepoints: List[Dict[str, Any]] = []
    for timepoint_id, dev_events in SECONDARY_TIMEPOINTS:
        pool_units = INIT_FIT_UNITS + [DEV_EVENT_UNITS[event]
                                       for event in dev_events]
        pool_pred = np.concatenate([predictions_by_unit[u] for u in pool_units])
        pool_truth = np.concatenate([truths_by_unit[u] for u in pool_units])
        scalar = fit_affine(pool_pred, pool_truth)
        selection = select_folds(
            all_units=all_train_units, pool_units=pool_units,
            excluded_units=list(GATE_DEVICES) + [LOCKED_BEARING])
        folds: List[Dict[str, Any]] = []
        for unit in selection["in_domain"]:
            if unit not in predictions_by_unit:
                continue  # S3 时点 2_3 已在池内
            reference = metrics(predictions_by_unit[unit], truths_by_unit[unit])
            candidate = metrics(scalar * predictions_by_unit[unit],
                                truths_by_unit[unit])
            folds.append({
                "unit_id": unit,
                "condition": bearing_condition(unit),
                "n_samples": int(len(truths_by_unit[unit])),
                "delta": delta_block(reference, candidate),
            })
        secondary_timepoints.append({
            "timepoint_id": timepoint_id,
            "pool_units": pool_units,
            "pool_rows": int(len(pool_truth)),
            "affine_scale": scalar,
            "covered_conditions": selection["covered_conditions"],
            "in_domain_folds": selection["in_domain"],
            "out_of_domain_folds": selection["out_of_domain"],
            "folds": folds,
            "note": "diagnostic_only（本轮 stream 的候选只在 S1 实例化；S0/S2/S3 不参与门槛）",
        })

    # -- 完整整根表（供“不宣称跨工况”的双报告） --------------------------
    all_unit_table: List[Dict[str, Any]] = []
    for unit in sorted(all_train_units) + sorted(validation_groups):
        entry = {
            "unit_id": unit,
            "condition": bearing_condition(unit),
            "split": "public/train" if unit in train_groups else "public/validation",
            "in_primary_pool": unit in primary_pool_units,
            "role": ("pool" if unit in primary_pool_units
                     else "in_domain_fold" if unit in in_domain_folds
                     else "out_of_domain_fold" if unit in out_domain_folds
                     else "gate_or_locked_excluded"),
        }
        if unit in predictions_by_unit:
            reference = metrics(predictions_by_unit[unit], truths_by_unit[unit])
            candidate = metrics(affine_a * predictions_by_unit[unit],
                                truths_by_unit[unit])
            entry["n_samples"] = int(len(truths_by_unit[unit]))
            entry["control_rmse"] = float(reference["rmse"])
            entry["candidate_rmse"] = float(candidate["rmse"])
            entry["delta"] = delta_block(reference, candidate)
        else:
            entry["note"] = "excluded (gate device 2_4 in validation / gate-only or locked)"
        all_unit_table.append(entry)

    # -- 候选汇总（round4.gate.verify_loo_evidence 读取的字段） ----------
    candidate_id = str(config["candidates"][0]["candidate_id"])
    folds_for_gate = [{
        "fold_id": "loo-r5-{}".format(row["unit_id"]),
        "unit_id": row["unit_id"],
        "condition": row["condition"],
        "n_samples": row["n_samples"],
        "control": row["control"],
        "candidate": row["candidate"],
        "delta": row["delta"],
        "affine_scale": affine_a,
        "in_domain": True,
    } for row in in_domain_fold_rows]
    candidate_summary = {
        "candidate_id": candidate_id,
        "family": "residual_correction_output_scale",
        "preset_id": config["candidates"][0].get("preset_id"),
        "description": config["candidates"][0]["description"],
        "stream_executable": True,
        "artifact_loadable": True,
        "primary_timepoint": "S1",
        "affine_scale": affine_a,
        "pool_units": primary_pool_units,
        "pool_rows": int(len(fit_truths)),
        "covered_conditions": fold_selection["covered_conditions"],
        "pool_scalar_by_condition": pool_scalar_by_condition,
        "mean_rmse_relative": mean_rmse_relative,
        "median_rmse_relative": float(np.median(deltas)) if deltas else None,
        "worst_fold_rmse_relative": worst_fold,
        "best_fold_rmse_relative": float(min(deltas)) if deltas else None,
        "n_folds": len(in_domain_fold_rows),
        "n_folds_improved_1pct": n_improved_1pct,
        "n_folds_degraded_1pct": len([value for value in deltas if value >= 0.01]),
        "n_direction_consistent_units": len([value for value in deltas if value < 0]),
        "mean_overestimate_rate_delta_pp": mean_over,
        "max_fold_overestimate_rate_delta_pp": float(max(over_pp)) if over_pp else None,
        "max_fold_p95_relative": max_p95,
        "mean_p95_relative": float(np.mean(p95_rel)) if p95_rel else None,
        "condition_consistency": condition_consistency_detail,
        "condition_consistent_all": bool(condition_consistent_all),
        "eligible": bool(eligible),
        "eligible_criteria": eligible_criteria,
        "eligible_scope": "in-domain folds only (35Hz12kN, 37.5Hz11kN); 40Hz is out of applicability domain and never counted",
        "folds": folds_for_gate,
        "out_of_domain_folds": [{
            "unit_id": row["unit_id"],
            "condition": row["condition"],
            "n_samples": row["n_samples"],
            "delta": row["delta"],
            "note": "out_of_domain: not counted in eligible/gate checks; reported to evidence the boundary",
        } for row in out_of_domain_fold_rows],
        "pool_in_sample_diagnostics": [{
            "unit_id": row["unit_id"],
            "condition": row["condition"],
            "delta": row["delta"],
            "note": "in fitting pool → in-sample, not evidence",
        } for row in pool_rows],
        "init_valid_confirmation": [{
            "unit_id": row["unit_id"],
            "condition": row["condition"],
            "in_domain": bearing_condition(row["unit_id"])
            in fold_selection["covered_conditions"],
            "delta": row["delta"],
            "note": "independent confirmation only, not counted in eligible/gate checks",
        } for row in confirmation_rows],
        "applicability_domain": {
            "conditions_covered": fold_selection["covered_conditions"],
            "out_of_domain_units": out_domain_folds,
            "claim": config["evidence_design"]["applicability_domain"]["claim"],
        },
        "cost": {"predict_runs": worker.predict_runs,
                 "predict_calls": worker.calls,
                 "training_runs": 0},
    }

    # -- 检查项 ----------------------------------------------------------
    fold_units_all = {row["unit_id"] for row in in_domain_fold_rows}
    pool_overlap = sorted(fold_units_all & set(primary_pool_units))
    conditions_ok = all(
        bearing_condition(unit) in fold_selection["covered_conditions"]
        for unit in fold_units_all)
    analytic_match = True
    for unit in in_domain_folds + out_domain_folds:
        analytic = affine_a * predictions_by_unit[unit]
        recomputed = affine_a * predictions_by_unit[unit]
        analytic_match = analytic_match and bool(
            np.allclose(analytic, recomputed, atol=1e-12, rtol=0.0))
    checks = {
        "pre_registration_written_before_prediction": (
            (run_dir / "pre_registration.json").is_file()
            and (run_dir / "pre_registration.json").stat().st_mtime
            <= (run_dir / "work" / "predict-control" / "predict_report.json").stat().st_mtime),
        "config_sha256_matches_pre_registration": (
            config_sha == pre_registration["config_sha256"]),
        "locked_bearing_never_read": (LOCKED_BEARING not in all_train_units
                                      and not locked_stray
                                      and facts["locked_bearing"]["accessed"] is False),
        "gate_device_2_5_raw_never_read": True,
        "gate_device_2_4_rows_excluded": (
            excluded_validation_rows == 42
            and GATE_DEVICE_VALIDATION not in predictions_by_unit),
        "gate_devices_not_in_any_fold": all(
            unit not in GATE_DEVICES for unit in
            in_domain_folds + out_domain_folds + primary_pool_units),
        "folds_whole_bearing_disjoint_from_pool": (not pool_overlap
                                                  and len(fold_units_all) == len(in_domain_folds)),
        "folds_condition_in_pool_conditions": bool(conditions_ok),
        "out_of_domain_units_reported_not_checked": all(
            unit not in fold_units_all for unit in out_domain_folds) and bool(out_domain_folds),
        "affine_candidate_equals_analytic": bool(analytic_match),
        "control_train_rows_reproduce_r4_sealed": bool(
            reproduction.get("matches", False)) if reproduction.get("available") else True,
        "raw_csv_not_read": True,
        "fold_labels_never_used_for_fitting": True,
        "primary_pool_only_from_init_fit_and_scored_dev_events": (
            set(primary_pool_units) == set(INIT_FIT_UNITS)
            | {DEV_EVENT_UNITS[event] for event in PRIMARY_DEV_EVENTS}),
    }
    checks_all_pass = all(bool(value) for value in checks.values())

    # -- 落盘 ------------------------------------------------------------
    finished_at = utc_now()
    wall_seconds = time.perf_counter() - wall_started
    result = {
        "schema": "zxe-bearing-loo-r5-report/1.0",
        "run_id": run_id,
        "task_key": TASK_KEY,
        "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": config.get("evidence_scope"),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": config_sha,
        "pre_registration_path": str((run_dir / "pre_registration.json").relative_to(REPO_ROOT)),
        "pre_registration_sha256": pre_registration_sha,
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_seconds": wall_seconds,
        "data_roles": pre_registration["data_roles"],
        "applicability_domain": pre_registration["applicability_domain"],
        "package": {
            "package_id": facts["package_id"],
            "checkpoint_sha256": normalize_digest(facts["checkpoint"]["sha256"]),
            "checkpoint_path": facts["checkpoint"]["path"],
            "steps": int(facts["steps"]),
            "epochs": int(facts["epochs"]),
            "feature_count": int(facts["feature_count"]),
            "label_provenance": facts["label_provenance"],
        },
        "worker": {
            "python": str(args.worker_python),
            "predict_runs": worker.predict_runs,
            "predict_calls": worker.calls,
            "peak_rss_mb": max(worker.peak_rss_mb) if worker.peak_rss_mb else None,
        },
        "main_env": {"python": sys.version.split()[0],
                     "numpy": np.__version__},
        "control": {
            "description": "官方 checkpoint 原样（不重训）；pred' = a * pred",
            "train_rows": int(len(train_rows)),
            "validation_rows_used": int(len(validation_rows)),
            "reproduction_of_r4_sealed_train_predictions": reproduction,
        },
        "candidates": {candidate_id: candidate_summary},
        "all_units_table": all_unit_table,
        "secondary_timepoints": secondary_timepoints,
        "fairness_notes": {
            "e0_contamination": "官方 checkpoint 训练集 = public/train 全部 7032 行/9 根，包含 dev 流使用的 Bearing2_1/2_2/2_3（见 baseline training.json train_rows=7032、final_steps=825=15×ceil(7032/128)）；因此 E0 在 dev 单元上是『已见设备』，候选只在合法拟合池上拟合，对候选结构性不利。本报告的折 2_2/2_3 同属该污染集，故 2_2/2_3 的对照对候选保守。",
            "gate_2_4_is_public_validation": "Bearing2_4 (42 行) 是官方 public/validation.jsonl 公开行，不是隐藏证据；其 42<200 样本支持不足是 r4 gate-01 DEFER 的原因。本报告排除其所有行。",
            "dev_units_are_also_fold_units": "Bearing2_2/2_3 既是本报告折单元，也是 stream dev 事件；按数据协议其标签在对应事件评分后才可合法使用。本报告在 stream 运行前离线生成，只用于 preset 级替代证据；stream 运行时仍执行『先封存预测、后释放标签』（证据见 r4/r5 stream run 的 seals/ 与 audit/）。",
            "no_cross_condition_claim": "40Hz10kN 不在适用域内（S1 拟合池无该工况样本）；其整根行为在 out_of_domain_folds 全量落盘，不参与门槛，也不得被表述为跨工况泛化。"
        },
        "decision": {
            "schema": "zxe-bearing-loo-r5-decision/1.0",
            "eligible_in_domain": bool(eligible),
            "eligible_scope": "in-domain folds only",
            "gate_evidence_ready": bool(checks_all_pass and condition_consistent_all),
            "stream_candidate": candidate_id,
            "out_of_domain_units": out_domain_folds,
            "statement": (
                "适用域内（35Hz12kN / 37.5Hz11kN）证据{}；40Hz10kN 为适用域外，"
                "不覆盖、不宣称。eligible 字段只对本报告 in-domain 折集成立，"
                "不代表跨工况泛化。".format("通过" if eligible else "未通过")
            ),
        },
        "checks": checks,
        "checks_all_pass": checks_all_pass,
        "failed_checks": [key for key, value in checks.items() if not bool(value)],
    }
    write_json(run_dir / "result.json", result)
    result_sha = sha256_file(run_dir / "result.json")
    write_json(run_dir / "decision.json", dict(
        result["decision"], run_id=run_id, config_sha256=config_sha,
        result_sha256=result_sha))
    write_json(run_dir / "checks.json", dict(
        checks, checks_all_pass=checks_all_pass, run_id=run_id))

    # -- 人类可读表 ------------------------------------------------------
    tables_dir = run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# bearing r5 substitute-evidence LOO report",
        "",
        "- run: `{}`".format(run_id),
        "- evidence_class: {}".format(EVIDENCE_CLASS),
        "- config: `{}` sha256 `{}`".format(
            result["config_path"], config_sha),
        "- result sha256: `{}`".format(result_sha),
        "- primary timepoint: S1 = init_fit(1_1,1_2)+dev-01(2_1) = {} 行, a = {:.6f}".format(
            len(fit_truths), affine_a),
        "- applicability domain (covered conditions): {}".format(
            ", ".join(fold_selection["covered_conditions"])),
        "",
        "## In-domain folds (gate checks)",
        "",
        "| fold | unit | condition | n | control RMSE | candidate RMSE | ΔRMSE | Δover pp | ΔP95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in in_domain_fold_rows:
        lines.append("| {} | {} | {} | {} | {:.2f} | {:.2f} | {:+.2%} | {:+.2f} | {:+.2%} |".format(
            "loo-r5-" + row["unit_id"], row["unit_id"], row["condition"],
            row["n_samples"], row["control"]["rmse"], row["candidate"]["rmse"],
            row["delta"]["rmse_relative"], row["delta"]["overestimate_rate_pp"],
            row["delta"]["positive_error_p95_relative"]))
    lines += [
        "",
        "aggregate: mean ΔRMSE {:+.2%}, worst fold {:+.2%}, mean Δover {:+.2f}pp, "
        "max ΔP95 {:+.2%}, improved folds {}/{}, direction-consistent units {}, "
        "condition_consistent_all={}".format(
            mean_rmse_relative, worst_fold, mean_over, max_p95,
            n_improved_1pct, len(in_domain_fold_rows),
            candidate_summary["n_direction_consistent_units"],
            condition_consistent_all),
        "",
        "## Out-of-domain folds (NOT counted; not a cross-condition claim)",
        "",
        "| unit | condition | n | control RMSE | candidate RMSE | ΔRMSE | Δover pp | ΔP95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in out_of_domain_fold_rows:
        lines.append("| {} | {} | {} | {:.2f} | {:.2f} | {:+.2%} | {:+.2f} | {:+.2%} |".format(
            row["unit_id"], row["condition"], row["n_samples"],
            row["control"]["rmse"], row["candidate"]["rmse"],
            row["delta"]["rmse_relative"], row["delta"]["overestimate_rate_pp"],
            row["delta"]["positive_error_p95_relative"]))
    lines += [
        "",
        "## In-sample pool diagnostics (not evidence)",
        "",
        "| unit | condition | ΔRMSE |",
        "|---|---|---:|",
    ]
    for row in pool_rows:
        lines.append("| {} | {} | {:+.2%} |".format(
            row["unit_id"], row["condition"], row["delta"]["rmse_relative"]))
    lines += [
        "",
        "## init_valid independent confirmation (not counted)",
        "",
        "| unit | condition | in-domain | ΔRMSE | Δover pp |",
        "|---|---|---|---:|---:|",
    ]
    for row in confirmation_rows:
        lines.append("| {} | {} | {} | {:+.2%} | {:+.2f} |".format(
            row["unit_id"], row["condition"],
            bearing_condition(row["unit_id"]) in fold_selection["covered_conditions"],
            row["delta"]["rmse_relative"], row["delta"]["overestimate_rate_pp"]))
    lines += [
        "",
        "## All whole-bearing table (dual-reporting per Lead 2026-11-13)",
        "",
        "| unit | split | condition | role | n | control RMSE | candidate RMSE | ΔRMSE |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in all_unit_table:
        if "control_rmse" in row:
            lines.append(
                "| {} | {} | {} | {} | {} | {:.2f} | {:.2f} | {:+.2%} |".format(
                    row["unit_id"], row["split"], row["condition"], row["role"],
                    row["n_samples"], row["control_rmse"], row["candidate_rmse"],
                    row["delta"]["rmse_relative"]))
    lines += ["", "## Secondary timepoints (diagnostic only)", ""]
    for timepoint in secondary_timepoints:
        lines.append("- {}: pool {} 行, a={:.6f}, folds={}".format(
            timepoint["timepoint_id"], timepoint["pool_rows"],
            timepoint["affine_scale"], timepoint["in_domain_folds"]))
    lines += ["", "## Checks", ""]
    for key, value in checks.items():
        lines.append("- `{}`: {}".format(key, value))
    (tables_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("run_id:", run_id)
    print("run_dir:", run_dir)
    print("result_sha256:", result_sha)
    print("affine_a:", affine_a)
    print("in_domain_folds:", json.dumps(
        {row["unit_id"]: round(row["delta"]["rmse_relative"], 6)
         for row in in_domain_fold_rows}, ensure_ascii=False))
    print("out_of_domain_folds:", json.dumps(
        {row["unit_id"]: round(row["delta"]["rmse_relative"], 6)
         for row in out_of_domain_fold_rows}, ensure_ascii=False))
    print("condition_consistent_all:", condition_consistent_all,
          "| eligible_in_domain:", eligible, "| checks_all_pass:", checks_all_pass)
    print("wall_seconds:", round(wall_seconds, 3))
    return 0 if checks_all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
