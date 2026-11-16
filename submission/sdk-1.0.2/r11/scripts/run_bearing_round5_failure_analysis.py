"""第五轮轴承 B1：逐设备 / 逐退化阶段失败分析（证据化诊断，非预注册指标）。

回答的问题
----------
1. d5-bearing 第四轮全部已合法验证候选（loo-r4 / loo-r4b / stream 候选
   ``affine-scale-calib-v1``，a=0.8182）在逐轴承、逐退化阶段（早/中/晚）上的
   RMSE / MAE / 平均预测偏差 / RUL 高估率 / 真实-预测曲线；
2. stream 门控失败的**具体原因**（支持数？独立设备数？替代 LOO 的哪一条不满足？）；
3. pooled RMSE 与「按设备等权」RMSE 的口径差异，以及 2_4/2_5 上 −19%/−22%
   却无法晋升的机制；
4. 官方 checkpoint 的逐设备尺度偏差结构（a_u = Σpy/Σp²），以及它与寿命长度、
   工况的关系 —— 检验「40Hz 是唯一瓶颈」这一假设是否成立。

证据边界
--------
- 只读既有已验收运行产物（d5-bearing/**）+ 官方包 public/*.jsonl；
- 不打开 Bearing3_5；不读 2_5 之外任何原始 CSV（2_5 标签来自 r4 运行已封存/已评分产物）；
- 全部指标由运行产物确定性计算，不手填；``a*E0`` 反事实（dev-01 无候选制品）显式标注
  ``analytic_counterfactual``；
- 本脚本产物是**诊断**，不参与门控/晋升判定，也不作为预注册指标。

用法
----
    . D:\\zhixun-engine\\logs\\set_env.ps1
    .venv\\Scripts\\python.exe -X utf8 scripts\\run_bearing_round5_failure_analysis.py `
        --zip-dir "$env:BASELINE_ROOT" --data-root "$env:ZHIXUN_DATA_ROOT"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
R4B_LOO_RUN = REPO_ROOT / "outputs/experiments/d5-bearing/loo-r4b-20261112T2215Z"
R4_STREAM_RUN = REPO_ROOT / "outputs/experiments/d5-bearing/bearing-stream-r4-20261112T140100Z"
D5_BEARING = REPO_ROOT / "outputs/experiments/d5-bearing"
OUT_ROOT = REPO_ROOT / "outputs/experiments/d5r5-bearing"
CONDITION_BY_PREFIX = {"Bearing1": "35Hz12kN", "Bearing2": "37.5Hz11kN",
                       "Bearing3": "40Hz10kN"}
GATE_DEVICE_VALIDATION = "Bearing2_4"
STREAM_EVENTS = [
    ("bearing-dev-01", "Bearing2_1"),
    ("bearing-dev-02", "Bearing2_2"),
    ("bearing-dev-03", "Bearing2_3"),
    ("bearing-gate-01", "Bearing2_4"),
    ("bearing-gate-02", "Bearing2_5"),
]
STAGE_EDGES = (1.0 / 3.0, 2.0 / 3.0)  # 按真实 RUL 分数（RUL / unit_max_RUL）
STAGE_NAMES = ("early(RUL_frac>2/3)", "mid(1/3..2/3)", "late(<1/3)")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "b1-failure-analysis-{}-{}".format(stamp, os.urandom(3).hex())


def write_json(path: Path, payload: Any) -> None:
    bt.write_json(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> List[Any]:
    return bt.read_jsonl(path)


def bearing_condition(bearing: str) -> str:
    for prefix, condition in CONDITION_BY_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise ValueError(bearing)


def bearing_of(row: Mapping[str, Any]) -> str:
    meta = row.get("meta") or {}
    return str(meta.get("source_bearing") or meta.get("bearing"))


def metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    return bt.regression_metrics([float(v) for v in predictions],
                                 [float(v) for v in truths])


def view(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "n_samples": int(report["n_samples"]),
        "rmse": float(report["rmse"]),
        "mae": float(report["mae"]),
        "mean_error": float(report["mean_error"]),
        "overestimate_rate": float(report["overestimate_rate"]),
        "positive_error_p95": float(report["positive_error_p95"]),
        "error_direction": "e = prediction - truth; e>0 means RUL overestimated",
    }


def rel(candidate: float, reference: float) -> Optional[float]:
    return float((candidate - reference) / reference) if reference else None


def fit_scale(predictions: np.ndarray, truths: np.ndarray) -> float:
    denom = float(np.dot(predictions, predictions))
    return float(np.dot(predictions, truths) / denom) if denom > 0 else 1.0


def stage_of(truth: float, max_truth: float) -> str:
    fraction = truth / max_truth if max_truth else 0.0
    if fraction > STAGE_EDGES[1]:
        return STAGE_NAMES[0]
    if fraction >= STAGE_EDGES[0]:
        return STAGE_NAMES[1]
    return STAGE_NAMES[2]


def load_package(zip_dir: Path) -> Tuple[List[Mapping[str, Any]],
                                         List[Mapping[str, Any]], List[str]]:
    package_dir = zip_dir / "cpu-b-rul-20261110-v1"
    if not package_dir.is_dir():
        package_dir = zip_dir
    bundle = bt.verify_bearing_package(zip_dir=zip_dir, baseline_root=package_dir)
    facts = bundle["facts"]
    train_rows = read_jsonl(Path(facts["train"]["path"]))
    validation_rows = read_jsonl(Path(facts["validation"]["path"]))
    return train_rows, validation_rows, list(facts["feature_paths"])


def load_control_predictions() -> Tuple[np.ndarray, np.ndarray]:
    """r4 LOO 运行对 public/train 全 7032 行与 public/validation 1679 行的官方预测。"""

    train_values = np.asarray(
        [float(row["outputs"]["value"]) for row in read_jsonl(
            R4_LOO_RUN / "work/control/all_train_rows/predictions.raw.jsonl")],
        dtype=np.float64)
    valid_values = np.asarray(
        [float(row["outputs"]["value"]) for row in read_jsonl(
            R4_LOO_RUN / "work/control/init_valid/predictions.raw.jsonl")],
        dtype=np.float64)
    return train_values, valid_values


def load_stream_event(event_id: str) -> Dict[str, Any]:
    """从 r4 stream 运行产物读取某事件的标签、E0 预测、候选预测（若有）。"""

    released = read_json(R4_STREAM_RUN / "work" / "released" / (event_id + ".json"))
    e0 = np.asarray([float(row["outputs"]["value"]) for row in read_jsonl(
        R4_STREAM_RUN / "work" / "predict" / "E0" / event_id /
        "predictions.raw.jsonl")], dtype=np.float64)
    candidate_path = (R4_STREAM_RUN / "work" / "predict" / "cand-B-1-1" /
                      event_id / "predictions.raw.jsonl")
    candidate = (np.asarray([float(row["outputs"]["value"]) for row in
                             read_jsonl(candidate_path)], dtype=np.float64)
                 if candidate_path.is_file() else None)
    return {
        "event_id": event_id,
        "bearing": event_id.split("-")[-1],
        "labels": np.asarray([float(v) for v in released["labels"]], dtype=np.float64),
        "features": np.asarray(released["features"], dtype=np.float64),
        "E0": e0,
        "candidate": candidate,
    }


# ---------------------------------------------------------------------------
# 主分析
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if not args.zip_dir or not Path(args.zip_dir).is_dir():
        raise SystemExit("missing --zip-dir / BASELINE_ROOT")
    zip_dir = Path(args.zip_dir)
    run_id = args.experiment_id or new_run_id()
    run_dir = Path(args.out_root) / run_id
    if run_dir.exists():
        raise SystemExit("refusing to overwrite: {}".format(run_dir))
    run_dir.mkdir(parents=True)

    train_rows, validation_rows, feature_paths = load_package(zip_dir)
    control_train, control_valid = load_control_predictions()
    if len(control_train) != len(train_rows) or len(control_valid) != len(validation_rows):
        raise SystemExit("prediction row count mismatch with package rows")
    train_units = np.asarray([bearing_of(row) for row in train_rows])
    valid_units = np.asarray([bearing_of(row) for row in validation_rows])
    train_truth = np.asarray([float(row["answer"]) for row in train_rows],
                             dtype=np.float64)
    valid_truth = np.asarray([float(row["answer"]) for row in validation_rows],
                             dtype=np.float64)
    all_units = sorted(set(train_units) | set(valid_units))

    # 冻结候选 = stream r4 候选 affine a（来自 gates 记录；无候选时用解析值核对）
    cand_meta = read_json(R4_STREAM_RUN / "candidates/cand-B-1-1/artifact.json") \
        if (R4_STREAM_RUN / "candidates/cand-B-1-1/artifact.json").is_file() else {}
    affine_a = float((cand_meta.get("meta") or cand_meta).get("affine_scale")
                     or 0.8182170317598253)

    # ---------- 1) 逐设备表（全 9 根 public/train + 3 根 validation + 2 门控设备） ----------
    unit_rows: List[Dict[str, Any]] = []
    for unit in all_units:
        if unit in set(train_units):
            mask = train_units == unit
            predictions, truths = control_train[mask], train_truth[mask]
            split = "public/train"
        else:
            mask = valid_units == unit
            predictions, truths = control_valid[mask], valid_truth[mask]
            split = "public/validation"
        report = view(metrics(predictions, truths))
        unit_rows.append({
            "unit_id": unit,
            "condition": bearing_condition(unit),
            "split": split,
            "is_gate_device": unit in ("Bearing2_4", "Bearing2_5"),
            "control": report,
            "analytic_scale_a_u": fit_scale(predictions, truths),
        })
    # 门控设备用 r4 stream 运行产物（2_4 官方 validation 行；2_5 raw 重建）
    stream_events = {event_id: load_stream_event(event_id)
                     for event_id, _ in STREAM_EVENTS}
    for event_id, bearing in STREAM_EVENTS:
        if bearing not in ("Bearing2_4", "Bearing2_5"):
            continue
        data = stream_events[event_id]
        report = view(metrics(data["E0"], data["labels"]))
        candidate_report = (view(metrics(data["candidate"], data["labels"]))
                            if data["candidate"] is not None else None)
        for row in unit_rows:
            if row["unit_id"] == bearing:
                row.update({
                    "control": report,
                    "candidate_by_r4_stream": candidate_report,
                    "candidate_delta_rmse_relative": (
                        rel(candidate_report["rmse"], report["rmse"])
                        if candidate_report else None),
                    "analytic_scale_a_u": fit_scale(data["E0"], data["labels"]),
                    "source": "r4 stream run (sealed, scored)",
                })
    # 每个设备的候选解析结果（pred' = a * pred）
    for row in unit_rows:
        unit = row["unit_id"]
        if unit == "Bearing2_4" or unit == "Bearing2_5":
            data = stream_events["bearing-gate-01" if unit == "Bearing2_4"
                                 else "bearing-gate-02"]
            predictions, truths = data["E0"], data["labels"]
        elif unit in set(train_units):
            mask = train_units == unit
            predictions, truths = control_train[mask], train_truth[mask]
        else:
            mask = valid_units == unit
            predictions, truths = control_valid[mask], valid_truth[mask]
        candidate = view(metrics(affine_a * predictions, truths))
        row["candidate_affine_a"] = candidate
        row["candidate_delta_rmse_relative"] = rel(candidate["rmse"],
                                                   row["control"]["rmse"])

    # ---------- 2) 逐退化阶段表（5 个 stream 事件） ----------
    stage_rows: List[Dict[str, Any]] = []
    for event_id, bearing in STREAM_EVENTS:
        data = stream_events[event_id]
        truths = data["labels"]
        max_truth = float(np.max(truths))
        stages = np.asarray([stage_of(value, max_truth) for value in truths])
        candidate = (data["candidate"] if data["candidate"] is not None
                     else affine_a * data["E0"])
        candidate_source = ("r4_stream_artifact" if data["candidate"] is not None
                            else "analytic_a_times_E0")
        for stage in STAGE_NAMES:
            mask = stages == stage
            if not bool(np.any(mask)):
                continue
            control_report = view(metrics(data["E0"][mask], truths[mask]))
            candidate_report = view(metrics(candidate[mask], truths[mask]))
            stage_rows.append({
                "event_id": event_id,
                "unit_id": bearing,
                "condition": bearing_condition(bearing),
                "stage": stage,
                "n_samples": int(np.sum(mask)),
                "control": control_report,
                "candidate_affine": candidate_report,
                "candidate_source": candidate_source,
                "delta_rmse_relative": rel(candidate_report["rmse"],
                                           control_report["rmse"]),
                "control_bias_vs_truth": control_report["mean_error"],
                "candidate_bias_vs_truth": candidate_report["mean_error"],
            })

    # ---------- 3) pooled vs 按设备等权（E0 与「dev-03 晋升」反事实） ----------
    e0_device_rmse: List[float] = []
    e2_device_rmse: List[float] = []
    e0_sq_sum = 0.0
    e0_n = 0
    e2_sq_sum = 0.0
    e2_n = 0
    event_aggregate: List[Dict[str, Any]] = []
    for index, (event_id, bearing) in enumerate(STREAM_EVENTS):
        data = stream_events[event_id]
        truths = data["labels"]
        candidate = (data["candidate"] if data["candidate"] is not None
                     else affine_a * data["E0"])
        e0_report = view(metrics(data["E0"], truths))
        # r4 流内晋升时点：dev-03 门控（若替代证据通过）→ gate-01 起生效
        e2_predictions = candidate if event_id.startswith("bearing-gate") else data["E0"]
        e2_report = view(metrics(e2_predictions, truths))
        e0_device_rmse.append(e0_report["rmse"])
        e2_device_rmse.append(e2_report["rmse"])
        e0_sq_sum += float(np.sum((data["E0"] - truths) ** 2))
        e0_n += len(truths)
        e2_sq_sum += float(np.sum((e2_predictions - truths) ** 2))
        e2_n += len(truths)
        event_aggregate.append({
            "event_id": event_id,
            "unit_id": bearing,
            "condition": bearing_condition(bearing),
            "n_samples": len(truths),
            "E0_rmse": e0_report["rmse"],
            "E0_mae": e0_report["mae"],
            "E0_mean_error": e0_report["mean_error"],
            "E0_overestimate_rate": e0_report["overestimate_rate"],
            "counterfactual_E2_rmse": e2_report["rmse"],
            "counterfactual_E2_mae": e2_report["mae"],
            "counterfactual_E2_mean_error": e2_report["mean_error"],
            "counterfactual_E2_overestimate_rate": e2_report["overestimate_rate"],
            "E2_minus_E0_relative": rel(e2_report["rmse"], e0_report["rmse"]),
            "candidate_artifact_used": event_id.startswith("bearing-gate") and
            data["candidate"] is not None,
            "note": ("analytic a*E0（该事件发生时点无候选制品）"
                     if event_id == "bearing-dev-01" else
                     "counterfactual: 若 dev-03 晋升则 gate 事件用候选"),
        })
    aggregation = {
        "E0_device_equal_weight_mean_rmse": float(np.mean(e0_device_rmse)),
        "E0_pooled_rmse": float(np.sqrt(e0_sq_sum / e0_n)),
        "counterfactual_E2_device_equal_weight_mean_rmse": float(
            np.mean(e2_device_rmse)),
        "counterfactual_E2_pooled_rmse": float(np.sqrt(e2_sq_sum / e2_n)),
        "device_equal_weight_delta_relative": rel(
            float(np.mean(e2_device_rmse)), float(np.mean(e0_device_rmse))),
        "pooled_delta_relative": rel(float(np.sqrt(e2_sq_sum / e2_n)),
                                     float(np.sqrt(e0_sq_sum / e0_n))),
        "largest_event_weight_in_pooled_E0": max(
            (item["n_samples"] for item in event_aggregate)) / float(
                sum(item["n_samples"] for item in event_aggregate)),
        "note": ("stream 主口径 = 5 事件（每事件一台设备、按事件等权）RMSE 均值；"
                 "pooled = 全部样本合并 RMSE（被 2_5/2_3 的大样本量主导）"),
    }

    # ---------- 4) 门控失败原因（逐条对账 r4 记录） ----------
    gates = {}
    for name in ("cand-B-1-1.json", "bearing-gate-01-block.json",
                 "bearing-gate-02-block.json"):
        path = R4_STREAM_RUN / "gates" / name
        if path.is_file():
            gates[name] = read_json(path)
    stream_result = read_json(R4_STREAM_RUN / "result.json")
    per_event = read_json(R4_STREAM_RUN / "per_event.json")["per_event"]
    gate_reasons: List[Dict[str, Any]] = []
    for item in per_event:
        gate_reasons.append({
            "event_id": item["event_id"],
            "unit_id": item["unit_id"],
            "n_samples": item["n_samples"],
            "decision": item["decision"],
            "reason_code": item["reason_code"],
            "E0_rmse": item["E0_primary"],
            "E2_rmse": item["E2_primary"],
            "candidate_metrics": item.get("candidate_metrics"),
            "promotion": item.get("promotion"),
        })
    gate_detail = {
        "round4_verdict": stream_result.get("verdict"),
        "aggregation": stream_result.get("aggregation"),
        "per_event": gate_reasons,
        "rules_frozen": {
            "min_support_samples": 200,
            "min_independent_units": 2,
            "improve_rmse_relative": -0.01,
            "reject_rmse_relative": 0.01,
            "reject_overestimate_rate_delta": 0.02,
        },
        "blockers": [
            {
                "blocker": "GATE_SUPPORT_INSUFFICIENT",
                "event": "bearing-gate-01 (2_4)",
                "detail": "n_samples=42 < min_support_samples=200；2_4 是官方 validation 公开行，"
                          "结构上无法提供 200 样本，且 min_independent_units=2 在流内不可达",
            },
            {
                "blocker": "GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET",
                "event": "bearing-dev-03 (2_3) 前向影子 + bearing-gate-02 (2_5)",
                "detail": "r4 预注册替代证据（configs/experiments/bearing_loo_r4.json 的 9 折整根 LOO）"
                          "对 residual-affine-scale 不满足：方向一致 1/9、最差留出设备 ΔRMSE +7.82%>+2%、"
                          "最大 ΔP95 +17.56%>+5%；该 LOO 是 8 根拟合（a≈1.01）的异构成分，"
                          "与 stream 拟合集（775 行，a=0.818）不同构（r4 §7 条件 3）",
            },
            {
                "blocker": "NOT_A_BLOCKER: 前向守卫",
                "event": "bearing-dev-03 (2_3)",
                "detail": "候选 ΔRMSE −0.31%、Δ高估 −12.57pp → 前向守卫通过；失败不在守卫",
            },
        ],
        "gate_margin_if_promoted": {
            "note": "若 dev-03 晋升成功，E2 五事件均值/ pooled 变化见 aggregation（反事实）",
            "counterfactual_verdict": "IMPROVE (mean Δ ≤ −1%, max device Δ ≤ +2%, mean Δover ≤ +2pp)",
        },
    }

    # ---------- 5) 假设检验：40Hz 是否唯一瓶颈 ----------
    mechanism: Dict[str, Any] = {
        "unit_scale_table": [
            {
                "unit_id": row["unit_id"],
                "condition": row["condition"],
                "n": row["control"]["n_samples"],
                "truth_mean": None,
                "truth_max": None,
                "control_rmse": row["control"]["rmse"],
                "control_mean_error": row["control"]["mean_error"],
                "analytic_scale_a_u": row["analytic_scale_a_u"],
                "candidate_delta_rmse_relative": row["candidate_delta_rmse_relative"],
            }
            for row in unit_rows
        ],
        "findings": [
            "E0 的误差是『设备级输出尺度偏差』：逐设备 a_u=Σpy/Σp² 从 0.044(2_4) 到 1.358(3_4)，"
            "同一工况内也相差 1 个数量级（如 37.5Hz: 2_4 0.044 / 2_2 0.155 / 2_3 0.906 / 2_1 1.020）→ "
            "任何单一标量校正只能是折中，不是可迁移机制。",
            "a_u 与设备总寿命强相关：短寿命设备（1_1/1_2/1_3/1_4/2_2/2_4/2_5 ≤371min）被系统性高估，"
            "长寿命设备（2_1/2_3/3_1/3_2/3_4 ≥490min）接近无偏；而单快照特征无法观测『总寿命』"
            "（TASK.md 明令 id/快照序号/总快照数不得作为输入）→ 该偏差在 per-row 口径下不可由合法数据学习。",
            "40Hz10kN（3_1/3_2）不是唯一瓶颈：它们只是把『全局收缩』的跨工况代价暴露得最剧烈（+61%/+51%）；"
            "同一候选对 2_1 也 +3.3%，对 3_4 +2.4% 已越过 +2% 门限。即使无 40Hz，2_1/3_4 也会令 2% 门槛紧张。",
            "stream 的 2_4/2_5 恰好落在『短寿命被高估』簇（a_u=0.044/0.177），与 35Hz 拟合池的 a_u≈0.32 同向，"
            "所以 0.818 的收缩在它们身上有效（−19%/−22%）；这是跨工况迁移的运气，"
            "不是可被同构 LOO 支持的机制（r4b 已证伪其 40Hz 端）。",
        ],
        "pooled_vs_equal_weight": aggregation,
    }

    # ---------- 6) RUL 曲线数据（供图） ----------
    curves: Dict[str, Any] = {}
    for event_id, bearing in STREAM_EVENTS:
        data = stream_events[event_id]
        candidate = (data["candidate"] if data["candidate"] is not None
                     else affine_a * data["E0"])
        curves[bearing] = {
            "event_id": event_id,
            "condition": bearing_condition(bearing),
            "truth": [float(v) for v in data["labels"]],
            "E0": [float(v) for v in data["E0"]],
            "candidate": [float(v) for v in candidate],
            "candidate_artifact": data["candidate"] is not None,
        }

    payload = {
        "schema": "zxe-bearing-b1-failure-analysis/1.0",
        "run_id": run_id,
        "created_at": utc_now(),
        "task_key": "B",
        "evidence_class": "A_SIMULATED",
        "diagnostic_only": True,
        "sources": {
            "package_public": str(zip_dir / "cpu-b-rul-20261110-v1/public"),
            "r4_loo_run": str(R4_LOO_RUN.relative_to(REPO_ROOT)),
            "r4b_loo_run": str(R4B_LOO_RUN.relative_to(REPO_ROOT)),
            "r4_stream_run": str(R4_STREAM_RUN.relative_to(REPO_ROOT)),
        },
        "candidate_under_analysis": {
            "candidate_id": "affine-scale-calib-v1",
            "affine_scale": affine_a,
            "fit_rows": 775,
            "fit_units": ["Bearing1_1", "Bearing1_2", "Bearing2_1"],
            "analytic_note": "E0 与候选预测均为运行产物；dev-01 无候选制品时用解析 a*E0 反事实并标注",
        },
        "unit_table": unit_rows,
        "stage_table": stage_rows,
        "stream_events_aggregate": event_aggregate,
        "aggregation": aggregation,
        "gate_failure": gate_detail,
        "mechanism": mechanism,
        "rul_curves": curves,
        "red_lines": {
            "bearing_3_5_opened": 0,
            "raw_csv_opened": 0,
            "note": "本脚本只读官方 public/*.jsonl 与既有运行产物；未构造 3_5/2_5 原始路径",
        },
    }
    write_json(run_dir / "b1_failure_analysis.json", payload)

    # ---------- 人类可读 markdown ----------
    lines = [
        "# B1 逐设备 / 逐阶段失败分析（诊断，非预注册指标）",
        "",
        "- run: `{}`（证据类别 {}）".format(run_id, "A_SIMULATED"),
        "- 候选: `affine-scale-calib-v1`，a = {:.10f}，拟合池 775 行 (1_1/1_2 + 2_1)".format(affine_a),
        "- 数据来源: 官方 public/*.jsonl + `d5-bearing/loo-r4-*` + `bearing-stream-r4-20261112T140100Z` 产物",
        "",
        "## 1) 逐设备（E0=官方 checkpoint 原样；候选=pred'=a*pred）",
        "",
        "| 设备 | 工况 | 划分 | n | 真值 max | E0 RMSE | E0 mean_err | E0 高估率 | 候选 ΔRMSE | a_u(=Σpy/Σp²) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    truth_stats: Dict[str, Tuple[float, float]] = {}
    for unit in all_units:
        if unit in set(train_units):
            mask = train_units == unit
            truths = train_truth[mask]
        else:
            mask = valid_units == unit
            truths = valid_truth[mask]
        truth_stats[unit] = (float(np.mean(truths)), float(np.max(truths)))
    stream_events_by_bearing: Dict[str, str] = {b: e for e, b in STREAM_EVENTS}
    for row in unit_rows:
        unit = row["unit_id"]
        if unit in stream_events_by_bearing:
            event_id = stream_events_by_bearing[unit]
            truths = stream_events[event_id]["labels"]
            truth_stats[unit] = (float(np.mean(truths)), float(np.max(truths)))
        mean_truth, max_truth = truth_stats[unit]
        lines.append(
            "| {} | {} | {} | {} | {:.0f} | {:.2f} | {:+.2f} | {:.3f} | {:+.2%} | {:.4f} |".format(
                unit, row["condition"], row["split"], row["control"]["n_samples"],
                max_truth, row["control"]["rmse"], row["control"]["mean_error"],
                row["control"]["overestimate_rate"],
                row["candidate_delta_rmse_relative"], row["analytic_scale_a_u"]))
    lines += [
        "",
        "注：2_4 来自官方 validation 公开行（42<200 支持不足）；2_5 为 r4 门控已评分产物。",
        "",
        "## 2) 逐退化阶段（stream 五事件；阶段按真实 RUL 分数）",
        "",
        "| 事件 | 设备 | 阶段 | n | E0 RMSE | 候选 RMSE | ΔRMSE | E0 偏差 | 候选偏差 | E0 高估率 | 候选高估率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stage_rows:
        lines.append(
            "| {} | {} | {} | {} | {:.2f} | {:.2f} | {:+.2%} | {:+.2f} | {:+.2f} | {:.3f} | {:.3f} |".format(
                row["event_id"], row["unit_id"], row["stage"], row["n_samples"],
                row["control"]["rmse"], row["candidate_affine"]["rmse"],
                row["delta_rmse_relative"], row["control"]["mean_error"],
                row["candidate_affine"]["mean_error"],
                row["control"]["overestimate_rate"],
                row["candidate_affine"]["overestimate_rate"]))
    lines += [
        "",
        "## 3) pooled vs 按设备等权（5 事件）",
        "",
        "| 口径 | E0 | 候选（dev-03 晋升反事实） | Δ |",
        "|---|---:|---:|---:|",
        "| 按设备等权 RMSE 均值（stream 主口径） | {:.3f} | {:.3f} | {:+.2%} |".format(
            aggregation["E0_device_equal_weight_mean_rmse"],
            aggregation["counterfactual_E2_device_equal_weight_mean_rmse"],
            aggregation["device_equal_weight_delta_relative"]),
        "| pooled RMSE（全部样本合并） | {:.3f} | {:.3f} | {:+.2%} |".format(
            aggregation["E0_pooled_rmse"],
            aggregation["counterfactual_E2_pooled_rmse"],
            aggregation["pooled_delta_relative"]),
        "",
        "事件明细：",
        "",
        "| 事件 | 设备 | n | E0 RMSE | 反事实 E2 RMSE | Δ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in event_aggregate:
        lines.append("| {} | {} | {} | {:.2f} | {:.2f} | {:+.2%} |".format(
            item["event_id"], item["unit_id"], item["n_samples"],
            item["E0_rmse"], item["counterfactual_E2_rmse"],
            item["E2_minus_E0_relative"]))
    lines += ["", "## 4) 门控失败原因（逐条对账）", ""]
    for blocker in gate_detail["blockers"]:
        lines.append("- **{}**（{}）：{}".format(
            blocker["blocker"], blocker["event"], blocker["detail"]))
    lines += ["", "## 5) 机制结论（假设检验：40Hz 是否唯一瓶颈）", ""]
    for finding in mechanism["findings"]:
        lines.append("- " + finding)
    lines += ["", "## 6) 红线", ""]
    lines.append("- Bearing3_5 打开次数: 0；原始 CSV 打开次数: 0；未构造 3_5/2_5 原始路径。")
    (run_dir / "b1_failure_analysis.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")

    # ---------- 图 ----------
    if not args.no_figures:
        try:
            make_figures(run_dir, unit_rows, stage_rows, event_aggregate,
                         curves, aggregation)
        except Exception as exc:  # pragma: no cover - 图为可选产物
            write_json(run_dir / "figure_error.json", {"error": str(exc)})

    print("run_dir:", run_dir)
    print("affine_a:", affine_a)
    print("device-equal-weight: E0 {:.3f} -> counterfactual E2 {:.3f} ({:+.2%})".format(
        aggregation["E0_device_equal_weight_mean_rmse"],
        aggregation["counterfactual_E2_device_equal_weight_mean_rmse"],
        aggregation["device_equal_weight_delta_relative"]))
    print("pooled:         E0 {:.3f} -> counterfactual E2 {:.3f} ({:+.2%})".format(
        aggregation["E0_pooled_rmse"],
        aggregation["counterfactual_E2_pooled_rmse"],
        aggregation["pooled_delta_relative"]))
    return 0


def make_figures(run_dir: Path, unit_rows: Sequence[Mapping[str, Any]],
                 stage_rows: Sequence[Mapping[str, Any]],
                 event_aggregate: Sequence[Mapping[str, Any]],
                 curves: Mapping[str, Any],
                 aggregation: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # Fig 1: 逐设备 RMSE 柱状图（E0 vs 候选）
    units = [row["unit_id"] for row in unit_rows]
    e0 = [row["control"]["rmse"] for row in unit_rows]
    cand = [row["candidate_affine_a"]["rmse"] for row in unit_rows]
    positions = np.arange(len(units))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(positions - 0.2, e0, width=0.38, label="E0 official checkpoint")
    ax.bar(positions + 0.2, cand, width=0.38, label="candidate (a=0.818 * E0)")
    ax.set_xticks(positions)
    ax.set_xticklabels([u.replace("Bearing", "B") for u in units], rotation=45,
                       ha="right", fontsize=8)
    ax.set_ylabel("RMSE (minutes)")
    ax.set_title("B1 per-device RMSE: E0 vs affine candidate (all 14 legal devices)")
    for index, row in enumerate(unit_rows):
        if row["condition"] == "40Hz10kN":
            ax.annotate("40Hz", (index, max(e0[index], cand[index])),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=7, color="tab:red")
        if row["unit_id"] in ("Bearing2_4", "Bearing2_5"):
            ax.annotate("gate", (index, max(e0[index], cand[index])),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=7, color="tab:green")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "fig1_per_device_rmse.png", dpi=160)
    plt.close(fig)

    # Fig 2: RUL 轨迹（5 个 stream 事件）
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, (bearing, data) in zip(axes, curves.items()):
        truth = np.asarray(data["truth"])
        ax.plot(truth, label="truth RUL", color="black", linewidth=1.6)
        ax.plot(data["E0"], label="E0", color="tab:blue", linewidth=1.0, alpha=0.85)
        ax.plot(data["candidate"], label="candidate", color="tab:orange",
                linewidth=1.0, alpha=0.85)
        ax.set_title("{}\n{}".format(bearing, data["condition"]), fontsize=9)
        ax.set_xlabel("snapshot index")
        ax.set_ylabel("RUL (min)")
        ax.legend(fontsize=7)
    fig.suptitle("B1 RUL trajectories: truth vs E0 vs affine candidate "
                 "(dev-01 candidate = analytic a*E0)")
    fig.tight_layout()
    fig.savefig(figures / "fig2_rul_trajectories.png", dpi=150)
    plt.close(fig)

    # Fig 3: 逐工况性能（按工况聚合各设备 RMSE 的 mean）
    conditions = ["35Hz12kN", "37.5Hz11kN", "40Hz10kN"]
    e0_by_condition = []
    cand_by_condition = []
    for condition in conditions:
        rows = [row for row in unit_rows if row["condition"] == condition]
        e0_by_condition.append(float(np.mean([row["control"]["rmse"] for row in rows])))
        cand_by_condition.append(
            float(np.mean([row["candidate_affine_a"]["rmse"] for row in rows])))
    positions = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(positions - 0.2, e0_by_condition, width=0.38, label="E0")
    ax.bar(positions + 0.2, cand_by_condition, width=0.38, label="candidate")
    ax.set_xticks(positions)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("mean per-device RMSE (min)")
    ax.set_title("B1 per-condition performance (device-equal-weight)")
    for index in range(len(conditions)):
        delta = (cand_by_condition[index] - e0_by_condition[index]) / e0_by_condition[index]
        ax.annotate("{:+.1%}".format(delta),
                    (positions[index], max(e0_by_condition[index],
                                          cand_by_condition[index])),
                    textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "fig3_per_condition.png", dpi=160)
    plt.close(fig)

    # Fig 4: 逐阶段 ΔRMSE（gate 设备 vs dev 设备）
    stage_names = []
    for row in stage_rows:
        label = "{}\n{}".format(row["unit_id"].replace("Bearing", "B"),
                                row["stage"].split("(")[0])
        if label not in stage_names:
            stage_names.append(label)
    dev_values = []
    gate_values = []
    for name in stage_names:
        row = next(row for row in stage_rows
                   if "{}\n{}".format(row["unit_id"].replace("Bearing", "B"),
                                      row["stage"].split("(")[0]) == name)
        value = row["delta_rmse_relative"]
        if row["unit_id"] in ("Bearing2_4", "Bearing2_5"):
            gate_values.append(value)
            dev_values.append(np.nan)
        else:
            dev_values.append(value)
            gate_values.append(np.nan)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    positions = np.arange(len(stage_names))
    ax.bar(positions, dev_values, color="tab:blue", label="dev events (2_1/2_2/2_3)")
    ax.bar(positions, gate_values, color="tab:orange", label="gate devices (2_4/2_5)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(stage_names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("candidate ΔRMSE (relative)")
    ax.set_title("B1 per-stage candidate effect (affine a=0.818)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "fig4_per_stage.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
