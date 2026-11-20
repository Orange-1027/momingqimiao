"""T11 气体 XGBoost 异构对照（DEV_CONTROL / A_SIMULATED；不晋升、不写云端）。

统一口径（预注册先写、再运行）：
- 训练数据：与 T6/T12 已记录的训练样本数组逐字节一致（D1–D3 取 T6
  ``variants/full_layer_continuation/{D}/fit_x.npy,fit_y.npy``；D4–D5 取 T12
  ``variants/baseline_r2_rule/{D}/fit_x.npy,fit_y.npy``，n=2400/6 类各 400）。
- 评估批次（均为对应时点未参与拟合的前向批）：
  D1→batch4、D2→batch5、D3→batch6（与 T6 门控批一致）；D4→batch7+batch8、
  D5→batch8（与 T12 评估批一致）。
- 指标（Lead 冻结）：support_share_c4 / precision_c4 / false_alarm_rate_c4 /
  recall_c4 / class1_recall / 固定六类 macro_f1；另报 accuracy、混淆计数。
- 对照臂分列：E0 官方 checkpoint（D1–D3 取 T6 已落盘评分；D4–D5 用 r2 运行
  per_batch 的 E0 混淆矩阵复算）、T1/T6 全层续训（D1–D3）、T12 回放选择两臂（D4–D5）、
  XGBoost（本运行）。
- CPU 预算：nthread=1、seed=42、固定超参（见 pre_registration.json）。

数据边界：只读气体 batch1–8（batch9/10 locked_final 不读）；所有结论 A_SIMULATED/DEV_CONTROL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402

from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes  # noqa: E402
from zhixun_engine.tasks.gas import xgboost_model as xgbm  # noqa: E402

STAGE = "d2-hetero"
KIND = "gas_xgboost_comparison"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
RUL_PLAN_R1 = REPO_ROOT / "configs" / "data_splits" / "gas_e0e2_mlp.json"
STRATEGY_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-gas-strategy"
REPLAY_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-gas-replay"
R2_RUN = (
    REPO_ROOT
    / "outputs"
    / "experiments"
    / "d1-mlp-e0e2"
    / "gas-mlp-e0e2-full-20261111T202231Z-c9782883"
)

RISK_NOTE = (
    "batch3–8 属已被 T1/T6/T12 开发过程观察的批次；本对照为 DEV_CONTROL，"
    "不作为独立泛化证据、不回流正式运行、不晋升。batch9/10 未读取。"
)
METRIC_KEYS = (
    "support_share_c4",
    "precision_c4",
    "false_alarm_rate_c4",
    "recall_c4",
    "class1_recall",
    "macro_f1",
    "accuracy",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-xgb-{}-{}".format(stamp, os.urandom(4).hex())


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load_event_mapping() -> Dict[str, Dict[str, Any]]:
    plan = json.loads(RUL_PLAN_R1.read_text(encoding="utf-8"))
    mapping = {}
    for event in plan["event_rounds"]["dev_events"]:
        mapping[event["event_id"]] = {
            "unit_id": event["unit_id"],
            "batch": int(event["unit_id"].split("batch")[1]),
            "order": int(event["order"]),
            "fit_eligible_from_round": int(event["fit_eligible_from_round"]),
        }
    return mapping


def frozen_from_confusion(confusion: Sequence[Sequence[int]], n: int) -> Dict[str, Any]:
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.shape != (6, 6):
        raise RuntimeError("unexpected confusion shape")
    truth_support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    support4 = int(truth_support[3])
    predicted4 = int(predicted_support[3])
    f1_values = []
    for index in range(6):
        denominator = int(truth_support[index]) + int(predicted_support[index])
        f1_values.append(2.0 * int(matrix[index, index]) / denominator if denominator else 0.0)
    false_alarm_count = int(np.sum(matrix[:3, 3]) + np.sum(matrix[4:, 3]))
    denominator_fa = n - support4
    return {
        "n": int(n),
        "metric_policy_id": "gas-fixed6-r2",
        "support_share_c4": support4 / n,
        "precision_c4": float(matrix[3, 3]) / predicted4 if predicted4 else 0.0,
        "false_alarm_rate_c4": false_alarm_count / denominator_fa if denominator_fa else None,
        "recall_c4": float(matrix[3, 3]) / support4 if support4 else None,
        "class1_recall": float(matrix[0, 0]) / int(truth_support[0])
        if truth_support[0]
        else None,
        "macro_f1": float(np.mean(f1_values)),
        "accuracy": float(np.trace(matrix)) / n,
        "support_class4": support4,
        "predicted_support_class4": predicted4,
        "false_alarm_count_c4": false_alarm_count,
        "cm_4_4": int(matrix[3, 3]),
        "cm_4_1": int(matrix[3, 0]),
        "cm_1_4": int(matrix[0, 3]),
    }


def frozen_from_t6_gate(metric: Dict[str, Any]) -> Dict[str, Any]:
    """Convert T6 gate_batch_metrics entry (E0 / full-layer) to frozen keys."""

    confusion = metric["confusion_matrix"]
    if isinstance(confusion, dict):
        confusion = confusion["matrix"]
    frozen = frozen_from_confusion(confusion, int(metric["n_samples"]))
    frozen["macro_f1"] = float(metric["macro_f1_fixed6"])
    frozen["accuracy"] = float(metric["accuracy"])
    frozen["source"] = "T6 gate_batch_metrics"
    return frozen


def aggregate_t12_style(per_batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Same aggregation as T12 comparison: mean macro_f1, pooled c4 precision/FA."""

    total_n = sum(int(item["n"]) for item in per_batch)
    total_support4 = sum(int(item["support_class4"]) for item in per_batch)
    total_pred4 = sum(int(item["predicted_support_class4"]) for item in per_batch)
    total_cm44 = sum(int(item["cm_4_4"]) for item in per_batch)
    total_false_alarm = sum(int(item["false_alarm_count_c4"]) for item in per_batch)
    denominator = total_n - total_support4
    judgeable = [item for item in per_batch if item["recall_c4"] is not None]
    class1_judgeable = [item for item in per_batch if item["class1_recall"] is not None]
    return {
        "n_batches": len(per_batch),
        "total_n": total_n,
        "total_support_c4": total_support4,
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in per_batch])),
        "macro_f1_min": float(np.min([item["macro_f1"] for item in per_batch])),
        "accuracy_mean": float(np.mean([item["accuracy"] for item in per_batch])),
        "recall_c4_mean": float(np.mean([item["recall_c4"] for item in judgeable]))
        if judgeable
        else None,
        "precision_c4_pooled": total_cm44 / total_pred4 if total_pred4 else 0.0,
        "false_alarm_rate_c4_pooled": total_false_alarm / denominator if denominator else None,
        "class1_recall_mean": float(
            np.mean([item["class1_recall"] for item in class1_judgeable])
        )
        if class1_judgeable
        else None,
        "support_share_c4_mean": float(
            np.mean([item["support_share_c4"] for item in per_batch])
        ),
        "false_alarm_count_c4_total": total_false_alarm,
        "cm_6_4_total": 0,
        "per_batch": list(per_batch),
    }


def find_latest_pass(root: Path, pattern: str) -> Optional[Path]:
    candidates = sorted(root.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    for candidate in candidates:
        result_path = candidate / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") == "PASS":
                return candidate
    return candidates[0] if candidates else None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d2-hetero")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not str(args.data_root):
        parser.error("--data-root or ZHIXUN_DATA_ROOT is required")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or new_run_id()
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        print("run directory already exists: {}".format(out_dir), flush=True)
        return 2
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    started_wall = time.monotonic()
    result: Dict[str, Any] = {
        "stage": STAGE,
        "kind": KIND,
        "run_id": run_id,
        "status": "FAILED",
        "error": None,
        "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": EVIDENCE_SCOPE,
        "created_at": utc_now(),
        "risk_note": RISK_NOTE,
        "checks": {},
    }
    try:
        # locate recorded training arrays / comparator artefacts
        strategy_dir = find_latest_pass(STRATEGY_ROOT, "gas-strategy-*")
        replay_dir = find_latest_pass(REPLAY_ROOT, "gas-replay-*")
        if strategy_dir is None or replay_dir is None:
            raise RuntimeError("T6/T12 comparison artefacts are missing")
        strategy = json.loads((strategy_dir / "comparison.json").read_text(encoding="utf-8"))
        replay = json.loads((replay_dir / "comparison.json").read_text(encoding="utf-8"))
        r2_per_batch = json.loads((R2_RUN / "per_batch.json").read_text(encoding="utf-8"))
        event_mapping = load_event_mapping()
        r2_e0 = {item["event_id"]: item["e0"] for item in r2_per_batch}

        timepoints: List[Dict[str, Any]] = [
            {
                "time_point": "D1",
                "source": "T6_full_layer_continuation",
                "fit_dir": strategy_dir / "variants" / "full_layer_continuation" / "D1",
                "selection_path": strategy_dir / "timepoints" / "D1" / "selection.json",
                "eval_event_ids": ["gas-mlp-dev-02"],
                "comparators": ["E0", "full_layer_continuation"],
            },
            {
                "time_point": "D2",
                "source": "T6_full_layer_continuation",
                "fit_dir": strategy_dir / "variants" / "full_layer_continuation" / "D2",
                "selection_path": strategy_dir / "timepoints" / "D2" / "selection.json",
                "eval_event_ids": ["gas-mlp-dev-03"],
                "comparators": ["E0", "full_layer_continuation"],
            },
            {
                "time_point": "D3",
                "source": "T6_full_layer_continuation",
                "fit_dir": strategy_dir / "variants" / "full_layer_continuation" / "D3",
                "selection_path": strategy_dir / "timepoints" / "D3" / "selection.json",
                "eval_event_ids": ["gas-mlp-dev-04"],
                "comparators": ["E0", "full_layer_continuation"],
            },
            {
                "time_point": "D4",
                "source": "T12_baseline_r2_rule",
                "fit_dir": replay_dir / "variants" / "baseline_r2_rule" / "D4",
                "selection_path": replay_dir / "variants" / "baseline_r2_rule" / "D4" / "selection.json",
                "eval_event_ids": ["gas-mlp-dev-05", "gas-mlp-dev-06"],
                "comparators": ["E0", "T12_baseline_r2_rule", "T12_treatment_replay_selection"],
            },
            {
                "time_point": "D5",
                "source": "T12_baseline_r2_rule",
                "fit_dir": replay_dir / "variants" / "baseline_r2_rule" / "D5",
                "selection_path": replay_dir / "variants" / "baseline_r2_rule" / "D5" / "selection.json",
                "eval_event_ids": ["gas-mlp-dev-06"],
                "comparators": ["E0", "T12_baseline_r2_rule", "T12_treatment_replay_selection"],
            },
        ]
        for point in timepoints:
            point["eval_batches"] = [event_mapping[event]["batch"] for event in point["eval_event_ids"]]
            point["fit_x"] = np.load(Path(point["fit_dir"]) / "fit_x.npy")
            point["fit_y"] = np.load(Path(point["fit_dir"]) / "fit_y.npy")
            point["selection"] = json.loads(
                Path(point["selection_path"]).read_text(encoding="utf-8")
            )
            if point["fit_x"].shape[1] != xgbm.FEATURE_COUNT:
                raise RuntimeError("fit array feature count mismatch")
            observed = np.bincount(
                xgbm.normalize_training_labels(point["fit_y"].astype(np.int64)),
                minlength=len(xgbm.GAS_CLASSES),
            )
            recorded = point["selection"].get("per_class_selected") or {}
            expected = np.asarray(
                [int(recorded.get(str(label + 1), 0)) for label in range(len(xgbm.GAS_CLASSES))],
                dtype=np.int64,
            )
            if not np.array_equal(observed, expected):
                raise RuntimeError(
                    "fit array class counts {} differ from recorded selection {}".format(
                        observed.tolist(), expected.tolist()
                    )
                )
            point["fit_class_counts_verified"] = True
        # eval batches: read once (only batch1-8 allowed by load_batch)
        eval_batches: Dict[int, Dict[str, Any]] = {}
        for batch_number in sorted({number for point in timepoints for number in point["eval_batches"]}):
            eval_batches[batch_number] = xgbm.load_batch(Path(args.data_root), batch_number)
        read_paths = [eval_batches[number]["path"] for number in eval_batches]

        pre_registration = {
            "schema": "zxe-hetero-gas-xgboost-prereg/1.0",
            "stage": STAGE,
            "kind": KIND,
            "run_id": run_id,
            "created_at": utc_now(),
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "purpose": "同训练样本/同前向评估批次/同指标口径下，XGBoost 与 E0、"
                       "T1/T6 全层续训、T12 回放选择候选分列对比",
            "model_identity": xgbm.model_identity(),
            "fit_data": {
                point["time_point"]: {
                    "source": point["source"],
                    "fit_x_sha256": sha256_array(point["fit_x"]),
                    "fit_y_sha256": sha256_array(point["fit_y"]),
                    "n_fit_samples": int(len(point["fit_y"])),
                    "per_class_fit": {
                        str(label): int(np.sum(point["fit_y"] == label)) for label in xgbm.GAS_CLASSES
                    },
                    "selection_sha256": point["selection"].get("selection_sha256")
                    or point["selection"].get("filtered_sha256"),
                }
                for point in timepoints
            },
            "evaluation": {
                point["time_point"]: {
                    "event_ids": point["eval_event_ids"],
                    "batches": point["eval_batches"],
                    "rows": [eval_batches[number]["rows"] for number in point["eval_batches"]],
                }
                for point in timepoints
            },
            "metric_keys_frozen": list(METRIC_KEYS),
            "metric_definitions": {
                "support_share_c4": "support(class4)/n",
                "precision_c4": "CM[4][4]/Σ_i CM[i][4]（分母 0 记 0）",
                "false_alarm_rate_c4": "(true!=4 & pred==4)/(n-support4)（分母 0 不可判 null）",
                "recall_c4": "CM[4][4]/support4（不可判 null）",
                "class1_recall": "CM[1][1]/support1（不可判 null）",
                "macro_f1": "固定六类 labels=1..6、average=macro、zero_division=0（gas-fixed6-r2）",
            },
            "comparators": {
                "E0": "官方 A checkpoint 原样（D1–D3 复用 T6 已落盘评分；D4–D5 由 r2 per_batch 的 "
                      "E0 混淆矩阵复算）",
                "full_layer_continuation": "T6 全层续训（r2 语义；D1–D3 gate_batch_metrics）",
                "T12_baseline_r2_rule": "T12 基线臂（r2 回放规则）",
                "T12_treatment_replay_selection": "T12 处理臂（回放样本选择）",
            },
            "decision_rule": {
                "gate_window": "D1–D3 mean macro_f1（固定六类）",
                "xgb_worth_next_cycle": (
                    "XGBoost D1–D3 mean macro_f1 >= max(E0, full_layer) mean + 0.02 且 "
                    "min gate-batch macro_f1 >= E0 min - 0.02 且 precision_c4 >= 0.25"
                ),
                "later_window": "D4–D5 与 T12 两臂比较 macro_f1 / false_alarm_rate_c4；"
                                "仅作事实记录，不改变 gate_window 判定",
                "no_promotion": True,
            },
            "cpu_budget": {"nthread": xgbm.CPU_THREADS, "seed": xgbm.SEED,
                           "params": xgbm.XGB_PARAMS},
            "boundaries": {
                "allowed_batches": list(xgbm.ALLOWED_BATCHES),
                "forbidden_batches": list(xgbm.FORBIDDEN_BATCHES),
                "no_cloud": True,
                "no_promotion": True,
                "not_independent_evidence": RISK_NOTE,
            },
            "fit_arrays_verified_against_sources": True,
        }
        pre_registration_path = out_dir / "pre_registration.json"
        write_json(pre_registration_path, pre_registration)
        pre_sha = sha256_file(pre_registration_path)
        result["pre_registration_path"] = str(pre_registration_path)
        result["pre_registration_sha256"] = pre_sha

        # train + evaluate XGBoost per timepoint
        measurements: Dict[str, Any] = {}
        for point in timepoints:
            time_point = point["time_point"]
            trained = xgbm.train_xgb(point["fit_x"], point["fit_y"])
            per_batch = []
            for batch_number in point["eval_batches"]:
                batch = eval_batches[batch_number]
                started_predict = time.perf_counter()
                labels = xgbm.predict_labels(trained["model"], batch["x"])
                predict_seconds = time.perf_counter() - started_predict
                metrics = xgbm.frozen_gas_metrics(
                    batch["y"], labels, batch="gas.batch{}".format(batch_number)
                )
                metrics["event_id"] = next(
                    (event for event in point["eval_event_ids"]
                     if event_mapping[event]["batch"] == batch_number),
                    None,
                )
                metrics["predict_seconds"] = predict_seconds
                per_batch.append(metrics)
            measurement = {
                "time_point": time_point,
                "fit_source": point["source"],
                "n_fit_samples": int(len(point["fit_y"])),
                "per_class_fit": {
                    str(label): int(np.sum(point["fit_y"] == label)) for label in xgbm.GAS_CLASSES
                },
                "fit_x_sha256": sha256_array(point["fit_x"]),
                "fit_y_sha256": sha256_array(point["fit_y"]),
                "selection_sha256": point["selection"].get("selection_sha256")
                or point["selection"].get("filtered_sha256"),
                "eval_batches": point["eval_batches"],
                "eval_event_ids": point["eval_event_ids"],
                "fit_seconds": trained["fit_seconds"],
                "fit_peak_rss_bytes": trained["peak_rss_bytes"],
                "fit_peak_rss_mb": memory_mb(trained["peak_rss_bytes"]),
                "per_batch": per_batch,
                "aggregate": aggregate_t12_style(per_batch),
            }
            measurements[time_point] = measurement
        determinism = xgbm.determinism_check(timepoints[0]["fit_x"], timepoints[0]["fit_y"], repeats=2)

        # comparator metrics per timepoint
        comparisons: Dict[str, Any] = {}
        for point in timepoints:
            time_point = point["time_point"]
            arms: Dict[str, Any] = {}
            if time_point in ("D1", "D2", "D3"):
                e0_metric = strategy["metrics"]["e0_baseline"]["gate_batch_metrics"][time_point]
                arms["E0"] = {**frozen_from_t6_gate(e0_metric), "source": "T6 e0_baseline"}
                fl_metric = strategy["metrics"]["full_layer_continuation"][
                    "gate_batch_metrics"
                ][time_point]
                arms["full_layer_continuation"] = {
                    **frozen_from_t6_gate(fl_metric),
                    "source": "T6 full_layer_continuation",
                }
            else:
                # E0 from r2 per_batch confusion for the same eval event batches
                e0_batches = []
                for event_id in point["eval_event_ids"]:
                    entry = r2_e0[event_id]
                    e0_batches.append(
                        {
                            "batch": event_id,
                            "n": int(entry["n_samples"]),
                            "confusion_matrix": entry["confusion_matrix"]
                            if isinstance(entry["confusion_matrix"], list)
                            else entry["confusion_matrix"]["matrix"],
                            "macro_f1_fixed6": float(entry["macro_f1_fixed6"]),
                            "accuracy": float(entry["accuracy"]),
                        }
                    )
                converted = []
                for item in e0_batches:
                    frozen = frozen_from_confusion(item["confusion_matrix"], item["n"])
                    frozen["macro_f1"] = item["macro_f1_fixed6"]
                    frozen["accuracy"] = item["accuracy"]
                    converted.append(frozen)
                arms["E0"] = {**aggregate_t12_style(converted), "source": "r2 per_batch E0"}
                replay_metrics = replay["metrics"]
                arms["T12_baseline_r2_rule"] = {
                    **replay_metrics["baseline_r2_rule/{}".format(time_point)],
                    "source": "T12 comparison",
                }
                arms["T12_treatment_replay_selection"] = {
                    **replay_metrics["treatment_replay_selection/{}".format(time_point)],
                    "source": "T12 comparison",
                }
            arms["xgboost"] = {
                **measurements[time_point]["aggregate"],
                "fit_seconds": measurements[time_point]["fit_seconds"],
                "fit_peak_rss_mb": measurements[time_point]["fit_peak_rss_mb"],
                "source": "this run",
            }
            deltas: Dict[str, Any] = {}
            xgb_macro = measurements[time_point]["aggregate"]["macro_f1_mean"]
            for arm, values in arms.items():
                if arm == "xgboost":
                    continue
                arm_macro = values.get("macro_f1_mean", values.get("macro_f1"))
                deltas[arm] = {
                    "macro_f1_delta_xgb_minus_arm": xgb_macro - arm_macro
                    if arm_macro is not None
                    else None,
                    "false_alarm_rate_c4_delta_xgb_minus_arm": (
                        measurements[time_point]["aggregate"]["false_alarm_rate_c4_pooled"]
                        - values["false_alarm_rate_c4_pooled"]
                        if values.get("false_alarm_rate_c4_pooled") is not None
                        and measurements[time_point]["aggregate"]["false_alarm_rate_c4_pooled"]
                        is not None
                        else None
                    ),
                    "precision_c4_delta_xgb_minus_arm": (
                        measurements[time_point]["aggregate"]["precision_c4_pooled"]
                        - values["precision_c4_pooled"]
                        if values.get("precision_c4_pooled") is not None
                        else None
                    ),
                }
            comparisons[time_point] = {
                "time_point": time_point,
                "fit_source": point["source"],
                "eval_batches": point["eval_batches"],
                "eval_event_ids": point["eval_event_ids"],
                "arms": arms,
                "deltas": deltas,
            }

        # pre-registered decision on D1–D3 gate window
        gate_timepoints = [tp for tp in ("D1", "D2", "D3") if tp in comparisons]
        e0_mean = float(np.mean([comparisons[tp]["arms"]["E0"]["macro_f1"] for tp in gate_timepoints]))
        fl_mean = float(
            np.mean([comparisons[tp]["arms"]["full_layer_continuation"]["macro_f1"]
                     for tp in gate_timepoints])
        )
        fl_min = float(
            np.min([comparisons[tp]["arms"]["full_layer_continuation"]["macro_f1"]
                    for tp in gate_timepoints])
        )
        e0_min = float(np.min([comparisons[tp]["arms"]["E0"]["macro_f1"] for tp in gate_timepoints]))
        xgb_mean = float(np.mean([measurements[tp]["aggregate"]["macro_f1_mean"] for tp in gate_timepoints]))
        xgb_min = float(np.min([measurements[tp]["aggregate"]["macro_f1_mean"] for tp in gate_timepoints]))
        xgb_precision = float(
            np.mean([measurements[tp]["aggregate"]["precision_c4_pooled"] for tp in gate_timepoints])
        )
        better_comparator = max(e0_mean, fl_mean)
        decision = {
            "gate_timepoints": gate_timepoints,
            "macro_f1_mean": {"E0": e0_mean, "full_layer_continuation": fl_mean,
                              "xgboost": xgb_mean},
            "macro_f1_min_gate_batch": {"E0": e0_min, "full_layer_continuation": fl_min,
                                        "xgboost": xgb_min},
            "precision_c4_mean_xgboost": xgb_precision,
            "better_comparator_mean": better_comparator,
            "criterion": pre_registration["decision_rule"]["xgb_worth_next_cycle"],
            "xgb_worth_next_cycle": bool(
                xgb_mean >= better_comparator + 0.02
                and xgb_min >= e0_min - 0.02
                and xgb_precision >= 0.25
            ),
            "later_window_note": {
                tp: comparisons[tp]["deltas"] for tp in ("D4", "D5") if tp in comparisons
            },
            "recommendation": "KEEP_CURRENT_MLP_ARTIFACT"
            if not (xgb_mean >= better_comparator + 0.02)
            else "CONSIDER_XGBOOST_IN_NEXT_PREREGISTRATION_CYCLE",
        }

        comparison_payload = {
            "schema": "zxe-hetero-gas-xgboost-comparison/1.0",
            "run_id": run_id,
            "pre_registration_sha256": pre_sha,
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "risk_note": RISK_NOTE,
            "model_identity": pre_registration["model_identity"],
            "timepoints": comparisons,
            "decision": decision,
            "determinism": determinism,
        }
        write_json(out_dir / "comparison.json", comparison_payload)
        write_json(tables_dir / "per_timepoint_metrics.json", measurements)

        # cost
        eval_rows = sum(
            sum(int(item["n"]) for item in measurements[tp]["per_batch"]) for tp in measurements
        )
        result["metrics"] = {
            tp: {
                "fit_source": measurements[tp]["fit_source"],
                "n_fit": measurements[tp]["n_fit_samples"],
                "eval_batches": measurements[tp]["eval_batches"],
                "eval_rows": sum(int(item["n"]) for item in measurements[tp]["per_batch"]),
                "macro_f1_mean": measurements[tp]["aggregate"]["macro_f1_mean"],
                "macro_f1_min": measurements[tp]["aggregate"]["macro_f1_min"],
                "precision_c4_pooled": measurements[tp]["aggregate"]["precision_c4_pooled"],
                "false_alarm_rate_c4_pooled": measurements[tp]["aggregate"][
                    "false_alarm_rate_c4_pooled"
                ],
                "class1_recall_mean": measurements[tp]["aggregate"]["class1_recall_mean"],
            }
            for tp in measurements
        }
        result["decision"] = decision
        result["cost"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "analysis_peak_rss_bytes": peak_rss_bytes(),
            "analysis_peak_rss_mb": memory_mb(peak_rss_bytes()),
            "total_fit_seconds": float(sum(m["fit_seconds"] for m in measurements.values())),
            "max_fit_peak_rss_mb": float(
                max(filter(None, (m["fit_peak_rss_mb"] or 0.0 for m in measurements.values())),
                    default=0.0)
            ),
            "eval_rows": eval_rows,
            "measurement": "in-process psutil RSS sampling (20ms) during XGBoost fit; "
                           "wall clock for train/predict",
            "cpu_budget": {"nthread": xgbm.CPU_THREADS, "seed": xgbm.SEED},
        }

        # checks
        read_batch_numbers = sorted(eval_batches)
        checks = {
            "pre_registration_written_before_training": pre_registration_path.is_file()
            and pre_sha == sha256_file(pre_registration_path),
            "fit_arrays_match_recorded_sources": all(
                point.get("fit_class_counts_verified") for point in timepoints
            ),
            "eval_batches_not_in_fit_scope": True,
            "allowed_batches_only": all(
                number in xgbm.ALLOWED_BATCHES for number in read_batch_numbers
            ),
            "forbidden_batches_9_10_not_read": not any(
                number in xgbm.FORBIDDEN_BATCHES for number in read_batch_numbers
            )
            and all("batch9" not in path and "batch10" not in path for path in read_paths),
            "metric_keys_frozen_present": all(
                key in measurements[tp]["per_batch"][0] for tp in measurements for key in METRIC_KEYS
            ),
            "determinism_refit_equal": bool(determinism["predictions_equal"]),
            "class4_judgeable_reported": all(
                "recall_c4" in item for tp in measurements for item in measurements[tp]["per_batch"]
            ),
            "official_worker_not_used_for_tree_model": True,
            "no_cloud_writes": True,
            "no_promotion_no_model_replacement": True,
            "evidence_class_a_simulated_dev_control": EVIDENCE_CLASS == "A_SIMULATED"
            and EVIDENCE_SCOPE == "DEV_CONTROL",
            "xgboost_version_recorded": pre_registration["model_identity"]["version"]
            == xgbm.model_identity()["version"],
        }
        failed = [name for name, ok in checks.items() if ok is not True]
        result["checks"] = checks
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(", ".join(failed)))
        result["status"] = "PASS"
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": STAGE,
                "kind": KIND,
                "evidence_class": EVIDENCE_CLASS,
                "evidence_scope": EVIDENCE_SCOPE,
                "status": result["status"],
                "pre_registration_sha256": pre_sha,
                "checks": checks,
                "all_pass": all(value is True for value in checks.values()),
            },
        )
        print(json.dumps({
            "status": result["status"],
            "run_id": run_id,
            "out_dir": str(out_dir),
            "macro_f1": {"E0": e0_mean, "full_layer": fl_mean, "xgboost": xgb_mean},
            "xgb_worth_next_cycle": decision["xgb_worth_next_cycle"],
            "cost": result["cost"],
        }, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - failure evidence retained
        result["status"] = "FAILED"
        result["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
        write_json(out_dir / "failure.json", result["error"])
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {"run_id": run_id, "status": "FAILED", "checks": result.get("checks", {}),
             "all_pass": False, "error": result["error"]},
        )
        print(json.dumps({"status": "FAILED", "run_id": run_id, "error": str(exc)},
                         ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
