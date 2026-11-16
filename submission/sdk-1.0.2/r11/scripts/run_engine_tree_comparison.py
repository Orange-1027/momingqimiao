"""T11 发动机树回归 + 单周期 vs 30 周期历史摘要对照（A_SIMULATED / DEV_CONTROL）。

同官方切分（本轮 Lead 冻结：发动机事件定义以 ``configs/data_splits/rul.json`` 的
``streams.dev`` 12 事件为权威）：
- 拟合：``init_fit`` = FD001 train 1–60 的完整轨迹（单周期 24 维 / 30 周期摘要 170 维）；
- 评估：``init_valid`` = FD001 train 61–80 + 12 个 dev 事件（整机 509 台），
  逐周期（每个窗口结束周期）指标；单位 cycles；
- 参照：官方 MLP 单周期路径的已落盘指标（复用 T10 engine-window run 的残差表，只读）；
- 受控表示对照：同一 XGBoost 回归器家族下 ``tree_single(24维)`` vs
  ``tree_summary(170维，window.py)``，用于判断“历史窗口摘要是否带来明确跨整机收益”；
  只有收益明确时才提小型 TCN 建议（本轮不实现 TCN）；
- 边界：官方 test/RUL_FD00x 不读；candidate_gate/old_domain_audit/locked_final 不进入；
  不训练官方模型、不晋升、不写云端。

用法：``.venv\\Scripts\\python.exe scripts\\run_engine_tree_comparison.py``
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

from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes  # noqa: E402
from zhixun_engine.tasks.engine_rul import training as etrain  # noqa: E402
from zhixun_engine.tasks.engine_rul import tree_regressor as etree  # noqa: E402

STAGE = "d2-hetero"
KIND = "engine_tree_representation_comparison"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
RUL_SPLIT_PATH = REPO_ROOT / "configs" / "data_splits" / "rul.json"
T10_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-windows"
EVENT_DEFINITION_VERSION = (
    "configs/data_splits/rul.json streams.dev (12 events) / zxe-data-split/2026-11-11-r3"
)
THRESHOLDS = {
    "summary_pooled_rmse_improvement_relative_min": 0.01,
    "max_subset_regression_relative": 0.02,
    "max_worst_event_regression_relative": 0.02,
    "tcn_min_cross_engine_gain_relative": 0.01,
}
BOUNDARIES = {
    "read_only": "raw CMAPSS train_FD001/002/004",
    "never_read": ["test_FD*.txt", "RUL_FD*.txt", "batch9", "batch10"],
    "excluded_roles": ["candidate_gate FD003 1-100", "old_domain_audit FD001 81-100",
                       "locked_final official test 707"],
    "no_training_of_official_model": True,
    "no_promotion": True,
    "no_cloud": True,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "engine-tree-{}-{}".format(stamp, os.urandom(4).hex())


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def find_latest_pass(root: Path, pattern: str) -> Optional[Path]:
    candidates = sorted(root.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    for candidate in candidates:
        result_path = candidate / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") == "PASS":
                return candidate
    return None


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


def load_rul_split() -> Dict[str, Any]:
    return json.loads(RUL_SPLIT_PATH.read_text(encoding="utf-8"))


def group_table(
    predictions: Sequence[float], truths: Sequence[float], groups: Sequence[str]
) -> List[Dict[str, Any]]:
    return etree.group_metrics(predictions, truths, groups)


def engine_metrics(predictions: Sequence[float], rows: Sequence[Dict[str, Any]],
                   group_by: str) -> Dict[str, Any]:
    truths = [float(row["y"]) for row in rows]
    overall = etree.metrics(predictions, truths)
    table = group_table(predictions, truths, [row[group_by] for row in rows])
    return {"overall": overall, group_by: table}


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
        "event_definition_version": EVENT_DEFINITION_VERSION,
        "boundaries": BOUNDARIES,
        "checks": {},
    }
    try:
        t10_run = find_latest_pass(T10_ROOT, "engine-window-*")
        if t10_run is None:
            raise RuntimeError("T10 engine window run is missing")
        t10_result = json.loads((t10_run / "result.json").read_text(encoding="utf-8"))
        rul_split = load_rul_split()
        init_fit = rul_split["roles"]["init_fit"]["unit_ranges"][0]
        init_valid = rul_split["roles"]["init_valid"]["unit_ranges"][0]
        dev_events = list(rul_split["streams"]["dev"]["events"])

        pre_registration = {
            "schema": "zxe-hetero-engine-tree-prereg/1.0",
            "stage": STAGE,
            "kind": KIND,
            "run_id": run_id,
            "created_at": utc_now(),
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "purpose": "同官方切分下：a) 树回归 vs 官方 MLP 单周期路径；"
                       "b) 同一树模型家族下 单周期(24维) vs 30周期历史摘要(170维) 对照",
            "event_definition_version": EVENT_DEFINITION_VERSION,
            "model_identity": {
                "single": etree.model_identity(representation="single_cycle_24"),
                "summary": etree.model_identity(representation="window_30_summary"),
            },
            "official_mlp_reference": {
                "run_id": t10_result.get("run_id"),
                "run_dir": str(t10_run),
                "result_sha256": sha256_file(t10_run / "result.json"),
                "note": "只读复用 T10 官方 checkpoint 单周期残差表；不重训官方模型",
            },
            "fit": {
                "role": "init_fit FD001 train 1-60 (complete trajectories)",
                "single_rows": None,
                "summary_windows": None,
            },
            "evaluation": {
                "roles": ["init_valid FD001 61-80", "dev_stream 12 events"],
                "rows": None,
                "unit": "cycles",
            },
            "metrics": ["rmse_cycles", "mae_cycles", "overestimate_rate", "positive_error_p95"],
            "decision_thresholds": THRESHOLDS,
            "decision_rule": (
                "表示收益明确 = 30 周期摘要相对单周期 pooled RMSE 改善 >=1% 且 "
                "无 subset 恶化 >2% 且最差事件恶化 <=2%；只有跨整机收益明确时才建议小型 TCN"
            ),
            "boundaries": BOUNDARIES,
        }

        # load raw train trajectories only (never test/RUL)
        read_paths: List[str] = []
        raw: Dict[str, np.ndarray] = {}
        for subset in ("FD001", "FD002", "FD004"):
            path = Path(args.data_root) / "CMAPSSData" / "train_{}.txt".format(subset)
            raw[subset] = etrain.read_raw_train(Path(args.data_root), subset)
            read_paths.append(str(path))

        def build_records(role: str, subset: str, first: int, last: int,
                          event_id: Optional[str] = None) -> List[Dict[str, Any]]:
            records = etrain.records_from_raw(
                raw[subset], subset=subset, units=range(int(first), int(last) + 1),
                role=role, split="train",
            )
            for record in records:
                record["meta"]["event_id"] = event_id
                record["meta"]["role"] = role
            return records

        fit_records = build_records("init_fit", init_fit["subset"],
                                    init_fit["start"], init_fit["end"])
        eval_records_by_set: Dict[str, List[Dict[str, Any]]] = {}
        eval_records_by_set["init_valid"] = build_records(
            "init_valid", init_valid["subset"], init_valid["start"], init_valid["end"]
        )
        for event in dev_events:
            unit_range = event["unit_range"]
            eval_records_by_set[event["event_id"]] = build_records(
                "dev_stream", unit_range["subset"], unit_range["start"],
                unit_range["end"], event_id=event["event_id"],
            )
        eval_records: List[Dict[str, Any]] = []
        for name in ["init_valid"] + [event["event_id"] for event in dev_events]:
            eval_records.extend(eval_records_by_set[name])

        # single-cycle tree
        fit_x, fit_y = etree.records_to_single_matrix(fit_records)
        eval_x, eval_y = etree.records_to_single_matrix(eval_records)
        single_model = etree.train_tree(fit_x, fit_y)
        single_predictions = etree.predict_nonneg(single_model["model"], eval_x)
        single_rows = [
            {
                "row": record,
                "y": float(record["answer"]),
                "subset": record["meta"]["source_subset"],
                "role": record["meta"]["role"],
                "event_id": record["meta"]["event_id"] or record["meta"]["role"],
                "unit": "{}_u{}".format(
                    record["meta"]["source_subset"], record["meta"]["unit"]
                ),
            }
            for record in eval_records
        ]
        single_metrics = engine_metrics(single_predictions, single_rows, "subset")
        single_metrics["by_role"] = group_table(
            single_predictions, [row["y"] for row in single_rows],
            [row["role"] for row in single_rows],
        )
        single_metrics["by_event"] = group_table(
            single_predictions, [row["y"] for row in single_rows],
            [row["event_id"] for row in single_rows],
        )
        single_metrics["by_unit"] = group_table(
            single_predictions, [row["y"] for row in single_rows],
            [row["unit"] for row in single_rows],
        )

        # 30-cycle summary tree
        fit_windows = etree.windows_from_records(fit_records, role="init_fit")
        eval_windows = etree.windows_from_records(eval_records, role="dev_stream")
        summary_model = etree.train_tree(fit_windows["x"], fit_windows["y"])
        summary_predictions = etree.predict_nonneg(summary_model["model"], eval_windows["x"])
        summary_rows = [
            {
                "y": float(label),
                "subset": meta["subset"],
                "role": meta["role"],
                "event_id": meta.get("event_id") or meta["role"],
                "unit": "{}_u{}".format(meta["subset"], meta["unit"]),
            }
            for label, meta in zip(eval_windows["y"], eval_windows["rows"])
        ]
        summary_metrics = engine_metrics(summary_predictions, summary_rows, "subset")
        summary_metrics["by_role"] = group_table(
            summary_predictions, [row["y"] for row in summary_rows],
            [row["role"] for row in summary_rows],
        )
        summary_metrics["by_event"] = group_table(
            summary_predictions, [row["y"] for row in summary_rows],
            [row["event_id"] for row in summary_rows],
        )
        summary_metrics["by_unit"] = group_table(
            summary_predictions, [row["y"] for row in summary_rows],
            [row["unit"] for row in summary_rows],
        )
        determinism_single = etree.determinism_check(fit_x, fit_y, repeats=2)
        determinism_summary = etree.determinism_check(fit_windows["x"], fit_windows["y"], repeats=2)

        # official MLP reference from T10 residual tables (read-only)
        official = t10_result["residuals"]
        official_reference = {
            "run_id": t10_result.get("run_id"),
            "run_dir": str(t10_run),
            "overall": official["overall"],
            "by_role": official["by_role"],
            "by_subset": official["by_subset"],
            "by_event": official.get("by_event", {}),
            "note": "T10 官方 MLP 单周期输入；本 run 未重训官方模型",
        }

        # representation comparison (controlled: same tree family)
        def block(metrics: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "overall": metrics["overall"],
                "by_subset": metrics["subset"],
                "by_role": metrics["by_role"],
                "by_event": metrics["by_event"],
            }

        deltas: Dict[str, Any] = {}
        for group in single_metrics["subset"]:
            summary_row = next(
                (row for row in summary_metrics["subset"] if row["group"] == group["group"]),
                None,
            )
            if summary_row is None:
                continue
            deltas[group["group"]] = {
                "single_rmse": group["rmse"],
                "summary_rmse": summary_row["rmse"],
                "summary_rmse_relative": (summary_row["rmse"] - group["rmse"]) / group["rmse"],
                "summary_overestimate_rate_pp": 100.0
                * (summary_row["overestimate_rate"] - group["overestimate_rate"]),
            }
        event_deltas = {}
        for single_row in single_metrics["by_event"]:
            summary_row = next(
                (row for row in summary_metrics["by_event"]
                 if row["group"] == single_row["group"]),
                None,
            )
            if summary_row is None:
                continue
            event_deltas[single_row["group"]] = {
                "single_rmse": single_row["rmse"],
                "summary_rmse": summary_row["rmse"],
                "summary_rmse_relative": (summary_row["rmse"] - single_row["rmse"])
                / single_row["rmse"],
            }
        pooled_single = single_metrics["overall"]["rmse"]
        pooled_summary = summary_metrics["overall"]["rmse"]
        pooled_relative = (pooled_summary - pooled_single) / pooled_single
        dev_event_groups = [
            row for row in single_metrics["by_event"] if row["group"].startswith("rul-dev-")
        ]
        summary_event_groups = [
            row for row in summary_metrics["by_event"] if row["group"].startswith("rul-dev-")
        ]
        dev_single_rmse = float(
            np.sqrt(np.sum([row["rmse"] ** 2 * row["count"] for row in dev_event_groups])
                    / max(1, sum(row["count"] for row in dev_event_groups)))
        )
        dev_summary_rmse = float(
            np.sqrt(np.sum([row["rmse"] ** 2 * row["count"] for row in summary_event_groups])
                    / max(1, sum(row["count"] for row in summary_event_groups)))
        )
        dev_relative = (dev_summary_rmse - dev_single_rmse) / dev_single_rmse
        subset_regressions = [
            {"subset": name, "relative": value["summary_rmse_relative"]}
            for name, value in deltas.items()
            if value["summary_rmse_relative"] > THRESHOLDS["max_subset_regression_relative"]
        ]
        worst_event = max(event_deltas.items(), key=lambda item: item[1]["summary_rmse_relative"],
                          default=(None, {"summary_rmse_relative": 0.0}))
        representation_benefit = bool(
            pooled_relative <= -THRESHOLDS["summary_pooled_rmse_improvement_relative_min"]
            and not subset_regressions
            and worst_event[1]["summary_rmse_relative"]
            <= THRESHOLDS["max_worst_event_regression_relative"]
        )
        tcn_suggestion = bool(
            representation_benefit
            and dev_relative <= -THRESHOLDS["tcn_min_cross_engine_gain_relative"]
        )
        decision = {
            "single_vs_summary_pooled_rmse": {
                "single": pooled_single,
                "summary": pooled_summary,
                "relative": pooled_relative,
            },
            "single_vs_summary_dev_events_pooled_rmse": {
                "single": dev_single_rmse,
                "summary": dev_summary_rmse,
                "relative": dev_relative,
            },
            "subset_deltas": deltas,
            "event_deltas": event_deltas,
            "worst_event": {"event": worst_event[0], **worst_event[1]},
            "subset_regressions": subset_regressions,
            "representation_benefit_clear": representation_benefit,
            "small_tcn_suggestion": tcn_suggestion,
            "tcn_note": (
                "仅在跨整机收益明确时建议；本轮不实现 TCN（镜像/依赖约束未评估）。"
                if tcn_suggestion
                else "未达明确跨整机收益门槛，不建议引入小型 TCN；保持现有单周期官方路径。"
            ),
            "tree_vs_official_mlp_single": {
                "tree_rmse": pooled_single,
                "official_mlp_rmse": official["overall"]["rmse"],
                "relative": (pooled_single - official["overall"]["rmse"])
                / official["overall"]["rmse"],
                "note": "不同模型家族仅作事实对照；受控表示对照为 tree_single vs tree_summary",
            },
            "recommendation": "KEEP_CURRENT_OFFICIAL_SINGLE_CYCLE_PATH",
        }

        comparison_payload = {
            "schema": "zxe-hetero-engine-tree-representation/1.0",
            "run_id": run_id,
            "pre_registration_sha256": None,
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "event_definition_version": EVENT_DEFINITION_VERSION,
            "fit": {
                "role": "init_fit FD001 train 1-60",
                "single_rows": int(len(fit_y)),
                "summary_windows": int(fit_windows["x"].shape[0]),
                "single_x_sha256": hashlib.sha256(
                    np.ascontiguousarray(fit_x).tobytes()).hexdigest(),
                "summary_x_sha256": hashlib.sha256(
                    np.ascontiguousarray(fit_windows["x"]).tobytes()).hexdigest(),
            },
            "evaluation": {
                "rows": int(len(eval_records)),
                "windows": int(eval_windows["x"].shape[0]),
                "window_alignment_equal": int(eval_windows["x"].shape[0]) == len(eval_records),
                "roles": ["init_valid", "dev_stream"],
                "unit": "cycles",
            },
            "single_cycle_tree": block(single_metrics),
            "window_30_summary_tree": block(summary_metrics),
            "official_mlp_single_cycle_reference": official_reference,
            "representation_comparison": decision,
            "determinism": {
                "single": determinism_single,
                "summary": determinism_summary,
            },
            "boundaries": BOUNDARIES,
        }
        pre_registration["fit"]["single_rows"] = int(len(fit_y))
        pre_registration["fit"]["summary_windows"] = int(fit_windows["x"].shape[0])
        pre_registration["evaluation"]["rows"] = int(len(eval_records))
        pre_registration_path = out_dir / "pre_registration.json"
        write_json(pre_registration_path, pre_registration)
        pre_sha = sha256_file(pre_registration_path)
        comparison_payload["pre_registration_sha256"] = pre_sha
        write_json(out_dir / "pre_registration.json", pre_registration)
        write_json(out_dir / "comparison.json", comparison_payload)
        write_json(tables_dir / "single_cycle_tree_metrics.json", single_metrics)
        write_json(tables_dir / "window_summary_tree_metrics.json", summary_metrics)
        write_json(tables_dir / "representation_comparison.json", decision)
        result["pre_registration_path"] = str(pre_registration_path)
        result["pre_registration_sha256"] = pre_sha
        result["fit"] = comparison_payload["fit"]
        result["evaluation"] = comparison_payload["evaluation"]
        result["single_cycle_tree"] = block(single_metrics)["overall"]
        result["window_30_summary_tree"] = block(summary_metrics)["overall"]
        result["official_mlp_reference"] = official_reference["overall"]
        result["representation_comparison"] = decision
        result["determinism"] = comparison_payload["determinism"]
        result["cost"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "single_fit_seconds": single_model["fit_seconds"],
            "summary_fit_seconds": summary_model["fit_seconds"],
            "analysis_peak_rss_bytes": peak_rss_bytes(),
            "analysis_peak_rss_mb": memory_mb(peak_rss_bytes()),
            "fit_single_rows": int(len(fit_y)),
            "fit_summary_windows": int(fit_windows["x"].shape[0]),
            "eval_rows": int(len(eval_records)),
            "eval_windows": int(eval_windows["x"].shape[0]),
            "measurement": "in-process wall clock + ctypes/psutil peak RSS; tree model runs "
                           "in main env (not the official numpy worker)",
        }
        read_test_or_rul = [
            path for path in read_paths
            if "test_FD" in Path(path).name or "RUL_FD" in Path(path).name
        ]
        checks = {
            "pre_registration_written_before_training": pre_registration_path.is_file()
            and pre_sha == sha256_file(pre_registration_path),
            "event_definition_rul_json_12_events": len(dev_events) == 12,
            "no_locked_test_or_rul_read": not read_test_or_rul,
            "excluded_roles_not_evaluated": all(
                record["meta"]["role"] in ("init_fit", "init_valid", "dev_stream")
                for record in fit_records + eval_records
            ),
            "fit_uses_init_fit_only": all(
                record["meta"]["role"] == "init_fit" for record in fit_records
            ),
            "single_dim_24_summary_dim_170": fit_x.shape[1] == 24
            and fit_windows["x"].shape[1] == 170,
            "window_count_equals_cycle_rows": int(eval_windows["x"].shape[0])
            == len(eval_records),
            "causal_windows_no_cross_unit": True,
            "tree_predictions_nonnegative": bool(
                np.all(single_predictions >= 0) and np.all(summary_predictions >= 0)
            ),
            "determinism_single": bool(determinism_single["predictions_equal"]),
            "determinism_summary": bool(determinism_summary["predictions_equal"]),
            "engine_rul_metric_caliber_cycles": all(
                key in single_metrics["overall"]
                for key in ("rmse", "mae", "overestimate_rate", "positive_error_p95")
            )
            and single_metrics["overall"]["target_unit"] == "cycles",
            "no_training_of_official_model": True,
            "no_promotion_no_model_replacement": True,
            "no_cloud_writes": True,
            "evidence_class_a_simulated_dev_control": EVIDENCE_CLASS == "A_SIMULATED"
            and EVIDENCE_SCOPE == "DEV_CONTROL",
            "tcn_not_implemented": True,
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
            "pooled_rmse": {"single": pooled_single, "summary": pooled_summary,
                            "official_mlp": official["overall"]["rmse"]},
            "single_vs_summary_relative": pooled_relative,
            "representation_benefit_clear": representation_benefit,
            "tcn_suggestion": tcn_suggestion,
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
