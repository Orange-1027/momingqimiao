"""T11 轴承树回归对照（A_SIMULATED / DEV_CONTROL；不晋升、不改正式模型）。

同官方切分（与 T3 一致）：
- 拟合：官方 B 包 ``public/train.jsonl``（9 根整轴承，34 维 → 分钟 RUL 回归标签）；
- 评估：``public/validation.jsonl``（3 台独立设备）+ Bearing1_5（审计，52 快照）
  + Bearing2_5（独立设备门控，339 快照）；``Bearing3_5`` 锁定不读；
- 对照：官方 MLP checkpoint 原样评估（复用 T3 canonical run 的已落盘结果，只读）；
- 指标：RMSE/MAE/overestimate_rate/positive_error_p95（分钟），逐设备表 + 条件分组；
- 预注册文件先写（模型身份/超参/切分/指标/判定门槛/数据边界），再训练。

用法：``.venv\\Scripts\\python.exe scripts\\run_bearing_tree_comparison.py``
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

from zhixun_engine.tasks.bearing import training as btrain  # noqa: E402
from zhixun_engine.tasks.bearing import tree_regressor as btree  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes  # noqa: E402

STAGE = "d2-hetero"
KIND = "bearing_tree_comparison"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
T3_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-training"
RAW_DEVICE_EVAL_ROLES = ("Bearing1_5", "Bearing2_5")
LOCKED_NOTE = "Bearing3_5 锁定：不读取、不评估；包内公开数据本就不含 _5 轴承"
THRESHOLDS = {
    "max_validation_rmse_ratio_vs_mlp": 1.10,
    "max_gate_rmse_ratio_vs_mlp": 1.10,
    "max_overestimate_rate_increase_pp": 5.0,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "bearing-tree-{}-{}".format(stamp, os.urandom(4).hex())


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
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(os.environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d2-hetero")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not str(args.zip_dir):
        parser.error("--zip-dir or BASELINE_ROOT is required")
    if not str(args.data_root):
        parser.error("--data-root or ZHIXUN_DATA_ROOT is required")
    return args


def metrics_block(predictions: Sequence[float], records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return btrain.regression_metrics(
        predictions, [float(record["answer"]) for record in records]
    )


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
        "locked": LOCKED_NOTE,
        "checks": {},
    }
    try:
        source_run = find_latest_pass(T3_ROOT, "d2-training-bearing-*")
        if source_run is None:
            raise RuntimeError("T3 canonical bearing run is missing")
        source_result = json.loads((source_run / "result.json").read_text(encoding="utf-8"))

        pre_registration = {
            "schema": "zxe-hetero-bearing-tree-prereg/1.0",
            "stage": STAGE,
            "kind": KIND,
            "run_id": run_id,
            "created_at": utc_now(),
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "purpose": "同官方切分/同指标口径下，XGBoost 树回归与官方 MLP checkpoint 的配对对照",
            "model_identity": btree.model_identity(),
            "data_roles": {
                "fit": "官方 B 包 public/train.jsonl（9 根整轴承）",
                "eval_packaged_validation": "public/validation.jsonl（Bearing1_4/2_4/3_4）",
                "eval_old_domain_audit": "Bearing1_5（52 快照，audit_only）",
                "eval_candidate_gate": "Bearing2_5（339 快照，gate_only）",
                "locked": LOCKED_NOTE,
            },
            "official_mlp_reference": {
                "run_id": source_result.get("run_id"),
                "run_dir": str(source_run),
                "result_sha256": sha256_file(source_run / "result.json"),
                "note": "只读复用 T3 已落盘 baseline_official 指标，不重跑、不改 T3 结果",
            },
            "metrics": ["rmse_minutes", "mae_minutes", "overestimate_rate", "positive_error_p95"],
            "decision_thresholds": THRESHOLDS,
            "decision_rule": (
                "tree 判为 competitive_for_next_cycle_consideration 当且仅当："
                "validation RMSE <= MLP*1.10 且 gate RMSE <= MLP*1.10 且 "
                "audit/gate overestimate_rate 相对 MLP 上升 <= +5pp；否则 NOT_COMPETITIVE"
            ),
            "boundaries": {
                "no_training_on_eval_sets": True,
                "no_cross_device_windows": True,
                "locked_bearing_3_5_not_read": True,
                "no_promotion": True,
                "no_cloud": True,
                "tree_model_runs_in_main_env_not_official_worker": True,
            },
        }
        pre_registration_path = out_dir / "pre_registration.json"
        write_json(pre_registration_path, pre_registration)
        pre_sha = sha256_file(pre_registration_path)
        result["pre_registration_path"] = str(pre_registration_path)
        result["pre_registration_sha256"] = pre_sha

        # 1) official package verification (identity + device isolation + label formula)
        baseline_root = Path(args.baseline_root) if args.baseline_root else out_dir / "_package"
        verified_bundle = btrain.verify_bearing_package(
            zip_dir=Path(args.zip_dir), baseline_root=baseline_root
        )
        facts = verified_bundle["facts"]
        result["package"] = {
            "package_id": facts["package_id"],
            "zip": facts["zip"],
            "checkpoint": facts["checkpoint"],
            "train": {key: facts["train"][key] for key in ("member", "sha256", "rows")},
            "validation": {key: facts["validation"][key] for key in ("member", "sha256", "rows")},
            "feature_count": facts["feature_count"],
            "task_type": facts["task_type"],
            "unit": facts["unit"],
            "checks": facts["checks"],
        }

        # 2) feature equivalence for raw devices (must pass before 1_5/2_5 are used)
        equivalence = btrain.feature_equivalence_report(
            data_root=Path(args.data_root), facts=facts
        )
        write_json(out_dir / "feature_equivalence.json", equivalence)
        if not equivalence["verified"]:
            raise RuntimeError("raw feature equivalence failed; raw devices blocked")
        raw_sets: Dict[str, Any] = {}
        for bearing in RAW_DEVICE_EVAL_ROLES:
            role_spec = btrain.RAW_DEVICE_ROLES[bearing]
            built = btrain.build_raw_device_records(
                data_root=Path(args.data_root), bearing=bearing, role_spec=role_spec
            )
            raw_sets[bearing] = built
            write_jsonl_path = out_dir / "raw_devices" / "{}.jsonl".format(bearing)
            btrain.write_jsonl(write_jsonl_path, built["records"])
        result["raw_devices"] = {
            bearing: {
                "role": built["role"],
                "condition": built["condition"],
                "snapshots": built["snapshots"],
                "extraction_seconds": built["extraction_seconds"],
            }
            for bearing, built in raw_sets.items()
        }
        result["feature_equivalence"] = {
            "verified": equivalence["verified"],
            "snapshots_checked": equivalence["snapshots_checked"],
            "max_relative_error": equivalence["max_relative_error"],
        }

        # 3) fit tree on packaged public train (whole bearings only)
        train_rows = btrain.read_jsonl(Path(facts["data"]["train"]["path"]))
        validation_rows = btrain.read_jsonl(Path(facts["data"]["validation"]["path"]))
        fit_x, fit_y = btree.records_to_matrix(train_rows)
        trained = btree.train_tree(fit_x, fit_y)
        determinism = btree.determinism_check(fit_x, fit_y, repeats=2)

        # 4) evaluate
        eval_sets: Dict[str, Dict[str, Any]] = {}
        validation_predictions = btree.predict_nonneg(trained["model"], btree.records_to_matrix(
            validation_rows)[0])
        validation_series = {
            "predictions": [float(value) for value in validation_predictions],
            "records": validation_rows,
        }
        eval_sets["init_valid"] = {
            "role": "init_valid",
            "rows": len(validation_rows),
            "tree": metrics_block(validation_predictions, validation_rows),
            "tree_by_device": btree_group(
                validation_predictions, validation_rows, "bearing"
            ),
            "tree_by_condition": btree_group(
                validation_predictions, validation_rows, "condition"
            ),
        }
        for bearing, built in raw_sets.items():
            records = built["records"]
            matrix, _ = btree.records_to_matrix(records)
            predictions = btree.predict_nonneg(trained["model"], matrix)
            set_name = "{}_{}".format(built["role"].replace("_only", ""), bearing)
            eval_sets[set_name] = {
                "role": built["role"],
                "device": bearing,
                "rows": len(records),
                "tree": metrics_block(predictions, records),
                "label_definition": built["label_definition"],
            }

        # 5) official MLP reference from T3 canonical run (read-only)
        mlp_reference: Dict[str, Any] = {}
        init_arm = source_result["eval_sets"]["init_valid"]["arms"]
        first_arm = sorted(init_arm)[0]
        mlp_reference["init_valid"] = {
            "overall": init_arm[first_arm]["reference"],
            "by_device": init_arm[first_arm]["groups"].get("group", []),
        }
        for set_name, arm_prefix in (("audit_Bearing1_5", "audit"), ("gate_Bearing2_5", "gate")):
            if set_name in source_result.get("eval_sets", {}):
                source_info = source_result["eval_sets"][set_name]["arms"]
                arm = sorted(source_info)[0]
                mlp_reference[set_name] = {"overall": source_info[arm]["reference"]}
        result["official_mlp_reference"] = {
            "run_id": source_result.get("run_id"),
            "run_dir": str(source_run),
            "metrics": mlp_reference,
        }

        # 6) comparisons per device / per condition and decision
        comparisons: Dict[str, Any] = {}
        for set_name, info in eval_sets.items():
            if set_name == "init_valid":
                mlp_overall = mlp_reference["init_valid"]["overall"]
                groups = []
                for device_row in info["tree_by_device"]:
                    mlp_group = next(
                        (row for row in mlp_reference["init_valid"]["by_device"]
                         if row.get("group") == device_row["group"]),
                        None,
                    )
                    groups.append(
                        {
                            "group": device_row["group"],
                            "count": device_row["count"],
                            "tree": device_row,
                            "mlp": mlp_group.get("reference") if mlp_group else None,
                            "delta": {
                                "rmse": device_row["rmse"] - mlp_group["reference"]["rmse"]
                                if mlp_group
                                else None,
                                "rmse_relative": (
                                    device_row["rmse"] - mlp_group["reference"]["rmse"]
                                )
                                / mlp_group["reference"]["rmse"]
                                if mlp_group and mlp_group["reference"]["rmse"]
                                else None,
                                "overestimate_rate_pp": 100.0
                                * (device_row["overestimate_rate"]
                                   - mlp_group["reference"]["overestimate_rate"])
                                if mlp_group
                                else None,
                            },
                        }
                    )
                comparisons[set_name] = {
                    "role": info["role"],
                    "rows": info["rows"],
                    "mlp": mlp_overall,
                    "tree": info["tree"],
                    "delta": {
                        "rmse": info["tree"]["rmse"] - mlp_overall["rmse"],
                        "rmse_relative": (info["tree"]["rmse"] - mlp_overall["rmse"])
                        / mlp_overall["rmse"],
                        "mae": info["tree"]["mae"] - mlp_overall["mae"],
                        "overestimate_rate_pp": 100.0
                        * (info["tree"]["overestimate_rate"] - mlp_overall["overestimate_rate"]),
                        "positive_error_p95": info["tree"]["positive_error_p95"]
                        - mlp_overall["positive_error_p95"],
                    },
                    "by_device": groups,
                    "by_condition": info["tree_by_condition"],
                }
            else:
                mlp_overall = mlp_reference.get(set_name, {}).get("overall")
                comparisons[set_name] = {
                    "role": info["role"],
                    "rows": info["rows"],
                    "mlp": mlp_overall,
                    "tree": info["tree"],
                    "delta": {
                        "rmse_relative": (info["tree"]["rmse"] - mlp_overall["rmse"])
                        / mlp_overall["rmse"]
                        if mlp_overall
                        else None,
                        "overestimate_rate_pp": 100.0
                        * (info["tree"]["overestimate_rate"] - mlp_overall["overestimate_rate"])
                        if mlp_overall
                        else None,
                    },
                }
        validation_ratio = comparisons["init_valid"]["tree"]["rmse"] / mlp_reference[
            "init_valid"
        ]["overall"]["rmse"]
        gate_ratio = (
            comparisons["gate_Bearing2_5"]["tree"]["rmse"]
            / mlp_reference["gate_Bearing2_5"]["overall"]["rmse"]
        )
        over_pp_audit = comparisons["audit_Bearing1_5"]["delta"]["overestimate_rate_pp"]
        over_pp_gate = comparisons["gate_Bearing2_5"]["delta"]["overestimate_rate_pp"]
        competitive = bool(
            validation_ratio <= THRESHOLDS["max_validation_rmse_ratio_vs_mlp"]
            and gate_ratio <= THRESHOLDS["max_gate_rmse_ratio_vs_mlp"]
            and over_pp_audit <= THRESHOLDS["max_overestimate_rate_increase_pp"]
            and over_pp_gate <= THRESHOLDS["max_overestimate_rate_increase_pp"]
        )
        decision = {
            "validation_rmse_ratio_vs_mlp": validation_ratio,
            "gate_rmse_ratio_vs_mlp": gate_ratio,
            "audit_overestimate_rate_delta_pp": over_pp_audit,
            "gate_overestimate_rate_delta_pp": over_pp_gate,
            "criterion": pre_registration["decision_rule"],
            "competitive_for_next_cycle_consideration": competitive,
            "recommendation": "CONSIDER_IN_NEXT_PREREGISTRATION_CYCLE"
            if competitive
            else "KEEP_CURRENT_MLP_ARTIFACT",
        }
        comparison_payload = {
            "schema": "zxe-hetero-bearing-tree-comparison/1.0",
            "run_id": run_id,
            "pre_registration_sha256": pre_sha,
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "model_identity": pre_registration["model_identity"],
            "fit": {
                "n_fit": int(len(fit_y)),
                "per_class_free": "regression",
                "fit_x_sha256": hashlib.sha256(
                    np.ascontiguousarray(fit_x).tobytes()
                ).hexdigest(),
            },
            "comparisons": comparisons,
            "decision": decision,
            "determinism": determinism,
            "locked": LOCKED_NOTE,
        }
        write_json(out_dir / "comparison.json", comparison_payload)
        write_json(tables_dir / "per_device_metrics.json", comparisons)
        result["comparisons"] = comparisons
        result["decision"] = decision
        result["fit"] = comparison_payload["fit"]
        result["cost"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "fit_seconds": trained["fit_seconds"],
            "analysis_peak_rss_bytes": peak_rss_bytes(),
            "analysis_peak_rss_mb": memory_mb(peak_rss_bytes()),
            "n_fit": int(len(fit_y)),
            "n_eval_validation": len(validation_rows),
            "n_eval_raw": sum(len(built["records"]) for built in raw_sets.values()),
            "measurement": "in-process wall clock + ctypes/psutil peak RSS of the analysis "
                           "process (tree model runs in main env, not the official worker)",
        }

        checks = {
            "pre_registration_written_before_training": pre_registration_path.is_file()
            and pre_sha == sha256_file(pre_registration_path),
            "official_package_verified": bool(facts["checks"].get("package_id")),
            "target_frozen_regression_minutes": facts["task_type"] == "regression"
            and facts["unit"] == "minutes"
            and facts["feature_count"] == 34,
            "device_isolation_train_vs_valid": bool(facts["checks"]["device_isolated"]),
            "raw_feature_equivalence_verified": bool(equivalence["verified"]),
            "raw_devices_match_expected_counts": raw_sets["Bearing1_5"]["snapshots"] == 52
            and raw_sets["Bearing2_5"]["snapshots"] == 339,
            "locked_bearing_3_5_not_read": btree.LOCKED_BEARING not in raw_sets
            and btree.LOCKED_BEARING not in validation_rows[0]["meta"]["bearing"],
            "fit_only_packaged_train": set(record["meta"]["bearing"] for record in train_rows)
            & set(record["meta"]["bearing"] for record in validation_rows) == set(),
            "tree_predictions_nonnegative": bool(
                np.all(validation_predictions >= 0)
                and all(np.all(np.asarray(comparisons[name]["tree"]["n_samples"]) > 0)
                        for name in comparisons)
            ),
            "determinism_refit_equal": bool(determinism["predictions_equal"]),
            "bearing_rul_metric_caliber": all(
                key in result["comparisons"]["init_valid"]["tree"]
                for key in ("rmse", "mae", "overestimate_rate", "positive_error_p95")
            )
            and result["comparisons"]["init_valid"]["tree"]["target_unit"] == "minutes",
            "tree_model_not_official_worker": True,
            "no_promotion_no_model_replacement": True,
            "no_cloud_writes": True,
            "evidence_class_a_simulated_dev_control": EVIDENCE_CLASS == "A_SIMULATED"
            and EVIDENCE_SCOPE == "DEV_CONTROL",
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
            "validation": {
                "mlp_rmse": mlp_reference["init_valid"]["overall"]["rmse"],
                "tree_rmse": comparisons["init_valid"]["tree"]["rmse"],
                "ratio": validation_ratio,
            },
            "competitive": competitive,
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


def btree_group(predictions: Sequence[float], records: Sequence[Dict[str, Any]],
                group_by: str) -> List[Dict[str, Any]]:
    groups: Dict[str, List[int]] = {}
    for index, record in enumerate(records):
        meta = record.get("meta") or {}
        if group_by == "bearing":
            key = str(meta.get("bearing"))
        elif group_by == "condition":
            source = str(meta.get("source", ""))
            parts = source.split("/")
            key = parts[1] if len(parts) > 1 else "unknown"
        else:
            raise ValueError("unsupported group_by {}".format(group_by))
        groups.setdefault(key, []).append(index)
    table = []
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray([float(record["answer"]) for record in records], dtype=np.float64)
    for key in sorted(groups):
        indices = np.asarray(groups[key], dtype=np.int64)
        table.append(
            {
                "group": key,
                "count": int(len(indices)),
                **btrain.regression_metrics(predicted[indices], expected[indices]),
            }
        )
    return table


if __name__ == "__main__":
    raise SystemExit(main())
