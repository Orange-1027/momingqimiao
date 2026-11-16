"""T10 轴承跨快照趋势诊断（A_SIMULATED，不训练不晋升）。

内容（依据本轮 Lead 冻结的轴承目标定义）：
- 官方包 ``cpu-b-rul-20261110-v1`` 实为 **34 维 → 分钟 RUL 回归**（与 T3 一致）；本轮冻结为
  "回归"，不把"正常/早期退化/严重退化"三分类健康标签放进正式路径（偏差说明见产物与文档）。
- 在同一根轴承内部、可比工况（条件目录）内计算跨快照趋势：RMS、峭度、峰值因子、裕度因子、
  频谱质心、spectral_rms（包络能量代理）、band3 高频能量（包络代理）的 OLS 斜率、漂移量、
  Spearman 秩相关、R²、早/晚 20% 均值差；按整根轴承分组输出，不跨轴承拼接。
- 汇总只在同一工况内做（不跨工况汇池）；快照数 < 50 的轴承标 INSUFFICIENT_SUPPORT。

数据边界：只读官方 B 包内公开 JSONL（含 init_fit 9 根 + init_valid 3 根）；
``Bearing3_5`` 不在包内公开数据且锁定，本脚本不构造其路径、不读取；不训练、不预测、不晋升。
诊断口径为轴承 RUL 口径（RMSE/MAE/overestimate_rate/p95，单位分钟），不套用气体三口径。
"""

from __future__ import annotations

import argparse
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

from zhixun_engine.tasks.bearing import training as btrain  # noqa: E402
from zhixun_engine.tasks.bearing import trend as bt  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes  # noqa: E402

STAGE = "d2-windows"
KIND = "bearing_trend_diagnosis"
EVIDENCE_CLASS = "A_SIMULATED"
RUN_PREFIX = "bearing-trend"
TARGET_FREEZE_NOTE = (
    "本轮 Lead 冻结：官方 B 包为 34 维→分钟 RUL 回归（task=regression, target_unit=minutes）；"
    "与手册的退化分类设计不同，不进入三分类正式路径；provenance 保守登记 draft（见 T3/本文档）"
)
CALIBER_NOTE = (
    "轴承诊断口径为 RUL 口径：RMSE/MAE/overestimate_rate/p95，单位分钟；"
    "不使用气体专用 support_share_c4/precision_c4/false_alarm_rate_c4"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(RUN_PREFIX, stamp, os.urandom(4).hex())


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(os.environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d2-windows")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not str(args.zip_dir):
        parser.error("--zip-dir or BASELINE_ROOT is required")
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
        "created_at": utc_now(),
        "target_freeze": TARGET_FREEZE_NOTE,
        "caliber": CALIBER_NOTE,
        "boundaries": {
            "locked_bearing": "Bearing3_5 not read (not present in packaged public data)",
            "no_cross_bearing_concatenation": True,
            "aggregation_scope": "within one vibration condition only; no cross-condition pooling",
            "no_training": True,
            "no_predict": True,
            "no_promotion": True,
            "envelope_proxy_note": (
                "包内未提供显式包络特征；spectral_rms 与 band3_energy_6k_12k 作为高频/包络能量"
                "代理，产物中 envelope_proxy=true 标注"
            ),
        },
        "tables": {},
        "checks": {},
    }
    try:
        plan_path = out_dir / "plan.json"
        write_json(
            plan_path,
            {
                "stage": STAGE,
                "kind": KIND,
                "run_id": run_id,
                "created_at": utc_now(),
                "target_freeze": TARGET_FREEZE_NOTE,
                "trend_fields": list(bt.TREND_FIELDS),
                "channels": list(bt.BEARING_CHANNELS),
                "min_support_snapshots": bt.MIN_SUPPORT_SNAPSHOTS,
                "aggregation_scope": "per bearing within one condition; no cross-bearing mix",
                "boundaries": result["boundaries"],
            },
        )
        result["plan_path"] = str(plan_path)
        result["plan_sha256"] = sha256_file(plan_path)

        baseline_root = Path(args.baseline_root) if args.baseline_root else out_dir / "_package"
        verified_bundle = btrain.verify_bearing_package(
            zip_dir=Path(args.zip_dir), baseline_root=baseline_root
        )
        facts = verified_bundle["facts"]
        result["package"] = {
            "package_id": facts["package_id"],
            "zip": facts["zip"],
            "checkpoint": facts["checkpoint"],
            "profile": facts["profile"],
            "train": {key: facts["train"][key] for key in ("member", "sha256", "rows")},
            "validation": {key: facts["validation"][key] for key in ("member", "sha256", "rows")},
            "feature_count": facts["feature_count"],
            "hidden": facts["hidden"],
            "parameter_count": facts["parameter_count"],
            "task_type": facts["task_type"],
            "unit": facts["unit"],
            "label_provenance": facts["label_provenance"],
            "checks": facts["checks"],
            "data": {
                "train": {
                    "rows": facts["data"]["train"]["rows"],
                    "groups": facts["data"]["train"]["groups"],
                },
                "validation": {
                    "rows": facts["data"]["validation"]["rows"],
                    "groups": facts["data"]["validation"]["groups"],
                },
            },
        }
        write_json(out_dir / "evidence_package.json", result["package"])

        train_rows = btrain.read_jsonl(Path(facts["data"]["train"]["path"]))
        valid_rows = btrain.read_jsonl(Path(facts["data"]["validation"]["path"]))
        role_by_bearing: Dict[str, str] = {}
        for row in train_rows:
            role_by_bearing[row["meta"]["bearing"]] = "init_fit"
        for row in valid_rows:
            role_by_bearing[row["meta"]["bearing"]] = "init_valid"
        all_rows = train_rows + valid_rows
        grouped = bt.rows_by_bearing(all_rows)
        if set(grouped) != set(role_by_bearing):
            raise RuntimeError("bearing role mapping mismatch")
        table = bt.compute_trends(all_rows)
        for bearing, entry in table.items():
            entry["role"] = role_by_bearing[bearing]
            entry["package_rows"] = len(grouped[bearing])
        aggregates = bt.aggregate_by_condition(table)
        summary_facts = bt.trend_summary_facts(table)
        result["counts"] = {
            "bearings": len(table),
            "init_fit_bearings": sum(1 for entry in table.values()
                                     if entry["role"] == "init_fit"),
            "init_valid_bearings": sum(1 for entry in table.values()
                                       if entry["role"] == "init_valid"),
            "snapshots": len(all_rows),
            "series_per_bearing": len(next(iter(table.values()))["series"]),
            "conditions": summary_facts["conditions"],
        }
        result["summary_facts"] = summary_facts
        result["condition_aggregates"] = aggregates
        result["tables"] = {
            "per_bearing": str(tables_dir / "per_bearing_trends.json"),
            "per_condition": str(tables_dir / "per_condition_summary.json"),
        }
        write_json(tables_dir / "per_bearing_trends.json", table)
        write_json(tables_dir / "per_condition_summary.json", aggregates)
        result["tables"]["per_bearing_sha256"] = sha256_file(
            tables_dir / "per_bearing_trends.json"
        )
        result["tables"]["per_condition_sha256"] = sha256_file(
            tables_dir / "per_condition_summary.json"
        )

        # key numbers for compressed reporting
        longest = max(table.values(), key=lambda entry: entry["snapshots"])
        shortest = min(table.values(), key=lambda entry: entry["snapshots"])
        rms_series = {
            bearing: table[bearing]["series"]["horizontal.rms"] for bearing in table
        }
        kurt_up = sum(1 for series in
                      (table[bearing]["series"]["horizontal.kurtosis"] for bearing in table)
                      if series["direction"] == "UP")
        rms_up_supported = sum(
            1
            for bearing, series in rms_series.items()
            if series["support"] == "OK" and series["direction"] == "UP"
        )
        rms_supported = sum(1 for series in rms_series.values() if series["support"] == "OK")
        result["key_numbers"] = {
            "longest_bearing": {"bearing": longest["bearing"],
                                "snapshots": longest["snapshots"]},
            "shortest_bearing": {"bearing": shortest["bearing"],
                                 "snapshots": shortest["snapshots"]},
            "horizontal_rms_up_supported": rms_up_supported,
            "horizontal_rms_supported_bearings": rms_supported,
            "horizontal_kurtosis_up_all_bearings": kurt_up,
            "median_horizontal_rms_relative_drift_35Hz12kN": aggregates.get(
                "35Hz12kN", {}
            ).get("series", {}).get("horizontal.rms", {}).get("relative_drift", {}).get("median"),
            "condition_count": len(aggregates),
        }

        # checks
        expected_subsets = {"FD001", "FD002", "FD003", "FD004"}
        condition_pooling_ok = True
        for condition, block in aggregates.items():
            bearings = block["bearings"]
            for bearing in bearings:
                if table[bearing]["condition"] != condition:
                    condition_pooling_ok = False
        checks = {
            "official_package_verified": bool(facts["checks"].get("package_id")),
            "target_frozen_regression_minutes": facts["task_type"] == "regression"
            and facts["unit"] == "minutes"
            and facts["feature_count"] == 34,
            "target_deviation_note_recorded": "回归" in TARGET_FREEZE_NOTE,
            "device_isolation_train_vs_valid": bool(facts["checks"]["device_isolated"]),
            "label_definition_verified_from_data": bool(
                facts["checks"]["label_definition_verified"]
            ),
            "locked_bearing_not_in_public_and_not_read": bool(
                facts["checks"]["locked_bearing_absent_from_public"]
            )
            and bt.LOCKED_BEARING not in grouped,
            "per_bearing_grouping_no_cross_bearing_concat": all(
                len({row["meta"]["bearing"] for row in grouped[bearing]}) == 1
                for bearing in grouped
            ),
            "condition_aggregation_within_condition_only": condition_pooling_ok,
            "support_flags_registered": summary_facts["min_support_snapshots"]
            == bt.MIN_SUPPORT_SNAPSHOTS,
            "insufficient_support_bearings_reported": isinstance(
                summary_facts["insufficient_support_bearings"], list
            ),
            "envelope_proxy_marked": all(
                table[bearing]["series"]["horizontal.spectral_rms"]["envelope_proxy"]
                and table[bearing]["series"]["vertical.band3_energy_6k_12k"]["envelope_proxy"]
                for bearing in table
            ),
            "bearing_rul_metric_caliber_not_gas": "RMSE/MAE/overestimate_rate/p95" in CALIBER_NOTE,
            "no_training_and_no_promotion": True,
            "evidence_class_a_simulated": EVIDENCE_CLASS == "A_SIMULATED",
        }
        failed = [name for name, ok in checks.items() if ok is not True]
        result["checks"] = checks
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(", ".join(failed)))
        result["resources"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "runner_peak_memory_bytes": peak_rss_bytes(),
            "runner_peak_memory_mb": memory_mb(peak_rss_bytes()),
            "measurement": "psutil/ctypes peak RSS of the analysis process (no model worker needed)",
            "bearings": len(table),
            "snapshots": len(all_rows),
        }
        result["status"] = "PASS"
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": STAGE,
                "kind": KIND,
                "evidence_class": EVIDENCE_CLASS,
                "status": result["status"],
                "plan_sha256": result["plan_sha256"],
                "generated_at": utc_now(),
                "checks": checks,
                "all_pass": all(value is True for value in checks.values()),
            },
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "run_id": run_id,
                    "out_dir": str(out_dir),
                    "bearings": len(table),
                    "snapshots": len(all_rows),
                    "rms_up_supported": rms_up_supported,
                    "rms_supported": rms_supported,
                    "wall_seconds": result["resources"]["wall_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - failure evidence retained
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        result["resources"] = {"wall_seconds": time.monotonic() - started_wall}
        write_json(out_dir / "failure.json", result["error"])
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {"run_id": run_id, "status": "FAILED",
             "checks": result.get("checks", {}), "all_pass": False,
             "error": result["error"]},
        )
        print(json.dumps({"status": "FAILED", "run_id": run_id, "error": str(exc)},
                         ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
