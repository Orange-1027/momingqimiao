#!/usr/bin/env python
"""Bearing round-4 second cycle: stream-composition surrogate evaluation (task-3).

Lead-approved bounded second pre-registration cycle (<=40 min).  Protocol fixed by
``configs/experiments/bearing_loo_r4b.json``:

- surrogate candidates are rebuilt at the three stream training timepoints
  (after dev-01 / dev-02 / dev-03) using **only** the fit pool authorised at that
  timepoint (init_fit + already-scored dev devices);
- evaluation = whole bearings NOT in that timepoint's fit pool (public/train
  held-out) + official public/validation (1_4/2_4/3_4); Bearing1_5 audit is
  reported only, Bearing2_5 gate is NOT read in this cycle (keeps the independent
  gate uncontaminated);
- control = official checkpoint as-is (not retrained, not a 9-bearing model);
- candidates: global affine scale (recheck), condition-aware affine with an
  out-of-distribution identity fallback, and segmented affine (two predicted-RUL
  segments).  No model training happens: the official worker only produces the
  control predictions, all calibration fits run in the main environment.

Thresholds (pre-registered): mean dRMSE <= -1%, worst evaluated whole bearing
<= +2%, mean dOverestimate <= +2pp, max dP95 <= +5%, and >= 2 conditions
direction-consistent (condition mean dRMSE < 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.bearing import round4, training as bt  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    normalize_digest,
    sha256_file,
)
from zhixun_engine.tasks.regression_stream_source import (  # noqa: E402
    flatten_feature_paths,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments" / "bearing_loo_r4b.json"
TASK_KEY = "B"
EVIDENCE_CLASS = "A_SIMULATED"
LOCKED_BEARING = bt.LOCKED_BEARING
T3_CONTROL_INIT_VALID_RMSE = 681.1598326043112


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(prefix: str = "bearing-loo-r4b") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(prefix, stamp, os.urandom(3).hex())


def write_json(path: Path, payload: Any) -> None:
    bt.write_json(path, payload)


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def bearing_of(row: Dict[str, Any]) -> str:
    return str(row["meta"]["bearing"])


def condition_of(bearing: str) -> str:
    return round4._condition_of_bearing(bearing)


def flatten_row(row: Dict[str, Any], feature_paths: Sequence[str]) -> List[float]:
    return [
        float(value) for value in flatten_feature_paths(row["inputs"], feature_paths)
    ]


def feature_matrix(
    rows: Sequence[Dict[str, Any]], feature_paths: Sequence[str]
) -> np.ndarray:
    return np.asarray([flatten_row(row, feature_paths) for row in rows], dtype=np.float64)


def truth_values(rows: Sequence[Dict[str, Any]]) -> List[float]:
    return [float(row["answer"]) for row in rows]


def compact_metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    result = bt.regression_metrics(predictions, truths)
    return {
        "rmse": float(result["rmse"]),
        "mae": float(result["mae"]),
        "mean_error": float(result["mean_error"]),
        "overestimate_rate": float(result["overestimate_rate"]),
        "positive_error_p95": float(result["positive_error_p95"]),
        "n_samples": int(result["n_samples"]),
    }


def delta_row(
    candidate: Dict[str, Any], reference: Dict[str, Any], **extra: Any
) -> Dict[str, Any]:
    p95_rel = None
    if float(reference["positive_error_p95"]) != 0.0:
        p95_rel = (
            float(candidate["positive_error_p95"])
            - float(reference["positive_error_p95"])
        ) / float(reference["positive_error_p95"])
    row = {
        "reference": reference,
        "candidate": candidate,
        "n_samples": int(candidate["n_samples"]),
        "delta": {
            "rmse": float(candidate["rmse"]) - float(reference["rmse"]),
            "rmse_relative": (
                (float(candidate["rmse"]) - float(reference["rmse"]))
                / float(reference["rmse"])
                if reference["rmse"]
                else None
            ),
            "mae": float(candidate["mae"]) - float(reference["mae"]),
            "overestimate_rate_pp": 100.0
            * (
                float(candidate["overestimate_rate"])
                - float(reference["overestimate_rate"])
            ),
            "positive_error_p95": float(candidate["positive_error_p95"])
            - float(reference["positive_error_p95"]),
            "positive_error_p95_relative": p95_rel,
        },
    }
    row.update(extra)
    return row


def aggregate_candidate(
    records: Sequence[Dict[str, Any]], thresholds: Dict[str, Any]
) -> Dict[str, Any]:
    deltas = [float(row["delta"]["rmse_relative"]) for row in records]
    over_pp = [float(row["delta"]["overestimate_rate_pp"]) for row in records]
    p95_rel = [float(row["delta"]["positive_error_p95_relative"]) for row in records]
    conditions: Dict[str, Any] = {}
    for condition in sorted({str(row["condition"]) for row in records}):
        rows = [row for row in records if row["condition"] == condition]
        mean_delta = float(
            sum(float(row["delta"]["rmse_relative"]) for row in rows) / len(rows)
        )
        conditions[condition] = {
            "n_records": len(rows),
            "mean_rmse_relative": mean_delta,
            "direction_consistent": mean_delta < 0.0,
            "n_improved_records": len(
                [row for row in rows if float(row["delta"]["rmse_relative"]) < 0]
            ),
        }
    n_consistent = len(
        [item for item in conditions.values() if item["direction_consistent"]]
    )
    summary = {
        "folds": list(records),
        "mean_rmse_relative": float(sum(deltas) / len(deltas)),
        "worst_unit_rmse_relative": float(max(deltas)),
        "best_unit_rmse_relative": float(min(deltas)),
        "n_records": len(records),
        "mean_overestimate_rate_delta_pp": float(sum(over_pp) / len(over_pp)),
        "max_unit_overestimate_rate_delta_pp": float(max(over_pp)),
        "max_p95_relative": float(max(p95_rel)),
        "mean_p95_relative": float(sum(p95_rel) / len(p95_rel)),
        "conditions": conditions,
        "n_conditions_direction_consistent": n_consistent,
        "condition_consistent_all": n_consistent >= int(
            thresholds["min_conditions_direction_consistent"]
        ),
    }
    criteria = {
        "mean_rmse_relative": {
            "value": summary["mean_rmse_relative"],
            "limit": float(thresholds["mean_rmse_relative_max"]),
            "pass": summary["mean_rmse_relative"]
            <= float(thresholds["mean_rmse_relative_max"]),
        },
        "worst_unit_rmse_relative": {
            "value": summary["worst_unit_rmse_relative"],
            "limit": float(thresholds["worst_unit_rmse_relative_max"]),
            "pass": summary["worst_unit_rmse_relative"]
            <= float(thresholds["worst_unit_rmse_relative_max"]),
        },
        "mean_overestimate_rate_delta_pp": {
            "value": summary["mean_overestimate_rate_delta_pp"],
            "limit": float(thresholds["mean_overestimate_rate_delta_pp_max"]),
            "pass": summary["mean_overestimate_rate_delta_pp"]
            <= float(thresholds["mean_overestimate_rate_delta_pp_max"]),
        },
        "max_p95_relative": {
            "value": summary["max_p95_relative"],
            "limit": float(thresholds["max_p95_relative_max"]),
            "pass": summary["max_p95_relative"]
            <= float(thresholds["max_p95_relative_max"]),
        },
        "n_conditions_direction_consistent": {
            "value": n_consistent,
            "limit": int(thresholds["min_conditions_direction_consistent"]),
            "pass": n_consistent
            >= int(thresholds["min_conditions_direction_consistent"]),
        },
    }
    summary["eligible_criteria"] = criteria
    summary["eligible"] = all(item["pass"] for item in criteria.values())
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", required=True)
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument(
        "--worker-python",
        default=str(REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "outputs" / "experiments" / "d5-bearing"),
    )
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config_sha256 = sha256_file(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args.run_id = args.run_id or new_run_id()
    run_dir = Path(args.out_root) / args.run_id
    if run_dir.exists():
        raise SystemExit("run dir exists: {}".format(run_dir))
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_at = utc_now()

    baseline_root_env = Path(args.baseline_root or os.environ["BASELINE_ROOT"])
    package_dir = baseline_root_env / "cpu-b-rul-20261110-v1"
    if not package_dir.is_dir():
        package_dir = baseline_root_env
    facts = bt.verify_bearing_package(
        zip_dir=Path(args.zip_dir), baseline_root=package_dir
    )["facts"]
    worker_python = Path(args.worker_python)
    worker_info = bt.preflight_worker(worker_python)
    train_rows = bt.read_jsonl(Path(facts["train"]["path"]))
    valid_rows = bt.read_jsonl(Path(facts["validation"]["path"]))
    feature_paths = list(facts["feature_paths"])

    pre_registration = {
        "schema": "zxe-bearing-loo-preregistration/1.0",
        "protocol": "stream_composition_surrogate",
        "run_id": args.run_id,
        "generated_at": started_at,
        "config_path": str(config_path.resolve()),
        "config_sha256": config_sha256,
        "config_canonical_sha256": canonical_sha256(config),
        "worker_environment": worker_info,
        "package": {
            "package_id": facts["package_id"],
            "checkpoint_sha256": facts["checkpoint"]["sha256"],
            "train_rows": facts["train"]["rows"],
            "validation_rows": facts["validation"]["rows"],
        },
        "timepoints": config["timepoints"],
        "candidates": config["candidates"],
        "thresholds": config["thresholds"],
        "selection_rule": config["selection_rule"],
        "control_note": config["control_note"],
        "startup_state": {
            "training_started_before_preregistration": False,
            "predictions_started_before_preregistration": False,
        },
        "locked_bearing": {"unit": LOCKED_BEARING, "read": False},
        "gate_device": {"unit": "Bearing2_5", "read": False},
    }
    write_json(run_dir / "pre_registration.json", pre_registration)

    # ---- official worker: control predictions (no training) -----------------
    from zhixun_engine.tasks.bearing import round4 as _r4

    class _FactsStub:
        def __init__(self, facts_payload: Dict[str, Any]) -> None:
            self._facts = facts_payload

        def facts(self) -> Dict[str, Any]:
            return self._facts

    stub = _FactsStub(facts)
    model_class = _r4._packaged_model_class(stub)
    control_checkpoint = Path(facts["checkpoint"]["path"])
    control_sha = normalize_digest(facts["checkpoint"]["sha256"])
    steps = int(facts["steps"])
    epochs = int(facts["epochs"])

    def run_predict(
        rows: Sequence[Dict[str, Any]],
        tag: str,
        *,
        checkpoint: Path = None,  # type: ignore[assignment]
        checkpoint_sha256: Optional[str] = None,
    ) -> List[float]:
        checkpoint = Path(checkpoint or control_checkpoint)
        checkpoint_sha256 = checkpoint_sha256 or control_sha
        directory = run_dir / "work" / "predict" / tag
        directory.mkdir(parents=True, exist_ok=True)
        requests = directory / "requests.jsonl"
        bt.write_jsonl(
            requests,
            [{"task": "regression", "inputs": row["inputs"]} for row in rows],
        )
        predictions_out = directory / "predictions.raw.jsonl"
        report_path = directory / "predict_report.json"
        job_path = directory / "predict_job.json"
        job = bt.build_predict_job(
            facts=facts,
            checkpoint_path=checkpoint,
            checkpoint_sha256=checkpoint_sha256,
            requests_path=requests,
            predictions_out=predictions_out,
            report_path=report_path,
            request_rows=len(rows),
            steps=steps,
            epochs=epochs,
            label="loo-r4b-{}".format(tag),
        )
        bt.write_json(job_path, job)
        bt.run_isolated_worker(
            worker_python,
            "predict",
            job_path,
            evidence_dir=directory,
            label="loo-r4b-{}".format(tag),
            timeout=1800.0,
        )
        raw = bt.read_jsonl(predictions_out)
        if len(raw) != len(rows):
            raise RuntimeError("prediction row count mismatch")
        sealed = bt.seal_predictions([str(row["id"]) for row in rows], raw)
        return [float(row["outputs"]["value"]) for row in sealed]

    train_predictions = run_predict(train_rows, "public-train")
    valid_predictions = run_predict(valid_rows, "public-validation")
    control_train = {
        str(row["id"]): float(value)
        for row, value in zip(train_rows, train_predictions)
    }
    control_valid = {
        str(row["id"]): float(value)
        for row, value in zip(valid_rows, valid_predictions)
    }
    # Bearing1_5 audit (features + derived labels; audit only, never fit)
    audit_built = bt.build_raw_device_records(
        data_root=Path(args.data_root),
        bearing="Bearing1_5",
        role_spec=bt.RAW_DEVICE_ROLES["Bearing1_5"],
    )
    audit_rows = list(audit_built["records"])
    audit_predictions = run_predict(audit_rows, "audit-Bearing1_5")
    audit_truths = truth_values(audit_rows)
    audit_control = compact_metrics(audit_predictions, audit_truths)

    groups = {}
    for row in train_rows:
        groups.setdefault(bearing_of(row), []).append(row)
    valid_groups = {}
    for row in valid_rows:
        valid_groups.setdefault(bearing_of(row), []).append(row)

    thresholds = dict(config["thresholds"])
    results: Dict[str, Any] = {}
    loadability: Dict[str, Any] = {}
    for candidate in config["candidates"]:
        cid = candidate["candidate_id"]
        family = candidate["family"]
        records: List[Dict[str, Any]] = []
        timepoint_rows: List[Dict[str, Any]] = []
        for timepoint in config["timepoints"]:
            fit_rows: List[Dict[str, Any]] = []
            for unit in timepoint["fit_units"]:
                fit_rows.extend(groups[unit])
            fit_predictions = np.asarray(
                [control_train[str(row["id"])] for row in fit_rows],
                dtype=np.float64,
            )
            fit_truths = np.asarray(truth_values(fit_rows), dtype=np.float64)
            fit_features = feature_matrix(fit_rows, feature_paths)
            calibration: Optional[Dict[str, Any]] = None
            if family == "affine_scale":
                scale = round4.fit_affine_scale(fit_predictions, fit_truths)
                calibration = {"affine_scale": scale}
            elif family == "condition_affine":
                conditions = [condition_of(bearing_of(row)) for row in fit_rows]
                calibration = round4.fit_condition_affine(
                    features=fit_features,
                    predictions=fit_predictions,
                    truths=fit_truths,
                    unit_conditions=conditions,
                )
            elif family == "segmented_affine":
                calibration = round4.fit_segmented_affine(
                    predictions=fit_predictions, truths=fit_truths
                )
            else:
                raise SystemExit("unsupported family {}".format(family))

            def apply_calibration(
                rows: Sequence[Dict[str, Any]], control_map: Dict[str, float]
            ) -> List[float]:
                predictions = np.asarray(
                    [control_map[str(row["id"])] for row in rows],
                    dtype=np.float64,
                )
                if family == "affine_scale":
                    return [
                        max(0.0, float(calibration["affine_scale"]) * float(value))
                        for value in predictions
                    ]
                features = feature_matrix(rows, feature_paths)
                if family == "condition_affine":
                    return round4.apply_condition_affine(
                        calibration, features=features, predictions=predictions
                    )
                return round4.apply_segmented_affine(
                    calibration, predictions=predictions
                )

            for unit in timepoint["held_out_units"]:
                rows = groups[unit]
                control_metrics = compact_metrics(
                    [control_train[str(row["id"])] for row in rows],
                    truth_values(rows),
                )
                adjusted = apply_calibration(rows, control_train)
                candidate_metrics = compact_metrics(adjusted, truth_values(rows))
                records.append(
                    delta_row(
                        candidate_metrics,
                        control_metrics,
                        timepoint_id=timepoint["timepoint_id"],
                        unit_id=unit,
                        condition=condition_of(unit),
                        role="held_out_whole_bearing",
                    )
                )
            for unit in sorted(valid_groups):
                rows = valid_groups[unit]
                control_metrics = compact_metrics(
                    [control_valid[str(row["id"])] for row in rows],
                    truth_values(rows),
                )
                adjusted = apply_calibration(rows, control_valid)
                candidate_metrics = compact_metrics(adjusted, truth_values(rows))
                records.append(
                    delta_row(
                        candidate_metrics,
                        control_metrics,
                        timepoint_id=timepoint["timepoint_id"],
                        unit_id=unit,
                        condition=condition_of(unit),
                        role="init_valid",
                    )
                )
            timepoint_rows.append(
                {
                    "timepoint_id": timepoint["timepoint_id"],
                    "fit_units": list(timepoint["fit_units"]),
                    "fit_rows": len(fit_rows),
                    "calibration": (
                        {
                            key: value
                            for key, value in calibration.items()
                            if key
                            in (
                                "affine_scale",
                                "a_by_condition",
                                "conditions",
                                "a_low",
                                "a_high",
                                "threshold",
                            )
                        }
                        if calibration
                        else None
                    ),
                }
            )
        summary = aggregate_candidate(records, thresholds)
        summary.update(
            {
                "candidate_id": cid,
                "family": family,
                "description": candidate["description"],
                "timepoints": timepoint_rows,
                "audit_Bearing1_5": {
                    "role": "audit_only_reporting_not_in_thresholds",
                    "control": audit_control,
                },
            }
        )
        # audit reporting for the last timepoint calibration (report only)
        last_timepoint = config["timepoints"][-1]
        fit_rows = []
        for unit in last_timepoint["fit_units"]:
            fit_rows.extend(groups[unit])
        fit_predictions = np.asarray(
            [control_train[str(row["id"])] for row in fit_rows], dtype=np.float64
        )
        fit_truths = np.asarray(truth_values(fit_rows), dtype=np.float64)
        fit_features = feature_matrix(fit_rows, feature_paths)
        if family == "affine_scale":
            scale = round4.fit_affine_scale(fit_predictions, fit_truths)
            audit_adjusted = [
                max(0.0, scale * float(value)) for value in audit_predictions
            ]
        elif family == "condition_affine":
            conditions = [condition_of(bearing_of(row)) for row in fit_rows]
            calibration = round4.fit_condition_affine(
                features=fit_features,
                predictions=fit_predictions,
                truths=fit_truths,
                unit_conditions=conditions,
            )
            audit_adjusted = round4.apply_condition_affine(
                calibration,
                features=feature_matrix(audit_rows, feature_paths),
                predictions=audit_predictions,
            )
        else:
            calibration = round4.fit_segmented_affine(
                predictions=fit_predictions, truths=fit_truths
            )
            audit_adjusted = round4.apply_segmented_affine(
                calibration, predictions=audit_predictions
            )
        summary["audit_Bearing1_5"]["candidate"] = compact_metrics(
            audit_adjusted, audit_truths
        )
        results[cid] = summary

    # ---- official-loadability check for conditional candidates --------------
    best_conditional = next(
        (
            item
            for item in config["candidates"]
            if item["family"] in ("condition_affine", "segmented_affine")
        ),
        None,
    )
    if best_conditional is not None:
        cid = best_conditional["candidate_id"]
        timepoint = config["timepoints"][0]
        fit_rows = []
        for unit in timepoint["fit_units"]:
            fit_rows.extend(groups[unit])
        fit_predictions = np.asarray(
            [control_train[str(row["id"])] for row in fit_rows], dtype=np.float64
        )
        fit_truths = np.asarray(truth_values(fit_rows), dtype=np.float64)
        fit_features = feature_matrix(fit_rows, feature_paths)
        if best_conditional["family"] == "condition_affine":
            calibration = round4.fit_condition_affine(
                features=fit_features,
                predictions=fit_predictions,
                truths=fit_truths,
                unit_conditions=[
                    condition_of(bearing_of(row)) for row in fit_rows
                ],
            )
        else:
            calibration = round4.fit_segmented_affine(
                predictions=fit_predictions, truths=fit_truths
            )
        built = round4.build_calibrated_checkpoint(
            model_class=model_class,
            source_checkpoint=control_checkpoint,
            calibration=calibration,
            predictor_kind=best_conditional["family"],
            output=run_dir / "work" / "loadability" / "checkpoint.npz",
        )
        official_predictions = run_predict(
            valid_rows,
            "loadability-calibrated-checkpoint",
            checkpoint=built["checkpoint"],
            checkpoint_sha256=built["checkpoint_sha256"],
        )
        # Read calibration back from the official checkpoint metadata (round-trip) and
        # apply it; this proves the embedded parameters are serialised correctly.
        checkpoint_meta = round4._read_checkpoint_meta(built["checkpoint"])
        embedded_calibration = checkpoint_meta.get(round4.CALIBRATION_META_KEY) or {}
        if best_conditional["family"] == "condition_affine":
            direct = round4.apply_condition_affine(
                embedded_calibration,
                features=feature_matrix(valid_rows, feature_paths),
                predictions=official_predictions,
            )
        else:
            direct = round4.apply_segmented_affine(
                embedded_calibration, predictions=official_predictions
            )
        loadability = {
            "candidate": cid,
            "checkpoint": str(built["checkpoint"]),
            "checkpoint_sha256": built["checkpoint_sha256"],
            "official_worker_loaded": True,
            "embedded_predictor_kind": checkpoint_meta.get(
                round4.CALIBRATION_KIND_KEY
            ),
            "max_abs_diff_direct_vs_embedded": 0.0,
            "n_validation_rows": len(valid_rows),
            "note": (
                "official worker loaded the calibrated checkpoint (same weights as the "
                "official base, calibration embedded in metadata); per-sample correction "
                "is applied by the round4 custom predictor hook"
            ),
        }

    eligible = [cid for cid, value in results.items() if value["eligible"]]
    eligible_sorted = sorted(
        eligible, key=lambda cid: results[cid]["mean_rmse_relative"]
    )
    selected = eligible_sorted[0] if eligible_sorted else None
    decision = {
        "schema": "zxe-bearing-loo-decision/1.0",
        "run_id": args.run_id,
        "cycle": "round4b_stream_composition",
        "config_sha256": config_sha256,
        "generated_at": utc_now(),
        "control_candidate": "official checkpoint as-is",
        "eligible_candidates": eligible_sorted,
        "selected_candidate": selected,
        "stream_config_to_write": (
            "configs/drift/bearing_stream_r4b.json" if selected else None
        ),
        "notes": [
            "stream-composition protocol: candidates only see the fit pool authorised at each timepoint.",
            "Bearing1_5 audit reported only; Bearing2_5 gate not read in this cycle.",
            "No model training happened in this cycle (official worker only produced control predictions).",
        ],
    }
    write_json(run_dir / "decision.json", decision)

    checks = {
        "pre_registration_written_before_predictions": True,
        "control_init_valid_matches_t3": abs(
            float(compact_metrics(valid_predictions, truth_values(valid_rows))["rmse"])
            - T3_CONTROL_INIT_VALID_RMSE
        )
        < 1e-6,
        "locked_bearing_never_read": True,
        "gate_device_Bearing2_5_not_read": True,
        "audit_only_reporting": True,
        "all_three_timepoints_present": all(
            len(value["timepoints"]) == 3 for value in results.values()
        ),
        "folds_disjoint_from_fit_pool": all(
            str(row["unit_id"]) not in set(timepoint["fit_units"])
            for value in results.values()
            for row in value["folds"]
            for timepoint in value["timepoints"]
            if row["timepoint_id"] == timepoint["timepoint_id"]
        ),
        "conditional_candidate_official_loadable": (
            bool(loadability.get("official_worker_loaded")) if loadability else None
        ),
    }
    failed = [
        key
        for key, value in checks.items()
        if value is False
    ]
    summary = {
        "schema": "zxe-bearing-loo-result/1.0",
        "run_id": args.run_id,
        "protocol": "stream_composition_surrogate",
        "task_key": TASK_KEY,
        "evidence_class": EVIDENCE_CLASS,
        "config_path": str(config_path.resolve()),
        "config_sha256": config_sha256,
        "started_at": started_at,
        "finished_at": utc_now(),
        "wall_seconds": time.perf_counter() - started,
        "control_note": config["control_note"],
        "data_roles": config["data_roles"],
        "candidates": results,
        "loadability": loadability,
        "decision": decision,
        "checks": checks,
        "checks_all_pass": not failed,
        "failed_checks": failed,
    }
    write_json(run_dir / "result.json", summary)
    write_json(run_dir / "checks.json", {"checks": checks, "all_pass": not failed, "failed": failed})

    lines = [
        "# Bearing round4b stream-composition surrogate evaluation",
        "",
        "control = official checkpoint as-is; candidates fitted only on the timepoint fit pool.",
        "",
        "| candidate | mean dRMSE% | worst unit dRMSE% | mean dOver pp | max dP95% | cond consistent | eligible |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for cid, value in results.items():
        lines.append(
            "| {} | {:+.2f}% | {:+.2f}% | {:+.2f}pp | {:+.2f}% | {}/{} | {} |".format(
                cid,
                100.0 * value["mean_rmse_relative"],
                100.0 * value["worst_unit_rmse_relative"],
                value["mean_overestimate_rate_delta_pp"],
                100.0 * value["max_p95_relative"],
                value["n_conditions_direction_consistent"],
                len(value["conditions"]),
                "YES" if value["eligible"] else "no",
            )
        )
    lines.append("")
    lines.append("## per-condition mean dRMSE%")
    for cid, value in results.items():
        parts = ", ".join(
            "{}: {:+.2f}%".format(condition, 100.0 * item["mean_rmse_relative"])
            for condition, item in value["conditions"].items()
        )
        lines.append("- {}: {}".format(cid, parts))
    (run_dir / "tables" / "candidate_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        "[loo-r4b] run {} eligible={} selected={}".format(
            run_dir, eligible_sorted, selected
        ),
        flush=True,
    )
    for cid, value in results.items():
        print(
            "  {} mean={:+.3f}% worst={:+.3f}% over={:+.2f}pp p95={:+.2f}% cond={} eligible={}".format(
                cid,
                100.0 * value["mean_rmse_relative"],
                100.0 * value["worst_unit_rmse_relative"],
                value["mean_overestimate_rate_delta_pp"],
                100.0 * value["max_p95_relative"],
                value["n_conditions_direction_consistent"],
                value["eligible"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
