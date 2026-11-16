"""D0-3 first-round paired controlled-continuation experiments.

Each candidate starts from the task's official original ``checkpoint.npz``
(read-only), preserves Adam moments, normalization, seed and cumulative steps,
trains exactly one epoch on the packaged ``public/train.jsonl``, is scored on the
packaged ``public/validation.jsonl`` and is compared with the accepted D0-1
frozen reference on the same samples. Evaluation thresholds, groups and decision
rules are registered in a protocol file *before* any candidate is trained.

Only the learning rate changes between the two candidates of a task. D0-2
retrained weights, old gas models and D1-Dn data are never mounted. Results go to
``outputs/experiments/d0-3/<task>/<experiment_id>/`` and are recorded offline.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from zhixun_engine.adapters.experiment import swanlab as swanlab_routing
from zhixun_engine.tasks.d0_baseline import (
    NUMERIC_TOLERANCE,
    NUMPY_LOCK,
    PYTHON_MAX,
    PYTHON_MIN,
    TASK_ORDER,
    TASK_SLUGS,
)
from zhixun_engine.tasks.d0_baseline.manifest import (
    REPO_ROOT,
    InputVerificationError,
    fixed_sample_indices,
    load_manifest,
    read_validation_records,
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.runner import (
    DEFAULT_BASELINE_ROOT,
    DEFAULT_WORKER,
    TASK_SLUG_ORDER,
    _ensure_utf8,
    _preflight_swanlab,
    _preflight_worker,
    _read_jsonl,
    _record_ok,
    _run_worker,
    _write_json,
    _write_jsonl,
    utc_now,
)
from zhixun_engine.tasks.d0_baseline.telemetry import blas_thread_env, memory_mb, peak_rss_bytes
from zhixun_engine.tasks.d0_baseline.train_runner import _find_d0_1_reference, _safe_file_sha

D0_3_ROOT = REPO_ROOT / "outputs" / "experiments" / "d0-3"
WORK_ROOT = REPO_ROOT / "outputs" / "d0-3"
PROTOCOL_VERSION = "d0-3/2026-11-11-v1"
RECORD_MODE_DEFAULT = "offline"

# Learning rates registered for the first round (v2.1 draft) and the expected
# per-epoch update increments (ceil(train_rows / packaged batch size)).
CANDIDATE_MATRIX = {
    "gas": {"key": "A", "learning_rates": (0.0003, 0.001), "expected_increment": 4},
    "bearing": {"key": "B", "learning_rates": (0.0003, 0.001), "expected_increment": 55},
    "engine": {"key": "C", "learning_rates": (0.0002, 0.0006), "expected_increment": 442},
}

THRESHOLDS = {
    "gas": {
        "primary_metric": "macro_f1_fixed6",
        "min_improvement_abs": 0.002,
        "max_regression_abs": 0.002,
        "key_group_min_support": 30,
        "key_group_recall_drop_limit": 0.05,
    },
    "bearing": {
        "primary_metric": "rmse_minutes",
        "min_improvement_relative": 0.01,
        "max_regression_relative": 0.01,
        "key_group_min_support": 200,
        "key_group_rmse_worsen_limit_relative": 0.02,
    },
    "engine": {
        "primary_metric": "rmse_cycles",
        "min_improvement_relative": 0.01,
        "max_regression_relative": 0.01,
        "key_group_min_support": 1000,
        "key_group_rmse_worsen_limit_relative": 0.02,
        "overestimate_rate_increase_limit_pp": 2.0,
        "positive_error_p95_relative_increase_limit": 0.05,
    },
}

DECISION_RULES = (
    "Gas primary = fixed six-class Macro-F1 (labels fixed, average=macro, zero_division=0); "
    "IMPROVED if delta >= +0.002 and no key-group regression; REGRESSED if delta <= -0.002 "
    "or any class with support >= 30 has recall drop >= 0.05; otherwise NO_MATERIAL_CHANGE. "
    "Classes with support < 30 are EVIDENCE_INSUFFICIENT (Toluene has 5 rows) and cannot "
    "support promotion. Bearing primary = RMSE in minutes; IMPROVED if relative delta <= -1%, "
    "REGRESSED if >= +1% or any per-bearing group with count >= 200 worsens by >= +2% relative RMSE. "
    "Engine primary = RMSE in cycles; IMPROVED if relative delta <= -1%, REGRESSED if >= +1% or "
    "any FD subset with count >= 1000 worsens by >= +2% relative RMSE; the engine is also "
    "REGRESSED on lifetime-overestimation risk if the overestimate rate rises by > 2 percentage "
    "points or positive-error P95 rises by > 5% relative. A candidate is never promoted in D0-3; "
    "the D0-4 selection may keep the original."
)

EXTENSION_RULE = (
    "3-epoch extension is recommended for a task only if at least one candidate is IMPROVED "
    "(standard rule) with no key-group regression and no overestimate-risk flag; the extension "
    "then uses that candidate's learning rate. If no candidate improves but both learning rates "
    "show the favourable direction with the best delta reaching at least 25% of the registered "
    "minimum gain and no regression/risk flag, the protocol records a WEAK_SIGNAL and recommends "
    "a 3-epoch confirmation only (not promotion). Otherwise the recommendation is KEEP_ORIGINAL "
    "and no extension is executed without a new decision."
)


def expected_step_increment(train_rows: int, batch_size: int) -> int:
    if train_rows <= 0 or batch_size <= 0:
        raise ValueError("train_rows and batch_size must be positive")
    return int(math.ceil(train_rows / batch_size))


def _view(metrics: Dict[str, Any], task_slug: str) -> Dict[str, float]:
    if not metrics:
        return {}
    if task_slug == "gas":
        keys = ("accuracy", "macro_f1_fixed6", "macro_f1_present_classes")
    else:
        keys = ("rmse", "mae", "overestimate_rate", "positive_error_p95")
    return {key: float(metrics[key]) for key in keys if key in metrics}


def _reference_metrics_for_protocol(report: Dict[str, Any], task_slug: str) -> Dict[str, Any]:
    reference = report.get("reference") or {}
    return {
        "overall": _view(reference, task_slug),
        "raw": reference,
    }
def register_protocol(
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    zip_dir: Path,
    baseline_root: Path,
) -> Tuple[Path, Dict[str, Any]]:
    """Freeze metric definitions, groups, thresholds and the candidate matrix."""

    if D0_3_ROOT.exists():
        existing = sorted(D0_3_ROOT.glob("protocol-*.json"))
        if existing and not args.force_protocol:
            raise InputVerificationError(
                "A D0-3 protocol is already registered ({}). Use --force-protocol to "
                "register a new version before any candidate run.".format(existing[-1])
            )
    src_root = (REPO_ROOT / "src").resolve()
    protocol_inputs: Dict[str, Any] = {}
    candidates: List[Dict[str, Any]] = []
    reference_blocks: Dict[str, Any] = {}
    work = WORK_ROOT / "_protocol"
    work.mkdir(parents=True, exist_ok=True)
    for slug in TASK_SLUG_ORDER:
        task_key = CANDIDATE_MATRIX[slug]["key"]
        verified = verify_task(manifest, task_key, zip_dir, baseline_root)
        reference = _find_d0_1_reference(slug)
        if not reference:
            raise InputVerificationError(
                "Accepted D0-1 sealed predictions are missing for {}".format(slug)
            )
        experiment = json.loads(
            (Path(reference["run_dir"]) / "experiment.json").read_text(encoding="utf-8")
        )
        batch_size = int(verified.profile["batch_size"])
        increment = expected_step_increment(verified.train_rows, batch_size)
        expected = CANDIDATE_MATRIX[slug]["expected_increment"]
        if increment != expected:
            raise InputVerificationError(
                "{} step increment {} != registered {}".format(slug, increment, expected)
            )
        protocol_inputs[slug] = {
            "task_key": task_key,
            "zip": {"name": verified.zip_name, "sha256": "sha256:" + verified.zip_sha256},
            "checkpoint": verified.to_json()["checkpoint"],
            "profile": verified.to_json()["profile"],
            "train_rows": verified.train_rows,
            "validation_rows": verified.validation_rows,
            "batch_size": batch_size,
            "expected_step_increment": increment,
            "parent_steps": verified.steps,
            "parent_epochs": verified.epochs,
            "final_steps": verified.steps + increment,
            "final_epochs": verified.epochs + 1,
            "d0_1_reference": {
                "experiment_id": reference["experiment_id"],
                "sealed_path": str(reference["sealed"]),
                "sealed_sha256": reference["sha256"],
                "rows": reference["rows"],
                "recorded_metrics": experiment.get("validation_metrics"),
            },
        }
        for lr in CANDIDATE_MATRIX[slug]["learning_rates"]:
            candidates.append({
                "task_key": task_key,
                "task_slug": slug,
                "learning_rate": lr,
                "epochs": 1,
                "batch_size": batch_size,
                "expected_step_increment": increment,
                "expected_final_steps": verified.steps + increment,
                "expected_final_epochs": verified.epochs + 1,
            })

        # Pre-register the accepted D0-1 reference group metrics by a self-paired
        # analysis of its sealed predictions (no candidate training involved).
        paired_job = {
            "mode": "paired",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "validation": str(verified.validation_path),
            "reference_sealed": str(reference["sealed"]),
            "candidate_sealed": str(reference["sealed"]),
            "report_path": str(work / "{}_reference_paired.json".format(slug)),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "tolerance": args.tolerance,
            "expected": {
                "validation_sha256": verified.validation_sha256,
                "reference_sealed_sha256": reference["sha256"],
                "candidate_sealed_sha256": reference["sha256"],
                "rows": verified.validation_rows,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        job_path = work / "{}_reference_paired_job.json".format(slug)
        _write_json(job_path, paired_job)
        worker_run = _run_worker("paired", job_path, args, src_root)
        paired_report = json.loads(
            Path(paired_job["report_path"]).read_text(encoding="utf-8")
        )
        if paired_report.get("status") != "OK":
            raise InputVerificationError(
                "reference self-pair analysis failed for {}: {}".format(
                    slug, paired_report.get("error")
                )
            )
        reference_blocks[slug] = {
            "paired_report_path": paired_job["report_path"],
            "reference_metrics": _reference_metrics_for_protocol(paired_report, slug),
            "groups": paired_report.get("groups"),
            "metric_policy": paired_report.get("metric_policy"),
            "worker_seconds": worker_run["seconds"],
        }

    threshold_public = {
        slug: {
            **THRESHOLDS[slug],
            "exact_equality_tolerance": 1e-12,
            "metric_tolerance": args.tolerance,
        }
        for slug in TASK_SLUG_ORDER
    }
    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "stage": "d0-3",
        "registered_at": utc_now(),
        "statement": (
            "Registered before any D0-3 candidate training. All candidates continue the "
            "official original checkpoint for exactly one epoch; only the learning rate "
            "changes; train.jsonl fits and validation.jsonl scores; D0-1 frozen predictions "
            "are the paired reference."
        ),
        "manifest": {
            "path": "configs/m0/manifest.v1.json",
            "sha256": sha256_file(REPO_ROOT / "configs" / "m0" / "manifest.v1.json"),
            "contract_version": manifest["contract_version"],
        },
        "inputs": protocol_inputs,
        "candidates": candidates,
        "metric_definitions": {
            "classification": (
                "Fixed six-class Macro-F1 (labels fixed, average=macro, zero_division=0), "
                "Accuracy, per-class recall and support; macro-F1 over present classes is "
                "auxiliary."
            ),
            "regression": (
                "RMSE primary and MAE auxiliary in the packaged unit (minutes for bearing, "
                "cycles for engine). Group errors are RMSE/MAE per registered group. Engine "
                "overestimation risk uses overestimate rate (pred > truth) and positive-error "
                "P95 = 95th percentile of max(pred - truth, 0) over all samples."
            ),
            "groups": {
                "gas": "The six answer classes; support must be read from D0-1 validation (Toluene = 5).",
                "bearing": "meta.bearing (Bearing1_4/2_4/3_4) and derived condition "
                           "(35Hz12kN/37.5Hz11kN/40Hz10kN).",
                "engine": "meta.source_subset (FD001-FD004) and unit (subset + engine number).",
            },
            "sample_alignment": "Sealed predictions aligned strictly by sample id and original validation order; "
                                "both sealed files and the validation file are digest-verified from the bytes read.",
        },
        "thresholds": threshold_public,
        "decision_rules": DECISION_RULES,
        "extension_rule": EXTENSION_RULE,
        "reference": reference_blocks,
        "deliverable": "Six paired candidates (2 per task) vs the D0-1 frozen reference; no promotion in D0-3.",
    }
    path = D0_3_ROOT / "protocol-{}.json".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    _write_json(path, protocol)
    return path, protocol


def load_protocol(explicit: Optional[str]) -> Tuple[Path, Dict[str, Any]]:
    if explicit:
        path = Path(explicit).resolve()
    else:
        matches = sorted(D0_3_ROOT.glob("protocol-*.json"))
        if not matches:
            raise InputVerificationError(
                "No D0-3 protocol registered. Run with --register-protocol before any candidate run."
            )
        path = matches[-1]
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise InputVerificationError("Unexpected D0-3 protocol version")
    return path, protocol


def _reference_view(reference: Dict[str, Any], task_slug: str) -> Dict[str, float]:
    return _view(reference.get("overall") or {}, task_slug)


def _candidate_view(candidate: Dict[str, Any], task_slug: str) -> Dict[str, float]:
    return _view(candidate or {}, task_slug)


def decide_candidate(
    task_slug: str,
    paired: Dict[str, Any],
    thresholds: Dict[str, Any],
    protocol_sha256: str,
) -> Dict[str, Any]:
    """Apply the pre-registered decision rules to one paired comparison."""

    delta = paired.get("delta") or {}
    overall = delta.get("overall") or {}
    groups = paired.get("groups")
    reference = paired.get("reference") or {}
    candidate = paired.get("candidate") or {}
    flags: Dict[str, List[Any]] = {
        "key_group_regressions": [],
        "evidence_insufficient": [],
        "risk_flags": [],
    }
    if task_slug == "gas":
        reference_f1 = float(reference.get("macro_f1_fixed6", 0.0))
        candidate_f1 = float(candidate.get("macro_f1_fixed6", 0.0))
        primary_delta = candidate_f1 - reference_f1
        limit = float(thresholds["min_improvement_abs"])
        if primary_delta >= limit:
            status = "IMPROVED"
        elif primary_delta <= -float(thresholds["max_regression_abs"]):
            status = "REGRESSED"
        else:
            status = "NO_MATERIAL_CHANGE"
        for entry in groups or []:
            label = entry.get("group")
            support = int(entry.get("support") or 0)
            delta_recall = (entry.get("delta") or {}).get("recall")
            if support < int(thresholds["key_group_min_support"]):
                flags["evidence_insufficient"].append({
                    "group": label, "support": support,
                    "reason": "support below key-group minimum {}".format(
                        thresholds["key_group_min_support"]
                    ),
                })
                continue
            if delta_recall is not None and delta_recall <= -float(
                thresholds["key_group_recall_drop_limit"]
            ):
                flags["key_group_regressions"].append({
                    "group": label, "support": support,
                    "reference_recall": entry["reference"].get("recall"),
                    "candidate_recall": entry["candidate"].get("recall"),
                    "delta_recall": delta_recall,
                })
        primary = {
            "metric": "macro_f1_fixed6",
            "reference": reference_f1,
            "candidate": candidate_f1,
            "delta": primary_delta,
            "min_improvement": limit,
            "max_regression": float(thresholds["max_regression_abs"]),
            "accuracy_delta": float(
                (candidate.get("accuracy") or 0.0) - (reference.get("accuracy") or 0.0)
            ),
        }
    elif task_slug == "bearing":
        relative = overall.get("rmse_relative")
        relative = float(relative) if relative is not None else float("inf")
        if relative <= -float(thresholds["min_improvement_relative"]):
            status = "IMPROVED"
        elif relative >= float(thresholds["max_regression_relative"]):
            status = "REGRESSED"
        else:
            status = "NO_MATERIAL_CHANGE"
        for group_name, table in (groups or {}).items():
            if group_name == "condition":
                continue  # same partition as meta.bearing; reported for context only
            for entry in table or []:
                count = int(entry.get("count") or 0)
                group_delta = (entry.get("delta") or {}).get("rmse_relative")
                if count < int(thresholds["key_group_min_support"]):
                    flags["evidence_insufficient"].append({
                        "table": group_name, "group": entry.get("group"), "count": count,
                        "reason": "count below key-group minimum {}".format(
                            thresholds["key_group_min_support"]
                        ),
                    })
                    continue
                if group_delta is not None and group_delta >= float(
                    thresholds["key_group_rmse_worsen_limit_relative"]
                ):
                    flags["key_group_regressions"].append({
                        "table": group_name, "group": entry.get("group"), "count": count,
                        "reference_rmse": entry["reference"].get("rmse"),
                        "candidate_rmse": entry["candidate"].get("rmse"),
                        "rmse_relative_delta": group_delta,
                    })
        primary = {
            "metric": "rmse_minutes",
            "reference": float(reference.get("rmse", 0.0)),
            "candidate": float(candidate.get("rmse", 0.0)),
            "delta": float(overall.get("rmse", 0.0)),
            "relative_delta": relative,
            "min_improvement_relative": float(thresholds["min_improvement_relative"]),
            "mae_delta": float(overall.get("mae", 0.0)),
        }
    elif task_slug == "engine":
        relative = overall.get("rmse_relative")
        relative = float(relative) if relative is not None else float("inf")
        if relative <= -float(thresholds["min_improvement_relative"]):
            status = "IMPROVED"
        elif relative >= float(thresholds["max_regression_relative"]):
            status = "REGRESSED"
        else:
            status = "NO_MATERIAL_CHANGE"
        for group_name, table in (groups or {}).items():
            if group_name == "unit":
                continue
            for entry in table or []:
                count = int(entry.get("count") or 0)
                group_delta = (entry.get("delta") or {}).get("rmse_relative")
                if count < int(thresholds["key_group_min_support"]):
                    flags["evidence_insufficient"].append({
                        "table": group_name, "group": entry.get("group"), "count": count,
                        "reason": "count below key-group minimum {}".format(
                            thresholds["key_group_min_support"]
                        ),
                    })
                    continue
                if group_delta is not None and group_delta >= float(
                    thresholds["key_group_rmse_worsen_limit_relative"]
                ):
                    flags["key_group_regressions"].append({
                        "table": group_name, "group": entry.get("group"), "count": count,
                        "reference_rmse": entry["reference"].get("rmse"),
                        "candidate_rmse": entry["candidate"].get("rmse"),
                        "rmse_relative_delta": group_delta,
                    })
        overestimate_rate_pp = float(overall.get("overestimate_rate_pp") or 0.0)
        p95_relative = overall.get("positive_error_p95_relative")
        p95_relative = float(p95_relative) if p95_relative is not None else 0.0
        if overestimate_rate_pp > float(thresholds["overestimate_rate_increase_limit_pp"]):
            flags["risk_flags"].append({
                "flag": "overestimate_rate_increase",
                "value_pp": overestimate_rate_pp,
                "limit_pp": float(thresholds["overestimate_rate_increase_limit_pp"]),
            })
        if p95_relative > float(thresholds["positive_error_p95_relative_increase_limit"]):
            flags["risk_flags"].append({
                "flag": "positive_error_p95_increase",
                "relative": p95_relative,
                "limit": float(thresholds["positive_error_p95_relative_increase_limit"]),
            })
        primary = {
            "metric": "rmse_cycles",
            "reference": float(reference.get("rmse", 0.0)),
            "candidate": float(candidate.get("rmse", 0.0)),
            "delta": float(overall.get("rmse", 0.0)),
            "relative_delta": relative,
            "min_improvement_relative": float(thresholds["min_improvement_relative"]),
            "mae_delta": float(overall.get("mae", 0.0)),
            "overestimate_rate_pp": overestimate_rate_pp,
            "positive_error_p95_relative": p95_relative,
        }
    else:
        raise ValueError("unknown task {!r}".format(task_slug))

    regressed = bool(flags["key_group_regressions"] or flags["risk_flags"])
    if regressed and status != "REGRESSED":
        status = "REGRESSED"
    if status == "IMPROVED":
        conclusion = (
            "IMPROVED_BUT_EVIDENCE_INSUFFICIENT_KEEP_ORIGINAL"
            if flags["evidence_insufficient"]
            else "CANDIDATE_BETTER_RETAIN_FOR_NEXT_ROUND"
        )
    else:
        conclusion = "KEEP_ORIGINAL"
    return {
        "task_slug": task_slug,
        "protocol_sha256": protocol_sha256,
        "primary": primary,
        "status": status,
        "conclusion": conclusion,
        "flags": flags,
        "thresholds": thresholds,
    }


def _pair_decision_text(decision: Dict[str, Any]) -> str:
    primary = decision["primary"]
    parts = [
        "{}={} reference={!r} candidate={!r} delta={:.6g}".format(
            primary["metric"], decision["status"], primary["reference"],
            primary["candidate"], primary["delta"],
        )
    ]
    if primary.get("relative_delta") is not None:
        parts.append("relative={:.4%}".format(primary["relative_delta"]))
    flags = decision["flags"]
    if flags["key_group_regressions"]:
        parts.append("key-group regressions={}".format(len(flags["key_group_regressions"])))
    if flags["risk_flags"]:
        parts.append("risk flags={}".format(len(flags["risk_flags"])))
    if flags["evidence_insufficient"]:
        parts.append("insufficient={}".format(
            ", ".join(str(item.get("group")) for item in flags["evidence_insufficient"])
        ))
    return "; ".join(parts)


def _task_recommendation(
    slug: str, candidates: List[Dict[str, Any]], protocol: Dict[str, Any]
) -> Dict[str, Any]:
    improved = [item for item in candidates if item["decision"]["status"] == "IMPROVED"]
    if improved:
        best = max(
            improved, key=lambda item: abs(item["decision"]["primary"]["relative_delta"]
                                           if slug != "gas" else item["decision"]["primary"]["delta"])
        )
        gain = (
            best["decision"]["primary"]["delta"]
            if slug == "gas"
            else -best["decision"]["primary"]["relative_delta"]
        )
        return {
            "recommendation": "EXTEND_TO_3_EPOCHS",
            "learning_rate": best["learning_rate"],
            "basis": "at least one IMPROVED candidate; extension uses the best candidate's learning rate",
            "best_candidate": best["experiment_id"],
            "best_gain": gain,
            "evidence_insufficient": [
                flag for item in candidates for flag in item["decision"]["flags"]["evidence_insufficient"]
            ],
            "d0_start": (
                "KEEP_ORIGINAL_UNTIL_KEY_GROUP_SUPPORT"
                if any(item["decision"]["flags"]["evidence_insufficient"] for item in candidates)
                else "candidate eligible for D0-4 selection"
            ),
        }
    directional = []
    for item in candidates:
        primary = item["decision"]["primary"]
        good_sign = (primary["delta"] > 0) if slug == "gas" else (primary["relative_delta"] < 0)
        gain = primary["delta"] if slug == "gas" else -primary["relative_delta"]
        limit = (
            protocol["thresholds"][slug]["min_improvement_abs"]
            if slug == "gas"
            else protocol["thresholds"][slug]["min_improvement_relative"]
        )
        if (
            good_sign
            and gain >= 0.25 * limit
            and item["decision"]["status"] != "REGRESSED"
        ):
            directional.append(item)
    if len(directional) >= 2:
        best = max(
            directional,
            key=lambda item: abs(item["decision"]["primary"]["delta"]
                                  if slug == "gas" else item["decision"]["primary"]["relative_delta"]),
        )
        return {
            "recommendation": "WEAK_SIGNAL_CONFIRM_WITH_3_EPOCHS",
            "learning_rate": best["learning_rate"],
            "basis": "both learning rates point in the favourable direction but below the minimum gain",
            "best_candidate": best["experiment_id"],
        }
    return {
        "recommendation": "KEEP_ORIGINAL",
        "learning_rate": None,
        "basis": "no candidate improved and no consistent weak signal; do not extend, keep official start",
        "best_candidate": None,
    }


def execute_candidate(
    manifest: Dict[str, Any],
    protocol: Dict[str, Any],
    protocol_path: Path,
    slug: str,
    learning_rate: float,
    args: argparse.Namespace,
    src_root: Path,
    zip_dir: Path,
    baseline_root: Path,
) -> Dict[str, Any]:
    configuration = next(
        item for item in protocol["candidates"]
        if item["task_slug"] == slug and float(item["learning_rate"]) == float(learning_rate)
    )
    task_key = configuration["task_key"]
    experiment_id, out_dir = swanlab_routing.new_experiment("d0-3", slug)
    artifacts = out_dir / "artifacts"
    evidence = out_dir / "evidence"
    artifacts.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    started = time.monotonic()
    protocol_sha = sha256_file(protocol_path)
    result: Dict[str, Any] = {
        "stage": "d0-3",
        "task_key": task_key,
        "task_slug": slug,
        "learning_rate": float(learning_rate),
        "epochs": int(configuration["epochs"]),
        "experiment_id": experiment_id,
        "out_dir": str(out_dir),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "registered_at": protocol.get("registered_at"),
        "status": "FAILED",
        "error": None,
        "recorded_at": utc_now(),
        "artifacts": {
            "model": str(artifacts / "model"),
            "requests": str(artifacts / "predict_requests.jsonl"),
            "raw": str(artifacts / "predictions.raw.jsonl"),
            "sealed": str(artifacts / "predictions.sealed.jsonl"),
        },
        "evidence_dir": str(evidence),
    }
    verified = None
    paired_report = None
    try:
        verify_started = time.monotonic()
        verified = verify_task(manifest, task_key, zip_dir, baseline_root)
        result["verify_seconds"] = time.monotonic() - verify_started
        result["task_type"] = verified.task_type
        result["unit"] = verified.unit
        result["verified"] = verified.to_json()
        _write_json(evidence / "inputs.json", verified.to_json())
        protocol_input = protocol["inputs"][slug]
        if protocol_input["checkpoint"]["sha256"] != "sha256:" + verified.checkpoint_sha256:
            raise RuntimeError("protocol parent checkpoint differs from the verified manifest")
        reference = _find_d0_1_reference(slug)
        if not reference:
            raise RuntimeError("accepted D0-1 reference is missing")
        reference_input = protocol_input["d0_1_reference"]
        if reference["sha256"] != reference_input["sealed_sha256"]:
            raise RuntimeError("accepted D0-1 reference changed after protocol registration")

        parent_checkpoint = verified.checkpoint_path
        parent_before = sha256_file(parent_checkpoint)
        result["parent_checkpoint"] = {
            "path": str(parent_checkpoint),
            "before": "sha256:" + parent_before,
            "after": None,
            "expected": "sha256:" + verified.checkpoint_sha256,
        }

        model_dir = Path(result["artifacts"]["model"])
        train_report_path = evidence / "train_report.json"
        train_job = {
            "mode": "train",
            "continuation": True,
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "profile": str(verified.profile_path),
            "train": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "validation": str(verified.validation_path),
            "resume": str(parent_checkpoint),
            "from_baseline": None,
            "epochs": int(configuration["epochs"]),
            "learning_rate": float(learning_rate),
            "output": str(model_dir),
            "report_path": str(train_report_path),
            "stage_id": "d0-3-{}-lr{}".format(slug, learning_rate),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "expected": {
                "profile_sha256": verified.profile_sha256,
                "train_sha256": verified.train_member_sha256,
                "validation_sha256": verified.validation_sha256,
                "parent_checkpoint_sha256": verified.checkpoint_sha256,
                "parent_steps": verified.steps,
                "parent_epochs": verified.epochs,
                "steps": verified.steps + int(configuration["expected_step_increment"]),
                "epochs": verified.epochs + int(configuration["epochs"]),
                "batch_size": int(verified.profile["batch_size"]),
                "seed": verified.seed,
                "hidden": verified.hidden,
                "parameter_count": verified.parameter_count,
                "train_rows": verified.train_rows,
                "validation_rows": verified.validation_rows,
                "classes": verified.classes,
                "source_sha256": verified.source_sha256,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "train_job.json", train_job)
        train_run = _run_worker("train", evidence / "train_job.json", args, src_root)
        (evidence / "train_worker.stdout.log").write_text(
            train_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "train_worker.stderr.log").write_text(
            train_run["stderr"], encoding="utf-8", errors="replace"
        )
        train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
        result["train_worker"] = {"returncode": train_run["returncode"], "seconds": train_run["seconds"]}
        if train_report.get("status") != "OK":
            raise RuntimeError(
                "continuation worker reported {}: {}".format(
                    train_report.get("status"), train_report.get("error")
                )
            )
        result["train_report"] = train_report["report"]
        result["parent_state"] = train_report.get("parent")
        result["candidate_state"] = train_report.get("candidate_state")
        result["checkpoint_reload"] = train_report.get("reload")
        result["training_seconds"] = train_report["training_seconds"]
        result["train_worker_environment"] = train_report["environment"]
        candidate_sha = train_report["checkpoint_sha256"]
        result["candidate_checkpoint"] = {
            "path": str(model_dir / "checkpoint.npz"),
            "sha256": "sha256:" + candidate_sha,
        }
        parent_after = sha256_file(parent_checkpoint)
        result["parent_checkpoint"]["after"] = "sha256:" + parent_after
        if parent_after != parent_before:
            raise RuntimeError("official parent checkpoint changed during continuation")

        # Frozen inference of the candidate on the public validation member.
        records = read_validation_records(verified.validation_path)
        ids = [row["id"] for row in records]
        requests_path = Path(result["artifacts"]["requests"])
        _write_jsonl(
            requests_path,
            ({"task": verified.task_type, "inputs": row["inputs"]} for row in records),
        )
        predict_report_path = evidence / "predict_report.json"
        predict_job = {
            "mode": "predict",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "checkpoint": str(model_dir / "checkpoint.npz"),
            "profile": str(verified.profile_path),
            "requests": str(requests_path),
            "predictions_out": result["artifacts"]["raw"],
            "report_path": str(predict_report_path),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "request_rows": len(ids),
            "fixed_indices": fixed_sample_indices(len(ids)),
            "tolerance": args.tolerance,
            "expected": {
                "hidden": verified.hidden,
                "parameter_count": verified.parameter_count,
                "steps": verified.steps + int(configuration["expected_step_increment"]),
                "epochs": verified.epochs + int(configuration["epochs"]),
                "seed": verified.seed,
                "checkpoint_sha256": candidate_sha,
                "profile_sha256": verified.profile_sha256,
                "source_sha256": verified.source_sha256,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "predict_job.json", predict_job)
        predict_run = _run_worker("predict", evidence / "predict_job.json", args, src_root)
        (evidence / "predict_worker.stdout.log").write_text(
            predict_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "predict_worker.stderr.log").write_text(
            predict_run["stderr"], encoding="utf-8", errors="replace"
        )
        predict_report = json.loads(predict_report_path.read_text(encoding="utf-8"))
        if predict_report.get("status") != "OK":
            raise RuntimeError(
                "prediction worker reported {}: {}".format(
                    predict_report.get("status"), predict_report.get("error")
                )
            )
        if not predict_report["row_vs_batch"]["pass"]:
            raise RuntimeError("row-wise and batch prediction entry points disagree")
        result["predict_worker"] = {"returncode": predict_run["returncode"],
                                    "seconds": predict_run["seconds"]}
        result["predict_seconds"] = predict_report["timing"]["predict_seconds"]
        result["worker_environment"] = predict_report["environment"]
        result["row_vs_batch"] = predict_report["row_vs_batch"]
        result["blas_env"] = predict_report["environment"].get("blas_env")

        raw_rows = _read_jsonl(Path(result["artifacts"]["raw"]))
        if len(raw_rows) != len(ids):
            raise RuntimeError(
                "raw prediction rows {} != validation rows {}".format(len(raw_rows), len(ids))
            )
        sealed = []
        for index, (identity, row) in enumerate(zip(ids, raw_rows)):
            if not isinstance(row, dict) or set(row) != {"outputs"}:
                raise RuntimeError("raw prediction line {} must contain only outputs".format(index + 1))
            sealed.append({"id": identity, "outputs": row["outputs"]})
        sealed_path = Path(result["artifacts"]["sealed"])
        _write_jsonl(sealed_path, sealed)
        sealed_sha = sha256_file(sealed_path)
        result["prediction"] = {
            "rows": len(ids),
            "requests_sha256": sha256_file(requests_path),
            "raw_sha256": predict_report["predictions"]["raw_sha256"],
            "sealed_sha256": sealed_sha,
            "ids_sha256": sha256_bytes(json.dumps(ids, ensure_ascii=False).encode("utf-8")),
            "reference_sealed_sha256": reference["sha256"],
        }

        paired_report_path = evidence / "paired_comparison.json"
        paired_job = {
            "mode": "paired",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "validation": str(verified.validation_path),
            "reference_sealed": str(reference["sealed"]),
            "candidate_sealed": str(sealed_path),
            "report_path": str(paired_report_path),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "tolerance": args.tolerance,
            "expected": {
                "validation_sha256": verified.validation_sha256,
                "reference_sealed_sha256": reference["sha256"],
                "candidate_sealed_sha256": sealed_sha,
                "rows": verified.validation_rows,
                "numpy_version": NUMPY_LOCK,
                "python_min": list(PYTHON_MIN),
                "python_max": list(PYTHON_MAX),
            },
        }
        _write_json(evidence / "paired_job.json", paired_job)
        paired_run = _run_worker("paired", evidence / "paired_job.json", args, src_root)
        (evidence / "paired_worker.stdout.log").write_text(
            paired_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "paired_worker.stderr.log").write_text(
            paired_run["stderr"], encoding="utf-8", errors="replace"
        )
        paired_report = json.loads(paired_report_path.read_text(encoding="utf-8"))
        result["paired_worker"] = {"returncode": paired_run["returncode"],
                                   "seconds": paired_run["seconds"]}
        if paired_report.get("status") != "OK":
            raise RuntimeError(
                "paired analysis reported {}: {}".format(
                    paired_report.get("status"), paired_report.get("error")
                )
            )
        result["paired_seconds"] = paired_run["seconds"]
        result["paired_report_path"] = str(paired_report_path)
        result["reference"] = paired_report["reference"]
        result["candidate"] = paired_report["candidate"]
        result["paired"] = paired_report["paired"]
        result["paired_delta"] = paired_report["delta"]
        result["groups"] = paired_report["groups"]

        decision = decide_candidate(
            slug, paired_report, protocol["thresholds"][slug], protocol_sha
        )
        result["decision"] = decision
        _write_json(evidence / "decision.json", decision)

        expected_steps = verified.steps + int(configuration["expected_step_increment"])
        expected_epochs = verified.epochs + int(configuration["epochs"])
        checks = {
            "parent_sha_verified_before": parent_before == verified.checkpoint_sha256,
            "parent_unchanged_after": parent_after == parent_before,
            "step_increment_exact": train_report["report"]["final_steps"] == expected_steps,
            "epochs_increment_exact": train_report["report"]["final_epochs"] == expected_epochs,
            "resumed_from_official_parent": train_report.get("continuation") is True
            and train_report["parent"]["sha256"] == "sha256:" + verified.checkpoint_sha256,
            "adam_and_normalization_preserved": train_report["candidate_state"]["mean_sha256"]
            == train_report["parent"]["state"]["mean_sha256"]
            and train_report["candidate_state"]["scale_sha256"]
            == train_report["parent"]["state"]["scale_sha256"]
            and train_report["candidate_state"]["target_mean"]
            == train_report["parent"]["state"]["target_mean"]
            and train_report["candidate_state"]["target_scale"]
            == train_report["parent"]["state"]["target_scale"],
            "candidate_reloaded": bool(train_report["reload"]["loaded"]),
            "row_vs_batch_pass": bool(predict_report["row_vs_batch"]["pass"]),
            "sealed_digest_verified": bool(
                paired_report["alignment"]["sealed_sha256_verified_from_read_bytes"]
            ),
            "paired_alignment_rows": paired_report["alignment"]["n_samples"]
            == verified.validation_rows,
            "reference_sha_unchanged": reference["sha256"] == reference_input["sealed_sha256"],
        }
        result["checks"] = checks
        if not all(checks.values()):
            raise RuntimeError(
                "D0-3 acceptance checks failed: "
                + ", ".join(key for key, value in checks.items() if not value)
            )
        result["status"] = "PASS"
    except Exception as exc:  # noqa: BLE001 - failure evidence must be retained
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(evidence / "failure.json", {
            "stage": "d0-3",
            "task_key": result["task_key"],
            "task_slug": result["task_slug"],
            "learning_rate": result["learning_rate"],
            "experiment_id": experiment_id,
            "captured_at": utc_now(),
            **result["error"],
        })

    result["wall_seconds"] = time.monotonic() - started
    result["runner_peak_memory_bytes"] = peak_rss_bytes()
    result["runner_peak_memory_mb"] = memory_mb(result["runner_peak_memory_bytes"])
    if not result.get("blas_env"):
        result["blas_env"] = blas_thread_env()
    _write_json(evidence / "run_summary.json", result)
    return result


def _candidate_conclusion(result: Dict[str, Any]) -> str:
    if result.get("status") != "PASS":
        return "FAILED: {}".format((result.get("error") or {}).get("message", "unknown failure"))
    decision = result.get("decision") or {}
    train_report = result.get("train_report") or {}
    primary = decision.get("primary") or {}
    text = (
        "PASS: controlled continuation from the official checkpoint completed 1 epoch; "
        "steps {} -> {}, epochs {} -> {}; learning_rate={}; batch_size={}; decision {} ({}). "
        "Official parent checkpoint unchanged; candidate reloaded; sealed predictions digest-verified; "
        "paired against D0-1 on the same {} validation samples.".format(
            train_report.get("initial_steps"), train_report.get("final_steps"),
            train_report.get("initial_epochs"), train_report.get("final_epochs"),
            train_report.get("learning_rate"), train_report.get("batch_size"),
            decision.get("status"), _pair_decision_text(decision),
            (result.get("prediction") or {}).get("rows"),
        )
    )
    insufficiency = (decision.get("flags") or {}).get("evidence_insufficient") or []
    if insufficiency:
        text += " Evidence-insufficient groups: {}.".format(
            ", ".join(str(item.get("group")) for item in insufficiency)
        )
    return text


def record_candidate(
    result: Dict[str, Any],
    verified: Optional[Dict[str, Any]],
    protocol: Dict[str, Any],
    protocol_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    out_dir = Path(result["out_dir"])
    verified_data = verified or result.get("verified") or {}
    slug = result["task_slug"]
    train_report = result.get("train_report") or {}
    candidate = result.get("candidate") or {}
    reference = result.get("reference") or {}
    decision = result.get("decision") or {}
    prediction = result.get("prediction") or {}
    parent = result.get("parent_checkpoint") or {}
    candidate_checkpoint = result.get("candidate_checkpoint") or {}
    worker_env = result.get("train_worker_environment") or result.get("worker_environment") or {}
    model_dir = Path(result["artifacts"]["model"])

    dataset = None
    model_config = None
    training_config = None
    model_version = None
    seed = None
    if verified_data:
        dataset = "{}:{} ({}); {}:{} ({})".format(
            verified_data["zip"]["name"], verified_data["train"]["member"],
            verified_data["train"]["sha256"], verified_data["zip"]["name"],
            verified_data["validation"]["member"], verified_data["validation"]["sha256"],
        )
        model_config = {
            "task_key": verified_data["task_key"],
            "task_slug": verified_data["task_slug"],
            "task_type": verified_data["task_type"],
            "unit": verified_data["unit"],
            "profile": verified_data["profile"]["content"],
            "profile_sha256": verified_data["profile"]["sha256"],
            "classes": verified_data["classes"],
            "hidden": verified_data["hidden"],
            "parameter_count": verified_data["parameter_count"],
            "feature_count": verified_data["feature_schema"]["count"],
            "feature_schema_sha256": verified_data["feature_schema"]["sha256"],
            "source_sha256": verified_data["source_sha256"],
            "initialization": "packaged train_run resume=official checkpoint.npz "
                              "(preserves Adam moments, normalization, seed and cumulative steps)",
            "parent_checkpoint_sha256": verified_data["checkpoint"]["sha256"],
            "d0_2_weights_used": False,
            "old_gas_logistic_model_used": False,
        }
        training_config = {
            "executed": True,
            "stage_id": "d0-3-{}-lr{}".format(slug, result["learning_rate"]),
            "from_baseline": False,
            "resume": True,
            "epochs": int(train_report.get("configuration", {}).get("requested_epochs") or 1),
            "learning_rate": train_report.get("learning_rate"),
            "batch_size": train_report.get("batch_size"),
            "parent_checkpoint_sha256": verified_data["checkpoint"]["sha256"],
            "initial_steps": train_report.get("initial_steps"),
            "initial_epochs": train_report.get("initial_epochs"),
            "final_steps": train_report.get("final_steps"),
            "final_epochs": train_report.get("final_epochs"),
            "actual_consumed_samples": verified_data["train"]["rows"],
            "steps_increment": (train_report.get("final_steps") or 0)
            - (train_report.get("initial_steps") or 0),
            "training_seconds": result.get("training_seconds"),
            "d0_1_reference_experiment_id": (protocol["inputs"][slug]["d0_1_reference"]["experiment_id"]),
            "protocol_sha256": result["protocol_sha256"],
            "reference_configuration": train_report.get("configuration"),
        }
        model_version = "d0-3-{}-{}".format(
            slug, (candidate_checkpoint.get("sha256") or "sha256:")[7:19]
        )
        seed = verified_data["seed"]

    validation_metrics = None
    if candidate:
        validation_metrics = {
            "rows": prediction.get("rows"),
            "unit": verified_data.get("unit"),
            "actual": _view(candidate, slug),
            "d0_1_reference": _view(reference, slug),
            "delta": (result.get("paired_delta") or {}).get("overall"),
            "decision": decision.get("status"),
            "decision_conclusion": decision.get("conclusion"),
            "key_group_regressions": (decision.get("flags") or {}).get("key_group_regressions"),
            "evidence_insufficient": (decision.get("flags") or {}).get("evidence_insufficient"),
            "risk_flags": (decision.get("flags") or {}).get("risk_flags"),
        }

    config = {
        "dataset": dataset,
        "data_scope": (
            "D0-3 controlled continuation: packaged public train member for one epoch of "
            "gradient updates from the official checkpoint, packaged public validation for "
            "paired evaluation. No D0-2 weights, no old gas model, no D1-Dn data."
        ),
        "initial_checkpoint_sha256": parent.get("before"),
        "model_config": model_config,
        "training_config": training_config,
        "model_version": model_version,
        "seed": seed,
        "validation_metrics": validation_metrics,
        "runtime_seconds": result.get("wall_seconds"),
        "resources": {
            "cpu_threads_requested": 1,
            "blas_env": result.get("blas_env") or blas_thread_env(),
            "train_worker": {
                "python_version": worker_env.get("python_version"),
                "numpy_version": worker_env.get("numpy_version"),
                "platform": worker_env.get("platform"),
                "machine": worker_env.get("machine"),
                "cpu_count": worker_env.get("cpu_count"),
                "peak_memory_bytes": worker_env.get("peak_memory_bytes"),
                "peak_memory_mb": memory_mb(worker_env.get("peak_memory_bytes")),
            },
            "training_seconds": result.get("training_seconds"),
            "predict_seconds": result.get("predict_seconds"),
            "paired_seconds": result.get("paired_seconds"),
            "runner_peak_memory_bytes": result.get("runner_peak_memory_bytes"),
            "runner_peak_memory_mb": result.get("runner_peak_memory_mb"),
        },
        "artifact_sha256": {
            "official_parent_before": parent.get("before"),
            "official_parent_after": parent.get("after"),
            "official_parent_expected": parent.get("expected"),
            "candidate_checkpoint": candidate_checkpoint.get("sha256"),
            "candidate_training_json": _safe_file_sha(model_dir / "training.json"),
            "candidate_history_jsonl": _safe_file_sha(model_dir / "history.jsonl"),
            "train": (verified_data.get("train") or {}).get("sha256"),
            "validation": (verified_data.get("validation") or {}).get("sha256"),
            "profile": (verified_data.get("profile") or {}).get("sha256"),
            "predict_requests": prediction.get("requests_sha256"),
            "predictions_raw": prediction.get("raw_sha256"),
            "predictions_sealed": prediction.get("sealed_sha256"),
            "reference_sealed": prediction.get("reference_sealed_sha256"),
            "ids": prediction.get("ids_sha256"),
            "protocol": result.get("protocol_sha256"),
        },
        "decision": decision,
        "protocol": {
            "path": result.get("protocol_path"),
            "sha256": result.get("protocol_sha256"),
            "registered_at": result.get("registered_at"),
            "version": protocol.get("protocol_version"),
        },
        "conclusion": _candidate_conclusion(result),
    }
    tags = ["d0-3", slug, "lr-{}".format(result["learning_rate"]),
            "controlled-continuation", "paired", "offline"]
    description = (
        "D0-3 controlled continuation from the official checkpoint for {} at learning "
        "rate {} (1 epoch), paired against the D0-1 frozen reference.".format(
            slug, result["learning_rate"]
        )
    )

    def emit(sdk: Any) -> None:
        payload: Dict[str, Any] = {
            "d0-3/learning_rate": float(result["learning_rate"]),
            "d0-3/final_steps": int(train_report.get("final_steps") or 0),
            "d0-3/steps_increment": int((train_report.get("final_steps") or 0)
                                        - (train_report.get("initial_steps") or 0)),
            "d0-3/training_seconds": float(result.get("training_seconds") or 0.0),
            "d0-3/decision_improved": int(decision.get("status") == "IMPROVED"),
            "d0-3/decision_regressed": int(decision.get("status") == "REGRESSED"),
        }
        for key, value in _view(candidate, slug).items():
            payload["d0-3/candidate/{}".format(key)] = float(value)
            if key in _view(reference, slug):
                payload["d0-3/delta/{}".format(key)] = float(value) - float(_view(reference, slug)[key])
        sdk.log(payload)

    mode = None if args.record_mode == "offline" else "none"
    status = swanlab_routing.log_new(
        result["experiment_id"],
        out_dir,
        config=config,
        mode=mode,
        tags=tags,
        description=description,
        emit=emit,
    )
    (out_dir / "evidence" / "record.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return status


def _print_table(results: List[Dict[str, Any]], record_mode: str) -> None:
    print("")
    print("D0-3 first-round paired controlled continuation (1 epoch from the official checkpoint)")
    print("-" * 158)
    print(
        "{:<8} {:>9} {:<42} {:>12} {:>13} {:>13} {:>12} {:>18} {}".format(
            "task", "lr", "experiment_id", "steps", "reference", "candidate", "delta", "decision", "verdict"
        )
    )
    for result in results:
        train_report = result.get("train_report") or {}
        primary = (result.get("decision") or {}).get("primary") or {}
        verdict = "PASS" if result.get("status") == "PASS" and _record_ok(
            result, record_mode
        ) else "FAIL"
        print(
            "{:<8} {:>9} {:<42} {:>12} {:>13.6g} {:>13.6g} {:>12.3e} {:>18} {}".format(
                result["task_slug"],
                "{:.4g}".format(result["learning_rate"]),
                result["experiment_id"],
                "{}->{}".format(train_report.get("initial_steps"), train_report.get("final_steps")),
                float(primary.get("reference", float("nan"))),
                float(primary.get("candidate", float("nan"))),
                float(primary.get("delta", float("nan"))),
                (result.get("decision") or {}).get("status", "FAIL"),
                verdict,
            )
        )
    print("-" * 158)


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", default=os.environ.get("ZHIXUN_BASELINE_ZIP_DIR"))
    parser.add_argument(
        "--baseline-root",
        default=os.environ.get("ZHIXUN_BASELINE_ROOT") or str(DEFAULT_BASELINE_ROOT),
    )
    parser.add_argument(
        "--worker-python",
        default=os.environ.get("ZHIXUN_BASELINE_PYTHON") or str(DEFAULT_WORKER),
    )
    parser.add_argument("--tasks", default=",".join(TASK_SLUG_ORDER))
    parser.add_argument("--learning-rates", default=None,
                        help="Optional comma-separated override; must be a subset of the registered matrix")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--register-protocol", action="store_true")
    parser.add_argument("--force-protocol", action="store_true")
    parser.add_argument("--tolerance", type=float, default=NUMERIC_TOLERANCE)
    parser.add_argument("--record-mode", choices=("offline", "none"), default=RECORD_MODE_DEFAULT)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)

    requested = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in requested if item not in TASK_SLUG_ORDER]
    if unknown or not requested:
        parser.error("--tasks accepts a subset of {}".format(",".join(TASK_SLUG_ORDER)))
    ordered_slugs = [slug for slug in TASK_SLUG_ORDER if slug in requested]
    if not args.zip_dir:
        parser.error(
            "--zip-dir is required (or set ZHIXUN_BASELINE_ZIP_DIR): directory holding "
            "cpu-a-guide-20261110-v1.zip, cpu-b-rul-20261110-v1.zip, cpu-c-guide-20261110-v1.zip"
        )
    zip_dir = Path(args.zip_dir).resolve()
    baseline_root = Path(args.baseline_root).resolve()
    args.worker_python = Path(args.worker_python).resolve()
    src_root = (REPO_ROOT / "src").resolve()
    try:
        manifest = load_manifest()
        worker_info = _preflight_worker(args.worker_python)
        swanlab_info = _preflight_swanlab() if args.record_mode != "none" else {"version": None}
    except InputVerificationError as exc:
        print("PREFLIGHT FAILED: {}".format(exc))
        return 2
    print(
        "Preflight OK: manifest={} worker_python={} numpy={} swanlab={} record_mode={}".format(
            manifest["contract_version"], worker_info["python"], worker_info["numpy"],
            swanlab_info.get("version"), args.record_mode,
        )
    )

    if args.register_protocol:
        try:
            path, protocol = register_protocol(manifest, args, zip_dir, baseline_root)
        except InputVerificationError as exc:
            print("PROTOCOL REGISTRATION FAILED: {}".format(exc))
            return 2
        print("Registered D0-3 protocol: {}".format(path))
        print("protocol sha256: {}".format(sha256_file(path)))
        for candidate in protocol["candidates"]:
            print(
                "  {:<8} lr={:<8} epochs={} batch={} steps {}->{}".format(
                    candidate["task_slug"], candidate["learning_rate"], candidate["epochs"],
                    candidate["batch_size"], candidate["expected_final_steps"]
                    - candidate["expected_step_increment"], candidate["expected_final_steps"],
                )
            )
        return 0

    try:
        protocol_path, protocol = load_protocol(args.protocol)
    except InputVerificationError as exc:
        print("PROTOCOL ERROR: {}".format(exc))
        return 2
    print(
        "Loaded D0-3 protocol: {} (sha256 {})".format(protocol_path, sha256_file(protocol_path))
    )
    allowed = {
        (item["task_slug"], float(item["learning_rate"])) for item in protocol["candidates"]
    }
    selected: List[Tuple[str, float]] = []
    for slug in ordered_slugs:
        rates = [float(item["learning_rate"]) for item in protocol["candidates"]
                 if item["task_slug"] == slug]
        if args.learning_rates:
            requested_rates = [float(item) for item in args.learning_rates.split(",") if item.strip()]
            for rate in requested_rates:
                if (slug, rate) not in allowed:
                    parser.error("learning rate {} is not registered for {}".format(rate, slug))
                rates = [rate for rate in rates if rate in requested_rates]
        for rate in sorted(rates):
            selected.append((slug, rate))
    if not selected:
        parser.error("no registered candidate selected")

    started = time.monotonic()
    results: List[Dict[str, Any]] = []
    for slug, learning_rate in selected:
        result = execute_candidate(
            manifest, protocol, protocol_path, slug, learning_rate, args,
            src_root, zip_dir, baseline_root,
        )
        results.append(result)
        print(
            "[{}] {} lr={} steps={} experiment={} decision={} error={}".format(
                result["status"], slug, learning_rate,
                (result.get("train_report") or {}).get("final_steps"),
                result["experiment_id"],
                (result.get("decision") or {}).get("status"),
                (result.get("error") or {}).get("message"),
            )
        )
        try:
            status = record_candidate(result, result.get("verified"), protocol, protocol_path, args)
        except Exception as exc:  # noqa: BLE001 - recording evidence is retained
            status = {
                "configured_stage": "d0-3",
                "requested_mode": args.record_mode,
                "run_status": "FAILED",
                "sync_status": "LOCAL_ONLY",
                "swanlab_run_id": None,
                "error": "{}: {}".format(type(exc).__name__, exc),
            }
            _write_json(
                Path(result["out_dir"]) / "evidence" / "record_failure.json",
                {"error_type": type(exc).__name__, "message": str(exc),
                 "traceback": traceback.format_exc()},
            )
        result["record"] = status
        print(
            "  recorded {} -> {} mode={} run_id={} sync={}".format(
                result["experiment_id"], status.get("run_status"), status.get("mode"),
                status.get("swanlab_run_id"), status.get("sync_status"),
            )
        )

    _print_table(results, args.record_mode)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        by_task.setdefault(result["task_slug"], []).append(result)
    recommendations = {
        slug: _task_recommendation(slug, by_task.get(slug, []), protocol)
        for slug in ordered_slugs
    }
    acceptance_pass = all(
        result.get("status") == "PASS" and _record_ok(result, args.record_mode)
        for result in results
    )
    summary = {
        "stage": "d0-3",
        "generated_at": utc_now(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "protocol_registered_at": protocol.get("registered_at"),
        "manifest": "configs/m0/manifest.v1.json",
        "contract_version": manifest["contract_version"],
        "zip_dir": str(zip_dir),
        "baseline_root": str(baseline_root),
        "worker": worker_info,
        "swanlab": swanlab_info,
        "record_mode": args.record_mode,
        "tolerance": args.tolerance,
        "results": results,
        "recommendations": recommendations,
        "acceptance_pass": bool(acceptance_pass),
        "elapsed_seconds": time.monotonic() - started,
    }
    summary_path = D0_3_ROOT / "summary-{}.json".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    _write_json(summary_path, summary)
    print("")
    for slug, recommendation in recommendations.items():
        print("Recommendation {}: {} (lr={}) — {}".format(
            slug, recommendation["recommendation"], recommendation.get("learning_rate"),
            recommendation.get("basis"),
        ))
    print("Summary: {}".format(summary_path))
    print("ACCEPTANCE: {}".format("PASS" if acceptance_pass else "FAIL"))
    return 0 if acceptance_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
