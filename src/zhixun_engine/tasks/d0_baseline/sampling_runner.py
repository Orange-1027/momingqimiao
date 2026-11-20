"""D0-3 supplement: capped balanced-sampling controls for gas and bearing.

Two paired candidates are run with the same training budget as their accepted
first-round counterparts:

* gas: original sampling vs capped class-balanced sampling (lr 0.001, 1 epoch, 4 steps);
* bearing: original snapshot sampling vs capped bearing-balanced sampling
  (lr 0.0003, 1 epoch, 55 steps).

Sampling weights are computed only from the packaged ``public/train.jsonl``;
device ids are used only for grouping. Both candidates start from the official
original checkpoint and keep Adam, normalization, seed and cumulative steps.
The sampler-disabled path is verified to reproduce the accepted first-round
control checkpoint and sealed predictions exactly. Evaluation thresholds and the
sampling formula are registered in a separate supplement protocol before any
candidate training. Engine (lr 0.0002, 1 epoch) is left untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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
    TASK_SLUGS,
)
from zhixun_engine.tasks.d0_baseline.manifest import (
    REPO_ROOT,
    InputVerificationError,
    fixed_sample_indices,
    load_manifest,
    read_validation_records,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.runner import (
    DEFAULT_BASELINE_ROOT,
    DEFAULT_WORKER,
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
from zhixun_engine.tasks.d0_baseline.sampling import (
    balanced_weights,
    expected_counts,
    expected_duplication,
    group_counts,
    sample_probabilities,
)
from zhixun_engine.tasks.d0_baseline.telemetry import blas_thread_env, memory_mb, peak_rss_bytes
from zhixun_engine.tasks.d0_baseline.train_runner import _find_d0_1_reference, _safe_file_sha

D0_3_ROOT = REPO_ROOT / "outputs" / "experiments" / "d0-3"
WORK_ROOT = REPO_ROOT / "outputs" / "d0-3"
VERIFICATION_ROOT = WORK_ROOT / "verification"
SUPPLEMENT_VERSION = "d0-3-supplement/2026-11-11-v1"
RECORD_MODE_DEFAULT = "offline"

MATRIX = {
    "gas": {
        "task_key": "A",
        "strategy": "class_balanced",
        "seed": 42001,
        "cap": 2.0,
        "learning_rate": 0.001,
        "epochs": 1,
        "expected_step_increment": 4,
    },
    "bearing": {
        "task_key": "B",
        "strategy": "bearing_balanced",
        "seed": 42002,
        "cap": 3.0,
        "learning_rate": 0.0003,
        "epochs": 1,
        "expected_step_increment": 55,
    },
}

ENGINE_FIXED = {
    "task_slug": "engine",
    "learning_rate": 0.0002,
    "epochs": 1,
    "note": "kept as the accepted first-round 1-epoch candidate; no supplement run",
}

SUPPLEMENT_RULES = (
    "Gas: compare the capped class-balanced candidate with the accepted first-round "
    "original-sampling control (same lr=0.001, 1 epoch, 4 steps) paired on the same "
    "validation rows. Primary = fixed six-class Macro-F1. The balanced recipe is judged "
    "worth carrying into later simulation if (delta Macro-F1 >= +0.001 OR delta "
    "Acetaldehyde recall >= +0.10) AND delta Macro-F1 >= -0.002 AND no class with "
    "support >= 30 loses more than 0.05 recall. Toluene (5 rows) is still recorded as "
    "evidence-insufficient by the original rule, so the D0 start remains the official "
    "original checkpoint. Bearing: compare the capped bearing-balanced candidate with the "
    "accepted first-round original-sampling control (same lr=0.0003, 1 epoch, 55 steps). "
    "Report overall minute RMSE/MAE, per-bearing RMSE, the equal-weight mean of per-bearing "
    "RMSE (new registered auxiliary metric), and Bearing1_4 separately. The recipe is worth "
    "carrying forward if (equal-weight mean RMSE improves >= 2% OR overall RMSE improves "
    ">= 1%) AND Bearing1_4 RMSE does not worsen by more than 2% AND overall RMSE does not "
    "worsen by more than 1%. Because Bearing1_4 (122 rows) and Bearing2_4 (42 rows) remain "
    "below the original key-group minimum support of 200, the D0 start stays the official "
    "original checkpoint when evidence is insufficient. Dominance check: the share of the "
    "overall MSE change contributed by each validation bearing is reported; a gain is "
    "'still dominated by Bearing3_4' when its contribution share exceeds 50%."
)


def _train_groups_from_zip(verified) -> List[str]:
    path = verified.baseline_dir / verified.member_sha256["train"]["member"]
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if verified.task_slug == "gas":
        return [row["answer"] for row in rows]
    return [row["meta"]["bearing"] for row in rows]


def _distribution_profile(groups: List[str], cap: float, draws: int) -> Dict[str, Any]:
    counts = group_counts(groups)
    weights = balanced_weights(counts, cap)
    probabilities = sample_probabilities(groups, weights)
    expected = expected_counts(counts, weights, draws)
    duplication = expected_duplication(counts, weights, draws)
    return {
        "training_rows": len(groups),
        "groups": len(counts),
        "cap": cap,
        "draws": draws,
        "group_table": {
            name: {
                "train_rows": counts[name],
                "train_share": counts[name] / len(groups),
                "raw_weight": len(groups) / (len(counts) * counts[name]),
                "capped_weight": weights[name],
                "expected_draws": expected[name],
                "expected_share": expected[name] / draws,
                "expected_duplication": duplication[name],
            }
            for name in sorted(counts)
        },
    }


def _find_control(slug: str, learning_rate: float) -> Dict[str, Any]:
    """Locate the accepted first-round original-sampling control and verify its sealed bytes."""

    task_root = D0_3_ROOT / slug
    matches = []
    if task_root.is_dir():
        for run_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
            experiment_file = run_dir / "experiment.json"
            sealed = run_dir / "artifacts" / "predictions.sealed.jsonl"
            if not experiment_file.is_file() or not sealed.is_file():
                continue
            experiment = json.loads(experiment_file.read_text(encoding="utf-8"))
            training = experiment.get("training_config") or {}
            model_config = experiment.get("model_config") or {}
            # Only the accepted first-round original-sampling candidates qualify.
            if model_config.get("sampler") == "capped_balanced_v1" or "sampling" in training:
                continue
            try:
                candidate_lr = float(training.get("learning_rate"))
            except (TypeError, ValueError):
                continue
            if abs(candidate_lr - learning_rate) > 1e-15:
                continue
            recorded = (experiment.get("artifact_sha256") or {}).get("predictions_sealed")
            if not recorded:
                continue
            read_verified_bytes(sealed, recorded, "first-round control sealed predictions")
            matches.append({
                "experiment_id": experiment.get("experiment_id") or run_dir.name,
                "run_dir": str(run_dir),
                "sealed_path": str(sealed),
                "sealed_sha256": recorded,
                "learning_rate": candidate_lr,
                "candidate_checkpoint_sha256": (
                    experiment.get("artifact_sha256") or {}
                ).get("candidate_checkpoint"),
                "recorded_metrics": experiment.get("validation_metrics"),
            })
    if len(matches) != 1:
        raise InputVerificationError(
            "expected exactly one accepted first-round control for {} lr {}; found {}".format(
                slug, learning_rate, [item["experiment_id"] for item in matches]
            )
        )
    return matches[0]


def _reference_paired(
    verified,
    reference_sealed: Path,
    reference_sha: str,
    candidate_sealed: Path,
    candidate_sha: str,
    args: argparse.Namespace,
    src_root: Path,
    report_path: Path,
) -> Dict[str, Any]:
    job = {
        "mode": "paired",
        "task_key": verified.task_key,
        "task_slug": verified.task_slug,
        "task_type": verified.task_type,
        "unit": verified.unit,
        "baseline_dir": str(verified.baseline_dir),
        "validation": str(verified.validation_path),
        "reference_sealed": str(reference_sealed),
        "candidate_sealed": str(candidate_sealed),
        "report_path": str(report_path),
        "classes": verified.classes,
        "feature_paths": verified.feature_paths,
        "tolerance": args.tolerance,
        "expected": {
            "validation_sha256": verified.validation_sha256,
            "reference_sealed_sha256": reference_sha,
            "candidate_sealed_sha256": candidate_sha,
            "rows": verified.validation_rows,
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        },
    }
    job_path = report_path.with_suffix(".job.json")
    _write_json(job_path, job)
    _run_worker("paired", job_path, args, src_root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "OK":
        raise RuntimeError("paired analysis failed: {}".format(report.get("error")))
    return report


def _equal_weight_mean_rmse(table: List[Dict[str, Any]], side: str) -> Optional[float]:
    values = [float(entry[side]["rmse"]) for entry in table]
    if not values:
        return None
    return sum(values) / len(values)


def _bearing_contributions(paired: Dict[str, Any]) -> Dict[str, Any]:
    """Share of the overall MSE change contributed by each validation bearing."""

    table = (paired.get("groups") or {}).get("group") or []
    contributions = []
    total = 0.0
    total_rows = 0
    for entry in table:
        count = int(entry.get("count") or 0)
        ref_rmse = float(entry["reference"]["rmse"])
        cand_rmse = float(entry["candidate"]["rmse"])
        delta_mse = cand_rmse ** 2 - ref_rmse ** 2
        contribution = delta_mse * count
        total += contribution
        total_rows += count
        contributions.append({
            "group": entry["group"],
            "count": count,
            "reference_rmse": ref_rmse,
            "candidate_rmse": cand_rmse,
            "rmse_relative_delta": (cand_rmse - ref_rmse) / ref_rmse,
            "mse_change_contribution": contribution,
        })
    for item in contributions:
        item["share_of_total_mse_change"] = (
            item["mse_change_contribution"] / total if total else None
        )
    ordered = sorted(
        contributions,
        key=lambda item: abs(item["mse_change_contribution"]),
        reverse=True,
    )
    largest = ordered[0] if ordered else None
    return {
        "bearings": contributions,
        "total_mse_change": total,
        "total_rows": total_rows,
        "overall_mse_change": total / total_rows if total_rows else None,
        "largest_contributor": largest["group"] if largest else None,
        "largest_relative_share": largest["share_of_total_mse_change"] if largest else None,
        "gain_dominated_by_bearing3_4": bool(
            largest
            and largest["group"] == "Bearing3_4"
            and largest["mse_change_contribution"] < 0
            and abs(largest["share_of_total_mse_change"] or 0) > 0.5
        ),
    }


def _gas_class_recall(paired: Dict[str, Any]) -> Dict[str, Any]:
    table = paired.get("groups") or []
    result = {}
    for entry in table:
        result[entry["group"]] = {
            "support": entry["support"],
            "reference_recall": entry["reference"]["recall"],
            "candidate_recall": entry["candidate"]["recall"],
            "delta_recall": entry["delta"]["recall"],
        }
    return result


def decide_sampling(
    slug: str,
    paired_control: Dict[str, Any],
    paired_reference: Dict[str, Any],
    protocol_section: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply the pre-registered supplement decision rules."""

    control = paired_control["candidate"]
    reference = paired_control["reference"]
    flags: Dict[str, Any] = {
        "key_group_regressions": [],
        "evidence_insufficient": [],
    }
    if slug == "gas":
        classes = _gas_class_recall(paired_control)
        delta_f1 = float(control["macro_f1_fixed6"]) - float(reference["macro_f1_fixed6"])
        acetaldehyde = classes.get("Acetaldehyde", {})
        acet_delta = acetaldehyde.get("delta_recall")
        for name, entry in classes.items():
            support = int(entry["support"])
            if support < 30:
                flags["evidence_insufficient"].append({
                    "group": name, "support": support,
                    "reason": "support below 30 (original key-group minimum)",
                })
                continue
            if entry["delta_recall"] is not None and entry["delta_recall"] <= -0.05:
                flags["key_group_regressions"].append({
                    "group": name, "support": support,
                    "delta_recall": entry["delta_recall"],
                })
        beneficial = (
            (delta_f1 >= 0.001 or (acet_delta is not None and acet_delta >= 0.10))
            and delta_f1 >= -0.002
            and not flags["key_group_regressions"]
        )
        return {
            "task_slug": "gas",
            "comparison": "balanced class sampling vs accepted first-round original sampling",
            "delta_macro_f1": delta_f1,
            "delta_accuracy": float(control["accuracy"]) - float(reference["accuracy"]),
            "acetaldehyde_recall": acetaldehyde,
            "class_table": classes,
            "bench_vs_d0_1": paired_reference["candidate"]["macro_f1_fixed6"]
            - paired_reference["reference"]["macro_f1_fixed6"],
            "beneficial": bool(beneficial),
            "flags": flags,
            "carry_forward": "YES_WORTH_LATER_SIMULATION" if beneficial else "NO",
            "d0_start": (
                "KEEP_OFFICIAL_ORIGINAL"
                if flags["evidence_insufficient"] or not beneficial
                else "BALANCED_RECIPE_ELIGIBLE"
            ),
            "reason": (
                "balanced sampling improves the targeted gas metrics without key-group "
                "regression, but Toluene has only 5 validation rows so the D0 start stays "
                "the official original checkpoint"
                if beneficial
                else "no registered material benefit over the matched first-round control"
            ),
        }
    if slug == "bearing":
        group_table = (paired_control.get("groups") or {}).get("group") or []
        eq_candidate = _equal_weight_mean_rmse(group_table, "candidate")
        eq_reference = _equal_weight_mean_rmse(group_table, "reference")
        eq_relative = (eq_candidate - eq_reference) / eq_reference if eq_reference else None
        bearing_entries = {entry["group"]: entry for entry in group_table}
        bearing1 = bearing_entries.get("Bearing1_4")
        bearing1_relative = (
            float(bearing1["delta"]["rmse_relative"]) if bearing1 else None
        )
        overall_relative = float(paired_control["delta"]["overall"]["rmse_relative"])
        for name, entry in bearing_entries.items():
            if int(entry["count"]) < 200:
                flags["evidence_insufficient"].append({
                    "group": name, "count": int(entry["count"]),
                    "reason": "count below 200 (original key-group minimum)",
                })
            elif float(entry["delta"]["rmse_relative"]) >= 0.02:
                flags["key_group_regressions"].append({
                    "group": name, "count": int(entry["count"]),
                    "rmse_relative_delta": float(entry["delta"]["rmse_relative"]),
                })
        beneficial = (
            (
                (eq_relative is not None and eq_relative <= -0.02)
                or overall_relative <= -0.01
            )
            and (bearing1_relative is None or bearing1_relative <= 0.02)
            and overall_relative <= 0.01
            and not flags["key_group_regressions"]
        )
        contributions = _bearing_contributions(paired_control)
        return {
            "task_slug": "bearing",
            "comparison": "balanced bearing sampling vs accepted first-round original sampling",
            "overall_rmse": {
                "reference": float(reference["rmse"]),
                "candidate": float(control["rmse"]),
                "relative_delta": overall_relative,
            },
            "overall_mae": {
                "reference": float(reference["mae"]),
                "candidate": float(control["mae"]),
                "delta": float(paired_control["delta"]["overall"]["mae"]),
            },
            "equal_weight_mean_rmse": {
                "reference": eq_reference,
                "candidate": eq_candidate,
                "relative_delta": eq_relative,
            },
            "bearing_table": group_table,
            "bearing1_4_relative_delta": bearing1_relative,
            "contributions": contributions,
            "bench_vs_d0_1": paired_reference["delta"]["overall"],
            "beneficial": bool(beneficial),
            "flags": flags,
            "carry_forward": "YES_WORTH_LATER_SIMULATION" if beneficial else "NO",
            "d0_start": (
                "KEEP_OFFICIAL_ORIGINAL"
                if flags["evidence_insufficient"] or not beneficial
                else "BALANCED_RECIPE_ELIGIBLE"
            ),
            "reason": (
                "balanced bearing sampling improves the registered metrics without "
                "Bearing1_4 worsening, but small-bearing evidence remains insufficient so "
                "the D0 start stays the official original checkpoint"
                if beneficial
                else "no registered material benefit over the matched first-round control"
            ),
        }
    raise ValueError("unsupported task {!r}".format(slug))


def register_supplement_protocol(
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    zip_dir: Path,
    baseline_root: Path,
) -> Tuple[Path, Dict[str, Any]]:
    existing = sorted(D0_3_ROOT.glob("supplement-protocol-*.json"))
    if existing and not args.force_protocol:
        raise InputVerificationError(
            "A D0-3 supplement protocol is already registered ({}). Use "
            "--force-protocol to register a new version before any candidate run.".format(
                existing[-1]
            )
        )
    src_root = (REPO_ROOT / "src").resolve()
    work = WORK_ROOT / "_supplement_protocol"
    work.mkdir(parents=True, exist_ok=True)
    inputs: Dict[str, Any] = {}
    controls: Dict[str, Any] = {}
    for slug, spec in MATRIX.items():
        verified = verify_task(manifest, spec["task_key"], zip_dir, baseline_root)
        groups = _train_groups_from_zip(verified)
        batch_size = int(verified.profile["batch_size"])
        increment = int(math.ceil(verified.train_rows / batch_size))
        if increment != spec["expected_step_increment"]:
            raise InputVerificationError(
                "{} expected increment {} != computed {}".format(
                    slug, spec["expected_step_increment"], increment
                )
            )
        distribution = _distribution_profile(groups, spec["cap"], verified.train_rows)
        control = _find_control(slug, spec["learning_rate"])
        self_report_path = work / "{}_control_reference_paired.json".format(slug)
        self_report = _reference_paired(
            verified,
            Path(control["sealed_path"]), control["sealed_sha256"],
            Path(control["sealed_path"]), control["sealed_sha256"],
            args, src_root, self_report_path,
        )
        control["paired_report_path"] = str(self_report_path)
        control["overall"] = self_report["reference"]
        control["groups"] = self_report["groups"]
        controls[slug] = control
        inputs[slug] = {
            "task_key": spec["task_key"],
            "zip": {"name": verified.zip_name, "sha256": "sha256:" + verified.zip_sha256},
            "official_checkpoint": verified.to_json()["checkpoint"],
            "profile": verified.to_json()["profile"],
            "train_rows": verified.train_rows,
            "validation_rows": verified.validation_rows,
            "batch_size": batch_size,
            "expected_step_increment": increment,
            "parent_steps": verified.steps,
            "parent_epochs": verified.epochs,
            "final_steps": verified.steps + increment,
            "final_epochs": verified.epochs + 1,
            "control_experiment_id": control["experiment_id"],
            "control_sealed_sha256": control["sealed_sha256"],
            "control_candidate_checkpoint_sha256": control["candidate_checkpoint_sha256"],
            "train_distribution": distribution,
        }
    protocol = {
        "protocol_version": SUPPLEMENT_VERSION,
        "stage": "d0-3",
        "supplement": "balanced_sampling",
        "registered_at": utc_now(),
        "statement": (
            "Registered before any supplement sampling candidate training. Both candidates "
            "continue the official original checkpoint for the same budget as their accepted "
            "first-round controls; only the sampling distribution changes. Weights use only "
            "the packaged public train.jsonl; validation is scoring-only. Engine keeps the "
            "accepted lr=0.0002 1-epoch candidate and is not re-run."
        ),
        "manifest": {
            "path": "configs/m0/manifest.v1.json",
            "sha256": sha256_file(REPO_ROOT / "configs" / "m0" / "manifest.v1.json"),
            "contract_version": manifest["contract_version"],
        },
        "fixed_conditions": {
            "model": "packaged NumPy MLP, unchanged structure/loss/optimizer",
            "start": "official original checkpoint.npz (read-only), resume preserves Adam, "
                     "normalization, seed and cumulative steps",
            "per_candidate": {slug: {
                "learning_rate": spec["learning_rate"],
                "epochs": spec["epochs"],
                "batch_size": inputs[slug]["batch_size"],
                "expected_steps": inputs[slug]["final_steps"],
                "expected_epochs": inputs[slug]["final_epochs"],
                "per_epoch_samples": inputs[slug]["train_rows"],
            } for slug, spec in MATRIX.items()},
            "engine_fixed": ENGINE_FIXED,
            "no_change": ["no 3-epoch extension", "no loss change", "no framework change",
                          "no D1-Dn data", "no official ZIP/first-round record modification",
                          "no D0-4 execution"],
        },
        "sampling_formula": {
            "groups": {
                "gas": "six answer classes in public/train.jsonl",
                "bearing": "meta.bearing in public/train.jsonl (device id used for grouping only)",
            },
            "raw_weight": "N / (K * n_g)",
            "capped_weight": "min(raw_weight, cap)",
            "row_probability": "capped_weight(group(row)) / sum over training rows",
            "draw": "numpy default_rng(seed).choice(N, size=N, replace=True, p=row_probability)",
            "per_epoch_samples": "N = packaged train rows (keeps the update-step budget)",
            "determinism": "NumPy 1.26.4, single BLAS thread, registered seed; the sampling plan "
                           "digest is generated in a separate process and must equal the training run",
            "parameters": {
                slug: {
                    "strategy": spec["strategy"],
                    "seed": spec["seed"],
                    "cap": spec["cap"],
                    "draws": inputs[slug]["train_rows"],
                } for slug, spec in MATRIX.items()
            },
        },
        "expected_distribution": {
            slug: inputs[slug]["train_distribution"] for slug in MATRIX
        },
        "controls": controls,
        "supplementary_rules": SUPPLEMENT_RULES,
        "sampler_disabled_verification": {
            "requirement": "running the new path with strategy=none must reproduce the accepted "
                           "first-round control checkpoint SHA-256 and sealed predictions exactly",
            "controls": {
                slug: {
                    "experiment_id": controls[slug]["experiment_id"],
                    "candidate_checkpoint_sha256": controls[slug]["candidate_checkpoint_sha256"],
                    "sealed_sha256": controls[slug]["sealed_sha256"],
                } for slug in MATRIX
            },
        },
    }
    path = D0_3_ROOT / "supplement-protocol-{}.json".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    _write_json(path, protocol)
    return path, protocol


def load_protocol(explicit: Optional[str]) -> Tuple[Path, Dict[str, Any]]:
    if explicit:
        path = Path(explicit).resolve()
    else:
        matches = sorted(D0_3_ROOT.glob("supplement-protocol-*.json"))
        if not matches:
            raise InputVerificationError(
                "No D0-3 supplement protocol registered. Run with --register-protocol first."
            )
        path = matches[-1]
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != SUPPLEMENT_VERSION:
        raise InputVerificationError("Unexpected supplement protocol version")
    return path, protocol


def _sampling_spec(slug: str, draw_rows: int) -> Dict[str, Any]:
    spec = MATRIX[slug]
    return {
        "strategy": spec["strategy"],
        "seed": spec["seed"],
        "cap": spec["cap"],
        "draws": draw_rows,
    }


def _control_checks(control: Dict[str, Any]) -> Dict[str, bool]:
    sealed = Path(control["sealed_path"])
    return {
        "control_sealed_sha_unchanged": sha256_file(sealed) == control["sealed_sha256"],
    }


def execute_candidate(
    manifest: Dict[str, Any],
    protocol: Dict[str, Any],
    protocol_path: Path,
    slug: str,
    args: argparse.Namespace,
    src_root: Path,
    zip_dir: Path,
    baseline_root: Path,
) -> Dict[str, Any]:
    spec = MATRIX[slug]
    task_key = spec["task_key"]
    experiment_id, out_dir = swanlab_routing.new_experiment("d0-3", slug)
    artifacts = out_dir / "artifacts"
    evidence = out_dir / "evidence"
    artifacts.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    started = time.monotonic()
    protocol_sha = sha256_file(protocol_path)
    result: Dict[str, Any] = {
        "stage": "d0-3",
        "supplement": "balanced_sampling",
        "task_key": task_key,
        "task_slug": slug,
        "strategy": spec["strategy"],
        "learning_rate": spec["learning_rate"],
        "epochs": spec["epochs"],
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
    try:
        verify_started = time.monotonic()
        verified = verify_task(manifest, task_key, zip_dir, baseline_root)
        result["verify_seconds"] = time.monotonic() - verify_started
        result["task_type"] = verified.task_type
        result["unit"] = verified.unit
        result["verified"] = verified.to_json()
        _write_json(evidence / "inputs.json", verified.to_json())
        control = _find_control(slug, spec["learning_rate"])
        registered_control = protocol["controls"][slug]
        if control["experiment_id"] != registered_control["experiment_id"]:
            raise RuntimeError("matched first-round control changed after protocol registration")
        if control["sealed_sha256"] != registered_control["sealed_sha256"]:
            raise RuntimeError("matched first-round control sealed digest changed")
        result["control"] = {
            "experiment_id": control["experiment_id"],
            "sealed_sha256": control["sealed_sha256"],
            "candidate_checkpoint_sha256": control["candidate_checkpoint_sha256"],
            "run_dir": control["run_dir"],
        }
        result["control_checks"] = _control_checks(control)
        if not all(result["control_checks"].values()):
            raise RuntimeError("accepted first-round control sealed predictions changed")

        parent_checkpoint = verified.checkpoint_path
        parent_before = sha256_file(parent_checkpoint)
        result["parent_checkpoint"] = {
            "path": str(parent_checkpoint),
            "before": "sha256:" + parent_before,
            "after": None,
            "expected": "sha256:" + verified.checkpoint_sha256,
        }

        model_dir = Path(result["artifacts"]["model"])
        batch_size = int(verified.profile["batch_size"])
        draw_rows = verified.train_rows
        sampling = _sampling_spec(slug, draw_rows)
        expected_final_steps = verified.steps + int(spec["expected_step_increment"])
        expected_final_epochs = verified.epochs + int(spec["epochs"])
        expected_block = {
            "profile_sha256": verified.profile_sha256,
            "train_sha256": verified.train_member_sha256,
            "validation_sha256": verified.validation_sha256,
            "parent_checkpoint_sha256": verified.checkpoint_sha256,
            "parent_steps": verified.steps,
            "parent_epochs": verified.epochs,
            "steps": expected_final_steps,
            "epochs": expected_final_epochs,
            "batch_size": batch_size,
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
        }

        # Sampling plan is generated in its own process before training.
        plan_job = {
            "mode": "sample_plan",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "profile": str(verified.profile_path),
            "train": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "report_path": str(evidence / "sample_plan.json"),
            "classes": verified.classes,
            "sampling": sampling,
            "expected": expected_block,
        }
        _write_json(evidence / "sample_plan_job.json", plan_job)
        plan_run = _run_worker("sample_plan", evidence / "sample_plan_job.json", args, src_root)
        plan_report = json.loads((evidence / "sample_plan.json").read_text(encoding="utf-8"))
        result["sample_plan_worker"] = {"returncode": plan_run["returncode"],
                                        "seconds": plan_run["seconds"]}
        if plan_report.get("status") != "OK":
            raise RuntimeError("sampling plan failed: {}".format(plan_report.get("error")))

        train_job = {
            "mode": "sampled_train",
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
            "epochs": int(spec["epochs"]),
            "learning_rate": float(spec["learning_rate"]),
            "output": str(model_dir),
            "report_path": str(evidence / "train_report.json"),
            "stage_id": "d0-3-supp-{}-{}".format(slug, spec["strategy"]),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "sampling": sampling,
            "expected": expected_block,
        }
        _write_json(evidence / "train_job.json", train_job)
        train_run = _run_worker("sampled_train", evidence / "train_job.json", args, src_root)
        (evidence / "train_worker.stdout.log").write_text(
            train_run["stdout"], encoding="utf-8", errors="replace"
        )
        (evidence / "train_worker.stderr.log").write_text(
            train_run["stderr"], encoding="utf-8", errors="replace"
        )
        train_report = json.loads((evidence / "train_report.json").read_text(encoding="utf-8"))
        result["train_worker"] = {"returncode": train_run["returncode"],
                                  "seconds": train_run["seconds"]}
        if train_report.get("status") != "OK":
            raise RuntimeError(
                "sampled training reported {}: {}".format(
                    train_report.get("status"), train_report.get("error")
                )
            )
        result["train_report"] = train_report["report"]
        result["parent_state"] = train_report.get("parent")
        result["candidate_state"] = train_report.get("candidate_state")
        result["checkpoint_reload"] = train_report.get("reload")
        result["training_seconds"] = train_report.get("training_seconds")
        result["sampling_seconds"] = train_report.get("sampling_seconds")
        result["train_worker_environment"] = train_report.get("environment")
        result["sampling"] = train_report.get("sampling")
        candidate_sha = train_report["checkpoint_sha256"]
        result["candidate_checkpoint"] = {
            "path": str(model_dir / "checkpoint.npz"),
            "sha256": "sha256:" + candidate_sha,
        }
        plan_digest = plan_report["sampling"]["indices_sha256"]
        train_digest = (train_report.get("sampling") or {}).get("indices_sha256")
        result["sampling_determinism"] = {
            "plan_indices_sha256": plan_digest,
            "train_indices_sha256": train_digest,
            "match": plan_digest == train_digest,
        }
        _write_json(evidence / "sampling_distribution.json", {
            "sampling": train_report.get("sampling"),
            "determinism": result["sampling_determinism"],
        })
        group_table = (train_report.get("sampling") or {}).get("group_table") or {}
        csv_lines = [
            "group,train_rows,expected_draws,expected_share,sampled_draws,sampled_share,"
            "sampled_unique_rows,sampled_duplication"
        ]
        for name in sorted(group_table):
            row = group_table[name]
            csv_lines.append("{},{},{},{},{},{},{},{}".format(
                name, row.get("train_rows"), row.get("expected_draws"),
                row.get("expected_share"), row.get("sampled_draws"),
                row.get("sampled_share"), row.get("sampled_unique_rows"),
                row.get("sampled_duplication"),
            ))
        (evidence / "sampling_distribution.csv").write_text(
            "\n".join(csv_lines) + "\n", encoding="utf-8"
        )
        parent_after = sha256_file(parent_checkpoint)
        result["parent_checkpoint"]["after"] = "sha256:" + parent_after
        if parent_after != parent_before:
            raise RuntimeError("official parent checkpoint changed during supplement training")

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
                "steps": expected_final_steps,
                "epochs": expected_final_epochs,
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
        predict_report = json.loads(predict_report_path.read_text(encoding="utf-8"))
        if predict_report.get("status") != "OK":
            raise RuntimeError("prediction worker failed: {}".format(predict_report.get("error")))
        if not predict_report["row_vs_batch"]["pass"]:
            raise RuntimeError("row-wise and batch prediction entry points disagree")
        result["predict_worker"] = {"returncode": predict_run["returncode"],
                                    "seconds": predict_run["seconds"]}
        result["predict_seconds"] = predict_report["timing"]["predict_seconds"]
        result["worker_environment"] = predict_report["environment"]
        result["blas_env"] = predict_report["environment"].get("blas_env")
        raw_rows = _read_jsonl(Path(result["artifacts"]["raw"]))
        if len(raw_rows) != len(ids):
            raise RuntimeError("raw prediction row count mismatch")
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
            "control_sealed_sha256": control["sealed_sha256"],
            "d0_1_reference_sealed_sha256": None,
        }

        paired_control = _reference_paired(
            verified,
            Path(control["sealed_path"]), control["sealed_sha256"],
            sealed_path, sealed_sha, args, src_root,
            evidence / "paired_control.json",
        )
        result["paired_control"] = paired_control
        d0_1_reference = _find_d0_1_reference(slug)
        if not d0_1_reference:
            raise RuntimeError("accepted D0-1 reference is missing")
        result["prediction"]["d0_1_reference_sealed_sha256"] = d0_1_reference["sha256"]
        paired_reference = _reference_paired(
            verified,
            Path(d0_1_reference["sealed"]), d0_1_reference["sha256"],
            sealed_path, sealed_sha, args, src_root,
            evidence / "paired_d0_1_reference.json",
        )
        result["paired_reference"] = paired_reference

        decision = decide_sampling(slug, paired_control, paired_reference, protocol["controls"][slug])
        decision["protocol_sha256"] = protocol_sha
        decision["control_experiment_id"] = control["experiment_id"]
        result["decision"] = decision
        _write_json(evidence / "decision.json", decision)

        checks = {
            "parent_sha_verified_before": parent_before == verified.checkpoint_sha256,
            "parent_unchanged_after": parent_after == parent_before,
            "step_increment_exact": train_report["report"]["final_steps"] == expected_final_steps,
            "epochs_increment_exact": train_report["report"]["final_epochs"] == expected_final_epochs,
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
            "sampling_budget_kept": train_report["sampling"]["draws"] == verified.train_rows
            and train_report["report"]["batch_size"] == batch_size
            and train_report["report"]["learning_rate"] == spec["learning_rate"],
            "sampling_deterministic_across_processes": result["sampling_determinism"]["match"],
            "sampling_summary_valid": bool(
                group_table
                and abs(sum(float(row.get("sampled_draws") or 0) for row in group_table.values())
                        - train_report["sampling"]["draws"]) < 1e-9
                and train_report["sampling"]["duplicate_draws"]
                == train_report["sampling"]["sampled_rows"]
                - train_report["sampling"]["unique_rows_sampled"]
            ),
            "candidate_reloaded": bool(train_report["reload"]["loaded"]),
            "row_vs_batch_pass": bool(predict_report["row_vs_batch"]["pass"]),
            "sealed_digest_verified": bool(
                paired_control["alignment"]["sealed_sha256_verified_from_read_bytes"]
            ),
            "first_round_control_unchanged": sha256_file(Path(control["sealed_path"]))
            == control["sealed_sha256"],
            "d0_1_reference_unchanged": sha256_file(Path(d0_1_reference["sealed"]))
            == d0_1_reference["sha256"],
        }
        result["checks"] = checks
        if not all(checks.values()):
            raise RuntimeError(
                "D0-3 supplement acceptance checks failed: "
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
            "supplement": "balanced_sampling",
            "task_key": result["task_key"],
            "task_slug": result["task_slug"],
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
    if result["task_slug"] == "gas":
        detail = "delta Macro-F1 {:+.6f}; Acetaldehyde recall {} -> {}".format(
            decision.get("delta_macro_f1", float("nan")),
            (decision.get("acetaldehyde_recall") or {}).get("reference_recall"),
            (decision.get("acetaldehyde_recall") or {}).get("candidate_recall"),
        )
    else:
        eq = decision.get("equal_weight_mean_rmse") or {}
        detail = "equal-weight mean RMSE {} -> {}; overall RMSE relative {:+.4%}".format(
            eq.get("reference"), eq.get("candidate"),
            (decision.get("overall_rmse") or {}).get("relative_delta", float("nan")),
        )
    return (
        "PASS: capped balanced-sampling continuation from the official checkpoint completed "
        "1 epoch (steps {} -> {}, lr={}, batch={}, draws={}/epoch); {}; carry_forward={}; "
        "d0_start={}; parent unchanged, candidate reloaded, sealed predictions digest-verified, "
        "first-round control unchanged, sampler deterministic across processes. {}".format(
            train_report.get("initial_steps"), train_report.get("final_steps"),
            train_report.get("learning_rate"), train_report.get("batch_size"),
            (result.get("sampling") or {}).get("draws"), detail,
            decision.get("carry_forward"), decision.get("d0_start"), decision.get("reason", ""),
        )
    )


def record_candidate(
    result: Dict[str, Any],
    verified: Optional[Dict[str, Any]],
    protocol: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    out_dir = Path(result["out_dir"])
    verified_data = verified or result.get("verified") or {}
    slug = result["task_slug"]
    train_report = result.get("train_report") or {}
    prediction = result.get("prediction") or {}
    sampling = result.get("sampling") or {}
    decision = result.get("decision") or {}
    parent = result.get("parent_checkpoint") or {}
    candidate = result.get("candidate_checkpoint") or {}
    worker_env = result.get("train_worker_environment") or result.get("worker_environment") or {}
    model_dir = Path(result["artifacts"]["model"])
    control = result.get("control") or {}
    paired_control = result.get("paired_control") or {}
    paired_reference = result.get("paired_reference") or {}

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
            "initialization": "packaged Model.load resume=official checkpoint.npz "
                              "(preserves Adam moments, normalization, seed and cumulative steps)",
            "parent_checkpoint_sha256": verified_data["checkpoint"]["sha256"],
            "sampler": "capped_balanced_v1",
            "d0_2_weights_used": False,
            "old_gas_logistic_model_used": False,
        }
        training_config = {
            "executed": True,
            "stage_id": train_report.get("stage_id"),
            "from_baseline": False,
            "resume": True,
            "epochs": 1,
            "learning_rate": train_report.get("learning_rate"),
            "batch_size": train_report.get("batch_size"),
            "parent_checkpoint_sha256": verified_data["checkpoint"]["sha256"],
            "initial_steps": train_report.get("initial_steps"),
            "initial_epochs": train_report.get("initial_epochs"),
            "final_steps": train_report.get("final_steps"),
            "final_epochs": train_report.get("final_epochs"),
            "actual_consumed_samples": (sampling.get("draws")),
            "unique_rows_consumed": (sampling.get("unique_rows_sampled")),
            "steps_increment": (train_report.get("final_steps") or 0)
            - (train_report.get("initial_steps") or 0),
            "training_seconds": result.get("training_seconds"),
            "sampling_seconds": result.get("sampling_seconds"),
            "sampling": {
                "strategy": sampling.get("strategy"),
                "seed": sampling.get("seed"),
                "cap": sampling.get("cap"),
                "per_epoch_samples": sampling.get("draws"),
                "indices_sha256": (result.get("sampling_determinism") or {}).get("train_indices_sha256"),
                "group_table": sampling.get("group_table"),
            },
            "control_experiment_id": control.get("experiment_id"),
            "control_sealed_sha256": control.get("sealed_sha256"),
            "protocol_sha256": result["protocol_sha256"],
            "reference_configuration": train_report.get("configuration"),
        }
        model_version = "d0-3-{}-{}-{}".format(
            slug, "balanced", (candidate.get("sha256") or "sha256:")[7:19]
        )
        seed = verified_data["seed"]

    validation_metrics = None
    if result.get("paired_control"):
        validation_metrics = {
            "rows": prediction.get("rows"),
            "unit": verified_data.get("unit"),
            "candidate_vs_first_round_control": {
                "control_experiment_id": control.get("experiment_id"),
                "overall": paired_control.get("candidate"),
                "control": paired_control.get("reference"),
                "delta": paired_control.get("delta"),
            },
            "candidate_vs_d0_1_reference": {
                "overall": paired_reference.get("candidate"),
                "reference": paired_reference.get("reference"),
                "delta": paired_reference.get("delta"),
            },
            "decision": {
                "beneficial": decision.get("beneficial"),
                "carry_forward": decision.get("carry_forward"),
                "d0_start": decision.get("d0_start"),
                "reason": decision.get("reason"),
                "flags": decision.get("flags"),
                "equal_weight_mean_rmse": decision.get("equal_weight_mean_rmse"),
                "bearing_contributions": decision.get("contributions"),
                "acetaldehyde_recall": decision.get("acetaldehyde_recall"),
                "class_table": decision.get("class_table"),
            },
        }

    config = {
        "dataset": dataset,
        "data_scope": (
            "D0-3 supplement: packaged public train member only for the capped balanced "
            "sampler weights and one epoch of gradient updates from the official checkpoint; "
            "packaged public validation for paired scoring. No D0-2 weights, no old gas model, "
            "no D1-Dn data."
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
            "sampling_seconds": result.get("sampling_seconds"),
            "predict_seconds": result.get("predict_seconds"),
            "runner_peak_memory_bytes": result.get("runner_peak_memory_bytes"),
            "runner_peak_memory_mb": result.get("runner_peak_memory_mb"),
        },
        "artifact_sha256": {
            "official_parent_before": parent.get("before"),
            "official_parent_after": parent.get("after"),
            "official_parent_expected": parent.get("expected"),
            "candidate_checkpoint": candidate.get("sha256"),
            "candidate_training_json": _safe_file_sha(model_dir / "training.json"),
            "candidate_history_jsonl": _safe_file_sha(model_dir / "history.jsonl"),
            "train": (verified_data.get("train") or {}).get("sha256"),
            "validation": (verified_data.get("validation") or {}).get("sha256"),
            "profile": (verified_data.get("profile") or {}).get("sha256"),
            "predict_requests": prediction.get("requests_sha256"),
            "predictions_raw": prediction.get("raw_sha256"),
            "predictions_sealed": prediction.get("sealed_sha256"),
            "first_round_control_sealed": control.get("sealed_sha256"),
            "ids": prediction.get("ids_sha256"),
            "protocol": result.get("protocol_sha256"),
        },
        "sampling": {
            "strategy": sampling.get("strategy"),
            "seed": sampling.get("seed"),
            "cap": sampling.get("cap"),
            "draws": sampling.get("draws"),
            "unique_rows_sampled": sampling.get("unique_rows_sampled"),
            "coverage": sampling.get("coverage"),
            "effective_sample_size": sampling.get("effective_sample_size"),
            "group_table": sampling.get("group_table"),
            "indices_sha256": (result.get("sampling_determinism") or {}).get("train_indices_sha256"),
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
    tags = ["d0-3", slug, "balanced-sampling", "supplement", "paired", "offline"]
    description = (
        "D0-3 supplement capped balanced-sampling continuation for {} at learning rate {} "
        "(1 epoch, same budget as the first-round control).".format(
            slug, result["learning_rate"]
        )
    )

    def emit(sdk: Any) -> None:
        payload: Dict[str, Any] = {
            "d0-3-supp/learning_rate": float(result["learning_rate"]),
            "d0-3-supp/steps_increment": int((train_report.get("final_steps") or 0)
                                             - (train_report.get("initial_steps") or 0)),
            "d0-3-supp/draws": int(sampling.get("draws") or 0),
            "d0-3-supp/unique_rows": int(sampling.get("unique_rows_sampled") or 0),
            "d0-3-supp/beneficial": int(bool(decision.get("beneficial"))),
        }
        control = paired_control.get("reference") or {}
        candidate_metrics = paired_control.get("candidate") or {}
        for key, value in candidate_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                payload["d0-3-supp/candidate/{}".format(key)] = float(value)
                if key in control and isinstance(control[key], (int, float)):
                    payload["d0-3-supp/delta_vs_control/{}".format(key)] = (
                        float(value) - float(control[key])
                    )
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


def verify_sampler_disabled(
    manifest: Dict[str, Any],
    protocol: Dict[str, Any],
    protocol_path: Path,
    args: argparse.Namespace,
    src_root: Path,
    zip_dir: Path,
    baseline_root: Path,
) -> Dict[str, Any]:
    """Prove strategy=none reproduces the accepted first-round control exactly."""

    results: Dict[str, Any] = {}
    for slug, spec in MATRIX.items():
        verified = verify_task(manifest, spec["task_key"], zip_dir, baseline_root)
        control = _find_control(slug, spec["learning_rate"])
        if control["sealed_sha256"] != protocol["controls"][slug]["sealed_sha256"]:
            raise RuntimeError("control changed after protocol registration")
        run_dir = VERIFICATION_ROOT / "{}_control_replicate".format(slug)
        if run_dir.exists():
            shutil.rmtree(run_dir)
        (run_dir / "evidence").mkdir(parents=True)
        model_dir = run_dir / "artifacts" / "model"
        batch_size = int(verified.profile["batch_size"])
        expected_block = {
            "profile_sha256": verified.profile_sha256,
            "train_sha256": verified.train_member_sha256,
            "validation_sha256": verified.validation_sha256,
            "parent_checkpoint_sha256": verified.checkpoint_sha256,
            "parent_steps": verified.steps,
            "parent_epochs": verified.epochs,
            "steps": verified.steps + int(spec["expected_step_increment"]),
            "epochs": verified.epochs + 1,
            "batch_size": batch_size,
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
        }
        plan_job = {
            "mode": "sample_plan",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "profile": str(verified.profile_path),
            "train": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "report_path": str(run_dir / "sample_plan.json"),
            "classes": verified.classes,
            "sampling": {"strategy": "none", "seed": 0, "draws": verified.train_rows},
            "expected": expected_block,
        }
        _write_json(run_dir / "evidence" / "sample_plan_job.json", plan_job)
        _run_worker("sample_plan", run_dir / "evidence" / "sample_plan_job.json", args, src_root)
        train_job = {
            "mode": "sampled_train",
            "continuation": True,
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "unit": verified.unit,
            "baseline_dir": str(verified.baseline_dir),
            "profile": str(verified.profile_path),
            "train": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "validation": str(verified.validation_path),
            "resume": str(verified.checkpoint_path),
            "epochs": 1,
            "learning_rate": float(spec["learning_rate"]),
            "output": str(model_dir),
            "report_path": str(run_dir / "evidence" / "train_report.json"),
            "stage_id": "verify-none-{}".format(slug),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "sampling": {"strategy": "none", "seed": 0, "draws": verified.train_rows},
            "expected": expected_block,
        }
        _write_json(run_dir / "evidence" / "train_job.json", train_job)
        _run_worker("sampled_train", run_dir / "evidence" / "train_job.json", args, src_root)
        train_report = json.loads(
            (run_dir / "evidence" / "train_report.json").read_text(encoding="utf-8")
        )
        if train_report.get("status") != "OK":
            raise RuntimeError("sampler-disabled replicate failed for {}".format(slug))
        replicate_sha = train_report["checkpoint_sha256"]
        records = read_validation_records(verified.validation_path)
        ids = [row["id"] for row in records]
        requests_path = run_dir / "artifacts" / "predict_requests.jsonl"
        _write_jsonl(
            requests_path,
            ({"task": verified.task_type, "inputs": row["inputs"]} for row in records),
        )
        predict_job = {
            "mode": "predict",
            "task_key": verified.task_key,
            "task_slug": verified.task_slug,
            "task_type": verified.task_type,
            "baseline_dir": str(verified.baseline_dir),
            "checkpoint": str(model_dir / "checkpoint.npz"),
            "profile": str(verified.profile_path),
            "requests": str(requests_path),
            "predictions_out": str(run_dir / "artifacts" / "predictions.raw.jsonl"),
            "report_path": str(run_dir / "evidence" / "predict_report.json"),
            "classes": verified.classes,
            "feature_paths": verified.feature_paths,
            "request_rows": len(ids),
            "fixed_indices": fixed_sample_indices(len(ids)),
            "tolerance": args.tolerance,
            "expected": expected_block,
        }
        predict_job["expected"] = {
            "hidden": expected_block["hidden"],
            "parameter_count": expected_block["parameter_count"],
            "steps": expected_block["steps"],
            "epochs": expected_block["epochs"],
            "seed": expected_block["seed"],
            "checkpoint_sha256": replicate_sha,
            "profile_sha256": expected_block["profile_sha256"],
            "source_sha256": expected_block["source_sha256"],
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        }
        _write_json(run_dir / "evidence" / "predict_job.json", predict_job)
        _run_worker("predict", run_dir / "evidence" / "predict_job.json", args, src_root)
        predict_report = json.loads(
            (run_dir / "evidence" / "predict_report.json").read_text(encoding="utf-8")
        )
        if predict_report.get("status") != "OK":
            raise RuntimeError("sampler-disabled prediction failed for {}".format(slug))
        raw_rows = _read_jsonl(run_dir / "artifacts" / "predictions.raw.jsonl")
        sealed = []
        for index, (identity, row) in enumerate(zip(ids, raw_rows)):
            sealed.append({"id": identity, "outputs": row["outputs"]})
        sealed_path = run_dir / "artifacts" / "predictions.sealed.jsonl"
        _write_jsonl(sealed_path, sealed)
        replicate_sealed_sha = sha256_file(sealed_path)
        recorded_metrics = (control.get("recorded_metrics") or {}).get("actual") or {}
        replicate_metrics = train_report["report"]["validation_after"]
        metric_identical = all(
            abs(float(recorded_metrics[key]) - float(replicate_metrics[key])) <= args.tolerance
            for key in recorded_metrics
            if key in replicate_metrics
        ) and bool(recorded_metrics)
        results[slug] = {
            "control_experiment_id": control["experiment_id"],
            "control_checkpoint_sha256": control["candidate_checkpoint_sha256"],
            "replicate_checkpoint_sha256": "sha256:" + replicate_sha,
            "checkpoint_identical": control["candidate_checkpoint_sha256"]
            == "sha256:" + replicate_sha,
            "control_sealed_sha256": control["sealed_sha256"],
            "replicate_sealed_sha256": replicate_sealed_sha,
            "sealed_identical": control["sealed_sha256"] == replicate_sealed_sha,
            "control_metrics": recorded_metrics,
            "replicate_metrics": replicate_metrics,
            "metrics_identical": metric_identical,
            "step_increment": train_report["report"]["final_steps"]
            - train_report["report"]["initial_steps"],
            "learning_rate": train_report["report"]["learning_rate"],
            "batch_size": train_report["report"]["batch_size"],
            "sampling": train_report["sampling"],
            "replicate_report_path": str(run_dir / "evidence" / "train_report.json"),
        }
        if not (
            results[slug]["checkpoint_identical"]
            and results[slug]["sealed_identical"]
            and results[slug]["metrics_identical"]
        ):
            raise RuntimeError(
                "sampler-disabled replicate differs from the accepted first-round control for {}: "
                "checkpoint={} sealed={} metrics={}".format(
                    slug, results[slug]["checkpoint_identical"],
                    results[slug]["sealed_identical"], results[slug]["metrics_identical"],
                )
            )
    verification = {
        "stage": "d0-3",
        "supplement": "balanced_sampling",
        "verified_at": utc_now(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "requirement": "strategy=none reproduces the accepted first-round control checkpoint, "
                       "sealed predictions and validation metrics exactly",
        "results": results,
        "all_pass": all(
            item["checkpoint_identical"] and item["sealed_identical"] and item["metrics_identical"]
            for item in results.values()
        ),
    }
    VERIFICATION_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json(VERIFICATION_ROOT / "sampler-disabled-verification.json", verification)
    return verification


def _print_table(results: List[Dict[str, Any]], record_mode: str) -> None:
    print("")
    print("D0-3 supplement: capped balanced-sampling controls (same budget as first-round controls)")
    print("-" * 150)
    print(
        "{:<8} {:<16} {:<42} {:>12} {:>14} {:>14} {:>12} {:>10} {}".format(
            "task", "strategy", "experiment_id", "steps", "control", "candidate",
            "delta", "beneficial", "verdict",
        )
    )
    for result in results:
        train_report = result.get("train_report") or {}
        decision = result.get("decision") or {}
        verdict = "PASS" if result.get("status") == "PASS" and _record_ok(
            result, record_mode
        ) else "FAIL"
        if result["task_slug"] == "gas":
            control = (result.get("paired_control") or {}).get("reference") or {}
            candidate = (result.get("paired_control") or {}).get("candidate") or {}
            reference_value = control.get("macro_f1_fixed6")
            candidate_value = candidate.get("macro_f1_fixed6")
            delta = decision.get("delta_macro_f1")
            metric = "macro_f1"
        else:
            control = (result.get("paired_control") or {}).get("reference") or {}
            candidate = (result.get("paired_control") or {}).get("candidate") or {}
            reference_value = control.get("rmse")
            candidate_value = candidate.get("rmse")
            delta = (decision.get("overall_rmse") or {}).get("relative_delta")
            metric = "rmse_rel"
        print(
            "{:<8} {:<16} {:<42} {:>12} {:>14.6g} {:>14.6g} {:>12.3e} {:>10} {}".format(
                result["task_slug"], result["strategy"], result["experiment_id"],
                "{}->{}".format(train_report.get("initial_steps"), train_report.get("final_steps")),
                float(reference_value) if reference_value is not None else float("nan"),
                float(candidate_value) if candidate_value is not None else float("nan"),
                float(delta) if delta is not None else float("nan"),
                str(decision.get("beneficial")), verdict,
            )
        )
    print("-" * 150)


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
    parser.add_argument("--tasks", default="gas,bearing")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--register-protocol", action="store_true")
    parser.add_argument("--force-protocol", action="store_true")
    parser.add_argument("--verify-sampler-disabled", action="store_true")
    parser.add_argument("--tolerance", type=float, default=NUMERIC_TOLERANCE)
    parser.add_argument("--record-mode", choices=("offline", "none"), default=RECORD_MODE_DEFAULT)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)

    requested = [item.strip() for item in args.tasks.split(",") if item.strip()]
    unknown = [item for item in requested if item not in MATRIX]
    if unknown or not requested:
        parser.error("--tasks accepts a subset of {}".format(",".join(MATRIX)))
    ordered_slugs = [slug for slug in MATRIX if slug in requested]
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
            path, protocol = register_supplement_protocol(manifest, args, zip_dir, baseline_root)
        except InputVerificationError as exc:
            print("SUPPLEMENT PROTOCOL REGISTRATION FAILED: {}".format(exc))
            return 2
        print("Registered D0-3 supplement protocol: {}".format(path))
        print("protocol sha256: {}".format(sha256_file(path)))
        for slug, spec in MATRIX.items():
            input_block = protocol["inputs"][slug] if "inputs" in protocol else {}
            print(
                "  {:<8} {} lr={} 1 epoch -> steps +{}; cap={} seed={}".format(
                    slug, spec["strategy"], spec["learning_rate"],
                    spec["expected_step_increment"], spec["cap"], spec["seed"],
                )
            )
        return 0

    try:
        protocol_path, protocol = load_protocol(args.protocol)
    except InputVerificationError as exc:
        print("SUPPLEMENT PROTOCOL ERROR: {}".format(exc))
        return 2
    print("Loaded D0-3 supplement protocol: {} (sha256 {})".format(
        protocol_path, sha256_file(protocol_path)
    ))

    if args.verify_sampler_disabled:
        try:
            verification = verify_sampler_disabled(
                manifest, protocol, protocol_path, args, src_root, zip_dir, baseline_root
            )
        except Exception as exc:  # noqa: BLE001 - verification evidence is retained
            print("SAMPLER-DISABLED VERIFICATION FAILED: {}".format(exc))
            return 1
        print("Sampler-disabled verification: {}".format(
            "PASS" if verification["all_pass"] else "FAIL"))
        print("  evidence: {}".format(VERIFICATION_ROOT / "sampler-disabled-verification.json"))
        return 0 if verification["all_pass"] else 1

    started = time.monotonic()
    results: List[Dict[str, Any]] = []
    for slug in ordered_slugs:
        result = execute_candidate(
            manifest, protocol, protocol_path, slug, args, src_root, zip_dir, baseline_root
        )
        results.append(result)
        print(
            "[{}] {} {} steps={} experiment={} beneficial={} error={}".format(
                result["status"], slug, result["strategy"],
                (result.get("train_report") or {}).get("final_steps"),
                result["experiment_id"],
                (result.get("decision") or {}).get("beneficial"),
                (result.get("error") or {}).get("message"),
            )
        )
        try:
            status = record_candidate(result, result.get("verified"), protocol, args)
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
    acceptance_pass = all(
        result.get("status") == "PASS" and _record_ok(result, args.record_mode)
        for result in results
    )
    recommendations = {}
    for result in results:
        slug = result["task_slug"]
        decision = result.get("decision") or {}
        recommendations[slug] = {
            "capped_balanced_sampling": {
                "strategy": result["strategy"],
                "carry_forward": decision.get("carry_forward"),
                "d0_start": decision.get("d0_start"),
                "beneficial": decision.get("beneficial"),
                "reason": decision.get("reason"),
            },
            "engine": ENGINE_FIXED,
        }
    summary = {
        "stage": "d0-3",
        "supplement": "balanced_sampling",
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
        "results": results,
        "recommendations": recommendations,
        "acceptance_pass": bool(acceptance_pass),
        "elapsed_seconds": time.monotonic() - started,
    }
    summary_path = D0_3_ROOT / "supplement-summary-{}.json".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    _write_json(summary_path, summary)
    print("")
    for slug, recommendation in recommendations.items():
        item = recommendation["capped_balanced_sampling"]
        print("Recommendation {}: carry_forward={} d0_start={} — {}".format(
            slug, item["carry_forward"], item["d0_start"], item["reason"]
        ))
    print("Summary: {}".format(summary_path))
    print("ACCEPTANCE: {}".format("PASS" if acceptance_pass else "FAIL"))
    return 0 if acceptance_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
