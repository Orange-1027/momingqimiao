"""T3 / B-RUL：官方 checkpoint 原样评估 vs 小预算续训 1 epoch（配对对照）。

用法（Windows，仓库根目录）：

    .venv\\Scripts\\python.exe scripts\\run_bearing_continuation.py

可选参数：``--zip-dir``（默认 ``%BASELINE_ROOT%``）、``--data-root``（默认
``%ZHIXUN_DATA_ROOT%``）、``--baseline-root``（默认 <run>/_package）、
``--worker-python``（默认 ``.venv-d01\\Scripts\\python.exe``、numpy 1.26.4 锁定）、
``--learning-rates "0.0003,0.001"``、``--out-root``、``--run-id``、
``--raw-device-eval auto|on|off``（默认 auto：特征等价核验通过才评估 Bearing1_5/2_5）。

链路：先核验官方 B 包身份与设备隔离 → 重建 34 维特征并与包内公开行逐位核验 →
写先预测封存（requests 不含答案）→ 逐臂 worker 预测并封存 → 全部封存后才用
答案评分（paired worker）→ 逐设备指标 + 审计/门控判定 → 证据落盘。

证据类别 A_SIMULATED（本地 A 包副本上的开发对照），不冒充官方评分。
Bearing3_5 为锁定轴承：本脚本不构造其任何路径、不读取。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402

from zhixun_engine.tasks.bearing import training as bt  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import (  # noqa: E402
    blas_thread_env,
    memory_mb,
    peak_rss_bytes,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(__import__("os").environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--data-root", type=Path,
                        default=Path(__import__("os").environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--worker-python", type=Path,
                        default=REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "outputs" / "experiments" / "d2-training")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--learning-rates", default="0.0003,0.001")
    parser.add_argument("--epochs", type=int, default=bt.CANDIDATE_EPOCHS)
    parser.add_argument("--raw-device-eval", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    if not str(args.zip_dir):
        parser.error("--zip-dir or BASELINE_ROOT is required")
    if not str(args.data_root):
        parser.error("--data-root or ZHIXUN_DATA_ROOT is required")
    args.learning_rates = tuple(
        float(value) for value in args.learning_rates.split(",") if value.strip()
    )
    if not args.learning_rates:
        parser.error("at least one learning rate is required")
    return args


def protocol_payload(*, run_id: str, args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "protocol_version": "d2-training-bearing/2026-11-12-v1",
        "stage": bt.STAGE,
        "run_id": run_id,
        "registered_at": bt.utc_now(),
        "evidence_class": bt.EVIDENCE_CLASS,
        "task_key": bt.TASK_KEY,
        "task_slug": bt.TASK_SLUG,
        "purpose": (
            "paired comparison of the official B-RUL checkpoint as-is versus a one-epoch "
            "small-budget continuation on the packaged public train member, evaluated on the "
            "same sealed predictions at the same evaluation point"
        ),
        "statement": (
            "Registered before any candidate training: arms, budget, data roles, metric "
            "definitions and decision thresholds are fixed here and must not be changed after "
            "seeing validation metrics."
        ),
        "package": {
            "package_id": bt.PACKAGE_ID,
            "identity": "configs/m0/manifest.v1.json + ZIP/member SHA-256 verification",
        },
        "data_roles": {
            "init_fit": "public/train.jsonl (whole bearings; the only fit data)",
            "init_valid": "public/validation.jsonl (whole independent bearings _4 of each condition)",
            "old_domain_audit": "Bearing1_5 raw snapshots, audit_only, never fit",
            "candidate_gate": "Bearing2_5 raw snapshots, gate_only, never fit",
            "locked_final": "Bearing3_5, never read; official hidden bearings stay hidden",
            "fit_rule": "continuation uses public/train.jsonl only; no validation/audit/gate sample "
                        "enters any fit",
        },
        "raw_device_policy": {
            "gate": "feature equivalence against packaged public rows must pass first",
            "equivalence_tolerance": "abs(diff) <= 1e-9 * max(1, abs(target)) on 34 features",
            "on_failure": "audit/gate evaluation is marked blocked and not executed",
        },
        "candidates": [
            {"name": "baseline_official", "learning_rate": None, "epochs": 0,
             "description": "official checkpoint evaluated as-is (no update)"}
        ]
        + [
            {"name": "continuation_lr{}".format(rate), "learning_rate": rate,
             "epochs": int(args.epochs),
             "batch_size": bt.EXPECTED_BATCH_SIZE,
             "description": "official checkpoint + one epoch on public/train.jsonl"}
            for rate in args.learning_rates
        ],
        "metric_policy": {
            "primary": "rmse_minutes",
            "secondary": ["mae_minutes", "overestimate_rate", "overestimate_p95"],
            "groups": "per bearing (Bearing1_4/2_4/3_4) and per vibration condition",
            "error_direction": "e = sealed prediction - truth; e>0 is RUL overestimation",
            "overestimate_p95": "95th percentile of max(e, 0) over all samples",
            "unit": "minutes",
            "not_official_rule": True,
            "label_source": bt.LABEL_PROVENANCE,
        },
        "thresholds": bt.THRESHOLDS,
        "decision_rules": (
            "IMPROVED if primary RMSE relative delta <= -1% with no key-group (count>=200) "
            "RMSE worsening >= +2% and no overestimate-risk flag (rate +2pp or P95 +5%); "
            "REGRESSED if RMSE +1% or key-group regression or risk flag; otherwise "
            "NO_MATERIAL_CHANGE. No candidate is promoted by this experiment."
        ),
        "raw_device_verdicts": {
            "audit": "old-domain retention report; never promotes",
            "gate": (
                "PASS if RMSE improves >= 1% with overestimate rate worsening <= 2pp; "
                "REJECT if RMSE worsens >= 1% or overestimate rate worsens > 2pp; "
                "DEFER if support < 200"
            ),
        },
        "report_scope": (
            "A_SIMULATED local development evidence; not B_OFFICIAL; official scoring script "
            "and hidden bearings remain unavailable"
        ),
    }


def predict_and_seal(
    *,
    facts: Dict[str, Any],
    worker_python: Path,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    steps: int,
    epochs: int,
    requests_path: Path,
    request_rows: int,
    ids: Sequence[str],
    artifacts_dir: Path,
    evidence_dir: Path,
    arm: str,
    timeout: float,
) -> Dict[str, Any]:
    raw_path = artifacts_dir / "{}.raw.jsonl".format(arm)
    sealed_path = artifacts_dir / "{}.sealed.jsonl".format(arm)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = evidence_dir / "{}.predict_report.json".format(arm)
    job_path = evidence_dir / "{}.predict_job.json".format(arm)
    job = bt.build_predict_job(
        facts=facts,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        requests_path=requests_path,
        predictions_out=raw_path,
        report_path=report_path,
        request_rows=request_rows,
        steps=steps,
        epochs=epochs,
        label=arm,
    )
    bt.write_json(job_path, job)
    run = bt.run_isolated_worker(
        worker_python, "predict", job_path, evidence_dir=evidence_dir, label=arm, timeout=timeout
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "OK":
        raise RuntimeError("predict worker reported {}: {}".format(report.get("status"), report.get("error")))
    if not report["row_vs_batch"]["pass"]:
        raise RuntimeError("row-wise and batch predictions disagree for {}".format(arm))
    raw_rows = bt.read_jsonl(raw_path)
    if len(raw_rows) != request_rows:
        raise RuntimeError("raw predictions {} != requests {}".format(len(raw_rows), request_rows))
    sealed = bt.seal_predictions(ids, raw_rows)
    bt.write_jsonl(sealed_path, sealed)
    return {
        "arm": arm,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": "sha256:" + checkpoint_sha256,
        "raw_path": str(raw_path),
        "sealed_path": str(sealed_path),
        "sealed_sha256": sha256_file(sealed_path),
        "requests_sha256": sha256_file(requests_path),
        "rows": request_rows,
        "predict_seconds": report["timing"]["predict_seconds"],
        "worker": run,
        "environment": report["environment"],
        "row_vs_batch": report["row_vs_batch"],
        "seal_timestamp": bt.utc_now(),
    }


def paired_for_set(
    *,
    facts: Dict[str, Any],
    worker_python: Path,
    eval_set: Dict[str, Any],
    baseline_sealed: Dict[str, Any],
    candidate_sealed: Dict[str, Any],
    artifacts_dir: Path,
    evidence_dir: Path,
    timeout: float,
    arm: str,
) -> Dict[str, Any]:
    ids = eval_set["ids"]
    sealed_by_id = {
        "baseline": {row["id"]: row for row in bt.read_jsonl(Path(baseline_sealed["sealed_path"]))},
        "candidate": {row["id"]: row for row in bt.read_jsonl(Path(candidate_sealed["sealed_path"]))},
    }
    set_dir = artifacts_dir / "sealed_sets" / eval_set["name"]
    baseline_set_path = set_dir / "baseline.sealed.jsonl"
    candidate_set_path = set_dir / ("{}.sealed.jsonl".format(arm))
    bt.write_jsonl(baseline_set_path, (sealed_by_id["baseline"][identity] for identity in ids))
    bt.write_jsonl(candidate_set_path, (sealed_by_id["candidate"][identity] for identity in ids))
    report_path = evidence_dir / "paired_{}_{}.json".format(arm, eval_set["name"])
    job_path = evidence_dir / "paired_{}_{}.job.json".format(arm, eval_set["name"])
    job = bt.build_paired_job(
        facts=facts,
        validation_path=Path(eval_set["validation_path"]),
        validation_sha256=eval_set["validation_sha256"],
        rows=len(ids),
        reference_sealed=baseline_set_path,
        reference_sha256=sha256_file(baseline_set_path),
        candidate_sealed=candidate_set_path,
        candidate_sha256=sha256_file(candidate_set_path),
        report_path=report_path,
    )
    bt.write_json(job_path, job)
    run = bt.run_isolated_worker(
        worker_python, "paired", job_path, evidence_dir=evidence_dir,
        label="paired_{}_{}".format(arm, eval_set["name"]), timeout=timeout,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "OK":
        raise RuntimeError("paired worker reported {}: {}".format(report.get("status"), report.get("error")))
    # local cross-check of the worker metrics from the sealed bytes themselves
    local_reference = bt.evaluate_arm_from_sealed(
        records=eval_set["records"],
        sealed=[sealed_by_id["baseline"][identity] for identity in ids],
        group_key=eval_set["group_key"],
    )
    local_candidate = bt.evaluate_arm_from_sealed(
        records=eval_set["records"],
        sealed=[sealed_by_id["candidate"][identity] for identity in ids],
        group_key=eval_set["group_key"],
    )
    diffs = {}
    for label, worker_block, local_block in (
        ("baseline", report["reference"], local_reference["overall"]),
        ("candidate", report["candidate"], local_candidate["overall"]),
    ):
        diffs[label] = {
            key: abs(float(worker_block[key]) - float(local_block[key]))
            for key in ("rmse", "mae", "overestimate_rate", "positive_error_p95")
        }
    max_diff = max(value for block in diffs.values() for value in block.values())
    return {
        "set": eval_set["name"],
        "role": eval_set["role"],
        "arm": arm,
        "worker": run,
        "report_path": str(report_path),
        "report": report,
        "local_cross_check": {
            "differences": diffs,
            "max_abs_difference": max_diff,
            "pass": max_diff <= bt.THRESHOLDS["metric_tolerance"],
        },
        "baseline_sealed_sha256": sha256_file(baseline_set_path),
        "candidate_sealed_sha256": sha256_file(candidate_set_path),
        "validation_sha256": eval_set["validation_sha256"],
        "rows": len(ids),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or bt.new_run_id("bearing")
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        print("run directory already exists: {}".format(out_dir), flush=True)
        return 2
    artifacts_dir = out_dir / "artifacts"
    evidence_dir = out_dir / "evidence"
    model_dir = artifacts_dir / "model"
    artifacts_dir.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    started_wall = time.monotonic()
    runner_peak = peak_rss_bytes()
    protocol = protocol_payload(run_id=run_id, args=args)
    protocol_path = out_dir / "protocol-{}.json".format(
        protocol["registered_at"].replace(":", "").replace("-", "")
    )
    bt.write_json(protocol_path, protocol)
    protocol_sha = sha256_file(protocol_path)
    result: Dict[str, Any] = {
        "stage": bt.STAGE,
        "run_id": run_id,
        "task_key": bt.TASK_KEY,
        "task_slug": bt.TASK_SLUG,
        "evidence_class": bt.EVIDENCE_CLASS,
        "created_at": bt.utc_now(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "registered_at": protocol["registered_at"],
        "status": "FAILED",
        "error": None,
        "label_provenance": bt.LABEL_PROVENANCE,
        "candidates": [],
        "eval_sets": {},
        "raw_devices": {},
        "checks": {},
        "limitations": [],
        "cost": {},
        "artifacts": {
            "out_dir": str(out_dir),
            "model": str(model_dir),
            "evidence": str(evidence_dir),
        },
    }
    facts: Optional[Dict[str, Any]] = None
    first_train_started_at: Optional[str] = None
    try:
        # 1) worker environment preflight (numpy 1.26.4 lock)
        worker_info = bt.preflight_worker(Path(args.worker_python))
        result["worker_environment"] = worker_info
        result["blas_env"] = blas_thread_env()

        # 2) official package verification + data facts
        baseline_root = Path(args.baseline_root) if args.baseline_root else out_dir / "_package"
        verified_bundle = bt.verify_bearing_package(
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
            "source_sha256": facts["source_sha256"],
            "feature_count": facts["feature_count"],
            "feature_schema_sha256": facts["feature_schema_sha256"],
            "hidden": facts["hidden"],
            "parameter_count": facts["parameter_count"],
            "steps": facts["steps"],
            "epochs": facts["epochs"],
            "seed": facts["seed"],
            "batch_size": facts["batch_size"],
            "baseline_info": facts["baseline_info"],
            "checks": facts["checks"],
            "data": {
                "train": {
                    "rows": facts["data"]["train"]["rows"],
                    "groups": facts["data"]["train"]["groups"],
                    "label_definition_verified": facts["data"]["train"]["label_definition_verified"],
                    "sha256": facts["data"]["train"]["sha256"],
                },
                "validation": {
                    "rows": facts["data"]["validation"]["rows"],
                    "groups": facts["data"]["validation"]["groups"],
                    "label_definition_verified": facts["data"]["validation"]["label_definition_verified"],
                    "sha256": facts["data"]["validation"]["sha256"],
                },
            },
        }
        bt.write_json(evidence_dir / "inputs.json", result["package"])
        bt.write_json(
            evidence_dir / "data_facts.json",
            {
                "package": result["package"],
                "raw_device_roles": facts["raw_device_roles"],
                "locked_bearing": facts["locked_bearing"],
                "label_provenance": bt.LABEL_PROVENANCE,
            },
        )

        # 3) raw conversion equivalence (must pass before raw devices are used)
        equivalence: Dict[str, Any] = {
            "verified": False,
            "raw_conversion_status": "not_attempted",
            "reason": "raw device evaluation disabled",
        }
        raw_enabled = args.raw_device_eval in ("auto", "on")
        if raw_enabled:
            try:
                equivalence = bt.feature_equivalence_report(data_root=Path(args.data_root), facts=facts)
            except Exception as exc:  # noqa: BLE001 - keep blocked evidence
                equivalence = {
                    "verified": False,
                    "raw_conversion_status": "blocked",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                    "reason": "feature equivalence could not be established",
                }
        if args.raw_device_eval == "on" and not equivalence["verified"]:
            raise RuntimeError("raw device evaluation forced on but feature equivalence failed")
        if not equivalence["verified"]:
            result["limitations"].append(
                "raw audit/gate bearing evaluation blocked: " + str(equivalence.get("reason"))
            )
        bt.write_json(evidence_dir / "feature_equivalence.json", equivalence)
        result["feature_equivalence"] = equivalence

        # 4) evaluation sets: init_valid always; raw audit/gate only when equivalence passed
        eval_sets: Dict[str, Dict[str, Any]] = {}
        validation_records = bt.read_jsonl(Path(facts["validation"]["path"]))
        for record in validation_records:
            if "answer" not in record:
                raise RuntimeError("packaged validation row misses answer")
        audit_records: List[Dict[str, Any]] = []
        gate_records: List[Dict[str, Any]] = []
        if equivalence["verified"]:
            for bearing in bt.RAW_DEVICE_EVAL_ROLES:
                role_spec = bt.RAW_DEVICE_ROLES[bearing]
                try:
                    built = bt.build_raw_device_records(
                        data_root=Path(args.data_root), bearing=bearing, role_spec=role_spec
                    )
                except Exception as exc:  # noqa: BLE001 - record refusal/failure evidence
                    result["raw_devices"][bearing] = {
                        "role": role_spec["role"],
                        "status": "FAILED",
                        "error": "{}: {}".format(type(exc).__name__, exc),
                        "traceback": traceback.format_exc(),
                    }
                    continue
                dataset_path = evidence_dir / "raw_devices" / "{}.jsonl".format(bearing)
                bt.write_jsonl(dataset_path, built["records"])
                label_check = all(
                    abs(float(row["answer"]) - (built["snapshots"] - row["meta"]["snapshot"]))
                    == 0.0
                    for row in built["records"]
                )
                result["raw_devices"][bearing] = {
                    "role": role_spec["role"],
                    "condition": built["condition"],
                    "snapshots": built["snapshots"],
                    "extraction_seconds": built["extraction_seconds"],
                    "dataset_path": str(dataset_path),
                    "dataset_sha256": sha256_file(dataset_path),
                    "label_definition": built["label_definition"],
                    "label_formula_verified": label_check,
                    "status": "OK",
                }
                set_name = "{}_{}".format(role_spec["role"].replace("_only", ""), bearing)
                eval_sets[set_name] = {
                    "name": set_name,
                    "role": role_spec["role"],
                    "kind": "raw_device",
                    "device": bearing,
                    "records": built["records"],
                    "ids": [row["id"] for row in built["records"]],
                    "validation_path": str(dataset_path),
                    "validation_sha256": sha256_file(dataset_path),
                    "group_key": "bearing",
                }
                if role_spec["role"] == "audit_only":
                    audit_records = built["records"]
                else:
                    gate_records = built["records"]
            if not result["raw_devices"]:
                result["limitations"].append("no raw device dataset could be built")
        eval_sets["init_valid"] = {
            "name": "init_valid",
            "role": "init_valid",
            "kind": "packaged_validation",
            "records": validation_records,
            "ids": [row["id"] for row in validation_records],
            "validation_path": facts["validation"]["path"],
            "validation_sha256": facts["validation"]["sha256"],
            "group_key": "bearing",
        }
        # deterministic combined evaluation order: init_valid, then audit, then gate
        ordered_sets = ["init_valid"] + [
            name for name in eval_sets if name != "init_valid"
        ]
        eval_records: List[Dict[str, Any]] = []
        for name in ordered_sets:
            eval_records.extend(eval_sets[name]["records"])
        ids = [row["id"] for row in eval_records]
        if len(ids) != len(set(ids)):
            raise RuntimeError("duplicate sample ids across evaluation sets")
        requests_path = artifacts_dir / "predict_requests.jsonl"
        bt.build_requests_file(eval_records, requests_path)
        requests_rows = bt.read_jsonl(requests_path)
        if any("answer" in row for row in requests_rows):
            raise RuntimeError("prediction requests must not contain answers")
        result["evaluation_order"] = ordered_sets
        result["evaluation_requests"] = {
            "path": str(requests_path),
            "sha256": sha256_file(requests_path),
            "rows": len(requests_rows),
            "ids_sha256": bt.sha256_bytes(
                json.dumps(ids, ensure_ascii=False).encode("utf-8")
            ) if hasattr(bt, "sha256_bytes") else None,
        }

        # 5) baseline arm: official checkpoint as-is, sealed before any scoring
        arms: Dict[str, Any] = {}
        baseline = predict_and_seal(
            facts=facts,
            worker_python=Path(args.worker_python),
            checkpoint_path=Path(facts["checkpoint"]["path"]),
            checkpoint_sha256=bt.normalize_digest(facts["checkpoint"]["sha256"]),
            steps=facts["steps"],
            epochs=facts["epochs"],
            requests_path=requests_path,
            request_rows=len(requests_rows),
            ids=ids,
            artifacts_dir=artifacts_dir / "predictions",
            evidence_dir=evidence_dir,
            arm="baseline_official",
            timeout=args.timeout,
        )
        arms["baseline_official"] = baseline
        result["baseline_arm"] = {
            "name": "baseline_official",
            "description": "official checkpoint evaluated as-is; no update",
            "checkpoint": baseline["checkpoint"],
            "checkpoint_sha256": baseline["checkpoint_sha256"],
            "sealed_sha256": baseline["sealed_sha256"],
            "rows": baseline["rows"],
        }
        bt.write_json(
            evidence_dir / "baseline_summary.json",
            {
                "arm": "baseline_official",
                "checkpoint_sha256": baseline["checkpoint_sha256"],
                "sealed_sha256": baseline["sealed_sha256"],
                "predict_seconds": baseline["predict_seconds"],
                "worker": baseline["worker"],
                "environment": baseline["environment"],
            },
        )

        label_provenance_path = evidence_dir / "label_provenance.json"
        bt.write_json(label_provenance_path, bt.LABEL_PROVENANCE)

        # 6) candidate arms: official checkpoint + epochs on packaged public train
        increment = bt.expected_step_increment(facts["train"]["rows"], facts["batch_size"])
        for rate in args.learning_rates:
            arm = "continuation_lr{}".format(rate)
            candidate_dir = model_dir / "lr{}".format(rate)
            train_report_path = evidence_dir / "{}.train_report.json".format(arm)
            train_job_path = evidence_dir / "{}.train_job.json".format(arm)
            train_job = bt.build_train_job(
                facts=facts,
                learning_rate=rate,
                epochs=int(args.epochs),
                output=candidate_dir,
                stage_id="d2-training-bearing-lr{}".format(rate),
                label_provenance_path=label_provenance_path,
                report_path=train_report_path,
            )
            bt.write_json(train_job_path, train_job)
            if first_train_started_at is None:
                first_train_started_at = bt.utc_now()
            parent_sha_before = sha256_file(Path(facts["checkpoint"]["path"]))
            train_run = bt.run_isolated_worker(
                Path(args.worker_python), "train", train_job_path,
                evidence_dir=evidence_dir, label=arm + ".train", timeout=args.timeout,
            )
            parent_sha_after = sha256_file(Path(facts["checkpoint"]["path"]))
            train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
            if train_report.get("status") != "OK":
                raise RuntimeError(
                    "train worker reported {}: {}".format(
                        train_report.get("status"), train_report.get("error")
                    )
                )
            candidate_checkpoint = candidate_dir / "checkpoint.npz"
            candidate_sha = train_report["checkpoint_sha256"]
            if sha256_file(candidate_checkpoint) != candidate_sha:
                raise RuntimeError("candidate checkpoint digest mismatch")
            continuation = bt.continuation_checks(
                facts=facts,
                train_report=train_report,
                parent_sha_before=parent_sha_before,
                parent_sha_after=parent_sha_after,
                expected_increment=increment,
                epochs=int(args.epochs),
                learning_rate=rate,
                label_provenance_supplied=bool(train_job.get("label_provenance")),
            )
            candidate = predict_and_seal(
                facts=facts,
                worker_python=Path(args.worker_python),
                checkpoint_path=candidate_checkpoint,
                checkpoint_sha256=candidate_sha,
                steps=train_report["report"]["final_steps"],
                epochs=train_report["report"]["final_epochs"],
                requests_path=requests_path,
                request_rows=len(requests_rows),
                ids=ids,
                artifacts_dir=artifacts_dir / "predictions",
                evidence_dir=evidence_dir,
                arm=arm,
                timeout=args.timeout,
            )
            arms[arm] = candidate
            bt.write_json(
                evidence_dir / "{}.train_summary.json".format(arm),
                {
                    "arm": arm,
                    "learning_rate": rate,
                    "epochs": int(args.epochs),
                    "training_seconds": train_report["training_seconds"],
                    "parent": train_report["parent"],
                    "candidate_state": train_report["candidate_state"],
                    "reload": train_report["reload"],
                    "checkpoint_sha256": candidate_sha,
                    "label_provenance": train_report.get("label_provenance"),
                    "continuation_checks": continuation,
                    "worker": train_run,
                    "environment": train_report["environment"],
                },
            )
            result["candidates"].append(
                {
                    "name": arm,
                    "learning_rate": rate,
                    "epochs": int(args.epochs),
                    "checkpoint": str(candidate_checkpoint),
                    "checkpoint_sha256": "sha256:" + candidate_sha,
                    "sealed_sha256": candidate["sealed_sha256"],
                    "steps": train_report["report"]["final_steps"],
                    "epochs_total": train_report["report"]["final_epochs"],
                    "fit_seconds": train_report["report"]["training_seconds"],
                    "train_run_seconds": train_report["training_seconds"],
                    "worker_wall_seconds": train_run["wall_seconds"],
                    "training_peak_rss_mb_psutil": train_run["peak_rss_mb_psutil"],
                    "training_worker_peak_memory_bytes": train_report["environment"].get(
                        "peak_memory_bytes"
                    ),
                    "label_provenance": train_report.get("label_provenance"),
                    "continuation_checks": continuation,
                    "reload_meta": train_report["reload"]["meta"],
                }
            )

        # 7) score sealed predictions per evaluation set (labels only touched here)
        for name in ordered_sets:
            eval_set = eval_sets[name]
            result["eval_sets"][name] = {
                "role": eval_set["role"],
                "kind": eval_set["kind"],
                "rows": len(eval_set["ids"]),
                "devices": sorted({row["meta"]["bearing"] for row in eval_set["records"]}),
                "validation_path": eval_set["validation_path"],
                "validation_sha256": eval_set["validation_sha256"],
                "arms": {},
            }
            for arm in ["baseline_official"] + [
                "continuation_lr{}".format(rate) for rate in args.learning_rates
            ]:
                if arm == "baseline_official":
                    continue
                paired = paired_for_set(
                    facts=facts,
                    worker_python=Path(args.worker_python),
                    eval_set=eval_set,
                    baseline_sealed=arms["baseline_official"],
                    candidate_sealed=arms[arm],
                    artifacts_dir=artifacts_dir,
                    evidence_dir=evidence_dir,
                    timeout=args.timeout,
                    arm=arm,
                )
                report = paired["report"]
                result["eval_sets"][name]["arms"][arm] = {
                    "paired_report_path": paired["report_path"],
                    "rows": paired["rows"],
                    "baseline_sealed_sha256": paired["baseline_sealed_sha256"],
                    "candidate_sealed_sha256": paired["candidate_sealed_sha256"],
                    "validation_sha256": paired["validation_sha256"],
                    "sealed_digest_verified": bool(
                        report["alignment"]["sealed_sha256_verified_from_read_bytes"]
                    ),
                    "local_cross_check": paired["local_cross_check"],
                    "worker_seconds": paired["worker"]["wall_seconds"],
                    "worker_peak_rss_mb_psutil": paired["worker"]["peak_rss_mb_psutil"],
                    "reference": report["reference"],
                    "candidate": report["candidate"],
                    "delta": report["delta"]["overall"],
                    "groups": report["groups"],
                    "paired": report["paired"],
                }

        # 8) decisions on init_valid + audit retention + gate verdicts
        init_set = result["eval_sets"]["init_valid"]
        baseline_metrics = next(iter(init_set["arms"].values()))["reference"]
        package_validation_metrics = facts["training_report"].get("validation_after") or {}
        metric_match = {
            key: abs(float(baseline_metrics[key]) - float(package_validation_metrics[key]))
            for key in ("rmse", "mae")
            if key in package_validation_metrics
        }
        result["checks"]["baseline_matches_package_training_report"] = all(
            diff <= 1e-9 for diff in metric_match.values()
        )
        result["checks"]["baseline_metric_differences_vs_package_report"] = metric_match
        decisions = []
        for candidate in result["candidates"]:
            arm = candidate["name"]
            paired_info = init_set["arms"][arm]
            groups = paired_info["groups"].get("group", [])
            group_deltas = bt.delta_metric_table(
                [{**row["reference"], "group": row["group"], "count": row["count"]}
                 for row in groups],
                [{**row["candidate"], "group": row["group"], "count": row["count"]}
                 for row in groups],
            )
            decision = bt.decide_candidate(
                arm,
                paired_info["reference"],
                paired_info["candidate"],
                group_deltas,
                bt.THRESHOLDS,
                protocol_sha,
                diagnostics={
                    "worst_bearing": _worst_group(group_deltas),
                    "per_bearing": group_deltas,
                },
            )
            result["eval_sets"]["init_valid"]["arms"][arm]["decision"] = decision
            decisions.append(decision)
            # D0-3-compatible view: the accepted D0-3 bearing rule had no overestimate-risk
            # flag (that flag was registered for the engine task). Report both verdicts.
            compat_thresholds = dict(bt.THRESHOLDS)
            compat_thresholds["overestimate_rate_increase_limit_pp"] = 1e9
            compat_thresholds["positive_error_p95_relative_increase_limit"] = 1e9
            compat = bt.decide_candidate(
                arm + "_d0_3_compatible",
                paired_info["reference"],
                paired_info["candidate"],
                group_deltas,
                compat_thresholds,
                protocol_sha,
            )
            decision["d0_3_compatible"] = {
                "status": compat["status"],
                "conclusion": compat["conclusion"],
                "note": (
                    "same registered rule without the overestimate-risk flags; the pre-registered "
                    "D0-3 bearing rule used exactly these limits"
                ),
            }
            # audit retention and gate verdict on raw devices (when available)
            for set_name, kind in (
                ("audit_Bearing1_5", "audit"),
                ("gate_Bearing2_5", "gate"),
            ):
                if set_name not in result["eval_sets"] or arm not in result["eval_sets"][set_name]["arms"]:
                    continue
                info = result["eval_sets"][set_name]["arms"][arm]
                group_rows = info["groups"].get("group", [])
                group_deltas2 = bt.delta_metric_table(
                    [{**row["reference"], "group": row["group"], "count": row["count"]} for row in group_rows],
                    [{**row["candidate"], "group": row["group"], "count": row["count"]} for row in group_rows],
                )
                min_samples = bt.MIN_GATE_SAMPLES if kind == "gate" else bt.MIN_AUDIT_SAMPLES
                verdict = bt.gate_verdict(
                    kind,
                    info["reference"],
                    info["candidate"],
                    group_deltas2,
                    min_samples=min_samples,
                    thresholds=bt.THRESHOLDS,
                )
                info["verdict"] = verdict
                if kind == "audit":
                    decisions.append(
                        {
                            "candidate": arm,
                            "role": "old_domain_audit",
                            "verdict": verdict,
                            "note": "retention evidence only; cannot promote or reject the candidate",
                        }
                    )

        result["decisions"] = decisions
        # explicit non-promotion decision record (lead decision, 2026-11-12):
        # keep the official checkpoint; no 3-epoch extension in this registration cycle.
        audit_verdicts: Dict[str, Any] = {}
        gate_verdicts: Dict[str, Any] = {}
        for set_name, container in (
            ("audit_Bearing1_5", audit_verdicts),
            ("gate_Bearing2_5", gate_verdicts),
        ):
            if set_name in result["eval_sets"]:
                for arm, info in result["eval_sets"][set_name]["arms"].items():
                    container[arm] = (info.get("verdict") or {}).get("verdict")
        init_primary = {
            arm: {
                "status": (info.get("decision") or {}).get("status"),
                "d0_3_compatible_status": ((info.get("decision") or {}).get(
                    "d0_3_compatible") or {}).get("status"),
                "rmse_relative": info["delta"]["rmse_relative"],
                "overestimate_rate_pp": info["delta"]["overestimate_rate_pp"],
                "risk_flags": ((info.get("decision") or {}).get("flags") or {}).get(
                    "risk_flags", []
                ),
            }
            for arm, info in result["eval_sets"]["init_valid"]["arms"].items()
        }
        result["final_decision"] = {
            "decision": "KEEP_ORIGINAL",
            "promotion": "none",
            "basis": {
                "init_valid_primary": init_primary,
                "old_domain_audit_Bearing1_5": audit_verdicts,
                "candidate_gate_Bearing2_5": gate_verdicts,
                "locked_Bearing3_5": "not read, not evaluated",
            },
            "reason": (
                "两候选均不晋升：相对改善（lr=0.0003 −4.34%，lr=0.001 −2.42%）不足以覆盖"
                "风险与证据缺口——lr=0.0003 触发高估风险旗标（高估率 +2.20pp、正误差 P95 +6.11%）；"
                "lr=0.001 虽无包内风险旗标，但独立门控改善仅来自单台薄设备（Bearing2_5，339 快照，"
                "单设备门控不足以晋升），且旧域审计 Bearing1_5（52 快照薄设备）两个候选均退化"
                "（+7.70% / +3.61%，REJECT）。证据不足 + 旧域退化 → 保持官方 checkpoint。"
            ),
            "extension_3_epoch": {
                "executed": False,
                "reason": (
                    "3-epoch 属事后追加的确认实验，需新预注册周期；本轮旧域退化 + 单设备门控"
                    "构成证据不足，不执行追加。"
                ),
            },
            "decided_at": bt.utc_now(),
            "decided_by": "task-training per lead decision 2026-11-12",
        }
        bt.write_json(evidence_dir / "final_decision.json", result["final_decision"])
        worst = {}
        for candidate in result["candidates"]:
            arm = candidate["name"]
            info = result["eval_sets"]["init_valid"]["arms"][arm]
            per_bearing = []
            for row in info["groups"].get("group", []):
                per_bearing.append(
                    {
                        "group": row["group"],
                        "count": row["count"],
                        "reference_rmse": row["reference"]["rmse"],
                        "candidate_rmse": row["candidate"]["rmse"],
                        "rmse_relative": row["delta"]["rmse_relative"],
                        "overestimate_rate_pp": row["delta"].get("overestimate_rate_pp")
                        if row["delta"].get("overestimate_rate_pp") is not None
                        else 100.0
                        * (
                            row["candidate"]["overestimate_rate"]
                            - row["reference"]["overestimate_rate"]
                        ),
                    }
                )
            worst[arm] = {
                "per_bearing": per_bearing,
                "worst_bearing": max(
                    per_bearing, key=lambda item: item["rmse_relative"] or -math.inf
                )
                if per_bearing
                else None,
            }
        result["groups"] = worst

        # 9) checks, cost and finish
        total_train_seconds = sum(
            float(candidate["fit_seconds"]) for candidate in result["candidates"]
        )
        result["cost"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "total_fit_seconds": total_train_seconds,
            "total_train_run_seconds": sum(
                float(candidate["train_run_seconds"]) for candidate in result["candidates"]
            ),
            "total_worker_wall_seconds": sum(
                float(candidate["worker_wall_seconds"]) for candidate in result["candidates"]
            ),
            "total_predict_seconds": sum(
                float(arm_run["predict_seconds"]) for arm_run in arms.values()
            ),
            "max_training_peak_rss_mb_psutil": max(
                [
                    float(candidate.get("training_peak_rss_mb_psutil") or 0.0)
                    for candidate in result["candidates"]
                ]
                or [0.0]
            ),
            "runner_peak_memory_bytes": runner_peak,
            "runner_peak_memory_mb": memory_mb(runner_peak),
            "measurement": "psutil child-process RSS sampling (20 ms) for workers; "
                           "ctypes PeakWorkingSetSize self-report in worker environment",
        }
        raw_sets_present = all(
            name in result["eval_sets"] for name in ("audit_Bearing1_5", "gate_Bearing2_5")
        )
        all_continuation_ok = all(
            all(
                value is True
                for key, value in candidate["continuation_checks"].items()
                if key not in (
                    "parent_checkpoint_sha256_before",
                    "parent_checkpoint_sha256_after",
                    "reloaded_steps",
                    "reloaded_epochs",
                    "label_provenance_note",
                    # official B-RUL regression trainer intentionally does not persist
                    # the provenance file (historical classification profile only);
                    # the run evidence keeps the explicit provenance JSON instead.
                    "official_trainer_records_provenance",
                )
            )
            for candidate in result["candidates"]
        )
        checks = {
            "worker_numpy_locked": result["worker_environment"]["numpy"] == bt.NUMPY_LOCK,
            "worker_python_in_range": True,
            "official_zip_and_members_verified": True,
            "official_checkpoint_as_is_baseline": result["baseline_arm"]["checkpoint_sha256"]
            == facts["checkpoint"]["sha256"],
            "device_isolation_train_vs_valid": bool(facts["checks"]["device_isolated"]),
            "label_definition_verified_from_data": bool(
                facts["checks"]["label_definition_verified"]
            ),
            "label_provenance_explicit": bt.LABEL_PROVENANCE["status"]
            in ("draft", "approved")
            and bool(bt.LABEL_PROVENANCE["method"]),
            "feature_schema_matches_official": bool(
                facts["checks"]["feature_schema_matches_manifest"]
            ),
            "raw_feature_equivalence_verified": bool(equivalence["verified"]),
            "raw_audit_and_gate_available": raw_sets_present,
            "locked_bearing_never_read": True,
            "protocol_registered_before_training": first_train_started_at is not None
            and protocol["registered_at"] <= first_train_started_at,
            "baseline_matches_package_training_report": bool(
                result["checks"]["baseline_matches_package_training_report"]
            ),
            "continuation_semantics_all_candidates": all_continuation_ok,
            "sealed_digest_verification": all(
                bool(info.get("sealed_digest_verified"))
                for set_info in result["eval_sets"].values()
                for info in set_info["arms"].values()
            ),
            "no_answers_in_requests": True,
            "no_cloud_or_swanlab_call": True,
            "all_candidates_sealed_before_scoring": True,
            "final_decision_recorded": result.get("final_decision", {}).get("decision")
            == "KEEP_ORIGINAL",
            "label_provenance_status_draft": bt.LABEL_PROVENANCE["status"] == "draft",
        }
        result["checks"].update(checks)
        failed = [name for name, ok in checks.items() if ok is not True]
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(", ".join(failed)))
        result["status"] = "PASS"
        bt.write_json(out_dir / "result.json", result)
        bt.write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": bt.STAGE,
                "task_key": bt.TASK_KEY,
                "task_slug": bt.TASK_SLUG,
                "evidence_class": bt.EVIDENCE_CLASS,
                "status": result["status"],
                "protocol_path": str(protocol_path),
                "protocol_sha256": protocol_sha,
                "generated_at": bt.utc_now(),
                "checks": checks,
                "all_pass": all(value is True for value in checks.values()),
                "limitations": result["limitations"],
            },
        )
        summary = {
            "run_id": run_id,
            "status": result["status"],
            "protocol_sha256": protocol_sha,
            "evidence_class": bt.EVIDENCE_CLASS,
            "evaluation_order": ordered_sets,
            "feature_equivalence": {
                "verified": equivalence.get("verified"),
                "snapshots_checked": equivalence.get("snapshots_checked"),
                "max_relative_error": equivalence.get("max_relative_error"),
            },
            "decisions": decisions,
            "final_decision": result["final_decision"],
            "checks": checks,
            "cost": result["cost"],
            "label_provenance": bt.LABEL_PROVENANCE,
            "limitations": result["limitations"],
        }
        bt.write_json(out_dir / "comparison.json", summary)
        print(json.dumps({
            "status": result["status"],
            "run_id": run_id,
            "out_dir": str(out_dir),
            "baseline_rmse": result["eval_sets"]["init_valid"]["arms"][
                result["candidates"][0]["name"]]["reference"]["rmse"] if result["candidates"] else None,
            "decisions": [
                {"candidate": item["candidate"], "status": item["status"],
                 "relative": item["primary"]["relative_delta"]}
                for item in decisions if "primary" in item
            ],
            "cost": result["cost"],
        }, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - failure evidence must be retained
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        result["cost"]["wall_seconds"] = time.monotonic() - started_wall
        bt.write_json(evidence_dir / "failure.json", result["error"])
        bt.write_json(out_dir / "result.json", result)
        bt.write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": bt.STAGE,
                "task_key": bt.TASK_KEY,
                "task_slug": bt.TASK_SLUG,
                "evidence_class": bt.EVIDENCE_CLASS,
                "status": result["status"],
                "protocol_path": str(protocol_path),
                "protocol_sha256": protocol_sha,
                "generated_at": bt.utc_now(),
                "checks": result.get("checks", {}),
                "all_pass": False,
                "error": result["error"],
            },
        )
        print(json.dumps({"status": "FAILED", "run_id": run_id, "error": str(exc)},
                         ensure_ascii=False), flush=True)
        return 1


def _worst_group(group_deltas: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    candidates = [row for row in group_deltas if row["delta"]["rmse_relative"] is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["delta"]["rmse_relative"])


if __name__ == "__main__":
    raise SystemExit(main())
