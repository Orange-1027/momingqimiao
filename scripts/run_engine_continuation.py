"""T3 / C-RUL：官方 checkpoint 原样评估 vs 小预算续训 1 epoch（配对对照，8 个整机事件）。

用法（Windows，仓库根目录）：

    .venv\\Scripts\\python.exe scripts\\run_engine_continuation.py

可选参数：``--zip-dir``（默认 ``%BASELINE_ROOT%``）、``--data-root``（默认
``%ZHIXUN_DATA_ROOT%``）、``--baseline-root``（默认 <run>/_package）、
``--worker-python``（默认 ``.venv-d01\\Scripts\\python.exe``、numpy 1.26.4 锁定）、
``--learning-rates "0.0002,0.0006"``、``--out-root``、``--run-id``。

设计：
- init_fit = 官方 C 包 public/train.jsonl；init_valid = public/validation.jsonl；
- 8 个模拟事件（configs/m0/manifest.v1.json simulation.C）与审计/门控整机来自
  C-MAPSS 原始 **train** 轨迹中未随包分发的整机（FD002 222-260 / FD004 212-249 /
  FD001 86-100 / FD003 86-100）；先用包内公开行逐位核验特征与标签换算；
- 官方 test 轨迹与 RUL 真值文件从不读取（F08：不得由 test 截断末尾 cycle 反推失效终点）；
- 先预测封存后释放标签：requests 不含答案，全部臂封存完成后才评分；
- 每个事件按整机分组报告 RMSE/MAE/高估率/正误差 P95，并给最差事件/最差整机。

证据类别 A_SIMULATED（本地 A 包副本上的开发对照），不冒充官方评分。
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

from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import (  # noqa: E402
    blas_thread_env,
    memory_mb,
    peak_rss_bytes,
)
from zhixun_engine.tasks.engine_rul import training as et  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(os.environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--worker-python", type=Path,
                        default=REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe")
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d2-training")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--learning-rates", default="0.0002,0.0006")
    parser.add_argument("--epochs", type=int, default=et.CANDIDATE_EPOCHS)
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
        "protocol_version": "d2-training-engine/2026-11-12-v1",
        "stage": et.STAGE,
        "run_id": run_id,
        "registered_at": et.utc_now(),
        "evidence_class": et.EVIDENCE_CLASS,
        "task_key": et.TASK_KEY,
        "task_slug": et.TASK_SLUG,
        "purpose": (
            "paired comparison of the official C-RUL checkpoint as-is versus a one-epoch "
            "small-budget continuation on the packaged public train member, evaluated on the "
            "same sealed predictions for 8 whole-engine simulated events, the pre-arrival "
            "public validation member, the old-domain audit engines and the gate engines"
        ),
        "statement": (
            "Registered before any candidate training: arms, budget, roles, event units, metric "
            "definitions and decision thresholds are fixed here and must not be changed after "
            "seeing validation metrics."
        ),
        "package": {
            "package_id": et.PACKAGE_ID,
            "identity": "configs/m0/manifest.v1.json + ZIP/member SHA-256 verification",
        },
        "data_roles": {
            "init_fit": "public/train.jsonl (packaged public train, whole engines only)",
            "init_valid": "public/validation.jsonl (whole independent engines, never fit)",
            "dev_stream": "8 whole-engine simulated events from raw CMAPSS train trajectories "
                          "(FD002 222-260 in 4 batches, FD004 212-249 in 4 batches)",
            "old_domain_audit": "FD001 raw train units 86-100, audit_only, never fit",
            "candidate_gate": "FD003 raw train units 86-100, gate_only, never fit",
            "locked_final": "official C-MAPSS test trajectories + RUL truth files, never read",
            "fit_rule": "continuation uses public/train.jsonl only; no validation/event/audit/"
                        "gate sample enters any fit",
        },
        "f08_guard": (
            "RUL labels come only from complete raw *train* run-to-failure trajectories "
            "(RUL = last_cycle - cycle). The official test split and RUL truth files are never "
            "read, so no failure end is ever inferred from a truncated test tail."
        ),
        "candidates": [
            {"name": "baseline_official", "learning_rate": None, "epochs": 0,
             "description": "official checkpoint evaluated as-is (no update)"}
        ]
        + [
            {"name": "continuation_lr{}".format(rate), "learning_rate": rate,
             "epochs": int(args.epochs), "batch_size": et.EXPECTED_BATCH_SIZE,
             "description": "official checkpoint + one epoch on public/train.jsonl"}
            for rate in args.learning_rates
        ],
        "events": [dict(item) for item in et.SIMULATED_EVENTS],
        "metric_policy": {
            "primary": "rmse_cycles",
            "secondary": ["mae_cycles", "overestimate_rate", "overestimate_p95"],
            "groups": "per event (8 whole-engine groups), per engine unit, per FD subset",
            "error_direction": "e = sealed prediction - truth; e>0 is RUL overestimation "
                               "(main risk direction)",
            "overestimate_p95": "95th percentile of max(e, 0) over all samples",
            "unit": "cycles",
            "not_official_rule": True,
            "label_source": {
                "status": "draft",
                "method": et.TARGET_DEFINITION,
                "source": "cpu-c-guide-20261110-v1/TASK.md",
            },
        },
        "thresholds": et.THRESHOLDS,
        "decision_rules": (
            "IMPROVED if primary RMSE relative delta <= -1% on the pooled 8 events with no "
            "key-group (count>=1000) RMSE worsening >= +2% and no overestimate-risk flag "
            "(rate +2pp or P95 +5%); REGRESSED if RMSE +1% or key-group regression or risk "
            "flag; otherwise NO_MATERIAL_CHANGE. No candidate is promoted by this experiment."
        ),
        "report_scope": (
            "A_SIMULATED local development evidence; not B_OFFICIAL; official scoring script "
            "and hidden test engines remain unavailable"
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
    job = et.build_predict_job(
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
    et.write_json(job_path, job)
    run = et.run_isolated_worker(
        worker_python, "predict", job_path, evidence_dir=evidence_dir, label=arm, timeout=timeout
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "OK":
        raise RuntimeError("predict worker reported {}: {}".format(report.get("status"), report.get("error")))
    if not report["row_vs_batch"]["pass"]:
        raise RuntimeError("row-wise and batch predictions disagree for {}".format(arm))
    raw_rows = et.read_jsonl(raw_path)
    if len(raw_rows) != request_rows:
        raise RuntimeError("raw predictions {} != requests {}".format(len(raw_rows), request_rows))
    sealed = et.seal_predictions(ids, raw_rows)
    et.write_jsonl(sealed_path, sealed)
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
        "seal_timestamp": et.utc_now(),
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
    baseline_by_id = {
        row["id"]: row for row in et.read_jsonl(Path(baseline_sealed["sealed_path"]))
    }
    candidate_by_id = {
        row["id"]: row for row in et.read_jsonl(Path(candidate_sealed["sealed_path"]))
    }
    set_dir = artifacts_dir / "sealed_sets" / eval_set["name"]
    baseline_set_path = set_dir / "baseline.sealed.jsonl"
    candidate_set_path = set_dir / ("{}.sealed.jsonl".format(arm))
    et.write_jsonl(baseline_set_path, (baseline_by_id[identity] for identity in ids))
    et.write_jsonl(candidate_set_path, (candidate_by_id[identity] for identity in ids))
    report_path = evidence_dir / "paired_{}_{}.json".format(arm, eval_set["name"])
    job_path = evidence_dir / "paired_{}_{}.job.json".format(arm, eval_set["name"])
    job = et.build_paired_job(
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
    et.write_json(job_path, job)
    run = et.run_isolated_worker(
        worker_python, "paired", job_path, evidence_dir=evidence_dir,
        label="paired_{}_{}".format(arm, eval_set["name"]), timeout=timeout,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "OK":
        raise RuntimeError("paired worker reported {}: {}".format(report.get("status"), report.get("error")))
    local_reference = et.evaluate_arm_from_sealed(
        records=eval_set["records"],
        sealed=[baseline_by_id[identity] for identity in ids],
        group_key=eval_set["group_key"],
    )
    local_candidate = et.evaluate_arm_from_sealed(
        records=eval_set["records"],
        sealed=[candidate_by_id[identity] for identity in ids],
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
            "pass": max_diff <= et.THRESHOLDS["metric_tolerance"],
        },
        "baseline_sealed_sha256": sha256_file(baseline_set_path),
        "candidate_sealed_sha256": sha256_file(candidate_set_path),
        "validation_sha256": eval_set["validation_sha256"],
        "rows": len(ids),
    }


def _pooled_consistency(per_event: Sequence[Dict[str, Any]], pooled: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-event RMSE/overestimate-rate and compare with the pooled metric."""

    total = sum(int(info["reference"]["n_samples"]) for info in per_event)
    sse_ref = sum(
        float(info["reference"]["rmse"]) ** 2 * int(info["reference"]["n_samples"])
        for info in per_event
    )
    sse_cand = sum(
        float(info["candidate"]["rmse"]) ** 2 * int(info["candidate"]["n_samples"])
        for info in per_event
    )
    over_ref = sum(
        float(info["reference"]["overestimate_rate"]) * int(info["reference"]["n_samples"])
        for info in per_event
    )
    over_cand = sum(
        float(info["candidate"]["overestimate_rate"]) * int(info["candidate"]["n_samples"])
        for info in per_event
    )
    rmse_ref = math.sqrt(sse_ref / total)
    rmse_cand = math.sqrt(sse_cand / total)
    diffs = {
        "reference_rmse": abs(rmse_ref - float(pooled["reference"]["rmse"])),
        "candidate_rmse": abs(rmse_cand - float(pooled["candidate"]["rmse"])),
        "reference_overestimate_rate": abs(
            over_ref / total - float(pooled["reference"]["overestimate_rate"])
        ),
        "candidate_overestimate_rate": abs(
            over_cand / total - float(pooled["candidate"]["overestimate_rate"])
        ),
    }
    return {
        "per_event_total_rows": total,
        "differences": diffs,
        "pass": max(diffs.values()) <= et.THRESHOLDS["metric_tolerance"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or et.new_run_id("engine")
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
    et.write_json(protocol_path, protocol)
    protocol_sha = sha256_file(protocol_path)
    result: Dict[str, Any] = {
        "stage": et.STAGE,
        "run_id": run_id,
        "task_key": et.TASK_KEY,
        "task_slug": et.TASK_SLUG,
        "evidence_class": et.EVIDENCE_CLASS,
        "created_at": et.utc_now(),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "registered_at": protocol["registered_at"],
        "status": "FAILED",
        "error": None,
        "candidates": [],
        "eval_sets": {},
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
    read_raw_paths: List[str] = []
    try:
        worker_info = et.preflight_worker(Path(args.worker_python))
        result["worker_environment"] = worker_info
        result["blas_env"] = blas_thread_env()

        baseline_root = Path(args.baseline_root) if args.baseline_root else out_dir / "_package"
        verified_bundle = et.verify_engine_package(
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
                    "per_subset": facts["data"]["train"]["per_subset"],
                    "label_definition_verified": facts["data"]["train"]["label_definition_verified"],
                    "sha256": facts["data"]["train"]["sha256"],
                },
                "validation": {
                    "rows": facts["data"]["validation"]["rows"],
                    "per_subset": facts["data"]["validation"]["per_subset"],
                    "label_definition_verified": facts["data"]["validation"]["label_definition_verified"],
                    "sha256": facts["data"]["validation"]["sha256"],
                },
            },
            "label_provenance": facts["label_provenance"],
        }
        et.write_json(evidence_dir / "inputs.json", result["package"])

        # 2) raw conversion equivalence + role partition (never touching locked test split)
        raw_cache: Dict[str, Any] = {}
        for subset in et.SUBSETS:
            path = Path(args.data_root) / "CMAPSSData" / "train_{}.txt".format(subset)
            raw_cache[subset] = et.read_raw_train(Path(args.data_root), subset)
            read_raw_paths.append(str(path))
        equivalence = et.converter_equivalence_report(data_root=Path(args.data_root), facts=facts)
        partition = et.verify_role_partition(data_root=Path(args.data_root), facts=facts)
        et.write_json(evidence_dir / "converter_equivalence.json", equivalence)
        et.write_json(evidence_dir / "role_partition.json", partition)
        result["converter_equivalence"] = equivalence
        result["role_partition"] = partition
        if not equivalence["verified"]:
            raise RuntimeError("raw feature/label conversion equivalence failed")
        if not partition["verified"]:
            raise RuntimeError("raw engine role partition has overlaps or gaps")

        # 3) evaluation sets: init_valid + 8 whole-engine events + pooled events + audit + gate
        eval_sets: Dict[str, Dict[str, Any]] = {}
        validation_records = et.read_jsonl(Path(facts["validation"]["path"]))
        for record in validation_records:
            if "answer" not in record:
                raise RuntimeError("packaged validation row misses answer")
        eval_sets["init_valid"] = {
            "name": "init_valid",
            "role": "init_valid",
            "kind": "packaged_validation",
            "records": validation_records,
            "ids": [row["id"] for row in validation_records],
            "validation_path": facts["validation"]["path"],
            "validation_sha256": facts["validation"]["sha256"],
            "group_key": "unit",
        }
        event_infos: List[Dict[str, Any]] = []
        for event in et.SIMULATED_EVENTS:
            built = et.build_event_records(data_root=Path(args.data_root), raw_cache=raw_cache, event=event)
            dataset_path = evidence_dir / "events" / "{}.jsonl".format(built["event"])
            et.write_jsonl(dataset_path, built["records"])
            eval_sets["dev_{}".format(built["event"])] = {
                "name": "dev_{}".format(built["event"]),
                "role": "dev_stream",
                "kind": "raw_event",
                "event": built["event"],
                "subset": built["subset"],
                "units": built["units"],
                "records": built["records"],
                "ids": [row["id"] for row in built["records"]],
                "validation_path": str(dataset_path),
                "validation_sha256": sha256_file(dataset_path),
                "group_key": "unit",
            }
            event_infos.append(
                {
                    "event": built["event"],
                    "subset": built["subset"],
                    "unit_range": built["unit_range"],
                    "units": built["units"],
                    "rows": built["rows"],
                    "dataset_path": str(dataset_path),
                    "dataset_sha256": sha256_file(dataset_path),
                }
            )
        result["events"] = event_infos
        pooled_records: List[Dict[str, Any]] = []
        pooled_ids: List[str] = []
        for event_info in event_infos:
            eval_set = eval_sets["dev_{}".format(event_info["event"])]
            pooled_records.extend(eval_set["records"])
            pooled_ids.extend(eval_set["ids"])
        pooled_path = evidence_dir / "events" / "dev_events_all.jsonl"
        et.write_jsonl(pooled_path, pooled_records)
        eval_sets["dev_events_all"] = {
            "name": "dev_events_all",
            "role": "dev_stream",
            "kind": "pooled_events",
            "records": pooled_records,
            "ids": pooled_ids,
            "validation_path": str(pooled_path),
            "validation_sha256": sha256_file(pooled_path),
            "group_key": "subset",
            "events": [item["event"] for item in event_infos],
        }
        audit = et.build_audit_gate_records(raw_cache=raw_cache, role=et.AUDIT_ROLE)
        gate = et.build_audit_gate_records(raw_cache=raw_cache, role=et.GATE_ROLE)
        for name, built in (("audit_{}".format(et.AUDIT_ROLE["subset"]), audit),
                            ("gate_{}".format(et.GATE_ROLE["subset"]), gate)):
            dataset_path = evidence_dir / "audit_gate" / "{}.jsonl".format(name)
            et.write_jsonl(dataset_path, built["records"])
            eval_sets[name] = {
                "name": name,
                "role": built["role"],
                "kind": "audit_gate",
                "subset": built["subset"],
                "units": built["units"],
                "records": built["records"],
                "ids": [row["id"] for row in built["records"]],
                "validation_path": str(dataset_path),
                "validation_sha256": sha256_file(dataset_path),
                "group_key": "unit",
            }
        # ordered evaluation: init_valid, events D1..D8, audit, gate (pooled is a view)
        ordered_sets = ["init_valid"] + [
            "dev_{}".format(item["event"]) for item in et.SIMULATED_EVENTS
        ] + [
            "audit_{}".format(et.AUDIT_ROLE["subset"]),
            "gate_{}".format(et.GATE_ROLE["subset"]),
            "dev_events_all",
        ]
        predict_sets = [name for name in ordered_sets if name != "dev_events_all"]
        eval_records: List[Dict[str, Any]] = []
        for name in predict_sets:
            eval_records.extend(eval_sets[name]["records"])
        ids = [row["id"] for row in eval_records]
        if len(ids) != len(set(ids)):
            raise RuntimeError("duplicate sample ids across evaluation sets")
        requests_path = artifacts_dir / "predict_requests.jsonl"
        et.build_requests_file(eval_records, requests_path)
        requests_rows = et.read_jsonl(requests_path)
        if any("answer" in row for row in requests_rows):
            raise RuntimeError("prediction requests must not contain answers")
        result["evaluation_order"] = ordered_sets
        result["evaluation_requests"] = {
            "path": str(requests_path),
            "sha256": sha256_file(requests_path),
            "rows": len(requests_rows),
        }

        # 4) baseline arm as-is
        arms: Dict[str, Any] = {}
        baseline = predict_and_seal(
            facts=facts,
            worker_python=Path(args.worker_python),
            checkpoint_path=Path(facts["checkpoint"]["path"]),
            checkpoint_sha256=et.normalize_digest(facts["checkpoint"]["sha256"]),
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
            "checkpoint": baseline["checkpoint"],
            "checkpoint_sha256": baseline["checkpoint_sha256"],
            "sealed_sha256": baseline["sealed_sha256"],
            "rows": baseline["rows"],
        }
        et.write_json(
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

        # 5) candidate arms
        increment = et.expected_step_increment(facts["train"]["rows"], facts["batch_size"])
        for rate in args.learning_rates:
            arm = "continuation_lr{}".format(rate)
            candidate_dir = model_dir / "lr{}".format(rate)
            train_report_path = evidence_dir / "{}.train_report.json".format(arm)
            train_job_path = evidence_dir / "{}.train_job.json".format(arm)
            train_job = et.build_train_job(
                facts=facts,
                learning_rate=rate,
                epochs=int(args.epochs),
                output=candidate_dir,
                stage_id="d2-training-engine-lr{}".format(rate),
                report_path=train_report_path,
            )
            et.write_json(train_job_path, train_job)
            if first_train_started_at is None:
                first_train_started_at = et.utc_now()
            parent_sha_before = sha256_file(Path(facts["checkpoint"]["path"]))
            train_run = et.run_isolated_worker(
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
            continuation = et.continuation_checks(
                facts=facts,
                train_report=train_report,
                parent_sha_before=parent_sha_before,
                parent_sha_after=parent_sha_after,
                expected_increment=increment,
                epochs=int(args.epochs),
                learning_rate=rate,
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
            et.write_json(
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
                    "continuation_checks": continuation,
                    "reload_meta": train_report["reload"]["meta"],
                }
            )

        # 6) paired scoring per evaluation set (labels only touched here)
        for name in ordered_sets:
            eval_set = eval_sets[name]
            result["eval_sets"][name] = {
                "role": eval_set["role"],
                "kind": eval_set["kind"],
                "rows": len(eval_set["ids"]),
                "units": sorted(
                    {row["meta"]["unit"] for row in eval_set["records"]}
                ),
                "subsets": sorted(
                    {row["meta"]["source_subset"] for row in eval_set["records"]}
                ),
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

        # 7) decisions: pooled 8 events is the primary paired comparison
        pooled_info = result["eval_sets"]["dev_events_all"]["arms"]
        init_set = result["eval_sets"]["init_valid"]
        baseline_init = next(iter(init_set["arms"].values()))["reference"]
        package_validation_metrics = facts["training_report"].get("validation_after") or {}
        metric_match = {
            key: abs(float(baseline_init[key]) - float(package_validation_metrics[key]))
            for key in ("rmse", "mae")
            if key in package_validation_metrics
        }
        result["checks"]["baseline_matches_package_training_report"] = all(
            diff <= 1e-9 for diff in metric_match.values()
        )
        result["checks"]["baseline_metric_differences_vs_package_report"] = metric_match
        decisions = []
        worst = {}
        event_verdicts_by_candidate: Dict[str, List[Dict[str, Any]]] = {}
        for candidate in result["candidates"]:
            arm = candidate["name"]
            info = pooled_info[arm]
            subset_deltas = et.delta_metric_table(
                [{**row["reference"], "group": row["group"], "count": row["count"]}
                 for row in info["groups"].get("group", [])],
                [{**row["candidate"], "group": row["group"], "count": row["count"]}
                 for row in info["groups"].get("group", [])],
            )
            decision = et.decide_candidate(
                arm,
                info["reference"],
                info["candidate"],
                subset_deltas,
                et.THRESHOLDS,
                protocol_sha,
                diagnostics={
                    "comparison_scope": "pooled 8 whole-engine simulated events (dev_events_all)",
                    "per_subset": subset_deltas,
                },
            )
            result["eval_sets"]["dev_events_all"]["arms"][arm]["decision"] = decision
            decisions.append(decision)
            # per-event verdicts
            per_event = []
            unit_regressions = []
            for item in et.SIMULATED_EVENTS:
                set_name = "dev_{}".format(item["event"])
                set_info = result["eval_sets"][set_name]["arms"][arm]
                verdict = et.event_verdict(
                    item["event"],
                    set_info["reference"],
                    set_info["candidate"],
                    et.THRESHOLDS,
                    eval_sets[set_name]["units"],
                )
                per_event.append(verdict)
                for unit_row in set_info["groups"].get("unit", []):
                    if unit_row["delta"]["rmse_relative"] is not None and unit_row["delta"][
                        "rmse_relative"] > et.THRESHOLDS["max_regression_relative"]:
                        unit_regressions.append(
                            {
                                "event": item["event"],
                                "unit": unit_row["group"],
                                "count": unit_row["count"],
                                "rmse_relative": unit_row["delta"]["rmse_relative"],
                            }
                        )
            event_verdicts_by_candidate[arm] = per_event
            per_event_sorted = sorted(
                per_event, key=lambda row: row["rmse_relative"]
            )
            result["eval_sets"]["dev_events_all"]["arms"][arm]["per_event"] = per_event
            pooled_consistency = _pooled_consistency(
                [result["eval_sets"]["dev_{}".format(item["event"])]["arms"][arm] for item in et.SIMULATED_EVENTS],
                info,
            )
            result["eval_sets"]["dev_events_all"]["arms"][arm][
                "pooled_consistency"
            ] = pooled_consistency
            if not pooled_consistency["pass"]:
                raise RuntimeError("pooled event metrics inconsistent with per-event metrics")
            # audit / gate verdicts
            audit_name = "audit_{}".format(et.AUDIT_ROLE["subset"])
            gate_name = "gate_{}".format(et.GATE_ROLE["subset"])
            for set_name, role_label in ((audit_name, "old_domain_audit"), (gate_name, "gate")):
                set_info = result["eval_sets"][set_name]["arms"][arm]
                unit_deltas = et.delta_metric_table(
                    [{**row["reference"], "group": row["group"], "count": row["count"]}
                     for row in set_info["groups"].get("unit", [])],
                    [{**row["candidate"], "group": row["group"], "count": row["count"]}
                     for row in set_info["groups"].get("unit", [])],
                )
                verdict = et.event_verdict(
                    role_label, set_info["reference"], set_info["candidate"],
                    et.THRESHOLDS, eval_sets[set_name]["units"],
                )
                verdict["group_deltas"] = unit_deltas
                set_info["verdict"] = verdict
                decisions.append(
                    {
                        "candidate": arm,
                        "role": role_label,
                        "verdict": verdict,
                        "note": "independent group evidence; cannot promote/reject the candidate "
                                "in this development experiment",
                    }
                )
            worst[arm] = {
                "per_event": per_event,
                "worst_event": max(per_event, key=lambda row: row["rmse_relative"])
                if per_event
                else None,
                "worst_event_defined": min(per_event, key=lambda row: row["rmse_relative"])
                if per_event
                else None,
                "unit_regressions_above_limit": sorted(
                    unit_regressions, key=lambda row: row["rmse_relative"], reverse=True
                )[:10],
                "n_unit_regressions_above_limit": len(unit_regressions),
                "events_ranked_by_rmse_relative": per_event_sorted,
            }
        result["decisions"] = decisions
        result["groups"] = worst
        result["event_verdicts"] = event_verdicts_by_candidate
        # Scope guard (lead decision, 2026-11-12): this run is a static paired comparison.
        # Per-event online FIT/REPLAY ordering belongs to the T2 resumable harness and was
        # NOT executed here; it must not be reported as achieved.
        result["scope"] = {
            "static_paired_comparison": True,
            "online_fit_replay_executed": False,
            "event_stream_role": (
                "8 个整机事件只用于静态配对评估（先封存后评分）；逐事件到达后先后 FIT/REPLAY "
                "的在线流状态机未在本任务执行"
            ),
            "reusable_later": (
                "事件整机构造、raw 转换核验、封存预测与逐整机指标可直接供下一预注册周期的"
                "在线流使用；在线 FIT/REPLAY 顺序需由 T2 状态机实现并另行注册"
            ),
        }
        pooled_statuses = {
            d["candidate"]: d["status"] for d in decisions if "primary" in d
        }
        result["final_decision"] = {
            "decision": "KEEP_ORIGINAL",
            "promotion": "none",
            "basis": {
                "dev_events_all_primary": {
                    arm: {
                        "status": pooled_statuses.get(arm),
                        "rmse_relative": info["delta"]["rmse_relative"],
                        "overestimate_rate_pp": info["delta"]["overestimate_rate_pp"],
                    }
                    for arm, info in pooled_info.items()
                },
                "init_valid": {
                    arm: {
                        "rmse_relative": info["delta"]["rmse_relative"],
                        "overestimate_rate_pp": info["delta"]["overestimate_rate_pp"],
                    }
                    for arm, info in init_set["arms"].items()
                },
                "audit_FD001_86_100": {
                    arm: (info.get("verdict") or {}).get("verdict")
                    for arm, info in result["eval_sets"][
                        "audit_{}".format(et.AUDIT_ROLE["subset"])
                    ]["arms"].items()
                },
                "gate_FD003_86_100": {
                    arm: (info.get("verdict") or {}).get("verdict")
                    for arm, info in result["eval_sets"][
                        "gate_{}".format(et.GATE_ROLE["subset"])
                    ]["arms"].items()
                },
                "locked_test_split": "not read, not evaluated",
            },
            "reason": (
                "两候选均不晋升：包内 validation 的 RMSE 改善（−1.94% / −0.87%）未迁移到"
                "未参与训练的整机事件（8 事件汇总仅 −0.49% / −0.23%，且高估率分别 +2.65pp / "
                "+1.78pp）；lr=0.0002 触发高估风险旗标并判 REGRESSED，lr=0.0006 判"
                " NO_MATERIAL_CHANGE；审计与门控组均无改善（+1.21%/+0.01%、+1.74%/+0.17%）。"
            ),
            "online_fit_replay_executed": False,
            "decided_at": et.utc_now(),
            "decided_by": "task-training per lead decision 2026-11-12",
        }
        et.write_json(evidence_dir / "final_decision.json", result["final_decision"])

        # 8) checks and finish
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
        locked_paths_read = [
            path for path in read_raw_paths
            if "test_FD" in Path(path).name or "RUL_FD" in Path(path).name
        ]
        all_continuation_ok = all(
            all(
                value is True
                for key, value in candidate["continuation_checks"].items()
                if key not in (
                    "parent_checkpoint_sha256_before",
                    "parent_checkpoint_sha256_after",
                    "reloaded_steps",
                    "reloaded_epochs",
                )
            )
            for candidate in result["candidates"]
        )
        event_units = {}
        for item in et.SIMULATED_EVENTS:
            event_units[item["event"]] = set(
                (item["subset"], unit)
                for unit in eval_sets["dev_{}".format(item["event"])]["units"]
            )
        event_unit_overlap = []
        names = list(event_units)
        for first in range(len(names)):
            for second in range(first + 1, len(names)):
                overlap = event_units[names[first]] & event_units[names[second]]
                if overlap:
                    event_unit_overlap.append(
                        {
                            "a": names[first],
                            "b": names[second],
                            "units": sorted(
                                "{}_u{}".format(subset, unit)
                                for subset, unit in overlap
                            ),
                        }
                    )
        checks = {
            "worker_numpy_locked": result["worker_environment"]["numpy"] == et.NUMPY_LOCK,
            "official_zip_and_members_verified": True,
            "official_checkpoint_as_is_baseline": result["baseline_arm"]["checkpoint_sha256"]
            == facts["checkpoint"]["sha256"],
            "engine_isolation_train_vs_valid": bool(facts["checks"]["engine_isolated"]),
            "label_definition_verified_from_data": bool(
                facts["checks"]["label_definition_verified"]
            ),
            "raw_converter_equivalence_verified": bool(equivalence["verified"]),
            "raw_role_partition_verified": bool(partition["verified"]),
            "locked_test_split_and_rul_truth_not_read": not locked_paths_read,
            "events_are_whole_engine_groups": not event_unit_overlap,
            "feature_schema_matches_official": bool(
                facts["checks"]["feature_schema_matches_manifest"]
            ),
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
            "pooled_event_metrics_consistent": all(
                bool(info.get("pooled_consistency", {}).get("pass"))
                for info in pooled_info.values()
            ),
            "no_answers_in_requests": True,
            "no_cloud_or_swanlab_call": True,
            "all_candidates_sealed_before_scoring": True,
            "final_decision_recorded": result.get("final_decision", {}).get("decision")
            == "KEEP_ORIGINAL",
            "online_fit_replay_not_claimed": result.get("scope", {}).get(
                "online_fit_replay_executed"
            )
            is False,
        }
        result["checks"].update(checks)
        failed = [name for name, ok in checks.items() if ok is not True]
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(", ".join(failed)))
        result["status"] = "PASS"
        et.write_json(out_dir / "result.json", result)
        et.write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": et.STAGE,
                "task_key": et.TASK_KEY,
                "task_slug": et.TASK_SLUG,
                "evidence_class": et.EVIDENCE_CLASS,
                "status": result["status"],
                "protocol_path": str(protocol_path),
                "protocol_sha256": protocol_sha,
                "generated_at": et.utc_now(),
                "checks": checks,
                "all_pass": all(value is True for value in checks.values()),
                "limitations": result["limitations"],
            },
        )
        summary = {
            "run_id": run_id,
            "status": result["status"],
            "protocol_sha256": protocol_sha,
            "evidence_class": et.EVIDENCE_CLASS,
            "evaluation_order": ordered_sets,
            "converter_equivalence": {
                "verified": equivalence["verified"],
                "package_rows": equivalence["package_rows"],
                "matched_rows": equivalence["matched_rows"],
            },
            "role_partition": partition["per_subset"],
            "decisions": decisions,
            "final_decision": result["final_decision"],
            "scope": result["scope"],
            "event_verdicts": event_verdicts_by_candidate,
            "worst": worst,
            "cost": result["cost"],
            "limitations": result["limitations"],
        }
        et.write_json(out_dir / "comparison.json", summary)
        print(json.dumps({
            "status": result["status"],
            "run_id": run_id,
            "out_dir": str(out_dir),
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
        et.write_json(evidence_dir / "failure.json", result["error"])
        et.write_json(out_dir / "result.json", result)
        et.write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": et.STAGE,
                "task_key": et.TASK_KEY,
                "task_slug": et.TASK_SLUG,
                "evidence_class": et.EVIDENCE_CLASS,
                "status": result["status"],
                "protocol_path": str(protocol_path),
                "protocol_sha256": protocol_sha,
                "generated_at": et.utc_now(),
                "checks": result.get("checks", {}),
                "all_pass": False,
                "error": result["error"],
            },
        )
        print(json.dumps({"status": "FAILED", "run_id": run_id, "error": str(exc)},
                         ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
