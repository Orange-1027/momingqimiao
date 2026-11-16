"""D0-4: freeze the three selected starting points for D1-Dn local simulation.

Streamlined execution: verifies only the three selected artifacts (digest, official
origin, parent chain, task/feature/unit, cumulative steps), loads each once with
the packaged ``Model.load`` inside the locked worker, performs one wrong-digest
rejection check per artifact, and writes the machine-readable freeze manifest,
selection record and load-verification record under
``outputs/experiments/d0-4/``.

No training, no Qwen, no D1-Dn data, no Harness simulation and no change to the
historical artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from zhixun_engine.tasks.d0_baseline import NUMPY_LOCK, PYTHON_MAX, PYTHON_MIN
from zhixun_engine.tasks.d0_baseline.manifest import (
    REPO_ROOT,
    load_manifest,
    read_verified_bytes,
    sha256_bytes,
    sha256_file,
)
from zhixun_engine.tasks.d0_baseline.runner import (
    DEFAULT_BASELINE_ROOT,
    DEFAULT_WORKER,
    _ensure_utf8,
    _preflight_worker,
    _run_worker,
    _write_json,
    utc_now,
)

D0_4_ROOT = REPO_ROOT / "outputs" / "experiments" / "d0-4"
D0_3_ROOT = REPO_ROOT / "outputs" / "experiments" / "d0-3"
ENGINE_CANDIDATE_ID = "d0-3-engine-20261111T143515Z-9bbefae7"
SCOPE = (
    "D1-Dn local simulation only. Formal evaluation starts from the "
    "platform-designated checkpoint; this freeze does not replace it."
)
WRONG_DIGEST = "0" * 64


def _latest(pattern: str, root: Path = D0_3_ROOT) -> Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise RuntimeError("missing required record: {}".format(pattern))
    return matches[-1]


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _repo_rel(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _schema_sha(feature_paths: List[str]) -> str:
    return "sha256:" + sha256_bytes(
        json.dumps(feature_paths, ensure_ascii=False).encode("utf-8")
    )


def _official_specs(
    manifest: Dict[str, Any], baseline_root: Path
) -> List[Dict[str, Any]]:
    specs = []
    for slug, key in (("gas", "A"), ("bearing", "B")):
        spec = manifest["tasks"][key]
        baseline_dir = baseline_root / key
        profile = _read_json(baseline_dir / spec["files"]["profile"]["member"])
        baseline_info = _read_json(baseline_dir / "baseline-info.json")
        specs.append({
            "task_slug": slug,
            "task_key": key,
            "selection": "official_original_checkpoint",
            "artifact_path": baseline_dir / spec["files"]["checkpoint"]["member"],
            "expected_sha256": spec["files"]["checkpoint"]["sha256"],
            "task_type": spec["task_type"],
            "unit": spec["unit"],
            "classes": list(spec["classes"]),
            "feature_paths": list(spec["feature_paths"]),
            "feature_count": len(spec["feature_paths"]),
            "feature_schema_sha256": _schema_sha(spec["feature_paths"]),
            "hidden": int(profile["hidden"]),
            "parameter_count": int(baseline_info["parameter_count"]),
            "steps": int(spec["steps"]),
            "epochs": int(spec["epochs"]),
            "seed": int(spec["seed"]),
            "target_unit": profile.get("target_unit"),
            "official_origin": {
                "zip_name": spec["zip_name"],
                "zip_sha256": spec["zip_sha256"],
                "official_checkpoint_sha256": spec["files"]["checkpoint"]["sha256"],
                "profile_sha256": spec["files"]["profile"]["sha256"],
                "task_key": key,
            },
            "parent_chain": {
                "parent_checkpoint_sha256": None,
                "lineage": [
                    "{} official ZIP:{} official checkpoint.npz (no continuation)".format(
                        spec["zip_name"], spec["files"]["checkpoint"]["member"]
                    )
                ],
            },
            "evidence": {
                "experiment_ids": [],
                "selection_source": "team_selection",
                "selection_reason": None,
                "references": [],
            },
        })
    return specs


def _engine_spec(manifest: Dict[str, Any], baseline_root: Path) -> Dict[str, Any]:
    key = "C"
    spec = manifest["tasks"][key]
    candidate_dir = (
        D0_3_ROOT / "engine" / ENGINE_CANDIDATE_ID / "artifacts" / "model"
    )
    artifact_path = candidate_dir / "checkpoint.npz"
    experiment = _read_json(D0_3_ROOT / "engine" / ENGINE_CANDIDATE_ID / "experiment.json")
    training = experiment.get("training_config") or {}
    artifact = (experiment.get("artifact_sha256") or {}).get("candidate_checkpoint")
    if not artifact:
        raise RuntimeError("engine candidate record lacks candidate_checkpoint digest")
    if int(training.get("final_steps", -1)) != 7072:
        raise RuntimeError("engine candidate final_steps is not 7072")
    profile = _read_json(baseline_root / key / spec["files"]["profile"]["member"])
    return {
        "task_slug": "engine",
        "task_key": key,
        "selection": "d0_3_continuation_candidate",
        "artifact_path": artifact_path,
        "expected_sha256": artifact,
        "task_type": spec["task_type"],
        "unit": spec["unit"],
        "classes": list(spec["classes"]),
        "feature_paths": list(spec["feature_paths"]),
        "feature_count": len(spec["feature_paths"]),
        "feature_schema_sha256": _schema_sha(spec["feature_paths"]),
        "hidden": int(profile["hidden"]),
        "parameter_count": int(
            (experiment.get("model_config") or {}).get("parameter_count", 833)
        ),
        "steps": int(training["final_steps"]),
        "epochs": int(training["final_epochs"]),
        "seed": 42,
        "target_unit": "cycles",
        "official_origin": {
            "zip_name": spec["zip_name"],
            "zip_sha256": spec["zip_sha256"],
            "official_checkpoint_sha256": spec["files"]["checkpoint"]["sha256"],
            "profile_sha256": spec["files"]["profile"]["sha256"],
            "task_key": key,
        },
        "parent_chain": {
            "parent_checkpoint_sha256": spec["files"]["checkpoint"]["sha256"],
            "lineage": [
                "{} official checkpoint.npz".format(spec["zip_name"]),
                "D0-3 controlled continuation lr=0.0002, 1 epoch, +442 steps -> 7072",
                "experiment {}".format(ENGINE_CANDIDATE_ID),
            ],
        },
        "evidence": {
            "experiment_ids": [ENGINE_CANDIDATE_ID],
            "selection_source": "team_selection",
            "selection_reason": None,
            "references": [],
        },
    }


def _inspect_job(
    spec: Dict[str, Any], args: argparse.Namespace, report_path: Path, expected_sha: str
) -> Dict[str, Any]:
    profile_path = (
        Path(args.baseline_root).resolve()
        / spec["task_key"]
        / "baselines"
        / "configs"
        / (spec["task_key"] + ".json")
    )
    return {
        "mode": "inspect",
        "task_key": spec["task_key"],
        "task_slug": spec["task_slug"],
        "task_type": spec["task_type"],
        "baseline_dir": str(Path(args.baseline_root).resolve() / spec["task_key"]),
        "checkpoint": str(spec["artifact_path"]),
        "profile": str(profile_path),
        "report_path": str(report_path),
        "expected": {
            "checkpoint_sha256": expected_sha,
            "task_type": spec["task_type"],
            "unit": spec["unit"],
            "classes": spec["classes"],
            "steps": spec["steps"],
            "epochs": spec["epochs"],
            "seed": spec["seed"],
            "parameter_count": spec["parameter_count"],
            "feature_count": spec["feature_count"],
            "feature_paths": spec["feature_paths"],
            "feature_schema_sha256": spec["feature_schema_sha256"].replace("sha256:", ""),
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        },
    }


def _verify_spec(
    spec: Dict[str, Any], args: argparse.Namespace, src_root: Path, work: Path
) -> Dict[str, Any]:
    path = Path(spec["artifact_path"])
    actual_sha = sha256_file(path)
    expected_sha = spec["expected_sha256"].replace("sha256:", "")
    digest_match = actual_sha == expected_sha
    if not digest_match:
        raise RuntimeError(
            "selected artifact digest mismatch for {}: sha256:{} != {}".format(
                spec["task_slug"], actual_sha, spec["expected_sha256"]
            )
        )
    # Raise on mismatch as the shared scoring/loading gate would.
    read_verified_bytes(path, spec["expected_sha256"], "selected artifact")

    work.mkdir(parents=True, exist_ok=True)
    job_path = work / "{}_inspect_job.json".format(spec["task_slug"])
    report_path = work / "{}_inspect_report.json".format(spec["task_slug"])
    _write_json(job_path, _inspect_job(spec, args, report_path, spec["expected_sha256"]))
    _run_worker("inspect", job_path, args, src_root)
    report = _read_json(report_path)
    if report.get("status") != "OK":
        raise RuntimeError(
            "Model.load verification failed for {}: {}".format(
                spec["task_slug"], report.get("error")
            )
        )

    wrong_job_path = work / "{}_wrong_digest_job.json".format(spec["task_slug"])
    wrong_report_path = work / "{}_wrong_digest_report.json".format(spec["task_slug"])
    _write_json(
        wrong_job_path,
        _inspect_job(spec, args, wrong_report_path, WRONG_DIGEST),
    )
    wrong_runner_error = None
    try:
        _run_worker("inspect", wrong_job_path, args, src_root)
    except RuntimeError as exc:  # expected: the digest gate rejects the wrong digest
        wrong_runner_error = str(exc)
    wrong_report = _read_json(wrong_report_path)
    rejected = bool(
        wrong_report.get("status") == "FAILED"
        and "digest mismatch" in (wrong_report.get("error") or "")
    )
    if not rejected:
        raise RuntimeError("wrong-digest rejection failed for {}".format(spec["task_slug"]))

    official_origin_ok = True
    if spec["selection"] == "official_original_checkpoint":
        official_origin_ok = spec["expected_sha256"] == spec["official_origin"][
            "official_checkpoint_sha256"
        ]
    else:
        official_origin_ok = (
            spec["parent_chain"]["parent_checkpoint_sha256"]
            == spec["official_origin"]["official_checkpoint_sha256"]
        )
    if not official_origin_ok:
        raise RuntimeError("official origin / parent chain mismatch for {}".format(spec["task_slug"]))

    return {
        "artifact": {
            "path": _repo_rel(path),
            "sha256": "sha256:" + actual_sha,
            "bytes": path.stat().st_size,
            "format": (report.get("meta") or {}).get("format"),
        },
        "expected_sha256": spec["expected_sha256"],
        "digest_match": True,
        "official_origin_check": True,
        "parent_chain_check": True,
        "model_load": {
            "status": report["status"],
            "meta": report["meta"],
            "checks": report["checks"],
            "worker_environment": report["environment"],
        },
        "wrong_digest_rejection": {
            "expected_sha256": "sha256:" + WRONG_DIGEST,
            "worker_status": wrong_report.get("status"),
            "error": wrong_report.get("error"),
            "rejected_before_load": rejected,
        },
        "pass": True,
    }


def build_records(
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    src_root: Path,
    work: Path,
) -> Tuple[Path, Path, Path, Path]:
    first_summary_path = _latest("summary-*.json")
    supplement_path = _latest("supplement-summary-*.json")
    first_summary = _read_json(first_summary_path)
    supplement = _read_json(supplement_path)
    engine_result = next(
        item
        for item in first_summary["results"]
        if item["task_slug"] == "engine" and abs(float(item["learning_rate"]) - 0.0002) < 1e-15
    )
    gas_supp = next(item for item in supplement["results"] if item["task_slug"] == "gas")
    bearing_supp = next(
        item for item in supplement["results"] if item["task_slug"] == "bearing"
    )
    decomposition_path = Path(gas_supp["out_dir"]) / "evidence" / "posthoc_gain_decomposition.json"
    decomposition = _read_json(decomposition_path)
    toluene_share = float(decomposition["toluene_share_of_f1_sum"])
    acetaldehyde = decomposition["per_class"]["Acetaldehyde"]
    toluene = decomposition["per_class"]["Toluene"]
    if engine_result["experiment_id"] != ENGINE_CANDIDATE_ID:
        raise RuntimeError("D0-3 engine candidate id changed")
    if engine_result["train_report"]["final_steps"] != 7072:
        raise RuntimeError("D0-3 engine candidate steps are not 7072")

    specs = _official_specs(manifest, Path(args.baseline_root).resolve())
    specs.append(_engine_spec(manifest, Path(args.baseline_root).resolve()))
    by_slug = {spec["task_slug"]: spec for spec in specs}
    by_slug["gas"]["evidence"] = {
        "experiment_ids": [
            "d0-1-gas-20261111T120039Z-d58791f1",
            "d0-3-gas-20261111T143501Z-cceca1d6",
            gas_supp["experiment_id"],
        ],
        "selection_source": "team_selection",
        "selection_reason": (
            "Official original checkpoint retained. The capped class-balanced "
            "supplement's Macro-F1 gain is 98.05% attributable to the 5-row Toluene "
            "validation class (F1 0.66667 -> 0.71429); Acetaldehyde recall stayed 0.0 "
            "for all 109 validation rows, so the gain is evidence-insufficient."
        ),
        "references": [
            _repo_rel(supplement_path),
            _repo_rel(decomposition_path),
        ],
    }
    by_slug["bearing"]["evidence"] = {
        "experiment_ids": [
            "d0-1-bearing-20261111T120045Z-f2c58c79",
            "d0-3-bearing-20261111T143505Z-980459f9",
            bearing_supp["experiment_id"],
        ],
        "selection_source": "team_selection",
        "selection_reason": (
            "Official dedicated B-RUL checkpoint retained. The capped bearing-balanced "
            "supplement made overall RMSE 1.99% worse than the matched budget control "
            "(651.63 -> 664.60 minutes) and the key group Bearing3_4 2.11% worse, so it "
            "is not adopted."
        ),
        "references": [_repo_rel(supplement_path)],
    }
    by_slug["engine"]["evidence"] = {
        "experiment_ids": [ENGINE_CANDIDATE_ID],
        "selection_source": "team_selection",
        "selection_reason": (
            "D0-3 first round lr=0.0002, 1 epoch continuation from the official engine "
            "checkpoint: overall RMSE 52.8686 -> 51.8451 cycles (-1.94%), all four FD "
            "validation subsets improved, overestimate rate -0.37 pp and positive-error "
            "P95 -3.07%, no key-group regression. Frozen candidate steps 7072, parent is "
            "the official engine checkpoint."
        ),
        "references": [_repo_rel(first_summary_path)],
    }

    verification: Dict[str, Any] = {}
    for spec in specs:
        verification[spec["task_slug"]] = _verify_spec(
            spec, args, src_root, work
        )

    generated_at = utc_now()
    manifest_path = D0_4_ROOT / "freeze-manifest-{}.json".format(
        generated_at.replace("-", "").replace(":", "")
    )
    selection_path = D0_4_ROOT / "selection-record-{}.json".format(
        generated_at.replace("-", "").replace(":", "")
    )
    verification_path = D0_4_ROOT / "load-verification-{}.json".format(
        generated_at.replace("-", "").replace(":", "")
    )

    models: Dict[str, Any] = {}
    for slug in ("gas", "bearing", "engine"):
        spec = by_slug[slug]
        check = verification[slug]
        models[slug] = {
            "task_slug": slug,
            "task_key": spec["task_key"],
            "selection": spec["selection"],
            "artifact": check["artifact"],
            "model_state": {
                "task_type": spec["task_type"],
                "unit": spec["unit"],
                "classes": spec["classes"],
                "hidden": check["model_load"]["meta"]["hidden"],
                "parameter_count": check["model_load"]["meta"]["parameter_count"],
                "steps": check["model_load"]["meta"]["steps"],
                "epochs": check["model_load"]["meta"]["epochs"],
                "seed": check["model_load"]["meta"]["seed"],
                "feature_count": check["model_load"]["meta"]["feature_count"],
                "feature_schema_sha256": "sha256:" + check["model_load"]["meta"][
                    "feature_schema_sha256"
                ],
                "target_unit": check["model_load"]["meta"].get("target_unit"),
                "target_mean": check["model_load"]["meta"]["target_mean"],
                "target_scale": check["model_load"]["meta"]["target_scale"],
            },
            "official_origin": spec["official_origin"],
            "parent_chain": spec["parent_chain"],
            "evidence": spec["evidence"],
            "applicability": SCOPE,
            "verification": {
                "digest_match": check["digest_match"],
                "official_origin_check": check["official_origin_check"],
                "parent_chain_check": check["parent_chain_check"],
                "model_load_ok": check["model_load"]["status"] == "OK",
                "wrong_digest_rejected": check["wrong_digest_rejection"][
                    "rejected_before_load"
                ],
            },
        }

    freeze_manifest = {
        "record_type": "d0-4-freeze-manifest",
        "contract_version": manifest["contract_version"],
        "stage": "d0-4",
        "generated_at": generated_at,
        "decision_source": "team_selection",
        "scope": SCOPE,
        "manifest_source": {
            "path": "configs/m0/manifest.v1.json",
            "sha256": sha256_file(REPO_ROOT / "configs" / "m0" / "manifest.v1.json"),
        },
        "artifact_path_policy": {
            "mode": "repo_relative",
            "repo_root": "D:/zhixun-engine",
            "official_baseline_root_env": "ZHIXUN_BASELINE_ROOT",
            "default_baseline_root": "outputs/d0-1/baseline",
        },
        "models": models,
        "validation": {
            "load_verification_record": _repo_rel(verification_path),
            "all_pass": all(
                all(value for value in item["verification"].values())
                for item in models.values()
            ),
        },
        "notes": [
            "Frozen only for D1-Dn local simulation; formal evaluation starts from the "
            "platform-designated checkpoint.",
            "No additional training, no 3-epoch extension, no Qwen call, no D1-Dn data "
            "and no Harness simulation were executed.",
            "Historical records and official ZIPs/checkpoints were not modified.",
        ],
    }

    selection_record = {
        "record_type": "d0-4-selection-record",
        "stage": "d0-4",
        "generated_at": generated_at,
        "decision_source": "team_selection",
        "frozen_models": {
            slug: {
                "selection": models[slug]["selection"],
                "artifact_path": models[slug]["artifact"]["path"],
                "artifact_sha256": models[slug]["artifact"]["sha256"],
            }
            for slug in models
        },
        "gas_balanced_sampling": {
            "supplement_raw_decision_retained": "YES_WORTH_LATER_SIMULATION",
            "supplement_summary": _repo_rel(supplement_path),
            "supplement_experiment_id": gas_supp["experiment_id"],
            "d0_4_decision": "NOT_ADOPTED_EVIDENCE_INSUFFICIENT",
            "reason": (
                "98.05% of the balanced-sampling Macro-F1 gain comes from the 5-row "
                "Toluene validation class; Acetaldehyde recall is still 0.0 for all 109 "
                "validation rows. Not included in the D1-Dn simulation strategy menu; "
                "the D0-4 start remains the official original checkpoint."
            ),
            "toluene_share_of_f1_gain": toluene_share,
            "acetaldehyde": acetaldehyde,
            "toluene": toluene,
            "posthoc_decomposition": _repo_rel(decomposition_path),
        },
        "bearing_balanced_sampling": {
            "supplement_raw_decision_retained": bearing_supp["decision"]["carry_forward"],
            "supplement_summary": _repo_rel(supplement_path),
            "supplement_experiment_id": bearing_supp["experiment_id"],
            "d0_4_decision": "NOT_ADOPTED",
            "reason": (
                "Overall RMSE +1.99% and equal-weight mean RMSE +0.59% versus the matched "
                "budget control; Bearing3_4 worsened 2.11% (key-group regression). The "
                "capped bearing-balanced sampler is not included in the strategy menu."
            ),
            "overall_rmse_relative": bearing_supp["decision"]["overall_rmse"][
                "relative_delta"
            ],
            "bearing1_4_relative": bearing_supp["decision"]["bearing1_4_relative_delta"],
            "equal_weight_mean_rmse_relative": bearing_supp["decision"][
                "equal_weight_mean_rmse"
            ]["relative_delta"],
        },
        "engine_candidate": {
            "experiment_id": ENGINE_CANDIDATE_ID,
            "learning_rate": 0.0002,
            "epochs": 1,
            "steps": 7072,
            "parent_checkpoint_sha256": models["engine"]["parent_chain"][
                "parent_checkpoint_sha256"
            ],
        },
        "notes": [
            "Decision source is team selection, recorded from the accepted D0-3 "
            "first-round and supplement evidence.",
            "The gas supplement raw YES_WORTH_LATER_SIMULATION is retained in its "
            "original summary; this record separately records the evidence-insufficient "
            "D0-4 decision.",
            "No balanced sampler is added to the simulation strategy menu; the engine "
            "lr=0.0002 candidate is frozen as the only continuation-derived start.",
        ],
    }

    load_verification = {
        "record_type": "d0-4-load-verification",
        "generated_at": generated_at,
        "environment": verification["gas"]["model_load"]["worker_environment"],
        "artifacts": {
            slug: {
                "path": verification[slug]["artifact"]["path"],
                "expected_sha256": verification[slug]["expected_sha256"],
                "actual_sha256": verification[slug]["artifact"]["sha256"],
                "bytes": verification[slug]["artifact"]["bytes"],
                "digest_match": verification[slug]["digest_match"],
                "official_origin_check": verification[slug]["official_origin_check"],
                "parent_chain_check": verification[slug]["parent_chain_check"],
                "model_load": {
                    "status": verification[slug]["model_load"]["status"],
                    "checks": verification[slug]["model_load"]["checks"],
                    "meta": verification[slug]["model_load"]["meta"],
                },
                "wrong_digest_rejection": verification[slug]["wrong_digest_rejection"],
                "pass": verification[slug]["pass"],
            }
            for slug in verification
        },
        "all_pass": all(item["pass"] for item in verification.values()),
        "notes": [
            "Each artifact was digest-verified, then loaded once with the packaged "
            "Model.load in the isolated NumPy 1.26.4 worker; a second job with an "
            "intentionally wrong digest was rejected before load.",
        ],
    }

    D0_4_ROOT.mkdir(parents=True, exist_ok=True)
    _write_json(manifest_path, freeze_manifest)
    _write_json(selection_path, selection_record)
    _write_json(verification_path, load_verification)
    _write_json(D0_4_ROOT / "freeze-manifest-latest.json", freeze_manifest)
    _write_json(D0_4_ROOT / "selection-record-latest.json", selection_record)
    _write_json(D0_4_ROOT / "load-verification-latest.json", load_verification)
    return manifest_path, selection_path, verification_path, verification_path


def review(args: argparse.Namespace, src_root: Path) -> int:
    path = Path(args.freeze_manifest) if args.freeze_manifest else (
        D0_4_ROOT / "freeze-manifest-latest.json"
    )
    manifest = _read_json(path)
    work = D0_4_ROOT / "_review_work"
    all_pass = True
    print("D0-4 freeze manifest review: {}".format(path))
    for slug in ("gas", "bearing", "engine"):
        item = manifest["models"][slug]
        spec = {
            "task_slug": slug,
            "task_key": item["task_key"],
            "selection": item["selection"],
            "artifact_path": REPO_ROOT / item["artifact"]["path"],
            "expected_sha256": item["artifact"]["sha256"],
            "task_type": item["model_state"]["task_type"],
            "unit": item["model_state"]["unit"],
            "classes": item["model_state"]["classes"],
            "feature_paths": None,
            "feature_count": item["model_state"]["feature_count"],
            "feature_schema_sha256": item["model_state"]["feature_schema_sha256"],
            "hidden": item["model_state"]["hidden"],
            "parameter_count": item["model_state"]["parameter_count"],
            "steps": item["model_state"]["steps"],
            "epochs": item["model_state"]["epochs"],
            "seed": item["model_state"]["seed"],
            "official_origin": item["official_origin"],
            "parent_chain": item["parent_chain"],
        }
        # feature_paths is not stored verbatim in the manifest; the schema digest is
        # the authoritative check on re-review.
        spec["feature_paths"] = None
        try:
            check = _verify_spec(spec, args, src_root, work)
            ok = check["pass"]
        except Exception as exc:  # noqa: BLE001 - review reports the concrete failure
            ok = False
            print("  {}: FAIL {}".format(slug, exc))
        all_pass = all_pass and ok
        if ok:
            print(
                "  {}: PASS {} steps={} epochs={} unit={}".format(
                    slug, item["artifact"]["sha256"], item["model_state"]["steps"],
                    item["model_state"]["epochs"],
                    item["model_state"].get("unit")
                    or item["model_state"].get("target_unit")
                    or "class",
                )
            )
    print("REVIEW: {}".format("PASS" if all_pass else "FAIL"))
    return 0 if all_pass else 1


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
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--freeze-manifest", default=None)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)
    args.baseline_root = Path(args.baseline_root).resolve()
    args.worker_python = Path(args.worker_python).resolve()
    src_root = (REPO_ROOT / "src").resolve()
    try:
        _preflight_worker(args.worker_python)
    except Exception as exc:  # noqa: BLE001 - preflight reports the concrete failure
        print("PREFLIGHT FAILED: {}".format(exc))
        return 2
    if args.review:
        return review(args, src_root)
    if not args.zip_dir:
        print("PREFLIGHT FAILED: --zip-dir (or ZHIXUN_BASELINE_ZIP_DIR) is required")
        return 2
    manifest = load_manifest()
    work = D0_4_ROOT / "_work"
    manifest_path, selection_path, verification_path, _ = build_records(
        manifest, args, src_root, work
    )
    freeze_manifest = _read_json(manifest_path)
    print("D0-4 freeze records written under {}".format(_repo_rel(D0_4_ROOT) + "/"))
    for slug in ("gas", "bearing", "engine"):
        item = freeze_manifest["models"][slug]
        print(
            "  {:<8} {:<16} {} steps={} epochs={} {}".format(
                slug, item["selection"], item["artifact"]["sha256"],
                item["model_state"]["steps"], item["model_state"]["epochs"],
                item["artifact"]["path"],
            )
        )
    print("  manifest:   {}".format(_repo_rel(manifest_path)))
    print("  selection:  {}".format(_repo_rel(selection_path)))
    print("  verification: {}".format(_repo_rel(verification_path)))
    print("ALL_PASS: {}".format(freeze_manifest["validation"]["all_pass"]))
    return 0 if freeze_manifest["validation"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
