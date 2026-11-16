"""Verify preregistered substitute evidence against the actual training permit."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from zhixun_engine.harness.authority import canonical_json
from zhixun_engine.harness.live_stream import GateVerdict


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reconstruct(candidate, permit, release, parent, fit_samples, report, settings):
    fit_rows = [sample.to_json() for sample in fit_samples]
    fit_ids = sorted(row["sample_id"] for row in fit_rows)
    fit_events = sorted({row["source_event_id"] for row in fit_rows})
    if sha(report) != settings["loo_report_sha256"]:
        raise ValueError("LOO report hash mismatch")
    loo = json.loads(report.read_text(encoding="utf-8"))["candidates"][settings["loo_candidate_id"]]
    scale = float(candidate["fit_summary"]["affine_scale"])
    artifact = Path(candidate["artifact_path"])
    parent_sha, artifact_sha = sha(parent), sha(artifact)
    if (len(fit_ids) != len(set(fit_ids)) or len(fit_ids) != permit["fit_sample_count"]
            or len(fit_ids) != loo["pool_rows"] or fit_events != sorted(json.loads(permit["fit_events_json"]))
            or permit["candidate_id"] != candidate["candidate_id"]
            or permit["event_id"] != release["event_id"] or not release["scored"]
            or not math.isclose(scale, loo["affine_scale"], rel_tol=0, abs_tol=1e-12)
            or not math.isfinite(scale) or scale <= 0
            or parent_sha != candidate["digests"]["parent_sha256"]
            or parent_sha != candidate["digests"]["official_base_sha256"]
            or artifact_sha != candidate["sha256"]
            or json.loads(permit["preset_json"]) != candidate["preset"]):
        raise ValueError("LOO fit identity mismatch")
    with np.load(parent, allow_pickle=False) as base, np.load(artifact, allow_pickle=False) as fitted:
        for key in ("w1", "w2", "b1", "b2", "mean", "scale"):
            if not np.array_equal(base[key], fitted[key]):
                raise ValueError(f"LOO parameter mismatch: {key}")
        preprocessing = {key: hashlib.sha256(base[key].tobytes()).hexdigest()
                         for key in ("mean", "scale")}
        bmeta, fmeta = [json.loads(item["metadata"].item()) for item in (base, fitted)]
        for key in ("target_scale", "target_mean"):
            preprocessing[key] = bmeta[key]
            if not math.isclose(fmeta[key], bmeta[key]*scale, rel_tol=1e-12):
                raise ValueError(f"LOO target transform mismatch: {key}")
    units = sorted({key.rsplit("_", 1)[0].removeprefix("xjtu_") for key in fit_ids})
    if units != sorted(loo["pool_units"]):
        raise ValueError("LOO fit device mismatch")
    return {"version": 1, "algorithm": "official-checkpoint-affine-scale-v1",
            "parent_sha256": parent_sha, "preprocessing_sha256": digest(preprocessing),
            "candidate_sha256": artifact_sha, "scale": scale, "units": "minutes",
            "preset": candidate["preset"], "fit_ids": fit_ids,
            "fit_pool_sha256": digest(sorted(fit_rows, key=lambda row: row["sample_id"])),
            "pool_weight": "uniform sample weight", "fit_units": units,
            "release": {"order": release["fit_eligible_from_round"], "event": release["event_id"],
                        "label_sha256": release["label_sha256"], "fit_events": fit_events},
            "report_sha256": sha(report), "loo_folds": loo["folds"]}


def check(runner, verdict, candidate, gate_rule):
    """Preserve the ordinary forward gate and authenticate a bound substitute."""
    settings = gate_rule.get("substitute_evidence") or {}
    if verdict.reason_code != "PASS_SUBSTITUTE_LOO" or "binding" not in settings:
        return verdict
    binding = settings.get("binding") or {}
    try:
        if binding["version"] != 1 or runner.task_key != "B":
            raise ValueError("Unsupported binding")
        permit = runner.ledger.conn.execute(
            "SELECT * FROM training_permits WHERE run_id=? AND candidate_id=?",
            (runner.run_id, candidate["candidate_id"])).fetchone()
        if permit is None or permit["event_id"] != candidate["trained_after_event"]:
            raise ValueError("Training permit missing")
        released = runner._released_events()
        fit_event_ids = set(json.loads(permit["fit_events_json"]))
        fit_event_ids.remove("init_fit")
        fit_releases = {key: released[key] for key in fit_event_ids}
        release = fit_releases[permit["event_id"]]
        permit_stage = runner.store.find_committed("PERMIT", candidate["candidate_id"])
        if permit_stage["result"]["permit_id"] != permit["permit_id"]:
            raise ValueError("Training permit was not committed")
        trained = runner.store.find_committed("TRAIN", candidate["candidate_id"])
        if trained["result"]["sha256"] != candidate["sha256"]:
            raise ValueError("Candidate does not match the committed training result")
        samples = runner.driver.build_fit_samples(init_fit=runner._init_fit, released=fit_releases,
                                                  fit_rule=runner.config["fit_rule"])
        proof = reconstruct(candidate, permit, release, Path(runner._arm_model("E0").artifact_path),
                            samples, runner.driver.repo / settings["loo_report_path"], settings)
        actual = digest(proof)
        if actual != binding["proof_sha256"]:
            raise ValueError("Prerecorded proof hash mismatch")
    except (KeyError, ValueError, OSError, TypeError, AttributeError) as error:
        return GateVerdict("DEFER", "SUBSTITUTE_PROOF_MISMATCH",
                           {"evidence_error": type(error).__name__})
    return GateVerdict(verdict.decision, verdict.reason_code, {**verdict.detail, "proof_sha256": actual})
