"""Rebuild and verify a bearing substitute-gate proof in an isolated replay."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from round9_harness import OUT, ROOT, sha, read_json, write_json
from verify_round8 import bearing_binding
from zhixun_engine.harness.authority import canonical_json
from zhixun_engine.tasks.bearing.round4 import gate

RUN = OUT.parent / "d5r7/runs/bearing-control"
CONFIG = OUT.parent / "d5r7/preregistered/bearing-control.json"
VERSION = 1


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def reconstruct(candidate, permit, release, parent, artifact, fit_rows, report, settings):
    fit_ids = sorted(row["sample_id"] for row in fit_rows)
    fit_events = sorted({row["source_event_id"] for row in fit_rows})
    scale = float(candidate["fit_summary"]["affine_scale"])
    loo = read_json(report)["candidates"][settings["loo_candidate_id"]]
    if (len(set(fit_ids)) != permit["fit_sample_count"] or len(fit_ids) != loo["pool_rows"]
            or fit_events != sorted(json.loads(permit["fit_events_json"]))
            or permit["event_id"] != release["event_id"]
            or not release["scored"] or release["fit_eligible_from_round"] > 1
            or not math.isclose(scale, loo["affine_scale"], rel_tol=0, abs_tol=1e-12)
            or not math.isfinite(scale) or scale <= 0
            or sha(parent) != candidate["digests"]["official_base_sha256"]
            or sha(artifact) != candidate["sha256"]
            or sha(report) != settings["loo_report_sha256"]
            or json.loads(permit["preset_json"]) != candidate["preset"]):
        raise ValueError("The substitute-gate evidence disagrees with the fit or its source")
    with np.load(parent, allow_pickle=False) as base, np.load(artifact, allow_pickle=False) as fitted:
        for key in ("w1", "w2", "b1", "b2", "mean", "scale"):
            np.testing.assert_array_equal(base[key], fitted[key])
        preprocessing = {key: hashlib.sha256(base[key].tobytes()).hexdigest()
                         for key in ("mean", "scale")}
        bmeta, fmeta = [json.loads(item["metadata"].item()) for item in (base, fitted)]
        preprocessing.update({key: bmeta[key] for key in ("target_scale", "target_mean")})
        for key in ("target_scale", "target_mean"):
            assert math.isclose(fmeta[key], bmeta[key] * scale, rel_tol=1e-12)
    fit_units = sorted({key.rsplit("_", 1)[0].removeprefix("xjtu_") for key in fit_ids})
    if fit_units != sorted(loo["pool_units"]):
        raise ValueError("LOO fit device identity mismatch")
    return {"version": VERSION, "algorithm": "official-checkpoint-affine-scale-v1",
            "parent_sha256": sha(parent), "preprocessing_sha256": digest(preprocessing),
            "candidate_sha256": sha(artifact), "scale": scale, "units": "minutes",
            "preset": candidate["preset"], "fit_ids": fit_ids, "fit_pool_sha256": digest(
                sorted(fit_rows, key=lambda row: row["sample_id"])),
            "pool_weight": "uniform sample weight", "fit_units": fit_units,
            "release": {"order": release["fit_eligible_from_round"], "event": release["event_id"],
                        "label_sha256": release["label_sha256"], "fit_events": fit_events},
            "report_sha256": sha(report), "loo_folds": loo["folds"]}


def guarded_gate(*, expected_sha, proof, rebuild, args):
    verdict = gate(SimpleNamespace(repo=ROOT), **args)
    if verdict is None or verdict.reason_code != "PASS_SUBSTITUTE_LOO":
        return verdict.record() if verdict else {"decision": "DEFER", "reason_code": "DEFAULT_GATE"}
    try:
        good = proof["version"] == VERSION and digest(proof) == expected_sha and proof == rebuild()
    except (ValueError, KeyError, OSError, AssertionError):
        good = False
    if not good:
        return {"decision": "DEFER", "reason_code": "SUBSTITUTE_PROOF_MISMATCH"}
    return {**verdict.record(), "proof_sha256": expected_sha}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    crosscheck = bearing_binding()
    config = read_json(CONFIG)
    frozen = read_json(RUN / "result.json")
    candidate, = frozen["candidates"].values()
    permit, = read_json(RUN / "ledgers/ledger-export/training_permits.json")
    init = read_json(RUN / "work/init_fit.json")["init_fit"]
    release = read_json(RUN / "work/released/bearing-dev-01.json")
    fit_rows = [{**row, "source_event_id": "init_fit"} for row in init]
    fit_rows.extend({"sample_id": key, "features": x, "label": y, "source_event_id": release["event_id"]}
                    for key, x, y in zip(release["sample_ids"], release["features"], release["labels"], strict=True))
    settings = config["gate_rule"]["substitute_evidence"]
    gate_data = read_json(RUN / "gates/cand-B-1-1.json")
    args = {"candidate": gate_data["candidate_metrics"], "incumbent": gate_data["incumbent_metrics"],
            "static": gate_data["static_metrics"], "support": gate_data["support"],
            "gate_rule": config["gate_rule"]}
    parent, fitted = out / "parent.npz", out / "candidate.npz"
    shutil.copyfile(RUN / "arms/E0/checkpoint.npz", parent)
    shutil.copyfile(candidate["artifact_path"], fitted)
    inputs = {"candidate": candidate, "permit": permit, "release": release, "parent": parent,
              "artifact": fitted, "fit_rows": fit_rows, "report": ROOT / settings["loo_report_path"],
              "settings": settings}
    proof = reconstruct(**inputs)
    identity = digest(proof)
    write_json(out / "proof.json", {"proof": proof, "trusted_sha256": identity})
    proof_cases = {"expired": {**proof, "version": 0}, "scale_replaced": {**proof, "scale": .9},
                   "proof_fit_id": {**proof, "fit_ids": [*proof["fit_ids"][:-1], "xjtu_replacement_1"]}}
    changed_rows = deepcopy(fit_rows)
    changed_rows[-1]["sample_id"] = "xjtu_replacement_1"
    swapped_parent = out / "invalid-parent.npz"
    swapped_artifact = out / "invalid-candidate.npz"
    swapped_parent.write_bytes(fitted.read_bytes())
    swapped_artifact.write_bytes(parent.read_bytes())
    tamper_inputs = {"fit_id_replaced": {"fit_rows": changed_rows},
                     "parent_artifact_swapped": {"parent": swapped_parent},
                     "candidate_artifact_swapped": {"artifact": swapped_artifact},
                     "release_frontier_changed": {"release": {**release, "fit_eligible_from_round": 2}}}
    results = {"positive": guarded_gate(expected_sha=identity, proof=proof,
                                        rebuild=lambda: reconstruct(**inputs), args=args)}
    for name, supplied in proof_cases.items():
        results[name] = guarded_gate(expected_sha=identity, proof=supplied,
                                     rebuild=lambda: reconstruct(**inputs), args=args)
    for name, change in tamper_inputs.items():
        results[name] = guarded_gate(expected_sha=identity, proof=proof,
                                     rebuild=lambda: reconstruct(**{**inputs, **change}), args=args)
    assert results["positive"]["reason_code"] == "PASS_SUBSTITUTE_LOO"
    assert all(row["decision"] == "DEFER" for name, row in results.items() if name != "positive")
    write_json(out / "result.json", {"scope": "A_SIMULATED / isolated gate replay",
                "checks": results, "frozen_binding_crosscheck": crosscheck,
                "gate_event": gate_data["event_id"], "deployment": "isolated_replay_only",
                "actual_training_count": 0, "actual_promotions": 0,
                "fit_rows": len(fit_rows), "proof_sha256": identity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "bearing")
    run(parser.parse_args().out)
