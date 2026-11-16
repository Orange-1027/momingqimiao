"""Replay the bound substitute gate through the actual Harness."""

import argparse
import copy
import os
from pathlib import Path

from round9_bearing import CONFIG, RUN, reconstruct as reconstruct_r9
from round9_harness import OUT as R9, ROOT, read_json, write_json, sha
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.harness.live_stream import FitSample
from zhixun_engine.tasks.bearing.substitute_evidence import digest, reconstruct

OUT = R9.parent / "d5r10"


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    frozen = read_json(CONFIG)
    original = read_json(RUN / "result.json")
    reference, = original["candidates"].values()
    permit, = read_json(RUN / "ledgers/ledger-export/training_permits.json")
    init = read_json(RUN / "work/init_fit.json")["init_fit"]
    release = read_json(RUN / "work/released/bearing-dev-01.json")
    settings = frozen["gate_rule"]["substitute_evidence"]
    report = ROOT / settings["loo_report_path"]
    rows = [{**r, "source_event_id": "init_fit"} for r in init]
    rows.extend({"sample_id": k, "features": x, "label": y, "source_event_id": release["event_id"]}
                for k, x, y in zip(release["sample_ids"], release["features"], release["labels"], strict=True))
    samples = [FitSample(r["sample_id"], r["features"], r["label"], r["source_event_id"]) for r in rows]
    parent = RUN / "arms/E0/checkpoint.npz"
    prior = read_json(R9 / "bearing/proof.json")
    rebuilt = reconstruct_r9(reference, permit, release, parent, Path(reference["artifact_path"]),
                             rows, report, settings)
    assert digest(rebuilt) == prior["trusted_sha256"]
    proof = reconstruct(reference, permit, release, parent, samples, report, settings)
    assert {k for k in proof if proof[k] != rebuilt[k]} == {"fit_pool_sha256"}
    write_json(out / "binding.json", {"proof": proof, "sha256": digest(proof),
               "prior_proof_sha256": prior["trusted_sha256"]})
    hashes = {"bound": digest(proof), "wrong_hash": "0"*64}
    results = {}
    for name, expected in hashes.items():
        config = copy.deepcopy(frozen)
        config["gate_rule"]["substitute_evidence"]["binding"] = {"version": 1, "proof_sha256": expected}
        config_path = out / f"{name}.json"
        write_json(config_path, config)
        result = run_live_stream(config_path=config_path, baseline_root=os.environ["BASELINE_ROOT"],
                                 data_root=os.environ["ZHIXUN_DATA_ROOT"], out_root=out,
                                 experiment_id=name)
        assert result["status"] == "COMPLETED"
        record = read_json(out / name / "gates/cand-B-1-1.json")
        verdict = record["verdict"]
        expected_reason = "PASS_SUBSTITUTE_LOO" if name == "bound" else "SUBSTITUTE_PROOF_MISMATCH"
        results[name] = {"verdict": verdict, "promotions": result["promotions"],
                         "candidate_sha256": result["candidates"]["cand-B-1-1"]["sha256"],
                         "config_sha256": sha(config_path), "expected_reason": expected_reason}
    write_json(out / "result.json", {"runs": results, "historical_promotion_count": len(original["promotions"])})
    assert all(row["verdict"]["reason_code"] == row["expected_reason"] for row in results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "bearing-gate")
    run(parser.parse_args().out.resolve())
