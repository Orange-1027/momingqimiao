"""Score completed R14 gas shadows on the registered audit-only old domain."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from r14_iterations import BASE_CONFIG, digest, predict, read_json, timed
from zhixun_engine.harness.live_stream import ArmModel
from zhixun_engine.tasks.gas.round6 import Round6GasDriver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Refusing to overwrite an existing audit")
    config = read_json(BASE_CONFIG)
    baseline = os.environ["BASELINE_ROOT"]
    driver = Round6GasDriver(config=config, baseline_root=baseline)
    source = driver.build_source(config=config, data_root=os.environ["ZHIXUN_DATA_ROOT"],
                                 baseline_root=baseline)
    try:
        initial = source.load_init_fit()
        audit = source.audit()
    finally:
        source.close()
    data = initial["old_domain_audit"]
    event = {"sample_ids": [row["sample_id"] for row in data],
             "features": [row["features"] for row in data]}
    labels = [row["label"] for row in data]
    scores = []
    for arm in sorted(args.panel.iterdir()):
        directory = arm / "iteration-01"
        record = read_json(directory / "training-result.json")["artifact"]
        parent = ArmModel(**read_json(directory / "experiment-config.json")["parent"])
        candidate = ArmModel(arm_id=record["candidate_id"],
                             artifact_path=record["artifact_path"], sha256=record["sha256"],
                             digests=record["digests"], meta=record["meta"])
        metrics = []
        for model in (parent, candidate):
            if digest(model.artifact_path) != model.sha256:
                raise ValueError("Checkpoint hash mismatch")
            pred = predict(driver, model, event, args.out.parent / "audit-scratch")
            metrics.append(driver.score(prediction=pred, labels=labels,
                                        set_name="old_domain_audit"))
        scores.append({"preset_id": record["fit_summary"]["preset_id"],
                       "incumbent": metrics[0], "candidate": metrics[1],
                       "checkpoint_sha256": candidate.sha256})
    timed(args.out, scope="A_SIMULATED audit-only, excluded from fit and shadow gates",
          rows=len(labels), unit_hashes=initial["unit_file_sha256"], access=audit, scores=scores)


if __name__ == "__main__":
    main()
