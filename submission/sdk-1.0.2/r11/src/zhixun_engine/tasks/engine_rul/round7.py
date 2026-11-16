"""Bound upward revisions from the temporal model relative to the official anchor."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from zhixun_engine.tasks.engine_rul import round4, round6


def train_candidate(driver, *, base, fit_samples, preset, out_dir,
                    candidate_id, round_index):
    candidate = round6.train_candidate(
        driver, base=base, fit_samples=fit_samples, preset=preset, out_dir=out_dir,
        candidate_id=candidate_id, round_index=round_index)
    path = Path(candidate.artifact_path)
    payload = round4.load_artifact(path)
    limit = float(preset["upward_limit_cycles"])
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive, finite upward limit")
    payload["upward_limit_cycles"] = np.asarray([limit])
    return replace(candidate, sha256=round4.save_artifact(path, payload),
                   digests={**candidate.digests, "prediction_rule": "bounded_upward_anchor"},
                   meta={**candidate.meta, "custom_predictor_module": __name__})


def predict(driver, *, model, features, sample_ids, scratch_dir):
    anchored = round6.predict(driver, model=model, features=features,
                              sample_ids=sample_ids, scratch_dir=scratch_dir)
    payload = round4.load_artifact(Path(model.artifact_path))
    official = round4.mlp_predict_from_arrays(payload, features)
    limit = float(payload["upward_limit_cycles"][0])
    bounded = np.minimum(anchored.values, official + limit)
    return replace(anchored, values=bounded.tolist(), extra={
        **anchored.extra, "upward_limit_cycles": limit,
        "upward_capped_rows": int(np.sum(bounded < anchored.values))})
