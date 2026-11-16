"""Limit upward revisions in the observable low-altitude regime."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from zhixun_engine.harness.live_stream import ArmPrediction
from zhixun_engine.tasks.engine_rul import round4, round5, round6


def train_candidate(driver, **kwargs):
    candidate = round6.train_candidate(driver, **kwargs)
    path = Path(candidate.artifact_path)
    payload = round4.load_artifact(path)
    payload["stage_guard"] = np.array([2.0, 30.0, 100.0, 15.0])
    return replace(candidate, sha256=round4.save_artifact(path, payload),
                   meta={**candidate.meta, "custom_predictor_module": __name__},
                   digests={**candidate.digests, "prediction_rule": "stage_upward_guard"})


def predict(driver, *, model, features, sample_ids, scratch_dir):
    path = Path(model.artifact_path)
    if round4.sha256_file(path) != model.sha256:
        raise ValueError("Stage guard candidate checksum mismatch")
    payload = round4.load_artifact(path)
    altitude, early, late, cap = payload["stage_guard"]
    anchor = float(payload["official_anchor"][0])
    official = round4.mlp_predict_from_arrays(payload, features)
    histgb = round5.predict_payload(payload, features, sample_ids)
    values = anchor * official + (1 - anchor) * histgb
    cycles = np.array([int(key.rsplit("c", 1)[1]) for key in sample_ids])
    guard = (np.abs(np.asarray(features)[:, 21]) <= altitude) & (
        (cycles <= early) | (cycles > late))
    capped = np.where(guard, np.minimum(values, official + cap), values)
    if not np.all(np.isfinite(capped)):
        raise ValueError("Invalid stage guard predictions")
    return ArmPrediction(task_type="regression", values=capped.tolist(), unit=driver.unit_label,
                         extra={"guard_rows": int(guard.sum()),
                                "capped_rows": int(np.sum(capped < values))})
