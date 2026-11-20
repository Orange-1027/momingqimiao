"""Round-six HistGB with a fixed official-model anchor."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from zhixun_engine.harness.live_stream import ArmPrediction
from zhixun_engine.tasks.engine_rul import round4, round5


def train_candidate(driver, *, base, fit_samples, preset, out_dir,
                    candidate_id, round_index):
    anchor = float(preset["official_anchor"])
    if not 0.0 < anchor < 1.0:
        raise ValueError("official_anchor must be between zero and one")
    candidate = round5.train_candidate(
        driver, base=base, fit_samples=fit_samples, preset=preset,
        out_dir=out_dir, candidate_id=candidate_id, round_index=round_index)
    payload = round4.load_artifact(Path(candidate.artifact_path))
    payload.update(round4._official_arrays(round4.official_artifact(driver)))
    payload["official_anchor"] = np.asarray([anchor])
    sha256 = round4.save_artifact(Path(candidate.artifact_path), payload)
    return replace(
        candidate, sha256=sha256,
        digests={**candidate.digests, "prediction_rule": "fixed_official_anchor"},
        fit_summary={**candidate.fit_summary, "official_anchor": anchor,
                     "train_rmse_applies_to": "unanchored_histgb"},
        meta={**candidate.meta, "custom_predictor_module": __name__,
              "official_anchor": anchor})


def predict(driver, *, model, features, sample_ids, scratch_dir):
    path = Path(model.artifact_path)
    if round4.sha256_file(path) != model.sha256:
        raise ValueError("Round-six candidate checksum mismatch")
    payload = round4.load_artifact(path)
    anchor = float(payload["official_anchor"][0])
    official = round4.mlp_predict_from_arrays(payload, features)
    histgb = round5.predict_payload(payload, features, sample_ids)
    values = anchor * official + (1.0 - anchor) * histgb
    if len(values) != len(sample_ids) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid round-six RUL predictions")
    return ArmPrediction(task_type="regression", values=values.tolist(),
                         unit=driver.unit_label,
                         extra={"official_anchor": anchor, "rows": len(values)})
