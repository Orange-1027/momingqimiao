"""Per-sample sensor contrasts for the round-seven forward replay."""

from collections import Counter
import pickle
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

from zhixun_engine.harness.live_stream import ArmPrediction, CandidateArtifact
from zhixun_engine.tasks.gas.round6 import Round6GasDriver
from zhixun_engine.tasks.gas.stream_driver import _sha256_file


def sensor_contrasts(matrix):
    # Differences in signed-log space damp common amplitude drift without
    # estimating anything from the arrival batch or changing its class mix.
    values = np.asarray(matrix, dtype=float).reshape(-1, 16, 8)
    values = np.sign(values) * np.log1p(np.abs(values))
    return (values - np.median(values, axis=1, keepdims=True)).reshape(-1, 128)


class Round7GasDriver(Round6GasDriver):
    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        features = np.asarray([row.features for row in fit_samples], dtype=float)
        labels = np.asarray([row.label for row in fit_samples], dtype=int)
        groups = [(row.source_event_id, int(row.label)) for row in fit_samples]
        counts = Counter(groups)
        weights = np.asarray([counts[group] ** -0.5 for group in groups])
        contrast = preset["sensor_contrasts"]
        if contrast:
            features = sensor_contrasts(features)
        median = np.median(features, axis=0)
        low, high = np.quantile(features, [.25, .75], axis=0)
        scale = np.where(high > low, high - low, 1.0)
        estimator = SVC(C=4, probability=True, random_state=42, cache_size=128)
        estimator.fit(np.clip((features - median) / scale, -8, 8), labels,
                      sample_weight=weights / weights.mean())
        path = Path(out_dir) / candidate_id / "classifier.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            pickle.dump((estimator, median, scale, contrast), output)
        return CandidateArtifact(
            candidate_id=candidate_id, artifact_path=str(path), sha256=_sha256_file(path),
            steps=0, digests={"parent_sha256": base.sha256},
            fit_summary={"n_fit_samples": len(labels), "preset_id": preset["preset_id"],
                         "fit_event_ids": sorted({event for event, _ in groups}),
                         "support_vectors": int(estimator.n_support_.sum()),
                         "optimization_iterations": int(estimator.n_iter_.sum()),
                         "probability_fit": "SVC internal five-fold calibration"},
            meta={"round7_svc": True})

    def predict(self, *, model, features, sample_ids, scratch_dir):
        if not model.meta.get("round7_svc"):
            return super().predict(model=model, features=features, sample_ids=sample_ids,
                                   scratch_dir=scratch_dir)
        path = Path(model.artifact_path)
        if _sha256_file(path) != model.sha256:
            raise ValueError("Round-seven classifier checksum mismatch")
        with path.open("rb") as source:
            estimator, median, scale, contrast = pickle.load(source)
        matrix = sensor_contrasts(features) if contrast else np.asarray(features, dtype=float)
        matrix = np.clip((matrix - median) / scale, -8, 8)
        probabilities = np.zeros((len(matrix), 6))
        probabilities[:, estimator.classes_ - 1] = estimator.predict_proba(matrix)
        return ArmPrediction(task_type="classification",
                             values=estimator.predict(matrix).tolist(),
                             probabilities=probabilities.tolist(), unit="class",
                             extra={"classes": list(range(1, 7))})
