"""Unified R32-P9-C Stage 3 Official SDK 1.0.5 A/B/C Submission Entrypoint.

Routing:
- Task A / B: delegates cleanly to validated `p7_submission` (`train` / `predict`).
- Task C: delegates to rectified `p9_c_stage3_harness` with strict aux SHA-256 verification,
  C7 rollback / optimizer-lineage checks, isolated thread-safe N=1 streaming inference,
  and authentic host `rnd.model()` receipt enforcement (`decision_mode="host_qwen"`).
"""
from __future__ import annotations

import os

import p7_submission
import p9_c_stage3_harness as s3h

TASKS = ("classification", "regression")

def train(rnd):
    """Unified SDK 1.0.5 `train(rnd)` entrypoint covering datasets A, B, and C."""
    dataset = getattr(rnd, "dataset_key", None)
    if dataset in ("A", "B"):
        return p7_submission.train(rnd)
    if dataset != "C":
        raise ValueError(f"Unsupported dataset_key for Stage 3 submission: {dataset!r}")

    return s3h.run_stage3_round(
        rnd,
        primary_family=s3h.C_PRIMARY_FAMILY,
        fallback_family=s3h.C_FALLBACK_FAMILY,
        use_qwen=True,
        decision_mode="host_qwen",
    )


def predict(sample, model_dir):
    """Unified SDK 1.0.5 line-oriented N=1 `predict(sample, model_dir)` entrypoint."""
    dataset = getattr(sample, "dataset_key", None) or os.environ.get("CONTEST_DATASET_KEY")
    if dataset in ("A", "B") or getattr(sample, "task", None) == "classification":
        return p7_submission.predict(sample, model_dir)
    if dataset == "C":
        return s3h.predict(sample, model_dir)
    return s3h.predict(sample, model_dir)
