"""Audit legal historical gas experts using aligned, previously sealed predictions."""

from collections import Counter
from pathlib import Path
import time

import numpy as np

from round9_harness import OUT, R8, read_json, sha, write_json, load_seal
from round6_audit import score


def stats(predicted, y):
    target = y == 4
    reports = predicted == 4
    hits = int(np.sum(target & reports))
    return {"macro_f1": score(predicted, y, "A"), "acetaldehyde_tp": hits,
            "acetaldehyde_support": int(target.sum()), "acetaldehyde_fp": int(np.sum(reports & ~target)),
            "acetaldehyde_precision": hits / int(reports.sum()) if reports.any() else None}


def probability_stats(p, y):
    assert p.shape == (len(y), 6) and np.isfinite(p).all()
    assert np.all(p >= 0) and np.allclose(p.sum(axis=1), 1., atol=1e-9, rtol=0)
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) + 1 == y
    indices = np.minimum(9, (confidence * 10).astype(int))
    ece = sum(float(abs(np.mean(confidence[m]) - np.mean(correct[m])) * m.mean())
              for i in range(10) if (m := indices == i).any())
    return {"nll": float(-np.log(np.maximum(p[np.arange(len(y)), y - 1], 1e-300)).mean()),
            "ece_10": ece, "mean_top_probability": float(confidence.mean())}


def run(out):
    started = time.perf_counter()
    run = R8 / "runs/gas-control"
    result = read_json(run / "result.json")
    effects = read_json(run / "ledgers/ledger-export/effects.json")
    events = result["per_event"]
    orders = {r["event_id"]: r["arrival_order"] for r in events}
    m0_sha = result["initial_arm_sha256"]
    records = {}
    for r in events:
        event = r["event_id"]
        old, live = [load_seal(run, arm, event) for arm in ("E0", "E2")]
        release = read_json(run / "work/released" / f"{event}.json")
        assert old["sample_ids"] == live["sample_ids"] == release["sample_ids"]
        assert old["feature_hash"] == live["feature_hash"] and not old["label_available"]
        assert old["model_sha256"] == m0_sha
        active = [item for item in effects if item["kind"] == "PROMOTION"
                  and orders[item["effective_from_event"]] <= orders[event]]
        y = np.asarray(release["labels"], dtype=int)
        h, p = (np.asarray(s["values"], dtype=int) for s in (old, live))
        ph, pp = (np.asarray(s["probabilities"]) for s in (old, live))
        np.testing.assert_array_equal(ph.argmax(axis=1) + 1, h)
        np.testing.assert_array_equal(pp.argmax(axis=1) + 1, p)
        historic, availability = h, "M0 pre-stream"
        if len(active) > 1:
            # Batch 8 has an earlier promoted candidate. Its aligned forecast
            # was not sealed there, so no M0 substitution or backward fill.
            historic, availability = None, "No same-batch seal for immediate predecessor"
        errors = None
        if historic is not None:
            rescue = (historic == y) & (p != y)
            regress = (historic != y) & (p == y)
            errors = {"live_only_correct": int(regress.sum()), "history_only_correct": int(rescue.sum()),
                      "both_wrong": int(np.sum((historic != y) & (p != y))),
                      "both_correct": int(np.sum((historic == y) & (p == y))),
                      "acetaldehyde_rescued": int(np.sum(rescue & (y == 4))),
                      "new_acetaldehyde_false_alarms": int(np.sum((historic == 4) & (y != 4) & (p != 4))),
                      "classwise_rescued": dict(Counter(map(int, y[rescue])))}
        records[event] = {"source_unit": r["unit_id"], "historic": availability,
                          "historical_model_sha256": (m0_sha if historic is not None else active[-1]["from_sha256"]),
                          "incumbent_sha256": live["model_sha256"],
                          "incumbent": stats(p, y), "m0": stats(h, y),
                          "incumbent_calibration": probability_stats(pp, y),
                          "m0_calibration": probability_stats(ph, y),
                          "complementarity": errors}
    batch7 = records["gas-mlp-dev-05"]
    assert batch7["historical_model_sha256"] == m0_sha
    decision = ("STOP_NO_LEGAL_TARGET_RESCUE" if not batch7["complementarity"]["acetaldehyde_rescued"]
                else "COMPLEMENTARITY_REVIEW_REQUIRED")
    result = {"scope": "A_SIMULATED / released same-sample audit", "decision": decision,
              "events": records, "fusion_replay_count": 0, "training_count": 0,
              "official_artifact_sha256": m0_sha,
              "artifact_sha_verified": sha(run / "arms/E0/checkpoint.npz") == m0_sha,
              "wall_seconds": time.perf_counter() - started}
    write_json(out, result)


if __name__ == "__main__":
    run(OUT / "gas/result.json")
