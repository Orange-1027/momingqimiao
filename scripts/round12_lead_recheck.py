"""Independent recomputation of the round-twelve gas per-event metrics.

Reads only the sealed probability files and the released label records, and
recomputes the fixed-six Macro-F1 / class4 precision, recall and false-alarm
rate from scratch (NumPy argmax; no import of ``zhixun_engine`` and no re-use of
the producer's metric code).  It then compares the recomputed numbers with the
values recorded in each arm's ``result.json``.

Usage:
    python scripts/round12_lead_recheck.py              # gas arms from gas-perf
    python scripts/round12_lead_recheck.py --event dev-03 --arm r12-gas-R6-boundary-hard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAS_RUNS = ROOT / "outputs/experiments/d5r12/gas-perf/runs"
OUT = ROOT / "outputs/experiments/d5r12/lead-recheck"

SEAL_DIRS = ("E0", "E2")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def macro_f1_fixed6(pred: np.ndarray, truth: np.ndarray, n_classes: int = 6):
    """Equal-weight macro F1 over the fixed six labels (classes 1..6).

    A class with zero true support contributes 0.0 (the frozen
    ``gas-fixed6-r2`` calibre: absent class => F1 0, not skipped).
    """
    scores = []
    for label in range(1, n_classes + 1):
        true_pos = int(np.sum((pred == label) & (truth == label)))
        pred_pos = int(np.sum(pred == label))
        true_pos_count = int(np.sum(truth == label))
        precision = true_pos / pred_pos if pred_pos else 0.0
        recall = true_pos / true_pos_count if true_pos_count else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        scores.append(f1)
    return float(np.mean(scores))


def class4_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    true_pos = int(np.sum((pred == 4) & (truth == 4)))
    pred_pos = int(np.sum(pred == 4))
    true_pos_count = int(np.sum(truth == 4))
    negatives = int(np.sum(truth != 4))  # noqa: F841 - kept for audit
    false_pos = int(np.sum((pred == 4) & (truth != 4)))
    precision = true_pos / pred_pos if pred_pos else 0.0
    recall = true_pos / true_pos_count if true_pos_count else 0.0
    far = false_pos / (len(truth) - true_pos_count) if len(truth) > true_pos_count else 0.0
    return {"precision_c4": precision, "recall_c4": recall,
            "false_alarm_rate_c4": far,
            "predicted_c4": pred_pos, "support_c4": true_pos_count}


def find_seal(run: Path, arm: str, event_id: str) -> Path | None:
    bases = [run / "seals" / arm]
    if arm == "E2":
        bases.append(run / "seals" / "candidates")
    for base in bases:
        if not base.is_dir():
            continue
        hits = sorted(base.glob("seal-{}-*.json".format(event_id)))
        if hits:
            return hits[0]
    return None


def recompute_run(run: Path) -> dict:
    released = {}
    for path in sorted((run / "work/released").glob("*.json")):
        payload = load(path)
        released[payload["event_id"]] = payload
    result_path = run / "result.json"
    recorded = load(result_path) if result_path.is_file() else {}
    recorded_per_event = {}
    for item in recorded.get("per_event") or []:
        recorded_per_event[str(item.get("event_id"))] = item

    summary = {"run": run.name,
               "recorded_macro_f1": (recorded.get("aggregation") or {}).get(
                   "E2_mean_macro_f1"),
               "per_event": {}, "checks": {}, "n_events": 0}
    e2_scores = []
    max_delta = 0.0
    for event_id in sorted(released):
        label_row = released[event_id]
        truth = np.asarray([int(value) for value in label_row["labels"]])
        event_entry = {"n_samples": int(truth.size)}
        event_ok = True
        for arm in SEAL_DIRS:
            seal_path = find_seal(run, arm, event_id)
            if seal_path is None:
                event_entry[arm] = {"status": "MISSING_SEAL"}
                event_ok = False
                continue
            seal = load(seal_path)
            probs = np.asarray(seal["probabilities"], dtype=np.float64)
            if probs.shape[0] != truth.size:
                event_entry[arm] = {"status": "SHAPE_MISMATCH",
                                    "seal_rows": int(probs.shape[0]),
                                    "label_rows": int(truth.size)}
                event_ok = False
                continue
            pred = probs.argmax(axis=1) + 1
            metrics = {"macro_f1": macro_f1_fixed6(pred, truth),
                       **class4_metrics(pred, truth),
                       "model_sha256": seal.get("model_sha256")}
            event_entry[arm] = metrics
            row_recorded = recorded_per_event.get(event_id) or {}
            recorded_value = row_recorded.get("{}_primary".format(arm))
            if isinstance(recorded_value, (int, float)):
                delta = abs(metrics["macro_f1"] - float(recorded_value))
                metrics["recorded_macro_f1"] = float(recorded_value)
                metrics["delta"] = delta
                max_delta = max(max_delta, delta)
        if event_ok and "E2" in event_entry and isinstance(
                event_entry["E2"], dict) and "macro_f1" in event_entry["E2"]:
            e2_scores.append(event_entry["E2"]["macro_f1"])
        summary["per_event"][event_id] = event_entry
    summary["n_events"] = len(e2_scores)
    if e2_scores:
        summary["recomputed_macro_f1"] = float(np.mean(e2_scores))
        summary["recomputed_worst_batch"] = float(min(e2_scores))
    summary["max_abs_delta_vs_recorded"] = max_delta
    summary["checks"] = {
        "n_events_equal": (summary["n_events"]
                           == int((recorded.get("n_events") or -1))),
        "macro_f1_within_1e-9": (max_delta <= 1e-9),
        "recorded_macro_f1": summary["recorded_macro_f1"],
        "recomputed_macro_f1": summary.get("recomputed_macro_f1"),
    }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default=None)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [GAS_RUNS / args.arm] if args.arm else sorted(
        path for path in GAS_RUNS.glob("r12-gas-*") if path.is_dir())
    report = {"schema": "zxe-r12-lead-recheck/1.0",
              "method": ("sealed probabilities -> argmax -> fixed-six macro F1; "
                         "labels from work/released/*.json; independent NumPy "
                         "implementation in scripts/round12_lead_recheck.py"),
              "runs": {}}
    failures = []
    for run in runs:
        if not (run / "seals").is_dir():
            continue
        summary = recompute_run(run)
        report["runs"][run.name] = summary
        if not summary["checks"]["macro_f1_within_1e-9"]:
            failures.append({"run": run.name,
                             "max_delta": summary["max_abs_delta_vs_recorded"],
                             "recorded": summary["recorded_macro_f1"],
                             "recomputed": summary.get("recomputed_macro_f1")})
    report["failures"] = failures
    path = OUT / "gas_recheck.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "path": path.relative_to(ROOT).as_posix(),
        "runs": len(report["runs"]),
        "failures": failures,
        "per_run": {name: {"recorded": summary["recorded_macro_f1"],
                           "recomputed": summary.get("recomputed_macro_f1"),
                           "max_delta": summary["max_abs_delta_vs_recorded"]}
                    for name, summary in report["runs"].items()},
    }, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
