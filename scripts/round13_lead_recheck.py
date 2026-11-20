"""Lead-side independent recomputation of gas per-event metrics (round thirteen).

Reads only sealed probability files and released label records and recomputes
the fixed-six Macro-F1 / worst batch / class4 precision-recall-false-alarm from
scratch (NumPy argmax; no import of ``zhixun_engine`` and no re-use of the
producer's metric code).  Two modes:

    --inherited   recompute the frozen R12 S1 arms (A0-control / R6-boundary-hard)
                  to re-establish the inherited anchors before round thirteen
                  claims anything: 0.6193005055080643 and 0.6903820357632638,
                  plus the per-batch difference vector.
    --r13         recompute every round-thirteen gas arm under d5r13/gas-perf.

Usage:
    python scripts/round13_lead_recheck.py --inherited
    python scripts/round13_lead_recheck.py --r13
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D5R12_GAS = ROOT / "outputs/experiments/d5r12/gas-perf/runs"
D5R13_GAS = ROOT / "outputs/experiments/d5r13/gas-perf/runs"
OUT = ROOT / "outputs/experiments/d5r13/lead-recheck"

SEAL_DIRS = ("E0", "E2")

INHERITED_ANCHORS = {
    "A0-control": 0.6193005055080643,
    "R6-boundary-hard": 0.6903820357632638,
}
INHERITED_PER_BATCH_DELTA = [0.0, 0.0, -0.019915, -0.036656, 0.004217, 0.478843]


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
    false_pos = int(np.sum((pred == 4) & (truth != 4)))
    precision = true_pos / pred_pos if pred_pos else 0.0
    recall = true_pos / true_pos_count if true_pos_count else 0.0
    far = (false_pos / (len(truth) - true_pos_count)
           if len(truth) > true_pos_count else 0.0)
    return {"precision_c4": precision, "recall_c4": recall,
            "false_alarm_rate_c4": far,
            "predicted_c4": pred_pos, "support_c4": true_pos_count,
            "hit_c4": true_pos}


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
               "per_event": {}, "checks": {}, "n_events": 0,
               "per_batch_e2": []}
    e2_scores = []
    max_delta = 0.0
    for event_id in sorted(released):
        label_row = released[event_id]
        truth = np.asarray([int(value) for value in label_row["labels"]])
        event_entry = {"n_samples": int(truth.size)}
        for arm in SEAL_DIRS:
            seal_path = find_seal(run, arm, event_id)
            if seal_path is None:
                event_entry[arm] = {"status": "MISSING_SEAL"}
                continue
            seal = load(seal_path)
            probs = np.asarray(seal["probabilities"], dtype=np.float64)
            if probs.shape[0] != truth.size:
                event_entry[arm] = {"status": "SHAPE_MISMATCH",
                                    "seal_rows": int(probs.shape[0]),
                                    "label_rows": int(truth.size)}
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
        if isinstance(event_entry.get("E2"), dict) and (
                "macro_f1" in event_entry["E2"]):
            e2_scores.append(event_entry["E2"]["macro_f1"])
        summary["per_event"][event_id] = event_entry
    summary["n_events"] = len(e2_scores)
    if e2_scores:
        summary["recomputed_macro_f1"] = float(np.mean(e2_scores))
        summary["recomputed_worst_batch"] = float(min(e2_scores))
        summary["per_batch_e2"] = [round(value, 12) for value in e2_scores]
    summary["max_abs_delta_vs_recorded"] = max_delta
    summary["checks"] = {
        "n_events_equal": (summary["n_events"]
                           == int((recorded.get("n_events") or -1))),
        "macro_f1_within_1e-9": (max_delta <= 1e-9),
        "recorded_macro_f1": summary["recorded_macro_f1"],
        "recomputed_macro_f1": summary.get("recomputed_macro_f1"),
    }
    return summary


def recompute_dir(root: Path, pattern: str) -> dict:
    runs = sorted(path for path in root.glob(pattern) if path.is_dir())
    report = {"schema": "zxe-r13-lead-recheck/1.0",
              "root": root.relative_to(ROOT).as_posix(),
              "method": ("sealed probabilities -> argmax -> fixed-six macro F1; "
                         "labels from work/released/*.json; independent NumPy "
                         "implementation in scripts/round13_lead_recheck.py"),
              "runs": {}, "failures": []}
    for run in runs:
        if not (run / "seals").is_dir():
            continue
        summary = recompute_run(run)
        report["runs"][run.name] = summary
        if summary["n_events"] == 0:
            report["failures"].append({"run": run.name,
                                       "reason": "NO_E2_EVENTS"})
        elif not summary["checks"]["macro_f1_within_1e-9"]:
            report["failures"].append({
                "run": run.name,
                "max_delta": summary["max_abs_delta_vs_recorded"],
                "recorded": summary["recorded_macro_f1"],
                "recomputed": summary.get("recomputed_macro_f1")})
    return report


def inherited_report() -> dict:
    report = recompute_dir(D5R12_GAS, "r12-gas-*")
    report["purpose"] = ("re-establish the inherited R12 S1 anchors from the "
                         "sealed probabilities before round-thirteen claims")
    anchors = {}
    for arm, expected in INHERITED_ANCHORS.items():
        name = "r12-gas-{}".format(arm if arm.startswith("S1") or "-S1" in arm
                                   else arm)
        stub = "r12-gas-{}-S1".format(arm)
        row = report["runs"].get(stub) or report["runs"].get(name)
        if row is None:
            candidates = [key for key in report["runs"] if arm in key]
            row = report["runs"].get(candidates[0]) if candidates else None
        if row is None:
            anchors[arm] = {"status": "RUN_NOT_FOUND"}
            continue
        delta = abs((row.get("recomputed_macro_f1") or float("nan")) - expected)
        anchors[arm] = {"recomputed": row.get("recomputed_macro_f1"),
                        "expected": expected, "abs_delta": delta,
                        "within_1e-9": delta <= 1e-9,
                        "per_batch_e2": row.get("per_batch_e2")}
    report["inherited_anchors"] = anchors
    a0 = anchors.get("A0-control") or {}
    r6 = anchors.get("R6-boundary-hard") or {}
    if a0.get("per_batch_e2") and r6.get("per_batch_e2"):
        diffs = [round(b - a, 12) for a, b in zip(a0["per_batch_e2"],
                                                  r6["per_batch_e2"])]
        report["per_batch_delta_R6_minus_A0"] = diffs
        report["per_batch_delta_expected"] = INHERITED_PER_BATCH_DELTA
        report["per_batch_delta_abs_err"] = [
            round(abs(d - e), 9) for d, e in zip(diffs,
                                                 INHERITED_PER_BATCH_DELTA)]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inherited", action="store_true")
    parser.add_argument("--r13", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if not (args.inherited or args.r13):
        parser.error("choose --inherited and/or --r13")
    OUT.mkdir(parents=True, exist_ok=True)
    rc = 0
    if args.inherited:
        report = inherited_report()
        path = OUT / "inherited-anchors.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                   sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "path": path.relative_to(ROOT).as_posix(),
            "anchors": report["inherited_anchors"],
            "per_batch_delta_R6_minus_A0":
                report.get("per_batch_delta_R6_minus_A0"),
            "per_batch_delta_abs_err":
                report.get("per_batch_delta_abs_err"),
            "failures": report["failures"],
        }, ensure_ascii=False, indent=2))
        ok = all((row or {}).get("within_1e-9")
                 for row in report["inherited_anchors"].values())
        if not ok:
            rc = 1
    if args.r13:
        report = recompute_dir(D5R13_GAS, "*")
        path = Path(args.out) if args.out else (OUT / "gas_recheck.json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                   sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "path": path.relative_to(ROOT).as_posix(),
            "runs": len(report["runs"]),
            "failures": report["failures"],
            "per_run": {name: {"recorded": summary["recorded_macro_f1"],
                               "recomputed": summary.get("recomputed_macro_f1"),
                               "max_delta":
                                   summary["max_abs_delta_vs_recorded"]}
                        for name, summary in report["runs"].items()},
        }, ensure_ascii=False, indent=2))
        if report["failures"]:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
