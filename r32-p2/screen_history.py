"""Prioritize existing historical evidence without changing P1 dispositions."""
import argparse
from collections import Counter
import json
from pathlib import Path


def screen(prior, destination):
    events = [json.loads(line) for line in (prior / "events.jsonl").read_bytes().splitlines()]
    counts = Counter()
    best = {}
    for row in events:
        task = row["task"]
        required = ["parent_sha", "validation_sha", "fit_sha", "artifact_verified_ref"]
        if task == "C":
            reason = "heldout_task"
        elif any(not row[key] for key in required):
            reason = "incomplete_artifact_or_source"
        elif row["config_variants"] != 1 or row["metric_variants"] != 1:
            reason = "evidence_conflict"
        else:
            metric = "macro_f1_fixed6" if task == "A" else "rmse"
            secondary = "accuracy" if task == "A" else "mae"
            before, candidate = row["before"], row["candidate"]
            if any(not isinstance(side.get(key), (int,float)) for side in (before,candidate)
                   for key in (metric,secondary)):
                reason = "insufficient_diagnostic_metrics"
            elif (candidate[metric]-before[metric]) * (candidate[secondary]-before[secondary]) < 0:
                reason = "metric_tradeoff_review"
                config = row["configuration"]
                key = (task, row["validation_sha"], config.get("recipe") or config.get("sampling") or "unknown")
                size = abs(candidate[metric]-before[metric])
                if key not in best or best[key][0] < size:
                    best[key] = (size, {"source_event": row["event_id"], "task": task, "source": row["source"],
                                        "source_sha256": row["source_sha256"],
                                        "artifact": row["artifact_verified_ref"], "validation": row["validation_sha"],
                                        "metric_values": {"before": before, "candidate": candidate},
                                        "disposition": "new_method_review_only", "missing": "matched SDK in-service outcome"})
            else:
                reason = "routine_change_without_high_value_disagreement"
        counts[reason] += 1
    result = {"events": len(events), "dispositions": counts, "shortlist": [row for _, row in best.values()],
              "direct_history_admitted": 0}
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(dict(counts),len(best))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    screen(args.prior, args.output)
