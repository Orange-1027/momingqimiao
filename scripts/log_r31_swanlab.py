"""Record measured R31 summaries in the configured active SwanLab project."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zhixun_engine.adapters.experiment.swanlab import log_new, new_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--replay-dir", type=Path, action="append", default=[])
    parser.add_argument("--opportunity", type=Path, action="append", default=[])
    parser.add_argument("--rul-audit", type=Path)
    parser.add_argument("--group", default="R31-phase-1")
    parser.add_argument("--job-type", default="paired-pilot")
    args = parser.parse_args()
    rows = [json.loads(path.read_bytes()) for root in args.runs
            for path in sorted(root.glob("*/round-*.json"))]
    replays = [json.loads(path.read_bytes()) for root in args.replay_dir
               for path in sorted(root.glob("r*/result.json"))]
    opportunities = [json.loads(path.read_bytes()) for path in args.opportunity]
    rul_audit = json.loads(args.rul_audit.read_bytes()) if args.rul_audit else {}
    rul_metrics = rul_audit.get("metrics", {})
    rul_counterfactuals = rul_audit.get("counterfactuals", [])
    if not rows and not replays and not opportunities and not rul_metrics:
        parser.error("no completed run records found")
    run_id, out = new_experiment("system", "system")
    def emit(sdk):
        for step, row in enumerate(rows):
            prefix = f"{row['task']}/{row['arm']}"
            record = {"cpu_seconds": row["cpu_seconds"], "wall_seconds": row["wall_seconds"],
                      "completed": int(row["completed"]), "model_calls": len(row["calls"])}
            record["gateway_tokens"] = sum((call.get("usage") or {}).get("total_tokens", 0) for call in row["calls"])
            record["gateway_latency_s"] = sum(call.get("latency_ms") or 0 for call in row["calls"]) / 1000
            if row.get("promoted") is not None:
                record["promoted"] = int(row["promoted"])
            candidates = (row.get("r31_experiment") or {}).get("candidates", [])
            if row.get("model_receipt_kind") != "frozen_r30_archive":
                record["candidate_cpu_seconds"] = sum(item.get("cpu_seconds", 0) for item in candidates)
            if row.get("lifetime_peak_rss_bytes") is not None:
                record["worker_lifetime_peak_rss_bytes"] = row["lifetime_peak_rss_bytes"]
            for role in ("local_public_parent", "local_public_candidate", "selected_metrics"):
                record.update({f"{role}/{metric}": value for metric, value in (row.get(role) or {}).items()
                               if isinstance(value, (int, float))})
            sdk.log({f"{prefix}/{metric}": value for metric, value in record.items()
                     if isinstance(value, (int, float))}, step=step)
        for step, row in enumerate(replays, len(rows)):
            treatment = row.get("treatment", "no_feedback")
            plan = row.get("replay_revision", row.get("blind_revision"))
            candidates = row.get("replay_outcomes", row.get("blind_outcomes", []))
            prefix = f"A/replay/{treatment}"
            record = {"round": row["round"], "legal_revision": int(plan is not None),
                      "candidate_count": len(candidates), "grounded": int(row.get("grounded", False)),
                      "gateway_tokens": sum(call["usage"]["total_tokens"] for call in row["calls"]),
                      "gateway_latency_ms": sum(call["latency_ms"] or 0 for call in row["calls"]),
                      "candidate_cpu_seconds": sum(item.get("cpu_seconds", 0) for item in candidates)}
            sdk.log({f"{prefix}/{metric}": value for metric, value in record.items()}, step=step)
        for step, item in enumerate(opportunities, len(rows) + len(replays)):
            outcome = item["outcome"]
            sdk.log({"A/stop_counterfactual/eligible": int(outcome["eligible_locally"]),
                     "A/stop_counterfactual/candidate_gain": outcome["macro_f1_gain"],
                     "A/stop_counterfactual/industrial_cpu_seconds": outcome["cpu_seconds"],
                     "A/stop_counterfactual/work_units": item["work_units"]}, step=step)
        next_step = len(rows) + len(replays) + len(opportunities)
        for group, aggregates in rul_metrics.items():
            for arm, aggregate in aggregates.items():
                sdk.log({f"rul/{group}/{arm}/{key}": value for key, value in aggregate.items()
                         if isinstance(value, (int, float))}, step=next_step)
                next_step += 1
        for item in rul_counterfactuals:
            key = f"{item['task']}/stop_counterfactual/{item['stop_arm']}"
            sdk.log({f"{key}/{metric}": value for metric, value in item.items()
                     if isinstance(value, (int, float))}, step=next_step)
            next_step += 1
    status = log_new(run_id, out, mode=args.mode, tags=["r31", "A_SIMULATED"],
                     config={"group": args.group, "job_type": args.job_type,
                             "model_receipt_types": sorted({row.get("model_receipt_kind", "pytrio") for row in rows}),
                             "count": len(rows), "replay_count": len(replays), "opportunity_count": len(opportunities),
                             "rul_counterfactual_count": len(rul_counterfactuals), "terminal_data": "excluded",
                             "gateway_failures": sum(row["error"] is not None for row in rows)},
                     description="R31 paired experiments on legal public development projections.",
                     emit=emit)
    print(out)
    print(json.dumps(status, ensure_ascii=True))
    return 0 if status["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

