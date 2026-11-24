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
    args = parser.parse_args()
    rows = [json.loads(path.read_bytes()) for root in args.runs
            for path in sorted(root.glob("*/round-*.json"))]
    if not rows:
        parser.error("no completed run records found")
    run_id, out = new_experiment("system", "system")
    def emit(sdk):
        for step, row in enumerate(rows):
            prefix = f"{row['task']}/{row['arm']}"
            record = {"cpu_seconds": row["cpu_seconds"], "wall_seconds": row["wall_seconds"],
                      "completed": int(row["completed"]), "model_calls": len(row["calls"])}
            for role in ("local_public_parent", "local_public_candidate", "selected_metrics"):
                record.update({f"{role}/{metric}": value for metric, value in (row.get(role) or {}).items()})
            sdk.log({f"{prefix}/{metric}": value for metric, value in record.items()}, step=step)
    status = log_new(run_id, out, mode=args.mode, tags=["r31", "A_SIMULATED"],
                     config={"group": "R31-phase-1", "job_type": "paired-pilot",
                             "model_receipt_types": sorted({row.get("model_receipt_kind", "pytrio") for row in rows}),
                             "count": len(rows), "terminal_data": "excluded",
                             "gateway_failures": sum(row["error"] is not None for row in rows)},
                     description="R31 legal public projections. FIXTURE uses simulated planning receipts and real industrial training.",
                     emit=emit)
    print(out)
    print(json.dumps(status, ensure_ascii=True))
    return 0 if status["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

