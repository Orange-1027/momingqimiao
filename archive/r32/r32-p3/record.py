"""Publish aggregate metrics and bind one SwanLab run to the evidence bundles."""
import argparse
from pathlib import Path
import sys

import ledger as l
from catalog import entries

sys.path.insert(0, str(l.ROOT / "src"))
from zhixun_engine.adapters.experiment.swanlab import log_new, new_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    args = parser.parse_args()
    rows = entries(args.db)
    l.require(rows, "No verified evidence bundles")
    run, destination = new_experiment("system", "system")
    def emit(sdk):
        for index, bundle in enumerate(rows):
            result, plan = bundle["outcome"], bundle["registration"]["plan"]
            prefix = f'{plan["task"]}/r{plan["event"]:02d}/{plan["arm_label"]}'
            fields = {"selected": result["in_service"], "incumbent": result["incumbent"], "work": result["work"],
                      "promoted": int(bool(result["promoted"])), **result["risk"], **result["cost"]}
            sdk.log({f"{prefix}/{key}": value for key, value in fields.items() if l.numeric(value)}, step=index)
    status = log_new(run, destination, mode=args.mode, tags=["r32-p3", l.SCOPE],
                     config={"group": "R32-P3", "job_type": "team-expert-pilot", "count": len(rows),
                             "terminal_data": "excluded"}, description="Fixed-parent expert and counterfactual research.",
                     emit=emit)
    l.write_new(args.links, {"status": status, "links": [
        {"bundle_id": item["registration"]["id"], "step": i} for i, item in enumerate(rows)]})
    print(status["run_status"], status["swanlab_run_id"])
    return 0 if status["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
