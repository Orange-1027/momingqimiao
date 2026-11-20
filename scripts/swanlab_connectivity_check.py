"""Record a connectivity-only run through the active SwanLab route."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zhixun_engine.adapters.experiment.swanlab import log_new, new_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Explicitly submit to the active project.")
    args = parser.parse_args()
    experiment_id, out_dir = new_experiment("system", "system")
    start = perf_counter()

    def emit(sdk):
        sdk.log({"smoke/heartbeat": 1, "smoke/elapsed_s": perf_counter() - start}, step=0)

    status = log_new(
        experiment_id, out_dir, mode="online" if args.online else None,
        tags=["smoke", "connectivity-only"],
        config={"purpose": "connectivity_only_no_model_training", "job_type": "smoke"},
        description="SwanLab connectivity check without industrial model data.",
        emit=emit,
    )
    print(out_dir / "swanlab_mapping.json")
    print(json.dumps(status, ensure_ascii=False))
    return 0 if status["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
