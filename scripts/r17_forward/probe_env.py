"""R17 forward: environment / executor feasibility probe (no gateway calls).

Confirms that the reused R15 executors load the three task streams, the initial
parent checkpoints and the public projections that the production decision and
gate paths require.  Writes a bounded JSON summary; never prints labels.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / part) for part in
                ("src", "scripts", "scripts/llm_research", "platform_sdk", "platform_sdk/sdk")]

from r14_iterations import read_json  # noqa: E402
from r15_executors import GasExecutor, RegressionExecutor  # noqa: E402

ROOT = REPO / "outputs/experiments/r17-performance-efficiency"
OUT = ROOT / "forward"
BASELINE = Path(os.environ["BASELINE_ROOT"])
DATA = Path(os.environ["ZHIXUN_DATA_ROOT"])


def main() -> int:
    config = read_json(REPO / "configs/experiments/r15_multitask.json")
    work = OUT / "_probe"
    work.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in ("A", "B", "C"):
        cfg = {**config["tasks"][task],
               "max_candidate_wall_seconds": config["max_candidate_wall_seconds"]}
        started = time.time()
        if task == "A":
            executor = GasExecutor(cfg, BASELINE, DATA, work / task)
        else:
            executor = RegressionExecutor(task, cfg, REPO, BASELINE, DATA, work / task,
                                          config["engine_train_sha256"])
        events = executor.events()
        gates = executor.gate_specs()
        init_rows = executor.init["init_fit"] if task == "A" else executor.init
        summary[task] = {
            "load_seconds": round(time.time() - started, 2),
            "events": [{"event_id": e["event_id"], "unit_id": e["unit_id"],
                        "arrival_order": e["arrival_order"], "role": e["role"]}
                       for e in events],
            "gate_specs": [g["event_id"] for g in gates],
            "init_fit_rows": len(init_rows),
            "initial": executor.initial.record(),
            "metric": executor.metric,
            "recipes": getattr(executor, "recipes", None),
            "feature_paths_n": len(executor.initial.meta.get("paths") or []),
        }
        print(task, len(events), "events;", len(init_rows), "init rows;",
              "initial", executor.initial.sha256[:12], flush=True)
    (OUT / "evidence").mkdir(parents=True, exist_ok=True)
    (OUT / "evidence" / "probe-env.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT / "evidence" / "probe-env.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
