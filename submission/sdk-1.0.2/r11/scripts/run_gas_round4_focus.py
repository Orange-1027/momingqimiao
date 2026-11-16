#!/usr/bin/env python
"""r4 聚焦扫描：在 wce-invsqrt/ls-invsqrt 训练上细扫校准参数（轨迹仿真口径）。

只输出到 outputs/experiments/d5-gas/<run>/focus_sweep.json。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import run_gas_round4_offline as off  # noqa: E402
import run_gas_round4_trajectory as traj  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

OUT_ROOT = REPO / "outputs" / "experiments" / "d5-gas"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--tag", default="focus")
    args = parser.parse_args(argv)
    import os
    started = time.time()
    plan_path = off.PLAN_PATH
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    context = mlp_head_strategy.build_official_context(
        REPO, plan, REPO / ".venv-d01" / "Scripts" / "python.exe",
        use_worker=False)
    package = context["package"]
    initial_path = Path(context["initial_path"])
    source = mlp_head_strategy.OfflineGasFileSource(plan, data_root)
    pool = off.CausalPool(source.load())
    events = {index: pool.event(index) for index in range(1, 7)}
    cache = traj.BatchCache(pool)

    invsqrt = {"formula": "inverse_sqrt"}
    training_variants = [
        {"name": "wce-invsqrt", "training": {"kind": "ce", "class_weights": invsqrt}},
        {"name": "ls-invsqrt", "training": {"kind": "ls", "label_smoothing": 0.05,
                                            "class_weights": invsqrt}},
        {"name": "wce-invsqrt-c4x1.5",
         "training": {"kind": "ce",
                      "class_weights": {"formula": "inverse_sqrt",
                                        "multipliers": {"4": 1.5}}}},
        {"name": "wce-invsqrt-ep8", "training": {"kind": "ce",
                                                 "class_weights": invsqrt,
                                                 "epochs": 8}},
    ]
    specs: List[Dict[str, Any]] = []
    for tau in (0.3, 0.35, 0.4, 0.45, 0.5):
        for tau4 in (0.0, 0.05, 0.1, 0.15):
            for k6 in (1.5, 2.0, 3.0, 4.0):
                specs.append({"kind": "prior_boost", "tau": tau,
                              "per_class_tau": {"4": tau4},
                              "extra_boost": {"6": k6}})
    results: List[Dict[str, Any]] = []
    index = 0
    for variant in training_variants:
        for spec in specs:
            index += 1
            config = {"training": variant["training"], "calibration": spec,
                      "max_total_candidates": 3, "max_promotions": 2}
            item = traj.simulate(config, pool, package, initial_path, events,
                                 cache, run_tag="focus{}".format(index))
            item["config"]["training_name"] = variant["name"]
            results.append(item)
    results.sort(key=lambda item: -item["E2_mean_macro_f1"])
    run_id = off._run_id(args.tag)
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    off._write_json(out_dir / "focus_sweep.json", {
        "run_id": run_id, "n_configs": len(results),
        "results": results,
        "wall_seconds": round(time.time() - started, 3)})
    lines = ["| # | training | tau | tau4 | k6 | b5 | b6 | b7 | b8 | mean | prom | gate8 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rank, item in enumerate(results[:40], start=1):
        calib = item["config"]["calibration"]
        gate8 = "yes" if item["n_promotions"] >= 2 else "no"
        batches = item["E2_macro_f1_per_batch"]
        lines.append("| {} | {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            rank, item["config"]["training_name"], calib.get("tau"),
            (calib.get("per_class_tau") or {}).get("4"),
            (calib.get("extra_boost") or {}).get("6"),
            batches[2], batches[3], batches[4], batches[5],
            item["E2_mean_macro_f1"], item["n_promotions"], gate8))
    (out_dir / "focus_summary.md").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")
    print("RUN_DIR=" + str(out_dir))
    print("\n".join(lines[:41]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
