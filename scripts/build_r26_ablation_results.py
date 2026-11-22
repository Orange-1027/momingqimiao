"""Merge the R26 ablation matrix with measured ten-round results (read-only).

R26 single-factor arms are paired against the retained R25 baselines; the
selection thresholds are the ones frozen in configs/experiments/r26_ablation_matrix.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
MAPPING = {
    "r26_a_hist_share50": "R26-A1-hist_share50",
    "r26_a_hist_share65": "R26-A2-hist_share65",
    "r26_a_hist_share25": "R26-A3-hist_share25",
    "r26_a_hist_decay09": "R26-A4-hist_decay09",
    "r26_a_quota27": "R26-A5-quota27",
    "r26_b_strat_long12": "R26-B4-strat_long12",
    "r26_b_strat_long15": "R26-B1-strat_long15",
    "r26_b_strat_long18": "R26-B5-strat_long18",
    "r26_b_strat_long20": "R26-B2-strat_long20",
    "r26_b_device_cap400": "R26-B3-device_cap400",
    "r26_b_strat_long15 (guard off, diagnostic)": "R26-B6-long15_noguard_diag",
    "r26_c_ep5_overest12": "R26-C1-ep5_overest12",
    "r26_c_ep5_censored_halve": "R26-C2-ep5_censored_halve",
    "r26_c_ep5_fd_equal": "R26-C3-ep5_fd_equal",
    "E2 phase budget": None,
}


def main(run_root, output):
    run_root = Path(run_root)
    summary = json.loads((run_root / "summary.json").read_bytes())
    matrix = json.loads((ROOT / "configs/experiments/r26_ablation_matrix.json").read_bytes())
    baselines = matrix["r25_baselines"]
    runs = summary["runs"]
    result = {"schema": "zhixun.r26-ablation-results/1", "scope": "A_SIMULATED",
              "r25_baselines": baselines, "tasks": {}}
    for task in "ABC":
        primary = KEY[task]
        task_runs = {label: row for label, row in runs.items() if row["task"] == task}
        rows = []
        for definition in matrix["tasks"][task]["variants"]:
            arm = definition["arm"]
            label = MAPPING.get(arm)
            row = task_runs.get(f"{label}-{task}")
            if row is None:
                rows.append({**definition, "status": "not_run", "measured": None})
                continue
            final = row["clean_audit_final"]
            measured = {"run_label": label, "primary": final[primary],
                        "promotion_rounds": row["promotion_rounds"],
                        "rejections": row["rejections"],
                        "cost_seconds": row["round_wall_seconds"]}
            if task == "A":
                measured.update({"worst_batch_f1": row.get("worst_batch_f1_final"),
                                 "min_class_recall": row.get("min_class_recall_final"),
                                 "delta_vs_r25": final[primary] - baselines["A"]["clean_macro_f1"]})
            elif task == "B":
                measured.update({"device_equal_rmse": final.get("unit_equal_mean_rmse"),
                                 "per_bearing": {name: value["rmse"] for name, value
                                                 in (final.get("strata") or {}).items()},
                                 "severe": row.get("severe_overestimate_rate_final"),
                                 "delta_vs_r25": final[primary] - baselines["B"]["clean_rmse_1679"]})
            else:
                measured.update({"mae": final["mae"], "nasa": final["nasa_score"],
                                 "engine_equal_rmse": final.get("unit_equal_mean_rmse"),
                                 "severe": row.get("severe_overestimate_rate_final"),
                                 "delta_vs_r25": final[primary] - baselines["C"]["clean_rmse_28752"]})
            rows.append({**definition, "status": "measured", "measured": measured})
        result["tasks"][task] = {"baseline": baselines[task], "variants": rows,
                                 "selection_rule": matrix["selection_rules"][task]}
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    for task in "ABC":
        print(task, [(row["arm"], round(row["measured"]["primary"], 4))
                     if row["measured"] else (row["arm"], None)
                     for row in result["tasks"][task]["variants"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
