"""Merge the frozen R25 ablation matrix with the measured ten-round results.

Reads only machine-written run records (outputs/experiments/r25-runs/summary.json)
and the frozen ablation definitions; never trains and never reads terminal rows.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}


def main(run_root, output):
    run_root = Path(run_root)
    summary = json.loads((run_root / "summary.json").read_bytes())
    matrix = json.loads((ROOT / "configs/experiments/r25_ablation_matrix.json").read_bytes())
    baseline = json.loads((ROOT / "outputs/experiments/r24-phase2-20261123/summary.json").read_bytes())
    runs = summary["runs"]
    by_label = {}
    for label, row in runs.items():
        by_label.setdefault(row["task"], {})[label] = row
    # Explicit mapping from ablation arm to its measured run label.
    mapping = {
        "r25_a_hist_equal": "R25-A1-hist_equal",
        "r25_a_hist_decay": "R25-A2-hist_decay",
        "r25_a_hist_limited": "R25-A3-hist_limited",
        "r25_a_gentle_weights": "R25-A4-gentle_weights",
        "r25_a_uniform_weights": "R25-A5-uniform_weights",
        "r25_a_boundary_soft": "R25-A6-boundary_soft",
        "r25_a_quota_mild": "R25-A7-quota_mild",
        "r25_a_raw_pool": "R25-A8-raw_pool",
        "r25_a_hist_limited_quota_mild": "R25-A9-hist_limited_quota_mild",
        "r25_b_plain": "R25-B1-plain",
        "r25_b_matched_r2": "R25-B2-matched_r2",
        "r25_b_matched_r4": "R25-B3-matched_r4",
        "r25_b_rul_stratified": "R25-B4-rul_stratified",
        "r25_b_device_balanced": "R25-B5-device_balanced",
        "teammate_rmse+guard": "R25-B0-matched_guard",
        "r25_b_rul_stratified+guard": "R25-B6-rul_strat_guard",
        "r25_b_matched_r2+guard": "R25-B7-matched_r2_guard",
        "r25_c_ep2": "R25-C2-ep2",
        "r25_c_ep3": "R25-C3-ep3",
        "r25_c_ep5": "R25-C4-ep5",
        "r25_c_lr1e4": "R25-C5-lr1e4",
        "r25_c_stage_equal": "R25-C6-stage_equal",
        "r25_c_fd_equal": "R25-C7-fd_equal",
        "r25_c_drop_censored": "R25-C8-drop_censored",
        "r25_c_overest15": "R25-C9-overest15",
    }
    anchors = {"A": ("E1", "historical_f1"), "B": ("E1", "teammate_rmse"), "C": ("E1", "guarded_current")}
    result = {"schema": "zhixun.r25-ablation-results/1", "scope": "A_SIMULATED",
              "source": str(run_root / "summary.json"), "tasks": {}}
    for task in "ABC":
        primary = KEY[task]
        anchor_arm, anchor_recipe = anchors[task]
        anchor = baseline[f"{task}/{anchor_arm}"]
        static = baseline[f"{task}/E0"]
        task_rows = []
        for definition in matrix["tasks"][task]["variants"]:
            arm = definition["arm"]
            label = mapping.get(arm)
            if label is None or label not in by_label.get(task, {}):
                task_rows.append({**definition, "measured": None,
                                  "status": "not_run"})
                continue
            row = by_label[task][label]
            final = row["clean_audit_final"]
            measured = {
                "run_label": label,
                "primary": final[primary],
                "primary_delta_vs_anchor": final[primary] - anchor["public_final"][primary],
                "primary_delta_vs_static": final[primary] - static["public_final"][primary],
                "trained_rounds": row["rounds_trained"],
                "promotion_rounds": row["promotion_rounds"],
                "rejections": row["rejections"],
                "clean_audit_rows": final.get("rows"),
                "cpu_seconds": row["round_wall_seconds"],
            }
            if task == "A":
                measured.update({
                    "worst_batch_f1": row.get("worst_batch_f1_final"),
                    "min_class_recall": row.get("min_class_recall_final"),
                    "class_f1": {name: detail["f1"]
                                 for name, detail in (final.get("class_detail") or {}).get("classes", {}).items()},
                })
            else:
                measured.update({
                    "severe_overestimate_rate": row.get("severe_overestimate_rate_final"),
                    "worst_group": row.get("worst_group"),
                    "worst_group_rmse": row.get("worst_group_rmse"),
                    "group_rmse": {name: value["rmse"] for name, value in (final.get("strata") or {}).items()},
                    "rul_bins_rmse": {name: value["rmse"] for name, value in (final.get("rul_bins") or {}).items()},
                })
                if task == "C":
                    measured.update({"mae": final["mae"], "nasa_score": final["nasa_score"],
                                     "engine_equal_mean_rmse": final.get("unit_equal_mean_rmse")})
                else:
                    measured.update({"mae": final["mae"],
                                     "device_equal_mean_rmse": final.get("unit_equal_mean_rmse")})
            task_rows.append({**definition, "measured": measured, "status": "measured"})
        result["tasks"][task] = {"anchor": anchor_recipe, "baseline_public": anchor["public_final"],
                                 "static_public": static["public_final"], "variants": task_rows}
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(json.dumps({task: [(row["arm"], row["measured"]["primary"] if row["measured"] else None)
                             for row in result["tasks"][task]["variants"]] for task in "ABC"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
