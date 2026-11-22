"""Independent audit recomputation for the R26 final simulation (read-only).

Uses only the machine-written final-run records.  The pooled metrics are
recomputed from the recorded per-group RMSE/MAE and group sizes, which is an
exact identity for RMSE (sqrt of the size-weighted mean of squared RMSEs).  This
adds group-independent views (old batches / non-dominant devices / tail regimes)
that the selection rule never sees.
"""
import argparse
import json
import math
from pathlib import Path

BINS = {"B": ("bearing", "Bearing1_4"), "C": ("source_subset", "FD004")}


def load(folder):
    rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_bytes().splitlines()
            if line.strip()]
    return rows


def pooled(metrics):
    """Exact pooled RMSE from per-group {rows, rmse} entries."""
    total = sum(row["rows"] for row in metrics.values())
    if not total:
        return None
    return math.sqrt(sum(row["rows"] * row["rmse"] ** 2 for row in metrics.values()) / total)


def audit_task(task, folder):
    rows = load(folder)
    final = rows[-1]
    scored = final["audit_clean"]["selected"]
    strata = scored.get("strata") or {}
    report = {"task": task, "run_dir": str(folder), "round": final["round"],
              "selected_sha256": final["selected_sha256"],
              "trained_rounds": len([row for row in rows if row.get("candidate_request")]),
              "promotion_rounds": [row["round"] for row in rows
                                   if row["decision"]["experiment"]["selection_action"] == "PROMOTE"],
              "wait_rounds": [row["round"] for row in rows
                              if row["decision"]["experiment"]["training_action"] == "WAIT"],
              "groups": strata}
    primary = "macro_f1" if task == "A" else "rmse"
    report["primary"] = scored.get(primary)
    if task == "A":
        batches = {name: value for name, value in strata.items()}
        if batches:
            latest = max(batches, key=lambda name: int(str(name).replace("batch", "") or 0))
            older = {name: value for name, value in batches.items() if name != latest}
            report.update({
                "latest_batch": latest,
                "latest_batch_f1": batches[latest].get("macro_f1_fixed6"),
                "old_batch_unweighted_mean_f1": (sum(row.get("macro_f1_fixed6") or 0
                                                    for row in older.values()) / len(older)
                                                if older else None),
                "worst_batch_f1": scored.get("worst_batch_f1"),
                "min_class_recall": scored.get("min_class_recall"),
                "classes": (scored.get("class_detail") or {}).get("classes"),
            })
    else:
        key, dominant = BINS[task]
        excluded = {name: value for name, value in strata.items() if name != dominant}
        report.update({
            "pooled_rmse": pooled(strata),
            "pooled_rmse_without_dominant_group": pooled(excluded) if excluded else None,
            "dominant_group": dominant,
            "device_equal_mean_rmse": (sum(row["rmse"] for row in strata.values()) / len(strata)
                                       if strata else None),
            "worst_group": (max(strata, key=lambda name: strata[name]["rmse"]) if strata else None),
            "worst_group_rmse": (max(row["rmse"] for row in strata.values()) if strata else None),
            "severe_overestimate_rate": scored.get("severe_overestimate_rate"),
            "rul_bins": scored.get("rul_bins"),
        })
        if task == "C":
            report["nasa_score"] = scored.get("nasa_score")
            report["mae"] = scored.get("mae")
            tail = {name: value for name, value in strata.items() if name in ("FD003", "FD004")}
            report["pooled_rmse_tail_FD003_FD004"] = pooled(tail) if tail else None
            report["engine_equal_mean_rmse"] = scored.get("unit_equal_mean_rmse")
    return report


def main(args):
    root = args.run_root
    result = {"schema": "zhixun.r26-independent-audit/1", "scope": "A_SIMULATED",
              "note": ("audit-only recomputation from final-run records; never used for "
                       "training, selection, promotion or tuning"),
              "runs": {}}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / "rounds.jsonl").exists() or not (folder / "completed.json").exists():
            continue
        config = json.loads((folder / "frozen-config.json").read_bytes())
        key = f"{config['experiment']}-{config['task']}"
        result["runs"][key] = audit_task(config["task"], folder)
        print(key, json.dumps({name: result["runs"][key].get(name) for name in
                               ("primary", "worst_batch_f1", "min_class_recall",
                                "pooled_rmse", "pooled_rmse_without_dominant_group",
                                "worst_group_rmse", "severe_overestimate_rate")},
                              ensure_ascii=False))
    target = root / "independent-audit.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    main(parser.parse_args())
