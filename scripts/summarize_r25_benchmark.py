"""Reconcile completed R25 run directories into paired comparison tables.

No training, no data loading: only the machine-written run records are read.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KEY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
HIGHER = {"macro_f1": True, "rmse": False}


def read_json(path):
    return json.loads(path.read_bytes())


def load_run(folder):
    completed = read_json(folder / "completed.json")
    config = read_json(folder / "frozen-config.json")
    rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_bytes().splitlines() if line.strip()]
    assert completed["rounds"] == 10 and [row["round"] for row in rows] == list(range(1, 11))
    return completed, config, rows


def gain(primary, after, before):
    if after is None or before is None:
        return None
    return (after - before) if HIGHER[primary] else (before - after)


def scalar_rows(label, task, rows):
    primary = KEY[task]
    out = []
    for row in rows:
        decision = row["decision"]
        public, clean = row["public"], row["audit_clean"]
        candidate = public.get("candidate") or {}
        candidate_clean = clean.get("candidate") or {}
        out.append({
            "label": label, "task": task, "round": row["round"], "primary": primary,
            "public_parent": public["parent"].get(primary),
            "public_candidate": candidate.get(primary),
            "public_selected": public["selected"].get(primary),
            "clean_parent": clean["parent"].get(primary),
            "clean_candidate": candidate_clean.get(primary),
            "clean_selected": clean["selected"].get(primary),
            "clean_rows": clean["selected"].get("rows"),
            "training_action": decision["experiment"]["training_action"],
            "selection_action": decision["experiment"]["selection_action"],
            "effective_arm": row.get("effective_arm"),
            "guard_reason": decision.get("candidate_guard_reason") or decision.get("reason"),
            "new_fit_rows": row["evidence"].get("new_fit_rows"),
            "fit_rows": row["evidence"].get("cumulative_fit_rows"),
            "validation_rows": row["evidence"].get("validation_rows"),
            "selected_sha256": row["selected_sha256"],
            "round_wall_seconds": row["resources"]["round_wall_seconds"],
            "peak_working_set_bytes": row["resources"]["peak_working_set_bytes"],
            "device_guard_passed": ((row["decision"].get("training_decision") or {})
                                    .get("evidence", {}).get("device_guard", {}) or {}).get("passed"),
        })
    return out


def group_rows(label, task, rows):
    primary = KEY[task]
    out = []
    for row in rows:
        for role, scored in row["audit_clean"].items():
            for group, values in (scored.get("strata") or {}).items():
                out.append({"label": label, "task": task, "round": row["round"], "role": role,
                            "group": group, "rows": values.get("rows"),
                            primary: values.get(primary),
                            "macro_f1_fixed6": values.get("macro_f1_fixed6"),
                            "rmse": values.get("rmse"), "mae": values.get("mae")})
    return out


def summarize(label, task, rows):
    primary = KEY[task]
    final = rows[-1]
    trained = [row for row in rows if row["candidate_request"]]
    better = [row["round"] for row in trained
              if gain(primary, (row["public"].get("candidate") or {}).get(primary),
                      row["public"]["parent"].get(primary)) and
              gain(primary, (row["public"].get("candidate") or {}).get(primary),
                   row["public"]["parent"].get(primary)) > 1e-9]
    blocked = [row["round"] for row in trained if row["round"] in better
               and row["decision"]["experiment"]["selection_action"] != "PROMOTE"]
    final_clean = final["audit_clean"]["selected"]
    summary = {
        "label": label, "task": task, "primary": primary,
        "rounds_trained": len(trained),
        "training_rounds": [row["round"] for row in trained],
        "promotion_rounds": [row["round"] for row in rows
                             if row["decision"]["experiment"]["selection_action"] == "PROMOTE"],
        "wait_rounds": [row["round"] for row in rows
                        if row["decision"]["experiment"]["training_action"] == "WAIT"],
        "candidate_improved_rounds": better,
        "improved_but_not_promoted": blocked,
        "rejections": dict(Counter(row["decision"].get("candidate_guard_reason") or row["decision"]["reason"]
                                   for row in trained
                                   if row["decision"]["experiment"]["selection_action"] != "PROMOTE")),
        "public_final": final["public"]["selected"],
        "clean_audit_final": final_clean,
        "audit_union_final": final["audit"]["selected"],
        "selected_sha256": final["selected_sha256"],
        "round_wall_seconds": sum(row["resources"]["round_wall_seconds"] for row in rows),
        "peak_working_set_bytes": max(row["resources"]["peak_working_set_bytes"] for row in rows),
    }
    if task == "A":
        summary["worst_batch_f1_final"] = final_clean.get("worst_batch_f1")
        summary["worst_batch_final"] = final_clean.get("worst_batch")
        summary["min_class_recall_final"] = final_clean.get("min_class_recall")
        summary["class_detail_final"] = final_clean.get("class_detail")
        summary["confusion_matrix_final"] = final_clean.get("confusion_matrix")
    else:
        strata = final_clean.get("strata") or {}
        summary["worst_group"] = (min(strata, key=lambda k: strata[k]["rmse"])
                                  if strata else None)
        summary["worst_group_rmse"] = (strata[summary["worst_group"]]["rmse"]
                                       if summary["worst_group"] else None)
        summary["unit_equal_mean_rmse_final"] = final_clean.get("unit_equal_mean_rmse")
        summary["severe_overestimate_rate_final"] = final_clean.get("severe_overestimate_rate")
        summary["rul_bins_final"] = final_clean.get("rul_bins")
        summary["strata_final"] = strata
        # Round-by-round worst-device trajectory (B) / worst-FD trajectory (C).
        trajectory = {}
        for row in rows:
            for group, values in ((row["audit_clean"]["selected"].get("strata")) or {}).items():
                trajectory.setdefault(group, []).append({"round": row["round"], "rmse": values.get("rmse"),
                                                         "rows": values.get("rows")})
        summary["group_trajectory"] = trajectory
    return summary


def main(args):
    root = args.root
    experiments = {}
    scalars, groups = [], []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / "completed.json").exists():
            continue
        completed, config, rows = load_run(folder)
        label, task = config["experiment"], config["task"]
        # One run folder per (arm label, task): the final E0/E1/E2 matrix has the
        # same arm label for three tasks, so the key must include the task.
        key = f"{label}-{task}"
        experiments[key] = {**summarize(label, task, rows), "run_dir": folder.name}
        scalars.extend(scalar_rows(key, task, rows))
        groups.extend(group_rows(key, task, rows))
    baseline = None
    if args.baseline_root is not None and (args.baseline_root / "summary.json").exists():
        baseline = read_json(args.baseline_root / "summary.json")
    comparisons = {}
    if baseline is not None:
        for key, summary in experiments.items():
            label = summary["label"]
            task = summary["task"]
            arm = args.baseline_arm if args.baseline_arm else (
                "E0" if label.endswith("E0") else "E2" if label.endswith("E2") else "E1")
            reference = baseline.get(f"{task}/{arm}")
            if not reference:
                continue
            primary = KEY[task]
            comparisons[key] = {
                "baseline_arm": arm,
                "public_final_delta": gain(primary, summary["public_final"].get(primary),
                                           reference["public_final"].get(primary)),
                "clean_audit_final_delta": gain(primary, (summary.get("clean_audit_final") or {}).get(primary),
                                                (reference.get("audit_final") or {}).get(primary)),
                "baseline_public_final": reference["public_final"].get(primary),
                "baseline_audit_final": (reference.get("audit_final") or {}).get(primary),
                "baseline_promotion_rounds": reference["promotion_rounds"],
                "baseline_training_rounds": reference["training_rounds"],
                "r25_promotion_rounds": summary["promotion_rounds"],
                "r25_training_rounds": summary["training_rounds"],
            }
    (root / "round-metrics.csv").write_text("", encoding="utf-8") if False else None
    with (root / "round-metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalars[0].keys()) if scalars else ["label"])
        writer.writeheader(); writer.writerows(scalars)
    keys = sorted({key for row in groups for key in row})
    with (root / "group-metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader(); writer.writerows(groups)
    payload = {"schema": "zhixun.r25-summary/1", "scope": "A_SIMULATED",
               "runs": experiments, "paired_comparison": comparisons,
               "terminal_rows_scored": 0}
    (root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({label: {"primary": row["public_final"].get(row["primary"]),
                              "clean": (row.get("clean_audit_final") or {}).get(row["primary"]),
                              "trained": row["rounds_trained"], "promoted": len(row["promotion_rounds"]),
                              "waits": len(row["wait_rounds"])}
                      for label, row in experiments.items()}, indent=2, ensure_ascii=False))
    if comparisons:
        print(json.dumps(comparisons, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--baseline-arm", default=None)
    main(parser.parse_args())
