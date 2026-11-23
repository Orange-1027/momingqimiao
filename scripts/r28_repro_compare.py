"""R28-A verification: compare R27 frozen records with R28 reproduction runs.

Pure record comparison: no training, no data loading, no writes outside the
reproduction report directory.  It answers four questions per arm:

1. do the recorded provenance hashes match (runner/replay/config/strategy/risk/
   train/protocol/initial checkpoint)?
2. are the per-round decisions (training_action / selection_action /
   effective_arm / selected sha256) identical?
3. are the per-round public/clean-audit metric numbers identical?
4. after ``scripts/summarize_r25_benchmark.py``, are the final metrics identical
   to ``r27-final-20261123/summary.json``?

Usage:
    python scripts/r28_repro_compare.py \
        --r27-root outputs/experiments/r27-final-20261123 \
        --repro-root outputs/experiments/r28-repro \
        --pairs E1-A=E1-A,E1-B=E1-B,E2-B=E2-B,E1-C=E1-C \
        --json outputs/experiments/r28-repro/repro-comparison.json
"""
import argparse
import json
import math
from pathlib import Path

PROVENANCE_FIELDS = (
    "protocol_sha256", "initial_checkpoint_sha256", "config_sha256",
    "runner_sha256", "replay_sha256", "harness_sha256", "strategy_sha256",
    "risk_sha256", "train_sha256", "python", "numpy", "git_head",
)
ARM_FIELDS = ("experiment", "task", "policy", "injected_arm", "guard",
              "r27_mode", "r27_family", "seed", "rounds", "scope")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_rows(folder):
    return [json.loads(line) for line in
            (Path(folder) / "rounds.jsonl").read_bytes().splitlines() if line.strip()]


def decision_fingerprint(row):
    decision = row.get("decision") or {}
    experiment = decision.get("experiment") or {}
    r27 = decision.get("r27_decision") or decision.get("r27") or {}
    plan = r27.get("plan") or {}
    selection = r27.get("selection") or {}
    return {
        "training_action": experiment.get("training_action"),
        "selection_action": experiment.get("selection_action"),
        "effective_arm": row.get("effective_arm"),
        "selected_sha256": row.get("selected_sha256"),
        "candidate_guard_reason": decision.get("candidate_guard_reason"),
        "reason": decision.get("reason"),
        "r27_plan": {key: plan.get(key) for key in
                     ("enabled", "family", "reason", "switch", "r27_mode",
                      "r27_mode_source", "r27_family", "r27_family_source")},
        "r27_attached": r27.get("attached"),
        "r27_weight": r27.get("weight"),
        "r27_blend_reason": r27.get("reason"),
        "r27_selected_weight": selection.get("selected_weight"),
    }


def numeric_leaves(obj, prefix=""):
    """Yield (path, float) for finite numbers; used for exact metric comparison."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from numeric_leaves(value, "%s.%s" % (prefix, key) if prefix else str(key))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from numeric_leaves(value, "%s[%d]" % (prefix, index))
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)) and math.isfinite(obj):
        yield prefix, float(obj)


def round_metric_diff(r27_row, repro_row, tolerance=0.0):
    diffs = []
    for role in ("public", "audit", "audit_clean"):
        old = numeric_leaves(r27_row.get(role) or {}, role)
        new = dict(numeric_leaves(repro_row.get(role) or {}, role))
        for path, value in old:
            other = new.get(path)
            if other is None:
                diffs.append({"path": path, "r27": value, "repro": None})
            elif abs(other - value) > tolerance:
                diffs.append({"path": path, "r27": value, "repro": other})
    old = dict(numeric_leaves(r27_row.get("deltas") or {}, "deltas"))
    new = dict(numeric_leaves(repro_row.get("deltas") or {}, "deltas"))
    for path, value in old.items():
        other = new.get(path)
        if other is None or abs(other - value) > tolerance:
            diffs.append({"path": path, "r27": value, "repro": other})
    return diffs


def compare_arm(r27_folder, repro_folder, tolerance=0.0):
    r27_completed = read_json(Path(r27_folder) / "completed.json")
    repro_completed = read_json(Path(repro_folder) / "completed.json")
    r27_config = read_json(Path(r27_folder) / "frozen-config.json")
    repro_config = read_json(Path(repro_folder) / "frozen-config.json")
    r27_rows = read_rows(r27_folder)
    repro_rows = read_rows(repro_folder)
    report = {
        "r27_dir": str(r27_folder), "repro_dir": str(repro_folder),
        "selected_sha256": {
            "r27": r27_completed.get("selected_sha256"),
            "repro": repro_completed.get("selected_sha256"),
            "equal": r27_completed.get("selected_sha256") == repro_completed.get("selected_sha256"),
        },
        "provenance": {},
        "arm_fields": {},
        "rounds": [],
        "metric_diffs": [],
        "all_equal": True,
    }
    for field in ARM_FIELDS:
        old, new = r27_config.get(field), repro_config.get(field)
        if field in r27_config or field in repro_config:
            report["arm_fields"][field] = {"r27": old, "repro": new, "equal": old == new}
    for field in PROVENANCE_FIELDS:
        old, new = r27_config.get(field), repro_config.get(field)
        if field in r27_config or field in repro_config:
            report["provenance"][field] = {"r27": old, "repro": new, "equal": old == new}
    if len(r27_rows) != len(repro_rows):
        report["rounds"].append({"issue": "round count differs",
                                 "r27": len(r27_rows), "repro": len(repro_rows)})
    for old, new in zip(r27_rows, repro_rows):
        if old.get("round") != new.get("round"):
            report["rounds"].append({"issue": "round numbering differs",
                                     "r27": old.get("round"), "repro": new.get("round")})
            continue
        old_fp, new_fp = decision_fingerprint(old), decision_fingerprint(new)
        diffs = {key: {"r27": old_fp[key], "repro": new_fp[key]}
                 for key in old_fp if old_fp[key] != new_fp[key]}
        metric_diffs = round_metric_diff(old, new, tolerance)
        report["rounds"].append({
            "round": old.get("round"),
            "decisions_equal": not any(key in diffs for key in
                                       ("training_action", "selection_action",
                                        "effective_arm", "selected_sha256")),
            "r27_decision": {key: old_fp[key] for key in
                             ("training_action", "selection_action", "effective_arm",
                              "selected_sha256")},
            "repro_decision": {key: new_fp[key] for key in
                               ("training_action", "selection_action", "effective_arm",
                                "selected_sha256")},
            "decision_diffs": diffs,
            "metric_diff_count": len(metric_diffs),
            "metric_diffs": metric_diffs,
        })
        report["metric_diffs"].extend(
            {"round": old.get("round"), **diff} for diff in metric_diffs)
    for section in ("provenance", "arm_fields"):
        for field, values in report[section].items():
            if not values["equal"]:
                report["all_equal"] = False
    for round_report in report["rounds"]:
        if round_report.get("issue") or not round_report.get("decisions_equal", True):
            report["all_equal"] = False
    if report["metric_diffs"]:
        report["all_equal"] = False
    if not report["selected_sha256"]["equal"]:
        report["all_equal"] = False
    return report


def deep_diff(old, new, prefix=""):
    diffs = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            path = "%s.%s" % (prefix, key) if prefix else key
            if key not in old:
                diffs.append({"path": path, "r27": "<missing>", "repro": new[key]})
            elif key not in new:
                diffs.append({"path": path, "r27": old[key], "repro": "<missing>"})
            else:
                diffs.extend(deep_diff(old[key], new[key], path))
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            diffs.append({"path": prefix, "r27": "len %d" % len(old),
                          "repro": "len %d" % len(new)})
        else:
            for index, (left, right) in enumerate(zip(old, new)):
                diffs.extend(deep_diff(left, right, "%s[%d]" % (prefix, index)))
    elif isinstance(old, float) or isinstance(new, float):
        if old != new:
            diffs.append({"path": prefix, "r27": old, "repro": new})
    elif old != new:
        diffs.append({"path": prefix, "r27": old, "repro": new})
    return diffs


def compare_summary(r27_root, repro_root, pairs):
    r27_summary = read_json(Path(r27_root) / "summary.json")
    repro_summary = read_json(Path(repro_root) / "summary.json")
    report = {"runs": {}, "all_equal": True}
    volatile = {"round_wall_seconds", "peak_working_set_bytes", "run_dir"}
    for repro_arm, r27_arm in pairs:
        old = r27_summary["runs"].get(r27_arm)
        new = repro_summary["runs"].get(repro_arm)
        if old is None or new is None:
            report["runs"][repro_arm] = {"issue": "missing run record",
                                         "r27_present": old is not None,
                                         "repro_present": new is not None}
            report["all_equal"] = False
            continue
        old_filtered = {key: value for key, value in old.items() if key not in volatile}
        new_filtered = {key: value for key, value in new.items() if key not in volatile}
        diffs = deep_diff(old_filtered, new_filtered)
        report["runs"][repro_arm] = {
            "r27_source_arm": r27_arm,
            "primary": old.get("primary"),
            "r27_public_final": old.get("public_final"),
            "repro_public_final": new.get("public_final"),
            "diff_count": len(diffs),
            "diffs": diffs,
        }
        if diffs:
            report["all_equal"] = False
    return report


def main(args):
    pairs = []
    for item in args.pairs.split(","):
        repro_arm, r27_arm = item.split("=", 1)
        pairs.append((repro_arm, r27_arm))
    report = {"schema": "zhixun.r28-repro-comparison/1",
              "r27_root": str(args.r27_root), "repro_root": str(args.repro_root),
              "tolerance": args.tolerance, "arms": {}, "selected_sha_equal": True}
    for repro_arm, r27_arm in pairs:
        result = compare_arm(Path(args.r27_root) / r27_arm,
                             Path(args.repro_root) / repro_arm,
                             tolerance=args.tolerance)
        result["r27_arm"] = r27_arm
        report["arms"][repro_arm] = result
        if not result["selected_sha256"]["equal"]:
            report["selected_sha_equal"] = False
    if (Path(args.repro_root) / "summary.json").exists():
        summary_pairs = [(repro_arm, r27_arm) for repro_arm, r27_arm in pairs]
        report["summary"] = compare_summary(args.r27_root, args.repro_root, summary_pairs)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    for repro_arm, result in report["arms"].items():
        rounds = result["rounds"]
        same_rounds = sum(1 for row in rounds if row.get("decisions_equal"))
        print("%-20s selected_sha=%s  decision_rounds_equal=%d/%d  metric_diffs=%d"
              % (repro_arm, "MATCH" if result["selected_sha256"]["equal"] else "DIFF",
                 same_rounds, len(rounds), len(result["metric_diffs"])))
        provenance_diffs = [field for field, values in result["provenance"].items()
                            if not values["equal"]]
        arm_diffs = [field for field, values in result["arm_fields"].items()
                     if not values["equal"]]
        if provenance_diffs:
            print("    provenance differs: %s" % ", ".join(provenance_diffs))
        if arm_diffs:
            print("    arm fields differ: %s" % ", ".join(arm_diffs))
        for row in rounds:
            if row.get("issue"):
                print("    round issue: %s" % row)
            elif not row.get("decisions_equal") or row.get("metric_diff_count"):
                print("    R%d decision=%s metric_diffs=%d" %
                      (row["round"], row["repro_decision"], row["metric_diff_count"]))
    if "summary" in report:
        print("summary all_equal=%s" % report["summary"]["all_equal"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r27-root", required=True, type=Path)
    parser.add_argument("--repro-root", required=True, type=Path)
    parser.add_argument("--pairs", required=True,
                        help="comma list repro_arm=r27_arm")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=0.0)
    main(parser.parse_args())
