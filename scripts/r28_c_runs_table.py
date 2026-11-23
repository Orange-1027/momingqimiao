"""R28-C stage 3: reconcile C run directories into the paired decision table.

No training and no data loading: only the machine-written run records
(``rounds.jsonl`` / ``completed.json`` / ``frozen-config.json``) are read, so the
numbers are exactly what the runner scored.

Usage
-----
    python scripts/r28_c_runs_table.py --runs E1=outputs/.../E1 C-E1h=... \
        --baseline outputs/experiments/r27-final-20261123/E1-C \
        --output outputs/experiments/r28-c/rounds/decision-table.json

The final audit row is the R10 clean-audit score of the round's ``selected``
artifact (the deployable predictor, including any attached aux family), which is
the number the R27/R26 reports quote.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts")]

BASELINE_RMSE = 50.9700  # R27 E1-C selected clean audit, R10, 28752 rows
BASELINE_NASA = 3785660200.5594893
SAFETY = {"max_rmse_gain_required": 0.01, "fd_relative_slack": 0.05}


def read_json(path):
    return json.loads(Path(path).read_bytes())


def load_run(folder):
    folder = Path(folder)
    completed = read_json(folder / "completed.json")
    config = read_json(folder / "frozen-config.json")
    rows = [json.loads(line) for line in
            (folder / "rounds.jsonl").read_bytes().splitlines() if line.strip()]
    assert completed["rounds"] == 10 and [row["round"] for row in rows] == list(range(1, 11))
    return completed, config, rows


def aux_record(row):
    record = row["decision"].get("r27") or {}
    return {"attached": bool(record.get("attached")),
            "weight": record.get("weight"),
            "family": record.get("family"),
            "reason": record.get("reason"),
            "plan_reason": (record.get("plan") or {}).get("reason"),
            "mode": (record.get("plan") or {}).get("r27_mode")}


def summarize(label, task, folder):
    completed, config, rows = load_run(folder)
    final = rows[-1]
    clean = final["audit_clean"]["selected"]
    round_rows = []
    for row in rows:
        decision = row["decision"]
        experiment = decision["experiment"]
        clean_selected = row["audit_clean"]["selected"]
        candidate = row["audit_clean"].get("candidate") or {}
        round_rows.append({
            "round": row["round"],
            "training_action": experiment["training_action"],
            "selection_action": experiment["selection_action"],
            "guard_reason": decision.get("candidate_guard_reason") or decision.get("reason"),
            "aux": aux_record(row),
            "clean_selected_rmse": clean_selected.get("rmse"),
            "clean_candidate_rmse": candidate.get("rmse"),
            "clean_selected_nasa": clean_selected.get("nasa_score"),
            "clean_selected_severe": clean_selected.get("severe_overestimate_rate"),
            "public_selected_rmse": row["public"]["selected"].get("rmse"),
            "selected_sha256": row["selected_sha256"],
            "round_wall_seconds": row["resources"]["round_wall_seconds"],
        })
    summary = {
        "label": label,
        "task": task,
        "run_dir": str(folder),
        "selected_sha256": completed["selected_sha256"],
        "final_clean_audit": clean,
        "final_strata": clean.get("strata"),
        "final_rul_bins": clean.get("rul_bins"),
        "final_rows": clean.get("rows"),
        "promotion_rounds": [row["round"] for row in rows
                             if row["decision"]["experiment"]["selection_action"] == "PROMOTE"],
        "wait_rounds": [row["round"] for row in rows
                        if row["decision"]["experiment"]["training_action"] == "WAIT"],
        "aux_attached_rounds": [item["round"] for item in round_rows if item["aux"]["attached"]],
        "aux_weights": {str(item["round"]): item["aux"]["weight"] for item in round_rows},
        "rounds": round_rows,
        "resources": {
            "wall_seconds": completed.get("wall_seconds"),
            "cpu_seconds": completed.get("cpu_seconds"),
            "peak_working_set_bytes": max(row["resources"]["peak_working_set_bytes"] for row in rows),
        },
        "r27": {key: config.get(key) for key in
                ("r27_mode", "r27_family", "r27_start_round", "r27_params", "r27_blend_space")},
    }
    return summary


def compare(summary, baseline):
    clean = summary["final_clean_audit"]
    rmse = clean["rmse"]
    gain = (BASELINE_RMSE - rmse) / BASELINE_RMSE
    nasa = clean.get("nasa_score")
    severe = clean.get("severe_overestimate_rate")
    mae = clean.get("mae")
    per_fd = {}
    baseline_strata = (baseline or {}).get("final_strata") or {}
    for name, values in (summary.get("final_strata") or {}).items():
        before = (baseline_strata.get(name) or {}).get("rmse")
        after = values.get("rmse")
        per_fd[name] = {"rows": values.get("rows"), "rmse": after, "baseline_rmse": before,
                        "relative_delta": ((after - before) / before)
                        if before and after is not None else None}
    fd_ok = all(item["relative_delta"] is None or item["relative_delta"] <= SAFETY["fd_relative_slack"]
                for item in per_fd.values())
    checks = {
        "rmse_gain_pct": gain * 100,
        "rmse_gain_ge_1pct": gain >= SAFETY["max_rmse_gain_required"],
        "nasa_not_worse": (nasa is not None and nasa <= BASELINE_NASA),
        "severe_not_worse": (severe is not None
                             and severe <= (baseline or {}).get("final_clean_audit", {}).get(
                                 "severe_overestimate_rate", 1.0)),
        "mae_not_worse": (mae is not None
                          and mae <= (baseline or {}).get("final_clean_audit", {}).get("mae", float("inf"))),
        "per_fd_no_regression_beyond_5pct": fd_ok,
    }
    checks["passed"] = bool(checks["rmse_gain_ge_1pct"] and checks["nasa_not_worse"]
                            and checks["severe_not_worse"] and checks["mae_not_worse"]
                            and checks["per_fd_no_regression_beyond_5pct"])
    return {"vs_baseline": {"baseline_rmse": BASELINE_RMSE, "baseline_nasa": BASELINE_NASA},
            "per_fd": per_fd, "checks": checks}


def matrix(rows):
    header = ("| run | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | final RMSE | Δ% | NASA |"
              " severe | MAE | per-FD (FD001/2/3/4) |")
    lines = ["|" + "---|" * 18]
    lines = ["| run | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | final RMSE | Δ% | NASA | severe | MAE | per-FD FD001/2/3/4 |"]
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        cells = []
        for item in row["rounds"]:
            mark = item["selection_action"][0]
            aux = item["aux"]["weight"]
            cells.append(f"{mark}{'' if aux in (None, 0) else '/%.2f' % aux}")
        clean = row["final_clean_audit"]
        per_fd = " / ".join("%.2f" % (row["final_strata"].get(name) or {}).get("rmse", float("nan"))
                            for name in ("FD001", "FD002", "FD003", "FD004"))
        delta = (row.get("comparison", {}).get("checks", {}).get("rmse_gain_pct"))
        lines.append("| %s | %s | %.4f | %s | %.3e | %.4f | %.2f | %s |" % (
            row["label"], " | ".join(cells), clean["rmse"],
            ("%.2f" % -delta) if delta is not None else "-",
            clean.get("nasa_score") or 0, clean.get("severe_overestimate_rate") or 0,
            clean.get("mae") or 0, per_fd))
    return "\n".join(lines)


def main(args):
    runs = []
    baseline = None
    if args.baseline:
        baseline = summarize("R27-E1-C", "C", args.baseline)
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit("--runs entries must be label=directory: %s" % spec)
        label, folder = spec.split("=", 1)
        runs.append(summarize(label, "C", folder))
    for row in runs:
        row["comparison"] = compare(row, baseline)
    payload = {"schema": "zhixun.r28-c-decision-table/1", "scope": "A_SIMULATED",
               "task": "C", "baseline": baseline, "runs": runs,
               "safety_rule": SAFETY, "terminal_rows_scored": 0}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                          allow_nan=False), encoding="utf-8")
    print(matrix(runs))
    print()
    for row in runs:
        print(json.dumps({"label": row["label"], "final_rmse": row["final_clean_audit"]["rmse"],
                          "promotions": row["promotion_rounds"],
                          "aux_attached": row["aux_attached_rounds"],
                          "checks": row["comparison"]["checks"]}, ensure_ascii=False))
    if baseline:
        print(json.dumps({"baseline": {"rmse": baseline["final_clean_audit"]["rmse"],
                                       "nasa": baseline["final_clean_audit"].get("nasa_score"),
                                       "mae": baseline["final_clean_audit"].get("mae"),
                                       "severe": baseline["final_clean_audit"].get("severe_overestimate_rate")}},
                         ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    main(parser.parse_args())
