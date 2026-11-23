"""R28-B stage 3: summarize the ten-round paired arms into the decision table.

For every run directory it reads the R27/R28 runner's ``rounds.jsonl`` and
reports the *final selected* checkpoint's frozen 1679-row audit (the exact
``audit_clean.selected`` record the runner computed), the per-round
promotion/WAIT chain, the nested-family decisions (attached / weight / family),
and the resource usage. It then applies the pre-registered R28-B win/safety
rules from ``outputs/experiments/r28-b/PREREGISTRATION.md``.

Writes ``outputs/experiments/r28-b/results/DECISION.json`` and prints a markdown
table that is copied into REPORT.md.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(r"D:\zhixun-engine")
OUT = ROOT / "outputs/experiments/r28-b/results"

# R27 E2-B final audit on the frozen 1679-row union (the protected baseline).
BASELINE = {
    "rmse": 636.5991808182206, "mae": 518.8331854347128,
    "device_equal_mean_rmse": 416.80869225841815,
    "Bearing1_4": 251.7508695901771, "Bearing2_4": 334.6575049696731,
    "Bearing3_4": 664.0177022154041,
    "(0,100]": 275.4942856396578, "(100,200]": 359.9191633345716,
    "severe_overestimate_rate": 0.2537224538415724,
}
WIN = {
    "net_gain_1pct": 0.01 * BASELINE["rmse"],
    "B1_4_max": BASELINE["Bearing1_4"] * 1.05,
    "B2_4_max": BASELINE["Bearing2_4"] * 1.05,
    "bin0_max": BASELINE["(0,100]"],
    "bin1_max": BASELINE["(100,200]"],
    "severe_max": BASELINE["severe_overestimate_rate"],
    "device_equal_max": BASELINE["device_equal_mean_rmse"],
    "B3_4_max": BASELINE["Bearing3_4"] * 1.10,
}


def compact_audit(record):
    return {
        "rows": record.get("rows"),
        "id_sha256": record.get("id_sha256"),
        "rmse": record.get("rmse"), "mae": record.get("mae"),
        "device_equal_mean_rmse": record.get("device_equal_mean_rmse"),
        "severe_overestimate_rate": record.get("severe_overestimate_rate"),
        "rmse_relative": (record.get("rmse") / BASELINE["rmse"] - 1.0
                          if record.get("rmse") else None),
        "strata": {name: {"rows": row.get("rows"), "rmse": row.get("rmse"),
                          "mae": row.get("mae"),
                          "severe_overestimate_rate": row.get("severe_overestimate_rate")}
                   for name, row in (record.get("strata") or {}).items()},
        "rul_bins": {name: {"rows": row.get("rows"), "rmse": row.get("rmse"),
                            "mae": row.get("mae")}
                     for name, row in (record.get("rul_bins") or {}).items()},
    }


def safety(audit):
    strata = audit["strata"]
    bins = audit["rul_bins"]
    checks = {
        "net_gain_1pct": audit["rmse"] <= BASELINE["rmse"] - WIN["net_gain_1pct"],
        "B1_4_within_5pct": strata.get("Bearing1_4", {}).get("rmse", 1e9) <= WIN["B1_4_max"],
        "B2_4_within_5pct": strata.get("Bearing2_4", {}).get("rmse", 1e9) <= WIN["B2_4_max"],
        "bin0_not_worse": bins.get("(0,100]", {}).get("rmse", 1e9) <= WIN["bin0_max"],
        "bin1_not_worse": bins.get("(100,200]", {}).get("rmse", 1e9) <= WIN["bin1_max"],
        "severe_not_worse": audit["severe_overestimate_rate"] <= WIN["severe_max"],
        "device_equal_not_worse": audit["device_equal_mean_rmse"] <= WIN["device_equal_max"],
        "B3_4_within_10pct": strata.get("Bearing3_4", {}).get("rmse", 1e9) <= WIN["B3_4_max"],
    }
    return {"checks": checks,
            "protection_ok": all(checks[key] for key in (
                "B1_4_within_5pct", "B2_4_within_5pct", "bin0_not_worse",
                "bin1_not_worse", "severe_not_worse", "device_equal_not_worse",
                "B3_4_within_10pct")),
            "win": bool(checks["net_gain_1pct"] and all(
                checks[key] for key in ("B1_4_within_5pct", "B2_4_within_5pct",
                                        "bin0_not_worse", "bin1_not_worse",
                                        "severe_not_worse", "device_equal_not_worse",
                                        "B3_4_within_10pct")))}


def summarize_run(directory):
    directory = Path(directory)
    completed = json.loads((directory / "completed.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in
               (directory / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    last = records[-1]
    selected = (last.get("audit_clean") or {}).get("selected") or {}
    promotions = []
    family_rounds = []
    for record in records:
        decision = record.get("decision") or {}
        experiment = decision.get("experiment") or {}
        r27 = decision.get("r27") or {}
        selected_id = (((decision.get("lineage") or {}).get("selected") or {})
                       .get("selected_artifact_id"))
        audit_selected = (record.get("audit_clean") or {}).get("selected") or {}
        promotions.append({
            "round": record["round"],
            "training": experiment.get("training_action"),
            "selection": experiment.get("selection_action"),
            "selected_artifact": selected_id,
            "audit_selected_rmse": audit_selected.get("rmse"),
        })
        if r27:
            family_rounds.append({
                "round": record["round"], "enabled": r27.get("enabled"),
                "attached": r27.get("attached"), "weight": r27.get("weight"),
                "family": r27.get("family"), "reason": r27.get("reason"),
                "plan_reason": (r27.get("plan") or {}).get("reason")})
    audit = compact_audit(selected)
    resources = last.get("resources") or {}
    return {
        "label": completed.get("policy") and directory.name,
        "directory": str(directory),
        "frozen_config": json.loads((directory / "frozen-config.json").read_text(encoding="utf-8")),
        "completed": completed,
        "final_round": last["round"],
        "final_selected_artifact": promotions[-1]["selected_artifact"],
        "final_audit": audit,
        "safety": safety(audit),
        "promotions": promotions,
        "family_rounds": family_rounds,
        "resources": {"wall_seconds": completed.get("wall_seconds"),
                      "cpu_seconds": completed.get("cpu_seconds"),
                      "last_round_rss_bytes": resources.get("rss_bytes"),
                      "last_round_peak_wset_bytes": resources.get("peak_working_set_bytes")},
    }


def escape(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "%.2f" % value
    return str(value)


def markdown_table(results):
    header = ("| arm | final ballot | union RMSE | rel | dev-equal | B1_4 | B2_4 | B3_4 | "
              "(0,100] | (100,200] | (1000,inf] | severe | protection | win |")
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for result in results:
        audit = result["final_audit"]
        strata = audit["strata"]
        bins = audit["rul_bins"]
        lines.append("| %s | R%d %s | %.2f | %+.2f%% | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.4f | %s | %s |" % (
            result["label"], result["final_round"],
            result["final_selected_artifact"] or "-",
            audit["rmse"], 100 * audit["rmse_relative"],
            audit["device_equal_mean_rmse"],
            strata.get("Bearing1_4", {}).get("rmse", float("nan")),
            strata.get("Bearing2_4", {}).get("rmse", float("nan")),
            strata.get("Bearing3_4", {}).get("rmse", float("nan")),
            bins.get("(0,100]", {}).get("rmse", float("nan")),
            bins.get("(100,200]", {}).get("rmse", float("nan")),
            bins.get("(1000,inf]", {}).get("rmse", float("nan")),
            audit["severe_overestimate_rate"],
            "PASS" if result["safety"]["protection_ok"] else "FAIL",
            "WIN" if result["safety"]["win"] else "no"))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run directory names under outputs/experiments/r28-b")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.runs:
        directory = ROOT / "outputs/experiments/r28-b" / name
        result = summarize_run(directory)
        result["label"] = name
        results.append(result)
        audit = result["final_audit"]
        print("[summarize] %-10s R%d rmse %.2f (%+.2f%%) protection=%s win=%s "
              "family_rounds=%s wall=%.1fs" % (
                  name, result["final_round"], audit["rmse"],
                  100 * audit["rmse_relative"],
                  result["safety"]["protection_ok"], result["safety"]["win"],
                  [(row["round"], row["attached"], row["weight"]) for row in result["family_rounds"]],
                  result["resources"]["wall_seconds"] or -1), flush=True)
    payload = {"baseline": BASELINE, "win_rules": {key: float(value) if isinstance(value, float)
                                                  else value for key, value in WIN.items()},
               "runs": results,
               "markdown_table": markdown_table(results)}
    (OUT / "DECISION.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    (OUT / "DECISION.md").write_text("# R28-B paired-arm decision table\n\n" +
                                     payload["markdown_table"] + "\n", encoding="utf-8")
    print("\n" + payload["markdown_table"], flush=True)
    print("[summarize] wrote %s" % (OUT / "DECISION.json"), flush=True)


if __name__ == "__main__":
    main()
