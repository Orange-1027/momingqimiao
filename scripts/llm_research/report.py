"""Compact human-readable report for a paired run (robust against big payloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: report.py <run-dir> [--calls]")
        return 2
    run = Path(args[0])
    show_calls = "--calls" in args
    summary = load(run / "summary.json")
    print("#", summary.get("run_id"), "dry_run=", summary.get("dry_run"))
    print("ledger:", json.dumps(summary.get("ledger"), ensure_ascii=False))
    print()
    header = ("arm", "cond", "kind", "json", "legal", "train", "best", "meanΔrule", "meanRegret", "tok", "lat")
    print("{:<16} {:<12} {:<10} {:<5} {:<6} {:<5} {:<5} {:<10} {:<10} {:<7} {:<6}".format(*header))
    for arm, row in summary["arms"].items():
        print("{:<16} {:<12} {:<10} {:<5.2f} {:<6.2f} {:<5} {:<5} {:<10} {:<10} {:<7} {:<6}".format(
            arm, row["condition"], row["kind"],
            row["json_valid_rate"] or 0.0, row["action_legal_rate"] or 0.0,
            row["n_train"], row["n_best_choice"],
            str(row["mean_delta_vs_rule"]), str(row["mean_regret_vs_best"]),
            str(row["total_tokens"]), str(row["mean_latency_s"])))
    print()
    for arm, row in summary["arms"].items():
        cells = []
        for item in row["per_state"]:
            decision = item.get("decision")
            if decision is None:
                cells.append("{}:-".format(item["state_id"].split("-")[-1]))
            elif decision == "TRAIN":
                cells.append("{}:{}({})".format(item["state_id"].split("-")[-1],
                                                decision,
                                                str(item.get("preset_id")).split("-")[0]))
            else:
                cells.append("{}:{}".format(item["state_id"].split("-")[-1], decision))
        print("{:<16} {}".format(arm, "  ".join(cells)))
    if show_calls:
        print("\n## call detail")
        for arm in summary["arms"]:
            arm_dir = run / "calls" / arm
            if not arm_dir.is_dir():
                continue
            print("\n==", arm)
            for file in sorted(arm_dir.glob("gas-*.json")):
                row = load(file)
                call = row.get("call") or {}
                validation = call.get("validation") or {}
                text = str(call.get("raw_text") or "").replace("\n", " ")[:180]
                print("  {:<18} {:<6} {:<34} codes={} tok={} lat={} finish={}".format(
                    row["state_id"], str(call.get("decision")),
                    str(call.get("preset_id")), validation.get("codes"),
                    (call.get("usage") or {}).get("total_tokens"),
                    call.get("latency_s"), call.get("finish_reason")))
                if text:
                    print("      raw:", text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
