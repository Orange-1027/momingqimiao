"""Merge one or more paired-run directories into a single auditable summary.

Useful when a long real-call run is interrupted: every completed arm already has
`calls/<arm>/_rows.json`, so no real call is wasted and no result is invented.

Usage: & $PY .\\scripts\\llm_research\\merge_runs.py <out-dir> <run1> [run2 ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_core import aggregate, write_json  # noqa: E402

ARM_ORDER = ["r_ref_r11", "r0_numeric", "r4_text", "r0h1_numeric", "r0h2_numeric",
             "r0h3_numeric", "q27_h0", "q27_h0_compact", "q27_h1", "q27_h2",
             "q27_h3", "q4_h0", "q4_h1", "q4_h2", "q4_h3", "q27sft_h0",
             "d0_deepseek", "q5b"]

HEADER = ("arm", "cond", "kind", "json", "legal", "prov", "train", "best",
          "meanΔrule", "meanRegret", "tok", "lat")


def summarise_arm(arm: str, rows):
    payload = aggregate(rows)
    payload["arm"] = arm
    payload["condition"] = rows[0].get("condition")
    payload["kind"] = rows[0].get("kind")
    payload["model_id"] = (rows[0].get("call") or {}).get("model_id")
    payload["fallback_reasons"] = sorted({str(row.get("fallback_reason"))
                                          for row in rows if row.get("fallback")})
    per_state = []
    for row in rows:
        score = row.get("score") or {}
        per_state.append({
            "state_id": row["state_id"],
            "decision": row.get("decision"),
            "preset_id": row.get("preset_id"),
            "action_key": score.get("action_key"),
            "E2_mean_macro_f1": score.get("E2_mean_macro_f1"),
            "delta_vs_rule": score.get("delta_vs_rule"),
            "regret_vs_best": score.get("regret_vs_best"),
            "best_action": score.get("best_action"),
            "undecidable": score.get("no_counterfactual_evidence"),
            "fallback": row.get("fallback"),
            "fallback_reason": row.get("fallback_reason"),
            "latency_s": row.get("latency_s"),
            "tokens": (row.get("usage") or {}).get("total_tokens"),
            "raw_text": (row.get("call") or {}).get("raw_text"),
        })
    payload["per_state"] = per_state
    return payload


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print(__doc__)
        return 2
    out = Path(args[0])
    runs = [Path(item) for item in args[1:]]
    arms = {}
    sources = []
    for run in runs:
        calls = run / "calls"
        if not calls.is_dir():
            continue
        sources.append(str(run))
        for arm_dir in sorted(calls.iterdir()):
            rows_file = arm_dir / "_rows.json"
            if not rows_file.is_file():
                continue
            rows = json.loads(rows_file.read_text(encoding="utf-8"))
            if not rows:
                continue
            arms[arm_dir.name] = summarise_arm(arm_dir.name, rows)
    ordered = [arm for arm in ARM_ORDER if arm in arms] + \
        [arm for arm in arms if arm not in ARM_ORDER]
    ledger = {"logical_calls": sum(row["n_model_calls"] for row in arms.values()),
              "network_calls": sum(row["n_called"] for row in arms.values()),
              "prompt_tokens": sum(row["total_tokens"] for row in arms.values()),
              "total_tokens": sum(row["total_tokens"] for row in arms.values()),
              "by_arm": {arm: arms[arm]["n_model_calls"] for arm in ordered}}
    summary = {"run_id": "merged", "generated_at": __import__("datetime")
               .datetime.now(__import__("datetime").timezone.utc)
               .strftime("%Y-%m-%dT%H:%M:%SZ"),
               "sources": sources, "arms": {arm: arms[arm] for arm in ordered},
               "ledger": ledger,
               "evidence_class": ("A_SIMULATED / DEV_REPLAY frozen decision states; "
                                  "SYNTHETIC_ONLY model inputs"),
               "method_notes": [
                   "all arms receive the identical payload per condition",
                   "invalid or failed model output falls back to the numeric rule",
                   "outcomes are executed R12 single-point counterfactuals",
                   "H3 new recipes have no counterfactual and are marked undecidable"]}
    write_json(out / "summary.json", summary)
    lines = ["# Merged paired matrix", "",
             "sources: " + ", ".join(sources), "",
             "| " + " | ".join(HEADER) + " |",
             "|" + "---|" * len(HEADER)]
    for arm in ordered:
        row = arms[arm]
        lines.append("| {} | {} | {} | {:.2f} | {:.2f} | {} | {} | {} | {} | {} | {} | {} |".format(
            arm, row["condition"], row["kind"], row["json_valid_rate"] or 0.0,
            row["action_legal_rate"] or 0.0, row.get("provider_success_rate"),
            row["n_train"], row["n_best_choice"],
            row["mean_delta_vs_rule"], row["mean_regret_vs_best"],
            row["total_tokens"], row["mean_latency_s"]))
    lines.append("\n## per-state")
    for arm in ordered:
        row = arms[arm]
        cells = []
        for item in row["per_state"]:
            decision = item.get("decision") or "-"
            if decision == "TRAIN":
                decision += ":" + str(item.get("preset_id")).split("-")[0]
            cells.append("{}:{}".format(item["state_id"].split("-")[-1], decision))
        lines.append("- **{}**: {}".format(arm, ", ".join(cells)))
    lines.append("\n## fallback reasons")
    for arm in ordered:
        if arms[arm]["fallback_reasons"]:
            lines.append("- **{}**: {}".format(arm, arms[arm]["fallback_reasons"]))
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
