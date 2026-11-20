"""Print a compact view of a paired run (payload sizes, rule decisions)."""

import json
from pathlib import Path
import sys

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"D:\zhixun-engine\outputs\experiments\llm-harness-ablation\paired-fixed\preflight")

summary_file = run_dir / "summary.json"
if summary_file.exists():
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    print("arms:", list(summary.get("arms", {})))
    print("ledger:", json.dumps(summary.get("ledger"), ensure_ascii=False))
    for arm, row in summary.get("arms", {}).items():
        print("\n==", arm, row.get("condition"), row.get("kind"))
        for item in row.get("per_state") or []:
            print("  {state:16s} {decision:6s} {preset:34s} E2={e2} d={d} best={best} undec={u}".format(
                state=item.get("state_id"), decision=str(item.get("decision")),
                preset=str(item.get("preset_id")), e2=item.get("E2_mean_macro_f1"),
                d=item.get("delta_vs_rule"), best=item.get("best_action"),
                u=item.get("undecidable")))
else:
    for arm_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        rows_file = arm_dir / "_rows.json"
        if not rows_file.exists():
            continue
        rows = json.loads(rows_file.read_text(encoding="utf-8"))
        print("\n==", arm_dir.name)
        for row in rows:
            print("  {state:16s} tok~{tok:<5} {decision:6s} {preset:34s} E2={e2} d={d} best={best}".format(
                state=row.get("state_id"), tok=row.get("payload_token_estimate"),
                decision=str(row.get("decision")), preset=str(row.get("preset_id")),
                e2=(row.get("score") or {}).get("E2_mean_macro_f1"),
                d=(row.get("score") or {}).get("delta_vs_rule"),
                best=(row.get("score") or {}).get("best_action")))
