import json
import sys
from pathlib import Path

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"D:\zhixun-engine\outputs\experiments\llm-harness-ablation\paired-fixed\smoke-b01")
for arm_dir in sorted(x for x in run.iterdir() if x.is_dir()):
    print("=" * 20, arm_dir.name)
    for file in sorted(arm_dir.glob("gas-*.json")):
        row = json.loads(file.read_text(encoding="utf-8"))
        call = row.get("call") or {}
        validation = call.get("validation") or {}
        print(" {state}: {dec} {preset} codes={codes} tok={tok} lat={lat} fallback={fb} raw={raw!r}".format(
            state=row["state_id"],
            dec=call.get("decision"), preset=call.get("preset_id"),
            codes=validation.get("codes"),
            tok=(call.get("usage") or {}).get("total_tokens"),
            lat=call.get("latency_s"),
            fb=call.get("fallback"),
            raw=(call.get("raw_text") or "")[:220]))
