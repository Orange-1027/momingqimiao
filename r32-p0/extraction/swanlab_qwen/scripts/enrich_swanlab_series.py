"""Re-fetch SwanLab run metric key lists (series) and store them in the raw exports.

Read-only API. Fixes the first-pass series_keys (which were the response envelope keys).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from swanlab import Api

OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen\raw")
FILES = {
    "zhixun-momingqimiao-2026/zhixun-engine-pre": OUT / "swanlab_raw_zhixun-engine-pre.json",
    "zhixun-momingqimiao-2026/zhixun-engine": OUT / "swanlab_raw_zhixun-engine.json",
}


def main() -> None:
    api = Api()
    for proj, f in FILES.items():
        data = json.loads(f.read_text(encoding="utf-8"))
        exps = list(api.runs_get(proj, page=1, size=100, all=True))
        by_name = {}
        for e in exps:
            try:
                sj = e.series().json()
                by_name[e.name] = sorted((sj or {}).get("keys") or [])
            except Exception as exc:  # noqa: BLE001
                print(f"series fail {e.name}: {exc!r}", flush=True)
                by_name[e.name] = None
            time.sleep(0.2)
        for r in data["runs"]:
            keys = by_name.get(r.get("name"))
            if keys is not None:
                r["series_metric_keys"] = keys
        f.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        nkeys = [len(r.get("series_metric_keys") or []) for r in data["runs"]]
        print(f"{proj}: runs={len(data['runs'])} series keys non-empty={sum(1 for x in nkeys if x)}", flush=True)


if __name__ == "__main__":
    main()
