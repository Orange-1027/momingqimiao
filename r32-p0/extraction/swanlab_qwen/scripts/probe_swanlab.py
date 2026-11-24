"""Probe SwanLab read-only API: project run counts + one run structure. NO writes to cloud."""
import json
import sys
import time

from swanlab import Api


def main() -> None:
    api = Api()
    projects = [
        "zhixun-momingqimiao-2026/zhixun-engine-pre",
        "zhixun-momingqimiao-2026/zhixun-engine",
    ]
    out = {}
    for proj in projects:
        info = {"project": proj}
        try:
            t0 = time.time()
            runs = api.runs_get(proj, page=1, size=100, all=True)
            info["count"] = len(runs)
            info["elapsed_s"] = round(time.time() - t0, 2)
            sample = {}
            if runs:
                r = runs[0]
                sample["run_id"] = r.run_id
                sample["name"] = r.name
                j = r.json()
                sample["json_keys"] = sorted(j.keys())
                sample["json"] = j
            info["sample"] = sample
        except Exception as e:  # noqa: BLE001
            info["error"] = repr(e)
        out[proj] = info
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str)[:20000])


if __name__ == "__main__":
    sys.exit(main())
