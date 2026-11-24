"""Read-only export of all SwanLab runs for the two zhixun projects.

Writes raw JSON to extraction/swanlab_qwen/raw/. Never creates/writes runs or labels.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

from swanlab import Api

OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen\raw")
PROJECTS = [
    "zhixun-momingqimiao-2026/zhixun-engine-pre",
    "zhixun-momingqimiao-2026/zhixun-engine",
]


def retry(fn, *a, tries: int = 4, base_sleep: float = 1.5, label: str = "", **kw):
    last = None
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  retry {i + 1}/{tries} {label}: {e!r}", flush=True)
            time.sleep(base_sleep * (2 ** i))
    raise last  # type: ignore[misc]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    api = Api()
    meta = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "projects": {}}
    for proj in PROJECTS:
        slug = proj.split("/")[-1]
        t0 = time.time()
        print(f"[project] {proj}", flush=True)
        runs_obj = retry(api.runs_get, proj, page=1, size=100, all=True, label=f"runs_get {proj}")
        exps = list(runs_obj)
        print(f"  n_runs={len(exps)} elapsed={time.time() - t0:.1f}s", flush=True)
        rows = []
        for idx, exp in enumerate(exps):
            row: dict = {"index": idx}
            try:
                row["run_id"] = exp.run_id
            except Exception as e:  # noqa: BLE001
                row["run_id"] = None
                row["run_id_error"] = repr(e)
            for field in ("name", "state", "created_at", "finished_at", "url", "description",
                          "group", "job_type", "type", "labels"):
                try:
                    v = getattr(exp, field)
                    row[field] = v
                except Exception as e:  # noqa: BLE001
                    row[field] = None
                    row.setdefault("field_errors", {})[field] = repr(e)
            try:
                row["json"] = exp.json()
            except Exception as e:  # noqa: BLE001
                row["json"] = None
                row.setdefault("field_errors", {})["json"] = repr(e)
            try:
                row["summary"] = retry(exp.summary, tries=3, base_sleep=1.0,
                                       label=f"summary {row.get('name')}")
            except Exception as e:  # noqa: BLE001
                row["summary"] = None
                row.setdefault("field_errors", {})["summary"] = repr(e)
            try:
                row["series_keys"] = sorted(
                    retry(exp.series, tries=3, base_sleep=1.0, label=f"series {row.get('name')}").json().keys()
                )
            except Exception as e:  # noqa: BLE001
                row["series_keys"] = None
                row.setdefault("field_errors", {})["series"] = repr(e)
            rows.append(row)
            print(f"  [{idx + 1}/{len(exps)}] {row.get('name')} state={row.get('state')} "
                  f"summary_keys={len(row.get('summary') or {})} series={len(row.get('series_keys') or [])}",
                  flush=True)
            time.sleep(0.25)
        out = {
            "project": proj,
            "run_count": len(exps),
            "elapsed_s": round(time.time() - t0, 2),
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runs": rows,
        }
        dst = OUT / f"swanlab_raw_{slug}.json"
        dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        meta["projects"][proj] = {"run_count": len(exps), "file": str(dst)}
        print(f"  wrote {dst} ({dst.stat().st_size} bytes)", flush=True)
    (OUT / "swanlab_export_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
