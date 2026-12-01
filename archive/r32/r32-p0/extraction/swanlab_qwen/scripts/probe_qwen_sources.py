"""Targeted, compact probe of Qwen evidence sources. Prints a small digest only."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

MAIN = Path(r"D:\zhixun-engine")
EXP = MAIN / "outputs" / "experiments"
OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen\raw")

DIRS = [
    "r25-qwen", "r26-qwen", "r27-qwen", "r28-qwen",
    "d4-qwen", "d5-qwen", "d5r5-qwen", "r17-performance-efficiency",
    "llm-harness-ablation",
]


def jsonl_stats(p: Path, max_lines: int = 300000) -> dict:
    st = {"lines": 0, "bad": 0, "keys": None, "status": Counter(), "evidence_class": Counter(),
          "model": Counter(), "ok": Counter(), "err": Counter()}
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= max_lines:
                    break
                s = line.strip()
                if not s:
                    continue
                st["lines"] += 1
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    st["bad"] += 1
                    continue
                if not isinstance(o, dict):
                    continue
                if st["keys"] is None:
                    st["keys"] = sorted(o.keys())
                for f, c in (("status", st["status"]), ("evidence_class", st["evidence_class"]),
                             ("model_id", st["model"]), ("ok", st["ok"]),
                             ("error_code", st["err"])):
                    if f in o and isinstance(o[f], (str, bool, int, float, type(None))):
                        c[str(o[f])] += 1
    except OSError as e:
        st["error"] = repr(e)
    for k in ("status", "evidence_class", "model", "ok", "err"):
        st[k] = dict(st[k].most_common(8))
    return st


def main() -> None:
    out = {}
    for d in DIRS:
        root = EXP / d
        if not root.exists():
            out[d] = {"missing": True}
            continue
        info = {"files_total": 0, "jsonl_named": [], "model_evidence_dirs": 0,
                "calls_like": [], "subdirs": []}
        files = list(root.rglob("*"))
        info["files_total"] = sum(1 for f in files if f.is_file())
        for f in files:
            if not f.is_file():
                continue
            n = f.name
            if n in ("calls.jsonl", "native_provider_audit.jsonl", "usage.jsonl", "qwen_calls.jsonl",
                     "qwen_usage.json", "records.jsonl") or "qwen" in n.lower() and f.suffix in (".jsonl", ".json"):
                info["calls_like"].append(str(f.relative_to(root)))
            if "model-evidence" in str(f).lower() and f.is_file():
                info["model_evidence_dirs"] += 1
        # top-level subdirs
        try:
            info["subdirs"] = [p.name for p in root.iterdir() if p.is_dir()][:40]
        except OSError:
            pass
        out[d] = info
    # jsonl stats for the calls-like files (cap at 120 files for speed)
    stats = {}
    for d in DIRS:
        root = EXP / d
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or f.suffix != ".jsonl":
                continue
            n = f.name
            if n in ("calls.jsonl", "native_provider_audit.jsonl", "usage.jsonl", "qwen_calls.jsonl",
                     "records.jsonl") or ("qwen" in n.lower()):
                key = str(f.relative_to(EXP))
                if len(stats) < 150:
                    stats[key] = jsonl_stats(f)
    out["_jsonl_stats"] = stats
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "qwen_probe_targeted.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("wrote", dst, dst.stat().st_size)
    for d in DIRS:
        i = out[d]
        print(f"\n## {d}: files={i.get('files_total')} model_evidence_files={i.get('model_evidence_dirs')} subdirs={i.get('subdirs')}")
        cl = i.get("calls_like") or []
        print(f"   calls_like={len(cl)} sample={cl[:12]}")
    print("\n## JSONL STATS (key -> lines/status/evidence_class/model)")
    for k, v in stats.items():
        print(f"- {k}: lines={v['lines']} bad={v['bad']}")
        print(f"    status={v['status']} evidence={v['evidence_class']} model={v['model']} ok={v['ok']} err={v['err']}")
        print(f"    keys={v['keys']}")


if __name__ == "__main__":
    sys.exit(main())
