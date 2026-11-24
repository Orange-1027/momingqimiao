"""Compact structural inspector for JSON/JSONL sources (read-only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def show(p: Path, n: int = 1, max_chars: int = 1200) -> None:
    print("=" * 100)
    print(p, "size=", p.stat().st_size if p.exists() else "MISSING")
    if not p.exists() or not p.is_file():
        return
    if p.suffix.lower() == ".jsonl":
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        o = json.loads(s)
                    except json.JSONDecodeError as e:
                        print(f"  line{i}: BADJSON {e}")
                        continue
                    print(f"  line{i} keys: {list(o.keys()) if isinstance(o, dict) else type(o).__name__}")
                    print("  " + json.dumps(o, ensure_ascii=False, default=str)[:max_chars])
                    if i + 1 >= n:
                        break
            cnt = sum(1 for _ in open(p, "r", encoding="utf-8", errors="replace"))
            print(f"  total_lines={cnt}")
        except OSError as e:
            print("  ERR", e)
    elif p.suffix.lower() == ".json":
        try:
            o = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:  # noqa: BLE001
            print("  BADJSON", e)
            return
        print("  type:", type(o).__name__)
        if isinstance(o, dict):
            print("  top_keys:", sorted(o.keys()))
            for k, v in o.items():
                if isinstance(v, list):
                    print(f"  len({k})={len(v)}" + (f" first_keys={list(v[0].keys())[:25]}" if v and isinstance(v[0], dict) else ""))
                elif isinstance(v, dict):
                    print(f"  dict({k}) keys={list(v.keys())[:25]}")
        elif isinstance(o, list):
            print("  len:", len(o))
            if o and isinstance(o[0], dict):
                print("  first_keys:", list(o[0].keys())[:30])
                print("  " + json.dumps(o[0], ensure_ascii=False, default=str)[:max_chars])
    else:
        txt = p.read_text(encoding="utf-8", errors="replace")
        print("  text head:", txt[:max_chars])


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        show(Path(arg))
