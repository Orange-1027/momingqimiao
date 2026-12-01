"""Scan read-only sources for Qwen/PyTRiO call evidence and SwanLab receipts.

Outputs an inventory JSON (paths, sizes, line counts, schema keys) only.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

MAIN = Path(r"D:\zhixun-engine")
OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen\raw")
COMP = Path("D:\\Users\\1713810750\\北京市\u201c人工智能+\u201d创新赛")

EXP_ROOT = MAIN / "outputs" / "experiments"
WT_ROOTS = [MAIN / "outputs" / f"r31-p{p}-worktree" for p in ("2", "3", "4")]
WT_ROOTS += [MAIN / "outputs" / "r31-p12-worktree", MAIN / "outputs" / "r31-p11-input"]

NAME_PAT = re.compile(
    r"(calls\.jsonl|native_provider_audit\.jsonl|usage\.jsonl|records\.jsonl|"
    r"r31-planning\.json|r31-evidence\.json|specialty-eval\.json|"
    r"qwen[-_].*\.(json|jsonl|md)|.*qwen.*\.jsonl|audited-trajectories\.json|"
    r"aggregate-audit\.json|preregistered\.json|manifest\.json)",
    re.I,
)
PATH_PAT = re.compile(r"(qwen|model-evidence|pytrio|gateway)", re.I)


def is_evidence(path: Path) -> bool:
    p = str(path)
    if not path.is_file():
        return False
    if path.name.lower() in {"calls.jsonl", "native_provider_audit.jsonl", "usage.jsonl"}:
        return True
    if "model-evidence" in p.lower():
        return True
    if PATH_PAT.search(p) and NAME_PAT.search(path.name):
        return True
    if path.name in {"specialty-eval.json"}:
        return True
    if path.name in {"r31-planning.json", "r31-evidence.json", "r31-planning.jsonl"}:
        return True
    return False


def summarize_jsonl(path: Path, max_lines: int = 100000) -> dict:
    info = {"lines": 0, "bad_lines": 0, "first": None, "key_sets": {}, "status_values": {},
            "model_values": {}, "truncated": False}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= max_lines:
                    info["truncated"] = True
                    break
                s = line.strip()
                if not s:
                    continue
                info["lines"] += 1
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    info["bad_lines"] += 1
                    continue
                if not isinstance(o, dict):
                    continue
                if info["first"] is None:
                    info["first"] = o
                ks = ",".join(sorted(o.keys())[:20])
                info["key_sets"][ks] = info["key_sets"].get(ks, 0) + 1
                for f in ("status", "state", "call_status", "outcome", "kind"):
                    if f in o and isinstance(o[f], (str, bool, int, float, type(None))):
                        v = str(o[f])
                        info["status_values"][f + "=" + v] = info["status_values"].get(f + "=" + v, 0) + 1
                for f in ("model", "model_name", "provider_model", "requested_model"):
                    if f in o and isinstance(o[f], str):
                        info["model_values"][o[f]] = info["model_values"].get(o[f], 0) + 1
    except OSError as e:
        info["error"] = repr(e)
    info["key_sets"] = dict(sorted(info["key_sets"].items(), key=lambda kv: -kv[1])[:5])
    info["status_values"] = dict(sorted(info["status_values"].items(), key=lambda kv: -kv[1])[:15])
    info["model_values"] = dict(sorted(info["model_values"].items(), key=lambda kv: -kv[1])[:10])
    return info


def summarize_json(path: Path) -> dict:
    info = {}
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
        o = json.loads(txt)
        if isinstance(o, dict):
            info["top_keys"] = sorted(o.keys())
            for key in ("runs", "items", "calls", "records", "samples", "cases", "items_p3", "items_p4",
                        "p3", "p4", "results", "entries"):
                if key in o and isinstance(o[key], list):
                    info[f"len_{key}"] = len(o[key])
                    if o[key] and isinstance(o[key][0], dict):
                        info[f"keys_{key}"] = sorted(o[key][0].keys())[:25]
        elif isinstance(o, list):
            info["type"] = "list"
            info["len"] = len(o)
            if o and isinstance(o[0], dict):
                info["keys_first"] = sorted(o[0].keys())[:25]
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


def walk(root: Path, out: list, depth_limit: int = 12) -> None:
    try:
        stack = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > depth_limit:
                continue
            try:
                entries = list(cur.iterdir())
            except OSError:
                continue
            for e in entries:
                try:
                    if e.is_dir():
                        stack.append((e, depth + 1))
                    elif is_evidence(e):
                        out.append(e)
                except OSError:
                    continue
    except OSError:
        pass


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for root in [EXP_ROOT] + WT_ROOTS:
        if root.exists():
            walk(root, files)
    # docs / scripts / materials swanlab & qwen markdown
    extra_scan_dirs = [MAIN / "docs", MAIN / "scripts", COMP]
    extra_files: list[Path] = []
    for root in extra_scan_dirs:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            low = p.name.lower()
            if "swanlab" in low or "qwen" in low:
                if p.suffix.lower() in {".md", ".json", ".jsonl", ".py", ".txt", ".yml", ".yaml"}:
                    extra_files.append(p)
            if "swanlab" in str(p).lower() and p.suffix.lower() in {".json", ".jsonl", ".md", ".txt"}:
                extra_files.append(p)
    all_files = sorted(set(files) | set(extra_files), key=lambda p: str(p))
    inv = []
    t0 = time.time()
    for p in all_files:
        try:
            size = p.stat().st_size
        except OSError:
            continue
        rec = {"path": str(p), "size": size}
        low = p.name.lower()
        if low.endswith(".jsonl"):
            rec.update(summarize_jsonl(p))
        elif low.endswith(".json"):
            rec.update(summarize_json(p))
        elif low.endswith(".md"):
            rec["md_lines"] = sum(1 for _ in open(p, "r", encoding="utf-8", errors="replace"))
        inv.append(rec)
    payload = {
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_files": len(inv),
        "roots": [str(EXP_ROOT)] + [str(r) for r in WT_ROOTS] + [str(r) for r in extra_scan_dirs],
        "elapsed_s": round(time.time() - t0, 1),
        "files": inv,
    }
    dst = OUT / "qwen_source_inventory.json"
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"scanned {len(inv)} files -> {dst} ({dst.stat().st_size} bytes) in {payload['elapsed_s']}s")
    # compact table
    for r in inv:
        print(f"{r['size']:>10} {r['path']}")


if __name__ == "__main__":
    sys.exit(main())
