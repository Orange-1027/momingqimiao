"""Full file-level inventory across the two local asset roots (fast, stat-based).

Writes work/file_inventory.jsonl.gz (one record per file) + work/file_inventory_summary.json.
Atomic: writes to .partial then renames at the end, so downstream readers never see a torn file.

Hash policy (default `record-files`): sha256 only for record/config/report/dataset files
(json/jsonl/md/sqlite/csv/py/ps1/txt/log, size <= 8 MiB). Bulk artifacts (.npz/.zip/.png...)
keep size+mtime only; their canonical hashes are normally recorded inside the JSON records.

Usage:
  python inventory_files.py [--hash-policy none|record-files|all] [--limit N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SKIP_DIR_NAMES = {".git", ".venv", ".venv-d01", ".venv-d02", "__pycache__", "node_modules",
                  ".pytest_cache", ".mypy_cache", ".ruff_cache", ".idea", ".vscode",
                  ".r24-verify-d418eeb0eadd49e09e2095176f8a13b6", ".work_swanlab", ".v2_build",
                  ".work_restructure"}
SKIP_EXT = {".pyc", ".pyo", ".pyd", ".swanlab"}
HASH_EXT = {".json", ".jsonl", ".md", ".sqlite", ".csv", ".py", ".ps1", ".txt", ".log", ".yaml", ".yml", ".toml"}
HASH_MAX = 8 << 20


def iter_files_fast(root: Path):
    """os.scandir based walker; yields (path, stat) quickly."""
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    if e.name in SKIP_DIR_NAMES:
                        continue
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    if Path(e.name).suffix.lower() in SKIP_EXT:
                        continue
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    yield e.path, e.name, st
            except OSError:
                continue


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash-policy", choices=["none", "record-files", "all"], default="record-files")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    C.ensure_dirs()
    work = C.WORK_DIR
    out_tmp = work / "file_inventory.jsonl.gz.partial"
    out_path = work / "file_inventory.jsonl.gz"
    roots = [
        ("engine_outputs", C.PRIMARY_EXP_ROOT),
        ("r31_worktrees", C.MAIN_ENGINE / "outputs"),
        ("r32_worktree_outputs", C.WORKTREE / "outputs"),
        ("engine_sources", C.MAIN_ENGINE),
        ("competition_materials", C.COMP_DIR),
    ]
    counts = Counter()
    by_family = defaultdict(lambda: {"files": 0, "bytes": 0})
    n_written = 0
    n_hashed = 0
    seen = set()
    t0 = time.time()
    with gzip.open(out_tmp, "wt", encoding="utf-8", newline="\n", compresslevel=3) as out:
        for root_name, root in roots:
            if not root.exists():
                continue
            for path, name, st in iter_files_fast(root):
                if path in seen:
                    continue
                # engine_sources duplicates engine_outputs; skip already-covered subtrees
                if root_name == "engine_sources" and (
                        path.startswith(str(C.PRIMARY_EXP_ROOT)) or "\\outputs\\r31-" in path):
                    continue
                if root_name == "r31_worktrees" and not path.startswith(
                        (str(C.MAIN_ENGINE / "outputs" / "r31"), str(C.MAIN_ENGINE / "outputs" / "r32"))):
                    continue
                seen.add(path)
                ext = Path(name).suffix.lower()
                fk = C.file_kind(path)
                sha = None
                if args.hash_policy != "none" and (
                        args.hash_policy == "all" or (ext in HASH_EXT and st.st_size <= HASH_MAX)):
                    sha = C.sha256_file(path)
                    if sha:
                        n_hashed += 1
                rec = {
                    "record_id": f"src:{C.stable_uid(path)}",
                    "kind": "source_file",
                    "source_system": "local_fs",
                    "path": path,
                    "rel_path": C.rel(Path(path), root),
                    "root": root_name,
                    "file_kind": fk,
                    "size": st.st_size,
                    "mtime": C._dt.datetime.fromtimestamp(st.st_mtime, C._dt.timezone.utc).isoformat(timespec="seconds"),
                    "sha256": sha,
                }
                rnd, task = C.infer_round_from_path(path)
                rec["round"] = rnd
                rec["round_index"] = C.round_rindex(rnd)
                rec["task"] = task
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
                counts[root_name] += 1
                fam = path.split("experiments\\")[-1].split("\\")[0] if "experiments\\" in path else root_name
                by_family[fam]["files"] += 1
                by_family[fam]["bytes"] += st.st_size
                if args.limit and n_written >= args.limit:
                    break
            if args.limit and n_written >= args.limit:
                break
    try:
        if out_path.exists():
            out_path.unlink()
        out_tmp.replace(out_path)
    except OSError as e:
        print("rename failed:", e, file=sys.stderr)
    summary = {
        "generated_at": C.now_iso(),
        "out_file": str(out_path),
        "records": n_written,
        "n_hashed": n_hashed,
        "hash_policy": args.hash_policy,
        "elapsed_seconds": round(time.time() - t0, 1),
        "by_root": dict(counts),
        "by_experiment_family": {k: v for k, v in sorted(by_family.items(), key=lambda kv: -kv[1]["files"])[:200]},
    }
    C.write_json(work / "file_inventory_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("records", "n_hashed", "hash_policy", "elapsed_seconds", "by_root")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
