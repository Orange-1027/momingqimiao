"""Frozen-asset guard for round thirteen.

Records a digest snapshot of the round-eleven accepted deliverables and the
round-twelve products *before* round-thirteen work can touch them, then can
re-check the snapshot afterwards.  The guard never writes inside the
snapshotted trees; the snapshot itself lives under
``outputs/experiments/d5r13/registry/``.

This is the round-thirteen instance of the round-12 guard: same schema family,
extended with the round-twelve trees (the round-twelve products are frozen too)
and with round-thirteen allowance prefixes.

Usage:
    python scripts/round13_frozen_guard.py --snapshot
    python scripts/round13_frozen_guard.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/registry"
SNAPSHOT = OUT / "frozen-assets.json"

# Trees that must stay byte-identical during round thirteen: the accepted R11
# delivery/image assets and the R12 products.
FROZEN_TREES = (
    "outputs/experiments/d5r11",
    "outputs/experiments/d5r12",
    "configs",
    "deploy/delivery",
)
# Individual files that are especially load-bearing for the claims we inherit.
FROZEN_FILES = (
    "outputs/experiments/d5r10/decision-normalized/result.json",
    "outputs/experiments/d5r9/harness/comparison-final.json",
    "outputs/experiments/d5r11/README.md",
    "outputs/experiments/d5r11/gas-frontier/result.json",
    "outputs/experiments/d5r11/harness-qwen/result.json",
    "outputs/experiments/d5r11/verification/result.json",
    "outputs/experiments/d5r11/registry/registry.json",
    "outputs/experiments/d5r12/README.md",
    "outputs/experiments/d5r12/report-draft.md",
    "outputs/experiments/d5r12/gas-perf/result.json",
    "outputs/experiments/d5r12/decision-probe/result.json",
    "outputs/experiments/d5r12/harness-qwen/result.json",
    "outputs/experiments/d5r12/verification/result.json",
    "outputs/experiments/d5r12/protocol/protocol.json",
    "src/zhixun_engine/harness/live_stages.py",
    "src/zhixun_engine/harness/live_runner.py",
    "src/zhixun_engine/adapters/llm/live_decision.py",
    "src/zhixun_engine/adapters/llm/research_evidence.py",
)

# Round thirteen may legitimately create files in these prefixes; everything
# else under a frozen tree must not gain or lose files.  New versioned
# run-mode configs are allowed but prefixed so they cannot collide with frozen
# ones.
ROUND13_PREFIXES = ("outputs/experiments/d5r13/",
                    "configs/run_modes/round13_",
                    "configs/experiments/round13_",
                    "configs/data_splits/round13_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digest(rel: str) -> dict:
    root = ROOT / rel
    if not root.is_dir():
        return {"exists": False}
    entries: dict[str, dict] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        entries[path.relative_to(ROOT).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    joined = "\n".join(f"{name}\t{meta['sha256']}"
                       for name, meta in entries.items())
    return {"exists": True, "n_files": len(entries),
            "tree_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
            "files": entries}


def build_snapshot() -> dict:
    trees = {rel: tree_digest(rel) for rel in FROZEN_TREES}
    files = {}
    for rel in FROZEN_FILES:
        path = ROOT / rel
        files[rel] = ({"bytes": path.stat().st_size,
                       "sha256": sha256_file(path)} if path.is_file()
                      else {"exists": False})
    return {"schema": "zxe-round13-frozen-guard/1.0",
            "trees": trees, "files": files}


def compare(old: dict, new: dict) -> dict:
    problems: list[dict] = []
    for rel, old_tree in (old.get("trees") or {}).items():
        new_tree = (new.get("trees") or {}).get(rel) or {}
        old_files = dict(old_tree.get("files") or {})
        new_files = dict(new_tree.get("files") or {})
        missing = sorted(set(old_files) - set(new_files))
        added = sorted(set(new_files) - set(old_files))
        changed = sorted(name for name in set(old_files) & set(new_files)
                         if old_files[name]["sha256"]
                         != new_files[name]["sha256"])
        allowed_added = [name for name in added
                         if not name.startswith(ROUND13_PREFIXES)]
        if missing:
            problems.append({"tree": rel, "missing": missing[:20]})
        if allowed_added:
            problems.append({"tree": rel, "added": allowed_added[:20]})
        if changed:
            problems.append({"tree": rel, "changed": changed[:20]})
    for rel, old_file in (old.get("files") or {}).items():
        new_file = (new.get("files") or {}).get(rel) or {}
        if old_file.get("sha256") != new_file.get("sha256"):
            problems.append({"file": rel,
                             "old": old_file.get("sha256"),
                             "new": new_file.get("sha256")})
    return {"ok": not problems, "problems": problems}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--snapshot", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        if SNAPSHOT.is_file():
            print("snapshot already exists (refusing to overwrite): {}"
                  .format(SNAPSHOT))
            return 2
        snapshot = build_snapshot()
        SNAPSHOT.write_text(json.dumps(snapshot, ensure_ascii=False,
                                       sort_keys=True) + "\n",
                            encoding="utf-8")
        print(json.dumps({
            "snapshot": SNAPSHOT.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(SNAPSHOT),
            "trees": {rel: (old or {}).get("tree_sha256")
                      for rel, old in snapshot["trees"].items()},
            "n_files": sum((item.get("n_files") or 0)
                           for item in snapshot["trees"].values()),
        }, ensure_ascii=False))
        return 0
    if not SNAPSHOT.is_file():
        print("no snapshot; run --snapshot first")
        return 2
    old = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    new = build_snapshot()
    result = compare(old, new)
    result["snapshot_sha256"] = sha256_file(SNAPSHOT)
    (OUT / "frozen-assets-check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    print(json.dumps({"ok": result["ok"],
                      "n_problems": len(result["problems"]),
                      "problems": result["problems"][:10]},
                     ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
