"""Round-thirteen evidence registry: source/config/dependency/artifact digests.

Read-only audit anchor for the thirteenth round.  It scans the repository trees,
the frozen official packages and this round's outputs, then writes a JSON
registry plus readable manifests.  No data file is modified or duplicated and
the raw dataset is never re-read (inherited audit digests are reused).

Usage:
    python scripts/round13_registry.py                  # write d5r13 registry
    python scripts/round13_registry.py --print-summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DEFAULT = REPO / "outputs/experiments/d5r13/registry"
R12_REGISTRY = REPO / "outputs/experiments/d5r12/registry/registry.json"
R11_REGISTRY = REPO / "outputs/experiments/d5r11/registry/registry.json"

SOURCE_TREES = ("src", "scripts", "configs", "tests", "deploy")
SOURCE_FILES = ("requirements.lock.txt", "README.md", "AGENTS.md",
                ".dockerignore")

# Official packages whose checkpoint digests were registered in earlier rounds;
# the registry re-hashes the checkpoint files only (about 0.5 MB each).
BASELINE_PACKAGES = (
    "baseline/cpu-a-guide-20261110-v1",
    "baseline/cpu-b-rul-20261110-v1",
    "baseline/cpu-c-guide-20261110-v1",
)

# Round-twelve products that round thirteen only reads.
ROUND12_FROZEN = (
    "outputs/experiments/d5r12/README.md",
    "outputs/experiments/d5r12/gas-perf/result.json",
    "outputs/experiments/d5r12/decision-probe/result.json",
    "outputs/experiments/d5r12/harness-qwen/result.json",
    "outputs/experiments/d5r12/verification/result.json",
    "outputs/experiments/d5r12/protocol/protocol.json",
)

ROUND13_DIR = REPO / "outputs/experiments/d5r13"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_manifest(root: Path, *, exclude_dirs: tuple[str, ...] = ()) -> dict:
    files: dict[str, dict] = {}
    if not root.is_dir():
        return {"root": root.as_posix(), "exists": False, "files": {}}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part in exclude_dirs for part in parts):
            continue
        if any(token in rel for token in ("__pycache__/", ".pyc",
                                          ".pytest_cache", ".venv/")):
            continue
        files[rel] = {"bytes": path.stat().st_size,
                      "sha256": sha256_file(path)}
    joined = "\n".join(f"{rel}\t{meta['sha256']}"
                       for rel, meta in files.items())
    return {
        "root": root.as_posix(),
        "exists": True,
        "n_files": len(files),
        "n_bytes": sum(meta["bytes"] for meta in files.values()),
        "tree_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "files": files,
    }


def repo_snapshot() -> dict:
    trees = {name: tree_manifest(REPO / name) for name in SOURCE_TREES}
    top: dict[str, dict] = {}
    for name in SOURCE_FILES:
        path = REPO / name
        if path.is_file():
            top[name] = {"bytes": path.stat().st_size,
                         "sha256": sha256_file(path)}
    joined = json.dumps({"trees": {k: v.get("tree_sha256")
                                   for k, v in trees.items()},
                         "top": top},
                        sort_keys=True).encode("utf-8")
    return {
        "trees": trees,
        "top_files": top,
        "source_snapshot_sha256": hashlib.sha256(joined).hexdigest(),
    }


def baseline_snapshot() -> dict:
    """Re-hash the official checkpoint files (small) without touching data."""
    found: dict[str, dict] = {}
    for rel in BASELINE_PACKAGES:
        root = REPO / rel
        if not root.is_dir():
            found[rel] = {"exists": False}
            continue
        entries: dict[str, dict] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".npz", ".json", ".txt", ".md"):
                continue
            if path.stat().st_size > 8 * 1024 * 1024:
                continue
            entries[path.relative_to(REPO).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        found[rel] = {"exists": True, "n_files": len(entries),
                      "files": entries}
    return found


def frozen_round12_snapshot() -> dict:
    entries: dict[str, dict] = {}
    for rel in ROUND12_FROZEN:
        path = REPO / rel
        if path.is_file():
            entries[rel] = {"bytes": path.stat().st_size,
                            "sha256": sha256_file(path)}
        else:
            entries[rel] = {"exists": False}
    return entries


def round13_artifacts() -> dict:
    manifest = tree_manifest(ROUND13_DIR)
    manifest.pop("files", None)
    per_dir: dict[str, dict] = {}
    if ROUND13_DIR.is_dir():
        for child in sorted(ROUND13_DIR.iterdir()):
            if child.is_dir():
                entry = tree_manifest(child)
                entry.pop("files", None)
                per_dir[child.name] = entry
            elif child.is_file():
                per_dir[child.name] = {"bytes": child.stat().st_size,
                                       "sha256": sha256_file(child)}
    return {"root": ROUND13_DIR.as_posix(),
            "overall": manifest, "sections": per_dir}


def inherited_registry_digest(path: Path, label: str) -> dict:
    if not path.is_file():
        return {"exists": False}
    raw = path.read_bytes()
    return {"path": path.relative_to(REPO).as_posix(),
            "label": label,
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def build() -> dict:
    return {
        "schema": "zxe-round13-registry/1.0",
        "round": 13,
        "note": ("identity snapshot for a working tree with no git commit; "
                 "all digests are read-only"),
        "source": repo_snapshot(),
        "official_baselines": baseline_snapshot(),
        "round12_frozen": frozen_round12_snapshot(),
        "round12_registry": inherited_registry_digest(R12_REGISTRY, "r12"),
        "round11_registry": inherited_registry_digest(R11_REGISTRY, "r11"),
        "round13_artifacts": round13_artifacts(),
    }


def write_manifests(registry: dict, out: Path) -> None:
    lines: list[str] = []
    for name, entry in registry["source"]["trees"].items():
        lines.append("## {} ({} files, {} bytes, tree {})".format(
            name, entry.get("n_files", 0), entry.get("n_bytes", 0),
            str(entry.get("tree_sha256"))[:16]))
        for rel in (entry.get("files") or {}):
            lines.append("{}  {}".format(rel, name))
        lines.append("")
    (out / "manifest_src_trees.txt").write_text("\n".join(lines) + "\n",
                                               encoding="utf-8")
    r13_lines = ["## outputs/experiments/d5r13 sections"]
    for name, entry in registry["round13_artifacts"]["sections"].items():
        if "tree_sha256" in entry:
            r13_lines.append("{}  files={} bytes={} tree={}".format(
                name, entry.get("n_files"), entry.get("n_bytes"),
                str(entry.get("tree_sha256"))[:16]))
        else:
            r13_lines.append("{}  bytes={} sha256={}".format(
                name, entry.get("bytes"), entry.get("sha256")))
    (out / "manifest_round13.txt").write_text("\n".join(r13_lines) + "\n",
                                             encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--print-summary", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else OUT_DEFAULT
    registry = build()
    if args.print_summary:
        print(json.dumps({
            "source_snapshot_sha256":
                registry["source"]["source_snapshot_sha256"],
            "round13_n_files":
                registry["round13_artifacts"]["overall"].get("n_files"),
            "round13_n_bytes":
                registry["round13_artifacts"]["overall"].get("n_bytes"),
            "round12_registry_sha256":
                registry["round12_registry"].get("sha256"),
        }, ensure_ascii=False))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    write_manifests(registry, out)
    print(json.dumps({
        "registry": "outputs/experiments/d5r13/registry/registry.json",
        "source_snapshot_sha256":
            registry["source"]["source_snapshot_sha256"],
        "round13_n_files":
            registry["round13_artifacts"]["overall"].get("n_files"),
        "round12_registry_sha256":
            registry["round12_registry"].get("sha256"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
