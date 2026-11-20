"""Round-eleven evidence registry: source/config/dependency/package/artifact digests.

This is the audit anchor for the eleventh round.  It performs *read-only* scans of
the repository, the official packages and this round's outputs, and writes a JSON
registry plus a readable manifest.  No data file is modified or duplicated.

Usage:
    python scripts/round11_registry.py                 # write d5r11 registry
    python scripts/round11_registry.py --print-summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
OUT_DEFAULT = REPO / "outputs/experiments/d5r11/registry"

# Repository trees that constitute the system source of this round.
SOURCE_TREES = ("src", "scripts", "configs", "tests", "deploy")
SOURCE_FILES = ("requirements.lock.txt", "README.md", "AGENTS.md", ".dockerignore")

# Evidence files whose recorded data-file digests are re-used instead of
# re-reading the 16.8 GB raw dataset.  Keys are unit-file entries found inside.
AUDIT_SOURCES = (
    "outputs/experiments/d4-stream/bearing-stream-r1-20261112T143000Z/result.json",
    "outputs/experiments/d4-stream/engine-stream-r1-20261112T143000Z/result.json",
    "outputs/experiments/d5r10/gas-official-parent-repro/official-parent/result.json",
)

# Glob patterns for artifacts produced in this round.
ARTIFACT_SUFFIXES = (".npz", ".json", ".jsonl", ".log", ".sha256", ".tar")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_manifest(root: Path, *, exclude: tuple[str, ...] = ()) -> dict:
    """Sorted relative-path -> {bytes, sha256} manifest for a directory tree."""
    files: dict[str, dict] = {}
    if not root.is_dir():
        return {"root": str(root), "exists": False, "files": {}}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(part in rel.split("/") for part in exclude):
            continue
        if any(token in rel for token in ("__pycache__/", ".pyc", ".pytest_cache")):
            continue
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    joined = "\n".join(f"{rel}\t{meta['sha256']}" for rel, meta in files.items())
    return {
        "root": str(root),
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
            top[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    combined = []
    for name, tree in sorted(trees.items()):
        for rel, meta in tree["files"].items():
            combined.append(f"{name}/{rel}\t{meta['sha256']}")
    for name, meta in sorted(top.items()):
        combined.append(f"{name}\t{meta['sha256']}")
    return {
        "trees": trees,
        "top_files": top,
        "source_snapshot_sha256": hashlib.sha256(
            "\n".join(combined).encode("utf-8")).hexdigest(),
        "note": "No git commit exists; source identity is this file-digest snapshot.",
    }


def official_packages() -> dict:
    root = Path(os.environ["BASELINE_ROOT"])
    packages = {}
    for path in sorted(root.iterdir()):
        if path.is_dir() and path.name.startswith("cpu-"):
            tree = tree_manifest(path)
            checkpoints = {
                rel: meta for rel, meta in tree["files"].items()
                if rel.endswith("checkpoint.npz")
            }
            packages[path.name] = {
                "tree_sha256": tree["tree_sha256"],
                "n_files": tree["n_files"],
                "n_bytes": tree["n_bytes"],
                "checkpoints": checkpoints,
            }
    return {"baseline_root_env": "BASELINE_ROOT", "packages": packages}


def data_identity() -> dict:
    """Data identity without re-reading 16.8 GB: directory listing digest + reused
    audit digests already produced by earlier runs."""
    root = Path(os.environ["ZHIXUN_DATA_ROOT"])
    units = []
    total = 0
    for child in sorted(root.iterdir()):
        if child.is_dir():
            n_files = sum(1 for item in child.rglob("*") if item.is_file())
            n_bytes = sum(item.stat().st_size for item in child.rglob("*")
                          if item.is_file())
            units.append({"unit": child.name, "n_files": n_files,
                          "n_bytes": n_bytes})
            total += n_bytes
    listing = "\n".join(f"{u['unit']}\t{u['n_files']}\t{u['n_bytes']}"
                        for u in units)
    reused = {}
    for rel in AUDIT_SOURCES:
        path = REPO / rel
        if not path.is_file():
            reused[rel] = {"exists": False}
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        found: dict[str, dict] = {}

        def walk(node):
            if isinstance(node, dict):
                if isinstance(node.get("path"), str) and isinstance(
                        node.get("file_sha256"), str):
                    found[node["path"]] = {
                        "file_sha256": node["file_sha256"],
                        "bytes": node.get("bytes"),
                        "operation": node.get("operation"),
                    }
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(payload)
        reused[rel] = {"exists": True, "sha256": sha256_file(path),
                       "data_file_digests": found}
    return {
        "data_root_env": "ZHIXUN_DATA_ROOT",
        "listing_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "n_bytes": total,
        "units": units,
        "reused_audit_digests": reused,
        "note": ("Raw data files are not re-read here; per-unit content digests are "
                 "reused from earlier sealed audit records and the raw tree is "
                 "identified by the listing digest."),
    }


def dependency_snapshot() -> dict:
    lock = REPO / "requirements.lock.txt"
    python = REPO / ".venv/Scripts/python.exe"
    packages: dict[str, str] = {}
    if python.is_file():
        try:
            frozen = subprocess.run(
                [str(python), "-m", "pip", "freeze"], capture_output=True,
                text=True, timeout=120, check=False)
            for line in frozen.stdout.splitlines():
                if "==" in line:
                    name, version = line.split("==", 1)
                    packages[name.strip()] = version.strip()
        except Exception as exc:  # noqa: BLE001
            packages = {"error": str(exc)}
    return {
        "requirements_lock_sha256": sha256_file(lock) if lock.is_file() else None,
        "venv_python": str(python),
        "python_version": "%d.%d.%d" % sys.version_info[:3],
        "packages": packages,
        "docker_images": docker_images(),
    }


def docker_images() -> list:
    try:
        result = subprocess.run(
            ["docker", "images", "--format",
             "{{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}"],
            capture_output=True, text=True, timeout=120, check=False)
        return [line for line in result.stdout.splitlines()
                if line.startswith("zhixun-")]
    except Exception:  # noqa: BLE001
        return []


def round_artifacts(root: Path) -> dict:
    files: dict[str, dict] = {}
    if not root.is_dir():
        return {"root": str(root), "files": {}}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(token in rel for token in ("__pycache__/", ".pyc")):
            continue
        if path.suffix not in ARTIFACT_SUFFIXES:
            continue
        if path.stat().st_size > 64 * 1024**2:
            files[rel] = {"bytes": path.stat().st_size,
                          "sha256": None,
                          "note": "larger than 64 MiB: sha256 omitted"}
            continue
        files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {"root": str(root), "n_files": len(files), "files": files}


def build(out: Path) -> dict:
    started = time.perf_counter()
    payload = {
        "schema": "zxe-round11-registry/1.0",
        "round": "d5r11",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_root": str(REPO),
        "evidence_policy": {
            "classes": ["A_SIMULATED", "SYNTHETIC_ONLY", "DEV_REPLAY_OBSERVED_BATCHES",
                        "PLATFORM (none this round)"],
            "note": ("Local development acceptance only; official thresholds remain "
                     "with the organizer. No platform receipt is fabricated."),
        },
        "source": repo_snapshot(),
        "official_packages": official_packages(),
        "data_identity": data_identity(),
        "dependencies": dependency_snapshot(),
        "round11_artifacts": round_artifacts(REPO / "outputs/experiments/d5r11"),
    }
    payload["generated_seconds"] = round(time.perf_counter() - started, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / "registry.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Readable manifest files keep the large per-file lists out of the JSON reader.
    for name in SOURCE_TREES:
        tree = payload["source"]["trees"].get(name) or {}
        lines = [f"{rel}\t{meta['sha256']}\t{meta['bytes']}"
                 for rel, meta in (tree.get("files") or {}).items()]
        (out / f"manifest_{name}.txt").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")
    return payload


def summary(payload: dict) -> dict:
    return {
        "source_snapshot_sha256": payload["source"]["source_snapshot_sha256"],
        "n_source_files": sum(
            tree.get("n_files", 0) for tree in payload["source"]["trees"].values()),
        "official_checkpoints": {
            name: list(pkg["checkpoints"].items())
            for name, pkg in payload["official_packages"]["packages"].items()},
        "data_listing_sha256": payload["data_identity"]["listing_sha256"],
        "requirements_lock_sha256": payload["dependencies"]["requirements_lock_sha256"],
        "n_round11_artifacts": payload["round11_artifacts"].get("n_files", 0),
        "generated_seconds": payload["generated_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--print-summary", action="store_true")
    args = parser.parse_args()
    result = build(args.out.resolve())
    print(json.dumps(summary(result), ensure_ascii=False, indent=2))
