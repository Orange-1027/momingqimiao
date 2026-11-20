"""Restore the SHA-pinned fixed R11 build inputs from a local ZIP bundle."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile


MANIFEST = Path(__file__).resolve().parents[1] / "fixed-runtime-resources.json"
SHA256 = re.compile(r"[0-9a-f]{64}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_plain_path(path):
    if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 1024:
        raise ValueError(f"links and reparse points are not allowed: {path}")


def destination(root, name):
    relative = PurePosixPath(name)
    if relative.as_posix() != name or not name.startswith("outputs/"):
        raise ValueError(f"invalid manifest path: {name}")
    if any(part in (".", "..") or ":" in part or "\\" in part for part in relative.parts):
        raise ValueError(f"invalid manifest path: {name}")
    target = root.joinpath(*relative.parts)
    for part in (*reversed(target.parents), target):
        if part.exists() or part.is_symlink():
            require_plain_path(part)
            if part != target and not part.is_dir():
                raise ValueError(f"destination parent is not a directory: {part}")
    return target


def read_bundle(path, manifest):
    info = manifest["archive"]
    if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
        raise ValueError("bundle size or SHA-256 differs from the committed manifest")
    expected = {row["path"]: row for row in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise ValueError("duplicate manifest entries")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != len(expected) or {item.filename for item in members} != set(expected):
            raise ValueError("bundle file list differs from the committed manifest")
        content = {}
        for item in members:
            row = expected[item.filename]
            if item.is_dir() or item.file_size != row["bytes"] or not SHA256.fullmatch(row["sha256"]):
                raise ValueError(f"invalid archive member: {item.filename}")
            data = archive.read(item)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"file SHA-256 mismatch: {item.filename}")
            content[item.filename] = data
    return expected, content


def restore(bundle, root, check_only):
    if not root.is_dir() or not (root / "scripts/round11_delivery.py").is_file():
        raise ValueError("--root must point to an existing Zhixun source checkout")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != "zhixun.fixed-runtime-resources/1":
        raise ValueError("unsupported manifest schema")
    rows, content = read_bundle(bundle, manifest)
    missing = {}
    for name, row in rows.items():
        target = destination(root, name)
        if target.exists():
            if not target.is_file() or target.stat().st_size != row["bytes"] or digest(target) != row["sha256"]:
                raise ValueError(f"existing destination differs; left untouched: {name}")
        else:
            missing[name] = target
    if missing and check_only:
        raise ValueError(f"{len(missing)} required files are missing")
    for name in missing:
        target = destination(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content[name])
    for name, row in rows.items():
        if digest(destination(root, name)) != row["sha256"]:
            raise ValueError(f"restored file SHA-256 mismatch: {name}")
    print(f"Verified {len(rows)} fixed runtime files; created {len(missing)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="path to the controlled ZIP")
    parser.add_argument("--root", type=Path, required=True, help="path to the source checkout")
    parser.add_argument("--check", action="store_true", help="validate the bundle and checkout without writing")
    args = parser.parse_args()
    try:
        restore(args.bundle, args.root.absolute(), args.check)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as error:
        print(f"Fixed resource recovery failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

