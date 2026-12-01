"""Build a portable, evidence-only transfer archive and verify its extraction."""
import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import zipfile

import ledger as l


def pack(destination, paths, *, handoff=None):
    payload = {}
    for path in paths:
        bundle, digest = l.verify_bundle(path)
        identity = bundle["registration"]["id"]
        l.require(identity not in payload, f"Duplicate submission id: {identity}")
        body = path.read_bytes()
        l.require(l.sha(body) == digest, f"Bundle changed while packaging: {identity}")
        payload[identity] = (digest, body)
    manifest = {"schema": "zhixun.r32-p3.transfer/1", "format": "evidence_only",
                "bundles": {key: value[0] for key, value in sorted(payload.items())}}
    if handoff is not None:
        manifest["handoff"] = handoff
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", l.canonical(manifest) + "\n")
        for key, (_, body) in sorted(payload.items()):
            archive.writestr(f"{key}/record.json", body)
    print(l.canonical({"bundles": len(paths), "archive_sha256": l.digest(destination)}))


def unpack(archive_path, destination):
    import json
    with TemporaryDirectory() as temp, zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        l.require(manifest["schema"] == "zhixun.r32-p3.transfer/1", "Unsupported transfer version")
        bundles = manifest["bundles"]
        l.require(all(l.ID.fullmatch(name) for name in bundles), "Bad experiment ID in manifest")
        expected = {f"{name}/record.json" for name in bundles} | {"manifest.json"}
        l.require(set(archive.namelist()) == expected and len(archive.namelist()) == len(expected),
                  "Unexpected or repeated member")
        verified = {}
        for member in sorted(expected - {"manifest.json"}):
            name = PurePosixPath(member).parts[0]
            body = archive.read(member)
            l.require(l.sha(body) == bundles[name], f"Checksum mismatch for {name}")
            staging = Path(temp) / name
            staging.write_bytes(body)
            bundle, _ = l.verify_bundle(staging)
            l.require(bundle["registration"]["id"] == name, "Bundle directory and ID differ")
            verified[name] = body
    destination.mkdir(parents=True, exist_ok=True)
    for identity, body in verified.items():
        target = destination / identity / "record.json"
        if target.exists():
            l.require(target.read_bytes() == body, f"Conflicting local bundle {identity}")
    for identity, body in verified.items():
        target = destination / identity / "record.json"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(body)
    print(l.canonical({"verified": len(verified)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="command", required=True)
    cmd = subs.add_parser("pack")
    cmd.add_argument("archive", type=Path)
    cmd.add_argument("bundles", type=Path, nargs="+")
    cmd = subs.add_parser("unpack")
    cmd.add_argument("archive", type=Path)
    cmd.add_argument("destination", type=Path)
    args = ap.parse_args()
    if args.command == "pack":
        pack(args.archive, args.bundles)
    else:
        unpack(args.archive, args.destination)


if __name__ == "__main__":
    main()
