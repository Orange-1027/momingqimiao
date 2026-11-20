"""Build the local R19 release with the pristine SDK 1.0.4 archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SDK_SHA256 = "7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af"
BASE_IMAGES = {
    "zhixun-r11-sdk:r18-candidate": "sha256:513ca56de562d3b1b83f1b609eb045d502859338f972ea238fe17c151a7f3e2e",
    "python:3.11-slim": "sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--tag", default="zhixun-engine:r19-local")
    parser.add_argument("--cpu-threads", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    if hashlib.sha256(args.sdk.read_bytes()).hexdigest() != SDK_SHA256:
        parser.error("SDK archive differs from the approved 1.0.4 package")
    selection = json.loads(args.selection.read_bytes())
    if set(selection["tasks"]) != {"A", "B", "C"}:
        parser.error("selection must cover A/B/C")
    with tempfile.TemporaryDirectory(prefix="zhixun-sdk104-") as directory:
        context = Path(directory)
        with tarfile.open(args.sdk) as archive:
            for entry in archive.getmembers():
                rel = Path(entry.name).parts
                if not entry.isfile() or len(rel) < 2 or rel[0] != "contest-harness-sdk-1.0.4":
                    continue
                path = Path(*rel[1:])
                if ".." in path.parts or path.is_absolute():
                    raise ValueError("invalid SDK archive member")
                if path.parts[0] != "contest_harness" and path.as_posix() not in (
                        "pyproject.toml", "README.md", "template/harness.py"):
                    continue
                output = context / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.extractfile(entry).read())
        sdk = ROOT / "platform_sdk"
        command = ["docker", "build", "--network", "none", "--platform", "linux/amd64",
                   "--provenance=false", "--sbom=false", "--build-context", f"sdk104={context}",
                   "--file", str(sdk / "Dockerfile.r19"), "--tag", args.tag,
                   "--build-arg", f"CPU_THREADS={args.cpu_threads}"]
        for name, digest in BASE_IMAGES.items():
            base = subprocess.check_output(["docker", "image", "inspect", name,
                                            "--format", "{{.Id}}"], text=True).strip()
            if base != digest:
                raise ValueError(f"local base image digest differs: {name}")
        for task, record in selection["tasks"].items():
            command += ["--build-arg", f"ARM_{task}={record['arm']}"]
        subprocess.run([*command, str(sdk)], check=True)


if __name__ == "__main__":
    main()
