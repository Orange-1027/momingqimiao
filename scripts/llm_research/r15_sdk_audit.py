"""Check pinned SDK provenance, archive versions and offline host-contract tests."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pin = json.loads((ROOT / "platform_sdk/delivery-identity.json").read_bytes())["sdk_pristine"]["files"]
    current = {name: digest((ROOT / name).read_bytes()) for name in pin}
    summary = {"vendored_matches_delivery_pin": current == pin, "working_sdk_files": current,
               "default_official_runtime_changed": False, "archives": {}, "frozen_replay": {},
               "platform_host_verified": False, "official_trials_consumed": 0}
    for version in ("1.0.2", "1.0.4"):
        package = args.contest / f"SDK {version}" / f"contest-harness-sdk-{version}.tar.gz"
        with tarfile.open(package, "r:gz") as archive, tempfile.TemporaryDirectory(prefix="r15-sdk-") as tmp:
            files = {name: archive.extractfile(f"contest-harness-sdk-{version}/" +
                                              name.removeprefix("platform_sdk/sdk/")).read()
                     for name in pin if f"contest-harness-sdk-{version}/" +
                     name.removeprefix("platform_sdk/sdk/") in archive.getnames()}
            # Stage only Python and protocol metadata, leaving the vendored SDK untouched.
            for member in archive.getmembers():
                if member.isfile() and (member.name.endswith(".py") or member.name.endswith("/pyproject.toml")):
                    target = Path(tmp) / member.name.split("/", 1)[-1]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.extractfile(member).read())
            execution = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-q"],
                                       cwd=tmp, text=True, capture_output=True, timeout=120)
            output = execution.stdout + execution.stderr
            (args.out.parent / f"sdk-{version}-archive-tests.txt").write_text(output, encoding="utf-8")
            summary["archives"][version] = {
                "archive_sha256": digest(package.read_bytes()), "tracked_files": len(files),
                "byte_identical_tracked_files": sum(digest(raw) == current[p] for p, raw in files.items()),
                "different_or_missing_tracked_files": [p for p in pin if p not in files or digest(files[p]) != current[p]],
                "test_exit_code": execution.returncode,
                "test_summary": [line for line in output.splitlines() if line.startswith(("Ran ", "OK", "FAILED"))],
            }
    frozen = ROOT / "outputs/experiments/next-stage-20261118-reviewed"
    manifest = json.loads((ROOT / "configs/m0/manifest.v1.json").read_bytes())
    for task in ("B", "C"):
        freeze = json.loads((frozen / f"freeze-{task}.json").read_bytes())
        mismatches = {}
        for name, expected in freeze["code_sha256"].items():
            path = ROOT / name
            actual = digest(path.read_bytes()) if path.is_file() else None
            if actual != expected:
                mismatches[name] = {"expected": expected, "actual": actual}
        task_spec = manifest["tasks"][task]
        zip_path = args.baseline / task_spec["zip_name"]
        summary["frozen_replay"][task] = {"historic_code_sha_mismatches": mismatches,
                                           "baseline_zip_present": zip_path.is_file(),
                                           "baseline_zip_expected_sha256": task_spec["zip_sha256"],
                                           "same_frozen_replay_verified": False}
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
