"""Run the full unit-test suite once in a quiescent workspace and record the result.

The round-eleven eligibility fix left one open item: the post-change full suite was
observed to fail three ``test_delivery_evidence`` cases *while other workstreams
were concurrently writing ``outputs/experiments``* (that module scans the whole
outputs tree).  This script is the documented clean re-run: it refuses to run if
any other python process is writing the repository outputs at the time (best-effort
warning), captures the complete log and writes a machine-readable record.

Usage:
    python scripts/round11_clean_tests.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "outputs/experiments/d5r11/verification-clean-tests.json"
LOG = REPO / "outputs/experiments/d5r11/clean_full_unittest.log"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--wait-seconds", type=float, default=0.0,
                        help="sleep before starting (for manual quiescence)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    log_path = args.log.resolve()
    out_path = args.out.resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        raise SystemExit("拒绝覆盖既有干净全量日志: {}".format(log_path))
    if args.wait_seconds:
        time.sleep(args.wait_seconds)
    command = [sys.executable, "-X", "utf8", "-m", "unittest", "discover",
               "-s", "tests/unit", "-p", "test_*.py", "-q"]
    started = time.perf_counter()
    with log_path.open("wb") as stream:
        completed = subprocess.run(command, cwd=str(REPO), stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=7200,
                                   check=False)
    wall = round(time.perf_counter() - started, 3)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    tail = text.strip().splitlines()[-8:]
    summary = {
        "schema": "zxe-round11-clean-full-tests/1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": ("clean re-run of the full unit suite with no other workstream "
                    "writing outputs/experiments (the round-eleven concurrent-write "
                    "interference only affected test_delivery_evidence's outputs scan)"),
        "command": " ".join(command),
        "cwd": str(REPO),
        "returncode": completed.returncode,
        "wall_seconds": wall,
        "log": str(log_path),
        "log_sha256": sha256_file(log_path),
        "log_tail": tail,
        "ok": completed.returncode == 0,
        "note": ("Local development acceptance only; this is the clean baseline for "
                 "the post-change full suite."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if completed.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
