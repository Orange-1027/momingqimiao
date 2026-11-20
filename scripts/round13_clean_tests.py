"""Run the full unit-test suite once and record the result for round thirteen.

Mirrors the round-twelve clean-test harness: it executes the complete
``tests/unit`` discovery in one subprocess, captures the full log, and writes a
machine-readable record.  Round thirteen only *adds* files (new round-13
scripts, versioned configs, at most a new round-13 adapter module), and never
edits the shared modules frozen in ``d5r13/registry/frozen-assets.json``, so
the suite is expected to stay green; this script is the evidence for that
claim.

Usage:
    python scripts/round13_clean_tests.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/experiments/d5r13/clean-tests"
LOG = OUT / "full_unittest.log"
RECORD = OUT / "clean-tests.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        raise SystemExit("refusing to overwrite existing log: {}".format(LOG))
    command = [sys.executable, "-X", "utf8", "-m", "unittest", "discover",
               "-s", "tests/unit", "-p", "test_*.py", "-q"]
    started = time.perf_counter()
    with LOG.open("wb") as stream:
        completed = subprocess.run(command, cwd=str(REPO), stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=7200,
                                   check=False)
    wall = round(time.perf_counter() - started, 3)
    text = LOG.read_text(encoding="utf-8", errors="replace")
    tail = text.strip().splitlines()[-10:]
    summary = {
        "schema": "zxe-round13-clean-tests/1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(command),
        "cwd": str(REPO),
        "returncode": completed.returncode,
        "wall_seconds": wall,
        "log": LOG.relative_to(REPO).as_posix(),
        "log_sha256": sha256_file(LOG),
        "log_tail": tail,
        "ok": completed.returncode == 0,
        "note": "local development acceptance only",
    }
    RECORD.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if completed.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
