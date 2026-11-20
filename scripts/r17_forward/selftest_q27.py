"""Offline self-test of the Q27 loop: 1 dry-run round per task, 0 gateway calls.

Proves the production analysis -> train -> production gate -> production selection
chain (with the stub provider) and writes the records under
``forward/_selftest/q27-{task}``.  The real ledger is never touched.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import FORWARD, REPO

PYTHON = str(REPO / ".venv" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["A", "B", "C"])
    args = parser.parse_args(argv)
    failures = 0
    for task in args.tasks:
        out = FORWARD / "_selftest" / f"q27-{task}"
        command = [PYTHON, str(REPO / "scripts/r17_forward/run_llm.py"),
                   "--task", task, "--rounds", "1", "--dry-run", "--out", str(out)]
        print("\n###", " ".join(command), flush=True)
        completed = subprocess.run(command, cwd=str(REPO))
        failures += int(completed.returncode != 0)
    print("\ndry-run failures:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
