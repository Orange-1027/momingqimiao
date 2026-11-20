"""Reproduce the R17 forward-evaluation bundle from the repo root.

Offline steps (0 real Gateway calls) rebuild every S/R/R_legacy/R_recipe arm, the
H arm when the recorded Q27 receipts exist, the machine-readable matrix and the
09 report.  Existing recorded evidence is never overwritten: an arm is only run
when its ``result.json`` is missing.

The real Q27 calls are NOT replayed implicitly.  With ``--live`` the exact
budgeted command list is printed (the workstream budget is a one-shot resource;
the recorded ledger already contains every REAL_GATEWAY call).

Usage (Windows):
    D:\\zhixun-engine\\.venv\\Scripts\\python.exe scripts\\r17_forward\\run_all.py
    D:\\zhixun-engine\\.venv\\Scripts\\python.exe scripts\\r17_forward\\run_all.py --live
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import FORWARD, MAX_LOGICAL_CALLS, REPO, ledger_records

PYTHON = str(REPO / ".venv" / "Scripts" / "python.exe")
if not Path(PYTHON).is_file():
    PYTHON = sys.executable
SCRIPTS = REPO / "scripts" / "r17_forward"

OFFLINE_ARMS = (("A", "S"), ("A", "R"), ("A", "R_legacy"), ("A", "R_recipe"),
                ("B", "S"), ("B", "R"), ("C", "S"), ("C", "R"))
LIVE_STEPS = tuple((task, "Q27") for task in ("A", "B", "C"))


def run(command: list) -> int:
    print("\n###", " ".join(str(part) for part in command))
    return subprocess.run(command, cwd=str(REPO)).returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="print the budgeted real-gateway command list")
    args = parser.parse_args(argv)
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.update(env)
    print("repo:", REPO)
    print("python:", PYTHON)
    if args.live:
        print(f"\nREAL Q27 calls (<= {MAX_LOGICAL_CALLS} logical calls; recorded ledger: "
              f"{len(ledger_records())} calls). Set:")
        print("  $env:ZHIXUN_LLM_ENABLE_LIVE='1'")
        print("  $env:ZHIXUN_PYTRIO_PYTHON='<PyTRiO bridge python>'")
        for task, arm in LIVE_STEPS:
            print(f"  {PYTHON} {SCRIPTS / 'run_llm.py'} --task {task} --rounds 3 --live")
        return 0
    failures = 0
    steps = [("probe_env.py", []),
             ("selftest_q27.py", []),
             *[(f"run_forward.py", ["--task", task, "--arm", arm])
               for task, arm in OFFLINE_ARMS],
             ("build_outputs.py", []),
             ("render_report.py", [])]
    for script, arguments in steps:
        path = SCRIPTS / script
        if script == "run_forward.py":
            task, arm = arguments[1], arguments[3]
            if (FORWARD / "runs" / task / arm / "result.json").is_file():
                print(f"skip recorded arm {task}/{arm}")
                continue
        failures += int(bool(run([PYTHON, str(path), *arguments])))
    for task, arm in OFFLINE_ARMS:
        if (FORWARD / "runs" / task / arm / "result.json").is_file() and \
                (FORWARD / "runs" / task / arm / "result.json").read_text(
                    encoding="utf-8").find('"status": "COMPLETE"') < 0:
            failures += 1
    # H reuses the recorded Q27 receipts; run it once they exist.
    for task in ("A", "B", "C"):
        q27 = FORWARD / "runs" / task / "Q27" / "result.json"
        h = FORWARD / "runs" / task / "H" / "result.json"
        if q27.is_file() and not h.is_file():
            failures += int(bool(run([PYTHON, str(SCRIPTS / "run_forward.py"),
                                      "--task", task, "--arm", "H"])))
        elif not q27.is_file():
            print(f"H/{task}: NOT_RUN (no recorded Q27 receipts)")
    failures += int(bool(run([PYTHON, str(SCRIPTS / "build_outputs.py")])))
    failures += int(bool(run([PYTHON, str(SCRIPTS / "render_report.py")])))
    print("\nfailures:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
