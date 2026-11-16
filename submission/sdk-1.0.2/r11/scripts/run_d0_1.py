"""D0-1 unified reproduction entry for the three official CPU baselines.

Usage (Windows, from the repository root):

    .venv/Scripts/python.exe scripts/run_d0_1.py \
        --zip-dir <official-zip-dir> \
        --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe \
        --tasks gas,bearing,engine --repeats 2

The flow verifies the frozen inputs, runs each task in an isolated NumPy 1.26.4
process, seals the predictions, re-scores them and records the run offline
through the active SwanLab route. It never trains or writes to the official
packages.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.d0_baseline.runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
