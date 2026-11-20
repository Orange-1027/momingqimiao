"""D0-2 unified retraining entry for the three official CPU baselines.

Usage (Windows, from the repository root):

    .venv/Scripts/python.exe scripts/run_d0_2.py \
        --zip-dir <official-zip-dir> \
        --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe \
        --tasks gas,bearing,engine

The flow verifies the frozen inputs, trains each task from scratch with the
packaged profile/data inside an isolated NumPy 1.26.4 process (no resume and no
from-baseline), reloads and re-scores the new checkpoint, compares the run with
the packaged history.jsonl/training.json, and records the run offline. It never
writes the official ZIPs or checkpoints.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.d0_baseline.train_runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
