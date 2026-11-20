"""D0-3 unified entry for first-round paired controlled continuation.

Usage (Windows, from the repository root):

    # 1) register the evaluation protocol BEFORE any candidate training
    .venv/Scripts/python.exe scripts/run_d0_3.py --register-protocol \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe

    # 2) run the six registered candidates (2 learning rates x 3 tasks)
    .venv/Scripts/python.exe scripts/run_d0_3.py \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe --tasks gas,bearing,engine

Each candidate continues the official original checkpoint for one epoch with the
packaged batch size; only the learning rate changes. Runs are paired against the
accepted D0-1 frozen predictions and recorded offline. No D0-2 weights, old gas
models or D1-Dn data are used, and nothing is synchronised to SwanLab.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.d0_baseline.continuation_runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
