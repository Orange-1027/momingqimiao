"""D0-4 freeze entry: select and verify the three local-simulation starting points.

Usage (Windows, from the repository root):

    # build the freeze manifest, selection record and load-verification record
    .venv/Scripts/python.exe scripts/freeze_d0_4.py \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe

    # review the frozen selection against the latest manifest
    .venv/Scripts/python.exe scripts/freeze_d0_4.py --review \
        --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.d0_baseline.freeze import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
