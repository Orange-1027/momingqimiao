"""D0-3 supplement entry: capped balanced-sampling controls for gas and bearing.

Usage (Windows, from the repository root):

    # 1) register the supplement protocol BEFORE any candidate training
    .venv/Scripts/python.exe scripts/run_d0_3_supplement.py --register-protocol \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe

    # 2) prove the sampler-disabled path still runs the accepted original logic
    .venv/Scripts/python.exe scripts/run_d0_3_supplement.py --verify-sampler-disabled \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe

    # 3) run the two paired candidates (gas class-balanced, bearing bearing-balanced)
    .venv/Scripts/python.exe scripts/run_d0_3_supplement.py \
        --zip-dir <official-zip-dir> --baseline-root outputs/d0-1/baseline \
        --worker-python .venv-d01/Scripts/python.exe --tasks gas,bearing

Only the sampling distribution changes; learning rate, epochs, batch size, loss,
model and update steps match the accepted first-round controls. Engine keeps its
accepted lr=0.0002 1-epoch candidate. No 3-epoch extension, no D0-4, no D1-Dn.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zhixun_engine.tasks.d0_baseline.sampling_runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
