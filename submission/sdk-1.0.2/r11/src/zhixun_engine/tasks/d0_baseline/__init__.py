"""D0-1 read-only adapter for the three official CPU baseline packages.

The packages are frozen in ``configs/m0/manifest.v1.json``. This adapter only
loads the official original NPZ checkpoints, predicts on the public validation
JSONL members, recomputes the packaged metrics and records the run through the
active SwanLab route. It never fits, resumes or writes model/data artifacts.
"""

from __future__ import annotations

TASK_ORDER = (("A", "gas"), ("B", "bearing"), ("C", "engine"))
TASK_SLUGS = {key: slug for key, slug in TASK_ORDER}
TASK_KEYS = {slug: key for key, slug in TASK_ORDER}
NUMERIC_TOLERANCE = 1e-9
NUMPY_LOCK = "1.26.4"
PYTHON_MIN = (3, 10)
PYTHON_MAX = (3, 13)

__all__ = [
    "TASK_ORDER",
    "TASK_SLUGS",
    "TASK_KEYS",
    "NUMERIC_TOLERANCE",
    "NUMPY_LOCK",
    "PYTHON_MIN",
    "PYTHON_MAX",
]
