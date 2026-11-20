"""Shared utilities for the R17 forward evaluation (forward-eval workstream).

Everything in this package is offline by default; the only live path is
``llm_forward.ForwardRound.model`` which appends to
``forward/evidence/call-ledger-forward.jsonl`` before the next call may start.

Write scope: ``outputs/experiments/r17-performance-efficiency/forward/**`` and
``scripts/r17_forward/**``.  Nothing here writes outside those two trees.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / part) for part in
                ("src", "scripts", "scripts/llm_research", "platform_sdk",
                 "platform_sdk/sdk")]

ROOT = REPO / "outputs/experiments/r17-performance-efficiency"
FORWARD = ROOT / "forward"
EVIDENCE = FORWARD / "evidence"
LEDGER = EVIDENCE / "call-ledger-forward.jsonl"
BASELINE = Path(os.environ["BASELINE_ROOT"]) if os.environ.get("BASELINE_ROOT") else None
DATA = Path(os.environ["ZHIXUN_DATA_ROOT"]) if os.environ.get("ZHIXUN_DATA_ROOT") else None
PUBLIC = REPO / "outputs/d0-1/baseline"

# The Lead's hard budget for this workstream (task-5 says <=24; the Lead's
# instruction for the model calls is <=20).  The stricter figure is enforced.
MAX_LOGICAL_CALLS = 20
MAX_BATCH_CALLS = 6
MODEL_27B = "Qwen/Qwen3.8-27B"
MODEL_4B = "Qwen/Qwen3.5-4B"

PRESETS = {
    "A": {"id": "r17_A_1ep_3e-3", "epochs": 1, "learning_rate": 0.003,
          "source": "platform_sdk/baselines/configs/A.json:step_presets.r17_default"},
    "B": {"id": "legacy_B_1ep_3e-4", "epochs": 1, "learning_rate": 0.0003,
          "source": "legacy production default (models/recipe-recommendation.json)"},
    "C": {"id": "r17_C_10ep_2e-4", "epochs": 10, "learning_rate": 0.0002,
          "source": "platform_sdk/baselines/configs/C.json:step_presets.r17_default"},
}
LEGACY_PRESETS = {
    "A": {"id": "legacy_A_1ep_3e-4", "epochs": 1, "learning_rate": 0.0003,
          "source": "pre-R17 production default"},
    "C": {"id": "legacy_C_1ep_2e-4", "epochs": 1, "learning_rate": 0.0002,
          "source": "pre-R17 production default"},
}
RECIPE_ID = "r6_boundary_hard"
LEARNING_RATES = {"A": 0.0003, "B": 0.0003, "C": 0.0002}
TASK_PROFILE = {"A": "A", "B": "B", "C": "C"}


# ---------------------------------------------------------------------------
# io / hashing
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def ensure_dirs() -> None:
    for path in (FORWARD, EVIDENCE, FORWARD / "runs", FORWARD / "evidence" / "calls"):
        path.mkdir(parents=True, exist_ok=True)


def now_local() -> str:
    return datetime.now().astimezone().isoformat()


class Timer:
    """Wall + CPU timer with peak-RSS sampling for one measured block."""

    def __init__(self) -> None:
        self.wall_start = time.monotonic()
        self.cpu_start = time.process_time()
        self._rss_start = rss_bytes()

    def stop(self) -> dict:
        return {
            "wall_seconds": round(time.monotonic() - self.wall_start, 6),
            "cpu_seconds": round(time.process_time() - self.cpu_start, 6),
            "rss_start_bytes": self._rss_start,
            "rss_after_bytes": rss_bytes(),
        }


def rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def peak_rss_snapshot() -> dict:
    try:
        import psutil

        info = psutil.Process().memory_info()
        return {"rss_bytes": int(info.rss), "peak_wset_bytes": int(getattr(info, "peak_wset", 0)),
                "vms_bytes": int(info.vms)}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# budget / ledger
# ---------------------------------------------------------------------------
def ledger_records() -> list:
    if not LEDGER.is_file():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def used_calls() -> int:
    return len(ledger_records())


def remaining_calls() -> int:
    return MAX_LOGICAL_CALLS - used_calls()


def append_ledger(record: dict) -> None:
    """Append one logical sampling call and fsync before anything else runs."""
    ensure_dirs()
    required = ("call_seq", "at", "batch", "arm", "task", "round", "label",
                "model_id", "max_tokens", "enable_thinking", "messages_sha256",
                "usage", "finish_reason", "latency_ms", "text_sha256", "error_code")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"ledger record missing fields: {missing}")
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({key: record[key] for key in required} |
                                {k: v for k, v in record.items() if k not in required},
                                ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    if used_calls() > MAX_LOGICAL_CALLS:
        raise RuntimeError(f"BUDGET_EXCEEDED: {used_calls()}/{MAX_LOGICAL_CALLS}")


def assert_live_enabled() -> None:
    if os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") != "1":
        raise SystemExit("ZHIXUN_LLM_ENABLE_LIVE != 1: refusing to make real gateway calls")


# ---------------------------------------------------------------------------
# platform projection paths (production evidence + gate contract)
# ---------------------------------------------------------------------------
def validation_path(task: str) -> Path:
    return PUBLIC / task / "public/validation.jsonl"


def train_projection_path(task: str) -> Path:
    """The host public train projection; only used where it is not a stream leak."""
    return PUBLIC / task / "public/train.jsonl"


def parent_checkpoint_path(task: str) -> Path:
    return PUBLIC / task / "checkpoint.npz"


def checkpoint_sha256(path: Path) -> str:
    from baselines.model import checkpoint_digest

    return checkpoint_digest(path)
