"""R32-P0 shared helpers: paths, robust IO, hashing, git access, record writing.

Stdlib only so it runs under any Python >= 3.9 (DSH python 3.12 / repo venv 3.11).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

# ---------------------------------------------------------------- paths
WORKTREE = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree")
R32 = WORKTREE / "r32-p0"
MAIN_ENGINE = Path(r"D:\zhixun-engine")
COMP_DIR = Path("D:/Users/1713810750/北京市“人工智能+”创新赛")
EXP_ROOTS = [
    MAIN_ENGINE / "outputs" / "experiments",
    WORKTREE / "outputs" / "experiments",
    MAIN_ENGINE / "outputs" / "r31-p12-worktree" ,
    MAIN_ENGINE / "outputs" / "r31-p2-worktree",
    MAIN_ENGINE / "outputs" / "r31-p3-worktree",
    MAIN_ENGINE / "outputs" / "r31-p4-worktree",
]
# canonical experiment run root (main worktree holds all historical run outputs)
PRIMARY_EXP_ROOT = MAIN_ENGINE / "outputs" / "experiments"
SWAN_PROJECTS = [
    "zhixun-momingqimiao-2026/zhixun-engine-pre",
    "zhixun-momingqimiao-2026/zhixun-engine",
]
VENV_PY = Path(r"D:\zhixun-engine\.venv\Scripts\python.exe")

RAW_DIR = R32 / "extraction"
DATA_DIR = R32 / "data"
KB_DIR = R32 / "kb"
DS_DIR = R32 / "datasets"
AUDIT_DIR = R32 / "audit"
SCHEMA_DIR = R32 / "schema"
REPORT_DIR = R32 / "report"
WORK_DIR = R32 / "work"


def ensure_dirs() -> None:
    for d in (RAW_DIR, DATA_DIR, KB_DIR, DS_DIR, AUDIT_DIR, REPORT_DIR, WORK_DIR,
              RAW_DIR / "local", RAW_DIR / "swanlab_qwen", RAW_DIR / "modern"):
        d.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- robust IO
def read_text(path: str | os.PathLike) -> str:
    p = Path(path)
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return p.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except OSError:
            return ""
    return p.read_bytes().decode("utf-8", errors="replace")


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    try:
        txt = read_text(path)
        if not txt.strip():
            return default
        return json.loads(txt)
    except (json.JSONDecodeError, OSError, ValueError):
        return default


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError:
        return


def write_json(path: str | os.PathLike, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def append_jsonl(path: str | os.PathLike, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------- hashing
def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20, limit: int | None = None) -> str | None:
    h = hashlib.sha256()
    total = 0
    try:
        with open(path, "rb") as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    break
                h.update(b)
                total += len(b)
                if limit and total >= limit:
                    break
    except OSError:
        return None
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def stable_uid(*parts: Any, prefix: str = "") -> str:
    raw = "|".join(str(p) for p in parts)
    return (prefix + hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16])


def rel(path: str | os.PathLike, base: Path | None = None) -> str:
    try:
        return str(Path(path).resolve().relative_to((base or MAIN_ENGINE).resolve()))
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------- git
def run_git(args: list[str], cwd: Path = MAIN_ENGINE, timeout: int = 120) -> str:
    cmd = ["git"] + args
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    out = proc.stdout
    for enc in ("utf-8", "gb18030"):
        try:
            return out.decode(enc)
        except UnicodeDecodeError:
            continue
    return out.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- round / task inference
ROUND_DIR_RE = re.compile(
    r"^(?P<fam>d\d(?:r\d+)?|r\d{1,2}(?:-[a-z0-9]+)?|d5r\d+|r3|r4|m0(?:\.5)?|batch9[^/]*|bc-[^/]*|next-stage[^/]*|second-trial[^/]*|swanlab-summary-sync|system)(?:[-_].*)?$",
    re.I,
)


def round_rindex(label: str | None) -> int | None:
    """Map a round label to a numeric index for ordering. D0=0, R1=1 ... R31=31."""
    if not label:
        return None
    s = str(label).upper().replace("_", "-")
    m = re.search(r"R(\d{1,2})", s)
    if m:
        return int(m.group(1))
    m = re.search(r"D(\d)(?:-(\d))?", s)
    if m:
        return int(m.group(1)) + (int(m.group(2)) / 10.0 if m.group(2) else 0)
    if s.startswith("M0.5"):
        return 0.5
    if s.startswith("M0"):
        return 0.0
    if s.startswith("BATCH9") or s.startswith("BC-"):
        return 14.0
    return None


def infer_round_from_path(path: str | os.PathLike) -> tuple[str | None, str | None]:
    """Infer (round_label, task) from a path under outputs/experiments."""
    p = str(path).replace("\\", "/")
    m = re.search(r"/outputs/experiments/([^/]+)(?:/([^/]+))?", p)
    if not m:
        return None, None
    fam = m.group(1)
    low = fam.lower()
    idx = None
    if low.startswith("d5r"):
        idx = 5
    elif low.startswith("d0"):
        idx = 0
    elif low.startswith("d1"):
        idx = 1
    elif low.startswith("d2"):
        idx = 2
    elif low.startswith("d3"):
        idx = 3
    elif low.startswith("d4"):
        idx = 4
    elif low.startswith("d5"):
        idx = 5
    elif re.match(r"r\d+", low):
        idx = int(re.match(r"r(\d+)", low).group(1))
    elif low.startswith("llm-harness-ablation"):
        idx = 14
    elif low.startswith("bc-") or low.startswith("batch9"):
        idx = 14
    elif low.startswith("r15"):
        idx = 15
    label = f"D{idx}" if idx is not None and idx <= 13 and low.startswith("d") else (f"R{idx}" if idx is not None else None)
    if idx == 5 and low.startswith("d5r"):
        label = low.split("-")[0].upper()
    # rough task inference
    task = None
    seg = p.lower()
    if re.search(r"bearing", seg) or re.search(r"\bb[-_/]r\d", seg) or re.search(r"r25-b\d", seg):
        task = "B"
    if re.search(r"engine", seg) or re.search(r"\bc[-_/]r\d", seg) or re.search(r"r25-c\d", seg):
        task = "C"
    if re.search(r"gas", seg) or re.search(r"\ba[-_/]r\d", seg):
        task = "A"
    return label, task


PROTOCOL_MARKERS = {
    "R20_high_utilization": ["R20 high-utilization", "high_utilization", "r20-replay", "R20 protocol", "R20 数据协议"],
    "pre_R20_legacy": ["legacy", "R19", "round13", "round12", "pre-R20"],
}


def infer_protocol(text_blob: str) -> str:
    t = text_blob or ""
    if any(k in t for k in ("high_utilization", "high-utilization", "R20 high", "R20-high")):
        return "R20_high_utilization"
    if "locked_terminal" in t and "NEVER_OPEN" in t:
        return "R20_high_utilization"
    if any(k in t for k in ("d5r", "round13", "round12", "legacy_protocol", "R19")):
        return "pre_R20_legacy"
    return "unknown"


def file_kind(path: str | os.PathLike) -> str:
    p = Path(path)
    name = p.name.lower()
    if name in ("rounds.jsonl", "events.jsonl", "history.jsonl"):
        return "trajectory_log"
    if name.endswith(".sqlite"):
        return "ledger"
    if name in ("completed.json", "run.json", "frozen-config.json", "preregistered.json",
                "aggregate-audit.json", "audited-trajectories.json", "specialty-eval.json",
                "manifest.json", "training.json", "decision.json", "summary.json",
                "experiment.json", "preregistration.json"):
        return "run_record"
    if name.endswith(".md"):
        return "report"
    if name.endswith((".npz", ".joblib", ".pkl", ".ckpt", ".pt", ".onnx", ".zip", ".tar", ".gz")):
        return "artifact"
    if name.endswith((".json", ".jsonl")):
        return "json_data"
    if name.endswith((".log", ".txt", ".out")):
        return "log"
    if name.endswith((".py", ".ps1", ".sh", ".yml", ".yaml", ".toml", ".cfg", ".ini")):
        return "code"
    if name.endswith((".csv", ".parquet", ".npy", ".pkl")):
        return "dataset"
    if name.endswith((".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp")):
        return "image"
    return "other"


def record(kind: str, record_id: str, **fields: Any) -> dict:
    base = {
        "record_id": record_id,
        "kind": kind,
        "source_system": fields.pop("source_system", "local_fs"),
        "round": fields.pop("round", None),
        "round_index": fields.pop("round_index", None),
        "task": fields.pop("task", None),
        "source_refs": fields.pop("source_refs", []),
        "derivation": fields.pop("derivation", "unknown"),
        "derived_at": fields.pop("derived_at", now_iso()),
        "confidence": fields.pop("confidence", 1.0),
        "extra": fields.pop("extra", {}),
    }
    base.update(fields)
    return base


def main() -> None:  # pragma: no cover
    ensure_dirs()
    print(json.dumps({"worktree": str(WORKTREE), "r32": str(R32), "now": now_iso()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
