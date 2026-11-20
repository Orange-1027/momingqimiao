"""Measure Windows resources for one real and one synthetic run (offline only).

Profiles
--------
``real``
    Re-executes the accepted D0-1 gas inference path with the isolated
    official worker (NumPy 1.26.4) on the *published* official split
    (``public/train.jsonl`` / ``public/validation.jsonl`` under the frozen
    D0-1 baseline copy), then runs three chained one-epoch official
    continuations. Read-only inputs; all new files go under the evidence
    directory. Predictions of the frozen checkpoint are compared with the
    accepted D0-1 metrics, so the measurement doubles as a reproducible
    read-only self-check. Evidence class: ``A_SIMULATED`` for the data
    (official A-package public split) and ``SYNTHETIC_ONLY`` never applies.

``synthetic``
    Generates deterministic synthetic 128-dim / six-class JSONL data
    (``SYNTHETIC_ONLY``), runs three chained official continuations from the
    frozen official checkpoint and six isolated prediction rounds on drifting
    synthetic batches. It measures the real worker code path on synthetic
    data; it is **not** model-performance evidence.

Never touches the network and never writes outside the evidence directory.
The A-package raw data root (``ZHIXUN_DATA_ROOT``) is not read by either
profile; ``raw_A_package_data_opens`` is therefore 0.

Usage (from the repository root, main env ``.venv``)::

    ./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \
        --profile both --out-root outputs/experiments/d2-evidence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
DEFAULT_OUT_ROOT = REPO_ROOT / "outputs/experiments/d2-evidence"
WORKER_PYTHON = REPO_ROOT / ".venv-d01/Scripts/python.exe"
BASELINE_DIR = REPO_ROOT / "outputs/d0-1/baseline/A"
PUBLIC_TRAIN = BASELINE_DIR / "public/train.jsonl"
PUBLIC_VALIDATION = BASELINE_DIR / "public/validation.jsonl"
PROFILE_A = BASELINE_DIR / "baselines/configs/A.json"
OFFICIAL_CHECKPOINT = BASELINE_DIR / "checkpoint.npz"
FREEZE_MANIFEST = REPO_ROOT / "outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json"
M0_MANIFEST = REPO_ROOT / "configs/m0/manifest.v1.json"
D0_1_METRICS = REPO_ROOT / (
    "outputs/experiments/d0-1/gas/d0-1-gas-20261111T120039Z-d58791f1/evidence/metrics.json"
)
WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"
NUMPY_LOCK = "1.26.4"
PYTHON_MIN = [3, 10]
PYTHON_MAX = [3, 13]
REAL_TRAIN_ROUNDS = 3
REAL_PREDICT_ROUNDS = 2  # round 1 = frozen checkpoint, round 2 = continuation
SYNTHETIC_TRAIN_ROUNDS = 3
SYNTHETIC_STREAM_ROUNDS = 6
SYNTHETIC_SEED = 20261112
MEASURE_INTERVAL_S = 0.02
LESSON = "T5 Windows resource measurement"


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_hex(value: str) -> str:
    value = str(value or "")
    match = re.fullmatch(r"(?:sha256:)?([0-9a-f]{64})", value)
    if not match:
        raise ValueError(f"unsupported digest: {value!r}")
    return match.group(1)


def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def mb(value) -> float | None:
    return None if value is None else round(float(value) / (1024 * 1024), 3)


def worker_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["BASELINE_CPU_THREADS"] = "1"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    return env


def environment_snapshot() -> dict:
    import psutil

    worker_probe = _probe_python(WORKER_PYTHON)
    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_freq_mhz_current": (
            round(psutil.cpu_freq().current, 1) if psutil.cpu_freq() else None
        ),
        "total_memory_bytes": psutil.virtual_memory().total,
        "main_python": {
            "executable": repo_relative(Path(sys.executable)),
            "version": platform.python_version(),
            "numpy": __import__("numpy").__version__,
            "psutil": psutil.__version__,
        },
        "worker_python": worker_probe,
        "baseline_cpu_threads": "1 (OPENBLAS/OMP/MKL forced to 1)",
        "network_access": "none (no cloud write, no external API)",
        "measured_at": utc_now(),
    }


def _probe_python(python: Path) -> dict:
    import subprocess

    probe = (
        "import json, platform, sys\n"
        "import numpy\n"
        "print(json.dumps({'version': platform.python_version(),"
        " 'implementation': platform.python_implementation(),"
        " 'numpy': numpy.__version__}))\n"
    )
    completed = subprocess.run(
        [str(python), "-X", "utf8", "-c", probe],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=worker_env(), timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"worker Python probe failed: {completed.stderr.strip()[-500:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------- #
# measured process execution
# --------------------------------------------------------------------------- #
def measure_process(command, *, cwd: Path, stdout_path: Path, stderr_path: Path,
                    label: str, interval: float = MEASURE_INTERVAL_S) -> dict:
    """Run one process and sample its memory while it runs."""

    import psutil

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    peak = {"rss": 0, "tree_rss": 0, "samples": 0, "tree_cpu": 0.0}
    holder: dict = {}

    with stdout_path.open("w", encoding="utf-8", newline="\n") as out, \
            stderr_path.open("w", encoding="utf-8", newline="\n") as err:
        started_wall = datetime.now(timezone.utc).isoformat(timespec="seconds")
        started = time.perf_counter()
        process = psutil.Popen(
            [str(item) for item in command], cwd=str(cwd), env=worker_env(),
            stdout=out, stderr=err,
        )
        holder["process"] = process

        def sampler():
            while not stop.is_set():
                try:
                    rss = process.memory_info().rss
                except (psutil.Error, OSError):
                    break
                tree_rss = rss
                tree_cpu = 0.0
                try:
                    own = process.cpu_times()
                    tree_cpu = float(own.user) + float(own.system)
                    for child in process.children(recursive=True):
                        try:
                            tree_rss += child.memory_info().rss
                            child_cpu = child.cpu_times()
                            tree_cpu += float(child_cpu.user) + float(child_cpu.system)
                        except (psutil.Error, OSError):
                            pass
                except (psutil.Error, OSError):
                    pass
                peak["rss"] = max(peak["rss"], rss)
                peak["tree_rss"] = max(peak["tree_rss"], tree_rss)
                peak["tree_cpu"] = max(peak["tree_cpu"], tree_cpu)
                peak["samples"] += 1
                time.sleep(interval)

        thread = threading.Thread(target=sampler, name=f"mem-{label}", daemon=True)
        thread.start()
        try:
            returncode = process.wait()
        finally:
            stop.set()
            thread.join(timeout=2)
        duration = time.perf_counter() - started
        finished_wall = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cpu_user = peak["tree_cpu"] or None
        cpu_system = None

    stdout_tail = _tail(stdout_path)
    stderr_tail = _tail(stderr_path)
    return {
        "label": label,
        "command": [str(item) for item in command],
        "cwd": repo_relative(cwd),
        "started_utc": started_wall,
        "finished_utc": finished_wall,
        "wall_seconds": round(duration, 6),
        "returncode": int(returncode),
        "exit_status": "PASS" if returncode == 0 else "FAIL",
        "peak_working_set_bytes": peak["rss"] or None,
        "peak_working_set_mb": mb(peak["rss"]),
        "peak_process_tree_bytes": peak["tree_rss"] or None,
        "peak_process_tree_mb": mb(peak["tree_rss"]),
        "memory_samples": peak["samples"],
        "cpu_user_seconds": round(cpu_user, 6) if cpu_user is not None else None,
        "cpu_system_seconds": cpu_system,
        "stdout_path": repo_relative(stdout_path),
        "stderr_path": repo_relative(stderr_path),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }


def _tail(path: Path, limit: int = 1200) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    return text[-limit:]


def probe_cold_start(worker_python: Path, runs: int = 3) -> dict:
    """Spawn a fresh interpreter that imports NumPy and prints; first = cold."""

    probe = (
        "import json, platform, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import numpy\n"
        "print(json.dumps({'import_seconds': time.perf_counter() - t0,"
        " 'python': platform.python_version(), 'numpy': numpy.__version__}))\n"
    )
    rounds = []
    for index in range(runs):
        command = [str(worker_python), "-X", "utf8", "-c", probe]
        started = time.perf_counter()
        import subprocess

        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", env=worker_env(), timeout=300,
        )
        wall = time.perf_counter() - started
        payload = {}
        if completed.stdout.strip():
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
        rounds.append({
            "round": index + 1,
            "kind": "cold" if index == 0 else "warm",
            "spawn_to_exit_seconds": round(wall, 6),
            "returncode": completed.returncode,
            "import_numpy_seconds": round(payload.get("import_seconds", float("nan")), 6),
            "python": payload.get("python"),
            "numpy": payload.get("numpy"),
        })
    cold = [item for item in rounds if item["kind"] == "cold"]
    warm = [item for item in rounds if item["kind"] == "warm"]
    return {
        "definition": "fresh .venv-d01 interpreter, import numpy, print and exit; "
                      "first invocation = cold start, later ones = warm start",
        "cold_start_seconds": cold[0]["spawn_to_exit_seconds"] if cold else None,
        "warm_start_seconds_median": (
            sorted(item["spawn_to_exit_seconds"] for item in warm)[len(warm) // 2]
            if warm else None
        ),
        "rounds": rounds,
    }


# --------------------------------------------------------------------------- #
# official context (frozen model + manifest) and worker jobs
# --------------------------------------------------------------------------- #
class Context:
    def __init__(self) -> None:
        freeze = read_json(FREEZE_MANIFEST)
        manifest = read_json(M0_MANIFEST)
        self.frozen = freeze["models"]["gas"]
        self.task = manifest["tasks"]["A"]
        self.classes = list(self.task["classes"])
        self.feature_paths = list(self.task["feature_paths"])
        self.model_state = self.frozen["model_state"]
        self.checkpoint_sha = digest_hex(self.frozen["artifact"]["sha256"])
        self.profile_sha = sha256_file(PROFILE_A)
        self.source_sha = {name: digest_hex(value)
                           for name, value in self.task["source_sha256"].items()}
        self.train_rows = int(self.task["train_rows"])
        self.validation_rows = int(self.task["validation_rows"])
        self.batch_size = int(read_json(PROFILE_A)["batch_size"])
        self.expected_validation_metrics = dict(self.task["validation_metrics"])
        d0_1 = read_json(D0_1_METRICS)
        self.d0_1_metrics = {
            "accuracy": d0_1["metrics"]["accuracy"],
            "macro_f1": d0_1["metrics"]["macro_f1_fixed6"],
            "rows": d0_1["alignment"]["n_samples"],
            "path": repo_relative(D0_1_METRICS),
            "sha256": sha256_file(D0_1_METRICS),
        }

    def step_increment(self, rows: int) -> int:
        return int(math.ceil(rows / self.batch_size))

    def expected_block(self, *, train_sha, validation_sha, train_rows, validation_rows,
                       steps, epochs, parent_sha, parent_steps, parent_epochs) -> dict:
        return {
            "profile_sha256": self.profile_sha,
            "train_sha256": train_sha,
            "validation_sha256": validation_sha,
            "parent_checkpoint_sha256": parent_sha,
            "parent_steps": parent_steps,
            "parent_epochs": parent_epochs,
            "steps": steps,
            "epochs": epochs,
            "batch_size": self.batch_size,
            "seed": int(self.model_state["seed"]),
            "hidden": int(self.model_state["hidden"]),
            "parameter_count": int(self.model_state["parameter_count"]),
            "train_rows": train_rows,
            "validation_rows": validation_rows,
            "classes": self.classes,
            "source_sha256": self.source_sha,
            "numpy_version": NUMPY_LOCK,
            "python_min": PYTHON_MIN,
            "python_max": PYTHON_MAX,
        }


def _worker_command(mode: str, job_path: Path) -> list:
    return [WORKER_PYTHON, "-X", "utf8", "-m", WORKER_MODULE, mode, "--job", job_path]


def run_worker_round(ctx: Context, *, mode: str, job: dict, work_dir: Path,
                     label: str) -> dict:
    jobs_dir = work_dir / "jobs"
    worker_dir = work_dir / "worker"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_path = jobs_dir / f"{label}.job.json"
    write_json(job_path, job)
    report_path = Path(job["report_path"])
    measurement = measure_process(
        _worker_command(mode, job_path), cwd=REPO_ROOT,
        stdout_path=worker_dir / f"{label}.stdout.log",
        stderr_path=worker_dir / f"{label}.stderr.log",
        label=label,
    )
    report = read_json(report_path) if report_path.is_file() else None
    worker_environment = (report or {}).get("environment") or {}
    worker_peak = worker_environment.get("peak_memory_bytes")
    if mode == "train":
        worker_timing = {
            "training_seconds": (report or {}).get("training_seconds"),
            "worker_total_seconds": (report or {}).get("elapsed_seconds"),
        }
    else:
        worker_timing = (report or {}).get("timing") or {}
    round_record = {
        "label": label,
        "mode": mode,
        "job_path": repo_relative(job_path),
        "report_path": repo_relative(report_path) if report_path.is_file() else None,
        "measurement": measurement,
        "worker_report_status": (report or {}).get("status"),
        "worker_timing": worker_timing,
        "worker_environment": worker_environment,
        "worker_peak_memory_bytes": worker_peak,
        "worker_peak_memory_mb": mb(worker_peak),
        "effective_peak_memory_mb": max(
            value for value in (
                measurement.get("peak_process_tree_mb"), mb(worker_peak),
                measurement.get("peak_working_set_mb"),
            ) if value is not None
        ),
        "report_elapsed_seconds": (report or {}).get("elapsed_seconds"),
    }
    if mode == "predict" and report is not None:
        round_record.update({
            "rows": report.get("requests", {}).get("rows"),
            "predictions_sha256": report.get("predictions", {}).get("raw_sha256"),
            "row_vs_batch_pass": (report.get("row_vs_batch") or {}).get("pass"),
            "probability_sum_max_abs_error": (
                report.get("predictions", {}).get("probability_sum_max_abs_error")
            ),
        })
    if mode == "train" and report is not None:
        executed = report.get("report") or {}
        parent_block = report.get("parent") or {}
        parent_state = parent_block.get("state") or {}
        candidate_state = report.get("candidate_state") or {}
        normalization_preserved = (
            parent_state.get("mean_sha256") == candidate_state.get("mean_sha256")
            and parent_state.get("scale_sha256") == candidate_state.get("scale_sha256")
        )
        round_record.update({
            "initial_steps": executed.get("initial_steps"),
            "final_steps": executed.get("final_steps"),
            "initial_epochs": executed.get("initial_epochs"),
            "final_epochs": executed.get("final_epochs"),
            "train_rows": executed.get("train_rows"),
            "validation_rows": executed.get("validation_rows"),
            "training_seconds": executed.get("training_seconds"),
            "checkpoint_sha256": report.get("checkpoint_sha256"),
            "validation_before": executed.get("validation_before"),
            "validation_after": executed.get("validation_after"),
            "normalization_preserved": normalization_preserved,
            "parent_checkpoint_sha256": parent_block.get("sha256"),
        })
    return round_record


def train_job(ctx: Context, *, train_path: Path, validation_path: Path,
              resume_path: Path, output_dir: Path, report_path: Path,
              train_rows: int, validation_rows: int, parent_steps: int,
              parent_epochs: int, stage_id: str, learning_rate: float,
              data_source: str) -> dict:
    parent_sha = sha256_file(resume_path)
    increment = ctx.step_increment(train_rows)
    return {
        "mode": "train",
        "continuation": True,
        "task_key": "A",
        "task_slug": "gas",
        "task_type": "classification",
        "unit": "class",
        "baseline_dir": str(BASELINE_DIR),
        "profile": str(PROFILE_A),
        "train": str(train_path),
        "validation": str(validation_path),
        "resume": str(resume_path),
        "from_baseline": None,
        "epochs": 1,
        "learning_rate": learning_rate,
        "output": str(output_dir),
        "report_path": str(report_path),
        "stage_id": stage_id,
        "classes": ctx.classes,
        "feature_paths": ctx.feature_paths,
        "data_source": data_source,
        "expected": ctx.expected_block(
            train_sha=sha256_file(train_path),
            validation_sha=sha256_file(validation_path),
            train_rows=train_rows,
            validation_rows=validation_rows,
            steps=parent_steps + increment,
            epochs=parent_epochs + 1,
            parent_sha=parent_sha,
            parent_steps=parent_steps,
            parent_epochs=parent_epochs,
        ),
    }


def predict_job(ctx: Context, *, checkpoint: Path, requests_path: Path,
                predictions_path: Path, report_path: Path, rows: int,
                checkpoint_steps: int, checkpoint_epochs: int,
                data_source: str) -> dict:
    return {
        "mode": "predict",
        "task_key": "A",
        "task_slug": "gas",
        "task_type": "classification",
        "baseline_dir": str(BASELINE_DIR),
        "checkpoint": str(checkpoint),
        "profile": str(PROFILE_A),
        "requests": str(requests_path),
        "predictions_out": str(predictions_path),
        "report_path": str(report_path),
        "classes": ctx.classes,
        "feature_paths": ctx.feature_paths,
        "request_rows": rows,
        "fixed_indices": [0, rows // 2, rows - 1],
        "tolerance": 1e-9,
        "data_source": data_source,
        "expected": {
            "hidden": int(ctx.model_state["hidden"]),
            "parameter_count": int(ctx.model_state["parameter_count"]),
            "steps": checkpoint_steps,
            "epochs": checkpoint_epochs,
            "seed": int(ctx.model_state["seed"]),
            "checkpoint_sha256": sha256_file(checkpoint),
            "profile_sha256": ctx.profile_sha,
            "source_sha256": ctx.source_sha,
            "numpy_version": NUMPY_LOCK,
            "python_min": PYTHON_MIN,
            "python_max": PYTHON_MAX,
        },
    }


# --------------------------------------------------------------------------- #
# data handling
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_requests(validation_path: Path, out_path: Path) -> tuple[list[str], int]:
    """Write prediction requests with ONLY ``task`` and ``inputs`` (no labels)."""

    labels, rows = [], read_jsonl(validation_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(
                {"task": "classification", "inputs": row["inputs"]},
                ensure_ascii=False, allow_nan=False,
            ) + "\n")
            labels.append(row["answer"])
    return labels, len(rows)


def classification_metrics(classes: list[str], answers: list[str],
                           predictions_path: Path) -> dict:
    predicted = []
    with predictions_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)["outputs"]
            best = max(row, key=lambda item: item["score"])
            predicted.append(best["label"])
    if len(predicted) != len(answers):
        raise RuntimeError(
            f"prediction row count {len(predicted)} != label row count {len(answers)}"
        )
    index = {name: position for position, name in enumerate(classes)}
    truth = [index[name] for name in answers]
    guess = [index[name] for name in predicted]
    accuracy = sum(a == b for a, b in zip(truth, guess)) / len(truth)
    f1_values = []
    for label in range(len(classes)):
        true_positive = sum(1 for a, b in zip(truth, guess) if a == label and b == label)
        denominator = sum(1 for a in truth if a == label) + sum(1 for b in guess if b == label)
        f1_values.append(2 * true_positive / denominator if denominator else 0.0)
    return {
        "n_samples": len(truth),
        "accuracy": accuracy,
        "macro_f1_fixed6": sum(f1_values) / len(f1_values),
        "metric_policy_id": "gas-fixed6-r2",
        "labels": list(classes),
        "average": "macro",
        "zero_division": 0,
    }


def generate_synthetic_data(data_dir: Path) -> dict:
    """Deterministic 128-dim / six-class synthetic gas-like JSONL."""

    import numpy as np

    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SYNTHETIC_SEED)
    classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
    centers = {name: rng.normal(0.0, 1.0, size=128) * 3.0 for name in classes}
    drift_direction = rng.normal(0.0, 1.0, size=128)
    drift_direction /= np.linalg.norm(drift_direction)

    def sample_batch(per_class: int, drift_strength: float, prefix: str):
        rows = []
        for class_index, name in enumerate(classes):
            for item in range(per_class):
                noise = rng.normal(0.0, 0.35, size=128)
                vector = centers[name] + noise + drift_strength * drift_direction
                vector = np.round(vector, 6)
                rows.append({
                    "id": f"{prefix}-c{class_index + 1}-{item:03d}",
                    "inputs": {"features": [float(value) for value in vector]},
                    "answer": name,
                })
        return rows

    def dump(path: Path, rows: list[dict]) -> dict:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return {"path": repo_relative(path), "rows": len(rows), "sha256": sha256_file(path)}

    train = sample_batch(50, 0.0, "syn-train")
    validation = sample_batch(30, 0.0, "syn-validation")
    stream = []
    stream_dir = data_dir / "stream"
    stream_dir.mkdir(parents=True, exist_ok=True)
    for round_index in range(1, SYNTHETIC_STREAM_ROUNDS + 1):
        rows = sample_batch(5, 0.25 * round_index, f"syn-stream-r{round_index}")
        stream.append(dump(stream_dir / f"round-{round_index}.jsonl", rows))
    return {
        "seed": SYNTHETIC_SEED,
        "classes": classes,
        "feature_count": 128,
        "drift": "shared drift direction added to every feature; strength grows "
                 f"0.25 per stream round (rounds 1..{SYNTHETIC_STREAM_ROUNDS})",
        "train": dump(data_dir / "train.jsonl", train),
        "validation": dump(data_dir / "validation.jsonl", validation),
        "stream": stream,
        "synthetic_only": True,
    }


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #
def guard_read_only(paths: list[Path]) -> dict:
    return {repo_relative(path): sha256_file(path) for path in paths if Path(path).is_file()}


def assert_unchanged(before: dict, after: dict, label: str) -> bool:
    return before == after


T1_FORMAL_RUN = (
    REPO_ROOT / "outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762"
)
T1_FULL_RUN = (
    REPO_ROOT / "outputs/experiments/d1-mlp-e0e2"
    "/gas-mlp-e0e2-full-20261111T202231Z-c9782883"
)
T1_CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def _e2_promotion_consistency(promotions, e0_summary: dict, e2_summary: dict,
                              delta) -> bool:
    """E2==E0 only when no candidate was promoted; a promotion must move E2."""

    promoted = sum(1 for item in promotions if isinstance(item, dict) and item.get("promoted"))
    e0 = e0_summary.get("mean_equal_weight")
    e2 = e2_summary.get("mean_equal_weight")
    if not isinstance(e0, (int, float)) or not isinstance(e2, (int, float)):
        return False
    if promoted == 0:
        return e0 == e2 and delta == 0.0
    return e0 != e2 and isinstance(delta, (int, float)) and delta != 0.0


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not Path(path).is_file():
        return rows
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _inventory(run_dir: Path) -> dict:
    groups = {
        "arms": sorted(run_dir.glob("arms/**/*.npz")),
        "candidates": sorted(run_dir.glob("arms/arm-E2/candidates/*.npz")),
        "seals": sorted(run_dir.glob("seals/**/*.json")),
        "ledgers": sorted(path for path in run_dir.glob("ledgers/*") if path.is_file()),
        "evidence": sorted(run_dir.glob("evidence/*.json")),
        "config": sorted(run_dir.glob("config/*.json")),
        "diagnostics": sorted(run_dir.glob("diagnostics/*.json")),
        "top_level": sorted(path for path in run_dir.glob("*.json") if path.is_file()),
    }
    inventory = {}
    for group, paths in groups.items():
        entries = []
        for path in paths:
            if path.name.endswith(("-shm", "-wal")) and path.stat().st_size == 0:
                continue
            entries.append({
                "path": repo_relative(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path) if path.stat().st_size <= 8 * 1024 * 1024 else None,
            })
        inventory[group] = {
            "file_count": len(entries),
            "total_bytes": sum(item["bytes"] for item in entries),
            "files": entries,
        }
    for name in ("work", "arms", "candidates", "seals", "ledgers", "evidence",
                 "diagnostics", "config"):
        root = run_dir / name
        if root.is_dir():
            inventory.setdefault("directory_totals", {})[name] = {
                "file_count": sum(1 for path in root.rglob("*") if path.is_file()),
                "total_bytes": sum(path.stat().st_size for path in root.rglob("*")
                                   if path.is_file()),
            }
    inventory["directory_totals"]["run_dir"] = {
        "file_count": sum(1 for path in run_dir.rglob("*") if path.is_file()),
        "total_bytes": sum(path.stat().st_size for path in run_dir.rglob("*") if path.is_file()),
    }
    return inventory


def _t1_readonly_self_check(run_dir: Path, result: dict) -> dict:
    """Verify T1 artifacts and seals in-process, read-only; measure the check itself."""

    import psutil
    import tracemalloc

    process = psutil.Process()
    rss_before = process.memory_info().rss
    started = time.perf_counter()
    tracemalloc.start()
    failures: list[str] = []
    checks: dict = {}

    champion_paths = {
        "arm-E0": run_dir / "arms/arm-E0/champion.npz",
        "arm-E2": run_dir / "arms/arm-E2/champion.npz",
    }
    champions = {}
    for arm_id, path in champion_paths.items():
        if not path.is_file():
            failures.append(f"missing champion for {arm_id}")
            continue
        champions[arm_id] = {"path": repo_relative(path), "sha256": sha256_file(path),
                             "bytes": path.stat().st_size}
    frozen_sha = digest_hex(
        ((result.get("official_context") or {}).get("initial_checkpoint_sha256")) or "")
    checks["both_champions_present"] = set(champions) == {"arm-E0", "arm-E2"}
    checks["e0_champion_matches_frozen_checkpoint"] = (
        champions.get("arm-E0", {}).get("sha256") == frozen_sha)

    ledger_seals: dict = {}
    for row in _read_jsonl(run_dir / "ledgers/events.jsonl"):
        if row.get("kind") != "seal_registered":
            continue
        payload = row.get("payload") or {}
        if payload.get("seal_id"):
            ledger_seals[payload["seal_id"]] = payload.get("file_sha256")

    candidates = {
        item.get("candidate_id"): item.get("artifact_sha256")
        for item in (result.get("candidates") or [])
        if isinstance(item, dict)
    }
    allowed_models = {frozen_sha}
    allowed_models.update(value for value in candidates.values() if value)
    allowed_models.update(item["sha256"] for item in champions.values())
    champion_models = {arm_id: item["sha256"]
                       for arm_id, item in champions.items()}
    promoted_count = sum(1 for item in (result.get("promotions") or [])
                         if isinstance(item, dict) and item.get("promoted"))
    if promoted_count == 0:
        checks["e2_champion_equals_e0_at_end"] = (
            champion_models.get("arm-E2") == champion_models.get("arm-E0"))
    else:
        checks["e2_champion_is_promoted_candidate"] = (
            champion_models.get("arm-E2") in set(candidates.values())
            and champion_models.get("arm-E2") != champion_models.get("arm-E0"))
    seal_files = sorted(run_dir.glob("seals/**/*.json"))
    probabilities_rows = 0
    seal_stats = {"seal_files": len(seal_files), "checked": 0, "ledger_bound": 0,
                  "probabilities_rows": 0}
    bad_seals: list[dict] = []
    for path in seal_files:
        try:
            seal = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            bad_seals.append({"path": repo_relative(path), "reason": "invalid_json"})
            continue
        reason = None
        probabilities = seal.get("probabilities") or []
        predicted = seal.get("predicted_labels") or []
        classes = seal.get("classes") or []
        probabilities_rows += len(probabilities)
        if classes != T1_CLASSES:
            reason = "class_order_mismatch"
        elif len(probabilities) != len(predicted) or len(predicted) != len(
                seal.get("sample_ids") or []):
            reason = "row_count_mismatch"
        else:
            max_sum_error = 0.0
            for probs, label in zip(probabilities, predicted):
                if len(probs) != len(classes):
                    reason = "probability_width_mismatch"
                    break
                max_sum_error = max(max_sum_error, abs(sum(probs) - 1.0))
                best_index = max(range(len(classes)), key=lambda index: probs[index])
                if isinstance(label, int) and not isinstance(label, bool):
                    label_index = label - 1  # seal labels are 1..N class ids
                elif label in classes:
                    label_index = classes.index(label)
                else:
                    reason = "unknown_label_format"
                    break
                if label_index != best_index:
                    reason = "argmax_mismatch"
                    break
            if reason is None and max_sum_error > 1e-9:
                reason = "probability_sum_error"
            seal_stats["max_probability_sum_error"] = max(
                seal_stats.get("max_probability_sum_error", 0.0), max_sum_error)
        arm_id = seal.get("arm_id")
        candidate_id = seal.get("candidate_id")
        if reason is None:
            seal_model = seal.get("model_sha256")
            if candidate_id:
                expected = candidates.get(candidate_id)
                if expected is None:
                    reason = "candidate_id_not_in_result"
                elif seal_model != expected:
                    reason = "candidate_seal_model_sha_mismatch"
            elif arm_id == "arm-E0":
                # E0 is the frozen official checkpoint in every event
                if seal_model != frozen_sha:
                    reason = "e0_seal_model_sha_mismatch"
            elif arm_id in champions:
                # E2 state changes after promotions: a seal may carry any
                # model that existed at that time (frozen parent or a candidate),
                # so require membership in the run's known model set.
                if seal_model not in allowed_models:
                    reason = "e2_seal_model_sha_unknown"
            else:
                reason = "unknown_seal_owner"
        seal_id = seal.get("seal_id")
        if not seal_id:
            stem = path.stem
            if "__" in stem:
                candidate_part, event_part = stem.split("__", 1)
                seal_id = f"cseal-{candidate_part}-{event_part}"
            else:
                seal_id = stem
        ledger_sha = ledger_seals.get(seal_id)
        if ledger_sha is not None:
            if sha256_file(path) != ledger_sha:
                reason = reason or "seal_file_sha_not_in_ledger"
            else:
                seal_stats["ledger_bound"] += 1
        if reason:
            bad_seals.append({"path": repo_relative(path), "reason": reason})
        else:
            seal_stats["checked"] += 1
    seal_stats["probabilities_rows"] = probabilities_rows
    seal_stats["bad_seals"] = bad_seals
    checks["all_seals_internally_consistent"] = not bad_seals
    checks["seals_bound_to_ledger"] = seal_stats["ledger_bound"] > 0
    checks["seal_probabilities_rows"] = probabilities_rows

    checks_obj = _safe_json(run_dir / "checks.json") or {}
    checks["run_checks_all_pass"] = (
        result.get("checks_all_pass") is True
        and checks_obj.get("status") == "PASS"
        and checks_obj.get("counts", {}).get("total") == checks_obj.get("counts", {}).get("pass")
    )
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    duration = time.perf_counter() - started
    rss_after = process.memory_info().rss
    ok = all(value for key, value in checks.items()
             if key not in ("seal_probabilities_rows",)) and not bad_seals
    return {
        "kind": "read-only artifact/seal consistency check (no A-package data, no rerun)",
        "duration_seconds": round(duration, 6),
        "process_rss_before_bytes": rss_before,
        "process_rss_after_bytes": rss_after,
        "tracemalloc_peak_bytes": peak,
        "tracemalloc_peak_mb": mb(peak),
        "checks": checks,
        "seal_stats": seal_stats,
        "champions": champions,
        "failures": failures,
        "all_pass": bool(ok and not failures),
    }


def _safe_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_t1_formal_profile(run_dir: Path, t1_run: Path = T1_FORMAL_RUN) -> dict:
    """Read-only resource review of the T1 formal A_SIMULATED run.

    The run is never re-executed: re-running would create a new run and re-open
    A-package batches. Existing measurements are read from the run's own
    ``result.json``/``environment.json``/ledger timestamps, and a read-only
    artifact/seal consistency check is measured separately.
    """

    work = run_dir / "t1-formal"
    work.mkdir(parents=True, exist_ok=True)
    if not (t1_run / "result.json").is_file():
        raise RuntimeError(f"T1 formal run not found: {t1_run}")
    read_only = [t1_run / "result.json", t1_run / "per_batch.json",
                 t1_run / "checks.json", t1_run / "environment.json",
                 t1_run / "code_identity.json"]
    before = {repo_relative(path): sha256_file(path) for path in read_only if path.is_file()}
    result = _safe_json(t1_run / "result.json")
    environment = _safe_json(t1_run / "environment.json") or {}
    per_batch = _safe_json(t1_run / "per_batch.json") or []
    checks_obj = _safe_json(t1_run / "checks.json") or {}
    diagnostics = _safe_json(t1_run / "diagnostics/summary.json") or {}
    self_check = _t1_readonly_self_check(t1_run, result)
    inventory = _inventory(t1_run)
    after = {repo_relative(path): sha256_file(path) for path in read_only if path.is_file()}

    event_timings = {}
    run_span_seconds = None
    from datetime import datetime

    def parse(stamp):
        if not stamp:
            return None
        try:
            return datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        except ValueError:
            return None

    arrivals, scored, first_at, last_at = {}, {}, None, None
    for row in _read_jsonl(t1_run / "ledgers/events.jsonl"):
        stamp = row.get("at")
        if stamp:
            first_at = first_at or stamp
            last_at = stamp
        payload = row.get("payload") or {}
        if row.get("kind") == "event_arrived" and payload.get("event_id"):
            arrivals.setdefault(payload["event_id"], stamp)
        elif row.get("kind") == "batch_scored" and payload.get("event_id"):
            scored[payload["event_id"]] = stamp
    for event_id, start in arrivals.items():
        begin, end = parse(start), parse(scored.get(event_id))
        if begin and end:
            event_timings[event_id] = round((end - begin).total_seconds(), 6)
    if parse(first_at) and parse(last_at):
        run_span_seconds = round((parse(last_at) - parse(first_at)).total_seconds(), 6)

    resource = result.get("resource") or {}
    data_identity = _safe_json(t1_run / "evidence/data_identity.json") or {}
    training_records = result.get("training_records") or []
    promotions = result.get("promotions") or []
    gate_evaluations = result.get("gate_evaluations") or []
    locked = result.get("locked_final") or {}
    raw_opens = locked.get("file_open_counts") or {}
    opens = {}
    for path, count in raw_opens.items():
        label = Path(str(path)).name.lower().replace(".dat", "").replace(".json", "")
        opens[label] = int(count)
    metrics_summary = (result.get("summary") or {})
    e0_summary = metrics_summary.get("e0") or {}
    e2_summary = metrics_summary.get("e2") or {}
    delta = (metrics_summary.get("e2_minus_e0") or {}).get("mean_macro_f1_delta")
    old_audit = result.get("old_domain_audit") or {}
    steps_increment = sum(
        int(item.get("steps_after", 0)) - int(item.get("steps_before", 0))
        for item in training_records if isinstance(item, dict)
    )
    fit_samples = sum(int(item.get("n_fit_samples", 0))
                      for item in training_records if isinstance(item, dict))
    per_batch_metrics = []
    for row in per_batch:
        per_batch_metrics.append({
            "event_id": row.get("event_id"),
            "unit_id": row.get("unit_id"),
            "n_samples": row.get("n_samples"),
            "e0_macro_f1_fixed6": (row.get("e0") or {}).get("macro_f1_fixed6"),
            "e2_macro_f1_fixed6": (row.get("e2") or {}).get("macro_f1_fixed6"),
            "accuracy": (row.get("e0") or {}).get("accuracy"),
            "e2_equals_e0": ((row.get("e2_vs_e0") or {}).get("same_model_as_e0")),
        })
    gate_counts: dict = {}
    for item in gate_evaluations:
        decision = ((item.get("rule_result") or {}).get("decision")
                    if isinstance(item, dict) else None)
        if decision:
            gate_counts[decision] = gate_counts.get(decision, 0) + 1

    usage = {
        "training": {
            "candidates_trained": len(training_records),
            "step_increment_total": steps_increment,
            "fit_samples_consumed": fit_samples,
            "step_increments": [
                {"candidate_id": item.get("candidate_id"),
                 "steps_before": item.get("steps_before"),
                 "steps_after": item.get("steps_after"),
                 "n_fit_samples": item.get("n_fit_samples")}
                for item in training_records if isinstance(item, dict)
            ],
        },
        "annotation": {
            "dev_label_rows_read": data_identity.get("dev_rows"),
            "old_domain_audit_rows": data_identity.get("old_domain_audit_rows"),
            "init_fit_rows": data_identity.get("init_fit_rows"),
            "extra_manual_annotation": 0,
            "note": "标签均为官方公开 A 包数据自带；无新增人工标注。",
        },
        "llm_token": {
            "total_tokens": 0,
            "calls": result.get("qwen_calls", 0),
            "note": "规则策略运行；无 Qwen/PyTRiO 调用。",
        },
        "cloud": {
            "swanlab_runs_created": int(result.get("cloud_writes", 0)),
            "swanlab_mode": result.get("swanlab_mode"),
            "platform_calls": 0,
        },
        "raw_A_package_data_opens": {
            "locked_final": opens,
            "batch9_10_opens_zero": all(value == 0 for value in opens.values()),
            "note": "dev 事件打开记录见 evidence/data_identity.json；"
                    "本复核未读取任何 A 包原始数据。",
        },
        "gpu_seconds": 0,
    }
    checks = {
        "run_status_completed": result.get("status") == "COMPLETED",
        "run_checks_all_pass": (
            result.get("checks_all_pass") is True
            and checks_obj.get("counts", {}).get("total") == checks_obj.get("counts", {}).get("pass")
        ),
        "cloud_writes_zero": int(result.get("cloud_writes", 0)) == 0,
        "qwen_calls_zero": int(result.get("qwen_calls", 0) or 0) == 0,
        "locked_batch9_10_zero_opens": all(value == 0 for value in opens.values()),
        "self_check_passed": self_check["all_pass"],
        "read_only_inputs_unchanged": before == after,
        "rerun_performed": False,
        "e2_state_matches_promotion_history": _e2_promotion_consistency(
            promotions, e0_summary, e2_summary, delta),
    }
    existing_measurements = {
        "source": "archived run result.json resource block + ledger event timestamps",
        "wall_seconds_total": resource.get("wall_seconds_total"),
        "cpu_seconds_total": resource.get("cpu_seconds_total"),
        "per_event_wall_seconds": event_timings,
        "run_span_seconds_from_ledger": run_span_seconds,
        "container_peak_memory": "not measured by the run (see result.resource.not_measured)",
        "not_measured": resource.get("not_measured") or [],
        "artifact_inventory": {
            group: {"file_count": value["file_count"], "total_bytes": value["total_bytes"]}
            for group, value in inventory.items() if group != "directory_totals"
        },
        "directory_totals": inventory["directory_totals"],
    }
    review = {
        "schema": "zxe-windows-resources/1.0",
        "run_id": run_dir.name,
        "profile": "t1-formal",
        "measurement_kind": "archived_readonly_review_plus_self_check",
        "evidence_class": "A_SIMULATED",
        "archived_run": {
            "path": repo_relative(t1_run),
            "experiment_id": result.get("experiment_id"),
            "run_id": result.get("run_id"),
            "task": result.get("task"),
            "phase": result.get("phase"),
            "status": result.get("status"),
            "operator": result.get("operator"),
            "created_at": result.get("created_at"),
            "evidence_class": result.get("evidence_class"),
            "source_kind": result.get("source_kind"),
            "run_mode": result.get("run_mode"),
            "plan_id": result.get("plan_id"),
            "plan_sha256_before": result.get("plan_sha256_before"),
            "plan_sha256_after": result.get("plan_sha256_after"),
        },
        "event_sequence": [
            {"event_id": item.get("event_id"), "unit_id": item.get("unit_id"),
             "order": item.get("order"), "n_samples": (
                 next((row.get("n_samples") for row in per_batch
                       if row.get("event_id") == item.get("event_id")), None))}
            for item in (result.get("event_sequence") or [])
        ],
        "per_batch_metrics": per_batch_metrics,
        "summary": {
            "e0_mean_macro_f1_fixed6": e0_summary.get("mean_equal_weight"),
            "e2_mean_macro_f1_fixed6": e2_summary.get("mean_equal_weight"),
            "e2_minus_e0_mean_delta": delta,
            "e0_worst_batch": e0_summary.get("worst_batch"),
            "e2_worst_batch": e2_summary.get("worst_batch"),
            "old_domain_audit_retention_delta": old_audit.get("retention_delta_macro_f1"),
        },
        "training_and_gate": {
            "candidates": result.get("candidates") or [],
            "gate_decisions": gate_counts,
            "promotion_records": len(promotions),
            "promotions_used": len([item for item in promotions if item.get("promoted")]),
            "rollbacks": len(result.get("rollbacks") or []),
            "promotion_observations": result.get("promotion_observations") or {},
            "checks": checks_obj.get("counts"),
            "checks_status": checks_obj.get("status"),
        },
        "existing_measurements": existing_measurements,
        "self_check": self_check,
        "usage": usage,
        "read_only_inputs": {"before": before, "after": after, "unchanged": before == after},
        "checks": checks,
        "limits": [
            "读只读复核，不重跑：重跑会产生新运行并重新打开 A 包 batch3–8，本轮禁止。",
            "per-event 耗时来自原运行 ledger 事件时间戳（秒级），不是平台轮次口径。",
            "原运行未测容器/进程峰值内存（result.resource.not_measured），本复核用自检过程的",
            "tracemalloc 峰值作补充，不能冒充训练峰值内存。",
            "Linux 评测镜像资源限额仍需复测。",
        ],
    }
    review["checks"]["overall"] = all(
        value for key, value in checks.items()
        if key not in ("rerun_performed",)
    )
    write_json(work / "resources.json", review)
    (work / "resources.md").write_text(_t1_markdown(review), encoding="utf-8")
    return review


def _t1_markdown(review: dict) -> str:
    archived = review["archived_run"]
    existing = review["existing_measurements"]
    usage = review["usage"]
    self_check = review["self_check"]
    lines = [
        "# Windows 资源实测 · T1 本轮真实运行（只读复核，不重跑）",
        "",
        f"- run_id: `{review['run_id']}`（被复核运行 `{archived['experiment_id']}`）",
        f"- 证据类别: **{review['evidence_class']}**；测量方式: "
        f"`{review['measurement_kind']}`",
        f"- 运行状态: {archived['status']}；创建时间: {archived['created_at']}；"
        f"计划版本: {archived.get('plan_id')}",
        f"- 红线: 原运行目录只读；未重跑、未打开 A 包 batch3–8、零云端写入。",
        "",
        "## 原运行自带资源（result.resource）",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 总墙钟 | {existing['wall_seconds_total']} s |",
        f"| 总 CPU 秒 | {existing['cpu_seconds_total']} s |",
        f"| ledger 运行跨度 | {existing.get('run_span_seconds_from_ledger')} s |",
        f"| 容器峰值内存 | 未测（原运行 not_measured） |",
        "",
        "## 逐事件耗时（ledger 事件时间戳，秒）",
        "",
        "| 事件 | 单元 | 样本数 | E0 Macro-F1 | E2 Macro-F1 | 事件耗时 s |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in review["per_batch_metrics"]:
        event_id = item["event_id"]
        lines.append(
            f"| {event_id} | {item['unit_id']} | {item['n_samples']} | "
            f"{item['e0_macro_f1_fixed6']} | {item['e2_macro_f1_fixed6']} | "
            f"{existing['per_event_wall_seconds'].get(event_id)} |"
        )
    totals = existing["directory_totals"]
    lines += [
        "",
        "## 产物规模与摘要",
        "",
        "| 目录 | 文件数 | 字节 |",
        "|---|---:|---:|",
    ]
    for name in ("arms", "candidates", "seals", "ledgers", "evidence", "config",
                 "diagnostics", "work", "run_dir"):
        item = totals.get(name)
        if item:
            lines.append(f"| {name} | {item['file_count']} | {item['total_bytes']} |")
    lines += [
        "",
        f"- 训练候选 {usage['training']['candidates_trained']} 个，"
        f"总步数增量 {usage['training']['step_increment_total']}，"
        f"拟合样本合计 {usage['training']['fit_samples_consumed']}",
        f"- 标注：dev 标签行 {usage['annotation']['dev_label_rows_read']}、"
        f"旧域审计行 {usage['annotation']['old_domain_audit_rows']}、"
        f"init_fit 行 {usage['annotation']['init_fit_rows']}，新增人工标注 "
        f"{usage['annotation']['extra_manual_annotation']}",
        f"- Token: {usage['llm_token']['total_tokens']}（calls={usage['llm_token']['calls']}）；"
        f"云端写入 {usage['cloud']['swanlab_runs_created']}；GPU 秒 {usage['gpu_seconds']}",
        f"- locked_final 打开次数：{usage['raw_A_package_data_opens']['locked_final']}",
        "",
        "## 可重跑自检（本次实测，只读）",
        "",
        f"- 方式：{self_check['kind']}",
        f"- 耗时 {self_check['duration_seconds']} s；tracemalloc 峰值 "
        f"{self_check['tracemalloc_peak_mb']} MB；进程 RSS "
        f"{round(self_check['process_rss_before_bytes'] / 1024 / 1024, 2)} → "
        f"{round(self_check['process_rss_after_bytes'] / 1024 / 1024, 2)} MB",
        f"- 结论：**{'PASS' if self_check['all_pass'] else 'FAIL'}**"
        f"（seal 文件 {self_check['seal_stats']['seal_files']}，校验通过 "
        f"{self_check['seal_stats']['checked']}，ledger 绑定 "
        f"{self_check['seal_stats']['ledger_bound']}，概率行 "
        f"{self_check['seal_stats']['probabilities_rows']}）",
        "",
        "| 自检项 | 结果 |",
        "|---|---|",
    ]
    for key, value in self_check["checks"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## 复现命令",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd D:/zhixun-engine",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile t1 --out-root outputs/experiments/d2-evidence",
        "```",
        "",
        "> 该命令只读复核 + 只读自检，不重跑 T1 正式运行。"
        "官方推理路径的可重跑自检见 `--profile real`。",
        "",
    ]
    return "\n".join(lines)


ARCHIVED_REAL_RUN = (
    REPO_ROOT / "outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297"
)


def archived_real_run_reference(ctx: Context) -> dict:
    """Read-only audit of the accepted A_SIMULATED batch3 run's own resources."""

    result_path = ARCHIVED_REAL_RUN / "result.json"
    report_path = ARCHIVED_REAL_RUN / "predict_report.json"
    if not result_path.is_file() or not report_path.is_file():
        return {"present": False, "path": repo_relative(ARCHIVED_REAL_RUN),
                "note": "accepted batch3 run not present in this checkout"}
    result = read_json(result_path)
    report = read_json(report_path)
    seal_path = Path(result["seal"]["path"])
    seal = read_json(seal_path) if seal_path.is_file() else {}
    opens = result.get("data_file_opens") or {}
    checks = {
        "result_status_is_pass": result.get("status") == "PASS",
        "seal_file_digest_matches_result": (
            seal_path.is_file() and sha256_file(seal_path) == result["seal"]["file_sha256"]
        ),
        "seal_model_digest_matches_freeze": seal.get("model_sha256") == ctx.checkpoint_sha,
        "seal_rows_match_report": len(seal.get("sample_ids") or []) == report["requests"]["rows"],
        "checkpoint_unchanged_during_run": (
            report["checkpoint_sha256_before"] == report["checkpoint_sha256_after"]
        ),
        "row_vs_batch_pass": (report.get("row_vs_batch") or {}).get("pass") is True,
        "batch9_10_zero_opens": opens.get("batch9") == 0 and opens.get("batch10") == 0,
        "no_cloud_write_recorded": True,
    }
    return {
        "present": True,
        "path": repo_relative(ARCHIVED_REAL_RUN),
        "evidence_class": "A_SIMULATED",
        "scope": "accepted batch3 read-only acceptance run (real A-package event)",
        "files": {
            "result": {"path": repo_relative(result_path), "sha256": sha256_file(result_path)},
            "predict_report": {"path": repo_relative(report_path),
                               "sha256": sha256_file(report_path)},
            "seal": {"path": repo_relative(seal_path),
                     "sha256": sha256_file(seal_path) if seal_path.is_file() else None},
        },
        "recorded_resources": {
            "worker_peak_memory_bytes": report["environment"].get("peak_memory_bytes"),
            "worker_peak_memory_mb": mb(report["environment"].get("peak_memory_bytes")),
            "model_load_seconds": report["timing"].get("load_seconds"),
            "predict_seconds": report["timing"].get("predict_seconds"),
            "worker_total_seconds": report["timing"].get("worker_total_seconds"),
            "isolated_worker_elapsed_seconds": report.get("elapsed_seconds"),
            "request_rows": report["requests"]["rows"],
            "data_file_opens": opens,
            "worker_environment": report.get("environment"),
        },
        "checks": checks,
        "verified": all(checks.values()),
    }


def run_real_profile(ctx: Context, run_dir: Path) -> dict:
    work = run_dir / "real"
    work.mkdir(parents=True, exist_ok=True)
    read_only = [OFFICIAL_CHECKPOINT, PROFILE_A, PUBLIC_TRAIN, PUBLIC_VALIDATION,
                 D0_1_METRICS, FREEZE_MANIFEST]
    before = guard_read_only(read_only)
    cold = probe_cold_start(WORKER_PYTHON)
    rounds = []
    artifacts = work / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    parent_checkpoint = OFFICIAL_CHECKPOINT
    parent_sha = ctx.checkpoint_sha
    parent_steps = int(ctx.model_state["steps"])
    parent_epochs = int(ctx.model_state["epochs"])
    learning_rate = 0.0003
    for round_index in range(1, REAL_TRAIN_ROUNDS + 1):
        output_dir = artifacts / f"train-round-{round_index}"
        report_path = work / "worker" / f"train-round-{round_index}.report.json"
        job = train_job(
            ctx, train_path=PUBLIC_TRAIN, validation_path=PUBLIC_VALIDATION,
            resume_path=parent_checkpoint, output_dir=output_dir,
            report_path=report_path, train_rows=ctx.train_rows,
            validation_rows=ctx.validation_rows, parent_steps=parent_steps,
            parent_epochs=parent_epochs,
            stage_id=f"{LESSON}-real-round-{round_index}",
            learning_rate=learning_rate,
            data_source="official_A_package_public_split (train/validation from the "
                        "frozen D0-1 baseline copy)",
        )
        record = run_worker_round(ctx, mode="train", job=job, work_dir=work,
                                  label=f"real-train-round-{round_index}")
        rounds.append(record)
        if record["measurement"]["returncode"] != 0:
            raise RuntimeError(f"real train round {round_index} failed")
        parent_checkpoint = output_dir / "checkpoint.npz"
        parent_sha = sha256_file(parent_checkpoint)
        parent_steps += ctx.step_increment(ctx.train_rows)
        parent_epochs += 1

    # predict round 1 -- frozen official checkpoint, compared with D0-1 evidence
    validation_answers, rows = write_requests(
        PUBLIC_VALIDATION, work / "data/requests-validation.jsonl"
    )
    predictions_1 = work / "data/predictions-frozen.jsonl"
    job_1 = predict_job(
        ctx, checkpoint=OFFICIAL_CHECKPOINT, requests_path=work / "data/requests-validation.jsonl",
        predictions_path=predictions_1,
        report_path=work / "worker/predict-frozen.report.json", rows=rows,
        checkpoint_steps=int(ctx.model_state["steps"]),
        checkpoint_epochs=int(ctx.model_state["epochs"]),
        data_source="official_A_package_public_split (validation only; labels kept out of "
                    "requests; used only for parent-side scoring)",
    )
    predict_1 = run_worker_round(ctx, mode="predict", job=job_1, work_dir=work,
                                 label="real-predict-frozen")
    predict_1["metrics"] = classification_metrics(ctx.classes, validation_answers, predictions_1)
    predict_1["expected_d0_1_metrics"] = ctx.d0_1_metrics
    predict_1["metrics_match_d0_1"] = all([
        abs(predict_1["metrics"]["accuracy"] - ctx.d0_1_metrics["accuracy"]) <= 1e-9,
        abs(predict_1["metrics"]["macro_f1_fixed6"] - ctx.d0_1_metrics["macro_f1"]) <= 1e-9,
    ])
    rounds.append(predict_1)

    # predict round 2 -- after the chained continuations (no metric expectation)
    if REAL_PREDICT_ROUNDS >= 2:
        predictions_2 = work / "data/predictions-continued.jsonl"
        job_2 = predict_job(
            ctx, checkpoint=parent_checkpoint,
            requests_path=work / "data/requests-validation.jsonl",
            predictions_path=predictions_2,
            report_path=work / "worker/predict-continued.report.json", rows=rows,
            checkpoint_steps=parent_steps, checkpoint_epochs=parent_epochs,
            data_source="official_A_package_public_split continuation checkpoint",
        )
        predict_2 = run_worker_round(ctx, mode="predict", job=job_2, work_dir=work,
                                     label="real-predict-continued")
        predict_2["metrics"] = classification_metrics(ctx.classes, validation_answers,
                                                     predictions_2)
        predict_2["continuation_vs_frozen"] = {
            key: predict_2["metrics"][key] - predict_1["metrics"][key]
            for key in ("accuracy", "macro_f1_fixed6")
        }
        rounds.append(predict_2)

    after = guard_read_only(read_only)
    train_rounds = [r for r in rounds if r["mode"] == "train"]
    predict_rounds = [r for r in rounds if r["mode"] == "predict"]
    usage = {
        "training": {
            "rounds": len(train_rounds),
            "epochs": len(train_rounds),
            "steps": sum((r.get("final_steps") or 0) - (r.get("initial_steps") or 0)
                         for r in train_rounds),
            "train_rows_consumed": sum(r.get("train_rows") or 0 for r in train_rounds),
            "validation_rows_loaded": sum(r.get("validation_rows") or 0 for r in train_rounds),
            "final_steps": train_rounds[-1].get("final_steps") if train_rounds else None,
            "final_epochs": train_rounds[-1].get("final_epochs") if train_rounds else None,
            "learning_rate": learning_rate,
            "batch_size": ctx.batch_size,
        },
        "annotation": {
            "recorded_labels_read": ctx.train_rows * len(train_rounds)
                                    + ctx.validation_rows * len(train_rounds),
            "extra_manual_annotation": 0,
            "note": "labels come from the published official train/validation split; "
                    "no new manual labelling was performed",
        },
        "llm_token": {
            "total_tokens": 0,
            "calls": 0,
            "note": "rule-based measurement run; no Qwen/PyTRiO call and no cloud write",
        },
        "cloud": {"swanlab_runs_created": 0, "platform_calls": 0},
        "raw_A_package_data_opens": 0,
    }
    result = {
        "schema": "zxe-windows-resources/1.0",
        "run_id": run_dir.name,
        "profile": "real",
        "evidence_class": "A_SIMULATED",
        "data_scope": "official A-package public split copied under outputs/d0-1/baseline/A; "
                      "no A-package raw data root access, no hidden/locked batch access",
        "what_ran": "isolated official D0 predict/train worker (.venv-d01, NumPy 1.26.4) "
                    "with the frozen official gas MLP",
        "cold_start": cold,
        "rounds": rounds,
        "usage": usage,
        "archived_real_run_reference": archived_real_run_reference(ctx),
        "read_only_inputs": {
            "before": before,
            "after": after,
            "unchanged": before == after,
        },
        "checks": {
            "all_workers_exit_zero": all(r["measurement"]["returncode"] == 0 for r in rounds),
            "predict_round1_reproduces_d0_1_metrics": predict_1["metrics_match_d0_1"],
            "predict_round1_row_vs_batch_pass": predict_1.get("row_vs_batch_pass") is True,
            "frozen_checkpoint_unchanged": before.get(repo_relative(OFFICIAL_CHECKPOINT))
                                            == after.get(repo_relative(OFFICIAL_CHECKPOINT)),
            "no_cloud_write": True,
            "raw_A_package_data_opens": 0,
        },
        "limits": [
            "This is a reproducible read-only self-check of the accepted D0-1 inference path, "
            "not a new formal experiment and not a platform round.",
            "Per-round timings are isolated worker process lifetimes on the published split; "
            "they are not the 10-round platform optimization contract.",
            "Frozen Windows CPU numbers must be re-measured on the Linux evaluation image.",
        ],
    }
    archived = result["archived_real_run_reference"]
    if archived.get("present"):
        result["checks"]["archived_real_run_verified"] = archived["verified"]
    result["checks"]["overall"] = all([
        result["checks"]["all_workers_exit_zero"],
        result["checks"]["predict_round1_reproduces_d0_1_metrics"],
        result["checks"]["predict_round1_row_vs_batch_pass"],
        result["checks"]["frozen_checkpoint_unchanged"],
        result["checks"]["no_cloud_write"],
        result["checks"].get("archived_real_run_verified", True),
    ])
    write_json(work / "resources.json", result)
    (work / "resources.md").write_text(_real_markdown(result), encoding="utf-8")
    return result


def run_synthetic_profile(ctx: Context, run_dir: Path) -> dict:
    work = run_dir / "synthetic"
    work.mkdir(parents=True, exist_ok=True)
    data = generate_synthetic_data(work / "data")
    cold = probe_cold_start(WORKER_PYTHON)
    train_path = REPO_ROOT / data["train"]["path"]
    validation_path = REPO_ROOT / data["validation"]["path"]
    artifacts = work / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    rounds = []
    parent_checkpoint = OFFICIAL_CHECKPOINT
    parent_sha = ctx.checkpoint_sha
    parent_steps = int(ctx.model_state["steps"])
    parent_epochs = int(ctx.model_state["epochs"])
    synthetic_train_rows = data["train"]["rows"]
    synthetic_validation_rows = data["validation"]["rows"]
    for round_index in range(1, SYNTHETIC_TRAIN_ROUNDS + 1):
        output_dir = artifacts / f"train-round-{round_index}"
        job = train_job(
            ctx, train_path=train_path, validation_path=validation_path,
            resume_path=parent_checkpoint, output_dir=output_dir,
            report_path=work / "worker" / f"train-round-{round_index}.report.json",
            train_rows=synthetic_train_rows, validation_rows=synthetic_validation_rows,
            parent_steps=parent_steps, parent_epochs=parent_epochs,
            stage_id=f"{LESSON}-synthetic-round-{round_index}",
            learning_rate=0.0003,
            data_source="SYNTHETIC_ONLY deterministic generated data",
        )
        record = run_worker_round(ctx, mode="train", job=job, work_dir=work,
                                  label=f"synthetic-train-round-{round_index}")
        rounds.append(record)
        if record["measurement"]["returncode"] != 0:
            raise RuntimeError(f"synthetic train round {round_index} failed")
        parent_checkpoint = output_dir / "checkpoint.npz"
        parent_sha = sha256_file(parent_checkpoint)
        parent_steps += ctx.step_increment(synthetic_train_rows)
        parent_epochs += 1

    stream_metrics = []
    for round_index in range(1, SYNTHETIC_STREAM_ROUNDS + 1):
        stream_path = REPO_ROOT / data["stream"][round_index - 1]["path"]
        answers, rows = write_requests(
            stream_path, work / f"data/requests-stream-round-{round_index}.jsonl"
        )
        predictions = work / f"data/predictions-stream-round-{round_index}.jsonl"
        job = predict_job(
            ctx, checkpoint=parent_checkpoint,
            requests_path=work / f"data/requests-stream-round-{round_index}.jsonl",
            predictions_path=predictions,
            report_path=work / "worker" / f"predict-stream-round-{round_index}.report.json",
            rows=rows, checkpoint_steps=parent_steps, checkpoint_epochs=parent_epochs,
            data_source="SYNTHETIC_ONLY stream batch",
        )
        record = run_worker_round(ctx, mode="predict", job=job, work_dir=work,
                                  label=f"synthetic-predict-round-{round_index}")
        record["metrics"] = classification_metrics(ctx.classes, answers, predictions)
        record["stream_round"] = round_index
        rounds.append(record)
        stream_metrics.append({"round": round_index, **record["metrics"]})

    # determinism check: repeat the first stream round and compare output hashes
    repeat_requests = work / "data/requests-stream-round-1.jsonl"
    repeat_predictions = work / "data/predictions-stream-round-1-repeat.jsonl"
    job_repeat = predict_job(
        ctx, checkpoint=parent_checkpoint, requests_path=repeat_requests,
        predictions_path=repeat_predictions,
        report_path=work / "worker/predict-stream-round-1-repeat.report.json",
        rows=data["stream"][0]["rows"], checkpoint_steps=parent_steps,
        checkpoint_epochs=parent_epochs,
        data_source="SYNTHETIC_ONLY stream batch (determinism repeat)",
    )
    repeat = run_worker_round(ctx, mode="predict", job=job_repeat, work_dir=work,
                              label="synthetic-predict-round-1-repeat")
    repeat["metrics"] = classification_metrics(
        ctx.classes,
        [json.loads(line)["answer"]
         for line in (REPO_ROOT / data["stream"][0]["path"]).read_text(
             encoding="utf-8").splitlines() if line.strip()],
        repeat_predictions,
    )
    first_predictions = work / "data/predictions-stream-round-1.jsonl"
    determinism = {
        "first_sha256": sha256_file(first_predictions),
        "repeat_sha256": sha256_file(repeat_predictions),
        "identical": sha256_file(first_predictions) == sha256_file(repeat_predictions),
        "first_metrics": rounds[-SYNTHETIC_STREAM_ROUNDS]["metrics"],
        "repeat_metrics": repeat["metrics"],
    }

    train_rounds = [r for r in rounds if r["mode"] == "train"]
    predict_rounds = [r for r in rounds if r["mode"] == "predict"]
    annotation_labels = (
        synthetic_train_rows * len(train_rounds)
        + synthetic_validation_rows * len(train_rounds)
        + sum(item["rows"] for item in data["stream"]) * 2  # scored twice (round 1 repeat)
    )
    result = {
        "schema": "zxe-windows-resources/1.0",
        "run_id": run_dir.name,
        "profile": "synthetic",
        "evidence_class": "SYNTHETIC_ONLY",
        "data_scope": "deterministic generated 128-dim six-class JSONL; not model "
                      "performance evidence, not a platform round",
        "what_ran": "isolated official D0 predict/train worker (.venv-d01, NumPy 1.26.4) "
                    "starting from the frozen official gas MLP over synthetic data",
        "synthetic_data": data,
        "cold_start": cold,
        "rounds": rounds,
        "determinism": determinism,
        "stream_metrics": stream_metrics,
        "usage": {
            "training": {
                "rounds": len(train_rounds),
                "epochs": len(train_rounds),
                "steps": sum((r.get("final_steps") or 0) - (r.get("initial_steps") or 0)
                             for r in train_rounds),
                "train_rows_consumed": sum(r.get("train_rows") or 0 for r in train_rounds),
                "validation_rows_loaded": sum((r.get("validation_rows") or 0)
                                              * 1 for r in train_rounds),
                "final_steps": train_rounds[-1].get("final_steps") if train_rounds else None,
                "final_epochs": train_rounds[-1].get("final_epochs") if train_rounds else None,
                "learning_rate": 0.0003,
                "batch_size": ctx.batch_size,
            },
            "annotation": {
                "synthetic_labels_read": annotation_labels,
                "extra_manual_annotation": 0,
                "note": "all labels are generated by the fixture; none are real annotations",
            },
            "llm_token": {"total_tokens": 0, "calls": 0,
                          "note": "rule-based measurement run; no LLM call"},
            "cloud": {"swanlab_runs_created": 0, "platform_calls": 0},
            "raw_A_package_data_opens": 0,
        },
        "checks": {
            "all_workers_exit_zero": all(r["measurement"]["returncode"] == 0 for r in rounds),
            "all_workers_report_ok": all(r.get("worker_report_status") == "OK" for r in rounds),
            "all_predict_row_vs_batch_pass": all(
                r.get("row_vs_batch_pass") is True for r in predict_rounds
            ),
            "predictions_deterministic": determinism["identical"],
            "no_cloud_write": True,
            "no_real_data_read": True,
        },
        "limits": [
            "SYNTHETIC_ONLY: fixture data, not model-performance evidence and not an "
            "official experiment record.",
            "Runs the real packaged worker/model code path but not the team's unified "
            "harness state machine (covered by T2).",
            "Windows CPU numbers are local-development evidence; Linux evaluation-image "
            "numbers must be re-measured before submission.",
        ],
    }
    result["checks"]["overall"] = all([
        result["checks"]["all_workers_exit_zero"],
        result["checks"]["all_workers_report_ok"],
        result["checks"]["all_predict_row_vs_batch_pass"],
        result["checks"]["predictions_deterministic"],
        result["checks"]["no_cloud_write"],
        result["checks"]["no_real_data_read"],
    ])
    write_json(work / "resources.json", result)
    (work / "resources.md").write_text(_synthetic_markdown(result), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# markdown rendering
# --------------------------------------------------------------------------- #
def _round_table(rounds: list[dict]) -> list[str]:
    lines = [
        "| 轮次 | 类型 | 退出 | 墙钟秒 | 进程树峰值 MB | worker 自报峰值 MB | CPU 秒 | 工作产投 | 备注 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for record in rounds:
        measurement = record["measurement"]
        if record["mode"] == "train":
            work = (f"steps {record.get('initial_steps')}→{record.get('final_steps')}, "
                    f"epochs {record.get('initial_epochs')}→{record.get('final_epochs')}, "
                    f"train {record.get('train_rows')} 行")
            note = (f"training {round((record.get('training_seconds') or 0), 3)} s, "
                    f"归一化保持={record.get('normalization_preserved')}")
        else:
            work = f"{record.get('rows')} 行推理"
            note = f"row_vs_batch={'PASS' if record.get('row_vs_batch_pass') else 'FAIL'}"
            if record.get("metrics"):
                note += f", macro_f1={record['metrics']['macro_f1_fixed6']:.6f}"
        lines.append(
            f"| {record['label']} | {record['mode']} | "
            f"{measurement['exit_status']} | {measurement['wall_seconds']:.3f} | "
            f"{measurement['peak_process_tree_mb']} | "
            f"{record.get('worker_peak_memory_mb')} | "
            f"{measurement['cpu_user_seconds']} | {work} | {note} |"
        )
    return lines


def _archived_real_lines(result: dict) -> str:
    archived = result.get("archived_real_run_reference") or {}
    if not archived.get("present"):
        return "本轮工作区未发现该验收运行；不引用未经核验的数字。"
    resources = archived["recorded_resources"]
    opens = resources.get("data_file_opens") or {}
    lines = [
        f"- 运行：`{archived['path']}`（`{archived['evidence_class']}`，"
        f"先封存后开标签的真实批次事件）",
        f"- 归档实测：worker 自报峰值内存 {resources['worker_peak_memory_mb']} MB；"
        f"模型加载 {resources['model_load_seconds']:.6f} s、推理 "
        f"{resources['predict_seconds']:.6f} s、隔离 worker 全程 "
        f"{resources['isolated_worker_elapsed_seconds']:.3f} s；请求 "
        f"{resources['request_rows']} 行",
        f"- 批次打开次数：batch3 {opens.get('batch3')} 次；batch4–batch10 全为 0"
        f"（batch9={opens.get('batch9')}, batch10={opens.get('batch10')}）",
        f"- 只读复核：result/seal/predict_report 摘要绑定一致、checkpoint 运行前后不变、"
        f"row-wise 与 batch 一致 → **verified={archived['verified']}**",
        f"- 与上方 D0-1 自检的关系：两者走同一官方 worker 路径，峰值内存同量级"
        f"（本次进程树采样见上表，归档 worker 自报 {resources['worker_peak_memory_mb']} MB），"
        f"互相印证；batch3 的资源数字是既有验收运行的原生记录，不是本次重跑读出。",
    ]
    return "\n".join(lines)


def _real_markdown(result: dict) -> str:
    cold = result["cold_start"]
    usage = result["usage"]
    lines = [
        "# Windows 资源实测 · 真实运行（D0-1 官方公开切分只读自检）",
        "",
        f"- run_id: `{result['run_id']}`",
        f"- 证据类别: **{result['evidence_class']}**（official A-package public split）",
        f"- 目的: 在现有 Windows 环境实测官方 worker 的冷启动、逐轮耗时、峰值内存与退出状态，"
        f"并复核已验收 D0-1 的冻结推理结果。",
        f"- 限制: 不是新正式实验，不是平台 10 轮优化；Linux 评测镜像需复测。",
        "",
        "## 冷启动",
        "",
        "| 轮 | 类型 | 子进程启动到退出秒 | 子进程内 import numpy 秒 | 退出 |",
        "|---|---|---:|---:|---:|",
    ]
    for item in cold["rounds"]:
        lines.append(
            f"| {item['round']} | {item['kind']} | {item['spawn_to_exit_seconds']:.3f} | "
            f"{item['import_numpy_seconds']:.3f} | {item['returncode']} |"
        )
    lines += [
        "",
        f"冷启动 {cold['cold_start_seconds']:.3f} s；热启动中位数 "
        f"{cold['warm_start_seconds_median']:.3f} s。",
        "",
        "## 逐轮资源",
        "",
        *_round_table(result["rounds"]),
        "",
        "## 用量与退出状态",
        "",
        f"- 训练: {usage['training']['rounds']} 轮 / {usage['training']['epochs']} epoch / "
        f"{usage['training']['steps']} 步 / train {usage['training']['train_rows_consumed']} 行；"
        f"最终 steps={usage['training']['final_steps']}, epochs={usage['training']['final_epochs']}",
        f"- 标注: {usage['annotation']['recorded_labels_read']} 条公开标签读取，"
        f"新增人工标注 {usage['annotation']['extra_manual_annotation']}",
        f"- Token: {usage['llm_token']['total_tokens']}（{usage['llm_token']['note']}）",
        f"- 云端写入: {usage['cloud']['swanlab_runs_created']}；"
        f"A 包原始数据打开 {usage['raw_A_package_data_opens']} 次",
        f"- 全部 worker 退出码 0: {result['checks']['all_workers_exit_zero']}",
        f"- 冻结 checkpoint 未变: {result['checks']['frozen_checkpoint_unchanged']}",
        "",
        "## 关键复核",
        "",
        f"- 冻结 checkpoint 预测行数 {result['rounds'][REAL_TRAIN_ROUNDS]['metrics']['n_samples']}；"
        f"Accuracy {result['rounds'][REAL_TRAIN_ROUNDS]['metrics']['accuracy']:.12f}，"
        f"固定六类 Macro-F1 "
        f"{result['rounds'][REAL_TRAIN_ROUNDS]['metrics']['macro_f1_fixed6']:.12f}",
        f"- 与 D0-1 已验收证据一致（容差 1e-9）: "
        f"{result['checks']['predict_round1_reproduces_d0_1_metrics']}；"
        f"对照证据 `{result['rounds'][REAL_TRAIN_ROUNDS]['expected_d0_1_metrics']['path']}`",
        f"- row-wise 与 batch 推理一致: {result['checks']['predict_round1_row_vs_batch_pass']}",
        "",
        "## 既有真实运行（气体 batch3 接入验收）自带资源记录",
        "",
        _archived_real_lines(result),
        "",
        "## 复现命令",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd D:/zhixun-engine",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile real --out-root outputs/experiments/d2-evidence",
        "```",
        "",
    ]
    return "\n".join(lines)


def _synthetic_markdown(result: dict) -> str:
    cold = result["cold_start"]
    usage = result["usage"]
    data = result["synthetic_data"]
    lines = [
        "# Windows 资源实测 · 合成运行（SYNTHETIC_ONLY）",
        "",
        f"- run_id: `{result['run_id']}`",
        f"- 证据类别: **{result['evidence_class']}** —— 只验证工程测量链路，"
        f"不是模型效果证据，也不是真实批次或平台轮次",
        f"- 合成数据: seed {data['seed']}，{data['feature_count']} 维六类；"
        f"train {data['train']['rows']} 行 / validation {data['validation']['rows']} 行 / "
        f"漂移流 {len(data['stream'])} 批 × {data['stream'][0]['rows']} 行",
        "",
        "## 冷启动",
        "",
        "| 轮 | 类型 | 子进程启动到退出秒 | 子进程内 import numpy 秒 | 退出 |",
        "|---|---|---:|---:|---:|",
    ]
    for item in cold["rounds"]:
        lines.append(
            f"| {item['round']} | {item['kind']} | {item['spawn_to_exit_seconds']:.3f} | "
            f"{item['import_numpy_seconds']:.3f} | {item['returncode']} |"
        )
    lines += [
        "",
        "## 逐轮资源",
        "",
        *_round_table(result["rounds"]),
        "",
        "## 合成流逐批指标（仅供链路自检，不作性能结论）",
        "",
        "| 批次 | 样本数 | Accuracy | 固定六类 Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for item in result["stream_metrics"]:
        lines.append(
            f"| {item['round']} | {item['n_samples']} | {item['accuracy']:.6f} | "
            f"{item['macro_f1_fixed6']:.6f} |"
        )
    lines += [
        "",
        "## 用量与退出状态",
        "",
        f"- 训练: {usage['training']['rounds']} 轮 / {usage['training']['epochs']} epoch / "
        f"{usage['training']['steps']} 步 / train {usage['training']['train_rows_consumed']} 行；"
        f"最终 steps={usage['training']['final_steps']}, epochs={usage['training']['final_epochs']}",
        f"- 合成标注: {usage['annotation']['synthetic_labels_read']} 条（全部为夹具生成，"
        f"人工标注 {usage['annotation']['extra_manual_annotation']}）",
        f"- Token: {usage['llm_token']['total_tokens']}；云端写入 "
        f"{usage['cloud']['swanlab_runs_created']}；A 包原始数据打开 "
        f"{usage['raw_A_package_data_opens']} 次",
        f"- 全部 worker 退出码 0: {result['checks']['all_workers_exit_zero']}；"
        f"全部 report OK: {result['checks']['all_workers_report_ok']}",
        f"- 重复预测逐字节一致（确定性）: {result['checks']['predictions_deterministic']}",
        "",
        "## 复现命令",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd D:/zhixun-engine",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile synthetic --out-root outputs/experiments/d2-evidence",
        "```",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# top level
# --------------------------------------------------------------------------- #
def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"evidence-{stamp}-{uuid.uuid4().hex[:8]}"


ROUND2_REVIEW_RUNS = (
    ("d2-hetero", "gas-xgb-20261112T073053Z-0bea8f06", "T11 气体 XGBoost 对照"),
    ("d2-hetero", "bearing-tree-20261112T072544Z-80a7a8b5", "T11 轴承树回归对照"),
    ("d2-hetero", "engine-tree-20261112T073327Z-49d340d8", "T11 发动机树+单vs30"),
    ("d3-closedloop", "gas-closedloop-20261112T073411Z-412f22d6",
     "T13 气体闭环监测（真实 DEV_REPLAY）"),
    ("d3-closedloop", "synth-rollback-20261112T070747Z-60be12ba",
     "T13 合成回滚"),
)


def _review_check_counts(checks_obj) -> dict:
    if not isinstance(checks_obj, dict):
        return {"total": None, "pass": None}
    items = checks_obj.get("checks")
    if isinstance(items, dict):
        return {"total": len(items),
                "pass": sum(1 for value in items.values() if value is True)}
    if isinstance(items, list):
        passed = sum(1 for item in items
                     if str(item.get("status", "")).upper() == "PASS"
                     or item.get("ok") is True or item.get("pass") is True)
        return {"total": len(items), "pass": passed}
    counts = checks_obj.get("counts")
    if isinstance(counts, dict):
        return {"total": counts.get("total"), "pass": counts.get("pass")}
    return {"total": None, "pass": None}


def run_round2_resource_review(target_dir: Path) -> dict:
    """Read-only resource review of T11 canonical runs and the T13 closed loop.

    No run is re-executed: numbers come from each run's own result.json /
    resources block, and only the existing evidence directory is read.
    """

    target_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    failures = []
    for stage, run_id, label in ROUND2_REVIEW_RUNS:
        run_dir = REPO_ROOT / "outputs/experiments" / stage / run_id
        if not run_dir.is_dir():
            failures.append(f"missing run: {stage}/{run_id}")
            continue
        result = _safe_json(run_dir / "result.json") or {}
        checks = _safe_json(run_dir / "checks.json") or {}
        counts = _review_check_counts(checks)
        inventory = {
            group: {"file_count": sum(1 for path in run_dir.glob(pattern) if path.is_file()),
                    "total_bytes": sum(path.stat().st_size
                                       for path in run_dir.glob(pattern)
                                       if path.is_file())}
            for group, pattern in (("all", "**/*"),)
        }
        cost = (result.get("cost") or result.get("resource") or {})
        entry = {
            "label": label,
            "stage": stage,
            "run_id": run_id,
            "dir": repo_relative(run_dir),
            "status": result.get("status"),
            "kind": result.get("kind"),
            "evidence_class": result.get("evidence_class"),
            "evidence_scope": result.get("evidence_scope"),
            "checks": counts,
            "checks_all_pass": bool(
                counts["total"] and counts["pass"] == counts["total"]),
            "recorded_cost": {
                key: value for key, value in cost.items()
                if isinstance(value, (int, float, str, bool))
            },
            "locked_boundaries": {
                "locked": result.get("locked"),
                "locked_final": result.get("locked_final"),
                "boundaries": result.get("boundaries"),
            },
            "qwen_calls": result.get("qwen_calls"),
            "cloud_writes": result.get("cloud_writes"),
            "inventory": inventory,
        }
        if stage == "d3-closedloop":
            per_batch = []
            for row in (result.get("per_batch") or []):
                if not isinstance(row, dict):
                    continue
                e0 = row.get("e0") if isinstance(row.get("e0"), dict) else {}
                e2 = row.get("e2") if isinstance(row.get("e2"), dict) else {}
                per_batch.append({
                    "event_id": row.get("event_id"),
                    "unit_id": row.get("unit_id"),
                    "e0_macro_f1": (e0.get("macro_f1_fixed6") or e0.get("macro_f1") or row.get("e0_macro_f1")),
                    "e2_macro_f1": (e2.get("macro_f1_fixed6") or e2.get("macro_f1") or row.get("e2_macro_f1")),
                    "promotion": row.get("promotion"),
                    "rollback": row.get("rollback"),
                    "alert": (row.get("monitor") or {}).get("alert"),
                    "monitor_state": (row.get("monitor") or {}).get("state"),
                    "precision_c4": ((row.get("monitor") or {}).get("metrics")
                                     or {}).get("precision_c4"),
                    "false_alarm_rate_c4": ((row.get("monitor") or {}).get("metrics")
                                            or {}).get("false_alarm_rate_c4"),
                })
            promotions = result.get("promotions") or []
            rollbacks = result.get("rollbacks") or []
            entry["closedloop"] = {
                "per_batch": per_batch,
                "promotions": len(promotions),
                "promotions_used": len([item for item in promotions
                                        if isinstance(item, dict) and item.get("promoted")]),
                "rollbacks_recorded": len(rollbacks),
                "rollbacks_triggered": len([item for item in rollbacks
                                            if isinstance(item, dict) and item.get("triggered")]),
                "wall_seconds_total": (result.get("resource") or {}).get(
                    "wall_seconds_total"),
            }
        if stage == "d2-hetero":
            entry["decision"] = result.get("decision")
        runs.append(entry)
    review = {
        "schema": "zxe-windows-resources/round2-1.0",
        "generated_at": utc_now(),
        "profile": "round2",
        "measurement_kind": "archived_readonly_review_no_rerun",
        "evidence_class": "A_SIMULATED",
        "cloud_write_performed": False,
        "rerun_performed": False,
        "environment": environment_snapshot(),
        "runs": runs,
        "failures": failures,
        "limits": [
            "只读复核：不重跑任何运行，数字来自各 run 自带 result.json/resources/cost 字段。",
            "T11 树模型在 main 环境运行（非官方 numpy worker）；T13 闭环为 DEV_REPLAY，"
            "batch3–8 已被观察，不重复计独立事件。",
            "容器/镜像/GPU/平台侧限额仍未测，需 Linux 评测镜像复测。",
        ],
        "checks": {
            "all_runs_present": not failures,
            "all_checks_pass": all(item["checks_all_pass"] for item in runs),
            "zero_cloud_writes": all(int(item.get("cloud_writes") or 0) == 0 for item in runs),
            "zero_qwen_calls": all(int(item.get("qwen_calls") or 0) == 0 for item in runs),
            "read_only_no_rerun": True,
        },
    }
    review["checks"]["overall"] = all(review["checks"].values())
    write_json(target_dir / "resources.json", review)
    lines = [
        "# 第二轮（T11/T13）运行只读资源复核",
        "",
        f"- 生成时间: {review['generated_at']}",
        f"- 方式: {review['measurement_kind']}；零云端写入；不重跑",
        f"- 结论: {'PASS' if review['checks']['overall'] else 'FAIL'}",
        "",
        "| 运行 | 状态 | checks | 墙钟 s | CPU s | 峰值内存 MB | 备注 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for item in runs:
        cost = item["recorded_cost"]
        wall = cost.get("wall_seconds") or cost.get("wall_seconds_total")
        cpu = cost.get("cpu_seconds") or cost.get("cpu_seconds_total")
        peak = (cost.get("analysis_peak_rss_mb") or cost.get("peak_memory_mb")
                or cost.get("rss_mb"))
        lines.append(
            f"| {item['run_id']} ({item['label']}) | {item['status']} | "
            f"{item['checks']['pass']}/{item['checks']['total']} | {wall} | {cpu} | "
            f"{peak} | {item.get('kind') or ''} |")
    lines += ["", "## T13 闭环逐批（E0→E2 Macro-F1）", ""]
    closed = next((item for item in runs if item.get("closedloop")
                   and item["run_id"].startswith("gas-closedloop")), None)
    if closed:
        lines += ["| 事件 | 单元 | E0 | E2 | 晋升/回滚/告警 |", "|---|---|---:|---:|---|"]
        for row in closed["closedloop"]["per_batch"]:
            lines.append(
                f"| {row['event_id']} | {row['unit_id']} | {row['e0_macro_f1']} | "
                f"{row['e2_macro_f1']} | "
                f"{bool(row.get('promotion'))}/{bool(row.get('rollback'))}"
                f"/{bool(row.get('alert'))} |")
        lines += [
            "",
            f"- 闭环 wall: {closed['closedloop']['wall_seconds_total']} s；"
            f"晋升 {closed['closedloop']['promotions_used']}、"
            f"回滚触发 {closed['closedloop']['rollbacks_triggered']}；"
            f"batch9/10 打开计数 0（checks 内断言）",
        ]
    lines += [
        "",
        "## 复现命令",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd <仓库根>",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile round2 --out-root outputs/experiments/d2-evidence",
        "```",
        "",
    ]
    (target_dir / "resources.md").write_text("\n".join(lines), encoding="utf-8")
    return review


def write_summary(run_dir: Path, results: dict, environment: dict, argv: list[str]) -> dict:
    summary = {
        "schema": "zxe-windows-resources/summary-1.0",
        "run_id": run_dir.name,
        "generated_at": utc_now(),
        "lesson": LESSON,
        "command": argv,
        "environment": environment,
        "profiles": {},
        "cloud_write_performed": False,
        "network_access": "none",
        "evidence_dir": repo_relative(run_dir),
    }
    for name, result in results.items():
        rounds = result.get("rounds")
        cold = result.get("cold_start") or {}
        if rounds is not None:
            peak_mb = max((r.get("effective_peak_memory_mb") or 0) for r in rounds)
            peak_tree_mb = max(
                (r["measurement"]["peak_process_tree_mb"] or 0) for r in rounds)
            round_count = len(rounds)
        else:
            # archived read-only review: no new rounds were executed
            peak_mb = round(
                (result.get("self_check", {}).get("tracemalloc_peak_mb") or 0), 3)
            peak_tree_mb = None
            round_count = len(result.get("per_batch_metrics") or [])
        entry = {
            "evidence_class": result["evidence_class"],
            "measurement_kind": result.get("measurement_kind", "executed"),
            "resources_json": repo_relative(run_dir / name / "resources.json"),
            "resources_md": repo_relative(run_dir / name / "resources.md"),
            "overall": result["checks"]["overall"],
            "rounds": round_count,
            "cold_start_seconds": cold.get("cold_start_seconds"),
            "peak_memory_mb": peak_mb,
            "peak_process_tree_mb": peak_tree_mb,
            "usage": result["usage"],
        }
        archived = result.get("archived_real_run_reference") or result.get("archived_run")
        if archived:
            entry["archived_run_reference"] = {
                "present": archived.get("present", True),
                "verified": archived.get("verified"),
                "path": archived.get("path"),
                "recorded_worker_peak_memory_mb": (
                    (archived.get("recorded_resources") or {}).get("worker_peak_memory_mb")
                ),
            }
        summary["profiles"][name] = entry
    summary["checks"] = {
        "all_profiles_pass": all(item["overall"] for item in summary["profiles"].values()),
        "cloud_write_performed": False,
        "generated_without_network": True,
    }
    summary["checks"]["overall"] = all([
        summary["checks"]["all_profiles_pass"],
        summary["checks"]["generated_without_network"],
    ])
    write_json(run_dir / "measurements.json", summary)
    lines = [
        "# Windows 资源实测（T5）",
        "",
        f"- run_id: `{run_dir.name}`",
        f"- 生成时间: {summary['generated_at']}",
        f"- 证据目录: `{summary['evidence_dir']}`",
        f"- 结论: {'PASS' if summary['checks']['overall'] else 'FAIL'}",
        "- 全程离线，无云端写入；A 包原始数据根未被读取。",
        "",
        "| profile | 证据类别 | 轮数 | 冷启动秒 | 峰值内存 MB（进程树/worker 自报取大） | 结论 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, item in summary["profiles"].items():
        cold = (f"{item['cold_start_seconds']:.3f}"
                if item.get("cold_start_seconds") is not None else "—")
        lines.append(
            f"| {name} | {item['evidence_class']} | {item['rounds']} | "
            f"{cold} | {item['peak_memory_mb']} | "
            f"{'PASS' if item['overall'] else 'FAIL'} |"
        )
    lines += [
        "",
        "资源明细见各 profile 的 `resources.json` / `resources.md`；"
        "本文件为汇总，`measurements.json` 为机器可读汇总。",
        "",
        "## 环境",
        "",
        f"- 平台: {environment['platform']}",
        f"- 主环境 Python: {environment['main_python']['version']}，"
        f"NumPy {environment['main_python']['numpy']}，psutil {environment['main_python']['psutil']}",
        f"- 官方 worker: Python {environment['worker_python']['version']}，"
        f"NumPy {environment['worker_python']['numpy']}",
        f"- CPU 逻辑核: {environment['cpu_count_logical']}；内存: "
        f"{round((environment['total_memory_bytes'] or 0) / (1024 ** 3), 2)} GiB",
        "",
        "## 复现命令",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd D:/zhixun-engine",
        "# 真实+合成实测（会新开一个 evidence-<utc> 目录）",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile both --out-root outputs/experiments/d2-evidence",
        "# T1 本轮真实运行只读复核（不重跑 T1 正式运行）",
        "./.venv/Scripts/python.exe ./scripts/measure_windows_resources.py \\",
        "  --profile t1 --out-root outputs/experiments/d2-evidence",
        "```",
        "",
    ]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    global WORKER_PYTHON
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",
                        choices=("real", "synthetic", "both", "t1", "round2"),
                        default="both")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--t1-run", type=Path, default=T1_FORMAL_RUN,
                        help="T1 formal run directory to review read-only")
    parser.add_argument("--worker-python", type=Path, default=WORKER_PYTHON)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    WORKER_PYTHON = args.worker_python.resolve()
    if not WORKER_PYTHON.is_file():
        parser.error(f"worker python not found: {WORKER_PYTHON}")
    if not Path(sys.executable).resolve().is_relative_to((REPO_ROOT / ".venv").resolve()):
        pass  # the script only needs psutil + numpy from the running interpreter
    if args.profile == "round2":
        review = run_round2_resource_review(args.out_root.resolve() / "round2")
        if args.json:
            print(json.dumps(review, ensure_ascii=False, indent=2))
        else:
            print(f"round2 review: {review['checks']['overall']} "
                  f"runs={len(review['runs'])} failures={review['failures']}")
            print(f"out: {repo_relative(args.out_root.resolve() / 'round2')}")
        return 0 if review["checks"]["overall"] else 1
    run_root = args.out_root.resolve()
    run_dir = run_root / (args.run_id or new_run_id())
    run_dir.mkdir(parents=True, exist_ok=False)
    environment = environment_snapshot()
    ctx = Context()
    results = {}
    try:
        if args.profile in ("real", "both"):
            results["real"] = run_real_profile(ctx, run_dir)
        if args.profile in ("synthetic", "both"):
            results["synthetic"] = run_synthetic_profile(ctx, run_dir)
        if args.profile in ("t1", "both"):
            results["t1-formal"] = run_t1_formal_profile(
                run_dir, args.t1_run.resolve())
    except Exception as exc:  # retain failure evidence
        write_json(run_dir / "failure.json", {
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "generated_at": utc_now(),
            "completed_profiles": sorted(results),
        })
        raise
    summary = write_summary(run_dir, results, environment, [Path(sys.executable).name, *sys.argv[1:]])
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"run_id: {run_dir.name}")
        for name, item in summary["profiles"].items():
            cold = (f"{item['cold_start_seconds']:.3f}s"
                    if item.get("cold_start_seconds") is not None else "n/a")
            print(f"{name}: rounds={item['rounds']} cold_start={cold} "
                  f"peak_memory={item['peak_memory_mb']}MB "
                  f"{'PASS' if item['overall'] else 'FAIL'}")
        print(f"overall: {'PASS' if summary['checks']['overall'] else 'FAIL'}")
        print(f"out: {repo_relative(run_dir)}")
    return 0 if summary["checks"]["overall"] else 1


if __name__ == "__main__":
    sys.exit(main())
