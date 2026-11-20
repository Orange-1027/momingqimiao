"""C-RUL 训练适配（T3 / d2-training）：官方 C 包整机分组、8 个模拟事件与续训语义。

职责
----
1. 只读核验官方 ``cpu-c-guide-20261110-v1`` 包身份，并确认它是"发动机 RUL 回归（循环）"。
2. 角色隔离：``public/train.jsonl`` 为 init_fit、``public/validation.jsonl`` 为 init_valid；
   C-MAPSS 原始 train 文件中未随包分发的整机按 ``configs/m0/manifest.v1.json``
   simulation.C 划分为 8 个按整机分组的模拟事件（FD002 4 批 + FD004 4 批）、
   旧域审计整机（FD001 86-100）与门控整机（FD003 86-100）。
3. 标签来源：官方完整 run-to-failure 轨迹上 ``RUL_cycles = T - t``（末周期=0）。
   未随包整机的特征重建（settings+sensors）与标签公式先用包内公开行逐位核验，
   通过后才用于事件/审计/门控评估；**绝不读取官方 test 文件或 RUL_FD00x.txt**，
   也不从 test 截断末尾 cycle 反推失效终点（F08）。
4. 训练适配：官方 checkpoint 续训 1 epoch（保留权重/Adam/标准化/目标缩放/seed），
   模型执行在 numpy 1.26.4 的 .venv-d01 worker 中完成，psutil 实测耗时与峰值内存。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.tasks.d0_baseline.manifest import (
    InputVerificationError,
    fixed_sample_indices,
    load_manifest,
    normalize_digest,
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.telemetry import peak_rss_bytes  # noqa: F401

TASK_KEY = "C"
TASK_SLUG = "engine"
STAGE = "d2-training"
EVIDENCE_CLASS = "A_SIMULATED"
PACKAGE_ID = "cpu-c-guide-20261110-v1"
REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"
PYTHON_MIN = (3, 10)
PYTHON_MAX = (3, 13)
NUMPY_LOCK = "1.26.4"
BASELINE_CPU_THREADS = "1"

FEATURE_COUNT = 24
SETTINGS_COUNT = 3
SENSOR_COUNT = 21
TARGET_UNIT = "cycles"
TARGET_DEFINITION = "RUL_cycles = T - t on complete run-to-failure trajectories; last cycle has RUL 0"
EXPECTED_HIDDEN = 32
EXPECTED_BATCH_SIZE = 256
EXPECTED_PARENT_STEPS = 6630
EXPECTED_PARENT_EPOCHS = 15
EXPECTED_PARAMETERS = 833
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
RAW_COLUMN_COUNT = 26

# configs/m0/manifest.v1.json simulation.C（2026-11-11 冻结）
SIMULATED_EVENTS = (
    {"event": "D1", "subset": "FD002", "first_unit": 222, "last_unit": 231},
    {"event": "D2", "subset": "FD002", "first_unit": 232, "last_unit": 241},
    {"event": "D3", "subset": "FD002", "first_unit": 242, "last_unit": 251},
    {"event": "D4", "subset": "FD002", "first_unit": 252, "last_unit": 260},
    {"event": "D5", "subset": "FD004", "first_unit": 212, "last_unit": 221},
    {"event": "D6", "subset": "FD004", "first_unit": 222, "last_unit": 231},
    {"event": "D7", "subset": "FD004", "first_unit": 232, "last_unit": 240},
    {"event": "D8", "subset": "FD004", "first_unit": 241, "last_unit": 249},
)
AUDIT_ROLE = {"subset": "FD001", "first_unit": 86, "last_unit": 100, "role": "audit_only"}
GATE_ROLE = {"subset": "FD003", "first_unit": 86, "last_unit": 100, "role": "gate_only"}
LOCKED_SPLIT = "test"
LOCKED_NOTE = (
    "官方 test 轨迹与 RUL_FD00x.txt 为锁定终测：本实验不读取，也不得用 test 截断末尾 "
    "cycle 反推失效终点（data_protocol F08）"
)

# 与 D0-3 已登记协议一致的判据
THRESHOLDS = {
    "primary_metric": "rmse_cycles",
    "min_improvement_relative": 0.01,
    "max_regression_relative": 0.01,
    "key_group_min_support": 1000,
    "key_group_rmse_worsen_limit_relative": 0.02,
    "overestimate_rate_increase_limit_pp": 2.0,
    "positive_error_p95_relative_increase_limit": 0.05,
    "exact_equality_tolerance": 1e-12,
    "metric_tolerance": 1e-9,
}
CANDIDATE_LEARNING_RATES = (0.0002, 0.0006)
CANDIDATE_EPOCHS = 1


# ---------------------------------------------------------------------------
# 基础工具（与 bearing 适配器同语义，保持两个任务模块独立可测）
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> List[Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def new_run_id(prefix: str = "engine") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = os.urandom(4).hex()
    return "d2-training-{}-{}-{}".format(prefix, stamp, nonce)


def worker_env(src_root: Path = SRC_ROOT) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(src_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["BASELINE_CPU_THREADS"] = BASELINE_CPU_THREADS
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = BASELINE_CPU_THREADS
    return env


def preflight_worker(worker_python: Path) -> Dict[str, Any]:
    worker_python = Path(worker_python)
    if not worker_python.is_file():
        raise InputVerificationError(
            "worker Python is missing: {}\ncreate .venv-d01 and install numpy==1.26.4".format(
                worker_python
            )
        )
    probe = (
        "import json, platform, sys\n"
        "import numpy\n"
        "print(json.dumps({'python': platform.python_version(),"
        " 'numpy': numpy.__version__, 'implementation': platform.python_implementation()}))\n"
    )
    completed = subprocess.run(
        [str(worker_python), "-X", "utf8", "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=worker_env(),
        timeout=120,
    )
    if completed.returncode != 0:
        raise InputVerificationError(
            "cannot probe worker Python: {}".format((completed.stderr or "").strip()[-500:])
        )
    info = json.loads(completed.stdout.strip().splitlines()[-1])
    version = tuple(int(part) for part in info["python"].split(".")[:2])
    if not PYTHON_MIN <= version < PYTHON_MAX:
        raise InputVerificationError(
            "worker Python {} outside the packaged range {}+..{}".format(
                info["python"], PYTHON_MIN, PYTHON_MAX
            )
        )
    if info["numpy"] != NUMPY_LOCK:
        raise InputVerificationError(
            "worker NumPy {} must equal the packaged lock {}".format(
                info["numpy"], NUMPY_LOCK
            )
        )
    return info


def _read_stream_safe(handle, sink: List[str]) -> None:
    try:
        sink.append(handle.read())
    finally:
        handle.close()


def run_isolated_worker(
    worker_python: Path,
    mode: str,
    job_path: Path,
    *,
    evidence_dir: Path,
    timeout: float = 1800.0,
    label: str = "",
) -> Dict[str, Any]:
    command = [
        str(worker_python),
        "-X",
        "utf8",
        "-m",
        WORKER_MODULE,
        mode,
        "--job",
        str(job_path),
    ]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        env=worker_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stdout_parts: List[str] = []
    stderr_parts: List[str] = []
    stdout_thread = threading.Thread(
        target=_read_stream_safe, args=(process.stdout, stdout_parts), daemon=True
    )
    stderr_thread = threading.Thread(
        target=_read_stream_safe, args=(process.stderr, stderr_parts), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    peak_rss = 0
    sampler_error: Optional[str] = None

    def sample_peak() -> None:
        nonlocal peak_rss, sampler_error
        try:
            import psutil
        except Exception as exc:  # pragma: no cover
            sampler_error = "psutil unavailable: {}".format(exc)
            return
        try:
            parent = psutil.Process(process.pid)
        except Exception as exc:  # pragma: no cover
            sampler_error = "process handle unavailable: {}".format(exc)
            return
        while process.poll() is None:
            try:
                peak_rss = max(peak_rss, parent.memory_info().rss)
                for child in parent.children(recursive=True):
                    try:
                        peak_rss = max(peak_rss, child.memory_info().rss)
                    except Exception:
                        continue
            except Exception:
                break
            time.sleep(0.02)

    sampler = threading.Thread(target=sample_peak, daemon=True)
    sampler.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=60)
        raise RuntimeError("isolated {} worker exceeded {:.0f}s".format(mode, timeout))
    finally:
        stdout_thread.join(timeout=30)
        stderr_thread.join(timeout=30)
        sampler.join(timeout=5)
    elapsed = time.monotonic() - started
    stdout = "".join(stdout_parts)
    stderr = "".join(stderr_parts)
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    tag = (label or mode).replace("/", "_")
    (evidence_dir / "{}.stdout.log".format(tag)).write_text(stdout, encoding="utf-8")
    (evidence_dir / "{}.stderr.log".format(tag)).write_text(stderr, encoding="utf-8")
    result = {
        "mode": mode,
        "label": label or mode,
        "command": command,
        "returncode": process.returncode,
        "wall_seconds": elapsed,
        "stdout_tail": stdout.strip().splitlines()[-5:],
        "stderr_tail": stderr.strip().splitlines()[-8:],
        "peak_rss_bytes_psutil": peak_rss if peak_rss else None,
        "peak_rss_mb_psutil": round(peak_rss / (1024 * 1024), 6) if peak_rss else None,
        "psutil_sampler_error": sampler_error,
    }
    if process.returncode != 0:
        raise RuntimeError(
            "isolated {} worker failed (exit {}): {}".format(
                mode, process.returncode, " | ".join(result["stderr_tail"])
            )
        )
    return result


# ---------------------------------------------------------------------------
# 包核验与原始 C-MAPSS 读取/重建
# ---------------------------------------------------------------------------


def flatten_paths(value: Any, path: Optional[List[Any]] = None) -> List[str]:
    path = path or []
    out: List[str] = []
    if isinstance(value, dict):
        for key in sorted(value):
            out.extend(flatten_paths(value[key], path + [("key", key)]))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            out.extend(flatten_paths(child, path + [("index", index)]))
    else:
        out.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
    return out


def unit_key(subset: str, split: str, unit: int) -> str:
    return "{}|{}|u{}".format(subset, split, int(unit))


def scan_public_split(path: Path) -> Dict[str, Any]:
    rows = read_jsonl(path)
    if not rows:
        raise InputVerificationError("empty dataset: {}".format(path))
    feature_paths = flatten_paths(rows[0]["inputs"])
    units: Dict[str, List[Tuple[int, float, str]]] = {}
    for row in rows:
        meta = row.get("meta") or {}
        key = unit_key(meta["source_subset"], meta["source_split"], int(meta["unit"]))
        cycle = int(meta["cycle"])
        expected_id = "{}_{}_u{:04d}_c{:05d}".format(
            meta["source_subset"].lower(), meta["source_split"], int(meta["unit"]), cycle
        )
        if row["id"] != expected_id:
            raise InputVerificationError("{} id mismatch".format(row["id"]))
        units.setdefault(key, []).append((cycle, float(row["answer"]), row["id"]))
    table: Dict[str, Any] = {}
    label_ok = True
    for key, items in sorted(units.items()):
        items.sort()
        cycles = [cycle for cycle, _, _ in items]
        answers = [answer for _, answer, _ in items]
        last = max(cycles)
        contiguous = cycles == list(range(1, len(items) + 1))
        match = all(abs(answer - (last - cycle)) == 0.0 for answer, cycle in zip(answers, cycles))
        label_ok = label_ok and contiguous and match
        table[key] = {
            "rows": len(items),
            "cycle_min": min(cycles),
            "cycle_max": last,
            "cycle_contiguous_from_1": contiguous,
            "answer_equals_last_cycle_minus_cycle": match,
            "answer_min": min(answers),
        }
    per_subset: Dict[str, Any] = {}
    for key in table:
        subset = key.split("|")[0]
        entry = per_subset.setdefault(subset, {"units": 0, "rows": 0, "unit_ids": []})
        entry["units"] += 1
        entry["rows"] += table[key]["rows"]
        entry["unit_ids"].append(int(key.split("u")[-1]))
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "feature_count": len(feature_paths),
        "feature_paths": feature_paths,
        "units": table,
        "per_subset": per_subset,
        "label_definition_verified": bool(label_ok),
        "ids_unique": len({row["id"] for row in rows}) == len(rows),
    }


def read_raw_train(data_root: Path, subset: str) -> np.ndarray:
    """Read only the raw C-MAPSS *train* trajectory file (never test/RUL files)."""

    if subset not in SUBSETS:
        raise ValueError("unsupported subset {}".format(subset))
    path = Path(data_root) / "CMAPSSData" / "train_{}.txt".format(subset)
    if not path.is_file():
        raise InputVerificationError("missing raw train file: {}".format(path))
    matrix = np.loadtxt(path)
    if matrix.ndim != 2 or matrix.shape[1] != RAW_COLUMN_COUNT:
        raise InputVerificationError(
            "{} expected Nx{} columns, got {}".format(path, RAW_COLUMN_COUNT, matrix.shape)
        )
    return matrix


def raw_unit_table(matrix: np.ndarray) -> Dict[str, Any]:
    units: Dict[str, Any] = {}
    for unit in sorted(set(int(value) for value in matrix[:, 0])):
        block = matrix[matrix[:, 0] == unit]
        cycles = block[:, 1].astype(np.int64)
        last = int(cycles.max())
        units[int(unit)] = {
            "rows": int(len(cycles)),
            "cycle_min": int(cycles.min()),
            "cycle_max": last,
            "contiguous": list(cycles) == list(range(1, len(cycles) + 1)),
        }
    return units


def records_from_raw(
    matrix: np.ndarray, *, subset: str, units: Sequence[int], role: str, split: str = "train"
) -> List[Dict[str, Any]]:
    """Build official-schema records for whole engines from a complete raw trajectory."""

    wanted = set(int(unit) for unit in units)
    records: List[Dict[str, Any]] = []
    for unit in sorted(wanted):
        block = matrix[matrix[:, 0] == unit]
        if not len(block):
            raise InputVerificationError("{} has no raw unit {}".format(subset, unit))
        cycles = block[:, 1].astype(np.int64)
        if list(cycles) != list(range(1, len(cycles) + 1)):
            raise InputVerificationError(
                "{} unit {} cycles are not 1..T".format(subset, unit)
            )
        last = int(cycles.max())
        for row, cycle in zip(block, cycles):
            records.append(
                {
                    "id": "{}_{}_u{:04d}_c{:05d}".format(
                        subset.lower(), split, int(unit), int(cycle)
                    ),
                    "inputs": {
                        "settings": [float(value) for value in row[2:5]],
                        "sensors": [float(value) for value in row[5:26]],
                    },
                    "answer": int(last - int(cycle)),
                    "meta": {
                        "source_subset": subset,
                        "source_split": split,
                        "unit": int(unit),
                        "cycle": int(cycle),
                        "role": role,
                    },
                }
            )
    return records


def verify_engine_package(
    *, zip_dir: Path, baseline_root: Path, manifest_path: Optional[Path] = None
) -> Dict[str, Any]:
    manifest = load_manifest(manifest_path)
    verified = verify_task(manifest, TASK_KEY, Path(zip_dir), Path(baseline_root))
    facts: Dict[str, Any] = {
        "stage": STAGE,
        "task_key": TASK_KEY,
        "task_slug": TASK_SLUG,
        "evidence_class": EVIDENCE_CLASS,
        "package_id": PACKAGE_ID,
        "zip": {"name": verified.zip_name, "sha256": "sha256:" + verified.zip_sha256},
        "checkpoint": {
            "path": str(verified.checkpoint_path),
            "sha256": "sha256:" + verified.checkpoint_sha256,
        },
        "profile": {
            "path": str(verified.profile_path),
            "sha256": "sha256:" + verified.profile_sha256,
            "content": verified.profile,
        },
        "train": {
            "path": str(verified.baseline_dir / verified.member_sha256["train"]["member"]),
            "member": verified.member_sha256["train"]["member"],
            "sha256": "sha256:" + verified.train_member_sha256,
            "rows": verified.train_rows,
        },
        "validation": {
            "path": str(verified.validation_path),
            "member": verified.member_sha256["validation"]["member"],
            "sha256": "sha256:" + verified.validation_sha256,
            "rows": verified.validation_rows,
        },
        "source_sha256": {
            name: "sha256:" + value for name, value in sorted(verified.source_sha256.items())
        },
        "feature_count": len(verified.feature_paths),
        "feature_paths": list(verified.feature_paths),
        "feature_schema_sha256": sha256_bytes(
            json.dumps(list(verified.feature_paths), ensure_ascii=False).encode("utf-8")
        ),
        "hidden": verified.hidden,
        "parameter_count": verified.parameter_count,
        "steps": verified.steps,
        "epochs": verified.epochs,
        "seed": verified.seed,
        "classes": list(verified.classes),
        "unit": verified.unit,
        "task_type": verified.task_type,
        "batch_size": int(verified.profile["batch_size"]),
        "baseline_info": verified.baseline_info,
        "training_report": verified.training_report,
        "member_sha256": verified.member_sha256,
        "label_provenance": {
            "status": "draft",
            "method": TARGET_DEFINITION,
            "source_artifact": "cpu-c-guide-20261110-v1/TASK.md (RUL_cycles = T - t)",
            "scope": "C-RUL regression target only; official scoring formula/script remains Q07",
            "verified_from_data": True,
        },
        "simulated_events": [dict(item) for item in SIMULATED_EVENTS],
        "audit_role": dict(AUDIT_ROLE),
        "gate_role": dict(GATE_ROLE),
        "locked": {
            "split": LOCKED_SPLIT,
            "paths": [
                "CMAPSSData/test_FD001.txt",
                "CMAPSSData/test_FD002.txt",
                "CMAPSSData/test_FD003.txt",
                "CMAPSSData/test_FD004.txt",
                "CMAPSSData/RUL_FD001.txt",
                "CMAPSSData/RUL_FD002.txt",
                "CMAPSSData/RUL_FD003.txt",
                "CMAPSSData/RUL_FD004.txt",
            ],
            "note": LOCKED_NOTE,
            "accessed": False,
        },
        "checks": {},
    }
    checks = facts["checks"]
    checks["task_is_cregression"] = (
        verified.task_type == "regression" and verified.unit == TARGET_UNIT
    )
    checks["hidden_width_32"] = verified.hidden == EXPECTED_HIDDEN
    checks["parameter_count_833"] = verified.parameter_count == EXPECTED_PARAMETERS
    checks["batch_size_256"] = verified.profile.get("batch_size") == EXPECTED_BATCH_SIZE
    checks["parent_steps_6630"] = verified.steps == EXPECTED_PARENT_STEPS
    checks["parent_epochs_15"] = verified.epochs == EXPECTED_PARENT_EPOCHS
    checks["package_id"] = verified.baseline_info.get("id") == PACKAGE_ID
    checks["label_status_declared"] = verified.baseline_info.get("label_status") == "draft"
    report = verified.training_report
    checks["training_task_regression"] = report.get("task") == "regression"
    checks["training_profile_C"] = report.get("profile") == "C"
    checks["training_input_features_24"] = report.get("input_features") == FEATURE_COUNT
    checks["training_rows_113089"] = report.get("train_rows") == 113089
    checks["training_validation_rows_23049"] = report.get("validation_rows") == 23049
    checks["training_final_steps_6630"] = report.get("final_steps") == EXPECTED_PARENT_STEPS
    checks["training_final_epochs_15"] = report.get("final_epochs") == EXPECTED_PARENT_EPOCHS
    train_facts = scan_public_split(Path(facts["train"]["path"]))
    valid_facts = scan_public_split(Path(facts["validation"]["path"]))
    facts["data"] = {"train": train_facts, "validation": valid_facts}
    train_units = set(train_facts["units"])
    valid_units = set(valid_facts["units"])
    checks["feature_schema_matches_manifest"] = (
        train_facts["feature_paths"] == list(verified.feature_paths)
        and valid_facts["feature_paths"] == list(verified.feature_paths)
        and train_facts["feature_count"] == FEATURE_COUNT
    )
    checks["train_rows"] = train_facts["rows"] == verified.train_rows
    checks["validation_rows"] = valid_facts["rows"] == verified.validation_rows
    checks["engine_isolated"] = not (train_units & valid_units)
    checks["label_definition_verified"] = (
        train_facts["label_definition_verified"] and valid_facts["label_definition_verified"]
    )
    failed = [name for name, ok in checks.items() if isinstance(ok, bool) and not ok]
    if failed:
        raise InputVerificationError(
            "engine package verification failed: {}".format(", ".join(failed))
        )
    facts["verified"] = verified
    return {"verified": verified, "facts": facts}


def converter_equivalence_report(
    *, data_root: Path, facts: Dict[str, Any]
) -> Dict[str, Any]:
    """Rebuild every packaged public row from raw train files and compare exactly.

    Proves that (a) settings/sensors columns are the official 24 features and
    (b) the RUL label is ``last_cycle - cycle`` for whole-engine trajectories.
    """

    data_root = Path(data_root)
    raw: Dict[str, np.ndarray] = {
        subset: read_raw_train(data_root, subset) for subset in SUBSETS
    }
    tables: Dict[str, Dict[int, np.ndarray]] = {}
    for subset, matrix in raw.items():
        for unit in sorted(set(int(value) for value in matrix[:, 0])):
            tables.setdefault(subset, {})[unit] = matrix[matrix[:, 0] == unit]
    package_rows: Dict[str, Dict[str, Any]] = {}
    for name in ("train", "validation"):
        for row in read_jsonl(Path(facts["data"][name]["path"])):
            package_rows[row["id"]] = row
    matched = 0
    id_mismatch = 0
    value_mismatch = 0
    answer_mismatch = 0
    max_abs_value_diff = 0.0
    examples: List[Dict[str, Any]] = []
    for identity, row in package_rows.items():
        meta = row["meta"]
        subset = meta["source_subset"]
        unit = int(meta["unit"])
        cycle = int(meta["cycle"])
        block = tables[subset][unit]
        target_row = block[int(cycle) - 1]
        expected_id = "{}_{}_u{:04d}_c{:05d}".format(
            subset.lower(), meta["source_split"], unit, cycle
        )
        if expected_id != identity:
            id_mismatch += 1
            continue
        settings_ok = list(target_row[2:5]) == [
            float(value) for value in row["inputs"]["settings"]
        ]
        sensors_ok = all(
            float(a) == float(b)
            for a, b in zip(target_row[5:26], row["inputs"]["sensors"])
        )
        if not (settings_ok and sensors_ok):
            value_mismatch += 1
            if len(examples) < 10:
                examples.append({"id": identity, "settings_ok": settings_ok,
                                 "sensors_ok": sensors_ok})
            continue
        for a, b in zip(target_row[5:26], row["inputs"]["sensors"]):
            max_abs_value_diff = max(max_abs_value_diff, abs(float(a) - float(b)))
        last = int(block[:, 1].max())
        if int(row["answer"]) != last - cycle:
            answer_mismatch += 1
            if len(examples) < 10:
                examples.append({"id": identity, "answer": row["answer"],
                                 "expected": last - cycle})
            continue
        matched += 1
    verified_ok = (
        id_mismatch == 0
        and value_mismatch == 0
        and answer_mismatch == 0
        and matched == len(package_rows)
    )
    return {
        "method": (
            "rebuild every packaged public row from raw CMAPSS train trajectory rows "
            "(settings=cols 3-5, sensors=cols 6-26, RUL=last_cycle-cycle) and compare"
        ),
        "verified": bool(verified_ok),
        "package_rows": len(package_rows),
        "matched_rows": matched,
        "id_mismatch": id_mismatch,
        "value_mismatch": value_mismatch,
        "answer_mismatch": answer_mismatch,
        "max_abs_value_diff": max_abs_value_diff,
        "examples": examples,
        "raw_conversion_status": "verified" if verified_ok else "blocked",
    }


def verify_role_partition(
    *, data_root: Path, facts: Dict[str, Any]
) -> Dict[str, Any]:
    """Prove raw train units are exactly partitioned into packaged/event/audit/gate roles."""

    data_root = Path(data_root)
    raw_unions: Dict[str, Any] = {}
    partition: Dict[str, Any] = {}
    overlaps: List[Dict[str, Any]] = []
    for subset in SUBSETS:
        matrix = read_raw_train(data_root, subset)
        raw_units = set(raw_unit_table(matrix))
        packaged = set()
        for name in ("train", "validation"):
            for key in facts["data"][name]["units"]:
                if key.split("|")[0] == subset:
                    packaged.add(int(key.split("u")[-1]))
        events = set()
        event_rows = 0
        for event in SIMULATED_EVENTS:
            if event["subset"] != subset:
                continue
            wanted = set(range(event["first_unit"], event["last_unit"] + 1))
            events |= wanted
            event_rows += int(
                matrix[
                    (matrix[:, 0] >= event["first_unit"])
                    & (matrix[:, 0] <= event["last_unit"])
                ].shape[0]
            )
        audit = set()
        audit_rows = 0
        if AUDIT_ROLE["subset"] == subset:
            audit = set(range(AUDIT_ROLE["first_unit"], AUDIT_ROLE["last_unit"] + 1))
            audit_rows = int(
                matrix[
                    (matrix[:, 0] >= AUDIT_ROLE["first_unit"])
                    & (matrix[:, 0] <= AUDIT_ROLE["last_unit"])
                ].shape[0]
            )
        gate = set()
        gate_rows = 0
        if GATE_ROLE["subset"] == subset:
            gate = set(range(GATE_ROLE["first_unit"], GATE_ROLE["last_unit"] + 1))
            gate_rows = int(
                matrix[
                    (matrix[:, 0] >= GATE_ROLE["first_unit"])
                    & (matrix[:, 0] <= GATE_ROLE["last_unit"])
                ].shape[0]
            )
        assigned = packaged | events | audit | gate
        for name, group in (
            ("packaged", packaged),
            ("events", events),
            ("audit", audit),
            ("gate", gate),
        ):
            for other_name, other in (
                ("packaged", packaged),
                ("events", events),
                ("audit", audit),
                ("gate", gate),
            ):
                if name < other_name and group & other:
                    overlaps.append({"subset": subset, "a": name, "b": other_name,
                                     "units": sorted(group & other)})
        if assigned != raw_units:
            overlaps.append(
                {
                    "subset": subset,
                    "unassigned_units": sorted(raw_units - assigned),
                    "unknown_units": sorted(assigned - raw_units),
                }
            )
        raw_unions[subset] = {
            "raw_train_units": len(raw_units),
            "raw_train_rows": int(matrix.shape[0]),
            "packaged_units": len(packaged),
            "event_units": len(events),
            "event_rows": event_rows,
            "audit_units": len(audit),
            "audit_rows": audit_rows,
            "gate_units": len(gate),
            "gate_rows": gate_rows,
            "assigned_units": len(assigned),
        }
        partition[subset] = {
            "packaged": sorted(packaged),
            "events": sorted(events),
            "audit": sorted(audit),
            "gate": sorted(gate),
        }
    return {
        "verified": not overlaps,
        "per_subset": raw_unions,
        "overlaps_or_gaps": overlaps,
        "locked_test_split_read": False,
        "locked_note": LOCKED_NOTE,
        "note": (
            "事件/审计/门控整机均来自原始 train 轨迹；官方 test 与 RUL 真值文件从未读取"
        ),
    }


def build_event_records(
    *, data_root: Path, raw_cache: Dict[str, np.ndarray], event: Dict[str, Any]
) -> Dict[str, Any]:
    matrix = raw_cache[event["subset"]]
    units = list(range(event["first_unit"], event["last_unit"] + 1))
    records = records_from_raw(matrix, subset=event["subset"], units=units,
                               role="dev_stream", split="train")
    for record in records:
        record["meta"]["event"] = event["event"]
    return {
        "event": event["event"],
        "subset": event["subset"],
        "unit_range": [event["first_unit"], event["last_unit"]],
        "units": units,
        "records": records,
        "rows": len(records),
    }


def build_audit_gate_records(
    *, raw_cache: Dict[str, np.ndarray], role: Dict[str, Any]
) -> Dict[str, Any]:
    matrix = raw_cache[role["subset"]]
    units = list(range(role["first_unit"], role["last_unit"] + 1))
    records = records_from_raw(matrix, subset=role["subset"], units=units,
                               role=role["role"], split="train")
    return {
        "role": role["role"],
        "subset": role["subset"],
        "unit_range": [role["first_unit"], role["last_unit"]],
        "units": units,
        "records": records,
        "rows": len(records),
    }


# ---------------------------------------------------------------------------
# 训练作业构造（官方 C 续训语义）
# ---------------------------------------------------------------------------


def expected_step_increment(train_rows: int, batch_size: int) -> int:
    return int(math.ceil(float(train_rows) / float(batch_size)))


def build_train_job(
    *,
    facts: Dict[str, Any],
    learning_rate: float,
    epochs: int,
    output: Path,
    stage_id: str,
    report_path: Path,
) -> Dict[str, Any]:
    verified = facts["verified"]
    increment = expected_step_increment(facts["train"]["rows"], facts["batch_size"])
    return {
        "mode": "train",
        "continuation": True,
        "task_key": TASK_KEY,
        "task_slug": TASK_SLUG,
        "task_type": facts["task_type"],
        "unit": facts["unit"],
        "baseline_dir": str(verified.baseline_dir),
        "profile": facts["profile"]["path"],
        "train": facts["train"]["path"],
        "validation": facts["validation"]["path"],
        "resume": facts["checkpoint"]["path"],
        "from_baseline": None,
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "output": str(output),
        "report_path": str(report_path),
        "stage_id": stage_id,
        "classes": list(facts["classes"]),
        "feature_paths": list(facts["feature_paths"]),
        "label_provenance": None,
        "expected": {
            "profile_sha256": normalize_digest(facts["profile"]["sha256"]),
            "train_sha256": normalize_digest(facts["train"]["sha256"]),
            "validation_sha256": normalize_digest(facts["validation"]["sha256"]),
            "parent_checkpoint_sha256": normalize_digest(facts["checkpoint"]["sha256"]),
            "parent_steps": facts["steps"],
            "parent_epochs": facts["epochs"],
            "steps": facts["steps"] + increment * int(epochs),
            "epochs": facts["epochs"] + int(epochs),
            "batch_size": facts["batch_size"],
            "seed": facts["seed"],
            "hidden": facts["hidden"],
            "parameter_count": facts["parameter_count"],
            "train_rows": facts["train"]["rows"],
            "validation_rows": facts["validation"]["rows"],
            "classes": list(facts["classes"]),
            "source_sha256": verified.source_sha256,
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        },
    }


def build_predict_job(
    *,
    facts: Dict[str, Any],
    checkpoint_path: Path,
    checkpoint_sha256: str,
    requests_path: Path,
    predictions_out: Path,
    report_path: Path,
    request_rows: int,
    steps: int,
    epochs: int,
    label: str = "predict",
) -> Dict[str, Any]:
    verified = facts["verified"]
    return {
        "mode": "predict",
        "label": label,
        "task_key": TASK_KEY,
        "task_slug": TASK_SLUG,
        "task_type": facts["task_type"],
        "baseline_dir": str(verified.baseline_dir),
        "checkpoint": str(checkpoint_path),
        "profile": facts["profile"]["path"],
        "requests": str(requests_path),
        "predictions_out": str(predictions_out),
        "report_path": str(report_path),
        "classes": list(facts["classes"]),
        "feature_paths": list(facts["feature_paths"]),
        "request_rows": int(request_rows),
        "fixed_indices": fixed_sample_indices(int(request_rows)),
        "tolerance": THRESHOLDS["metric_tolerance"],
        "expected": {
            "hidden": facts["hidden"],
            "parameter_count": facts["parameter_count"],
            "steps": int(steps),
            "epochs": int(epochs),
            "seed": facts["seed"],
            "checkpoint_sha256": normalize_digest(checkpoint_sha256),
            "profile_sha256": normalize_digest(facts["profile"]["sha256"]),
            "source_sha256": verified.source_sha256,
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        },
    }


def build_paired_job(
    *,
    facts: Dict[str, Any],
    validation_path: Path,
    validation_sha256: str,
    rows: int,
    reference_sealed: Path,
    reference_sha256: str,
    candidate_sealed: Path,
    candidate_sha256: str,
    report_path: Path,
) -> Dict[str, Any]:
    verified = facts["verified"]
    return {
        "mode": "paired",
        "task_key": TASK_KEY,
        "task_slug": TASK_SLUG,
        "task_type": facts["task_type"],
        "unit": facts["unit"],
        "baseline_dir": str(verified.baseline_dir),
        "validation": str(validation_path),
        "reference_sealed": str(reference_sealed),
        "candidate_sealed": str(candidate_sealed),
        "report_path": str(report_path),
        "classes": list(facts["classes"]),
        "feature_paths": list(facts["feature_paths"]),
        "tolerance": THRESHOLDS["metric_tolerance"],
        "expected": {
            "validation_sha256": normalize_digest(validation_sha256),
            "reference_sealed_sha256": normalize_digest(reference_sha256),
            "candidate_sealed_sha256": normalize_digest(candidate_sha256),
            "rows": int(rows),
            "numpy_version": NUMPY_LOCK,
            "python_min": list(PYTHON_MIN),
            "python_max": list(PYTHON_MAX),
        },
    }


def build_requests_file(records: Sequence[Dict[str, Any]], path: Path) -> None:
    write_jsonl(path, ({"task": "regression", "inputs": row["inputs"]} for row in records))


def seal_predictions(ids: Sequence[str], raw_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(ids) != len(raw_rows):
        raise RuntimeError("raw prediction rows != ids")
    sealed = []
    for identity, row in zip(ids, raw_rows):
        if not isinstance(row, dict) or set(row) != {"outputs"}:
            raise RuntimeError("raw prediction line must contain only outputs")
        sealed.append({"id": identity, "outputs": row["outputs"]})
    return sealed


# ---------------------------------------------------------------------------
# 指标与判定（data_protocol.evaluation.rul 口径，单位=cycles）
# ---------------------------------------------------------------------------


def regression_metrics(predictions: Sequence[float], truths: Sequence[float]) -> Dict[str, Any]:
    predicted = np.asarray([float(value) for value in predictions], dtype=np.float64)
    expected = np.asarray([float(value) for value in truths], dtype=np.float64)
    if predicted.shape != expected.shape or not len(predicted):
        raise ValueError("prediction/truth shape mismatch")
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(expected)):
        raise ValueError("non-finite predictions or truths")
    error = predicted - expected
    positive = np.maximum(error, 0.0)
    return {
        "n_samples": int(len(predicted)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "max_abs_error": float(np.max(np.abs(error))),
        "overestimate_count": int(np.sum(error > 0)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_error_p95": float(np.percentile(positive, 95)),
        "positive_error_p99": float(np.percentile(positive, 99)),
        "error_direction": "e = sealed prediction - truth; e>0 means the RUL is overestimated",
        "target_unit": TARGET_UNIT,
    }


def group_regression(
    *, ids: Sequence[str], predictions: Sequence[float], truths: Sequence[float],
    group_by_id: Dict[str, str],
) -> List[Dict[str, Any]]:
    blocks: Dict[str, List[int]] = {}
    for index, identity in enumerate(ids):
        key = group_by_id.get(identity)
        if key is None:
            raise ValueError("missing group for {}".format(identity))
        blocks.setdefault(key, []).append(index)
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
    table = []
    for key in sorted(blocks):
        indices = np.asarray(blocks[key], dtype=np.int64)
        table.append(
            {
                "group": key,
                "count": int(len(indices)),
                **regression_metrics(predicted[indices], expected[indices]),
            }
        )
    return table


def delta_metric_table(
    reference: Sequence[Dict[str, Any]], candidate: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    reference_by_group = {row["group"]: row for row in reference}
    table = []
    for row in candidate:
        base = reference_by_group.get(row["group"])
        if base is None:
            raise ValueError("group not present in reference: {}".format(row["group"]))
        table.append(
            {
                "group": row["group"],
                "count": row["count"],
                "reference": base,
                "candidate": row,
                "delta": {
                    "rmse": row["rmse"] - base["rmse"],
                    "rmse_relative": (row["rmse"] - base["rmse"]) / base["rmse"]
                    if base["rmse"]
                    else None,
                    "mae": row["mae"] - base["mae"],
                    "mae_relative": (row["mae"] - base["mae"]) / base["mae"]
                    if base["mae"]
                    else None,
                    "overestimate_rate_pp": 100.0
                    * (row["overestimate_rate"] - base["overestimate_rate"]),
                    "positive_error_p95": row["positive_error_p95"]
                    - base["positive_error_p95"],
                },
            }
        )
    return table


def decide_candidate(
    name: str,
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
    groups: Sequence[Dict[str, Any]],
    thresholds: Dict[str, Any],
    protocol_sha256: str,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ref_rmse = float(reference["rmse"])
    cand_rmse = float(candidate["rmse"])
    relative = (cand_rmse - ref_rmse) / ref_rmse if ref_rmse else None
    key_group_regressions = []
    evidence_insufficient = []
    for row in groups:
        if row["count"] < int(thresholds["key_group_min_support"]):
            evidence_insufficient.append(
                {
                    "group": row["group"],
                    "count": row["count"],
                    "reason": "count below key-group minimum {}".format(
                        thresholds["key_group_min_support"]
                    ),
                }
            )
            continue
        delta = row["delta"]["rmse_relative"]
        if delta is not None and delta > thresholds["key_group_rmse_worsen_limit_relative"]:
            key_group_regressions.append({"group": row["group"], "rmse_relative": delta})
    risk_flags = []
    overestimate_pp = 100.0 * (
        float(candidate["overestimate_rate"]) - float(reference["overestimate_rate"])
    )
    p95_relative = None
    if reference["positive_error_p95"]:
        p95_relative = (
            float(candidate["positive_error_p95"])
            - float(reference["positive_error_p95"])
        ) / float(reference["positive_error_p95"])
    if overestimate_pp > thresholds["overestimate_rate_increase_limit_pp"]:
        risk_flags.append({"flag": "overestimate_rate_increase_pp", "value": overestimate_pp})
    if (
        p95_relative is not None
        and p95_relative > thresholds["positive_error_p95_relative_increase_limit"]
    ):
        risk_flags.append({"flag": "positive_error_p95_relative_increase", "value": p95_relative})
    if (
        relative is not None
        and relative <= -thresholds["min_improvement_relative"]
        and not key_group_regressions
        and not risk_flags
    ):
        status = "IMPROVED"
        conclusion = "CANDIDATE_BETTER_RETAIN_FOR_NEXT_ROUND"
    elif (
        (relative is not None and relative >= thresholds["max_regression_relative"])
        or key_group_regressions
        or risk_flags
    ):
        status = "REGRESSED"
        conclusion = "KEEP_ORIGINAL"
    else:
        status = "NO_MATERIAL_CHANGE"
        conclusion = "KEEP_ORIGINAL"
    return {
        "candidate": name,
        "protocol_sha256": protocol_sha256,
        "primary": {
            "metric": thresholds["primary_metric"],
            "reference": ref_rmse,
            "candidate": cand_rmse,
            "delta": cand_rmse - ref_rmse,
            "relative_delta": relative,
            "min_improvement_relative": thresholds["min_improvement_relative"],
            "mae_delta": float(candidate["mae"]) - float(reference["mae"]),
        },
        "status": status,
        "conclusion": conclusion,
        "flags": {
            "key_group_regressions": key_group_regressions,
            "evidence_insufficient": evidence_insufficient,
            "risk_flags": risk_flags,
        },
        "diagnostics": diagnostics or {},
        "thresholds": thresholds,
        "note": (
            "development paired comparison only; nothing is promoted and the official "
            "checkpoint stays the accepted artifact unless a later round decides otherwise"
        ),
    }


def event_verdict(
    event: str,
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
    thresholds: Dict[str, Any],
    units: Sequence[int],
) -> Dict[str, Any]:
    relative = (float(candidate["rmse"]) - float(reference["rmse"])) / float(
        reference["rmse"]
    )
    over_pp = 100.0 * (
        float(candidate["overestimate_rate"]) - float(reference["overestimate_rate"])
    )
    if relative <= -thresholds["min_improvement_relative"] and over_pp <= (
        thresholds["overestimate_rate_increase_limit_pp"]
    ):
        verdict = "IMPROVED"
    elif relative > thresholds["max_regression_relative"] or over_pp > (
        thresholds["overestimate_rate_increase_limit_pp"]
    ):
        verdict = "REGRESSED"
    else:
        verdict = "NO_MATERIAL_CHANGE"
    return {
        "event": event,
        "independent_units": len(units),
        "rows": reference["n_samples"],
        "verdict": verdict,
        "rmse_relative": relative,
        "overestimate_rate_pp": over_pp,
        "reference_rmse": reference["rmse"],
        "candidate_rmse": candidate["rmse"],
        "reference_overestimate_rate": reference["overestimate_rate"],
        "candidate_overestimate_rate": candidate["overestimate_rate"],
        "reference_positive_error_p95": reference["positive_error_p95"],
        "candidate_positive_error_p95": candidate["positive_error_p95"],
    }


def continuation_checks(
    *,
    facts: Dict[str, Any],
    train_report: Dict[str, Any],
    parent_sha_before: str,
    parent_sha_after: str,
    expected_increment: int,
    epochs: int,
    learning_rate: float,
) -> Dict[str, Any]:
    report = train_report["report"]
    parent_state = train_report["parent"]["state"]
    candidate_state = train_report["candidate_state"]
    reload_meta = train_report["reload"]["meta"]
    return {
        "parent_checkpoint_sha256_before": parent_sha_before,
        "parent_checkpoint_sha256_after": parent_sha_after,
        "parent_sha_verified_before": parent_sha_before
        == normalize_digest(facts["checkpoint"]["sha256"]),
        "parent_unchanged_after": parent_sha_after == parent_sha_before,
        "resumed_from_official_parent": train_report.get("continuation") is True
        and train_report["parent"]["used"] is True
        and normalize_digest(train_report["parent"]["sha256"])
        == normalize_digest(facts["checkpoint"]["sha256"]),
        "steps_increment_exact": report["final_steps"]
        == facts["steps"] + expected_increment * epochs,
        "epochs_increment_exact": report["final_epochs"] == facts["epochs"] + epochs,
        "normalization_preserved": candidate_state["mean_sha256"]
        == parent_state["mean_sha256"]
        and candidate_state["scale_sha256"] == parent_state["scale_sha256"],
        "target_scaling_preserved": candidate_state["target_mean"]
        == parent_state["target_mean"]
        and candidate_state["target_scale"] == parent_state["target_scale"],
        "adam_moments_present": candidate_state["adam_first_abs_sum"] > 0
        and candidate_state["adam_second_abs_sum"] > 0,
        "seed_preserved": report["seed"] == facts["seed"],
        "batch_size_preserved": report["batch_size"] == facts["batch_size"],
        "learning_rate_applied": report["learning_rate"] == learning_rate,
        "candidate_reloaded_by_official_loader": bool(train_report["reload"]["loaded"]),
        "reloaded_steps": reload_meta["steps"],
        "reloaded_epochs": reload_meta["epochs"],
    }


def evaluate_arm_from_sealed(
    *,
    records: Sequence[Dict[str, Any]],
    sealed: Sequence[Dict[str, Any]],
    group_key: str,
) -> Dict[str, Any]:
    if len(records) != len(sealed):
        raise RuntimeError("sealed rows != records")
    predictions: List[float] = []
    truths: List[float] = []
    ids: List[str] = []
    group_by_id: Dict[str, str] = {}
    for record, row in zip(records, sealed):
        if row["id"] != record["id"]:
            raise RuntimeError("sealed id order mismatch")
        outputs = row["outputs"]
        if not isinstance(outputs, dict) or set(outputs) != {"value"}:
            raise RuntimeError("sealed regression outputs must be outputs.value")
        predictions.append(float(outputs["value"]))
        truths.append(float(record["answer"]))
        ids.append(record["id"])
        meta = record.get("meta") or {}
        if group_key == "unit":
            group_by_id[record["id"]] = "{}_u{}".format(
                meta["source_subset"], meta["unit"]
            )
        elif group_key == "subset":
            group_by_id[record["id"]] = str(meta["source_subset"])
        else:
            raise ValueError("unsupported group key {}".format(group_key))
    overall = regression_metrics(predictions, truths)
    groups = group_regression(
        ids=ids, predictions=predictions, truths=truths, group_by_id=group_by_id
    )
    return {"overall": overall, "groups": groups, "predictions": predictions, "truths": truths}


__all__ = [
    "TASK_KEY",
    "TASK_SLUG",
    "STAGE",
    "EVIDENCE_CLASS",
    "PACKAGE_ID",
    "FEATURE_COUNT",
    "SUBSETS",
    "SIMULATED_EVENTS",
    "AUDIT_ROLE",
    "GATE_ROLE",
    "LOCKED_SPLIT",
    "LOCKED_NOTE",
    "THRESHOLDS",
    "CANDIDATE_LEARNING_RATES",
    "CANDIDATE_EPOCHS",
    "utc_now",
    "write_json",
    "write_jsonl",
    "read_jsonl",
    "new_run_id",
    "worker_env",
    "preflight_worker",
    "run_isolated_worker",
    "flatten_paths",
    "unit_key",
    "scan_public_split",
    "read_raw_train",
    "raw_unit_table",
    "records_from_raw",
    "verify_engine_package",
    "converter_equivalence_report",
    "verify_role_partition",
    "build_event_records",
    "build_audit_gate_records",
    "expected_step_increment",
    "build_train_job",
    "build_predict_job",
    "build_paired_job",
    "build_requests_file",
    "seal_predictions",
    "regression_metrics",
    "group_regression",
    "delta_metric_table",
    "decide_candidate",
    "event_verdict",
    "continuation_checks",
    "evaluate_arm_from_sealed",
]
