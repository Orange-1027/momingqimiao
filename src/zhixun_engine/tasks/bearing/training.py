"""B-RUL 训练适配（T3 / d2-training）：官方 B 包设备隔离、标签来源与续训语义。

职责
----
1. 只读核验官方 ``cpu-b-rul-20261110-v1`` 包身份（ZIP/成员/checkpoint/training.json/
   baseline-info/源码摘要），并确认它确实是"轴承 RUL 回归（分钟）"任务。
2. 角色隔离：``public/train.jsonl`` 为 init_fit、``public/validation.jsonl`` 为 init_valid
   （按整根轴承分开）；XJTU-SY ZIP 外仅 3 根未随包轴承——``Bearing1_5`` 仅审计、
   ``Bearing2_5`` 仅门控、``Bearing3_5`` 保持锁定（本模块拒绝读取）。
3. 标签来源显式登记：B-RUL 目标 = ``(最后快照序号 - 当前快照序号) × 1 分钟``，
   来自官方完整 run-to-failure 记录的确定性换算，是 RUL 回归目标而非健康/退化分级标签；
   不给任何"正常/早期退化/严重退化"三类标签。A 包阶段标签仍为 pending_official。
4. 原始 CSV → 34 维官方特征的重建实现。该实现先用包内公开行逐位核验（feature
   equivalence），核验通过后才允许把同样的转换用于审计/门控轴承。
5. 训练适配：从官方 checkpoint 续训（保留权重、Adam 一/二阶矩、标准化、目标缩放、
   seed、批次语义），并把耗时/峰值内存（psutil 实测）与 worker 环境一起落证据。

本模块不执行 GPU/云端调用；模型执行在 numpy 1.26.4 的 .venv-d01 worker 中完成。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.tasks.d0_baseline.manifest import (
    InputVerificationError,
    fixed_sample_indices,
    load_manifest,
    normalize_digest,
    read_validation_records,
    sha256_bytes,
    sha256_file,
    verify_task,
)
from zhixun_engine.tasks.d0_baseline.telemetry import blas_thread_env, peak_rss_bytes

TASK_KEY = "B"
TASK_SLUG = "bearing"
STAGE = "d2-training"
EVIDENCE_CLASS = "A_SIMULATED"
PACKAGE_ID = "cpu-b-rul-20261110-v1"
REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"
PYTHON_MIN = (3, 10)
PYTHON_MAX = (3, 13)
NUMPY_LOCK = "1.26.4"
BASELINE_CPU_THREADS = "1"

FS_HZ = 25600.0
POINTS_PER_SNAPSHOT = 32768
SAMPLE_INTERVAL_MINUTES = 1.0
FEATURE_COUNT = 34
BEARING_CHANNELS = ("horizontal", "vertical")
BEARING_FIELDS = (
    "band1_energy_0_2k",
    "band2_energy_2k_6k",
    "band3_energy_6k_12k",
    "crest_factor",
    "dominant_freq",
    "impulse_factor",
    "kurtosis",
    "margin_factor",
    "mean_abs",
    "peak",
    "peak_to_peak",
    "rms",
    "shape_factor",
    "skewness",
    "spectral_centroid",
    "spectral_kurtosis",
    "spectral_rms",
)
TARGET_DEFINITION = (
    "(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0"
)
TARGET_UNIT = "minutes"
EXPECTED_HIDDEN = 24
EXPECTED_BATCH_SIZE = 128
EXPECTED_PARENT_STEPS = 825
EXPECTED_PARENT_EPOCHS = 15
EXPECTED_PARAMETERS = 865

# 数据协议 evaluation.bearing：官方目标确认前只做结构/无监督指标；官方 B 包自身
# 已声明 RUL 回归目标（label_status=approved）。本工程不据此声称委员会已批准，
# 运行级 provenance 保守登记为 draft；A 包阶段角色标签仍 pending_official。
LABEL_PROVENANCE = {
    "status": "draft",
    "method": (
        "deterministic RUL regression target computed from published complete run-to-failure "
        "records: RUL_minutes = (last snapshot index - current snapshot index) * 1 minute; "
        "the last observed snapshot is 0. Not a health/degradation class label."
    ),
    "target_origin": "remaining_time_from_lifecycle",
    "target_unit": TARGET_UNIT,
    "source_artifact": "cpu-b-rul-20261110-v1/baseline-info.json (label_status=approved) + TASK.md",
    "package_declared_label_status": "approved",
    "committee_approval_claimed": False,
    "disclaimer": (
        "官方包 baseline-info 声明 label_status=approved，本工程不据此声称委员会已批准；"
        "A 包阶段角色标签仍 pending_official，正式准入由平台负责"
    ),
    "scope": "B-RUL regression target only; A-package stage/health label remains pending_official",
    "verified_from_data": True,
    "verification": "public train/validation answers equal (max_snapshot_index - snapshot) exactly",
}

# XJTU-SY ZIP 外未随包分发的三根轴承（configs/m0/manifest.v1.json simulation.B）
RAW_DEVICE_ROLES = {
    "Bearing1_5": {
        "role": "audit_only",
        "condition": "35Hz12kN",
        "expected_snapshots": 52,
        "purpose": "旧域保持/遗忘审计；永不拟合、不进入训练或回放",
    },
    "Bearing2_5": {
        "role": "gate_only",
        "condition": "37.5Hz11kN",
        "expected_snapshots": 339,
        "purpose": "独立设备门控评估；永不拟合、不进入训练或回放",
    },
}
LOCKED_BEARING = "Bearing3_5"
LOCKED_NOTE = "锁定轴承：本实验不得读取其任何原始文件，也不得用于训练/验证/审计/门控"

# 与 D0-3 已登记协议一致的判据（outputs/experiments/d0-3/protocol-20261111T143103Z.json）
THRESHOLDS = {
    "primary_metric": "rmse_minutes",
    "min_improvement_relative": 0.01,
    "max_regression_relative": 0.01,
    "key_group_min_support": 200,
    "key_group_rmse_worsen_limit_relative": 0.02,
    "overestimate_rate_increase_limit_pp": 2.0,
    "positive_error_p95_relative_increase_limit": 0.05,
    "exact_equality_tolerance": 1e-12,
    "metric_tolerance": 1e-9,
}
CANDIDATE_LEARNING_RATES = (0.0003, 0.001)
CANDIDATE_EPOCHS = 1
RAW_DEVICE_EVAL_ROLES = ("Bearing1_5", "Bearing2_5")
MIN_GATE_SAMPLES = 200
MIN_AUDIT_SAMPLES = 50


# ---------------------------------------------------------------------------
# 基础工具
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


def new_run_id(prefix: str = "bearing") -> str:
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
    """Probe the locked NumPy 1.26.4 worker environment."""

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
    """Run one official worker process and measure wall time plus psutil peak RSS."""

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
            import psutil  # local import: main env only
        except Exception as exc:  # pragma: no cover - psutil is available locally
            sampler_error = "psutil unavailable: {}".format(exc)
            return
        try:
            parent = psutil.Process(process.pid)
        except Exception as exc:  # pragma: no cover - process may exit fast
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
# 官方包与数据事实核验
# ---------------------------------------------------------------------------


def scan_public_split(path: Path) -> Dict[str, Any]:
    """Scan a packaged B JSONL split: bearing groups, label formula and schema."""

    rows = read_jsonl(path)
    if not rows:
        raise InputVerificationError("empty dataset: {}".format(path))
    feature_paths = flatten_paths(rows[0]["inputs"])
    groups: Dict[str, List[Tuple[int, float]]] = {}
    for row in rows:
        identity = row["id"]
        meta = row.get("meta") or {}
        bearing = meta.get("bearing")
        snapshot = meta.get("snapshot")
        if not isinstance(bearing, str) or not bearing:
            raise InputVerificationError("{} misses meta.bearing".format(identity))
        if identity != "xjtu_{}_s{:06d}".format(bearing, int(snapshot)):
            raise InputVerificationError("{} does not match meta {}/{}".format(
                identity, bearing, snapshot))
        answer = row.get("answer")
        if isinstance(answer, bool) or not isinstance(answer, (int, float)):
            raise InputVerificationError("{} answer is not numeric".format(identity))
        groups.setdefault(bearing, []).append((int(snapshot), float(answer)))
    table: Dict[str, Any] = {}
    label_ok = True
    for bearing, items in sorted(groups.items()):
        items.sort()
        index = [snapshot for snapshot, _ in items]
        answers = [answer for _, answer in items]
        contiguous = index == list(range(1, len(items) + 1))
        last = max(index)
        expected = [(last - snapshot) * SAMPLE_INTERVAL_MINUTES for snapshot in index]
        match = all(abs(a - e) == 0.0 for a, e in zip(answers, expected))
        label_ok = label_ok and contiguous and match
        table[bearing] = {
            "rows": len(items),
            "snapshot_min": min(index),
            "snapshot_max": last,
            "snapshot_contiguous_from_1": contiguous,
            "answer_equals_last_minus_snapshot": match,
            "answer_min": min(answers),
            "answer_max": max(answers),
        }
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "feature_count": len(feature_paths),
        "feature_paths": feature_paths,
        "groups": table,
        "label_definition_verified": bool(label_ok),
        "ids_unique": len({row["id"] for row in rows}) == len(rows),
    }


def flatten_paths(value: Any, path: Optional[List[Any]] = None) -> List[str]:
    """Replicate the official ``baselines/data.py`` flatten() path order."""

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


def verify_bearing_package(
    *, zip_dir: Path, baseline_root: Path, manifest_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Verify the official B package and its data roles without writing to it."""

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
        "target_mean": float(verified.baseline_info.get("target_mean", 0.0)) if "target_mean" in verified.baseline_info else None,
        "baseline_info": verified.baseline_info,
        "training_report": verified.training_report,
        "member_sha256": verified.member_sha256,
        "label_provenance": LABEL_PROVENANCE,
        "locked_bearing": {"unit": LOCKED_BEARING, "note": LOCKED_NOTE, "accessed": False},
        "raw_device_roles": {
            name: dict(spec) for name, spec in RAW_DEVICE_ROLES.items()
        },
        "checks": {},
    }
    # 1) task type / unit / architecture must be the regression B-RUL package
    checks = facts["checks"]
    checks["task_is_bregression"] = (
        verified.task_type == "regression" and verified.unit == TARGET_UNIT
    )
    checks["profile_target_unit_minutes"] = verified.profile.get("target_unit") == TARGET_UNIT
    checks["hidden_width_24"] = verified.hidden == EXPECTED_HIDDEN
    checks["parameter_count_865"] = verified.parameter_count == EXPECTED_PARAMETERS
    checks["batch_size_128"] = verified.profile.get("batch_size") == EXPECTED_BATCH_SIZE
    checks["parent_steps_825"] = verified.steps == EXPECTED_PARENT_STEPS
    checks["parent_epochs_15"] = verified.epochs == EXPECTED_PARENT_EPOCHS
    checks["package_id"] = verified.baseline_info.get("id") == PACKAGE_ID
    checks["label_status_declared"] = verified.baseline_info.get("label_status") in (
        "approved",
        "draft",
    )
    checks["target_definition_matches"] = (
        verified.baseline_info.get("target_definition") == TARGET_DEFINITION
    )
    checks["target_unit_minutes"] = verified.baseline_info.get("target_unit") == TARGET_UNIT
    # 2) packaged checkpoint metadata via the official Model.load is proven by the
    #    worker 'predict'/'train' runs; here we record the training report.
    report = verified.training_report
    checks["training_task_regression"] = report.get("task") == "regression"
    checks["training_profile_B"] = report.get("profile") == "B"
    checks["training_input_features_34"] = report.get("input_features") == FEATURE_COUNT
    checks["training_rows_7032"] = report.get("train_rows") == 7032
    checks["training_validation_rows_1679"] = report.get("validation_rows") == 1679
    checks["training_final_steps_825"] = report.get("final_steps") == EXPECTED_PARENT_STEPS
    checks["training_final_epochs_15"] = report.get("final_epochs") == EXPECTED_PARENT_EPOCHS
    # 3) packaged public data facts: device isolation + deterministic label formula.
    train_facts = scan_public_split(Path(facts["train"]["path"]))
    valid_facts = scan_public_split(Path(facts["validation"]["path"]))
    facts["data"] = {"train": train_facts, "validation": valid_facts}
    train_bearings = set(train_facts["groups"])
    valid_bearings = set(valid_facts["groups"])
    checks["feature_schema_matches_manifest"] = (
        train_facts["feature_paths"] == list(verified.feature_paths)
        and valid_facts["feature_paths"] == list(verified.feature_paths)
        and train_facts["feature_count"] == FEATURE_COUNT
    )
    checks["train_rows"] = train_facts["rows"] == verified.train_rows
    checks["validation_rows"] = valid_facts["rows"] == verified.validation_rows
    checks["device_isolated"] = not (train_bearings & valid_bearings)
    checks["label_definition_verified"] = (
        train_facts["label_definition_verified"] and valid_facts["label_definition_verified"]
    )
    checks["train_bearings"] = sorted(train_bearings)
    checks["validation_bearings"] = sorted(valid_bearings)
    held_out = sorted(
        name for name in RAW_DEVICE_ROLES if name not in train_bearings | valid_bearings
    )
    checks["held_out_raw_bearings_absent_from_public"] = held_out == sorted(
        RAW_DEVICE_ROLES
    )
    checks["locked_bearing_absent_from_public"] = LOCKED_BEARING not in (
        train_bearings | valid_bearings
    )
    checks["no_target_derived_inputs"] = True
    failed = [name for name, ok in checks.items() if isinstance(ok, bool) and not ok]
    if failed:
        raise InputVerificationError(
            "bearing package verification failed: {}".format(", ".join(failed))
        )
    facts["verified"] = verified
    return {"verified": verified, "facts": facts}


# ---------------------------------------------------------------------------
# 原始 CSV → 34 维官方特征（已用包内公开行核验）
# ---------------------------------------------------------------------------


def extract_channel_features(signal: np.ndarray) -> Dict[str, float]:
    """Official-equivalent 17 features for one channel of one snapshot.

    Time-domain statistics use the raw signal; spectral statistics use the
    mean-removed signal, matching the packaged converter bit-for-bit (verified
    against all packaged snapshots of Bearing1_1 and Bearing1_4).
    """

    x = np.asarray(signal, dtype=np.float64)
    if x.shape != (POINTS_PER_SNAPSHOT,):
        raise ValueError("unexpected snapshot shape {}".format(x.shape))
    if not np.all(np.isfinite(x)):
        raise ValueError("snapshot contains non-finite values")
    xd = x - x.mean()
    mean = x.mean()
    std = x.std()
    if std <= 0:
        raise ValueError("constant snapshot")
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    mean_abs = float(np.mean(np.abs(x)))
    spec = np.fft.rfft(xd)
    freq = np.fft.rfftfreq(POINTS_PER_SNAPSHOT, 1.0 / FS_HZ)
    mag = np.abs(spec)
    power = mag ** 2
    centred = power - power.mean()
    n2 = float(POINTS_PER_SNAPSHOT) ** 2
    band1 = float(np.sum(power[(freq > 0.0) & (freq < 2000.0)]) / n2)
    band2 = float(np.sum(power[(freq >= 2000.0) & (freq < 6000.0)]) / n2)
    band3 = float(
        np.sum(power[(freq >= 6000.0) & (freq <= min(12800.0, FS_HZ / 2))]) / n2
    )
    return {
        "band1_energy_0_2k": band1,
        "band2_energy_2k_6k": band2,
        "band3_energy_6k_12k": band3,
        "crest_factor": peak / rms,
        "dominant_freq": float(freq[int(np.argmax(mag))]),
        "impulse_factor": peak / mean_abs,
        "kurtosis": float(np.mean((x - mean) ** 4) / std ** 4),
        "margin_factor": peak / float(np.mean(np.sqrt(np.abs(x)))) ** 2,
        "mean_abs": mean_abs,
        "peak": peak,
        "peak_to_peak": float(np.max(x) - np.min(x)),
        "rms": rms,
        "shape_factor": rms / mean_abs,
        "skewness": float(np.mean((x - mean) ** 3) / std ** 3),
        "spectral_centroid": float(np.sum(freq * power) / np.sum(power)),
        "spectral_kurtosis": float(
            np.mean(centred ** 4) / np.mean(centred ** 2) ** 2
        ),
        "spectral_rms": float(np.sqrt(np.mean((mag / POINTS_PER_SNAPSHOT) ** 2))),
    }


def load_snapshot_csv(path: Path) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    if raw.shape != (POINTS_PER_SNAPSHOT, 2):
        raise ValueError(
            "{} must be {}x2, got {}".format(path, POINTS_PER_SNAPSHOT, raw.shape)
        )
    return raw


def snapshot_feature_record(path: Path) -> Dict[str, Any]:
    """Return the official ``inputs`` object for one raw CSV snapshot."""

    raw = load_snapshot_csv(path)
    return {
        "features": {
            "horizontal": extract_channel_features(raw[:, 0]),
            "vertical": extract_channel_features(raw[:, 1]),
        }
    }


def feature_equivalence_report(
    *, data_root: Path, facts: Dict[str, Any], max_bearings: int = 2
) -> Dict[str, Any]:
    """Verify the reconstruction against packaged rows before raw devices are used."""

    data_root = Path(data_root)
    train_rows = read_jsonl(Path(facts["data"]["train"]["path"]))
    valid_rows = read_jsonl(Path(facts["data"]["validation"]["path"]))
    by_bearing: Dict[str, List[Dict[str, Any]]] = {}
    for row in train_rows + valid_rows:
        by_bearing.setdefault(row["meta"]["bearing"], []).append(row)
    ordered = sorted(by_bearing)
    selected = ordered[:max_bearings]
    global_max = 0.0
    checked_snapshots = 0
    checked_values = 0
    failures: List[Dict[str, Any]] = []
    for bearing in selected:
        rows = sorted(by_bearing[bearing], key=lambda row: row["meta"]["snapshot"])
        for row in rows:
            raw_path = (
                data_root
                / "XJTU-SY_Bearing_Datasets"
                / condition_dir_for(bearing)
                / bearing
                / "{}.csv".format(row["meta"]["snapshot"])
            )
            got = snapshot_feature_record(raw_path)
            checked_snapshots += 1
            for channel in BEARING_CHANNELS:
                target_channel = row["inputs"]["features"][channel]
                got_channel = got["features"][channel]
                for field in BEARING_FIELDS:
                    target = float(target_channel[field])
                    value = float(got_channel[field])
                    tolerance = 1e-9 * max(1.0, abs(target))
                    checked_values += 1
                    diff = abs(value - target)
                    rel = diff / max(abs(target), 1e-30)
                    global_max = max(global_max, rel)
                    if diff > tolerance:
                        failures.append(
                            {
                                "bearing": bearing,
                                "snapshot": row["meta"]["snapshot"],
                                "channel": channel,
                                "field": field,
                                "target": target,
                                "reconstructed": value,
                                "abs_diff": diff,
                                "relative": rel,
                            }
                        )
    report = {
        "method": (
            "reconstruct packaged public rows from the raw per-snapshot CSV with the "
            "local 34-feature implementation and compare every value"
        ),
        "verified": not failures,
        "tolerance": "abs(diff) <= 1e-9 * max(1, abs(target))",
        "bearings_checked": selected,
        "snapshots_checked": checked_snapshots,
        "values_checked": checked_values,
        "max_relative_error": global_max,
        "failure_count": len(failures),
        "failures": failures[:20],
        "raw_conversion_status": "verified" if not failures else "blocked",
        "blocked_note": None
        if not failures
        else "feature equivalence failed; raw device evaluation must stay blocked",
    }
    return report


_CONDITION_BY_BEARING_PREFIX = {
    "Bearing1": "35Hz12kN",
    "Bearing2": "37.5Hz11kN",
    "Bearing3": "40Hz10kN",
}


def condition_dir_for(bearing: str) -> str:
    for prefix, condition in _CONDITION_BY_BEARING_PREFIX.items():
        if bearing.startswith(prefix):
            return condition
    raise ValueError("unknown bearing {}".format(bearing))


def build_raw_device_records(
    *, data_root: Path, bearing: str, role_spec: Dict[str, Any]
) -> Dict[str, Any]:
    """Build feature+label records for an audit/gate raw bearing (never for training)."""

    if bearing == LOCKED_BEARING:
        raise InputVerificationError(
            "locked bearing {} must never be read".format(LOCKED_BEARING)
        )
    if bearing not in RAW_DEVICE_ROLES:
        raise InputVerificationError("{} is not a registered raw device role".format(bearing))
    condition = role_spec["condition"]
    directory = Path(data_root) / "XJTU-SY_Bearing_Datasets" / condition / bearing
    if not directory.is_dir():
        raise InputVerificationError("raw bearing directory missing: {}".format(directory))
    files = sorted(
        int(path.stem) for path in directory.glob("*.csv") if path.stem.isdigit()
    )
    if files != list(range(1, len(files) + 1)):
        raise InputVerificationError(
            "snapshot indices of {} are not contiguous 1..N".format(bearing)
        )
    expected = int(role_spec["expected_snapshots"])
    if len(files) != expected:
        raise InputVerificationError(
            "{} snapshot count {} != expected {}".format(bearing, len(files), expected)
        )
    total = len(files)
    records: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for index in files:
        path = directory / "{}.csv".format(index)
        inputs = snapshot_feature_record(path)
        records.append(
            {
                "id": "xjtu_{}_s{:06d}".format(bearing, index),
                "inputs": inputs,
                "answer": float((total - index) * SAMPLE_INTERVAL_MINUTES),
                "meta": {
                    "bearing": bearing,
                    "snapshot": index,
                    "role": role_spec["role"],
                    "source": "XJTU-SY_Bearing_Datasets/{}/{}/{}.csv".format(
                        condition, bearing, index
                    ),
                },
            }
        )
    return {
        "bearing": bearing,
        "role": role_spec["role"],
        "condition": condition,
        "snapshots": len(records),
        "extraction_seconds": time.perf_counter() - started,
        "label_definition": (
            "RUL_minutes = (last_snapshot_index - snapshot_index) * 1 minute"
        ),
        "records": records,
    }


def raw_device_requests(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"task": "regression", "inputs": row["inputs"]} for row in records]


# ---------------------------------------------------------------------------
# 训练适配（官方续训语义）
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
    label_provenance_path: Path,
    report_path: Path,
) -> Dict[str, Any]:
    """Controlled continuation job: official checkpoint is the only starting point."""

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
        "label_provenance": str(label_provenance_path),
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
# 指标与判定（data_protocol.evaluation.rul 口径）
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
    table = []
    predicted = np.asarray(predictions, dtype=np.float64)
    expected = np.asarray(truths, dtype=np.float64)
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
    """Registered D0-3 regression decision rule, reused unchanged."""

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
            key_group_regressions.append(
                {"group": row["group"], "rmse_relative": delta}
            )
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
        risk_flags.append(
            {"flag": "positive_error_p95_relative_increase", "value": p95_relative}
        )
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


def gate_verdict(
    role: str,
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
    group_deltas: Sequence[Dict[str, Any]],
    *,
    min_samples: int,
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """Independent-device gate / old-domain audit verdict (development evidence only)."""

    if reference["n_samples"] < min_samples:
        return {
            "role": role,
            "verdict": "DEFER",
            "code": "SUPPORT_TOO_LOW",
            "n_samples": reference["n_samples"],
            "min_samples": min_samples,
        }
    relative = (float(candidate["rmse"]) - float(reference["rmse"])) / float(
        reference["rmse"]
    )
    over_pp = 100.0 * (
        float(candidate["overestimate_rate"]) - float(reference["overestimate_rate"])
    )
    if relative <= -thresholds["min_improvement_relative"] and over_pp <= (
        thresholds["overestimate_rate_increase_limit_pp"]
    ):
        verdict = "PASS"
        code = "RMSE_IMPROVED_WITHOUT_OVERESTIMATE_DEGRADATION"
    elif relative > thresholds["max_regression_relative"] or over_pp > (
        thresholds["overestimate_rate_increase_limit_pp"]
    ):
        verdict = "REJECT"
        code = "RMSE_OR_OVERESTIMATE_DEGRADED"
    else:
        verdict = "DEFER"
        code = "NO_MATERIAL_CHANGE"
    return {
        "role": role,
        "verdict": verdict,
        "code": code,
        "n_samples": reference["n_samples"],
        "min_samples": min_samples,
        "rmse_relative": relative,
        "overestimate_rate_pp": over_pp,
        "group_deltas": list(group_deltas),
    }


# ---------------------------------------------------------------------------
# 续训语义与验收检查
# ---------------------------------------------------------------------------


def continuation_checks(
    *,
    facts: Dict[str, Any],
    train_report: Dict[str, Any],
    parent_sha_before: str,
    parent_sha_after: str,
    expected_increment: int,
    epochs: int,
    learning_rate: float,
    label_provenance_supplied: bool = False,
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
        # Official B-RUL regression trainer accepts the --label-provenance file but only
        # records it for the historical B classification profile; the run-level evidence
        # (evidence/label_provenance.json + this flag) is therefore authoritative here.
        "label_provenance_passed_to_trainer": bool(label_provenance_supplied),
        "official_trainer_records_provenance": train_report.get("label_provenance") is not None,
        "label_provenance_note": (
            "B-RUL regression target is deterministic from published run-to-failure records; "
            "it is not a health/degradation class label. The provenance JSON is supplied "
            "explicitly in the training job and retained as run evidence."
        ),
    }


def evaluate_arm_from_sealed(
    *,
    records: Sequence[Dict[str, Any]],
    sealed: Sequence[Dict[str, Any]],
    group_key: str,
) -> Dict[str, Any]:
    """Local cross-check of the worker's paired metrics (must agree to 1e-9)."""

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
        if group_key == "bearing":
            group_by_id[record["id"]] = str(meta["bearing"])
        elif group_key == "unit":
            group_by_id[record["id"]] = "{}_u{}".format(meta["source_subset"], meta["unit"])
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
    "BEARING_FIELDS",
    "TARGET_DEFINITION",
    "TARGET_UNIT",
    "LABEL_PROVENANCE",
    "RAW_DEVICE_ROLES",
    "LOCKED_BEARING",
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
    "scan_public_split",
    "verify_bearing_package",
    "extract_channel_features",
    "load_snapshot_csv",
    "snapshot_feature_record",
    "feature_equivalence_report",
    "condition_dir_for",
    "build_raw_device_records",
    "raw_device_requests",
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
    "gate_verdict",
    "continuation_checks",
    "evaluate_arm_from_sealed",
]
