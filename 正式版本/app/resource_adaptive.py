"""Self-contained runtime resource probing and stage-boundary adaptive thread planning.

Strictly designed for official SDK 1.0.4/1.0.5 containers and local multi-task tests:
- Pure Python stdlib + optional threadpoolctl (zero third-party heavy imports).
- Supports cgroup v2, cgroup v1, CPU affinity, CPU quota/throttling, and memory pressure.
- Uses conservative 1-thread default (verified optimal 1/1/1 on shared 4C4G) and adjusts ONLY
  at safe stage boundaries (never reconfiguring threadpools inside per-row streaming predict).
"""
from __future__ import annotations

import os
from pathlib import Path
import time

_PREDICT_SINGLE_THREAD_GUARD = None
_ACTIVE_STAGE_GUARD = None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def _parse_int(raw: str | None) -> int | None:
    if not raw or raw == "max":
        return None
    raw = raw.strip()
    if raw.lstrip("-").isdigit():
        val = int(raw)
        return val if val >= 0 else None
    return None


def _parse_kv_file(path: Path) -> dict[str, int]:
    txt = _read_text(path)
    out: dict[str, int] = {}
    if not txt:
        return out
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            v = _parse_int(parts[1])
            if v is not None:
                out[parts[0]] = v
    return out


def _parse_psi_avg10(path: Path) -> float | None:
    txt = _read_text(path)
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("some "):
            for tok in line.split():
                if tok.startswith("avg10="):
                    try:
                        return float(tok.split("=", 1)[1])
                    except ValueError:
                        return None
    return None


def _affinity_cores() -> int | None:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    if os.name == "nt":
        try:
            import ctypes

            proc_mask = ctypes.c_size_t()
            sys_mask = ctypes.c_size_t()
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.kernel32.GetProcessAffinityMask(hproc, ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
                cnt = int(proc_mask.value).bit_count()
                return cnt if cnt > 0 else None
        except Exception:
            pass
    return os.cpu_count()


def _proc_meminfo_mb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="ascii").splitlines():
                if ":" in line:
                    k, rest = line.split(":", 1)
                    nums = rest.strip().split()
                    if nums and nums[0].isdigit():
                        vals[k.strip()] = int(nums[0])
            tot = round(vals["MemTotal"] / 1024.0, 2) if "MemTotal" in vals else None
            avail = round(vals["MemAvailable"] / 1024.0, 2) if "MemAvailable" in vals else None
            return tot, avail
        except (OSError, ValueError):
            pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(st.ullTotalPhys / (1024 * 1024), 2), round(st.ullAvailPhys / (1024 * 1024), 2)
        except Exception:
            pass
    return None, None


def probe_runtime_resources(cgroup_root: str | Path = "/sys/fs/cgroup", env: dict | None = None) -> dict:
    """Inspect cgroup v1/v2 quotas, throttling, memory pressure, affinity, and host fallback cleanly."""
    root = Path(cgroup_root)
    env_map = os.environ if env is None else env
    aff = _affinity_cores()
    host_cpus = os.cpu_count() or 1

    # Detect cgroup v2 first, then cgroup v1 fallback
    source = "host_os"
    cpu_quota_cores: float | None = None
    cpu_stat: dict[str, int] = {}
    mem_limit_bytes: int | None = None
    mem_current_bytes: int | None = None
    mem_peak_bytes: int | None = None
    mem_events: dict[str, int] = {}
    mem_pressure_some10: float | None = None

    cpu_max_raw = _read_text(root / "cpu.max")
    v2_mem_max_raw = _read_text(root / "memory.max")
    v2_mem_cur_raw = _read_text(root / "memory.current")
    if cpu_max_raw is not None or v2_mem_max_raw is not None or v2_mem_cur_raw is not None:
        source = "cgroup_v2"
        if cpu_max_raw:
            parts = cpu_max_raw.split()
            if len(parts) == 2:
                q = _parse_int(parts[0])
                p = _parse_int(parts[1])
                if q is not None and p and p > 0:
                    cpu_quota_cores = round(q / p, 4)
        cpu_stat = _parse_kv_file(root / "cpu.stat")
        mem_limit_bytes = _parse_int(v2_mem_max_raw)
        mem_current_bytes = _parse_int(v2_mem_cur_raw)
        mem_peak_bytes = _parse_int(_read_text(root / "memory.peak"))
        mem_events = _parse_kv_file(root / "memory.events")
        mem_pressure_some10 = _parse_psi_avg10(root / "memory.pressure")
    else:
        v1_q = _parse_int(_read_text(root / "cpu" / "cpu.cfs_quota_us"))
        v1_p = _parse_int(_read_text(root / "cpu" / "cpu.cfs_period_us"))
        v1_mem = _parse_int(_read_text(root / "memory" / "memory.limit_in_bytes"))
        v1_use = _parse_int(_read_text(root / "memory" / "memory.usage_in_bytes"))
        v1_peak = _parse_int(_read_text(root / "memory" / "memory.max_usage_in_bytes"))
        v1_fail = _parse_int(_read_text(root / "memory" / "memory.failcnt"))
        if v1_mem is not None and v1_mem >= (1 << 60):
            v1_mem = None
        if any(x is not None for x in (v1_q, v1_mem, v1_use, v1_peak)):
            source = "cgroup_v1"
            if v1_q is not None and v1_p and v1_p > 0:
                cpu_quota_cores = round(v1_q / v1_p, 4)
            cpu_stat = _parse_kv_file(root / "cpu" / "cpu.stat")
            mem_limit_bytes = v1_mem
            mem_current_bytes = v1_use
            mem_peak_bytes = v1_peak
            if v1_fail is not None and v1_fail > 0:
                mem_events["failcnt"] = v1_fail

    candidates_cpu = [float(host_cpus)]
    if aff is not None and aff > 0:
        candidates_cpu.append(float(aff))
    if cpu_quota_cores is not None and cpu_quota_cores > 0:
        candidates_cpu.append(float(cpu_quota_cores))
    effective_cpus = round(min(candidates_cpu), 4)

    os_total_mb, os_avail_mb = _proc_meminfo_mb()
    mem_limit_mb = round(mem_limit_bytes / (1024 * 1024), 2) if mem_limit_bytes is not None else (os_total_mb if source == "host_os" else None)
    mem_used_mb = round(mem_current_bytes / (1024 * 1024), 2) if mem_current_bytes is not None else None
    mem_avail_mb = (
        round(max(0.0, (mem_limit_bytes - mem_current_bytes) / (1024 * 1024)), 2)
        if (mem_limit_bytes is not None and mem_current_bytes is not None)
        else (mem_limit_mb if mem_limit_mb is not None else os_avail_mb)
    )
    # A cgroup limit is the container's effective memory contract. Do not
    # clamp a synthetic or real cgroup budget by the host's unrelated
    # MemAvailable value, which can otherwise hide a valid 16C/32GiB sandbox.
    if source == "host_os" and os_avail_mb is not None and mem_avail_mb is not None:
        mem_avail_mb = round(min(mem_avail_mb, os_avail_mb), 2)
    mem_ratio = (
        round(mem_current_bytes / max(1, mem_limit_bytes), 4)
        if (mem_limit_bytes is not None and mem_current_bytes is not None and mem_limit_bytes > 0)
        else None
    )

    nr_periods = int(cpu_stat.get("nr_periods", 0))
    nr_throttled = int(cpu_stat.get("nr_throttled", 0))
    throttled_usec = int(cpu_stat.get("throttled_usec", cpu_stat.get("throttled_time", 0)))
    throttle_ratio = round(nr_throttled / max(1, nr_periods), 4) if nr_periods > 0 else 0.0
    oom_or_high = int(mem_events.get("high", 0)) + int(mem_events.get("max", 0)) + int(mem_events.get("oom", 0)) + int(mem_events.get("failcnt", 0))
    is_memory_pressured = bool(
        (mem_ratio is not None and mem_ratio >= 0.78)
        or (mem_avail_mb is not None and mem_avail_mb < 900.0)
        or (mem_pressure_some10 is not None and mem_pressure_some10 >= 10.0)
        or (oom_or_high > 0)
    )

    pinned_env = None
    for k in ("BASELINE_CPU_THREADS", "OMP_NUM_THREADS", "CONTEST_TREE_THREADS"):
        v = _parse_int(env_map.get(k))
        if v is not None and v >= 1:
            pinned_env = v
            break

    return {
        "timestamp": round(time.monotonic(), 4),
        "source": source,
        "host_cpus": int(host_cpus),
        "affinity_cores": aff,
        "cpu_quota_cores": cpu_quota_cores,
        "effective_cpus": effective_cpus,
        "nr_periods": nr_periods,
        "nr_throttled": nr_throttled,
        "throttled_usec": throttled_usec,
        "throttle_ratio": throttle_ratio,
        "memory_limit_mb": mem_limit_mb,
        "memory_current_mb": mem_used_mb,
        "memory_available_mb": mem_avail_mb,
        "memory_peak_mb": round(mem_peak_bytes / (1024 * 1024), 2) if mem_peak_bytes is not None else None,
        "memory_ratio": mem_ratio,
        "memory_pressure_some10": mem_pressure_some10,
        "is_memory_pressured": is_memory_pressured,
        "env_pinned_threads": pinned_env,
    }


def decide_stage_execution_plan(
    prev_probe: dict | None,
    curr_probe: dict,
    *,
    stage_index: int = 1,
    prev_stage_outcome: dict | None = None,
    remaining_wall_s: float | None = None,
) -> dict:
    """Compute safe stage-boundary thread allocation starting conservatively at P7 1/1/1 baseline."""
    eff_cpus = float(curr_probe.get("effective_cpus") or 1.0)
    avail_mb = curr_probe.get("memory_available_mb")
    mem_ratio = curr_probe.get("memory_ratio")
    pressured = bool(curr_probe.get("is_memory_pressured"))

    delta_throttle_ratio = float(curr_probe.get("throttle_ratio") or 0.0)
    if prev_probe is not None:
        dp = int(curr_probe.get("nr_periods", 0)) - int(prev_probe.get("nr_periods", 0))
        dt = int(curr_probe.get("nr_throttled", 0)) - int(prev_probe.get("nr_throttled", 0))
        if dp > 0:
            delta_throttle_ratio = round(max(0, dt) / dp, 4)

    throttled = delta_throttle_ratio >= 0.20

    # Conservative 1/1/1 baseline under formal 2C/4G, shared 4C/4G, throttling, or memory pressure
    reasons = []
    if eff_cpus <= 2.5:
        threads = 1
        reasons.append(f"eff_cpus={eff_cpus}<=2.5")
    elif pressured or (avail_mb is not None and avail_mb < 3072.0):
        threads = 1
        reasons.append(f"mem_constrained(avail_mb={avail_mb},ratio={mem_ratio})")
    elif throttled:
        threads = 1
        reasons.append(f"cpu_throttled(delta_ratio={delta_throttle_ratio})")
    elif eff_cpus >= 7.0 and (avail_mb is None or avail_mb >= 8192.0):
        threads = 4
        reasons.append(f"sandbox_high_cap(eff_cpus={eff_cpus},avail_mb={avail_mb})")
    else:
        threads = 2
        reasons.append(f"moderate_cap(eff_cpus={eff_cpus},avail_mb={avail_mb})")

    # Slot-2 contention backoff if Slot-1 showed severe multi-thread stall or low wall headroom
    if stage_index >= 2 and prev_stage_outcome is not None and threads > 1:
        w_s = float(prev_stage_outcome.get("wall_s") or 0.0)
        c_s = float(prev_stage_outcome.get("cpu_s") or 0.0)
        if w_s >= 3.0 and (c_s / max(w_s, 1e-3)) < 0.55:
            threads = 1
            reasons.append("slot1_contention_stepdown")

    if remaining_wall_s is not None and remaining_wall_s < 40.0 and threads > 1:
        threads = 1
        reasons.append("low_wall_stepdown")

    skip_heavy_slot2 = bool(
        stage_index >= 2
        and (
            (avail_mb is not None and avail_mb < 768.0)
            or (remaining_wall_s is not None and remaining_wall_s < 25.0)
        )
    )

    return {
        "stage": int(stage_index),
        "train_threads": int(threads),
        "baseline_default_threads": 1,
        "skip_heavy_slot2": skip_heavy_slot2,
        "delta_throttle_ratio": delta_throttle_ratio,
        "effective_cpus": eff_cpus,
        "memory_available_mb": avail_mb,
        "is_memory_pressured": pressured,
        "reasons": reasons,
    }


def apply_stage_threads(n_threads: int) -> int:
    """Update thread env vars and stage-level threadpool limit at stage boundaries only."""
    global _ACTIVE_STAGE_GUARD
    t = max(1, int(n_threads))
    for key in (
        "BASELINE_CPU_THREADS",
        "CONTEST_TREE_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[key] = str(t)
    if _ACTIVE_STAGE_GUARD is not None:
        try:
            _ACTIVE_STAGE_GUARD.unregister()
        except Exception:
            pass
        _ACTIVE_STAGE_GUARD = None
    try:
        from threadpoolctl import threadpool_limits

        _ACTIVE_STAGE_GUARD = threadpool_limits(limits=t)
    except Exception:
        pass
    return t


def ensure_predict_single_thread_once() -> bool:
    """Lock single-thread BLAS/OpenMP ONCE per prediction worker (never inside per-sample loop)."""
    global _PREDICT_SINGLE_THREAD_GUARD
    if _PREDICT_SINGLE_THREAD_GUARD is not None:
        return True
    for key in (
        "BASELINE_CPU_THREADS",
        "CONTEST_TREE_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[key] = "1"
    try:
        from threadpoolctl import threadpool_limits

        _PREDICT_SINGLE_THREAD_GUARD = threadpool_limits(limits=1)
    except Exception:
        _PREDICT_SINGLE_THREAD_GUARD = True
    return True
