"""Measure a Linux replay under four logical CPUs and an 8 GiB address-space ceiling."""

import argparse
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import psutil

from round9_harness import OUT, ROOT, write_json

LIMIT = 8 * 1024**3


def measure(out):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Linux is required")
    out.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) != 4:
        raise RuntimeError("Four logical CPUs required")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES="")
    command = ["taskset", "-c", ",".join(map(str, cpus)), "prlimit", f"--as={LIMIT}",
               sys.executable, str(ROOT / "scripts/round9_harness.py"), "--reference-only",
               "--suffix=-linux-final"]
    cold = time.perf_counter()
    subprocess.run(command[:6] + ["-c", "import numpy, sklearn"], env=env, check=True)
    cold = time.perf_counter() - cold
    started = time.perf_counter()
    peak, samples = 0, 0
    with (out / "console.log").open("x", encoding="utf-8") as log:
        process = psutil.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=log)
        while process.poll() is None:
            rss = 0
            for member in [process, *process.children(recursive=True)]:
                try:
                    rss += member.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak = max(peak, rss)
            samples += 1
            time.sleep(.05)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    write_json(out / "measurement.json", {"cpus": cpus, "as_limit_per_process_bytes": LIMIT,
                "numeric_threads": 2, "gpu": False, "cold_import_seconds": cold,
                "process_tree_peak_rss_mib": peak/1024**2, "samples": samples,
                "child_cpu_seconds_including_cold_probe": usage.ru_utime + usage.ru_stime,
                "wall_seconds": time.perf_counter()-started, "exit_code": process.returncode})
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "linux-resources")
    measure(parser.parse_args().out)


