"""R32-P0 pipeline driver: run every stage reproducibly, with resume/incremental support.

Stages
  0 inventory   : file inventory (sha cache, incremental) + git inventory + structure probe
  1 extract     : extraction agents' scripts (local / swanlab_qwen / modern) -- run if present
  2 build_db    : merge extraction records -> data/r32p0_experiments.sqlite
  3 asset_inv   : data/asset_inventory.json + report/asset_coverage.md
  4 kb          : kb/build_kb.py (if present)
  5 datasets    : datasets/build_datasets.py (if present)
  6 audit       : audit scripts (if present) + canonical counts
  7 report      : report generation / final numbers check

Usage:
  python run_all.py --stage 0,2,3
  python run_all.py --all --incremental
  python run_all.py --all --skip-extract
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PY = sys.executable
SCRIPTS = Path(__file__).resolve().parent


def run(name: str, cmd: list[str], timeout: int = 1800) -> bool:
    print(f"\n=== [{name}] {' '.join(cmd)}")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(SCRIPTS))
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[{name}] FAILED: {e}")
        return False
    dt = time.time() - t0
    ok = proc.returncode == 0
    print(f"[{name}] {'OK' if ok else 'FAILED'} in {dt:.1f}s (exit {proc.returncode})")
    return ok


def stage_inventory(incremental: bool) -> bool:
    ok = run("inventory-files", [PY, "-X", "utf8", str(SCRIPTS / "inventory_files.py"), "--hash-policy", "none"] +
             ([] if incremental else []))
    ok &= run("inventory-git", [PY, "-X", "utf8", str(SCRIPTS / "inventory_git.py")])
    run("structure-probe", [PY, "-X", "utf8", str(SCRIPTS / "probe_structures.py")])
    run("training-evidence", [PY, "-X", "utf8", str(SCRIPTS / "count_training_evidence.py")])
    return ok


def stage_extract() -> bool:
    ok = True
    candidates = [
        ("extract-local", C.RAW_DIR / "local" / "extract_local.py"),
        ("extract-swanlab-qwen", C.RAW_DIR / "swanlab_qwen" / "extract_swanlab_qwen.py"),
        ("extract-modern", C.RAW_DIR / "modern" / "extract_modern.py"),
    ]
    for name, script in candidates:
        if script.exists():
            ok &= run(name, [PY, "-X", "utf8", str(script)])
        else:
            print(f"[{name}] skipped (script not found: {script})")
    return ok


def stage_build_db(incremental: bool) -> bool:
    cmd = [PY, "-X", "utf8", str(SCRIPTS / "build_db.py")]
    if incremental:
        cmd.append("--incremental")
    return run("build-db", cmd)


def stage_asset_inventory() -> bool:
    return run("asset-inventory", [PY, "-X", "utf8", str(SCRIPTS / "build_asset_inventory.py")])


def stage_kb() -> bool:
    p = C.KB_DIR / "build_kb.py"
    if not p.exists():
        print("[kb] skipped (kb/build_kb.py not found)")
        return True
    return run("kb", [PY, "-X", "utf8", str(p)])


def stage_datasets() -> bool:
    p = C.DS_DIR / "build_datasets.py"
    if not p.exists():
        print("[datasets] skipped (datasets/build_datasets.py not found)")
        return True
    return run("datasets", [PY, "-X", "utf8", str(p)])


def stage_audit() -> bool:
    ok = True
    for name, p in [("audit-quality", C.AUDIT_DIR / "audit_quality.py"),
                    ("audit-counts", C.AUDIT_DIR / "audit_counts.py")]:
        if p.exists():
            ok &= run(name, [PY, "-X", "utf8", str(p)])
        else:
            print(f"[{name}] skipped (not found)")
    counts = SCRIPTS / "canonical_counts.py"
    if counts.exists():
        ok &= run("canonical-counts", [PY, "-X", "utf8", str(counts)])
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()
    stages = set()
    if args.all:
        stages = {"0", "1", "2", "3", "4", "5", "6", "7"}
    elif args.stage:
        stages = {s.strip() for s in args.stage.split(",") if s.strip()}
    else:
        stages = {"0", "1", "2", "3"}
    C.ensure_dirs()
    t0 = time.time()
    ok = True
    if "0" in stages:
        ok &= stage_inventory(args.incremental)
    if "1" in stages and not args.skip_extract:
        ok &= stage_extract()
    if "2" in stages:
        ok &= stage_build_db(args.incremental)
    if "3" in stages:
        ok &= stage_asset_inventory()
    if "4" in stages:
        ok &= stage_kb()
    if "5" in stages:
        ok &= stage_datasets()
    if "6" in stages:
        ok &= stage_audit()
    if "7" in stages:
        run("validate-extraction", [PY, "-X", "utf8", str(SCRIPTS / "validate_extraction.py")])
    print(f"\nPIPELINE {'OK' if ok else 'HAD FAILURES'} in {time.time()-t0:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
