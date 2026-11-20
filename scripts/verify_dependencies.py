"""Verify (or regenerate) ``requirements.lock.txt`` against the real environments.

The lock has two isolated sections:

* ``main``   -- ``.venv`` (analysis, Harness, tests, SwanLab SDK offline/none, psutil)
* ``worker-d01`` -- ``.venv-d01`` (official NumPy 1.26.4 worker for the packaged
  baseline checkpoint inference/training)

Every locked package must be installed with exactly the locked version, and the
interpreter version must match. Unrecorded extra distributions are reported: a
``strict_extra: true`` section (the worker) fails on them, other sections warn.
A platform mismatch only warns because the lock records the generation host and
the Linux evaluation image is expected to have a different platform string.

Verification is read-only. ``--write-lock`` regenerates the lock from the two
environments; that is an explicit maintenance action, not part of verification.

Usage (from the repository root)::

    ./.venv/Scripts/python.exe ./scripts/verify_dependencies.py
    ./.venv/Scripts/python.exe ./scripts/verify_dependencies.py --json
    ./.venv/Scripts/python.exe ./scripts/verify_dependencies.py --write-lock
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = REPO_ROOT / "requirements.lock.txt"
MAIN_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
WORKER_PYTHON = REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe"
ENVS = {
    "main": {
        "python": MAIN_PYTHON,
        "path": ".venv",
        "purpose": "analysis, Harness, tests, SwanLab SDK offline/none, psutil telemetry",
        "strict_extra": False,
    },
    "worker-d01": {
        "python": WORKER_PYTHON,
        "path": ".venv-d01",
        "purpose": "official NumPy 1.26.4 worker for packaged baseline checkpoint "
                   "inference/training",
        "strict_extra": True,
    },
}
SECTION_RE = re.compile(r"^#\s*\[ENV ([A-Za-z0-9_.-]+)\]\s*$")
META_RE = re.compile(r"^#\s*([A-Za-z0-9_]+)\s*:\s*(.*)$")
PACKAGE_RE = re.compile(r"^([A-Za-z0-9_.\-+]+)==([^\s#]+)\s*$")
LOCK_SCHEMA = "zxe-requirements-lock/1.0"
PROBE = (
    "import json, platform, sys\n"
    "from importlib import metadata\n"
    "packages = {}\n"
    "for dist in metadata.distributions():\n"
    "    name = dist.metadata.get('Name')\n"
    "    if not name:\n"
    "        continue\n"
    "    packages[name] = dist.version\n"
    "print(json.dumps({'python': platform.python_version(),"
    " 'implementation': platform.python_implementation(),"
    " 'platform': platform.platform(), 'machine': platform.machine(),"
    " 'executable': sys.executable, 'packages': packages}))\n"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path: Path, content: str) -> None:
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(content, encoding="utf-8", newline="\n")
    staged.replace(path)


# --------------------------------------------------------------------------- #
# environment probing
# --------------------------------------------------------------------------- #
def probe_environment(python: Path) -> dict:
    python = Path(python)
    if not python.is_file():
        raise RuntimeError(f"python not found: {python}")
    completed = subprocess.run(
        [str(python), "-X", "utf8", "-c", PROBE],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"cannot probe {python}: {(completed.stderr or completed.stdout)[-800:]}"
        )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    payload["packages"] = {
        name: version for name, version in payload["packages"].items()
        if re.fullmatch(r"[A-Za-z0-9_.\-+]+", name or "")
    }
    return payload


# --------------------------------------------------------------------------- #
# lock parsing / writing
# --------------------------------------------------------------------------- #
def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def parse_lock(path: Path) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"lock file not found: {path}")
    lock = {"schema": None, "generated_utc": None, "host": None, "sections": {}}
    current = None
    for number, raw_line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = SECTION_RE.match(line)
            if section:
                current = section.group(1)
                lock["sections"][current] = {"metadata": {}, "packages": {}}
                continue
            meta = META_RE.match(line)
            if meta and current:
                lock["sections"][current]["metadata"][meta.group(1)] = meta.group(2).strip()
                continue
            if meta:
                key, value = meta.group(1), meta.group(2).strip()
                if key in ("schema", "generated_utc", "host"):
                    lock[key] = value
            continue
        package = PACKAGE_RE.match(line)
        if not package:
            raise RuntimeError(f"line {number}: not a locked requirement: {raw_line!r}")
        if current is None:
            raise RuntimeError(f"line {number}: requirement outside an [ENV] section")
        name, version = package.group(1), package.group(2)
        if normalize_name(name) in lock["sections"][current]["packages"]:
            raise RuntimeError(f"line {number}: duplicate package {name}")
        lock["sections"][current]["packages"][normalize_name(name)] = {
            "name": name, "version": version,
        }
    if not lock["sections"]:
        raise RuntimeError("lock has no [ENV] section")
    return lock


def build_lock() -> str:
    lines = [
        "# requirements.lock.txt -- T5 dependency lock for the ZhiXun Engine workspace.",
        "# Generated by scripts/verify_dependencies.py --write-lock; verification is read-only.",
        f"# schema: {LOCK_SCHEMA}",
        f"# generated_utc: {utc_now()}",
        f"# host: {platform.platform()} / {platform.machine()}",
        "# note: two isolated environments; generating this lock performs no cloud write.",
        "#       the Linux evaluation image must be rebuilt from this lock and re-verified.",
        "",
    ]
    probes = {}
    for name, spec in ENVS.items():
        probes[name] = probe_environment(spec["python"])
    for name, spec in ENVS.items():
        payload = probes[name]
        relative = Path(spec["python"]).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        lines += [
            f"# [ENV {name}]",
            f"# path: {spec['path']}",
            f"# executable: {relative}",
            f"# python: {payload['python']}",
            f"# python_implementation: {payload['implementation']}",
            f"# platform: {payload['platform']}",
            f"# machine: {payload['machine']}",
            f"# purpose: {spec['purpose']}",
            f"# strict_extra: {'true' if spec['strict_extra'] else 'false'}",
            f"# locked_at_utc: {utc_now()}",
        ]
        normalized_packages = sorted(
            (normalize_name(name_), name_, version)
            for name_, version in payload["packages"].items()
        )
        for _normalized, package_name, package_version in normalized_packages:
            lines.append(f"{package_name}=={package_version}")
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def verify_section(name: str, spec: dict, section: dict) -> dict:
    result = {
        "env": name,
        "env_path": spec["path"],
        "lock_python": section["metadata"].get("python"),
        "lock_platform": section["metadata"].get("platform"),
        "strict_extra": section["metadata"].get("strict_extra", "false") == "true",
        "locked_package_count": len(section["packages"]),
        "errors": [],
        "warnings": [],
        "missing": [],
        "mismatched": [],
        "extra": [],
    }
    try:
        actual = probe_environment(spec["python"])
    except Exception as exc:  # noqa: BLE001 - report as a verification failure
        result["errors"].append(f"cannot probe environment: {exc}")
        result["status"] = "FAIL"
        return result
    result["actual_python"] = actual["python"]
    result["actual_platform"] = actual["platform"]
    result["actual_executable"] = actual["executable"]
    if actual["python"] != result["lock_python"]:
        result["errors"].append(
            f"python version mismatch: actual {actual['python']} != locked "
            f"{result['lock_python']}"
        )
    if runtime_platform_mismatch(result["lock_platform"], actual["platform"]):
        result["warnings"].append(
            f"platform differs from generation host: actual {actual['platform']} != "
            f"locked {result['lock_platform']} (versions are still checked)"
        )
    actual_packages = {normalize_name(k): (k, v) for k, v in actual["packages"].items()}
    for normalized, locked in section["packages"].items():
        if normalized not in actual_packages:
            result["missing"].append(locked["name"])
            result["errors"].append(f"missing package: {locked['name']}=={locked['version']}")
            continue
        actual_name, actual_version = actual_packages[normalized]
        if actual_version != locked["version"]:
            result["mismatched"].append({
                "package": locked["name"],
                "locked": locked["version"],
                "actual": actual_version,
            })
            result["errors"].append(
                f"version mismatch: {locked['name']} locked {locked['version']} "
                f"actual {actual_version}"
            )
    for normalized, (name_, version) in sorted(actual_packages.items()):
        if normalized not in section["packages"]:
            result["extra"].append({"package": name_, "version": version})
            message = f"unlocked distribution present: {name_}=={version}"
            if result["strict_extra"]:
                result["errors"].append(message)
            else:
                result["warnings"].append(message)
    result["status"] = "PASS" if not result["errors"] else "FAIL"
    return result


def runtime_platform_mismatch(locked: str | None, actual: str) -> bool:
    if not locked:
        return False
    if locked == actual:
        return False
    # Windows generation hosts can report different build numbers; compare family.
    return locked.split("-")[0] != actual.split("-")[0]


def verify(lock_path: Path) -> dict:
    lock = parse_lock(lock_path)
    report = {
        "schema": "zxe-requirements-verify/1.0",
        "lock_path": str(lock_path),
        "generated_utc": utc_now(),
        "lock_schema": lock["schema"],
        "lock_generated_utc": lock["generated_utc"],
        "lock_host": lock["host"],
        "environments": {},
        "checks": {},
        "warnings": [],
    }
    if lock["schema"] != LOCK_SCHEMA:
        report["checks"]["lock_schema_ok"] = False
        report["warnings"].append(
            f"lock schema {lock['schema']!r} != expected {LOCK_SCHEMA!r}"
        )
    else:
        report["checks"]["lock_schema_ok"] = True
    for name, spec in ENVS.items():
        if name not in lock["sections"]:
            report["environments"][name] = {
                "env": name, "status": "FAIL",
                "errors": [f"lock has no [ENV {name}] section"], "warnings": [],
                "locked_package_count": 0,
            }
            continue
        report["environments"][name] = verify_section(name, spec, lock["sections"][name])
    report["checks"]["both_sections_present"] = set(ENVS).issubset(lock["sections"])
    report["checks"]["all_sections_pass"] = all(
        item["status"] == "PASS" for item in report["environments"].values()
    )
    report["checks"]["overall"] = bool(
        report["checks"]["lock_schema_ok"]
        and report["checks"]["both_sections_present"]
        and report["checks"]["all_sections_pass"]
    )
    report["status"] = "PASS" if report["checks"]["overall"] else "FAIL"
    return report


def print_report(report: dict) -> None:
    print(f"lock: {report['lock_path']}")
    print(f"schema: {report['lock_schema']} (generated {report['lock_generated_utc']})")
    print(f"host: {report['lock_host']}")
    for name, section in report["environments"].items():
        print(f"[{section['status']}] {name} ({section.get('env_path')}): "
              f"python={section.get('actual_python')} "
              f"locked_packages={section.get('locked_package_count')} "
              f"missing={len(section.get('missing', []))} "
              f"mismatched={len(section.get('mismatched', []))} "
              f"extra={len(section.get('extra', []))}")
        for warning in section.get("warnings", []):
            print(f"  WARN {warning}")
        for error in section.get("errors", []):
            print(f"  FAIL {error}")
    print(f"RESULT: {report['status']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-lock", action="store_true",
                        help="Regenerate the lock from both environments, then verify it.")
    args = parser.parse_args(argv)
    if args.write_lock:
        write_text(args.lock, build_lock())
        print(f"wrote {args.lock}")
    report = verify(args.lock)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
