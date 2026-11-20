"""Local acceptance orchestration for the platform_sdk image (run by the Lead).

The script chains the local acceptance stages required by T4 and writes an
honest machine-readable summary; a non-zero exit, a timeout or a missing
artifact is a recorded FAILURE, never a quiet PASS:

1. delivery identity manifest check (``delivery_identity.py --check``);
2. platform unittest suite (``tests/unit/test_platform_*.py``);
3. SDK/research metric equivalence tests (``test_sdk_research_equivalence.py``);
4. docker build of ``platform_sdk`` on the local ``zhixun-r11-delivery:local``
   base, recording base/new image IDs and sizes (``--skip-build`` reuses one);
5. image ``describe``;
6. image environment probe (policy/thinking/PYTHONPATH/numpy/module paths);
7. ``offline_smoke.py --official-reference <audit> --multiround``;
8. ``offline_smoke.py --strategy``;
9. ``result.json`` summary in the ``--output`` directory.

Mock evidence only: ``evidence_class=LOCAL_OFFLINE_HOST_STUB``,
``platform_contacted=false``, ``real_model_calls=0``. Nothing here proves a
real Gateway behaviour.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE_IMAGE = "zhixun-r11-delivery:local"
DEFAULT_REFERENCE = ("outputs/experiments/system/system/"
                     "system-system-20261117T061847Z-e1a5da4b/historical-round-audit.json")
# Must stay identical to offline_smoke.BASE_RUN (4C / 8GB / no network / read-only / tmpfs).
BASE_RUN = ["docker", "run", "--rm", "-i", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--cpus", "4", "--memory", "8g",
            "--tmpfs", "/workspace:rw,mode=1777", "--tmpfs", "/tmp:rw,mode=1777"]
EVIDENCE_CLASS = "LOCAL_OFFLINE_HOST_STUB"
ENV_PROBE = (
    "import json, os, sys\n"
    "import numpy as np\n"
    "import contest_submission\n"
    "from contest_harness.protocol import SDK_VERSION\n"
    "print(json.dumps({"
    "'python': sys.version.split()[0],"
    "'numpy': np.__version__,"
    "'CONTEST_TRAINING_POLICY': os.environ.get('CONTEST_TRAINING_POLICY'),"
    "'CONTEST_STRATEGY_THINKING': os.environ.get('CONTEST_STRATEGY_THINKING'),"
    "'CONTEST_SUBMISSION': os.environ.get('CONTEST_SUBMISSION'),"
    "'PYTHONPATH': os.environ.get('PYTHONPATH'),"
    "'contest_submission_path': getattr(contest_submission, '__file__', None),"
    "'sdk_version': SDK_VERSION,"
    "}, sort_keys=True))\n"
)
UNVERIFIED = [
    "enable_thinking / response_format actually taking effect on a real Gateway",
    "real host candidate summary raw fields and units",
    "real round_ack acceptance/rejection transaction semantics",
    "next-round real parent mount after a genuine PROMOTE",
    "real host rollback-to-predecessor permission and two-model-call behaviour",
]


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tail(text, limit=4000):
    if text is None:
        return None
    return text[-limit:] if len(text) > limit else text


def run_command(command, *, cwd, timeout, env=None):
    started = time.perf_counter()
    merged = dict(os.environ)
    merged.setdefault("PYTHONUTF8", "1")
    merged.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if env:
        merged.update(env)
    try:
        completed = subprocess.run(command, cwd=str(cwd), capture_output=True,
                                   encoding="utf-8", timeout=timeout, env=merged,
                                   stdin=subprocess.DEVNULL)
        return {"command": command, "duration_seconds": time.perf_counter() - started,
                "returncode": completed.returncode, "timed_out": False,
                "stdout": tail(completed.stdout), "stderr": tail(completed.stderr)}
    except subprocess.TimeoutExpired as expired:
        return {"command": command, "duration_seconds": time.perf_counter() - started,
                "returncode": None, "timed_out": True,
                "stdout": tail(expired.stdout.decode("utf-8", "replace")
                               if isinstance(expired.stdout, bytes) else expired.stdout),
                "stderr": tail(expired.stderr.decode("utf-8", "replace")
                               if isinstance(expired.stderr, bytes) else expired.stderr)}
    except FileNotFoundError as error:
        return {"command": command, "duration_seconds": time.perf_counter() - started,
                "returncode": None, "timed_out": False, "stdout": None,
                "stderr": f"command not found: {error}"}


def read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def docker_identity(image, *, cwd, timeout=120):
    identifier = run_command(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], cwd=cwd, timeout=timeout)
    size = run_command(
        ["docker", "image", "inspect", "--format", "{{.Size}}", image], cwd=cwd, timeout=timeout)
    identifier_value = (identifier.get("stdout") or "").strip() if identifier["returncode"] == 0 else None
    size_text = (size.get("stdout") or "").strip() if size["returncode"] == 0 else None
    return {"image": image, "present": bool(identifier_value), "id": identifier_value or None,
            "size_bytes": int(size_text) if size_text and size_text.isdigit() else None,
            "inspect": {"id": identifier, "size": size}}


class Acceptance:
    def __init__(self, args):
        self.args = args
        self.repo = Path(args.repo_root).resolve()
        self.output = Path(args.output).resolve()
        self.python = args.python or sys.executable
        self.steps = []
        self.warnings = []
        self.artifacts = {}

    def step(self, step_id, title, command, *, prerequisite=None, timeout, cwd=None):
        step = {"id": step_id, "title": title, "prerequisite": prerequisite,
                "status": "PENDING", "started_at": now_utc()}
        self.steps.append(step)
        if prerequisite is not None:
            blocked = [item for item in self.steps
                       if item["id"] == prerequisite
                       and item["status"] in ("FAIL", "TIMEOUT", "SKIPPED_PREREQUISITE_FAILED")]
            if blocked:
                step.update(status="SKIPPED_PREREQUISITE_FAILED",
                            detail=f"prerequisite {prerequisite} status {blocked[0]['status']}")
                return step
        if self.args.plan_only:
            step.update(status="PLANNED", command=command)
            return step
        result = run_command(command, cwd=Path(cwd or self.repo), timeout=timeout)
        step.update(result)
        step["status"] = "PASS" if result["returncode"] == 0 and not result["timed_out"] else "FAIL"
        if result["timed_out"]:
            step["failure"] = "timeout"
        elif result["returncode"] != 0:
            step["failure"] = f"exit code {result['returncode']}"
        return step

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        result_path = self.output / "result.json"
        if result_path.exists() and not self.args.force:
            raise SystemExit(f"{result_path} already exists; pass --force to overwrite "
                             "this acceptance summary")
        manifest = self.repo / "platform_sdk" / "delivery-identity.json"
        reference_arg = Path(self.args.official_reference)
        reference = reference_arg if reference_arg.is_absolute() else self.repo / reference_arg
        baseline = Path(self.args.baseline).resolve()
        image = self.args.image
        smoke_multiround = self.output / "official-reference-multiround.json"
        smoke_strategy = self.output / "strategy-smoke.json"

        docker_check = self.step("docker-availability", "docker CLI availability",
                                 ["docker", "version", "--format", "{{.Server.Version}}"],
                                 timeout=self.args.docker_timeout)
        delivery = self.step(
            "delivery-identity-check", "delivery identity manifest check",
            [self.python, str(self.repo / "platform_sdk" / "delivery_identity.py"), "--check"],
            timeout=self.args.test_timeout)
        platform_tests = self.step(
            "platform-unittests", "platform unittest suite",
            [self.python, "-m", "unittest", "discover", "-s", "tests/unit",
             "-p", "test_platform_*.py", "-v"],
            timeout=self.args.test_timeout)
        equivalence = self.step(
            "research-equivalence-unittests", "SDK/research metric equivalence tests",
            [self.python, "-m", "unittest", "discover", "-s", "tests/unit",
             "-p", "test_sdk_research_equivalence.py", "-v"],
            timeout=self.args.test_timeout)
        build = None
        build_command = ["docker", "build", "--network", "none", "--provenance=false",
                         "--sbom=false", "--platform", "linux/amd64", "-t", image, "platform_sdk"]
        if self.args.plan_only:
            build = {"id": "build-image", "title": "docker build platform_sdk",
                     "status": "PLANNED", "prerequisite": "docker-availability",
                     "command": build_command, "base_image": {"image": BASE_IMAGE, "present": None}}
            self.steps.append(build)
        elif self.args.skip_build:
            build = {"id": "build-image", "title": "docker build platform_sdk",
                     "status": "SKIPPED_BY_FLAG", "detail": f"reusing existing image {image}",
                     "prerequisite": "docker-availability"}
            self.steps.append(build)
        else:
            base = docker_identity(BASE_IMAGE, cwd=self.repo)
            build = self.step(
                "build-image", "docker build platform_sdk", build_command,
                prerequisite="docker-availability", timeout=self.args.build_timeout)
            build["base_image"] = base
            build["image_after"] = docker_identity(image, cwd=self.repo)
            if build["status"] == "PASS" and not build["image_after"]["present"]:
                build["status"] = "FAIL"
                build["failure"] = "built image has no inspectable identity"
        if self.args.plan_only:
            for extra in (
                    {"id": "describe", "title": "image describe", "status": "PLANNED"},
                    {"id": "env-probe", "title": "image environment probe", "status": "PLANNED"},
                    {"id": "smoke-multiround", "title": "offline_smoke multiround",
                     "status": "PLANNED"},
                    {"id": "smoke-strategy", "title": "offline_smoke strategy", "status": "PLANNED"}):
                extra["prerequisite"] = build["id"]
                self.steps.append(extra)
            image_identity = {"image": image, "present": None, "id": None, "size_bytes": None}
        else:
            image_identity = docker_identity(image, cwd=self.repo)
            describe = self.step(
                "describe", "image describe", BASE_RUN + [image, "describe"],
                prerequisite=build["id"], timeout=self.args.docker_timeout)
            describe["parsed"] = read_json_candidates(describe.get("stdout"))
            probe = self.step(
                "env-probe", "image environment probe",
                BASE_RUN + ["--entrypoint", "python3", image, "-c", ENV_PROBE],
                prerequisite=build["id"], timeout=self.args.docker_timeout)
            probe["parsed"] = read_json_candidates(probe.get("stdout"))
            if isinstance(probe.get("parsed"), dict):
                self.check_probe(probe["parsed"])
            multiround = self.step(
                "smoke-multiround", "offline_smoke --official-reference --multiround",
                [self.python, str(self.repo / "platform_sdk" / "offline_smoke.py"),
                 "--image", image, "--baseline", str(baseline),
                 "--official-reference", str(reference), "--multiround",
                 "--output", str(smoke_multiround)],
                prerequisite=build["id"], timeout=self.args.smoke_timeout)
            multiround["parsed"] = read_json(smoke_multiround)
            self.enforce_smoke(multiround, "official-reference-multiround")
            strategy = self.step(
                "smoke-strategy", "offline_smoke --strategy",
                [self.python, str(self.repo / "platform_sdk" / "offline_smoke.py"),
                 "--image", image, "--baseline", str(baseline), "--strategy",
                 "--output", str(smoke_strategy)],
                prerequisite=build["id"], timeout=self.args.smoke_timeout)
            strategy["parsed"] = read_json(smoke_strategy)
            self.enforce_smoke(strategy, "strategy")
        failed = [item["id"] for item in self.steps if item["status"] in ("FAIL", "TIMEOUT")]
        skipped = [item["id"] for item in self.steps if item["status"] == "SKIPPED_PREREQUISITE_FAILED"]
        planned = [item["id"] for item in self.steps if item["status"] == "PLANNED"]
        result = {
            "format": "zhixun.platform-sdk.acceptance/1",
            "created_at": now_utc(),
            "repo_root": str(self.repo),
            "python": self.python,
            "image": image,
            "image_identity": image_identity,
            "base_image": BASE_IMAGE if not self.args.skip_build else None,
            "baseline_root": str(baseline),
            "baseline_packages": sorted(str(item.name) for item in baseline.iterdir()
                                        if item.is_dir()) if baseline.is_dir() else [],
            "official_reference": {"path": str(reference), "exists": reference.is_file(),
                                   "sha256": file_sha256(reference) if reference.is_file() else None},
            "delivery_identity": {"path": str(manifest),
                                  "sha256": file_sha256(manifest) if manifest.is_file() else None},
            "evidence_class": EVIDENCE_CLASS,
            "platform_contacted": False,
            "real_model_calls": 0,
            "docker_run_options": BASE_RUN,
            "steps": self.steps,
            "warnings": self.warnings,
            "real_gateway_unverified": UNVERIFIED,
            "artifacts": {
                "official_reference_multiround": str(smoke_multiround),
                "strategy_smoke": str(smoke_strategy),
            },
            "overall": {
                "status": ("PLANNED" if self.args.plan_only else
                           "FAIL" if failed or skipped else "PASS"),
                "failed_steps": failed,
                "skipped_steps": skipped,
                "planned_steps": planned,
            },
        }
        with result_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(json.dumps({"result": str(result_path), "overall": result["overall"]},
                         ensure_ascii=False))
        return 0 if result["overall"]["status"] in ("PASS", "PLANNED") else 1

    def enforce_smoke(self, step, label):
        """A zero exit is not enough: the written evidence also has to pass."""
        parsed = step.get("parsed")
        if step["status"] != "PASS":
            return
        if not isinstance(parsed, dict):
            step["status"] = "FAIL"
            step["failure"] = f"{label}: no parseable result JSON"
            return
        acceptance = parsed.get("acceptance")
        if isinstance(acceptance, dict) and acceptance.get("passed") is False:
            step["status"] = "FAIL"
            step["failure"] = f"{label}: acceptance failures {acceptance.get('failures')}"
            return
        if parsed.get("reference_passed") is False:
            step["status"] = "FAIL"
            step["failure"] = f"{label}: reference_passed is false"
            return
        if str(parsed.get("evidence_class")) != EVIDENCE_CLASS:
            step["warnings"] = [f"unexpected evidence_class {parsed.get('evidence_class')}"]
            self.warnings.append(f"{label}: unexpected evidence_class")
        tasks = parsed.get("tasks") or {}
        if not tasks:
            step["status"] = "FAIL"
            step["failure"] = f"{label}: no task results"
            return
        for dataset, task in tasks.items():
            if not isinstance(task.get("prediction_rows"), int) or task["prediction_rows"] <= 0:
                step["status"] = "FAIL"
                step["failure"] = f"{label}: {dataset} prediction_rows must be positive"
                return
            chain = task.get("lineage_chain")
            if isinstance(chain, dict) and not chain.get("passed"):
                step["status"] = "FAIL"
                step["failure"] = f"{label}: {dataset} lineage chain mismatch"
                return
            if task.get("predict_consistency_passed") is False:
                step["status"] = "FAIL"
                step["failure"] = f"{label}: {dataset} predict consistency failed"
                return

    def check_probe(self, probe):
        policy = probe.get("CONTEST_TRAINING_POLICY")
        thinking = probe.get("CONTEST_STRATEGY_THINKING")
        checks = {
            "training_policy_is_legacy": policy == "legacy",
            "thinking_env_not_set": thinking is None,
            "submission_module_under_app": str(probe.get("contest_submission_path") or "").endswith(
                "/app/contest_submission.py"),
            "sdk_version_1_0_2": probe.get("sdk_version") == "1.0.2",
        }
        probe["checks"] = checks
        for key, ok in checks.items():
            if not ok:
                self.warnings.append(f"env probe check failed: {key} (probe={probe})")


def read_json_candidates(text):
    """env probe prints exactly one JSON object; tolerate empty/garbage as None."""
    if not text:
        return None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True,
                        help="parent directory that contains the three official public packages")
    parser.add_argument("--output", required=True, help="new acceptance evidence directory")
    parser.add_argument("--image", default="zhixun-r11-sdk:acceptance-local",
                        help="image tag to build or reuse with --skip-build")
    parser.add_argument("--official-reference", default=DEFAULT_REFERENCE,
                        help=f"audited round-one metrics JSON (default: {DEFAULT_REFERENCE})")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--python", default=None, help="interpreter for local host steps")
    parser.add_argument("--skip-build", action="store_true", help="reuse an existing image")
    parser.add_argument("--plan-only", action="store_true",
                        help="record the planned commands without running anything")
    parser.add_argument("--force", action="store_true", help="overwrite an existing result.json")
    parser.add_argument("--build-timeout", type=float, default=1800)
    parser.add_argument("--test-timeout", type=float, default=900)
    parser.add_argument("--smoke-timeout", type=float, default=3600)
    parser.add_argument("--docker-timeout", type=float, default=180)
    args = parser.parse_args()
    return Acceptance(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
