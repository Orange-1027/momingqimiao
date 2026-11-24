"""Build the R30 on-demand continuation candidate image (+ its OFF parity twin).

The R30 candidate is the R28 official-trial runtime (official contest_harness
1.0.4, numpy 1.26.4, scikit-learn stack) plus ``on_demand.py`` and the
``CONTEST_ON_DEMAND=1`` default.  The parity twin is the same image with
``CONTEST_ON_DEMAND=0``: it is the switch-off control that must reproduce the
accepted R28 fixed-training behaviour.

Both base images and the assembly base are checked by image ID before the build,
so the produced image is traceable to exactly these inputs (same pins as
``deploy/build_r28.py``).

Usage (from the repository root, Docker Desktop running, no network needed):
    python deploy/build_r30.py
    python deploy/build_r30.py --package
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "platform_sdk"
DOCKERFILE = PLATFORM / "Dockerfile.r30"
BASE_IMAGE = "zhixun-r11-sdk:official-trial2-sdk104-20261118"
BASE_ID = "sha256:2a877a24e11557465d3145e9461510f8ee79a7dd56188fa55b073216aad8d32b"
DEPS_IMAGE = "zhixun-r11-delivery:local"
DEPS_ID = "sha256:a4fb38029ab4fe4f1e7544c4aaf793f831284d7047a76b32ab5b83dc4b6dd92b"
PYTHON_IMAGE = "python:3.11-slim"
PYTHON_ID = "sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"
CANDIDATE_TAG = "zhixun-r30-sdk:trial-on-demand-20261124"
PARITY_TAG = "zhixun-r30-sdk:trial-on-demand-off-20261124"
DELIVERY_DIR = ROOT / "outputs/deliveries/r30-on-demand-20261124"
TAR_NAME = "harness-r30-on-demand-20261124.tar"
R28_EFFICIENCY_TAR = ROOT / "outputs/deliveries/r28-efficiency-20261123/harness-r28-trial-efficient-20261123.tar"
RUNTIME_FILES = [
    "contest_submission.py", "on_demand.py", "round_decision.py", "training_strategy.py",
    "r25_strategy.py", "r27_aux.py", "aux_family.py", "numpy_family.py",
    "r28_bearing_family.py", "r25-risk.json", "lineage.py", "r3_history_guard.py",
    "r17_budget.py", "trial2_policy.py", "trial2-gas-risk.json", "eval_adequacy.py",
    "aux_models.py",
]
SDK_STACK = ["sklearn", "scipy", "joblib", "cloudpickle", "threadpoolctl.py",
             "scipy.libs", "scikit_learn.libs"]


def run(command, timeout=1800):
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    return completed, round(time.perf_counter() - started, 3)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_inspect(tag):
    completed, _ = run(["docker", "image", "inspect", tag])
    if completed.returncode != 0:
        raise SystemExit("image missing: %s: %s" % (tag, completed.stderr.strip()))
    payload = json.loads(completed.stdout)[0]
    config = payload.get("Config") or {}
    return {"image": tag, "id": payload["Id"], "size_bytes": int(payload["Size"]),
            "created": payload.get("Created"), "user": config.get("User"),
            "entrypoint": config.get("Entrypoint"),
            "environment": config.get("Env") or []}


def build(args):
    candidate_tag, parity_tag = args.candidate_tag, args.parity_tag
    if candidate_tag == parity_tag:
        raise ValueError("candidate and parity tags must differ")
    bases = {"base": image_inspect(BASE_IMAGE), "deps": image_inspect(DEPS_IMAGE),
             "python": image_inspect(PYTHON_IMAGE)}
    for name, expected in (("base", BASE_ID), ("deps", DEPS_ID), ("python", PYTHON_ID)):
        if bases[name]["id"] != expected:
            raise SystemExit("%s image ID drifted: %s" % (name, bases[name]["id"]))

    build_result, build_seconds = run([
        "docker", "build", "--network", "none", "--provenance=false", "--sbom=false",
        "--platform", "linux/amd64", "--file", str(DOCKERFILE),
        "--tag", candidate_tag, str(PLATFORM)])
    if build_result.returncode != 0:
        raise SystemExit("candidate build failed:\n%s\n%s"
                         % (build_result.stdout[-4000:], build_result.stderr[-4000:]))
    candidate = image_inspect(candidate_tag)

    parity_context = Path(args.cache_dir) if args.cache_dir else ROOT / "outputs/experiments/r30-on-demand-20261124/build"
    parity_context.mkdir(parents=True, exist_ok=True)
    parity_dockerfile = parity_context / "Dockerfile.parity"
    parity_dockerfile.write_text(
        "ARG CANDIDATE=%s\nFROM ${CANDIDATE}\nENV CONTEST_ON_DEMAND=0\n" % candidate_tag,
        encoding="utf-8")
    parity_build, parity_seconds = run([
        "docker", "build", "--network", "none", "--provenance=false", "--sbom=false",
        "--platform", "linux/amd64", "--file", str(parity_dockerfile),
        "--tag", parity_tag, str(parity_context)])
    if parity_build.returncode != 0:
        raise SystemExit("parity build failed:\n%s" % parity_build.stderr[-4000:])
    parity = image_inspect(parity_tag)
    environment = {item.split("=", 1)[0]: item.split("=", 1)[1]
                   for item in candidate["environment"] if "=" in item}
    parity_environment = {item.split("=", 1)[0]: item.split("=", 1)[1]
                          for item in parity["environment"] if "=" in item}
    if environment.get("CONTEST_ON_DEMAND") != "1":
        raise SystemExit("candidate image does not enable CONTEST_ON_DEMAND")
    if parity_environment.get("CONTEST_ON_DEMAND") != "0":
        raise SystemExit("parity image does not disable CONTEST_ON_DEMAND")

    record = {
        "schema": "zhixun.r30-on-demand-candidate-build/1",
        "scope": "A_SIMULATED delivery build record; not an official trial result",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "dockerfile": {"path": "platform_sdk/Dockerfile.r30",
                       "sha256": sha256_file(DOCKERFILE),
                       "parent_dockerfile": {"path": "platform_sdk/Dockerfile.r28",
                                             "sha256": sha256_file(PLATFORM / "Dockerfile.r28")}},
        "build_command": ["docker", "build", "--network", "none", "--provenance=false",
                          "--sbom=false", "--platform", "linux/amd64", "--file",
                          "platform_sdk/Dockerfile.r30", "-t", candidate_tag, "platform_sdk"],
        "build_seconds": build_seconds,
        "parity_build_seconds": parity_seconds,
        "parity_command": ["docker", "build", "--network", "none", "--file",
                           "<cache>/Dockerfile.parity", "-t", parity_tag, "<cache>"],
        "inputs": {
            "base_image": bases["base"],
            "deps_image": bases["deps"],
            "python_image": bases["python"],
            "runtime_files": {name: sha256_file(PLATFORM / name) for name in RUNTIME_FILES},
            "baselines": {path.relative_to(PLATFORM).as_posix(): sha256_file(path)
                          for path in sorted((PLATFORM / "baselines").rglob("*"))
                          if path.is_file()},
            "aux_dir": {path.relative_to(PLATFORM).as_posix(): sha256_file(path)
                        for path in sorted((PLATFORM / "aux").rglob("*"))
                        if path.is_file()},
            "sklearn_stack": SDK_STACK,
        },
        "policy": {"on_demand": environment.get("CONTEST_ON_DEMAND"),
                   "on_demand_parity": parity_environment.get("CONTEST_ON_DEMAND"),
                   "training_policy": environment.get("CONTEST_TRAINING_POLICY"),
                   "r25_mode": environment.get("CONTEST_R25_MODE"),
                   "observe_rounds": environment.get("CONTEST_OBSERVE_ROUNDS")},
        "rollback": {"previous_candidate_tar": str(R28_EFFICIENCY_TAR.relative_to(ROOT)),
                     "previous_candidate_tar_present": R28_EFFICIENCY_TAR.is_file(),
                     "switch_off": "docker build a derived image with ENV CONTEST_ON_DEMAND=0, "
                                   "or set CONTEST_ON_DEMAND=0 in the runner environment"},
        "images": {"candidate": candidate, "parity": parity},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"candidate": {key: candidate[key] for key in ("id", "size_bytes")},
                      "parity": {key: parity[key] for key in ("id", "size_bytes")},
                      "build_seconds": build_seconds}, ensure_ascii=False))
    return record


def package(record):
    """Save the candidate image as a Docker archive and record its digest."""
    DELIVERY_DIR.mkdir(parents=True, exist_ok=True)
    tar = DELIVERY_DIR / TAR_NAME
    completed, seconds = run(["docker", "save", "-o", str(tar), CANDIDATE_TAG], timeout=1800)
    if completed.returncode != 0:
        raise SystemExit("docker save failed: %s" % completed.stderr[-2000:])
    digest = sha256_file(tar)
    summary = {"file": str(tar.relative_to(ROOT)), "bytes": tar.stat().st_size,
               "sha256": digest, "image": record["images"]["candidate"]["id"],
               "tag": CANDIDATE_TAG, "save_seconds": seconds,
               "r28_efficiency_tar": {
                   "file": str(R28_EFFICIENCY_TAR.relative_to(ROOT)),
                   "bytes": R28_EFFICIENCY_TAR.stat().st_size if R28_EFFICIENCY_TAR.is_file() else None,
                   "sha256": sha256_file(R28_EFFICIENCY_TAR) if R28_EFFICIENCY_TAR.is_file() else None}}
    (DELIVERY_DIR / (TAR_NAME + ".sha256")).write_text(
        "%s  %s\n" % (digest, TAR_NAME), encoding="utf-8", newline="\n")
    (DELIVERY_DIR / "archive.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    record["archive"] = summary
    return summary


def main(args):
    record = build(args)
    if args.package:
        summary = package(record)
        Path(args.output).write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"archive": {key: summary[key] for key in ("file", "bytes", "sha256")}},
                         ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="deploy/r30-candidate-build.json")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--candidate-tag", default=CANDIDATE_TAG)
    parser.add_argument("--parity-tag", default=PARITY_TAG)
    parser.add_argument("--package", action="store_true",
                        help="also docker-save the candidate TAR into outputs/deliveries")
    main(parser.parse_args())
