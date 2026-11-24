"""Build the R28 official-platform trial delivery image (offline, pinned inputs).

The delivery follows the official second-trial lineage: the image is based on the
official trial2 image (installed contest_harness 1.0.4 + official numpy 1.26.4
interpreter), adds the R28 Harness runtime and the scikit-learn runtime stack the
C nested HGB family needs, and publishes the shipped per-dataset defaults
(A off / B fixed mlp_sqrt_ens3 from round 5 / C fixed HGB from round 1).

Both base images are checked by image ID before the build, so the produced image
is traceable to exactly these inputs.  A parity variant (all nested-family and B
calibration switches off) is built from the candidate for the connected-round
state-machine verification.

Usage (from the repository root, Docker Desktop running, no network needed):
    python deploy/build_r28.py
    python deploy/build_r28.py --output deploy/r28-candidate-build.json
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "platform_sdk"
DOCKERFILE = PLATFORM / "Dockerfile.r28"
BASE_IMAGE = "zhixun-r11-sdk:official-trial2-sdk104-20261118"
BASE_ID = "sha256:2a877a24e11557465d3145e9461510f8ee79a7dd56188fa55b073216aad8d32b"
DEPS_IMAGE = "zhixun-r11-delivery:local"
DEPS_ID = "sha256:a4fb38029ab4fe4f1e7544c4aaf793f831284d7047a76b32ab5b83dc4b6dd92b"
PYTHON_IMAGE = "python:3.11-slim"
PYTHON_ID = "sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"
CANDIDATE_TAG = "zhixun-r28-sdk:trial-candidate"
PARITY_TAG = "zhixun-r28-sdk:trial-parity"
RUNTIME_FILES = [
    "contest_submission.py", "round_decision.py", "training_strategy.py",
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


def main(args):
    candidate_tag, parity_tag = args.candidate_tag, args.parity_tag
    if candidate_tag == parity_tag:
        raise ValueError("candidate and parity tags must differ")
    bases = {"base": image_inspect(BASE_IMAGE), "deps": image_inspect(DEPS_IMAGE),
             "python": image_inspect(PYTHON_IMAGE)}
    if bases["base"]["id"] != BASE_ID:
        raise SystemExit("base image ID drifted: %s" % bases["base"]["id"])
    if bases["deps"]["id"] != DEPS_ID:
        raise SystemExit("deps image ID drifted: %s" % bases["deps"]["id"])
    if bases["python"]["id"] != PYTHON_ID:
        raise SystemExit("python base image ID drifted: %s" % bases["python"]["id"])

    build, build_seconds = run([
        "docker", "build", "--network", "none", "--provenance=false", "--sbom=false",
        "--platform", "linux/amd64", "--file", str(DOCKERFILE),
        "--tag", candidate_tag, str(PLATFORM)])
    if build.returncode != 0:
        raise SystemExit("candidate build failed:\n%s\n%s"
                         % (build.stdout[-4000:], build.stderr[-4000:]))
    candidate = image_inspect(candidate_tag)

    parity_context = Path(args.cache_dir) if args.cache_dir else ROOT / "outputs/experiments/r28-preflight/build"
    parity_context.mkdir(parents=True, exist_ok=True)
    parity_dockerfile = parity_context / "Dockerfile.parity"
    parity_dockerfile.write_text(
        "ARG CANDIDATE=%s\nFROM ${CANDIDATE}\n"
        "ENV CONTEST_R27_MODE=off \\\n    CONTEST_B_TEMPER=off\n" % candidate_tag,
        encoding="utf-8")
    parity_build, parity_seconds = run([
        "docker", "build", "--network", "none", "--provenance=false", "--sbom=false",
        "--platform", "linux/amd64", "--file", str(parity_dockerfile),
        "--tag", parity_tag, str(parity_context)])
    if parity_build.returncode != 0:
        raise SystemExit("parity build failed:\n%s" % parity_build.stderr[-4000:])
    parity = image_inspect(parity_tag)

    record = {
        "schema": "zhixun.r28-trial-candidate-build/1",
        "scope": "A_SIMULATED delivery build record; not an official trial result",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "dockerfile": {"path": "platform_sdk/Dockerfile.r28",
                       "sha256": sha256_file(DOCKERFILE)},
        "build_command": ["docker", "build", "--network", "none", "--provenance=false",
                          "--sbom=false", "--platform", "linux/amd64", "--file",
                          "platform_sdk/Dockerfile.r28", "-t", candidate_tag, "platform_sdk"],
        "build_seconds": build_seconds,
        "parity_build_seconds": parity_seconds,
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
        "images": {"candidate": candidate, "parity": parity},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"candidate": {key: candidate[key] for key in ("id", "size_bytes")},
                      "parity": {key: parity[key] for key in ("id", "size_bytes")},
                      "build_seconds": build_seconds}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="deploy/r28-candidate-build.json")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--candidate-tag", default=CANDIDATE_TAG)
    parser.add_argument("--parity-tag", default=PARITY_TAG)
    main(parser.parse_args())
