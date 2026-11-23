"""R28-A verification: snapshot the environment/provenance the repro was run in.

Read-only: hashes files and asks git for identity; writes one JSON file under
``outputs/experiments/r28-repro/_provenance/`` (verification write scope).
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

FILES = (
    "scripts/run_r25_benchmark.py",
    "scripts/run_r20_replay.py",
    "scripts/summarize_r25_benchmark.py",
    "scripts/r28_repro_compare.py",
    "scripts/r28_repro_run_arm.py",
    "platform_sdk/contest_submission.py",
    "platform_sdk/r27_aux.py",
    "platform_sdk/numpy_family.py",
    "platform_sdk/harness.py",
    "platform_sdk/r25_strategy.py",
    "platform_sdk/r25-risk.json",
    "platform_sdk/baselines/train.py",
    "platform_sdk/delivery_identity.py",
    "platform_sdk/delivery-identity.json",
    "configs/experiments/r27_r20_uplift.json",
    "configs/data_protocols/r20-frozen-v2/identity.json",
)

# Hashes recorded in the R27 final frozen-config.json files.
FROZEN_R27 = {
    "runner_sha256": "052ab94f85e031571a240c19f8470868bba6fae30bf6b8e7962e85056bd7cf0b",
    "replay_sha256": "180d9f445ad79bf86be8b95714929805bf9ae1c8aa49b94b322d17827789092b",
    "harness_sha256": "f247bef940b89cf102e890c961a49209f3b7965063420adfd7111f49690ffbad",
    "strategy_sha256": "1d08f9cc9db153410ada0628677d30c452f6255d8338836f606eb8f60e533359",
    "risk_sha256": "a217e4ade76699ee18b899b6e9908ef51888dfd570ca28bab13bc816a142e72d",
    "train_sha256": "803d75e7a7b406327fb10648da4fd56c97f15e73a45512fb93ddf69b8e6936fd",
    "config_sha256": "3bf95c8090abf61b2a9c9e42bb56188c20b53958bae3ca3d5c95b1023b8893ad",
    "protocol_sha256": "8156c71a36c6582cd5e03da5bfd2623e6113ac63043606cf17aa121f2e778857",
    "python": "3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]",
    "numpy": "2.1.3",
}

# Files whose committed content was used by the R27 final runs (provenance chain
# reconstructed from frozen-config hashes), for the current HEAD comparison.
R27_RUN_COMMITS = ("9ca5235",)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*arguments):
    result = subprocess.run(["git", *arguments], cwd=str(ROOT),
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "ERR:" + result.stderr.strip()[:300]


def blob_sha(commit, path):
    result = subprocess.run(["git", "show", "%s:%s" % (commit, path)], cwd=str(ROOT),
                            capture_output=True)
    if result.returncode != 0:
        return None
    return hashlib.sha256(result.stdout).hexdigest()


def main(args):
    import numpy
    files = list(FILES)
    for commit in R27_RUN_COMMITS:
        for path in ("scripts/run_r25_benchmark.py", "scripts/run_r20_replay.py",
                     "platform_sdk/contest_submission.py", "platform_sdk/r27_aux.py",
                     "platform_sdk/numpy_family.py", "platform_sdk/r25_strategy.py",
                     "platform_sdk/r25-risk.json", "platform_sdk/baselines/train.py",
                     "configs/experiments/r27_r20_uplift.json"):
            value = blob_sha(commit, path)
            if value is not None:
                files.append("%s@%s" % (path, commit))
    hashes = {path: sha(path) for path in files if "@" not in path}
    hashes.update({"git:%s" % path: blob_sha(commit, path.split("@")[0])
                   for commit in R27_RUN_COMMITS for path in files if path.endswith("@%s" % commit)})
    snapshot = {
        "schema": "zhixun.r28-repro-provenance/1",
        "label": args.label,
        "git": {"head": git("rev-parse", "HEAD"),
                "branch": git("branch", "--show-current"),
                "status_porcelain": git("status", "--porcelain=v1"),
                "tag_r27_accepted": git("rev-parse", "r27-accepted-2799e70^{commit}"),
                "tag_r28_baseline": git("rev-parse", "r28-baseline^{commit}")},
        "python": sys.version,
        "numpy": numpy.__version__,
        "thread_env": {name: __import__("os").environ.get(name) for name in
                       ("PYTHONUTF8", "PYTHONPATH", "OPENBLAS_NUM_THREADS",
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "hashes": hashes,
        "frozen_r27_hashes": FROZEN_R27,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"head": snapshot["git"]["head"], "output": str(output),
                      "hashes": len(hashes)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="start")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/experiments/r28-repro/_provenance/provenance-start.json"))
    main(parser.parse_args())
