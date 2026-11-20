"""Replay B/C on verified extracted public assets and the existing C release cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from paired_bc_development import CACHE, bearing, engine, save, sha  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = REPO / "configs" / "m0" / "manifest.v1.json"
    manifest = json.loads(manifest_path.read_bytes())
    previous_result = REPO / "outputs/experiments/bc-paired-20261118-recheck/C-result.json"
    cache_digest = sha(CACHE)
    if cache_digest != json.loads(previous_result.read_bytes())["cache_sha256"]:
        raise ValueError("C cache differs from the verified development replay")
    args.out.mkdir(parents=True, exist_ok=False)
    for task, study in (("B", bearing), ("C", engine)):
        spec = manifest["tasks"][task]
        package = args.baseline_root / Path(spec["zip_name"]).stem
        verified = {}
        for name in ("checkpoint", "train", "validation") if task == "B" else ("checkpoint", "validation"):
            entry = spec["files"][name]
            actual = sha(package / entry["member"])
            if actual != entry["sha256"].removeprefix("sha256:"):
                raise ValueError(f"Invalid public source digest: {task} {name}")
            verified[name] = actual
        save(args.out / f"{task}-inputs.json", {
            "scope": "A_SIMULATED repeated development from public extracted assets",
            "manifest_sha256": sha(manifest_path), "verified": verified,
            "C_release_cache_sha256": cache_digest if task == "C" else None,
        })
        result = study(args.baseline_root, args.out, parent=package / "checkpoint.npz")
        save(args.out / f"{task}-result.json", result)


if __name__ == "__main__":
    main()
