"""Inspect frozen artifact lineage and use the official Linux loader on actual bytes."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from round9_harness import REF, R8, read_json, sha, write_json
from round9_bearing import RUN as BEARING
from round10_protocol import TASKS

OUT = R8.parent / "d5r10"
ROOTS = {"A": R8 / "runs/gas-control", "B": BEARING, "C": REF}
IMAGE = "zhixun-round10-official-cpu:local"


def record(path):
    with np.load(path, allow_pickle=False) as item:
        key = "metadata" if "metadata" in item else "manifest_json"
        meta = json.loads(item[key].item())
        fields = sorted(item.files)
    return {"sha256": sha(path), "bytes": path.stat().st_size, "fields": fields,
            "metadata": {k: meta[k] for k in ("format", "steps", "epochs", "seed", "target_mean",
                         "target_scale", "preset_id", "kind", "schema", "official_checkpoint_sha256") if k in meta}}


def run(baseline, fixture, out):
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for task, root in ROOTS.items():
        original = baseline / TASKS[task] / "checkpoint.npz"
        control = root / "arms/E0/checkpoint.npz"
        stage = read_json(root / "result.json")
        paths = {sha(control): control}
        results[task] = {"official": record(original), "stream_initial": record(control), "candidates": {}}
        if task == "A":
            retraining = OUT.parent / "d5r5-gas/gas-r5-m0-20261112T181159Z/m0_report.json"
            results[task]["initialization_report_sha256"] = sha(retraining)
            results[task]["initialization_purpose"] = read_json(retraining)["purpose"]
        for candidate_id, entry in stage["candidates"].items():
            path = Path(entry["artifact_path"])
            previous = paths[entry["digests"]["parent_sha256"]]
            assert sha(path) == entry["sha256"]
            paths[entry["sha256"]] = path
            log = out / f"{candidate_id}.log"
            errors = out / f"{candidate_id}.stderr.log"
            command = ["docker", "run", "--rm", "-i", "--network", "none", "--cpus", "4",
                       "--memory", "8g", "--memory-swap", "8g",
                       "-v", f"{path}:/checkpoint.npz:ro", "-w", f"/opt/continuation/{task}",
                       IMAGE, "-m", "baselines.predict", "--checkpoint", "/checkpoint.npz"]
            request = fixture / task / "predict-request.jsonl"
            with request.open("rb") as source, log.open("xb") as output, errors.open("xb") as stderr:
                proc = subprocess.run(command, stdin=source, stdout=output, stderr=stderr)
            assert (proc.returncode == 0) == (task != "C")
            if task != "C":
                assert len(log.read_text().splitlines()) == 16
            else:
                assert "checkpoint" in errors.read_text().lower()
            fields = record(path)
            fields.update({"parent_sha256": sha(previous), "official_prediction_exit": proc.returncode,
                           "fit_event_ids": entry["fit_event_ids"], "recorded_steps": entry["steps"],
                           "prediction_sha256": sha(log), "stderr_sha256": sha(errors)})
            if task in ("A", "B"):
                with np.load(previous, allow_pickle=False) as parent, np.load(path, allow_pickle=False) as child:
                    common = set(parent.files) & set(child.files) - {"metadata"}
                    fields["changed_arrays"] = sorted(k for k in common if not np.array_equal(parent[k], child[k]))
                    fields["step_increment"] = (json.loads(child["metadata"].item())["steps"]
                                                - json.loads(parent["metadata"].item())["steps"])
                fields["calibration"] = entry["fit_summary"].get("predict_calibration" if task == "A" else "affine_scale")
            if task == "C":
                fields["anchor"] = entry["fit_summary"]["official_anchor"]
                fields["official_embedded_sha256"] = entry["digests"]["official_checkpoint_sha256"]
            results[task]["candidates"][candidate_id] = fields
    assert sum(max(r["bytes"] for r in x["candidates"].values()) for x in results.values()) < 64*1024**2
    write_json(out / "result.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, default=OUT / "protocol-linux")
    parser.add_argument("--out", type=Path, default=OUT / "lineage")
    a = parser.parse_args()
    run(a.baseline.resolve(), a.fixture.resolve(), a.out.resolve())
