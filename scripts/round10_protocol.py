"""Exercise the official CPU continuation protocol in a local Linux container."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

TASKS = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1",
         "C": "cpu-c-guide-20261110-v1"}
FILES = ("__init__.py", "data.py", "model.py", "predict.py", "train.py", "requirements.txt")
LIMIT = 64 * 1024**2


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def run_child(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def inside(task):
    import numpy as np
    import os
    import resource

    baseline, out = Path("/baseline"), Path("/out")
    fit, valid = (baseline / "public" / f"{key}.jsonl" for key in ("train", "validation"))
    train_ids, valid_ids = [{json.loads(line)["id"] for line in path.open(encoding="utf-8")}
                            for path in (fit, valid)]
    assert not train_ids & valid_ids
    reference = json.loads((baseline / "training.json").read_text(encoding="utf-8"))
    parent = baseline / "checkpoint.npz"
    assert sha(parent) == reference["checkpoint_sha256"].removeprefix("sha256:")
    lineage = []
    provenance = out / "provenance.json"
    if task == "B":
        dump(provenance, {"status": "draft", "method": "Unchanged public package answer in minutes. "
                         "TASK.md: (last observed snapshot index minus current snapshot index) times one minute."})
    for step, option in ((1, "--from-baseline"), (2, "--resume")):
        destination = out / f"round-{step}"
        cli = [sys.executable, "-m", "baselines.train", "--profile", task, "--train", str(fit),
               "--validation", str(valid), option, str(parent), "--output", str(destination),
               "--epochs", "1", "--stage-id", f"round10-local-{task}-{step}"]
        if task == "B":
            cli.extend(["--label-provenance", str(provenance)])
        then = time.perf_counter()
        with (out / f"train-{step}.log").open("x") as log:
            run_child(cli, stdout=log, stderr=subprocess.STDOUT)
        checkpoint = destination / "checkpoint.npz"
        training = json.loads((destination / "training.json").read_text(encoding="utf-8"))
        assert sha(parent) == training["parent_checkpoint_sha256"].removeprefix("sha256:")
        assert sha(checkpoint) == training["checkpoint_sha256"].removeprefix("sha256:")
        assert checkpoint.stat().st_size <= LIMIT
        with np.load(parent, allow_pickle=False) as before, np.load(checkpoint, allow_pickle=False) as after:
            m0, m1 = [json.loads(item["metadata"].item()) for item in (before, after)]
            assert m1["steps"] > m0["steps"] and m1["epochs"] == m0["epochs"] + 1
            assert all(np.array_equal(before[k], after[k]) for k in ("mean", "scale"))
            assert all(m0[k] == m1[k] for k in ("seed", "target_mean", "target_scale", "paths"))
            assert any(not np.array_equal(before[k], after[k]) for k in ("w1", "w2"))
            assert set(before.files) == set(after.files)
            moments = {f"adam_{order}_{key}" for order in ("first", "second")
                       for key in ("w1", "w2", "b1", "b2")}
            assert moments <= set(after.files)
            assert all(np.isfinite(after[key]).all() for key in moments)
            assert any(not np.array_equal(before[key], after[key]) for key in moments)
            keys = sorted(after.files)
        history = (destination / "history.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(history) == 1 and json.loads(history[0])["step"] == m1["steps"]
        lineage.append({"parent": sha(parent), "child": sha(checkpoint), "keys": keys,
                        "initial_steps": m0["steps"], "final_steps": m1["steps"],
                        "history_sha256": sha(destination / "history.jsonl"),
                        "training_sha256": sha(destination / "training.json"),
                        "bytes": checkpoint.stat().st_size, "wall_seconds": time.perf_counter() - then,
                        "validation_before": training["validation_before"],
                        "validation_after": training["validation_after"]})
        parent = checkpoint
    request = out / "predict-request.jsonl"
    with valid.open(encoding="utf-8") as rows, request.open("x", encoding="utf-8") as stream:
        for _, line in zip(range(16), rows):
            stream.write(json.dumps({"inputs": json.loads(line)["inputs"]}) + "\n")
    outputs = []
    for index in range(2):
        result = out / f"predictions-{index}.jsonl"
        with request.open("rb") as inputs, result.open("xb") as output:
            run_child([sys.executable, "-m", "baselines.predict", "--checkpoint", str(parent)],
                      stdin=inputs, stdout=output)
        outputs.append(sha(result))
        records = [json.loads(line)["outputs"] for line in result.read_text().splitlines()]
        assert len(records) == 16
        if task == "A":
            assert all(len(row) == 6 and abs(sum(x["score"] for x in row)-1) < 1e-10 for row in records)
        else:
            assert all(np.isfinite(row["value"]) and row["value"] >= 0 for row in records)
    assert outputs[0] == outputs[1]
    resource_path = Path("/sys/fs/cgroup")
    assert (resource_path / "memory.max").read_text().strip() == str(8 * 1024**3)
    assert (resource_path / "cpu.max").read_text().split() == ["400000", "100000"]
    dump(out / "result.json", {"task": task, "lineage": lineage, "prediction_sha256": outputs[0],
         "numpy": np.__version__, "linux": sys.platform,
         "cuda_visible": os.environ["CUDA_VISIBLE_DEVICES"],
         "cgroup_peak_bytes": int((resource_path / "memory.peak").read_text()),
         "cgroup_limits": {name: (resource_path / name).read_text().strip()
                           for name in ("cpu.max", "memory.max", "memory.swap.max")},
         "child_cpu_seconds": sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
         "validation_ids": len(valid_ids), "train_ids": len(train_ids)})


def outside(baseline, out):
    out.mkdir(parents=True, exist_ok=False)
    context = out / "build"
    code = context / "baselines"
    code.mkdir(parents=True)
    official = baseline / TASKS["A"] / "baselines"
    for task, package in TASKS.items():
        source = baseline / package / "baselines"
        target = context / task / "baselines"
        target.mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(source / name, target / name)
        shutil.copytree(source / "configs", target / "configs")
    shutil.copyfile(official / "requirements.txt", code / "requirements.txt")
    shutil.copyfile(__file__, context / "round10_protocol.py")
    (context / "Dockerfile").write_text(
        "FROM python:3.11-slim\nWORKDIR /opt/continuation\nCOPY . .\n"
        "RUN pip install --no-cache-dir -r baselines/requirements.txt\n"
        "ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=\"\"\n"
        'ENTRYPOINT ["python"]\nCMD ["-m", "baselines.predict", "--help"]\n',
        encoding="utf-8")
    image = "zhixun-round10-official-cpu:local"
    with (out / "build.log").open("x") as log:
        run_child(["docker", "build", "--platform", "linux/amd64", "-t", image, str(context)],
                  stdout=log, stderr=subprocess.STDOUT)
    for task, package in TASKS.items():
        dest = out / task
        dest.mkdir()
        command = ["docker", "run", "--rm", "--network", "none", "--cpus", "4", "--memory", "8g",
                   "--memory-swap", "8g", "-v", f"{baseline / package}:/baseline:ro",
                   "-v", f"{dest}:/out", "-w", f"/opt/continuation/{task}", image,
                   "/opt/continuation/round10_protocol.py", "--inside", task]
        with (dest / "container.log").open("x") as log:
            run_child(command, stdout=log, stderr=subprocess.STDOUT)
    archive = out / "harness.tar"
    run_child(["docker", "save", "-o", str(archive), image])
    import tarfile
    with tarfile.open(archive) as tar:
        entries = json.load(tar.extractfile("manifest.json"))
    assert any(image in entry.get("RepoTags", []) for entry in entries)
    loaded = run_child(["docker", "load", "-i", str(archive)], capture_output=True, text=True)
    assert image in loaded.stdout
    image_id = run_child(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                         capture_output=True, text=True).stdout.strip()
    dump(out / "result.json", {"image": image, "image_id": image_id,
         "archive_bytes": archive.stat().st_size, "archive_sha256": sha(archive),
         "docker_load": loaded.stdout.strip(),
         "tasks": {task: json.loads((out / task / "result.json").read_text()) for task in TASKS}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inside", choices=TASKS)
    args = parser.parse_args()
    if args.inside:
        inside(args.inside)
    else:
        outside(args.baseline.resolve(), args.out.resolve())
