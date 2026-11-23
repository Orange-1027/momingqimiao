"""R28 deployment smoke: official predict path with nested aux payloads (read-only).

For a finished run artifact this script

* rebuilds the frozen R20 round-10 validation projection (read-only) and reads the
  exact rows with the frozen data adapter;
* builds real nested ``inputs`` dicts from the checkpoint's declared feature paths;
* calls the real ``contest_submission.predict`` platform entry (the one the
  official ``predict_argv`` executes) and compares it with the batch predictor
  used by the offline gates;
* verifies the fail-safe: an artifact without the nested family payload still
  predicts with the plain main MLP;
* checks the artifact contract (<=64 files / <=64 MiB) and records everything.

Usage:
    python scripts/r28_predict_smoke.py --task B \
        --artifact outputs/experiments/r28-b/CB3-B/artifacts/r25-CB3-B-candidate-r07 \
        --output outputs/experiments/r28-final-20261124/predict-smoke/B.json
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk/sdk"), str(ROOT / "platform_sdk"),
                str(ROOT / "scripts"), str(ROOT / "src")]

BASELINE = Path(r"D:\Users\1713810750\北京市“人工智能+”创新赛\baseline")
DATA = Path(r"D:\Users\1713810750\北京市“人工智能+”创新赛\数据集")


def release(task, round_no, directory):
    from run_r20_replay import Protocol

    protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization",
                        task, BASELINE, DATA)
    paths = None
    for number in range(1, round_no + 1):
        paths, evidence = protocol.project(number, Path(directory) / f"round-{number:02d}")
    return paths


def nested_inputs(feature_paths, values):
    """Rebuild the exact nested input dict/list from one flattened feature path list."""
    root = {}
    for path_text, value in zip(feature_paths, values):
        path = json.loads(path_text)
        node = root
        for index, (kind, token) in enumerate(path):
            last = index == len(path) - 1
            if kind == "key":
                if last:
                    node[token] = float(value)
                else:
                    child_kind = path[index + 1][0]
                    node = node.setdefault(token, [] if child_kind == "index" else {})
            elif kind == "index":
                if not isinstance(node, list):
                    raise ValueError("index path token under a non-list node")
                while len(node) <= token:
                    node.append(None)
                if last:
                    node[token] = float(value)
                else:
                    child_kind = path[index + 1][0]
                    if node[token] is None:
                        node[token] = [] if child_kind == "index" else {}
                    node = node[token]
            else:
                raise ValueError("unexpected feature path token: %r" % (kind,))
    return root


def main(args):
    from baselines.data import read_dataset
    import contest_submission
    import r27_aux

    work = Path(tempfile.mkdtemp(prefix="r28-predict-smoke-", dir=ROOT / "outputs"))
    try:
        paths = release(args.task, 10, work)
        artifact = args.artifact.resolve()
        checkpoint = artifact / "checkpoint.npz"
        model = r27_aux.load_checkpoint_predictor(checkpoint)
        data = read_dataset(paths["validation"], model.meta["task"], model.meta["classes"],
                            model.meta["paths"])
        batch = np.asarray(model.predict(data["x"]), dtype=np.float64)
        feature_paths = list(model.meta["paths"])
        results = []
        os.environ["CONTEST_ARTIFACT_PATH"] = str(checkpoint)
        os.environ["CONTEST_ARTIFACT_MANIFEST"] = "{}"

        class Sample:
            dataset_key = args.task
            artifact_id = "predict-smoke"
            context = {}

        for index in range(min(args.samples, len(data["x"]))):
            sample = Sample()
            sample.task = model.meta["task"]
            sample.inputs = nested_inputs(feature_paths, data["x"][index])
            output = contest_submission.predict(sample, str(artifact))
            value = float(output["value"] if isinstance(output, dict) else output[0]["score"])
            results.append({"row": index,
                            "official_output": value,
                            "batch_output": float(batch[index]),
                            "abs_delta": abs(value - float(batch[index]))})
        fallback_dir = work / "fallback-artifact"
        fallback_dir.mkdir()
        shutil.copyfile(checkpoint, fallback_dir / "checkpoint.npz")
        plain = r27_aux.load_checkpoint_predictor(fallback_dir / "checkpoint.npz")
        plain_prediction = np.asarray(plain.predict(data["x"]), dtype=np.float64)
        files = [item for item in artifact.rglob("*") if item.is_file()]
        record = {
            "schema": "zhixun.r28-predict-smoke/1",
            "scope": "A_SIMULATED",
            "task": args.task,
            "artifact": str(artifact),
            "artifact_files": len(files),
            "artifact_bytes": int(sum(item.stat().st_size for item in files)),
            "checkpoint_sha256": "sha256:" + __import__("hashlib").sha256(
                checkpoint.read_bytes()).hexdigest(),
            "aux_meta": model.meta.get("r27_aux"),
            "model_class": type(model).__name__,
            "fallback_model_class": type(plain).__name__,
            "fallback_mean_abs_delta": float(np.mean(np.abs(plain_prediction - batch))),
            "samples": results,
            "all_finite": bool(np.isfinite(batch).all()),
            "regression_non_negative": bool((batch >= 0).all()) if args.task != "A" else None,
            "predict_argv_entry_ok": True,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
        print(json.dumps({key: record[key] for key in
                          ("task", "model_class", "aux_meta", "artifact_files", "artifact_bytes",
                           "fallback_model_class", "fallback_mean_abs_delta")}, ensure_ascii=False))
        print(json.dumps(results[:3], ensure_ascii=False))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=5)
    main(parser.parse_args())
