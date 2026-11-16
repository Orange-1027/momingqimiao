"""Accept the frozen official gas MLP on one A_SIMULATED event."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.adapters.experiment.swanlab import new_experiment
from zhixun_engine.harness.arms import Arm, ArmSpec
from zhixun_engine.harness.authority import (
    AccessAudit, AccessDenied, ArrivalEntry, ArrivalTracker, CrossArmGuard,
    FeatureVault, LabelVault, SealRegistry, sample_set_hash_of, sha256_file,
)
from zhixun_engine.harness.ledger import Ledger
from zhixun_engine.harness.runtime import FileAccessRecorder, predictor_spec, read_json, write_json
from zhixun_engine.tasks.d0_baseline.manifest import digest_hex
from zhixun_engine.tasks.d0_baseline.runner import NUMPY_LOCK, PYTHON_MIN, PYTHON_MAX, _run_worker
from zhixun_engine.tasks.gas.dataset import LABELS, parse_feature_tokens, parse_label_token
from zhixun_engine.tasks.gas.metrics import compute_classification_metrics

UNIT = "gas.batch3"
FREEZE = REPO / "outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json"
MANIFEST = REPO / "configs/m0/manifest.v1.json"
SPLIT = REPO / "configs/data_splits/gas.json"


def read_features(path):
    digest = hashlib.sha256()
    ids, features = [], []
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            digest.update(raw)
            fields = raw.split(maxsplit=1)
            if not fields:
                continue
            tokens = fields[1].decode("ascii").split() if len(fields) == 2 else []
            features.append(parse_feature_tokens(tokens, number, UNIT))
            ids.append(f"{UNIT}#row{len(ids):05d}")
    return ids, features, digest.hexdigest()


def read_verified_labels(path, view, source_sha, registry, spec):
    record = registry.verify(
        seal_id=spec["seal_id"], event_id=view.event_id, arm_id=spec["arm_id"],
        expected_model_sha256=spec["model_sha256"],
        expected_feature_hash=view.feature_hash,
        expected_sample_set_hash=sample_set_hash_of(view.sample_ids, view.feature_hash),
    )
    sealed_bytes = Path(record["path"]).read_bytes()
    if hashlib.sha256(sealed_bytes).hexdigest() != record["file_sha256"]:
        raise RuntimeError("封存文件在核验后发生变动")
    sealed = json.loads(sealed_bytes)
    if sealed["sample_ids"] != list(view.sample_ids):
        raise RuntimeError("封存样本与特征视图的 ID 或顺序不一致")
    digest = hashlib.sha256()
    labels = []
    registry.audit.trace.append("data_file_open", {"unit_id": UNIT, "phase": "labels", "path": str(path)})
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            digest.update(raw)
            fields = raw.split(maxsplit=1)
            if fields:
                labels.append(parse_label_token(fields[0].decode("ascii"), number, UNIT))
    if digest.hexdigest() != source_sha or len(labels) != len(view.sample_ids):
        raise RuntimeError("评分来源摘要或样本数与特征读取不一致")
    return record, sealed, labels


class OfficialGasPredictor:
    """Use the existing isolated, version-locked D0 predict worker."""

    def __init__(self, task, frozen, baseline_dir, worker_python, out):
        self.task = task
        self.frozen = frozen
        self.worker = SimpleNamespace(worker_python=worker_python, timeout=120)
        self.baseline_dir = baseline_dir
        self.out = out

    def load_pipeline(self, path):
        return path

    def predict(self, checkpoint, view):
        with TemporaryDirectory(prefix="predict-", dir=self.out) as scratch:
            tmp = Path(scratch)
            requests = tmp / "requests.jsonl"
            predictions = tmp / "predictions.jsonl"
            with requests.open("w", encoding="utf-8") as handle:
                for row in view.features:
                    handle.write(json.dumps({"inputs": {"features": row}}, allow_nan=False) + "\n")
            model = self.frozen["model_state"]
            origin = self.frozen["official_origin"]
            job = {
                "baseline_dir": str(self.baseline_dir),
                "checkpoint": str(checkpoint),
                "profile": str(self.baseline_dir / "baselines/configs/A.json"),
                "task_type": "classification",
                "feature_paths": self.task["feature_paths"],
                "classes": model["classes"],
                "requests": str(requests),
                "request_rows": len(view.sample_ids),
                "predictions_out": str(predictions),
                "report_path": str(self.out / "predict_report.json"),
                "fixed_indices": [0, len(view.sample_ids) // 2, len(view.sample_ids) - 1],
                "expected": {
                    "python_min": PYTHON_MIN, "python_max": PYTHON_MAX, "numpy_version": NUMPY_LOCK,
                    "checkpoint_sha256": digest_hex(self.frozen["artifact"]["sha256"]),
                    "profile_sha256": digest_hex(origin["profile_sha256"]),
                    "source_sha256": {name: digest_hex(sha)
                                      for name, sha in self.task["source_sha256"].items()},
                    **{key: model[key] for key in ("hidden", "steps", "epochs", "seed", "parameter_count")},
                },
            }
            job_path = tmp / "job.json"
            write_json(job_path, job)
            _run_worker("predict", job_path, self.worker, REPO / "src")
            with predictions.open(encoding="utf-8") as handle:
                rows = [json.loads(line)["outputs"] for line in handle]
        report = read_json(self.out / "predict_report.json")
        if report["model_meta"]["feature_schema_sha256"] != digest_hex(model["feature_schema_sha256"]):
            raise RuntimeError("预测器特征顺序与 D0-4 冻结清单不符")
        probabilities = [[entry["score"] for entry in row] for row in rows]
        labels = [max(LABELS, key=lambda label: row[label - 1]) for row in probabilities]
        return {"predictions": labels, "probabilities": probabilities,
                "classes": list(LABELS), "n_samples": len(labels)}


def accept(data_root, worker_python):
    freeze_sha = sha256_file(FREEZE)
    manifest_sha = sha256_file(MANIFEST)
    freeze = read_json(FREEZE)
    manifest = read_json(MANIFEST)
    split = read_json(SPLIT)
    frozen = freeze["models"]["gas"]
    task = manifest["tasks"]["A"]
    event = next(e for e in manifest["simulation"]["A"]["events"] if e["batch"] == 3)
    if manifest_sha != freeze["manifest_source"]["sha256"].removeprefix("sha256:"):
        raise RuntimeError("M0 清单与冻结清单的来源摘要不符")
    if frozen["selection"] != "official_original_checkpoint":
        raise RuntimeError("气体冻结起点应为官方原版")
    if frozen["model_state"]["classes"] != [split["label_model"]["class_names"][str(i)] for i in LABELS]:
        raise RuntimeError("A 包类别与冻结模型类别顺序不一致")
    source_sha = frozen["artifact"]["sha256"]
    artifact = REPO / frozen["artifact"]["path"]
    data_dir = data_root.resolve() / split["data_source"]["source_subdir"]
    path = data_dir / "batch3.dat"
    if path.resolve() != path or not path.is_relative_to(data_root.resolve()):
        raise RuntimeError("batch3 路径必须指向配置的数据根内的原始文件")

    run_id, out = new_experiment("d1-dn", "gas")
    config = {"source_kind": "A_SIMULATED", "scope": "gas batch3 read-only acceptance",
              "freeze_manifest_sha256": freeze_sha, "manifest_sha256": manifest_sha,
              "checkpoint_sha256": source_sha}
    ledger = Ledger(out / "ledgers/ledger.sqlite", out / "ledgers/events.jsonl")
    ledger.add_run(run_id, run_id, "gas", config)
    trace = ledger.trace
    audit = AccessAudit(run_id, ledger, trace)
    arrival = ArrivalEntry(1, event["event"], UNIT, "batch3_acceptance", True)
    tracker = ArrivalTracker([arrival], audit)
    registry = SealRegistry(run_id, audit)
    features = FeatureVault(tracker, audit)
    labels = LabelVault(tracker, audit, ledger, run_id, registry, required_arms=("arm-E0",))
    predictor = OfficialGasPredictor(task, frozen, artifact.parent, worker_python, out)
    arm = Arm(ArmSpec("arm-E0", "static", artifact, source_sha.removeprefix("sha256:"),
                      "Official frozen gas MLP"), out / "arm-E0", predictor,
              ledger, run_id, CrossArmGuard(audit), registry)
    arm.artifact_path = arm.workdir / "champion.npz"

    try:
        with FileAccessRecorder() as files:
            arm.restore_from_frozen()
            tracker.arrive_next()
            ledger.record_event(run_id, arrival.event_id, UNIT, 1, arrival.role, {})
            trace.append("data_file_open", {"unit_id": UNIT, "phase": "features", "path": str(path)})
            ids, matrix, batch_sha = read_features(path)
            if len(ids) != event["rows"]:
                raise RuntimeError(f"batch3 行数 {len(ids)} 与 M0 清单 {event['rows']} 不符")
            features.register_unit(UNIT, ids, matrix)
            view = features.view(UNIT, subject="arm-E0")
            try:
                labels.release(view, [])
            except AccessDenied as exc:
                if exc.code != "NO_PREDICTIONS_SEALED":
                    raise
            else:
                raise RuntimeError("无封存时标签请求未被拒绝")

            prediction = arm.predict(view)
            seal = arm.seal(view, prediction, out / "seals")
            spec = predictor_spec(seal)
            trace.append("scoring_requested", {"unit_id": UNIT, "seal_id": seal["seal_id"]})
            record, sealed, answers = read_verified_labels(path, view, batch_sha, registry, spec)
            trace.append("labels_parsed", {"unit_id": UNIT, "batch_sha256": batch_sha,
                                          "rows": len(answers)})
            labels.register_unit(UNIT, ids, answers)
            feedback = labels.release(view, [spec])
            metrics = compute_classification_metrics(feedback.labels, sealed["predicted_labels"], UNIT)
            if metrics != compute_classification_metrics(answers, sealed["predicted_labels"], UNIT):
                raise RuntimeError("封存评分复算不一致")

            access = {f"batch{i}": files.opened(data_dir / f"batch{i}.dat") for i in range(1, 11)}
            if access != {f"batch{i}": (2 if i == 3 else 0) for i in range(1, 11)}:
                raise RuntimeError(f"气体批次读取范围不符合验收要求: {access}")
            if (sha256_file(artifact) != source_sha.removeprefix("sha256:") or sha256_file(FREEZE) != freeze_sha
                    or not arm.verify_champion_unchanged()):
                raise RuntimeError("冻结清单或模型文件在运行期间发生变动")

        score = {"source_kind": "A_SIMULATED", "batch_sha256": batch_sha,
                 "checkpoint_sha256": source_sha, "feature_sha256": view.feature_hash,
                 "sample_set_sha256": record["sample_set_hash"],
                 "seal_sha256": record["file_sha256"], "label_sha256": feedback.label_sha256,
                 "metrics_recomputed": True, "metrics": metrics}
        ledger.add_metric(run_id, arrival.event_id, arm.arm_id, "batch3_acceptance", score)
        trace.append("batch_scored", {"unit_id": UNIT, "seal_sha256": record["file_sha256"],
                                     "label_sha256": feedback.label_sha256})
        result = {"status": "PASS", "experiment_id": run_id, "config": config,
                  "data_file_opens": access, "seal": record, "score": score}
        write_json(out / "result.json", result)
        ledger.finish_run(run_id, "COMPLETED")
        ledger.export_tables(out / "ledgers/export")
        return out
    except Exception as exc:
        ledger.finish_run(run_id, "FAILED")
        write_json(out / "failure.json", {"status": "FAIL", "error": str(exc)})
        ledger.export_tables(out / "ledgers/export")
        raise
    finally:
        ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--worker-python", type=Path, required=True,
                        help="Python with the official baseline's NumPy 1.26.4")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("provide --data-root or ZHIXUN_DATA_ROOT")
    print(accept(args.data_root, args.worker_python.resolve()))


if __name__ == "__main__":
    main()
