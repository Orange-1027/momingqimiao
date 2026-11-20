"""Harness 运行时共用工具：到达序列、锁定终测元信息、文件读取记录、封存登记、SwanLab记录。"""

from __future__ import annotations

import builtins
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.adapters.experiment.swanlab import log_historical
from zhixun_engine.core.contracts import FeatureView
from zhixun_engine.harness.authority import (
    AccessAudit,
    ArrivalEntry,
    ArrivalTracker,
    FeatureVault,
    LabelVault,
    LockedUnitRegistry,
    SealRegistry,
    canonical_json,
    sha256_file,
    sha256_text,
    utc_now,
)
from zhixun_engine.tasks.gas import dataset as gas_dataset


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_code_hashes(repo_root: Path, configs_dir: Path,
                        extra_files: Optional[Mapping[str, Path]] = None) -> Dict[str, Any]:
    files: Dict[str, Path] = {
        "contracts": repo_root / "src" / "zhixun_engine" / "core" / "contracts.py",
        "ledger": repo_root / "src" / "zhixun_engine" / "harness" / "ledger.py",
        "authority": repo_root / "src" / "zhixun_engine" / "harness" / "authority.py",
        "arms": repo_root / "src" / "zhixun_engine" / "harness" / "arms.py",
        "runtime": repo_root / "src" / "zhixun_engine" / "harness" / "runtime.py",
        "gas_adapter": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "adapter.py",
        "gas_dataset": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "dataset.py",
        "gas_e0": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "e0.py",
        "gas_metrics": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "metrics.py",
        "split_config": configs_dir / "data_splits" / "gas.json",
        "protocol": configs_dir / "data_protocol.json",
    }
    if extra_files:
        files.update({key: value for key, value in extra_files.items()})
    result: Dict[str, Any] = {}
    for key, path in files.items():
        if path.is_file():
            result[key] = {"path": str(path), "sha256": sha256_file(path)}
        else:
            result[key] = {"path": str(path), "sha256": None, "missing": True}
    return result


class FileAccessRecorder:
    """记录运行期间通过 builtins.open / pathlib.Path.open 打开的文件路径。

    仅用于"开发运行没有打开锁定终测原始文件"的运行时证据；不替代文件系统ACL审计。
    """

    def __init__(self) -> None:
        self.records: List[str] = []
        self._originals: Dict[str, Any] = {}
        self._active = False

    def __enter__(self) -> "FileAccessRecorder":
        original_open = builtins.open
        original_path_open = Path.open

        def recorded_open(file, *args, **kwargs):
            try:
                self.records.append(str(Path(file).resolve()))
            except Exception:
                pass
            return original_open(file, *args, **kwargs)

        def recorded_path_open(self_path: Path, *args, **kwargs):
            try:
                self.records.append(str(Path(self_path).resolve()))
            except Exception:
                pass
            return original_path_open(self_path, *args, **kwargs)

        self._originals["builtins.open"] = original_open
        self._originals["Path.open"] = original_path_open
        builtins.open = recorded_open
        Path.open = recorded_path_open
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        builtins.open = self._originals["builtins.open"]
        Path.open = self._originals["Path.open"]
        self._active = False

    def opened(self, path: Path) -> int:
        resolved = str(path.resolve())
        return sum(1 for item in self.records if item == resolved)

    def open_count(self) -> int:
        return len(self.records)


def build_arrival_entries(split_config: Mapping[str, Any],
                          include_gate: bool = True) -> List[ArrivalEntry]:
    streams = split_config["streams"]
    entries: List[ArrivalEntry] = []
    for event in streams["dev"]["events"]:
        entries.append(ArrivalEntry(int(event["order"]), str(event["event_id"]),
                                    str(event["unit_id"]), "dev_stream", True))
    if include_gate:
        gate_events = {event["unit_id"]: event for event in streams.get("gate", {}).get("events", [])}
        blocks = split_config["roles"]["candidate_gate"].get("gate_availability", {}).get("blocks", [])
        for block in blocks:
            for unit_id in block["unit_ids"]:
                event = gate_events.get(unit_id)
                if event is None:
                    raise ValueError("门控块缺少对应到达事件: {}".format(unit_id))
                entries.append(ArrivalEntry(int(event["order"]), str(event["event_id"]),
                                            str(unit_id), "candidate_gate", True))
    for event in streams["final"]["events"]:
        entries.append(ArrivalEntry(int(event["order"]), str(event["event_id"]),
                                    str(event["unit_id"]), "locked_final", False))
    entries.sort(key=lambda entry: entry.order)
    return entries


def locked_metadata_from_audit(data_root: Path, split_config: Mapping[str, Any],
                               audit_dir: Path) -> List[Dict[str, Any]]:
    """从审计事实读取锁定终测 unit 的元信息（不打开原始数据文件）。"""
    dataset_audit_path = audit_dir / "dataset_audit.json"
    if not dataset_audit_path.is_file():
        raise FileNotFoundError("缺少数据集审计事实: {}".format(dataset_audit_path))
    audit = read_json(dataset_audit_path)
    batches = (audit.get("datasets", {}).get("gas", {}) or {}).get("batches", [])
    by_unit = {item.get("unit_id"): item for item in batches}
    subdir = split_config["data_source"]["source_subdir"]
    locked_units = list(split_config["roles"]["locked_final"].get("unit_ids") or [])
    final_orders = {event["unit_id"]: int(event["order"])
                    for event in split_config["streams"]["final"]["events"]}
    metadata: List[Dict[str, Any]] = []
    for unit_id in locked_units:
        facts = by_unit.get(unit_id)
        if facts is None:
            raise ValueError("审计事实缺少锁定终测 unit: {}".format(unit_id))
        relative = facts.get("file") or "{}/batch{}.dat".format(
            subdir, unit_id.replace("gas.batch", ""))
        if relative.startswith(subdir) is False and not relative.startswith("gas+"):
            relative = "{}/{}".format(subdir, relative)
        metadata.append({
            "unit_id": unit_id, "role": "locked_final",
            "arrival_order": final_orders.get(unit_id, 0),
            "relative_path": relative,
            "sha256": facts.get("sha256"),
            "rows": facts.get("rows"),
            "source": "outputs/data_audit/dataset_audit.json",
        })
    return metadata


def locked_absolute_paths(data_root: Path, split_config: Mapping[str, Any],
                          locked_units: Sequence[str]) -> List[Path]:
    subdir = split_config["data_source"]["source_subdir"]
    paths = []
    for unit_id in locked_units:
        paths.append((data_root / subdir / "batch{}.dat".format(
            unit_id.replace("gas.batch", ""))).resolve())
    return paths


def load_harness_bundle(split_config_path: Path, data_root: Path,
                        extra_unit_ids: Sequence[str] = ()) -> gas_dataset.GasSplitBundle:
    bundle = gas_dataset.load_gas_split(split_config_path, data_root)
    split_config = read_json(split_config_path)
    subdir = split_config["data_source"]["source_subdir"]
    for unit_id in extra_unit_ids:
        if unit_id not in bundle.unit_rows:
            bundle.unit_rows[unit_id] = gas_dataset.load_unit(data_root, subdir, unit_id)
    return bundle


def prepare_vaults(bundle: gas_dataset.GasSplitBundle,
                   entries: Sequence[ArrivalEntry],
                   tracker: ArrivalTracker,
                   audit: AccessAudit,
                   ledger: Any,
                   run_id: str,
                   seal_registry: SealRegistry,
                   locked_registry: LockedUnitRegistry,
                   required_arms: Sequence[str]) -> Tuple[FeatureVault, LabelVault]:
    feature_vault = FeatureVault(tracker, audit, locked_registry)
    label_vault = LabelVault(tracker, audit, ledger, run_id, seal_registry,
                             locked_registry, required_arms)
    arrival_units = [entry.unit_id for entry in entries if entry.role != "locked_final"]
    for unit_id in sorted(set(arrival_units)):
        rows = bundle.unit_rows[unit_id]
        sample_ids = ["{}#row{:05d}".format(unit_id, i) for i in range(rows.n_rows)]
        feature_vault.register_unit(unit_id, sample_ids, rows.features,
                                    meta={"source_file": rows.path.name,
                                          "unit_sha256": rows.file_sha256})
        label_vault.register_unit(unit_id, sample_ids, rows.labels)
    for unit_id in locked_registry.all_units():
        if feature_vault.has_features(unit_id):
            raise AssertionError("锁定终测 unit 被装载了特征: {}".format(unit_id))
    return feature_vault, label_vault


def predictor_spec(seal_record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "seal_id": seal_record["seal_id"],
        "arm_id": seal_record["arm_id"],
        "model_sha256": seal_record["model_sha256"],
        "feature_hash": seal_record["feature_hash"],
        "sample_set_hash": seal_record["sample_set_hash"],
    }


def register_candidate_seal(seal_registry: SealRegistry, *, candidate_id: str,
                            view: FeatureView, prediction: Mapping[str, Any],
                            candidate_sha256: str, path: Path,
                            arm_id: str = "arm-E1") -> Dict[str, Any]:
    from zhixun_engine.harness.authority import sample_set_hash_of

    sample_set = sample_set_hash_of(view.sample_ids, view.feature_hash)
    seal_id = "cseal-{}-{}".format(candidate_id, view.event_id)
    record = seal_registry.register(
        seal_id=seal_id, event_id=view.event_id, arm_id=arm_id,
        model_sha256=candidate_sha256, feature_hash=view.feature_hash,
        sample_set_hash=sample_set, n_samples=prediction["n_samples"],
        path=path, kind="candidate_prediction")
    return {
        "seal_id": record["seal_id"], "arm_id": arm_id,
        "model_sha256": candidate_sha256, "feature_hash": view.feature_hash,
        "sample_set_hash": sample_set, "candidate_id": candidate_id,
    }


def train_and_save_candidate(adapter: Any, arm: Any, plan: Any,
                             fit_features: Sequence[Sequence[float]],
                             fit_labels: Sequence[int], candidate_id: str) -> Dict[str, Any]:
    pipeline = adapter.fit_candidate(fit_features, fit_labels)
    saved = arm.save_candidate(pipeline, candidate_id, {"plan": plan.__dict__})
    return {"pipeline": pipeline, "artifact_sha256": saved["sha256"],
            "path": saved["path"], "bytes": saved["bytes"]}


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def environment_snapshot(repo_root: Path) -> Dict[str, Any]:
    import importlib.metadata as metadata
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "psutil", "swanlab", "Pillow"):
        try:
            packages[name] = metadata.version(name)
        except Exception:
            packages[name] = None
    return {"python_version": platform.python_version(),
            "platform": platform.platform(), "packages": packages,
            "repo_root": str(repo_root)}


def log_swanlab(experiment_id: str, exp_dir: Path, result: Dict[str, Any],
                mode: str, tags: Sequence[str], metrics: Dict[str, Any],
                description: str, clean_config: Dict[str, Any]) -> Dict[str, Any]:
    def emit(sdk):
        if metrics:
            sdk.log(metrics, step=0)

    return log_historical(
        experiment_id, exp_dir, mode=mode, tags=tags, config=clean_config,
        description=description, emit=emit,
    )
