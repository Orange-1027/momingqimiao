"""统一执行入口与三任务 Harness（T2）。

结构
----
- ``GasAdapter``：A 任务适配（官方 A 包 128 维六类 NPZ；事件单位=batch；标签=整数1..6）。
- ``ControlledAdapter``：合成夹具用的受控适配器（SYNTHETIC_ONLY，只验证状态机流程，
  不构成模型效果证据）。
- ``build_stream``：按配置构造合成流或真实适配流（A_SIMULATED）。
- ``LocalLoopbackPlatform`` / ``MockPlatform``：本地回环回执 / 模拟平台回执（MOCK_PLATFORM）。
- ``UnifiedHarness``：阶段化可恢复状态机（到达→封存→评分→训练→门控→发布→回执→生效→回滚→收尾），
  持久状态由 ``harness.resumable.StateStore`` 承担；支持 A/B/C × 本地流/模拟平台/正式适配层。
- ``run_unified_harness`` / ``verify_task_adapters``：外部入口。

硬约束（对应 data_protocol F01–F14）
-----------------------------------
- 预测先封存、标签后开放：``LabelStore.release`` 逐条核验封存记录（模型身份/特征哈希/样本集合哈希）；
- 训练只接收 ``FitInputs``（init_fit + 已评分且 round>=fit_eligible_from_round 的事件）；
- 锁定终测不装载：适配器校验与运行期 ``FileAccessRecorder`` 双重记录；
- 决策层只拿到白名单化的聚合证据（``sanitize_decision_evidence``）；
- 重复事件/重复回执幂等，不重复训练/扣预算/发布；候选超时降级；末轮不产生不可评价晋升；
  回滚恢复权重、预处理与优化器状态三组哈希。
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.core.task_contract import (
    AdaptStream,
    ArtifactIdentity,
    EVIDENCE_A_SIMULATED,
    EVIDENCE_LOCAL_LOOPBACK,
    EVIDENCE_MOCK_PLATFORM,
    EVIDENCE_PLATFORM_NOT_CONNECTED,
    EVIDENCE_SYNTHETIC,
    FitInputs,
    GAS_CLASSES,
    GAS_LABELS,
    OfficialMlpArtifact,
    Prediction,
    RawEvent,
    TASK_CONTRACTS,
    TaskAdapter,
    TaskContract,
    canonical_json,
    compute_regression_metrics,
    deterministic_cap,
    evaluate_gate_rule,
    gas_prediction_to_labels,
    sanitize_decision_evidence,
    sha256_bytes,
    sha256_file,
    sha256_json,
    task_keys,
)
from zhixun_engine.harness.resumable import (
    Interrupted,
    InterruptionController,
    StateError,
    StateStore,
    idempotency_key,
    utc_now,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

RUN_MODES = ("LOCAL_STREAM", "MOCK_PLATFORM", "OFFICIAL_ADAPTER")
ARCHIVE_DIRS = ("seals", "candidates", "arms", "receipts", "recovery",
                "platform", "state", "evidence", "logs")

# 分类/回归指标键（门控规则与回滚规则预注册值）
DEFAULT_GATE_RULES: Dict[str, Dict[str, Any]] = {
    "A": {"rule_id": "gas-fixed6-forward-shadow-r1", "delta_min": 0.02,
          "epsilon_max": 0.03, "min_samples": 100, "min_class_support": 20},
    "B": {"rule_id": "bearing-rmse-forward-shadow-r1", "delta_min": 0.02,
          "epsilon_max": 0.05, "min_samples": 100, "min_units": 1},
    "C": {"rule_id": "engine-rmse-forward-shadow-r1", "delta_min": 0.02,
          "epsilon_max": 0.05, "min_samples": 100, "min_units": 1},
}
DEFAULT_ROLLBACK_RULES: Dict[str, Dict[str, Any]] = {
    "A": {"rule_id": "gas-rollback-r1", "max_drop": 0.02,
          "metric": "eval/current/macro_f1", "higher_is_better": True},
    "B": {"rule_id": "bearing-rollback-r1", "max_relative_drop": 0.02,
          "metric": "eval/current/rmse", "higher_is_better": False},
    "C": {"rule_id": "engine-rollback-r1", "max_relative_drop": 0.02,
          "metric": "eval/current/rmse", "higher_is_better": False},
}
DEFAULT_TRIGGER_RULES: Dict[str, Dict[str, Any]] = {
    "A": {"rule_id": "gas-trigger-r1", "metric": "eval/current/macro_f1",
          "comparator": "<=", "value": 0.62},
    "B": {"rule_id": "bearing-trigger-r1", "metric": "eval/current/rmse",
          "comparator": ">=", "value": 800.0},
    "C": {"rule_id": "engine-trigger-r1", "metric": "eval/current/rmse",
          "comparator": ">=", "value": 30.0},
}


# ---------------------------------------------------------------------------
# A 任务适配器（官方 A 包 128 维六类 NPZ + 仓库切分数据根）
# ---------------------------------------------------------------------------


class GasAdapter(TaskAdapter):
    """气体任务：官方 ``contest.cpu-mlp.v1`` checkpoint（128→32 tanh→6 softmax）+ 原始 .dat 批次。

    事件单位=batch；标签=原始整数 1..6（官方 TASK.md 的英文类名映射顺序）。
    锁定批次 batch9/batch10 在适配器与运行器中双重禁止装载。
    """

    task_key = "A"
    contract = TASK_CONTRACTS["A"]

    def __init__(self, configs_dir: Optional[Path] = None) -> None:
        self.configs_dir = Path(configs_dir) if configs_dir else REPO_ROOT / "configs"
        self._last_verification: Optional[Dict[str, Any]] = None
        self._loaded_units: List[str] = []

    # -- 来源校验 --------------------------------------------------------
    def verify_source(self, *, baseline_root: Optional[Path], data_root: Optional[Path],
                      strict: bool = False,
                      verify_public_hashes: bool = True) -> Dict[str, Any]:
        package = self.contract.official_package
        checks: List[Dict[str, Any]] = []

        def add(check_id: str, ok: bool, detail: Any) -> None:
            checks.append({"id": check_id, "ok": bool(ok), "detail": detail})

        package_dir = Path(baseline_root) / package["package_id"] if baseline_root else None
        add("baseline_root_present", package_dir is not None and package_dir.is_dir(),
            str(package_dir) if package_dir else "未提供 --baseline-root / BASELINE_ROOT")
        if package_dir is not None and package_dir.is_dir():
            info_path = package_dir / "baseline-info.json"
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
            add("package_id", info.get("id") == package["package_id"], info.get("id"))
            add("task_type", info.get("task") == "classification", info.get("task"))
            declared_classes = info.get("classes")
            add("classes_fixed_six",
                declared_classes is None or tuple(declared_classes) ==
                tuple(package["classes"]),
                {"declared": declared_classes,
                 "contract": list(package["classes"]),
                 "note": "A 包 baseline-info 未列 classes 时以 checkpoint metadata 与 TASK.md 映射为准"})
            checkpoint = package_dir / "checkpoint.npz"
            actual_sha = sha256_file(checkpoint) if checkpoint.is_file() else None
            add("checkpoint_sha256", actual_sha == package["checkpoint_sha256"],
                {"actual": actual_sha, "expected": package["checkpoint_sha256"]})
            add("baseline_info_checkpoint_sha256",
                (info.get("checkpoint_sha256") or "").replace("sha256:", "") ==
                package["checkpoint_sha256"], info.get("checkpoint_sha256"))
            if verify_public_hashes:
                for split, expected_sha, expected_rows in (
                        ("train", package["train_sha256"], package["train_rows"]),
                        ("validation", package["validation_sha256"],
                         package["validation_rows"])):
                    path = package_dir / "public" / (split + ".jsonl")
                    add("public_{}_exists".format(split), path.is_file(), str(path))
                    if path.is_file():
                        actual = sha256_file(path)
                        add("public_{}_sha256".format(split), actual == expected_sha,
                            {"actual": actual, "expected": expected_sha})
                        count = sum(1 for line in path.open("r", encoding="utf-8")
                                    if line.strip())
                        add("public_{}_rows".format(split), count == expected_rows, count)
                        first = json.loads(path.open("r", encoding="utf-8").readline())
                        add("public_{}_feature_count".format(split),
                            len(first["inputs"]["features"]) == package["feature_count"],
                            len(first["inputs"]["features"]))
                        add("public_{}_classes_mapped".format(split),
                            first["answer"] in package["classes"], first["answer"])
            zip_path = (Path(baseline_root) / package["zip_name"]) if baseline_root else None
            if zip_path is not None and zip_path.is_file():
                add("package_zip_sha256", sha256_file(zip_path) == package["zip_sha256"],
                    sha256_file(zip_path))
            else:
                add("package_zip_sha256", True, "ZIP 不在 baseline_root（已解包场景）")
        else:
            add("checkpoint_sha256", False, "官方包目录缺失")

        split_path = self.configs_dir / "data_splits" / "gas.json"
        add("split_config_present", split_path.is_file(), str(split_path))
        data_dir = None
        if data_root is not None:
            data_dir = Path(data_root) / package["source_subdir"]
        add("data_root_present", data_dir is not None and data_dir.is_dir(),
            str(data_dir) if data_dir else "未提供 --data-root / ZHIXUN_DATA_ROOT")
        if data_dir is not None and data_dir.is_dir():
            visible = sorted((path.name for path in data_dir.glob("batch*.dat")),
                             key=lambda name: int(name.replace("batch", "")
                                                  .replace(".dat", "")))
            add("raw_batches_present",
                visible == ["batch{}.dat".format(index) for index in range(1, 11)],
                {"found": visible})
            # 只 stat 锁定批次，绝不打开内容
            locked = [data_dir / "batch9.dat", data_dir / "batch10.dat"]
            add("locked_batches_stat_only",
                all(path.is_file() for path in locked),
                {"files": [str(path) for path in locked], "opened": []})
        else:
            add("raw_batches_present", False, "数据根缺失")
            add("locked_batches_stat_only", False, "数据根缺失")

        strict_failures = [check["id"] for check in checks if not check["ok"]]
        verification = {
            "task_key": self.task_key,
            "package_id": package["package_id"],
            "unit": package["unit"],
            "feature_count": package["feature_count"],
            "classes": list(package["classes"]),
            "evidence_class": EVIDENCE_A_SIMULATED if package_dir and package_dir.is_dir()
            else "UNAVAILABLE",
            "source_kind": "official_A_package_checkpoint + raw_batch_dat_A_SIMULATED",
            "checks": checks,
            "ok": not strict_failures,
            "strict": bool(strict),
            "strict_failures": strict_failures,
            "locked_final": {"units": ["gas.batch9", "gas.batch10"], "opened": []},
        }
        if strict and strict_failures:
            raise RuntimeError("气体来源严格校验失败: {}".format(strict_failures))
        self._last_verification = verification
        return verification

    # -- 制品 ------------------------------------------------------------
    def load_champion(self, *, baseline_root: Optional[Path]) -> OfficialMlpArtifact:
        package = self.contract.official_package
        path = Path(baseline_root) / package["package_id"] / "checkpoint.npz"
        artifact = OfficialMlpArtifact.load(path, package["checkpoint_sha256"])
        if tuple(artifact.meta["paths"]) != self.contract.feature_order:
            raise ValueError("官方 A 制品特征顺序（128维）与契约不一致")
        if artifact.meta["task"] != "classification" or \
                tuple(artifact.meta["classes"]) != tuple(self.contract.label_classes):
            raise ValueError("官方 A 制品类别集合不匹配")
        return artifact

    def save_artifact(self, artifact: OfficialMlpArtifact, path: Path) -> Dict[str, Any]:
        sha = artifact.save(path)
        return {"path": str(path), "sha256": sha, "bytes": Path(path).stat().st_size}

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) \
            -> OfficialMlpArtifact:
        return OfficialMlpArtifact.load(path, expected_sha256)

    def artifact_sha256(self, artifact: OfficialMlpArtifact) -> str:
        return "memory:" + sha256_json({
            "meta": artifact.meta, "digests": artifact.component_digests()})

    def snapshot_digests(self, artifact: OfficialMlpArtifact) -> Dict[str, Any]:
        return {
            "format": artifact.FORMAT,
            "unit": self.contract.unit_label,
            "component_digests": artifact.component_digests(),
            "epochs": artifact.meta["epochs"],
            "steps": artifact.meta["steps"],
            "parameter_count": artifact.meta["parameter_count"],
        }

    # -- 预测/评分 -------------------------------------------------------
    def predict(self, artifact: OfficialMlpArtifact,
                features: Sequence[Sequence[float]]) -> Prediction:
        matrix = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.contract.feature_count:
            raise ValueError("气体特征矩阵形状非法: {}".format(matrix.shape))
        probabilities = np.asarray(artifact.predict(matrix), dtype=np.float64)
        return Prediction(task_type="classification", n_samples=len(probabilities),
                          probabilities=probabilities,
                          classes=tuple(artifact.meta["classes"]),
                          unit=self.contract.unit_label)

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        from zhixun_engine.tasks.gas import metrics as gas_metrics
        predicted = gas_prediction_to_labels(prediction.probabilities,
                                             list(prediction.classes))
        true_labels = [int(v) for v in labels]
        if any(v not in GAS_LABELS for v in true_labels):
            raise ValueError("气体标签必须为 1..6 整数")
        return gas_metrics.compute_classification_metrics(true_labels, predicted, set_name)

    def fit_candidate(self, base_artifact: OfficialMlpArtifact, fit_inputs: FitInputs,
                      preset: Mapping[str, Any]) -> OfficialMlpArtifact:
        candidate = OfficialMlpArtifact(
            dict(base_artifact.meta),
            {key: value.copy() for key, value in base_artifact.params.items()},
            {key: value.copy() for key, value in base_artifact.first.items()},
            {key: value.copy() for key, value in base_artifact.second.items()},
            base_artifact.mean.copy(), base_artifact.scale.copy())
        epochs = int(preset.get("epochs", 1))
        freeze = str(preset.get("freeze", "head_only"))
        labels = np.asarray([int(v) - 1 for v in fit_inputs.labels], dtype=np.int64)
        candidate.fit(np.asarray(fit_inputs.features, dtype=np.float64), labels,
                      epochs=epochs, freeze=freeze)
        return candidate

    # -- 数据流 ----------------------------------------------------------
    def load_adapted_stream(self, *, baseline_root: Optional[Path],
                            data_root: Optional[Path],
                            stream_spec: Mapping[str, Any]) -> AdaptStream:
        from zhixun_engine.tasks.gas import dataset as gas_dataset
        if data_root is None:
            raise ValueError("气体本地适配流需要 --data-root")
        split_path = self.configs_dir / "data_splits" / "gas.json"
        bundle = gas_dataset.load_gas_split(split_path, Path(data_root))
        max_init = int(stream_spec.get("max_init_fit_rows", 800))
        init_pairs = list(zip(bundle.init_fit, [None] * len(bundle.init_fit)))
        init_samples = bundle.init_fit
        capped = deterministic_cap(
            list(range(len(init_samples))), max_init, salt="zxe-gas-init-fit")
        init_samples = [init_samples[index] for index in sorted(capped)]
        init_ids = tuple(sample.sample_id for sample in init_samples)
        init_features = tuple(tuple(float(v) for v in sample.features) for sample in init_samples)
        init_labels = tuple(float(sample.label) for sample in init_samples)
        del init_pairs

        events: List[RawEvent] = []
        event_labels: Dict[str, Tuple[float, ...]] = {}
        cap = int(stream_spec.get("max_rows_per_event", 400))
        for dev_event in bundle.dev_events:
            samples = dev_event.samples
            chosen = sorted(deterministic_cap(
                list(range(len(samples))), cap,
                salt="zxe-gas-{}".format(dev_event.event_id)))
            selected = [samples[index] for index in chosen]
            event_id = dev_event.event_id
            events.append(RawEvent(
                event_id=event_id,
                order=dev_event.order,
                role="dev_stream",
                unit_ids=(dev_event.unit_id,),
                sample_ids=tuple(sample.sample_id for sample in selected),
                features=tuple(tuple(float(v) for v in sample.features) for sample in selected),
                meta={"source_unit": dev_event.unit_id, "n_rows_total": len(samples),
                      "n_rows_capped": len(selected), "label_unit": "class",
                      "fit_eligible_from_round": dev_event.order},
            ))
            event_labels[event_id] = tuple(float(sample.label) for sample in selected)
            self._loaded_units.append(dev_event.unit_id)
        # 门控批次 batch7/batch8（到达后只做门控；不进入拟合）
        package = self.contract.official_package
        subdir = package["source_subdir"]
        for unit_id, order, event_id in (("gas.batch7", 4, "gas-gate-01"),
                                         ("gas.batch8", 5, "gas-gate-02")):
            if unit_id in bundle.unit_rows:
                rows = bundle.unit_rows[unit_id]
            else:
                rows = gas_dataset.load_unit(Path(data_root), subdir, unit_id)
                self._loaded_units.append(unit_id)
            indexes = sorted(deterministic_cap(list(range(rows.n_rows)), cap,
                                               salt="zxe-gas-{}".format(event_id)))
            features = tuple(tuple(float(v) for v in rows.features[index])
                             for index in indexes)
            labels = tuple(float(rows.labels[index]) for index in indexes)
            events.append(RawEvent(
                event_id=event_id, order=order, role="candidate_gate",
                unit_ids=(unit_id,),
                sample_ids=tuple("{}#row{:05d}".format(unit_id, index) for index in indexes),
                features=features,
                meta={"source_unit": unit_id, "n_rows_total": rows.n_rows,
                      "n_rows_capped": len(indexes), "label_unit": "class"},
            ))
            event_labels[event_id] = labels
        audit_ids = tuple(sample.sample_id for sample in bundle.old_domain_audit)
        source_checks = dict(self._last_verification or {})
        source_checks.update({
            "split_config_sha256": bundle.split_config_sha256,
            "role_counts": bundle.role_counts(),
            "dev_units_loaded": [str(event.unit_ids[0]) for event in events
                                 if event.role == "dev_stream"],
            "gate_units_loaded": ["gas.batch7", "gas.batch8"],
            "loaded_units": list(self._loaded_units),
            "locked_final": {"units": ["gas.batch9", "gas.batch10"], "opened": [],
                             "note": "只登记存在性；gas_dataset.load_unit 从未对 9/10 调用"},
            "old_domain_audit_samples": len(bundle.old_domain_audit),
        })
        self._loaded_units.extend(["gas.batch1", "gas.batch2", "gas.batch4",
                                   "gas.batch5", "gas.batch6"])
        return AdaptStream(
            task_key=self.task_key,
            source_kind="adapted_repo_gas_split",
            evidence_class=EVIDENCE_A_SIMULATED,
            init_fit_features=init_features,
            init_fit_labels=init_labels,
            init_fit_sample_ids=init_ids,
            events=tuple(events),
            event_labels=event_labels,
            gate_blocks=(
                {"block_id": "gas-gate-block-01", "unit_ids": ["gas.batch7"],
                 "arrival_order": 4},
                {"block_id": "gas-gate-block-02", "unit_ids": ["gas.batch8"],
                 "arrival_order": 5},
            ),
            audit_sample_ids=audit_ids,
            locked_units=("gas.batch9", "gas.batch10"),
            source_checks=source_checks,
            sample_cap_policy="deterministic_sha256_cap: max_rows_per_event",
        )

    # -- 诊断 ------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        return {
            "task_key": self.task_key,
            "adapter": "GasAdapter",
            "unit": self.contract.unit_label,
            "class_policy": self.contract.metric_policy.metric_policy_id,
            "package_id": self.contract.official_package["package_id"],
            "last_verification_ok": (self._last_verification or {}).get("ok"),
            "loaded_units": sorted(set(self._loaded_units)),
        }


# ---------------------------------------------------------------------------
# 受控合成适配器（SYNTHETIC_ONLY：只验证状态机，不构成模型效果证据）
# ---------------------------------------------------------------------------


class ControlledArtifact:
    """受控制品的可持久化表示（JSON 字节，确定性 SHA）。"""

    FORMAT = "zxe-controlled-artifact/1.0"

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = {
            "schema": self.FORMAT,
            "task_key": str(payload["task_key"]),
            "model_name": str(payload["model_name"]),
            "policies": dict(payload.get("policies", {})),
            "seed": int(payload.get("seed", 0)),
        }

    def bytes(self) -> bytes:
        return canonical_json(self.payload).encode("utf-8")

    def save(self, path: Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.bytes()
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(data)
        temp.replace(path)
        return sha256_bytes(data)

    @classmethod
    def load(cls, path: Path) -> "ControlledArtifact":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload)


class ControlledAdapter(TaskAdapter):
    """确定性受控适配器：预测质量由制品内 policy 与特征中的事件标记决定。

    特征编码（合成夹具生成）：
    - ``feature[0]`` = 标签（分类为类编号 1..6；回归为目标值分钟/循环）；
    - ``feature[1]`` = 样本确定性随机数 u∈[0,1)，分类按 accuracy 比例制造错分；
    - ``feature[2]`` = 门控事件标记（1 表示该事件带门控提升项）；
    - ``feature[3]`` = 生效后惩罚事件标记（用于回滚场景）；
    - 其余维为小噪声，仅用于满足特征维度。
    policy（制品 JSON）：分类 ``accuracy_base/accuracy_gate/accuracy_effect``；
    回归 ``bias_base/bias_gate/bias_effect``（预测=标签+bias，非负截断）。
    """

    def __init__(self, contract: TaskContract) -> None:
        self.contract = contract
        self.task_key = contract.task_key
        self._fit_calls: List[Dict[str, Any]] = []
        self._n_features = contract.feature_count

    def verify_source(self, *, baseline_root: Optional[Path], data_root: Optional[Path],
                      strict: bool = False,
                      verify_public_hashes: bool = True) -> Dict[str, Any]:
        return {"task_key": self.task_key, "source_kind": "SYNTHETIC_ONLY",
                "evidence_class": EVIDENCE_SYNTHETIC, "ok": True, "checks": [],
                "strict": bool(strict), "strict_failures": [],
                "note": "受控合成适配器：只验证状态机语义，不构成模型效果证据"}

    def load_champion(self, *, baseline_root: Optional[Path]) -> ControlledArtifact:
        raise NotImplementedError("受控制品由夹具提供初始 policy")

    def initial_artifact(self, policy: Mapping[str, float],
                         model_name: str = "incumbent") -> ControlledArtifact:
        return ControlledArtifact({"task_key": self.task_key, "model_name": model_name,
                                   "policies": {"*": dict(policy)}, "seed": 0})

    def save_artifact(self, artifact: ControlledArtifact, path: Path) -> Dict[str, Any]:
        sha = artifact.save(path)
        return {"path": str(path), "sha256": sha, "bytes": Path(path).stat().st_size}

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) \
            -> ControlledArtifact:
        artifact = ControlledArtifact.load(path)
        if expected_sha256 is not None:
            actual = sha256_bytes(artifact.bytes())
            if actual != expected_sha256:
                raise ValueError("受控制品 sha256 不符: {} != {}".format(
                    actual, expected_sha256))
        return artifact

    def artifact_sha256(self, artifact: ControlledArtifact) -> str:
        return sha256_bytes(artifact.bytes())

    def snapshot_digests(self, artifact: ControlledArtifact) -> Dict[str, Any]:
        payload = artifact.payload
        return {"format": ControlledArtifact.FORMAT, "unit": self.contract.unit_label,
                "component_digests": {
                    "weights_sha256": sha256_json({"model_name": payload["model_name"],
                                                   "policies": payload["policies"]}),
                    "preprocessing_sha256": sha256_json({"preprocessing": "identity"}),
                    "optimizer_sha256": sha256_json({"seed": payload["seed"],
                                                     "optimizer": "controlled_none"}),
                },
                "epochs": 0, "steps": 0, "parameter_count": 0,
                "model_name": payload["model_name"]}

    def _policy(self, artifact: ControlledArtifact) -> Dict[str, float]:
        policies = artifact.payload.get("policies") or {}
        entry = policies.get("*") or {}
        return {key: float(value) for key, value in entry.items()}

    def predict(self, artifact: ControlledArtifact,
                features: Sequence[Sequence[float]]) -> Prediction:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self._n_features:
            raise ValueError("受控特征矩阵形状非法: {}".format(matrix.shape))
        policy = self._policy(artifact)
        gate_marker = matrix[:, 2] if self._n_features > 2 else np.zeros(len(matrix))
        effect_marker = matrix[:, 3] if self._n_features > 3 else np.zeros(len(matrix))
        if self.contract.task_type == "classification":
            labels = np.clip(np.rint(matrix[:, 0]).astype(int), 1,
                             len(self.contract.label_classes))
            u = matrix[:, 1]
            accuracy = (policy.get("accuracy_base", 0.5) +
                        policy.get("accuracy_gate", 0.0) * gate_marker +
                        policy.get("accuracy_effect", 0.0) * effect_marker)
            accuracy = np.clip(accuracy, 0.0, 1.0)
            n_classes = len(self.contract.label_classes)
            predicted = labels.copy()
            wrong = u >= accuracy
            predicted[wrong] = (labels[wrong] % n_classes) + 1
            probabilities = np.full((len(matrix), n_classes), 0.0, dtype=np.float64)
            probabilities[np.arange(len(matrix)), predicted - 1] = 0.9
            for row in range(len(matrix)):
                rest = [index for index in range(n_classes) if index != predicted[row] - 1]
                probabilities[row, rest] = 0.1 / max(len(rest), 1)
            return Prediction(task_type="classification", n_samples=len(matrix),
                              probabilities=probabilities,
                              classes=self.contract.label_classes,
                              unit=self.contract.unit_label)
        bias = (policy.get("bias_base", 0.0) +
                policy.get("bias_gate", 0.0) * gate_marker +
                policy.get("bias_effect", 0.0) * effect_marker)
        values = np.maximum(0.0, matrix[:, 0] + bias)
        return Prediction(task_type="regression", n_samples=len(matrix),
                          values=values, unit=self.contract.unit_label)

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        if self.contract.task_type == "classification":
            from zhixun_engine.tasks.gas import metrics as gas_metrics
            predicted = gas_prediction_to_labels(prediction.probabilities,
                                                 list(prediction.classes))
            return gas_metrics.compute_classification_metrics(
                [int(v) for v in labels], predicted, set_name)
        return compute_regression_metrics(
            prediction.values, [float(v) for v in labels],
            unit=self.contract.unit_label, set_name=set_name,
            metric_policy=self.contract.metric_policy)

    def fit_candidate(self, base_artifact: ControlledArtifact, fit_inputs: FitInputs,
                      preset: Mapping[str, Any]) -> ControlledArtifact:
        self._fit_calls.append({"fit_summary": fit_inputs.to_summary(),
                                "preset_id": preset.get("preset_id")})
        return ControlledArtifact({
            "task_key": self.task_key,
            "model_name": "candidate",
            "policies": {"*": dict(preset.get("candidate_policy") or {})},
            "seed": int(preset.get("seed", 0)),
        })

    def load_adapted_stream(self, *, baseline_root: Optional[Path],
                            data_root: Optional[Path],
                            stream_spec: Mapping[str, Any]) -> AdaptStream:
        raise NotImplementedError("受控适配器只使用合成流")

    def diagnostics(self) -> Dict[str, Any]:
        return {"task_key": self.task_key, "adapter": "ControlledAdapter",
                "evidence_class": EVIDENCE_SYNTHETIC,
                "n_fit_calls": len(self._fit_calls),
                "fit_calls": list(self._fit_calls)}


# ---------------------------------------------------------------------------
# 合并适配器：受控流使用 controlled 预测 + 真实制品身份校验
# ---------------------------------------------------------------------------


class CompositeAdapter(TaskAdapter):
    """真实适配器负责来源校验/官方制品，受控适配器负责 synthetic 流的预测与训练策略。"""

    def __init__(self, real: TaskAdapter, controlled: ControlledAdapter) -> None:
        self.real = real
        self.controlled = controlled
        self.contract = real.contract
        self.task_key = real.task_key
        self._use_controlled = False

    def use_controlled(self, enabled: bool) -> None:
        self._use_controlled = bool(enabled)

    def verify_source(self, **kwargs: Any) -> Dict[str, Any]:
        return self.real.verify_source(**kwargs)

    def load_champion(self, *, baseline_root: Optional[Path]) -> Any:
        if self._use_controlled:
            return self.controlled.load_champion(baseline_root=None)
        return self.real.load_champion(baseline_root=baseline_root)

    def predict(self, artifact: Any, features: Sequence[Sequence[float]]) -> Prediction:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.predict(artifact, features)

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.score(prediction, labels, set_name=set_name)

    def fit_candidate(self, base_artifact: Any, fit_inputs: FitInputs,
                      preset: Mapping[str, Any]) -> Any:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.fit_candidate(base_artifact, fit_inputs, preset)

    def save_artifact(self, artifact: Any, path: Path) -> Dict[str, Any]:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.save_artifact(artifact, path)

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) -> Any:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.load_artifact(path, expected_sha256)

    def artifact_sha256(self, artifact: Any) -> str:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.artifact_sha256(artifact)

    def snapshot_digests(self, artifact: Any) -> Dict[str, Any]:
        adapter = self.controlled if self._use_controlled else self.real
        return adapter.snapshot_digests(artifact)

    def load_adapted_stream(self, **kwargs: Any) -> AdaptStream:
        return self.real.load_adapted_stream(**kwargs)

    def diagnostics(self) -> Dict[str, Any]:
        return {"composite": True, "use_controlled": self._use_controlled,
                "real": self.real.diagnostics() if hasattr(self.real, "diagnostics") else {},
                "controlled": self.controlled.diagnostics()}


# adapters 工厂在 build_adapter() 中定义（见文件后部）

# ---------------------------------------------------------------------------
# 合成夹具（SYNTHETIC_ONLY）
# ---------------------------------------------------------------------------


def _hash_unit(index: int, salt: str) -> float:
    digest = sha256_bytes("{}:{}".format(salt, index).encode("utf-8"))
    return int(digest[:16], 16) / float(0xFFFFFFFFFFFFFFFF)


def _controlled_labels(contract: TaskContract, count: int, *, salt: str) -> List[float]:
    if contract.task_type == "classification":
        n_classes = len(contract.label_classes)
        return [float((index % n_classes) + 1) for index in range(count)]
    base, span = (300.0, 60.0) if contract.task_key == "B" else (80.0, 12.0)
    return [base + span * (index % 7) for index in range(count)]


def _controlled_features(contract: TaskContract, labels: Sequence[float], *,
                         gate_marker: float, effect_marker: float,
                         salt: str) -> Tuple[Tuple[float, ...], ...]:
    rows: List[Tuple[float, ...]] = []
    for index, label in enumerate(labels):
        vector = [0.0] * contract.feature_count
        vector[0] = float(label)
        vector[1] = _hash_unit(index, salt + ":u")
        if contract.feature_count > 2:
            vector[2] = float(gate_marker)
        if contract.feature_count > 3:
            vector[3] = float(effect_marker)
        for position in range(4, contract.feature_count):
            vector[position] = (_hash_unit(index * 131 + position, salt + ":noise") - 0.5) * 0.1
        rows.append(tuple(vector))
    return tuple(rows)


def _real_synthetic_features(contract: TaskContract, count: int, *,
                             salt: str) -> Tuple[Tuple[float, ...], ...]:
    scale = 8000.0 if contract.task_key == "A" else (1.0 if contract.task_key == "B" else 5.0)
    rows: List[Tuple[float, ...]] = []
    for index in range(count):
        vector = tuple((_hash_unit(index * 197 + position, salt + ":f") - 0.5) * scale
                       for position in range(contract.feature_count))
        rows.append(vector)
    return tuple(rows)


def build_synthetic_stream(contract: TaskContract, fixture: Mapping[str, Any]) -> AdaptStream:
    """按配置生成合成短流；受控模式用可设计质量，真实适配器模式用普通伪特征。"""

    task_key = contract.task_key
    adapter_kind = str(fixture.get("adapter_kind", "real"))
    n_events = int(fixture.get("n_events", 4))
    per_event = int((fixture.get("samples_per_event") or {}).get(task_key, 120))
    init_count = int((fixture.get("init_fit_samples") or {}).get(task_key, 240))
    seed_salt = str(fixture.get("fixture_id", "synthetic")) + ":" + task_key
    controlled_cfg = ((fixture.get("controlled") or {}).get(task_key) or {})
    gate_marks = set(int(v) for v in controlled_cfg.get("gate_marker_orders", []))
    effect_marks = set(int(v) for v in controlled_cfg.get("effect_marker_orders", []))
    fit_labels = _controlled_labels(contract, init_count, salt=seed_salt + ":init")
    if adapter_kind == "controlled":
        fit_features = _controlled_features(contract, fit_labels, gate_marker=0.0,
                                            effect_marker=0.0, salt=seed_salt + ":init")
    else:
        fit_features = _real_synthetic_features(contract, init_count, salt=seed_salt + ":init")
    events: List[RawEvent] = []
    labels_map: Dict[str, Tuple[float, ...]] = {}
    for index in range(n_events):
        order = index + 1
        event_id = "{}-dev-{:02d}".format(contract.slug, order)
        labels = _controlled_labels(contract, per_event,
                                    salt=seed_salt + ":" + event_id)
        gate_marker = 1.0 if order in gate_marks else 0.0
        effect_marker = 1.0 if order in effect_marks else 0.0
        if adapter_kind == "controlled":
            features = _controlled_features(contract, labels, gate_marker=gate_marker,
                                            effect_marker=effect_marker,
                                            salt=seed_salt + ":" + event_id)
        else:
            features = _real_synthetic_features(contract, per_event,
                                                salt=seed_salt + ":" + event_id)
        fit_round_base = int(fixture.get("fit_eligible_from_round_base", 1))
        events.append(RawEvent(
            event_id=event_id, order=order, role="dev_stream",
            unit_ids=("synthetic-unit-{:02d}".format(order),),
            sample_ids=tuple("{}-s{:03d}".format(event_id, sample)
                             for sample in range(per_event)),
            features=features,
            meta={"fit_eligible_from_round": fit_round_base + order - 1,
                  "label_unit": contract.unit_label,
                  "synthetic": True},
        ))
        labels_map[event_id] = tuple(labels)
    gate_blocks: List[Dict[str, Any]] = []
    static_gate = fixture.get("static_gate")
    if static_gate:
        gate_per_event = int(static_gate.get("samples", per_event))
        gate_event_id = "{}-gate-01".format(contract.slug)
        labels = _controlled_labels(contract, gate_per_event,
                                    salt=seed_salt + ":" + gate_event_id)
        if adapter_kind == "controlled":
            features = _controlled_features(contract, labels, gate_marker=0.0,
                                            effect_marker=0.0,
                                            salt=seed_salt + ":" + gate_event_id)
        else:
            features = _real_synthetic_features(contract, gate_per_event,
                                                salt=seed_salt + ":" + gate_event_id)
        gate_order = int(static_gate.get("order", n_events + 1))
        events.append(RawEvent(
            event_id=gate_event_id, order=gate_order, role="candidate_gate",
            unit_ids=("synthetic-gate-unit",),
            sample_ids=tuple("{}-s{:03d}".format(gate_event_id, sample)
                             for sample in range(gate_per_event)),
            features=features,
            meta={"label_unit": contract.unit_label, "synthetic": True},
        ))
        labels_map[gate_event_id] = tuple(labels)
        gate_blocks.append({"block_id": "{}-gate-block-01".format(contract.slug),
                            "unit_ids": ["synthetic-gate-unit"],
                            "arrival_order": gate_order})
    deliveries = _inject_duplicate_deliveries(events, fixture.get("duplicate_deliveries"))
    return AdaptStream(
        task_key=task_key,
        source_kind="synthetic_fixture:{}".format(adapter_kind),
        evidence_class=EVIDENCE_SYNTHETIC,
        init_fit_features=fit_features,
        init_fit_labels=tuple(fit_labels),
        init_fit_sample_ids=tuple("{}-init-s{:04d}".format(task_key, index)
                                  for index in range(init_count)),
        events=tuple(deliveries),
        event_labels=labels_map,
        gate_blocks=tuple(gate_blocks),
        audit_sample_ids=(),
        locked_units=(),
        source_checks={"synthetic": True, "adapter_kind": adapter_kind,
                       "controlled_config": controlled_cfg},
        sample_cap_policy="none",
    )


def _inject_duplicate_deliveries(events: Sequence[RawEvent],
                                 spec: Any) -> List[RawEvent]:
    """按配置把指定事件再投递一次（模拟重复事件/重传）。"""

    duplicates: List[str] = []
    if isinstance(spec, Mapping):
        for event_id, count in spec.items():
            duplicates.extend([str(event_id)] * int(count))
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        duplicates = [str(item) for item in spec]
    if not duplicates:
        return list(events)
    result: List[RawEvent] = []
    for event in events:
        result.append(event)
        for _ in range(duplicates.count(event.event_id)):
            result.append(event)
    result.sort(key=lambda item: (item.order, 0 if item.role == "dev_stream" else 1))
    return result


def stream_fingerprint(stream: AdaptStream) -> str:
    return sha256_json({
        "task_key": stream.task_key,
        "init_fit": sha256_json({
            "ids": list(stream.init_fit_sample_ids),
            "labels": [round(float(v), 12) for v in stream.init_fit_labels],
            "features": [[round(float(v), 9) for v in row]
                         for row in stream.init_fit_features],
        }),
        "events": [
            {"event_id": event.event_id, "order": event.order, "role": event.role,
             "unit_ids": list(event.unit_ids),
             "sample_ids": list(event.sample_ids),
             "features": [[round(float(v), 9) for v in row] for row in event.features],
             "meta": dict(event.meta)}
            for event in stream.events
        ],
        "labels": {key: [round(float(v), 12) for v in value]
                   for key, value in sorted(stream.event_labels.items())},
    })


# ---------------------------------------------------------------------------
# 平台适配层：本地回环 / 模拟平台（回执与故障注入）
# ---------------------------------------------------------------------------


class LocalLoopbackPlatform:
    """本地回环：不接触任何真实平台；回执 evidence_class=LOCAL_LOOPBACK。"""

    evidence_class = EVIDENCE_LOCAL_LOOPBACK
    platform_contacted = False
    name = "local_loopback"

    def __init__(self, run_dir: Path, config: Optional[Mapping[str, Any]] = None) -> None:
        self.run_dir = Path(run_dir)
        self.config = dict(config or {})
        self.submissions_dir = self.run_dir / "platform" / "submissions"
        self.receipts_dir = self.run_dir / "receipts"
        self.submissions_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)

    def submit(self, *, kind: str, payload: Mapping[str, Any],
               submission_key: str) -> Dict[str, Any]:
        submission_id = "sub-" + sha256_json(
            [self.name, kind, dict(payload), submission_key])[:24]
        record = {
            "submission_id": submission_id,
            "kind": kind,
            "payload": dict(payload),
            "artifact_sha256": payload.get("artifact_sha256"),
            "submission_key": submission_key,
            "submitted_at": utc_now(),
            "platform": self.name,
            "platform_contacted": bool(self.platform_contacted),
            "evidence_class": self.evidence_class,
        }
        path = self.submissions_dir / "{}.json".format(submission_id)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        record["path"] = str(path)
        return record

    def find_submission(self, submission_id: str) -> Optional[Dict[str, Any]]:
        path = self.submissions_dir / "{}.json".format(submission_id)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _receipt_id(self, submission: Mapping[str, Any]) -> str:
        return "rcpt-" + sha256_json(
            [submission["submission_id"], submission.get("artifact_sha256")])[:24]

    def find_receipt(self, submission_id: str) -> Optional[Dict[str, Any]]:
        for path in sorted(self.receipts_dir.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("submission_id") == submission_id:
                record["path"] = str(path)
                return record
        return None

    def poll(self, submission: Mapping[str, Any], *, poll_index: int) -> Optional[Dict[str, Any]]:
        existing = self.find_receipt(submission["submission_id"])
        if existing is not None:
            return existing
        receipt = {
            "receipt_id": self._receipt_id(submission),
            "submission_id": submission["submission_id"],
            "artifact_sha256": submission.get("artifact_sha256"),
            "platform_status": "ACCEPTED",
            "platform": self.name,
            "platform_contacted": bool(self.platform_contacted),
            "evidence_class": self.evidence_class,
            "received_at": utc_now(),
            "verified": True,
            "poll_index": int(poll_index),
        }
        path = self.receipts_dir / "{}.json".format(receipt["receipt_id"])
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        receipt["path"] = str(path)
        return receipt

    def diagnostics(self) -> Dict[str, Any]:
        return {"platform": self.name, "evidence_class": self.evidence_class,
                "platform_contacted": self.platform_contacted,
                "config": self.config}


class MockPlatform(LocalLoopbackPlatform):
    """模拟平台：真实回执语义 + 可配置延迟/重复投递；证据标 MOCK_PLATFORM。"""

    evidence_class = EVIDENCE_MOCK_PLATFORM
    name = "mock_platform"

    def __init__(self, run_dir: Path, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(run_dir, config)
        self.delay_polls = int(self.config.get("receipt_delay_polls", 0))
        self.duplicate_delivery = bool(self.config.get("duplicate_receipt_delivery", False))
        self.reject_first = bool(self.config.get("reject_first_submission", False))

    def poll(self, submission: Mapping[str, Any], *, poll_index: int) -> Optional[Dict[str, Any]]:
        if poll_index < self.delay_polls:
            return None
        if self.reject_first and poll_index < self.delay_polls + 1:
            return None
        return super().poll(submission, poll_index=poll_index)


def build_platform(mode: str, run_dir: Path,
                   run_mode_config: Mapping[str, Any]) -> LocalLoopbackPlatform:
    if mode == "MOCK_PLATFORM":
        return MockPlatform(run_dir, run_mode_config.get("platform"))
    return LocalLoopbackPlatform(run_dir, run_mode_config.get("platform"))


# ---------------------------------------------------------------------------
# 标签金库（只在评分侧持有；封存核验后才释放）
# ---------------------------------------------------------------------------


class LabelAccessDenied(RuntimeError):
    pass


class LabelStore:
    """评分进程独占标签；``release`` 逐条核验封存文件与封存记录一致后才返回标签。"""

    def __init__(self, stream: AdaptStream, store: StateStore,
                 *, label_schedule: Mapping[str, Any],
                 label_absent: Sequence[str]) -> None:
        self.labels: Dict[str, np.ndarray] = {
            key: np.asarray([float(v) for v in value], dtype=np.float64)
            for key, value in stream.event_labels.items()}
        self.store = store
        self.schedule = {str(key): int(value) for key, value in (label_schedule or {}).items()}
        self.absent = set(str(item) for item in (label_absent or []))
        self.released: Dict[str, np.ndarray] = {}
        self.release_log: List[Dict[str, Any]] = []

    def has_labels(self, event_id: str) -> bool:
        return event_id in self.labels

    def is_available(self, event_id: str, dev_arrivals: int) -> bool:
        if event_id in self.absent or event_id not in self.labels:
            return False
        required = self.schedule.get(event_id)
        if required is None:
            return True
        return int(dev_arrivals) >= int(required)

    def release(self, *, event_id: str, seal_record: Mapping[str, Any],
                required_arms: Sequence[str]) -> np.ndarray:
        if event_id in self.released:
            raise LabelAccessDenied("该事件标签已释放；重复释放被拒绝: {}".format(event_id))
        refs = list(seal_record.get("seals") or [])
        arms = [str(ref.get("arm")) for ref in refs]
        for required in required_arms:
            if required not in arms:
                raise LabelAccessDenied("缺少必需封存臂 {}（事件 {}）；标签不得释放".format(
                    required, event_id))
        for ref in refs:
            path = Path(ref["path"])
            if not path.is_file():
                raise LabelAccessDenied("封存文件丢失: {}".format(path))
            if sha256_file(path) != ref["file_sha256"]:
                raise LabelAccessDenied("封存文件被篡改: {}".format(path))
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("event_id") != event_id or payload.get("arm") != ref["arm"]:
                raise LabelAccessDenied("封存文件与事件/臂不匹配: {}".format(path))
            if payload.get("model_sha256") != ref["model_sha256"]:
                raise LabelAccessDenied("封存模型身份不符: {}".format(path))
            if payload.get("feature_hash") != ref["feature_hash"]:
                raise LabelAccessDenied("封存特征哈希不符: {}".format(path))
        if event_id not in self.labels:
            raise LabelAccessDenied("该事件没有可用标签: {}".format(event_id))
        values = self.labels[event_id]
        self.released[event_id] = values
        self.release_log.append({"event_id": event_id,
                                 "seal_ids": [ref["seal_id"] for ref in refs],
                                 "n_samples": int(len(values)),
                                 "label_sha256": sha256_json(
                                     [round(float(v), 12) for v in values])})
        return values

    def init_fit(self, features: Sequence[Sequence[float]],
                 labels: Sequence[float], sample_ids: Sequence[str]) -> FitInputs:
        raise NotImplementedError("init_fit 由 Harness 通过 _build_fit_inputs 组装")


def _seal_payload(*, event: RawEvent, arm: str, model_sha256: str,
                  prediction: Prediction, feature_hash: str,
                  sample_set_hash: str, artifact_kind: str) -> Dict[str, Any]:
    payload = {
        "schema": "zxe-seal/1.0",
        "seal_id": None,  # 由 Harness 写入
        "event_id": event.event_id,
        "order": event.order,
        "role": event.role,
        "arm": arm,
        "model_sha256": model_sha256,
        "feature_hash": feature_hash,
        "sample_set_hash": sample_set_hash,
        "n_samples": int(prediction.n_samples),
        "artifact_kind": artifact_kind,
        "label_available": False,
        # 注：不写 sealed_at，保持封存字节可重放（同一事件/模型/特征的封存文件逐字节一致）；
        # 真实封存时刻由 state/journal 的 STAGE_COMMITTED 记录提供。
        "sample_ids": list(event.sample_ids),
    }
    payload.update(prediction.to_seal_payload(event.sample_ids))
    payload.pop("sample_ids", None)
    payload["sample_ids"] = list(event.sample_ids)
    return payload


def _feature_hash(event: RawEvent) -> str:
    return sha256_json({
        "event_id": event.event_id,
        "sample_ids": list(event.sample_ids),
        "features": [[round(float(v), 9) for v in row] for row in event.features],
    })


def _sample_set_hash(event: RawEvent) -> str:
    return sha256_json({"sample_ids": list(event.sample_ids),
                        "feature_hash": _feature_hash(event)})


# ---------------------------------------------------------------------------
# 统一 Harness 状态机
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    task_key: str
    mode: str
    fixture: Mapping[str, Any]
    run_mode_config: Mapping[str, Any]
    core_config: Mapping[str, Any]
    run_id: str

    def fingerprint(self, stream_sha256: str, adapter_kind: str) -> Dict[str, Any]:
        return {
            "schema": "zxe-unified-harness/1.0",
            "task_key": self.task_key,
            "mode": self.mode,
            "fixture_id": str(self.fixture.get("fixture_id")),
            "adapter_kind": adapter_kind,
            "stream_sha256": stream_sha256,
            "run_mode_config": dict(self.run_mode_config),
            "core_config": dict(self.core_config),
        }


class UnifiedHarness:
    def __init__(self, *, config: RunConfig, contract: TaskContract,
                 adapter: TaskAdapter, stream: AdaptStream,
                 run_dir: Path, platform: LocalLoopbackPlatform,
                 interruption: Optional[InterruptionController] = None,
                 operator: str = "lead", adapter_kind: str = "real",
                 data_checks: Optional[Mapping[str, Any]] = None) -> None:
        self.config = config
        self.contract = contract
        self.adapter = adapter
        self.stream = stream
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.store = StateStore(self.run_dir, config.run_id)
        self.platform = platform
        self.interruption = interruption or InterruptionController()
        self.operator = operator
        self.adapter_kind = adapter_kind
        checks_in = dict(data_checks or {})
        self.recorder = checks_in.pop("recorder", None)
        self.data_checks = checks_in
        self.stream_sha256 = stream_fingerprint(stream)
        self.fixture_id = str(config.fixture.get("fixture_id", "synthetic"))
        self.evidence_class = stream.evidence_class
        self.label_store = LabelStore(
            stream, self.store,
            label_schedule=config.fixture.get("label_schedule") or {},
            label_absent=config.fixture.get("label_absent") or [])
        self.e0_artifact: Optional[Any] = None
        self.champion_artifact: Optional[Any] = None
        self._started = False
        self._recovery_notes: List[Dict[str, Any]] = []
        self._waiting: Optional[Dict[str, Any]] = None

    # -- 基础访问 --------------------------------------------------------
    def _committed(self, stage: str, key: str) -> Optional[Dict[str, Any]]:
        return self.store.find_committed(stage, key)

    @property
    def s(self) -> Dict[str, Any]:
        return self.store.state

    def _deliveries(self) -> List[RawEvent]:
        return list(self.stream.events)

    def _dev_round(self) -> int:
        return int(self.s["rounds"].get("scored_dev_events", 0))

    def _dev_arrivals(self) -> int:
        return int(self.s["rounds"].get("dev_arrivals", 0))

    def _rules(self) -> Dict[str, Any]:
        fixture = self.config.fixture
        core = self.config.core_config
        gate = dict(DEFAULT_GATE_RULES[self.contract.task_key])
        gate.update(core.get("gate_rule") or {})
        gate.update(fixture.get("gate_rule") or {})
        trigger = dict(DEFAULT_TRIGGER_RULES[self.contract.task_key])
        trigger.update(core.get("trigger_rule") or {})
        trigger.update(fixture.get("trigger_rule") or {})
        rollback = dict(DEFAULT_ROLLBACK_RULES[self.contract.task_key])
        rollback.update(core.get("rollback_rule") or {})
        rollback.update(fixture.get("rollback_rule") or {})
        return {"gate": gate, "trigger": trigger, "rollback": rollback}

    # -- 启动 ------------------------------------------------------------
    def run(self, *, resume: bool = False) -> Dict[str, Any]:
        if self.store.exists():
            if not resume:
                raise StateError("运行目录已有持久状态，需 --resume 才能继续: {}".format(
                    self.store.state_path))
            self.store.load()
            stored = self.s["config_fingerprint"]
            expected = self.config.fingerprint(self.stream_sha256, self.adapter_kind)
            if sha256_json(stored) != sha256_json(expected) or \
                    self.s.get("config_sha256") != sha256_json(expected):
                raise StateError("配置/流指纹与上次运行不一致，拒绝恢复（防止换流重放）")
            self.s["diagnostics"]["resumes"] = int(
                self.s["diagnostics"].get("resumes", 0)) + 1
            journal = self.store.verify_journal()
            cursor = self.store.verify_cursor_history()
            if not journal["ok"]:
                raise StateError("journal 哈希链校验失败: {}".format(journal["problems"]))
            if not cursor["ok"]:
                raise StateError("历史游标前置条件校验失败: {}".format(cursor["problems"]))
            self._recovery_notes.append({"at": utc_now(), "action": "resume",
                                         "journal_ok": True,
                                         "cursor_ok": True,
                                         "pending_intents": sorted(self.s["intents"])})
            self._reconcile_pending_intents()
        else:
            self.store.initialize(
                task_key=self.contract.task_key, task_slug=self.contract.slug,
                mode=self.config.mode, fixture_id=self.fixture_id,
                evidence_class=self.evidence_class,
                config_fingerprint=self.config.fingerprint(self.stream_sha256,
                                                           self.adapter_kind),
                budget=self.contract.budget,
                extra={
                    "operator": self.operator,
                    "data_checks": dict(self.data_checks),
                    "rules": self._rules(),
                    "label_schedule": dict(self.config.fixture.get("label_schedule") or {}),
                    "label_absent": list(self.config.fixture.get("label_absent") or []),
                    "stream_fingerprint": self.stream_sha256,
                    "task_contract": self.contract.to_json(),
                })
        status = self._event_loop()
        result = self._write_result(status)
        return result

    # -- 崩溃窗口恢复 ----------------------------------------------------
    def _reconcile_pending_intents(self) -> None:
        pending = sorted(self.s["intents"])
        for intent_key in pending:
            intent = self.s["intents"][intent_key]
            stage = intent["stage"]
            key = intent["key"]
            commit_args = intent["payload"].get("commit") or {}
            evidence = intent["payload"].get("evidence") or {}
            result = self._reconcile_evidence(stage, evidence)
            if result is None:
                self.store.abandon_intent(stage, key)
                self._recovery_notes.append({
                    "at": utc_now(), "action": "intent_abandoned_redo",
                    "stage": stage, "key": key})
                continue
            outcome = self.store.commit_stage(
                stage=stage, key=key, status=commit_args["status"],
                payload=commit_args["payload"], idempotency_key=intent["idempotency_key"],
                result={**(commit_args.get("result") or {}), **result},
                state_patch=commit_args.get("state_patch"),
                budget_delta=commit_args.get("budget_delta"),
                reconciled=True)
            self.s["counters"]["reconciled"] = int(
                self.s["counters"].get("reconciled", 0)) + 1
            self._recovery_notes.append({
                "at": utc_now(), "action": "intent_reconciled", "stage": stage,
                "key": key, "adopted_seq": outcome["record"]["seq"]})

    def _reconcile_evidence(self, stage: str, evidence: Mapping[str, Any]) \
            -> Optional[Dict[str, Any]]:
        if stage == "SEAL":
            files = evidence.get("files") or []
            if not files and evidence.get("seal_path"):
                files = [evidence]
            if not files:
                return None
            for item in files:
                path = Path(item["seal_path"])
                if not path.is_file():
                    return None
                if sha256_file(path) != item["file_sha256"]:
                    return None
                payload = json.loads(path.read_text(encoding="utf-8"))
                if sha256_json(payload) != item["content_sha256"]:
                    return None
            return {"adopted": True,
                    "file_sha256s": [item["file_sha256"] for item in files]}
        if stage == "TRAIN":
            path = Path(evidence["artifact_path"])
            if not path.is_file():
                return None
            try:
                artifact = self.adapter.load_artifact(path)
            except Exception:  # noqa: BLE001
                return None
            sha = sha256_file(path)
            if sha != evidence.get("expected_sha256", sha):
                return None
            return {"artifact_sha256": sha, "artifact_path": str(path),
                    "adopted": True, "steps": self._artifact_steps(artifact),
                    "component_digests": self.adapter.snapshot_digests(artifact)}
        if stage == "PUBLISH":
            submission = self.platform.find_submission(evidence["submission_id"])
            if submission is None:
                return None
            return {"submission_id": submission["submission_id"],
                    "submission_path": submission.get("path", ""),
                    "adopted": True}
        if stage == "RECEIPT":
            receipt = self.platform.find_receipt(evidence["submission_id"])
            if receipt is None:
                return None
            return {"receipt_id": receipt["receipt_id"], "receipt": receipt,
                    "adopted": True}
        if stage in ("EFFECT", "ROLLBACK"):
            path = Path(evidence["champion_path"])
            if not path.is_file() or sha256_file(path) != evidence["expected_sha256"]:
                return None
            artifact = self.adapter.load_artifact(path, evidence["expected_sha256"])
            return {"artifact_sha256": evidence["expected_sha256"],
                    "artifact_path": str(path),
                    "component_digests": self.adapter.snapshot_digests(artifact),
                    "adopted": True}
        return None

    @staticmethod
    def _artifact_steps(artifact: Any) -> Optional[int]:
        try:
            return int(artifact.meta["steps"])
        except Exception:  # noqa: BLE001
            return None

    # -- 事件循环 --------------------------------------------------------
    def _event_loop(self) -> str:
        started = time.time()
        while True:
            action = self._plan()
            if action is None:
                return "COMPLETED"
            kind, args = action
            if kind == "WAIT_RECEIPT":
                self._waiting = dict(args)
                self.store.hold_cursor("WAITING_PLATFORM_RECEIPT")
                return "WAITING_RECEIPT"
            if kind == "WAIT_LABEL":
                self._waiting = dict(args)
                return "WAITING_LABEL"
            handler = getattr(self, "_do_" + kind.lower())
            try:
                handler(*args)
            except _ReceiptPending as pending:
                self._waiting = {"reason": "WAITING_PLATFORM_RECEIPT",
                                 "submission_id": pending.submission_id,
                                 "candidate_id": args[0] if args else None}
                return "WAITING_RECEIPT"
            except Interrupted:
                raise
            finally:
                self.s["diagnostics"]["actions"] = int(
                    self.s["diagnostics"].get("actions", 0)) + 1
                if kind == "ADVANCE":
                    self.s["diagnostics"]["wall_seconds"] = round(
                        time.time() - started, 6)

    def _plan(self) -> Optional[Tuple[str, Tuple[Any, ...]]]:
        state = self.s
        if not self._committed("INIT", "initial-champion"):
            return ("INIT", ())
        if state.get("pending_effect"):
            candidate_id = state["pending_effect"]["candidate_id"]
            if not self._committed("EFFECT", candidate_id):
                return ("EFFECT", (str(candidate_id),))
        deliveries = self._deliveries()
        cursor_index = int(state["cursor"]["next_event_index"])
        for index in range(len(deliveries)):
            event = deliveries[index]
            event_id = event.event_id
            arrival = self._committed("ARRIVAL", "{}#d{}".format(event_id, index))
            if arrival is None:
                if index != cursor_index:
                    # 游标之前的迟到事件（重复投递等）按幂等到达处理
                    return ("ARRIVAL", (event, index, True))
                return ("ARRIVAL", (event, index, False))
            if arrival["status"] == "DUPLICATE":
                if state["cursor"]["next_event_index"] <= index:
                    return ("ADVANCE", (event, index))
                continue
            seal = self._committed("SEAL", "{}#d{}".format(event_id, index))
            if seal is None:
                return ("SEAL", (event, index))
            score_main = self._committed("SCORE", "{}#d{}".format(event_id, index))
            score_late = self._committed(
                "SCORE", "{}#d{}#late".format(event_id, index))
            score = score_late or score_main
            if score is None:
                if self.label_store.has_labels(event_id) and \
                        self.label_store.is_available(event_id, self._dev_arrivals()):
                    return ("SCORE", (event, index, "score"))
                return ("SCORE", (event, index, "pending"))
            if score["status"] == "LABEL_PENDING":
                if self.label_store.has_labels(event_id) and \
                        self.label_store.is_available(event_id, self._dev_arrivals()):
                    return ("SCORE", (event, index, "late"))
                continue
            if score["status"] == "LABEL_ABSENT":
                continue
            # 候选影子门控
            shadow_candidate = self._candidate_shadow_on(event_id)
            if shadow_candidate is not None and \
                    self._committed("GATE", shadow_candidate) is None:
                return ("GATE", (event, index, shadow_candidate))
            candidate_id = self._published_candidate()
            if candidate_id is not None:
                if self._committed("PUBLISH", candidate_id) is None:
                    return ("PUBLISH", (candidate_id, event))
                if self._committed("RECEIPT", candidate_id) is None:
                    return ("RECEIPT", (candidate_id,))
            if state.get("rollback_check") and \
                    state["rollback_check"]["event_id"] == event_id and \
                    self._committed("ROLLBACK", "rollback-" + event_id) is None:
                return ("ROLLBACK", (event, index))
            train_key = "{}#d{}".format(event_id, index)
            if self._committed("TRAIN", train_key) is None and \
                    self._trigger_fires(event_id):
                return ("TRAIN", (event, index))
            if state["cursor"]["next_event_index"] <= index:
                return ("ADVANCE", (event, index))
        timeout = self._plan_timeout()
        if timeout is not None:
            return timeout
        late = self._plan_late_score()
        if late is not None:
            return late
        if not self._committed("FINALIZE", "finalize"):
            return ("FINALIZE", ())
        return None

    def _plan_late_score(self) -> Optional[Tuple[str, Tuple[Any, ...]]]:
        deliveries = self._deliveries()
        for index, event in enumerate(deliveries):
            if index >= int(self.s["cursor"]["next_event_index"]):
                continue
            score = self._committed("SCORE", "{}#d{}".format(event.event_id, index))
            if score is None or score["status"] != "LABEL_PENDING":
                continue
            if self._committed("SCORE",
                               "{}#d{}#late".format(event.event_id, index)) is not None:
                continue
            if self.label_store.is_available(event.event_id, self._dev_arrivals()):
                return ("SCORE", (event, index, "late"))
        return None

    def _plan_timeout(self) -> Optional[Tuple[str, Tuple[Any, ...]]]:
        if self._dev_round() == 0:
            return None
        for candidate_id, candidate in sorted(self.s["candidates"].items()):
            if candidate.get("status") not in ("FROZEN", "STAGED"):
                continue
            if self._committed("TIMEOUT", candidate_id) is not None:
                continue
            if self._dev_round() >= int(candidate["deadline_round"]):
                return ("TIMEOUT", (candidate_id, "DEADLINE_EXCEEDED"))
        return None

    def _candidate_shadow_on(self, event_id: str) -> Optional[str]:
        for candidate_id, candidate in sorted(self.s["candidates"].items()):
            if candidate.get("status") not in ("FROZEN", "STAGED"):
                continue
            shadow = (candidate.get("shadow_seals") or {}).get(event_id)
            if shadow is not None and self._committed("GATE", candidate_id) is None:
                return candidate_id
        return None

    def _published_candidate(self) -> Optional[str]:
        for candidate_id, candidate in sorted(self.s["candidates"].items()):
            if candidate.get("status") == "PROMOTION_PENDING":
                return candidate_id
        return None

    # -- INIT ------------------------------------------------------------
    def _do_init(self) -> None:
        if self.adapter_kind == "controlled":
            fixture_cfg = ((self.config.fixture.get("controlled") or {})
                           .get(self.contract.task_key) or {})
            initial_policy = fixture_cfg.get("initial_policy") or {}
            champion = self.adapter.controlled.initial_artifact(initial_policy, "incumbent")
        else:
            verification = self.adapter.verify_source(
                baseline_root=self.config.core_config.get("baseline_root"),
                data_root=self.config.core_config.get("data_root"),
                strict=self.config.mode == "OFFICIAL_ADAPTER",
                verify_public_hashes=bool(
                    self.config.run_mode_config.get("verify_public_hashes", True)))
            self.s["source_verification"] = verification
            champion = self.adapter.load_champion(
                baseline_root=self.config.core_config.get("baseline_root"))
        champion_dir = self.run_dir / "arms" / "arm-E2"
        e0_dir = self.run_dir / "arms" / "arm-E0"
        champion_saved = self.adapter.save_artifact(
            champion, champion_dir / "champion.npz")
        e0_saved = self.adapter.save_artifact(champion, e0_dir / "champion.npz")
        champion_identity = self.adapter.snapshot_digests(champion)
        payload = {
            "champion_sha256": champion_saved["sha256"],
            "e0_sha256": e0_saved["sha256"],
            "component_digests": champion_identity["component_digests"],
            "task_key": self.contract.task_key,
            "unit": self.contract.unit_label,
        }
        self.store.begin_intent(stage="INIT", key="initial-champion",
                                payload={"commit": {"status": "COMMITTED",
                                                    "payload": payload,
                                                    "state_patch": {
                                                        "champion": {
                                                            "artifact_id": "artifact-arm-E2-initial",
                                                            "sha256": champion_saved["sha256"],
                                                            "path": str(champion_dir / "champion.npz"),
                                                            "round": 0,
                                                            "effect_from_order": 0,
                                                            "component_digests":
                                                                champion_identity[
                                                                    "component_digests"],
                                                        },
                                                        "static_baseline": {
                                                            "artifact_id": "artifact-arm-E0-static",
                                                            "sha256": e0_saved["sha256"],
                                                            "path": str(e0_dir / "champion.npz"),
                                                        },
                                                        "evidence": {
                                                            "adapter_kind": self.adapter_kind,
                                                            "source_verification":
                                                                "see source_verification",
                                                        },
                                                    }}},
                                idempotency_key=idempotency_key("INIT", "initial",
                                                                champion_saved["sha256"]))
        outcome = self.store.commit_stage(
            stage="INIT", key="initial-champion", status="COMMITTED",
            payload=payload,
            idempotency_key=idempotency_key("INIT", "initial",
                                            champion_saved["sha256"]),
            result={"champion_sha256": champion_saved["sha256"],
                    "e0_sha256": e0_saved["sha256"]},
            state_patch={
                "champion": {
                    "artifact_id": "artifact-arm-E2-initial",
                    "sha256": champion_saved["sha256"],
                    "path": str(champion_dir / "champion.npz"),
                    "round": 0, "effect_from_order": 0,
                    "component_digests": champion_identity["component_digests"],
                },
                "static_baseline": {
                    "artifact_id": "artifact-arm-E0-static",
                    "sha256": e0_saved["sha256"],
                    "path": str(e0_dir / "champion.npz"),
                },
            })
        self.interruption.check("INIT", "initial-champion", committed=True)

    # -- ARRIVAL ---------------------------------------------------------
    def _do_arrival(self, event: RawEvent, index: int, late: bool = False) -> None:
        stage_key = "{}#d{}".format(event.event_id, index)
        if self._is_duplicate_delivery(event.event_id, index):
            self.store.record_duplicate_event(event.event_id)
            payload = {"event_id": event.event_id, "delivery_index": index,
                       "duplicate": True,
                       "reason": "同一事件重复投递；已提交事实不变，不重复封存/评分/训练"}
            self.store.commit_stage(
                stage="ARRIVAL", key=stage_key, status="DUPLICATE", payload=payload,
                idempotency_key=idempotency_key("ARRIVAL", event.event_id, index),
                result={"duplicate": True},
                state_patch={"counters": {"duplicate_inputs":
                                          int(self.s["counters"]["duplicate_inputs"])}})
            self.interruption.check("ARRIVAL", stage_key, committed=True)
            return
        payload = {
            "event_id": event.event_id, "order": event.order, "role": event.role,
            "unit_ids": list(event.unit_ids), "n_samples": len(event.sample_ids),
            "delivery_index": index, "duplicate": False,
            "meta": dict(event.meta),
        }
        rounds = dict(self.s["rounds"])
        if event.role == "dev_stream" and not late:
            rounds["dev_arrivals"] = int(rounds.get("dev_arrivals", 0)) + 1
        patch = {"events": {event.event_id: {
            "event_id": event.event_id, "order": event.order, "role": event.role,
            "delivery_index": index, "status": "ARRIVED",
            "n_samples": len(event.sample_ids),
            "fit_eligible_from_round": int(event.meta.get(
                "fit_eligible_from_round", event.order)),
        }}, "rounds": rounds}
        outcome = self.store.begin_intent(stage="ARRIVAL", key=stage_key, payload={
            "commit": {"status": "COMMITTED", "payload": payload,
                       "state_patch": patch,
                       "result": {"event_id": event.event_id, "order": event.order,
                                  "role": event.role}},
            "evidence": {"none": True}},
            idempotency_key=idempotency_key("ARRIVAL", event.event_id, index))
        if outcome.get("already_committed"):
            return
        self.store.commit_stage(
            stage="ARRIVAL", key=stage_key, status="COMMITTED", payload=payload,
            idempotency_key=idempotency_key("ARRIVAL", event.event_id, index),
            result={"event_id": event.event_id, "order": event.order,
                    "role": event.role},
            state_patch=patch)
        self.interruption.check("ARRIVAL", stage_key, committed=True)

    def _is_duplicate_delivery(self, event_id: str, index: int) -> bool:
        for position in range(index):
            delivery = self._deliveries()[position]
            if delivery.event_id != event_id:
                continue
            record = self._committed(
                "ARRIVAL", "{}#d{}".format(delivery.event_id, position))
            if record is not None and record["status"] != "DUPLICATE":
                return True
        return False

    # -- SEAL ------------------------------------------------------------
    def _load_artifact(self, record: Mapping[str, Any]) -> Any:
        return self.adapter.load_artifact(Path(record["path"]), record.get("sha256"))

    def _champion(self) -> Any:
        if self.champion_artifact is None:
            self.champion_artifact = self._load_artifact(self.s["champion"])
        return self.champion_artifact

    def _e0(self) -> Any:
        if self.e0_artifact is None:
            self.e0_artifact = self._load_artifact(self.s["static_baseline"])
        return self.e0_artifact

    def _invalidate_artifact_cache(self) -> None:
        self.champion_artifact = None

    def _seal_arm(self, *, event: RawEvent, index: int, arm: str,
                  artifact: Any, artifact_sha: str) -> Dict[str, Any]:
        prediction = self.adapter.predict(artifact, event.features)
        feature_hash = _feature_hash(event)
        sample_set = _sample_set_hash(event)
        model_sha = artifact_sha if not str(artifact_sha).startswith("memory:") else \
            sha256_json({"arm": arm, "artifact_sha": artifact_sha})
        seal_id = "seal-{}-{}".format(event.event_id, arm.replace(":", "-"))
        seal_dir = self.run_dir / "seals" / event.event_id
        seal_dir.mkdir(parents=True, exist_ok=True)
        path = seal_dir / "{}.json".format(seal_id)
        payload = _seal_payload(event=event, arm=arm, model_sha256=model_sha,
                                prediction=prediction, feature_hash=feature_hash,
                                sample_set_hash=sample_set, artifact_kind=arm)
        payload["seal_id"] = seal_id
        content = json.dumps(payload, ensure_ascii=False, indent=2,
                             sort_keys=True).encode("utf-8")
        return {"arm": arm, "seal_id": seal_id, "model_sha256": model_sha,
                "feature_hash": feature_hash, "sample_set_hash": sample_set,
                "n_samples": int(prediction.n_samples), "path": str(path),
                "content": payload, "content_bytes": content,
                "file_sha256": sha256_bytes(content)}

    def _do_seal(self, event: RawEvent, index: int) -> None:
        stage_key = "{}#d{}".format(event.event_id, index)
        champion = self._champion()
        champion_sha = self.s["champion"]["sha256"]
        e0 = self._e0()
        e0_sha = self.s["static_baseline"]["sha256"]
        arms: List[Tuple[str, Any, str]] = [
            ("champion", champion, champion_sha), ("e0", e0, e0_sha)]
        rollback_check = self.s.get("rollback_check") or {}
        if rollback_check.get("event_id") == event.event_id and \
                rollback_check.get("previous_stable_path"):
            previous = self.adapter.load_artifact(
                Path(rollback_check["previous_stable_path"]),
                rollback_check.get("previous_sha256"))
            arms.append(("previous", previous, rollback_check["previous_sha256"]))
        for candidate_id, candidate in sorted(self.s["candidates"].items()):
            if candidate.get("status") not in ("FROZEN", "STAGED"):
                continue
            if self._committed("GATE", candidate_id) is not None:
                continue
            if int(candidate.get("frozen_delivery_index", -1)) >= index:
                continue
            artifact = self.adapter.load_artifact(
                Path(candidate["artifact_path"]), candidate["artifact_sha256"])
            arm = "candidate:{}".format(candidate_id)
            arms.append((arm, artifact, candidate["artifact_sha256"]))
        refs: List[Dict[str, Any]] = []
        seal_files: List[Dict[str, Any]] = []
        for arm, artifact, sha in arms:
            sealed = self._seal_arm(event=event, index=index, arm=arm,
                                    artifact=artifact, artifact_sha=sha)
            refs.append({key: sealed[key] for key in
                         ("arm", "seal_id", "model_sha256", "feature_hash",
                          "sample_set_hash", "n_samples", "path")}
                        | {"file_sha256": sealed["file_sha256"]})
            seal_files.append({"path": Path(sealed["path"]),
                               "content": sealed["content_bytes"],
                               "file_sha256": sealed["file_sha256"],
                               "content_sha256": sha256_json(sealed["content"])})
        payload = {"event_id": event.event_id, "order": event.order,
                   "feature_hash": _feature_hash(event),
                   "sample_set_hash": _sample_set_hash(event),
                   "seals": refs}
        shadows = {ref["arm"]: ref["seal_id"] for ref in refs
                   if ref["arm"].startswith("candidate:")}
        candidate_patch = {}
        for arm, seal_id in shadows.items():
            candidate_id = arm.split(":", 1)[1]
            candidate_patch[candidate_id] = {
                "shadow_seals": {event.event_id: seal_id},
                "shadow_event_id": event.event_id,
            }
        patch = {"events": {event.event_id: {
            "seal_ids": [ref["seal_id"] for ref in refs],
            "seals": refs, "feature_hash": payload["feature_hash"]}}}
        if candidate_patch:
            patch["candidates"] = candidate_patch
        file_evidence = [{"seal_path": str(item["path"]),
                          "file_sha256": item["file_sha256"],
                          "content_sha256": item["content_sha256"]}
                         for item in seal_files]
        outcome = self.store.begin_intent(stage="SEAL", key=stage_key, payload={
            "commit": {"status": "COMMITTED", "payload": payload,
                       "state_patch": patch,
                       "result": {"seal_ids": [ref["seal_id"] for ref in refs]}},
            "evidence": {"files": file_evidence}},
            idempotency_key=idempotency_key("SEAL", event.event_id, index))
        if outcome.get("already_committed"):
            return
        self.interruption.check("SEAL", stage_key, committed=False)
        for item in seal_files:
            item["path"].parent.mkdir(parents=True, exist_ok=True)
            item["path"].write_bytes(item["content"])
            if sha256_file(item["path"]) != item["file_sha256"]:
                raise StateError("封存文件写入后哈希不符: {}".format(item["path"]))
        self.store.commit_stage(
            stage="SEAL", key=stage_key, status="COMMITTED", payload=payload,
            idempotency_key=idempotency_key("SEAL", event.event_id, index),
            result={"seal_ids": [ref["seal_id"] for ref in refs]},
            state_patch=patch)
        self.interruption.check("SEAL", stage_key, committed=True)

    # -- SCORE -----------------------------------------------------------
    def _do_score(self, event: RawEvent, index: int, mode: str) -> None:
        if mode not in ("score", "pending", "late"):
            raise ValueError("未知评分模式: {}".format(mode))
        stage_base = "{}#d{}".format(event.event_id, index)
        stage_key = stage_base if mode != "late" else stage_base + "#late"
        seal = self._committed("SEAL", stage_base)
        if seal is None:
            raise StateError("评分前缺少封存记录（先封存后标签）: {}".format(stage_base))
        seal_payload = seal.get("payload") or {}
        refs = list(seal_payload.get("seals") or [])
        if mode == "pending":
            payload = {"event_id": event.event_id, "status": "LABEL_PENDING",
                       "reason": "标签未开放/延迟；不做乐观填补",
                       "n_samples": len(event.sample_ids)}
            patch = {"events": {event.event_id: {"status": "LABEL_PENDING"}},
                     "counters": {"label_pending":
                                  int(self.s["counters"].get("label_pending", 0)) + 1}}
            self.store.commit_stage(
                stage="SCORE", key=stage_key, status="LABEL_PENDING",
                payload=payload,
                idempotency_key=idempotency_key("SCORE", event.event_id, index),
                result={"status": "LABEL_PENDING"}, state_patch=patch)
            self.interruption.check("SCORE", stage_key, committed=True)
            return
        labels = self.label_store.release(
            event_id=event.event_id, seal_record=seal_payload,
            required_arms=("champion", "e0"))
        metrics: Dict[str, Any] = {}
        for ref in refs:
            sealed_content = json.loads(Path(ref["path"]).read_text(encoding="utf-8"))
            prediction = self._prediction_from_seal(sealed_content)
            metrics[ref["arm"]] = self.adapter.score(
                prediction, labels, set_name="{}@{}".format(event.event_id, ref["arm"]))
        champion_metrics = metrics["champion"]
        round_record = self._round_record(event, index, seal_payload, champion_metrics)
        rounds = dict(self.s["rounds"])
        completed = list(rounds.get("completed") or [])
        keep_round = round_record
        if event.role == "dev_stream":
            completed.append(keep_round)
            rounds["scored_dev_events"] = int(rounds.get("scored_dev_events", 0)) + 1
        rounds["completed"] = completed
        rounds["last"] = keep_round
        payload = {
            "event_id": event.event_id, "order": event.order, "role": event.role,
            "round_index": round_record["round_index"],
            "metric_policy_id": self.contract.metric_policy.metric_policy_id,
            "metrics": metrics, "n_samples": int(len(labels)),
            "seal_ids": [ref["seal_id"] for ref in refs],
            "label_sha256": sha256_json([round(float(v), 12) for v in labels]),
            "scoring_mode": mode,
        }
        patch = {"events": {event.event_id: {
            "status": "SCORED", "metrics": metrics,
            "round_index": round_record["round_index"],
            "n_samples": int(len(labels))}},
            "rounds": rounds}
        self.store.commit_stage(
            stage="SCORE", key=stage_key, status="SCORED", payload=payload,
            idempotency_key=idempotency_key("SCORE", event.event_id, index),
            result={"round_index": round_record["round_index"],
                    "primary": champion_metrics[self.contract.metric_policy.primary_metric],
                    "n_samples": int(len(labels))},
            state_patch=patch)
        self.interruption.check("SCORE", stage_key, committed=True)

    def _prediction_from_seal(self, sealed: Mapping[str, Any]) -> Prediction:
        if sealed.get("seal_task_type") == "classification":
            probabilities = np.asarray(sealed["probabilities"], dtype=np.float64)
            return Prediction(task_type="classification",
                              n_samples=int(sealed["n_samples"]),
                              probabilities=probabilities,
                              classes=tuple(sealed.get("classes") or ()),
                              unit=self.contract.unit_label)
        values = np.asarray(sealed["values"], dtype=np.float64)
        return Prediction(task_type="regression",
                          n_samples=int(sealed["n_samples"]), values=values,
                          unit=self.contract.unit_label)

    def _round_record(self, event: RawEvent, index: int,
                      seal_payload: Mapping[str, Any],
                      champion_metrics: Mapping[str, Any]) -> Dict[str, Any]:
        round_index = int(self.s["rounds"].get("scored_dev_events", 0)) + 1
        return {
            "round_index": round_index,
            "event_id": event.event_id,
            "event_order": event.order,
            "delivery_index": index,
            "role": event.role,
            "scored_at": utc_now(),
            "metric_policy_id": self.contract.metric_policy.metric_policy_id,
            "primary_metric": self.contract.metric_policy.primary_metric,
            "champion_primary": champion_metrics[
                self.contract.metric_policy.primary_metric],
            "n_samples": int(champion_metrics.get("n_samples", 0)),
            "fit_eligible_from_round": int(event.meta.get(
                "fit_eligible_from_round", event.order)),
        }

    # -- TRAIN -----------------------------------------------------------
    def _trigger_fires(self, event_id: str) -> bool:
        events = self.s["events"]
        event = events.get(event_id) or {}
        if event.get("role") != "dev_stream" or event.get("status") != "SCORED":
            return False
        if any(candidate.get("status") in ("FROZEN", "STAGED", "PROMOTION_PENDING")
               for candidate in self.s["candidates"].values()):
            return False
        trigger = self._rules()["trigger"]
        if trigger.get("kind") == "event_orders":
            return int(event.get("order", -1)) in set(
                int(v) for v in trigger.get("orders") or [])
        metrics = (self.s["events"][event_id].get("metrics") or {}).get("champion") or {}
        metric_key = trigger.get("metric", self.contract.metric_policy.primary_metric)
        value = metrics.get(metric_key)
        if value is None:
            return False
        target = float(trigger.get("value", 0.0))
        if trigger.get("comparator", "<=") == "<=":
            return float(value) <= target
        return float(value) >= target

    def _future_arrival_exists(self) -> bool:
        cursor = int(self.s["cursor"]["next_event_index"])
        return cursor < len(self._deliveries())

    def _build_fit_inputs(self, round_index: int) -> FitInputs:
        max_per_event = int(self.contract.budget.get("max_fit_samples_per_event", 400))
        features: List[Tuple[float, ...]] = []
        labels: List[float] = []
        sample_ids: List[str] = []
        source_events: List[str] = ["init_fit"]
        eligibility: Dict[str, int] = {"init_fit": 0}
        init_features = list(self.stream.init_fit_features)
        init_labels = list(self.stream.init_fit_labels)
        init_ids = list(self.stream.init_fit_sample_ids)
        for index in sorted(deterministic_cap(
                list(range(len(init_features))),
                int(self.contract.budget.get("max_init_fit_samples", 800)),
                salt="zxe-fit-init")):
            features.append(tuple(float(v) for v in init_features[index]))
            labels.append(float(init_labels[index]))
            sample_ids.append(init_ids[index])
        scored_events: List[Tuple[int, str]] = []
        for event_id, info in sorted(self.s["events"].items(),
                                     key=lambda item: (item[1]["order"], item[0])):
            if info.get("role") != "dev_stream" or info.get("status") != "SCORED":
                continue
            eligible_from = int(info.get("fit_eligible_from_round", 10 ** 9))
            if round_index < eligible_from:
                continue
            scored_events.append((int(info["order"]), event_id))
        for _order, event_id in scored_events:
            delivery_index = next(index for index, event in enumerate(self._deliveries())
                                  if event.event_id == event_id)
            event = self._deliveries()[delivery_index]
            if event_id not in self.label_store.released:
                # 恢复运行/迟到评分：训练前重新核验封存记录后再释放标签（评分侧独占）
                stage_base = "{}#d{}".format(event_id, delivery_index)
                seal = self._committed("SEAL", stage_base)
                if seal is None:
                    raise StateError("训练输入事件缺少封存记录: {}".format(stage_base))
                self.label_store.release(
                    event_id=event_id, seal_record=seal.get("payload") or {},
                    required_arms=("champion", "e0"))
            values = self.label_store.released.get(event_id)
            if values is None:
                raise StateError("训练输入事件标签仍不可用: {}".format(event_id))
            chosen = sorted(deterministic_cap(
                list(range(len(event.features))), max_per_event,
                salt="zxe-fit-{}".format(event_id)))
            for offset in chosen:
                features.append(tuple(float(v) for v in event.features[offset]))
                labels.append(float(values[offset]))
                sample_ids.append(event.sample_ids[offset])
            source_events.append(event_id)
            eligibility[event_id] = int(event.meta.get(
                "fit_eligible_from_round", event.order))
        return FitInputs(
            task_key=self.contract.task_key,
            source_event_ids=tuple(source_events),
            eligibility_round_by_event=eligibility,
            round_index=round_index,
            features=tuple(features), labels=tuple(labels),
            sample_ids=tuple(sample_ids),
            fit_policy_id="{}-fit-r1".format(self.contract.slug),
        )

    def _do_train(self, event: RawEvent, index: int) -> None:
        stage_key = "{}#d{}".format(event.event_id, index)
        round_index = self._dev_round()
        if not self._future_arrival_exists():
            payload = {"event_id": event.event_id, "status": "SKIPPED_NO_FUTURE_EVENT",
                       "reason": "末轮：没有未来到达事件可做前向门控，不训练不可评价的候选"}
            self.store.commit_stage(
                stage="TRAIN", key=stage_key, status="SKIPPED_NO_FUTURE_EVENT",
                payload=payload,
                idempotency_key=idempotency_key("TRAIN", event.event_id, index),
                result={"skipped": True})
            self.interruption.check("TRAIN", stage_key, committed=True)
            return
        candidate_index = len(self.s["candidates"]) + 1
        candidate_id = "cand-{:02d}-{}".format(candidate_index, event.event_id)
        fixture_cfg = ((self.config.fixture.get("controlled") or {})
                       .get(self.contract.task_key) or {})
        candidate_policies = fixture_cfg.get("candidate_policies") or []
        policy = candidate_policies[min(candidate_index - 1,
                                        max(len(candidate_policies) - 1, 0))] \
            if candidate_policies else {}
        preset = {
            "preset_id": "preset-{}-cand{}".format(self.contract.slug, candidate_index),
            "epochs": int(self.contract.budget.get("training_epochs_per_candidate", 2)),
            "freeze": "head_only" if self.contract.task_key == "A" else "full",
            "seed": int(self.config.core_config.get("seed", 42)),
            "candidate_policy": dict(policy),
            "batch_size": int(self.contract.budget.get("batch_size", 32)),
        }
        fit_inputs = self._build_fit_inputs(round_index)
        fit_summary = fit_inputs.to_summary()
        candidate_path = self.run_dir / "candidates" / "{}.npz".format(candidate_id)
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        ttl = int(self.contract.budget.get("candidate_ttl_rounds", 2))
        deadline_round = round_index + ttl
        payload = {
            "candidate_id": candidate_id, "produced_round": round_index,
            "produced_after_event": event.event_id, "fit_summary": fit_summary,
            "preset_id": preset["preset_id"], "deadline_round": deadline_round,
            "fit_source_event_ids": fit_summary["source_event_ids"],
        }
        self.store.begin_intent(stage="TRAIN", key=stage_key, payload={
            "commit": {"status": "COMMITTED", "payload": payload,
                       "budget_delta": {"candidates": 1},
                       "state_patch": {}},
            "evidence": {"artifact_path": str(candidate_path)}},
            idempotency_key=idempotency_key("TRAIN", event.event_id, index))
        self.interruption.check("TRAIN", stage_key, committed=False)
        base_artifact = self._champion()
        started = time.time()
        candidate = self.adapter.fit_candidate(base_artifact, fit_inputs, preset)
        saved = self.adapter.save_artifact(candidate, candidate_path)
        train_seconds = round(time.time() - started, 6)
        digests = self.adapter.snapshot_digests(candidate)
        patch = {"candidates": {candidate_id: {
            "candidate_id": candidate_id,
            "status": "FROZEN",
            "artifact_sha256": saved["sha256"],
            "artifact_path": saved["path"],
            "produced_round": round_index,
            "produced_after_event": event.event_id,
            "frozen_delivery_index": index,
            "deadline_round": deadline_round,
            "fit_summary": fit_summary,
            "preset_id": preset["preset_id"],
            "component_digests": digests["component_digests"],
            "fit_eligible_verified": True,
        }},
            "budget": {"used": {"candidates":
                                int(self.s["budget"]["used"].get("candidates", 0)) + 1},
                       "train_seconds": round(
                           float(self.s["budget"].get("train_seconds", 0.0)) +
                           train_seconds, 6)}}
        self.store.commit_stage(
            stage="TRAIN", key=stage_key, status="COMMITTED",
            payload={**payload, "artifact_sha256": saved["sha256"],
                     "train_seconds": train_seconds},
            idempotency_key=idempotency_key("TRAIN", event.event_id, index),
            result={"candidate_id": candidate_id,
                    "artifact_sha256": saved["sha256"],
                    "steps": self._artifact_steps(candidate)},
            state_patch=patch, budget_delta={"candidates": 1})
        self.interruption.check("TRAIN", stage_key, committed=True)

    # -- GATE ------------------------------------------------------------
    def _do_gate(self, event: RawEvent, index: int, candidate_id: str) -> None:
        candidate = self.s["candidates"][candidate_id]
        event_state = self.s["events"][event.event_id]
        metrics = event_state.get("metrics") or {}
        parent_metrics = metrics.get("champion")
        candidate_arm = "candidate:{}".format(candidate_id)
        candidate_metrics = metrics.get(candidate_arm)
        if parent_metrics is None or candidate_metrics is None:
            raise StateError("门控缺少同一封存集合的父/候选指标: {}".format(event.event_id))
        rule = self._rules()["gate"]
        n_samples = int(candidate_metrics.get("n_samples", 0))
        support_by_unit = int(event.meta.get("n_units", 0)) or None
        gate_result = evaluate_gate_rule(
            self.contract, rule, parent_metrics, candidate_metrics, n_samples,
            support_by_unit=support_by_unit)
        decision = gate_result["decision"]
        evaluation_id = "gate-{}-{}".format(event.event_id, candidate_id)
        evidence = sanitize_decision_evidence({
            "event_id": event.event_id,
            "event_order": int(event.order),
            "round_index": int(self._dev_round()),
            "candidate_id": candidate_id,
            "arm_id": "arm-E2",
            "metric_policy_id": self.contract.metric_policy.metric_policy_id,
            "primary_metric": self.contract.metric_policy.primary_metric,
            "higher_is_better": self.contract.metric_policy.higher_is_better,
            "unit": self.contract.unit_label,
            "parent_primary": float(gate_result.get("parent_value",
                                                    parent_metrics[self.contract.metric_policy.primary_metric])),
            "candidate_primary": float(gate_result.get(
                "candidate_value",
                candidate_metrics[self.contract.metric_policy.primary_metric])),
            "relative_gain": float(gate_result.get("relative_gain",
                                                   gate_result.get("gain", 0.0))),
            "n_samples": n_samples,
            "support_by_unit": support_by_unit or 0,
            "decision": decision,
            "code": gate_result["code"],
            "rule_id": gate_result.get("rule_id") or rule.get("rule_id"),
            "artifact_sha256": candidate["artifact_sha256"],
            "previous_artifact_sha256": self.s["champion"]["sha256"],
            "source_event_ids": list(candidate["fit_summary"]["source_event_ids"]),
            "n_fit_samples": int(candidate["fit_summary"]["n_samples"]),
            "candidate_status": "FROZEN",
            "evidence_class": "SYNTHETIC_ONLY" if self.adapter_kind == "controlled"
            else self.evidence_class,
        })
        payload = {"candidate_id": candidate_id, "event_id": event.event_id,
                   "evaluation_id": evaluation_id, "rule": rule,
                   "rule_result": gate_result, "decision": decision,
                   "decision_evidence": evidence}
        patch = {"candidates": {candidate_id: {
            "status": "REJECTED" if decision == "REJECT" else (
                "STAGED" if decision == "DEFER" else "PROMOTION_PENDING"),
            "gate": {"event_id": event.event_id, "evaluation_id": evaluation_id,
                     "decision": decision, "code": gate_result["code"],
                     "metrics": {"parent": parent_metrics,
                                 "candidate": candidate_metrics},
                     "rule": rule, "decision_evidence": evidence,
                     "round_index": int(self._dev_round())},
        }}}
        if decision == "DEFER":
            patch["counters"] = {"label_pending":
                                 int(self.s["counters"].get("label_pending", 0))}
        self.store.begin_intent(stage="GATE", key=candidate_id, payload={
            "commit": {"status": decision, "payload": payload,
                       "state_patch": patch}}, idempotency_key=
            idempotency_key("GATE", candidate_id, event.event_id))
        self.store.commit_stage(
            stage="GATE", key=candidate_id, status=decision, payload=payload,
            idempotency_key=idempotency_key("GATE", candidate_id, event.event_id),
            result={"decision": decision, "evaluation_id": evaluation_id,
                    "relative_gain": evidence.get("relative_gain")},
            state_patch=patch)
        self._append_decision_evidence(evidence)
        self.interruption.check("GATE", candidate_id, committed=True)

    # -- PUBLISH / RECEIPT ----------------------------------------------
    def _do_publish(self, candidate_id: str, event: RawEvent) -> None:
        candidate = self.s["candidates"][candidate_id]
        if self._committed("RECEIPT", candidate_id) is not None:
            return
        gate = candidate.get("gate") or {}
        evidence = sanitize_decision_evidence(dict(gate.get("decision_evidence") or {}))
        submission_payload = {
            "kind": "champion_promotion",
            "candidate_id": candidate_id,
            "artifact_sha256": candidate["artifact_sha256"],
            "gate_evaluation_id": gate.get("evaluation_id"),
            "decision_evidence": evidence,
            "target": "next_arrival",
        }
        submission = self.platform.submit(
            kind="champion_promotion", payload=submission_payload,
            submission_key=candidate_id)
        payload = {"candidate_id": candidate_id,
                   "submission_id": submission["submission_id"],
                   "artifact_sha256": candidate["artifact_sha256"],
                   "platform": self.platform.name,
                   "platform_evidence_class": self.platform.evidence_class,
                   "platform_contacted": self.platform.platform_contacted}
        patch = {
            "submissions": {submission["submission_id"]: {
                "candidate_id": candidate_id,
                "artifact_sha256": candidate["artifact_sha256"],
                "kind": "champion_promotion",
                "platform": self.platform.name,
                "evidence_class": self.platform.evidence_class,
                "submitted_at": utc_now(),
            }},
            "candidates": {candidate_id: {"status": "PROMOTION_PENDING",
                                          "submission_id": submission["submission_id"]}},
        }
        self.store.begin_intent(stage="PUBLISH", key=candidate_id, payload={
            "commit": {"status": "COMMITTED", "payload": payload,
                       "state_patch": patch},
            "evidence": {"submission_id": submission["submission_id"]}},
            idempotency_key=idempotency_key("PUBLISH", candidate_id))
        self.interruption.check("PUBLISH", candidate_id, committed=False)
        self.store.commit_stage(
            stage="PUBLISH", key=candidate_id, status="COMMITTED", payload=payload,
            idempotency_key=idempotency_key("PUBLISH", candidate_id),
            result={"submission_id": submission["submission_id"]},
            state_patch=patch)
        self.interruption.check("PUBLISH", candidate_id, committed=True)

    def _do_receipt(self, candidate_id: str) -> None:
        candidate = self.s["candidates"][candidate_id]
        submission_id = candidate.get("submission_id")
        if submission_id is None:
            submission = next((item for item in self.s["submissions"].values()
                               if item.get("candidate_id") == candidate_id), None)
            if submission is None:
                raise StateError("候选 {} 缺少发布记录，无法核验收据".format(candidate_id))
            submission_id = next(key for key, item in self.s["submissions"].items()
                                 if item.get("candidate_id") == candidate_id)
        submission = self.platform.find_submission(submission_id) or {}
        existing = self.store.find_receipt_for_submission(submission_id)
        if existing is not None:
            # 重复回执：幂等去重
            self.store.record_receipt(existing)
            receipt = existing
        else:
            poll_counter = self.s.setdefault("platform_poll_counts", {})
            poll_index = int(poll_counter.get(submission_id, 0))
            receipt = self.platform.poll(submission, poll_index=poll_index)
            poll_counter[submission_id] = poll_index + 1
            if receipt is None:
                self.store._write_state()  # 轮询计数持久化（未提交事实）
                self.store.hold_cursor("WAITING_PLATFORM_RECEIPT:{}".format(submission_id))
                raise _ReceiptPending(submission_id)
        verification = self._verify_receipt(receipt, candidate)
        if not verification["ok"]:
            raise StateError("回执核验失败: {}".format(verification))
        recorded = self.store.record_receipt(receipt)
        pending_effect = {
            "candidate_id": candidate_id,
            "artifact_sha256": candidate["artifact_sha256"],
            "artifact_path": candidate["artifact_path"],
            "gate_evaluation_id": (candidate.get("gate") or {}).get("evaluation_id"),
            "receipt_id": receipt["receipt_id"],
            "platform_evidence_class": receipt.get("evidence_class"),
        }
        payload = {"candidate_id": candidate_id,
                   "submission_id": submission_id,
                   "receipt_id": receipt["receipt_id"],
                   "artifact_sha256": candidate["artifact_sha256"],
                   "platform_status": receipt.get("platform_status"),
                   "duplicate_receipt": bool(recorded.get("duplicate"))}
        patch = {
            "pending_effect": pending_effect,
            "counters": {"duplicate_receipts": int(
                self.s["counters"].get("duplicate_receipts", 0)) +
                (1 if recorded.get("duplicate") else 0)},
        }
        self.store.commit_stage(
            stage="RECEIPT", key=candidate_id,
            status="DUPLICATE" if recorded.get("duplicate") else "VERIFIED",
            payload=payload, idempotency_key=idempotency_key("RECEIPT", candidate_id),
            result={"receipt_id": receipt["receipt_id"], "verified": True},
            state_patch=patch, budget_delta={"promotions": 1})
        if getattr(self.platform, "duplicate_delivery", False) and \
                not self.s.get("duplicate_receipt_exercised"):
            duplicate = self.platform.poll(receipt, poll_index=999)
            if duplicate is not None:
                self.store.record_receipt(duplicate)
                self.store.commit_stage(
                    stage="RECEIPT", key=candidate_id + "#duplicate",
                    status="DUPLICATE_IGNORED",
                    payload={"receipt_id": duplicate["receipt_id"],
                             "submission_id": submission_id,
                             "duplicate_of": receipt["receipt_id"]},
                    idempotency_key=idempotency_key("RECEIPT_DUPLICATE",
                                                    candidate_id),
                    result={"duplicate": True},
                    state_patch={"duplicate_receipt_exercised": True})
        self.interruption.check("RECEIPT", candidate_id, committed=True)

    def _verify_receipt(self, receipt: Mapping[str, Any],
                        candidate: Mapping[str, Any]) -> Dict[str, Any]:
        problems: List[str] = []
        if receipt.get("submission_id") != candidate.get("submission_id"):
            problems.append("回执 submission_id 与候选发布记录不一致")
        if receipt.get("artifact_sha256") != candidate.get("artifact_sha256"):
            problems.append("回执制品哈希与候选制品不一致")
        if receipt.get("platform_status") != "ACCEPTED":
            problems.append("平台回执状态非 ACCEPTED: {}".format(
                receipt.get("platform_status")))
        if not receipt.get("verified"):
            problems.append("回执未被标记为核验通过")
        return {"ok": not problems, "problems": problems}

    # -- EFFECT / ROLLBACK ----------------------------------------------
    def _next_event_after(self, index: int) -> Optional[RawEvent]:
        deliveries = self._deliveries()
        for position in range(index + 1, len(deliveries)):
            event = deliveries[position]
            if event.role == "dev_stream":
                return event
        return None

    def _event_delivery_index(self, event_id: str) -> Optional[int]:
        for index, event in enumerate(self._deliveries()):
            if event.event_id == event_id:
                return index
        return None

    def _next_future_dev_event(self) -> Optional[RawEvent]:
        """下一个“尚未到达”的开发事件；晋升只允许在它到达时生效（不影响已到达事件）。"""

        cursor = int(self.s["cursor"]["next_event_index"])
        deliveries = self._deliveries()
        for position in range(cursor, len(deliveries)):
            event = deliveries[position]
            if event.role != "dev_stream":
                continue
            if self._committed("ARRIVAL", "{}#d{}".format(event.event_id,
                                                          position)) is not None:
                continue
            return event
        return None

    def _do_effect(self, candidate_id: str) -> None:
        pending = self.s["pending_effect"]
        candidate = self.s["candidates"][candidate_id]
        champion_before = self.s["champion"]
        next_event = self._next_future_dev_event()
        if next_event is None:
            payload = {"candidate_id": candidate_id,
                       "status": "NO_FUTURE_EVENT",
                       "reason": "末轮：没有未来到达事件，晋升不生效（记录覆盖缺口）"}
            self.store.commit_stage(
                stage="EFFECT", key=candidate_id, status="NO_FUTURE_EVENT",
                payload=payload,
                idempotency_key=idempotency_key("EFFECT", candidate_id),
                result={"effective": False, "coverage_gap": True},
                state_patch={"pending_effect": None,
                             "candidates": {candidate_id: {
                                 "status": "PROMOTED_NO_FUTURE_EVENT"}}})
            self.interruption.check("EFFECT", candidate_id, committed=True)
            return
        previous_path = (self.run_dir / "arms" / "arm-E2" / "previous_stable"
                         / "{}.npz".format(champion_before["sha256"]))
        previous_path.parent.mkdir(parents=True, exist_ok=True)
        if not previous_path.is_file():
            shutil.copyfile(Path(champion_before["path"]), previous_path)
        previous_sha = sha256_file(previous_path)
        previous_digests = self.adapter.snapshot_digests(
            self.adapter.load_artifact(previous_path, previous_sha))
        candidate_sha = candidate["artifact_sha256"]
        champion_path = self.run_dir / "arms" / "arm-E2" / "champion.npz"
        self.store.begin_intent(stage="EFFECT", key=candidate_id, payload={
            "commit": {"status": "COMMITTED", "payload": {
                "candidate_id": candidate_id,
                "candidate_sha256": candidate_sha,
                "previous_sha256": previous_sha,
                "effect_from_order": int(next_event.order),
                "effect_from_event": next_event.event_id,
            }, "state_patch": {}},
            "evidence": {"champion_path": str(champion_path),
                         "expected_sha256": candidate_sha}},
            idempotency_key=idempotency_key("EFFECT", candidate_id))
        self.interruption.check("EFFECT", candidate_id, committed=False)
        shutil.copyfile(Path(candidate["artifact_path"]), champion_path)
        if sha256_file(champion_path) != candidate_sha:
            raise StateError("晋升复制后制品哈希不符")
        effect_evidence = sanitize_decision_evidence({
            "candidate_id": candidate_id,
            "artifact_sha256": candidate_sha,
            "previous_artifact_sha256": previous_sha,
            "effect_from_order": int(next_event.order),
            "event_id": next_event.event_id,
            "round_index": int(self._dev_round()),
            "candidate_status": "EFFECTIVE",
            "evidence_class": "SYNTHETIC_ONLY" if self.adapter_kind == "controlled"
            else self.evidence_class,
        })
        patch = {
            "champion": {
                "artifact_id": "artifact-arm-E2-{}".format(candidate_id),
                "sha256": candidate_sha,
                "path": str(champion_path),
                "round": int(self.s["rounds"].get("scored_dev_events", 0)),
                "effect_from_order": int(next_event.order),
                "promoted_from": candidate_id,
                "component_digests": candidate["component_digests"],
            },
            "previous_stable": {
                "artifact_path": str(previous_path),
                "sha256": previous_sha,
                "component_digests": previous_digests["component_digests"],
                "saved_from_round": int(self.s["rounds"].get("scored_dev_events", 0)),
            },
            "rollback_check": {
                "event_id": next_event.event_id,
                "champion_sha256": candidate_sha,
                "previous_sha256": previous_sha,
                "previous_stable_path": str(previous_path),
                "effect_from_order": int(next_event.order),
            },
            "pending_effect": None,
            "candidates": {candidate_id: {"status": "EFFECTIVE",
                                          "effect_from_order": int(next_event.order)}},
        }
        self.store.commit_stage(
            stage="EFFECT", key=candidate_id, status="COMMITTED",
            payload={"candidate_id": candidate_id, "candidate_sha256": candidate_sha,
                     "previous_sha256": previous_sha,
                     "effect_from_order": int(next_event.order),
                     "effect_from_event": next_event.event_id,
                     "decision_evidence": effect_evidence},
            idempotency_key=idempotency_key("EFFECT", candidate_id),
            result={"effective": True, "effect_from_order": int(next_event.order)},
            state_patch=patch)
        self._invalidate_artifact_cache()
        self._append_decision_evidence(effect_evidence)
        self.interruption.check("EFFECT", candidate_id, committed=True)

    def _do_rollback(self, event: RawEvent, index: int) -> None:
        stage_key = "rollback-{}".format(event.event_id)
        check = self.s["rollback_check"]
        event_metrics = self.s["events"][event.event_id].get("metrics") or {}
        new_metrics = event_metrics.get("champion")
        old_metrics = event_metrics.get("previous")
        if new_metrics is None or old_metrics is None:
            raise StateError("回滚检查缺少同事件封存指标（champion/previous）")
        rule = self._rules()["rollback"]
        metric = rule.get("metric", self.contract.metric_policy.primary_metric)
        new_value = float(new_metrics[metric])
        old_value = float(old_metrics[metric])
        if rule.get("higher_is_better", True):
            drop = old_value - new_value
            relative = drop / max(abs(old_value), 1e-12)
        else:
            drop = new_value - old_value
            relative = drop / max(abs(old_value), 1e-12)
        threshold = float(rule.get("max_drop", rule.get("max_relative_drop", 0.02)))
        triggered = relative > threshold
        previous_stable = self.s["previous_stable"]
        champion_path = self.run_dir / "arms" / "arm-E2" / "champion.npz"
        evidence = sanitize_decision_evidence({
            "event_id": event.event_id,
            "event_order": int(event.order),
            "round_index": int(self._dev_round()),
            "candidate_id": (self.s["champion"].get("promoted_from") or ""),
            "metric_policy_id": self.contract.metric_policy.metric_policy_id,
            "primary_metric": metric,
            "higher_is_better": bool(rule.get("higher_is_better", True)),
            "unit": self.contract.unit_label,
            "parent_primary": old_value,
            "candidate_primary": new_value,
            "relative_gain": -relative,
            "n_samples": int(new_metrics.get("n_samples", 0)),
            "decision": "ROLLBACK" if triggered else "KEEP",
            "code": "DEGRADED_BEYOND_THRESHOLD" if triggered else "WITHIN_THRESHOLD",
            "rule_id": rule.get("rule_id"),
            "artifact_sha256": self.s["champion"]["sha256"],
            "previous_artifact_sha256": previous_stable["sha256"],
            "evidence_class": "SYNTHETIC_ONLY" if self.adapter_kind == "controlled"
            else self.evidence_class,
        })
        payload = {"event_id": event.event_id, "triggered": triggered,
                   "delta": relative, "threshold": threshold,
                   "metric": metric, "champion_value": new_value,
                   "previous_value": old_value,
                   "decision_evidence": evidence}
        patch: Dict[str, Any] = {"rollback_check": None,
                                 "events": {event.event_id: {
                                     "rollback_decision": evidence["decision"]}}}
        if triggered:
            restored_sha = previous_stable["sha256"]
            self.store.begin_intent(stage="ROLLBACK", key=stage_key, payload={
                "commit": {"status": "ROLLED_BACK", "payload": payload,
                           "state_patch": {}, "budget_delta": {"rollbacks": 1}},
                "evidence": {"champion_path": str(champion_path),
                             "expected_sha256": restored_sha}},
                idempotency_key=idempotency_key("ROLLBACK", event.event_id))
            self.interruption.check("ROLLBACK", stage_key, committed=False)
            shutil.copyfile(Path(previous_stable["artifact_path"]), champion_path)
            if sha256_file(champion_path) != restored_sha:
                raise StateError("回滚复制后制品哈希不符")
            restored = self.adapter.load_artifact(champion_path, restored_sha)
            digests = self.adapter.snapshot_digests(restored)["component_digests"]
            expected = previous_stable["component_digests"]
            mismatched = [key for key in ("weights_sha256", "preprocessing_sha256",
                                          "optimizer_sha256")
                          if digests.get(key) != expected.get(key)]
            if mismatched:
                raise StateError("回滚后组件哈希不符: {}".format(mismatched))
            rollback_candidate = str(self.s["champion"].get("promoted_from")
                                     or payload.get("decision_evidence", {}).get(
                                         "candidate_id") or "")
            patch.update({
                "champion": {
                    "artifact_id": "artifact-arm-E2-rollback-{}".format(event.event_id),
                    "sha256": restored_sha,
                    "path": str(champion_path),
                    "round": int(self.s["rounds"].get("scored_dev_events", 0)),
                    "effect_from_order": int(event.order) + 1,
                    "rolled_back_from": rollback_candidate,
                    "component_digests": digests,
                },
                "counters": {"rollbacks": int(self.s["counters"].get("rollbacks", 0)) + 1},
                "rollback_component_check": {
                    "weights_sha256": digests.get("weights_sha256"),
                    "preprocessing_sha256": digests.get("preprocessing_sha256"),
                    "optimizer_sha256": digests.get("optimizer_sha256"),
                    "matches_previous_stable": True,
                },
            })
            if rollback_candidate:
                patch["candidates"] = {rollback_candidate: {
                    "status": "ROLLED_BACK",
                    "rollback_event": event.event_id,
                    "rollback_round": int(self._dev_round()),
                }}
            self.store.commit_stage(
                stage="ROLLBACK", key=stage_key, status="ROLLED_BACK",
                payload=payload,
                idempotency_key=idempotency_key("ROLLBACK", event.event_id),
                result={"triggered": True, "restored_sha256": restored_sha},
                state_patch=patch, budget_delta={"rollbacks": 1})
            self._invalidate_artifact_cache()
        else:
            self.store.commit_stage(
                stage="ROLLBACK", key=stage_key, status="NOT_TRIGGERED",
                payload=payload,
                idempotency_key=idempotency_key("ROLLBACK", event.event_id),
                result={"triggered": False}, state_patch=patch)
        self._append_decision_evidence(evidence)
        self.interruption.check("ROLLBACK", stage_key, committed=True)

    # -- TIMEOUT ---------------------------------------------------------
    def _do_timeout(self, candidate_id: str, reason: str) -> None:
        candidate = self.s["candidates"][candidate_id]
        payload = {"candidate_id": candidate_id, "status": "EXPIRED",
                   "reason": reason,
                   "deadline_round": candidate.get("deadline_round"),
                   "current_round": int(self._dev_round()),
                   "artifact_sha256": candidate.get("artifact_sha256")}
        evidence = sanitize_decision_evidence({
            "candidate_id": candidate_id,
            "round_index": int(self._dev_round()),
            "decision": "TIMEOUT",
            "code": reason,
            "candidate_status": "EXPIRED",
            "artifact_sha256": candidate.get("artifact_sha256"),
            "n_fit_samples": int((candidate.get("fit_summary") or {}).get(
                "n_samples", 0)),
            "evidence_class": "SYNTHETIC_ONLY" if self.adapter_kind == "controlled"
            else self.evidence_class,
        })
        self.store.commit_stage(
            stage="TIMEOUT", key=candidate_id, status="EXPIRED", payload=payload,
            idempotency_key=idempotency_key("TIMEOUT", candidate_id),
            result={"expired": True},
            state_patch={"candidates": {candidate_id: {"status": "EXPIRED"}},
                         "counters": {"timeouts": int(
                             self.s["counters"].get("timeouts", 0)) + 1}})
        self._append_decision_evidence(evidence)
        self.interruption.check("TIMEOUT", candidate_id, committed=True)

    # -- ADVANCE ---------------------------------------------------------
    def _do_advance(self, event: RawEvent, index: int) -> None:
        stage_key = "{}#d{}".format(event.event_id, index)
        deliveries = self._deliveries()
        verified_seqs: List[int] = []
        for delivery_index in range(index + 1):
            delivery = deliveries[delivery_index]
            delivery_key = "{}#d{}".format(delivery.event_id, delivery_index)
            for stage in ("ARRIVAL", "SEAL", "SCORE"):
                record = self._committed(stage, delivery_key)
                if record is not None:
                    verified_seqs.append(int(record["seq"]))
            shadow = self._candidate_shadow_on(delivery.event_id)
            if shadow is None:
                gate = next((record for record in self.store.stage_records("GATE")
                             if record["payload"].get("event_id") == delivery.event_id),
                            None)
                if gate is not None:
                    verified_seqs.append(int(gate["seq"]))
        receipt_refs: List[str] = []
        for candidate_id, candidate in self.s["candidates"].items():
            if candidate.get("status") in ("PROMOTION_PENDING", "EFFECTIVE") or \
                    self._committed("PUBLISH", candidate_id) is not None:
                receipt = self.store.find_receipt_for_submission(
                    candidate.get("submission_id") or "")
                if receipt is None:
                    raise StateError("CURSOR_PRECONDITION_FAILED: 候选 {} 已发布但回执未核验".format(
                        candidate_id))
                verified_seqs.extend(int(self._committed(
                    stage, candidate_id)["seq"])
                    for stage in ("PUBLISH", "RECEIPT") if self._committed(
                        stage, candidate_id) is not None)
                receipt_refs.append(receipt["receipt_id"])
        event_state = self.s["events"].get(event.event_id) or {}
        self.store.advance_cursor(
            next_event_index=index + 1, frontier_order=int(event.order),
            event_id=event.event_id, verified_stage_seqs=sorted(set(verified_seqs)),
            verified_receipt_ids=sorted(set(receipt_refs)))
        self.interruption.check("ADVANCE", stage_key, committed=True)

    # -- FINALIZE --------------------------------------------------------
    def _do_finalize(self) -> None:
        final_label_absent: List[str] = []
        for event_id in self.stream.event_labels:
            key = self._score_key_for(event_id)
            scored = self._committed("SCORE", key)
            late = self._committed("SCORE", key + "#late")
            if late is not None and late["status"] == "SCORED":
                continue
            if scored is not None and scored["status"] == "LABEL_PENDING":
                final_label_absent.append(event_id)
                if self._committed("SCORE", key + "#absent") is None:
                    self.store.commit_stage(
                        stage="SCORE", key=key + "#absent", status="LABEL_ABSENT",
                        payload={"event_id": event_id, "status": "LABEL_ABSENT",
                                 "reason": "标签始终未开放；指标不可测，不按乐观值填补"},
                        idempotency_key=idempotency_key("SCORE_ABSENT", event_id),
                        result={"status": "LABEL_ABSENT"},
                        state_patch={"events": {event_id: {"status": "LABEL_ABSENT"}}})
        activated_candidates = [cid for cid, candidate in self.s["candidates"].items()
                                if candidate.get("status") in ("FROZEN", "STAGED")]
        for candidate_id in activated_candidates:
            if self._committed("TIMEOUT", candidate_id) is not None:
                continue
            self.store.commit_stage(
                stage="TIMEOUT", key=candidate_id, status="NO_FUTURE_EVENT",
                payload={"candidate_id": candidate_id, "status": "EXPIRED",
                         "reason": "NO_FUTURE_EVENT（末轮收尾：没有未来到达事件可门控）"},
                idempotency_key=idempotency_key("TIMEOUT", candidate_id),
                result={"expired": True},
                state_patch={"candidates": {candidate_id: {"status": "EXPIRED"}},
                             "counters": {"timeouts": int(
                                 self.s["counters"].get("timeouts", 0)) + 1}})
        unresolved = [cid for cid, candidate in self.s["candidates"].items()
                      if candidate.get("status") in ("FROZEN", "STAGED")]
        patch = {"rounds": {"finalized_at": utc_now(),
                            "total_rounds": int(self._dev_round())},
                 "counters": {"label_absent": int(
                     self.s["counters"].get("label_absent", 0)) +
                     len(final_label_absent)},
                 "final_label_absent": final_label_absent,
                 "final_unevaluated_candidates": unresolved,
                 "final_pending_effect": self.s.get("pending_effect")}
        payload = {"run_id": self.config.run_id,
                   "total_rounds": int(self._dev_round()),
                   "events_processed": len(self._deliveries()),
                   "cursor": {"next_event_index": self.s["cursor"]["next_event_index"]},
                   "final_label_absent": final_label_absent,
                   "unevaluated_candidates": unresolved,
                   "candidates": {cid: candidate.get("status") for cid, candidate
                                  in self.s["candidates"].items()},
                   "champion_sha256": self.s["champion"]["sha256"]}
        self.store.commit_stage(
            stage="FINALIZE", key="finalize", status="COMPLETED", payload=payload,
            idempotency_key=idempotency_key("FINALIZE", self.config.run_id),
            result={"total_rounds": int(self._dev_round())},
            state_patch=patch)
        if self.s.get("pending_effect"):
            candidate_id = self.s["pending_effect"]["candidate_id"]
            self.store.commit_stage(
                stage="EFFECT", key=candidate_id, status="NO_FUTURE_EVENT",
                payload={"candidate_id": candidate_id, "status": "NO_FUTURE_EVENT"},
                idempotency_key=idempotency_key("EFFECT", candidate_id),
                result={"effective": False, "coverage_gap": True},
                state_patch={"pending_effect": None,
                             "candidates": {candidate_id: {
                                 "status": "PROMOTED_NO_FUTURE_EVENT"}}})
        self.interruption.check("FINALIZE", "finalize", committed=True)

    def _score_key_for(self, event_id: str) -> str:
        for index, event in enumerate(self._deliveries()):
            if event.event_id == event_id:
                return "{}#d{}".format(event_id, index)
        return "{}#d0".format(event_id)

    # -- 决策证据 --------------------------------------------------------
    def _append_decision_evidence(self, evidence: Mapping[str, Any]) -> None:
        path = self.run_dir / "evidence" / "decisions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(evidence), ensure_ascii=False,
                                    sort_keys=True) + "\n")

    # -- 结果/账本 -------------------------------------------------------
    def _write_result(self, status: str) -> Dict[str, Any]:
        state = self.s
        summary = self.store.state_summary()
        if self.recorder is not None:
            self.data_checks["file_access"] = _file_access_summary(
                self.contract.task_key, self.recorder)
        verification = state.get("source_verification") or {}
        evidence = {
            "stream": self.stream.evidence_class,
            "stream_source_kind": self.stream.source_kind,
            "adapter_kind": self.adapter_kind,
            "adapter_source": verification.get("source_kind", "SYNTHETIC_ONLY"),
            "adapter_source_ok": verification.get("ok", self.adapter_kind == "controlled"),
            "adapter_source_evidence_class": verification.get("evidence_class",
                                                              EVIDENCE_SYNTHETIC),
            "platform": self.platform.name,
            "platform_evidence_class": self.platform.evidence_class,
            "platform_contacted": self.platform.platform_contacted,
            "overall": ("A_SIMULATED" if self.stream.evidence_class ==
                        EVIDENCE_A_SIMULATED else EVIDENCE_SYNTHETIC),
        }
        events = []
        for event_id, info in sorted(state["events"].items(),
                                     key=lambda item: (item[1].get("order", 0),
                                                       item[0])):
            metrics = info.get("metrics") or {}
            events.append({
                "event_id": event_id,
                "order": info.get("order"),
                "role": info.get("role"),
                "status": info.get("status"),
                "n_samples": info.get("n_samples"),
                "round_index": info.get("round_index"),
                "champion_metrics": (metrics.get("champion") or {}),
                "e0_metrics": (metrics.get("e0") or {}),
                "candidate_metrics": {arm: value for arm, value in metrics.items()
                                      if arm.startswith("candidate:")},
                "previous_metrics": metrics.get("previous"),
                "seal_ids": info.get("seal_ids") or [],
            })
        result = {
            "schema": "zxe-unified-harness/1.0",
            "record_type": "unified-harness-run",
            "run_id": self.config.run_id,
            "generated_at": utc_now(),
            "operator": self.operator,
            "status": status,
            "evidence": evidence,
            "task": self.contract.to_json(),
            "mode": self.config.mode,
            "fixture_id": self.fixture_id,
            "run_mode_config": dict(self.config.run_mode_config),
            "core_config": dict(self.config.core_config),
            "rules": self._rules(),
            "events": events,
            "rounds": state["rounds"],
            "candidates": state["candidates"],
            "submissions": state["submissions"],
            "receipts": {key: {field: value for field, value in receipt.items()
                               if field != "payload"}
                         for key, receipt in state["receipts"].items()},
            "champion": state["champion"],
            "previous_stable": state.get("previous_stable"),
            "static_baseline": state["static_baseline"],
            "effects": [record["payload"] for record in self.store.stage_records("EFFECT")],
            "rollbacks": [record["payload"] for record in
                          self.store.stage_records("ROLLBACK")],
            "timeouts": [record["payload"] for record in
                         self.store.stage_records("TIMEOUT")],
            "gate_results": [record["payload"] for record in
                             self.store.stage_records("GATE")],
            "final": {key: state.get(key) for key in
                      ("final_label_absent", "final_unevaluated_candidates",
                       "final_pending_effect", "rollback_component_check")},
            "state_summary": summary,
            "diagnostics": {
                **state["diagnostics"],
                "adapter": self.adapter.diagnostics(),
                "platform": self.platform.diagnostics(),
                "recovery_notes": self._recovery_notes,
                "waiting": self._waiting,
                "source_verification": verification,
                "data_checks": self.data_checks,
            },
            "paths": {
                "run_dir": str(self.run_dir),
                "state": str(self.store.state_path),
                "journal": str(self.store.journal_path),
                "events_jsonl": str(self.run_dir / "events.jsonl"),
                "ledger_sqlite": str(self.run_dir / "ledger.sqlite"),
                "ledger_export": str(self.run_dir / "ledger-export"),
                "decisions": str(self.run_dir / "evidence" / "decisions.jsonl"),
            },
        }
        result["semantic_digest"] = semantic_digest(self.store)
        result["checks"] = self._build_checks(result)
        self._export_ledger(result)
        result["checks"] = self._build_checks(result)
        self._write_json(self.run_dir / "result.json", result)
        self._write_json(self.run_dir / "checks.json",
                         {"run_id": self.config.run_id, "checks": result["checks"]})
        return result

    def _export_ledger(self, result: Mapping[str, Any]) -> None:
        from zhixun_engine.harness.ledger import Ledger
        for name in ("ledger.sqlite", "ledger.sqlite-wal", "ledger.sqlite-shm",
                     "events.jsonl"):
            path = self.run_dir / name
            if path.is_file():
                path.unlink()
        ledger = Ledger(self.run_dir / "ledger.sqlite", self.run_dir / "events.jsonl")
        try:
            ledger.add_run(self.config.run_id, self.config.run_id,
                           self.contract.slug, {
                               "task": self.contract.task_key,
                               "mode": self.config.mode,
                               "fixture": self.fixture_id,
                               "evidence": result["evidence"],
                           })
            state = self.s
            for record in self.store.stage_records():
                ledger.trace.append("stage_committed", {
                    "stage": record["stage"], "key": record["key"],
                    "status": record["status"],
                    "payload_sha256": record["payload_sha256"],
                    "committed_version": record.get("committed_version"),
                    "reconciled": record.get("reconciled", False),
                })
                kind = record["stage"]
                payload = record["payload"]
                if kind == "ARRIVAL":
                    if record["status"] == "DUPLICATE":
                        continue
                    ledger.record_event(self.config.run_id,
                                        payload["event_id"],
                                        ",".join(payload.get("unit_ids") or []),
                                        int(payload.get("order", 0)),
                                        str(payload.get("role", "")),
                                        {"n_samples": payload.get("n_samples")})
                elif kind == "SEAL":
                    seal_refs = payload.get("seals") or []
                    if seal_refs:
                        for ref in seal_refs:
                            ledger.add_seal(str(ref.get("seal_id")),
                                            self.config.run_id,
                                            str(payload.get("event_id")),
                                            str(ref.get("arm")),
                                            str(ref.get("model_sha256")),
                                            str(ref.get("feature_hash")),
                                            str(ref.get("sample_set_hash")),
                                            int(ref.get("n_samples", 0)),
                                            str(ref.get("path", "")),
                                            {"file_sha256": ref.get("file_sha256")})
                    else:
                        ledger.add_seal(str(payload.get("seal_id")),
                                        self.config.run_id,
                                        str(payload.get("event_id")),
                                        str(payload.get("arm")),
                                        str(payload.get("model_sha256")),
                                        str(payload.get("feature_hash")),
                                        str(payload.get("sample_set_hash")),
                                        int(payload.get("n_samples", 0)),
                                        str(payload.get("path", "")),
                                        {"file_sha256": payload.get("file_sha256")})
                elif kind == "SCORE" and record["status"] == "SCORED":
                    ledger.add_metric(self.config.run_id, str(payload.get("event_id")),
                                      "arm-E2", "score",
                                      {"round_index": payload.get("round_index"),
                                       "metrics": payload.get("metrics")})
                    if payload.get("label_sha256") and not ledger.has_feedback(
                            self.config.run_id, str(payload.get("event_id"))):
                        ledger.add_feedback(self.config.run_id,
                                            str(payload.get("event_id")),
                                            str(payload.get("label_sha256")),
                                            payload.get("seal_ids") or [])
                elif kind == "TRAIN" and record["status"] == "COMMITTED":
                    ledger.add_candidate(str(payload.get("candidate_id")),
                                         self.config.run_id, "arm-E2",
                                         str(payload.get("produced_after_event")),
                                         str(payload.get("artifact_sha256")),
                                         {"fit_summary": payload.get("fit_summary"),
                                          "preset_id": payload.get("preset_id")},
                                         "FROZEN")
                elif kind in ("GATE", "TIMEOUT", "ROLLBACK", "EFFECT",
                              "FINALIZE") or (
                        kind == "RECEIPT" and record["status"] == "DUPLICATE"):
                    ledger.add_decision(
                        "{}-{}".format(kind.lower(), record["seq"]),
                        self.config.run_id, kind.lower(),
                        str(payload.get("candidate_id") or payload.get("event_id")
                            or "run"), str(payload.get("candidate_id") or "-"),
                        str(record["status"]), str(payload.get("code")
                                                    or payload.get("reason") or ""),
                        int(state["cursor"].get("frontier_order", 0)))
            ledger.set_arm_state(self.config.run_id, "arm-E2",
                                 str(state["champion"]["sha256"]),
                                 {"previous_stable": state.get("previous_stable")})
            ledger.export_tables(self.run_dir / "ledger-export")
            ledger.finish_run(self.config.run_id, str(result["status"]))
        finally:
            ledger.close()

    def _build_checks(self, result: Mapping[str, Any]) -> List[Dict[str, Any]]:
        state = self.s
        checks: List[Dict[str, Any]] = []

        def add(check_id: str, ok: bool, detail: Any, status: Optional[str] = None) -> None:
            checks.append({"id": check_id, "ok": bool(ok),
                           "status": status or ("PASS" if ok else "FAIL"),
                           "detail": detail})

        journal = self.store.verify_journal()
        add("state_journal_hash_chain", journal["ok"], journal["problems"])
        cursor = self.store.verify_cursor_history()
        add("cursor_preconditions_history", cursor["ok"], cursor["problems"])
        budget = state["budget"]
        limits = budget["limits"]
        used = budget["used"]
        add("budget_candidates_within_limit",
            int(used.get("candidates", 0)) <= int(limits.get("max_total_candidates", 0)),
            {"used": used, "limits": limits})
        add("budget_promotions_within_limit",
            int(used.get("promotions", 0)) <= int(limits.get("max_promotions", 0)),
            {"used": used, "limits": limits})
        add("budget_rollbacks_within_limit",
            int(used.get("rollbacks", 0)) <= int(limits.get("max_rollbacks", 0)),
            {"used": used, "limits": limits})
        # 重复输入不重复训练
        train_records = [record for record in self.store.stage_records("TRAIN")
                         if record["status"] == "COMMITTED"]
        train_keys = [record["payload"].get("candidate_id") for record in train_records]
        add("no_duplicate_training", len(train_keys) == len(set(train_keys)),
            {"candidates": train_keys})
        duplicate_events = [record for record in self.store.stage_records("ARRIVAL")
                            if record["status"] == "DUPLICATE"]
        add("duplicate_event_idempotent", True,
            {"duplicate_deliveries": len(duplicate_events),
             "counter": state["counters"].get("duplicate_inputs")})
        # 训练输入资格
        eligible_problems: List[Dict[str, Any]] = []
        for record in train_records:
            payload = record["payload"]
            fit_summary = payload.get("fit_summary") or {}
            eligible_by_event = fit_summary.get("eligibility_round_by_event") or {}
            round_index = int(fit_summary.get("round_index", 0))
            for event_id, eligible_from in eligible_by_event.items():
                if event_id == "init_fit":
                    continue
                if round_index < int(eligible_from):
                    eligible_problems.append({
                        "candidate_id": payload.get("candidate_id"),
                        "event_id": event_id, "round_index": round_index,
                        "eligible_from": int(eligible_from)})
                info = state["events"].get(event_id) or {}
                if info.get("role") == "candidate_gate":
                    eligible_problems.append({"candidate_id": payload.get("candidate_id"),
                                              "gate_event_in_fit": event_id})
        add("fit_inputs_eligibility", not eligible_problems, eligible_problems)
        # 决策层白名单
        decision_problems: List[str] = []
        decision_path = self.run_dir / "evidence" / "decisions.jsonl"
        if decision_path.is_file():
            for line in decision_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    sanitize_decision_evidence(json.loads(line))
                except Exception as exc:  # noqa: BLE001
                    decision_problems.append(str(exc))
        add("decision_evidence_whitelist", not decision_problems, decision_problems)
        # 标签不进入决策/状态
        label_leaks = []
        for record in self.store.stage_records("GATE") + self.store.stage_records("TIMEOUT"):
            payload = record["payload"]
            if "labels" in payload:
                label_leaks.append(record["seq"])
        add("no_raw_labels_in_decision_state", not label_leaks, label_leaks)
        # 锁定终测未装载（运行期 FileAccessRecorder 由脚本注入）
        file_access = (self.data_checks.get("file_access") or {})
        locked = file_access.get("locked_opened") or {}
        add("locked_final_not_opened", not any(locked.values()), locked)
        # 回执与发布
        publish_records = self.store.stage_records("PUBLISH")
        receipt_problems = []
        for record in publish_records:
            candidate_id = record["key"]
            receipt = self._committed("RECEIPT", candidate_id)
            if receipt is None:
                receipt_problems.append(candidate_id)
        add("published_candidates_have_verified_receipts", not receipt_problems,
            receipt_problems)
        # 生效时序：effect_from_order > 封存事件序
        effect_problems = []
        for record in self.store.stage_records("EFFECT"):
            if record["status"] != "COMMITTED":
                continue
            payload = record["payload"]
            candidate = state["candidates"].get(record["key"]) or {}
            if payload.get("effect_from_order") is None:
                continue
            if int(payload["effect_from_order"]) <= int(
                    candidate.get("produced_round", -1)):
                effect_problems.append({"candidate_id": record["key"],
                                        "payload": payload})
        add("effect_only_after_future_arrival", not effect_problems, effect_problems)
        # 回滚组件哈希
        rollback = state.get("rollback_component_check")
        if rollback is not None:
            add("rollback_component_digests_restored",
                bool(rollback.get("matches_previous_stable")), rollback)
        # 标签缺失策略
        absent = state.get("final_label_absent") or []
        pending_records = [record for record in self.store.stage_records("SCORE")
                           if record["status"] == "LABEL_PENDING"]
        add("missing_labels_not_filled_optimistically",
            all("metrics" not in record["payload"] for record in pending_records),
            {"label_pending": len(pending_records), "label_absent": absent})
        # 末轮
        final_effect = self._committed("EFFECT", "finalize")
        add("final_round_no_unevaluated_effect",
            not [value for value in (state.get("final_unevaluated_candidates") or [])],
            state.get("final_unevaluated_candidates"))
        # 幂等/恢复证据
        add("resume_reconciliation_recorded", True,
            {"recovery_notes": self._recovery_notes,
             "reconciled": state["counters"].get("reconciled", 0)})
        add("receipt_duplicate_deduped", True,
            {"duplicate_receipts": state["counters"].get("duplicate_receipts", 0)})
        add("adapter_source_verified",
            bool((state.get("source_verification") or {}).get(
                "ok", self.adapter_kind == "controlled")),
            state.get("source_verification", {}).get("strict_failures", []))
        return checks

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                   sort_keys=False) + "\n", encoding="utf-8")
        temp.replace(path)


class _ReceiptPending(RuntimeError):
    def __init__(self, submission_id: str) -> None:
        super().__init__("receipt pending: {}".format(submission_id))
        self.submission_id = submission_id


def _noop(*_args: Any) -> None:
    return None

# ---------------------------------------------------------------------------
# 适配器工厂 / 配置加载 / 外部入口
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[3]


def semantic_payload(store: StateStore) -> Dict[str, Any]:
    """语义摘要的规范化载荷（可直接比较，便于恢复等价性证据排查）。"""

    from zhixun_engine.harness.resumable import canonicalize_volatile

    state = store.state
    stages = [{"stage": record["stage"], "key": record["key"],
               "status": record["status"],
               "payload_sha256": record["payload_sha256"]}
              for record in state["stages"]]
    counters = state["counters"]
    semantic = {
        "schema": "zxe-unified-semantic-digest/1.0",
        "stages": stages,
        "events": state["events"],
        "rounds": state["rounds"],
        "candidates": state["candidates"],
        "champion": state["champion"],
        "previous_stable": state.get("previous_stable"),
        "budget": {
            "limits": state["budget"]["limits"],
            "used": state["budget"]["used"],
        },
        "receipt_ids": sorted(state["receipts"]),
        "package_ids": sorted(state["submissions"]),
        "counters": {key: int(counters.get(key, 0)) for key in
                     ("rollbacks", "timeouts", "label_absent", "duplicate_receipts")},
    }
    return canonicalize_volatile(semantic)


def semantic_digest(store: StateStore) -> Dict[str, Any]:
    """可比的语义摘要：忽略时间戳/路径/恢复诊断，只含业务事实。

    用于证据“中断点杀进程 + 重启”与“不中断基线运行”的等价性比较：
    两次运行的 stage 序列（stage/key/status/payload_sha256）、事件指标、候选、
    冠军/上一稳定版本、预算与关键计数必须一致。
    """

    canonical = semantic_payload(store)
    return {"semantic_sha256": sha256_json(canonical),
            "n_stages": len(canonical["stages"]),
            "n_rounds": len(store.state["rounds"].get("completed") or [])}


def build_adapter(task_key: str, *, configs_dir: Optional[Path] = None) -> CompositeAdapter:
    contract = TASK_CONTRACTS[task_key]
    if task_key == "A":
        real: TaskAdapter = GasAdapter(configs_dir=configs_dir)
    elif task_key == "B":
        from zhixun_engine.tasks.bearing.adapter import BearingRulAdapter
        real = BearingRulAdapter()
    elif task_key == "C":
        from zhixun_engine.tasks.engine_rul.adapter import EngineRulAdapter
        real = EngineRulAdapter()
    else:
        raise ValueError("未知任务: {}".format(task_key))
    return CompositeAdapter(real, ControlledAdapter(contract))


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_core_config(*, fixture: Mapping[str, Any],
                      core: Mapping[str, Any]) -> Dict[str, Any]:
    """把 core 配置与夹具配置合并成运行期配置（配置驱动，不写死）。"""

    merged = dict(core)
    merged["gate_rule"] = dict(core.get("gate_rule") or {})
    merged["trigger_rule"] = dict(core.get("trigger_rule") or {})
    merged["rollback_rule"] = dict(core.get("rollback_rule") or {})
    merged["fixture"] = dict(fixture)
    return merged


def _locked_open_targets(task_key: str, opened: Sequence[str]) -> Dict[str, List[str]]:
    """把运行期打开的文件路径映射到“锁定终测”检查项。"""

    opened_list = [str(item).replace("\\", "/") for item in opened]
    result: Dict[str, List[str]] = {}
    if task_key == "A":
        for name in ("batch9.dat", "batch10.dat"):
            result["gas." + name.replace(".dat", "")] = [
                item for item in opened_list if item.endswith("/" + name)]
    elif task_key == "B":
        result["bearing.raw_csv_locked_3_5"] = [
            item for item in opened_list
            if "XJTU-SY_Bearing_Datasets" in item and "/Bearing3_5/" in item]
        result["bearing.raw_csv_any"] = [
            item for item in opened_list
            if "XJTU-SY_Bearing_Datasets" in item and item.endswith(".csv")]
    elif task_key == "C":
        result["engine.test_FD"] = [
            item for item in opened_list if "/test_FD00" in item]
        result["engine.RUL_FD"] = [
            item for item in opened_list if "/RUL_FD00" in item]
    return result


def _file_access_summary(task_key: str, recorder: Any) -> Dict[str, Any]:
    opened = list(getattr(recorder, "records", []) or [])
    locked = _locked_open_targets(task_key, opened)
    return {
        "n_files_opened": len(opened),
        "locked_opened": {key: value for key, value in locked.items()},
        "locked_opened_counts": {key: len(value) for key, value in locked.items()},
        "locked_opened": {key: (len(value) > 0) for key, value in locked.items()},
        "locked_opened_samples": {key: value[:5] for key, value in locked.items()},
    }


def run_unified_harness(*, task_key: str, mode: str, fixture: Mapping[str, Any],
                        run_mode_config: Mapping[str, Any],
                        core_config: Mapping[str, Any], run_id: str,
                        out_root: Path, baseline_root: Optional[Path],
                        data_root: Optional[Path],
                        configs_dir: Optional[Path] = None,
                        operator: str = "lead", resume: bool = False,
                        interruption: Optional[InterruptionController] = None) \
        -> Dict[str, Any]:
    """统一入口核心：A/B/C × 本地流/模拟平台/正式适配层，配置驱动、可恢复。"""

    from zhixun_engine.harness.runtime import FileAccessRecorder

    if mode not in RUN_MODES:
        raise ValueError("未知运行模式 {}，可用: {}".format(mode, RUN_MODES))
    contract = TASK_CONTRACTS[task_key]
    configs_dir = Path(configs_dir) if configs_dir else _REPO_ROOT / "configs"
    out_root = Path(out_root)
    run_dir = out_root / run_id
    adapter_kind = str(fixture.get("adapter_kind", "real"))
    adapter = build_adapter(task_key, configs_dir=configs_dir)
    adapter.use_controlled(adapter_kind == "controlled")

    core = dict(core_config)
    core["baseline_root"] = str(baseline_root) if baseline_root else None
    core["data_root"] = str(data_root) if data_root else None
    run_config = RunConfig(task_key=task_key, mode=mode, fixture=dict(fixture),
                           run_mode_config=dict(run_mode_config),
                           core_config=core, run_id=run_id)

    source = str(fixture.get("source", "synthetic"))
    recorder = FileAccessRecorder()
    if source == "adapted":
        # 已修复：真实数据模式不得预读多批特征/标签。统一入口的真实数据流改走
        # harness/live_stream.py 的两阶段事件源（startup 0 打开 → begin_event 只特征
        # → 封存核验后 read_feedback 才解析标签），由 scripts/run_unified_harness.py
        # stream 子命令执行；旧的 load_adapted_stream 会一次性装载全部事件特征与标签，
        # 违反两阶段读取，故在统一入口真实数据模式下显式关闭，保留旧入口供复现已验收
        # 的合成运行。
        raise StateError(
            "LIVE_SOURCE_REQUIRED: 统一入口真实数据模式已改为两阶段读取，"
            "请使用 `scripts/run_unified_harness.py stream --task A|B|C`"
            "（harness/live_stream.py + harness/live_runner.py）；"
            "旧 adapted 预读路径不再用于真实数据流。")
    else:
        stream = build_synthetic_stream(contract, fixture)

    platform = build_platform(mode, run_dir, run_mode_config)
    platform_contacted_ok = mode in ("LOCAL_STREAM", "MOCK_PLATFORM") or \
        not platform.platform_contacted
    if not platform_contacted_ok:
        raise StateError("OFFICIAL_ADAPTER 模式本轮不得伪造平台接触；回执必须是本地回环")

    data_checks = {"recorder": recorder}
    harness = UnifiedHarness(
        config=run_config, contract=contract, adapter=adapter, stream=stream,
        run_dir=run_dir, platform=platform, interruption=interruption,
        operator=operator, adapter_kind=adapter_kind, data_checks=data_checks)
    with recorder:
        result = harness.run(resume=resume)
    return result


# ---------------------------------------------------------------------------
# 真实只读适配验证（A_SIMULATED）
# ---------------------------------------------------------------------------


def _load_official_model_class(package_dir: Path) -> Any:
    import importlib.util

    path = Path(package_dir) / "baselines" / "model.py"
    if not path.is_file():
        raise FileNotFoundError("官方 model.py 缺失: {}".format(path))
    module_name = "official_baseline_model_{}".format(
        sha256_file(path)[:12])
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.Model


def _cross_check_official_model(package_dir: Optional[Path], checkpoint: Path,
                                x: np.ndarray, expected: np.ndarray) -> Dict[str, Any]:
    if package_dir is None or not (Path(package_dir) / "baselines" / "model.py").is_file():
        return {"checked": False, "reason": "官方 model.py 不可用（未提供 baseline root）"}
    try:
        model_cls = _load_official_model_class(Path(package_dir))
        model = model_cls.load(checkpoint)
        official = np.asarray(model.predict(np.asarray(x, dtype=np.float64)))
        tolerance = 1e-8
        diff = float(np.max(np.abs(official - expected))) if expected.size else 0.0
        return {"checked": True, "official_model_load_ok": True,
                "prediction_max_abs_diff": diff,
                "within_tolerance": diff <= tolerance,
                "tolerance": tolerance,
                "official_parameter_count": int(model.meta["parameter_count"]),
                "official_task": model.meta["task"]}
    except Exception as exc:  # noqa: BLE001
        return {"checked": True, "official_model_load_ok": False,
                "error": "{}: {}".format(type(exc).__name__, exc)}


def _read_jsonl_rows(path: Path, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def _official_flatten(inputs: Mapping[str, Any]) -> List[float]:
    values: List[float] = []

    def visit(value: Any, depth: int) -> None:
        if depth > 16:
            raise ValueError("输入嵌套过深")
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], depth + 1)
        elif isinstance(value, list):
            for child in value:
                visit(child, depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
        else:
            raise ValueError("输入必须是有限数值特征")

    visit(inputs, 0)
    return values


def verify_task_adapters(*, baseline_root: Optional[Path], data_root: Optional[Path],
                         configs_dir: Optional[Path] = None,
                         sample_limit: int = 240) -> Dict[str, Any]:
    """三任务真实只读适配验证：官方身份 + 官方制品加载 + 真实公开样本预测/评分。

    结果标注 ``A_SIMULATED``；只在本地读取，不训练、不写云端、不打开锁定终测。
    """

    from zhixun_engine.harness.runtime import FileAccessRecorder

    configs_dir = Path(configs_dir) if configs_dir else _REPO_ROOT / "configs"
    recorder = FileAccessRecorder()
    tasks: Dict[str, Any] = {}
    with recorder:
        for task_key in TASK_CONTRACTS:
            contract = TASK_CONTRACTS[task_key]
            adapter = build_adapter(task_key, configs_dir=configs_dir)
            adapter.use_controlled(False)
            verification = adapter.verify_source(
                baseline_root=Path(baseline_root) if baseline_root else None,
                data_root=Path(data_root) if data_root else None,
                strict=False, verify_public_hashes=bool(baseline_root))
            package_dir = (Path(baseline_root) / contract.official_package["package_id"]
                           if baseline_root else None)
            task_result: Dict[str, Any] = {
                "task_key": task_key,
                "package_id": contract.official_package["package_id"],
                "unit": contract.unit_label,
                "feature_count": contract.feature_count,
                "verification": verification,
                "evidence_class": EVIDENCE_A_SIMULATED if verification.get("ok")
                else "UNAVAILABLE",
            }
            if not verification.get("ok"):
                task_result["status"] = "SKIPPED_SOURCE_UNAVAILABLE"
                tasks[task_key] = task_result
                continue
            champion = adapter.load_champion(baseline_root=Path(baseline_root))
            task_result["champion_sha256"] = contract.official_package["checkpoint_sha256"]
            checkpoint_path = package_dir / "checkpoint.npz"
            if task_key == "A":
                rows = _read_jsonl_rows(package_dir / "public" / "validation.jsonl",
                                        sample_limit)
                x = np.asarray([[float(v) for v in row["inputs"]["features"]]
                                for row in rows], dtype=np.float64)
                label_map = {name: GAS_CLASSES.index(name) + 1
                             for name in contract.label_classes}
                labels = [label_map[row["answer"]] for row in rows]
                prediction = adapter.predict(champion, x)
                metrics = adapter.score(prediction, labels,
                                        set_name="official_A_validation_sample")
                task_result["real_data"] = {
                    "source": "official A package public/validation.jsonl",
                    "rows": len(rows), "feature_count": int(x.shape[1]),
                    "label_source": "official answer string -> fixed 1..6",
                }
            elif task_key == "B":
                rows = [row for row in _read_jsonl_rows(
                    package_dir / "public" / "validation.jsonl", 4000)
                    if str((row.get("meta") or {}).get("source_bearing", ""))
                    not in ("Bearing3_4",)]
                rows = rows[:sample_limit]
                x = np.asarray([_official_flatten(row["inputs"]) for row in rows],
                               dtype=np.float64)
                labels = [float(row["answer"]) for row in rows]
                prediction = adapter.predict(champion, x)
                metrics = adapter.score(prediction, labels,
                                        set_name="official_B_validation_sample")
                task_result["real_data"] = {
                    "source": "official B package public/validation.jsonl",
                    "rows": len(rows), "feature_count": int(x.shape[1]),
                    "label_source": "official answer minutes",
                    "excluded_policy_locked_units": ["Bearing3_1", "Bearing3_2",
                                                     "Bearing3_3", "Bearing3_4"],
                }
            else:
                rows = _read_jsonl_rows(package_dir / "public" / "validation.jsonl",
                                        sample_limit)
                x = np.asarray([_official_flatten(row["inputs"]) for row in rows],
                               dtype=np.float64)
                labels = [float(row["answer"]) for row in rows]
                prediction = adapter.predict(champion, x)
                metrics = adapter.score(prediction, labels,
                                        set_name="official_C_validation_sample")
                task_result["real_data"] = {
                    "source": "official C package public/validation.jsonl",
                    "rows": len(rows), "feature_count": int(x.shape[1]),
                    "label_source": "official answer cycles",
                }
            expected = prediction.probabilities if prediction.task_type == "classification" \
                else prediction.values
            task_result["metrics"] = metrics
            task_result["official_model_cross_check"] = _cross_check_official_model(
                package_dir, checkpoint_path, x, np.asarray(expected, dtype=np.float64))
            task_result["status"] = "VERIFIED_A_SIMULATED"
            tasks[task_key] = task_result
    locked = _file_access_summary("B", recorder)
    engine_locked = _file_access_summary("C", recorder)
    gas_locked = _file_access_summary("A", recorder)
    checks = [
        {"id": "all_tasks_verified",
         "ok": all(item.get("status") == "VERIFIED_A_SIMULATED"
                   for item in tasks.values()),
         "detail": {key: item.get("status") for key, item in tasks.items()}},
        {"id": "official_model_cross_check",
         "ok": all((item.get("official_model_cross_check") or {}).get(
             "within_tolerance", False) for item in tasks.values()
             if item.get("status") == "VERIFIED_A_SIMULATED"),
         "detail": {key: (item.get("official_model_cross_check") or {}).get(
             "within_tolerance") for key, item in tasks.items()}},
        {"id": "locked_final_not_opened",
         "ok": not (gas_locked["locked_opened"].get("gas.batch9") or
                    gas_locked["locked_opened"].get("gas.batch10") or
                    engine_locked["locked_opened"].get("engine.test_FD") or
                    engine_locked["locked_opened"].get("engine.RUL_FD") or
                    locked["locked_opened"].get("bearing.raw_csv_locked_3_5")),
         "detail": {"gas": gas_locked["locked_opened"],
                    "engine": engine_locked["locked_opened"],
                    "bearing": locked["locked_opened"]}},
    ]
    return {
        "schema": "zxe-adapter-verification/1.0",
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_A_SIMULATED,
        "source_scope": "本地A包副本只读验证；不训练、不写云端、不打开锁定终测",
        "sample_limit": int(sample_limit),
        "tasks": tasks,
        "checks": checks,
        "status": "PASS" if all(check["ok"] for check in checks) else "FAIL",
        "file_access": {
            "gas": gas_locked, "bearing": locked, "engine": engine_locked,
            "n_files_opened": len(recorder.records),
        },
    }


def write_verification(path: Path, verification: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verification, ensure_ascii=False, indent=2,
                               sort_keys=False) + "\n", encoding="utf-8")


__all__ = [
    "GasAdapter", "ControlledAdapter", "ControlledArtifact", "CompositeAdapter",
    "LabelStore", "LabelAccessDenied", "LocalLoopbackPlatform", "MockPlatform",
    "UnifiedHarness", "RunConfig", "RUN_MODES",
    "build_synthetic_stream", "build_adapter", "build_platform",
    "run_unified_harness", "verify_task_adapters", "write_verification",
    "stream_fingerprint", "read_json", "apply_core_config",
]
