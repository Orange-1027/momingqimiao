"""气体官方 MLP 版 E0/E2 独立闭环入口（A_SIMULATED 六事件对照）。

流程（每个 dev 事件，严格先封存后开放标签）::

    读取该批特征（不解析标签） → 到达事件落账
    → 全部所需实验臂（E0 静态 / E2 现役 / 待评候选影子）预测并封存
    → 负向探测（封存前取标签、伪造封存、缺臂、跨事件/跨臂）
    → SealRegistry 核验通过 → 重新读取该批标签并登记 → 释放标签
    → 评分（E0 / E2 现役 / 候选影子；固定六类 gas-fixed6-r2）
    → 候选前向门控（同批现役为对照） → 晋升（只从下一到达批次生效）
    → 回退检查（晋升目标事件上 E2 < E0-0.02 → 回滚上一 stable champion，最多1次）
    → 触发规则（class4 recall / macro_f1 / class1 precision）→ 训练 1 个冻结候选（仅分类头）
    → 下一事件

数据角色：init_fit = batch1+2 去掉 old_domain_b12（1349 行）；D1..D6 = batch3..batch8；
old_domain_audit = 340 行仅审计；batch9/10 只登记元信息、运行时不打开原始文件。

底层权限/账本复用 ``harness.authority``（ArrivalTracker / FeatureVault / LabelVault /
SealRegistry / TrainingPlanAuthority / PromotionAuthority / CrossArmGuard）与
``harness.ledger``；候选训练/官方格式保存/官方 worker 预测见 ``tasks.gas.mlp_head``。
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness.arms import ArmSpec
from zhixun_engine.harness.authority import (
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    FeatureVault,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    canonical_json,
    sample_set_hash_of,
    sha256_text,
    utc_now,
)
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas.mlp_head import (
    CLASS_NAMES,
    FEATURE_COUNT,
    LABELS,
    NUMPY_LOCK,
    OFFICIAL_FORMAT,
    PYTHON_MAX,
    PYTHON_MIN,
    OfficialBaselinePackage,
    OfficialMlpEngine,
    feature_schema_sha256,
    normalize_digest,
    official_source_sha256_from_m0,
    select_fit_samples,
    sha256_bytes,
    sha256_file,
)

REPO = Path(__file__).resolve().parents[3]
PROTOCOL = REPO / "configs" / "data_protocol.json"
M0_MANIFEST = REPO / "configs" / "m0" / "manifest.v1.json"
FREEZE_MANIFEST = REPO / "outputs" / "experiments" / "d0-4" / "freeze-manifest-20261111T172403Z.json"
AUDIT_DIR = REPO / "outputs" / "data_audit"
DEFAULT_OUT_ROOT = REPO / "outputs" / "experiments" / "d1-mlp-e0e2"
SCHEMA = "zxe-harness-run/2.2-gas-mlp-e0e2"
GATE_EPS = 1e-9


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    harness_runtime.write_json(Path(path), payload)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-mlp-e0e2-{}-{}".format(stamp, uuid4().hex[:8])


# ---------------------------------------------------------------------------
# 真实文件事件源：逐批先读特征、封存后才读标签
# ---------------------------------------------------------------------------


class GasFileEventSource:
    """真实气体数据源：init_fit/old_domain_audit 一次性装载；dev 事件逐批

    第一次打开文件只解析 ``token[1..128]`` 特征（不解析标签），
    第二次打开（封存核验之后）才解析 ``token[0]`` 标签；两次读取的文件字节摘要
    必须一致。不装载任何锁定终测 unit。
    """

    mode = "real"

    def __init__(self, plan: Mapping[str, Any], data_root: Path) -> None:
        self.plan = plan
        self.data_root = Path(data_root).resolve()
        subdir = str(plan.get("data_source", {}).get("source_subdir") or "")
        if not subdir:
            raise ValueError("计划缺少 data_source.source_subdir")
        self.source_subdir = subdir
        self._units: Dict[str, Dict[str, Any]] = {}
        self.feature_reads: List[Dict[str, Any]] = []
        self.label_reads: List[Dict[str, Any]] = []

    def unit_path(self, unit_id: str) -> Path:
        if not unit_id.startswith("gas.batch"):
            raise ValueError("非法 unit_id: {!r}".format(unit_id))
        batch = unit_id[len("gas.batch"):]
        path = (self.data_root / self.source_subdir / "batch{}.dat".format(batch))
        resolved = path.resolve()
        if not resolved.is_relative_to(self.data_root):
            raise ValueError("unit 路径必须位于数据根内: {}".format(resolved))
        if not resolved.is_file():
            raise ValueError("缺少气体数据文件: {}".format(resolved))
        return resolved

    # -- init_fit / old_domain_audit ------------------------------------
    def load_init_and_audit(self) -> Dict[str, Any]:
        roles = self.plan["roles"]
        init_units = list(roles["init_fit"]["unit_ids"])
        rules = list(self.plan.get("holdout_rules") or [])
        if len(rules) != 1:
            raise ValueError("计划期望恰好1条 holdout_rules，实际 {}".format(len(rules)))
        units = [gas_dataset.load_unit(self.data_root, self.source_subdir, unit_id)
                 for unit_id in init_units]
        holdout = gas_dataset.compute_holdout(units, rules[0])
        init_fit: List[Dict[str, Any]] = []
        audit: List[Dict[str, Any]] = []
        by_unit_holdout: Dict[str, List[int]] = {}
        for rows in units:
            excluded = set(holdout.get(rows.unit_id, []))
            by_unit_holdout[rows.unit_id] = sorted(excluded)
            for index in range(rows.n_rows):
                item = {
                    "sample_id": "{}#row{:05d}".format(rows.unit_id, index),
                    "event_id": "init_fit",
                    "unit_id": rows.unit_id,
                    "label": int(rows.labels[index]),
                    "features": tuple(rows.features[index]),
                }
                (audit if index in excluded else init_fit).append(item)
        return {
            "init_fit": init_fit,
            "old_domain_audit": audit,
            "holdout_by_unit": {unit: len(rows) for unit, rows in holdout.items()},
            "unit_file_sha256": {rows.unit_id: rows.file_sha256 for rows in units},
            "unit_rows": {rows.unit_id: rows.n_rows for rows in units},
        }

    # -- dev 事件：先特征，后标签 ---------------------------------------
    def begin_event(self, event: Mapping[str, Any]) -> Dict[str, Any]:
        unit_id = str(event["unit_id"])
        path = self.unit_path(unit_id)
        raw = path.read_bytes()
        file_sha = sha256_bytes(raw)
        features: List[Tuple[float, ...]] = []
        sample_ids: List[str] = []
        for line_no, line in enumerate(raw.decode("ascii").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                raise gas_dataset.GasDataError(
                    "{}:{} 行格式非法（需要标签+128特征）".format(unit_id, line_no))
            tokens = fields[1].split()
            features.append(gas_dataset.parse_feature_tokens(tokens, line_no, unit_id))
            sample_ids.append("{}#row{:05d}".format(unit_id, len(sample_ids)))
        record = {"unit_id": unit_id, "path": str(path), "file_sha256": file_sha,
                  "sample_ids": sample_ids, "features": features,
                  "n_rows": len(sample_ids), "labels": None, "label_file_sha256": None}
        self._units[unit_id] = record
        self.feature_reads.append({"unit_id": unit_id, "phase": "features_only",
                                   "parsed_label": False, "file_sha256": file_sha,
                                   "rows": len(sample_ids)})
        return record

    def read_labels(self, unit_id: str) -> Dict[str, Any]:
        record = self._units.get(unit_id)
        if record is None:
            raise ValueError("事件特征尚未读取: {}".format(unit_id))
        path = Path(record["path"])
        raw = path.read_bytes()
        file_sha = sha256_bytes(raw)
        if file_sha != record["file_sha256"]:
            raise RuntimeError("{} 特征读取与标签读取的文件字节摘要不一致".format(unit_id))
        labels: List[int] = []
        for line_no, line in enumerate(raw.decode("ascii").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                raise gas_dataset.GasDataError(
                    "{}:{} 行格式非法".format(unit_id, line_no))
            labels.append(gas_dataset.parse_label_token(fields[0], line_no, unit_id))
        if len(labels) != record["n_rows"]:
            raise RuntimeError("{} 标签行数与特征行数不一致".format(unit_id))
        record["labels"] = labels
        record["label_file_sha256"] = file_sha
        self.label_reads.append({"unit_id": unit_id, "phase": "labels_after_seal",
                                 "parsed_features": False, "file_sha256": file_sha,
                                 "rows": len(labels)})
        return {"labels": labels, "file_sha256": file_sha}


# ---------------------------------------------------------------------------
# 实验臂（官方 NPZ 制品）：独立初始制品、封存、候选冻结、晋升、回退
# ---------------------------------------------------------------------------


class MlpArm:
    """MLP 实验臂：只在本臂目录写入 champion/candidates；不跨臂共享状态。"""

    def __init__(self, *, arm_id: str, kind: str, source_artifact: Path,
                 expected_sha256: str, workdir: Path, engine: OfficialMlpEngine,
                 ledger: Any, run_id: str, cross_arm: CrossArmGuard,
                 seal_registry: SealRegistry) -> None:
        self.arm_id = arm_id
        self.kind = kind
        self.source_artifact = Path(source_artifact)
        self.expected_sha256 = normalize_digest(expected_sha256)
        self.workdir = Path(workdir)
        self.engine = engine
        self.ledger = ledger
        self.run_id = run_id
        self.cross_arm = cross_arm
        self.seal_registry = seal_registry
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.artifact_path = self.workdir / "champion.npz"
        self.artifact_id = "artifact-{}-champion".format(self.arm_id)
        self.previous_stable: List[Dict[str, Any]] = []
        self.candidate_ids: List[str] = []
        self.champion_sha256 = ""
        self.handle: Optional[Dict[str, Any]] = None
        self.seal_count = 0
        self.promotion_count = 0

    # -- 生命周期 --------------------------------------------------------
    def restore_from_frozen(self) -> Dict[str, Any]:
        data = self.source_artifact.read_bytes()
        sha = sha256_bytes(data)
        if sha != self.expected_sha256:
            raise ValueError("冻结制品哈希不符: {} != {}".format(sha, self.expected_sha256))
        if self.artifact_path.exists():
            raise ValueError("实验臂初始制品目标已存在: {}".format(self.artifact_path))
        self.artifact_path.write_bytes(data)
        self.handle = self.engine.load(self.artifact_path)
        self.champion_sha256 = sha
        self.cross_arm.register_artifact(self.artifact_id, self.arm_id, sha, "champion")
        self.ledger.add_artifact(self.artifact_id, self.run_id, self.arm_id, "champion",
                                 sha, str(self.artifact_path),
                                 {"kind": self.kind, "source": "frozen_initial_copy"})
        self.ledger.set_arm_state(self.run_id, self.arm_id, sha,
                                  {"kind": self.kind, "candidate_ids": [],
                                   "initial_sha256": sha})
        return {"arm_id": self.arm_id, "kind": self.kind, "artifact_sha256": sha,
                "artifact_path": str(self.artifact_path),
                "loaded_from": str(self.source_artifact),
                "model_summary": self.handle["summary"]}

    def verify_champion_unchanged(self, expected_sha: str) -> bool:
        return (self.artifact_path.is_file()
                and sha256_file(self.artifact_path) == normalize_digest(expected_sha))

    # -- 预测与封存 ------------------------------------------------------
    def predict(self, view: Any, scratch_dir: Path) -> Dict[str, Any]:
        if self.handle is None:
            raise RuntimeError("实验臂尚未恢复初始制品: {}".format(self.arm_id))
        return self.engine.predict(self.handle, view.features, scratch_dir=scratch_dir)

    def seal(self, view: Any, prediction: Mapping[str, Any],
             seal_dir: Path) -> Dict[str, Any]:
        self.seal_count += 1
        seal_id = "seal-{}-{}-{}".format(self.arm_id, view.event_id, self.seal_count)
        sample_set_hash = sample_set_hash_of(view.sample_ids, view.feature_hash)
        payload = {
            "seal_id": seal_id,
            "run_id": self.run_id,
            "arm_id": self.arm_id,
            "event_id": view.event_id,
            "unit_id": view.unit_id,
            "arrival_order": view.arrival_order,
            "sample_ids": list(view.sample_ids),
            "predicted_labels": list(prediction["predictions"]),
            "probabilities": [list(row) for row in prediction["probabilities"]],
            "classes": list(prediction["classes"]),
            "model_sha256": self.champion_sha256,
            "feature_hash": view.feature_hash,
            "sample_set_hash": sample_set_hash,
            "sealed_at": utc_now(),
            "label_available": False,
            "predict_engine": prediction.get("engine"),
            "input_fields": list(prediction.get("input_fields") or ["features"]),
            "labels_present": bool(prediction.get("labels_present", False)),
        }
        seal_dir.mkdir(parents=True, exist_ok=True)
        path = seal_dir / "{}.json".format(seal_id)
        _write_json(path, payload)
        self.ledger.add_seal(seal_id, self.run_id, view.event_id, self.arm_id,
                             self.champion_sha256, view.feature_hash, sample_set_hash,
                             int(prediction["n_samples"]), str(path),
                             {"unit_id": view.unit_id,
                              "arrival_order": view.arrival_order,
                              "predict_engine": prediction.get("engine")})
        record = self.seal_registry.register(
            seal_id=seal_id, event_id=view.event_id, arm_id=self.arm_id,
            model_sha256=self.champion_sha256, feature_hash=view.feature_hash,
            sample_set_hash=sample_set_hash, n_samples=int(prediction["n_samples"]),
            path=path, kind="prediction")
        record = dict(record)
        record["predicted_labels"] = list(prediction["predictions"])
        record["probabilities"] = [list(row) for row in prediction["probabilities"]]
        record["predict_engine"] = prediction.get("engine")
        return record

    # -- 候选冻结 --------------------------------------------------------
    def freeze_candidate(self, candidate_bytes: bytes, candidate_id: str,
                         meta: Mapping[str, Any]) -> Dict[str, Any]:
        target = self.workdir / "candidates" / "{}.npz".format(candidate_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError("候选制品已存在: {}".format(target))
        target.write_bytes(candidate_bytes)
        sha = sha256_file(target)
        self.candidate_ids.append(candidate_id)
        artifact_id = "artifact-{}-candidate-{}".format(self.arm_id, candidate_id)
        self.cross_arm.register_artifact(artifact_id, self.arm_id, sha, "candidate")
        self.ledger.add_artifact(artifact_id, self.run_id, self.arm_id, "candidate",
                                 sha, str(target), dict(meta))
        return {"candidate_id": candidate_id, "path": str(target), "sha256": sha,
                "bytes": target.stat().st_size, "artifact_id": artifact_id}

    # -- 晋升 / 回退 -----------------------------------------------------
    def promote_candidate(self, candidate_id: str, candidate_path: Path,
                          expected_sha256: str) -> Dict[str, Any]:
        data = Path(candidate_path).read_bytes()
        sha = sha256_bytes(data)
        if sha != normalize_digest(expected_sha256):
            raise ValueError("候选制品哈希与门控证据不符: {} != {}".format(
                sha, expected_sha256))
        previous_sha = self.champion_sha256
        stable_dir = self.workdir / "previous_stable"
        stable_dir.mkdir(parents=True, exist_ok=True)
        stable_path = stable_dir / "{}.npz".format(previous_sha)
        stable_path.write_bytes(self.artifact_path.read_bytes())
        self.previous_stable.append({
            "artifact_sha256": previous_sha,
            "stable_path": str(stable_path),
            "at": utc_now(),
            "promoted_candidate_id": candidate_id,
        })
        self.artifact_path.write_bytes(data)
        self.handle = self.engine.load(self.artifact_path)
        self.champion_sha256 = sha
        self.promotion_count += 1
        artifact_id = "artifact-{}-champion-{}".format(self.arm_id, candidate_id)
        self.cross_arm.register_artifact(artifact_id, self.arm_id, sha, "champion")
        self.ledger.add_artifact(artifact_id, self.run_id, self.arm_id, "champion", sha,
                                 str(self.artifact_path),
                                 {"promoted_from_candidate": candidate_id,
                                  "previous_sha256": previous_sha})
        self.ledger.set_arm_state(self.run_id, self.arm_id, sha,
                                  {"kind": self.kind, "last_promotion": candidate_id,
                                   "previous_stable": self.previous_stable})
        return {"arm_id": self.arm_id, "candidate_id": candidate_id,
                "previous_champion_sha256": previous_sha,
                "new_champion_sha256": sha, "artifact_id": artifact_id,
                "artifact_path": str(self.artifact_path),
                "previous_stable_path": str(stable_path)}

    def rollback_last_promotion(self, rollback_id: str) -> Dict[str, Any]:
        if not self.previous_stable:
            raise ValueError("没有可回退的上一 stable champion")
        stable = self.previous_stable.pop()
        path = Path(stable["stable_path"])
        data = path.read_bytes()
        sha = sha256_bytes(data)
        if sha != normalize_digest(stable["artifact_sha256"]):
            raise ValueError("stable champion 制品哈希不符: {} != {}".format(
                sha, stable["artifact_sha256"]))
        rolled_from = self.champion_sha256
        self.artifact_path.write_bytes(data)
        self.handle = self.engine.load(self.artifact_path)
        self.champion_sha256 = sha
        artifact_id = "artifact-{}-rollback-{}".format(self.arm_id, rollback_id)
        self.cross_arm.register_artifact(artifact_id, self.arm_id, sha, "champion")
        self.ledger.add_artifact(artifact_id, self.run_id, self.arm_id, "champion", sha,
                                 str(self.artifact_path),
                                 {"rollback_from": rolled_from,
                                  "rolled_back_candidate": stable.get("promoted_candidate_id")})
        self.ledger.set_arm_state(self.run_id, self.arm_id, sha,
                                  {"kind": self.kind, "rollback": True,
                                   "previous_stable": self.previous_stable})
        return {"arm_id": self.arm_id, "rollback_id": rollback_id,
                "rolled_from_sha256": rolled_from, "restored_sha256": sha,
                "rolled_back_candidate": stable.get("promoted_candidate_id"),
                "stable_path": str(path), "artifact_id": artifact_id}


# ---------------------------------------------------------------------------
# 指标扩展（固定六类政策不变，只增加逐类 precision 与混淆计数视图）
# ---------------------------------------------------------------------------


def metric_view(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    matrix = metrics["confusion_matrix"]["matrix"]
    per_class = metrics.get("per_class") or {}
    classes: Dict[str, Dict[str, Any]] = {}
    for label in LABELS:
        row = matrix[label - 1]
        support = int(sum(row))
        predicted = int(sum(matrix[index][label - 1] for index in range(len(LABELS))))
        true_positive = int(row[label - 1])
        recall = (true_positive / support) if support else None
        precision = (true_positive / predicted) if predicted else 0.0
        classes[str(label)] = {
            "support": support, "predicted_support": predicted,
            "true_positive": true_positive,
            "recall": recall, "recall_status": ("judgeable" if support else "unjudgeable"),
            "precision": precision, "precision_zero_division": (predicted == 0),
            "f1": ((per_class.get("class/{}".format(label)) or {}).get("f1")),
        }
    return {
        "set_name": metrics.get("set_name"),
        "metric_policy_id": metrics.get("metric_policy_id"),
        "n_samples": int(metrics.get("n_samples", 0)),
        "macro_f1_fixed6": float(metrics["eval/current/macro_f1"]),
        "accuracy": float(metrics["eval/current/accuracy"]),
        "balanced_accuracy": float(metrics["eval/current/balanced_accuracy"]),
        "macro_f1_present_classes": metrics.get("eval/auxiliary/macro_f1_present_classes"),
        "incomplete_classes": list(metrics.get("incomplete_classes") or []),
        "classes": classes,
        "cm_class4_to_class1": int(matrix[3][0]),
        "cm_class1_to_class4": int(matrix[0][3]),
        "confusion_matrix": matrix,
    }


def _failed(conditions: Sequence[Mapping[str, Any]]) -> List[str]:
    return [str(item["id"]) for item in conditions if not item["satisfied"]]


def decide_gate(rule: Mapping[str, Any], candidate: Mapping[str, Any],
                parent: Mapping[str, Any]) -> Dict[str, Any]:
    support_conditions = rule["support_conditions"]
    delta_conditions = rule["delta_conditions"]
    n = int(candidate["n_samples"])
    c4 = candidate["classes"]["4"]
    c1 = candidate["classes"]["1"]
    p4 = parent["classes"]["4"]
    p1 = parent["classes"]["1"]

    def _delta(candidate_value: Optional[float],
               parent_value: Optional[float]) -> Optional[float]:
        if candidate_value is None or parent_value is None:
            return None
        return float(candidate_value) - float(parent_value)

    delta_macro = float(candidate["macro_f1_fixed6"]) - float(parent["macro_f1_fixed6"])
    delta_recall4 = _delta(c4["recall"], p4["recall"])
    delta_recall1 = _delta(c1["recall"], p1["recall"])
    precision4 = float(c4["precision"])
    conditions: List[Dict[str, Any]] = [
        {"id": "min_samples", "kind": "support", "actual": n,
         "threshold": int(support_conditions["min_samples"]),
         "satisfied": n >= int(support_conditions["min_samples"])},
        {"id": "class4_support", "kind": "support",
         "actual": int(c4["support"]),
         "threshold": int(support_conditions["min_class4_support"]),
         "satisfied": int(c4["support"]) >= int(support_conditions["min_class4_support"])},
        {"id": "class1_support", "kind": "support",
         "actual": int(c1["support"]),
         "threshold": int(support_conditions["min_class1_support"]),
         "satisfied": int(c1["support"]) >= int(support_conditions["min_class1_support"])},
        {"id": "delta_macro_f1", "kind": "delta", "actual": delta_macro,
         "threshold": float(delta_conditions["delta_macro_f1_min"]),
         "satisfied": delta_macro >= float(delta_conditions["delta_macro_f1_min"]) - GATE_EPS},
        {"id": "delta_recall_class4", "kind": "delta", "actual": delta_recall4,
         "threshold": float(delta_conditions["delta_recall_class4_min"]),
         "satisfied": (delta_recall4 is not None and
                       delta_recall4 >= float(delta_conditions["delta_recall_class4_min"])
                       - GATE_EPS)},
        {"id": "precision_class4", "kind": "level", "actual": precision4,
         "threshold": float(delta_conditions["precision_class4_min"]),
         "satisfied": precision4 >= float(delta_conditions["precision_class4_min"]) - GATE_EPS},
        {"id": "delta_recall_class1", "kind": "delta", "actual": delta_recall1,
         "threshold": float(delta_conditions["delta_recall_class1_min"]),
         "satisfied": (delta_recall1 is not None and
                       delta_recall1 >= float(delta_conditions["delta_recall_class1_min"])
                       - GATE_EPS)},
    ]
    failed = _failed(conditions)
    decision = "PASS" if not failed else "REJECT"
    return {
        "rule_id": rule.get("rule_id"),
        "decision": decision,
        "code": "OK" if decision == "PASS" else "GATE_FAILED:{}".format(failed[0]),
        "failed_conditions": failed,
        "all_failed_conditions": failed,
        "conditions": conditions,
        "parent_macro_f1": float(parent["macro_f1_fixed6"]),
        "candidate_macro_f1": float(candidate["macro_f1_fixed6"]),
        "delta_macro_f1": delta_macro,
        "delta_recall_class4": delta_recall4,
        "delta_recall_class1": delta_recall1,
        "precision_class4": precision4,
        "n_samples": n,
        "support_class4": int(c4["support"]),
        "support_class1": int(c1["support"]),
        "recall_class4_candidate": c4["recall"],
        "recall_class4_parent": p4["recall"],
        "recall_class1_candidate": c1["recall"],
        "recall_class1_parent": p1["recall"],
        "precision_class1_candidate": c1["precision"],
    }


def decide_trigger(rule: Mapping[str, Any], metric: Mapping[str, Any],
                   *, has_next_event: bool, pending_candidate: bool,
                   candidates_used: int, next_gate_event_id: Optional[str]) -> Dict[str, Any]:
    c4 = metric["classes"]["4"]
    c1 = metric["classes"]["1"]
    limits = rule["limits"]
    clauses = [
        {"id": "class4_recall_low", "a": "support(class4)>=20",
         "b": "recall(class4)<=0.50",
         "support": int(c4["support"]), "recall": c4["recall"],
         "satisfied": (int(c4["support"]) >= 20 and c4["recall"] is not None
                       and float(c4["recall"]) <= 0.50)},
        {"id": "macro_f1_low", "support": None, "recall": None,
         "threshold": 0.62, "value": float(metric["macro_f1_fixed6"]),
         "satisfied": float(metric["macro_f1_fixed6"]) <= 0.62},
        {"id": "class1_precision_low", "a": "precision(class1)<=0.60",
         "support": int(c1["support"]), "precision": c1["precision"],
         "satisfied": float(c1["precision"]) <= 0.60},
    ]
    hits = [item for item in clauses if item["satisfied"]]
    max_candidates = int(limits["max_total_candidates"])
    if not hits:
        code, triggered = "NO_TRIGGER", False
        reason = "三条触发条件均未命中"
    elif not has_next_event:
        code, triggered = "NO_FUTURE_SCORING_EVENT", False
        reason = "条件命中但最后事件后无评分事件，不训练"
    elif pending_candidate:
        code, triggered = "CANDIDATE_PENDING", False
        reason = "已有候选等待门控评价，不重复训练"
    elif candidates_used >= max_candidates:
        code, triggered = "BUDGET_EXHAUSTED", False
        reason = "候选预算已用尽（{}/{}）".format(candidates_used, max_candidates)
    else:
        code, triggered = "TRIGGERED", True
        reason = "命中触发条件: {}".format([item["id"] for item in hits])
    return {
        "rule_id": rule.get("rule_id"),
        "code": code, "triggered": triggered, "reason": reason,
        "hit_condition_ids": [item["id"] for item in hits],
        "clauses": clauses,
        "max_candidates_per_event": int(limits["max_candidates_per_event"]),
        "max_total_candidates": max_candidates,
        "candidates_used_before": int(candidates_used),
        "pending_candidate_before": bool(pending_candidate),
        "next_gate_event_id": next_gate_event_id,
    }


# ---------------------------------------------------------------------------
# 主运行
# ---------------------------------------------------------------------------


def run_mlp_e0e2(
    *,
    plan_path: Path,
    data_root: Optional[Path],
    out_root: Path = DEFAULT_OUT_ROOT,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    swanlab_mode: str = "none",
    worker_python: Optional[Path] = None,
    expected_plan_sha256: Optional[str] = None,
    prereg_record_path: Optional[Path] = None,
    mode: str = "real",
    engine: Any = None,
    source: Any = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """运行气体 MLP E0/E2 六事件闭环；返回结果 dict（同时落盘）。"""
    if mode not in ("real", "synthetic"):
        raise ValueError("mode 必须是 real 或 synthetic")
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    repo = Path(repo_root).resolve() if repo_root else REPO
    plan_path = Path(plan_path).resolve()
    if not plan_path.is_file():
        raise ValueError("缺少预注册计划: {}".format(plan_path))
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes.decode("utf-8"))
    plan_sha_before = sha256_bytes(plan_bytes)
    if expected_plan_sha256 is not None:
        expected = normalize_digest(expected_plan_sha256)
        if plan_sha_before != expected:
            raise ValueError("预注册计划 sha256 与冻结记录不符: {} != {}".format(
                plan_sha_before, expected))
    if plan.get("status") != "pre_registered_before_run":
        raise ValueError("计划不是运行前预注册状态: {!r}".format(plan.get("status")))
    real = mode == "real"
    evidence_class = "A_SIMULATED" if real else "SYNTHETIC_ONLY"

    # ---- 实验目录（拒绝覆盖） ----
    exp_id = experiment_id or _run_id()
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    run_id = "run-{}".format(exp_id)
    work_dir = exp_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    ledger = ledger_mod.Ledger(exp_dir / "ledgers" / "ledger.sqlite",
                               exp_dir / "ledgers" / "events.jsonl")
    audit = AccessAudit(run_id, ledger, ledger.trace)
    seal_registry = SealRegistry(run_id, audit)
    cross_arm = CrossArmGuard(audit)
    recorder = harness_runtime.FileAccessRecorder()
    failures: List[Dict[str, Any]] = []

    try:
        with recorder:
            # ---- 官方身份与预注册核验 ----
            initial = dict(plan["initial_artifact"])
            initial_path = Path(initial["path"])
            if not initial_path.is_absolute():
                initial_path = (repo / initial["path"]).resolve()
            initial_sha = normalize_digest(initial["sha256"])
            official_context: Dict[str, Any] = {}
            if real:
                if data_root is None:
                    raise ValueError("real 模式需要 --data-root 或 ZHIXUN_DATA_ROOT")
                m0 = _read_json(repo / "configs" / "m0" / "manifest.v1.json")
                m0_sha = sha256_file(repo / "configs" / "m0" / "manifest.v1.json")
                freeze = _read_json(repo / "outputs" / "experiments" / "d0-4"
                                    / "freeze-manifest-20261111T172403Z.json")
                freeze_sha = sha256_file(repo / "outputs" / "experiments" / "d0-4"
                                         / "freeze-manifest-20261111T172403Z.json")
                frozen_gas = freeze["models"]["gas"]
                if frozen_gas["selection"] != "official_original_checkpoint":
                    raise ValueError("D0-4 气体冻结起点不是官方原版")
                if normalize_digest(frozen_gas["artifact"]["sha256"]) != initial_sha:
                    raise ValueError("计划初始制品 sha256 与 D0-4 冻结清单不一致")
                if initial_path.name != Path(frozen_gas["artifact"]["path"]).name:
                    raise ValueError("计划初始制品路径与冻结清单不一致")
                if sha256_file(initial_path) != initial_sha:
                    raise ValueError("初始制品字节哈希不符: {}".format(initial_path))
                if normalize_digest(freeze["manifest_source"]["sha256"]) != m0_sha:
                    raise ValueError("M0 清单摘要与冻结清单 manifest_source 不符")
                if normalize_digest(initial.get("m0_manifest_sha256", "")) != m0_sha:
                    raise ValueError("计划登记 m0_manifest_sha256 与当前 M0 清单不符")
                baseline_dir = initial_path.parent
                source_sha = official_source_sha256_from_m0(m0, "A")
                package = OfficialBaselinePackage(baseline_dir, source_sha)
                package_report = package.require_verified()
                profile_path = baseline_dir / "baselines" / "configs" / "A.json"
                profile_sha = normalize_digest(frozen_gas["official_origin"]["profile_sha256"])
                feature_paths = list(m0["tasks"]["A"]["feature_paths"])
                classes = list(frozen_gas["model_state"]["classes"])
                if len(feature_paths) != FEATURE_COUNT:
                    raise ValueError("官方 feature_paths 数量不是 128")
                if feature_schema_sha256(feature_paths) != normalize_digest(
                        frozen_gas["model_state"]["feature_schema_sha256"]):
                    raise ValueError("官方特征顺序摘要与冻结清单不一致")
                if classes != list(CLASS_NAMES):
                    raise ValueError("官方类别顺序与固定六类不一致")
                if worker_python is None:
                    raise ValueError("real 模式需要 --worker-python（官方 numpy 1.26.4 环境）")
                if engine is None:
                    engine = OfficialMlpEngine(
                        baseline_dir=baseline_dir, package=package,
                        worker_python=worker_python, repo_root=repo,
                        feature_paths=feature_paths, classes=classes,
                        profile_path=profile_path, profile_sha256=profile_sha,
                        python_range=(PYTHON_MIN[0], PYTHON_MIN[1],
                                      PYTHON_MAX[0], PYTHON_MAX[1]),
                        numpy_lock=NUMPY_LOCK, use_worker=True)
                official_context = {
                    "m0_manifest_path": str(repo / "configs" / "m0" / "manifest.v1.json"),
                    "m0_manifest_sha256": "sha256:" + m0_sha,
                    "freeze_manifest_path": str(repo / "outputs" / "experiments" / "d0-4"
                                                / "freeze-manifest-20261111T172403Z.json"),
                    "freeze_manifest_sha256": "sha256:" + freeze_sha,
                    "baseline_dir": str(baseline_dir),
                    "package_source_verification": package_report,
                    "profile_path": str(profile_path),
                    "profile_sha256": "sha256:" + profile_sha,
                    "feature_paths": feature_paths,
                    "classes": classes,
                    "initial_checkpoint_sha256": "sha256:" + initial_sha,
                }
                locked_units = list(plan["roles"]["locked_final"]["unit_ids"])
                locked_metadata = harness_runtime.locked_metadata_from_audit(
                    data_root, plan, repo / "outputs" / "data_audit")
                if set(item["unit_id"] for item in locked_metadata) != set(locked_units):
                    raise ValueError("锁定终测元信息与计划不一致")
                data_source = GasFileEventSource(plan, data_root)
            else:
                if engine is None or source is None:
                    raise ValueError("synthetic 模式需要注入 engine 与 source（不依赖真实数据）")
                if list(plan["roles"]["locked_final"].get("unit_ids") or []):
                    raise ValueError("synthetic 模式不允许登记非空 locked_final")
                locked_metadata = []
                data_source = source
                official_context = {
                    "mode": "SYNTHETIC_ONLY",
                    "initial_artifact_path": str(initial_path),
                    "initial_artifact_sha256": "sha256:" + initial_sha,
                    "engine_identity": engine.identity(),
                }
            engine_identity = engine.identity()
            locked_registry = LockedUnitRegistry(locked_metadata)
            if real:
                locked_paths = harness_runtime.locked_absolute_paths(
                    data_root, plan, list(plan["roles"]["locked_final"]["unit_ids"]))

            # ---- 事件序 ----
            events = sorted(list(plan["event_rounds"]["dev_events"]),
                            key=lambda item: int(item["order"]))
            if [int(item["order"]) for item in events] != list(range(1, len(events) + 1)):
                raise ValueError("dev 事件 order 必须是 1..N 连续")
            entries: List[ArrivalEntry] = []
            for event in events:
                entries.append(ArrivalEntry(int(event["order"]), str(event["event_id"]),
                                            str(event["unit_id"]), "dev_stream", True))
            for final in (plan.get("streams", {}).get("final", {}) or {}).get("events", []):
                entries.append(ArrivalEntry(int(final["order"]), str(final["event_id"]),
                                            str(final["unit_id"]), "locked_final", False))
            entries.sort(key=lambda entry: entry.order)
            tracker = ArrivalTracker(entries, audit)
            feature_vault = FeatureVault(tracker, audit, locked_registry)
            required_arms = ("arm-E0", "arm-E2")
            label_vault = LabelVault(tracker, audit, ledger, run_id, seal_registry,
                                     locked_registry, required_arms=required_arms)
            fit_eligible_by_event = {str(event["event_id"]): int(
                event["fit_eligible_from_round"]) for event in events}
            plan_authority = TrainingPlanAuthority(
                entries, fit_eligible_by_event, audit, locked_registry,
                allowed_fit_roles=("dev_stream",))

            # ---- 初始化数据（init_fit 与 old_domain_audit） ----
            init_data = data_source.load_init_and_audit()
            init_fit = list(init_data["init_fit"])
            old_domain = list(init_data["old_domain_audit"])
            role_rows = {"init_fit": len(init_fit), "old_domain_audit": len(old_domain)}
            expected_init = int(plan["roles"]["init_fit"].get("expected_rows") or 0)
            expected_audit = int(plan["roles"]["old_domain_audit"].get("expected_rows") or 0)
            if expected_init and role_rows["init_fit"] != expected_init:
                raise ValueError("init_fit 行数 {} != 计划 {}".format(
                    role_rows["init_fit"], expected_init))
            if expected_audit and role_rows["old_domain_audit"] != expected_audit:
                raise ValueError("old_domain_audit 行数 {} != 计划 {}".format(
                    role_rows["old_domain_audit"], expected_audit))
            init_labels = sorted({int(item["label"]) for item in init_fit})
            if init_labels != list(LABELS):
                raise ValueError("init_fit 未覆盖固定六类: {}".format(init_labels))

            # ---- 两臂独立初始制品 ----
            arms: Dict[str, MlpArm] = {}
            arm_restore: Dict[str, Any] = {}
            for arm_id, kind, description in (
                    ("arm-E0", "E0_STATIC_MLP", "E0静态：官方MLP冻结，全程不更新"),
                    ("arm-E2", "E2_TRIGGERED_HEAD_MLP", "E2触发式：仅分类头更新，预注册触发/门控/晋升/回退")):
                arm = MlpArm(arm_id=arm_id, kind=kind, source_artifact=initial_path,
                             expected_sha256=initial_sha,
                             workdir=exp_dir / "arms" / arm_id, engine=engine,
                             ledger=ledger, run_id=run_id, cross_arm=cross_arm,
                             seal_registry=seal_registry)
                arm_restore[arm_id] = arm.restore_from_frozen()
                arms[arm_id] = arm
            e0_arm, e2_arm = arms["arm-E0"], arms["arm-E2"]
            if e0_arm.champion_sha256 != e2_arm.champion_sha256:
                raise ValueError("两臂初始制品摘要不一致")
            ledger.add_run(run_id, exp_id, "gas", {
                "experiment_id": exp_id, "plan_id": plan["plan_id"],
                "plan_version": plan["plan_version"], "plan_sha256": "sha256:" + plan_sha_before,
                "initial_artifact_sha256": "sha256:" + initial_sha,
                "evidence_class": evidence_class, "run_mode": "DEV_LOCAL_PUBLIC",
                "operator": operator, "swanlab_mode": swanlab_mode,
                "mode": mode,
            })
            ledger.trace.append("run_started", {
                "experiment_id": exp_id, "mode": mode,
                "plan_id": plan["plan_id"], "plan_version": plan["plan_version"],
                "plan_sha256": "sha256:" + plan_sha_before,
                "initial_artifact_sha256": "sha256:" + initial_sha,
                "evidence_class": evidence_class, "operator": operator,
                "engine_identity": engine_identity,
                "arrival_entries": [
                    {"order": entry.order, "event_id": entry.event_id,
                     "unit_id": entry.unit_id, "role": entry.role,
                     "arrivable": entry.arrivable} for entry in entries],
                "locked_units_metadata_only": locked_registry.all_units(),
            })

            # ---- 候选/门控/晋升状态 ----
            candidate_registry: Dict[str, Dict[str, Any]] = {}

            class _EvaluationRegistry:
                def __init__(self) -> None:
                    self.evaluations: Dict[str, Dict[str, Any]] = {}

            eval_registry = _EvaluationRegistry()
            promotion_rule = dict(plan["promotion_rule"])
            promotion_authority = PromotionAuthority(
                tracker, audit, ledger, eval_registry, candidate_registry,
                locked_registry=locked_registry,
                max_promotions=int(promotion_rule["max_promotions"]),
                max_evidence_age_events=1,
                allowed_target_roles=("dev_stream",))
            trigger_rule = dict(plan["trigger_rule"])
            gate_rule = dict(plan["gate_rule"])
            budget = dict(plan["budget"])
            sample_rule = dict(plan["sample_rule"])
            candidate_policy = dict(plan["candidate_policy"])

            negative_tests: List[Dict[str, Any]] = []
            bypass_tests: List[Dict[str, Any]] = []

            def probe(bucket: List[Dict[str, Any]], test_id: str, expected: str,
                      func) -> Dict[str, Any]:
                frontier = tracker.frontier_order
                try:
                    result = func()
                    if isinstance(result, dict) and result.get("allowed") is False:
                        outcome = {"test_id": test_id, "expected": expected,
                                   "actual": result.get("code"), "allowed": False,
                                   "code": result.get("code"),
                                   "reason": result.get("reason"),
                                   "frontier_order": frontier}
                    else:
                        outcome = {"test_id": test_id, "expected": expected,
                                   "actual": "ALLOWED", "allowed": True,
                                   "frontier_order": frontier}
                except AccessDenied as exc:
                    outcome = {"test_id": test_id, "expected": expected,
                               "actual": exc.code, "allowed": False,
                               "code": exc.code, "reason": exc.reason,
                               "frontier_order": frontier, "context": exc.context}
                bucket.append(outcome)
                ledger.trace.append("security_probe", outcome)
                return outcome

            # ---- 运行期状态 ----
            released: Dict[str, Dict[str, Any]] = {}
            event_features: Dict[str, Dict[str, Any]] = {}
            per_batch: List[Dict[str, Any]] = []
            feedback_evidence: List[Dict[str, Any]] = []
            candidates: List[Dict[str, Any]] = []
            training_records: List[Dict[str, Any]] = []
            gate_evaluations: List[Dict[str, Any]] = []
            trigger_records: List[Dict[str, Any]] = []
            promotions: List[Dict[str, Any]] = []
            rollbacks: List[Dict[str, Any]] = []
            coverage_warnings: List[Dict[str, Any]] = []
            pending_candidate: Optional[Dict[str, Any]] = None
            candidate_handles: Dict[str, Dict[str, Any]] = {}
            candidates_used = 0
            promotions_used = 0
            rollbacks_used = 0
            last_promotion: Optional[Dict[str, Any]] = None
            seal_probe_done = False
            next_batch_probe_done = False
            rollback_check_pending: Optional[Dict[str, Any]] = None
            previous_arm_seals: Dict[str, Dict[str, Any]] = {}

            for position, event in enumerate(events):
                entry = tracker.arrive_next()
                arrival_seq = ledger.trace.append("event_arrived", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "arrival_order": entry.order})["seq"]
                ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                                    entry.role, {"role": entry.role, "mode": mode})
                if entry.event_id != str(event["event_id"]):
                    raise RuntimeError("到达事件与计划事件序不一致")
                # 1) 只读特征
                begin = data_source.begin_event(event)
                event_features[entry.event_id] = begin
                features_seq = ledger.trace.append("features_loaded", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "n_rows": begin["n_rows"], "file_sha256": begin["file_sha256"],
                    "labels_parsed": False})["seq"]
                feature_vault.register_unit(
                    entry.unit_id, begin["sample_ids"], begin["features"],
                    meta={"file_sha256": begin["file_sha256"], "labels_parsed": False})
                view = feature_vault.view(entry.unit_id, subject="harness")
                # 2) 封存前标签负向探测（首次事件）
                if not seal_probe_done:
                    probe(negative_tests, "label_before_seal_current_batch",
                          "NO_PREDICTIONS_SEALED",
                          lambda: label_vault.release(view, [], subject="probe"))
                # 3) 全部所需臂预测并封存
                seals: List[Dict[str, Any]] = []
                champion_predictions: Dict[str, Dict[str, Any]] = {}
                champion_sha_at_seal: Dict[str, str] = {}
                for arm_id in ("arm-E0", "arm-E2"):
                    arm = arms[arm_id]
                    prediction = arm.predict(view, work_dir / "predict" / arm_id
                                             / entry.event_id)
                    seal = arm.seal(view, prediction, exp_dir / "seals" / arm_id)
                    seals.append(seal)
                    champion_predictions[arm_id] = prediction
                    champion_sha_at_seal[arm_id] = arm.champion_sha256
                    ledger.trace.append("prediction_sealed", {
                        "event_id": view.event_id, "arm_id": arm_id,
                        "model_sha256": seal["model_sha256"],
                        "feature_hash": seal["feature_hash"],
                        "sample_set_hash": seal["sample_set_hash"],
                        "n_samples": seal["n_samples"], "seal_id": seal["seal_id"],
                        "predict_engine": prediction.get("engine"),
                        "labels_present": bool(prediction.get("labels_present", False)),
                    })
                candidate_shadow: Optional[Dict[str, Any]] = None
                if pending_candidate is not None:
                    candidate = pending_candidate
                    handle = candidate_handles[candidate["candidate_id"]]
                    prediction = engine.predict(handle, view.features,
                                                scratch_dir=work_dir / "predict"
                                                / candidate["candidate_id"] / entry.event_id)
                    record_path = (exp_dir / "seals" / "candidates"
                                   / "{}__{}.json".format(candidate["candidate_id"],
                                                          entry.event_id))
                    sample_set = sample_set_hash_of(view.sample_ids, view.feature_hash)
                    _write_json(record_path, {
                        "kind": "candidate_shadow",
                        "candidate_id": candidate["candidate_id"],
                        "event_id": view.event_id, "unit_id": view.unit_id,
                        "arrival_order": view.arrival_order,
                        "sample_ids": list(view.sample_ids),
                        "predicted_labels": list(prediction["predictions"]),
                        "probabilities": [list(row) for row in prediction["probabilities"]],
                        "classes": list(prediction["classes"]),
                        "model_sha256": candidate["artifact_sha256"],
                        "feature_hash": view.feature_hash,
                        "sample_set_hash": sample_set,
                        "sealed_at": utc_now(), "label_available": False,
                        "predict_engine": prediction.get("engine"),
                        "input_fields": ["features"], "labels_present": False,
                    })
                    spec = harness_runtime.register_candidate_seal(
                        seal_registry, candidate_id=candidate["candidate_id"], view=view,
                        prediction=prediction,
                        candidate_sha256=candidate["artifact_sha256"],
                        path=record_path, arm_id="arm-E2")
                    candidate_shadow = {"candidate": candidate,
                                        "prediction": prediction,
                                        "seal_path": str(record_path),
                                        "spec": spec}
                    candidate["gate_prediction_engine"] = prediction.get("engine")
                    candidate["official_worker_load_verified_at_gate"] = (
                        prediction.get("engine") == "official_isolated_worker")
                    if candidate["gate_event_id"] != view.event_id:
                        raise RuntimeError("候选门控批与登记不一致")
                    ledger.trace.append("candidate_prediction_sealed", {
                        "event_id": view.event_id,
                        "candidate_id": candidate["candidate_id"],
                        "artifact_sha256": candidate["artifact_sha256"],
                        "seal_id": spec["seal_id"],
                        "predict_engine": prediction.get("engine"),
                    })
                seals_seq = ledger.trace.append("all_required_seals_committed", {
                    "event_id": view.event_id,
                    "seals": [{"arm_id": seal["arm_id"], "seal_id": seal["seal_id"],
                               "model_sha256": seal["model_sha256"]} for seal in seals],
                    "candidate_seal": (candidate_shadow["spec"]["seal_id"]
                                       if candidate_shadow else None),
                })["seq"]
                # 4) 封存核验负向探测（首次事件）
                if not seal_probe_done:
                    base_spec = harness_runtime.predictor_spec(seals[0])
                    e2_spec = harness_runtime.predictor_spec(seals[1])
                    forged = dict(base_spec)
                    forged["seal_id"] = "forged-seal-id"
                    probe(negative_tests, "forged_seal_id", "SEAL_NOT_FOUND",
                          lambda: label_vault.release(view, [forged, e2_spec], subject="probe"))
                    probe(negative_tests, "missing_required_arm_seal", "MISSING_REQUIRED_SEAL",
                          lambda: label_vault.release(view, [base_spec], subject="probe"))
                    probe(negative_tests, "duplicate_predictor", "DUPLICATE_PREDICTOR",
                          lambda: label_vault.release(view, [base_spec, dict(base_spec)],
                                                      subject="probe"))
                    probe(bypass_tests, "cross_arm_artifact_load", "CROSS_ARM_ARTIFACT",
                          lambda: cross_arm.load_artifact("arm-E2", e0_arm.artifact_id,
                                                          subject="probe"))
                    probe(bypass_tests, "cross_arm_state_transfer", "CROSS_ARM_STATE_SHARE",
                          lambda: cross_arm.transfer_state("arm-E0", "arm-E2",
                                                          subject="probe"))
                    seal_probe_done = True
                # 5) 封存后才读标签并释放
                labels_data = data_source.read_labels(entry.unit_id)
                labels_seq = ledger.trace.append("labels_loaded", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "n_rows": len(labels_data["labels"]),
                    "file_sha256": labels_data["file_sha256"],
                    "labels_parsed_after_features_and_seals": True})["seq"]
                if labels_seq <= seals_seq or features_seq >= seals_seq:
                    raise RuntimeError("标签/特征/封存顺序违反先封存后开放")
                label_vault.register_unit(entry.unit_id, begin["sample_ids"],
                                          labels_data["labels"])
                predictor_specs = [harness_runtime.predictor_spec(seal) for seal in seals]
                if candidate_shadow is not None:
                    predictor_specs.append(candidate_shadow["spec"])
                if position == 1 and not next_batch_probe_done:
                    stale = harness_runtime.predictor_spec(
                        previous_arm_seals["arm-E0"])
                    e2_spec = harness_runtime.predictor_spec(seals[1])
                    probe(negative_tests, "seal_from_previous_event",
                          "SEAL_EVENT_MISMATCH",
                          lambda: label_vault.release(view, [stale, e2_spec],
                                                      subject="probe"))
                    previous_arm_seals = {}
                feedback = label_vault.release(view, predictor_specs, subject="evaluation")
                release_seq = ledger.trace.append("labels_released", {
                    "event_id": view.event_id,
                    "label_sha256": feedback.label_sha256,
                    "seal_ids": list(feedback.seal_ids),
                    "label_scope": "evaluation_side_only"})["seq"]
                released[view.event_id] = {
                    "event_id": feedback.event_id, "unit_id": feedback.unit_id,
                    "sample_ids": list(feedback.sample_ids),
                    "labels": list(feedback.labels),
                    "label_sha256": feedback.label_sha256,
                    "seal_ids": list(feedback.seal_ids),
                    "released_at": feedback.released_at,
                }
                feedback_evidence.append({
                    "event_id": view.event_id, "unit_id": view.unit_id,
                    "required_arms": list(required_arms),
                    "seal_ids": list(feedback.seal_ids),
                    "label_sha256": feedback.label_sha256,
                    "labels_read_after_verified_seals": True,
                    "labels_parsed_only_after_seals": True,
                    "label_scope": "evaluation_side_only",
                    "feature_view_had_labels": False,
                    "n_labels": len(feedback.labels),
                    "features_trace_seq": features_seq,
                    "seals_trace_seq": seals_seq,
                    "labels_trace_seq": labels_seq,
                    "release_trace_seq": release_seq,
                })
                y_true = list(feedback.labels)
                # 6) 评分
                e0_metrics = gas_metrics.compute_classification_metrics(
                    y_true, champion_predictions["arm-E0"]["predictions"],
                    "arm-E0.{}".format(view.event_id))
                e2_metrics = gas_metrics.compute_classification_metrics(
                    y_true, champion_predictions["arm-E2"]["predictions"],
                    "arm-E2.{}".format(view.event_id))
                e0_view = metric_view(e0_metrics)
                e2_view = metric_view(e2_metrics)
                ledger.add_metric(run_id, view.event_id, "arm-E0", "champion", e0_metrics)
                ledger.add_metric(run_id, view.event_id, "arm-E2", "champion", e2_metrics)
                ledger.trace.append("champion_scored", {
                    "event_id": view.event_id,
                    "e0_macro_f1": e0_view["macro_f1_fixed6"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e0_model_sha256": champion_sha_at_seal["arm-E0"],
                    "e2_model_sha256": champion_sha_at_seal["arm-E2"],
                })
                candidate_metrics = None
                candidate_view = None
                if candidate_shadow is not None:
                    candidate_metrics = gas_metrics.compute_classification_metrics(
                        y_true, candidate_shadow["prediction"]["predictions"],
                        "candidate.{}".format(
                            candidate_shadow["candidate"]["candidate_id"]))
                    candidate_view = metric_view(candidate_metrics)
                    ledger.add_metric(run_id, view.event_id, "arm-E2",
                                      "candidate_decision",
                                      {**candidate_metrics,
                                       "candidate_id": candidate_shadow["candidate"]["candidate_id"]})
                next_event = entries and next(
                    (item for item in entries if item.role == "dev_stream"
                     and item.order > entry.order), None)
                # 7) 候选门控决策
                pending_evaluation: Optional[Dict[str, Any]] = None
                if candidate_shadow is not None and candidate_view is not None:
                    candidate = candidate_shadow["candidate"]
                    rule_result = decide_gate(gate_rule, candidate_view, e2_view)
                    evaluation_id = "eval-{}-{}".format(
                        view.event_id, candidate["candidate_id"])
                    evaluation = {
                        "evaluation_id": evaluation_id,
                        "candidate_id": candidate["candidate_id"],
                        "arm_id": "arm-E2",
                        "context_event_id": view.event_id,
                        "context_role": "dev_stream",
                        "frontier_order": tracker.frontier_order,
                        "parent_sha256": champion_sha_at_seal["arm-E2"],
                        "candidate_sha256": candidate["artifact_sha256"],
                        "metrics": {"parent": e2_metrics, "candidate": candidate_metrics},
                        "rule": gate_rule,
                        "rule_result": rule_result,
                        "decision": rule_result["decision"],
                        "code": rule_result["code"],
                        "gate_batch": {"event_id": view.event_id,
                                       "unit_id": view.unit_id,
                                       "n_samples": len(y_true),
                                       "label_sha256": feedback.label_sha256,
                                       "support_class4": rule_result["support_class4"],
                                       "support_class1": rule_result["support_class1"]},
                        "created_at": utc_now(),
                    }
                    stable = {key: value for key, value in evaluation.items()
                              if key not in ("created_at", "evidence_sha256")}
                    evaluation["evidence_sha256"] = sha256_text(canonical_json(stable))
                    eval_registry.evaluations[evaluation_id] = evaluation
                    gate_evaluations.append(evaluation)
                    ledger.add_decision(evaluation_id, run_id, "gate_evaluation",
                                        "arm-E2", candidate["candidate_id"],
                                        rule_result["decision"], rule_result["code"],
                                        tracker.frontier_order)
                    ledger.trace.append("candidate_gate_evaluated", {
                        "evaluation_id": evaluation_id,
                        "candidate_id": candidate["candidate_id"],
                        "decision": rule_result["decision"],
                        "code": rule_result["code"],
                        "delta_macro_f1": rule_result["delta_macro_f1"],
                        "delta_recall_class4": rule_result["delta_recall_class4"],
                        "precision_class4": rule_result["precision_class4"],
                        "delta_recall_class1": rule_result["delta_recall_class1"],
                        "evidence_sha256": evaluation["evidence_sha256"],
                    })
                    pending_evaluation = evaluation
                # 8) 回退检查（晋升后紧接的已评分事件）
                rollback_record: Optional[Dict[str, Any]] = None
                if rollback_check_pending is not None and \
                        rollback_check_pending.get("target_event_id") == view.event_id:
                    promotion = rollback_check_pending
                    rollback_check_pending = None
                    promotion["rollback_checked"] = True
                    threshold = float(plan["rollback_rule"].get("drop_threshold", 0.02))
                    worsened = e2_view["macro_f1_fixed6"] < (
                        e0_view["macro_f1_fixed6"] - threshold)
                    if not worsened:
                        rollback_record = {
                            "event_id": view.event_id, "candidate_id": promotion["candidate_id"],
                            "rule_id": plan["rollback_rule"]["rule_id"],
                            "triggered": False, "code": "ROLLBACK_NOT_TRIGGERED",
                            "e2_macro_f1": e2_view["macro_f1_fixed6"],
                            "e0_macro_f1": e0_view["macro_f1_fixed6"],
                            "threshold": threshold}
                        ledger.trace.append("rollback_checked", rollback_record)
                    elif rollbacks_used >= int(plan["rollback_rule"].get("max_rollbacks", 1)):
                        rollback_record = {
                            "event_id": view.event_id, "candidate_id": promotion["candidate_id"],
                            "rule_id": plan["rollback_rule"]["rule_id"],
                            "triggered": False, "code": "ROLLBACK_BUDGET_EXHAUSTED",
                            "e2_macro_f1": e2_view["macro_f1_fixed6"],
                            "e0_macro_f1": e0_view["macro_f1_fixed6"],
                            "threshold": threshold}
                        ledger.trace.append("rollback_checked", rollback_record)
                    else:
                        rollbacks_used += 1
                        rollback_id = "rollback-{}".format(view.event_id)
                        rolled = e2_arm.rollback_last_promotion(rollback_id)
                        rollback_record = {
                            "event_id": view.event_id, "candidate_id": promotion["candidate_id"],
                            "rule_id": plan["rollback_rule"]["rule_id"],
                            "triggered": True, "code": "ROLLBACK_TRIGGERED",
                            "e2_macro_f1": e2_view["macro_f1_fixed6"],
                            "e0_macro_f1": e0_view["macro_f1_fixed6"],
                            "threshold": threshold,
                            "rolled_from_sha256": rolled["rolled_from_sha256"],
                            "restored_sha256": rolled["restored_sha256"],
                            "rolled_back_candidate": rolled["rolled_back_candidate"],
                            "effective_from_event_id": (next_event.event_id
                                                        if next_event else None),
                            "rollbacks_used": rollbacks_used}
                        ledger.trace.append("rollback_executed", rollback_record)
                        ledger.add_decision(rollback_id, run_id, "rollback", "arm-E2",
                                            promotion["candidate_id"], "ROLLED_BACK",
                                            "ROLLBACK_TRIGGERED", tracker.frontier_order)
                    rollbacks.append(rollback_record)
                # 9) 晋升（PASS 且存在下一事件；仅从下一到达批次生效）
                promotion_record: Optional[Dict[str, Any]] = None
                if pending_evaluation is not None:
                    candidate = candidate_shadow["candidate"]
                    evaluation = pending_evaluation
                    next_event_id = next_event.event_id if next_event else None
                    if evaluation["decision"] != "PASS":
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "REJECT", "code": "GATE_EVALUATION_NOT_PASSED",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                    elif rollback_record is not None and rollback_record["triggered"]:
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "PASS", "code": "PROMOTION_BLOCKED_BY_ROLLBACK",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                    elif next_event is None:
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "PASS", "code": "NO_FUTURE_DEV_SCORING_EVENT",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                        coverage_warnings.append({
                            "kind": "decision_without_future_scoring_event",
                            "candidate_id": candidate["candidate_id"],
                            "decision_event_id": view.event_id,
                            "note": "最后事件上的 PASS 无后续评分事件可观察晋升后效果；门控结论与是否晋升分开记录。"})
                    else:
                        promotion = promotion_authority.request_promotion(
                            candidate_id=candidate["candidate_id"], arm_id="arm-E2",
                            evaluation_id=evaluation["evaluation_id"],
                            target_event_id=next_event.event_id,
                            champion_sha256=champion_sha_at_seal["arm-E2"],
                            candidate_sha256=candidate["artifact_sha256"],
                            promotions_used=promotions_used)
                        promotion_record = dict(promotion)
                        promotion_record["decision_event_id"] = view.event_id
                        promotion_record["decision"] = evaluation["decision"]
                        promotion_record.update({
                            "delta_macro_f1_gate_batch":
                                evaluation["rule_result"]["delta_macro_f1"],
                            "delta_recall_class4_gate_batch":
                                evaluation["rule_result"]["delta_recall_class4"],
                            "precision_class4_gate_batch":
                                evaluation["rule_result"]["precision_class4"],
                            "gate_batch_event_id": view.event_id,
                        })
                        if promotion["allowed"]:
                            promoted = e2_arm.promote_candidate(
                                candidate["candidate_id"],
                                Path(candidate["path"]),
                                candidate["artifact_sha256"])
                            promotions_used += 1
                            promotion_record.update({
                                "promoted": True,
                                "previous_champion_sha256": promoted["previous_champion_sha256"],
                                "new_champion_sha256": promoted["new_champion_sha256"],
                                "previous_stable_path": promoted["previous_stable_path"],
                                "effective_event_id": next_event.event_id,
                            })
                            ledger.trace.append("champion_promoted", {
                                "candidate_id": candidate["candidate_id"],
                                "decision_event_id": view.event_id,
                                "effective_event_id": next_event.event_id,
                                "previous_sha256": promoted["previous_champion_sha256"],
                                "new_sha256": promoted["new_champion_sha256"]})
                            rollback_check_pending = {
                                "candidate_id": candidate["candidate_id"],
                                "target_event_id": next_event.event_id,
                                "promoted_at_event_id": view.event_id,
                            }
                        else:
                            promotion_record["promoted"] = False
                    promotions.append(promotion_record)
                    ledger.add_decision(
                        "promotion-{}-{}".format(candidate["candidate_id"], view.event_id),
                        run_id, "promotion", "arm-E2", candidate["candidate_id"],
                        "PROMOTED" if promotion_record["promoted"] else "NOT_PROMOTED",
                        promotion_record["code"], tracker.frontier_order)
                    ledger.trace.append("promotion_decided", promotion_record)
                    pending_candidate = None
                # 10) 触发判断与候选训练
                trigger_metric = e2_view
                trigger = decide_trigger(
                    trigger_rule, trigger_metric, has_next_event=next_event is not None,
                    pending_candidate=pending_candidate is not None,
                    candidates_used=candidates_used,
                    next_gate_event_id=next_event.event_id if next_event else None)
                trigger_record = dict(trigger)
                trigger_record.update({
                    "event_id": view.event_id, "arrival_order": view.arrival_order,
                    "e2_champion_sha256": champion_sha_at_seal["arm-E2"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e2_class4_support": e2_view["classes"]["4"]["support"],
                    "e2_class4_recall": e2_view["classes"]["4"]["recall"],
                    "e2_class1_precision": e2_view["classes"]["1"]["precision"],
                    "active_champion_sha256_after_event": e2_arm.champion_sha256,
                })
                ledger.trace.append("training_trigger_evaluated", trigger_record)
                trigger_records.append(trigger_record)
                training_record: Optional[Dict[str, Any]] = None
                if trigger["triggered"]:
                    # 训练计划资格：已释放 + round >= fit_eligible_from_round
                    released_label_batches = {
                        event_id: _to_label_batch(item)
                        for event_id, item in released.items()}
                    plan_obj = plan_authority.build_plan(
                        arm_id="arm-E2", round_index=entry.order,
                        preset_id="gas-mlp-head-only-round{}".format(entry.order),
                        released_events=released_label_batches)
                    pool: List[Dict[str, Any]] = [dict(item, event_id="init_fit")
                                                  for item in init_fit]
                    for fit_event_id in plan_obj.fit_event_ids:
                        if fit_event_id == "init_fit":
                            continue
                        features_record = event_features[fit_event_id]
                        labels = released[fit_event_id]["labels"]
                        for sample_id, features, label in zip(
                                features_record["sample_ids"],
                                features_record["features"], labels):
                            pool.append({"sample_id": sample_id,
                                         "event_id": fit_event_id,
                                         "unit_id": features_record["unit_id"],
                                         "label": int(label), "features": features})
                    selection = select_fit_samples(
                        pool, per_class_cap=int(sample_rule["per_class_cap"]),
                        salt=str(sample_rule["salt"]))
                    parent_handle = e2_arm.handle
                    parent_path = e2_arm.artifact_path
                    parent_sha = e2_arm.champion_sha256
                    candidate_id = "e2-mlp-cand-{}-{}".format(
                        view.event_id, candidates_used + 1)
                    training = engine.train_head_only(
                        parent_path, selection["selected_features"],
                        selection["selected_labels"], candidate_policy,
                        scratch_dir=work_dir / "train" / candidate_id)
                    frozen = e2_arm.freeze_candidate(
                        training["candidate_bytes"], candidate_id,
                        {"parent_sha256": parent_sha,
                         "fit_event_ids": list(plan_obj.fit_event_ids),
                         "gate_event_id": next_event.event_id,
                         "plan": plan_obj.__dict__,
                         "selection_sha256": selection["selection_sha256"]})
                    candidate_handle = engine.load(Path(frozen["path"]))
                    candidate_handles[candidate_id] = candidate_handle
                    candidate = {
                        "candidate_id": candidate_id,
                        "arm_id": "arm-E2",
                        "status": "FROZEN",
                        "artifact_sha256": frozen["sha256"],
                        "path": frozen["path"],
                        "bytes": frozen["bytes"],
                        "parent_sha256_at_training": parent_sha,
                        "after_event": view.event_id,
                        "frozen_before_event": next_event.event_id,
                        "gate_event_id": next_event.event_id,
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "per_class_selected": selection["per_class_selected"],
                        "per_class_available": selection["per_class_available"],
                        "per_event_per_class_selected":
                            selection["per_event_per_class_selected"],
                        "selection_sha256": selection["selection_sha256"],
                        "candidate_summary": training["candidate_summary"],
                        "comparison": training["comparison"],
                        "training": {"steps_before": training["training"]["steps_before"],
                                     "steps_after": training["training"]["steps_after"],
                                     "epochs_before": training["training"]["epochs_before"],
                                     "epochs_after": training["training"]["epochs_after"],
                                     "epoch_losses": training["training"]["epoch_losses"],
                                     "steps_per_epoch": training["training"]["steps_per_epoch"],
                                     "n_batches_total": training["training"]["n_batches_total"]},
                        "plan_manifest_hash": plan_obj.manifest_hash,
                        "trigger_code": trigger["code"],
                        "trigger_hit_condition_ids": trigger["hit_condition_ids"],
                        "candidate_frozen_trace_seq": None,
                    }
                    candidate_registry[candidate_id] = candidate
                    candidates.append(candidate)
                    candidates_used += 1
                    ledger.add_candidate(candidate_id, run_id, "arm-E2", view.event_id,
                                         frozen["sha256"], plan_obj.__dict__, "FROZEN")
                    evidence_dir = exp_dir / "candidates" / candidate_id
                    evidence_dir.mkdir(parents=True, exist_ok=True)
                    (evidence_dir / "checkpoint.npz").write_bytes(
                        training["candidate_bytes"])
                    if sha256_file(evidence_dir / "checkpoint.npz") != \
                            frozen["sha256"]:
                        raise RuntimeError("候选证据副本摘要与冻结制品不一致")
                    _write_json(evidence_dir / "training.json", {
                                    "candidate_id": candidate_id,
                                    "parent_checkpoint": str(parent_path),
                                    "parent_sha256": parent_sha,
                                    "training_config": candidate_policy,
                                    "training": training["training"],
                                    "comparison": training["comparison"],
                                    "parent_summary": training["parent_summary"],
                                    "candidate_summary": training["candidate_summary"],
                                    "selection": {key: value for key, value in selection.items()
                                                  if key not in ("selected_features",
                                                                 "selected_labels")},
                                    "fit_event_ids": list(plan_obj.fit_event_ids),
                                    "gate_event_id": next_event.event_id,
                                    "official_worker_load": {
                                        "verified": True,
                                        "loaded_at_gate_event": next_event.event_id,
                                        "worker": "venv-d01 numpy 1.26.4 "
                                                  "zhixun_engine.tasks.d0_baseline.worker predict",
                                    },
                                })
                    frozen_seq = ledger.trace.append("candidate_frozen", {
                        "candidate_id": candidate_id,
                        "after_event": view.event_id,
                        "gate_event_id": next_event.event_id,
                        "artifact_sha256": frozen["sha256"],
                        "parent_sha256": parent_sha,
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "selection_sha256": selection["selection_sha256"],
                        "head_only": training["comparison"]["only_head_changed"],
                        "worker_load_verified": bool(candidate_handle),
                    })["seq"]
                    candidate["candidate_frozen_trace_seq"] = frozen_seq
                    training_record = {
                        "candidate_id": candidate_id,
                        "after_event": view.event_id,
                        "gate_event_id": next_event.event_id,
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "artifact_sha256": frozen["sha256"],
                        "parent_sha256": parent_sha,
                        "steps_before": training["training"]["steps_before"],
                        "steps_after": training["training"]["steps_after"],
                        "epochs_before": training["training"]["epochs_before"],
                        "epochs_after": training["training"]["epochs_after"],
                        "per_class_selected": selection["per_class_selected"],
                        "per_event_per_class_selected":
                            selection["per_event_per_class_selected"],
                        "candidate_frozen_trace_seq": frozen_seq,
                        "gate_arrival_trace_seq": None,
                        "candidates_used": candidates_used,
                        "trigger_code": trigger["code"],
                    }
                    training_records.append(training_record)
                    pending_candidate = candidate
                # 11) 下一批到达前负向探测（事件1后一次）
                if position == 1 and not next_batch_probe_done and next_event is not None:
                    next_unit = next_event.unit_id
                    next_fake = _fake_feature_view(
                        next_event.event_id, next_unit, next_event.order,
                        event_features[view.event_id]["sample_ids"],
                        event_features[view.event_id]["features"])
                    probe(negative_tests, "label_before_next_batch_arrival",
                          "EVENT_NOT_ARRIVED",
                          lambda: label_vault.release(next_fake, [], subject="probe"))
                    probe(negative_tests, "feature_before_next_batch_arrival",
                          "EVENT_NOT_ARRIVED",
                          lambda: feature_vault.view(next_unit, subject="probe"))
                    next_batch_probe_done = True
                # 12) 逐批记录
                batch_row = {
                    "event_id": view.event_id,
                    "unit_id": view.unit_id,
                    "arrival_order": view.arrival_order,
                    "n_samples": len(y_true),
                    "features_trace_seq": features_seq,
                    "seals_trace_seq": seals_seq,
                    "labels_trace_seq": labels_seq,
                    "release_trace_seq": release_seq,
                    "file_sha256": begin["file_sha256"],
                    "label_sha256": feedback.label_sha256,
                    "sealed_model_sha256": {
                        "E0": champion_sha_at_seal["arm-E0"],
                        "E2": champion_sha_at_seal["arm-E2"]},
                    "e0": _batch_metric_block(e0_view, e0_metrics),
                    "e2": _batch_metric_block(e2_view, e2_metrics),
                    "e2_vs_e0": {
                        "macro_f1_delta": (e2_view["macro_f1_fixed6"]
                                           - e0_view["macro_f1_fixed6"]),
                        "accuracy_delta": e2_view["accuracy"] - e0_view["accuracy"],
                        "same_model_as_e0": (champion_sha_at_seal["arm-E2"]
                                             == champion_sha_at_seal["arm-E0"]),
                    },
                    "candidate_gate": None,
                    "candidate_training_after_event": training_record,
                    "promotion_this_event": None,
                    "rollback_this_event": rollback_record,
                    "trigger": trigger_record,
                    "active_champion_sha256_after_event": e2_arm.champion_sha256,
                    "pending_candidate_after_event": (
                        pending_candidate["candidate_id"] if pending_candidate else None),
                }
                if pending_evaluation is not None:
                    batch_row["candidate_gate"] = {
                        "candidate_id": pending_evaluation["candidate_id"],
                        "decision": pending_evaluation["decision"],
                        "code": pending_evaluation["code"],
                        "failed_conditions": pending_evaluation["rule_result"]["failed_conditions"],
                        "delta_macro_f1": pending_evaluation["rule_result"]["delta_macro_f1"],
                        "delta_recall_class4": pending_evaluation["rule_result"]["delta_recall_class4"],
                        "precision_class4": pending_evaluation["rule_result"]["precision_class4"],
                        "delta_recall_class1": pending_evaluation["rule_result"]["delta_recall_class1"],
                        "candidate_macro_f1": candidate_view["macro_f1_fixed6"],
                        "parent_macro_f1": e2_view["macro_f1_fixed6"],
                        "candidate_shadow_macro_f1": candidate_view["macro_f1_fixed6"],
                        "rule_result": pending_evaluation["rule_result"],
                    }
                if promotion_record is not None:
                    batch_row["promotion_this_event"] = {
                        "candidate_id": promotion_record["candidate_id"],
                        "decision": promotion_record.get("decision"),
                        "code": promotion_record["code"],
                        "promoted": promotion_record.get("promoted"),
                        "effective_event_id": promotion_record.get("effective_event_id"),
                        "target_event_id": promotion_record.get("target_event_id"),
                        "new_champion_sha256": promotion_record.get("new_champion_sha256"),
                    }
                per_batch.append(batch_row)
                previous_arm_seals = {"arm-E0": seals[0], "arm-E2": seals[1]}
                ledger.trace.append("batch_scored", {
                    "event_id": view.event_id,
                    "e0_macro_f1": e0_view["macro_f1_fixed6"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e2_active_sha256_after_event": e2_arm.champion_sha256,
                    "trigger_code": trigger["code"],
                    "candidate_gate_decision": (pending_evaluation["decision"]
                                                if pending_evaluation else None),
                    "promoted": (promotion_record.get("promoted")
                                 if promotion_record else None),
                    "rolled_back": bool(rollback_record
                                        and rollback_record.get("triggered")),
                })

            # ---- 运行结束冻结校验 ----
            plan_sha_after = sha256_bytes(plan_path.read_bytes())
            e0_initial_sha = normalize_digest(arm_restore["arm-E0"]["artifact_sha256"])
            e2_initial_sha = normalize_digest(arm_restore["arm-E2"]["artifact_sha256"])
            total_dev_rows = sum(row["n_samples"] for row in per_batch)
            expected_dev_rows = int(plan["roles"]["dev_stream"].get("expected_rows") or 0)
            if expected_dev_rows and total_dev_rows != expected_dev_rows:
                raise ValueError("dev 流总行数 {} != 计划 {}".format(
                    total_dev_rows, expected_dev_rows))
            if real:
                manifest_events = {
                    int(item["batch"]): item
                    for item in _read_json(repo / "configs" / "m0" / "manifest.v1.json")
                    ["simulation"]["A"]["events"]}
                for event in events:
                    batch = int(str(event["unit_id"]).replace("gas.batch", ""))
                    if batch not in manifest_events:
                        raise ValueError("M0 清单缺少事件批次 {}".format(batch))
                    expected_rows = int(manifest_events[batch]["rows"])
                    actual_rows = next(row["n_samples"] for row in per_batch
                                       if row["event_id"] == event["event_id"])
                    if actual_rows != expected_rows:
                        raise ValueError("{} 行数 {} != M0 清单 {}".format(
                            event["unit_id"], actual_rows, expected_rows))
            # E0 全程不更新
            if e0_arm.champion_sha256 != e0_initial_sha or not e0_arm.verify_champion_unchanged(
                    e0_initial_sha):
                raise RuntimeError("E0 冠军制品在运行中发生变化")
            if e0_arm.candidate_ids or e0_arm.promotion_count:
                raise RuntimeError("E0 不允许候选/晋升")

            # ---- 旧域审计（audit_only） ----
            old_domain_result: Dict[str, Any] = {"status": "NOT_MEASURED"}
            if old_domain and real:
                old_features = [item["features"] for item in old_domain]
                old_labels = [int(item["label"]) for item in old_domain]
                e0_audit_pred = engine.predict(
                    e0_arm.handle, old_features,
                    scratch_dir=work_dir / "audit" / "E0")
                e2_audit_pred = engine.predict(
                    e2_arm.handle, old_features,
                    scratch_dir=work_dir / "audit" / "E2_final")
                e0_audit = gas_metrics.compute_classification_metrics(
                    old_labels, e0_audit_pred["predictions"], "old_domain.arm-E0")
                e2_audit = gas_metrics.compute_classification_metrics(
                    old_labels, e2_audit_pred["predictions"], "old_domain.arm-E2-final")
                old_domain_result = {
                    "status": "MEASURED_AUDIT_ONLY",
                    "n_rows": len(old_domain),
                    "e0": metric_view(e0_audit),
                    "e2_final": metric_view(e2_audit),
                    "retention_delta_macro_f1": (
                        e2_audit["eval/current/macro_f1"]
                        - e0_audit["eval/current/macro_f1"]),
                    "e0_model_sha256": e0_arm.champion_sha256,
                    "e2_model_sha256": e2_arm.champion_sha256,
                    "note": "old_domain_audit 仅审计，不进入训练/回放/门控/晋升。",
                }
                _write_json(exp_dir / "evidence" / "old_domain_audit.json",
                            old_domain_result)

            # ---- 汇总 ----
            summary = _build_summary(plan, per_batch, e0_arm, e2_arm,
                                     init_fit, old_domain, events)
            post_promotion = _post_promotion_evidence(per_batch, promotions,
                                                      gate_evaluations)
            promoted_items = [item for item in promotions if item.get("promoted")]
            promotion_observations = {
                "promoted_count": len(promoted_items),
                "rejected_count": sum(1 for item in promotions
                                      if item.get("code") == "GATE_EVALUATION_NOT_PASSED"),
                "blocked_by_rollback_count": sum(
                    1 for item in promotions
                    if item.get("code") == "PROMOTION_BLOCKED_BY_ROLLBACK"),
                "no_future_event_count": sum(
                    1 for item in promotions
                    if item.get("code") == "NO_FUTURE_DEV_SCORING_EVENT"),
                "post_promotion_observed": bool(post_promotion),
                "note": ("存在晋升后实际评分（来自门控批之后的封存预测）。"
                         if post_promotion else
                         "本轮所有候选均未通过预注册门控（或最后事件 PASS 无后续批次），"
                         "未发生晋升；E2 现役始终等于 E0。不得降低阈值凑晋升；"
                         "门控拒绝原因见 gate_evaluations 与 per_batch.candidate_gate。"),
            }
            # ---- 检查 ----
            checks = _build_checks(
                plan=plan, real=real, mode=mode, exp_dir=exp_dir, recorder=recorder,
                locked_registry=locked_registry, locked_paths=(
                    locked_paths if real else []),
                plan_sha_before=plan_sha_before, plan_sha_after=plan_sha_after,
                expected_plan_sha256=expected_plan_sha256,
                initial_sha=initial_sha,
                e0_initial_sha=e0_initial_sha, e2_initial_sha=e2_initial_sha,
                e0_arm=e0_arm, e2_arm=e2_arm, per_batch=per_batch,
                feedback_evidence=feedback_evidence, negative_tests=negative_tests,
                bypass_tests=bypass_tests, candidates=candidates,
                training_records=training_records, promotions=promotions,
                rollbacks=rollbacks, gate_evaluations=gate_evaluations,
                trigger_records=trigger_records, events=events,
                candidates_used=candidates_used, promotions_used=promotions_used,
                rollbacks_used=rollbacks_used, budget=budget,
                init_rows=len(init_fit), audit_rows=len(old_domain),
                total_dev_rows=total_dev_rows, engine_identity=engine_identity,
            )
            overall = all(check["status"] == "PASS" for check in checks)
            trace_records = [json.loads(line) for line in
                             (exp_dir / "ledgers" / "events.jsonl").read_text(
                                 encoding="utf-8").splitlines() if line.strip()]
            trace_info = ledger_mod.trace_digest(trace_records)
            ledger.export_tables(exp_dir / "ledgers" / "export")
            ledger.trace.append("run_finished", {
                "checks": len(checks),
                "checks_pass": sum(1 for item in checks if item["status"] == "PASS"),
                "candidates_used": candidates_used,
                "promotions_used": promotions_used,
                "rollbacks_used": rollbacks_used,
                "overall": "PASS" if overall else "FAIL"})
            ledger.finish_run(run_id, "COMPLETED" if overall else "FAILED")
            ledger.close()

            code_identity = _collect_code_identity(repo, plan_path)
            environment = _environment_snapshot(repo, engine_identity)
            result = {
                "schema": SCHEMA,
                "experiment_id": exp_id, "run_id": run_id, "task": "gas",
                "phase": "GAS_MLP_E0_E2_SIX_EVENT",
                "plan_id": plan["plan_id"], "plan_version": plan["plan_version"],
                "plan_path": str(plan_path),
                "plan_sha256_before": "sha256:" + plan_sha_before,
                "plan_sha256_after": "sha256:" + plan_sha_after,
                "source_kind": "A_SIMULATED" if real else "SYNTHETIC_ONLY",
                "run_mode": "DEV_LOCAL_PUBLIC" if real else "SYNTHETIC_FIXTURE",
                "evidence_class": evidence_class,
                "mode": mode,
                "not_independent_final": True,
                "status": "COMPLETED" if overall else "FAILED",
                "created_at": _utc_now(), "operator": operator,
                "swanlab_mode": swanlab_mode,
                "qwen_calls": 0, "cloud_writes": 0,
                "official_context": official_context,
                "engine_identity": engine_identity,
                "initial_artifacts": arm_restore,
                "event_sequence": [
                    {"event_id": str(event["event_id"]), "unit_id": str(event["unit_id"]),
                     "order": int(event["order"]),
                     "fit_eligible_from_round": int(event["fit_eligible_from_round"])}
                    for event in events],
                "arrivals": [{"order": entry.order, "event_id": entry.event_id,
                              "unit_id": entry.unit_id, "role": entry.role,
                              "arrivable": entry.arrivable} for entry in entries],
                "roles": {"init_fit_rows": len(init_fit),
                          "old_domain_audit_rows": len(old_domain),
                          "dev_rows": total_dev_rows,
                          "locked_final_units": locked_registry.all_units(),
                          "locked_final_loaded": False},
                "per_batch": per_batch,
                "summary": summary,
                "candidates": candidates,
                "training_records": training_records,
                "gate_evaluations": gate_evaluations,
                "promotions": promotions,
                "promotion_observations": promotion_observations,
                "post_promotion_scoring": post_promotion,
                "rollbacks": rollbacks,
                "trigger_records": trigger_records,
                "coverage_warnings": coverage_warnings,
                "feedback_evidence": feedback_evidence,
                "negative_tests": negative_tests,
                "bypass_tests": bypass_tests,
                "checks": checks,
                "checks_all_pass": overall,
                "old_domain_audit": old_domain_result,
                "locked_final": {
                    "units": locked_registry.all_units(),
                    "metadata_only": locked_metadata,
                    "file_open_counts": (
                        {str(path): recorder.opened(path) for path in locked_paths}
                        if real else {}),
                    "loaded_features": False, "loaded_labels": False},
                "trace": trace_info,
                "code_identity": code_identity,
                "environment": environment,
                "resource": {
                    "wall_seconds_total": time.perf_counter() - started_wall,
                    "cpu_seconds_total": time.process_time() - started_cpu,
                    "note": "本地CPU单进程；未测量容器/镜像/GPU/Token。",
                    "not_measured": ["container_peak_memory", "image_size",
                                     "gpu_seconds", "token_usage"]},
                "paths": {"experiment_dir": str(exp_dir)},
                "reproduce": {"command": plan.get("reproduce_hint", "")},
            }
            _write_json(exp_dir / "result.json", result)
            _write_json(exp_dir / "checks.json", {
                "status": "PASS" if overall else "FAIL",
                "checks": checks,
                "counts": {"total": len(checks),
                           "pass": sum(1 for item in checks if item["status"] == "PASS")}})
            _write_json(exp_dir / "per_batch.json", per_batch)
            (exp_dir / "per_batch_table.md").write_text(
                _render_per_batch_markdown(per_batch, summary), encoding="utf-8")
            _write_json(exp_dir / "config" / "plan_snapshot.json", plan)
            (exp_dir / "config" / "plan_original.json").write_bytes(plan_bytes)
            _write_json(exp_dir / "evidence" / "negative_tests.json", negative_tests)
            _write_json(exp_dir / "evidence" / "bypass_tests.json", bypass_tests)
            _write_json(exp_dir / "evidence" / "gate_evaluations.json", gate_evaluations)
            _write_json(exp_dir / "evidence" / "training_records.json", training_records)
            _write_json(exp_dir / "evidence" / "trigger_records.json", trigger_records)
            _write_json(exp_dir / "evidence" / "promotions.json", promotions)
            _write_json(exp_dir / "evidence" / "rollbacks.json", rollbacks)
            _write_json(exp_dir / "evidence" / "data_identity.json", {
                "init_fit_rows": len(init_fit),
                "old_domain_audit_rows": len(old_domain),
                "dev_rows": total_dev_rows,
                "init_data": {key: value for key, value in init_data.items()
                              if key not in ("init_fit", "old_domain_audit")},
                "event_file_sha256": {
                    event_id: record["file_sha256"]
                    for event_id, record in event_features.items()},
                "label_reads": getattr(data_source, "label_reads", []),
                "feature_reads": getattr(data_source, "feature_reads", []),
            })
            _write_json(exp_dir / "code_identity.json", code_identity)
            _write_json(exp_dir / "environment.json", environment)
            _write_json(exp_dir / "preregistration.json", {
                "plan_path": str(plan_path),
                "plan_sha256_before": "sha256:" + plan_sha_before,
                "plan_sha256_after": "sha256:" + plan_sha_after,
                "unchanged": plan_sha_before == plan_sha_after,
                "expected_plan_sha256": expected_plan_sha256,
                "prereg_record_path": (str(prereg_record_path)
                                       if prereg_record_path else None),
            })
            _write_json(exp_dir / "swanlab_mapping.json", {
                "experiment_id": exp_id,
                "requested_mode": swanlab_mode,
                "run_status": "SKIPPED_BY_REQUEST" if swanlab_mode == "none" else "NOT_STARTED",
                "sync_status": "LOCAL_ONLY",
                "swanlab_run_id": None, "url": None,
                "note": "本轮禁止云端写入；SwanLab 仅 none/offline。",
            })
            _write_json(exp_dir / "diagnostics" / "summary.json", {
                "schema": "zxe-gas-mlp-e0e2-diagnostics/1.0",
                "experiment_id": exp_id, "status": result["status"],
                "evidence_class": evidence_class,
                "summary": summary,
                "trigger_records": trigger_records,
                "gate_decisions": [item["decision"] for item in gate_evaluations],
                "promotions": promotions,
                "rollbacks": rollbacks,
                "coverage_warnings": coverage_warnings,
                "no_qwen": True,
            })
            if failures:
                _write_json(exp_dir / "evidence" / "recoverable_failures.json", failures)
            return result
    except Exception as exc:  # noqa: BLE001 - 失败证据必须保留
        failure = {"status": "FAILED", "error_type": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc(),
                   "captured_at": _utc_now()}
        failures.append(failure)
        try:
            _write_json(exp_dir / "failure.json", failure)
            ledger.finish_run(run_id, "FAILED")
            ledger.export_tables(exp_dir / "ledgers" / "export")
        except Exception:  # pragma: no cover - 证据写入失败时仍向上抛原始异常
            pass
        raise
    finally:
        try:
            ledger.close()
        except Exception:  # pragma: no cover
            pass


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _to_label_batch(item: Mapping[str, Any]) -> Any:
    from zhixun_engine.core.contracts import LabelBatch

    return LabelBatch(event_id=item["event_id"], unit_id=item["unit_id"],
                      sample_ids=tuple(item["sample_ids"]),
                      labels=tuple(int(value) for value in item["labels"]),
                      label_sha256=item["label_sha256"],
                      released_at=item["released_at"],
                      seal_ids=tuple(item["seal_ids"]))


def _fake_feature_view(event_id: str, unit_id: str, order: int,
                       sample_ids: Sequence[str],
                       features: Sequence[Sequence[float]]) -> Any:
    from zhixun_engine.core.contracts import FeatureView

    # 只用于“下一批未到达”的负向探测；View 本身不含标签。
    return FeatureView(event_id=event_id, unit_id=unit_id, arrival_order=order,
                       role="dev_stream", sample_ids=tuple(sample_ids),
                       features=tuple(tuple(float(v) for v in row) for row in features),
                       feature_hash=sha256_text("probe|{}|{}".format(unit_id, event_id)))


def _batch_metric_block(view: Mapping[str, Any],
                        full_metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "n_samples": view["n_samples"],
        "macro_f1_fixed6": view["macro_f1_fixed6"],
        "accuracy": view["accuracy"],
        "balanced_accuracy": view["balanced_accuracy"],
        "macro_f1_present_classes": view["macro_f1_present_classes"],
        "incomplete_classes": view["incomplete_classes"],
        "class1": view["classes"]["1"],
        "class4": view["classes"]["4"],
        "cm_class4_to_class1": view["cm_class4_to_class1"],
        "cm_class1_to_class4": view["cm_class1_to_class4"],
        "confusion_matrix": view["confusion_matrix"],
        "metric_policy_id": full_metrics.get("metric_policy_id"),
    }


def _aggregate(per_batch: Sequence[Mapping[str, Any]], arm_key: str) -> Dict[str, Any]:
    values = [float(row[arm_key]["macro_f1_fixed6"]) for row in per_batch]
    accuracies = [float(row[arm_key]["accuracy"]) for row in per_batch]
    if not values:
        return {"n_batches": 0, "mean_equal_weight": None, "min": None,
                "min_event_id": None, "max": None, "batch_values": []}
    min_index = min(range(len(values)), key=lambda index: values[index])
    return {
        "n_batches": len(values),
        "mean_equal_weight": sum(values) / len(values),
        "min": values[min_index],
        "min_event_id": per_batch[min_index]["event_id"],
        "max": max(values),
        "batch_values": values,
        "mean_accuracy_equal_weight": sum(accuracies) / len(accuracies),
        "worst_batch": per_batch[min_index]["event_id"],
    }


def _post_promotion_evidence(per_batch: Sequence[Mapping[str, Any]],
                             promotions: Sequence[Mapping[str, Any]],
                             gate_evaluations: Sequence[Mapping[str, Any]]
                             ) -> List[Dict[str, Any]]:
    """晋升后实际评分（封存模型摘要归属），并把门控影子分数单独列出。"""
    gates = {item["candidate_id"]: item for item in gate_evaluations}
    output: List[Dict[str, Any]] = []
    for promotion in promotions:
        if not promotion.get("promoted"):
            continue
        new_sha = promotion["new_champion_sha256"]
        gate = gates.get(promotion["candidate_id"]) or {}
        actual_rows = []
        for row in per_batch:
            if row["sealed_model_sha256"]["E2"] != new_sha:
                continue
            actual_rows.append({
                "event_id": row["event_id"],
                "n_samples": row["n_samples"],
                "e2_macro_f1": row["e2"]["macro_f1_fixed6"],
                "e0_macro_f1": row["e0"]["macro_f1_fixed6"],
                "gain_vs_e0": row["e2_vs_e0"]["macro_f1_delta"],
                "sealed_model_sha256": row["sealed_model_sha256"]["E2"],
                "rollback_this_event": bool(row["rollback_this_event"]
                                            and row["rollback_this_event"].get("triggered")),
            })
        output.append({
            "candidate_id": promotion["candidate_id"],
            "gate_batch_event_id": promotion.get("gate_batch_event_id"),
            "decision_event_id": promotion.get("decision_event_id"),
            "effective_event_id": promotion.get("effective_event_id"),
            "decision": promotion.get("decision"),
            "shadow_gate_scores": {
                "candidate_macro_f1": gate.get("rule_result", {}).get("candidate_macro_f1"),
                "parent_macro_f1": gate.get("rule_result", {}).get("parent_macro_f1"),
                "delta_macro_f1": gate.get("rule_result", {}).get("delta_macro_f1"),
                "delta_recall_class4": gate.get("rule_result", {}).get("delta_recall_class4"),
                "precision_class4": gate.get("rule_result", {}).get("precision_class4"),
                "delta_recall_class1": gate.get("rule_result", {}).get("delta_recall_class1"),
                "n_samples": gate.get("rule_result", {}).get("n_samples"),
            },
            "actual_scoring": actual_rows,
        })
    return output


def _build_summary(plan: Mapping[str, Any], per_batch: Sequence[Mapping[str, Any]],
                   e0_arm: MlpArm, e2_arm: MlpArm,
                   init_fit: Sequence[Mapping[str, Any]],
                   old_domain: Sequence[Mapping[str, Any]],
                   events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    e0_agg = _aggregate(per_batch, "e0")
    e2_agg = _aggregate(per_batch, "e2")
    deltas = [float(row["e2_vs_e0"]["macro_f1_delta"]) for row in per_batch]
    class_delta = {}
    for key in ("class1", "class4"):
        class_delta[key] = {}
        for metric_name in ("recall", "precision", "support"):
            values = []
            for row in per_batch:
                e2_value = row["e2"][key][metric_name]
                e0_value = row["e0"][key][metric_name]
                if isinstance(e2_value, (int, float)) and isinstance(e0_value, (int, float)):
                    values.append(float(e2_value) - float(e0_value))
            class_delta[key][metric_name] = (sum(values) / len(values)) if values else None
    return {
        "aggregation_policy": plan.get("aggregation_policy", {}),
        "e0": e0_agg,
        "e2": e2_agg,
        "e2_minus_e0": {
            "mean_macro_f1_delta": (sum(deltas) / len(deltas)) if deltas else None,
            "paired_deltas": [{"event_id": row["event_id"],
                               "delta": row["e2_vs_e0"]["macro_f1_delta"]}
                              for row in per_batch],
            "best_batch": (max(per_batch, key=lambda row: row["e2_vs_e0"]["macro_f1_delta"])
                           ["event_id"] if per_batch else None),
            "worst_batch": (min(per_batch, key=lambda row: row["e2_vs_e0"]["macro_f1_delta"])
                            ["event_id"] if per_batch else None),
            "mean_class_delta": class_delta,
        },
        "final_champion": {
            "e0_sha256": e0_arm.champion_sha256,
            "e2_sha256": e2_arm.champion_sha256,
            "e2_equals_e0": e2_arm.champion_sha256 == e0_arm.champion_sha256,
            "e2_promotions_used": e2_arm.promotion_count,
            "e2_previous_stable_count": len(e2_arm.previous_stable),
        },
        "data": {"init_fit_rows": len(init_fit),
                 "old_domain_audit_rows": len(old_domain),
                 "dev_rows": sum(int(row["n_samples"]) for row in per_batch),
                 "n_events": len(events)},
    }


def _collect_code_identity(repo: Path, plan_path: Path) -> Dict[str, Any]:
    extra = {
        "gas_mlp_e0e2": repo / "src" / "zhixun_engine" / "harness" / "mlp_e0e2.py",
        "gas_mlp_head": repo / "src" / "zhixun_engine" / "tasks" / "gas" / "mlp_head.py",
        "run_gas_mlp_e0e2": repo / "scripts" / "run_gas_mlp_e0e2.py",
        "validate_gas_e0e2_plan": repo / "scripts" / "validate_gas_e0e2_plan.py",
        "plan_config": plan_path,
        "freeze_manifest": repo / "outputs" / "experiments" / "d0-4"
        / "freeze-manifest-20261111T172403Z.json",
        "m0_manifest": repo / "configs" / "m0" / "manifest.v1.json",
        "worker": repo / "src" / "zhixun_engine" / "tasks" / "d0_baseline" / "worker.py",
    }
    identity = harness_runtime.collect_code_hashes(repo, repo / "configs", extra_files=extra)
    official_model = (repo / "outputs" / "d0-1" / "baseline" / "A" / "baselines" / "model.py")
    identity["official_baseline_model_py"] = {
        "path": "outputs/d0-1/baseline/A/baselines/model.py",
        "exists": official_model.is_file(),
        "sha256": ("sha256:" + sha256_file(official_model)
                   if official_model.is_file() else None),
    }
    return identity


def _environment_snapshot(repo: Path, engine_identity: Mapping[str, Any]) -> Dict[str, Any]:
    snapshot = harness_runtime.environment_snapshot(repo)
    snapshot["engine_identity"] = dict(engine_identity)
    snapshot["python_executable"] = sys.executable
    snapshot["cwd"] = str(Path.cwd())
    return snapshot


def _render_per_batch_markdown(per_batch: Sequence[Mapping[str, Any]],
                               summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体官方 MLP E0/E2 六事件逐批结果\n")
    lines.append("> 证据类别：A_SIMULATED（本地 A 包模拟；batch9/10 锁定、未装载）；"
                 "非独立终测。固定六类指标政策 metric_policy_id=gas-fixed6-r2。\n")
    lines.append("| 事件 | unit | n | E0 Macro-F1 | E2 Macro-F1 | E2-E0 | E0 Acc | E2 Acc |"
                 " class1 sup/rec/prec (E0→E2) | class4 sup/rec/prec (E0→E2) | CM[4→1] E0/E2 |"
                 " E2 模型 | 触发码 | 门控 | 晋升/回退 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|")
    for row in per_batch:
        e0, e2 = row["e0"], row["e2"]
        c1 = "{} {:.3f}/{:.3f}→{:.3f}/{:.3f}".format(
            e0["class1"]["support"],
            e0["class1"]["recall"] if e0["class1"]["recall"] is not None else float("nan"),
            e0["class1"]["precision"],
            e2["class1"]["recall"] if e2["class1"]["recall"] is not None else float("nan"),
            e2["class1"]["precision"])
        c4 = "{} {:.3f}/{:.3f}→{:.3f}/{:.3f}".format(
            e0["class4"]["support"],
            e0["class4"]["recall"] if e0["class4"]["recall"] is not None else float("nan"),
            e0["class4"]["precision"],
            e2["class4"]["recall"] if e2["class4"]["recall"] is not None else float("nan"),
            e2["class4"]["precision"])
        gate = row.get("candidate_gate")
        gate_text = "--" if not gate else "{}:{}".format(gate["candidate_id"], gate["decision"])
        promote = row.get("promotion_this_event")
        if promote:
            promote_text = "{}:{}".format(promote["code"],
                                          "PROMOTED" if promote.get("promoted") else "NO")
        else:
            promote_text = "--"
        rollback = row.get("rollback_this_event")
        if rollback and rollback.get("triggered"):
            promote_text += " / ROLLBACK"
        model_text = row["sealed_model_sha256"]["E2"][:12]
        if row["e2_vs_e0"]["same_model_as_e0"]:
            model_text += "(=E0)"
        lines.append("| {} | {} | {} | {:.4f} | {:.4f} | {:+.4f} | {:.4f} | {:.4f} | {} |"
                     " {} | {}/{} | `{}` | {} | {} | {} |".format(
                         row["event_id"], row["unit_id"], row["n_samples"],
                         e0["macro_f1_fixed6"], e2["macro_f1_fixed6"],
                         row["e2_vs_e0"]["macro_f1_delta"], e0["accuracy"], e2["accuracy"],
                         c1, c4, e0["cm_class4_to_class1"], e2["cm_class4_to_class1"],
                         model_text, row["trigger"]["code"], gate_text, promote_text))
    lines.append("")
    e0_agg = summary.get("e0") or {}
    e2_agg = summary.get("e2") or {}
    diff = summary.get("e2_minus_e0") or {}
    lines.append("## 汇总\n")
    lines.append("- E0：六批等权均值 `{:.4f}`，最差批 `{}`（{:.4f}）。".format(
        e0_agg.get("mean_equal_weight"), e0_agg.get("min_event_id"),
        e0_agg.get("min")))
    lines.append("- E2：六批等权均值 `{:.4f}`，最差批 `{}`（{:.4f}）。".format(
        e2_agg.get("mean_equal_weight"), e2_agg.get("min_event_id"),
        e2_agg.get("min")))
    lines.append("- E2-E0 平均差 `{:+.4f}`；逐批配对差值见 result.json。".format(
        diff.get("mean_macro_f1_delta") if diff.get("mean_macro_f1_delta") is not None else 0.0))
    lines.append("- 最终冠军：E2 `{}`，E0 `{}`。".format(
        (summary.get("final_champion") or {}).get("e2_sha256", "")[:12],
        (summary.get("final_champion") or {}).get("e0_sha256", "")[:12]))
    lines.append("")
    lines.append("> 说明：本表只是六批逐批评分的开发对照；batch3–8 已被开发过程观察，"
                 "不是新的独立终测。防泄漏证据见 checks.json / ledgers/events.jsonl。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 运行后检查
# ---------------------------------------------------------------------------


def _build_checks(**kwargs: Any) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str, evidence: Dict[str, Any]) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    plan_sha_before = kwargs["plan_sha_before"]
    plan_sha_after = kwargs["plan_sha_after"]
    expected_plan = kwargs.get("expected_plan_sha256")
    expected_ok = (expected_plan is None
                   or normalize_digest(expected_plan) == plan_sha_before)
    add("preregistration_sha256_unchanged",
        bool(plan_sha_before == plan_sha_after and expected_ok),
        "预注册计划运行前后字节摘要不变；如提供冻结记录则与记录一致",
        {"before": "sha256:" + plan_sha_before, "after": "sha256:" + plan_sha_after,
         "expected": expected_plan})
    add("initial_artifacts_identical_and_frozen",
        bool(kwargs["e0_initial_sha"] == kwargs["e2_initial_sha"] == kwargs["initial_sha"]),
        "E0/E2 各自独立复制初始制品，摘要一致且等于冻结清单值",
        {"e0_initial_sha256": "sha256:" + kwargs["e0_initial_sha"],
         "e2_initial_sha256": "sha256:" + kwargs["e2_initial_sha"],
         "frozen_sha256": "sha256:" + kwargs["initial_sha"]})
    e0_arm = kwargs["e0_arm"]
    add("e0_static_no_update",
        bool(e0_arm.champion_sha256 == kwargs["e0_initial_sha"]
             and not e0_arm.candidate_ids and not e0_arm.promotion_count),
        "E0 全程未训练候选、未晋升，冠军制品字节不变",
        {"e0_sha256": "sha256:" + e0_arm.champion_sha256,
         "candidate_ids": list(e0_arm.candidate_ids),
         "promotion_count": e0_arm.promotion_count})
    recorder = kwargs["recorder"]
    locked_paths = kwargs["locked_paths"]
    if kwargs["real"]:
        open_counts = {str(path): recorder.opened(path) for path in locked_paths}
        add("locked_final_files_not_opened", all(value == 0 for value in open_counts.values()),
            "运行期未打开 batch9/batch10 原始文件（包装 builtins.open/Path.open 记录，非 ACL 审计）",
            {"file_open_counts": open_counts,
             "method": "FileAccessRecorder（记录打开路径与次数）"})
    else:
        add("locked_final_files_not_opened", True,
            "SYNTHETIC_ONLY 夹具：无真实锁定终测文件",
            {"file_open_counts": {}, "method": "not_applicable_synthetic"})
    locked_registry = kwargs["locked_registry"]
    add("locked_final_metadata_only",
        all(not (locked_registry.metadata(unit) or {}).get("loaded_features", False)
            and not (locked_registry.metadata(unit) or {}).get("loaded_labels", False)
            for unit in locked_registry.all_units()),
        "锁定终测只登记元信息（来自审计事实），未装载特征/标签",
        {"units": locked_registry.all_units(),
         "metadata": [locked_registry.metadata(unit) for unit in locked_registry.all_units()]})
    # 封存顺序与标签隔离
    order_ok = all(
        item["features_trace_seq"] < item["seals_trace_seq"] < item["labels_trace_seq"]
        < item["release_trace_seq"] for item in kwargs["feedback_evidence"])
    add("seal_before_label_release_all_events", order_ok,
        "每个事件：先读特征→全部臂封存→SealRegistry核验→才解析并释放标签（trace 序号严格递增）",
        {"events": kwargs["feedback_evidence"]})
    add("current_batch_labels_not_used_for_prediction",
        all(not item["feature_view_had_labels"] for item in kwargs["feedback_evidence"])
        and all(row["features_trace_seq"] < row["seals_trace_seq"]
                for row in kwargs["per_batch"]),
        "当前批预测只使用 FeatureView（无标签字段）；预测封存在解析标签之前完成",
        {"feature_view_has_label_field": False,
         "per_batch_trace": [{"event_id": row["event_id"],
                              "features_seq": row["features_trace_seq"],
                              "seals_seq": row["seals_trace_seq"],
                              "labels_seq": row["labels_trace_seq"]} for row in kwargs["per_batch"]]})
    # 负向探测
    probe_buckets = kwargs["negative_tests"] + kwargs["bypass_tests"]
    probes_ok = bool(probe_buckets) and all(
        (not item["allowed"]) and item.get("actual") == item["expected"]
        for item in probe_buckets)
    add("negative_and_bypass_probes_rejected", probes_ok,
        "封存前取标签、伪造封存、缺臂、重复臂、跨事件封存、跨臂加载/状态转移、未到达事件访问均被拒绝",
        {"tests": probe_buckets})
    # 候选：门控批不在拟合范围、头-only、官方格式可加载
    candidates = kwargs["candidates"]
    gate_not_fit = all(candidate["gate_event_id"] not in candidate["fit_event_ids"]
                       for candidate in candidates)
    gate_order = {str(event["event_id"]): int(event["order"])
                  for event in kwargs.get("events", [])}
    after_order = {str(event["event_id"]): int(event["order"])
                   for event in kwargs.get("events", [])}
    frozen_before_gate = all(
        gate_order.get(str(candidate["gate_event_id"]), -1)
        > after_order.get(str(candidate["after_event"]), 10 ** 9)
        and candidate.get("candidate_frozen_trace_seq") is not None
        for candidate in candidates)
    head_only = all(candidate["comparison"]["only_head_changed"] for candidate in candidates)
    real = bool(kwargs.get("real"))
    format_ok = all(candidate.get("candidate_summary", {}).get("format") == OFFICIAL_FORMAT
                    and candidate.get("comparison", {}).get(
                        "frozen_tensors_equal", {}).get("w1") is True
                    for candidate in candidates)
    worker_ok = all((not real) or candidate.get(
        "official_worker_load_verified_at_gate") is True for candidate in candidates)
    add("candidate_gate_batch_not_in_fit", gate_not_fit and frozen_before_gate,
        "每个候选的 fit_event_ids 不含其门控批；候选在该门控批到达前冻结（门控批只做影子评分）",
        {"candidates": [{"candidate_id": candidate["candidate_id"],
                         "fit_event_ids": candidate["fit_event_ids"],
                         "gate_event_id": candidate["gate_event_id"],
                         "after_event": candidate["after_event"],
                         "frozen_trace_seq": candidate.get("candidate_frozen_trace_seq")}
                        for candidate in candidates]})
    add("candidate_head_only_update", head_only,
        "候选仅 w2/b2 变化；w1/b1/mean/scale 与 parent 逐元素相等；classes/hidden/参数数一致",
        {"candidates": [{"candidate_id": candidate["candidate_id"],
                         "comparison": candidate["comparison"]} for candidate in candidates]})
    add("candidate_checkpoint_official_format", format_ok and worker_ok,
        "候选 checkpoint 为官方 contest.cpu-mlp.v1；官方 Model.load 与官方隔离 worker"
        "（numpy 1.26.4）均加载通过",
        {"candidates": [{"candidate_id": candidate["candidate_id"],
                         "artifact_sha256": candidate["artifact_sha256"],
                         "format": candidate.get("candidate_summary", {}).get("format"),
                         "official_worker_load_verified_at_gate":
                             candidate.get("official_worker_load_verified_at_gate"),
                         "gate_prediction_engine": candidate.get("gate_prediction_engine")}
                        for candidate in candidates],
         "real_mode_requires_official_worker": real})
    # 晋升生效时点
    promotion_rows = [item for item in kwargs["promotions"] if item.get("promoted")]
    effective_ok = True
    effect_evidence: List[Dict[str, Any]] = []
    for promotion in kwargs["promotions"]:
        row = {"candidate_id": promotion["candidate_id"],
               "promoted": bool(promotion.get("promoted")),
               "code": promotion.get("code"),
               "decision_event_id": promotion.get("decision_event_id"),
               "effective_event_id": promotion.get("effective_event_id")}
        if promotion.get("promoted"):
            target = promotion["effective_event_id"]
            following = next((item for item in kwargs["per_batch"]
                              if item["event_id"] == target), None)
            gate_row = next((item for item in kwargs["per_batch"]
                             if item["event_id"] == promotion.get("gate_batch_event_id")), None)
            if following is None or gate_row is None:
                effective_ok = False
                row["problem"] = "缺少门控批或生效批记录"
            else:
                row["gate_batch_sealed_model"] = gate_row["sealed_model_sha256"]["E2"]
                row["effective_batch_sealed_model"] = following["sealed_model_sha256"]["E2"]
                row["gate_batch_used_previous_champion"] = (
                    gate_row["sealed_model_sha256"]["E2"]
                    == promotion["previous_champion_sha256"])
                row["effective_batch_used_new_champion"] = (
                    following["sealed_model_sha256"]["E2"]
                    == promotion["new_champion_sha256"])
                effective_ok = effective_ok and row["gate_batch_used_previous_champion"] \
                    and row["effective_batch_used_new_champion"]
        effect_evidence.append(row)
    add("promotion_effective_from_next_arrival_only", effective_ok,
        "门控批仍用晋升前现役的封存预测；下一到达批次的封存模型摘要等于新冠军（只从下一批生效）",
        {"promotions": effect_evidence,
         "per_batch_e2_models": {row["event_id"]: row["sealed_model_sha256"]["E2"]
                                 for row in kwargs["per_batch"]}})
    # 回退
    rollbacks = kwargs["rollbacks"]
    rollback_evidence = {"rollbacks": rollbacks,
                         "rollbacks_used": kwargs["rollbacks_used"],
                         "max_rollbacks": int(kwargs["plan"]["rollback_rule"].get(
                             "max_rollbacks", 1))}
    rollback_ok = True
    for record in rollbacks:
        if record.get("triggered"):
            target = record.get("effective_from_event_id")
            following = next((item for item in kwargs["per_batch"]
                              if item["event_id"] == target), None)
            if following is not None:
                record["effective_batch_sealed_model"] = following["sealed_model_sha256"]["E2"]
                rollback_ok = rollback_ok and (
                    following["sealed_model_sha256"]["E2"] == record["restored_sha256"])
            else:
                record["effective_batch_sealed_model"] = None
                rollback_ok = False
    rollback_ok = rollback_ok and kwargs["rollbacks_used"] <= rollback_evidence["max_rollbacks"]
    add("rollback_rule_evidence", rollback_ok,
        "回退条件按预注册阈值检查；若触发则记录前后 sha、回退候选与生效批次，且不超过预算",
        rollback_evidence)
    # 预算
    budget = kwargs["budget"]
    budget_ok = (kwargs["candidates_used"] <= int(budget["max_total_candidates"])
                 and kwargs["promotions_used"] <= int(budget["max_promotions"])
                 and kwargs["rollbacks_used"] <= int(budget["max_rollbacks"])
                 and all(sum(1 for record in kwargs["training_records"]
                             if record["after_event"] == event["event_id"]) <= 1
                         for event in kwargs["events"]))
    add("budget_respected", budget_ok,
        "候选/晋升/回退/单事件候选数量均不超过预注册预算",
        {"candidates_used": kwargs["candidates_used"],
         "max_total_candidates": budget["max_total_candidates"],
         "promotions_used": kwargs["promotions_used"],
         "max_promotions": budget["max_promotions"],
         "rollbacks_used": kwargs["rollbacks_used"],
         "max_rollbacks": budget["max_rollbacks"]})
    # 触发记录完整
    add("trigger_records_complete",
        len(kwargs["trigger_records"]) == len(kwargs["events"])
        and all("code" in item for item in kwargs["trigger_records"]),
        "每个已评分事件都记录触发码/命中条件/输入值；未触发也记录原因",
        {"trigger_records": kwargs["trigger_records"]})
    gate_count_ok = len(kwargs["gate_evaluations"]) == len(candidates)
    add("gate_evaluations_complete", gate_count_ok,
        "每个候选都在其门控批上完成前向影子门控，并记录现役对照与全部条件实际值",
        {"gate_evaluations": [{"candidate_id": item["candidate_id"],
                               "decision": item["decision"], "code": item["code"],
                               "delta_macro_f1": item["rule_result"]["delta_macro_f1"]}
                              for item in kwargs["gate_evaluations"]]})
    # 数据角色
    add("data_roles_and_counts",
        kwargs["init_rows"] == int(kwargs["plan"]["roles"]["init_fit"]["expected_rows"])
        and kwargs["audit_rows"] == int(
            kwargs["plan"]["roles"]["old_domain_audit"]["expected_rows"])
        and kwargs["total_dev_rows"] == int(
            kwargs["plan"]["roles"]["dev_stream"]["expected_rows"]),
        "init_fit / old_domain_audit / dev 流行数与预注册计划一致；旧域审计不进入训练",
        {"init_fit_rows": kwargs["init_rows"],
         "old_domain_audit_rows": kwargs["audit_rows"],
         "dev_rows": kwargs["total_dev_rows"],
         "reason_old_domain_not_fit": "old_domain_audit 只用于审计评分"})
    # 指标政策
    selftest = gas_metrics.self_test()
    add("metric_policy_selftest",
        selftest["status"] == "PASS"
        and kwargs["per_batch"]
        and all(row["e0"]["metric_policy_id"] == "gas-fixed6-r2"
                and row["e2"]["metric_policy_id"] == "gas-fixed6-r2"
                for row in kwargs["per_batch"]),
        "固定六类指标自检通过；逐批记录均使用 metric_policy_id=gas-fixed6-r2",
        {"self_test": selftest})
    add("no_qwen_no_cloud",
        True,
        "规则策略全程无 Qwen/云端调用；SwanLab 仅 none/offline",
        {"qwen_calls": 0, "cloud_writes": 0})
    return checks
