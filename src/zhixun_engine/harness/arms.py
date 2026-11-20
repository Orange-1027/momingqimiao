"""实验臂：独立初始制品、封存预测、候选快照与跨臂隔离登记。

E0、E1 各自从冻结 E0 制品复制一份独立字节加载；任何候选只写本臂目录；
跨臂读取由 CrossArmGuard + 账本记录拒绝，不共享模型/缓冲。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from zhixun_engine.core.contracts import FeatureView
from zhixun_engine.harness.authority import canonical_json, sha256_text
from zhixun_engine.harness.ledger import utc_now
from zhixun_engine.tasks.gas.adapter import GasTaskAdapter, sha256_bytes, sha256_file


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    kind: str
    source_artifact: Path
    expected_sha256: str
    description: str


class Arm:
    def __init__(self, spec: ArmSpec, workdir: Path, adapter: GasTaskAdapter,
                 ledger: Any, run_id: str, cross_arm: Any,
                 seal_registry: Any = None) -> None:
        self.spec = spec
        self.arm_id = spec.arm_id
        self.kind = spec.kind
        self.workdir = workdir
        self.adapter = adapter
        self.ledger = ledger
        self.run_id = run_id
        self.cross_arm = cross_arm
        self.seal_registry = seal_registry
        self.previous_stable: List[Dict[str, Any]] = []
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.artifact_path = self.workdir / "champion.joblib"
        self.artifact_id = "artifact-{}-champion".format(self.arm_id)
        self.pipeline: Optional[Any] = None
        self.champion_sha256: str = ""
        self.buffer: List[str] = []
        self.seal_count = 0
        self.candidate_ids: List[str] = []

    # -- 生命周期 --------------------------------------------------------
    def restore_from_frozen(self) -> Dict[str, Any]:
        data = self.spec.source_artifact.read_bytes()
        sha = sha256_bytes(data)
        if sha != self.spec.expected_sha256:
            raise ValueError("冻结制品哈希不符: {} != {}".format(sha, self.spec.expected_sha256))
        self.artifact_path.write_bytes(data)
        self.pipeline = self.adapter.load_pipeline(self.artifact_path)
        self.champion_sha256 = sha
        self.cross_arm.register_artifact(self.artifact_id, self.arm_id, sha, "champion")
        self.ledger.add_artifact(self.artifact_id, self.run_id, self.arm_id, "champion",
                                 sha, str(self.artifact_path),
                                 {"kind": self.kind, "source": "frozen_e0_copy"})
        self.ledger.set_arm_state(self.run_id, self.arm_id, sha,
                                  {"kind": self.kind, "buffer": [], "last_event": None})
        return {"arm_id": self.arm_id, "kind": self.kind, "artifact_sha256": sha,
                "loaded_from": str(self.spec.source_artifact)}

    def verify_champion_unchanged(self) -> bool:
        return self.artifact_path.is_file() and sha256_file(self.artifact_path) == self.champion_sha256

    # -- 封存 ------------------------------------------------------------
    def predict(self, view: FeatureView) -> Dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("实验臂尚未恢复初始制品: {}".format(self.arm_id))
        return self.adapter.predict(self.pipeline, view)

    def seal(self, view: FeatureView, prediction: Dict[str, Any], seal_dir: Path) -> Dict[str, Any]:
        self.seal_count += 1
        seal_id = "seal-{}-{}-{}".format(self.arm_id, view.event_id, self.seal_count)
        sample_set_hash = sha256_text(canonical_json(
            {"sample_ids": list(view.sample_ids), "feature_hash": view.feature_hash}))
        payload = {
            "seal_id": seal_id,
            "run_id": self.run_id,
            "arm_id": self.arm_id,
            "event_id": view.event_id,
            "unit_id": view.unit_id,
            "arrival_order": view.arrival_order,
            "sample_ids": list(view.sample_ids),
            "predicted_labels": prediction["predictions"],
            "probabilities": prediction["probabilities"],
            "classes": prediction["classes"],
            "model_sha256": self.champion_sha256,
            "feature_hash": view.feature_hash,
            "sample_set_hash": sample_set_hash,
            "sealed_at": utc_now(),
            "label_available": False,
        }
        seal_dir.mkdir(parents=True, exist_ok=True)
        path = seal_dir / "{}.json".format(seal_id)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        record = {
            "seal_id": seal_id, "arm_id": self.arm_id, "event_id": view.event_id,
            "unit_id": view.unit_id, "model_sha256": self.champion_sha256,
            "feature_hash": view.feature_hash, "sample_set_hash": sample_set_hash,
            "n_samples": prediction["n_samples"], "path": str(path),
            "predicted_labels": prediction["predictions"],
            "probabilities": prediction["probabilities"],
        }
        self.ledger.add_seal(seal_id, self.run_id, view.event_id, self.arm_id,
                             self.champion_sha256, view.feature_hash, sample_set_hash,
                             prediction["n_samples"], str(path),
                             {"unit_id": view.unit_id, "arrival_order": view.arrival_order})
        if self.seal_registry is not None:
            self.seal_registry.register(
                seal_id=seal_id, event_id=view.event_id, arm_id=self.arm_id,
                model_sha256=self.champion_sha256, feature_hash=view.feature_hash,
                sample_set_hash=sample_set_hash, n_samples=prediction["n_samples"],
                path=path, kind="prediction")
        return record

    # -- 候选 ------------------------------------------------------------
    def save_candidate(self, pipeline: Any, candidate_id: str,
                       meta: Dict[str, Any]) -> Dict[str, Any]:
        target = self.workdir / "candidates" / "{}.joblib".format(candidate_id)
        saved = self.adapter.save_pipeline(pipeline, target)
        self.candidate_ids.append(candidate_id)
        self.cross_arm.register_artifact("artifact-{}-candidate-{}".format(self.arm_id, candidate_id),
                                         self.arm_id, saved["sha256"], "candidate")
        return saved

    def load_candidate(self, path: Path) -> Any:
        return self.adapter.load_pipeline(path)

    def promote_candidate(self, candidate_id: str, candidate_path: Path,
                          expected_sha256: str) -> Dict[str, Any]:
        """把已通过门控的候选提升为本臂冠军（仅本臂；不触碰其他臂）。"""
        data = candidate_path.read_bytes()
        sha = sha256_bytes(data)
        if sha != expected_sha256:
            raise ValueError("候选制品哈希与门控证据不符: {} != {}".format(
                sha, expected_sha256))
        previous_sha = self.champion_sha256
        stable_dir = self.workdir / "previous_stable"
        stable_dir.mkdir(parents=True, exist_ok=True)
        stable_path = stable_dir / "{}.joblib".format(previous_sha)
        stable_path.write_bytes(self.artifact_path.read_bytes())
        self.previous_stable.append({
            "artifact_sha256": previous_sha,
            "artifact_path": str(self.artifact_path),
            "stable_path": str(stable_path),
            "at": utc_now(),
        })
        self.artifact_path.write_bytes(data)
        self.pipeline = self.adapter.load_pipeline(self.artifact_path)
        self.champion_sha256 = sha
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
                "previous_sha256": previous_sha, "champion_sha256": sha,
                "artifact_id": artifact_id, "artifact_path": str(self.artifact_path),
                "previous_stable_path": str(stable_path)}
