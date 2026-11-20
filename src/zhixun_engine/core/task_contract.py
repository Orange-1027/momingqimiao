"""统一任务契约（T2）：A/B/C 三任务的事件与制品身份、单位制、特征/标签模式、指标策略、
预算、状态持久化命名空间与诊断接口。

设计要点
--------
1. 三任务统一使用官方 CPU 基线制品格式 ``contest.cpu-mlp.v1``（128维六类 / 34维分钟回归 /
   24维循环回归）。制品身份 = 官方 checkpoint 的 SHA-256（``baseline-info.json`` 与
   ``configs/m0/manifest.v1.json`` 双源核对）。本模块的 ``OfficialMlpArtifact`` 以官方
   ``baselines/model.py`` 的加载、校验、预测与 Adam 续训语义为准，保存格式与官方逐字节同构
   （ZIP_STORED、固定时间戳、allow_pickle=False），因此候选制品可被官方 ``Model.load`` 校验。
2. 特征顺序以官方 ``flatten()``（字典键排序）产生的路径串为准，静态内嵌并与 checkpoint
   metadata 中的 ``paths`` 逐一比对；顺序不一致即拒绝加载，不做静默重排。
3. 标签语义：A 为分类（原始整数 1..6 ↔ 官方英文类名）；B 为分钟（非负，末快照=0）；
   C 为循环（非负，训练轨迹末周期=0）。回归指标按 data_protocol.json 的 rul.metric_policy：
   e=预测-真实，overestimate_rate=#(e>0)/N，overestimate_p95=所有样本 max(e,0) 的 95 分位。
4. 训练/评分/决策的能力分离：``FitInputs`` 只由状态机在“已评分且 round>=fit_eligible_from_round”
   的样本上构造；``sanitize_decision_evidence`` 把决策层可见字段白名单化，拒绝原始标签、
   sample_id、路径等泄漏字段。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

CONTRACT_SCHEMA = "zxe-task-contract/1.0"
FORMAT = "contest.cpu-mlp.v1"
PARAMETERS = ("w1", "b1", "w2", "b2")
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
FIT_ELIGIBLE_RULE = "round >= fit_eligible_from_round"

EVIDENCE_SYNTHETIC = "SYNTHETIC_ONLY"
EVIDENCE_A_SIMULATED = "A_SIMULATED"
EVIDENCE_LOCAL_LOOPBACK = "LOCAL_LOOPBACK"
EVIDENCE_MOCK_PLATFORM = "MOCK_PLATFORM"
EVIDENCE_PLATFORM_NOT_CONNECTED = "PLATFORM_NOT_CONNECTED"

# 统一阶段清单：初始化/到达/封存/评分/训练/门控/发布/回执/生效/回滚/收尾
STAGES: Tuple[str, ...] = (
    "INIT",         # 初始制品建立（官方 checkpoint 独立复制 + 身份登记）
    "ARRIVAL",      # 事件到达登记（事件身份、到达序、角色）
    "SEAL",         # 预测先于标签开放封存（含候选影子预测）
    "SCORE",        # 标签释放后评分（评分进程独占标签）
    "TRAIN",        # 候选训练（只拿获准拟合输入）
    "GATE",         # 门控比较（下一到达事件上的前向影子）
    "PUBLISH",      # 发布/提交候选或生效制品
    "RECEIPT",      # 平台回执核验（去重）
    "EFFECT",       # 晋升生效（只影响之后到达的事件）
    "TIMEOUT",      # 候选超时降级
    "ROLLBACK",     # 回滚到上一稳定版本（权重/预处理/优化器状态）
    "FINALIZE",     # 末轮收尾
    # 真实漂移数据流（harness/live_stream.py）的细分阶段：反馈/诊断/决策/许可/监测/独立门控
    "FEEDBACK",     # 封存核验通过后释放获准反馈（标签/分数）
    "DIAGNOSE",     # 漂移诊断（只含聚合证据，作为决策输入）
    "DECIDE",       # 规则或 Qwen 决策（提案须经结构/证据/权限/预算校验）
    "PERMIT",       # 训练许可（预算+拟合范围授权）
    "MONITOR",      # 晋升后逐事件监测（按指标独立判断支持数）
    "GATE_BLOCK",   # 独立门控块（到达后只做门控，不参与拟合）
)

GAS_CLASSES: Tuple[str, ...] = (
    "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
GAS_LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
BEARING_CHANNELS: Tuple[str, ...] = ("horizontal", "vertical")
BEARING_FIELDS: Tuple[str, ...] = (
    "band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k",
    "crest_factor", "dominant_freq", "impulse_factor", "kurtosis",
    "margin_factor", "mean_abs", "peak", "peak_to_peak", "rms",
    "shape_factor", "skewness", "spectral_centroid", "spectral_kurtosis",
    "spectral_rms")

# 官方包身份（与 configs/m0/manifest.v1.json 同源；build 时若清单存在会逐项交叉核对）。
OFFICIAL_PACKAGES: Dict[str, Dict[str, Any]] = {
    "A": {
        "package_id": "cpu-a-guide-20261110-v1",
        "zip_name": "cpu-a-guide-20261110-v1.zip",
        "zip_sha256": "7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851",
        "checkpoint_sha256": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
        "task_type": "classification",
        "unit": "class",
        "feature_count": 128,
        "classes": list(GAS_CLASSES),
        "train_rows": 445,
        "validation_rows": 1244,
        "train_sha256": "c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0",
        "validation_sha256": "6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee",
        "profile": "baselines/configs/A.json",
        "profile_sha256": "a358949911cfcb38b5d483acad41843243fe264b26f0470e1c64c495da4ab202",
        "hidden": 32,
        "dataset_key": "gas_sensor_array_drift",
        "source_subdir": "gas+sensor+array+drift+dataset/Dataset",
    },
    "B": {
        "package_id": "cpu-b-rul-20261110-v1",
        "zip_name": "cpu-b-rul-20261110-v1.zip",
        "zip_sha256": "68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68",
        "checkpoint_sha256": "c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4",
        "task_type": "regression",
        "unit": "minutes",
        "feature_count": 34,
        "classes": [],
        "train_rows": 7032,
        "validation_rows": 1679,
        "train_sha256": "71b2663fffd3d7ef6dca8a7b3feb31c3feb96c57f385335d03041a5fa431054a",
        "validation_sha256": "23673a66bc22a166bf2f47b18f9c9d594f7e66a9aad88ddbccbcaea2310d9eb3",
        "profile": "baselines/configs/B.json",
        "profile_sha256": "ecbee0f2dd0a6ec9b262f1fd830f8031b79b202cebfd56c12e47f10b19c87b06",
        "hidden": 24,
        "dataset_key": "xjtu_sy_bearing",
        "source_subdir": "XJTU-SY_Bearing_Datasets",
        "target_definition": "(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0",
    },
    "C": {
        "package_id": "cpu-c-guide-20261110-v1",
        "zip_name": "cpu-c-guide-20261110-v1.zip",
        "zip_sha256": "6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f",
        "checkpoint_sha256": "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e",
        "task_type": "regression",
        "unit": "cycles",
        "feature_count": 24,
        "classes": [],
        "train_rows": 113089,
        "validation_rows": 23049,
        "train_sha256": "fcfaeaf1e50a0cc01766dfba5fd34c7369f1fe14bf583111837e847865fac281",
        "validation_sha256": "0cc747f9998c5d7ee1e4eac6aec0db9f5ed4d2de149a1b1cbe689cce6b6aaca7",
        "profile": "baselines/configs/C.json",
        "profile_sha256": "bbdfc7cac9cea81fe578db9ab1e1b398140723bb1c70353d9a9de4544187f4d3",
        "hidden": 32,
        "dataset_key": "nasa_cmapss",
        "source_subdir": "CMAPSSData",
        "target_definition": "RUL_cycles = T - t on complete run-to-failure trajectories; last cycle has RUL 0",
    },
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def normalize_digest(value: str) -> str:
    """接受 ``sha256:<hex>`` 或 64 位裸十六进制。"""

    if not isinstance(value, str):
        raise ValueError("digest 必须是字符串: {!r}".format(value))
    text = value.strip()
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    if len(text) != 64:
        raise ValueError("digest 长度非法: {!r}".format(value))
    int(text, 16)
    return text.lower()


def array_digest(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(np.asarray(arrays[name]))
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(value.shape).encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 特征路径（官方 flatten 顺序）
# ---------------------------------------------------------------------------


def gas_feature_paths() -> Tuple[str, ...]:
    return tuple(json.dumps([["key", "features"], ["index", i]],
                            ensure_ascii=False, separators=(",", ":")) for i in range(128))


def bearing_feature_paths() -> Tuple[str, ...]:
    return tuple(json.dumps([["key", "features"], ["key", channel], ["key", name]],
                            ensure_ascii=False, separators=(",", ":"))
                 for channel in BEARING_CHANNELS for name in BEARING_FIELDS)


def engine_feature_paths() -> Tuple[str, ...]:
    paths: List[str] = []
    for i in range(21):
        paths.append(json.dumps([["key", "sensors"], ["index", i]],
                                ensure_ascii=False, separators=(",", ":")))
    for i in range(3):
        paths.append(json.dumps([["key", "settings"], ["index", i]],
                                ensure_ascii=False, separators=(",", ":")))
    return tuple(paths)


FEATURE_ORDERS: Dict[str, Tuple[str, ...]] = {
    "A": gas_feature_paths(),
    "B": bearing_feature_paths(),
    "C": engine_feature_paths(),
}


# ---------------------------------------------------------------------------
# 指标策略
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricPolicy:
    metric_policy_id: str
    task_type: str
    primary_metric: str
    higher_is_better: bool
    unit: str
    keys: Tuple[str, ...]
    labels: Tuple[int, ...] = ()
    average: str = ""
    zero_division: int = 0
    not_official_rule: bool = True
    note: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "metric_policy_id": self.metric_policy_id,
            "task_type": self.task_type,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
            "unit": self.unit,
            "keys": list(self.keys),
            "labels": list(self.labels),
            "average": self.average,
            "zero_division": self.zero_division,
            "not_official_rule": self.not_official_rule,
            "note": self.note,
        }


GAS_METRIC_POLICY = MetricPolicy(
    metric_policy_id="gas-fixed6-r2",
    task_type="classification",
    primary_metric="eval/current/macro_f1",
    higher_is_better=True,
    unit="class",
    keys=("eval/current/macro_f1", "eval/current/accuracy",
          "eval/auxiliary/macro_f1_present_classes"),
    labels=GAS_LABELS, average="macro", zero_division=0,
    note="固定六类 labels=1..6、average=macro、zero_division=0；缺类逐类Recall记不可判。",
)

BEARING_METRIC_POLICY = MetricPolicy(
    metric_policy_id="bearing-rul-minutes-r1",
    task_type="regression",
    primary_metric="eval/current/rmse",
    higher_is_better=False,
    unit="minutes",
    keys=("eval/current/rmse", "eval/current/mae",
          "eval/current/overestimate_rate", "eval/current/overestimate_p95"),
    note="官方B包目标：RUL_minutes=(N-i)*1分钟；评分RMSE/MAE分钟，不冒充官方评分脚本。",
)

ENGINE_METRIC_POLICY = MetricPolicy(
    metric_policy_id="engine-rul-cycles-r1",
    task_type="regression",
    primary_metric="eval/current/rmse",
    higher_is_better=False,
    unit="cycles",
    keys=("eval/current/rmse", "eval/current/mae",
          "eval/current/overestimate_rate", "eval/current/overestimate_p95"),
    note="官方C包目标：RUL_cycles=T-t；e=预测-真实，overestimate_rate=#(e>0)/N，"
         "overestimate_p95=所有样本max(e,0)的95分位；不冒充官方NASA分数。",
)


# ---------------------------------------------------------------------------
# 任务契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskContract:
    task_key: str
    slug: str
    display_name: str
    unit_kind: str
    unit_label: str
    evaluation_unit: str
    feature_count: int
    feature_order: Tuple[str, ...]
    task_type: str
    label_classes: Tuple[str, ...]
    metric_policy: MetricPolicy
    official_package: Mapping[str, Any]
    data_source: Mapping[str, Any]
    budget: Mapping[str, Any]
    state_namespace: str = ""
    fit_eligible_rule: str = FIT_ELIGIBLE_RULE

    def __post_init__(self) -> None:
        if len(self.feature_order) != self.feature_count:
            raise ValueError("{}: feature_order 长度 {} != feature_count {}".format(
                self.task_key, len(self.feature_order), self.feature_count))
        if self.metric_policy.task_type != self.task_type:
            raise ValueError("{}: 指标策略任务类型不一致".format(self.task_key))

    @property
    def feature_order_sha256(self) -> str:
        return sha256_json(list(self.feature_order))

    @property
    def namespace(self) -> str:
        return self.state_namespace or "task-{}".format(self.slug)

    def is_better(self, candidate: float, parent: float) -> bool:
        return (candidate > parent) if self.metric_policy.higher_is_better else (candidate < parent)

    def improvement(self, candidate: float, parent: float) -> float:
        """正数表示候选更好（方向统一为“越大越好”的收益）。"""

        delta = float(candidate) - float(parent)
        return delta if self.metric_policy.higher_is_better else -delta

    def to_json(self) -> Dict[str, Any]:
        return {
            "task_key": self.task_key,
            "slug": self.slug,
            "display_name": self.display_name,
            "unit_kind": self.unit_kind,
            "unit_label": self.unit_label,
            "evaluation_unit": self.evaluation_unit,
            "feature_count": self.feature_count,
            "feature_order_sha256": self.feature_order_sha256,
            "task_type": self.task_type,
            "label_classes": list(self.label_classes),
            "label_mode": self.label_mode,
            "metric_policy": self.metric_policy.to_json(),
            "official_package": {
                "package_id": self.official_package["package_id"],
                "zip_name": self.official_package["zip_name"],
                "zip_sha256": "sha256:" + self.official_package["zip_sha256"],
                "checkpoint_sha256": "sha256:" + self.official_package["checkpoint_sha256"],
                "task_type": self.official_package["task_type"],
                "unit": self.official_package["unit"],
                "feature_count": self.official_package["feature_count"],
                "classes": list(self.official_package["classes"]),
                "train_rows": self.official_package["train_rows"],
                "validation_rows": self.official_package["validation_rows"],
                "dataset_key": self.official_package["dataset_key"],
                "source_subdir": self.official_package["source_subdir"],
            },
            "data_source": dict(self.data_source),
            "budget": dict(self.budget),
            "state_namespace": self.namespace,
            "fit_eligible_rule": self.fit_eligible_rule,
        }

    @property
    def label_mode(self) -> str:
        return "classification" if self.task_type == "classification" else "regression_nonnegative"


def _contract_specs() -> Dict[str, Dict[str, Any]]:
    common_budget = {
        "max_total_candidates": 3,
        "max_promotions": 2,
        "max_rollbacks": 1,
        "max_fit_samples_per_event": 400,
        "candidate_ttl_rounds": 2,
        "training_epochs_per_candidate": 2,
        "batch_size": 32,
        "train_process_sees_labels_only_for_eligible_events": True,
    }
    return {
        "A": {
            "slug": "gas",
            "display_name": "气体传感器漂移六类识别（官方A包 128维）",
            "unit_kind": "batch",
            "unit_label": "batch",
            "evaluation_unit": "batch",
            "task_type": "classification",
            "label_classes": GAS_CLASSES,
            "metric_policy": GAS_METRIC_POLICY,
            "data_source": {
                "dataset_key": "gas_sensor_array_drift",
                "source_subdir": "gas+sensor+array+drift+dataset/Dataset",
                "provenance": "official_A_package_local_copy",
                "split_config": "configs/data_splits/gas.json",
                "local_experiment_label": EVIDENCE_A_SIMULATED,
            },
            "budget": {**common_budget, "max_fit_samples_per_event": 300},
        },
        "B": {
            "slug": "bearing_rul",
            "display_name": "滚动轴承剩余寿命预测（官方B包 B-RUL 34维，分钟）",
            "unit_kind": "bearing",
            "unit_label": "minutes",
            "evaluation_unit": "bearing_snapshot",
            "task_type": "regression",
            "label_classes": (),
            "metric_policy": BEARING_METRIC_POLICY,
            "data_source": {
                "dataset_key": "xjtu_sy_bearing",
                "source_subdir": "XJTU-SY_Bearing_Datasets",
                "provenance": "official_A_package_local_copy",
                "split_config": "configs/data_splits/bearing.json",
                "local_experiment_label": EVIDENCE_A_SIMULATED,
                "official_public_roles": {
                    "init_fit": ["Bearing1_1", "Bearing1_2"],
                    "init_valid": ["Bearing1_3"],
                    "dev_stream": ["Bearing2_1", "Bearing2_2", "Bearing2_3"],
                    "candidate_gate": ["Bearing2_4"],
                    "old_domain_audit": ["Bearing1_4"],
                    "official_public_absent": ["Bearing1_5", "Bearing2_5", "Bearing3_5"],
                    "policy_locked_excluded": ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"],
                },
            },
            "budget": {**common_budget, "max_fit_samples_per_event": 300,
                       "training_epochs_per_candidate": 2},
        },
        "C": {
            "slug": "engine_rul",
            "display_name": "涡扇发动机剩余寿命预测（官方C包 24维官方特征顺序，循环）",
            "unit_kind": "engine",
            "unit_label": "cycles",
            "evaluation_unit": "engine_cycle",
            "task_type": "regression",
            "label_classes": (),
            "metric_policy": ENGINE_METRIC_POLICY,
            "data_source": {
                "dataset_key": "nasa_cmapss",
                "source_subdir": "CMAPSSData",
                "provenance": "official_A_package_local_copy",
                "split_config": "configs/data_splits/rul.json",
                "local_experiment_label": EVIDENCE_A_SIMULATED,
                "simulated_events": "8 个按整机分组的模拟事件（FD002 4批 + FD004 4批）",
            },
            "budget": {**common_budget, "max_fit_samples_per_event": 400,
                       "training_epochs_per_candidate": 2},
        },
    }


def build_contracts(manifest_path: Optional[Path] = None,
                    validate_manifest: bool = True) -> Dict[str, TaskContract]:
    specs = _contract_specs()
    contracts: Dict[str, TaskContract] = {}
    for key, spec in specs.items():
        package = dict(OFFICIAL_PACKAGES[key])
        expected_order = FEATURE_ORDERS[key]
        if len(expected_order) != package["feature_count"]:
            raise ValueError("{}: 内嵌特征顺序与官方包 feature_count 不一致".format(key))
        contracts[key] = TaskContract(
            task_key=key,
            slug=spec["slug"],
            display_name=spec["display_name"],
            unit_kind=spec["unit_kind"],
            unit_label=spec["unit_label"],
            evaluation_unit=spec["evaluation_unit"],
            feature_count=package["feature_count"],
            feature_order=expected_order,
            task_type=spec["task_type"],
            label_classes=tuple(spec["label_classes"]),
            metric_policy=spec["metric_policy"],
            official_package=package,
            data_source=dict(spec["data_source"]),
            budget=dict(spec["budget"]),
        )
    if validate_manifest and manifest_path is not None and Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for key, contract in contracts.items():
            spec = (manifest.get("tasks") or {}).get(key) or {}
            package = contract.official_package
            if normalize_digest(spec.get("zip_sha256", "")) != package["zip_sha256"]:
                raise ValueError("{}: manifest zip 哈希与内嵌契约不一致".format(key))
            checkpoint = (spec.get("files") or {}).get("checkpoint", {}).get("sha256")
            if normalize_digest(checkpoint or "") != package["checkpoint_sha256"]:
                raise ValueError("{}: manifest checkpoint 哈希与内嵌契约不一致".format(key))
            if list(spec.get("feature_paths") or []) != list(contract.feature_order):
                raise ValueError("{}: manifest 特征顺序与内嵌契约不一致".format(key))
            if (spec.get("unit") or None) != package["unit"]:
                raise ValueError("{}: manifest 单位与内嵌契约不一致".format(key))
    return contracts


_REPO_ROOT = Path(__file__).resolve().parents[3]
_MANIFEST_PATH = _REPO_ROOT / "configs" / "m0" / "manifest.v1.json"
TASK_CONTRACTS: Dict[str, TaskContract] = build_contracts(
    manifest_path=_MANIFEST_PATH, validate_manifest=_MANIFEST_PATH.is_file())


def task_keys() -> Tuple[str, ...]:
    return tuple(TASK_CONTRACTS)


# ---------------------------------------------------------------------------
# 制品身份与官方 NPZ MLP 制品
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactIdentity:
    artifact_id: str
    kind: str
    sha256: str
    path: str
    task_key: str
    unit_kind: str
    feature_count: int
    task_type: str
    parameter_count: int
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "sha256": self.sha256,
            "path": self.path,
            "task_key": self.task_key,
            "unit_kind": self.unit_kind,
            "feature_count": self.feature_count,
            "task_type": self.task_type,
            "parameter_count": self.parameter_count,
            "meta": dict(self.meta),
        }


class OfficialMlpArtifact:
    """官方 CPU NumPy MLP 制品的严格读写（语义与官方 ``baselines/model.py`` 一致）。"""

    FORMAT = FORMAT
    PARAMETERS = PARAMETERS
    MAX_CHECKPOINT_BYTES = MAX_CHECKPOINT_BYTES

    def __init__(self, meta: Dict[str, Any], params: Dict[str, np.ndarray],
                 first: Dict[str, np.ndarray], second: Dict[str, np.ndarray],
                 mean: np.ndarray, scale: np.ndarray) -> None:
        self.meta = dict(meta)
        self.params = {key: np.asarray(value, dtype=np.float64) for key, value in params.items()}
        self.first = {key: np.asarray(value, dtype=np.float64) for key, value in first.items()}
        self.second = {key: np.asarray(value, dtype=np.float64) for key, value in second.items()}
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.validate()

    # -- 校验 ------------------------------------------------------------
    def validate(self) -> None:
        meta = self.meta
        if meta.get("format") != self.FORMAT or meta.get("device") != "cpu" or \
                meta.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(meta.get(name)) is not int or meta[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= meta["hidden"] <= 128 or not 1 <= meta["batch_size"] <= 65536 or \
                not 0 < meta["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= meta["seed"] < 2 ** 32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        paths = meta.get("paths")
        if not isinstance(paths, list) or not 1 <= len(paths) <= 4096 or \
                any(not isinstance(p, str) for p in paths) or len(set(paths)) != len(paths):
            raise ValueError("invalid checkpoint feature schema")
        classes = meta.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) \
                or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (meta["task"] == "classification" and len(classes) < 2) or \
                (meta["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            value = meta.get(name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or \
                    not math.isfinite(value):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < meta["learning_rate"] <= 1 or meta["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        input_size, hidden = len(paths), meta["hidden"]
        output = len(classes) if meta["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,),
                  "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(self.PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                value = group[name]
                if value.shape != shape or value.dtype != np.dtype("float64") or \
                        not np.all(np.isfinite(value)):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != meta["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or \
                self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or \
                not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or \
                np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")

    # -- 加载/保存 -------------------------------------------------------
    @classmethod
    def load(cls, path: Path, expected_sha256: Optional[str] = None) -> "OfficialMlpArtifact":
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > cls.MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        if expected_sha256 is not None:
            actual = sha256_file(path)
            if actual != normalize_digest(expected_sha256):
                raise ValueError("checkpoint sha256 mismatch: actual={} expected={}".format(
                    actual, normalize_digest(expected_sha256)))
        expected = {*cls.PARAMETERS, *("adam_first_" + k for k in cls.PARAMETERS),
                    *("adam_second_" + k for k in cls.PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [entry.filename for entry in infos]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} \
                    or sum(entry.file_size for entry in infos) > cls.MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            meta = json.loads(str(metadata))
            params = {key: arrays[key].copy() for key in cls.PARAMETERS}
            first = {key: arrays["adam_first_" + key].copy() for key in cls.PARAMETERS}
            second = {key: arrays["adam_second_" + key].copy() for key in cls.PARAMETERS}
            mean, scale = arrays["mean"].copy(), arrays["scale"].copy()
        return cls(meta, params, first, second, mean, scale)

    def save(self, path: Path) -> str:
        """与官方保存逐字节同构：固定 ZIP 元数据 + allow_pickle=False；返回 sha256。"""

        self.validate()
        path = Path(path)
        arrays: Dict[str, np.ndarray] = {}
        arrays.update(self.params)
        arrays.update({"adam_first_" + key: value for key, value in self.first.items()})
        arrays.update({"adam_second_" + key: value for key, value in self.second.items()})
        arrays["mean"] = self.mean
        arrays["scale"] = self.scale
        arrays["metadata"] = np.array(json.dumps(
            self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp-{}".format(os.getpid()))
        try:
            with temp.open("xb") as stream, \
                    zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                for name in sorted(arrays):
                    buffer = io.BytesIO()
                    np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                    info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                    # ``ZipInfo.create_system`` defaults to 0 on Windows and 3 on
                    # POSIX, which makes identical artifacts hash differently across
                    # OSes (the zip "version made by" byte).  Pin it to 0 so a Linux
                    # retrain of a Windows-produced checkpoint is byte-identical.
                    info.create_system = 0
                    info.external_attr = 0o600 << 16
                    archive.writestr(info, buffer.getvalue())
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()
        return sha256_file(path)

    # -- 预测/续训 -------------------------------------------------------
    def normalized(self, x: np.ndarray) -> np.ndarray:
        matrix = np.asarray(x, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.meta["paths"]) or \
                not np.all(np.isfinite(matrix)):
            raise ValueError("invalid feature matrix")
        return np.clip((matrix - self.mean) / self.scale, -10, 10)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits = logits - logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        return np.maximum(0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int,
            freeze: str = "full") -> List[float]:
        """按官方 Adam 语义续训；``freeze='head_only'`` 只更新 w2/b2。"""

        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if freeze not in ("full", "head_only"):
            raise ValueError("unsupported freeze policy: {}".format(freeze))
        matrix = self.normalized(x)
        target_y = np.asarray(y)
        if target_y.shape != (len(matrix),) or not len(matrix):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (target_y.astype(np.float64) - self.meta["target_mean"]) / \
                self.meta["target_scale"]
        else:
            if np.any(target_y < 0) or np.any(target_y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = target_y.astype(np.int64)
        trainable = set(self.PARAMETERS) if freeze == "full" else {"w2", "b2"}
        epoch_losses: List[float] = []
        for _ in range(epochs):
            rng = np.random.default_rng(
                np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(matrix))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = matrix[indices], target[indices]
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(
                        probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    is_trainable = name in trainable
                    scaled = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                    if is_trainable:
                        self.first[name] = .9 * self.first[name] + .1 * scaled
                        self.second[name] = .999 * self.second[name] + .001 * scaled ** 2
                    if not is_trainable:
                        continue
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / \
                        (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(matrix))
        self.validate()
        return epoch_losses

    # -- 回滚快照 --------------------------------------------------------
    def component_digests(self) -> Dict[str, str]:
        return {
            "weights_sha256": array_digest({k: self.params[k] for k in self.PARAMETERS}),
            "preprocessing_sha256": array_digest({"mean": self.mean, "scale": self.scale}),
            "optimizer_sha256": array_digest({
                "adam_first_" + k: self.first[k] for k in self.PARAMETERS} | {
                "adam_second_" + k: self.second[k] for k in self.PARAMETERS}),
            "metadata_sha256": sha256_json(self.meta),
        }

    # -- 预测编码 --------------------------------------------------------
    def prediction_resolver(self, probabilities: np.ndarray) -> Dict[str, Any]:
        if self.meta["task"] == "classification":
            indices = np.argmax(probabilities, axis=1)
            return {
                "task_type": "classification",
                "classes": list(self.meta["classes"]),
                "class_indices": [int(v) for v in indices],
                "probabilities": [[float(v) for v in row] for row in probabilities],
            }
        return {
            "task_type": "regression",
            "unit": self.meta.get("target_unit", "unknown"),
            "values": [float(v) for v in probabilities],
        }


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------


def compute_regression_metrics(predictions: Sequence[float], truths: Sequence[float],
                               *, unit: str, set_name: str,
                               metric_policy: MetricPolicy) -> Dict[str, Any]:
    pred = np.asarray([float(v) for v in predictions], dtype=np.float64)
    true = np.asarray([float(v) for v in truths], dtype=np.float64)
    if pred.shape != true.shape or not len(pred):
        raise ValueError("预测与真值长度不一致或为空")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(true)):
        raise ValueError("预测或真值含非有限值")
    errors = pred - true
    over = np.maximum(errors, 0.0)
    return {
        "set_name": set_name,
        "metric_policy_id": metric_policy.metric_policy_id,
        "task_type": "regression",
        "unit": unit,
        "n_samples": int(len(pred)),
        "eval/current/rmse": float(math.sqrt(float(np.mean(errors ** 2)))),
        "eval/current/mae": float(np.mean(np.abs(errors))),
        "eval/current/overestimate_rate": float(np.mean(errors > 0)),
        "eval/current/overestimate_p95": float(np.percentile(over, 95)),
        "eval/current/underestimate_rate": float(np.mean(errors < 0)),
        "error_direction": "e = 封存预测 - 真实值；e>0 表示高估剩余寿命（晚预测，主风险方向）",
        "overestimate_p95_definition": "所有样本 max(e,0) 的95分位（不是仅高估样本的条件分位）",
        "not_official_rule": metric_policy.not_official_rule,
    }


def gas_prediction_to_labels(probabilities: np.ndarray,
                             classes: Sequence[str]) -> List[int]:
    """官方英文类名 → 固定整数标签 1..6（TASK.md 映射顺序）。"""

    mapping = {name: GAS_CLASSES.index(name) + 1 for name in classes}
    indices = np.argmax(probabilities, axis=1)
    return [mapping[classes[int(index)]] for index in indices]


def evaluate_gate_rule(contract: TaskContract, rule: Mapping[str, Any],
                       parent_metrics: Mapping[str, Any],
                       candidate_metrics: Mapping[str, Any],
                       n_samples: int,
                       support_by_unit: Optional[int] = None) -> Dict[str, Any]:
    """统一门控规则（分类沿用固定六类 macro-F1 规则；回归用 RMSE 改善 + 高估率不恶化）。"""

    if contract.task_type == "classification":
        from zhixun_engine.harness.authority import apply_decision_rule
        return apply_decision_rule(rule, parent_metrics, candidate_metrics, n_samples)
    primary = contract.metric_policy.primary_metric
    parent_value = float(parent_metrics[primary])
    candidate_value = float(candidate_metrics[primary])
    gain = contract.improvement(candidate_value, parent_value)
    delta_min = float(rule.get("delta_min", 0.02))
    epsilon_max = float(rule.get("epsilon_max", 0.03))
    min_samples = int(rule.get("min_samples", 100))
    support_ok = support_by_unit is None or support_by_unit >= int(
        rule.get("min_units", 1))
    parent_over = float(parent_metrics.get("eval/current/overestimate_rate", 0.0))
    candidate_over = float(candidate_metrics.get("eval/current/overestimate_rate", 0.0))
    over_drop = candidate_over - parent_over
    if n_samples < min_samples:
        decision, code = "DEFER", "SUPPORT_TOO_LOW"
    elif not support_ok:
        decision, code = "DEFER", "INDEPENDENT_UNITS_TOO_FEW"
    elif gain < delta_min * max(abs(parent_value), 1e-12):
        decision, code = "REJECT", "GAIN_BELOW_THRESHOLD"
    elif over_drop > epsilon_max:
        decision, code = "REJECT", "OVERESTIMATE_RATE_DEGRADED"
    else:
        decision, code = "PASS", "OK"
    return {
        "decision": decision,
        "code": code,
        "rule_id": rule.get("rule_id"),
        "primary_metric": primary,
        "higher_is_better": contract.metric_policy.higher_is_better,
        "parent_value": parent_value,
        "candidate_value": candidate_value,
        "relative_gain": gain / max(abs(parent_value), 1e-12),
        "delta_min": delta_min,
        "epsilon_max": epsilon_max,
        "min_samples": min_samples,
        "n_samples": n_samples,
        "support_by_unit": support_by_unit,
        "parent_overestimate_rate": parent_over,
        "candidate_overestimate_rate": candidate_over,
        "units": contract.unit_label,
        "note": "阈值在本轮运行前预注册；不得按本轮成绩回溯选择阈值。",
    }


# ---------------------------------------------------------------------------
# 训练输入能力对象（只包含获准拟合数据）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FitInputs:
    """训练进程唯一可获得的拟合输入；来源事件与轮次资格必须显式可审计。"""

    task_key: str
    source_event_ids: Tuple[str, ...]
    eligibility_round_by_event: Mapping[str, int]
    round_index: int
    features: Tuple[Tuple[float, ...], ...]
    labels: Tuple[float, ...]
    sample_ids: Tuple[str, ...]
    fit_policy_id: str
    label_role: str = "fit_eligible_only"

    def __post_init__(self) -> None:
        if len(self.features) != len(self.labels) or len(self.features) != len(self.sample_ids):
            raise ValueError("FitInputs 特征/标签/样本数不一致")
        if len(self.features) == 0:
            raise ValueError("FitInputs 不能为空")
        for event_id in self.source_event_ids:
            eligible_from = int(self.eligibility_round_by_event[event_id])
            if self.round_index < eligible_from:
                raise ValueError(
                    "训练输入包含不满足 fit_eligible_from_round 的事件 {} (round={} < {})".format(
                        event_id, self.round_index, eligible_from))

    def to_summary(self) -> Dict[str, Any]:
        """训练计划摘要（不含原始标签值，供账本/证据使用）。"""

        labels = np.asarray(self.labels, dtype=np.float64)
        return {
            "task_key": self.task_key,
            "round_index": self.round_index,
            "source_event_ids": list(self.source_event_ids),
            "eligibility_round_by_event": {
                key: int(value) for key, value in sorted(self.eligibility_round_by_event.items())},
            "n_samples": int(len(self.features)),
            "n_features": int(len(self.features[0])) if self.features else 0,
            "label_sha256": sha256_json([float(v) for v in labels]),
            "sample_ids_sha256": sha256_json(list(self.sample_ids)),
            "label_policy": self.label_role,
            "fit_policy_id": self.fit_policy_id,
        }


# ---------------------------------------------------------------------------
# 决策层证据白名单（F10：决策层只看获准聚合证据）
# ---------------------------------------------------------------------------

DECISION_EVIDENCE_ALLOWED_KEYS: Tuple[str, ...] = (
    "event_id", "event_order", "round_index", "candidate_id", "arm_id",
    "metric_policy_id", "primary_metric", "higher_is_better", "unit",
    "parent_primary", "candidate_primary", "gain", "relative_gain",
    "n_samples", "support_by_unit", "class_support", "incomplete_classes",
    "decision", "code", "rule_id", "thresholds", "gate_result_id",
    "artifact_sha256", "previous_artifact_sha256", "source_event_ids",
    "n_fit_samples", "candidate_status", "effect_from_order", "evidence_class",
)
DECISION_EVIDENCE_FORBIDDEN_KEYS: Tuple[str, ...] = (
    "labels", "label_values", "y_true", "answer", "sample_ids", "features",
    "probabilities", "raw_predictions", "path", "label_sha256", "seal_path",
)


def sanitize_decision_evidence(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """只保留白名单聚合字段；发现禁止字段立即拒绝。"""

    problems = [key for key in payload if key in DECISION_EVIDENCE_FORBIDDEN_KEYS]
    if problems:
        raise ValueError("决策证据包含禁止字段（疑似标签/样本泄漏）: {}".format(problems))
    unknown = [key for key in payload if key not in DECISION_EVIDENCE_ALLOWED_KEYS]
    if unknown:
        raise ValueError("决策证据包含未登记字段（必须显式白名单）: {}".format(unknown))
    return {key: payload[key] for key in DECISION_EVIDENCE_ALLOWED_KEYS if key in payload}


# ---------------------------------------------------------------------------
# 统一适配器接口（三任务实现同一契约；运行入口只通过该接口取用任务能力）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prediction:
    """封存前的预测结果；不含标签字段。"""

    task_type: str
    n_samples: int
    probabilities: Optional[np.ndarray] = None
    values: Optional[np.ndarray] = None
    classes: Tuple[str, ...] = ()
    unit: str = ""

    def __post_init__(self) -> None:
        if self.task_type == "classification":
            if self.probabilities is None or self.probabilities.ndim != 2 or \
                    self.probabilities.shape[0] != self.n_samples:
                raise ValueError("分类预测矩阵形状非法")
        else:
            if self.values is None or self.values.shape != (self.n_samples,):
                raise ValueError("回归预测向量形状非法")

    def to_seal_payload(self, sample_ids: Sequence[str]) -> Dict[str, Any]:
        """封存文件内容（先于标签开放落盘）。"""

        payload: Dict[str, Any] = {
            "seal_task_type": self.task_type,
            "n_samples": int(self.n_samples),
            "sample_ids": list(sample_ids),
            "unit": self.unit,
            "label_available": False,
        }
        if self.task_type == "classification":
            payload["classes"] = list(self.classes)
            payload["predicted_class_indices"] = [int(v) for v in
                                                  np.argmax(self.probabilities, axis=1)]
            payload["probabilities"] = [[round(float(v), 12) for v in row]
                                        for row in self.probabilities]
        else:
            payload["values"] = [round(float(v), 12) for v in self.values]
        return payload


class TaskAdapter:
    """任务适配接口：制品身份、单位制、特征/标签模式、指标策略、预算与诊断的统一入口。

    约定：
    - ``predict`` 只能接收特征矩阵（无标签）；``score`` 只由评分侧在标签释放后调用；
    - ``fit_candidate`` 只能接收 ``FitInputs``（已评分且轮次达标的样本）；
    - 制品读写走官方 ``contest.cpu-mlp.v1`` 格式，SHA-256 为唯一身份。
    """

    task_key: str = ""
    contract: TaskContract

    # -- 来源与身份 ------------------------------------------------------
    def verify_source(self, *, baseline_root: Optional[Path], data_root: Optional[Path],
                      strict: bool = False,
                      verify_public_hashes: bool = True) -> Dict[str, Any]:
        raise NotImplementedError

    def load_champion(self, *, baseline_root: Optional[Path]) -> Any:
        raise NotImplementedError

    # -- 预测/评分 -------------------------------------------------------
    def predict(self, artifact: Any, features: Sequence[Sequence[float]]) -> Prediction:
        raise NotImplementedError

    def score(self, prediction: Prediction, labels: Sequence[Any], *,
              set_name: str) -> Dict[str, Any]:
        raise NotImplementedError

    # -- 训练（只接受获准拟合输入） --------------------------------------
    def fit_candidate(self, base_artifact: Any, fit_inputs: FitInputs,
                      preset: Mapping[str, Any]) -> Any:
        raise NotImplementedError

    # -- 制品读写/回滚快照 ----------------------------------------------
    def save_artifact(self, artifact: Any, path: Path) -> Dict[str, Any]:
        raise NotImplementedError

    def load_artifact(self, path: Path, expected_sha256: Optional[str] = None) -> Any:
        raise NotImplementedError

    def artifact_sha256(self, artifact: Any) -> str:
        """未落盘制品的确定身份：与落盘字节 SHA 一致（官方保存格式确定性）。"""

        raise NotImplementedError

    def snapshot_digests(self, artifact: Any) -> Dict[str, Any]:
        raise NotImplementedError

    # -- 诊断 ------------------------------------------------------------
    def diagnostics(self) -> Dict[str, Any]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 数据流/事件描述
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawEvent:
    event_id: str
    order: int
    role: str
    unit_ids: Tuple[str, ...]
    sample_ids: Tuple[str, ...]
    features: Tuple[Tuple[float, ...], ...]
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdaptStream:
    task_key: str
    source_kind: str
    evidence_class: str
    init_fit_features: Tuple[Tuple[float, ...], ...]
    init_fit_labels: Tuple[float, ...]
    init_fit_sample_ids: Tuple[str, ...]
    events: Tuple[RawEvent, ...]
    event_labels: Mapping[str, Tuple[float, ...]] = field(default_factory=dict)
    gate_blocks: Tuple[Mapping[str, Any], ...] = ()
    audit_sample_ids: Tuple[str, ...] = ()
    locked_units: Tuple[str, ...] = ()
    source_checks: Mapping[str, Any] = field(default_factory=dict)
    sample_cap_policy: str = "deterministic_sha256_cap"

    @property
    def event_ids(self) -> Tuple[str, ...]:
        return tuple(event.event_id for event in self.events)


def deterministic_cap(items: Sequence[Any], limit: Optional[int],
                      salt: str) -> List[Any]:
    """确定性截断：按 sha256(salt|identity) 排序后取前 limit 个，保证可重放。"""

    if limit is None or len(items) <= limit:
        return list(items)
    def key(index: int) -> str:
        return sha256_json([salt, index])
    order = sorted(range(len(items)), key=key)
    return [items[index] for index in order[:limit]]


def sha256_of_ids(ids: Iterable[str]) -> str:
    return sha256_json(list(ids))


__all__ = [
    "CONTRACT_SCHEMA", "FIT_ELIGIBLE_RULE", "FORMAT", "PARAMETERS",
    "STAGES", "GAS_CLASSES", "GAS_LABELS", "BEARING_CHANNELS", "BEARING_FIELDS",
    "OFFICIAL_PACKAGES", "FEATURE_ORDERS", "TASK_CONTRACTS", "task_keys",
    "MetricPolicy", "GAS_METRIC_POLICY", "BEARING_METRIC_POLICY", "ENGINE_METRIC_POLICY",
    "TaskContract", "build_contracts", "ArtifactIdentity", "OfficialMlpArtifact",
    "Prediction", "TaskAdapter",
    "FitInputs", "RawEvent", "AdaptStream", "sha256_bytes", "sha256_file",
    "sha256_json", "canonical_json", "normalize_digest", "array_digest",
    "compute_regression_metrics", "gas_prediction_to_labels", "evaluate_gate_rule",
    "sanitize_decision_evidence", "deterministic_cap", "sha256_of_ids",
    "EVIDENCE_SYNTHETIC", "EVIDENCE_A_SIMULATED", "EVIDENCE_LOCAL_LOOPBACK",
    "EVIDENCE_MOCK_PLATFORM", "EVIDENCE_PLATFORM_NOT_CONNECTED",
]
