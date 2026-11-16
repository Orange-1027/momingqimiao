"""Harness 内部数据契约（对齐《完整技术实施手册》§3.2 的团队接口命名）。

要点：
- FeatureView 只含无标签特征与元信息，没有标签字段；模型/策略/Qwen 在反馈释放前只能拿到它。
- LabelBatch 由评估侧 LabelVault 在预测封存并获准释放后返回，只交给评分器/训练计划构造器。
- TrainingPlan 绑定 fit/replay/validation 清单、cutoff、preset 与预算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class FeatureView:
    event_id: str
    unit_id: str
    arrival_order: int
    role: str
    sample_ids: Tuple[str, ...]
    features: Tuple[Tuple[float, ...], ...]
    feature_hash: str
    meta: Dict[str, Any] = field(default_factory=dict)
    label_available: bool = False  # 恒为 False：FeatureView 不携带标签

    def __post_init__(self) -> None:
        if self.label_available:
            raise ValueError("FeatureView 不允许携带标签")


@dataclass(frozen=True)
class LabelBatch:
    event_id: str
    unit_id: str
    sample_ids: Tuple[str, ...]
    labels: Tuple[int, ...]
    label_sha256: str
    released_at: str
    seal_ids: Tuple[str, ...]
    label_scope: str = "evaluation_side_only"

    def __post_init__(self) -> None:
        if len(self.sample_ids) != len(self.labels):
            raise ValueError("LabelBatch 样本与标签长度不一致")


@dataclass(frozen=True)
class TrainingPlan:
    trial_id: str
    arm_id: str
    cutoff_order: int
    fit_event_ids: Tuple[str, ...]
    replay_event_ids: Tuple[str, ...]
    validation_event_ids: Tuple[str, ...]
    preset_id: str
    manifest_hash: str
    budget_note: str = "local_cpu_single_process"


@dataclass(frozen=True)
class GateGrant:
    grant_id: str
    block_id: str
    arm_id: str
    candidate_id: str
    granted_at: str
    frontier_order: int
    unit_ids: Tuple[str, ...]
    arrival_order: int


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    code: str
    reason: str
    subject: str
    object_id: str
    frontier_order: int
    at: str
