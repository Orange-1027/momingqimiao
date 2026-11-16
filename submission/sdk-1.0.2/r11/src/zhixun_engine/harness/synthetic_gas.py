"""气体 D1 前置：Harness 合成闭环（三批人造事件；真实封存/标签权限/门控/生效检查）。

本模块只做**流程验收**，不产生模型效果证据：

- 数据：完全合成的 128 维特征与 1..6 标签；由 `SyntheticLabelProvider` 保管答案。
  不读取真实气体数据，不打开 batch9/10，不训练官方模型，不调用 Qwen。
- 可控假件：`SyntheticPredictor`/`SyntheticTrainer` 只提供稳定的强/弱预测器，
  便于稳定覆盖 PASS / REJECT / KEEP 分支；它们不参与任何权限判定。
- 真实 Harness：`Arm`（封存、晋升、字节/哈希核验）、`SealRegistry`、
  `LabelVault`（释放前核验封存）、`ArrivalTracker`、`TrainingPlanAuthority`
  （fit_eligible_from_round 与已释放标签检查）、`GateEvaluationAuthority`
  （冻结规则判定）、`PromotionAuthority`（PASS/哈希/目标事件/证据年龄）、
  `AttributePostPromotion`（按封存模型哈希归属实际评分）全部使用工程现有实现。

三个夹具场景（三批事件固定为 gas-syn-01/02/03）：

1. ``candidate_pass``：第 1 批现役预测并封存 → 标签开放评分 → 固定规则触发训练，
   候选在第 2 批到达前冻结 → 第 2 批现役与候选各自封存并用同一批标签评分 →
   门控 PASS → 第 3 批到达前晋升 → 第 3 批由新模型担任现役。
2. ``candidate_fail``：同顺序训练候选，但第 2 批门控 REJECT → 第 3 批仍用原现役。
3. ``rule_keep``：固定触发规则因“已评分事件数未达下限”选择 KEEP，全程不启动训练，
   第 2、3 批继续由原现役预测。

每次运行都包含提前取标签的负向用例（封存前取当前批、下一批到达前取下一批），
拒绝记录写入 access_log 与 events.jsonl。事件记录给出每批封存/释放时机、规则原因、
门控与晋升结果、以及下一批实际使用的模型摘要。
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.contracts import FeatureView, LabelBatch
from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness.arms import Arm, ArmSpec
from zhixun_engine.harness.authority import (
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    FeatureVault,
    GateEvaluationAuthority,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    canonical_json,
    feature_hash_of,
    sample_set_hash_of,
    sha256_file,
    utc_now,
)
from zhixun_engine.harness.closed_loop import GATE_DECISION_RULE as _BASE_GATE_RULE
from zhixun_engine.harness.post_promotion import attribute_post_promotion
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas.adapter import sha256_bytes

SCHEMA = "zxe-synthetic-gas-loop/1.0"
EVIDENCE_CLASS = "SYNTHETIC_PROCESS_ACCEPTANCE"
SOURCE_KIND = "SYNTHETIC_ONLY"
DEFAULT_SEED = 20261112

LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
FEATURE_COUNT = 128
N_PER_CLASS = 25
N_SAMPLES = N_PER_CLASS * len(LABELS)
INIT_FIT_PER_CLASS = 20

# 三批人造事件：event_id, unit_id, arrival_order。
EVENT_PLAN: Tuple[Tuple[str, str, int], ...] = (
    ("gas-syn-01", "gas.syn.batch1", 1),
    ("gas-syn-02", "gas.syn.batch2", 2),
    ("gas-syn-03", "gas.syn.batch3", 3),
)

# 门控阈值沿用已冻结的 P1 规则，仅替换 rule_id 以区分“合成验收”来源。
GATE_DECISION_RULE: Dict[str, Any] = dict(_BASE_GATE_RULE)
GATE_DECISION_RULE["rule_id"] = "gas-d1-synth-gate-rule-r1"
GATE_DECISION_RULE["derived_from"] = _BASE_GATE_RULE["rule_id"]
GATE_DECISION_RULE["note"] = (
    "合成闭环沿用已冻结阈值（不按合成成绩回溯调整），仅用于稳定覆盖 PASS/REJECT 分支；"
    "合成结果不是模型效果证据。"
)

# 固定训练触发规则（运行前预注册，按事件逐步记录原因）。
TRAIN_TRIGGER_RULE: Dict[str, Any] = {
    "rule_id": "gas-d1-synth-train-trigger-r1",
    "max_trainings": 1,
    "description": (
        "每个已评分开发事件后判断：若没有下一评分事件、已有待评候选、训练预算用尽，"
        "或已评分事件数低于下限，则 KEEP；否则 TRAIN。"
    ),
}

_REPO_ROOT = Path(__file__).resolve().parents[3]
_D0_4_MANIFEST = (_REPO_ROOT / "outputs" / "experiments" / "d0-4"
                  / "freeze-manifest-20261111T172403Z.json")

# 三个夹具。expect 是运行前声明的分支预期，运行后逐项核对。
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "candidate_pass": {
        "scenario_id": "candidate_pass",
        "title": "候选通过并生效",
        "description": (
            "弱现役→强候选：第2批同批评分后门控 PASS，晋升在第3批到达前完成，"
            "第3批由新模型担任现役。"
        ),
        "incumbent_strategy": "weak",
        "trainer_strategy": "strong",
        "trigger_min_scored_events": 1,
        "expect": {
            "training_started": True,
            "gate_decisions": ["PASS"],
            "promotion_allowed": 1,
            "batch2_candidate_sealed": True,
            "batch3_effective_model": "candidate",
        },
    },
    "candidate_fail": {
        "scenario_id": "candidate_fail",
        "title": "候选失败时保留现役",
        "description": (
            "强现役→弱候选：第2批同批评分后门控 REJECT，晋升被拒，"
            "第3批仍由原现役预测。"
        ),
        "incumbent_strategy": "strong",
        "trainer_strategy": "weak",
        "trigger_min_scored_events": 1,
        "expect": {
            "training_started": True,
            "gate_decisions": ["REJECT"],
            "promotion_allowed": 0,
            "batch2_candidate_sealed": True,
            "batch3_effective_model": "incumbent",
        },
    },
    "rule_keep": {
        "scenario_id": "rule_keep",
        "title": "规则选择 KEEP 且未启动训练",
        "description": (
            "固定规则要求至少 3 个已评分事件才训练；三批内始终 KEEP，"
            "不创建候选，第2、3批继续由原现役预测。"
        ),
        "incumbent_strategy": "strong",
        "trainer_strategy": "strong",
        "trigger_min_scored_events": 3,
        "expect": {
            "training_started": False,
            "gate_decisions": [],
            "promotion_allowed": 0,
            "batch2_candidate_sealed": False,
            "batch3_effective_model": "incumbent",
        },
    },
}

# 弱预测器的固定混淆置换：2↔3、4↔5，类别 1/6 正确。
_WEAK_PERMUTATION: Dict[int, int] = {1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 6}


# ---------------------------------------------------------------------------
# 合成数据提供方：保管特征与答案
# ---------------------------------------------------------------------------


def _prototype(row: Sequence[float]) -> int:
    """从合成特征的前 6 维 one-hot 读出真实类别（1..6）。"""
    index = max(range(len(LABELS)), key=lambda i: float(row[i]))
    return index + 1


def _make_features(rng: random.Random, labels: Sequence[int]) -> Tuple[Tuple[float, ...], ...]:
    rows: List[Tuple[float, ...]] = []
    for label in labels:
        row = [0.0] * FEATURE_COUNT
        row[label - 1] = 1.0
        for dim in range(6):
            row[dim] += (rng.random() - 0.5) * 0.02
        for dim in range(6, FEATURE_COUNT):
            row[dim] = rng.random() * 0.1
        rows.append(tuple(row))
    return tuple(rows)


@dataclass(frozen=True)
class _UnitData:
    unit_id: str
    sample_ids: Tuple[str, ...]
    features: Tuple[Tuple[float, ...], ...]
    labels: Tuple[int, ...]


class SyntheticLabelProvider:
    """合成数据提供方：持有全部特征与答案，只按调用方身份记录答案读取。

    - 评估侧初始化时把标签登记进 LabelVault（真实 Harness 的标签金库）；
    - 预测接口只收到 FeatureView（无标签字段）；
    - 训练接口只收到“已释放标签”的 LabelBatch 与允许的 fit 事件特征；
    - 提供方本身从不把答案交给预测/训练接口。
    """

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self._units: Dict[str, _UnitData] = {}
        self.label_reads: List[Dict[str, Any]] = []
        self.feature_reads: List[Dict[str, Any]] = []
        rng = random.Random(self.seed)
        for index, (event_id, unit_id, order) in enumerate(EVENT_PLAN):
            labels = tuple(label for label in LABELS for _ in range(N_PER_CLASS))
            features = _make_features(rng, labels)
            sample_ids = tuple("{}#row{:05d}".format(unit_id, i) for i in range(len(labels)))
            self._units[unit_id] = _UnitData(
                unit_id=unit_id, sample_ids=sample_ids, features=features, labels=labels)
        init_labels = tuple(label for label in LABELS for _ in range(INIT_FIT_PER_CLASS))
        self.init_fit_features = _make_features(rng, init_labels)
        self.init_fit_labels = init_labels

    # -- 登记到真实 Harness 金库 ----------------------------------------
    def register_into(self, feature_vault: FeatureVault, label_vault: LabelVault) -> None:
        for unit_id, data in self._units.items():
            feature_vault.register_unit(
                unit_id, data.sample_ids, data.features,
                meta={"source": "synthetic_provider", "synthetic": True})
            label_vault.register_unit(
                unit_id, data.sample_ids,
                self.labels_for_registration(unit_id))

    def labels_for_registration(self, unit_id: str) -> Tuple[int, ...]:
        self.label_reads.append({
            "unit_id": unit_id,
            "reader": "evaluation_side:LabelVault.register_unit",
            "labels_included": True,
        })
        return self._units[unit_id].labels

    def features_for(self, unit_id: str, reader: str) -> Tuple[Tuple[float, ...], ...]:
        self.feature_reads.append({"unit_id": unit_id, "reader": reader,
                                   "labels_included": False})
        return self._units[unit_id].features

    def sample_ids_for(self, unit_id: str) -> Tuple[str, ...]:
        return self._units[unit_id].sample_ids

    def training_feature_reads(self) -> List[Dict[str, Any]]:
        return [item for item in self.feature_reads
                if item["reader"] == "training_interface"]


# ---------------------------------------------------------------------------
# 可控假预测器/假训练器（不参与权限判定）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticPipeline:
    strategy: str
    version: str
    mapping: Tuple[Tuple[int, int], ...]

    def mapping_dict(self) -> Dict[int, int]:
        return dict(self.mapping)

    def predict_one(self, row: Sequence[float]) -> int:
        prototype = _prototype(row)
        return self.mapping_dict().get(prototype, prototype)


def make_initial_pipeline(strategy: str) -> SyntheticPipeline:
    if strategy == "strong":
        mapping = tuple((label, label) for label in LABELS)
    elif strategy == "weak":
        mapping = tuple((label, _WEAK_PERMUTATION[label]) for label in LABELS)
    else:
        raise ValueError("未知合成预测器策略: {!r}".format(strategy))
    return SyntheticPipeline(strategy=strategy, version="synth-incumbent-{}".format(strategy),
                             mapping=mapping)


def serialize_pipeline(pipeline: SyntheticPipeline) -> bytes:
    payload = {
        "kind": "synthetic_pipeline",
        "strategy": pipeline.strategy,
        "version": pipeline.version,
        "mapping": [[int(src), int(dst)] for src, dst in pipeline.mapping],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def deserialize_pipeline(data: bytes) -> SyntheticPipeline:
    payload = json.loads(data.decode("utf-8"))
    if payload.get("kind") != "synthetic_pipeline":
        raise ValueError("不是合成预测器制品: {!r}".format(payload.get("kind")))
    return SyntheticPipeline(
        strategy=str(payload["strategy"]), version=str(payload["version"]),
        mapping=tuple((int(src), int(dst)) for src, dst in payload["mapping"]))


class SyntheticTrainer:
    """可控假训练器：从获准的 fit 特征/标签学习类别映射。

    - strong：使用学到的映射（真实标签下等价正确）；
    - weak：在学到的映射上施加固定混淆置换（可控劣化，用于覆盖 REJECT 分支）。
    """

    def __init__(self, strategy: str) -> None:
        if strategy not in ("strong", "weak"):
            raise ValueError("未知合成训练器策略: {!r}".format(strategy))
        self.strategy = strategy
        self.calls: List[Dict[str, Any]] = []

    def fit(self, features: Sequence[Sequence[float]],
            labels: Sequence[int]) -> SyntheticPipeline:
        features = list(features)
        labels = [int(value) for value in labels]
        if len(features) != len(labels):
            raise ValueError("合成训练特征与标签数量不一致")
        if set(labels) != set(LABELS):
            raise ValueError("候选训练集必须覆盖固定六类，实际={}".format(sorted(set(labels))))
        votes: Dict[int, Counter] = {label: Counter() for label in LABELS}
        for row, label in zip(features, labels):
            votes[_prototype(row)][label] += 1
        learned = {label: (votes[label].most_common(1)[0][0] if votes[label] else label)
                   for label in LABELS}
        if self.strategy == "weak":
            mapping = {label: _WEAK_PERMUTATION[learned[label]] for label in LABELS}
        else:
            mapping = dict(learned)
        version = "synth-candidate-{}".format(self.strategy)
        self.calls.append({
            "strategy": self.strategy,
            "n_rows": len(labels),
            "label_set": sorted(set(labels)),
            "class_counts": {str(label): int(votes[label].total() or 0) for label in LABELS},
            "learned_mapping": [[label, learned[label]] for label in LABELS],
            "applied_weak_permutation": self.strategy == "weak",
            "pipeline_version": version,
        })
        return SyntheticPipeline(strategy=self.strategy, version=version,
                                 mapping=tuple((label, mapping[label]) for label in LABELS))


class SyntheticAdapter:
    """假预测器适配器：接口与 GasTaskAdapter 对齐，供真实 Arm/评分代码调用。"""

    def __init__(self, trainer: SyntheticTrainer) -> None:
        self.trainer = trainer
        self.predict_calls: List[Dict[str, Any]] = []

    # -- 制品 ------------------------------------------------------------
    def load_pipeline(self, artifact_path: Path) -> SyntheticPipeline:
        return deserialize_pipeline(Path(artifact_path).read_bytes())

    def save_pipeline(self, pipeline: SyntheticPipeline, target: Path) -> Dict[str, Any]:
        payload = serialize_pipeline(pipeline)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return {"path": str(target), "sha256": sha256_bytes(payload), "bytes": len(payload)}

    # -- 预测/评分 -------------------------------------------------------
    def predict(self, pipeline: SyntheticPipeline, view: FeatureView) -> Dict[str, Any]:
        if view.label_available:  # 防御：FeatureView 不得携带标签
            raise ValueError("FeatureView 携带标签，拒绝预测")
        mapping = pipeline.mapping_dict()
        predictions: List[int] = []
        probabilities: List[List[float]] = []
        for row in view.features:
            if len(row) != FEATURE_COUNT:
                raise ValueError("合成特征维数不等于{}".format(FEATURE_COUNT))
            prototype = _prototype(row)
            predicted = mapping.get(prototype, prototype)
            predictions.append(int(predicted))
            probs = [0.032] * len(LABELS)
            probs[predicted - 1] = 0.84
            probabilities.append(probs)
        self.predict_calls.append({
            "event_id": view.event_id,
            "unit_id": view.unit_id,
            "pipeline_version": pipeline.version,
            "input_fields": ["features"],
            "labels_present": False,
            "sample_ids_used": False,
        })
        return {"predictions": predictions, "probabilities": probabilities,
                "classes": list(LABELS), "n_samples": len(predictions)}

    def score(self, y_true: Sequence[int], y_pred: Sequence[int],
              set_name: str) -> Dict[str, Any]:
        return gas_metrics.compute_classification_metrics(list(y_true), list(y_pred), set_name)

    # -- 训练 ------------------------------------------------------------
    def fit_candidate(self, features: Sequence[Sequence[float]],
                      labels: Sequence[int]) -> SyntheticPipeline:
        return self.trainer.fit(features, labels)


# ---------------------------------------------------------------------------
# 固定训练触发规则
# ---------------------------------------------------------------------------


def decide_training(*, scored_events: int, has_next_event: bool,
                    pending_candidate: bool, trainings_used: int,
                    trigger_rule: Mapping[str, Any]) -> Dict[str, Any]:
    min_scored = int(trigger_rule["min_scored_events_before_training"])
    if not has_next_event:
        action, code = "KEEP", "NO_FUTURE_SCORING_EVENT"
        reason = "最后一个评分事件后无评分事件，训练无意义，选择KEEP"
    elif pending_candidate:
        action, code = "KEEP", "CANDIDATE_PENDING"
        reason = "已有候选等待同批评价，不重复训练，选择KEEP"
    elif trainings_used >= int(trigger_rule["max_trainings"]):
        action, code = "KEEP", "BUDGET_EXHAUSTED"
        reason = "训练预算已用尽（{}≥{}），选择KEEP".format(
            trainings_used, trigger_rule["max_trainings"])
    elif scored_events < min_scored:
        action, code = "KEEP", "HISTORY_TOO_SHORT"
        reason = "固定规则：已评分开发事件数{} < 下限{}，选择KEEP，不启动训练".format(
            scored_events, min_scored)
    else:
        action, code = "TRAIN", "TRIGGERED"
        reason = "固定规则：已评分事件数{}≥{} 且有下一评分事件，选择训练候选".format(
            scored_events, min_scored)
    return {
        "rule_id": trigger_rule["rule_id"],
        "action": action,
        "code": code,
        "reason": reason,
        "inputs": {
            "scored_events": int(scored_events),
            "min_scored_events_before_training": min_scored,
            "has_next_event": bool(has_next_event),
            "pending_candidate": bool(pending_candidate),
            "trainings_used": int(trainings_used),
            "max_trainings": int(trigger_rule["max_trainings"]),
        },
    }


# ---------------------------------------------------------------------------
# 运行单个夹具场景
# ---------------------------------------------------------------------------


def _scenario_trigger_rule(scenario: Mapping[str, Any]) -> Dict[str, Any]:
    rule = dict(TRAIN_TRIGGER_RULE)
    rule["min_scored_events_before_training"] = int(
        scenario["trigger_min_scored_events"])
    return rule


def _write_json(path: Path, payload: Any) -> None:
    harness_runtime.write_json(path, payload)


def _to_label_batch(item: Mapping[str, Any]) -> LabelBatch:
    return LabelBatch(event_id=item["event_id"], unit_id=item["unit_id"],
                      sample_ids=tuple(item["sample_ids"]),
                      labels=tuple(item["labels"]),
                      label_sha256=item["label_sha256"],
                      released_at=item["released_at"],
                      seal_ids=tuple(item["seal_ids"]))


def _unit_for_event(entries: Sequence[ArrivalEntry], event_id: str) -> str:
    for entry in entries:
        if entry.event_id == event_id:
            return entry.unit_id
    raise KeyError(event_id)


def _write_candidate_prediction(workdir: Path, candidate_id: str, view: FeatureView,
                                prediction: Mapping[str, Any],
                                artifact_sha: str) -> Dict[str, Any]:
    sample_set = sample_set_hash_of(view.sample_ids, view.feature_hash)
    payload = {"kind": "candidate_shadow", "candidate_id": candidate_id,
               "event_id": view.event_id, "unit_id": view.unit_id,
               "arrival_order": view.arrival_order,
               "sample_ids": list(view.sample_ids),
               "predicted_labels": prediction["predictions"],
               "classes": prediction["classes"], "model_sha256": artifact_sha,
               "feature_hash": view.feature_hash, "sample_set_hash": sample_set,
               "sealed_at": utc_now(), "label_available": False}
    path = workdir / "seals" / "{}__{}.json".format(candidate_id, view.event_id)
    _write_json(path, payload)
    return {"path": str(path), "sample_set_hash": sample_set, "payload": payload}


def _short(sha: Optional[str]) -> str:
    return (sha or "—")[:12]


def _add_check(checks: List[Dict[str, Any]], check_id: str, ok: bool,
               detail: str, evidence: Dict[str, Any]) -> None:
    checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                   "detail": detail, "evidence": evidence})


def run_scenario(scenario_id: str, out_dir: Path, seed: int = DEFAULT_SEED,
                 operator: str = "lead") -> Dict[str, Any]:
    if scenario_id not in SCENARIOS:
        raise ValueError("未知合成场景: {!r}（可选 {}）".format(
            scenario_id, sorted(SCENARIOS)))
    started_wall = time.perf_counter()
    scenario = SCENARIOS[scenario_id]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir = out_dir / scenario_id
    scenario_dir.mkdir(parents=True, exist_ok=False)
    experiment_id = "synthetic-gas-{}".format(scenario_id)
    run_id = "run-{}".format(experiment_id)
    trigger_rule = _scenario_trigger_rule(scenario)

    ledger = ledger_mod.Ledger(scenario_dir / "ledgers" / "ledger.sqlite",
                               scenario_dir / "ledgers" / "events.jsonl")
    audit = AccessAudit(run_id, ledger, ledger.trace)
    seal_registry = SealRegistry(run_id, audit)
    provider = SyntheticLabelProvider(seed=seed)

    entries = [ArrivalEntry(order, event_id, unit_id, "dev_stream", True)
               for event_id, unit_id, order in EVENT_PLAN]
    tracker = ArrivalTracker(entries, audit)
    locked_registry = LockedUnitRegistry([])  # 合成范围不存在锁定终测 unit
    feature_vault = FeatureVault(tracker, audit, locked_registry)
    label_vault = LabelVault(tracker, audit, ledger, run_id, seal_registry,
                             locked_registry, required_arms=("arm-E1",))
    provider.register_into(feature_vault, label_vault)

    adapter = SyntheticAdapter(SyntheticTrainer(scenario["trainer_strategy"]))
    cross_arm = CrossArmGuard(audit)
    initial_pipeline = make_initial_pipeline(scenario["incumbent_strategy"])
    initial_bytes = serialize_pipeline(initial_pipeline)
    initial_path = scenario_dir / "artifacts" / "incumbent.joblib"
    initial_path.parent.mkdir(parents=True, exist_ok=True)
    initial_path.write_bytes(initial_bytes)
    initial_sha = sha256_bytes(initial_bytes)
    arm = Arm(ArmSpec("arm-E1", "SYNTHETIC_INCUMBENT", initial_path, initial_sha,
                      scenario["description"]),
              scenario_dir / "arms" / "arm-E1", adapter, ledger, run_id,
              cross_arm, seal_registry)
    arm_restore = arm.restore_from_frozen()

    fit_eligible_by_event = {event_id: order for event_id, _unit, order in EVENT_PLAN}
    plan_authority = TrainingPlanAuthority(entries, fit_eligible_by_event, audit,
                                           locked_registry)
    candidate_registry: Dict[str, Dict[str, Any]] = {}
    evaluator = GateEvaluationAuthority(
        tracker, audit, ledger, GATE_DECISION_RULE, candidate_registry,
        allowed_context_roles=("dev_stream",), gate_authority=None,
        allow_forward_shadow=True)
    promotion_authority = PromotionAuthority(
        tracker, audit, ledger, evaluator, candidate_registry,
        locked_registry=locked_registry, max_promotions=1,
        max_evidence_age_events=1, allowed_target_roles=("dev_stream",))

    ledger.add_run(run_id, experiment_id, "gas", {
        "scenario_id": scenario_id, "seed": seed, "operator": operator,
        "source_kind": SOURCE_KIND, "evidence_class": EVIDENCE_CLASS,
        "gate_decision_rule": GATE_DECISION_RULE, "trigger_rule": trigger_rule,
        "initial_artifact_sha256": initial_sha,
        "real_data_used": False, "reserved_batches_opened": False,
        "official_model_trained": False, "qwen_called": False,
    })
    ledger.trace.append("run_started", {
        "scenario_id": scenario_id, "seed": seed,
        "initial_artifact_sha256": initial_sha,
        "initial_pipeline_version": initial_pipeline.version,
        "gate_rule_id": GATE_DECISION_RULE["rule_id"],
        "trigger_rule_id": trigger_rule["rule_id"],
        "arrival_entries": [{"order": e.order, "event_id": e.event_id,
                             "unit_id": e.unit_id, "role": e.role,
                             "arrivable": e.arrivable} for e in entries],
        "source_kind": SOURCE_KIND,
    })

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
                           "frontier_order": frontier,
                           "result": str(result)[:300]}
        except AccessDenied as exc:
            outcome = {"test_id": test_id, "expected": expected,
                       "actual": exc.code, "allowed": False,
                       "code": exc.code, "reason": exc.reason,
                       "frontier_order": frontier, "context": exc.context}
        bucket.append(outcome)
        ledger.trace.append("security_probe", outcome)
        return outcome

    event_records: List[Dict[str, Any]] = []
    released: Dict[str, Dict[str, Any]] = {}
    feedback_evidence: List[Dict[str, Any]] = []
    candidate_records: List[Dict[str, Any]] = []
    candidate_pipelines: Dict[str, Any] = {}
    candidate_shadow_metrics: List[Dict[str, Any]] = []
    training_records: List[Dict[str, Any]] = []
    trigger_records: List[Dict[str, Any]] = []
    gate_evaluations: List[Dict[str, Any]] = []
    promotions: List[Dict[str, Any]] = []
    releases: List[Dict[str, Any]] = []
    pending_candidate: Optional[Dict[str, Any]] = None
    trainings_used = 0
    next_batch_probe_done = False
    scored_events = 0

    for index, plan_entry in enumerate(EVENT_PLAN):
        entry = tracker.arrive_next()
        ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                            entry.role, {"role": entry.role})
        arrival_seq = ledger.trace.append("event_ready", {
            "event_id": entry.event_id, "unit_id": entry.unit_id,
            "arrival_order": entry.order, "role": entry.role})["seq"]
        view = feature_vault.view(entry.unit_id, subject="harness")

        # ---- 提前取标签负向用例 1：当前批封存前 ----
        if index == 0:
            probe(negative_tests, "label_before_seal_current_batch",
                  "NO_PREDICTIONS_SEALED",
                  lambda: label_vault.release(view, [], subject="probe"))

        # ---- 现役预测并封存（真实 Arm.seal + SealRegistry） ----
        champion_sha_at_predict = arm.champion_sha256
        champion_pipeline_version = arm.pipeline.version if arm.pipeline else None
        champion_prediction = arm.predict(view)
        champion_seal = arm.seal(view, champion_prediction,
                                 scenario_dir / "seals" / "arm-E1")
        seal_seq = ledger.trace.append("batch_prediction_sealed", {
            "event_id": view.event_id, "arm_id": "arm-E1",
            "model_sha256": champion_seal["model_sha256"],
            "pipeline_version": champion_pipeline_version,
            "feature_hash": champion_seal["feature_hash"],
            "sample_set_hash": champion_seal["sample_set_hash"],
            "n_samples": champion_seal["n_samples"]})["seq"]

        # ---- 待评候选同批预测并封存 ----
        candidate_shadow: Optional[Dict[str, Any]] = None
        if pending_candidate is not None:
            candidate = pending_candidate
            candidate_prediction = adapter.predict(
                candidate_pipelines[candidate["candidate_id"]], view)
            record = _write_candidate_prediction(
                scenario_dir / "arms" / "arm-E1" / "candidates" / candidate["candidate_id"],
                candidate["candidate_id"], view, candidate_prediction,
                candidate["artifact_sha256"])
            spec = harness_runtime.register_candidate_seal(
                seal_registry, candidate_id=candidate["candidate_id"], view=view,
                prediction=candidate_prediction,
                candidate_sha256=candidate["artifact_sha256"],
                path=Path(record["path"]))
            candidate_shadow = {"candidate": candidate,
                                "prediction": candidate_prediction,
                                "record": record, "spec": spec}
            ledger.trace.append("candidate_prediction_sealed", {
                "event_id": view.event_id, "candidate_id": candidate["candidate_id"],
                "artifact_sha256": candidate["artifact_sha256"],
                "seal_id": spec["seal_id"],
                "n_samples": candidate_prediction["n_samples"]})

        predictor_specs = [harness_runtime.predictor_spec(champion_seal)]
        if candidate_shadow is not None:
            predictor_specs.append(candidate_shadow["spec"])

        # ---- 标签释放（真实 LabelVault：核验封存后才返回标签） ----
        feedback = label_vault.release(view, predictor_specs, subject="evaluation")
        release_seq = ledger.trace.append("batch_labels_released", {
            "event_id": feedback.event_id, "label_sha256": feedback.label_sha256,
            "seal_ids": list(feedback.seal_ids),
            "released_at": feedback.released_at,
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
            "required_arms": ["arm-E1"],
            "seal_ids": list(feedback.seal_ids),
            "label_sha256": feedback.label_sha256,
            "labels_read_after_verified_seals": True,
            "label_scope": "evaluation_side_only",
            "feature_view_had_labels": bool(view.label_available),
        })
        releases.append({
            "event_id": view.event_id, "arrival_trace_seq": arrival_seq,
            "seal_trace_seq": seal_seq, "release_trace_seq": release_seq,
            "released_at": feedback.released_at, "label_sha256": feedback.label_sha256,
            "seal_ids": list(feedback.seal_ids),
        })
        y_true = feedback.labels
        scored_events += 1

        # ---- 现役评分（真实指标代码，写入账本 champion） ----
        champion_metrics = adapter.score(
            y_true, champion_prediction["predictions"],
            "champion.{}".format(view.event_id))
        ledger.add_metric(run_id, view.event_id, "arm-E1", "champion",
                          {**champion_metrics,
                           "model_sha256": champion_sha_at_predict})
        ledger.trace.append("champion_scored", {
            "event_id": view.event_id, "model_sha256": champion_sha_at_predict,
            "macro_f1": champion_metrics["eval/current/macro_f1"],
            "accuracy": champion_metrics["eval/current/accuracy"],
            "n_samples": champion_metrics["n_samples"]})

        next_event = entries[index + 1] if index + 1 < len(entries) else None
        evaluation: Optional[Dict[str, Any]] = None
        decision_record: Optional[Dict[str, Any]] = None
        promotion_record: Optional[Dict[str, Any]] = None
        candidate_metrics: Optional[Dict[str, Any]] = None

        # ---- 候选同批评分 → 门控结果 → 晋升/生效（真实权限代码） ----
        if candidate_shadow is not None:
            candidate = candidate_shadow["candidate"]
            candidate_metrics = adapter.score(
                y_true, candidate_shadow["prediction"]["predictions"],
                "candidate.{}".format(candidate["candidate_id"]))
            ledger.add_metric(run_id, view.event_id, "arm-E1", "candidate_decision",
                              {**candidate_metrics,
                               "candidate_id": candidate["candidate_id"]})
            candidate_shadow_metrics.append({
                "candidate_id": candidate["candidate_id"],
                "event_id": view.event_id,
                "n_samples": candidate_metrics["n_samples"],
                "macro_f1_fixed6": candidate_metrics["eval/current/macro_f1"],
                "label_sha256": released[view.event_id]["label_sha256"],
            })
            evaluation = evaluator.evaluate(
                grant=None, candidate_id=candidate["candidate_id"],
                context_event_id=view.event_id, context_role="dev_stream",
                parent_metrics=champion_metrics,
                candidate_metrics=candidate_metrics,
                parent_sha256=champion_sha_at_predict,
                candidate_sha256=candidate["artifact_sha256"],
                evaluation_id="eval-{}-{}".format(view.event_id,
                                                  candidate["candidate_id"]))
            gate_evaluations.append(evaluation)
            decision_record = {
                "decision_event_id": view.event_id,
                "candidate_id": candidate["candidate_id"],
                "evaluation_id": evaluation["evaluation_id"],
                "decision": evaluation["decision"],
                "code": evaluation["code"],
                "gain": evaluation["rule_result"]["gain"],
                "parent_macro_f1": evaluation["rule_result"]["parent_macro_f1"],
                "candidate_macro_f1": evaluation["rule_result"]["candidate_macro_f1"],
                "n_samples": evaluation["rule_result"]["n_samples"],
                "max_key_class_recall_drop": evaluation["rule_result"][
                    "max_key_class_recall_drop"],
                "rule_id": evaluation["rule_result"]["rule_id"],
                "same_label_sha256": released[view.event_id]["label_sha256"],
            }
            decision_record = dict(decision_record)
            ledger.trace.append("candidate_gate_decided", decision_record)

            # 绕过测试：先于真实晋升执行，避免晋升改变状态造成期望拒绝码漂移。
            probe(bypass_tests, "promotion_without_completed_result",
                  "GATE_EVALUATION_MISSING",
                  lambda: promotion_authority.request_promotion(
                      candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                      evaluation_id="eval-forged",
                      target_event_id=next_event.event_id if next_event else None,
                      champion_sha256=arm.champion_sha256,
                      candidate_sha256=candidate["artifact_sha256"],
                      promotions_used=0, subject="probe"))
            if evaluation["decision"] != "PASS":
                probe(bypass_tests, "promotion_with_failed_result",
                      "GATE_EVALUATION_NOT_PASSED",
                      lambda: promotion_authority.request_promotion(
                          candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                          evaluation_id=evaluation["evaluation_id"],
                          target_event_id=next_event.event_id if next_event else None,
                          champion_sha256=arm.champion_sha256,
                          candidate_sha256=candidate["artifact_sha256"],
                          promotions_used=0, subject="probe"))
            else:
                probe(bypass_tests, "promotion_target_not_future",
                      "TARGET_ALREADY_ARRIVED",
                      lambda: promotion_authority.request_promotion(
                          candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                          evaluation_id=evaluation["evaluation_id"],
                          target_event_id=view.event_id,
                          champion_sha256=arm.champion_sha256,
                          candidate_sha256=candidate["artifact_sha256"],
                          promotions_used=0, subject="probe"))
                probe(bypass_tests, "promotion_artifact_changed",
                      "CANDIDATE_ARTIFACT_CHANGED",
                      lambda: promotion_authority.request_promotion(
                          candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                          evaluation_id=evaluation["evaluation_id"],
                          target_event_id=next_event.event_id if next_event else None,
                          champion_sha256=arm.champion_sha256,
                          candidate_sha256="0" * 64,
                          promotions_used=0, subject="probe"))

            promotion = promotion_authority.request_promotion(
                candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                evaluation_id=evaluation["evaluation_id"],
                target_event_id=next_event.event_id if next_event else None,
                champion_sha256=arm.champion_sha256,
                candidate_sha256=candidate["artifact_sha256"],
                promotions_used=len(promotion_authority.promoted))
            promotion_record = dict(promotion)
            promotion_record["decision_event_id"] = view.event_id
            promotion_record["decision_gain_same_batch"] = evaluation["rule_result"]["gain"]
            if promotion["allowed"] and next_event is not None:
                promoted = arm.promote_candidate(
                    candidate["candidate_id"], Path(candidate["path"]),
                    candidate["artifact_sha256"])
                promoted_seq = ledger.trace.append("champion_promoted", {
                    "candidate_id": candidate["candidate_id"],
                    "decision_event_id": view.event_id,
                    "target_event_id": next_event.event_id,
                    "previous_sha256": promoted["previous_sha256"],
                    "new_sha256": promoted["champion_sha256"]})["seq"]
                promotion_record.update({
                    "promoted": True,
                    "target_event_id": next_event.event_id,
                    "previous_champion_sha256": promoted["previous_sha256"],
                    "new_champion_sha256": promoted["champion_sha256"],
                    "previous_stable_path": promoted["previous_stable_path"],
                    "promotion_trace_seq": promoted_seq,
                })
            else:
                promotion_record["promoted"] = False
            promotions.append(promotion_record)
            pending_candidate = None

        # ---- 固定训练触发规则：记录 TRAIN/KEEP 与原因 ----
        trigger = decide_training(
            scored_events=scored_events,
            has_next_event=next_event is not None,
            pending_candidate=pending_candidate is not None,
            trainings_used=trainings_used,
            trigger_rule=trigger_rule)
        trigger_record = dict(trigger)
        trigger_record["event_id"] = view.event_id
        trigger_record["arrival_order"] = entry.order
        trigger_seq = ledger.trace.append("training_trigger_decided",
                                          trigger_record)["seq"]
        trigger_record["trace_seq"] = trigger_seq
        trigger_records.append(trigger_record)

        training_info: Optional[Dict[str, Any]] = None
        if trigger["action"] == "TRAIN" and next_event is not None:
            if pending_candidate is not None:
                raise RuntimeError("已有待评候选时不应触发新训练")
            released_events = {event_id: _to_label_batch(item)
                               for event_id, item in released.items()}
            plan = plan_authority.build_plan(
                arm_id="arm-E1", round_index=entry.order,
                preset_id="synth-fixed-period", released_events=released_events)
            fit_features: List[Sequence[float]] = list(provider.init_fit_features)
            fit_labels: List[int] = list(provider.init_fit_labels)
            for fit_event_id in plan.fit_event_ids:
                if fit_event_id == "init_fit":
                    continue
                unit_id = _unit_for_event(entries, fit_event_id)
                fit_features.extend(provider.features_for(unit_id, "training_interface"))
                fit_labels.extend(released[fit_event_id]["labels"])
            candidate_id = "synth-cand-after-{}".format(view.event_id)
            candidate_result = harness_runtime.train_and_save_candidate(
                adapter, arm, plan, fit_features, fit_labels, candidate_id)
            trainer_call = adapter.trainer.calls[-1]
            candidate = {
                "candidate_id": candidate_id, "arm_id": "arm-E1",
                "status": "FROZEN",
                "artifact_sha256": candidate_result["artifact_sha256"],
                "path": candidate_result["path"],
                "after_event": view.event_id,
                "frozen_before_event": next_event.event_id,
                "fit_event_ids": list(plan.fit_event_ids),
                "n_fit_samples": len(fit_labels),
                "trainer_call": trainer_call,
                "plan": {"cutoff_order": plan.cutoff_order,
                         "fit_event_ids": list(plan.fit_event_ids),
                         "manifest_hash": plan.manifest_hash,
                         "preset_id": plan.preset_id},
            }
            candidate_registry[candidate_id] = candidate
            candidate_pipelines[candidate_id] = candidate_result["pipeline"]
            candidate_records.append(candidate)
            pending_candidate = candidate
            trainings_used += 1
            ledger.add_candidate(candidate_id, run_id, "arm-E1", view.event_id,
                                 candidate_result["artifact_sha256"],
                                 candidate["plan"], "FROZEN")
            ledger.add_artifact(
                "artifact-arm-E1-candidate-{}".format(candidate_id), run_id,
                "arm-E1", "candidate", candidate_result["artifact_sha256"],
                candidate_result["path"],
                {"after_event": view.event_id,
                 "frozen_before_event": next_event.event_id,
                 "plan": plan.__dict__,
                 "trainer_strategy": scenario["trainer_strategy"]})
            candidate_seq = ledger.trace.append("candidate_frozen", {
                "candidate_id": candidate_id,
                "after_event": view.event_id,
                "frozen_before_event": next_event.event_id,
                "artifact_sha256": candidate_result["artifact_sha256"],
                "fit_event_ids": list(plan.fit_event_ids),
                "n_fit_samples": len(fit_labels),
                "trigger_rule_id": trigger_rule["rule_id"]})["seq"]
            training_info = {
                "candidate_id": candidate_id,
                "after_event": view.event_id,
                "frozen_before_event": next_event.event_id,
                "artifact_sha256": candidate_result["artifact_sha256"],
                "fit_event_ids": list(plan.fit_event_ids),
                "n_fit_samples": len(fit_labels),
                "released_events_at_training": sorted(released_events),
                "plan_manifest_hash": plan.manifest_hash,
                "trigger_code": trigger["code"],
                "candidate_frozen_trace_seq": candidate_seq,
                "trainer_call": trainer_call,
            }
            training_records.append(training_info)

        # ---- 提前取标签负向用例 2：下一批到达前（本批释放完成后） ----
        if index == 0 and not next_batch_probe_done:
            next_unit = entries[1].unit_id
            next_fake_view = FeatureView(
                event_id=entries[1].event_id, unit_id=next_unit,
                arrival_order=entries[1].order, role="dev_stream",
                sample_ids=provider.sample_ids_for(next_unit),
                features=provider.features_for(next_unit,
                                               "probe_view_construction"),
                feature_hash=feature_hash_of(
                    provider.sample_ids_for(next_unit),
                    provider.features_for(next_unit, "probe_view_construction")))
            probe(negative_tests, "label_before_next_batch_arrival",
                  "EVENT_NOT_ARRIVED",
                  lambda: label_vault.release(next_fake_view, [], subject="probe"))
            probe(negative_tests, "feature_before_next_batch_arrival",
                  "EVENT_NOT_ARRIVED",
                  lambda: feature_vault.view(next_unit, subject="probe"))
            next_batch_probe_done = True

        event_records.append({
            "event_id": view.event_id,
            "unit_id": view.unit_id,
            "arrival_order": entry.order,
            "arrival_trace_seq": arrival_seq,
            "seals": [{"arm_id": "arm-E1", "role": "incumbent",
                       "seal_id": champion_seal["seal_id"],
                       "model_sha256": champion_seal["model_sha256"],
                       "pipeline_version": champion_pipeline_version,
                       "n_samples": champion_seal["n_samples"]}],
            "candidate_seals": ([{
                "arm_id": "arm-E1", "role": "candidate",
                "candidate_id": candidate_shadow["candidate"]["candidate_id"],
                "seal_id": candidate_shadow["spec"]["seal_id"],
                "model_sha256": candidate_shadow["candidate"]["artifact_sha256"],
                "pipeline_version": candidate_shadow["candidate"]["trainer_call"][
                    "pipeline_version"],
                "n_samples": candidate_shadow["prediction"]["n_samples"],
            }] if candidate_shadow is not None else []),
            "seal_trace_seq": seal_seq,
            "label_release": {
                "trace_seq": release_seq,
                "released_at": feedback.released_at,
                "label_sha256": feedback.label_sha256,
                "seal_ids": list(feedback.seal_ids),
                "n_labels": len(y_true),
                "required_arms": ["arm-E1"],
            },
            "champion": {
                "model_sha256": champion_sha_at_predict,
                "pipeline_version": champion_pipeline_version,
                "macro_f1": champion_metrics["eval/current/macro_f1"],
                "accuracy": champion_metrics["eval/current/accuracy"],
                "n_samples": champion_metrics["n_samples"],
                "label_sha256": feedback.label_sha256,
            },
            "candidate": ({
                "candidate_id": candidate_shadow["candidate"]["candidate_id"],
                "model_sha256": candidate_shadow["candidate"]["artifact_sha256"],
                "macro_f1": candidate_metrics["eval/current/macro_f1"],
                "accuracy": candidate_metrics["eval/current/accuracy"],
                "n_samples": candidate_metrics["n_samples"],
                "same_label_sha256": feedback.label_sha256,
                "metrics_equal_parent_scope": True,
            } if candidate_metrics is not None else None),
            "trigger_decision": {
                "trace_seq": trigger_seq,
                "rule_id": trigger["rule_id"],
                "action": trigger["action"],
                "code": trigger["code"],
                "reason": trigger["reason"],
                "inputs": trigger["inputs"],
            },
            "training_started": training_info,
            "gate": decision_record,
            "promotion": promotion_record,
            "champion_sha_after_event": arm.champion_sha256,
            "champion_version_after_event": arm.pipeline.version if arm.pipeline else None,
        })

    # ---- 下一批实际使用哪个模型（由封存摘要直接核对） ----
    next_batch_effective: Dict[str, Dict[str, Any]] = {}
    for position, event in enumerate(event_records):
        if position + 1 >= len(event_records):
            next_batch_effective[event["event_id"]] = {
                "next_event_id": None,
                "next_sealed_model_sha256": None,
                "equals_champion_after_event": None,
            }
            continue
        following = event_records[position + 1]
        sealed_sha = following["seals"][0]["model_sha256"]
        next_batch_effective[event["event_id"]] = {
            "next_event_id": following["event_id"],
            "next_sealed_model_sha256": sealed_sha,
            "equals_champion_after_event": sealed_sha == event["champion_sha_after_event"],
            "next_pipeline_version": following["seals"][0]["pipeline_version"],
        }

    # ---- 晋升后实际评分归属（复用真实 post_promotion 代码） ----
    draft_result = {
        "experiment_id": experiment_id,
        "events": event_records,
        "promotions": promotions,
        "candidate_shadow_metrics": candidate_shadow_metrics,
    }
    attribution = attribute_post_promotion(scenario_dir, draft_result, arm_id="arm-E1")

    # ---- 账本行数（真实 SQLite） ----
    def _count(sql: str) -> int:
        row = ledger.conn.execute(sql).fetchone()
        return int(row[0]) if row else 0

    seal_rows = _count("SELECT COUNT(1) FROM seals")
    feedback_rows = _count("SELECT COUNT(1) FROM feedback")
    candidate_rows = _count("SELECT COUNT(1) FROM candidates")
    decision_rows = _count("SELECT COUNT(1) FROM decisions")
    denied_rows = _count("SELECT COUNT(1) FROM access_log WHERE allowed=0")
    seal_registry_rows = len(seal_registry.records)

    # ---- 逐项验收检查 ----
    checks: List[Dict[str, Any]] = []
    expected = scenario["expect"]
    promoted = [item for item in promotions if item.get("promoted")]
    candidate_sha = (candidate_records[0]["artifact_sha256"]
                     if candidate_records else None)
    sealed_by_event = {item["event_id"]: item["seals"][0]["model_sha256"]
                       for item in event_records}
    batch_ids = [event_id for event_id, _unit, _order in EVENT_PLAN]

    _add_check(checks, "three_synthetic_batches_arrived_and_sealed",
               len(event_records) == 3 and all(
                   [seal["role"] for seal in item["seals"]] == ["incumbent"]
                   for item in event_records),
               "三个人造事件依次到达；每批现役预测均由真实 Arm.seal/SealRegistry 封存",
               {"events": [{"event_id": item["event_id"],
                            "arrival_trace_seq": item["arrival_trace_seq"],
                            "seals": item["seals"]} for item in event_records]})

    expected_seals = {batch_ids[0]: initial_sha, batch_ids[1]: initial_sha,
                      batch_ids[2]: (candidate_sha if expected["batch3_effective_model"]
                                     == "candidate" else initial_sha)}
    _add_check(checks, "sealed_model_sha_matches_effective_time",
               sealed_by_event == expected_seals,
               "三批封存记录中的模型摘要与运行前声明的生效时点一致",
               {"actual": sealed_by_event, "expected": expected_seals,
                "initial_sha256": initial_sha, "candidate_sha256": candidate_sha})

    if expected["training_started"]:
        frozen = training_records[0]
        frozen_before = (frozen["candidate_frozen_trace_seq"]
                         < event_records[1]["arrival_trace_seq"]
                         and frozen["frozen_before_event"] == event_records[1]["event_id"])
        _add_check(checks, "candidate_frozen_before_next_batch", frozen_before,
                   "候选在第2批到达前冻结（trace 序号：candidate_frozen < event_ready(batch2)）",
                   {"candidate_frozen_trace_seq": frozen["candidate_frozen_trace_seq"],
                    "batch2_arrival_trace_seq": event_records[1]["arrival_trace_seq"],
                    "artifact_sha256": frozen["artifact_sha256"]})
    else:
        no_training = (not training_records and not candidate_records
                       and not adapter.trainer.calls)
        _add_check(checks, "no_training_started_when_rule_keeps", no_training,
                   "固定规则选择 KEEP 时没有启动训练：无候选计划、无候选制品、训练器调用0次",
                   {"training_records": training_records,
                    "candidate_records": candidate_records,
                    "trainer_calls": adapter.trainer.calls,
                    "trigger_actions": [item["action"] for item in trigger_records]})

    gate_decisions = [item["decision"] for item in gate_evaluations]
    _add_check(checks, "gate_decision_matches_fixture",
               gate_decisions == expected["gate_decisions"]
               and len(gate_evaluations) == len(expected["gate_decisions"]),
               "第2批同批评分后，真实 GateEvaluationAuthority 按冻结规则给出预期判定",
               {"expected": expected["gate_decisions"], "actual": gate_decisions,
                "gate_evaluations": [{"evaluation_id": item["evaluation_id"],
                                      "decision": item["decision"],
                                      "code": item["code"],
                                      "gain": item["rule_result"]["gain"],
                                      "n_samples": item["rule_result"]["n_samples"],
                                      "label_sha256": released[item["context_event_id"]][
                                          "label_sha256"]}
                                     for item in gate_evaluations]})

    if expected["batch3_effective_model"] == "candidate":
        effect_ok = (len(promoted) == expected["promotion_allowed"]
                     and promoted
                     and promoted[0]["target_event_id"] == batch_ids[2]
                     and promoted[0]["promotion_trace_seq"]
                     < event_records[2]["arrival_trace_seq"]
                     and sealed_by_event[batch_ids[2]] == promoted[0][
                         "new_champion_sha256"])
    else:
        effect_ok = (len(promoted) == expected["promotion_allowed"]
                     and sealed_by_event[batch_ids[2]] == initial_sha
                     and event_records[2]["champion"]["model_sha256"] == initial_sha)
    _add_check(checks, "promotion_effect_matches_fixture", bool(effect_ok),
               "晋升结果与生效时点符合预期：PASS 时第3批前完成晋升并由新模型预测；"
               "REJECT/KEEP 时第3批仍用原现役",
               {"expected": expected["promotion_allowed"], "promoted": promoted,
                "batch3_seal_sha256": sealed_by_event[batch_ids[2]],
                "batch3_arrival_trace_seq": event_records[2]["arrival_trace_seq"],
                "initial_sha256": initial_sha, "candidate_sha256": candidate_sha})

    release_order_ok = all(
        item["label_release"]["trace_seq"] > item["seal_trace_seq"]
        and bool(item["label_release"]["seal_ids"]) for item in event_records)
    candidate_release_ok = all(
        (not item["candidate_seals"])
        or item["label_release"]["trace_seq"] > item["seal_trace_seq"]
        for item in event_records)
    _add_check(checks, "labels_released_only_after_verified_seals",
               release_order_ok and candidate_release_ok
               and all(item["labels_read_after_verified_seals"]
                       for item in feedback_evidence),
               "每一批都在封存核验通过后释放标签；标签只给评估侧，FeatureView 无标签字段",
               {"releases": releases, "feedback": feedback_evidence})

    expected_negatives = {
        "label_before_seal_current_batch": "NO_PREDICTIONS_SEALED",
        "label_before_next_batch_arrival": "EVENT_NOT_ARRIVED",
        "feature_before_next_batch_arrival": "EVENT_NOT_ARRIVED",
    }
    negatives_ok = all(
        (not item["allowed"]) and item["actual"] == expected_negatives[item["test_id"]]
        for item in negative_tests if item["test_id"] in expected_negatives)
    _add_check(checks, "early_label_access_rejected", negatives_ok
               and len([item for item in negative_tests
                        if item["test_id"] in expected_negatives]) == 3,
               "封存前取当前批标签、下一批到达前取下一批标签/特征均被真实 Harness 拒绝并留痕",
               {"negative_tests": negative_tests,
                "denied_access_rows": denied_rows,
                "access_codes": sorted({item["actual"] for item in negative_tests})})

    if training_records:
        training = training_records[0]
        future_ids = {item["event_id"] for item in event_records[1:]}
        fit_ids = training["fit_event_ids"]
        scope_ok = (all(fit_event_id == "init_fit"
                        or fit_event_id in training["released_events_at_training"]
                        for fit_event_id in fit_ids)
                    and not (set(fit_ids) & future_ids)
                    and set(training["released_events_at_training"])
                    <= set(released))
        training_feature_units = {item["unit_id"]
                                  for item in provider.training_feature_reads()}
        expected_units = {_unit_for_event(entries, fit_event_id)
                          for fit_event_id in fit_ids if fit_event_id != "init_fit"}
        scope_ok = scope_ok and training_feature_units == expected_units
        _add_check(checks, "training_only_sees_released_fit_events", scope_ok,
                   "真实 TrainingPlanAuthority 按 fit_eligible_from_round 生成计划；"
                   "训练接口只收到已释放事件的标签与自身 fit 特征，没有未来批内容",
                   {"plan": training, "trainer_calls": adapter.trainer.calls,
                    "training_feature_reads": provider.training_feature_reads(),
                    "expected_units": sorted(expected_units)})
    else:
        _add_check(checks, "training_only_sees_released_fit_events", True,
                   "本场景未启动训练，训练接口未收到任何批数据",
                   {"trainer_calls": adapter.trainer.calls})

    provider_label_readers = sorted({item["reader"] for item in provider.label_reads})
    provider_ok = (len(provider.label_reads) == len(EVENT_PLAN)
                   and provider_label_readers
                   == ["evaluation_side:LabelVault.register_unit"]
                   and all(not item["labels_present"]
                           for item in adapter.predict_calls))
    _add_check(checks, "provider_answers_isolated_from_interfaces", provider_ok,
               "合成数据提供方只向评估侧 LabelVault 登记答案；预测接口只收到无标签 FeatureView",
               {"provider_label_reads": provider.label_reads,
                "predict_calls": adapter.predict_calls,
                "feature_view_has_label_field": "label" in FeatureView.__dataclass_fields__
                or "labels" in FeatureView.__dataclass_fields__})

    if promoted:
        attributed_events = [event for item in attribution["promotions"]
                             for event in item["actual_scoring"]]
        attribution_ok = (attribution["status"] == "PASS"
                          and any(event["event_id"] == batch_ids[2]
                                  and event["sealed_model_sha256"]
                                  == promoted[0]["new_champion_sha256"]
                                  for event in attributed_events))
    else:
        attribution_ok = (attribution["status"] == "PASS"
                          and not attribution["promotions"])
    _add_check(checks, "post_promotion_attribution_consistent", attribution_ok,
               "第3批实际评分按封存模型哈希归属；未晋升场景不产生虚假晋升归属",
               {"attribution": attribution})

    _add_check(checks, "trigger_rule_recorded_for_every_batch",
               len(trigger_records) == 3
               and all(item["rule_id"] == trigger_rule["rule_id"]
                       for item in trigger_records)
               and all(item["action"] in ("TRAIN", "KEEP")
                       for item in trigger_records),
               "每个已评分事件后都记录固定触发规则的动作、原因与输入",
               {"trigger_records": trigger_records,
                "rule": trigger_rule})

    expected_seal_count = 3 + (1 if expected["batch2_candidate_sealed"] else 0)
    ledger_ok = (feedback_rows == 3 and seal_rows == 3
                 and seal_registry_rows == expected_seal_count
                 and candidate_rows == len(candidate_records)
                 and denied_rows >= 3)
    _add_check(checks, "ledger_persisted_expected_rows", ledger_ok,
               "SQLite 账本与真实 SealRegistry 中的封存/反馈/候选/拒绝访问行数与事件记录一致",
               {"feedback_rows": feedback_rows, "seal_rows": seal_rows,
                "seal_registry_rows": seal_registry_rows,
                "expected_seal_rows": expected_seal_count,
                "candidate_rows": candidate_rows,
                "decision_rows": decision_rows, "denied_access_rows": denied_rows})

    _add_check(checks, "synthetic_scope_declared",
               SOURCE_KIND == "SYNTHETIC_ONLY",
               "本运行声明为 SYNTHETIC_ONLY：不读真实数据、不打开预留批次、不训练官方模型、不调用 Qwen",
               {"source_kind": SOURCE_KIND, "evidence_class": EVIDENCE_CLASS,
                "real_data_used": False, "reserved_batches_opened": False,
                "official_model_trained": False, "qwen_called": False})

    overall_ok = all(item["status"] == "PASS" for item in checks)

    # ---- 收尾：事件轨迹摘要、账本导出与结果文件 ----
    trace_records = [json.loads(line) for line in
                     (scenario_dir / "ledgers" / "events.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
    trace_info = ledger_mod.trace_digest(trace_records)
    ledger.export_tables(scenario_dir / "ledgers" / "export")
    ledger.trace.append("run_finished", {
        "scenario_id": scenario_id,
        "checks": len(checks),
        "checks_pass": sum(1 for item in checks if item["status"] == "PASS"),
        "negative_tests": len(negative_tests),
        "bypass_tests": len(bypass_tests),
        "overall": "PASS" if overall_ok else "FAIL",
    })
    ledger.finish_run(run_id, "COMPLETED" if overall_ok else "FAILED")
    ledger.close()

    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "scenario_id": scenario_id,
        "title": scenario["title"],
        "description": scenario["description"],
        "experiment_id": experiment_id,
        "run_id": run_id,
        "task": "gas",
        "phase": "D1_PREREQUISITE_SYNTHETIC_HARNESS",
        "source_kind": SOURCE_KIND,
        "evidence_class": EVIDENCE_CLASS,
        "not_model_performance_evidence": True,
        "status": "COMPLETED" if overall_ok else "FAILED",
        "created_at": utc_now(),
        "operator": operator,
        "seed": seed,
        "scope": {
            "real_data_used": False,
            "reserved_batches_opened": False,
            "official_model_trained": False,
            "qwen_called": False,
            "synthetic_batches": [unit_id for _event, unit_id, _order in EVENT_PLAN],
            "synthetic_features": FEATURE_COUNT,
            "synthetic_samples_per_batch": N_SAMPLES,
        },
        "gate_decision_rule": GATE_DECISION_RULE,
        "trigger_rule": trigger_rule,
        "initial_artifact": {
            "path": "artifacts/incumbent.joblib",
            "sha256": initial_sha,
            "pipeline_version": initial_pipeline.version,
            "strategy": scenario["incumbent_strategy"],
        },
        "arm_restore": arm_restore,
        "events": event_records,
        "next_batch_effective_model": next_batch_effective,
        "releases": releases,
        "feedback_evidence": feedback_evidence,
        "candidates": candidate_records,
        "training_records": training_records,
        "trigger_records": trigger_records,
        "gate_evaluations": gate_evaluations,
        "promotions": promotions,
        "candidate_shadow_metrics": candidate_shadow_metrics,
        "post_promotion_attribution": attribution,
        "negative_tests": negative_tests,
        "bypass_tests": bypass_tests,
        "checks": checks,
        "expectations": {
            "declared": expected,
            "actual": {
                "training_started": bool(candidate_records),
                "gate_decisions": gate_decisions,
                "promotion_allowed": len(promoted),
                "batch2_candidate_sealed": bool(
                    event_records[1]["candidate_seals"]),
                "batch3_effective_model": (
                    "candidate" if sealed_by_event[batch_ids[2]] == candidate_sha
                    and candidate_sha else "incumbent"),
            },
        },
        "trace": trace_info,
        "ledger": {"feedback_rows": feedback_rows, "seal_rows": seal_rows,
                   "seal_registry_rows": seal_registry_rows,
                   "candidate_rows": candidate_rows, "decision_rows": decision_rows,
                   "denied_access_rows": denied_rows,
                   "sqlite": "ledgers/ledger.sqlite",
                   "events_jsonl": "ledgers/events.jsonl"},
        "resource": {"wall_seconds": time.perf_counter() - started_wall,
                     "note": "本地CPU单进程；合成数据，无GPU/Token。"},
        "paths": {"scenario_dir": str(scenario_dir)},
    }
    _write_json(scenario_dir / "result.json", result)
    return result


# ---------------------------------------------------------------------------
# 汇总三个场景并生成事件记录
# ---------------------------------------------------------------------------


def d0_4_reference() -> Dict[str, Any]:
    """只读记录 D0-4 冻结清单身份，证明本轮未修改它。"""
    if not _D0_4_MANIFEST.is_file():
        return {"path": "outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json",
                "present": False, "sha256": None}
    manifest = json.loads(_D0_4_MANIFEST.read_text(encoding="utf-8"))
    gas = ((manifest.get("models") or {}).get("gas") or {})
    artifact = gas.get("artifact") or {}
    return {
        "path": "outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json",
        "present": True,
        "sha256": sha256_file(_D0_4_MANIFEST),
        "record_type": manifest.get("record_type"),
        "generated_at": manifest.get("generated_at"),
        "gas_frozen_artifact": {"path": artifact.get("path"),
                                "sha256": artifact.get("sha256")},
        "read_only": True,
    }


def run_synthetic_loop(out_dir: Path, scenarios: Optional[Sequence[str]] = None,
                       seed: int = DEFAULT_SEED, operator: str = "lead",
                       registration: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """运行指定的合成场景，并写 result.json / event_log.json / event_log.md。"""
    started_wall = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_ids = list(scenarios) if scenarios else list(SCENARIOS)
    for scenario_id in scenario_ids:
        if scenario_id not in SCENARIOS:
            raise ValueError("未知合成场景: {!r}".format(scenario_id))

    before = d0_4_reference()
    scenario_results: Dict[str, Dict[str, Any]] = {}
    scenario_out_root = out_dir / "scenarios"
    for scenario_id in scenario_ids:
        scenario_results[scenario_id] = run_scenario(
            scenario_id, scenario_out_root, seed=seed, operator=operator)
    after = d0_4_reference()

    aggregate_checks: List[Dict[str, Any]] = []
    _add_check(aggregate_checks, "all_scenarios_completed",
               all(item["status"] == "COMPLETED" for item in scenario_results.values()),
               "所有合成场景均完成且本地检查全部 PASS",
               {"statuses": {key: item["status"]
                             for key, item in scenario_results.items()}})
    covers_all = set(scenario_ids) == set(SCENARIOS)
    _add_check(aggregate_checks, "required_paths_covered",
               (all(key in scenario_results for key in SCENARIOS) if covers_all else True),
               ("覆盖三条验收路径：候选通过并生效、提前取标签被拒、"
                "候选失败保留现役（含 KEEP 未训练）"
                if covers_all else
                "本次只运行部分场景，不声明覆盖三条验收路径；正式验收需不带 --scenario 运行 all"),
               {"scenarios": scenario_ids, "covers_all_required_paths": covers_all})
    _add_check(aggregate_checks, "d0_4_manifest_preserved",
               before.get("sha256") is not None
               and before.get("sha256") == after.get("sha256"),
               "D0-4 冻结清单在本轮运行前后摘要一致，未被修改",
               {"before": before, "after": after})
    _add_check(aggregate_checks, "synthetic_scope_only",
               all(item["scope"]["real_data_used"] is False
                   and item["scope"]["reserved_batches_opened"] is False
                   and item["scope"]["official_model_trained"] is False
                   and item["scope"]["qwen_called"] is False
                   for item in scenario_results.values()),
               "全部场景均为 SYNTHETIC_ONLY：未使用真实数据/预留批次/官方训练/Qwen",
               {"scope": {key: item["scope"]
                          for key, item in scenario_results.items()}})
    _add_check(aggregate_checks, "trace_digests_recorded",
               all(item.get("trace", {}).get("trace_sha256")
                   for item in scenario_results.values()),
               "每个场景均记录规范化 trace 摘要（排除时间戳/路径），可做复跑一致性比较",
               {"trace": {key: item["trace"]
                          for key, item in scenario_results.items()}})

    repo_root = _REPO_ROOT
    code_identity = harness_runtime.collect_code_hashes(
        repo_root, repo_root / "configs",
        extra_files={
            "synthetic_gas": repo_root / "src" / "zhixun_engine" / "harness"
            / "synthetic_gas.py",
            "cli": repo_root / "scripts" / "run_gas_synthetic_loop.py",
            "test": repo_root / "tests" / "unit" / "test_gas_synthetic_loop.py",
        })
    overall_ok = all(item["status"] == "PASS" for item in aggregate_checks) and \
        all(item["status"] == "COMPLETED" for item in scenario_results.values())
    aggregate: Dict[str, Any] = {
        "schema": SCHEMA,
        "record_type": "gas-synthetic-harness-loop",
        "phase": "D1_PREREQUISITE_SYNTHETIC_HARNESS",
        "experiment_id": out_dir.name,
        "generated_at": utc_now(),
        "operator": operator,
        "seed": seed,
        "source_kind": SOURCE_KIND,
        "evidence_class": EVIDENCE_CLASS,
        "not_model_performance_evidence": True,
        "scope_statement": (
            "本记录为气体 Harness 合成闭环验收：只证明封存/标签权限/门控/生效检查流程正确，"
            "不是模型效果证据；未使用真实数据、未打开预留批次、未训练官方模型、未调用 Qwen。"
        ),
        "status": "COMPLETED" if overall_ok else "FAILED",
        "scenarios": scenario_results,
        "aggregate_checks": aggregate_checks,
        "d0_4_freeze_reference": {"before": before, "after": after,
                                  "unchanged": before.get("sha256") == after.get("sha256")},
        "code_identity": code_identity,
        "environment": harness_runtime.environment_snapshot(repo_root),
        "resource": {"wall_seconds": time.perf_counter() - started_wall,
                     "note": "本地CPU单进程；合成数据。"},
        "registration": dict(registration) if registration else {"mode": "direct_out_dir"},
        "paths": {"experiment_dir": str(out_dir)},
    }
    _write_json(out_dir / "result.json", aggregate)
    _write_json(out_dir / "code_identity.json", code_identity)
    _write_json(out_dir / "environment.json", aggregate["environment"])
    _write_json(out_dir / "config" / "snapshot.json", {
        "schema": SCHEMA,
        "source_kind": SOURCE_KIND,
        "gate_decision_rule": GATE_DECISION_RULE,
        "trigger_rule": TRAIN_TRIGGER_RULE,
        "scenarios": {key: {"title": item["title"],
                            "description": item["description"],
                            "incumbent_strategy": item["incumbent_strategy"],
                            "trainer_strategy": item["trainer_strategy"],
                            "trigger_min_scored_events": item["trigger_min_scored_events"],
                            "expect": item["expect"]}
                      for key, item in SCENARIOS.items()},
        "event_plan": [{"event_id": event_id, "unit_id": unit_id, "order": order}
                       for event_id, unit_id, order in EVENT_PLAN],
        "seed": seed,
        "synthetic_samples_per_batch": N_SAMPLES,
        "d0_4_freeze_reference": aggregate["d0_4_freeze_reference"],
    })
    _write_json(out_dir / "event_log.json", _build_event_log(aggregate))
    (out_dir / "event_log.md").write_text(
        _render_event_log_markdown(aggregate), encoding="utf-8")
    (out_dir / "README.md").write_text(
        _render_readme(aggregate), encoding="utf-8")
    return aggregate


# ---------------------------------------------------------------------------
# 事件记录（简短、可人工核对）
# ---------------------------------------------------------------------------


def _build_event_log(aggregate: Mapping[str, Any]) -> Dict[str, Any]:
    scenarios = {}
    for scenario_id, result in aggregate["scenarios"].items():
        scenarios[scenario_id] = {
            "title": result["title"],
            "description": result["description"],
            "status": result["status"],
            "gate_decision_rule": result["gate_decision_rule"],
            "trigger_rule": result["trigger_rule"],
            "trace_sha256": result["trace"]["trace_sha256"],
            "events": result["events"],
            "next_batch_effective_model": result["next_batch_effective_model"],
            "expectations": result["expectations"],
            "negative_tests": result["negative_tests"],
            "checks": [{"id": item["id"], "status": item["status"]}
                       for item in result["checks"]],
        }
    return {
        "schema": "zxe-synthetic-gas-event-log/1.0",
        "record_type": "gas-synthetic-event-log",
        "generated_at": aggregate["generated_at"],
        "source_kind": SOURCE_KIND,
        "evidence_class": EVIDENCE_CLASS,
        "scope_statement": aggregate["scope_statement"],
        "scenarios": scenarios,
        "aggregate_checks": aggregate["aggregate_checks"],
    }


def _render_event_log_markdown(aggregate: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体 Harness 合成闭环事件记录（D1 前置）\n")
    lines.append("> **合成测试 / SYNTHETIC_ONLY**：只证明封存、标签权限、门控与生效检查流程正确，"
                 "不是模型效果证据。未使用真实数据、未打开预留批次、未训练官方模型、未调用 Qwen。\n")
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append("| 运行目录 | `{}` |".format(aggregate["paths"]["experiment_dir"]))
    lines.append("| 生成时间 | `{}` |".format(aggregate["generated_at"]))
    lines.append("| 种子 | {} |".format(aggregate["seed"]))
    lines.append("| 状态 | **{}** |".format(aggregate["status"]))
    lines.append("| 证据等级 | `{}` |".format(aggregate["evidence_class"]))
    lines.append("")
    lines.append("## 1. 场景总览\n")
    lines.append("| 场景 | 说明 | 固定规则动作 | 门控 | 晋升 | 第3批实际模型 | 状态 |")
    lines.append("|---|---|---|---|---|---|---|")
    for scenario_id, result in aggregate["scenarios"].items():
        actions = [item["action"] for item in result["trigger_records"]]
        gates = [item["decision"] for item in result["gate_evaluations"]]
        promoted = [item for item in result["promotions"] if item.get("promoted")]
        batch3_sha = result["events"][2]["seals"][0]["model_sha256"]
        expectation = result["expectations"]["actual"]["batch3_effective_model"]
        lines.append("| `{}` | {} | {} | {} | {} | `{}`（预期{}） | {} |".format(
            scenario_id, result["title"], "/".join(actions) or "—",
            "/".join(gates) or "无门控",
            "PASS→已晋升" if promoted else "未晋升",
            _short(batch3_sha), expectation, result["status"]))
    lines.append("")
    for scenario_id, result in aggregate["scenarios"].items():
        lines.append("## 2. 场景 `{}`：{}\n".format(scenario_id, result["title"]))
        lines.append(result["description"])
        lines.append("")
        lines.append("| 批次 | 到达(seq) | 封存(seq/模型) | 候选封存 | 标签释放(seq) | 固定规则 | 门控 | 晋升 | 下一批封存模型 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for event in result["events"]:
            seal = event["seals"][0]
            candidate = event["candidate_seals"][0] if event["candidate_seals"] else None
            trigger = event["trigger_decision"]
            gate = event["gate"]
            promotion = event["promotion"]
            next_model = result["next_batch_effective_model"][event["event_id"]]
            gate_text = ("{}（gain={:+.4f}）".format(gate["decision"], gate["gain"])
                         if gate else "—")
            if promotion is None:
                promotion_text = "—"
            elif promotion.get("promoted"):
                promotion_text = "PASS→{}".format(promotion["target_event_id"])
            else:
                promotion_text = "拒绝({})".format(promotion["code"])
            lines.append("| {} | {} | {} / `{}` | {} | {} | {} {} | {} | {} | `{}` |".format(
                event["event_id"], event["arrival_trace_seq"],
                event["seal_trace_seq"], _short(seal["model_sha256"]),
                ("`{}`".format(_short(candidate["model_sha256"]))
                 if candidate else "无"),
                event["label_release"]["trace_seq"],
                trigger["action"], trigger["code"],
                gate_text, promotion_text,
                _short(next_model["next_sealed_model_sha256"])))
        lines.append("")
        lines.append("规则原因（逐批）：")
        for event in result["events"]:
            trigger = event["trigger_decision"]
            lines.append("- {}：**{} {}** — {}".format(
                event["event_id"], trigger["action"], trigger["code"],
                trigger["reason"]))
        lines.append("")
        lines.append("门控/晋升判定：")
        for gate in result["gate_evaluations"]:
            lines.append("- 候选 `{}` 在 {} 上：{}（{}），现役 {:.4f} / 候选 {:.4f}，"
                         "gain={:+.4f}，n={}，同一标签摘要 `{}`。".format(
                             gate["candidate_id"], gate["context_event_id"],
                             gate["decision"], gate["code"],
                             gate["metrics"]["parent"]["eval/current/macro_f1"],
                             gate["metrics"]["candidate"]["eval/current/macro_f1"],
                             gate["rule_result"]["gain"],
                             gate["rule_result"]["n_samples"],
                             _short(result["releases"][1]["label_sha256"])))
        for promotion in result["promotions"]:
            if promotion.get("promoted"):
                lines.append("- 晋升：候选 `{}` 在 {} 到达前晋升为现役，"
                             "冠军摘要 `{}` → `{}`。".format(
                                 promotion["candidate_id"], promotion["target_event_id"],
                                 _short(promotion["previous_champion_sha256"]),
                                 _short(promotion["new_champion_sha256"])))
            else:
                lines.append("- 晋升未通过：`{}`（{}），现役保持不变。".format(
                    promotion["code"], promotion.get("reason", "")))
        lines.append("")
        lines.append("提前取标签负向用例：")
        for item in result["negative_tests"]:
            lines.append("- `{}`：期望 `{}`，实际 `{}`（allowed={}，frontier={}）".format(
                item["test_id"], item["expected"], item["actual"],
                item["allowed"], item["frontier_order"]))
        lines.append("")
        lines.append("关键检查：")
        for check in result["checks"]:
            lines.append("- [{}] `{}`：{}".format(
                check["status"], check["id"], check["detail"]))
        lines.append("")
    lines.append("## 3. 聚合检查\n")
    for check in aggregate["aggregate_checks"]:
        lines.append("- [{}] `{}`：{}".format(
            check["status"], check["id"], check["detail"]))
    lines.append("")
    lines.append("## 4. 复现\n")
    lines.append("```powershell")
    lines.append("$env:PYTHONUTF8='1'")
    lines.append("cd D:/zhixun-engine")
    lines.append("./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator lead")
    lines.append("```")
    lines.append("")
    lines.append("## 5. 范围声明\n")
    lines.append("- {}".format(aggregate["scope_statement"]))
    lines.append("- D0-4 冻结清单只读引用：`{}`（SHA-256 `{}`，运行前后一致：{}）。".format(
        aggregate["d0_4_freeze_reference"]["before"].get("path"),
        _short(aggregate["d0_4_freeze_reference"]["before"].get("sha256")),
        aggregate["d0_4_freeze_reference"]["unchanged"]))
    lines.append("")
    return "\n".join(lines) + "\n"


def _render_readme(aggregate: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体 Harness 合成闭环（D1 前置验收）\n")
    lines.append("本目录是 `scripts/run_gas_synthetic_loop.py` 的一次运行记录。"
                 "**合成测试，仅流程验收证据，不是模型效果证据。**\n")
    lines.append("## 复跑命令\n")
    lines.append("```powershell")
    lines.append("$env:PYTHONUTF8='1'")
    lines.append("cd D:/zhixun-engine")
    lines.append("./.venv/Scripts/python.exe ./scripts/run_gas_synthetic_loop.py --operator lead")
    lines.append("```")
    lines.append("")
    lines.append("## 验收的三条路径\n")
    lines.append("1. **候选通过并生效**（`scenarios/candidate_pass`）：三批人造事件，第1批封存+释放标签+评分后"
                 "固定规则触发候选；候选在第2批到达前冻结；第2批现役与候选各自封存并用同一批标签评分；"
                 "门控 PASS 后第3批由新模型担任现役。")
    lines.append("2. **提前取标签被拒绝**（每个场景的 `negative_tests`）：封存前取当前批标签 → "
                 "`NO_PREDICTIONS_SEALED`；下一批到达前取下一批标签/特征 → `EVENT_NOT_ARRIVED`；"
                 "全部写入 `ledgers/export/access_log.json` 与 `events.jsonl`。")
    lines.append("3. **候选失败保留现役**（`scenarios/candidate_fail`）与 **规则 KEEP 未训练**"
                 "（`scenarios/rule_keep`）：第2批门控 REJECT 或规则 KEEP，第3批仍使用原现役。")
    lines.append("")
    lines.append("## 关键文件\n")
    lines.append("- `event_log.md` / `event_log.json`：每批何时封存、何时释放标签、规则原因、"
                 "门控/晋升结果、下一批实际模型。")
    lines.append("- `scenarios/<id>/result.json`：场景级完整证据与检查。")
    lines.append("- `scenarios/<id>/ledgers/`：SQLite 账本、events.jsonl 与导出表。")
    lines.append("- `scenarios/<id>/seals/arm-E1/`：真实 Harness 封存文件（含模型摘要）。")
    lines.append("- `config/snapshot.json`：预注册门控规则、触发规则与夹具预期。")
    lines.append("- `code_identity.json`：参与本轮的代码/配置摘要。")
    lines.append("")
    lines.append("## 范围\n")
    lines.append("- {}".format(aggregate["scope_statement"]))
    lines.append("- D0-4 清单保留且未修改；本轮不接真实气体批次。")
    lines.append("")
    lines.append("## 状态\n")
    lines.append("- 本次运行：**{}**（{} 个场景）。".format(
        aggregate["status"], len(aggregate["scenarios"])))
    for scenario_id, result in aggregate["scenarios"].items():
        lines.append("  - `{}`：{}".format(scenario_id, result["status"]))
    lines.append("")
    return "\n".join(lines) + "\n"
