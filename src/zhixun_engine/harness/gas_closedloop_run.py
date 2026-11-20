"""真实气体闭环运行（T13；A_SIMULATED / DEV_REPLAY）。

逐批：T7 数据源 begin_event（仅特征）→ 封存 E0/E2/候选 → 封存核验 → T7 read_feedback
（封存通过后才解析标签）→ 评分 → T8 诊断（存在时）→ T9 解释/提案（MockProvider，
校验后仅作参考）→ 规则触发/全层续训（r2 语义）→ 门控（learning.gate 契约，PASS/REJECT
沿用 r1/r2）→ 晋升（仅 PASS、只从下一批生效）→ 晋升后监测（独立状态机）→ 告警/回滚。

约束：不改 r1/r2；batch9/10 只登记元信息不打开；默认离线，PyTRiO 仅显式启用；
所有提案经校验留痕且不得直接晋升；缺标签/延迟/仅分数不伪造。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness import data_source as t7_data_source
from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness.authority import (
    AccessAudit,
    ArrivalEntry,
    CrossArmGuard,
    LockedUnitRegistry,
    SealRegistry,
    canonical_json,
    sha256_file,
    sha256_text,
    utc_now,
)
from zhixun_engine.harness.mlp_e0e2 import (
    MlpArm,
    decide_trigger,
    metric_view,
)
from zhixun_engine.harness.mlp_e0e2_full import train_full_layer_candidate
from zhixun_engine.learning import gate as learning_gate
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas import mlp_head
from zhixun_engine.tasks.gas import mlp_head_strategy

SCHEMA = "zxe-gas-closedloop-run/1.0"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_REPLAY_OBSERVED_BATCHES"
R2_PLAN = Path(__file__).resolve().parents[3] / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
R1_PLAN = Path(__file__).resolve().parents[3] / "configs" / "data_splits" / "gas_e0e2_mlp.json"
R2_RUN_ID = "gas-mlp-e0e2-full-20261111T202231Z-c9782883"
R2_RUN = Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d1-mlp-e0e2" / R2_RUN_ID
T8_RUN_ID = "gas-diagnosis-batch56-20261112T062743Z-08e2e49c"
LIVE_EXPLANATION_UNIT = "gas.batch6"
T8_ROOT = (Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d2-diagnosis"
           / T8_RUN_ID)
R2_CAND_SHA = {
    "e2-full-cand-gas-mlp-dev-01-1": "3065f554aa1ca7d67881dcd52ed9fb479ed1d04b2a6c19f0be2133cbd08c7bdf",
    "e2-full-cand-gas-mlp-dev-02-2": "0932d0a695468d52c308e5948eeb0ba8dee93206316cdf5fa758eb27b7b11269",
    "e2-full-cand-gas-mlp-dev-04-3": "eae6812bbf7e524eee3b1fec81f36af69a9368bd7e8c9e51b986b31d7b90a166",
}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return mlp_head.sha256_file(Path(path))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-closedloop-{}-{}".format(stamp, uuid4().hex[:8])


def _feature_matrix(features: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray([[float(value) for value in row] for row in features],
                     dtype=np.float64)


def _metric_dict(view: Mapping[str, Any]) -> Dict[str, float]:
    cls4 = view["classes"]["4"]
    cls1 = view["classes"]["1"]
    return {
        "macro_f1": float(view["macro_f1_fixed6"]),
        "recall_c4": (float(cls4["recall"]) if cls4["recall"] is not None else None),
        "precision_c4": float(cls4["precision"]),
        "class1_recall": (float(cls1["recall"])
                          if cls1["recall"] is not None else None),
        "false_alarm_rate_c4": None,  # 由 monitoring 从混淆矩阵补
    }


def _gate_rules_from_frozen(gate_rule: Mapping[str, Any]) -> Dict[str, Any]:
    support = dict(gate_rule.get("support_conditions") or {})
    delta = dict(gate_rule.get("delta_conditions") or {})
    return {
        "support_rule": {
            "min_samples": int(support.get("min_samples", 100)),
            "key_group_support": {
                "class4": int(support.get("min_class4_support", 20)),
                "class1": int(support.get("min_class1_support", 20)),
            },
        },
        "delta_rule": {"conditions": {
            "delta_macro_f1": {"metric": "macro_f1",
                               "threshold": float(delta.get("delta_macro_f1_min", 0.02)),
                               "op": ">="},
            "delta_recall_class4": {
                "metric": "recall_c4",
                "threshold": float(delta.get("delta_recall_class4_min", 0.05)),
                "op": ">="},
            "precision_class4": {
                "metric": "precision_c4",
                "threshold": float(delta.get("precision_class4_min", 0.25)),
                "op": ">="},
            "delta_recall_class1": {
                "metric": "class1_recall",
                "threshold": float(delta.get("delta_recall_class1_min", -0.10)),
                "op": ">="},
        }},
    }


def _monitor_metrics(view: Mapping[str, Any]) -> Dict[str, Any]:
    """监测状态机所需冻结指标（support_share_c4/precision_c4/false_alarm_rate_c4/...）。"""
    matrix = view["confusion_matrix"]
    n = int(view["n_samples"])
    classes = view["classes"]
    support4 = int(classes["4"]["support"])
    predicted4 = int(sum(int(matrix[index][3]) for index in range(6)))
    tp4 = int(matrix[3][3])
    non4 = n - support4
    return {
        "n": n,
        "support_class4": support4,
        "support_share_c4": (support4 / n) if n else 0.0,
        "precision_c4": float(classes["4"]["precision"]),
        "false_alarm_rate_c4": ((predicted4 - tp4) / non4) if non4 else None,
        "class1_recall": (classes["1"]["recall"]),
        "macro_f1": float(view["macro_f1_fixed6"]),
    }


def _load_diagnosis(unit_id: str) -> Optional[Dict[str, Any]]:
    path = T8_ROOT / "diagnosis" / unit_id / "diagnosis.json"
    if not path.is_file():
        return None
    diagnosis = _read_json(path)
    registry = diagnosis.get("evidence_registry") or {}
    if isinstance(registry, Mapping):
        evidence_ids = sorted(str(key) for key in registry)
    elif isinstance(registry, list):
        evidence_ids = sorted(str(item.get("evidence_id") or item.get("id"))
                              for item in registry)
    else:
        evidence_ids = []
    return {"path": str(path), "sha256": _sha256_file(path),
            "diagnosis": diagnosis, "evidence_ids": evidence_ids,
            "unit_id": unit_id}


def _run_explainer(repo: Path, diagnosis_record: Mapping[str, Any],
                   *, run_id: str, unit_id: str, allow_update: bool,
                   candidates_remaining: int,
                   history_evidence: Optional[Mapping[str, Any]],
                   output_dir: Path, provider: Any = None) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.mock_provider import MockProvider
    from zhixun_engine.harness.decision_policy import DecisionAuditLog
    from zhixun_engine.harness.drift_explainer import (
        DiagnosisEvidenceBuilder,
        DriftExplainer,
        load_explanation_bundle,
        build_synthetic_context,
    )

    bundle = load_explanation_bundle(repo)
    evidence_class = diagnosis_record["diagnosis"].get("evidence_class", EVIDENCE_CLASS)
    if provider is None:
        scenario = "explain_unlabeled" if evidence_class == "SYNTHETIC_ONLY" else "explain_normal"
        provider = MockProvider(scenarios=[scenario])
    route = provider.route
    attempts_before = getattr(provider, "http_attempt_count", 0)
    audit_log = DecisionAuditLog(output_dir / "explain_audit.jsonl",
                                 run_id="closedloop-{}".format(unit_id),
                                 evidence_class=evidence_class)
    explainer = DriftExplainer(bundle, provider, run_id=run_id,
                               audit_log=audit_log,
                               evidence_class=evidence_class,
                               output_limit=provider.config.max_output_tokens if route == "PYTRIO" else None)
    context = build_synthetic_context(allow_update=allow_update,
                                      candidates_remaining=candidates_remaining)
    context["data_scope"]["fit_eligible_events"] = [unit_id]
    if route == "PYTRIO" and evidence_class == EVIDENCE_CLASS:
        context = None
        allow_update = False
    scenario_id = "closedloop-{}-explain".format(unit_id)
    record = explainer.explain(
        diagnosis_record["diagnosis"], scenario_id=scenario_id, task="gas",
        context=context, history_evidence=history_evidence or None,
        diagnosis_path=diagnosis_record["path"])
    http_attempts = getattr(provider, "http_attempt_count", 0) - attempts_before
    try:
        builder = DiagnosisEvidenceBuilder(bundle)
        pack, _, _ = builder.build(diagnosis_record["diagnosis"],
                                   context=context,
                                   history_evidence=history_evidence or None)
        _write_json(output_dir / "evidence_pack.json", pack)
    except Exception as exc:  # noqa: BLE001 - 证据缺口如实记录
        _write_json(output_dir / "evidence_pack_error.json",
                    {"error_type": type(exc).__name__, "error": str(exc)})
    _write_json(output_dir / "explanation.json", record)
    explanation = record.get("explanation") or {}
    applied = record.get("applied_suggested_action") or {}
    cited = [str(value) for value in explanation.get("evidence_ids") or []]
    registry = set(diagnosis_record["evidence_ids"])
    proposal = {
        "action": str(applied.get("action") or "KEEP"),
        "evidence_ids": cited,
        "budget_cost": 0,
    }
    whitelist = (record.get("evidence") or {}).get("visible_ids") or []
    proposal_validation = __import__(
        "zhixun_engine.harness.gas_closedloop_monitor",
        fromlist=["validate_proposal"]).validate_proposal(
        proposal, evidence_whitelist=whitelist,
        allowed_actions=("NONE", "KEEP", "INVESTIGATE", "REQUEST_LABELS",
                         "TRAIN_CANDIDATE", "REPLAY_SELECTION", "UPDATE"),
        remaining_budget=max(0, int(candidates_remaining)) + 1,
        allow_update=bool(allow_update))
    validation = {
        "scenario_id": scenario_id,
        "explanation_id": record.get("explanation_id"),
        "validation": record.get("validation"),
        "permission": record.get("permission"),
        "fallback": record.get("fallback"),
        "source": record.get("source"),
        "reason_code": record.get("reason_code"),
        "cited_evidence_ids": cited,
        "registry_evidence_ids": sorted(registry),
        "cited_subset_of_registry": bool(set(cited) <= registry),
        "applied_suggested_action": applied,
        "proposal_validation": proposal_validation,
        "promotion_performed": False,
        "execution_performed": False,
    }
    _write_json(output_dir / "validation.json", validation)
    _write_json(output_dir / "binding.json", {
        "t8_run_id": T8_RUN_ID if evidence_class == EVIDENCE_CLASS else None,
        "t8_diagnosis_path": diagnosis_record["path"],
        "t8_diagnosis_sha256": diagnosis_record["sha256"],
        "unit_id": unit_id,
        "registry_evidence_ids": sorted(registry),
        "explanation_evidence_ids": cited,
        "explanation_id": record.get("explanation_id"),
        "provider": route, "network": http_attempts > 0,
        "http_attempts": http_attempts,
    })
    return {"record": record, "validation": validation,
            "cited_evidence_ids": cited,
            "registry_evidence_ids": sorted(registry),
            "applied_suggested_action": applied,
            "provider_route": route, "http_attempts": http_attempts,
            "provider_calls": provider.call_count}


def run_explanation_replay(repo: Path, out_root: Path, experiment_id: Optional[str],
                           *, provider: Any = None, synthetic: bool = False) -> Dict[str, Any]:
    """Exercise the closed-loop advisory hook without loading raw batches."""
    unit = LIVE_EXPLANATION_UNIT
    if synthetic:
        from zhixun_engine.harness.drift_explainer import build_synthetic_diagnosis

        unit = "gas.synthetic.smoke"
        fixture = build_synthetic_diagnosis(
            "unlabeled", unit=unit, event_id="synthetic-smoke", arrival_order=1)
        fixture["support"] = fixture["performance"]["support_total"] = 64
        diagnosis = {"diagnosis": fixture, "evidence_ids": list(fixture["evidence_registry"]),
                     "path": None, "sha256": None, "unit_id": unit}
    else:
        diagnosis = _load_diagnosis(unit)
        if diagnosis is None:
            raise RuntimeError("找不到已归档的 batch6 诊断")
    run_id = experiment_id or _run_id().replace("gas-closedloop-", "gas-explain-", 1)
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("无效的实验 ID")
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    result = _run_explainer(
        repo, diagnosis, run_id=run_id, unit_id=unit,
        allow_update=False, candidates_remaining=0,
        history_evidence=None, output_dir=out, provider=provider)
    validation = result["validation"]
    passed = (result["record"]["source"] == "MODEL"
              and validation["cited_subset_of_registry"]
              and bool(result["cited_evidence_ids"])
              and validation["proposal_validation"]["accepted"])
    summary = {
        "status": "COMPLETED" if passed else "RULE_FALLBACK",
        "run_id": run_id, "source_kind": diagnosis["diagnosis"]["evidence_class"],
        "mode": "EXPLANATION_SMOKE" if synthetic else "EXPLANATION_REPLAY",
        "provider": result["provider_route"], "http_attempts": result["http_attempts"],
        "qwen_calls": result["provider_calls"] if result["provider_route"] == "PYTRIO" else 0,
        "reason_code": validation["reason_code"],
        "cited_evidence_ids": result["cited_evidence_ids"],
        "execution_performed": False, "promotion_performed": False,
        "experiment_dir": str(out),
    }
    _write_json(out / "result.json", summary)
    return summary


def _seal_record_for_t7(seal: Mapping[str, Any], seal_path: Path) -> Dict[str, Any]:
    return {
        "seal_id": seal["seal_id"], "event_id": seal["event_id"],
        "model_sha256": seal["model_sha256"],
        "feature_hash": seal["feature_hash"],
        "sample_set_hash": seal["sample_set_hash"],
        "n_samples": seal["n_samples"], "seal_path": str(seal_path),
        "seal_file_sha256": _sha256_file(seal_path),
        "verified": True,
    }


def _candidate_seal(exp_dir: Path, candidate: Mapping[str, Any], event_id: str,
                    unit_id: str, sample_ids: Sequence[str],
                    features: Sequence[Sequence[float]],
                    predicted_labels: Sequence[int]) -> Tuple[Dict[str, Any], Path]:
    feature_hash = t7_data_source._feature_hash(sample_ids, features)
    payload = {
        "seal_id": "seal-cand-{}-{}".format(candidate["candidate_id"], event_id),
        "event_id": event_id, "unit_id": unit_id,
        "sample_ids": [str(item) for item in sample_ids],
        "predicted_labels": [int(item) for item in predicted_labels],
        "model_sha256": candidate["artifact_sha256"],
        "feature_hash": feature_hash,
        "sample_set_hash": t7_data_source._sample_set_hash(list(sample_ids),
                                                           feature_hash),
        "n_samples": len(sample_ids), "sealed_at": _utc_now(),
        "label_available": False, "kind": "candidate_shadow",
    }
    path = exp_dir / "seals" / "candidates" / "{}.json".format(payload["seal_id"])
    _write_json(path, payload)
    return payload, path


# ---------------------------------------------------------------------------
# 主运行
# ---------------------------------------------------------------------------


def run_real_closedloop(
    *,
    config_path: Path,
    freeze_record_path: Path,
    data_root: Path,
    worker_python: Path,
    out_root: Path,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    repo_root: Optional[Path] = None,
    explainer_unlocked: bool = False,
    explanation_provider: Any = None,
) -> Dict[str, Any]:
    repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    config_sha = _sha256_bytes(config_bytes)
    freeze_record = _read_json(Path(freeze_record_path))
    if str(freeze_record.get("plan_sha256") or "") != "sha256:" + config_sha:
        raise ValueError("预注册 sha256 与冻结记录不一致")
    if not explainer_unlocked:
        raise RuntimeError("WAITING_T9_EXPLAINER_UNLOCK")
    started = time.perf_counter()
    exp_id = experiment_id or _run_id()
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    for name in ("seals", "candidates", "gates", "diagnosis", "explanations",
                 "monitoring", "ledgers", "evidence", "audit"):
        (exp_dir / name).mkdir(parents=True, exist_ok=True)
    failures: List[Dict[str, Any]] = []
    r2_before = {"result_sha256": _sha256_file(R2_RUN / "result.json"),
                 "plan_sha256": _sha256_file(R2_PLAN)}
    r1_before = _sha256_file(R1_PLAN)
    try:
        plan = _read_json(R2_PLAN)
        r2_result = _read_json(R2_RUN / "result.json")
        r2_per_batch = {str(item["event_id"]): item
                        for item in r2_result.get("per_batch") or []}
        r2_candidates = {str(item["candidate_id"]): item
                         for item in r2_result.get("candidates") or []}
        # 官方身份与引擎
        context = mlp_head_strategy.build_official_context(
            repo, plan, Path(worker_python), use_worker=True)
        engine = context["engine"]
        package = context["package"]
        feature_paths = context["feature_paths"]
        classes = context["classes"]
        m0 = context["m0"]
        initial_path = context["initial_path"]
        initial_sha = context["initial_sha"]
        # 账本
        ledger = ledger_mod.Ledger(exp_dir / "ledgers" / "ledger.sqlite",
                                   exp_dir / "ledgers" / "events.jsonl")
        audit = AccessAudit("run-{}".format(exp_id), ledger, ledger.trace)
        seal_registry = SealRegistry("run-{}".format(exp_id), audit)
        cross_arm = CrossArmGuard(audit)
        ledger.add_run("run-{}".format(exp_id), exp_id, "gas", {
            "experiment_id": exp_id, "plan_id": config["plan_id"],
            "plan_sha256": "sha256:" + config_sha,
            "evidence_class": EVIDENCE_CLASS, "evidence_scope": EVIDENCE_SCOPE,
            "r2_run_id": R2_RUN_ID, "operator": operator})
        # 两臂（独立初始制品）
        arms: Dict[str, MlpArm] = {}
        arm_restore: Dict[str, Any] = {}
        for arm_id, kind in (("arm-E0", "E0_STATIC_MLP"),
                             ("arm-E2", "E2_FULL_LAYER_TRIGGERED_MLP")):
            arm = MlpArm(arm_id=arm_id, kind=kind, source_artifact=initial_path,
                         expected_sha256=initial_sha,
                         workdir=exp_dir / "arms" / arm_id, engine=engine,
                         ledger=ledger, run_id="run-{}".format(exp_id),
                         cross_arm=cross_arm, seal_registry=seal_registry)
            arm_restore[arm_id] = arm.restore_from_frozen()
            arms[arm_id] = arm
        e0_arm, e2_arm = arms["arm-E0"], arms["arm-E2"]
        if e0_arm.champion_sha256 != e2_arm.champion_sha256:
            raise RuntimeError("两臂初始制品不一致")
        # T7 数据源
        recorder = harness_runtime.FileAccessRecorder()
        with recorder:
            source = t7_data_source.build_event_source(
                "real", plan, Path(data_root),
                audit=t7_data_source.FileAccessAudit())
            manifest = source.list_events()
            init_data = source.load_init_fit()
        init_fit = list(init_data["init_fit"])
        old_domain = list(init_data["old_domain_audit"])
        dev_events = [item for item in manifest if item.get("role") == "dev_stream"]
        dev_events.sort(key=lambda item: int(item["arrival_order"]))
        if len(dev_events) != 6:
            raise RuntimeError("dev 事件数不是 6: {}".format(len(dev_events)))
        # 门控/触发/预算/样本规则
        frozen_gate = _gate_rules_from_frozen(plan["gate_rule"])
        trigger_rule = dict(plan["trigger_rule"])
        candidate_policy = dict(plan["candidate_policy"])
        sample_rule = dict(plan["sample_rule"])
        budget = dict(plan["budget"])
        monitoring_config = dict(config["monitoring"])
        from zhixun_engine.harness.gas_closedloop_monitor import (
            MonitorStateMachine)
        monitor = MonitorStateMachine(monitoring_config)
        feedback_trace: List[Dict[str, Any]] = []
        released: Dict[str, Dict[str, Any]] = {}
        event_features: Dict[str, Dict[str, Any]] = {}
        per_batch: List[Dict[str, Any]] = []
        candidates: List[Dict[str, Any]] = []
        gate_records: List[Dict[str, Any]] = []
        promotions: List[Dict[str, Any]] = []
        rollbacks: List[Dict[str, Any]] = []
        monitor_records: List[Dict[str, Any]] = []
        explanations: Dict[str, Any] = {}
        diagnosis_binding: Dict[str, Any] = {}
        history_evidence: Optional[Dict[str, Any]] = None
        pending_candidate: Optional[Dict[str, Any]] = None
        candidate_handles: Dict[str, Dict[str, Any]] = {}
        candidates_used = 0
        promotions_used = 0
        rollbacks_used = 0
        promoted_effective = False
        monitoring_started = False
        monitor_start_event_id: Optional[str] = None
        monitor_reference_metrics: Optional[Dict[str, Any]] = None
        rollback_check_pending: Optional[Dict[str, Any]] = None
        next_batch_probe_done = False
        first_event = True
        for position, event in enumerate(dev_events):
            event_id = str(event["event_id"])
            unit_id = str(event["unit_id"])
            order = int(event["arrival_order"])
            if monitor_start_event_id == event_id:
                monitoring_started = True
            begin = source.begin_event(event_id)
            sample_ids = list(begin["sample_ids"])
            features = list(begin["features"])
            availability = source.feedback_availability(event_id, order)
            from zhixun_engine.core.contracts import FeatureView

            feature_hash = t7_data_source._feature_hash(sample_ids, features)
            view = FeatureView(event_id=event_id, unit_id=unit_id,
                               arrival_order=order, role="dev_stream",
                               sample_ids=tuple(sample_ids),
                               features=tuple(tuple(float(v) for v in row)
                                              for row in features),
                               feature_hash=feature_hash)
            event_features[event_id] = {"sample_ids": sample_ids,
                                        "features": features,
                                        "file_sha256": begin["file_sha256"]}
            # 先封存后反馈：负向探测（首个事件）
            proofs: List[Dict[str, Any]] = []
            if first_event:
                try:
                    source.read_feedback(event_id, {})
                    proofs.append({"probe": "feedback_before_seal", "allowed": True})
                except t7_data_source.FeedbackAccessDenied as exc:
                    proofs.append({"probe": "feedback_before_seal",
                                   "allowed": False, "code": exc.code})
                try:
                    source.begin_event("gas.batch9")
                    proofs.append({"probe": "locked_unit_open", "allowed": True})
                except Exception as exc:  # noqa: BLE001
                    proofs.append({"probe": "locked_unit_open", "allowed": False,
                                   "code": getattr(exc, "code", type(exc).__name__)})
                first_event = False
            # 预测 + 封存
            seals: Dict[str, Dict[str, Any]] = {}
            predictions: Dict[str, Dict[str, Any]] = {}
            seal_paths: Dict[str, Path] = {}
            for arm_id in ("arm-E0", "arm-E2"):
                arm = arms[arm_id]
                prediction = arm.predict(view, exp_dir / "work" / "predict"
                                         / arm_id / event_id)
                seal = arm.seal(view, prediction, exp_dir / "seals" / arm_id)
                seal_path = exp_dir / "seals" / arm_id / "{}.json".format(
                    seal["seal_id"])
                seals[arm_id] = seal
                seal_paths[arm_id] = seal_path
                predictions[arm_id] = prediction
                ledger.trace.append("prediction_sealed", {
                    "event_id": event_id, "arm_id": arm_id,
                    "seal_id": seal["seal_id"],
                    "model_sha256": seal["model_sha256"]})
            candidate_shadow: Optional[Dict[str, Any]] = None
            if pending_candidate is not None:
                handle = candidate_handles[pending_candidate["candidate_id"]]
                prediction = engine.predict(handle, features,
                                            scratch_dir=exp_dir / "work"
                                            / "predict"
                                            / pending_candidate["candidate_id"]
                                            / event_id)
                payload, record_path = _candidate_seal(
                    exp_dir, pending_candidate, event_id, unit_id,
                    sample_ids, features, prediction["predictions"])
                candidate_shadow = {"candidate": pending_candidate,
                                    "prediction": prediction,
                                    "seal": payload, "path": str(record_path)}
                ledger.trace.append("candidate_prediction_sealed", {
                    "event_id": event_id,
                    "candidate_id": pending_candidate["candidate_id"],
                    "model_sha256": payload["model_sha256"]})
            # 封存核验负向探测（首个事件）
            if position == 0:
                t7_record = _seal_record_for_t7(seals["arm-E2"],
                                                seal_paths["arm-E2"])
                tampered = dict(t7_record)
                tampered["feature_hash"] = "0" * 64
                try:
                    source.read_feedback(event_id, tampered)
                    proofs.append({"probe": "tampered_seal_feature_hash",
                                   "allowed": True})
                except t7_data_source.FeedbackAccessDenied as exc:
                    proofs.append({"probe": "tampered_seal_feature_hash",
                                   "allowed": False, "code": exc.code})
                forged = dict(t7_record)
                forged["event_id"] = "gas-mlp-dev-99"
                try:
                    source.read_feedback(event_id, forged)
                    proofs.append({"probe": "forged_event_id", "allowed": True})
                except t7_data_source.FeedbackAccessDenied as exc:
                    proofs.append({"probe": "forged_event_id", "allowed": False,
                                   "code": exc.code})
            # 封存通过后才读反馈
            feedback_denied = None
            feedback = None
            try:
                feedback = source.read_feedback(
                    event_id, _seal_record_for_t7(seals["arm-E2"],
                                                  seal_paths["arm-E2"]))
            except t7_data_source.FeedbackAccessDenied as exc:
                feedback_denied = exc.code
            feedback_trace.append({
                "event_id": event_id, "unit_id": unit_id,
                "availability": availability, "denied_code": feedback_denied,
                "seal_ids": [seals["arm-E0"]["seal_id"],
                             seals["arm-E2"]["seal_id"]],
                "proofs": proofs})
            if position == 1 and not next_batch_probe_done:
                next_event = dev_events[position + 1]
                next_fake = FeatureView(
                    event_id=str(next_event["event_id"]),
                    unit_id=str(next_event["unit_id"]),
                    arrival_order=int(next_event["arrival_order"]),
                    role="dev_stream", sample_ids=("probe",),
                    features=((0.0,) * 128,),
                    feature_hash=sha256_text("probe"))
                try:
                    source.read_feedback(str(next_event["event_id"]),
                                         {"event_id": str(next_event["event_id"]),
                                          "model_sha256": "x" * 64,
                                          "feature_hash": "y" * 64})
                    proofs.append({"probe": "next_batch_feedback_before_arrival",
                                   "allowed": True})
                except Exception as exc:  # noqa: BLE001
                    proofs.append({"probe": "next_batch_feedback_before_arrival",
                                   "allowed": False,
                                   "code": getattr(exc, "code", type(exc).__name__)})
                del next_fake
                next_batch_probe_done = True
            labels = [int(value) for value in (feedback or {}).get("labels") or []]
            if feedback is not None and feedback.get("kind") == "LABELS":
                released[event_id] = {"labels": labels,
                                      "label_sha256": feedback["label_sha256"],
                                      "sample_ids": sample_ids}
            y_true = labels
            e0_metrics_obj = gas_metrics.compute_classification_metrics(
                y_true, predictions["arm-E0"]["predictions"],
                "arm-E0.{}".format(event_id))
            e2_metrics_obj = gas_metrics.compute_classification_metrics(
                y_true, predictions["arm-E2"]["predictions"],
                "arm-E2.{}".format(event_id))
            e0_view = metric_view(e0_metrics_obj)
            e2_view = metric_view(e2_metrics_obj)
            ledger.add_metric("run-{}".format(exp_id), event_id, "arm-E0",
                              "champion", e0_metrics_obj)
            ledger.add_metric("run-{}".format(exp_id), event_id, "arm-E2",
                              "champion", e2_metrics_obj)
            candidate_view = None
            if candidate_shadow is not None:
                candidate_metrics_obj = gas_metrics.compute_classification_metrics(
                    y_true, candidate_shadow["prediction"]["predictions"],
                    "candidate.{}".format(
                        candidate_shadow["candidate"]["candidate_id"]))
                candidate_view = metric_view(candidate_metrics_obj)
            next_event = (dev_events[position + 1]
                          if position + 1 < len(dev_events) else None)
            # 回退检查（晋升目标事件）
            rollback_record_batch: Optional[Dict[str, Any]] = None
            if rollback_check_pending is not None and \
                    rollback_check_pending["target_event_id"] == event_id:
                promotion = rollback_check_pending
                rollback_check_pending = None
                threshold = 0.02
                e2_value = e2_view["macro_f1_fixed6"]
                e0_value = e0_view["macro_f1_fixed6"]
                worsened = e2_value < e0_value - threshold
                base = {"event_id": event_id,
                        "candidate_id": promotion["candidate_id"],
                        "rule_id": plan["rollback_rule"]["rule_id"],
                        "e2_macro_f1": e2_value, "e0_macro_f1": e0_value,
                        "threshold": threshold}
                if not worsened:
                    rollback_record_batch = {**base, "triggered": False,
                                             "code": "ROLLBACK_NOT_TRIGGERED"}
                elif rollbacks_used >= 1:
                    rollback_record_batch = {**base, "triggered": False,
                                             "code": "ROLLBACK_BUDGET_EXHAUSTED"}
                else:
                    rollbacks_used += 1
                    rolled = e2_arm.rollback_last_promotion(
                        "rollback-{}".format(event_id))
                    rollback_record_batch = {
                        **base, "triggered": True, "code": "ROLLBACK_TRIGGERED",
                        "rolled_from_sha256": rolled["rolled_from_sha256"],
                        "restored_sha256": rolled["restored_sha256"],
                        "effective_from_event_id": (next_event["event_id"]
                                                    if next_event else None),
                        "source": "monitoring_rollback（监测状态机）"}
                    monitor.register_rollback_effect(
                        before_sha256=rolled["rolled_from_sha256"],
                        after_sha256=rolled["restored_sha256"],
                        effective_from_event=(next_event["event_id"]
                                              if next_event else ""),
                        trigger_batch=unit_id)
                rollbacks.append(rollback_record_batch)
            # 诊断（存在时）→ 解释/提案（MockProvider，仅参考）
            diag_unit = unit_id
            if (T8_ROOT / "diagnosis" / diag_unit / "diagnosis.json").is_file():
                diagnosis_record = _load_diagnosis(diag_unit)
                explain_dir = exp_dir / "explanations" / diag_unit
                explain_dir.mkdir(parents=True, exist_ok=True)
                _write_json(explain_dir / "diagnosis_copy.json",
                            diagnosis_record["diagnosis"])
                provider = explanation_provider if diag_unit == LIVE_EXPLANATION_UNIT else None
                explain = _run_explainer(
                    repo, diagnosis_record, run_id="run-{}".format(exp_id),
                    unit_id=diag_unit,
                    allow_update=candidates_used < int(budget["max_total_candidates"]),
                    candidates_remaining=max(0, int(budget["max_total_candidates"])
                                             - candidates_used),
                    history_evidence=history_evidence, output_dir=explain_dir,
                    provider=provider)
                explanations[diag_unit] = explain
                diagnosis_binding[diag_unit] = {
                    "path": diagnosis_record["path"],
                    "sha256": diagnosis_record["sha256"],
                    "registry_evidence_ids": diagnosis_record["evidence_ids"],
                    "cited_evidence_ids": explain["cited_evidence_ids"],
                    "cited_subset_of_registry":
                        explain["validation"]["cited_subset_of_registry"],
                    "explanation_id": explain["record"].get("explanation_id"),
                    "proposal_validation": explain["validation"][
                        "proposal_validation"]}
                history_evidence = dict(diagnosis_record["diagnosis"].get(
                    "evidence_registry") or {})
            # 候选门控（gate.py 契约；PASS/REJECT 沿用 r1/r2 语义）
            pending_evaluation: Optional[Dict[str, Any]] = None
            if candidate_shadow is not None and candidate_view is not None:
                candidate = candidate_shadow["candidate"]
                gate_record = learning_gate.build_gate_decision(
                    gate_id="gate-{}-{}".format(event_id, candidate["candidate_id"]),
                    task="gas", gate_batch_id=event_id,
                    gate_batch_role="dev_stream",
                    parent_artifact_sha256=seals["arm-E2"]["model_sha256"],
                    candidate_artifact_sha256=candidate["artifact_sha256"],
                    candidate_id=candidate["candidate_id"], n=len(y_true),
                    support_rule=frozen_gate["support_rule"],
                    support={"class4": e2_view["classes"]["4"]["support"],
                             "class1": e2_view["classes"]["1"]["support"]},
                    delta_rule=frozen_gate["delta_rule"],
                    parent_metrics=_metric_dict(e2_view),
                    candidate_metrics=_metric_dict(candidate_view),
                    promotion={"eligible": True,
                               "effective_from_event": (
                                   next_event["event_id"] if next_event else None),
                               "blocked_reason": None},
                    rollback=learning_gate.build_monitor_rollback_reference(
                        checked=False))
                mapped = learning_gate.gas_candidate_gate(gate_record)
                gate_records.append({"event_id": event_id,
                                     "candidate_id": candidate["candidate_id"],
                                     "record": gate_record, "mapped": mapped})
                _write_json(exp_dir / "gates" / "{}.json".format(
                    candidate["candidate_id"]),
                    {"gate_decision": gate_record, "gas_mapping": mapped})
                ledger.trace.append("candidate_gate_evaluated", {
                    "event_id": event_id,
                    "candidate_id": candidate["candidate_id"],
                    "decision": mapped["decision"],
                    "tri_state": mapped["tri_state"],
                    "first_failed": mapped["first_failed"],
                    "evidence_sha256": gate_record["evidence_sha256"]})
                pending_evaluation = {"candidate": candidate,
                                      "mapped": mapped,
                                      "record": gate_record}
            # 晋升（仅门控 PASS；只从下一批生效）
            promotion_record: Optional[Dict[str, Any]] = None
            if pending_evaluation is not None:
                candidate = pending_evaluation["candidate"]
                mapped = pending_evaluation["mapped"]
                if mapped["decision"] != "PASS":
                    promotion_record = {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": event_id, "promoted": False,
                        "code": "GATE_REJECT", "decision": mapped["decision"]}
                elif rollback_record_batch is not None and \
                        rollback_record_batch.get("triggered"):
                    promotion_record = {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": event_id, "promoted": False,
                        "code": "PROMOTION_BLOCKED_BY_ROLLBACK",
                        "decision": mapped["decision"]}
                elif next_event is None:
                    promotion_record = {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": event_id, "promoted": False,
                        "code": "NO_FUTURE_DEV_SCORING_EVENT",
                        "decision": mapped["decision"]}
                elif promotions_used >= int(budget["max_promotions"]):
                    promotion_record = {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": event_id, "promoted": False,
                        "code": "PROMOTION_BUDGET_EXHAUSTED",
                        "decision": mapped["decision"]}
                else:
                    promoted = e2_arm.promote_candidate(
                        candidate["candidate_id"], Path(candidate["path"]),
                        candidate["artifact_sha256"])
                    promotions_used += 1
                    promotion_record = {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": event_id, "decision": "PASS",
                        "promoted": True,
                        "previous_champion_sha256":
                            promoted["previous_champion_sha256"],
                        "new_champion_sha256": promoted["new_champion_sha256"],
                        "effective_event_id": next_event["event_id"],
                        "code": "PROMOTED"}
                    rollback_check_pending = {
                        "candidate_id": candidate["candidate_id"],
                        "target_event_id": next_event["event_id"]}
                    promoted_effective = True
                    monitor_start_event_id = next_event["event_id"]
                    monitor_reference_metrics = _monitor_metrics(e2_view)
                promotions.append(promotion_record)
                pending_candidate = None
            # 触发与候选训练
            trigger = decide_trigger(
                trigger_rule, e2_view,
                has_next_event=next_event is not None,
                pending_candidate=pending_candidate is not None,
                candidates_used=candidates_used,
                next_gate_event_id=(next_event["event_id"] if next_event else None))
            training_record: Optional[Dict[str, Any]] = None
            if trigger["triggered"] and next_event is not None:
                pool: List[Dict[str, Any]] = [dict(item, event_id="init_fit")
                                              for item in init_fit]
                for fit_event_id, record in released.items():
                    fit_event = event_features[fit_event_id]
                    for sample_id, features_row, label in zip(
                            fit_event["sample_ids"], fit_event["features"],
                            record["labels"]):
                        pool.append({"sample_id": sample_id,
                                     "event_id": fit_event_id,
                                     "unit_id": "",
                                     "label": int(label),
                                     "features": features_row})
                selection = mlp_head.select_fit_samples(
                    pool, per_class_cap=int(sample_rule["per_class_cap"]),
                    salt=str(sample_rule["salt"]))
                candidate_id = "e2-full-cand-{}-{}".format(
                    event_id, candidates_used + 1)
                trained = train_full_layer_candidate(
                    parent_path=e2_arm.artifact_path, selection=selection,
                    candidate_policy=candidate_policy, engine=engine,
                    package=package, repo=repo,
                    work_dir=exp_dir / "work" / "train" / candidate_id,
                    worker_python=Path(worker_python), use_worker=True,
                    feature_paths=feature_paths, classes=classes, m0=m0)
                frozen = e2_arm.freeze_candidate(
                    trained["candidate_bytes"], candidate_id,
                    {"parent_sha256": trained["parent_sha256"],
                     "fit_event_ids": ["init_fit"] + sorted(released),
                     "gate_event_id": next_event["event_id"],
                     "selection_sha256": selection["selection_sha256"]})
                candidate_handle = engine.load(Path(frozen["path"]))
                candidate_handles[candidate_id] = candidate_handle
                candidate = {
                    "candidate_id": candidate_id,
                    "artifact_sha256": frozen["sha256"],
                    "path": frozen["path"],
                    "parent_sha256": trained["parent_sha256"],
                    "after_event": event_id,
                    "gate_event_id": next_event["event_id"],
                    "fit_event_ids": ["init_fit"] + sorted(released),
                    "n_fit_samples": selection["n_selected"],
                    "per_class_selected": selection["per_class_selected"],
                    "training": trained["training"],
                    "comparison": trained["tensor_change"],
                    "trainer_environment": trained["trainer_environment"],
                    "status": "FROZEN"}
                candidates.append(candidate)
                candidates_used += 1
                ledger.add_candidate(candidate_id, "run-{}".format(exp_id),
                                     "arm-E2", event_id, frozen["sha256"],
                                     candidate["fit_event_ids"], "FROZEN")
                pending_candidate = candidate
                training_record = {"candidate_id": candidate_id,
                                   "after_event": event_id,
                                   "gate_event_id": next_event["event_id"],
                                   "fit_event_ids": candidate["fit_event_ids"],
                                   "n_fit_samples": candidate["n_fit_samples"],
                                   "checkpoint_sha256": frozen["sha256"],
                                   "steps": [trained["training"]["steps_before"],
                                             trained["training"]["steps_after"]],
                                   "trigger": trigger["code"]}
            # 监测（晋升后；独立状态机）
            monitor_record: Optional[Dict[str, Any]] = None
            if monitoring_started and feedback is not None and \
                    feedback.get("kind") == "LABELS":
                champion_metrics_view = e2_view
                e0_view_for_monitor = e0_view
                monitor_record = monitor.observe(
                    batch_id=unit_id, event_id=event_id, role="dev_stream",
                    availability=availability,
                    metrics=_monitor_metrics(champion_metrics_view),
                    e0_metrics=_monitor_metrics(e0_view_for_monitor),
                    previous_champion_metrics=monitor_reference_metrics,
                    promoted_effective=True,
                    champion_sha256=e2_arm.champion_sha256,
                    e0_sha256=e0_arm.champion_sha256)
                monitor_records.append(monitor_record)
                _write_json(exp_dir / "monitoring" / "{}.json".format(event_id),
                            monitor_record)
                if monitor_record["state"] == "ROLLBACK" and \
                        rollbacks_used == 0 and len(e2_arm.previous_stable) > 0:
                    pass  # 回滚在下一批生效，已由 rollback_check_pending 机制覆盖
            per_batch.append({
                "event_id": event_id, "unit_id": unit_id, "order": order,
                "n_samples": len(y_true),
                "feedback_availability": availability,
                "denied_code": feedback_denied,
                "e0": {"macro_f1": e0_view["macro_f1_fixed6"],
                       "class4": e0_view["classes"]["4"],
                       "class1": e0_view["classes"]["1"]},
                "e2": {"macro_f1": e2_view["macro_f1_fixed6"],
                       "class4": e2_view["classes"]["4"],
                       "class1": e2_view["classes"]["1"],
                       "model_sha256": seals["arm-E2"]["model_sha256"]},
                "e2_minus_e0": e2_view["macro_f1_fixed6"]
                - e0_view["macro_f1_fixed6"],
                "candidate_gate": pending_evaluation["mapped"] if pending_evaluation else None,
                "candidate_gate_contract": (
                    pending_evaluation["record"] if pending_evaluation else None),
                "promotion": promotion_record,
                "trigger": trigger,
                "training_record": training_record,
                "monitor": monitor_record,
                "rollback": rollback_record_batch,
                "diagnosis": diagnosis_binding.get(unit_id),
                "explanation": (explanations.get(unit_id) or {}).get("validation"),
                "proofs": proofs})
        # 运行结束
        source_audit = source.close()
        r2_after = {"result_sha256": _sha256_file(R2_RUN / "result.json"),
                    "plan_sha256": _sha256_file(R2_PLAN)}
        per_unit_rows = source_audit.get("per_unit") or {}
        sample_path = next((info.get("path") for info in per_unit_rows.values()
                            if info.get("path")), None)
        dataset_dir = (Path(sample_path).parent if sample_path else
                       Path(data_root) / plan["data_source"]["source_subdir"])
        locked_paths = [dataset_dir / "batch{}.dat".format(batch)
                        for batch in (9, 10)]
        locked_open = {str(path): recorder.opened(path) for path in locked_paths}
        locked_present = [unit for unit in per_unit_rows
                          if unit in ("gas.batch9", "gas.batch10")]
        qwen_calls = explanation_provider.call_count if explanation_provider is not None else 0
        http_attempts = sum(item["http_attempts"] for item in explanations.values())
        checks = _closedloop_checks(
            config=config, plan=plan, exp_dir=exp_dir,
            arm_restore=arm_restore, initial_sha=initial_sha,
            per_batch=per_batch, candidates=candidates, gate_records=gate_records,
            promotions=promotions, rollbacks=rollbacks,
            monitor_records=monitor_records, feedback_trace=feedback_trace,
            diagnosis_binding=diagnosis_binding, explanations=explanations,
            r2_per_batch=r2_per_batch, r2_candidates=r2_candidates,
            r2_before=r2_before, r2_after=r2_after, r1_before=r1_before,
            locked_open=locked_open, source_audit=source_audit,
            locked_present=locked_present, budget=budget, qwen_calls=qwen_calls,
            http_attempts=http_attempts, live_requested=explanation_provider is not None)
        overall = all(item["status"] == "PASS" for item in checks)
        result = {
            "schema": SCHEMA, "run_id": exp_id, "task": "gas",
            "cycle": "T13-closedloop", "title": "气体闭环集成运行 + 晋升后监测/回滚",
            "evidence_class": EVIDENCE_CLASS, "evidence_scope": EVIDENCE_SCOPE,
            "independent_evidence": False,
            "status": "COMPLETED" if overall else "FAILED",
            "created_at": _utc_now(), "operator": operator,
            "plan_sha256": "sha256:" + config_sha,
            "r1_plan_sha256": "sha256:" + r1_before,
            "r2_plan_sha256": "sha256:" + _sha256_file(R2_PLAN),
            "r2_run_id": R2_RUN_ID,
            "t8_run_id": T8_RUN_ID,
            "t9_explainer": {"provider": ("PYTRIO" if explanation_provider is not None else "MOCK_PROVIDER"),
                             "live_unit": LIVE_EXPLANATION_UNIT if explanation_provider is not None else None,
                             "network": http_attempts > 0, "http_attempts": http_attempts},
            "qwen_calls": qwen_calls, "cloud_writes": 0,
            "initial_artifacts": arm_restore,
            "candidates": candidates, "gate_records": gate_records,
            "promotions": promotions, "rollbacks": rollbacks,
            "monitoring": {"state_machine_id":
                           monitoring_config["state_machine_id"],
                           "records": monitor_records},
            "diagnosis_binding": diagnosis_binding,
            "explanations": {unit: {"validation": value["validation"],
                                    "binding": {
                                        "cited_evidence_ids":
                                            value["cited_evidence_ids"],
                                        "registry_evidence_ids":
                                            value["registry_evidence_ids"]}}
                              for unit, value in explanations.items()},
            "per_batch": per_batch, "feedback_trace": feedback_trace,
            "checks": checks, "checks_all_pass": overall,
            "r1_r2_untouched": {"r2_before": r2_before, "r2_after": r2_after,
                                "unchanged": r2_before == r2_after,
                                "r1_plan_sha256": "sha256:" + r1_before},
            "locked_final": {"units": ["gas.batch9", "gas.batch10"],
                             "file_open_counts": locked_open,
                             "note": "只登记元信息；打开计数来自 FileAccessRecorder"},
            "data_source_audit": source_audit,
            "resource": {"wall_seconds_total": time.perf_counter() - started,
                         "note": "本地 CPU；无云端/GPU。"},
            "paths": {"experiment_dir": str(exp_dir)},
            "reproduce": {"command": config.get("reproduce_hint", "")},
        }
        _write_json(exp_dir / "result.json", result)
        _write_json(exp_dir / "per_batch.json", per_batch)
        _write_json(exp_dir / "checks.json", {
            "status": "PASS" if overall else "FAIL",
            "checks": checks,
            "counts": {"total": len(checks),
                       "pass": sum(1 for item in checks
                                   if item["status"] == "PASS")}})
        _write_json(exp_dir / "preregistration.json", {
            "plan_sha256": "sha256:" + config_sha,
            "freeze_record": str(Path(freeze_record_path).resolve()),
            "config": config})
        _write_json(exp_dir / "swanlab_mapping.json", {
            "experiment_id": exp_id, "requested_mode": "none",
            "run_status": "SKIPPED_BY_REQUEST", "sync_status": "LOCAL_ONLY",
            "swanlab_run_id": None, "url": None,
            "note": "DEV_REPLAY；SwanLab 仅本地记录。"})
        ledger.trace.append("run_finished", {"checks": len(checks),
                                             "checks_pass": sum(
                                                 1 for item in checks
                                                 if item["status"] == "PASS"),
                                             "overall": "PASS" if overall else "FAIL"})
        ledger.finish_run("run-{}".format(exp_id),
                          "COMPLETED" if overall else "FAILED")
        ledger.export_tables(exp_dir / "ledgers" / "export")
        ledger.close()
        (exp_dir / "per_batch_table.md").write_text(
            render_closedloop_table(result), encoding="utf-8")
        _write_json(exp_dir / "code_identity.json", {
            name: {"path": str(path), "sha256": "sha256:" + _sha256_file(path)}
            if Path(path).is_file() else {"path": str(path), "sha256": None}
            for name, path in {
                "closedloop_run": Path(__file__).resolve(),
                "runner": repo / "scripts" / "run_gas_closedloop_monitor.py",
                "gate": repo / "src" / "zhixun_engine" / "learning" / "gate.py",
                "data_source": repo / "src" / "zhixun_engine" / "harness"
                / "data_source.py",
                "drift_explainer": repo / "src" / "zhixun_engine" / "harness"
                / "drift_explainer.py",
                "plan": R2_PLAN, "prereg": config_path}.items()})
        _write_json(exp_dir / "environment.json", {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__, "repo_root": str(repo),
            "worker_python": str(worker_python),
            "evidence_scope": EVIDENCE_SCOPE})
        return result
    except Exception as exc:  # noqa: BLE001
        failure = {"status": "FAILED", "error_type": type(exc).__name__,
                   "error": str(exc),
                   "traceback": __import__("traceback").format_exc(),
                   "captured_at": _utc_now()}
        failures.append(failure)
        try:
            _write_json(exp_dir / "failure.json", failure)
        except Exception:  # pragma: no cover
            pass
        raise


# ---------------------------------------------------------------------------
# 检查与表格
# ---------------------------------------------------------------------------


def _closedloop_checks(*, config, plan, exp_dir, arm_restore, initial_sha,
                       per_batch, candidates, gate_records, promotions,
                       rollbacks, monitor_records, feedback_trace,
                       diagnosis_binding, explanations, r2_per_batch,
                       r2_candidates, r2_before, r2_after, r1_before,
                       locked_open, source_audit, locked_present, budget,
                       qwen_calls=0, http_attempts=0, live_requested=False):
    checks = []

    def add(check_id, ok, detail, evidence=None):
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    add("prereg_plan_identity",
        config.get("plan_id") == "GAS-CLOSEDLOOP-MONITOR"
        and config.get("status") == "pre_registered_before_run",
        "预注册计划身份/状态正确（运行前冻结）",
        {"plan_id": config.get("plan_id"),
         "plan_version": config.get("plan_version"),
         "monitor_state_machine": config["monitoring"]["state_machine_id"]})
    add("data_source_startup_manifest_only",
        all(record.get("operation") == "list_events"
            for record in source_audit.get("startup") or []),
        "数据源启动阶段只加载事件清单（不打开数据内容）",
        {"startup_records": len(source_audit.get("startup") or [])})
    load_rows = source_audit.get("load") or []
    per_unit = source_audit.get("per_unit") or {}
    add("begin_event_features_only",
        all(row.get("operation") == "open_features_only"
            and row.get("parsed_label") is False
            for row in load_rows
            if row.get("operation") == "open_features_only"),
        "begin_event 只返回 features_only（审计记录无标签解析）",
        {"features_only_records": len([r for r in load_rows
                                       if r.get("operation") == "open_features_only"])})
    seal_order_ok = True
    seal_order_detail = {}
    dev_units = {"gas.batch{}".format(index) for index in range(3, 9)}
    for unit_id, info in (source_audit.get("per_unit") or {}).items():
        if unit_id not in dev_units:
            continue
        operations = [row.get("operation") for row in info.get("operations") or []]
        has_features = "open_features_only" in operations
        has_labels = "open_labels_after_seal" in operations
        ordered = (not has_labels) or (
            has_features
            and operations.index("open_features_only")
            < operations.index("open_labels_after_seal"))
        seal_order_detail[unit_id] = {"operations": operations,
                                      "ordered": ordered}
        seal_order_ok = seal_order_ok and ordered and has_features
    add("seal_before_feedback",
        all(item.get("seal_ids") and len(item["seal_ids"]) == 2
            for item in feedback_trace)
        and seal_order_ok,
        "每事件先 begin_event 特征、后封存、再 read_feedback 解析标签",
        {"events": len(feedback_trace), "per_unit_order": seal_order_detail})
    proofs = [proof for row in per_batch for proof in row.get("proofs") or []]
    add("negative_probes_rejected",
        any(item.get("probe") == "feedback_before_seal"
            and item.get("allowed") is False for item in proofs)
        and any(item.get("probe") == "tampered_seal_feature_hash"
                and item.get("allowed") is False for item in proofs)
        and any(item.get("probe") == "forged_event_id"
                and item.get("allowed") is False for item in proofs),
        "未封存取反馈/篡改封存/伪造事件均被拒绝（不解析标签）",
        {"proofs": proofs})
    add("locked_unit_rejected",
        any(item.get("probe") == "locked_unit_open"
            and item.get("allowed") is False for item in proofs)
        and all(int(value or 0) == 0 for value in locked_open.values())
        and not locked_present,
        "batch9/10 访问被拒、文件打开计数为 0、无审计记录",
        {"locked_open": locked_open, "locked_audit_units": locked_present})
    add("feedback_normal_released_after_seal",
        all(item.get("denied_code") is None for item in feedback_trace)
        and all(row.get("n_samples", 0) > 0 for row in per_batch)
        and (source_audit.get("phase_label_parse_counts") or {}).get(
            "startup", 0) == 0,
        "本次真实运行反馈均为 normal 且只在封存后释放（启动期无标签解析）",
        {"denied": [row.get("denied_code") for row in feedback_trace],
         "phase_label_parse_counts": source_audit.get(
             "phase_label_parse_counts")})
    add("gate_contract_and_mapping",
        len(gate_records) >= 1
        and all(learning_gate.validate_gate_decision(item["record"]) is None
                for item in gate_records)
        and all(item["mapped"]["decision"] in ("PASS", "REJECT")
                for item in gate_records)
        and all(item["record"]["decision"] in ("STAGE", "REJECT")
                for item in gate_records),
        "门控记录符合 gate_decision 契约；PASS/REJECT 映射正确（气体候选不产生 DEFER）",
        {"gates": [{"candidate_id": item["candidate_id"],
                    "decision": item["mapped"]["decision"],
                    "first_failed": item["mapped"]["first_failed"]}
                   for item in gate_records]})
    rejected_ids = {item["candidate_id"] for item in gate_records
                    if item["mapped"]["decision"] != "PASS"}
    promoted_ids = {item["candidate_id"] for item in promotions
                    if item.get("promoted")}
    add("reject_not_promoted",
        not (rejected_ids & promoted_ids),
        "门控 REJECT 的候选均未晋升",
        {"rejected": sorted(rejected_ids), "promoted": sorted(promoted_ids)})
    promoted_ok = all(
        item.get("effective_event_id") and item.get("decision") == "PASS"
        for item in promotions if item.get("promoted"))
    add("promotion_only_next_arrival",
        promoted_ok and all(
            item.get("decision_event_id") != item.get("effective_event_id")
            for item in promotions if item.get("promoted")),
        "晋升只从下一到达批次生效",
        {"promotions": promotions})
    add("budget_limits",
        len(candidates) <= int(budget["max_total_candidates"])
        and sum(1 for item in promotions if item.get("promoted"))
        <= int(budget["max_promotions"])
        and sum(1 for item in rollbacks if item.get("triggered"))
        <= int(budget["max_rollbacks"]),
        "候选/晋升/回滚预算未超限",
        {"candidates": len(candidates), "promotions": promotions,
         "rollbacks": rollbacks})
    expected_shas = list(R2_CAND_SHA.values())
    matched = [item for item in candidates]
    reproduced = (len(matched) == len(expected_shas)
                  and all(item["artifact_sha256"] == expected_shas[index]
                          for index, item in enumerate(matched)))
    add("candidates_reproduce_r2",
        reproduced,
        "全层续训候选逐字节复现 r2 候选1/2/3（同父/同规则/同环境）",
        {"expected": expected_shas,
         "actual": [item["artifact_sha256"] for item in matched]})
    r2_metric_ok = True
    r2_metric_detail = {}
    for row in per_batch:
        event_id = row["event_id"]
        r2_row = r2_per_batch.get(event_id)
        if not r2_row:
            continue
        e2_actual = row["e2"]["macro_f1"]
        e2_expected = (r2_row.get("e2") or {}).get("macro_f1_fixed6")
        record = {"event_id": event_id, "actual": e2_actual,
                  "expected": e2_expected,
                  "match": abs(float(e2_actual) - float(e2_expected)) < 1e-9}
        r2_metric_detail[event_id] = record
        r2_metric_ok = r2_metric_ok and record["match"]
    add("r2_metric_alignment",
        r2_metric_ok,
        "E2 逐批 Macro-F1 与 r2 封存结果逐位一致（校准）",
        r2_metric_detail)
    monitor_by_event = {item["event_id"]: item for item in monitor_records}
    expected_monitor = {
        "gas-mlp-dev-03": "OK",
        "gas-mlp-dev-04": "ALERT",
        "gas-mlp-dev-05": "OK",
        "gas-mlp-dev-06": "OK",
    }
    actual_states = {event: record["state"]
                     for event, record in monitor_by_event.items()}
    add("monitoring_starts_at_effective_batch",
        set(actual_states) == set(expected_monitor),
        "监测只从晋升生效批（dev-03）开始，恰好 4 个有反馈批次",
        {"actual_events": sorted(actual_states),
         "expected_events": sorted(expected_monitor)})
    add("r2_expected_monitoring_facts",
        actual_states.get("gas-mlp-dev-03") == "OK"
        and actual_states.get("gas-mlp-dev-04") == "ALERT"
        and actual_states.get("gas-mlp-dev-05") == "OK"
        and actual_states.get("gas-mlp-dev-06") == "OK",
        "监测事实与 r2 期望一致：D3 OK / D4 ALERT（双告警）/ D5 恢复 OK / D6 OK",
        {"actual": actual_states, "expected": expected_monitor})
    d4 = monitor_by_event.get("gas-mlp-dev-04")
    d4_alert_ids = [item["id"] for item in (d4 or {}).get("alert_conditions") or []
                    if item.get("satisfied")]
    add("d4_double_alert_no_rollback",
        d4 is not None and d4["state"] == "ALERT"
        and "precision_c4_low" in d4_alert_ids
        and "false_alarm_rate_high" in d4_alert_ids
        and not (d4.get("rollback") or {}).get("triggered"),
        "D4 batch6 精确率+误报率双告警，但不满足回滚条件（记录并继续）",
        {"alert_conditions": d4_alert_ids,
         "rollback": (d4 or {}).get("rollback")})
    add("d5_recovered",
        monitor_by_event.get("gas-mlp-dev-05", {}).get("state") == "OK",
        "D5 batch7 监测恢复 OK（无误报告警）",
        {"record": monitor_by_event.get("gas-mlp-dev-05")})
    add("monitoring_separate_from_gate",
        all(record.get("gate_decision_untouched") is True
            for record in monitor_records)
        and all(item["record"]["decision"] in ("STAGE", "REJECT")
                for item in gate_records),
        "监测 ALERT/ROLLBACK 是独立状态机；gate_decision.decision 只有 STAGE/REJECT",
        {"states": actual_states})
    triggered_rollbacks = [item for item in rollbacks if item.get("triggered")]
    add("d4_no_rollback_executed",
        not triggered_rollbacks,
        "D4 双告警但不满足回滚条件：无回滚执行（r2 期望）",
        {"rollbacks": rollbacks,
         "monitor_rollback": (d4 or {}).get("rollback")})
    add("diagnosis_evidence_ids_referenced",
        set(diagnosis_binding) == {"gas.batch5", "gas.batch6"}
        and all(item["cited_subset_of_registry"] and item["cited_evidence_ids"]
                for item in diagnosis_binding.values()),
        "batch5/batch6 诊断 evidence IDs 落盘，且解释只引用白名单/registry 证据",
        {"binding": {unit: {"cited": item["cited_evidence_ids"],
                            "registry": item["registry_evidence_ids"]}
                     for unit, item in diagnosis_binding.items()}})
    add("explanation_validation_recorded",
        len(explanations) == 2
        and all((item.get("validation") or {}).get("validation") is not None
                for item in explanations.values())
        and all((item.get("validation") or {}).get("proposal_validation")
                is not None for item in explanations.values()),
        "解释与提案校验结论落盘，供规则决策参考",
        {"explanations": {unit: {"explanation_id":
                                 item["validation"].get("explanation_id"),
                                 "proposal_accepted":
                                     item["validation"]["proposal_validation"].get(
                                         "accepted")}
                          for unit, item in explanations.items()}})
    add("qwen_no_direct_promotion",
        all(item["validation"]["proposal_validation"].get(
                "promotion_performed") is False
            for item in explanations.values())
        and all(item["validation"].get("promotion_performed") is False
                for item in explanations.values()),
        "Qwen 提案不直接晋升/执行（promotion_performed=false）",
        {"explanations": len(explanations)})
    add("r1_r2_untouched",
        r2_before == r2_after
        and sha256_file(R2_PLAN) == r2_before["plan_sha256"]
        and sha256_file(R1_PLAN) == r1_before,
        "r1/r2 计划与 r2 运行结果运行前后未被修改",
        {"r2_before": r2_before, "r2_after": r2_after,
         "r1_plan_sha256": "sha256:" + r1_before})
    limit = int(live_requested)
    add("llm_call_scope" if live_requested else "no_cloud_no_real_qwen",
        0 <= http_attempts <= qwen_calls <= limit
        and all(item["http_attempts"] == 0 or unit == LIVE_EXPLANATION_UNIT
                for unit, item in explanations.items()),
        "SwanLab 保留本地；仅指定事件可使用一次真实 Qwen 请求",
        {"qwen_calls": qwen_calls, "http_attempts": http_attempts, "cloud_writes": 0})
    add("metric_keys_frozen",
        all(key in config["monitoring"]["metric_keys_frozen"]
            for key in ("support_share_c4", "precision_c4",
                        "false_alarm_rate_c4", "class1_recall", "macro_f1")),
        "监测指标使用 Lead 冻结键名与分母定义",
        {"metric_keys_frozen": list(config["monitoring"]["metric_keys_frozen"])})
    add("promotion_effective_from_next_batch_monitoring",
        all((record.get("event_id") in monitor_by_event)
            for item in promotions if item.get("promoted")),
        "晋升生效批次起才开始监测（监测记录与晋升生效批一致）",
        {"promotions": promotions, "monitored": sorted(monitor_by_event)})
    return checks


def render_closedloop_table(result):
    lines = ["# 气体闭环集成运行（T13；A_SIMULATED / DEV_REPLAY）", ""]
    lines.append("- run_id：`{}`".format(result["run_id"]))
    lines.append("- 预注册 sha256：`{}`".format(result["plan_sha256"]))
    lines.append("- 证据类别：{} / {}；不独立、不晋升正式平台模型".format(
        result["evidence_class"], result["evidence_scope"]))
    lines.append("")
    lines.extend(["## 逐批表", ""])
    lines.append("| 事件 | n | E0 MacF1 | E2 MacF1 | E2-E0 | E2 class4 precision | E2 class4 recall | E2 class1 recall | 门控 | 晋升 | 监测 | 回滚 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
    for row in result["per_batch"]:
        cls4 = row["e2"]["class4"]
        cls1 = row["e2"]["class1"]
        gate = (row.get("candidate_gate") or {}).get("decision") or "—"
        promotion = (row.get("promotion") or {})
        promo = promotion.get("code") or "—"
        monitor = (row.get("monitor") or {}).get("state") or "—"
        rollback = (row.get("rollback") or {}).get("code") or "—"
        lines.append("| {} | {} | {:.6f} | {:.6f} | {:+.6f} | {:.4f} | {} | {} | {} | {} | {} | {} |".format(
            row["event_id"], row["n_samples"], row["e0"]["macro_f1"],
            row["e2"]["macro_f1"], row["e2_minus_e0"],
            float(cls4["precision"]),
            ("{:.4f}".format(cls4["recall"]) if cls4["recall"] is not None else "不可判"),
            ("{:.4f}".format(cls1["recall"]) if cls1["recall"] is not None else "不可判"),
            gate, promo, monitor, rollback))
    lines.append("")
    lines.extend(["## 晋升 / 告警 / 回滚", ""])
    for item in result["promotions"]:
        lines.append("- 晋升：{} → {}（{} → {}）".format(
            item.get("candidate_id"), item.get("effective_event_id"),
            item.get("previous_champion_sha256", "")[:12],
            item.get("new_champion_sha256", "")[:12]))
    for record in result["monitoring"]["records"]:
        rows = [condition["id"] for condition in record.get("alert_conditions") or []
                if condition.get("satisfied")]
        lines.append("- 监测 {}：{} 命中={} 回滚={}".format(
            record["event_id"], record["state"], rows or "—",
            (record.get("rollback") or {}).get("triggered", False)))
    lines.append("")
    lines.extend(["## 检查", ""])
    lines.append("| 检查 | 状态 |")
    lines.append("|---|---|")
    for check in result["checks"]:
        lines.append("| {} | {} |".format(check["id"], check["status"]))
    lines.append("")
    lines.append("> r2 结果独立分列，不重跑、不修改；本运行是新 run-id 的 DEV_REPLAY。")
    return "\n".join(lines) + "\n"
