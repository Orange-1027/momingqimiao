"""气体最小 Harness 闭环（安全修复版，r3/P1 固定门控分支）。

修复内容：
- LabelVault 只能通过 SealRegistry 核验真实封存（run/event/arm/模型/特征/样本集合/文件SHA-256），
  并校验 required_arms；伪造编号、跨事件、跨运行、缺臂封存全部拒绝。
- GateAuthority 仅授权；GateEvaluationAuthority 记录按冻结规则完成的 PASS/REJECT/DEFER；
  PromotionAuthority 必须绑定 PASS 结果、候选/现役哈希、未来开发评分事件与证据年龄。
- 锁定终测 batch9/10 只登记元信息；不装载特征/标签；文件读取记录检查证明未打开原始文件。
- TrainingPlanAuthority 实际执行 fit_eligible_from_round 检查。
- 保留 r3 数据角色；本运行只到门控块 batch7/8，不触碰 locked_final。
"""

from __future__ import annotations

from zhixun_engine.adapters.experiment.swanlab import ensure_historical_output

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.contracts import FeatureView, TrainingPlan
from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness.arms import Arm, ArmSpec
from zhixun_engine.harness.authority import (
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    GateAuthority,
    GateEvaluationAuthority,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    sha256_file,
    sha256_text,
    canonical_json,
    utc_now,
)
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas.adapter import GasTaskAdapter, sha256_bytes

# 预注册决策规则：运行前固定，不按本轮成绩回溯调整。
GATE_DECISION_RULE = {
    "rule_id": "gas-p1-gate-rule-r1",
    "metric": "eval/current/macro_f1",
    "delta_min": 0.02,
    "epsilon_max": 0.03,
    "min_samples": 100,
    "min_class_support": 20,
    "delta_units": "absolute_macro_f1",
    "note": ("运行前预注册：门控块上候选Macro-F1相对现役收益>=0.02，且支持>=20的类别"
             "Recall下降<=0.03；样本<100判DEFER。未用本轮结果调参。"),
}
E1_POLICY = {
    "policy_id": "gas-e1-fixed-period-r3",
    "period_events": 1,
    "fit_scope": "init_fit + 已评分且在cutoff满足fit_eligible_from_round的dev事件",
    "algorithm": "与E0相同的median+RobustScaler+LogisticRegression（同参数、同seed）",
    "promotion": "必须绑定PASS门控结果、候选/现役哈希与未来开发评分事件；P1无此事件，只记录覆盖缺口",
}


def run_closed_loop(
    e0_experiment_dir: Path,
    configs_dir: Path,
    data_root: Path,
    out_root: Path,
    experiment_id: str,
    seed: int,
    operator: str,
    report_dir: Optional[Path],
    swanlab_mode: str,
) -> Dict[str, Any]:
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    repo_root = Path(__file__).resolve().parents[3]
    split_config_path = configs_dir / "data_splits" / "gas.json"
    protocol_path = configs_dir / "data_protocol.json"
    audit_dir = repo_root / "outputs" / "data_audit"
    e0_result_path = e0_experiment_dir / "result.json"
    if not e0_result_path.is_file():
        raise ValueError("缺少 E0 result.json: {}".format(e0_result_path))
    e0_result = json.loads(e0_result_path.read_text(encoding="utf-8"))
    e0_artifact = e0_experiment_dir / e0_result["artifact"]["artifact_path"]
    e0_artifact_sha = e0_result["artifact"]["artifact_sha256"]
    if sha256_file(e0_artifact) != e0_artifact_sha:
        raise ValueError("E0 冻结制品哈希与 result.json 不一致，拒绝启动")

    split_config = json.loads(split_config_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    locked_units = split_config["roles"]["locked_final"]["unit_ids"]
    locked_paths = harness_runtime.locked_absolute_paths(data_root, split_config, locked_units)
    locked_metadata = harness_runtime.locked_metadata_from_audit(data_root, split_config, audit_dir)
    locked_registry = LockedUnitRegistry(locked_metadata)
    if set(locked_registry.all_units()) != set(locked_units):
        raise ValueError("锁定终测元信息与配置不一致")

    exp_dir = out_root / experiment_id
    ensure_historical_output(exp_dir)
    if exp_dir.exists():
        raise ValueError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    run_id = "run-{}".format(experiment_id)
    ledger = ledger_mod.Ledger(exp_dir / "ledgers" / "ledger.sqlite",
                               exp_dir / "ledgers" / "events.jsonl")
    audit = AccessAudit(run_id, ledger, ledger.trace)
    seal_registry = SealRegistry(run_id, audit)
    recorder = harness_runtime.FileAccessRecorder()

    entries: List[ArrivalEntry] = []
    bundle = None
    tracker: Optional[ArrivalTracker] = None
    with recorder:
        bundle = harness_runtime.load_harness_bundle(
            split_config_path, data_root,
            extra_unit_ids=split_config["roles"]["candidate_gate"].get("unit_ids") or [])
        entries = harness_runtime.build_arrival_entries(split_config, include_gate=True)
        tracker = ArrivalTracker(entries, audit)
        feature_vault, label_vault = harness_runtime.prepare_vaults(
            bundle, entries, tracker, audit, ledger, run_id, seal_registry,
            locked_registry, required_arms=("arm-E0", "arm-E1"))

        adapter = GasTaskAdapter()
        cross_arm = CrossArmGuard(audit)
        arm_specs = [
            ArmSpec("arm-E0", "E0_STATIC", e0_artifact, e0_artifact_sha,
                    "E0冻结基线：全程不更新"),
            ArmSpec("arm-E1", "E1_FIXED_PERIOD", e0_artifact, e0_artifact_sha,
                    "E1固定周期：候选需PASS门控结果；P1无门控后开发评分事件"),
        ]
        arms: Dict[str, Arm] = {}
        arm_restore: Dict[str, Any] = {}
        for spec in arm_specs:
            arm = Arm(spec, exp_dir / "arms" / spec.arm_id, adapter, ledger, run_id,
                      cross_arm, seal_registry)
            arm_restore[spec.arm_id] = arm.restore_from_frozen()
            arms[spec.arm_id] = arm
        e0_arm, e1_arm = arms["arm-E0"], arms["arm-E1"]

        gate_blocks = split_config["roles"]["candidate_gate"]["gate_availability"]["blocks"]
        candidate_registry: Dict[str, Dict[str, Any]] = {}
        gate_authority = GateAuthority(tracker, audit, gate_blocks, candidate_registry)
        gate_eval_authority = GateEvaluationAuthority(
            tracker, audit, ledger, GATE_DECISION_RULE, candidate_registry,
            allowed_context_roles=("candidate_gate",),
            gate_authority=gate_authority, allow_forward_shadow=False)
        dev_events = [event for event in split_config["streams"]["dev"]["events"]]
        fit_eligible_by_event = {event["event_id"]: int(event["fit_eligible_from_round"])
                                 for event in dev_events}
        plan_authority = TrainingPlanAuthority(entries, fit_eligible_by_event, audit,
                                               locked_registry)
        promotion_authority = PromotionAuthority(
            tracker, audit, ledger, gate_eval_authority, candidate_registry,
            locked_registry=locked_registry, max_promotions=3,
            max_evidence_age_events=1, allowed_target_roles=("dev_stream",))

        ledger.add_run(run_id, experiment_id, "gas", {
            "experiment_id": experiment_id,
            "e0_artifact_sha256": e0_artifact_sha,
            "gate_decision_rule": GATE_DECISION_RULE,
            "e1_policy": E1_POLICY, "seed": seed, "operator": operator,
            "run_mode": "DEV_LOCAL_PUBLIC", "source_kind": "A_SIMULATED",
            "locked_units_loaded_features": False,
            "locked_units_loaded_labels": False,
        })
        ledger.trace.append("run_started", {
            "experiment_id": experiment_id, "e0_artifact_sha256": e0_artifact_sha,
            "seed": seed, "operator": operator,
            "arrival_entries": [{"order": e.order, "event_id": e.event_id,
                                 "unit_id": e.unit_id, "role": e.role,
                                 "arrivable": e.arrivable} for e in entries],
            "locked_units_metadata_only": locked_registry.all_units(),
        })

        negative_tests: List[Dict[str, Any]] = []
        bypass_tests: List[Dict[str, Any]] = []

        def probe(bucket: List[Dict[str, Any]], test_id: str, expected: str, func) -> Dict[str, Any]:
            frontier = tracker.frontier_order
            try:
                result = func()
                if isinstance(result, dict) and result.get("allowed") is False:
                    outcome = {"test_id": test_id, "expected": expected, "actual": result.get("code"),
                               "allowed": False, "code": result.get("code"),
                               "reason": result.get("reason"), "frontier_order": frontier}
                else:
                    outcome = {"test_id": test_id, "expected": expected, "actual": "ALLOWED",
                               "allowed": True, "frontier_order": frontier,
                               "result": str(result)[:300]}
            except AccessDenied as exc:
                outcome = {"test_id": test_id, "expected": expected, "actual": exc.code,
                           "allowed": False, "code": exc.code, "reason": exc.reason,
                           "frontier_order": frontier,
                           "context": exc.context}
            bucket.append(outcome)
            ledger.trace.append("security_probe", outcome)
            return outcome

        # ---------- 到达前的权限负向测试 ----------
        probe(negative_tests, "feedback_before_any_arrival", "EVENT_NOT_ARRIVED",
              lambda: label_vault.release(_fake_view("gas.batch4", "gas-dev-01", 1,
                                                    feature_vault), [], subject="probe"))
        probe(negative_tests, "gate_before_arrival", "GATE_NOT_ARRIVED",
              lambda: gate_authority.request_gate("gas-gate-block-01", "arm-E1",
                                                  "candidate-none", subject="probe"))
        probe(negative_tests, "promotion_before_any_gate_result", "GATE_EVALUATION_MISSING",
              lambda: promotion_authority.request_promotion(
                  candidate_id="candidate-none", arm_id="arm-E1",
                  evaluation_id="eval-forged", target_event_id=None,
                  champion_sha256=e1_arm.champion_sha256,
                  candidate_sha256="0" * 64, promotions_used=0, subject="probe"))
        probe(negative_tests, "cross_arm_artifact_load", "CROSS_ARM_ARTIFACT",
              lambda: cross_arm.load_artifact("arm-E1", "artifact-arm-E0-champion",
                                              subject="probe"))
        probe(negative_tests, "cross_arm_state_transfer", "CROSS_ARM_STATE_SHARE",
              lambda: cross_arm.transfer_state("arm-E0", "arm-E1", subject="probe"))
        probe(negative_tests, "locked_final_feature_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: feature_vault.view("gas.batch9", subject="probe"))
        probe(negative_tests, "locked_final_label_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: label_vault.release(_fake_view("gas.batch9", "gas-final-01", 6,
                                                    feature_vault), [], subject="probe"))

        released: Dict[str, Dict[str, Any]] = {}
        dev_metrics: Dict[str, Dict[str, Any]] = {}
        gate_metrics: Dict[str, Dict[str, Any]] = {}
        candidate_shadow_metrics: List[Dict[str, Any]] = []
        gate_results: List[Dict[str, Any]] = []
        gate_evaluations: List[Dict[str, Any]] = []
        promotion_decisions: List[Dict[str, Any]] = []
        coverage_warnings: List[Dict[str, Any]] = []
        pending_candidates: List[str] = []
        candidate_pipelines: Dict[str, Any] = {}
        event_records: List[Dict[str, Any]] = []
        feedback_evidence: List[Dict[str, Any]] = []
        training_plans: List[Dict[str, Any]] = []
        seal_probe_done = False
        other_event_probe_done = False
        previous_event_seals: Dict[str, List[Dict[str, Any]]] = {}
        fit_labels_cache: Dict[str, List[int]] = {}

        dev_counter = 0
        for _ in range(len([e for e in entries if e.arrivable])):
            entry = tracker.arrive_next()
            ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                                entry.role, {"role": entry.role})
            ledger.trace.append("event_ready", {"event_id": entry.event_id,
                                                "unit_id": entry.unit_id,
                                                "arrival_order": entry.order,
                                                "role": entry.role})
            view = feature_vault.view(entry.unit_id, subject="harness")
            if entry.role == "dev_stream":
                dev_counter += 1

            seal_records: List[Dict[str, Any]] = []
            champion_predictions: Dict[str, Dict[str, Any]] = {}
            for arm_id, arm in arms.items():
                prediction = arm.predict(view)
                seal = arm.seal(view, prediction, exp_dir / "seals" / arm_id)
                seal_records.append(seal)
                champion_predictions[arm_id] = prediction
                ledger.trace.append("prediction_sealed", {
                    "event_id": view.event_id, "arm_id": arm_id,
                    "model_sha256": seal["model_sha256"],
                    "feature_hash": seal["feature_hash"],
                    "sample_set_hash": seal["sample_set_hash"],
                    "n_samples": seal["n_samples"], "seal_id": seal["seal_id"],
                    "file_sha256": _seal_file_sha(exp_dir / "seals" / arm_id, seal["seal_id"]),
                })
            candidate_shadow_seals: Dict[str, Dict[str, Any]] = {}
            for candidate_id in pending_candidates:
                candidate = candidate_registry[candidate_id]
                prediction = adapter.predict(candidate_pipelines[candidate_id], view)
                record = _write_candidate_prediction(
                    exp_dir / "arms" / "arm-E1" / "candidates" / candidate_id,
                    candidate_id, view, prediction, candidate["artifact_sha256"])
                spec = harness_runtime.register_candidate_seal(
                    seal_registry, candidate_id=candidate_id, view=view,
                    prediction=prediction, candidate_sha256=candidate["artifact_sha256"],
                    path=Path(record["path"]))
                candidate_shadow_seals[candidate_id] = {
                    "prediction": prediction, "record": record,
                    "candidate": candidate, "spec": spec}
                ledger.trace.append("candidate_prediction_sealed", {
                    "event_id": view.event_id, "candidate_id": candidate_id,
                    "artifact_sha256": candidate["artifact_sha256"],
                    "seal_id": spec["seal_id"], "n_samples": prediction["n_samples"]})

            predictor_specs = [harness_runtime.predictor_spec(seal) for seal in seal_records]
            predictor_specs += [shadow["spec"] for shadow in candidate_shadow_seals.values()]

            # ---------- 封存核验负向测试（每个事件到达后、释放前）----------
            if not seal_probe_done:
                base_spec = predictor_specs[0]
                probe(negative_tests, "feedback_before_seal", "NO_PREDICTIONS_SEALED",
                      lambda: label_vault.release(view, [], subject="probe"))
                forged = dict(base_spec)
                forged["seal_id"] = "forged-seal-id"
                probe(negative_tests, "forged_seal_id", "SEAL_NOT_FOUND",
                      lambda: label_vault.release(view, [forged, predictor_specs[1]],
                                                  subject="probe"))
                probe(negative_tests, "missing_required_arm_seal", "MISSING_REQUIRED_SEAL",
                      lambda: label_vault.release(view, [base_spec], subject="probe"))
                probe(negative_tests, "duplicate_predictor", "DUPLICATE_PREDICTOR",
                      lambda: label_vault.release(view, [base_spec, dict(base_spec)],
                                                  subject="probe"))
                seal_probe_done = True
            if dev_counter >= 2 and not other_event_probe_done:
                prior_seals = previous_event_seals.get("arm-E0") or []
                if prior_seals:
                    stale_spec = harness_runtime.predictor_spec(prior_seals[0])
                    current = [spec for spec in predictor_specs
                               if spec["arm_id"] == "arm-E0"][0]
                    probe(negative_tests, "seal_from_other_event", "SEAL_EVENT_MISMATCH",
                          lambda: label_vault.release(
                              view, [stale_spec, [s for s in predictor_specs
                                                  if s["arm_id"] == "arm-E1"][0]],
                              subject="probe"))
                other_event_probe_done = True

            feedback = label_vault.release(view, predictor_specs, subject="evaluation")
            released[view.event_id] = {
                "event_id": feedback.event_id, "unit_id": feedback.unit_id,
                "labels": list(feedback.labels), "label_sha256": feedback.label_sha256,
                "seal_ids": list(feedback.seal_ids), "released_at": feedback.released_at,
            }
            feedback_evidence.append({
                "event_id": view.event_id, "unit_id": view.unit_id,
                "required_arms": ["arm-E0", "arm-E1"],
                "seal_ids": list(feedback.seal_ids),
                "label_sha256": feedback.label_sha256,
                "labels_read_after_verified_seals": True,
                "label_scope": "evaluation_side_only",
                "feature_view_had_labels": bool(view.label_available),
            })
            previous_event_seals = {
                "arm-E0": [seal for seal in seal_records if seal["arm_id"] == "arm-E0"],
                "arm-E1": [seal for seal in seal_records if seal["arm_id"] == "arm-E1"],
            }
            y_true = feedback.labels
            for arm_id, prediction in champion_predictions.items():
                metrics = adapter.score(y_true, prediction["predictions"],
                                        "{}.{}".format(arm_id, view.event_id))
                ledger.add_metric(run_id, view.event_id, arm_id, "champion", metrics)
                if arm_id == "arm-E0":
                    if entry.role == "dev_stream":
                        dev_metrics[view.event_id] = metrics
                    else:
                        gate_metrics[view.event_id] = metrics
            ledger.trace.append("champion_scored", {
                "event_id": view.event_id,
                "metrics": {arm_id: {"macro_f1_fixed6": adapter.score(
                    y_true, pred["predictions"], "trace")["eval/current/macro_f1"]}
                    for arm_id, pred in champion_predictions.items()},
            })

            # 候选影子评分
            for candidate_id, shadow in candidate_shadow_seals.items():
                metrics = adapter.score(y_true, shadow["prediction"]["predictions"],
                                        "shadow.{}".format(candidate_id))
                ledger.add_metric(run_id, view.event_id, "arm-E1", "candidate_shadow",
                                  {**metrics, "candidate_id": candidate_id})
                candidate_shadow_metrics.append({
                    "candidate_id": candidate_id, "event_id": view.event_id,
                    "unit_id": view.unit_id, "n_samples": metrics["n_samples"],
                    "macro_f1_fixed6": metrics["eval/current/macro_f1"],
                    "accuracy": metrics["eval/current/accuracy"],
                    "context_role": entry.role,
                })
                ledger.trace.append("candidate_shadow_scored", {
                    "candidate_id": candidate_id, "event_id": view.event_id,
                    "macro_f1_fixed6": metrics["eval/current/macro_f1"],
                    "accuracy": metrics["eval/current/accuracy"]})

            # E1 固定周期候选：训练计划资格核验后训练
            if entry.role == "dev_stream":
                released_events = {event_id: _to_label_batch(item)
                                   for event_id, item in released.items()
                                   if _event_role(entries, event_id) == "dev_stream"}
                plan = plan_authority.build_plan(
                    arm_id="arm-E1", round_index=dev_counter, preset_id="fixed-period-1",
                    released_events=released_events)
                training_plans.append({
                    "trial_id": plan.trial_id, "round_index": dev_counter,
                    "fit_event_ids": list(plan.fit_event_ids),
                    "manifest_hash": plan.manifest_hash,
                })
                # 绕过测试：不满足 fit_eligible_from_round 的计划必须拒绝
                if dev_counter == 1:
                    fake_plan = TrainingPlan(
                        trial_id="bypass-future-event", arm_id="arm-E1",
                        cutoff_order=1, fit_event_ids=("init_fit", "gas-dev-02"),
                        replay_event_ids=(), validation_event_ids=(),
                        preset_id="fixed-period-1", manifest_hash="0" * 64)
                    probe(bypass_tests, "training_plan_not_eligible", "PLAN_NOT_ELIGIBLE",
                          lambda: plan_authority.validate_plan(
                              fake_plan, released_events, round_index=1))
                    fake_round0 = TrainingPlan(
                        trial_id="bypass-round0", arm_id="arm-E1",
                        cutoff_order=0, fit_event_ids=("init_fit", "gas-dev-01"),
                        replay_event_ids=(), validation_event_ids=(),
                        preset_id="fixed-period-1", manifest_hash="0" * 64)
                    probe(bypass_tests, "training_plan_round_too_early", "PLAN_NOT_ELIGIBLE",
                          lambda: plan_authority.validate_plan(
                              fake_round0, released_events, round_index=0))
                fit_features: List[Sequence[float]] = [s.features for s in bundle.init_fit]
                fit_labels: List[int] = [s.label for s in bundle.init_fit]
                for event_id in plan.fit_event_ids:
                    if event_id == "init_fit":
                        continue
                    unit_id = _unit_for_event(entries, event_id)
                    rows = bundle.unit_rows[unit_id]
                    fit_features.extend(rows.features)
                    fit_labels.extend(released[event_id]["labels"])
                candidate_id = "e1-cand-after-{}".format(view.event_id)
                candidate_result = harness_runtime.train_and_save_candidate(
                    adapter, e1_arm, plan, fit_features, fit_labels, candidate_id)
                candidate_registry[candidate_id] = {
                    "candidate_id": candidate_id, "arm_id": "arm-E1",
                    "status": "FROZEN", "artifact_sha256": candidate_result["artifact_sha256"],
                    "path": candidate_result["path"], "after_event": view.event_id,
                    "fit_event_ids": list(plan.fit_event_ids),
                    "n_fit_samples": len(fit_labels),
                    "plan": {"cutoff_order": plan.cutoff_order,
                             "fit_event_ids": list(plan.fit_event_ids),
                             "manifest_hash": plan.manifest_hash,
                             "preset_id": plan.preset_id},
                }
                candidate_pipelines[candidate_id] = candidate_result["pipeline"]
                pending_candidates.append(candidate_id)
                ledger.add_candidate(candidate_id, run_id, "arm-E1", view.event_id,
                                     candidate_result["artifact_sha256"],
                                     candidate_registry[candidate_id]["plan"], "FROZEN")
                ledger.add_artifact("artifact-arm-E1-candidate-{}".format(candidate_id),
                                    run_id, "arm-E1", "candidate",
                                    candidate_result["artifact_sha256"],
                                    candidate_result["path"],
                                    {"after_event": view.event_id,
                                     "plan": plan.__dict__})
                ledger.trace.append("candidate_created", {
                    "candidate_id": candidate_id, "after_event": view.event_id,
                    "artifact_sha256": candidate_result["artifact_sha256"],
                    "n_fit_samples": len(fit_labels),
                    "fit_event_ids": list(plan.fit_event_ids),
                    "cutoff_order": plan.cutoff_order,
                })

            # 门控块到达：授权 → 封存预测 → 已完成门控结果 → 晋升尝试
            if entry.role == "candidate_gate":
                for candidate_id in pending_candidates:
                    candidate = candidate_registry[candidate_id]
                    shadow = candidate_shadow_seals[candidate_id]
                    grant = gate_authority.request_gate(
                        _block_id_for_unit(gate_blocks, view.unit_id), "arm-E1", candidate_id)
                    evaluation = None
                    try:
                        evaluation = gate_eval_authority.evaluate(
                            grant=grant, candidate_id=candidate_id,
                            context_event_id=view.event_id, context_role="candidate_gate",
                            parent_metrics=adapter.score(
                                y_true, champion_predictions["arm-E1"]["predictions"],
                                "gate_parent"),
                            candidate_metrics=adapter.score(
                                y_true, shadow["prediction"]["predictions"], "gate_candidate"),
                            parent_sha256=e1_arm.champion_sha256,
                            candidate_sha256=candidate["artifact_sha256"],
                            evaluation_id="eval-{}-{}".format(view.event_id, candidate_id))
                    except AccessDenied as exc:
                        gate_results.append({"block_id": grant.block_id,
                                             "unit_id": view.unit_id,
                                             "candidate_id": candidate_id,
                                             "error": exc.code, "reason": exc.reason})
                        continue
                    gate_evaluations.append(evaluation)
                    gate_results.append({
                        "block_id": grant.block_id, "unit_id": view.unit_id,
                        "candidate_id": candidate_id,
                        "evaluation_id": evaluation["evaluation_id"],
                        "decision": evaluation["decision"],
                        "code": evaluation["code"],
                        "parent_macro_f1": evaluation["metrics"]["parent"]["eval/current/macro_f1"],
                        "candidate_macro_f1": evaluation["metrics"]["candidate"]["eval/current/macro_f1"],
                        "gain": evaluation["rule_result"]["gain"],
                        "n_samples": evaluation["rule_result"]["n_samples"],
                        "gate_note": "门控成绩不是独立终测成绩；locked_final未解锁。",
                    })
                    promotion = promotion_authority.request_promotion(
                        candidate_id=candidate_id, arm_id="arm-E1",
                        evaluation_id=evaluation["evaluation_id"], target_event_id=None,
                        champion_sha256=e1_arm.champion_sha256,
                        candidate_sha256=candidate["artifact_sha256"],
                        promotions_used=len(promotion_authority.promoted))
                    promotion_decisions.append(promotion)
                    if promotion["code"] == "NO_FUTURE_DEV_SCORING_EVENT":
                        coverage_warnings.append({
                            "kind": "no_followup_dev_scoring_event",
                            "candidate_id": candidate_id,
                            "evaluation_id": evaluation["evaluation_id"],
                            "evaluation_decision": evaluation["decision"],
                            "note": "覆盖缺口与门控是否通过分开记录；不得用锁定终测补评。",
                        })
                coverage_warnings.append({
                    "kind": "no_followup_dev_scoring_event",
                    "gate_block_id": _block_id_for_unit(gate_blocks, view.unit_id),
                    "gate_unit_id": view.unit_id,
                    "evaluation_decisions": [ev["decision"] for ev in gate_evaluations
                                             if ev["block_id"] ==
                                             _block_id_for_unit(gate_blocks, view.unit_id)],
                    "note": ("门控块之后没有开发评分事件，无法评价晋升后模型；"
                             "该覆盖提示与门控是否通过、是否满足晋升条件分开记录。"),
                })
                # 绕过测试：只有授权没有完成结果/伪造结果不能晋升
                if pending_candidates:
                    first = pending_candidates[0]
                    probe(bypass_tests, "promotion_without_completed_result",
                          "GATE_EVALUATION_MISSING",
                          lambda: promotion_authority.request_promotion(
                              candidate_id=first, arm_id="arm-E1",
                              evaluation_id="eval-forged",
                              target_event_id=None,
                              champion_sha256=e1_arm.champion_sha256,
                              candidate_sha256=candidate_registry[first]["artifact_sha256"],
                              promotions_used=0, subject="probe"))
                    negative_eval = next((ev for ev in gate_evaluations
                                          if ev["decision"] != "PASS"), None)
                    if negative_eval is not None:
                        probe(bypass_tests, "promotion_with_failed_gate_result",
                              "GATE_EVALUATION_NOT_PASSED",
                              lambda: promotion_authority.request_promotion(
                                  candidate_id=negative_eval["candidate_id"],
                                  arm_id="arm-E1",
                                  evaluation_id=negative_eval["evaluation_id"],
                                  target_event_id=None,
                                  champion_sha256=e1_arm.champion_sha256,
                                  candidate_sha256=negative_eval["candidate_sha256"],
                                  promotions_used=0, subject="probe"))
                    probe(bypass_tests, "promotion_grant_is_not_result",
                          "GATE_EVALUATION_MISSING",
                          lambda: promotion_authority.request_promotion(
                              candidate_id=first, arm_id="arm-E1",
                              evaluation_id="", target_event_id=None,
                              champion_sha256=e1_arm.champion_sha256,
                              candidate_sha256=candidate_registry[first]["artifact_sha256"],
                              promotions_used=0, subject="probe"))

            event_records.append({
                "event_id": view.event_id, "unit_id": view.unit_id,
                "role": entry.role, "arrival_order": entry.order,
                "n_seals": len(seal_records),
                "n_candidate_seals": len(candidate_shadow_seals),
                "n_samples": len(y_true),
                "e0_macro_f1_fixed6": (dev_metrics.get(view.event_id)
                                       or gate_metrics.get(view.event_id) or {}).get(
                                           "eval/current/macro_f1"),
            })

    # ---------- 收尾核验 ----------
    checks: List[Dict[str, Any]] = []

    def add_check(check_id: str, ok: bool, detail: str, evidence: Dict[str, Any]) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    locked_open_counts = {str(path): recorder.opened(path) for path in locked_paths}
    add_check("locked_final_files_not_opened", all(v == 0 for v in locked_open_counts.values()),
              "开发运行未打开锁定终测原始文件（builtins.open/Path.open 运行时记录）",
              {"locked_files": locked_open_counts,
               "locked_registry": [locked_registry.metadata(u) for u in locked_registry.all_units()],
               "method": "包装builtins.open与pathlib.Path.open记录路径；仅证明本进程未打开",
               "limits": "不是文件系统ACL审计；权限绕过/原生扩展读取需另行验证"})
    add_check("locked_final_metadata_only",
              all(not item["loaded_features"] and not item["loaded_labels"]
                  for item in [locked_registry.metadata(u) for u in locked_registry.all_units()]),
              "锁定终测只登记审计元信息，未装载特征/标签", {"units": locked_registry.all_units()})

    e0_unchanged = e0_arm.verify_champion_unchanged() and e1_arm.verify_champion_unchanged()
    add_check("e0_artifact_unchanged", e0_unchanged,
              "E0/E1冠军制品字节未变（E1候选另存，不覆盖冠军）",
              {"e0_sha256": e0_arm.champion_sha256,
               "e1_champion_sha256": e1_arm.champion_sha256})

    reloaded_e0 = adapter.load_pipeline(e0_arm.artifact_path)
    replay_checks: List[Dict[str, Any]] = []
    for entry in tracker.arrived:
        view = feature_vault.view(entry.unit_id, subject="check")
        prediction = adapter.predict(reloaded_e0, view)
        seal_id = _find_seal_id(seal_registry, entry.event_id, "arm-E0")
        sealed = json.loads(Path(seal_registry.records[seal_id]["path"]).read_text(encoding="utf-8"))
        replay_checks.append({"event_id": entry.event_id,
                              "labels_equal_to_sealed": prediction["predictions"] ==
                              sealed["predicted_labels"]})
    add_check("e0_predictions_reproducible_after_reload",
              all(item["labels_equal_to_sealed"] for item in replay_checks),
              "磁盘重载E0制品后重算预测，与所有已到达事件封存预测逐元素一致",
              {"checks": replay_checks})

    original_batches = {b["event_id"]: b["metrics"] for b in e0_result.get("dev_batches", [])}
    compare_scope = sorted(set(dev_metrics) & set(original_batches))
    comparisons = []
    for event_id in compare_scope:
        harness_metrics = dev_metrics[event_id]
        original = original_batches[event_id]
        comparisons.append({
            "event_id": event_id,
            "macro_f1_matches": abs(harness_metrics["eval/current/macro_f1"]
                                    - original["eval/current/macro_f1"]) < 1e-12,
            "accuracy_matches": abs(harness_metrics["eval/current/accuracy"]
                                    - original["eval/current/accuracy"]) < 1e-12,
        })
    add_check("e0_metrics_match_original_dev_scope",
              bool(comparisons) and all(c["macro_f1_matches"] and c["accuracy_matches"]
                                        for c in comparisons),
              "Harness的E0评分与原始E0实验在**可比范围batch4–6**一致；门控块E0指标是"
              "本Harness新测，不声称与原始E0一致",
              {"comparable_scope": compare_scope,
               "gate_block_metrics_are_harness_only": True,
               "gate_e0_metrics": {k: {"macro_f1": v["eval/current/macro_f1"]}
                                   for k, v in gate_metrics.items()},
               "comparisons": comparisons})

    release_ok = all(item["labels_read_after_verified_seals"] and
                     len(item["seal_ids"]) >= 2 for item in feedback_evidence)
    add_check("feedback_only_after_verified_seals", release_ok,
              "每个事件均由SealRegistry核验≥2个必需封存（E0/E1，若有候选则含候选）后"
              "才释放标签；FeatureView无标签字段",
              {"events": feedback_evidence})

    seal_probes = [t for t in negative_tests if t["test_id"] in (
        "forged_seal_id", "seal_from_other_event", "missing_required_arm_seal",
        "duplicate_predictor", "feedback_before_seal")]
    add_check("seal_verification_negative_tests",
              all((not t["allowed"]) and t["actual"] == t["expected"] for t in seal_probes),
              "伪造封装编号/跨事件封装/缺臂/重复臂/未封存请求均被拒绝",
              {"tests": seal_probes})

    plan_ok = all(len(plan["fit_event_ids"]) >= 2 for plan in training_plans)
    plan_bypass = [t for t in bypass_tests if t["test_id"].startswith("training_plan")]
    add_check("training_plan_eligibility_enforced",
              plan_ok and all((not t["allowed"]) and t["actual"] == t["expected"]
                              for t in plan_bypass),
              "训练计划由TrainingPlanAuthority按fit_eligible_from_round核验；不合规计划被拒绝",
              {"plans": training_plans, "bypass": plan_bypass})

    promotion_bypass = [t for t in bypass_tests if t["test_id"].startswith("promotion")]
    add_check("gate_grant_vs_completed_result",
              len(gate_evaluations) > 0 and
              all((not t["allowed"]) and t["actual"] == t["expected"] for t in promotion_bypass),
              "GateGrant仅授权；晋升必须绑定PASS门控结果；无完成结果/失败结果/仅授权均拒绝",
              {"evaluations": gate_evaluations,
               "promotion_bypass": promotion_bypass,
               "gate_results": gate_results})

    coverage_gap = {
        "gate_orders": sorted({int(b["arrival_order"]) for b in gate_blocks}),
        "dev_event_orders": sorted(int(e.order) for e in entries
                                   if e.role == "dev_stream"),
        "dev_scoring_events_after_gate": [],
        "gap_exists": True,
        "explanation": ("P1门控块batch7/8在开发流batch4/5/6之后到达，其后没有开发评分事件；"
                        "locked_final batch9/10 属永久留出不得解锁。门控结果可比较候选与现役，"
                        "但不能评价晋升后模型的后续在线表现。"),
    }
    coverage_gap["dev_scoring_events_after_gate"] = [
        e for e in coverage_gap["dev_event_orders"]
        if coverage_gap["gate_orders"] and e > min(coverage_gap["gate_orders"])]
    coverage_gap["gap_exists"] = not coverage_gap["dev_scoring_events_after_gate"]
    add_check("promotion_coverage_warning_separate",
              coverage_gap["gap_exists"] and len(coverage_warnings) > 0,
              "覆盖缺口（无门控后开发评分事件）单独记录，与“门控是否通过/是否满足晋升条件”分开",
              {"coverage_gap": coverage_gap, "coverage_warnings": coverage_warnings,
               "promotion_decisions": promotion_decisions})

    arms_isolation = {
        "e0_candidates": e0_arm.candidate_ids,
        "e1_candidates": e1_arm.candidate_ids,
        "same_initial_sha256": True,
        "e0_champion_sha256": e0_arm.champion_sha256,
        "e1_champion_sha256": e1_arm.champion_sha256,
    }
    add_check("arms_state_independent",
              not e0_arm.candidate_ids and len(e1_arm.candidate_ids) >= 1,
              "E0无候选、无更新；E1候选只在E1臂；两臂独立恢复同一冻结制品",
              arms_isolation)

    overall_ok = all(c["status"] == "PASS" for c in checks)
    event_trace_records = [json.loads(line) for line in
                           (exp_dir / "ledgers" / "events.jsonl").read_text(
                               encoding="utf-8").splitlines() if line.strip()]
    trace_info = ledger_mod.trace_digest(event_trace_records)
    ledger.export_tables(exp_dir / "ledgers" / "export")
    ledger.trace.append("run_finished", {"checks": len(checks),
                                         "checks_pass": sum(1 for c in checks if c["status"] == "PASS"),
                                         "negative_tests": len(negative_tests),
                                         "bypass_tests": len(bypass_tests),
                                         "overall": "PASS" if overall_ok else "FAIL"})
    ledger.finish_run(run_id, "COMPLETED" if overall_ok else "FAILED")
    ledger.close()

    code_identity = harness_runtime.collect_code_hashes(
        repo_root, configs_dir,
        extra_files={"closed_loop": repo_root / "src" / "zhixun_engine" / "harness"
                     / "closed_loop.py",
                     "cli": repo_root / "scripts" / "run_gas_harness.py"})
    _write_json(exp_dir / "code_identity.json", code_identity)
    _write_json(exp_dir / "config" / "config_snapshot.json", {
        "protocol_version": protocol.get("protocol_version"),
        "split_config_sha256": sha256_file(split_config_path),
        "e0_result_sha256": sha256_file(e0_result_path),
        "e0_artifact_sha256": e0_artifact_sha,
        "gate_decision_rule": GATE_DECISION_RULE,
        "e1_policy": E1_POLICY,
        "code_identity": code_identity,
        "source_registration": split_config.get("data_source", {}).get("source_registration"),
    })
    _write_json(exp_dir / "environment.json", harness_runtime.environment_snapshot(repo_root))
    result = {
        "schema": "zxe-harness-run/1.1-security-fixed",
        "experiment_id": experiment_id, "run_id": run_id, "task": "gas",
        "phase": "MINIMAL_HARNESS_SECURITY_FIXED_E0_FROZEN_PLUS_E1",
        "source_kind": "A_SIMULATED", "run_mode": "DEV_LOCAL_PUBLIC",
        "status": "COMPLETED" if overall_ok else "FAILED",
        "created_at": utc_now(), "operator": operator, "seed": seed,
        "e0_frozen": {"experiment_dir": str(e0_experiment_dir),
                      "artifact_sha256": e0_artifact_sha,
                      "artifact_bytes": e0_artifact.stat().st_size,
                      "restored_arms": arm_restore},
        "gate_decision_rule": GATE_DECISION_RULE,
        "e1_policy": E1_POLICY,
        "arrivals": [{"order": e.order, "event_id": e.event_id, "unit_id": e.unit_id,
                      "role": e.role, "arrivable": e.arrivable} for e in entries],
        "events": event_records,
        "e0_dev_metrics": dev_metrics,
        "e0_gate_metrics": gate_metrics,
        "candidate_shadow_metrics": candidate_shadow_metrics,
        "candidates": list(candidate_registry.values()),
        "training_plans": training_plans,
        "gate_results": gate_results,
        "gate_evaluations": gate_evaluations,
        "promotion_decisions": promotion_decisions,
        "coverage_warnings": coverage_warnings,
        "coverage_gap": coverage_gap,
        "negative_tests": negative_tests,
        "bypass_tests": bypass_tests,
        "feedback_evidence": feedback_evidence,
        "checks": checks,
        "arms_isolation": arms_isolation,
        "locked_final": {
            "units": locked_registry.all_units(),
            "metadata_only": locked_metadata,
            "file_open_counts": locked_open_counts,
            "loaded_features": False, "loaded_labels": False,
        },
        "trace": trace_info,
        "reproduce": {
            "command": ("$env:ZHIXUN_DATA_ROOT='<数据集目录>'; $env:PYTHONUTF8='1'; "
                        "cd D:/zhixun-engine; "
                        "./.venv/Scripts/python.exe ./scripts/run_gas_harness.py "
                        "--e0-experiment-dir {} --experiment-id {} --operator {} "
                        "--swanlab-mode auto --report-dir '<人工报告目录>'").format(
                            e0_experiment_dir, experiment_id, operator),
            "seed": seed,
        },
        "code_identity": code_identity,
        "resource": {"wall_seconds_total": time.perf_counter() - started_wall,
                     "cpu_seconds_total": time.process_time() - started_cpu,
                     "note": "本地CPU单进程；未测量容器/镜像/GPU/Token。",
                     "not_measured": ["container_peak_memory", "image_size",
                                      "gpu_seconds", "token_usage"]},
        "paths": {"experiment_dir": str(exp_dir), "code_identity": "code_identity.json"},
    }
    _write_json(exp_dir / "result.json", result)
    _write_json(exp_dir / "evidence" / "access_evidence.json", {
        "feedback": feedback_evidence,
        "negative_tests": negative_tests,
        "bypass_tests": bypass_tests,
        "gate_evaluations": gate_evaluations,
        "gate_results": gate_results,
        "promotion_decisions": promotion_decisions,
        "coverage_warning": coverage_gap,
        "access_log": json.loads((exp_dir / "ledgers" / "export" / "access_log.json")
                                 .read_text(encoding="utf-8")),
        "label_vault_note": ("运行时标签仅存于评估侧LabelVault；释放前经SealRegistry核验"
                             "run/event/arm/模型/特征/样本集合/文件SHA-256。"
                             "E0历史证据的表述复核见《复核说明_标签访问证据_20261111.md》。"),
        "locked_final_note": ("batch9/10只登记审计元信息，不装载特征/标签；"
                              "开发运行未打开原始文件（见checks.locked_final_files_not_opened）。"),
    })
    _write_json(exp_dir / "evidence" / "reproducibility.json", {
        "trace_digest": trace_info,
        "deterministic_inputs": {"seed": seed, "e0_artifact_sha256": e0_artifact_sha,
                                 "split_config_sha256": sha256_file(split_config_path),
                                 "gate_decision_rule_id": GATE_DECISION_RULE["rule_id"]},
        "note": "同一输入下trace规范化摘要可复现；时间戳/路径/run_id不参与摘要。",
    })
    _write_json(exp_dir / "diagnostics" / "summary.json", {
        "schema": "zxe-harness-diagnostics/1.1",
        "experiment_id": experiment_id, "status": result["status"],
        "e0_dev_metrics": {k: {"macro_f1": v["eval/current/macro_f1"]}
                           for k, v in dev_metrics.items()},
        "e0_gate_metrics_harness_only": {k: {"macro_f1": v["eval/current/macro_f1"]}
                                         for k, v in gate_metrics.items()},
        "gate_evaluations": gate_evaluations,
        "promotion_decisions": promotion_decisions,
        "coverage_gap": coverage_gap,
        "locked_final_units": locked_registry.all_units(),
        "no_qwen": True,
    })

    # SwanLab
    metrics_payload: Dict[str, Any] = {}
    for event_id, metrics in dev_metrics.items():
        metrics_payload["eval/E0/{}/macro_f1_fixed6".format(event_id)] = \
            metrics["eval/current/macro_f1"]
    for gate in gate_results:
        metrics_payload["gate/{}/gain".format(gate["candidate_id"])] = gate.get("gain")
        metrics_payload["gate/{}/decision_code".format(gate["candidate_id"])] = gate.get("code")
    metrics_payload["counts/negative_tests"] = len(negative_tests)
    metrics_payload["counts/bypass_tests"] = len(bypass_tests)
    metrics_payload["counts/checks_pass"] = sum(1 for c in checks if c["status"] == "PASS")
    metrics_payload["counts/checks_total"] = len(checks)
    swanlab_status = harness_runtime.log_swanlab(
        experiment_id, exp_dir, result, swanlab_mode,
        tags=["gas", "harness", "security-fixed", "E0-frozen", "E1-fixed-period",
              "A_SIMULATED", "seed42", "executor:{}".format(operator)],
        metrics=metrics_payload,
        description="气体最小Harness（安全修复版）：E0冻结+E1候选；封存核验/门控结果/晋升权限；无Qwen。",
        clean_config={"task": "gas", "phase": "security_fixed_harness",
                      "source_kind": "A_SIMULATED", "seed": seed,
                      "e0_artifact_sha256": e0_artifact_sha,
                      "gate_rule_id": GATE_DECISION_RULE["rule_id"],
                      "group": "gas-harness-security", "job_type": "harness",
                      "no_qwen": True})
    _write_json(exp_dir / "swanlab_mapping.json", swanlab_status)
    result["swanlab"] = {
        "run_status": swanlab_status.get("run_status"),
        "sync_status": swanlab_status.get("sync_status"),
        "swanlab_run_id": swanlab_status.get("swanlab_run_id"),
        "url": swanlab_status.get("url"),
        "mode": swanlab_status.get("mode"),
        "sdk_version": swanlab_status.get("sdk_version"),
        "tags": swanlab_status.get("tags"),
        "error": swanlab_status.get("error"),
        "note": ("云端URL仅代表已上传；人工核对公开页面与图表前保持 CLOUD_SUBMITTED_UNVERIFIED。"
                 if swanlab_status.get("sync_status") == "CLOUD_SUBMITTED_UNVERIFIED" else None),
    }
    _write_json(exp_dir / "result.json", result)
    if report_dir is not None:
        human = export_human_report(Path(report_dir), exp_dir, result)
        result["paths"]["human_report"] = human
        _write_json(exp_dir / "result.json", result)
    return result


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _fake_view(unit_id: str, event_id: str, order: int, feature_vault: Any) -> Any:
    """用于负向测试的视图：只含身份与空特征（不会真正用于评分）。"""
    from zhixun_engine.core.contracts import FeatureView

    return FeatureView(event_id=event_id, unit_id=unit_id, arrival_order=order,
                       role="locked_final" if "batch9" in unit_id or "batch10" in unit_id
                       else "dev_stream", sample_ids=("fake",), features=((0.0,) * 128,),
                       feature_hash=sha256_text("fake"))


def _to_label_batch(item: Mapping[str, Any]) -> Any:
    from zhixun_engine.core.contracts import LabelBatch

    return LabelBatch(event_id=item["event_id"], unit_id=item["unit_id"],
                      sample_ids=tuple("{}#row{:05d}".format(item["unit_id"], i)
                                       for i in range(len(item["labels"]))),
                      labels=tuple(item["labels"]), label_sha256=item["label_sha256"],
                      released_at=item["released_at"], seal_ids=tuple(item["seal_ids"]))


def _write_candidate_prediction(workdir: Path, candidate_id: str, view: FeatureView,
                                prediction: Mapping[str, Any],
                                artifact_sha: str) -> Dict[str, Any]:
    from zhixun_engine.harness.authority import sample_set_hash_of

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


def _seal_file_sha(directory: Path, seal_id: str) -> str:
    path = directory / "{}.json".format(seal_id)
    return sha256_file(path) if path.is_file() else ""


def _find_seal_id(registry: SealRegistry, event_id: str, arm_id: str) -> str:
    record = registry.find_for_event_arm(event_id, arm_id)
    if record is None:
        raise KeyError((event_id, arm_id))
    return record["seal_id"]


def _event_role(entries: Sequence[ArrivalEntry], event_id: str) -> Optional[str]:
    for entry in entries:
        if entry.event_id == event_id:
            return entry.role
    return None


def _unit_for_event(entries: Sequence[ArrivalEntry], event_id: str) -> str:
    for entry in entries:
        if entry.event_id == event_id:
            return entry.unit_id
    raise KeyError(event_id)


def _block_id_for_unit(blocks: Sequence[Mapping[str, Any]], unit_id: str) -> str:
    for block in blocks:
        if unit_id in block["unit_ids"]:
            return str(block["block_id"])
    raise KeyError(unit_id)


def _write_json(path: Path, payload: Any) -> None:
    harness_runtime.write_json(path, payload)


def export_human_report(report_root: Path, exp_dir: Path, result: Dict[str, Any]) -> Dict[str, Any]:
    target_dir = report_root / result["experiment_id"]
    target_dir.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# 气体最小 Harness 实验报告（安全修复版，E0冻结+E1候选）\n")
    lines.append("> 只供人阅读；系统运行以工程 `outputs/experiments/{}` 原件为准。\n".format(
        result["experiment_id"]))
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append("| experiment_id | `{}` |".format(result["experiment_id"]))
    lines.append("| 阶段 | Harness安全修复：封存核验/门控结果/晋升权限/锁定终测不装载/训练资格 |")
    lines.append("| 实验臂 | E0冻结基线；E1固定周期候选（P1无晋升，覆盖缺口单独记录） |")
    lines.append("| 来源/运行模式 | A_SIMULATED / DEV_LOCAL_PUBLIC |")
    lines.append("| 输入E0制品 | `{}` |".format(result["e0_frozen"]["artifact_sha256"]))
    lines.append("| 门控规则（预注册） | `{}`：δ={}、ε={}、min_samples={} |".format(
        result["gate_decision_rule"]["rule_id"],
        result["gate_decision_rule"]["delta_min"],
        result["gate_decision_rule"]["epsilon_max"],
        result["gate_decision_rule"]["min_samples"]))
    lines.append("| 状态 | {} |".format(result["status"]))
    lines.append("| SwanLab | run_status={}；sync_status={}；run={}；URL={} |".format(
        (result.get("swanlab") or {}).get("run_status"),
        (result.get("swanlab") or {}).get("sync_status"),
        (result.get("swanlab") or {}).get("swanlab_run_id"),
        (result.get("swanlab") or {}).get("url")))
    lines.append("")
    lines.append("## 1. 事件与E0冻结评分\n")
    lines.append("| 事件 | unit | 角色 | 到达序 | 样本 | 封存数 | E0 Macro-F1(固定六类) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for event in result["events"]:
        macro = event["e0_macro_f1_fixed6"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            event["event_id"], event["unit_id"], event["role"], event["arrival_order"],
            event["n_samples"], event["n_seals"],
            ("{:.4f}".format(macro) if macro is not None else "—")))
    lines.append("")
    lines.append("> 口径修正：原始 E0 实验只评分 batch4–6；本Harness的 batch7/8 E0 指标是**新测**，"
                 "不能与原E0“逐批一致”混为一谈。可比范围仅 batch4–6（见检查项）。")
    lines.append("")
    lines.append("## 2. E1 固定周期候选与门控结果\n")
    for evaluation in result["gate_evaluations"]:
        lines.append("- 门控结果 `{}`：候选 {}，块 {}，判定 **{}**（{}）；"
                     "现役 {} / 候选 {}，gain={:+.4f}，n={}".format(
                         evaluation["evaluation_id"], evaluation["candidate_id"],
                         evaluation["block_id"], evaluation["decision"], evaluation["code"],
                         evaluation["metrics"]["parent"]["eval/current/macro_f1"],
                         evaluation["metrics"]["candidate"]["eval/current/macro_f1"],
                         evaluation["rule_result"]["gain"], evaluation["rule_result"]["n_samples"]))
    lines.append("")
    lines.append("门控结果 ≠ 独立终测，也 ≠ 已晋升：晋升需另过 PromotionAuthority。")
    lines.append("")
    lines.append("## 3. 覆盖缺口（与晋升条件分开记录）\n")
    gap = result["coverage_gap"]
    lines.append("- 门控到达序：{}；开发事件到达序：{}；门控后开发评分事件：{}。".format(
        gap["gate_orders"], gap["dev_event_orders"], gap["dev_scoring_events_after_gate"]))
    lines.append("- {}".format(gap["explanation"]))
    lines.append("- 本轮晋升尝试：{}".format(
        "；".join("{}→{}".format(item["candidate_id"], item["code"])
                 for item in result["promotion_decisions"])))
    lines.append("")
    lines.append("## 4. 修复证据（本轮重点）\n")
    lines.append("| 检查 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    for check in result["checks"]:
        lines.append("| {} | {} | {} |".format(check["id"], check["status"], check["detail"]))
    lines.append("")
    lines.append("### 4.1 负向测试\n")
    lines.append("| 用例 | 预期 | 实际 | 结果 |")
    lines.append("|---|---|---|---|")
    for item in result["negative_tests"]:
        lines.append("| {} | {} | {} | {} |".format(
            item["test_id"], item["expected"],
            item.get("code") or ("ALLOWED" if item["allowed"] else "?"),
            "PASS" if (not item["allowed"] and item.get("code") == item["expected"]) else "FAIL"))
    lines.append("")
    lines.append("### 4.2 绕过测试\n")
    lines.append("| 用例 | 预期 | 实际 | 结果 |")
    lines.append("|---|---|---|---|")
    for item in result["bypass_tests"]:
        lines.append("| {} | {} | {} | {} |".format(
            item["test_id"], item["expected"],
            item.get("code") or ("ALLOWED" if item["allowed"] else "?"),
            "PASS" if (not item["allowed"] and item.get("code") == item["expected"]) else "FAIL"))
    lines.append("")
    lines.append("## 5. 锁定终测保护\n")
    lines.append("- 锁定单元：{}（仅元信息）。".format(result["locked_final"]["units"]))
    lines.append("- 原始文件打开计数：{}。".format(result["locked_final"]["file_open_counts"]))
    lines.append("- 检查：`locked_final_files_not_opened`、`locked_final_metadata_only`。"
                 "该方法只证明本进程未通过 open 打开，不替代文件系统ACL审计。")
    lines.append("")
    lines.append("## 6. 复现与账本\n")
    lines.append("- 复现命令：`{}`".format(result["reproduce"]["command"]))
    lines.append("- Trace摘要：`{}`（{}条记录，排除时间戳/路径/run_id）。".format(
        result["trace"]["trace_sha256"], result["trace"]["n_records"]))
    lines.append("- 账本：`ledgers/ledger.sqlite`、`ledgers/events.jsonl`、`ledgers/export/*.json`。")
    lines.append("- 系统原件：`{}`。".format(result["paths"]["experiment_dir"]))
    lines.append("- 人工副本：`{}`。".format(str(target_dir)))
    lines.append("")
    lines.append("## 7. 结论\n")
    lines.append("- 本轮验收以流程正确、权限有效、状态独立、结果可复现为准，不以E1必须优于E0为条件。")
    lines.append("- P1无门控后开发评分事件：门控结果可比较候选与现役，但晋升被拒并记录覆盖缺口；"
                 "合法晋升路径将在 r4/P2 前向影子分支验证。")
    lines.append("- 标签访问：运行时标签仅由评估侧LabelVault在封存核验后释放；"
                 "E0历史证据的表述复核见《复核说明_标签访问证据_20261111.md》。")
    report_path = target_dir / "实验报告.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": str(target_dir), "report": str(report_path)}
