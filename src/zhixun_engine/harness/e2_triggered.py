"""气体 E2 触发式更新闭环（与 E0/E1 共用同一冻结初始制品、P2事件顺序与评分口径）。

E2 状态独立维护：只在本臂目录保存候选/冠军；触发条件与预算运行前冻结；
每个事件记录触发原因；候选经同批决策 PASS 后才晋升；晋升后实际评分从封存+账本归属。
batch9/10 保持锁定，不装载、不打开。
"""

from __future__ import annotations

from zhixun_engine.adapters.experiment.swanlab import ensure_historical_output

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from zhixun_engine.core.contracts import TrainingPlan
from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness.arms import Arm, ArmSpec
from zhixun_engine.harness.authority import (
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    GateEvaluationAuthority,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    sha256_file,
    sha256_text,
    utc_now,
)
from zhixun_engine.harness.post_promotion import attribute_post_promotion
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas.adapter import GasTaskAdapter

REPO = Path(__file__).resolve().parents[3]
BASE_PLAN = REPO / "configs" / "data_splits" / "gas_p2.json"
E2_CONFIG = REPO / "configs" / "data_splits" / "gas_p2_e2.json"


def run_e2_triggered(
    e0_experiment_dir: Path,
    base_plan_path: Path,
    e2_config_path: Path,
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
    base_config = json.loads(base_plan_path.read_text(encoding="utf-8"))
    e2_config = json.loads(e2_config_path.read_text(encoding="utf-8"))
    if e2_config.get("status") != "pre_registered_before_run":
        raise ValueError("E2配置不是运行前预注册状态")
    if sha256_file(base_plan_path) != e2_config["base_plan"]["sha256"]:
        raise ValueError("基础P2计划哈希与E2配置冻结值不一致")
    trigger_rule = dict(e2_config["trigger_rule"])
    decision_rule = dict(e2_config["decision_rule"])
    e0_result_path = e0_experiment_dir / "result.json"
    e0_result = json.loads(e0_result_path.read_text(encoding="utf-8"))
    e0_artifact = e0_experiment_dir / e0_result["artifact"]["artifact_path"]
    e0_artifact_sha = e0_result["artifact"]["artifact_sha256"]
    if sha256_file(e0_artifact) != e0_artifact_sha:
        raise ValueError("E0冻结制品哈希不符")
    e1_reference_id = e2_config["arms"]["E1"]["reference_experiment"]
    e1_ref_dir = REPO / "outputs" / "experiments" / e1_reference_id
    e1_ref = json.loads((e1_ref_dir / "result.json").read_text(encoding="utf-8"))

    audit_dir = REPO / "outputs" / "data_audit"
    locked_units = base_config["roles"]["locked_final"]["unit_ids"]
    locked_paths = harness_runtime.locked_absolute_paths(data_root, base_config, locked_units)
    locked_metadata = harness_runtime.locked_metadata_from_audit(data_root, base_config, audit_dir)
    locked_registry = LockedUnitRegistry(locked_metadata)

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

    with recorder:
        bundle = harness_runtime.load_harness_bundle(base_plan_path, data_root)
        entries = harness_runtime.build_arrival_entries(base_config, include_gate=False)
        tracker = ArrivalTracker(entries, audit)
        feature_vault, label_vault = harness_runtime.prepare_vaults(
            bundle, entries, tracker, audit, ledger, run_id, seal_registry,
            locked_registry, required_arms=("arm-E0", "arm-E2"))
        adapter = GasTaskAdapter()
        cross_arm = CrossArmGuard(audit)
        arms: Dict[str, Arm] = {}
        for spec in (
            ArmSpec("arm-E0", "E0_STATIC", e0_artifact, e0_artifact_sha,
                    "E0冻结基线：全程不更新"),
            ArmSpec("arm-E2", "E2_TRIGGERED", e0_artifact, e0_artifact_sha,
                    "E2触发式更新：只在预注册触发条件满足时训练候选"),
        ):
            arm = Arm(spec, exp_dir / "arms" / spec.arm_id, adapter, ledger, run_id,
                      cross_arm, seal_registry)
            arm.restore_from_frozen()
            arms[spec.arm_id] = arm
        e0_arm, e2_arm = arms["arm-E0"], arms["arm-E2"]
        dev_events = list(base_config["streams"]["dev"]["events"])
        fit_map = {event["event_id"]: int(event["fit_eligible_from_round"])
                   for event in dev_events}
        plan_authority = TrainingPlanAuthority(entries, fit_map, audit, locked_registry)
        candidate_registry: Dict[str, Dict[str, Any]] = {}
        evaluator = GateEvaluationAuthority(
            tracker, audit, ledger, decision_rule, candidate_registry,
            allowed_context_roles=("dev_stream",), gate_authority=None,
            allow_forward_shadow=True)
        promotion_authority = PromotionAuthority(
            tracker, audit, ledger, evaluator, candidate_registry,
            locked_registry=locked_registry,
            max_promotions=int(trigger_rule["max_promotions"]),
            max_evidence_age_events=int(decision_rule["max_evidence_age_events"]),
            allowed_target_roles=("dev_stream",))

        ledger.add_run(run_id, experiment_id, "gas", {
            "experiment_id": experiment_id, "e2_config_sha256": sha256_file(e2_config_path),
            "base_plan_sha256": sha256_file(base_plan_path),
            "e0_artifact_sha256": e0_artifact_sha, "trigger_rule": trigger_rule,
            "decision_rule": decision_rule, "seed": seed, "operator": operator,
            "run_mode": "DEV_LOCAL_PUBLIC", "source_kind": "A_SIMULATED",
            "pre_registered": True})
        ledger.trace.append("run_started", {
            "experiment_id": experiment_id,
            "e2_config_sha256": sha256_file(e2_config_path),
            "base_plan_sha256": sha256_file(base_plan_path),
            "e0_artifact_sha256": e0_artifact_sha,
            "seed": seed, "operator": operator,
            "trigger_rule_id": trigger_rule["rule_id"],
            "decision_rule_id": decision_rule["rule_id"],
            "arrival_entries": [{"order": e.order, "event_id": e.event_id,
                                 "unit_id": e.unit_id, "role": e.role,
                                 "arrivable": e.arrivable} for e in entries],
            "locked_units_metadata_only": locked_registry.all_units()})

        negative_tests: List[Dict[str, Any]] = []
        bypass_tests: List[Dict[str, Any]] = []

        def probe(bucket, test_id, expected, func):
            frontier = tracker.frontier_order
            try:
                result = func()
                if isinstance(result, dict) and result.get("allowed") is False:
                    outcome = {"test_id": test_id, "expected": expected,
                               "actual": result.get("code"), "allowed": False,
                               "code": result.get("code"), "reason": result.get("reason"),
                               "frontier_order": frontier}
                else:
                    outcome = {"test_id": test_id, "expected": expected, "actual": "ALLOWED",
                               "allowed": True, "frontier_order": frontier}
            except AccessDenied as exc:
                outcome = {"test_id": test_id, "expected": expected, "actual": exc.code,
                           "allowed": False, "code": exc.code, "reason": exc.reason,
                           "frontier_order": frontier, "context": exc.context}
            bucket.append(outcome)
            ledger.trace.append("security_probe", outcome)
            return outcome

        probe(negative_tests, "locked_final_feature_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: feature_vault.view("gas.batch9", subject="probe"))
        probe(negative_tests, "locked_final_label_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: label_vault.release(_fake_view("gas.batch9", "gas-p2-final-01", 6),
                                          [], subject="probe"))
        probe(negative_tests, "cross_arm_artifact_load", "CROSS_ARM_ARTIFACT",
              lambda: cross_arm.load_artifact("arm-E2", "artifact-arm-E0-champion",
                                              subject="probe"))
        probe(negative_tests, "cross_arm_state_transfer", "CROSS_ARM_STATE_SHARE",
              lambda: cross_arm.transfer_state("arm-E0", "arm-E2", subject="probe"))

        released: Dict[str, Dict[str, Any]] = {}
        e0_metrics: Dict[str, Dict[str, Any]] = {}
        e2_metrics: Dict[str, Dict[str, Any]] = {}
        event_records: List[Dict[str, Any]] = []
        trigger_records: List[Dict[str, Any]] = []
        training_records: List[Dict[str, Any]] = []
        decisions: List[Dict[str, Any]] = []
        promotions: List[Dict[str, Any]] = []
        coverage_warnings: List[Dict[str, Any]] = []
        candidate_shadow_metrics: List[Dict[str, Any]] = []
        feedback_evidence: List[Dict[str, Any]] = []
        pending: Optional[Dict[str, Any]] = None
        candidate_pipelines: Dict[str, Any] = {}
        trainings_used = 0
        last_training_order: Optional[int] = None
        counters = {"trainings": 0, "promotions": 0}
        seal_probe_done = False

        dev_counter = 0
        for _ in range(len([e for e in entries if e.arrivable])):
            entry = tracker.arrive_next()
            dev_counter += 1
            ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                                entry.role, {"role": entry.role})
            view = feature_vault.view(entry.unit_id, subject="harness")
            seals: List[Dict[str, Any]] = []
            champion_predictions: Dict[str, Dict[str, Any]] = {}
            for arm_id, arm in arms.items():
                prediction = arm.predict(view)
                seal = arm.seal(view, prediction, exp_dir / "seals" / arm_id)
                seals.append(seal)
                champion_predictions[arm_id] = prediction
                ledger.trace.append("prediction_sealed", {
                    "event_id": view.event_id, "arm_id": arm_id,
                    "model_sha256": seal["model_sha256"],
                    "feature_hash": seal["feature_hash"],
                    "sample_set_hash": seal["sample_set_hash"],
                    "n_samples": seal["n_samples"], "seal_id": seal["seal_id"]})
            candidate_shadow = None
            if pending is not None:
                prediction = adapter.predict(candidate_pipelines[pending["candidate_id"]], view)
                record = _write_candidate_prediction(
                    exp_dir / "arms" / "arm-E2" / "candidates" / pending["candidate_id"],
                    pending["candidate_id"], view, prediction, pending["artifact_sha256"])
                spec = harness_runtime.register_candidate_seal(
                    seal_registry, candidate_id=pending["candidate_id"], view=view,
                    prediction=prediction, candidate_sha256=pending["artifact_sha256"],
                    path=Path(record["path"]), arm_id="arm-E2")
                candidate_shadow = {"candidate": pending, "prediction": prediction,
                                    "record": record, "spec": spec}
                ledger.trace.append("candidate_prediction_sealed", {
                    "event_id": view.event_id, "candidate_id": pending["candidate_id"],
                    "artifact_sha256": pending["artifact_sha256"],
                    "seal_id": spec["seal_id"]})
            specs = [harness_runtime.predictor_spec(s) for s in seals]
            if candidate_shadow is not None:
                specs.append(candidate_shadow["spec"])
            if not seal_probe_done:
                base_spec = specs[0]
                probe(negative_tests, "feedback_before_seal", "NO_PREDICTIONS_SEALED",
                      lambda: label_vault.release(view, [], subject="probe"))
                forged = dict(base_spec)
                forged["seal_id"] = "forged-seal-id"
                probe(negative_tests, "forged_seal_id", "SEAL_NOT_FOUND",
                      lambda: label_vault.release(view, [forged, specs[1]], subject="probe"))
                probe(negative_tests, "missing_required_arm_seal", "MISSING_REQUIRED_SEAL",
                      lambda: label_vault.release(view, [base_spec], subject="probe"))
                seal_probe_done = True
            feedback = label_vault.release(view, specs, subject="evaluation")
            released[view.event_id] = {"event_id": feedback.event_id,
                                       "unit_id": feedback.unit_id,
                                       "labels": list(feedback.labels),
                                       "label_sha256": feedback.label_sha256,
                                       "seal_ids": list(feedback.seal_ids),
                                       "released_at": feedback.released_at}
            feedback_evidence.append({"event_id": view.event_id, "unit_id": view.unit_id,
                                      "required_arms": ["arm-E0", "arm-E2"],
                                      "seal_ids": list(feedback.seal_ids),
                                      "label_sha256": feedback.label_sha256,
                                      "labels_read_after_verified_seals": True,
                                      "label_scope": "evaluation_side_only"})
            y_true = feedback.labels
            for arm_id, prediction in champion_predictions.items():
                metrics = adapter.score(y_true, prediction["predictions"],
                                        "{}.{}".format(arm_id, view.event_id))
                ledger.add_metric(run_id, view.event_id, arm_id, "champion", metrics)
                if arm_id == "arm-E0":
                    e0_metrics[view.event_id] = metrics
                else:
                    e2_metrics[view.event_id] = metrics
            ledger.trace.append("champion_scored", {
                "event_id": view.event_id,
                "e0_macro_f1": e0_metrics[view.event_id]["eval/current/macro_f1"],
                "e2_macro_f1": e2_metrics[view.event_id]["eval/current/macro_f1"]})

            next_event = _next_dev_event(entries, view.event_id)
            # 1) 对上一事件冻结的候选做同批决策 + 可能晋升
            if candidate_shadow is not None:
                candidate = candidate_shadow["candidate"]
                candidate_metrics = adapter.score(
                    y_true, candidate_shadow["prediction"]["predictions"],
                    "decision.{}".format(candidate["candidate_id"]))
                ledger.add_metric(run_id, view.event_id, "arm-E2", "candidate_decision",
                                  {**candidate_metrics,
                                   "candidate_id": candidate["candidate_id"]})
                candidate_shadow_metrics.append({
                    "candidate_id": candidate["candidate_id"],
                    "event_id": view.event_id, "n_samples": candidate_metrics["n_samples"],
                    "macro_f1_fixed6": candidate_metrics["eval/current/macro_f1"]})
                evaluation = evaluator.evaluate(
                    grant=None, candidate_id=candidate["candidate_id"],
                    context_event_id=view.event_id, context_role="dev_stream",
                    parent_metrics=e2_metrics[view.event_id],
                    candidate_metrics=candidate_metrics,
                    parent_sha256=e2_arm.champion_sha256,
                    candidate_sha256=candidate["artifact_sha256"],
                    evaluation_id="eval-{}-{}".format(view.event_id,
                                                      candidate["candidate_id"]))
                decision_record = {
                    "decision_event_id": view.event_id,
                    "candidate_id": candidate["candidate_id"],
                    "evaluation_id": evaluation["evaluation_id"],
                    "decision": evaluation["decision"], "code": evaluation["code"],
                    "decision_gain_same_batch": evaluation["rule_result"]["gain"],
                    "parent_macro_f1": evaluation["rule_result"]["parent_macro_f1"],
                    "candidate_macro_f1": evaluation["rule_result"]["candidate_macro_f1"],
                    "n_samples": decision_rule["min_samples"] and candidate_metrics["n_samples"],
                    "rule_id": decision_rule["rule_id"]}
                decisions.append(decision_record)
                if next_event is None:
                    coverage_warnings.append({
                        "kind": "no_future_event_after_decision",
                        "decision_event_id": view.event_id,
                        "candidate_id": candidate["candidate_id"],
                        "decision": evaluation["decision"],
                        "note": "最后事件后的决策无后续评分事件，与是否满足晋升条件分开记录。"})
                probe(bypass_tests, "promotion_without_completed_result",
                      "GATE_EVALUATION_MISSING",
                      lambda: promotion_authority.request_promotion(
                          candidate_id=candidate["candidate_id"], arm_id="arm-E2",
                          evaluation_id="eval-forged", target_event_id=None,
                          champion_sha256=e2_arm.champion_sha256,
                          candidate_sha256=candidate["artifact_sha256"],
                          promotions_used=counters["promotions"], subject="probe"))
                promotion = promotion_authority.request_promotion(
                    candidate_id=candidate["candidate_id"], arm_id="arm-E2",
                    evaluation_id=evaluation["evaluation_id"],
                    target_event_id=next_event.event_id if next_event else None,
                    champion_sha256=e2_arm.champion_sha256,
                    candidate_sha256=candidate["artifact_sha256"],
                    promotions_used=counters["promotions"])
                record = dict(promotion)
                record["decision_event_id"] = view.event_id
                record["decision_gain_same_batch"] = evaluation["rule_result"]["gain"]
                if promotion["allowed"] and next_event is not None:
                    promoted = e2_arm.promote_candidate(
                        candidate["candidate_id"], Path(candidate["path"]),
                        candidate["artifact_sha256"])
                    record.update({"promoted": True, "target_event_id": next_event.event_id,
                                   "previous_champion_sha256": promoted["previous_sha256"],
                                   "new_champion_sha256": promoted["champion_sha256"],
                                   "previous_stable_path": promoted["previous_stable_path"]})
                    promotions.append(record)
                    counters["promotions"] += 1
                    ledger.trace.append("champion_promoted", {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": view.event_id,
                        "target_event_id": next_event.event_id,
                        "new_sha256": promoted["champion_sha256"]})
                else:
                    record["promoted"] = False
                    promotions.append(record)
                pending = None

            # 2) 触发判断（每个事件都记录原因）
            history = dev_counter
            prev_entry = _prev_dev_event(entries, view.event_id)
            prev_metric = (e2_metrics.get(prev_entry.event_id, {})
                           .get("eval/current/macro_f1") if prev_entry else None)
            current_metric = e2_metrics[view.event_id]["eval/current/macro_f1"]
            drop = (prev_metric - current_metric) if prev_metric is not None else None
            code = "NO_TRIGGER"
            triggered = False
            reason = ""
            if next_event is None:
                code = "NO_FUTURE_SCORING_EVENT"
                reason = "最后一个开发事件后无评分事件"
            elif pending is not None:
                code = "CANDIDATE_PENDING"
                reason = "已有候选等待评价，不重复训练"
            elif trainings_used >= int(trigger_rule["max_trainings"]):
                code = "BUDGET_EXHAUSTED"
                reason = "训练预算已用尽"
            elif history < int(trigger_rule["min_history_events"]):
                code = "HISTORY_TOO_SHORT"
                reason = "历史事件不足（{}<{}）".format(history,
                                                       trigger_rule["min_history_events"])
            elif last_training_order is not None and \
                    view.arrival_order - last_training_order < int(trigger_rule["cooldown_events"]):
                code = "COOLDOWN"
                reason = "距上次训练不足cooldown"
            elif drop is None or drop < float(trigger_rule["drop_threshold"]):
                code = "BELOW_THRESHOLD"
                reason = "下降幅度未达阈值" if drop is not None else "无历史基线"
            else:
                code = "TRIGGERED"
                triggered = True
                reason = "现役Macro-F1较上一事件下降{:.4f} >= {:.4f}".format(
                    drop, trigger_rule["drop_threshold"])
            trigger_record = {
                "event_id": view.event_id, "arrival_order": view.arrival_order,
                "current_macro_f1": current_metric,
                "previous_macro_f1": prev_metric, "drop": drop,
                "history_events": history, "trainings_used": trainings_used,
                "last_training_order": last_training_order,
                "triggered": triggered, "code": code, "reason": reason,
                "rule_id": trigger_rule["rule_id"],
            }
            trigger_records.append(trigger_record)
            ledger.trace.append("e2_trigger_evaluated", trigger_record)
            if next_event is None:
                coverage_warnings.append({
                    "kind": "no_future_event_after_last_dev_event",
                    "event_id": view.event_id,
                    "trigger_code": code,
                    "note": ("最后一个开发事件后无评分事件；触发判断与后续评分均不可观察，"
                             "该覆盖提示与模型是否通过晋升条件分开记录。")})
            if triggered:
                plan = plan_authority.build_plan(
                    arm_id="arm-E2", round_index=dev_counter, preset_id="e2-triggered",
                    released_events={eid: _to_label_batch(item)
                                     for eid, item in released.items()
                                     if eid in [e["event_id"] for e in dev_events]})
                fit_features = [s.features for s in bundle.init_fit]
                fit_labels = [s.label for s in bundle.init_fit]
                for event_id in plan.fit_event_ids:
                    if event_id == "init_fit":
                        continue
                    unit_id = _unit_for_event(entries, event_id)
                    rows = bundle.unit_rows[unit_id]
                    fit_features.extend(rows.features)
                    fit_labels.extend(released[event_id]["labels"])
                trainings_used += 1
                candidate_id = "e2-cand-{}-t{}".format(view.event_id, trainings_used)
                candidate_result = harness_runtime.train_and_save_candidate(
                    adapter, e2_arm, plan, fit_features, fit_labels, candidate_id)
                candidate = {
                    "candidate_id": candidate_id, "arm_id": "arm-E2",
                    "status": "FROZEN", "artifact_sha256": candidate_result["artifact_sha256"],
                    "path": candidate_result["path"], "after_event": view.event_id,
                    "frozen_before_event": next_event.event_id,
                    "fit_event_ids": list(plan.fit_event_ids),
                    "n_fit_samples": len(fit_labels),
                    "trigger_rule_id": trigger_rule["rule_id"],
                    "plan": {"cutoff_order": plan.cutoff_order,
                             "fit_event_ids": list(plan.fit_event_ids),
                             "manifest_hash": plan.manifest_hash,
                             "preset_id": plan.preset_id}}
                candidate_registry[candidate_id] = candidate
                candidate_pipelines[candidate_id] = candidate_result["pipeline"]
                pending = candidate
                last_training_order = view.arrival_order
                training_record = {"candidate_id": candidate_id,
                                   "after_event": view.event_id,
                                   "frozen_before_event": next_event.event_id,
                                   "fit_event_ids": list(plan.fit_event_ids),
                                   "n_fit_samples": len(fit_labels),
                                   "trigger_code": code,
                                   "artifact_sha256": candidate_result["artifact_sha256"],
                                   "trainings_used": trainings_used}
                training_records.append(training_record)
                ledger.add_candidate(candidate_id, run_id, "arm-E2", view.event_id,
                                     candidate_result["artifact_sha256"], candidate["plan"],
                                     "FROZEN")
                ledger.add_artifact("artifact-arm-E2-candidate-{}".format(candidate_id),
                                    run_id, "arm-E2", "candidate",
                                    candidate_result["artifact_sha256"],
                                    candidate_result["path"],
                                    {"after_event": view.event_id,
                                     "frozen_before_event": next_event.event_id,
                                     "trigger_rule": trigger_rule})
                ledger.trace.append("e2_candidate_trained", training_record)
            event_records.append({
                "event_id": view.event_id, "unit_id": view.unit_id,
                "arrival_order": view.arrival_order, "n_samples": len(y_true),
                "n_seals": len(seals),
                "e0_macro_f1_fixed6": e0_metrics[view.event_id]["eval/current/macro_f1"],
                "e2_champion_macro_f1_fixed6": e2_metrics[view.event_id][
                    "eval/current/macro_f1"],
                "trigger_code": code, "triggered": triggered})

    # 晋升后实际评分归属（封存+账本）
    draft = {"experiment_id": experiment_id, "events": event_records,
             "promotions": promotions,
             "candidate_shadow_metrics": candidate_shadow_metrics}
    corrected = attribute_post_promotion(exp_dir, draft, arm_id="arm-E2")
    counterfactual: Dict[str, Dict[str, Any]] = {}
    for promotion in promotions:
        if not promotion.get("promoted"):
            continue
        target_order = _event_order(entries, promotion["target_event_id"])
        later = [e for e in entries if e.role == "dev_stream" and e.order >= target_order]
        pipeline = adapter.load_pipeline(Path(promotion["previous_stable_path"]))
        per_event = {}
        for event in later:
            view = feature_vault.view(event.unit_id, subject="counterfactual_check")
            prediction = adapter.predict(pipeline, view)
            metrics = adapter.score(released[event.event_id]["labels"],
                                    prediction["predictions"],
                                    "cf.{}".format(event.event_id))
            per_event[event.event_id] = {"macro_f1": metrics["eval/current/macro_f1"],
                                         "note": "旧现役事后重算，仅解释"}
        counterfactual[promotion["candidate_id"]] = per_event
    for item in corrected["promotions"]:
        cf = counterfactual.get(item["candidate_id"], {})
        for event in item["actual_scoring"]:
            # E2语义别名：实际评分字段名不要沿用E1；保留通用字段兼容
            event["e2_actual_macro_f1"] = event.get("e1_actual_macro_f1")
            entry_cf = cf.get(event["event_id"])
            event["counterfactual_previous_champion_macro_f1"] = (
                entry_cf["macro_f1"] if entry_cf else None)
            event["counterfactual_gain_vs_previous_champion"] = (
                (event["e1_actual_macro_f1"] - entry_cf["macro_f1"])
                if entry_cf and event["e1_actual_macro_f1"] is not None else None)

    # E1 对照（P2原始运行的封存/账本指标，同一计划/初始制品/事件顺序）
    e1_metrics = e1_ref.get("e1_champion_metrics") or {}
    e1_attribution = attribute_post_promotion(e1_ref_dir, arm_id="arm-E1")
    comparison = []
    for event in event_records:
        event_id = event["event_id"]
        e1_value = (e1_metrics.get(event_id) or {}).get("eval/current/macro_f1")
        comparison.append({
            "event_id": event_id,
            "e0_macro_f1": event["e0_macro_f1_fixed6"],
            "e1_reference_macro_f1": e1_value,
            "e2_macro_f1": event["e2_champion_macro_f1_fixed6"],
            "e2_gain_vs_e0": event["e2_champion_macro_f1_fixed6"]
            - event["e0_macro_f1_fixed6"],
            "e2_gain_vs_e1": ((event["e2_champion_macro_f1_fixed6"] - e1_value)
                              if e1_value is not None else None),
            "e1_evidence": "{} e1_champion_metrics(封存+账本)".format(e1_reference_id),
        })

    # 收尾检查
    checks: List[Dict[str, Any]] = []

    def add_check(check_id, ok, detail, evidence):
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    locked_opens = {str(path): recorder.opened(path) for path in locked_paths}
    add_check("locked_final_files_not_opened", all(v == 0 for v in locked_opens.values()),
              "E2运行未打开锁定终测原始文件", {"locked_files": locked_opens})
    add_check("locked_final_metadata_only",
              all(not (locked_registry.metadata(u) or {}).get("loaded_features", False)
                  for u in locked_registry.all_units()),
              "锁定终测只登记元信息", {"units": locked_registry.all_units()})
    add_check("e0_artifact_unchanged", e0_arm.verify_champion_unchanged(),
              "E0制品未更新", {"sha256": e0_arm.champion_sha256})
    add_check("same_initial_artifact_three_arms",
              e0_artifact_sha == (e1_ref.get("e0_frozen") or {}).get("artifact_sha256")
              == (e2_arm.previous_stable[0]["artifact_sha256"]
                  if e2_arm.previous_stable else e0_artifact_sha),
              "E0/E1/E2复用同一冻结初始制品", {"e0": e0_artifact_sha,
                                           "e1_reference": (e1_ref.get("e0_frozen") or {}).get(
                                               "artifact_sha256")})
    add_check("e1_reference_comparable",
              e1_ref.get("plan_id") == base_config["plan_id"]
              and e1_ref.get("seed") == seed,
              "E1对照与E2使用同一P2计划/seed", {"e1_plan": e1_ref.get("plan_id"),
                                              "seed": seed})
    add_check("feedback_only_after_verified_seals",
              all(item["labels_read_after_verified_seals"] for item in feedback_evidence),
              "标签释放前经SealRegistry核验E0/E2封存", {"events": feedback_evidence})
    add_check("e2_trigger_frozen_and_budget",
              trainings_used <= int(trigger_rule["max_trainings"]) and
              len(trigger_records) == len(dev_events) and
              all("code" in item for item in trigger_records),
              "E2触发条件/预算运行前冻结，逐事件记录触发原因，训练次数<=预算",
              {"trainings_used": trainings_used, "budget": trigger_rule["max_trainings"],
               "trigger_records": trigger_records,
               "config_sha256": sha256_file(e2_config_path)})
    add_check("e2_training_count_recorded",
              len(training_records) == trainings_used,
              "训练次数与训练记录一致", {"training_records": training_records})
    add_check("gate_results_recorded",
              [d for d in decisions] and len(decisions) == len(training_records),
              "每个被触发训练的候选都有门控结果", {"decisions": decisions})
    add_check("promotion_rules_enforced",
              all(t["actual"] == t["expected"] for t in bypass_tests) and
              len(promotions) == len(decisions),
              "晋升绕过测试全部拒绝", {"bypass": bypass_tests, "promotions": promotions})
    promoted = [item for item in promotions if item.get("promoted")]
    add_check("e2_promotion_actual_scoring",
              bool(promoted) and corrected["status"] == "PASS"
              and all(item["actual_scoring"] for item in corrected["promotions"]),
              "E2晋升后实际评分来自封存模型哈希+账本champion分数",
              {"attribution": corrected})
    add_check("e2_arms_independent",
              not e0_arm.candidate_ids and len(e2_arm.candidate_ids) >= 1,
              "E0无候选/无更新；E2候选只在E2臂",
              {"e0_candidates": e0_arm.candidate_ids,
               "e2_candidates": e2_arm.candidate_ids})
    add_check("e2_coverage_warning_separate",
              bool(coverage_warnings),
              "最后事件后的决策/触发覆盖提示单独记录",
              {"coverage_warnings": coverage_warnings})

    overall_ok = all(c["status"] == "PASS" for c in checks)
    trace_records = [json.loads(line) for line in
                     (exp_dir / "ledgers" / "events.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
    trace_info = ledger_mod.trace_digest(trace_records)
    ledger.export_tables(exp_dir / "ledgers" / "export")
    ledger.trace.append("run_finished", {"checks": len(checks),
                                         "checks_pass": sum(1 for c in checks if c["status"] == "PASS"),
                                         "trainings": trainings_used,
                                         "overall": "PASS" if overall_ok else "FAIL"})
    ledger.finish_run(run_id, "COMPLETED" if overall_ok else "FAILED")
    ledger.close()

    code_identity = harness_runtime.collect_code_hashes(
        REPO, REPO / "configs",
        extra_files={"e2_runner": REPO / "src" / "zhixun_engine" / "harness"
                     / "e2_triggered.py",
                     "e2_config": e2_config_path,
                     "base_plan": base_plan_path,
                     "e2_validator": REPO / "scripts" / "validate_gas_e2_config.py",
                     "post_promotion": REPO / "src" / "zhixun_engine" / "harness"
                     / "post_promotion.py"})
    result = {
        "schema": "zxe-harness-run/2.1-e2-triggered",
        "experiment_id": experiment_id, "run_id": run_id, "task": "gas",
        "phase": "E2_TRIGGERED_UPDATE",
        "plan_id": base_config["plan_id"], "plan_version": base_config["plan_version"],
        "e2_config_version": e2_config["plan_version"],
        "e2_config_sha256": sha256_file(e2_config_path),
        "base_plan_sha256": sha256_file(base_plan_path),
        "source_kind": "A_SIMULATED", "run_mode": "DEV_LOCAL_PUBLIC",
        "evidence_class": "A_SIMULATED_DEVELOPMENT_EVIDENCE",
        "not_independent_final": True,
        "status": "COMPLETED" if overall_ok else "FAILED",
        "created_at": utc_now(), "operator": operator, "seed": seed,
        "e0_frozen": {"experiment_dir": str(e0_experiment_dir),
                      "artifact_sha256": e0_artifact_sha},
        "trigger_rule": trigger_rule, "decision_rule": decision_rule,
        "arrivals": [{"order": e.order, "event_id": e.event_id, "unit_id": e.unit_id,
                      "role": e.role, "arrivable": e.arrivable} for e in entries],
        "events": event_records, "e0_metrics": e0_metrics, "e2_metrics": e2_metrics,
        "trigger_records": trigger_records, "training_records": training_records,
        "decisions": decisions, "promotions": promotions,
        "candidate_shadow_metrics": candidate_shadow_metrics,
        "post_promotion_scoring": corrected["promotions"],
        "post_promotion_attribution": corrected,
        "coverage_warnings": coverage_warnings,
        "e1_reference": {"experiment_id": e1_reference_id,
                         "plan_id": e1_ref.get("plan_id"),
                         "plan_sha256": e1_ref.get("plan_sha256"),
                         "evidence_class": e1_ref.get("evidence_class"),
                         "promotions": [p for p in e1_ref.get("promotions", [])
                                        if p.get("promoted")],
                         "post_promotion_attribution": e1_attribution},
        "comparison": comparison,
        "negative_tests": negative_tests, "bypass_tests": bypass_tests,
        "feedback_evidence": feedback_evidence,
        "checks": checks,
        "locked_final": {"units": locked_registry.all_units(),
                         "metadata_only": locked_metadata,
                         "file_open_counts": locked_opens,
                         "loaded_features": False, "loaded_labels": False},
        "trace": trace_info,
        "code_identity": code_identity,
        "e2_config_validation": _load_json(
            REPO / "outputs" / "data_audit" / "gas_e2_config_validation.json"),
        "resource": {"wall_seconds_total": time.perf_counter() - started_wall,
                     "cpu_seconds_total": time.process_time() - started_cpu,
                     "note": "本地CPU单进程；未测量容器/镜像/GPU/Token。",
                     "not_measured": ["container_peak_memory", "image_size",
                                      "gpu_seconds", "token_usage"]},
        "paths": {"experiment_dir": str(exp_dir),
                  "code_identity": "code_identity.json"},
        "reproduce": {"command": ""},
    }
    result["reproduce"]["command"] = (
        "$env:ZHIXUN_DATA_ROOT='<数据集目录>'; $env:PYTHONUTF8='1'; cd D:/zhixun-engine; "
        "./.venv/Scripts/python.exe ./scripts/run_gas_e2.py "
        "--e0-experiment-dir {} --base-plan {} --e2-config {} --experiment-id {} "
        "--operator {} --swanlab-mode auto --report-dir '<人工报告目录>'").format(
            e0_experiment_dir, base_plan_path, e2_config_path, experiment_id, operator)
    harness_runtime.write_json(exp_dir / "result.json", result)
    harness_runtime.write_json(exp_dir / "config" / "e2_config_snapshot.json", e2_config)
    harness_runtime.write_json(exp_dir / "config" / "base_plan_snapshot.json", base_config)
    harness_runtime.write_json(exp_dir / "code_identity.json", code_identity)
    harness_runtime.write_json(exp_dir / "environment.json",
                               harness_runtime.environment_snapshot(REPO))
    harness_runtime.write_json(exp_dir / "evidence" / "access_evidence.json", {
        "feedback": feedback_evidence, "negative_tests": negative_tests,
        "bypass_tests": bypass_tests, "trigger_records": trigger_records,
        "training_records": training_records, "decisions": decisions,
        "promotions": promotions, "post_promotion": corrected,
        "access_log": _load_json(exp_dir / "ledgers" / "export" / "access_log.json")})
    harness_runtime.write_json(exp_dir / "evidence" / "reproducibility.json", {
        "trace_digest": trace_info,
        "deterministic_inputs": {"seed": seed, "e2_config_sha256": sha256_file(e2_config_path),
                                 "base_plan_sha256": sha256_file(base_plan_path),
                                 "e0_artifact_sha256": e0_artifact_sha},
        "note": "同一输入下trace规范化摘要可复现；时间戳/路径/run_id不参与摘要。"})
    harness_runtime.write_json(exp_dir / "diagnostics" / "summary.json", {
        "schema": "zxe-harness-diagnostics/2.1-e2",
        "experiment_id": experiment_id, "status": result["status"],
        "evidence_class": result["evidence_class"],
        "trigger_rule_id": trigger_rule["rule_id"],
        "trainings_used": trainings_used,
        "triggers": trigger_records, "comparison": comparison,
        "promotions": promotions, "post_promotion_scoring": corrected["promotions"],
        "locked_final_units": locked_registry.all_units(), "no_qwen": True})

    metrics_payload: Dict[str, Any] = {}
    for row in comparison:
        metrics_payload["eval/E0/{}/macro_f1".format(row["event_id"])] = row["e0_macro_f1"]
        metrics_payload["eval/E1ref/{}/macro_f1".format(row["event_id"])] = \
            row["e1_reference_macro_f1"]
        metrics_payload["eval/E2/{}/macro_f1".format(row["event_id"])] = row["e2_macro_f1"]
    metrics_payload["counts/e2_trainings"] = trainings_used
    metrics_payload["counts/e2_promotions"] = len(promoted)
    metrics_payload["counts/checks_pass"] = sum(1 for c in checks if c["status"] == "PASS")
    metrics_payload["counts/checks_total"] = len(checks)
    swanlab_status = harness_runtime.log_swanlab(
        experiment_id, exp_dir, result, swanlab_mode,
        tags=["gas", "harness", "E2", "triggered-update", "A_SIMULATED", "seed42",
              "executor:{}".format(operator)],
        metrics=metrics_payload,
        description="气体E2触发式更新：与E0/E1共用初始制品与P2事件顺序；逐事件记录触发原因；batch9/10锁定；无Qwen。",
        clean_config={"task": "gas", "phase": "e2_triggered",
                      "e2_config_version": e2_config["plan_version"],
                      "trigger_rule_id": trigger_rule["rule_id"],
                      "max_trainings": trigger_rule["max_trainings"],
                      "source_kind": "A_SIMULATED", "seed": seed,
                      "group": "gas-harness-e2", "job_type": "harness",
                      "no_qwen": True})
    harness_runtime.write_json(exp_dir / "swanlab_mapping.json", swanlab_status)
    result["swanlab"] = {"run_status": swanlab_status.get("run_status"),
                         "sync_status": swanlab_status.get("sync_status"),
                         "swanlab_run_id": swanlab_status.get("swanlab_run_id"),
                         "url": swanlab_status.get("url"),
                         "mode": swanlab_status.get("mode"),
                         "error": swanlab_status.get("error"),
                         "note": ("云端URL仅代表已上传；人工核对公开页面与图表前保持 "
                                  "CLOUD_SUBMITTED_UNVERIFIED。"
                                  if swanlab_status.get("sync_status")
                                  == "CLOUD_SUBMITTED_UNVERIFIED" else None)}
    harness_runtime.write_json(exp_dir / "result.json", result)
    if report_dir is not None:
        human = export_e2_human_report(Path(report_dir), exp_dir, result)
        result["paths"]["human_report"] = human
        harness_runtime.write_json(exp_dir / "result.json", result)
    return result


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if Path(path).is_file() else None


def _next_dev_event(entries: Sequence[ArrivalEntry], event_id: str) -> Optional[ArrivalEntry]:
    current = next(e for e in entries if e.event_id == event_id)
    for entry in sorted(entries, key=lambda e: e.order):
        if entry.role == "dev_stream" and entry.order > current.order:
            return entry
    return None


def _prev_dev_event(entries: Sequence[ArrivalEntry], event_id: str) -> Optional[ArrivalEntry]:
    current = next(e for e in entries if e.event_id == event_id)
    prior = [e for e in entries if e.role == "dev_stream" and e.order < current.order]
    return max(prior, key=lambda e: e.order) if prior else None


def _event_order(entries: Sequence[ArrivalEntry], event_id: str) -> int:
    return next(e.order for e in entries if e.event_id == event_id)


def _unit_for_event(entries: Sequence[ArrivalEntry], event_id: str) -> str:
    return next(e.unit_id for e in entries if e.event_id == event_id)


def _to_label_batch(item: Mapping[str, Any]):
    from zhixun_engine.core.contracts import LabelBatch

    return LabelBatch(event_id=item["event_id"], unit_id=item["unit_id"],
                      sample_ids=tuple("{}#row{:05d}".format(item["unit_id"], i)
                                       for i in range(len(item["labels"]))),
                      labels=tuple(item["labels"]), label_sha256=item["label_sha256"],
                      released_at=item["released_at"], seal_ids=tuple(item["seal_ids"]))


def _fake_view(unit_id: str, event_id: str, order: int):
    from zhixun_engine.core.contracts import FeatureView

    return FeatureView(event_id=event_id, unit_id=unit_id, arrival_order=order,
                       role="locked_final", sample_ids=("fake",),
                       features=((0.0,) * 128,), feature_hash=sha256_text("fake"))


def _write_candidate_prediction(workdir: Path, candidate_id: str, view,
                                prediction, artifact_sha: str) -> Dict[str, Any]:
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
    harness_runtime.write_json(path, payload)
    return {"path": str(path), "sample_set_hash": sample_set, "payload": payload}


def export_e2_human_report(report_root: Path, exp_dir: Path,
                           result: Dict[str, Any]) -> Dict[str, Any]:
    target = report_root / result["experiment_id"]
    target.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# 气体 E2 触发式更新报告（E0/E1/E2 对照）\n")
    lines.append("> 只供人阅读；系统运行以 `{}` 原件为准。\n".format(exp_dir))
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append("| experiment_id | `{}` |".format(result["experiment_id"]))
    lines.append("| 配置 | `{}`（`{}`） |".format(result["e2_config_version"],
                                                result["e2_config_sha256"][:12] + "…"))
    lines.append("| 触发规则 | `{}`：下降阈值 {}、预算 {} 次训练/{} 次晋升 |".format(
        result["trigger_rule"]["rule_id"], result["trigger_rule"]["drop_threshold"],
        result["trigger_rule"]["max_trainings"], result["trigger_rule"]["max_promotions"]))
    lines.append("| 证据等级 | **{}**（非独立终测） |".format(result["evidence_class"]))
    lines.append("| 状态 | {} |".format(result["status"]))
    lines.append("| SwanLab | run={}；sync={}；URL={} |".format(
        (result.get("swanlab") or {}).get("swanlab_run_id"),
        (result.get("swanlab") or {}).get("sync_status"),
        (result.get("swanlab") or {}).get("url")))
    lines.append("")
    lines.append("## 1. 逐事件对照\n")
    lines.append("| 事件 | E0冻结 | E1对照(P2封存+账本) | E2现役 | E2-E0 | E2-E1 | E2触发码 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row, event in zip(result["comparison"], result["events"]):
        lines.append("| {} | {:.4f} | {} | {:.4f} | {:+.4f} | {} | {} |".format(
            row["event_id"], row["e0_macro_f1"],
            ("{:.4f}".format(row["e1_reference_macro_f1"])
             if row["e1_reference_macro_f1"] is not None else "—"),
            row["e2_macro_f1"], row["e2_gain_vs_e0"],
            ("{:+.4f}".format(row["e2_gain_vs_e1"])
             if row["e2_gain_vs_e1"] is not None else "—"),
            event["trigger_code"]))
    lines.append("")
    lines.append("## 2. 触发记录（逐事件原因）\n")
    lines.append("| 事件 | E2现役F1 | 上一事件F1 | 下降 | 历史 | 已训练 | 触发 | 原因码 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for item in result["trigger_records"]:
        lines.append("| {} | {:.4f} | {} | {} | {} | {} | {} | {} |".format(
            item["event_id"], item["current_macro_f1"],
            ("{:.4f}".format(item["previous_macro_f1"])
             if item["previous_macro_f1"] is not None else "—"),
            ("{:+.4f}".format(-item["drop"]) if item["drop"] is not None else "—"),
            item["history_events"], item["trainings_used"],
            "是" if item["triggered"] else "否", item["code"]))
    lines.append("")
    lines.append("## 3. E2 训练与门控\n")
    for item in result["training_records"]:
        lines.append("- 训练 `{}`：事件 {} 后触发，冻结于 {} 到达前；fit={}，样本={}。".format(
            item["candidate_id"], item["after_event"], item["frozen_before_event"],
            ",".join(item["fit_event_ids"]), item["n_fit_samples"]))
    for decision in result["decisions"]:
        lines.append("- 决策 `{}`：{}（{}）；同批收益 {:+.4f}，n={}。".format(
            decision["candidate_id"], decision["decision"], decision["code"],
            decision["decision_gain_same_batch"], decision["n_samples"]))
    lines.append("")
    lines.append("## 4. 晋升后实际评分（封存模型哈希 + 账本）\n")
    for item in result["post_promotion_scoring"]:
        for event in item["actual_scoring"]:
            lines.append("- {} ← 目标 {}：E2实际 {:.6f}，E0 {:.6f}，收益 {:+.6f}；"
                         "封存模型 `{}`，metric_id={}。".format(
                             event["event_id"], item["promotion_target_event"],
                             event["e2_actual_macro_f1"], event["e0_frozen_macro_f1"],
                             event["actual_gain_vs_e0"],
                             event["sealed_model_sha256"][:12] + "…", event["metric_id"]))
    lines.append("")
    lines.append("## 5. 检查与锁定终测\n")
    lines.append("| 检查 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    for check in result["checks"]:
        lines.append("| {} | {} | {} |".format(check["id"], check["status"], check["detail"]))
    lines.append("")
    lines.append("- 锁定终测：{}（仅元信息）；open计数：{}。".format(
        result["locked_final"]["units"], result["locked_final"]["file_open_counts"]))
    lines.append("")
    lines.append("## 6. 复现与范围\n")
    lines.append("- 复现命令：`{}`".format(result["reproduce"]["command"]))
    lines.append("- Trace摘要：`{}`（{}条）。".format(
        result["trace"]["trace_sha256"], result["trace"]["n_records"]))
    lines.append("- E1对照：`{}`（同一 P2 计划/初始制品/事件顺序，封存+账本指标）。".format(
        result["e1_reference"]["experiment_id"]))
    lines.append("- 证据等级：A_SIMULATED 开发证据；batch4–8 已被开发观察，不是独立终测；"
                 "batch9/10 未解锁。")
    lines.append("- 未验证边界：进程级隔离、官方SDK/B包、E2长期触发效果、Qwen未接入。")
    lines.append("- 系统原件：`{}`。".format(exp_dir))
    report = target / "实验报告.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": str(target), "report": str(report)}
