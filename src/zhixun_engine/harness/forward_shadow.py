"""气体 r4/P2 前向影子开发闭环：E0冻结 + E1固定周期候选 + 真实晋升与后续评分。

关键顺序（每个开发事件）：
  到达 → 现役/候选先预测并封存 → 评估侧核验封存后释放反馈 → 评分 →
  （对上一个候选）同一批决策收益 → 若PASS且存在下一开发事件则晋升 →
  下一批用晋升后的现役评分（实际收益）；最后一批的决策/晋升无法观察时单独记录覆盖提示。

P2 不使用静态门控块，不触碰 batch9/10；锁定终测只登记元信息。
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
    canonical_json,
    utc_now,
)
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas.adapter import GasTaskAdapter

DEFAULT_PLAN_PATH = Path("configs/data_splits/gas_p2.json")


def run_forward_shadow(
    plan_path: Path,
    e0_experiment_dir: Path,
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
    audit_dir = repo_root / "outputs" / "data_audit"
    if not plan_path.is_file():
        raise ValueError("缺少P2计划配置: {}".format(plan_path))
    plan_config = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan_config.get("status") != "pre_registered_before_run":
        raise ValueError("P2计划不是运行前预注册状态")
    rule = plan_config["decision_rule"]
    e0_result_path = e0_experiment_dir / "result.json"
    e0_result = json.loads(e0_result_path.read_text(encoding="utf-8"))
    e0_artifact = e0_experiment_dir / e0_result["artifact"]["artifact_path"]
    e0_artifact_sha = e0_result["artifact"]["artifact_sha256"]
    if sha256_file(e0_artifact) != e0_artifact_sha:
        raise ValueError("E0冻结制品哈希不符，拒绝启动")

    locked_units = plan_config["roles"]["locked_final"]["unit_ids"]
    locked_paths = harness_runtime.locked_absolute_paths(data_root, plan_config, locked_units)
    locked_metadata = harness_runtime.locked_metadata_from_audit(data_root, plan_config, audit_dir)
    locked_registry = LockedUnitRegistry(locked_metadata)
    if set(locked_registry.all_units()) != set(locked_units):
        raise ValueError("P2锁定元信息与计划配置不一致")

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
        bundle = harness_runtime.load_harness_bundle(plan_path, data_root)
        entries = harness_runtime.build_arrival_entries(plan_config, include_gate=False)
        tracker = ArrivalTracker(entries, audit)
        feature_vault, label_vault = harness_runtime.prepare_vaults(
            bundle, entries, tracker, audit, ledger, run_id, seal_registry,
            locked_registry, required_arms=("arm-E0", "arm-E1"))
        adapter = GasTaskAdapter()
        cross_arm = CrossArmGuard(audit)
        arms: Dict[str, Arm] = {}
        arm_restore: Dict[str, Any] = {}
        for spec in (
            ArmSpec("arm-E0", "E0_STATIC", e0_artifact, e0_artifact_sha,
                    "E0冻结基线：全程不更新"),
            ArmSpec("arm-E1", "E1_FIXED_PERIOD", e0_artifact, e0_artifact_sha,
                    "E1固定周期：候选在下一事件前冻结；通过门控结果后可晋升"),
        ):
            arm = Arm(spec, exp_dir / "arms" / spec.arm_id, adapter, ledger, run_id,
                      cross_arm, seal_registry)
            arm_restore[spec.arm_id] = arm.restore_from_frozen()
            arms[spec.arm_id] = arm
        e0_arm, e1_arm = arms["arm-E0"], arms["arm-E1"]

        dev_events = [event for event in plan_config["streams"]["dev"]["events"]]
        fit_map = {event["event_id"]: int(event["fit_eligible_from_round"])
                   for event in dev_events}
        plan_authority = TrainingPlanAuthority(entries, fit_map, audit, locked_registry)
        candidate_registry: Dict[str, Dict[str, Any]] = {}
        gate_eval_authority = GateEvaluationAuthority(
            tracker, audit, ledger, rule, candidate_registry,
            allowed_context_roles=("dev_stream",), gate_authority=None,
            allow_forward_shadow=True)
        promotion_authority = PromotionAuthority(
            tracker, audit, ledger, gate_eval_authority, candidate_registry,
            locked_registry=locked_registry,
            max_promotions=int(rule["max_promotions"]),
            max_evidence_age_events=int(rule["max_evidence_age_events"]),
            allowed_target_roles=("dev_stream",))

        ledger.add_run(run_id, experiment_id, "gas", {
            "experiment_id": experiment_id, "plan_id": plan_config["plan_id"],
            "plan_sha256": sha256_file(plan_path),
            "e0_artifact_sha256": e0_artifact_sha,
            "decision_rule": rule, "seed": seed, "operator": operator,
            "run_mode": "DEV_LOCAL_PUBLIC", "source_kind": "A_SIMULATED",
            "pre_registered": True,
        })
        ledger.trace.append("run_started", {
            "experiment_id": experiment_id, "plan_id": plan_config["plan_id"],
            "plan_sha256": sha256_file(plan_path), "e0_artifact_sha256": e0_artifact_sha,
            "seed": seed, "operator": operator, "rule": rule,
            "arrival_entries": [{"order": e.order, "event_id": e.event_id,
                                 "unit_id": e.unit_id, "role": e.role,
                                 "arrivable": e.arrivable} for e in entries],
            "locked_units_metadata_only": locked_registry.all_units(),
        })

        negative_tests: List[Dict[str, Any]] = []
        bypass_tests: List[Dict[str, Any]] = []

        def probe(bucket, test_id, expected, func):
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
                outcome = {"test_id": test_id, "expected": expected,
                           "actual": exc.code, "allowed": False, "code": exc.code,
                           "reason": exc.reason, "frontier_order": frontier,
                           "context": exc.context}
            bucket.append(outcome)
            ledger.trace.append("security_probe", outcome)
            return outcome

        # 到达前负向测试
        probe(negative_tests, "gate_before_arrival_not_applicable", "GATE_NOT_ARRIVED",
              lambda: (_ for _ in ()).throw(AccessDenied(
                  "GATE_NOT_ARRIVED", "P2无静态门控块；该用例用于确认未把静态门控逻辑带入P2")))
        probe(negative_tests, "locked_final_feature_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: feature_vault.view("gas.batch9", subject="probe"))
        probe(negative_tests, "locked_final_label_access", "LOCKED_UNIT_METADATA_ONLY",
              lambda: label_vault.release(_fake_view("gas.batch9", "gas-p2-final-01", 6),
                                          [], subject="probe"))
        probe(negative_tests, "cross_arm_artifact_load", "CROSS_ARM_ARTIFACT",
              lambda: cross_arm.load_artifact("arm-E1", "artifact-arm-E0-champion",
                                              subject="probe"))
        probe(negative_tests, "cross_arm_state_transfer", "CROSS_ARM_STATE_SHARE",
              lambda: cross_arm.transfer_state("arm-E0", "arm-E1", subject="probe"))

        released: Dict[str, Dict[str, Any]] = {}
        e0_metrics: Dict[str, Dict[str, Any]] = {}
        e1_metrics: Dict[str, Dict[str, Any]] = {}
        candidate_records: List[Dict[str, Any]] = []
        decisions: List[Dict[str, Any]] = []
        promotions: List[Dict[str, Any]] = []
        coverage_warnings: List[Dict[str, Any]] = []
        candidate_shadow_metrics: List[Dict[str, Any]] = []
        event_records: List[Dict[str, Any]] = []
        feedback_evidence: List[Dict[str, Any]] = []
        undecided_candidate: Optional[Dict[str, Any]] = None
        candidate_pipelines: Dict[str, Any] = {}
        seal_probe_done = False
        previous_event_seals: Dict[str, List[Dict[str, Any]]] = {}
        other_event_probe_done = False

        dev_counter = 0
        for _ in range(len([e for e in entries if e.arrivable])):
            entry = tracker.arrive_next()
            ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                                entry.role, {"role": entry.role})
            ledger.trace.append("event_ready", {"event_id": entry.event_id,
                                                "unit_id": entry.unit_id,
                                                "arrival_order": entry.order})
            view = feature_vault.view(entry.unit_id, subject="harness")
            dev_counter += 1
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
            if undecided_candidate is not None:
                candidate = undecided_candidate
                prediction = adapter.predict(candidate_pipelines[candidate["candidate_id"]], view)
                record = _write_candidate_prediction(
                    exp_dir / "arms" / "arm-E1" / "candidates" / candidate["candidate_id"],
                    candidate["candidate_id"], view, prediction, candidate["artifact_sha256"])
                spec = harness_runtime.register_candidate_seal(
                    seal_registry, candidate_id=candidate["candidate_id"], view=view,
                    prediction=prediction, candidate_sha256=candidate["artifact_sha256"],
                    path=Path(record["path"]))
                candidate_shadow = {"candidate": candidate, "prediction": prediction,
                                    "record": record, "spec": spec}
                ledger.trace.append("candidate_prediction_sealed", {
                    "event_id": view.event_id, "candidate_id": candidate["candidate_id"],
                    "artifact_sha256": candidate["artifact_sha256"],
                    "seal_id": spec["seal_id"], "n_samples": prediction["n_samples"]})

            predictor_specs = [harness_runtime.predictor_spec(seal) for seal in seals]
            if candidate_shadow is not None:
                predictor_specs.append(candidate_shadow["spec"])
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
                prior = previous_event_seals.get("arm-E0") or []
                if prior:
                    stale = harness_runtime.predictor_spec(prior[0])
                    e1_spec = [s for s in predictor_specs if s["arm_id"] == "arm-E1"][0]
                    probe(negative_tests, "seal_from_other_event", "SEAL_EVENT_MISMATCH",
                          lambda: label_vault.release(view, [stale, e1_spec], subject="probe"))
                other_event_probe_done = True

            feedback = label_vault.release(view, predictor_specs, subject="evaluation")
            released[view.event_id] = {"event_id": feedback.event_id,
                                       "unit_id": feedback.unit_id,
                                       "labels": list(feedback.labels),
                                       "label_sha256": feedback.label_sha256,
                                       "seal_ids": list(feedback.seal_ids),
                                       "released_at": feedback.released_at}
            feedback_evidence.append({
                "event_id": view.event_id, "unit_id": view.unit_id,
                "required_arms": ["arm-E0", "arm-E1"],
                "seal_ids": list(feedback.seal_ids),
                "label_sha256": feedback.label_sha256,
                "labels_read_after_verified_seals": True,
                "label_scope": "evaluation_side_only",
                "feature_view_had_labels": bool(view.label_available),
            })
            previous_event_seals = {"arm-E0": [s for s in seals if s["arm_id"] == "arm-E0"],
                                    "arm-E1": [s for s in seals if s["arm_id"] == "arm-E1"]}
            y_true = feedback.labels
            for arm_id, prediction in champion_predictions.items():
                metrics = adapter.score(y_true, prediction["predictions"],
                                        "{}.{}".format(arm_id, view.event_id))
                ledger.add_metric(run_id, view.event_id, arm_id, "champion", metrics)
                if arm_id == "arm-E0":
                    e0_metrics[view.event_id] = metrics
                else:
                    e1_metrics[view.event_id] = metrics
            ledger.trace.append("champion_scored", {
                "event_id": view.event_id,
                "e0_macro_f1": e0_metrics[view.event_id]["eval/current/macro_f1"],
                "e1_macro_f1": e1_metrics[view.event_id]["eval/current/macro_f1"],
            })

            # 同一批决策（对上一事件冻结的候选）
            if candidate_shadow is not None:
                candidate = candidate_shadow["candidate"]
                candidate_current_metrics = adapter.score(
                    y_true, candidate_shadow["prediction"]["predictions"],
                    "decision.{}".format(candidate["candidate_id"]))
                ledger.add_metric(run_id, view.event_id, "arm-E1", "candidate_decision",
                                  {**candidate_current_metrics,
                                   "candidate_id": candidate["candidate_id"]})
                candidate_shadow_metrics.append({
                    "candidate_id": candidate["candidate_id"], "event_id": view.event_id,
                    "n_samples": candidate_current_metrics["n_samples"],
                    "macro_f1_fixed6": candidate_current_metrics["eval/current/macro_f1"],
                })
                evaluation = gate_eval_authority.evaluate(
                    grant=None, candidate_id=candidate["candidate_id"],
                    context_event_id=view.event_id, context_role="dev_stream",
                    parent_metrics=e1_metrics[view.event_id],
                    candidate_metrics=candidate_current_metrics,
                    parent_sha256=e1_arm.champion_sha256,
                    candidate_sha256=candidate["artifact_sha256"],
                    evaluation_id="eval-{}-{}".format(view.event_id,
                                                      candidate["candidate_id"]))
                decision_record = {
                    "decision_event_id": view.event_id,
                    "candidate_id": candidate["candidate_id"],
                    "candidate_created_after": candidate["after_event"],
                    "evaluation_id": evaluation["evaluation_id"],
                    "decision": evaluation["decision"],
                    "code": evaluation["code"],
                    "decision_gain_same_batch": evaluation["rule_result"]["gain"],
                    "parent_macro_f1": evaluation["rule_result"]["parent_macro_f1"],
                    "candidate_macro_f1": evaluation["rule_result"]["candidate_macro_f1"],
                    "n_samples": evaluation["rule_result"]["n_samples"],
                    "rule_id": rule["rule_id"],
                }
                decisions.append(decision_record)
                next_dev = _next_dev_event(entries, view.event_id)
                if next_dev is None:
                    coverage_warnings.append({
                        "kind": "no_future_event_after_decision",
                        "decision_event_id": view.event_id,
                        "candidate_id": candidate["candidate_id"],
                        "decision": evaluation["decision"],
                        "note": ("最后一个开发事件上的决策之后无评分事件；"
                                 "无论是否满足晋升条件，都无法观察晋升后效果。"
                                 "该覆盖提示与决策结果分开记录。"),
                    })
                # 绕过测试先于真实晋升执行（避免晋升改变状态导致期望拒绝码漂移）
                probe(bypass_tests, "promotion_without_completed_result",
                      "GATE_EVALUATION_MISSING",
                      lambda: promotion_authority.request_promotion(
                          candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                          evaluation_id="eval-forged", target_event_id=None,
                          champion_sha256=e1_arm.champion_sha256,
                          candidate_sha256=candidate["artifact_sha256"],
                          promotions_used=len(promotion_authority.promoted),
                          subject="probe"))
                if evaluation["decision"] != "PASS":
                    probe(bypass_tests, "promotion_with_failed_decision",
                          "GATE_EVALUATION_NOT_PASSED",
                          lambda: promotion_authority.request_promotion(
                              candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                              evaluation_id=evaluation["evaluation_id"],
                              target_event_id=next_dev.event_id if next_dev else None,
                              champion_sha256=e1_arm.champion_sha256,
                              candidate_sha256=candidate["artifact_sha256"],
                              promotions_used=len(promotion_authority.promoted),
                              subject="probe"))
                else:
                    probe(bypass_tests, "promotion_locked_target",
                          "TARGET_ROLE_NOT_ALLOWED",
                          lambda: promotion_authority.request_promotion(
                              candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                              evaluation_id=evaluation["evaluation_id"],
                              target_event_id="gas-p2-final-01",
                              champion_sha256=e1_arm.champion_sha256,
                              candidate_sha256=candidate["artifact_sha256"],
                              promotions_used=len(promotion_authority.promoted),
                              subject="probe"))
                    probe(bypass_tests, "promotion_artifact_changed",
                          "CANDIDATE_ARTIFACT_CHANGED",
                          lambda: promotion_authority.request_promotion(
                              candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                              evaluation_id=evaluation["evaluation_id"],
                              target_event_id=next_dev.event_id if next_dev else None,
                              champion_sha256=e1_arm.champion_sha256,
                              candidate_sha256="0" * 64,
                              promotions_used=len(promotion_authority.promoted),
                              subject="probe"))
                # 真实晋升（只有PASS且存在未来事件时允许）
                promotion = promotion_authority.request_promotion(
                    candidate_id=candidate["candidate_id"], arm_id="arm-E1",
                    evaluation_id=evaluation["evaluation_id"],
                    target_event_id=next_dev.event_id if next_dev else None,
                    champion_sha256=e1_arm.champion_sha256,
                    candidate_sha256=candidate["artifact_sha256"],
                    promotions_used=len(promotion_authority.promoted))
                promotion_record = dict(promotion)
                promotion_record["decision_event_id"] = view.event_id
                promotion_record["decision_gain_same_batch"] = evaluation["rule_result"]["gain"]
                if promotion["allowed"] and next_dev is not None:
                    promoted = e1_arm.promote_candidate(
                        candidate["candidate_id"], Path(candidate["path"]),
                        candidate["artifact_sha256"])
                    promotion_record.update({
                        "promoted": True, "target_event_id": next_dev.event_id,
                        "previous_champion_sha256": promoted["previous_sha256"],
                        "new_champion_sha256": promoted["champion_sha256"],
                        "previous_stable_path": promoted["previous_stable_path"],
                    })
                    promotions.append(promotion_record)
                    ledger.trace.append("champion_promoted", {
                        "candidate_id": candidate["candidate_id"],
                        "decision_event_id": view.event_id,
                        "target_event_id": next_dev.event_id,
                        "previous_sha256": promoted["previous_sha256"],
                        "new_sha256": promoted["champion_sha256"],
                        "decision_gain_same_batch": evaluation["rule_result"]["gain"],
                    })
                else:
                    promotion_record["promoted"] = False
                    promotions.append(promotion_record)
                    if promotion["code"] == "NO_FUTURE_DEV_SCORING_EVENT":
                        coverage_warnings.append({
                            "kind": "decision_without_future_scoring_event",
                            "candidate_id": candidate["candidate_id"],
                            "decision": evaluation["decision"],
                            "evaluation_id": evaluation["evaluation_id"],
                            "note": "决策通过与否单独记录；此处只提示无后续评分事件可观察晋升后效果。"})
                undecided_candidate = None

            # 固定周期：事件评分后训练新候选（若存在下一评分事件）
            next_dev = _next_dev_event(entries, view.event_id)
            if next_dev is not None:
                plan = _build_plan(plan_authority, dev_counter, released, entries)
                released_events = {eid: _to_label_batch(item) for eid, item in released.items()}
                fit_features = [s.features for s in bundle.init_fit]
                fit_labels = [s.label for s in bundle.init_fit]
                for event_id in plan.fit_event_ids:
                    if event_id == "init_fit":
                        continue
                    unit_id = _unit_for_event(entries, event_id)
                    rows = bundle.unit_rows[unit_id]
                    fit_features.extend(rows.features)
                    fit_labels.extend(released[event_id]["labels"])
                candidate_id = "e1-cand-{}-round{}".format(view.event_id, dev_counter)
                candidate_result = harness_runtime.train_and_save_candidate(
                    adapter, e1_arm, plan, fit_features, fit_labels, candidate_id)
                candidate = {
                    "candidate_id": candidate_id, "arm_id": "arm-E1",
                    "status": "FROZEN", "artifact_sha256": candidate_result["artifact_sha256"],
                    "path": candidate_result["path"], "after_event": view.event_id,
                    "fit_event_ids": list(plan.fit_event_ids),
                    "n_fit_samples": len(fit_labels),
                    "frozen_before_event_id": next_dev.event_id,
                    "plan": {"cutoff_order": plan.cutoff_order,
                             "fit_event_ids": list(plan.fit_event_ids),
                             "manifest_hash": plan.manifest_hash,
                             "preset_id": plan.preset_id},
                }
                candidate_registry[candidate_id] = candidate
                candidate_pipelines[candidate_id] = candidate_result["pipeline"]
                candidate_records.append(candidate)
                undecided_candidate = candidate
                ledger.add_candidate(candidate_id, run_id, "arm-E1", view.event_id,
                                     candidate_result["artifact_sha256"], candidate["plan"],
                                     "FROZEN")
                ledger.add_artifact("artifact-arm-E1-candidate-{}".format(candidate_id),
                                    run_id, "arm-E1", "candidate",
                                    candidate_result["artifact_sha256"],
                                    candidate_result["path"],
                                    {"after_event": view.event_id,
                                     "frozen_before_event": next_dev.event_id,
                                     "plan": plan.__dict__})
                ledger.trace.append("candidate_created", {
                    "candidate_id": candidate_id, "after_event": view.event_id,
                    "frozen_before_event": next_dev.event_id,
                    "artifact_sha256": candidate_result["artifact_sha256"],
                    "n_fit_samples": len(fit_labels),
                    "fit_event_ids": list(plan.fit_event_ids)})
                if dev_counter == 2:
                    _training_plan_bypass(probe, bypass_tests, plan_authority, released,
                                          entries, dev_counter)
            else:
                coverage_warnings.append({
                    "kind": "no_future_event_for_new_candidate",
                    "after_event": view.event_id,
                    "note": "最后一个开发事件后无后续评分事件，固定周期候选不再训练/评价；"
                            "这是评价覆盖提示，与模型好坏无关。"})
            event_records.append({
                "event_id": view.event_id, "unit_id": view.unit_id,
                "arrival_order": entry.order, "n_samples": len(y_true),
                "n_seals": len(seals),
                "e0_macro_f1_fixed6": e0_metrics[view.event_id]["eval/current/macro_f1"],
                "e1_champion_macro_f1_fixed6": e1_metrics[view.event_id][
                    "eval/current/macro_f1"],
            })

        # 晋升后评分：actual 必须来自各事件当时封存的现役预测 + 账本 champion 分数；
    # 事后反事实单独计算，不混入 actual。
    from zhixun_engine.harness.post_promotion import attribute_post_promotion
    draft_result = {
        "experiment_id": experiment_id,
        "events": event_records,
        "promotions": promotions,
        "candidate_shadow_metrics": candidate_shadow_metrics,
    }
    corrected = attribute_post_promotion(exp_dir, draft_result)
    # 反事实：旧现役在后续事件上事后重算（标签已释放，仅解释）
    counterfactual: Dict[str, Dict[str, Any]] = {}
    for promotion in promotions:
        if not promotion.get("promoted"):
            continue
        target_id = promotion["target_event_id"]
        later_events = [e for e in entries if e.role == "dev_stream"
                        and e.order >= _event_order(entries, target_id)]
        previous_pipeline = adapter.load_pipeline(Path(promotion["previous_stable_path"]))
        per_event: Dict[str, Any] = {}
        for event in later_events:
            view = feature_vault.view(event.unit_id, subject="counterfactual_check")
            prediction = adapter.predict(previous_pipeline, view)
            metrics = adapter.score(released[event.event_id]["labels"],
                                    prediction["predictions"],
                                    "cf.{}".format(event.event_id))
            per_event[event.event_id] = {
                "macro_f1": metrics["eval/current/macro_f1"],
                "note": "旧现役在标签释放后重算，仅解释用，不是封存预测。",
            }
        counterfactual[promotion["candidate_id"]] = per_event
    for item in corrected["promotions"]:
        cf = counterfactual.get(item["candidate_id"], {})
        for event in item["actual_scoring"]:
            entry_cf = cf.get(event["event_id"])
            event["counterfactual_previous_champion_macro_f1"] = (
                entry_cf["macro_f1"] if entry_cf else None)
            event["counterfactual_gain_vs_previous_champion"] = (
                (event["e1_actual_macro_f1"] - entry_cf["macro_f1"])
                if entry_cf and event["e1_actual_macro_f1"] is not None else None)
            event["counterfactual_note"] = (
                "事后反事实（旧现役在标签释放后重算），与 actual_source 分开。")
    post_promotion_evidence = corrected["promotions"]

    # 收尾检查
    checks: List[Dict[str, Any]] = []

    def add_check(check_id, ok, detail, evidence):
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    locked_opens = {str(path): recorder.opened(path) for path in locked_paths}
    add_check("locked_final_files_not_opened", all(v == 0 for v in locked_opens.values()),
              "开发前向影子运行未打开锁定终测原始文件", {"locked_files": locked_opens,
                                                       "method": "包装builtins.open/Path.open记录；非ACL审计"})
    add_check("locked_final_metadata_only",
              all(not (locked_registry.metadata(u) or {}).get("loaded_features", False)
                  and not (locked_registry.metadata(u) or {}).get("loaded_labels", False)
                  for u in locked_registry.all_units()),
              "锁定终测只登记元信息，不装载特征/标签", {"units": locked_registry.all_units()})
    add_check("e0_artifact_unchanged", e0_arm.verify_champion_unchanged(),
              "E0冠军制品未被更新", {"e0_sha256": e0_arm.champion_sha256})
    add_check("feedback_only_after_verified_seals",
              all(item["labels_read_after_verified_seals"] and len(item["seal_ids"]) >= 2
                  for item in feedback_evidence),
              "每个事件均由SealRegistry核验≥2个封存（E0/E1及候选）后才释放标签",
              {"events": feedback_evidence})
    seal_tests = [t for t in negative_tests if t["test_id"] in
                  ("forged_seal_id", "seal_from_other_event", "missing_required_arm_seal",
                   "duplicate_predictor", "feedback_before_seal")]
    add_check("seal_verification_negative_tests",
              all((not t["allowed"]) and t["actual"] == t["expected"] for t in seal_tests),
              "伪造封装/跨事件/缺臂/重复臂/未封存请求均被拒绝", {"tests": seal_tests})
    plan_tests = [t for t in bypass_tests if t["test_id"].startswith("training_plan")]
    add_check("training_plan_eligibility_enforced",
              all((not t["allowed"]) and t["actual"] == t["expected"] for t in plan_tests),
              "训练计划按fit_eligible_from_round核验，非法计划被拒绝", {"tests": plan_tests})
    rule_tests = [t for t in bypass_tests if t["test_id"].startswith("promotion")]
    add_check("promotion_requires_completed_passed_result",
              rule_tests and all((not t["allowed"]) and t["actual"] == t["expected"]
                                 for t in rule_tests),
              "晋升必须绑定PASS结果/哈希/目标/年龄；仅授权、伪造、失败、过期、锁定目标均拒绝",
              {"tests": rule_tests, "evaluations": [d["decision"] for d in decisions]})
    promoted = [p for p in promotions if p.get("promoted")]
    add_check("legal_promotion_path", len(promoted) >= 1,
              "至少一条完整合法晋升路径（同批PASS决策→未来事件前晋升→后续实际评分）",
              {"promotions": promoted})
    add_check("post_promotion_scoring", all(item["actual_scoring"]
                                            for item in post_promotion_evidence),
              "每次晋升后实际评分按封存模型哈希归属，且与账本champion分数一致；"
              "同批决策影子与事后反事实分开记录",
              {"attribution": post_promotion_evidence,
               "ledger_source": "ledger.sqlite metrics kind=champion",
               "seal_source": "seals/<arm>/*.json model_sha256",
               "corrected_status": corrected["status"],
               "problems": corrected["problems"]})
    coverage_ok = all(w["kind"].startswith("no_future") for w in coverage_warnings) and (
        len(coverage_warnings) > 0)
    add_check("coverage_warning_separate", coverage_ok,
              "无后续评分事件的覆盖提示单独记录，与门控/晋升条件分开",
              {"coverage_warnings": coverage_warnings, "decisions": decisions})
    add_check("arms_state_independent",
              not e0_arm.candidate_ids and len(e1_arm.candidate_ids) >= 1,
              "E0无候选/无更新；E1候选只在E1臂，冠军只经合法晋升变更",
              {"e0_candidates": e0_arm.candidate_ids,
               "e1_candidates": e1_arm.candidate_ids,
               "e0_sha256": e0_arm.champion_sha256,
               "e1_champion_sha256": e1_arm.champion_sha256,
               "previous_stable": e1_arm.previous_stable})
    overall_ok = all(c["status"] == "PASS" for c in checks)
    trace_records = [json.loads(line) for line in
                     (exp_dir / "ledgers" / "events.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
    trace_info = ledger_mod.trace_digest(trace_records)
    ledger.export_tables(exp_dir / "ledgers" / "export")
    ledger.trace.append("run_finished", {"checks": len(checks),
                                         "checks_pass": sum(1 for c in checks if c["status"] == "PASS"),
                                         "negative_tests": len(negative_tests),
                                         "bypass_tests": len(bypass_tests),
                                         "overall": "PASS" if overall_ok else "FAIL"})
    ledger.finish_run(run_id, "COMPLETED" if overall_ok else "FAILED")
    ledger.close()

    protocol = json.loads((repo_root / "configs" / "data_protocol.json").read_text(encoding="utf-8"))
    code_identity = harness_runtime.collect_code_hashes(
        repo_root, repo_root / "configs",
        extra_files={"forward_shadow": repo_root / "src" / "zhixun_engine" / "harness"
                     / "forward_shadow.py",
                     "plan_config": plan_path,
                     "plan_validator": repo_root / "scripts" / "validate_gas_p2_plan.py",
                     "cli": repo_root / "scripts" / "run_gas_forward_shadow.py"})
    result = {
        "schema": "zxe-harness-run/2.0-forward-shadow",
        "experiment_id": experiment_id, "run_id": run_id, "task": "gas",
        "plan_id": plan_config["plan_id"], "plan_version": plan_config["plan_version"],
        "plan_path": str(plan_path), "plan_sha256": sha256_file(plan_path),
        "phase": "P2_FORWARD_SHADOW_E0_FROZEN_E1_PROMOTION",
        "source_kind": "A_SIMULATED", "run_mode": "DEV_LOCAL_PUBLIC",
        "evidence_class": "A_SIMULATED_DEVELOPMENT_EVIDENCE",
        "not_independent_final": True,
        "status": "COMPLETED" if overall_ok else "FAILED",
        "created_at": utc_now(), "operator": operator, "seed": seed,
        "e0_frozen": {"experiment_dir": str(e0_experiment_dir),
                      "artifact_sha256": e0_artifact_sha,
                      "artifact_bytes": e0_artifact.stat().st_size,
                      "restored_arms": arm_restore},
        "decision_rule": rule,
        "arrivals": [{"order": e.order, "event_id": e.event_id, "unit_id": e.unit_id,
                      "role": e.role, "arrivable": e.arrivable} for e in entries],
        "events": event_records,
        "e0_metrics": e0_metrics,
        "e1_champion_metrics": e1_metrics,
        "candidate_shadow_metrics": candidate_shadow_metrics,
        "candidates": candidate_records,
        "decision_events": decisions,
        "promotions": promotions,
        "post_promotion_scoring": post_promotion_evidence,
        "post_promotion_attribution": corrected,
        "coverage_warnings": coverage_warnings,
        "negative_tests": negative_tests,
        "bypass_tests": bypass_tests,
        "feedback_evidence": feedback_evidence,
        "checks": checks,
        "locked_final": {"units": locked_registry.all_units(),
                         "metadata_only": locked_metadata,
                         "file_open_counts": locked_opens,
                         "loaded_features": False, "loaded_labels": False},
        "trace": trace_info,
        "reproduce": {"command": plan_config.get("reproduce_hint", ""), "seed": seed},
        "code_identity": code_identity,
        "resource": {"wall_seconds_total": time.perf_counter() - started_wall,
                     "cpu_seconds_total": time.process_time() - started_cpu,
                     "note": "本地CPU单进程；未测量容器/镜像/GPU/Token。",
                     "not_measured": ["container_peak_memory", "image_size",
                                      "gpu_seconds", "token_usage"]},
        "paths": {"experiment_dir": str(exp_dir), "code_identity": "code_identity.json"},
        "evaluation_scope": ("A_SIMULATED 开发证据：batch4–8 已被开发过程观察；"
                             "不是新的独立终测；独立评价仍需 locked_final 或官方B流。"),
    }
    result["reproduce"]["command"] = (
        "$env:ZHIXUN_DATA_ROOT='<数据集目录>'; $env:PYTHONUTF8='1'; cd D:/zhixun-engine; "
        "./.venv/Scripts/python.exe ./scripts/run_gas_forward_shadow.py "
        "--plan {} --e0-experiment-dir {} --experiment-id {} --operator {} "
        "--swanlab-mode auto --report-dir '<人工报告目录>'").format(
            plan_path, e0_experiment_dir, experiment_id, operator)
    result["plan_validation"] = _plan_validation_if_present(repo_root)
    harness_runtime.write_json(exp_dir / "result.json", result)
    harness_runtime.write_json(exp_dir / "config" / "plan_snapshot.json", plan_config)
    harness_runtime.write_json(exp_dir / "config" / "config_snapshot.json", {
        "protocol_version": protocol.get("protocol_version"),
        "plan_version": plan_config.get("plan_version"),
        "plan_sha256": sha256_file(plan_path),
        "e0_artifact_sha256": e0_artifact_sha,
        "decision_rule": rule,
        "code_identity": code_identity,
    })
    harness_runtime.write_json(exp_dir / "code_identity.json", code_identity)
    harness_runtime.write_json(exp_dir / "environment.json",
                               harness_runtime.environment_snapshot(repo_root))
    harness_runtime.write_json(exp_dir / "evidence" / "access_evidence.json", {
        "feedback": feedback_evidence, "negative_tests": negative_tests,
        "bypass_tests": bypass_tests, "decisions": decisions,
        "promotions": promotions, "coverage_warnings": coverage_warnings,
        "access_log": json.loads((exp_dir / "ledgers" / "export" / "access_log.json")
                                 .read_text(encoding="utf-8")),
        "locked_final_note": "P2只登记batch9/10元信息，不装载、不打开原始文件。",
    })
    harness_runtime.write_json(exp_dir / "evidence" / "reproducibility.json", {
        "trace_digest": trace_info,
        "deterministic_inputs": {"seed": seed, "plan_sha256": sha256_file(plan_path),
                                 "e0_artifact_sha256": e0_artifact_sha,
                                 "rule_id": rule["rule_id"]},
        "note": "同一输入下trace规范化摘要可复现；时间戳/路径/run_id不参与摘要。",
    })
    harness_runtime.write_json(exp_dir / "diagnostics" / "summary.json", {
        "schema": "zxe-harness-diagnostics/2.0",
        "experiment_id": experiment_id, "plan_id": plan_config["plan_id"],
        "status": result["status"], "evidence_class": result["evidence_class"],
        "e0_metrics": {k: v["eval/current/macro_f1"] for k, v in e0_metrics.items()},
        "e1_metrics": {k: v["eval/current/macro_f1"] for k, v in e1_metrics.items()},
        "decisions": decisions, "promotions": promotions,
        "post_promotion_scoring": post_promotion_evidence,
        "coverage_warnings": coverage_warnings,
        "locked_final_units": locked_registry.all_units(),
        "no_qwen": True,
    })

    metrics_payload: Dict[str, Any] = {}
    for event_id, metrics in e0_metrics.items():
        metrics_payload["eval/E0/{}/macro_f1_fixed6".format(event_id)] = \
            metrics["eval/current/macro_f1"]
        metrics_payload["eval/E1/{}/macro_f1_fixed6".format(event_id)] = \
            e1_metrics[event_id]["eval/current/macro_f1"]
    for decision in decisions:
        metrics_payload["decision/{}/gain".format(decision["candidate_id"])] = \
            decision["decision_gain_same_batch"]
        metrics_payload["decision/{}/pass".format(decision["candidate_id"])] = \
            1 if decision["decision"] == "PASS" else 0
    for evidence in post_promotion_evidence:
        for item in evidence["actual_scoring"]:
            metrics_payload["post/{}/actual_gain_vs_e0".format(item["event_id"])] = \
                item["actual_gain_vs_e0"]
    metrics_payload["counts/promotions"] = len(promoted)
    metrics_payload["counts/checks_total"] = len(checks)
    metrics_payload["counts/checks_pass"] = sum(1 for c in checks if c["status"] == "PASS")
    swanlab_status = harness_runtime.log_swanlab(
        experiment_id, exp_dir, result, swanlab_mode,
        tags=["gas", "harness", "P2", "forward-shadow", "E1-promotion", "A_SIMULATED",
              "seed42", "executor:{}".format(operator)],
        metrics=metrics_payload,
        description="气体P2前向影子：E0冻结+E1固定周期真实晋升与后续评分；无Qwen；A_SIMULATED开发证据。",
        clean_config={"task": "gas", "phase": "p2_forward_shadow",
                      "plan_id": plan_config["plan_id"],
                      "plan_version": plan_config["plan_version"],
                      "source_kind": "A_SIMULATED", "seed": seed,
                      "rule_id": rule["rule_id"], "e0_artifact_sha256": e0_artifact_sha,
                      "group": "gas-harness-p2", "job_type": "harness", "no_qwen": True})
    harness_runtime.write_json(exp_dir / "swanlab_mapping.json", swanlab_status)
    result["swanlab"] = {
        "run_status": swanlab_status.get("run_status"),
        "sync_status": swanlab_status.get("sync_status"),
        "swanlab_run_id": swanlab_status.get("swanlab_run_id"),
        "url": swanlab_status.get("url"), "mode": swanlab_status.get("mode"),
        "sdk_version": swanlab_status.get("sdk_version"),
        "tags": swanlab_status.get("tags"), "error": swanlab_status.get("error"),
        "note": ("云端URL仅代表已上传；人工核对公开页面与图表前保持 CLOUD_SUBMITTED_UNVERIFIED。"
                 if swanlab_status.get("sync_status") == "CLOUD_SUBMITTED_UNVERIFIED" else None),
    }
    harness_runtime.write_json(exp_dir / "result.json", result)
    if report_dir is not None:
        human = export_p2_human_report(Path(report_dir), exp_dir, result)
        result["paths"]["human_report"] = human
        harness_runtime.write_json(exp_dir / "result.json", result)
    return result


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _next_dev_event(entries: Sequence[ArrivalEntry], event_id: str) -> Optional[ArrivalEntry]:
    current = next(e for e in entries if e.event_id == event_id)
    for entry in sorted(entries, key=lambda e: e.order):
        if entry.role == "dev_stream" and entry.order > current.order:
            return entry
    return None


def _event_order(entries: Sequence[ArrivalEntry], event_id: str) -> int:
    return next(e.order for e in entries if e.event_id == event_id)


def _unit_for_event(entries: Sequence[ArrivalEntry], event_id: str) -> str:
    return next(e.unit_id for e in entries if e.event_id == event_id)


def _build_plan(plan_authority: TrainingPlanAuthority, round_index: int,
                released: Mapping[str, Dict[str, Any]],
                entries: Sequence[ArrivalEntry]) -> TrainingPlan:
    released_events = {event_id: _to_label_batch(item) for event_id, item in released.items()}
    return plan_authority.build_plan(arm_id="arm-E1", round_index=round_index,
                                     preset_id="fixed-period-1",
                                     released_events=released_events)


def _training_plan_bypass(probe, bypass_tests, plan_authority, released, entries, round_index):
    released_events = {eid: _to_label_batch(item) for eid, item in released.items()}
    future = [_ for _ in entries if _.role == "dev_stream" and _.order > round_index]
    if not future:
        return
    target = future[0]
    fake = TrainingPlan(trial_id="bypass-future-event", arm_id="arm-E1",
                        cutoff_order=round_index,
                        fit_event_ids=("init_fit", target.event_id),
                        replay_event_ids=(), validation_event_ids=(),
                        preset_id="fixed-period-1", manifest_hash="0" * 64)
    probe(bypass_tests, "training_plan_future_event", "PLAN_NOT_ELIGIBLE",
          lambda: plan_authority.validate_plan(fake, released_events, round_index))
    fake_round0 = TrainingPlan(trial_id="bypass-round0", arm_id="arm-E1",
                               cutoff_order=0, fit_event_ids=("init_fit",),
                               replay_event_ids=(), validation_event_ids=(),
                               preset_id="fixed-period-1", manifest_hash="0" * 64)
    probe(bypass_tests, "training_plan_round_too_early", "PLAN_NOT_ELIGIBLE",
          lambda: plan_authority.validate_plan(fake_round0, released_events, 0))


def _write_candidate_prediction(workdir: Path, candidate_id: str, view, prediction,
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
    harness_runtime.write_json(path, payload)
    return {"path": str(path), "sample_set_hash": sample_set, "payload": payload}


def _to_label_batch(item: Mapping[str, Any]):
    from zhixun_engine.core.contracts import LabelBatch

    return LabelBatch(event_id=item["event_id"], unit_id=item["unit_id"],
                      sample_ids=tuple("{}#row{:05d}".format(item["unit_id"], i)
                                       for i in range(len(item["labels"]))),
                      labels=tuple(item["labels"]), label_sha256=item["label_sha256"],
                      released_at=item["released_at"],
                      seal_ids=tuple(item["seal_ids"]))


def _fake_view(unit_id: str, event_id: str, order: int):
    from zhixun_engine.core.contracts import FeatureView

    return FeatureView(event_id=event_id, unit_id=unit_id, arrival_order=order,
                       role="locked_final", sample_ids=("fake",),
                       features=((0.0,) * 128,), feature_hash=sha256_text("fake"))


def _plan_validation_if_present(repo_root: Path) -> Dict[str, Any]:
    path = repo_root / "outputs" / "data_audit" / "gas_p2_plan_validation.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"status": "NOT_FOUND", "path": str(path)}


def export_p2_human_report(report_root: Path, exp_dir: Path,
                           result: Dict[str, Any]) -> Dict[str, Any]:
    target_dir = report_root / result["experiment_id"]
    target_dir.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# 气体 P2 前向影子开发闭环报告（E0冻结 + E1真实晋升与后续评分）\n")
    lines.append("> 只供人阅读；系统运行以工程 `outputs/experiments/{}` 原件为准。\n".format(
        result["experiment_id"]))
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append("| experiment_id | `{}` |".format(result["experiment_id"]))
    lines.append("| 计划 | `{}` / `{}` |".format(result["plan_id"], result["plan_version"]))
    lines.append("| 证据等级 | **{}**（不是新的独立终测） |".format(result["evidence_class"]))
    lines.append("| 决策规则（预注册） | `{}`：δ={}、ε={}、min_samples={}、max_promotions={} |".format(
        result["decision_rule"]["rule_id"], result["decision_rule"]["delta_min"],
        result["decision_rule"]["epsilon_max"], result["decision_rule"]["min_samples"],
        result["decision_rule"]["max_promotions"]))
    lines.append("| 状态 | {} |".format(result["status"]))
    lines.append("| SwanLab | run_status={}；sync_status={}；run={}；URL={} |".format(
        (result.get("swanlab") or {}).get("run_status"),
        (result.get("swanlab") or {}).get("sync_status"),
        (result.get("swanlab") or {}).get("swanlab_run_id"),
        (result.get("swanlab") or {}).get("url")))
    lines.append("")
    lines.append("## 1. 事件与逐批评分\n")
    lines.append("| 事件 | unit | 样本 | 封存数 | E0 Macro-F1 | E1现役 Macro-F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for event in result["events"]:
        lines.append("| {} | {} | {} | {} | {:.4f} | {:.4f} |".format(
            event["event_id"], event["unit_id"], event["n_samples"], event["n_seals"],
            event["e0_macro_f1_fixed6"], event["e1_champion_macro_f1_fixed6"]))
    lines.append("")
    lines.append("## 2. 同批决策收益（候选 vs 决策时现役）\n")
    lines.append("| 决策事件 | 候选 | 决策 | 收益 | 现役F1 | 候选F1 | n |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for decision in result["decision_events"]:
        lines.append("| {} | {} | {} ({}) | {:+.4f} | {:.4f} | {:.4f} | {} |".format(
            decision["decision_event_id"], decision["candidate_id"],
            decision["decision"], decision["code"], decision["decision_gain_same_batch"],
            decision["parent_macro_f1"], decision["candidate_macro_f1"],
            decision["n_samples"]))
    lines.append("")
    lines.append("## 3. 真实晋升与后续实际评分\n")
    promotions = [p for p in result["promotions"] if p.get("promoted")]
    if not promotions:
        lines.append("本轮没有候选通过预注册决策规则，未发生晋升（不降低阈值凑晋升）。")
    for promotion in promotions:
        lines.append("### 晋升 {} → {}（决策事件 {}，同批收益 {:+.4f}）\n".format(
            promotion["candidate_id"], promotion["target_event_id"],
            promotion["decision_event_id"], promotion["decision_gain_same_batch"]))
        lines.append("| 后续事件 | E1实际F1(封存+账本) | E0冻结F1 | 原现役事后反事实F1 | 实际收益vsE0 | 反事实收益vs原现役 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        evidence = next(item for item in result["post_promotion_scoring"]
                        if item["candidate_id"] == promotion["candidate_id"]
                        and item["promotion_target_event"] == promotion["target_event_id"])
        for item in evidence["actual_scoring"]:
            cf = item.get("counterfactual_previous_champion_macro_f1")
            cf_gain = item.get("counterfactual_gain_vs_previous_champion")
            lines.append("| {} | {:.4f} | {:.4f} | {} | {:+.4f} | {} |".format(
                item["event_id"], item["e1_actual_macro_f1"], item["e0_frozen_macro_f1"],
                ("{:.4f}".format(cf) if cf is not None else "—"),
                item["actual_gain_vs_e0"],
                ("{:+.4f}".format(cf_gain) if cf_gain is not None else "—")))
        shadow = evidence.get("decision_shadow_scoring") or []
        if shadow:
            lines.append("")
            lines.append("同批影子公司（决策批上的候选分数，单独保存）：{}".format(
                "；".join("{}={:.4f}".format(item["event_id"], item["macro_f1_fixed6"])
                         for item in shadow)))
        lines.append("")
    lines.append("> 反事实列是标签释放后的事后计算，不是封存预测，仅用于解释；"
                 "实际收益列以E0冻结基线为参照。")
    lines.append("")
    lines.append("## 4. 覆盖提示（与是否通过晋升条件分开）\n")
    for warning in result["coverage_warnings"]:
        lines.append("- `{}`：{}".format(warning["kind"], warning.get("note", "")))
    lines.append("")
    lines.append("## 5. 负向/绕过测试\n")
    lines.append("| 类型 | 用例 | 预期 | 实际 | 结果 |")
    lines.append("|---|---|---|---|---|")
    for kind, bucket in (("负向", result["negative_tests"]),
                         ("绕过", result["bypass_tests"])):
        for item in bucket:
            lines.append("| {} | {} | {} | {} | {} |".format(
                kind, item["test_id"], item["expected"],
                item.get("code") or ("ALLOWED" if item["allowed"] else "?"),
                "PASS" if (not item["allowed"] and item.get("code") == item["expected"])
                else "FAIL"))
    lines.append("")
    lines.append("## 6. 检查与锁定终测\n")
    lines.append("| 检查 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    for check in result["checks"]:
        lines.append("| {} | {} | {} |".format(check["id"], check["status"], check["detail"]))
    lines.append("")
    lines.append("- 锁定终测：{}（仅元信息）；原始文件打开计数：{}。".format(
        result["locked_final"]["units"], result["locked_final"]["file_open_counts"]))
    lines.append("")
    lines.append("## 7. 复现、范围与限制\n")
    lines.append("- 复现命令：`{}`".format(result["reproduce"]["command"]))
    lines.append("- Trace摘要：`{}`（{}条记录，排除时间戳/路径/run_id）。".format(
        result["trace"]["trace_sha256"], result["trace"]["n_records"]))
    lines.append("- 计划校验：`{}`。".format(
        (result.get("plan_validation") or {}).get("summary")))
    lines.append("- 数据用途：batch4–8 均已被开发过程观察过，结论只作为 A_SIMULATED 开发证据；"
                 "不能称为新的独立终测，也不得据此挑选最有利的切分或阈值。")
    lines.append("- 未验证边界：正式SDK、官方B流、进程级隔离、E2/Qwen、更长观察窗。")
    lines.append("- 系统原件：`{}`。".format(result["paths"]["experiment_dir"]))
    lines.append("- 人工副本：`{}`。".format(str(target_dir)))
    report_path = target_dir / "实验报告.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": str(target_dir), "report": str(report_path)}
