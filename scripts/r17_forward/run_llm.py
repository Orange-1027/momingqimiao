"""R17 forward arm Q27: 27B autonomous training on the real gateway.

Each round is one *batch* of at most two logical calls (the Lead's production
decision path): one analysis call through the production
``training_strategy.recommend_training`` and, only when it decides TRAIN, one
selection call that reuses the production selection prompt/parser.  The batch
self-check runs between rounds; the ledger is appended before the next call.

Budget: the Lead set <=20 logical calls for this workstream.  The planned
coverage is 3 rounds/task (18 calls); a WAIT round costs one call and the
remaining budget is reported, never silently spent on extra rounds.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import (EVIDENCE, FORWARD, MAX_LOGICAL_CALLS, MODEL_27B, PRESETS,
                    REPO, Timer, checkpoint_sha256, ensure_dirs, now_local,
                    peak_rss_snapshot, read_json, remaining_calls, rss_bytes,
                    sha256_text, used_calls, validation_path, write_json)
from events import (build_executor, event_ceiling, release_event, stream_specs,
                    validation_projection)
from gates import bounded_gate, production_gate, public_evidence
from train import fit_rows, train_candidate
from run_forward import CANDIDATE_BUDGET, arm_from_checkpoint, primary, score_record
import llm_forward as llm

ARM = "Q27"
PRIMARY_METRIC = {"A": "macro_f1_fixed6", "B": "rmse", "C": "rmse"}


def used_past_row(round_record: dict) -> dict:
    analysis = round_record.get("analysis_decision") or {}
    receipt = analysis.get("receipt") or {}
    return {
        "round": round_record["round"],
        "training_action": round_record.get("action") or "WAIT",
        "public_parent": round_record.get("parent_public_metrics"),
        "public_candidate": round_record.get("candidate_public_metrics"),
        "guard_passed": bool((round_record.get("gate") or {}).get("passed")),
        "promoted": bool(round_record.get("promoted")),
        "analysis_output_tokens": receipt.get("output_tokens"),
        "analysis_max_tokens": receipt.get("max_output_tokens_requested"),
        "analysis_finish_reason": receipt.get("finish_reason"),
    }


def selection_evidence(*, task: str, index: int, prior_rounds: list, parent_public: dict,
                       candidate_public: dict, gate: dict, training_steps: dict) -> dict:
    """The bounded evidence block the production selection call is given."""
    evidence = {
        "dataset": task,
        "round": index,
        "primary_metric": PRIMARY_METRIC[task],
        "history_records_read": len(prior_rounds),
        "recent_round_outcomes": [used_past_row(row) for row in prior_rounds[-3:]],
        "local_public_parent": parent_public,
        "local_public_candidate": candidate_public,
        "host_public_candidate": None,
        "host_public_candidate_note": "local replay: no host summary is fabricated",
        "deterministic_guard_passed": bool(gate.get("passed")),
        "candidate_guard_reason": gate.get("decision_reason"),
        "candidate_guard_reason_raw": gate.get("decision_reason"),
        "inheritance_status": "NOT_APPLICABLE_LOCAL_REPLAY",
        "inheritance_blocked": False,
        "training_steps": training_steps,
        "projection": gate.get("projection"),
        "rollback": {"eligible": False,
                     "reason": "no_verified_predecessor_local_replay"},
        "history": {"mode": "local_replay", "enabled": False, "applied": False,
                    "reason": "no host history state in the local forward replay"},
    }
    key = "gas_key_class_risk" if task == "A" else "regression_layer_risk"
    evidence[key] = gate
    return evidence


def run(args) -> dict:
    task = args.task
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run:
        llm.assert_live_enabled()
    root = Path(args.out) if getattr(args, "out", None) else FORWARD / "runs" / task / ARM

    def budget_left() -> int:
        return 10 ** 6 if dry_run else remaining_calls()

    root.mkdir(parents=True, exist_ok=True)
    ensure_dirs()
    started = time.monotonic()
    cpu_started = time.process_time()
    rss_start = rss_bytes()
    executor = build_executor(task, root / "work")
    specs = stream_specs(executor, task)
    target_rounds = min(int(args.rounds), len(specs))
    preset = PRESETS[task]
    projection = validation_projection(task)
    initial = executor.initial
    active = initial
    previous_snapshot = None
    rounds = []
    released = []
    tokens = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
              "failures": 0, "truncations": 0, "invalid_receipts": 0,
              "analysis_calls": 0, "selection_calls": 0}
    stop = "TARGET_ROUNDS"
    readiness = (llm.StubProvider().readiness() if dry_run
                 else llm.build_provider(max_tokens=512, max_calls=1).readiness())
    write_json(root / "protocol.json", {
        "schema": "r17.forward.q27/1.0", "task": task, "arm": ARM,
        "started_at": now_local(), "initial_parent": initial.record(),
        "event_stream": {"n_events": len(specs), "ceiling": event_ceiling(task),
                         "event_ids": [spec["event_id"] for spec in specs]},
        "planned_rounds": target_rounds, "preset": preset,
        "candidate_budget": CANDIDATE_BUDGET[task],
        "models": [MODEL_27B], "model_4b": "NOT_RUN (qwen measured 0/3 legal replies)",
        "gateway_readiness": {key: readiness.get(key) for key in
                              ("ready", "live_enabled", "interpreter_present", "model_id")},
        "validation_projection": projection,
        "budget_limit": MAX_LOGICAL_CALLS,
        "batch_size_limit": llm.MAX_BATCH_CALLS,
        "production_analysis": "training_strategy.recommend_training",
        "production_selection": "contest_submission.py:950-956 prompt + receipt_diagnostic",
        "production_gate": "trial2_policy.gas_risk" if task == "A"
                           else "trial2_policy.regression_risk",
    })
    if not readiness.get("ready"):
        raise SystemExit(f"gateway not ready: {readiness}")

    for index, spec in enumerate(specs, 1):
        if index > target_rounds:
            break
        if budget_left() < 1:
            stop = "BUDGET"
            break
        batch = (f"dryrun-q27-{task}-r{index:02d}" if dry_run
                 else f"fwd-q27-{task}-r{index:02d}")
        round_dir = root / f"round-{index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_timer = Timer()
        phase = Timer()
        incoming = active
        static_parent = initial if initial.sha256 != incoming.sha256 else None
        event, pred, static_pred = release_event(executor, incoming, round_dir, spec,
                                                 static_parent)
        predict_resource = phase.stop()
        current = executor.score(pred, event)
        static_metrics = current if static_pred is pred else executor.score(static_pred, event)
        event["domain"] = executor.domain(spec)
        diagnosis = {**executor.diagnose(event, current), "domain": event["domain"],
                     "static": round(primary(executor, static_metrics), 4)}
        history_row = {"sequence": index, "prior_outcomes": [used_past_row(row) for row in rounds],
                       "available_releases": [row["event_id"] for row in released],
                       "released_current": event["event_id"],
                       "current_fit_allowed": False, "parent": incoming.record()}
        write_json(round_dir / "read-history.json", history_row)
        write_json(round_dir / "diagnosis.json", {
            "values": diagnosis, "current_score": score_record(executor, current),
            "static_score": score_record(executor, static_metrics),
            "fit_available": True, "domain_previously_fitted": bool(released)})
        recent_outcomes = [used_past_row(row) for row in rounds[-3:]]
        rnd = llm.ForwardRound(task=task, round_index=index,
                               parent_checkpoint=Path(incoming.artifact_path),
                               arm=ARM, batch=batch,
                               train_path=validation_path(task), dry_run=dry_run)
        # Production-contract check: the evidence the model will see must be the
        # deterministic production evidence recomputed here (no hidden input).
        pre_evidence = public_evidence(task, Path(incoming.artifact_path), index,
                                       previous_snapshot, recent_outcomes)
        decision = None
        try:
            decision, snapshot, seed, analysis_latency = llm.analysis_call(
                rnd, Path(incoming.artifact_path), previous_snapshot, recent_outcomes)
        except llm.LiveCallError as error:
            record = error.record
            tokens["failures"] += 1
            write_json(round_dir / "call-failure.json", record)
            outcome = {"round": index, "event_id": event["event_id"],
                       "domain": event["domain"], "status": "ANALYSIS_CALL_FAILED",
                       "error_code": error.code, "analysis_calls": 1,
                       "event_metric": primary(executor, current),
                       "static_metric": primary(executor, static_metrics),
                       "resource": round_timer.stop()}
            write_json(round_dir / "round.json", outcome)
            rounds.append(outcome)
            llm.batch_self_check(batch=batch, task=task, arm=ARM, expected_calls=1,
                                 records=[record], usage=record.get("usage") or {},
                                 dry_run=dry_run)
            stop = "ANALYSIS_CALL_FAILED"
            break
        evidence_seen = decision.get("evidence") or {}
        evidence_contract_ok = (evidence_seen == pre_evidence["evidence"])
        analysis_record = rnd.records[0]
        tokens["analysis_calls"] += 1
        tokens["calls"] += 1
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            tokens[key] += int((analysis_record.get("usage") or {}).get(key) or 0)
        if analysis_record.get("finish_reason") == "length":
            tokens["truncations"] += 1
        receipt = decision.get("receipt") or {}
        if receipt.get("parse_error"):
            tokens["invalid_receipts"] += 1
        analysis_decision = {
            "action": decision.get("action"),
            "drift_type": decision.get("drift_type"),
            "evidence_ids": decision.get("evidence_ids"),
            "comparisons": decision.get("comparisons"),
            "origin": decision.get("origin"),
            "reason": decision.get("reason"),
            "allowed_drift_types": pre_evidence["allowed_drift_types"],
            "token_budget": decision.get("token_budget"),
            "evidence_contract_ok": evidence_contract_ok,
            "receipt": {key: receipt.get(key) for key in (
                "model_call_id", "receipt_status", "parse_error", "finish_reason",
                "output_tokens", "output_at_limit", "max_output_tokens_requested",
                "visible_output_sha256", "visible_output_preview")},
            "call_seq": analysis_record["call_seq"],
            "latency_ms": analysis_record.get("latency_ms"),
            "analysis_latency_seconds": analysis_latency,
            "usage": analysis_record.get("usage"),
        }
        evidence = evidence_seen
        analysis_decision["evidence_keys"] = sorted(evidence) if isinstance(evidence, dict) else []
        analysis_decision["evidence_sha256"] = pre_evidence["evidence_sha256"]
        write_json(round_dir / "analysis-decision.json", analysis_decision)
        write_json(round_dir / "analysis-evidence.json", {
            "evidence": evidence,
            "evidence_keys": sorted(evidence) if isinstance(evidence, dict) else [],
            "previous_snapshot_provided": previous_snapshot is not None,
            "analysis_receipt_record": analysis_record})
        action = decision.get("action")
        candidate = None
        gate = None
        selection = None
        training_outcome = "NOT_TRAINED"
        candidate_public = None
        parent_public = (pre_evidence["evidence"].get("support") or {}).get(
            "current_parent_metrics")
        if action == "TRAIN":
            if trainings_used(rounds) >= CANDIDATE_BUDGET[task]:
                action = "WAIT"
                analysis_decision["downgrade_reason"] = "CANDIDATE_BUDGET"
            elif budget_left() < 1:
                action = "WAIT"
                analysis_decision["downgrade_reason"] = "BUDGET_FOR_SELECTION_CALL"
            else:
                fit = fit_rows(task, executor, released)
                candidate = train_candidate(
                    task, Path(incoming.artifact_path), fit, round_dir / "training",
                    preset, recipe=False,
                    stage_id=f"r17-fwd-{task}-{ARM}-r{index:02d}")
                candidate_arm = arm_from_checkpoint(Path(candidate["checkpoint_path"]),
                                                    f"{ARM}-r{index:02d}")
                phase = Timer()
                new = executor.score(executor.predict(candidate_arm, event,
                                                      round_dir / "candidate"), event)
                candidate["prediction_resource"] = phase.stop()
                gate = production_gate(task, Path(incoming.artifact_path),
                                       Path(candidate["checkpoint_path"]), index,
                                       round_dir / "training" / "fit.jsonl")
                candidate["event_metrics"] = score_record(executor, new)
                candidate["event_primary"] = primary(executor, new)
                candidate["artifact_id"] = candidate_arm.arm_id
                write_json(round_dir / "training.json", candidate)
                write_json(round_dir / "gate.json", gate)
                candidate_public = candidate["training"]["validation_after"]
                selection_evidence_block = selection_evidence(
                    task=task, index=index, prior_rounds=rounds,
                    parent_public=parent_public, candidate_public=candidate_public,
                    gate=gate, training_steps={
                        "epochs": candidate["training"]["epochs"],
                        "learning_rate": candidate["training"]["learning_rate"],
                        "initial_steps": candidate["training"]["initial_steps"],
                        "final_steps": candidate["training"]["final_steps"]})
                options_text = ['{"action":"KEEP"}']
                if gate["passed"]:
                    options_text.append('{"action":"PROMOTE"}')
                write_json(round_dir / "selection-evidence.json", {
                    "evidence": selection_evidence_block,
                    "options": options_text})
                try:
                    selection = llm.selection_call(
                        rnd, selection_evidence_block, options_text,
                        [used_past_row(row) for row in rounds[-3:]], task)
                except llm.LiveCallError as error:
                    tokens["failures"] += 1
                    write_json(round_dir / "call-failure.json", error.record)
                    selection = {"action": None, "parse_error": error.code,
                                 "receipt_status": "CALL_FAILED"}
                tokens["selection_calls"] += 1
                tokens["calls"] += 1
                selection_record = rnd.records[-1]
                for key in ("input_tokens", "output_tokens", "total_tokens"):
                    tokens[key] += int((selection_record.get("usage") or {}).get(key) or 0)
                if selection_record.get("finish_reason") == "length":
                    tokens["truncations"] += 1
                if selection.get("parse_error"):
                    tokens["invalid_receipts"] += 1
                selection["call_seq"] = selection_record["call_seq"]
                selection["usage"] = selection_record.get("usage")
                selection["latency_ms"] = selection_record.get("latency_ms")
                chosen = selection.get("action")
                if chosen == "PROMOTE" and gate["passed"]:
                    decision_action = "PROMOTE"
                    promotion_source = "model+guard"
                    active, prior = candidate_arm, incoming
                elif chosen == "PROMOTE":
                    decision_action = "KEEP"
                    promotion_source = "guard_rejected_model_promote"
                elif chosen == "KEEP":
                    decision_action = "KEEP"
                    promotion_source = "model_keep"
                elif chosen == "ROLLBACK":
                    decision_action = "KEEP"
                    promotion_source = "rollback_not_eligible_local_replay"
                else:
                    decision_action = "KEEP"
                    promotion_source = "invalid_model_reply"
                selection["promotion_source"] = promotion_source
                selection["decision"] = decision_action
                write_json(round_dir / "selection.json", selection)
                training_outcome = "PROMOTED" if decision_action == "PROMOTE" else "REJECT"
                if decision_action == "PROMOTE":
                    if isinstance(snapshot, dict):
                        snapshot = dict(snapshot)
                        snapshot.update(
                            selected_checkpoint_sha256=candidate["checkpoint_sha256"],
                            selected_metrics=candidate_public)
        effective = active if active is not incoming else incoming
        previous_snapshot = snapshot if isinstance(snapshot, dict) else previous_snapshot
        outcome = {
            "round": index, "event_id": event["event_id"], "domain": event["domain"],
            "parent_sha256": incoming.sha256,
            "parent_steps": (incoming.meta or {}).get("steps"),
            "visible_data": {"event_id": event["event_id"],
                             "n_rows": len(event["sample_ids"]),
                             "fit_rows": len(fit_rows(task, executor, released)),
                             "validation_projection": projection},
            "action": action, "decision": training_outcome,
            "authority": "Q27:PRODUCTION_ANALYSIS+PRODUCTION_SELECTION",
            "analysis_decision": analysis_decision,
            "analysis_evidence_keys": analysis_decision["evidence_keys"],
            "analysis_evidence_sha256": analysis_decision["evidence_sha256"],
            "parent_public_metrics": parent_public,
            "candidate_public_metrics": candidate_public,
            "trained": candidate is not None,
            "training": (candidate or {}).get("training"),
            "preset": (candidate or {}).get("preset"),
            "candidate_sha256": (candidate or {}).get("checkpoint_sha256"),
            "candidate_metrics": (candidate or {}).get("event_metrics"),
            "gate": gate, "selection": selection,
            "promoted": training_outcome == "PROMOTED",
            "next_parent_sha256": effective.sha256,
            "event_metric": primary(executor, current),
            "event_metrics": score_record(executor, current),
            "static_metric": primary(executor, static_metrics),
            "static_metrics": score_record(executor, static_metrics),
            "usage": {"calls": len(rnd.records),
                      "input_tokens": sum(int((row.get("usage") or {}).get("input_tokens") or 0)
                                          for row in rnd.records),
                      "output_tokens": sum(int((row.get("usage") or {}).get("output_tokens") or 0)
                                           for row in rnd.records),
                      "total_tokens": sum(int((row.get("usage") or {}).get("total_tokens") or 0)
                                          for row in rnd.records)},
            "resource": round_timer.stop(),
            "predict_resource": predict_resource,
            "window_started_at": now_local(),
        }
        batch_check = llm.batch_self_check(
            batch=batch, task=task, arm=ARM, expected_calls=len(rnd.records),
            records=rnd.records, usage=outcome["usage"], dry_run=dry_run)
        outcome["batch_self_check"] = {"passed": batch_check["passed"],
                                       "path": str(llm.BATCH_CHECKS / f"{batch}.json")}
        write_json(round_dir / "round.json", outcome)
        rounds.append(outcome)
        released.append({**event, "labels": list(event["labels"])})
        print(f"Q27/{task} round {index:02d} {event['event_id']}: "
              f"analysis={decision.get('action')} drift={decision.get('drift_type')} "
              f"origin={decision.get('origin')} "
              f"selection={(selection or {}).get('action')} "
              f"decision={training_outcome} metric={primary(executor, current):.4f} "
              f"calls={len(rnd.records)}", flush=True)
        if budget_left() < 1:
            stop = "BUDGET"
            break
    result = {
        "schema": "r17.forward.q27-result/1.0",
        "task": task, "arm": ARM, "status": "COMPLETE", "stop": stop,
        "planned_rounds": target_rounds, "rounds_run": len(rounds),
        "not_run_rounds": [row["event_id"] for row in
                          (specs[len(rounds):] if len(rounds) < len(specs) else [])],
        "events": len(rounds), "event_ceiling": event_ceiling(task),
        "initial_parent": initial.record(), "final_parent": active.record(),
        "trainings": trainings_used(rounds),
        "promotions": sum(1 for row in rounds if row.get("promoted")),
        "tokens": tokens, "budget": {"limit": MAX_LOGICAL_CALLS,
                                     "used": 0 if dry_run else used_calls(),
                                     "remaining": (None if dry_run
                                                   else remaining_calls())},
        "dry_run": dry_run,
        "preset": preset,
        "rounds": rounds,
        "resources": {"wall_seconds": round(time.monotonic() - started, 3),
                      "cpu_seconds": round(time.process_time() - cpu_started, 3),
                      "rss_start_bytes": rss_start, "peak": peak_rss_snapshot()},
        "finished_at": now_local(),
    }
    write_json(root / "result.json", result)
    print(f"Q27/{task}: {len(rounds)} rounds, {tokens['calls']} calls, "
          f"{result['trainings']} trainings, {result['promotions']} promotions, "
          f"remaining budget {None if dry_run else remaining_calls()}", flush=True)
    return result


def trainings_used(rounds: list) -> int:
    return sum(1 for row in rounds if row.get("trained"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices="ABC")
    parser.add_argument("--rounds", type=int, default=3,
                        help="planned rounds per task (default 3 = 6 calls)")
    parser.add_argument("--live", action="store_true",
                        help="required acknowledgement; live is also gated by env")
    parser.add_argument("--dry-run", action="store_true",
                        help="offline reproduction self-test; no gateway, no ledger writes")
    parser.add_argument("--out", default=None,
                        help="override output root (self-test only)")
    args = parser.parse_args(argv)
    if not args.live and not args.dry_run:
        raise SystemExit("Q27 makes real gateway calls; pass --live (or --dry-run)")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
