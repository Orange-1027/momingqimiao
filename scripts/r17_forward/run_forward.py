"""R17 complete forward evaluation over one (task, arm).

One arm = one strict sequential trajectory: for every event the parent model is
sealed and predicted, labels are released only afterwards, the arm decides
WAIT / TRAIN, a trained candidate goes through the production layered gate, and
the next round starts from the (possibly promoted) selected model.

Arms
----
S        static baseline: never trains, 0 model calls.
R        R15 strong rule + R17 frozen preset, 0 model calls.
R_legacy strong rule + pre-R17 production preset (isolates the industrial
         model-upgrade preset), 0 calls.
R_recipe strong rule with the frozen gas recipe (A only), 0 calls.
Q27      production analysis (recommend_training) + production selection call,
         27B only, real gateway, budgeted.
H        hybrid: 27B receipts where the production evidence is complex/
         TRAIN-worthy, R15 strong rule otherwise; 0 extra calls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import (EVIDENCE, FORWARD, LEGACY_PRESETS, MAX_LOGICAL_CALLS,
                    PRESETS, REPO, Timer, checkpoint_sha256, ensure_dirs,
                    now_local, peak_rss_snapshot, read_json, rss_bytes,
                    sha256_text, write_json)
from events import (build_executor, event_ceiling, release_event, stream_specs,
                    validation_projection)
from gates import bounded_gate, production_gate
from train import fit_rows, train_candidate
from baselines.model import Model
from zhixun_engine.harness.live_stream import ArmModel

CANDIDATE_BUDGET = {"A": 4, "B": 2, "C": 3}
RULE_ARMS = ("R", "R_legacy", "R_recipe")
# R15 strong_rule selects by recipe vocabulary; R17 maps that vocabulary onto the
# single frozen R17 preset so the R15 decision logic is reused verbatim.
RULE_MENU_BY_TASK = {"A": "r17_default", "B": "replay", "C": "recent"}


def arm_from_checkpoint(path: Path, artifact_id: str) -> ArmModel:
    model = Model.load(path)
    # R15 arm identities use the bare hex digest; the seal writer also embeds it
    # in a file name, so the "sha256:" prefix stays out of arm identities.
    return ArmModel(arm_id=artifact_id, artifact_path=str(path),
                    sha256=checkpoint_sha256(path).removeprefix("sha256:"),
                    digests={}, meta=dict(model.meta))


def primary(executor, metrics: dict) -> float:
    return float(executor.primary(metrics))


def score_record(executor, metrics: dict) -> dict:
    keys = ("macro_f1_fixed6", "accuracy", "rmse", "mae", "nasa_score", "n_samples")
    out = {key: metrics.get(key) for key in keys if key in metrics}
    if "classes" in metrics:
        out["classes"] = metrics["classes"]
    if "stages" in metrics:
        out["stages"] = metrics["stages"]
    if "groups" in metrics:
        out["groups"] = metrics["groups"]
    return out


def rule_decision(task: str, arm: str, executor, current: dict, diagnosis: dict,
                  outcomes: list, menu: dict, ids: list, fit_available: bool,
                  matched: bool) -> dict:
    from r15_multitask import strong_rule

    actions = ["WAIT"]
    if fit_available:
        actions.insert(0, "TRAIN")
    recent = [{"domain": row["domain"], "preset": row.get("preset"),
               "gate_passed": row.get("gate_passed", False)} for row in outcomes]
    proposal = strong_rule(task, diagnosis, recent, menu, ids=ids, actions=actions,
                           matched=matched)
    proposal = {**proposal, "authority": "STRONG_RULE", "origin": "rule",
                "preset_source": "r15_multitask.strong_rule"}
    return proposal


def run(args) -> dict:
    task, arm = args.task, args.arm
    root = (FORWARD / "runs" / task / arm) if not args.out else Path(args.out)
    if root.exists() and args.resume:
        raise SystemExit(f"resume is not supported for a partially written arm: {root}")
    root.mkdir(parents=True, exist_ok=True)
    ensure_dirs()
    started = time.monotonic()
    cpu_started = time.process_time()
    rss_start = rss_bytes()
    work = root / "work"
    executor = build_executor(task, work)
    specs = stream_specs(executor, task)
    initial = executor.initial
    active = initial
    outcomes, released = [], []
    rounds = []
    trainings = promotions = 0
    tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "calls": 0,
              "failures": 0, "truncations": 0, "timeouts": 0}
    call_records = []
    recipe = arm == "R_recipe"
    if recipe and task != "A":
        raise SystemExit("R_recipe is only registered for task A")
    preset = LEGACY_PRESETS.get(task, PRESETS[task]) if arm == "R_legacy" else PRESETS[task]
    previous_snapshot = None
    analysis_decisions = {}
    projection = validation_projection(task)
    preset_id = preset["id"]
    rule_menu = {RULE_MENU_BY_TASK[task]: f"{preset['epochs']} epoch(s) @ lr "
                                         f"{preset['learning_rate']:g}"}
    if arm == "H":
        q27_path = FORWARD / "runs" / task / "Q27" / "result.json"
        if not q27_path.is_file():
            raise SystemExit(f"H requires the recorded Q27 analysis receipts: {q27_path}")
        q27 = read_json(q27_path)
        analysis_decisions = {row["round"]: row for row in q27.get("rounds", [])
                              if row.get("analysis_decision")}
    protocol = {
        "schema": "r17.forward.arm/1.0",
        "task": task, "arm": arm, "started_at": now_local(),
        "initial_parent": initial.record(),
        "event_stream": {"n_events": len(specs), "ceiling": event_ceiling(task),
                         "event_ids": [spec["event_id"] for spec in specs]},
        "preset": preset, "recipe": recipe,
        "candidate_budget": CANDIDATE_BUDGET[task],
        "production_gate": "trial2_policy.gas_risk" if task == "A"
                           else "trial2_policy.regression_risk",
        "production_decision": "training_strategy.recommend_training" if arm in ("Q27", "H")
                               else None,
        "validation_projection": str(REPO / "outputs/d0-1/baseline"
                                     / task / "public/validation.jsonl"),
        "write_scope": "forward/**",
    }
    write_json(root / "protocol.json", protocol)

    for index, spec in enumerate(specs, 1):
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
        ids = ["current"]
        fit_available = bool(released)
        matched = any(row["domain"] == event["domain"] for row in released)
        history_row = {"sequence": index, "prior_outcomes": outcomes,
                       "available_releases": [row["event_id"] for row in released],
                       "released_current": event["event_id"],
                       "current_fit_allowed": False,
                       "parent": incoming.record()}
        write_json(round_dir / "read-history.json", history_row)
        write_json(round_dir / "diagnosis.json", {
            "values": diagnosis, "current_score": score_record(executor, current),
            "static_score": score_record(executor, static_metrics),
            "fit_available": fit_available, "domain_previously_fitted": matched})
        menu = rule_menu
        action, authority, decision_detail = "WAIT", "NONE", {}
        candidate = None
        gate = None
        decision = "WAIT"
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if arm in RULE_ARMS:
            proposal = rule_decision(task, arm, executor, current, diagnosis, outcomes,
                                     menu, ids, fit_available, matched)
            action = proposal["decision"]
            authority = f"STRONG_RULE:{preset['id']}"
            decision_detail = proposal
            usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                     "calls": 0, "cost_source": "rule (0 model calls)"}
        elif arm == "S":
            action = "WAIT"
            authority = "STATIC_BASELINE"
            decision_detail = {"reason": "static baseline never trains"}
        elif arm in ("Q27", "H"):
            if arm == "H":
                receipt = analysis_decisions.get(index)
                allowed = (receipt or {}).get("allowed_drift_types") or []
                complex_evidence = bool(set(allowed) - {"INSUFFICIENT_EVIDENCE",
                                                        "NO_CLEAR_SHIFT"})
                use_llm = bool(receipt) and (complex_evidence
                                             or (receipt.get("action") == "TRAIN"))
                if use_llm:
                    action = receipt["action"]
                    authority = "HYBRID:27B_RECEIPT"
                    decision_detail = {"routed_to": "Q27_RECEIPT", "receipt_round": index,
                                       "reason": "complex evidence or recorded TRAIN"}
                else:
                    proposal = rule_decision(task, arm, executor, current, diagnosis,
                                             outcomes, menu, ids, fit_available, matched)
                    action = proposal["decision"]
                    authority = "HYBRID:STRONG_RULE"
                    decision_detail = {"routed_to": "STRONG_RULE", "receipt_round": None,
                                       "complex_evidence": complex_evidence,
                                       "proposal": proposal}
            else:
                raise SystemExit("Q27 must be run through run_llm.py")
        if action == "TRAIN" and not fit_available:
            action = "WAIT"
            decision_detail["downgrade_reason"] = "NO_LEGAL_FIT_DATA"
        if action == "TRAIN" and trainings >= CANDIDATE_BUDGET[task]:
            action = "WAIT"
            decision_detail["downgrade_reason"] = "CANDIDATE_BUDGET"
        if action == "TRAIN":
            trainings += 1
            fit = fit_rows(task, executor, released)
            candidate = train_candidate(
                task, Path(incoming.artifact_path), fit, round_dir / "training",
                preset, recipe=recipe,
                stage_id=f"r17-fwd-{task}-{arm}-r{index:02d}")
            candidate_arm = arm_from_checkpoint(Path(candidate["checkpoint_path"]),
                                                f"{arm}-r{index:02d}")
            phase = Timer()
            new = executor.score(executor.predict(candidate_arm, event, round_dir / "candidate"),
                                 event)
            candidate_prediction_resource = phase.stop()
            gate = production_gate(task, Path(incoming.artifact_path),
                                   Path(candidate["checkpoint_path"]), index,
                                   round_dir / "training" / "fit.jsonl")
            candidate["event_metrics"] = score_record(executor, new)
            candidate["event_primary"] = primary(executor, new)
            candidate["prediction_resource"] = candidate_prediction_resource
            candidate["artifact_id"] = candidate_arm.arm_id
            write_json(round_dir / "training.json", candidate)
            write_json(round_dir / "gate.json", gate)
            if gate["passed"]:
                decision = "PROMOTE"
                active, prior = candidate_arm, incoming
                promotions += 1
            else:
                decision = "REJECT"
            write_json(round_dir / "selection.json", {
                "action": decision, "gate_passed": gate["passed"],
                "gate_decision": gate["decision"],
                "gate_reason": gate["decision_reason"],
                "authority": "DETERMINISTIC_GUARD" if arm in RULE_ARMS else "GUARD+MODEL",
                "candidate_sha256": candidate["checkpoint_sha256"],
                "parent_sha256": incoming.sha256,
                "selected_sha256": active.sha256})
        elif arm in ("Q27", "H") and action == "WAIT":
            write_json(round_dir / "selection.json", {
                "action": "KEEP", "reason": "analysis returned WAIT: no candidate trained",
                "authority": authority, "selected_sha256": active.sha256})
        effective = active if active is not incoming else incoming
        outcome = {
            "round": index, "event_id": event["event_id"], "domain": event["domain"],
            "parent_sha256": incoming.sha256, "parent_steps": (incoming.meta or {}).get("steps"),
            "visible_data": {"event_id": event["event_id"],
                             "n_rows": len(event["sample_ids"]),
                             "released_sample_ids_sha256": sha256_text(
                                 "\n".join(event["sample_ids"])),
                             "fit_rows": len(fit_rows(task, executor, released)),
                             "validation_projection": projection},
            "action": action, "authority": authority, "decision_detail": decision_detail,
            "decision": decision, "trained": candidate is not None,
            "training": (candidate or {}).get("training"),
            "preset": (candidate or {}).get("preset"),
            "candidate_sha256": (candidate or {}).get("checkpoint_sha256"),
            "candidate_metrics": (candidate or {}).get("event_metrics"),
            "gate": gate, "promoted": decision == "PROMOTE",
            "next_parent_sha256": effective.sha256,
            "event_metric": primary(executor, current),
            "event_metrics": score_record(executor, current),
            "static_metric": primary(executor, static_metrics),
            "static_metrics": score_record(executor, static_metrics),
            "usage": usage,
            "resource": {**round_timer.stop(),
                         "prediction": predict_resource,
                         "training": (candidate or {}).get("resource")},
            "window_started_at": now_local(),
        }
        write_json(round_dir / "round.json", outcome)
        outcomes.append({"id": f"feedback-{index:02d}", "domain": event["domain"],
                         "score": round(outcome["event_metric"], 6),
                         "preset": (candidate or {}).get("preset", {}).get("id")
                                   if candidate else None,
                         "delta": None, "gate_passed": bool(gate and gate["passed"]),
                         "decision": decision, "complete": candidate is not None})
        released.append({**event, "labels": list(event["labels"])})
        rounds.append(outcome)
        if arm == "Q27" and usage.get("calls"):
            tokens["calls"] += usage["calls"]
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                tokens[key] += int(usage.get(key) or 0)
        print(f"{task}/{arm} round {index:02d} {event['event_id']}: "
              f"{primary(executor, current):.4f} action={action} decision={decision}",
              flush=True)

    total = Timer()
    static_metrics = [row["static_metric"] for row in rounds]
    active_metrics = [row["event_metric"] for row in rounds]
    result = {
        "schema": "r17.forward.result/1.0",
        "task": task, "arm": arm,
        "status": "COMPLETE",
        "events": len(rounds),
        "event_ceiling": event_ceiling(task),
        "initial_parent": initial.record(),
        "final_parent": active.record(),
        "trainings": trainings, "promotions": promotions, "rollbacks": 0,
        "rollback_note": "production rollback needs host predecessor artifacts; not "
                         "exercised in this local replay (recorded as 0, not inferred)",
        "preset": preset, "recipe": recipe,
        "forward": {
            "metric": executor.metric,
            "event_metrics": active_metrics,
            "static_event_metrics": static_metrics,
            "mean_event_metric": float(np.mean(active_metrics)),
            "mean_static_metric": float(np.mean(static_metrics)),
            "delta_mean": float(np.mean(active_metrics) - np.mean(static_metrics)),
        },
        "tokens": tokens,
        "rounds": rounds,
        "resources": {
            "wall_seconds": round(time.monotonic() - started, 3),
            "cpu_seconds": round(time.process_time() - cpu_started, 3),
            "rss_start_bytes": rss_start,
            "peak": peak_rss_snapshot(),
            "training_count": trainings,
            "prediction_count": len(rounds) * (1 if arm == "S" else 2),
        },
        "finished_at": now_local(),
    }
    write_json(root / "result.json", result)
    print(f"{task}/{arm}: {len(rounds)} events, {trainings} trainings, "
          f"{promotions} promotions, wall {result['resources']['wall_seconds']}s", flush=True)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices="ABC")
    parser.add_argument("--arm", required=True,
                        choices=("S", "R", "R_legacy", "R_recipe", "Q27", "H"))
    parser.add_argument("--out", default=None,
                        help="override output root (reproduction/testing only)")
    args = parser.parse_args(argv)
    result = run(args)
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
