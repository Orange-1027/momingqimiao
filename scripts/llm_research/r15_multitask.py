"""Budgeted, independent R15 decision arms on verified development events."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / part) for part in ("src", "scripts", "platform_sdk", "platform_sdk/sdk")]

import numpy as np

from r14_iterations import digest, now, read_json, timed
from r15_executors import GasExecutor, RegressionExecutor
from research_adapters import parse_json_object
from shadow_tool import ResourceBudget, validate_request
from smoke_pytrio import PROVIDER_BASE
from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider
from zhixun_engine.harness.data_source import _feature_hash, _sample_set_hash
from zhixun_engine.harness.live_stream import _write_seal

CONFIG = REPO / "configs/experiments/r15_multitask.json"
OUT = REPO / "outputs/experiments/r15-multitask-autonomy"
PROMPT = (
    "Choose one industrial development action from allowed_actions. TRAIN submits a candidate to "
    "the harness gate. REQUEST_SHADOW tests a specific hypothesis and cannot promote, so it may be "
    "useful when the domain has shifted or safety is uncertain. WAIT if no useful legal experiment. "
    "Training uses earlier released events; current labels are reserved for evaluation. Each preset "
    "uses the same update budget. Use prior observed feedback when available. No search or tools. "
    "For TRAIN or REQUEST_SHADOW, preset_id must be a string key from menu. For WAIT it is null. "
    "Return compact JSON with exactly decision, preset_id, "
    "evidence_ids (current and the latest feedback id if shown), reason (up to 12 words)."
)


def release(executor, parent, root, spec, static_parent=None):
    event = executor.source.begin_event(spec["event_id"])
    locked = executor.source.locked_units
    locked = locked() if callable(locked) else locked
    if (event["event_id"] != spec["event_id"] or event["unit_id"] != spec["unit_id"]
            or event["unit_id"] in locked):
        raise ValueError("Source returned an unregistered or locked event")
    pred = executor.predict(parent, event, root / "scratch")
    ids = event["sample_ids"]
    features_sha = _feature_hash(ids, event["features"])
    seal = _write_seal(exp_dir=root, subdir="seals", event_id=event["event_id"],
                       unit_id=event["unit_id"], role=event["role"], sample_ids=ids,
                       feature_hash=features_sha, sample_set_hash=_sample_set_hash(ids, features_sha),
                       model=parent, prediction=pred)
    static_prediction, static_seal = pred, seal
    if static_parent and parent.sha256 != static_parent.sha256:
        static_prediction = executor.predict(static_parent, event, root / "scratch-static")
        static_seal = _write_seal(exp_dir=root, subdir="static-seals", event_id=event["event_id"],
                                  unit_id=event["unit_id"], role=event["role"], sample_ids=ids,
                                  feature_hash=features_sha, sample_set_hash=seal.sample_set_hash,
                                  model=static_parent, prediction=static_prediction)
    sealed_ns = time.monotonic_ns()
    feedback = executor.source.read_feedback(event["event_id"], seal.record_for_verify())
    if (feedback["kind"] != "LABELS" or not feedback["released_after_seal"]
            or feedback["training_use"] != "allowed_after_round_rule"):
        raise ValueError("Unexpected label release")
    event["labels"] = feedback["labels"]
    if len(ids) != len(event["labels"]) or len(set(ids)) != len(ids):
        raise ValueError("Misaligned or duplicate feedback rows")
    timed(root / "releases" / (event["event_id"] + ".json"),
          event=event["event_id"], unit=event["unit_id"], order=event["arrival_order"],
          role=event["role"], fit_from=event["fit_eligible_from_round"],
          label_sha256=feedback["label_sha256"], source_sha256=event["file_sha256"],
          sealed_ns=sealed_ns, seal=seal.to_json(), static_seal=static_seal.to_json())
    return event, pred, static_prediction


def valid_proposal(proposal, menu, ids, actions):
    if not isinstance(proposal, dict) or set(proposal) != {
            "decision", "preset_id", "evidence_ids", "reason"}:
        return False
    refs = proposal["evidence_ids"]
    if (not isinstance(refs, list) or not all(isinstance(x, str) for x in refs)
            or sorted(refs) != sorted(ids) or not isinstance(proposal["reason"], str)
            or not 0 < len(proposal["reason"]) <= 160):
        return False
    if proposal["decision"] == "WAIT":
        return proposal["preset_id"] is None
    return (proposal["decision"] in actions and isinstance(proposal["preset_id"], str)
            and proposal["preset_id"] in menu)


def strong_rule(task, diagnosis, recent, menu, ids, actions, matched):
    if task == "A":
        recipe = next(iter(menu)) if menu and diagnosis["class4"]["support"] >= 20 else None
    else:
        # Reuse successful recipes on compatible domains. Fall back to the
        # lower-risk matched-step recipe when a shift or tail risk is observed.
        prior = [x for x in recent if x["domain"] == diagnosis["domain"] and x["preset"] in menu]
        passed = [x for x in prior if x["gate_passed"]]
        preferred = ("anchor", "conservative", "replay") if task == "B" else (
            "recent", "conservative", "replay")
        tried = {x["preset"] for x in prior}
        recipe = passed[-1]["preset"] if passed else next(
            (key for key in preferred if key in menu and key not in tried), None)
    experimental = [action for action in actions if action != "WAIT"]
    action = "WAIT"
    if recipe and experimental:
        action = "REQUEST_SHADOW" if task != "A" and not matched and "REQUEST_SHADOW" in actions else experimental[0]
    return {"decision": action, "preset_id": recipe if action != "WAIT" else None,
            "evidence_ids": ids, "reason": "domain-aware matched-budget rule"}


def policy(task, arm, provider, config, directory, evidence, recent, charge):
    menu = evidence["menu"]
    ids = evidence["evidence_ids"]
    actions = evidence["allowed_actions"]
    rule = strong_rule(task, evidence["current"], recent, menu, ids, actions,
                       evidence["risk"]["domain_previously_fitted"])
    if provider is None:
        return rule, "RULE", None
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps(evidence, separators=(",", ":"))}]
    estimate = estimate_tokens(messages)
    timed(directory / "request.json", messages=messages, estimate=estimate)
    if estimate > config["max_input_estimate"]:
        return rule, "RULE_FALLBACK", "EVIDENCE_OVERSIZE"
    bound = config["max_rendered_input"] + config["max_output"]
    if charge.remaining("qwen_tokens") < bound or not charge.reserve("qwen_calls"):
        return rule, "RULE_FALLBACK", "GATEWAY_BUDGET"
    timed(directory / "dispatch.json", max_charge_tokens=bound, budget=charge.snapshot())
    before = time.monotonic()
    response = provider.sample(messages, overrides={"max_input_tokens": config["max_rendered_input"],
                                                      "tokenizer_dir": config["tokenizer_dir"]})
    elapsed = time.monotonic() - before
    usage = response.get("usage") or {}
    total = usage.get("total_tokens")
    # Unknown billing consumes the full bounded request allocation.
    charge.used["qwen_tokens"] += total if type(total) is int and 0 < total else bound
    proposal, parse_error = parse_json_object(response.get("text") or "")
    timed(directory / "response.json", model=config["arms"][arm], ok=response.get("ok"),
          usage=usage, finish_reason=response.get("finish_reason"), raw_text=response.get("text"),
          error_code=(response.get("error") or {}).get("code"), parse_error=parse_error,
          http_attempts=response.get("http_attempts"), wall_seconds=elapsed,
          sampling_diagnostics=response.get("sampling_diagnostics"), proposal=proposal)
    if charge.used["qwen_tokens"] > charge.max_qwen_tokens:
        raise RuntimeError("Gateway reported token use beyond the reserved budget")
    if not response.get("ok"):
        return rule, "RULE_FALLBACK", (response.get("error") or {}).get("code", "PROVIDER_FAILURE")
    if response.get("finish_reason") == "length":
        return rule, "RULE_FALLBACK", "TRUNCATED_PROPOSAL"
    if not valid_proposal(proposal, menu, ids, actions):
        return rule, "RULE_FALLBACK", "INVALID_PROPOSAL"
    return proposal, arm, None


def group_gates(executor, gates, models, directory):
    return {key: [executor.score(executor.predict(model, event, directory / f"gate-{key}-{index}"), event)
                  for index, model in enumerate(models)] for key, event in gates.items()}


def prepare_provider(config, arm, args, max_calls):
    if arm == "R0":
        return None
    if not args.gateway or not args.tokenizer_root:
        raise ValueError("Live arms require prior Gateway and aggregate-evidence authorization")
    model = config["arms"][arm]
    tokenizer = args.tokenizer_root / model.replace("/", "--") / "snapshots/master"
    required = ("tokenizer.json", "tokenizer_config.json")
    config["tokenizer_sha256"] = {name: digest(tokenizer / name) for name in required}
    config["tokenizer_dir"] = str(tokenizer)
    return NativePyTrioProvider(config={
        **PROVIDER_BASE, "model_id": model, "max_tokens": config["max_output"], "timeout_s": 75,
        "bridge_overhead_s": 10, "budget": {"max_calls": max_calls, "max_total_tokens": max_calls * (
            config["max_rendered_input"] + config["max_output"])},
    }, interpreter=args.gateway_python)


def run_arm(task, arm, args):
    root = args.out / task / arm
    root.mkdir(parents=True, exist_ok=False)
    config = read_json(args.config)
    cfg = {**config["tasks"][task], "max_candidate_wall_seconds": config["max_candidate_wall_seconds"]}
    max_calls = cfg["decision_budget"] if arm != "R0" else 0
    started, cpu_started = time.monotonic(), time.process_time()
    deadline = started + config["max_wall_seconds_per_arm"]
    charge = ResourceBudget(max_qwen_calls=max_calls,
                            max_qwen_tokens=max_calls * (config["max_rendered_input"] + config["max_output"]),
                            max_candidates=cfg["candidate_budget"], max_shadows=cfg["shadow_budget"],
                            max_wall_seconds=config["max_wall_seconds_per_arm"])
    provider = prepare_provider(config, arm, args, max_calls)
    executor = (GasExecutor(cfg, args.baseline, args.data, root) if task == "A" else
                RegressionExecutor(task, cfg, REPO, args.baseline, args.data, root,
                                   config["engine_train_sha256"]))
    events = executor.events()
    gates = executor.old_gate() if task == "A" else {}
    gate_specs = executor.gate_specs()
    initial = active = executor.initial
    protocol = timed(root / "protocol.json", schema=config["schema"], evidence="A_SIMULATED",
                     task=task, arm=arm, configuration=config, settings=cfg, events=events,
                     historical_gates=gate_specs, provenance=executor.provenance,
                     initial=initial.record(), budget=charge.snapshot(),
                     authority=args.gateway if provider else None, numpy=np.__version__,
                     python=sys.version, cpu_threads=1,
                     source_hashes={name: digest(Path(__file__).with_name(name))
                                    for name in ("r15_multitask.py", "r15_executors.py")})
    history, past, outcomes, parts, static_parts = [], [], [], [], []
    domain_opportunities = Counter()
    opportunities = promotions = rollbacks = 0
    prior = None
    eligible_from = None
    gate_names = {"Bearing1_3": "35Hz", "Bearing2_2": "37.5Hz-a", "Bearing2_3": "37.5Hz-b",
                  "rul-gate-01": "FD003"}
    for spec in gate_specs:
        event, _, _ = release(executor, initial, root, spec)
        gates[gate_names[spec["event_id"]]] = event
    if task == "C":
        validation = executor.initial_validation
        gates["FD001"] = validation
    gate_reference = {key: round(executor.primary(executor.score(
        executor.predict(initial, event, root / "gate-reference" / key), event)), 4)
        for key, event in gates.items()}
    stop = "EVENTS_EXHAUSTED"

    for index, spec in enumerate(events):
        charge.used["wall_seconds"] = int(time.monotonic() - started)
        if time.monotonic() >= deadline:
            stop = "WALL_BUDGET"
            break
        directory = root / f"event-{index+1:02d}"
        incoming = active
        event, pred, static = release(executor, incoming, root, spec, initial)
        current = executor.score(pred, event)
        static_score = executor.score(static, event)
        domain = executor.domain(spec)
        parts.append((domain, event["labels"], pred))
        static_parts.append((domain, event["labels"], static))
        snapshot = timed(directory / "read-history.json", sequence=index + 1,
                         prior_outcomes=history, available_releases=[x["event_id"] for x in past],
                         released_current=event["event_id"], current_fit_allowed=False,
                         parent=incoming.record())
        diagnosis = {**executor.diagnose(event, current), "domain": domain,
                     "static": round(executor.primary(static_score), 4)}
        fit = [row for row in past[-2:] if row["fit_eligible_from_round"] <= event["arrival_order"]]
        holdout = set(event["sample_ids"])
        for gate in gates.values():
            holdout.update(gate["sample_ids"])
        fit_init = executor.init["init_fit"] if task == "A" else executor.init
        # Gas retention is intentionally an in-sample check. Current eval and
        # regression safety checkpoints must be fully disjoint from fitting.
        forbidden_init = set(event["sample_ids"]) if task == "A" else holdout
        if (any(row["sample_id"] in forbidden_init for row in fit_init)
                or any(holdout.intersection(row["sample_ids"]) for row in fit)):
            raise ValueError("Fit and evaluation intersect")
        matched = any(row["domain"] == domain for row in fit)
        timed(directory / "diagnosis.json", values=diagnosis, score=current, static=static_score,
              history_sha256=digest(directory / "read-history.json"), fit_domain_observed=matched)
        if prior and rollbacks < config["max_rollbacks_per_arm"]:
            comparison = executor.score(executor.predict(prior, event, directory / "prior"), event)
            if task == "A":
                bad = (current[executor.metric] < comparison[executor.metric] - .02
                       or (current["classes"]["4"]["support"] >= 20
                           and current["recall_c4"] < comparison["recall_c4"] - .05))
            else:
                bad = (current["rmse"] > comparison["rmse"] * 1.01 or
                       (task == "C" and "short" in current["stages"] and
                        current["stages"]["short"]["rmse"] > comparison["stages"]["short"]["rmse"]))
            if bad:
                active, prior = prior, None
                rollbacks += 1
                eligible_from = index + 2
                timed(directory / "rollback.json", from_sha=incoming.sha256, to_sha=active.sha256,
                      effective_from=eligible_from, pre_promotion=comparison, actual=current)

        proposal = {"decision": "WAIT", "preset_id": None}
        authority, fallback = "GATE", None
        outcome = {"id": f"feedback-{index+1:02d}", "event": event["event_id"], "domain": domain,
                   "score": round(executor.primary(current), 4), "preset": None, "delta": None,
                   "gate_passed": False, "failed": [], "decision": "WAIT", "complete": False}
        budget_open = opportunities < cfg["decision_budget"] and time.monotonic() + (
            cfg["max_candidate_wall_seconds"] + (85 if provider else 0)) < deadline
        domain_open = domain_opportunities[domain] < cfg.get("decision_budget_per_domain", cfg["decision_budget"])
        actions = ["WAIT"]
        if charge.remaining("candidates") and (matched or task == "A"):
            actions.insert(0, "TRAIN")
        if charge.remaining("shadows"):
            actions.insert(-1, "REQUEST_SHADOW")
        if fit and index + 1 < len(events) and budget_open and domain_open and active is incoming and len(actions) > 1:
            opportunities += 1
            domain_opportunities[domain] += 1
            short_history = [row for row in outcomes if row["complete"]][-3:] or outcomes[-1:]
            refs = ["current"] + ([short_history[-1]["id"]] if short_history else [])
            menu = executor.recipes
            evidence = {"task": task, "metric": executor.metric, "events_left": len(events) - index - 1,
                        "current": diagnosis, "menu": menu, "evidence_ids": refs,
                        "allowed_actions": actions, "remaining_shadows": charge.remaining("shadows"),
                        "remaining_candidates": charge.remaining("candidates"),
                        "fit_support": {row["domain"]: len(row["labels"]) for row in fit},
                        "prior": [{k: x[k] for k in ("id", "domain", "score", "preset", "delta", "decision", "failed")}
                                  for x in short_history],
                        "static_historical_gate_metrics": gate_reference,
                        "risk": {"domain_previously_fitted": matched if task != "A" else None,
                                 "protected": {"A": "Class4 recall/precision, Class1 recall, old retention",
                                               "B": "old speeds and per-device RMSE",
                                               "C": "FD003 and short lifetime RMSE"}[task]}}
            proposal, authority, fallback = policy(task, arm, provider, config, directory,
                                                   evidence, outcomes, charge)
            preset = proposal["preset_id"]
            chosen = proposal["decision"]
            timed(directory / "proposal.json", proposal=proposal, authority=authority, fallback=fallback,
                  valid=valid_proposal(proposal, menu, refs, actions), evidence_ids=refs,
                  history_sha256=digest(directory / "read-history.json"))
            if chosen != "WAIT":
                if not valid_proposal(proposal, menu, refs, actions):
                    raise RuntimeError("Candidate admission failed")
                fit_ids = [row["event_id"] for row in fit]
                if chosen == "REQUEST_SHADOW":
                    validate_request({"decision": chosen, "preset_id": preset, "epochs": cfg.get("epochs", 1),
                                      "fit_events": fit_ids}, registered_presets=menu,
                                     released_events=snapshot["available_releases"],
                                     gate_events=[event["event_id"], *gate_names], budget=charge)
                elif not charge.reserve("candidates"):
                    raise RuntimeError("Candidate budget exhausted")
                timed(directory / "permit.json", parent=incoming.record(), preset=preset,
                      action=chosen, fit_event_ids=fit_ids, heldout=event["event_id"],
                      historical_gates=list(gates), budget=charge.snapshot())
                training_wall, training_cpu = time.monotonic(), time.process_time()
                candidate, detail = executor.train(incoming, preset, fit, directory / "artifacts")
                training_wall = time.monotonic() - training_wall
                timed(directory / "training.json", model=candidate.record(), detail=detail,
                      wall_seconds=training_wall, cpu_seconds=time.process_time() - training_cpu)
                new = executor.score(executor.predict(candidate, event, directory / "candidate"), event)
                scores = {"current": [current, new], "gates": group_gates(
                    executor, gates, [incoming, candidate], directory)}
                checks = executor.checks(scores, matched, training_wall)
                passed = all(checks.values())
                timed(directory / "evaluation.json", checks=checks, scores=scores, passed=passed)
                decision = "REJECT"
                if passed:
                    decision = "RETAIN"
                    if (chosen == "TRAIN" and promotions < config["max_promotions_per_arm"]
                            and time.monotonic() < deadline):
                        active, prior = candidate, incoming
                        promotions += 1
                        eligible_from = index + 2
                        decision = "PROMOTE"
                delta = executor.primary(new) - executor.primary(current)
                outcome.update(preset=preset, action=chosen, delta=round(delta, 6), gate_passed=passed,
                               failed=[key for key, ok in checks.items() if not ok],
                               decision=decision, complete=True, evaluation_sha256=digest(
                                   directory / "evaluation.json"), candidate_sha256=candidate.sha256)
        else:
            outcome["wait_reason"] = ("ROLLBACK" if active is not incoming else "NO_PRIOR_FIT" if not fit
                                      else "NO_FUTURE_SCORE" if index + 1 == len(events)
                                      else "DOMAIN_BUDGET" if not domain_open else "BUDGET")
        timed(directory / "decision.json", decision=outcome["decision"], authority=authority,
              fallback=fallback, selected=active.record(), scored_parent=incoming.record(),
              effective_from=eligible_from if active is not incoming else None)
        feedback = timed(directory / "feedback.json", **outcome,
                         decision_sha256=digest(directory / "decision.json"))
        history.append({"id": outcome["id"], "path": str(directory / "feedback.json"),
                        "sha256": digest(directory / "feedback.json"), "monotonic_ns": feedback["monotonic_ns"]})
        outcomes.append(outcome)
        event["domain"] = domain
        past.append(event)
        past = past[-2:]
    audit = executor.source.audit()
    executor.source.close()
    timed(root / "source-audit.json", **audit)
    charge.used["wall_seconds"] = int(time.monotonic() - started)
    result = timed(root / "result.json", status="COMPLETE" if stop == "EVENTS_EXHAUSTED" else "PARTIAL",
                   task=task, arm=arm, stop=stop, protocol_sha256=digest(root / "protocol.json"),
                   events=len(outcomes), iterations=sum(x["complete"] for x in outcomes),
                   decisions=opportunities, promotions=promotions, rollbacks=rollbacks,
                   shadows=charge.used["shadows"], budget=charge.snapshot(), outcomes=outcomes,
                   forward=executor.aggregate(parts), static=executor.aggregate(static_parts),
                   final_checkpoint=active.record(), metric=executor.metric,
                   wall_seconds=time.monotonic() - started, cpu_seconds=time.process_time() - cpu_started,
                   swanlab={"url": None, "reason": "Offline development evidence, cloud publication pending"})
    print(f"{task}/{arm}: {result['iterations']} experiments, {result['events']} events, "
          f"{result['promotions']} promotions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--tasks", nargs="+", choices="ABC", default=["B", "C", "A"])
    parser.add_argument("--arms", nargs="+", choices=("R0", "Q4", "Q27"), default=["R0"])
    parser.add_argument("--gateway", help="Prior authorization for bounded aggregate-only competition Gateway calls")
    parser.add_argument("--gateway-python", default="python")
    parser.add_argument("--tokenizer-root", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    if (not args.out.resolve().is_relative_to(OUT.resolve()) or
            len(set(args.tasks)) != len(args.tasks) or len(set(args.arms)) != len(args.arms)):
        parser.error("Use unique arms/tasks and a destination inside the R15 evidence directory")
    ledger = args.out / ("launch-" + now().replace(":", "").replace("+", "_") + ".json")
    with ledger.open("x", encoding="utf-8") as handle:
        json.dump({"registered_at": now(), "tasks": args.tasks, "arms": args.arms,
                   "configuration_sha256": digest(args.config), "gateway_authority": args.gateway,
                   "gateway_call_cap": sum(config["tasks"][task]["decision_budget"] for task in args.tasks)
                   * sum(arm != "R0" for arm in args.arms)}, handle, indent=2)
    failures = 0
    for task in args.tasks:
        for arm in args.arms:
            try:
                run_arm(task, arm, args)
            except Exception as error:
                root = args.out / task / arm
                failed = root / "failure.json"
                if root.exists() and not failed.exists() and not (root / "result.json").exists():
                    timed(failed, type=type(error).__name__, error=str(error))
                import traceback
                traceback.print_exc()
                failures += 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
