"""One preregistered regression shadow study with a separate feedback call."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import time

from r15_multitask import (CONFIG, OUT, REPO, RegressionExecutor, ResourceBudget, digest,
                           estimate_tokens, group_gates, parse_json_object, prepare_provider,
                           read_json, release, timed, validate_request)


SYSTEM = (
    "Choose which bounded shadow experiment best answers the registered research question. "
    "This is an exploratory ablation; a likely deployment rejection still supplies useful evidence "
    "about transfer. Either choose REQUEST_SHADOW with a preset_id string exactly matching one "
    "of the provided keys, or WAIT with null if neither would answer the question. "
    "No actions affect the active model. Reply with JSON decision, preset_id, evidence_ids, reason. "
    "Cite both supplied evidence_ids. No tools or search."
)
FOLLOW = (
    "Read the result of the just-executed shadow. Make one advisory decision for the next event. "
    "Return JSON with decision KEEP or WAIT, evidence_ids including shadow-result, and a reason "
    "describing the observed tradeoff. No training, promotion or tools are allowed."
)
QUESTIONS = {
    "B": "When two earlier 40Hz devices are eligible, does parent anchoring preserve 35/37.5Hz "
         "without erasing evidence of 40Hz improvement, or is lower-rate replay preferable?",
    "C": "With two earlier FD004 releases, is latest-release replay or lower-rate uniform replay "
         "the more informative ablation for FD003 and short-life risk?",
}


def query(provider, config, budget, directory, prompt, evidence):
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(evidence, separators=(",", ":"))}]
    estimate = estimate_tokens(messages)
    bound = config["max_rendered_input"] + config["max_output"]
    if estimate > config["max_input_estimate"] or budget.remaining("qwen_tokens") < bound or not budget.reserve("qwen_calls"):
        raise ValueError("Shadow study inference budget exhausted")
    timed(directory / "request.json", messages=messages, estimate=estimate,
          token_reservation=bound, budget=budget.snapshot())
    started = time.monotonic()
    response = provider.sample(messages, overrides={"max_input_tokens": config["max_rendered_input"],
                                                     "tokenizer_dir": config["tokenizer_dir"]})
    usage = response.get("usage") or {}
    budget.used["qwen_tokens"] += usage.get("total_tokens") or bound
    proposal, error = parse_json_object(response.get("text") or "")
    result = timed(directory / "response.json", ok=response.get("ok"), usage=usage,
                   http_attempts=response.get("http_attempts"), finish_reason=response.get("finish_reason"),
                   error_code=(response.get("error") or {}).get("code") or error,
                   raw_text=response.get("text"), proposal=proposal, wall_seconds=time.monotonic() - started)
    if budget.used["qwen_tokens"] > budget.max_qwen_tokens:
        raise ValueError("Exceeded shadow Gateway allocation")
    return proposal if result["ok"] and result["finish_reason"] != "length" else None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices="BC", required=True)
    parser.add_argument("--arm", choices=("Q4", "Q27"), default="Q27")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gateway", required=True)
    parser.add_argument("--gateway-python", default="python")
    parser.add_argument("--tokenizer-root", type=Path, required=True)
    args = parser.parse_args()
    task, arm = args.task, args.arm
    root = OUT / "targeted-shadow" / task / arm
    root.mkdir(parents=True, exist_ok=False)
    cfg = read_json(CONFIG)
    settings = {**cfg["tasks"][task], "max_candidate_wall_seconds": cfg["max_candidate_wall_seconds"]}
    provider = prepare_provider(cfg, arm, args, 2)
    budget = ResourceBudget(max_qwen_calls=2, max_qwen_tokens=2 * (cfg["max_rendered_input"] + cfg["max_output"]),
                            max_candidates=0, max_shadows=1, max_wall_seconds=240)
    start, cpu = time.monotonic(), time.process_time()
    executor = RegressionExecutor(task, settings, REPO, args.baseline, args.data, root, cfg["engine_train_sha256"])
    initial = executor.initial
    event_index = 3 if task == "B" else 8
    source_history = OUT / "paired" / task / "R0" / "result.json"
    archive = read_json(source_history)
    events = executor.events()[:event_index + 2]
    menu = {"anchor" if task == "B" else "recent": "matched-step specialized replay",
            "conservative": "matched-step replay with half learning rate"}
    timed(root / "protocol.json", evidence="A_SIMULATED", task=task, arm=arm, model=cfg["arms"][arm],
          question=QUESTIONS[task], initial=initial.record(), budget=budget.snapshot(),
          config_sha256=digest(CONFIG), tokenizer_sha256=cfg["tokenizer_sha256"],
          source_history_sha256=digest(source_history), scope="preregistered follow-up, targeted development",
          authority=args.gateway, after=events[event_index]["event_id"], fit_events=[row["event_id"] for row in events[event_index-2:event_index]])
    gate_names = {"Bearing1_3": "35Hz", "Bearing2_2": "37.5Hz-a", "Bearing2_3": "37.5Hz-b",
                  "rul-gate-01": "FD003"}
    gates = {}
    for spec in executor.gate_specs():
        event, _, _ = release(executor, initial, root, spec)
        gates[gate_names[event["event_id"]]] = event
    if task == "C":
        gates["FD001"] = executor.initial_validation
    released = []
    for spec in events[:event_index + 1]:
        event, prediction, _ = release(executor, initial, root, spec)
        released.append(event)
    current = executor.score(prediction, event)
    fit = released[-3:-1]
    prior = [{key: row[key] for key in ("domain", "preset", "delta", "failed")}
             for row in archive["outcomes"][:event_index] if row["complete"]]
    evidence = {"task": task, "question": QUESTIONS[task], "menu": menu,
                "fit_released_records": [len(row["labels"]) for row in fit],
                "current": executor.diagnose(event, current), "prior": prior,
                "evidence_ids": ["current", "earlier-gates"]}
    timed(root / "history-read.json", archive_sha256=digest(source_history), evidence=evidence,
          heldout=event["event_id"], fit=[row["event_id"] for row in fit])
    proposal = query(provider, cfg, budget, root / "plan", SYSTEM, evidence)
    status, follow_up = "WAIT_OR_INVALID_PROPOSAL", None
    if (isinstance(proposal, dict) and proposal.get("decision") == "REQUEST_SHADOW"
            and isinstance(proposal.get("preset_id"), str) and proposal["preset_id"] in menu
            and isinstance(proposal.get("evidence_ids"), list)
            and all(ref in proposal["evidence_ids"] for ref in evidence["evidence_ids"])):
        holdout = set(event["sample_ids"])
        for gate in gates.values():
            holdout.update(gate["sample_ids"])
        if any(holdout.intersection(row["sample_ids"]) for row in fit):
            raise ValueError("Shadow study fit and evaluation intersect")
        permit = validate_request({"decision": "REQUEST_SHADOW", "preset_id": proposal["preset_id"],
                                   "epochs": 1, "fit_events": [row["event_id"] for row in fit]},
                                  registered_presets=menu, released_events=[row["event_id"] for row in released],
                                  gate_events=[event["event_id"]], budget=budget)
        timed(root / "permit.json", **permit, parent=initial.record())
        train_start = time.monotonic()
        fitted, detail = executor.train(initial, permit["preset_id"], fit, root / "artifacts")
        elapsed = time.monotonic() - train_start
        timed(root / "training.json", model=fitted.record(), detail=detail, wall_seconds=elapsed)
        new = executor.score(executor.predict(fitted, event, root / "shadow-predict"), event)
        scores = {"current": [current, new], "gates": group_gates(executor, gates, [initial, fitted], root)}
        checks = executor.checks(scores, True, elapsed)
        evaluation = timed(root / "evaluation.json", checks=checks, scores=scores, deployment_allowed=False)
        feedback = {"id": "shadow-result", "recipe": permit["preset_id"],
                    "current_rmse": [round(row["rmse"], 4) for row in evaluation["scores"]["current"]],
                    "gate_rmse": {name: [round(row["rmse"], 4) for row in pair]
                                  for name, pair in scores["gates"].items()},
                    "failed": [name for name, ok in checks.items() if not ok]}
        timed(root / "feedback.json", **feedback, evaluation_sha256=digest(root / "evaluation.json"))
        next_event, next_pred, _ = release(executor, initial, root, events[-1])
        new_context = executor.diagnose(next_event, executor.score(next_pred, next_event))
        later = {"prior": feedback, "current": new_context, "evidence_ids": ["shadow-result"]}
        if time.monotonic() - start < budget.max_wall_seconds - 85:
            follow_up = query(provider, cfg, budget, root / "follow-up", FOLLOW, later)
        status = "COMPLETED_SHADOW"
    valid_follow_up = (isinstance(follow_up, dict) and follow_up.get("decision") in ("KEEP", "WAIT")
                       and isinstance(follow_up.get("evidence_ids"), list)
                       and "shadow-result" in follow_up["evidence_ids"])
    timed(root / "decision.json", status=status, candidate_disposition=("RETAIN_SHADOW" if status == "COMPLETED_SHADOW" else None),
          selected_checkpoint=initial.sha256, follow_up=follow_up if valid_follow_up else None)
    timed(root / "source-audit.json", **executor.source.audit())
    executor.source.close()
    timed(root / "result.json", status=status, task=task, arm=arm, complete_iterations=int(status == "COMPLETED_SHADOW"),
          feedback_used_in_later_gateway_decision=valid_follow_up,
          evaluation_sha256=digest(root / "evaluation.json") if status == "COMPLETED_SHADOW" else None,
          promotion_count=0, rollback_count=0, budget=budget.snapshot(),
          wall_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu)


if __name__ == "__main__":
    main()
