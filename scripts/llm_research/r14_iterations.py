"""R14 gas shadow experiments on a fixed, already released development frontier."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from closedloop import BASE_CONFIG
from research_adapters import parse_json_object
from research_core import Corpus, OUT_ROOT, read_json, write_json
from shadow_tool import ResourceBudget, validate_request, validate_result
from smoke_pytrio import PROVIDER_BASE
from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider
from zhixun_engine.harness.data_source import _feature_hash, _sample_set_hash
from zhixun_engine.harness.live_stream import _write_seal
from zhixun_engine.tasks.gas.round6 import Round6GasDriver


MODELS = {"Q4": "Qwen/Qwen3.5-4B", "Q27": "Qwen/Qwen3.8-27B"}
ROOT = OUT_ROOT / "r14-three-iterations"
EVENTS = ["gas-mlp-dev-{:02d}".format(i) for i in range(1, 5)]
FIT_EVENT, EVAL_EVENT = EVENTS[0], EVENTS[-1]
MAX_INPUT = 1600
MAX_RENDERED_INPUT = 2600
MAX_OUTPUT = 384
PROMPT = (
    "Choose one bounded shadow experiment for gas classification. Formal TRAIN is closed. "
    "REQUEST_SHADOW is available because the fit and disjoint holdout have both already "
    "been released. Historical promotions are from earlier research and do not consume "
    "this study's shadow budget. The menu contains distinct two-epoch protocols "
    "with an untested fit/holdout pairing in this arm. Archive observations come from "
    "other protocols and do not answer whether the current recipe passes the class4 "
    "precision requirement here. Choose a recipe to test a concrete gain or safety hypothesis; WAIT if none "
    "is justified. Reused development evidence. No search, execution, or promotion. "
    "Return compact JSON without Markdown. Fields: decision (REQUEST_SHADOW or WAIT), "
    "preset_id (or null), evidence_ids (all prior iteration IDs and at most one other ID), "
    "expected_gain (number), risk (low/mid/high), reason (at most 12 words)."
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def timed(path, **fields):
    record = {"at": now(), "monotonic_ns": time.monotonic_ns(), **fields}
    write_json(path, record)
    return record


def predict(driver, model, event, scratch_dir):
    return driver.predict(model=model, features=event["features"],
                          sample_ids=event["sample_ids"], scratch_dir=scratch_dir)


def query_history(corpus, query, *, registered_presets):
    """Build a bounded local history response without user-supplied paths or frontiers."""
    if not isinstance(query, dict) or set(query) - {"preset_id", "limit"}:
        raise ValueError("History query only accepts preset_id and limit")
    preset = query.get("preset_id")
    limit = query.get("limit", 3)
    if (preset is not None and (not isinstance(preset, str) or preset not in registered_presets)
            or type(limit) is not int or not 1 <= limit <= 3):
        raise ValueError("Unregistered history preset or query limit")
    return corpus.retrieve(EVAL_EVENT, preset, k=limit, released_frontier=True)


def release(driver, source, parent, root, event_id):
    event = source.begin_event(event_id)
    if event["role"] != "dev_stream" or event["unit_id"] in source.locked_units:
        raise ValueError("Only registered unlocked development events can be released")
    pred = predict(driver, parent, event, root / "scratch")
    feature_hash = _feature_hash(event["sample_ids"], event["features"])
    seal = _write_seal(exp_dir=root, subdir="release-seals", event_id=event_id,
                       unit_id=event["unit_id"], role=event["role"],
                       sample_ids=event["sample_ids"], feature_hash=feature_hash,
                       sample_set_hash=_sample_set_hash(event["sample_ids"], feature_hash),
                       model=parent, prediction=pred)
    feedback = source.read_feedback(event_id, seal.record_for_verify())
    if (feedback["kind"] != "LABELS" or not feedback["released_after_seal"]
            or feedback["training_use"] != "allowed_after_round_rule"):
        raise ValueError("Unexpected release contract")
    event["labels"] = feedback["labels"]
    receipt = timed(root / "release-receipts" / (event_id + ".json"),
                    event_id=event_id, role=event["role"], unit=event["unit_id"],
                    order=event["arrival_order"], rows=len(event["labels"]),
                    fit_from=event["fit_eligible_from_round"],
                    source_sha256=event["file_sha256"], label_sha256=feedback["label_sha256"],
                    seal=seal.to_json(), sealed_at=seal.payload["sealed_at"])
    return event, receipt, pred


def setup(root, config):
    baseline = os.environ.get("BASELINE_ROOT")
    driver = Round6GasDriver(config=config, baseline_root=baseline)
    parent = driver.initial_arms(config=config, baseline_root=baseline,
                                 out_dir=root / "parents")["E2"]
    source = driver.build_source(config=config, data_root=os.environ["ZHIXUN_DATA_ROOT"],
                                 baseline_root=baseline)
    events = [item["event_id"] for item in source.list_events()
              if item["role"] == "dev_stream"][:len(EVENTS)]
    if events != EVENTS:
        raise ValueError("Unexpected development event order")
    try:
        init = source.load_init_fit()
        init_path = root / "initial-fit.json"
        write_json(init_path, {"init_fit": init["init_fit"]})
        releases = {event: release(driver, source, parent, root, event) for event in events}
        write_json(root / "source-audit.json", source.audit())
    finally:
        source.close()
    fit, fit_receipt, _ = releases[FIT_EVENT]
    heldout, eval_receipt, baseline_prediction = releases[EVAL_EVENT]
    if fit_receipt["fit_from"] > eval_receipt["order"]:
        raise ValueError("Fit event is not eligible at the released frontier")
    samples = driver.build_fit_samples(init_fit={"payload_path": str(init_path)},
                                       released={FIT_EVENT: fit}, fit_rule=config["fit_rule"])
    fit_ids = {sample.sample_id for sample in samples}
    eval_ids = set(heldout["sample_ids"])
    if fit_ids & eval_ids or not samples or not eval_ids:
        raise ValueError("Fit and holdout must be nonempty and disjoint")
    timed(root / "data-qualification.json", releases=[item[1] for item in releases.values()],
          fit_sources=sorted({sample.source_event_id for sample in samples}),
          fit_rows=len(samples), holdout_rows=len(eval_ids), overlap_count=0,
          initial_file_sha256=digest(init_path), initial_unit_sha256=init["unit_file_sha256"],
          parent=parent.record(), scope="A_SIMULATED repeated development, released through dev-04")
    incumbent = driver.score(prediction=baseline_prediction, labels=heldout["labels"],
                             set_name=EVAL_EVENT)
    scores = [{"event_id": event_id, "arrival_order": event["arrival_order"], "judgeable": True,
               "scores": {"E2": driver.score(prediction=pred, labels=event["labels"],
                                             set_name=event_id)}}
              for event_id, (event, _, pred) in releases.items()]
    return driver, parent, samples, heldout, incumbent, scores


def proposed_by_rule(driver, config, heldout, incumbent, presets, scores):
    from zhixun_engine.harness.live_stream import StreamEvent

    event = StreamEvent(event_id=EVAL_EVENT, unit_id=heldout["unit_id"],
                        arrival_order=heldout["arrival_order"], role="dev_stream")
    rule = driver.trigger(event=event, arm_metrics=incumbent, static_metrics=incumbent,
                          history=scores, trigger_rule=config["trigger_rule"])
    # Keep the original preset preference. If it has already been tested, the
    # study records WAIT rather than inventing a new strong-rule recipe ranking.
    preset = rule.preset_id if rule.preset_id in presets else None
    return rule, preset


def run(root, arm, rounds, authorization, controlled_recipe=None, continue_chain=False,
        continuation_attempt=1):
    model_schedule = {"Q4-Q27": ["Q4"] * (rounds - 1) + ["Q27"],
                      "Q27-Q4": ["Q27", "Q4"]}.get(arm)
    if model_schedule is None:
        model_schedule = [arm] * rounds if arm in MODELS else []
    if model_schedule and (not authorization
                          or os.getenv("ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED") != "1"
                          or os.getenv("ZHIXUN_LLM_ENABLE_LIVE") != "1"):
        raise RuntimeError("The live and aggregate-evidence authorization switches are required")
    root.mkdir(parents=True, exist_ok=True)
    feedback = []
    prior_used = {}
    prior_protocol_sha = None
    if continue_chain:
        from r14_verify import verify

        existing = verify(root)
        earlier = existing["completed_iteration_count"]
        if (not 1 <= earlier <= 2 or earlier + rounds > 3
                or (root / f"iteration-{earlier + 1:02d}").exists()):
            raise ValueError("Continuation requires verified earlier rounds and a free next directory")
        for index in range(1, earlier + 1):
            path = root / f"iteration-{index:02d}" / "feedback.json"
            feedback.append((read_json(path), digest(path)))
        prior_used = read_json(root / f"iteration-{earlier:02d}" / "decision.json")["budget"]["used"]
        prior_protocol_sha = digest(root / "protocol.json")
    continuation_name = f"continuation-{len(feedback) + 1:02d}"
    if continuation_attempt > 1:
        continuation_name += f"-attempt-{continuation_attempt:02d}"
    claim_name = continuation_name + ".claim" if continue_chain else "run.claim"
    with (root / claim_name).open("x", encoding="utf-8") as claim:
        claim.write(arm + "\n")
    config = read_json(BASE_CONFIG)
    presets = {item["preset_id"]: {**item, "epochs": 2}
               for item in config["fit_rule"]["presets"]}
    if controlled_recipe is not None and controlled_recipe not in presets:
        raise ValueError("Unregistered controlled recipe")
    total_rounds = len(feedback) + rounds
    budget = ResourceBudget(max_shadows=total_rounds, max_candidates=0, max_qwen_calls=total_rounds,
                            max_qwen_tokens=total_rounds * 3000, max_wall_seconds=total_rounds * 180)
    budget.used.update(prior_used)
    providers = {}
    provider_configs = {}
    tokenizer_paths = {}
    for model_arm in dict.fromkeys(model_schedule):
        timeout = 95 if model_arm == "Q4" else 110
        provider_config = {**PROVIDER_BASE, "model_id": MODELS[model_arm],
                           "max_tokens": MAX_OUTPUT, "timeout_s": timeout,
                           "bridge_overhead_s": 15,
                           "budget": {"max_calls": model_schedule.count(model_arm),
                                      "max_total_tokens": model_schedule.count(model_arm) * 3000}}
        provider_configs[model_arm] = provider_config
        providers[model_arm] = NativePyTrioProvider(
            config=provider_config, interpreter=os.getenv("ZHIXUN_PYTRIO_PYTHON", "python"))
        tokenizer_root = Path(os.environ["ZHIXUN_R14_TOKENIZER_CACHE"])
        tokenizer_dir = (tokenizer_root / MODELS[model_arm].replace("/", "--")
                         / "snapshots" / "master")
        tokenizer_paths[model_arm] = tokenizer_dir
    protocol_path = root / (continuation_name + ".json" if continue_chain else "protocol.json")
    timed(protocol_path, schema="r14-released-shadow-v1", arm=arm, rounds=rounds,
          research_only=True, base_config_sha256=digest(BASE_CONFIG),
          prior_protocol_sha256=prior_protocol_sha,
          authorization=authorization if model_schedule else None, evidence_cap=MAX_INPUT,
          rendered_prompt_cap=MAX_RENDERED_INPUT,
          providers=provider_configs, model_schedule=model_schedule,
          tokenizer_sha256={model: digest(path / "tokenizer.json")
                            for model, path in tokenizer_paths.items()},
          fit_event=FIT_EVENT, evaluation_event=EVAL_EVENT,
          controlled_recipe=controlled_recipe,
          gate_rule=config["gate_rule"], presets=presets, budget=budget.snapshot(),
          partition="Init and dev-01 fit. Dev-04 held out of training, reused for development.",
          prior_chain="Each arm has a fixed initial checkpoint and isolated outcome history.")

    input_root = root / (continuation_name + "-input") if continue_chain else root
    driver, parent, samples, heldout, incumbent, scores = setup(input_root, config)
    if continue_chain:
        original = read_json(root / "data-qualification.json")
        reacquired = read_json(input_root / "data-qualification.json")
        for key in ("fit_sources", "fit_rows", "holdout_rows", "initial_file_sha256"):
            if original[key] != reacquired[key]:
                raise ValueError(f"Continuation source mismatch: {key}")
        for old, new in zip(original["releases"], reacquired["releases"]):
            if any(old[key] != new[key] for key in ("event_id", "source_sha256", "label_sha256")):
                raise ValueError("Continuation release identity mismatch")
        from zhixun_engine.harness.live_stream import ArmModel

        if original["parent"]["sha256"] != parent.sha256:
            raise ValueError("Continuation parent does not match the registered parent")
        parent = ArmModel(**original["parent"])
    corpus = Corpus(history_only=True)
    history_source = corpus.r12 / "packs" / "cross_run_candidate_outcomes.json"
    # These are archived research priors. Only records with an observed effect
    # inside the selected frontier can contribute past performance.
    raw_history = query_history(corpus, {}, registered_presets=presets)
    historical = [{k: row[k] for k in ("evidence_id", "preset_id",
                    "gate_delta_macro_f1", "gate_delta_recall_class4", "independence")}
                  for row in raw_history]
    previous_rounds = len(feedback)
    for offset in range(rounds):
        index = previous_rounds + offset + 1
        model_arm = model_schedule[offset] if model_schedule else None
        provider = providers.get(model_arm)
        iteration_id = "iteration-{:02d}".format(index)
        directory = root / iteration_id
        snapshot = timed(directory / "history-read.json", archive=str(history_source),
                         archive_sha256=digest(history_source), archived_records=raw_history,
                         visible_feedback=[{"id": row["id"], "sha256": sha,
                                            "record": row} for row, sha in feedback],
                         frontier=EVENTS, evidence_class="A_SIMULATED",
                         reused_development=True)
        tried = {row["preset_id"] for row, _ in feedback}
        available = {key: value for key, value in presets.items() if key not in tried}
        prior = [{k: row[k] for k in ("id", "preset_id", "decision", "delta_macro_f1",
                                      "delta_recall_c4", "gate_failures")} for row, _ in feedback]
        rule, rule_preset = proposed_by_rule(driver, config, heldout, incumbent, available, scores)
        diagnosis = timed(directory / "diagnosis.json", event=EVAL_EVENT,
                          incumbent=incumbent, parent_sha256=parent.sha256,
                          budgets=budget.snapshot(), in_flight=None, real_train_allowed=False,
                          history_sha256=digest(directory / "history-read.json"),
                          earlier_feedback=prior, strong_rule=rule.record(),
                          training_opportunity="bounded shadow on fit data, development heldout")
        prior_ids = [row["id"] for row in prior]
        archived_context = [] if len(prior_ids) == 2 else historical
        ids = ["current", *prior_ids, *[row["evidence_id"] for row in archived_context]]
        evidence = {
            "v": "r14-released-shadow-v1", "event": EVAL_EVENT,
            "model_sha": parent.sha256, "events_remaining": 0, "pending": None,
            "released": EVENTS, "fit": FIT_EVENT, "holdout": EVAL_EVENT,
            "allowed_actions": ["REQUEST_SHADOW", "WAIT"],
            "shadow_eligible": bool(available and budget.remaining("shadows")),
            "risk_contract": config["gate_rule"], "remaining": budget.snapshot()["remaining"],
            "current": {key: round(incumbent[key], 5) if incumbent[key] is not None else None
                        for key in ("macro_f1_fixed6", "recall_c4", "precision_c4", "class1_recall",
                                    "class6_to_class4_rate", "n_samples")},
            "untested_two_epoch_shadow_presets": {
                key: {k: value[k] for k in ("epochs", "description") if k in value}
                        for key, value in available.items()},
            "prior_iterations": prior, "archive": archived_context,
            "required_prior_evidence_ids": prior_ids,
            "evidence_ids": ids,
        }
        system = PROMPT
        if len(prior_ids) == 2:
            system = ("A shadow proposal MUST cite both iteration-01 and iteration-02. "
                      "Compare their observed returns and choose a different remaining recipe "
                      "if it tests a specific tradeoff. " + system)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(evidence, ensure_ascii=False,
                                                            separators=(",", ":"), sort_keys=True)}]
        while estimate_tokens(messages) > MAX_INPUT and evidence["archive"]:
            removed = evidence["archive"].pop()
            ids.remove(removed["evidence_id"])
            messages[1]["content"] = json.dumps(evidence, ensure_ascii=False,
                                                 separators=(",", ":"), sort_keys=True)
        if estimate_tokens(messages) > MAX_INPUT:
            timed(directory / "proposal-validation.json", status="EVIDENCE_PACK_OVERSIZE")
            break
        timed(directory / "llm-request.json", arm=model_arm or arm, model=MODELS.get(model_arm),
              messages=messages, estimated_tokens=estimate_tokens(messages),
              protocol_sha256=digest(protocol_path),
              history_sha256=digest(directory / "history-read.json"), history_read_at=snapshot["at"])
        parse_error = None
        if provider:
            if not budget.reserve("qwen_calls") or budget.remaining("qwen_tokens") < 3000:
                break
            started = time.monotonic()
            response = provider.sample(messages, overrides={
                "max_input_tokens": MAX_RENDERED_INPUT,
                "tokenizer_dir": str(tokenizer_paths[model_arm]),
            })
            elapsed = time.monotonic() - started
            usage = response.get("usage") or {}
            # Store the bridge text verbatim and only a safe error code.
            proposal, parse_error = parse_json_object(response.get("text", ""))
            observed_tokens = usage.get("total_tokens")
            budget.used["qwen_tokens"] += observed_tokens if observed_tokens is not None else 3000
            budget.used["wall_seconds"] += int(elapsed + 0.999)
            timed(directory / "llm-response.json", model=MODELS[model_arm],
                  ok=response.get("ok"), raw_text=response.get("text"),
                  status=response.get("status"), http_attempts=response.get("http_attempts", 0),
                  finish_reason=response.get("finish_reason"), error_code=(response.get("error") or {}).get("code"),
                  usage=usage, wall_seconds=elapsed, latency_ms=response.get("latency_ms"),
                  stage=(response.get("error") or {}).get("stage"),
                  error_type=(response.get("error") or {}).get("type"),
                  sampling_diagnostics=response.get("sampling_diagnostics"),
                  proposal=proposal, parse_error=parse_error)
            if not response.get("ok") or response.get("finish_reason") == "length":
                proposal = None
        else:
            selected = controlled_recipe or rule_preset
            proposal = {"decision": "REQUEST_SHADOW" if selected else "WAIT",
                        "preset_id": selected, "evidence_ids": ids}
            timed(directory / "offline-selection.json", authority=arm,
                  rule=rule.record(), proposal=proposal)
        references = (proposal or {}).get("evidence_ids")
        gain = (proposal or {}).get("expected_gain")
        format_valid = not provider or (
            type(gain) in (int, float) and math.isfinite(gain)
            and (proposal or {}).get("risk") in ("low", "mid", "high")
            and isinstance((proposal or {}).get("reason"), str)
            and bool(proposal["reason"].strip()))
        missing_prior = [key for key in prior_ids if key not in (references or [])
                         ] if isinstance(references, list) else prior_ids
        if (not format_valid or not isinstance(references, list) or not references
                or not all(isinstance(ref, str) and ref in ids for ref in references)
                or missing_prior
                or (proposal or {}).get("decision") != "REQUEST_SHADOW"
                or not budget.remaining("wall_seconds")):
            is_wait = bool(proposal and proposal.get("decision") == "WAIT")
            timed(directory / "proposal-validation.json", status="WAIT" if is_wait else "NOT_ADOPTED",
                  proposal=proposal, parse_error=parse_error, budget=budget.snapshot(),
                  missing_prior_ids=missing_prior, format_valid=format_valid)
            break
        from shadow_tool import ShadowRejected
        try:
            # The model cannot select any rows or override registered epochs.
            admitted = validate_request(
                {"decision": "REQUEST_SHADOW", "preset_id": proposal.get("preset_id"),
                 "epochs": 2, "fit_events": [FIT_EVENT]},
                registered_presets=list(available), released_events=EVENTS,
                gate_events=[EVAL_EVENT], budget=budget)
        except ShadowRejected as error:
            timed(directory / "proposal-validation.json", status="NOT_ADOPTED",
                  reason=error.code, proposal=proposal)
            break
        timed(directory / "proposal-validation.json", status="ADOPTED", permit=admitted,
              cited_ids=references)
        preset = available[admitted["preset_id"]]
        timed(directory / "experiment-config.json", shadow_id=iteration_id,
              task="A", parent=parent.record(), preset=preset, fit_event=FIT_EVENT,
              evaluation_event=EVAL_EVENT, data_qualification_sha256=digest(root / "data-qualification.json"),
              chance_to_promote=False)
        started, cpu = time.monotonic(), time.process_time()
        try:
            candidate = driver.train_candidate(base=parent, fit_samples=samples, preset=preset,
                                               out_dir=directory / "artifacts",
                                               candidate_id="shadow-" + iteration_id,
                                               round_index=heldout["arrival_order"])
        except Exception as error:
            timed(directory / "training-result.json", status="FAILED", exception=type(error).__name__,
                  wall_seconds=time.monotonic() - started, cpu_seconds=time.process_time() - cpu)
            raise
        wall = time.monotonic() - started
        budget.used["wall_seconds"] += int(wall + 0.999)
        if digest(candidate.artifact_path) != candidate.sha256 or digest(parent.artifact_path) != parent.sha256:
            raise RuntimeError("Checkpoint integrity check failed")
        timed(directory / "training-result.json", status="TRAINED", wall_seconds=wall,
              cpu_seconds=time.process_time() - cpu, fit_rows=len(samples), artifact=candidate.record(),
              budget=budget.snapshot())
        shadow = driver.artifact_from_candidate(candidate)
        prediction = predict(driver, shadow, heldout, directory / "scratch")
        metrics = driver.score(prediction=prediction, labels=heldout["labels"], set_name=EVAL_EVENT)
        gate = driver.gate(candidate=metrics, incumbent=incumbent, static=incumbent,
                           support=incumbent["classes"], gate_rule=config["gate_rule"]).record()
        delta = metrics["macro_f1_fixed6"] - incumbent["macro_f1_fixed6"]
        summary = validate_result({
            "shadow_id": iteration_id, "preset_id": preset["preset_id"], "fit_events": [FIT_EVENT],
            "n_fit": len(samples), "heldout_macro_f1": metrics["macro_f1_fixed6"],
            "delta_vs_champion_heldout": delta, "train_seconds": wall, "promotion": "FORBIDDEN",
        }, released_events=EVENTS)
        timed(directory / "evaluation.json", candidate=metrics, incumbent=incumbent,
              delta_macro_f1=delta, strong_rule_shadow_preset=rule_preset, verdict=gate,
              applied_calibration=prediction.extra.get("predict_calibration"),
              training_result_sha256=digest(directory / "training-result.json"),
              gate_kind="SHADOW_RESEARCH_ONLY", gate_rule=config["gate_rule"],
              data_frontier=EVAL_EVENT, summary=summary)
        decision = timed(directory / "decision.json", authority="HARNESS", deployment_action="KEEP",
                         research_decision="RETAIN" if gate["decision"] == "PASS" else "REJECT",
                         evaluation_sha256=digest(directory / "evaluation.json"),
                         reason=gate["reason_code"], champion_before=parent.sha256,
                         champion_after=parent.sha256, budget=budget.snapshot())
        result = timed(directory / "feedback.json", id=iteration_id, preset_id=preset["preset_id"],
                       decision=decision["research_decision"], delta_macro_f1=delta,
                       delta_recall_c4=next(item["actual"] for item in gate["detail"]["conditions"]
                                            if item["id"] == "delta_recall_class4"),
                       gate_failures=gate["detail"].get("failed", []), parent_sha256=parent.sha256,
                       evaluation_sha256=digest(directory / "evaluation.json"),
                       decision_sha256=digest(directory / "decision.json"))
        feedback.append((result, digest(directory / "feedback.json")))
        (directory / "iteration-summary.md").write_text(
            f"# {iteration_id}\n\nA_SIMULATED，真实工业影子训练。\n\n"
            f"配方 {preset['preset_id']}，Macro-F1 变化 {delta:+.6f}。"
            f"研究判断 {decision['research_decision']}，门控依据 {decision['reason']}。"
            "冠军保持原父模型。后续轮次复用本轮反馈并比较尚未尝试的配方。\n",
            encoding="utf-8")
        print(arm, iteration_id, preset["preset_id"], delta, decision["reason"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["Q4", "Q27", "Q4-Q27", "Q27-Q4", "R0", "RECIPE"],
                        required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--rounds", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--authorization", help="Scope and source of the aggregate-evidence grant")
    parser.add_argument("--recipe", help="Registered preset for one offline controlled run")
    parser.add_argument("--continue-chain", action="store_true")
    parser.add_argument("--continuation-attempt", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.arm == "Q4-Q27" and args.rounds < 2:
        parser.error("The mixed schedule requires at least two rounds")
    if args.continue_chain and (args.arm, args.rounds) not in (("Q4", 1), ("Q27", 1), ("Q27-Q4", 2)):
        parser.error("Continuation requires a separately authorized completion schedule")
    if args.arm == "Q27-Q4" and not args.continue_chain:
        parser.error("Q27-Q4 is only available for a separately authorized continuation")
    if args.continuation_attempt != 1 and not args.continue_chain:
        parser.error("--continuation-attempt requires --continue-chain")
    roots = {"Q4": ROOT, "Q4-Q27": ROOT, "Q27-Q4": ROOT, "Q27": ROOT / "comparisons" / "Q27",
             "R0": ROOT / "comparisons" / "R0"}
    if args.arm == "RECIPE":
        if not args.root or not args.recipe or args.rounds != 1:
            parser.error("RECIPE requires --root, --recipe and --rounds 1")
    elif args.recipe:
        parser.error("--recipe is only valid for RECIPE")
    run(args.root or roots[args.arm], args.arm, args.rounds, args.authorization,
        args.recipe, args.continue_chain, args.continuation_attempt)


if __name__ == "__main__":
    main()
