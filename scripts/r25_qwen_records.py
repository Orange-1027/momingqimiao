"""Produce the R25 final-simulation Qwen evidence: 3 tasks x 10 rounds = 30 records.

The script is deliberately split into pure functions (context building, response
parsing, verification) and one thin real-PyTRiO sampler so unit tests can run
without pytrio and without the network.

Isolation contract (R25 section 7):
* Qwen only writes the *explanation* triple (hypothesis / change_summary /
  selection_rationale).  The real decision (WAIT/TRAIN, recipe, KEEP/PROMOTE/
  ROLLBACK, rollback) is copied from the machine-written round record and is
  never taken from the model output.
* The hypothesis is a composition of the pre-registered development plan and the
  evidence visible in that round; it must not be rewritten from the outcome.
* A failed call or an unparsable reply is recorded as incomplete; no template or
  Mock text is ever substituted.

Run with the interpreter that has pytrio (the bridge interpreter):
    <pytrio-python> scripts/r25_qwen_records.py --runs A=<dir> --runs B=<dir> --runs C=<dir> ...

R26 additions (defaults keep the R25 behaviour):
* ``--model-id`` selects the sampled model (default Qwen/Qwen3.8-27B);
* ``--replay-records <records.jsonl>`` reuses the saved ``request.messages`` and
  ``real_decision`` of an existing run (same facts, same field spec) and only
  resamples; the manifest/fields-verification record the source file sha256 and
  each call's source id;
* ``--compact-history N`` (replay only) truncates ``context.own_history`` to the
  last N rounds and rebuilds the prompt: a separate input variant that is never
  mixed into the identical-input comparison.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.8-27B"
SCHEMA = "zhixun.r25-qwen-record/1"
REQUIRED_KEYS = ("hypothesis", "change_summary", "selection_rationale", "confidence")
MAX_TOKENS = 512
TEMPERATURE = 0.0
TOP_P = 1.0
TOP_K = -1
SEED = 0

SYSTEM = ("你是智训引擎 R25 的实验记录员。你只负责解释已经由确定性规则和风险门控完成的"
          "一轮训练/选择，不参与任何动作决策。必须只输出一个 JSON 对象，不要 Markdown，"
          "不要额外字段，不要输出解释文字。")


def load_rounds(folder):
    folder = Path(folder)
    rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_bytes().splitlines() if line.strip()]
    return folder, rows


def _metric(block, primary):
    if not isinstance(block, dict):
        return None
    value = block.get(primary)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


_R27_AUX_KEYS = ("plan", "attached", "weight", "family", "reason")


def _r27_machine_record(decision):
    """Copy the machine-written R27 aux/switch record (read-only, never decided by Qwen)."""
    record = decision.get("r27_decision")
    if not isinstance(record, dict):
        record = decision.get("r27")
    if not isinstance(record, dict):
        return None
    compact = {key: record.get(key) for key in _R27_AUX_KEYS if key in record}
    return compact or None


def _plan_selection_criteria(plans, task, plan):
    """R25/R26 plans carry selection_criteria per task; R27 carries them in context.selection_rules.

    The R27 pre-registered plans file is read-only input, so the pipeline derives the
    task's selection criteria from the registered rules instead of requiring a plan
    rewrite; the original rules are preserved verbatim in the context.
    """
    declared = plan.get("selection_criteria")
    if declared:
        return declared
    rules = (plans.get("context") or {}).get("selection_rules") or {}
    derived = []
    if rules.get(task):
        derived.append("%s: %s" % (task, rules[task]))
    for key in ("switching", "negative_result_policy"):
        if rules.get(key):
            derived.append("%s: %s" % (key, rules[key]))
    return derived


def _round_summary(row):
    decision = row["decision"]
    primary = "macro_f1" if row["task"] == "A" else "rmse"
    public = row.get("public") or {}
    clean = row.get("audit_clean") or {}
    experiment = decision.get("experiment") or {}
    return {
        "round": row["round"],
        "primary_metric": primary,
        "training_action": experiment.get("training_action"),
        "selection_action": experiment.get("selection_action"),
        "reason": decision.get("reason"),
        "candidate_guard_reason": decision.get("candidate_guard_reason"),
        "effective_arm": row.get("effective_arm"),
        "r27_aux": _r27_machine_record(decision),
        "release": {key: row["evidence"].get(key) for key in
                    ("new_fit_rows", "cumulative_fit_rows", "validation_rows",
                     "validation_union_to_date", "train_file_sha256", "validation_file_sha256")},
        "parent_public": {primary: _metric(public.get("parent"), primary)},
        "candidate_public": {primary: _metric(public.get("candidate"), primary)},
        "selected_public": {primary: _metric(public.get("selected"), primary)},
        "parent_clean_audit": {primary: _metric(clean.get("parent"), primary)},
        "candidate_clean_audit": {primary: _metric(clean.get("candidate"), primary)},
        "selected_clean_audit": {primary: _metric(clean.get("selected"), primary)},
        "selected_sha256": row.get("selected_sha256"),
    }


def build_contexts(task, folder, plans):
    folder, rows = load_rounds(folder)
    plan = plans["tasks"][task]
    contexts = []
    history = []
    for row in rows:
        summary = _round_summary(row)
        context = {
            "schema": "zhixun.r25-qwen-context/1",
            "scope": "A_SIMULATED",
            "task": task,
            "round": row["round"],
            "pre_registered_plan": {
                "task_role": plan.get("task_role"),
                "final_arm": plan.get("final_arm"),
                "hypotheses": [item for item in (plan.get("round_hypotheses") or [])
                               if item.get("round") == row["round"]],
                "frozen_constraints": plan.get("frozen_constraints") or [],
                "selection_criteria": _plan_selection_criteria(plans, task, plan),
            },
            "visible_evidence": summary["release"],
            "parent_and_candidate": {
                "parent_public": summary["parent_public"],
                "candidate_public": summary["candidate_public"],
                "parent_clean_audit": summary["parent_clean_audit"],
                "candidate_clean_audit": summary["candidate_clean_audit"],
            },
            "risk_and_decision": {
                "training_action": summary["training_action"],
                "selection_action": summary["selection_action"],
                "candidate_guard_reason": summary["candidate_guard_reason"],
                "reason": summary["reason"],
                "effective_arm": summary["effective_arm"],
                "r27_aux": summary["r27_aux"],
            },
            "own_history": list(history),
            "action_is_fixed": True,
        }
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _prompt(context)},
        ]
        contexts.append({"task": task, "round": row["round"], "context": context,
                         "messages": messages,
                         "real_decision": {
                             "training_action": summary["training_action"],
                             "selection_action": summary["selection_action"],
                             "effective_arm": summary["effective_arm"],
                             "reason": summary["reason"],
                             "candidate_guard_reason": summary["candidate_guard_reason"],
                             "selected_sha256": summary["selected_sha256"],
                             "train_file_sha256": summary["release"]["train_file_sha256"],
                             "validation_file_sha256": summary["release"]["validation_file_sha256"],
                             "r27_aux": summary["r27_aux"],
                         }})
        history.append({"round": summary["round"], "training_action": summary["training_action"],
                        "selection_action": summary["selection_action"],
                        "effective_arm": summary["effective_arm"],
                        "primary_metric": summary["primary_metric"],
                        "selected_public": summary["selected_public"]})
    return contexts


def _prompt(context):
    instruction = (
        "下面给出本轮事前登记计划、本轮可见证据、父/候选指标、真实风险门控与最终动作。"
        "请输出一个 JSON 对象，字段恰好为 hypothesis、change_summary、selection_rationale、confidence。"
        "要求：hypothesis 必须从事前计划与当前可见证据出发说明为何采取该方案，不得写成对结果的复述；"
        "change_summary 必须与真实 actions 一致（WAIT 不得声称训练，TRAIN 必须说明真实配方/强度，"
        "KEEP/PROMOTE/ROLLBACK 必须与真实 selection_action 一致）；"
        "selection_rationale 必须引用给定指标与门控原因解释最终选择；"
        "confidence 是 0 到 1 的小数。每个字段不超过 300 字。")
    return instruction + "\n" + json.dumps(context, ensure_ascii=False, separators=(",", ":"))


def parse_response(text):
    if not isinstance(text, str) or not text.strip():
        return None, "empty_response"
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        return None, "invalid_json:%s" % error.msg
    if not isinstance(value, dict):
        return None, "not_an_object"
    if set(value) != set(REQUIRED_KEYS):
        return None, "schema_mismatch:%s" % sorted(set(value) ^ set(REQUIRED_KEYS))
    for key in ("hypothesis", "change_summary", "selection_rationale"):
        if not isinstance(value[key], str) or not value[key].strip() or len(value[key]) > 300:
            return None, "field_invalid:%s" % key
    confidence = value["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        return None, "field_invalid:confidence"
    return value, None


def verify_record(record):
    """Check that the Qwen explanation is consistent with the real decision."""
    checks = {}
    decision = record["real_decision"]
    parsed = record.get("parsed")
    checks["parsed"] = parsed is not None
    if parsed is None:
        return {"passed": False, "checks": checks,
                "reason": record.get("parse_error") or "no_parsed_output"}
    change = parsed["change_summary"]
    rationale = parsed["selection_rationale"]
    selection_text = change + "\n" + rationale
    action = decision["training_action"]
    selection = decision["selection_action"]
    if action == "WAIT":
        checks["wait_not_described_as_training"] = ("训练" not in change) or ("WAIT" in change) or ("等待" in change)
    else:
        checks["train_described"] = ("训练" in change) or ("TRAIN" in change) or ("续训" in change)
    # The final selection may be stated in change_summary or in selection_rationale;
    # the consistency check covers both fields of the explanation triple.
    if selection == "PROMOTE":
        checks["promote_described"] = any(token in selection_text
                                          for token in ("PROMOTE", "采用候选", "晋升"))
    elif selection == "KEEP":
        checks["keep_described"] = any(token in selection_text
                                       for token in ("KEEP", "保留", "父"))
    elif selection == "ROLLBACK":
        checks["rollback_described"] = any(token in selection_text
                                           for token in ("ROLLBACK", "回滚"))
    checks["rationale_cites_metric"] = any(token in rationale for token in
                                           ("macro", "F1", "rmse", "RMSE", "门控", "guard"))
    primary = record["context"]["parent_and_candidate"]
    checks["hypothesis_present"] = len(parsed["hypothesis"]) >= 20
    passed = all(checks.values())
    return {"passed": passed, "checks": checks,
            "reason": None if passed else "explanation_inconsistent_with_real_decision"}


class PyTrioSampler:
    """Thin in-process PyTRiO sampler; credentials come from the global login only."""

    def __init__(self, model_id=MODEL_ID, timeout_s=120):
        import pytrio
        from pytrio.types import ModelInput, SamplingParams  # noqa: F401
        pytrio.configure(sampling_timeout_seconds=int(max(30, timeout_s)),
                         sampling_first_chunk_timeout_seconds=float(max(10, timeout_s)),
                         sampling_chunk_idle_timeout_seconds=float(max(10, min(60, timeout_s))),
                         request_timeout_seconds=int(max(10, timeout_s)),
                         retry_max_attempts=1, sampling_retry_timeout_seconds=0,
                         log_level="ERROR")
        self._ModelInput = ModelInput
        self._SamplingParams = SamplingParams
        self.client = pytrio.ServiceClient()
        self.model_id = model_id
        self.sampling = self.client.create_sampling_client(model_id)
        self.tokenizer = self.sampling.get_tokenizer()

    def sample(self, messages, max_tokens=MAX_TOKENS):
        from pytrio.types import SamplingParams
        started = time.perf_counter()
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True,
                                                  enable_thinking=False)
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        prompt = self._ModelInput.from_ints(input_ids)
        response = self.sampling.sample(
            prompt, num_samples=1,
            sampling_params=SamplingParams(max_tokens=max_tokens, seed=SEED,
                                           temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K))
        if hasattr(response, "result"):
            response = response.result()
        sequence = response.sequences[0] if response.sequences else None
        output = sequence.text if sequence is not None else ""
        eos = getattr(self.tokenizer, "eos_token", None)
        if isinstance(output, str) and sequence is not None and sequence.stop_reason == "stop" and eos:
            output = output.removesuffix(eos)
        return {"text": output,
                "model_id": self.model_id,
                "finish_reason": getattr(sequence, "stop_reason", None),
                "usage": {"input_tokens": int(getattr(response, "input_tokens", 0)),
                          "output_tokens": int(getattr(response, "output_tokens", 0)),
                          "total_tokens": int(getattr(response, "input_tokens", 0))
                          + int(getattr(response, "output_tokens", 0))},
                "rendered_input_tokens": len(input_ids),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "sampling_params": {"max_tokens": max_tokens, "temperature": TEMPERATURE,
                                    "top_p": TOP_P, "top_k": TOP_K, "seed": SEED,
                                    "enable_thinking": False}}


def _sha256_text(text):
    import hashlib
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deep_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _sha256_json(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def replay_contexts(records_path, compact_history=None):
    """Reuse the saved request messages / real decision; optional history compaction.

    The identical-input comparison must use the stored ``request.messages``
    byte-for-byte (same facts and field spec as the 27B run).  ``compact_history``
    instead truncates ``context.own_history`` to the last N rounds and re-renders
    only the user message via ``_prompt``: that is a separate input variant.
    """
    path = Path(records_path)
    lines = [line for line in path.read_bytes().splitlines() if line.strip()]
    pairs = [(json.loads(line), line) for line in lines]
    if len(pairs) != 30:
        raise ValueError("replay records must contain 30 task-round rows, got %d" % len(pairs))
    pairs.sort(key=lambda pair: (pair[0]["task"], pair[0]["round"]))
    contexts = []
    for row, raw_line in pairs:
        context = _deep_copy(row["context"])
        messages = _deep_copy(row["request"]["messages"])
        input_variant = "full"
        if compact_history is not None:
            limit = max(0, int(compact_history))
            history = context.get("own_history") or []
            context["own_history"] = history[-limit:] if limit else []
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": _prompt(context)}]
            input_variant = "compact-history-%d" % limit
        contexts.append({"task": row["task"], "round": row["round"], "context": context,
                         "messages": messages, "real_decision": row["real_decision"],
                         "input_variant": input_variant,
                         "source_call_id": row["call_id"],
                         "source_record_sha256":
                             "sha256:" + hashlib.sha256(raw_line).hexdigest()})
    source_manifest = None
    manifest_path = path.parent / "manifest.json"
    if manifest_path.exists():
        source_manifest = json.loads(manifest_path.read_bytes())
    input_block = {"mode": "replay_records",
                   "input_variant": contexts[0]["input_variant"],
                   "records_jsonl": str(path), "records_sha256": _sha256(path),
                   "compact_history": compact_history,
                   "run_dirs": (source_manifest or {}).get("run_dirs") or {},
                   "plans_sha256": (source_manifest or {}).get("plans_sha256"),
                   "source_manifest": {
                       "path": str(manifest_path),
                       "model_id": (source_manifest or {}).get("model_id"),
                       "records": (source_manifest or {}).get("records"),
                       "complete": (source_manifest or {}).get("complete")}
                   if source_manifest else None}
    return contexts, input_block


def _fields_verification(records, model_id=MODEL_ID, input_variant="full", replay=False):
    """Per-call matrix: explanation fields present, action consistency, usage."""
    explanation = ("hypothesis", "change_summary", "selection_rationale")
    rows = []
    for record in records:
        parsed = record.get("parsed")
        checks = (record.get("verification") or {}).get("checks") or {}
        present = {key: bool(isinstance(parsed, dict) and isinstance(parsed.get(key), str)
                             and parsed[key].strip()) for key in explanation}
        decision = record["real_decision"]
        rows.append({
            "call_id": record["call_id"], "task": record["task"], "round": record["round"],
            "fields_present": present,
            "confidence_present": bool(isinstance(parsed, dict)
                                       and isinstance(parsed.get("confidence"), (int, float))
                                       and not isinstance(parsed.get("confidence"), bool)),
            "real_action": {"training_action": decision["training_action"],
                            "selection_action": decision["selection_action"],
                            "effective_arm": decision.get("effective_arm")},
            "action_consistent": dict(checks),
            "verification_passed": bool((record.get("verification") or {}).get("passed")),
            "usage": (record.get("qwen") or {}).get("usage"),
            "latency_ms": (record.get("qwen") or {}).get("latency_ms"),
            "attempts": len(record.get("attempts") or []),
        })
    return {"schema": "zhixun.r25-qwen-fields-verification/1",
            "scope": "A_SIMULATED", "model_id": model_id,
            "input_variant": input_variant, "replay": bool(replay), "records": len(rows),
            "fields_present_count": {key: sum(1 for row in rows if row["fields_present"][key])
                                     for key in explanation},
            "confidence_present_count": sum(1 for row in rows if row["confidence_present"]),
            "action_consistent_count": sum(1 for row in rows if row["verification_passed"]),
            "all_passed": all(row["verification_passed"] for row in rows),
            "rows": rows}


def main(args):
    replay_path = getattr(args, "replay_records", None)
    model_id = getattr(args, "model_id", MODEL_ID) or MODEL_ID
    compact_history = getattr(args, "compact_history", None)
    if replay_path:
        if getattr(args, "plans", None) is not None:
            raise ValueError("--plans is not used together with --replay-records")
        contexts, input_block = replay_contexts(replay_path, compact_history)
    else:
        if compact_history is not None:
            raise ValueError("--compact-history requires --replay-records")
        plans = json.loads(args.plans.read_bytes())
        contexts = []
        for task, folder in args.runs.items():
            contexts.extend(build_contexts(task, folder, plans))
        contexts.sort(key=lambda item: (item["task"], item["round"]))
        input_block = {"mode": "run_dirs", "input_variant": "full", "compact_history": None,
                       "run_dirs": {task: str(Path(folder))
                                    for task, folder in args.runs.items()},
                       "plans_sha256": _sha256(args.plans)}
    if len(contexts) != 30:
        raise ValueError("expected 30 task-round contexts, got %d" % len(contexts))
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    retry_failed = int(getattr(args, "retry_failed", 0) or 0)
    sampler = None if args.dry_run else PyTrioSampler(model_id=model_id,
                                                      timeout_s=args.timeout)
    records = []
    with (output / "records.jsonl").open("x", encoding="utf-8") as stream:
        for index, context in enumerate(contexts, 1):
            call_id = "r25-qwen-%s-r%02d" % (context["task"], context["round"])
            input_source = {"mode": input_block["mode"],
                            "input_variant": context.get("input_variant",
                                                         input_block["input_variant"]),
                            "messages_sha256": _sha256_json(context["messages"])}
            if replay_path:
                input_source.update({"records_jsonl": input_block["records_jsonl"],
                                     "records_sha256": input_block["records_sha256"],
                                     "source_call_id": context.get("source_call_id"),
                                     "source_record_sha256": context.get("source_record_sha256")})
            record = {"schema": SCHEMA, "call_id": call_id, "task": context["task"],
                      "round": context["round"], "context": context["context"],
                      "input_source": input_source,
                      "request": {"messages": context["messages"],
                                  "sampling_params": {"max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                                                      "top_p": TOP_P, "top_k": TOP_K, "seed": SEED,
                                                      "enable_thinking": False}},
                      "real_decision": context["real_decision"]}
            attempts = []
            if sampler is not None:
                for attempt in range(1, retry_failed + 2):
                    try:
                        response = sampler.sample(context["messages"])
                    except Exception as error:  # SDK exception text can contain request internals
                        attempts.append({"attempt": attempt, "status": "sdk_call_failed",
                                         "error_type": type(error).__name__,
                                         "message_persisted": False})
                        continue
                    parsed, error = parse_response(response["text"])
                    record["qwen"] = {"model_id": response["model_id"],
                                      "response_raw": response["text"],
                                      "finish_reason": response["finish_reason"],
                                      "usage": response["usage"],
                                      "rendered_input_tokens": response["rendered_input_tokens"],
                                      "latency_ms": response["latency_ms"]}
                    record["parsed"] = parsed
                    record["parse_error"] = error
                    record["verification"] = verify_record(record)
                    passed = parsed is not None and record["verification"]["passed"]
                    attempts.append({"attempt": attempt, "status": "sampled", "passed": passed,
                                     "latency_ms": response["latency_ms"],
                                     "usage": response["usage"],
                                     "parse_error": error,
                                     "verification_passed": record["verification"]["passed"],
                                     "response_sha256": _sha256_text(response["text"])})
                    if passed:
                        break
                if record.get("qwen") is None:
                    record["parsed"] = None
                    record["parse_error"] = "sdk_call_failed"
                    record["verification"] = {"passed": False, "checks": {},
                                              "reason": "sdk_call_failed"}
                record["attempts"] = attempts
                (output / f"{call_id}.json").write_text(
                    json.dumps({key: record[key] for key in
                                ("schema", "call_id", "task", "round", "input_source",
                                 "request", "qwen",
                                 "parsed", "parse_error", "real_decision", "verification",
                                 "attempts")},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            else:
                record["qwen"] = None
                record["parsed"] = None
                record["parse_error"] = "dry_run"
                record["verification"] = {"passed": False, "checks": {}, "reason": "dry_run"}
                record["attempts"] = []
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print("%d/30 %s parsed=%s verified=%s attempts=%d"
                  % (index, call_id, record["parsed"] is not None,
                     record["verification"]["passed"], len(record["attempts"])), flush=True)
    complete = sum(1 for record in records if record["parsed"] is not None
                   and record["verification"]["passed"])
    usage = {"calls": len([record for record in records if record["qwen"]]),
             "complete_records": complete,
             "failed_records": len(records) - complete,
             "total_tokens": sum((record["qwen"] or {}).get("usage", {}).get("total_tokens", 0)
                                 for record in records),
             "prompt_tokens": sum((record["qwen"] or {}).get("usage", {}).get("input_tokens", 0)
                                  for record in records),
             "completion_tokens": sum((record["qwen"] or {}).get("usage", {}).get("output_tokens", 0)
                                      for record in records)}
    verification = _fields_verification(records, model_id=model_id,
                                        input_variant=input_block["input_variant"],
                                        replay=bool(replay_path))
    (output / "fields-verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"schema": "zhixun.r25-qwen-manifest/1", "scope": "A_SIMULATED",
                "model_id": model_id, "records": len(records), "expected_records": 30,
                "complete": complete == 30, "usage": usage,
                "input": {"mode": input_block["mode"],
                          "input_variant": input_block["input_variant"],
                          "records_jsonl": input_block.get("records_jsonl"),
                          "records_sha256": input_block.get("records_sha256"),
                          "compact_history": input_block.get("compact_history"),
                          "run_dirs": input_block.get("run_dirs") or {},
                          "plans_sha256": input_block.get("plans_sha256"),
                          "source_manifest": input_block.get("source_manifest")},
                "tasks": {task: len([record for record in records if record["task"] == task])
                          for task in "ABC"},
                "run_dirs": input_block.get("run_dirs") or {},
                "plans_sha256": input_block.get("plans_sha256"),
                "retry_policy": {"retry_failed": retry_failed,
                                 "max_attempts_per_call": retry_failed + 1},
                "attempts": {
                    "total_sampling_calls": sum(len(record["attempts"]) for record in records),
                    "retried_calls": [{"call_id": record["call_id"],
                                       "attempts": len(record["attempts"])}
                                      for record in records if len(record["attempts"]) > 1],
                    "per_call": [{"call_id": record["call_id"],
                                  "attempts": len(record["attempts"]),
                                  "final_passed": record["verification"]["passed"]}
                                 for record in records]},
                "isolation": {"qwen_decides_training_action": False,
                              "qwen_decides_promotion": False,
                              "actions_copied_from_real_record": True},
                "field_verification": {
                    "native_fields": ["request.messages", "model_id", "response_raw",
                                      "finish_reason", "usage", "latency_ms"],
                    "local_structured_fields": ["hypothesis", "change_summary",
                                                "selection_rationale", "real_decision",
                                                "verification"],
                    "file": "fields-verification.json",
                    "fields_present_count": verification["fields_present_count"],
                    "confidence_present_count": verification["confidence_present_count"],
                    "action_consistent_count": verification["action_consistent_count"],
                    "all_passed": verification["all_passed"],
                    "note": ("PyTRiO sampling returns text/usage/finish_reason; the three R25 "
                             "explanations are requested inside the prompt and stored in the local "
                             "structured record with the consistency checks above.")}}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps(manifest["usage"], ensure_ascii=False))
    if not manifest["complete"] and not args.dry_run:
        raise SystemExit("final Qwen records incomplete: %d/30 verified" % complete)


def _sha256(path):
    import hashlib
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID, dest="model_id",
                        help="PyTRiO model id（默认 %s）" % MODEL_ID)
    parser.add_argument("--runs", nargs="+", action="append", default=None,
                        metavar="TASK=FOLDER",
                        help="TASK=FOLDER；可重复给出三个 --runs，或一次给出多个 TASK=FOLDER")
    parser.add_argument("--plans", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retry-failed", type=int, default=2, dest="retry_failed",
                        help="某组解析/核验失败后，对同一组追加的真实采样重试次数（默认 2）")
    parser.add_argument("--replay-records", type=Path, default=None, dest="replay_records",
                        help="复用已保存 records.jsonl 的 request.messages/real_decision 重新采样")
    parser.add_argument("--compact-history", type=int, default=None, dest="compact_history",
                        help="仅 replay 模式：own_history 截断为最近 N 轮并重建 messages")
    parsed = parser.parse_args()
    if parsed.replay_records is not None:
        if parsed.runs or parsed.plans is not None:
            parser.error("--replay-records does not take --runs/--plans")
        if not parsed.replay_records.exists():
            parser.error("--replay-records not found: %s" % parsed.replay_records)
    else:
        if parsed.compact_history is not None:
            parser.error("--compact-history requires --replay-records")
        if not parsed.runs or parsed.plans is None:
            parser.error("either --replay-records or --runs/--plans is required")
        runs = {}
        for group in parsed.runs:
            for item in group:
                task, _, folder = item.partition("=")
                if task not in ("A", "B", "C") or not folder:
                    parser.error("--runs expects TASK=FOLDER with TASK in A,B,C")
                runs[task] = Path(folder)
        if sorted(runs) != ["A", "B", "C"]:
            parser.error("--runs must provide exactly one folder for each of A, B and C")
        parsed.runs = runs
    main(parsed)
