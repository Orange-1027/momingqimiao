"""P0-3 live experiment: real-gateway evidence-contract validation (R16 B1).

Runs the production decision path against the real PyTRiO gateway:

* computed payloads use the *full* production path
  ``recommend_training(rnd, parent_path, previous, lr)`` with a real checkpoint +
  real public validation projection, so ``public_evidence`` /
  ``evidence_catalog`` / ``strategy_prompt`` / ``strategy_response`` are all the
  production functions;
* archived / frozen variants use the same production payload builder but the
  exact frozen prompt text, sent through the same ``rnd.model`` shim.

Every logical call is appended to the shared ledger before the next one starts.
Batch plans are fixed in ``PLANS`` and never exceed 6 calls per batch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

PLATFORM_MAX_OUTPUT_TOKENS = 512  # host value preserved by the acceptance rounds
LEARNING_RATES = {"A": 0.0003, "B": 0.0003, "C": 0.0002}

PLANS = {
    # Batch 1: fixed (R16-fixed) prompt, real computed evidence, both models.
    "b1": [
        {"model": "4b", "payload_id": "computed-A-r02", "prompt_version": "fixed"},
        {"model": "4b", "payload_id": "computed-B-r02", "prompt_version": "fixed"},
        {"model": "4b", "payload_id": "computed-C-r02", "prompt_version": "fixed"},
        {"model": "27b", "payload_id": "computed-A-r02", "prompt_version": "fixed"},
        {"model": "27b", "payload_id": "computed-B-r02", "prompt_version": "fixed"},
        {"model": "27b", "payload_id": "computed-C-r02", "prompt_version": "fixed"},
    ],
    # Batch 2: frozen R16 prompt on the same payloads (paired comparison).
    "b2": [
        {"model": "4b", "payload_id": "computed-A-r02", "prompt_version": "frozen"},
        {"model": "4b", "payload_id": "computed-B-r02", "prompt_version": "frozen"},
        {"model": "4b", "payload_id": "computed-C-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "computed-A-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "computed-B-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "computed-C-r02", "prompt_version": "frozen"},
    ],
    # Batch 4 (Lead priority): 27B frozen prompt on two real payload families
    # (computed r02 + archived r03), paired with the fixed 27B calls.
    "b4-27b-frozen": [
        {"model": "27b", "payload_id": "computed-A-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "computed-B-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "computed-C-r02", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "archived-A-r03", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "archived-B-r03", "prompt_version": "frozen"},
        {"model": "27b", "payload_id": "archived-C-r03", "prompt_version": "frozen"},
    ],
    # Batch 5: fixed prompt on the same drift-diverse archived payloads (pairs b4).
    "b5-27b-fixed-r03": [
        {"model": "27b", "payload_id": "archived-A-r03", "prompt_version": "fixed"},
        {"model": "27b", "payload_id": "archived-B-r03", "prompt_version": "fixed"},
        {"model": "27b", "payload_id": "archived-C-r03", "prompt_version": "fixed"},
    ],
    # Batch 6 (only if budget allows): 4B frozen prompt, pairs the 4B fixed calls.
    "b6-4b-frozen": [
        {"model": "4b", "payload_id": "computed-A-r02", "prompt_version": "frozen"},
        {"model": "4b", "payload_id": "computed-B-r02", "prompt_version": "frozen"},
        {"model": "4b", "payload_id": "computed-C-r02", "prompt_version": "frozen"},
    ],
}


def read_raw_text(record) -> str:
    path = live.RAW_CALLS / "batch-{}".format(record["batch"]) / \
        "{:02d}_{}.json".format(record["call_seq"], record["label"])
    if not path.is_file():
        return ""
    return str(live.read_json(path).get("gateway_result", {}).get("text") or "")


def summarize(entries):
    def bucket(rows):
        n = len(rows)
        codes = {}
        for row in rows:
            code = row["failure_class"]
            codes[code] = codes.get(code, 0) + 1
        valid = sum(1 for row in rows if row["failure_class"] == "OK")
        gateway_ok = sum(1 for row in rows if row["gateway_ok"])
        json_parsed = sum(1 for row in rows if row["json_valid"])
        invalid_refs = codes.get("INVALID_EVIDENCE_REFERENCES", 0)
        return {
            "n": n,
            "gateway_ok": gateway_ok,
            "valid_decisions": valid,
            "valid_rate": round(valid / n, 4) if n else None,
            "failure_classes": codes,
            "json_parsed": json_parsed,
            "invalid_evidence_references": invalid_refs,
            "invalid_evidence_references_rate": round(invalid_refs / n, 4) if n else None,
            "invalid_evidence_references_rate_of_parsed_json":
                round(invalid_refs / json_parsed, 4) if json_parsed else None,
            "output_tokens_mean": round(sum(row["output_tokens"] for row in rows) / n, 1)
                if n else None,
            "latency_ms_mean": round(sum(row["latency_ms"] for row in rows) / n, 1)
                if n else None,
        }

    summary = {
        "by_prompt_version": {},
        "by_model": {},
        "by_prompt_version_and_model": {},
        "by_dataset": {},
        "overall": bucket(entries),
    }
    for row in entries:
        summary["by_prompt_version"].setdefault(row["prompt_version"], []).append(row)
        summary["by_model"].setdefault(row["model"], []).append(row)
        summary["by_prompt_version_and_model"].setdefault(
            row["prompt_version"] + "/" + row["model"], []).append(row)
        summary["by_dataset"].setdefault(row["dataset"], []).append(row)
    for key in ("by_prompt_version", "by_model", "by_prompt_version_and_model", "by_dataset"):
        summary[key] = {name: bucket(rows) for name, rows in summary[key].items()}
    return summary


def run_one(entry, *, batch, provider_cache):
    fixed = live.load_fixed_strategy()
    frozen_module = live.load_frozen_strategy()
    payload = live.read_json(live.PAYLOAD_DIR / (entry["payload_id"] + ".json"))
    dataset = payload["dataset"]
    prompt_version = entry["prompt_version"]
    model_label = entry["model"]
    model_id = live.MODELS[model_label]
    prompt = payload["prompts"][prompt_version]
    evidence = payload["evidence"]
    allowed = payload["allowed_drift_types"]
    limit = min(1024, PLATFORM_MAX_OUTPUT_TOKENS)
    base = {
        "payload_id": entry["payload_id"],
        "dataset": dataset,
        "round": payload["round"],
        "prompt_version": prompt_version,
        "model": model_label,
        "model_id": model_id,
        "max_tokens_requested": limit,
        "platform_max_output_tokens": PLATFORM_MAX_OUTPUT_TOKENS,
        "evidence_class": payload["evidence_class"],
        "prompt_sha256": payload["prompt_stats"][prompt_version + "_sha256"],
        "prompt_chars": payload["prompt_stats"][prompt_version + "_chars"],
    }
    provider = live.build_provider(
        model_id, max_tokens=limit, thinking=False,
        max_calls=live.MAX_BATCH_CALLS, timeout_s=600)
    rnd = live.RoundShim(
        dataset_key=dataset, round_index=payload["round"], model_name=model_id,
        max_output_tokens=PLATFORM_MAX_OUTPUT_TOKENS,
        validation_path=live.REPO / payload.get(
            "validation_path",
            "outputs/d0-1/baseline/{}/public/validation.jsonl".format(dataset)),
        checkpoint_sha256=payload.get("checkpoint_sha256", "sha256:unavailable"),
        provider=provider, model_id=model_id, batch=batch,
        label_prefix="ec-{}-{}-{}".format(model_label, prompt_version,
                                          entry["payload_id"]),
        payload_id=entry["payload_id"], prompt_version=prompt_version)
    production_path = bool(payload.get("previous_snapshot")) and prompt_version == "fixed"
    entry_record = dict(base, production_path=production_path)
    try:
        if production_path:
            decision, snapshot, seed = fixed.recommend_training(
                rnd, live.REPO / payload["parent_path"],
                payload["previous_snapshot"], payload["learning_rate"])
            record = rnd.records[0]
            text = read_raw_text(record)
            entry_record["evidence_matches_payload"] = (
                decision.get("evidence") == evidence)
            entry_record["decision_origin"] = decision.get("origin")
            entry_record["evidence_ids"] = decision.get("evidence_ids")
            entry_record["drift_type"] = decision.get("drift_type")
            entry_record["action"] = decision.get("action")
            entry_record["receipt"] = {
                key: decision["receipt"].get(key) for key in (
                    "receipt_status", "parse_error", "finish_reason",
                    "output_tokens", "output_at_limit", "reasoning_present",
                    "inline_think", "visible_output_length", "visible_output_sha256",
                    "max_output_tokens_requested", "sdk_requested")}
        else:
            receipt = rnd.model([{"role": "user", "content": prompt}],
                                max_tokens=limit, temperature=0,
                                enable_thinking=False)
            record = rnd.records[0]
            text = receipt.text or ""
            from round_decision import receipt_diagnostic

            diagnostic = receipt_diagnostic(
                receipt, limit,
                parser=lambda value: fixed.strategy_response(value, evidence, allowed),
                request={"max_tokens": limit, "temperature": 0,
                         "enable_thinking": False, "response_format": None})
            entry_record["receipt"] = {
                key: diagnostic.get(key) for key in (
                    "receipt_status", "parse_error", "finish_reason",
                    "output_tokens", "output_at_limit", "reasoning_present",
                    "inline_think", "visible_output_length", "visible_output_sha256",
                    "max_output_tokens_requested", "sdk_requested")}
            entry_record["decision_origin"] = (
                "model" if diagnostic["parse_error"] is None else "invalid_reply")
            entry_record["evidence_matches_payload"] = None
        classification = live.classify_reply(text, record["finish_reason"],
                                             evidence, allowed, fixed)
        frozen_answer, frozen_error = frozen_module.strategy_response(
            text, evidence, allowed)
        entry_record.update({
            "call_seq": record["call_seq"],
            "at": record["at"],
            "gateway_ok": record["ok"],
            "gateway_error": record["error_code"],
            "usage": record["usage"],
            "finish_reason": record["finish_reason"],
            "latency_ms": record["latency_ms"],
            "input_tokens": record["usage"]["input_tokens"],
            "output_tokens": record["usage"]["output_tokens"],
            "text_sha256": record["text_sha256"],
            "text_chars": record["text_chars"],
            "text_preview": text[:200],
            "failure_class": classification["failure_class"],
            "validator_error": classification["validator_error"],
            "parsed_action": classification["answer"],
            "parse_error": classification["validator_error"],
            "json_valid": classification["json_valid"],
            "answer_fields_ok": classification["answer_fields_ok"],
            "action_legal": classification["action_legal"],
            "evidence_references_valid": classification["evidence_references_valid"],
            "answer": classification["answer"],
            "frozen_validator_error": frozen_error,
            "frozen_validator_accepted": frozen_error is None,
        })
    except live.LiveCallError as error:
        record = error.record
        entry_record.update({
            "call_seq": record["call_seq"],
            "at": record["at"],
            "gateway_ok": False,
            "gateway_error": record["error_code"],
            "usage": record["usage"],
            "finish_reason": record["finish_reason"],
            "latency_ms": record["latency_ms"],
            "input_tokens": record["usage"]["input_tokens"],
            "output_tokens": record["usage"]["output_tokens"],
            "text_sha256": record["text_sha256"],
            "text_chars": record["text_chars"],
            "text_preview": "",
            "failure_class": live.failure_from_record(record),
            "validator_error": "gateway_error",
            "parsed_action": None,
            "parse_error": "gateway_error",
            "json_valid": False,
            "answer_fields_ok": False,
            "action_legal": False,
            "evidence_references_valid": False,
            "answer": None,
            "frozen_validator_error": None,
            "frozen_validator_accepted": False,
        })
    return entry_record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--plan", required=True, choices=sorted(PLANS))
    args = parser.parse_args(argv)

    live.assert_live_enabled()
    plan = PLANS[args.plan]
    if len(plan) > live.MAX_BATCH_CALLS:
        raise SystemExit("batch exceeds {} calls".format(live.MAX_BATCH_CALLS))
    if live.used_calls() + len(plan) > live.MAX_LOGICAL_CALLS:
        raise SystemExit("BUDGET_EXHAUSTED: plan needs {} but only {} remain".format(
            len(plan), live.remaining_calls()))
    readiness = live.build_provider(
        live.MODELS["27b"], max_tokens=512, thinking=False, max_calls=1).readiness()
    print("readiness:", json.dumps({key: readiness[key] for key in
                                    ("ready", "live_enabled", "interpreter_present",
                                     "model_id")}, ensure_ascii=False))
    if not readiness["ready"]:
        raise SystemExit("provider not ready: " + json.dumps(readiness, ensure_ascii=False))
    print("plan {}: {} calls; used {}/{}".format(
        args.plan, len(plan), live.used_calls(), live.MAX_LOGICAL_CALLS))

    entries = []
    for entry in plan:
        print("calling", entry, flush=True)
        row = run_one(entry, batch=args.batch, provider_cache={})
        entries.append(row)
        print(json.dumps({key: row[key] for key in (
            "call_seq", "payload_id", "prompt_version", "model", "failure_class",
            "finish_reason", "input_tokens", "output_tokens", "latency_ms")},
            ensure_ascii=False), flush=True)

    summary = summarize(entries)
    result = {
        "schema": "zhixun.r17.qwen.evidence-contract/1",
        "batch": args.batch,
        "plan": args.plan,
        "at": live.utc_now(),
        "platform_max_output_tokens": PLATFORM_MAX_OUTPUT_TOKENS,
        "effective_analysis_max_tokens": min(1024, PLATFORM_MAX_OUTPUT_TOKENS),
        "logical_calls_used": live.used_calls(),
        "remaining_calls": live.remaining_calls(),
        "entries": entries,
        "summary": summary,
    }
    path = live.QROOT / "runs" / "evidence-contract-{}.json".format(args.batch)
    live.write_json(path, result)
    print("wrote", path)
    print(json.dumps(summary["by_prompt_version_and_model"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
