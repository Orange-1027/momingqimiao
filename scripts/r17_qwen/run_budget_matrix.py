"""P0-2 live experiment: real-gateway output-budget / truncation matrix.

For each model (Qwen3.5-4B, Qwen3.8-27B) and ``max_tokens`` tier
(256 / 1024 / 2048 / 4096) with thinking off, plus thinking-on probes, one real
logical sampling call is made with the **production strategy prompt** built from
the real computed evidence payload (``computed-A-r02``).

Only the gateway is asked; the production analysis cap
``min(1024, rnd.max_output_tokens)`` is deliberately bypassed here so the real
gateway/output behaviour can be characterised (the production cap is a separate
self-imposed limit audited in deliverable 08).

Reported per cell: finish_reason, truncation, valid JSON, evidence compliance,
output/input tokens, latency, and provider failures.  No credential is logged.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

PAYLOAD_ID = "computed-A-r02"
TIERS = (256, 1024, 2048, 4096)
THINKING_PROBES = (256, 1024)

PLANS = {
    "4b": [{"model": "4b", "max_tokens": tier, "enable_thinking": False}
           for tier in TIERS] + [
        {"model": "4b", "max_tokens": tier, "enable_thinking": True}
        for tier in THINKING_PROBES],
    "27b": [{"model": "27b", "max_tokens": tier, "enable_thinking": False}
            for tier in TIERS] + [
        {"model": "27b", "max_tokens": tier, "enable_thinking": True}
        for tier in THINKING_PROBES],
}


def quantiles(values, probabilities=(0, 0.5, 0.9, 1.0)):
    if not values:
        return None
    ordered = sorted(values)
    result = {}
    for probability in probabilities:
        index = min(len(ordered) - 1, max(0, int(round(probability * (len(ordered) - 1)))))
        result["p{}".format(int(round(probability * 100)))] = ordered[index]
    return result


def bucket(rows):
    n = len(rows)
    truncated = sum(1 for row in rows if row["failure_class"] == "OUTPUT_TRUNCATED")
    valid = sum(1 for row in rows if row["failure_class"] == "OK")
    json_parsed = sum(1 for row in rows if row["json_valid"])
    invalid_refs = sum(1 for row in rows
                       if row["failure_class"] == "INVALID_EVIDENCE_REFERENCES")
    provider_failed = sum(1 for row in rows if not row["gateway_ok"])
    outputs = [row["output_tokens"] for row in rows]
    inputs = [row["input_tokens"] for row in rows]
    latencies = [row["latency_ms"] for row in rows if row["latency_ms"]]
    return {
        "n": n,
        "provider_failed": provider_failed,
        "truncated": truncated,
        "truncation_rate": round(truncated / n, 4) if n else None,
        "valid_complete_json": valid,
        "valid_rate": round(valid / n, 4) if n else None,
        "json_parsed": json_parsed,
        "invalid_evidence_references": invalid_refs,
        "output_tokens": outputs,
        "output_tokens_quantiles": quantiles(outputs),
        "output_tokens_mean": round(statistics.mean(outputs), 1) if outputs else None,
        "input_tokens_mean": round(statistics.mean(inputs), 1) if inputs else None,
        "latency_ms_quantiles": quantiles(latencies),
        "failure_classes": {code: sum(1 for row in rows if row["failure_class"] == code)
                            for code in sorted({row["failure_class"] for row in rows})},
    }


def run_cell(entry, *, batch, payload, fixed):
    model_label = entry["model"]
    model_id = live.MODELS[model_label]
    tier = int(entry["max_tokens"])
    thinking = bool(entry["enable_thinking"])
    prompt = payload["prompts"]["fixed"]
    evidence = payload["evidence"]
    allowed = payload["allowed_drift_types"]
    provider = live.build_provider(
        model_id, max_tokens=tier, thinking=thinking,
        max_calls=live.MAX_BATCH_CALLS, timeout_s=600)
    record = {
        "payload_id": PAYLOAD_ID,
        "dataset": payload["dataset"],
        "round": payload["round"],
        "model": model_label,
        "model_id": model_id,
        "max_tokens": tier,
        "enable_thinking": thinking,
        "prompt_version": "fixed",
        "prompt_sha256": payload["prompt_stats"]["fixed_sha256"],
        "evidence_class": payload["evidence_class"],
    }
    try:
        outcome = live.call_live(
            provider, [{"role": "user", "content": prompt}],
            model_id=model_id, max_tokens=tier, thinking=thinking,
            label="bm-{}-{}-{}".format(model_label, tier, "on" if thinking else "off"),
            batch=batch, payload_id=PAYLOAD_ID, prompt_version="fixed",
            extra={"max_tokens_tier": tier, "thinking": thinking})
        call, result = outcome["record"], outcome["result"]
        text = str(result.get("text") or "")
        classification = live.classify_reply(text, call["finish_reason"],
                                             evidence, allowed, fixed)
        record.update({
            "call_seq": call["call_seq"],
            "at": call["at"],
            "gateway_ok": call["ok"],
            "gateway_error": call["error_code"],
            "usage": call["usage"],
            "finish_reason": call["finish_reason"],
            "latency_ms": call["latency_ms"],
            "input_tokens": call["usage"]["input_tokens"],
            "output_tokens": call["usage"]["output_tokens"],
            "output_at_limit": call["usage"]["output_tokens"] >= tier,
            "text_sha256": call["text_sha256"],
            "text_chars": call["text_chars"],
            "text_preview": text[:240],
            "think_tag_present": classification["think_tag_present"],
            "failure_class": classification["failure_class"],
            "validator_error": classification["validator_error"],
            "json_valid": classification["json_valid"],
            "evidence_references_valid": classification["evidence_references_valid"],
            "action_legal": classification["action_legal"],
            "answer": classification["answer"],
            "sampling_diagnostics": result.get("sampling_diagnostics"),
        })
    except live.LiveCallError as error:
        call = error.record
        record.update({
            "call_seq": call["call_seq"],
            "at": call["at"],
            "gateway_ok": False,
            "gateway_error": call["error_code"],
            "usage": call["usage"],
            "finish_reason": call["finish_reason"],
            "latency_ms": call["latency_ms"],
            "input_tokens": call["usage"]["input_tokens"],
            "output_tokens": call["usage"]["output_tokens"],
            "output_at_limit": False,
            "text_sha256": call["text_sha256"],
            "text_chars": call["text_chars"],
            "text_preview": "",
            "think_tag_present": False,
            "failure_class": live.failure_from_record(call),
            "validator_error": "gateway_error",
            "json_valid": False,
            "evidence_references_valid": False,
            "action_legal": False,
            "answer": None,
            "sampling_diagnostics": None,
        })
    return record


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
    payload = live.read_json(live.PAYLOAD_DIR / (PAYLOAD_ID + ".json"))
    fixed = live.load_fixed_strategy()
    print("plan {}: {} calls; used {}/{}".format(
        args.plan, len(plan), live.used_calls(), live.MAX_LOGICAL_CALLS), flush=True)

    rows = []
    for entry in plan:
        print("calling", entry, flush=True)
        row = run_cell(entry, batch=args.batch, payload=payload, fixed=fixed)
        rows.append(row)
        print(json.dumps({key: row[key] for key in (
            "call_seq", "model", "max_tokens", "enable_thinking", "finish_reason",
            "output_tokens", "input_tokens", "failure_class", "latency_ms")},
            ensure_ascii=False), flush=True)

    summary = {}
    for row in rows:
        key = "{}|{}|{}".format(row["model"], row["max_tokens"],
                                "thinking_on" if row["enable_thinking"] else "thinking_off")
        summary.setdefault(key, []).append(row)
    summary = {key: bucket(value) for key, value in summary.items()}
    result = {
        "schema": "zhixun.r17.qwen.budget-matrix/1",
        "batch": args.batch,
        "plan": args.plan,
        "at": live.utc_now(),
        "payload_id": PAYLOAD_ID,
        "payload_evidence_class": payload["evidence_class"],
        "prompt_sha256": payload["prompt_stats"]["fixed_sha256"],
        "logical_calls_used": live.used_calls(),
        "remaining_calls": live.remaining_calls(),
        "entries": rows,
        "summary": summary,
    }
    path = live.QROOT / "runs" / "budget-matrix-{}.json".format(args.batch)
    live.write_json(path, result)
    print("wrote", path)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
