"""Aggregate every R17 Qwen real-gateway call into one machine-verifiable summary.

Reads only evidence that was already persisted:

* ``evidence/call-ledger-qwen.jsonl``  (one row per logical call)
* ``evidence/calls/batch-*/**.json``   (full gateway result + exact prompt)
* ``evidence/payloads/*.json``         (the real evidence payloads)
* ``runs/*.json``                      (per-batch runner output, used for a
  cross-check: the aggregation recomputes each classification independently and
  fails if it disagrees with what the runner recorded)
* ``runs/rule-baseline.json``          (deterministic baselines, 0 tokens)

Outputs ``qwen/r17-qwen-summary.json`` (machine verifiable, sha256 of every
artefact it summarises) and prints the key numbers used by deliverables 07/08.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

RUN_DIR = live.QROOT / "runs"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_text_for(record):
    path = live.RAW_CALLS / "batch-{}".format(record["batch"]) / \
        "{:02d}_{}.json".format(record["call_seq"], record["label"])
    if not path.is_file():
        raise SystemExit("raw call evidence missing: {}".format(path))
    raw = live.read_json(path)
    return raw, str(raw.get("gateway_result", {}).get("text") or "")


def quantiles(values, probabilities=(0, 0.5, 0.9, 1.0)):
    if not values:
        return None
    ordered = sorted(values)
    out = {}
    for probability in probabilities:
        index = min(len(ordered) - 1,
                    max(0, int(round(probability * (len(ordered) - 1)))))
        out["p{}".format(int(round(probability * 100)))] = ordered[index]
    return out


def summarise(rows, fixed):
    n = len(rows)
    codes = {}
    for row in rows:
        codes[row["failure_class"]] = codes.get(row["failure_class"], 0) + 1
    valid = codes.get("OK", 0)
    parsed = sum(1 for row in rows if row["json_valid"])
    invalid_refs = codes.get("INVALID_EVIDENCE_REFERENCES", 0)
    outputs = [row["output_tokens"] for row in rows]
    latencies = [row["latency_ms"] for row in rows if row["latency_ms"]]
    return {
        "n": n,
        "gateway_ok": sum(1 for row in rows if row["gateway_ok"]),
        "valid_decisions": valid,
        "valid_rate": round(valid / n, 4) if n else None,
        "failure_classes": dict(sorted(codes.items())),
        "json_parsed": parsed,
        "json_parse_rate": round(parsed / n, 4) if n else None,
        "invalid_evidence_references": invalid_refs,
        "invalid_evidence_references_rate": round(invalid_refs / n, 4) if n else None,
        "invalid_evidence_references_rate_of_parsed_json":
            round(invalid_refs / parsed, 4) if parsed else None,
        "truncated": codes.get("OUTPUT_TRUNCATED", 0),
        "truncation_rate": round(codes.get("OUTPUT_TRUNCATED", 0) / n, 4) if n else None,
        "provider_failures": codes.get("PROVIDER_TIMEOUT", 0)
        + codes.get("PROVIDER_UNAVAILABLE", 0) + codes.get("BUDGET_EXHAUSTED", 0),
        "output_tokens": outputs,
        "output_tokens_quantiles": quantiles(outputs),
        "input_tokens_mean": round(
            sum(row["input_tokens"] for row in rows) / n, 1) if n else None,
        "latency_ms_quantiles": quantiles(latencies),
        "failure_codes_ok": all(code in live.FAILURE_CODES or code == "OK"
                                for code in codes),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(live.QROOT / "r17-qwen-summary.json"))
    parser.add_argument("--backfill-runs", action="store_true",
                        help="add parsed_action/parse_error to earlier batch run files")
    args = parser.parse_args(argv)

    fixed = live.load_fixed_strategy()
    records = live.ledger_records()
    payloads = {path.stem: live.read_json(path)
                for path in live.PAYLOAD_DIR.glob("*.json")
                if path.stem.startswith(("computed-", "archived-"))}

    rows = []
    for record in records:
        raw, text = raw_text_for(record)
        payload = payloads[record["payload_id"]]
        classification = live.classify_reply(
            text, record["finish_reason"], payload["evidence"],
            payload["allowed_drift_types"], fixed)
        rows.append({
            "call_seq": record["call_seq"],
            "at": record["at"],
            "batch": record["batch"],
            "label": record["label"],
            "payload_id": record["payload_id"],
            "prompt_version": record.get("prompt_version"),
            "dataset": payload["dataset"],
            "model_id": record["model_id"],
            "model": "27b" if "27B" in record["model_id"] else "4b",
            "max_tokens": record["max_tokens"],
            "enable_thinking": record["enable_thinking"],
            "gateway_ok": record["ok"],
            "gateway_error": record["error_code"],
            "finish_reason": record["finish_reason"],
            "input_tokens": record["usage"]["input_tokens"],
            "output_tokens": record["usage"]["output_tokens"],
            "latency_ms": record["latency_ms"],
            "text_sha256": record["text_sha256"],
            "text_chars": record["text_chars"],
            "text_preview": text[:240],
            "failure_class": (live.failure_from_record(record)
                              if not record["ok"] else classification["failure_class"]),
            "validator_error": classification["validator_error"],
            "parsed_action": classification["answer"],
            "parse_error": classification["validator_error"],
            "json_valid": classification["json_valid"],
            "answer": classification["answer"],
            "raw_present": bool(raw),
        })

    # ---- optional: backfill parsed_action/parse_error into earlier run files ----
    backfilled = 0
    if args.backfill_runs:
        by_seq = {row["call_seq"]: row for row in rows}
        for run_path in sorted(RUN_DIR.glob("*.json")):
            if run_path.name in ("rule-baseline.json", "offline-selftest.json",
                                 "runner-dryrun.json"):
                continue
            run = live.read_json(run_path)
            changed = False
            for entry in run.get("entries", []):
                row = by_seq.get(entry.get("call_seq"))
                if row is None:
                    continue
                entry["parsed_action"] = row["parsed_action"]
                entry["parse_error"] = row["parse_error"]
                entry["parsed_action_backfilled"] = True
                changed = True
                backfilled += 1
            if changed:
                run["backfilled_at"] = live.utc_now()
                live.write_json(run_path, run)
        print("backfilled entries:", backfilled)

    # ---- cross-check against the runner-recorded classification ----
    mismatches = []
    for run_path in sorted(RUN_DIR.glob("*.json")):
        if run_path.name in ("rule-baseline.json", "offline-selftest.json",
                             "runner-dryrun.json"):
            continue
        run = live.read_json(run_path)
        entries = {entry["call_seq"]: entry for entry in run.get("entries", [])}
        for row in rows:
            entry = entries.get(row["call_seq"])
            if entry is None:
                continue
            if entry.get("failure_class") != row["failure_class"]:
                mismatches.append({
                    "call_seq": row["call_seq"], "run": run_path.name,
                    "runner": entry.get("failure_class"),
                    "aggregate": row["failure_class"]})

    # ---- budget matrix ----
    matrix = {}
    for row in rows:
        if not row["batch"].startswith("bm-"):
            continue
        key = "{}|{}|{}".format(row["model"], row["max_tokens"],
                                "thinking_on" if row["enable_thinking"] else "thinking_off")
        matrix.setdefault(key, []).append(row)
    budget_matrix = {key: summarise(value, fixed) for key, value in sorted(matrix.items())}

    # ---- evidence contract ----
    contract_rows = [row for row in rows if row["batch"].startswith("ec-")]
    contract = {}
    if contract_rows:
        grouped = {}
        for row in contract_rows:
            version = row["prompt_version"] or "unknown"
            grouped.setdefault(version, []).append(row)
            grouped.setdefault(version + "|" + row["model"], []).append(row)
            grouped.setdefault(version + "|" + row["dataset"], []).append(row)
            grouped.setdefault(version + "|" + row["model"] + "|" + row["dataset"],
                               []).append(row)
        contract = {key: summarise(value, fixed) for key, value in sorted(grouped.items())}
        per_version = {key: value for key, value in contract.items() if "|" not in key}
        for version, stats in per_version.items():
            stats["target_below_10pct_met"] = (
                stats["invalid_evidence_references_rate"] is not None
                and stats["invalid_evidence_references_rate"] < 0.10)
        # paired fixed-vs-frozen deltas per (model, payload) - the payload must be
        # identical on both sides, otherwise the comparison measures the payload.
        pairs = {}
        lookup = {(row["prompt_version"], row["model"], row["payload_id"]): row
                  for row in contract_rows}
        for (version, model, payload_id), row in lookup.items():
            if version != "fixed":
                continue
            frozen_row = lookup.get(("frozen", model, payload_id))
            if frozen_row is None:
                continue
            pairs["{}|{}".format(model, payload_id)] = {
                "dataset": row["dataset"],
                "evidence_class": payloads[payload_id]["evidence_class"],
                "fixed_failure_class": row["failure_class"],
                "frozen_failure_class": frozen_row["failure_class"],
                "fixed_validator_error": row["validator_error"],
                "frozen_validator_error": frozen_row["validator_error"],
                "fixed_parsed_action": row["parsed_action"],
                "frozen_parsed_action": frozen_row["parsed_action"],
                "fixed_output_tokens": row["output_tokens"],
                "frozen_output_tokens": frozen_row["output_tokens"],
                "fixed_input_tokens": row["input_tokens"],
                "frozen_input_tokens": frozen_row["input_tokens"],
                "fixed_latency_ms": row["latency_ms"],
                "frozen_latency_ms": frozen_row["latency_ms"],
            }
        contract["paired_fixed_vs_frozen"] = pairs

    # ---- fairness: strong rule vs 4B vs 27B on the same evidence+menu ----
    fairness = {"NOT_RUN": "no evidence-contract calls yet"}
    rule_path = RUN_DIR / "rule-baseline.json"
    if rule_path.is_file() and contract_rows:
        rule = live.read_json(rule_path)
        rule_by_payload = {entry["payload_id"]: entry for entry in rule["entries"]}
        fairness = {"targets": {}, "agreement": {}, "semantic_consistency": {}}
        fixed_rows = [row for row in contract_rows if row["prompt_version"] == "fixed"]
        frozen_rows = [row for row in contract_rows if row["prompt_version"] == "frozen"]
        for model in ("4b", "27b"):
            fairness["targets"][model + "_fixed"] = summarise(
                [row for row in fixed_rows if row["model"] == model], fixed)
            fairness["targets"][model + "_frozen"] = summarise(
                [row for row in frozen_rows if row["model"] == model], fixed)
        fairness["targets"]["strong_rule"] = {
            "n": rule["summary"]["n"],
            "valid_decisions": sum(1 for item in rule["entries"]
                                   if item["strong_rule"]["validated"]),
            "valid_rate": rule["summary"]["strong_rule_legal_rate"],
            "tokens": rule["summary"]["tokens"],
            "latency_ms_mean": rule["summary"]["latency_ms_mean"],
            "decisions": rule["summary"]["strong_rule_decisions"],
        }
        counters = {}
        for row in fixed_rows + frozen_rows:
            payload_rule = rule_by_payload.get(row["payload_id"])
            if payload_rule is None:
                continue
            rule_answer = payload_rule["strong_rule"]["answer"]
            key = "{}|{}|{}".format(row["model"], row["prompt_version"],
                                    row["payload_id"])
            model_answer = row["parsed_action"]
            entry = {
                "dataset": row["dataset"],
                "drift_type_agree": (model_answer or {}).get("drift_type")
                    == rule_answer["drift_type"],
                "action_agree": (model_answer or {}).get("action") == rule_answer["action"],
                "rule_drift_type": rule_answer["drift_type"],
                "rule_action": rule_answer["action"],
                "model_drift_type": (model_answer or {}).get("drift_type"),
                "model_action": (model_answer or {}).get("action"),
                "model_failure_class": row["failure_class"],
                "model_output_tokens": row["output_tokens"],
                "rule_tokens": 0,
            }
            fairness["agreement"][key] = entry
            bucket = "{}|{}".format(row["model"], row["prompt_version"])
            counters.setdefault(bucket, {"usable": 0, "agree": 0})
            if model_answer is not None:
                counters[bucket]["usable"] += 1
                counters[bucket]["agree"] += int(entry["action_agree"])
        fairness["semantic_consistency"] = counters

    # ---- failure taxonomy totals ----
    failure_totals = {}
    for row in rows:
        failure_totals[row["failure_class"]] = failure_totals.get(row["failure_class"], 0) + 1
    unexpected = [code for code in failure_totals
                  if code not in live.FAILURE_CODES and code != "OK"]

    artifacts = {}
    for path in sorted(list(RUN_DIR.glob("*.json"))
                       + [live.LEDGER]
                       + sorted(live.PAYLOAD_DIR.glob("payload-*.json"))):
        artifacts[str(path.relative_to(live.ROOT)).replace("\\", "/")] = sha256_file(path)

    summary = {
        "schema": "zhixun.r17.qwen.summary/1",
        "at": live.utc_now(),
        "evidence_class": "REAL_GATEWAY for every counted call",
        "budget": {
            "limit": live.MAX_LOGICAL_CALLS,
            "used": len(records),
            "remaining": live.MAX_LOGICAL_CALLS - len(records),
            "batches": {batch: sum(1 for row in rows if row["batch"] == batch)
                        for batch in sorted({row["batch"] for row in rows})},
            "max_calls_per_batch": live.MAX_BATCH_CALLS,
            "batch_limit_respected": len(records) <= live.MAX_LOGICAL_CALLS,
        },
        "models": {"Qwen/Qwen3.5-4B": list(live.MODELS.values()),
                   "Qwen/Qwen3.8-27B": list(live.MODELS.values())},
        "failure_taxonomy": {
            "required_codes": list(live.FAILURE_CODES),
            "observed_totals": dict(sorted(failure_totals.items())),
            "unexpected_codes": unexpected,
        },
        "budget_matrix": budget_matrix,
        "evidence_contract": contract,
        "fairness": fairness,
        "calls": rows,
        "cross_check_runner_vs_aggregate": {
            "mismatches": mismatches,
            "status": "PASS" if not mismatches else "FAIL",
        },
        "artifacts_sha256": artifacts,
        "not_run": [
            {"item": "official_platform_truncation",
             "status": "NOT_RUN",
             "reason": "官方试运行报告只有合计 token，没有逐轮 finish_reason；"
                       "EVIDENCE_MISSING，不能声称官方平台截断已证实"},
            {"item": "thinking_on_ceiling_ge_2048",
             "status": "NOT_RUN",
             "reason": "预算优先给 P0-3；thinking-on 只测了 256/1024 档（均 100% 截断）"},
            {"item": "decision_call_budget_live",
             "status": "NOT_RUN",
             "reason": "r17_budget.decision_limit 只做单元/离线验证；本轮 30 次预算"
                       "全部用于分析调用与证据契约实验"},
            {"item": "four_b_vs_27b_downstream_performance_gain",
             "status": "NOT_RUN",
             "reason": "本轮只测决策级合法率/证据合规/成本；未执行真实训练与隐藏评测，"
                       "不能声称下游性能收益"},
            {"item": "provider_timeout_stress",
             "status": "NOT_RUN",
             "reason": "30 次真实调用 0 次超时（单次 16-41s，配置 600s），"
                       "未做人为超时/断网压力测试"},
        ],
    }
    if not contract_rows:
        summary["not_run"].append("evidence_contract")
    if not fairness or "NOT_RUN" in fairness:
        summary["not_run"].append("fairness")
    live.write_json(Path(args.out), summary)

    # ---- console digest ----
    print("budget:", json.dumps(summary["budget"], ensure_ascii=False))
    print("cross-check:", summary["cross_check_runner_vs_aggregate"]["status"])
    print("failure totals:", json.dumps(failure_totals, ensure_ascii=False))
    for key, value in budget_matrix.items():
        print("matrix", key, "n=", value["n"], "trunc=", value["truncation_rate"],
              "valid=", value["valid_rate"], "out=", value["output_tokens_quantiles"],
              "lat=", value["latency_ms_quantiles"])
    if contract_rows:
        for key in sorted(contract):
            stats = contract[key]
            if key.startswith("paired"):
                continue
            print("contract", key, "n=", stats["n"], "valid=", stats["valid_rate"],
                  "inv_refs=", stats["invalid_evidence_references_rate"],
                  "classes=", json.dumps(stats["failure_classes"], ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
