"""DeepSeek offline research adapter: reachability probe + deterministic fallback tests.

There is **no** DeepSeek API key in this runtime environment, so no real
inference is attempted.  This script still produces machine evidence for:

1. endpoint reachability and authentication gating (an unauthenticated request
   is expected to return 401/403 - no competition data is sent);
2. the full deterministic fallback chain of the adapter, exercised against a
   simulated transport (valid JSON, the historical ``WA#`` illegal action,
   empty body, truncated JSON, HTTP 429/500, timeout, connection error).

When the key becomes available in the real run environment:

  $env:DEEPSEEK_API_KEY = "<configured outside the repository>"
  $env:DEEPSEEK_MODEL   = "deepseek-flash"    # or any verified model id
  & $PY .\\scripts\\llm_research\\deepseek_probe.py --real

Evidence: outputs/experiments/llm-harness-ablation/deepseek/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping

import requests

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "experiments" / "llm-harness-ablation" / "deepseek"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_adapters import DeepSeekAdapter  # noqa: E402

# A synthetic decision payload: no project data, no labels, no file paths.
SYNTHETIC_PAYLOAD: Dict[str, Any] = {
    "task": "choose_one_action",
    "task_key": "synthetic",
    "state_id": "synthetic-state-01",
    "event_index": 2,
    "allowed_actions": ["KEEP", "TRAIN"],
    "registered_training_presets": [
        {"preset_id": "recipe-a", "epochs": 5, "description": "synthetic recipe A"},
        {"preset_id": "recipe-b", "epochs": 5, "description": "synthetic recipe B"},
    ],
    "evidence_ids": ["ev-metrics", "ev-history"],
    "evidence_pack": {
        "performance": {"metric": "macro_f1_fixed6", "E2": 0.53,
                        "E0_static": 0.42, "delta": 0.11, "support": 1200,
                        "class4_recall": 0.31},
        "candidate_history": {"candidates": []},
        "budget_remaining": {"candidates_limit": 3, "candidates_used": 1},
        "menu": {"actions": ["KEEP", "TRAIN"],
                 "presets": [{"preset_id": "recipe-a"},
                             {"preset_id": "recipe-b"}]},
    },
    "output_schema": {"decision": "KEEP|TRAIN",
                      "preset_id": "required when TRAIN",
                      "evidence_ids": "subset of evidence_ids",
                      "reason": "one sentence"},
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def reachability_probe(adapter: DeepSeekAdapter) -> Dict[str, Any]:
    """Unauthenticated probe: proves host reachability and auth gating."""

    record: Dict[str, Any] = {"probe": "unauthenticated_reachability",
                              "at": utc(), "endpoint": adapter.base_url,
                              "data_sent": "no evidence payload; empty body probe",
                              "key_present": bool(adapter.key)}
    started = time.perf_counter()
    try:
        response = requests.get(adapter.base_url + "/models", timeout=(5, 20))
        record["http_status"] = response.status_code
        record["latency_s"] = round(time.perf_counter() - started, 3)
        record["body_head"] = response.text[:200]
        record["reachable"] = True
        record["auth_gated"] = response.status_code in (401, 403)
    except Exception as error:  # noqa: BLE001
        record.update({"reachable": False, "latency_s":
                       round(time.perf_counter() - started, 3),
                       "error": "{}: {}".format(type(error).__name__, error)})
    return record


def _fake_response(status: int, body: str):
    class FakeResponse:
        status_code = status
        text = body
        headers: Dict[str, str] = {}

        def json(self):
            return json.loads(body)

    return FakeResponse()


FALLBACK_CASES: List[Dict[str, Any]] = [
    {"case": "legal_keep", "status": 200,
     "body": {"choices": [{"message": {"content": "{\"decision\":\"KEEP\",\"evidence_ids\":[\"ev-metrics\"],\"reason\":\"ok\"}"},
                            "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}},
    {"case": "historical_illegal_action_WA#", "status": 200,
     "body": {"choices": [{"message": {"content": "{\"decision\":\"WA#\",\"reason\":\"connection ok\"}"},
                            "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}}},
    {"case": "empty_content", "status": 200,
     "body": {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}}},
    {"case": "truncated_json", "status": 200,
     "body": {"choices": [{"message": {"content": "{\"decision\": \"TR"},
                            "finish_reason": "length"}],
              "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}}},
    {"case": "rate_limited_429", "status": 429, "body": {"error": "rate limited"}},
    {"case": "server_error_500", "status": 500, "body": {"error": "internal"}},
]


def fallback_chain_tests(adapter: DeepSeekAdapter) -> List[Dict[str, Any]]:
    """Drive the real adapter against a simulated transport (no network)."""

    results: List[Dict[str, Any]] = []
    original_post = requests.post
    original_get = requests.get

    def fake_post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        case = fake_post.case
        if case.get("timeout"):
            raise requests.exceptions.Timeout("simulated timeout")
        if case.get("connection_error"):
            raise requests.exceptions.ConnectionError("simulated connection error")
        return _fake_response(case["status"], json_module_dumps(case["body"]))

    fake_post.case = {}
    requests.post = fake_post
    for case in FALLBACK_CASES + [
            {"case": "timeout", "timeout": True},
            {"case": "connection_error", "connection_error": True}]:
        fake_post.case = case
        adapter.key = "SIMULATED_KEY_FOR_LOCAL_TEST"  # never sent anywhere
        result = adapter.decide(SYNTHETIC_PAYLOAD, "synthetic-state-01")
        record = dict(result.record)
        record.pop("raw_text", None)
        results.append({
            "case": case["case"],
            "http_status": record.get("http_status"),
            "adapter_status": record.get("status"),
            "reason_code": record.get("reason_code"),
            "parsed": result.proposal is not None,
            "proposal_decision": (result.proposal or {}).get("decision"),
            "error": record.get("error"),
        })
    requests.post = original_post
    requests.get = original_get
    adapter.key = ""
    return results


def json_module_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def action_validation_tests() -> List[Dict[str, Any]]:
    """Prove JSON-valid != action-legal, using the unified five-level validator."""

    from research_core import validate_output

    presets = ["recipe-a", "recipe-b"]
    actions = ["KEEP", "TRAIN"]
    ids = ["ev-metrics", "ev-history"]
    state = {"event_id": "synthetic-state-01"}
    proposals = {
        "legal_keep": {"decision": "KEEP", "preset_id": None,
                       "evidence_ids": ["ev-metrics"], "reason": "ok"},
        "historical_illegal_action_WA#": {"decision": "WA#", "reason": "connection ok"},
        "train_unknown_preset": {"decision": "TRAIN", "preset_id": "recipe-z",
                                 "evidence_ids": ["ev-metrics"], "reason": "x"},
        "train_without_preset": {"decision": "TRAIN", "preset_id": None,
                                 "evidence_ids": ["ev-metrics"], "reason": "x"},
        "invented_evidence_id": {"decision": "KEEP", "evidence_ids": ["ev-invented"],
                                 "reason": "x"},
        "empty_evidence": {"decision": "KEEP", "evidence_ids": [], "reason": "x"},
        "missing_reason": {"decision": "KEEP", "evidence_ids": ["ev-metrics"]},
        "keep_with_preset": {"decision": "KEEP", "preset_id": "recipe-a",
                             "evidence_ids": ["ev-metrics"], "reason": "x"},
    }
    rows = []
    for name, proposal in proposals.items():
        validation = validate_output(proposal, state, presets, actions, ids)
        rows.append({"case": name, "json_object": True,
                     "valid": validation["valid"],
                     "codes": validation["codes"],
                     "would_fallback": not validation["valid"]})
    # non-object JSON is also a distinct failure class
    validation = validate_output(["KEEP"], state, presets, actions, ids)
    rows.append({"case": "json_array_not_object", "json_object": False,
                 "valid": validation["valid"], "codes": validation["codes"],
                 "would_fallback": not validation["valid"]})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true",
                        help="also attempt one real inference (needs DEEPSEEK_API_KEY)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    adapter = DeepSeekAdapter()
    started = time.perf_counter()
    result: Dict[str, Any] = {
        "schema": "zxe-deepseek-adapter-check/1.0",
        "at": utc(),
        "key_env": "DEEPSEEK_API_KEY",
        "key_present": bool(adapter.key),
        "model_env": "DEEPSEEK_MODEL",
        "model_id_default": adapter.model,
        "base_url_default": "https://api.deepseek.com",
        "deployment_scope": "OFFLINE RESEARCH ONLY - must not enter the formal image",
        "credentials_policy": "read from environment at runtime; never written to repo/log/artifact",
    }
    result["reachability"] = reachability_probe(adapter)
    result["fallback_chain"] = fallback_chain_tests(adapter)
    result["action_validation"] = action_validation_tests()
    if args.real:
        if not adapter.key:
            result["real_inference"] = {
                "status": "NOT_EXECUTED", "reason_code": "NOT_CONFIGURED_NO_API_KEY",
                "how_to": ("set DEEPSEEK_API_KEY in the actual run environment, then "
                           "re-run with --real; the key is never required in chat")}
        else:
            call = adapter.decide(SYNTHETIC_PAYLOAD, "synthetic-state-01")
            record = dict(call.record)
            record.pop("raw_text", None)
            result["real_inference"] = record
    else:
        result["real_inference"] = {
            "status": "NOT_EXECUTED",
            "reason_code": "SKIPPED_BY_FLAG" if adapter.key else "NOT_CONFIGURED_NO_API_KEY"}
    result["wall_seconds"] = round(time.perf_counter() - started, 3)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(args.out / ("deepseek-check-" + stamp + ".json"), result)
    write_json(args.out / "latest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
