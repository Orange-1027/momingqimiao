"""Phase-A live smoke test for the PyTRiO competition Gateway (Qwen only).

This script ONLY talks to the competition-allowed PyTRiO Gateway. It never
calls DeepSeek or any other external model, and it never loads industrial data:
the payloads below are synthetic decision states written by this file.

Evidence written to:  outputs/experiments/llm-harness-ablation/qwen-runtime/
  smoke/<run_id>/calls/<n>_<model>.json
  smoke/<run_id>/summary.json

Usage (from D:\\zhixun-engine):
  . .\\scripts\\round13_env.ps1
  $env:ZHIXUN_LLM_ENABLE_LIVE = "1"
  & $PY .\\scripts\\llm_research\\smoke_pytrio.py --calls 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "experiments" / "llm-harness-ablation" / "qwen-runtime"

PROVIDER_BASE = {
    "schema": "zxe-native-pytrio/1.0",
    "backend": "native_sdk",
    "enable_thinking": False,
    "max_tokens": 256,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "seed": 0,
    "timeout_s": 120,
    "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
    "interpreter_default": "python",
}

# Synthetic decision state: no project data, no labels, no file paths.
SYNTHETIC_STATE = {
    "task_key": "synthetic-smoke",
    "event_index": 2,
    "performance": {
        "metric": "macro_f1_fixed6",
        "E2": 0.531,
        "E0_static": 0.428,
        "delta": 0.103,
        "support": 1200,
        "class4_recall": 0.31,
        "class1_recall": 0.79,
    },
    "candidate_history": {"candidates": [
        {"candidate_id": "cand-A-1-1", "preset": "recipe-c46", "status": "PROMOTED",
         "gate": "PASS", "effective_event": "event-2"},
    ]},
    "budget_remaining": {"candidates": 2, "promotions": 1},
    "menu": {"actions": ["KEEP", "TRAIN"],
             "presets": [{"preset_id": "recipe-ls", "epochs": 5},
                         {"preset_id": "recipe-c46", "epochs": 5}]},
    "evidence_ids": ["ev-metrics", "ev-history", "ev-budget"],
}

SYSTEM = ("You are an industrial model evolution decision maker. Choose exactly one "
          "action from the allowed set. Only cite given evidence ids. Only choose "
          "registered presets. Output one JSON object and nothing else.")

USER_TEMPLATE = {
    "task": "choose_one_action",
    "allowed_actions": ["KEEP", "TRAIN"],
    "registered_training_presets": ["recipe-ls", "recipe-c46"],
    "evidence_ids": ["ev-metrics", "ev-history", "ev-budget"],
    "evidence_pack": SYNTHETIC_STATE,
    "output_schema": {
        "decision": "KEEP|TRAIN",
        "preset_id": "must come from registered_training_presets (required when TRAIN)",
        "evidence_ids": "subset of evidence_ids",
        "reason": "one sentence",
        "expected_gain": "number",
        "risk": "low|mid|high",
    },
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def make_provider(model_id: str, *, max_calls: int, max_tokens: int,
                  thinking: bool = False) -> NativePyTrioProvider:
    config = dict(PROVIDER_BASE)
    config["model_id"] = model_id
    config["enable_thinking"] = thinking
    config["budget"] = {"max_calls": max_calls, "max_total_tokens": max_tokens}
    return NativePyTrioProvider(
        config=config,
        interpreter=os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python",
    )


def classify_text(text: str) -> dict:
    """Deterministic legality classification of one model response."""

    stripped = (text or "").strip()
    if not stripped:
        return {"json_valid": False, "action_legal": False, "code": "EMPTY"}
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return {"json_valid": False, "action_legal": False, "code": "INVALID_JSON"}
    if not isinstance(value, dict):
        return {"json_valid": True, "action_legal": False, "code": "NOT_OBJECT"}
    action = value.get("decision")
    legal = action in ("KEEP", "TRAIN")
    return {"json_valid": True, "action_legal": legal,
            "code": "OK" if legal else "ILLEGAL_ACTION",
            "decision": action,
            "preset_id": value.get("preset_id"),
            "evidence_ids": value.get("evidence_ids"),
            "reason": value.get("reason")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=2,
                        help="logical calls per model (>=1)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args(argv)
    if not args.calls >= 1:
        print("--calls must be >= 1", file=sys.stderr)
        return 2
    if os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") != "1":
        print("ZHIXUN_LLM_ENABLE_LIVE != 1: refusing to make real calls",
              file=sys.stderr)
        return 3

    models = args.models or ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B"]
    token_budget = 8192 * max(1, args.calls)
    run_id = "smoke-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out / "smoke" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    user = json.dumps(USER_TEMPLATE, ensure_ascii=False, sort_keys=True)
    prompt_bytes = len((SYSTEM + user).encode("utf-8"))
    summary = {
        "run_id": run_id,
        "schema": "zxe-llm-research-smoke/1.0",
        "started_at": utc(),
        "network": "PyTRiO competition Gateway only",
        "evidence_class": "SYNTHETIC_ONLY (no project data leaves the host)",
        "payload_sha256": __import__("hashlib").sha256(
            prompt_bytes and (SYSTEM + user).encode("utf-8")).hexdigest(),
        "prompt_tokens_estimate_upper": estimate_tokens(SYSTEM + user),
        "providers": {},
    }
    failures = 0
    for model_id in models:
        calls = []
        provider = make_provider(model_id, max_calls=args.calls,
                                 max_tokens=token_budget)
        readiness = provider.readiness()
        for index in range(args.calls):
            started = time.perf_counter()
            result = provider.sample([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
            ])
            elapsed = round(time.perf_counter() - started, 3)
            text = str(result.get("text") or "")
            record = {
                "call_index": index + 1,
                "model_id": model_id,
                "at": utc(),
                "latency_s": elapsed,
                "ok": bool(result.get("ok")),
                "status": result.get("status"),
                "finish_reason": result.get("finish_reason"),
                "usage": result.get("usage"),
                "text": text,
                "text_length": len(text),
                "classification": classify_text(text),
                "error": result.get("error"),
                "request_sha256": __import__("hashlib").sha256(
                    (SYSTEM + user).encode("utf-8")).hexdigest(),
            }
            if not record["ok"]:
                failures += 1
            write_json(run_dir / "calls" / "{:02d}_{}.json".format(
                index + 1, model_id.replace("/", "_")), record)
            calls.append(record)
        summary["providers"][model_id] = {
            "readiness": readiness,
            "calls": len(calls),
            "ok_calls": sum(1 for item in calls if item["ok"]),
            "prompt_tokens": sum(int((item.get("usage") or {}).get("input_tokens") or 0)
                                 for item in calls),
            "output_tokens": sum(int((item.get("usage") or {}).get("output_tokens") or 0)
                                 for item in calls),
            "total_tokens": sum(int((item.get("usage") or {}).get("total_tokens") or 0)
                                for item in calls),
            "json_valid_rate": (sum(1 for item in calls
                                    if item["classification"]["json_valid"]) / len(calls)),
            "action_legal_rate": (sum(1 for item in calls
                                      if item["classification"]["action_legal"]) / len(calls)),
            "decisions": [item["classification"].get("decision") for item in calls],
            "mean_latency_s": round(sum(item["latency_s"] for item in calls) / len(calls), 3),
        }
    summary["finished_at"] = utc()
    summary["failures"] = failures
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
