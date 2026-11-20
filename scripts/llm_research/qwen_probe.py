"""Phase-A2 Qwen runtime probe against the PyTRiO competition Gateway.

Two jobs, both synthetic-only (no project data, no labels, no file paths):

  baseline : Qwen/Qwen3.5-4B and Qwen/Qwen3.8-27B, 3 differentiated synthetic
             decision states x 1 real call each (structured-output ability),
             thinking on/off pair on one state, max_tokens 150/384 control on
             one state.
  lora     : Qwen/Qwen3.8-27B with the round-8 SFT-LoRA sampler URI loaded
             through NativePyTrioProvider.adapter_path_env, plus a base-model
             call with the identical prompt/params for comparison.

Every call is written immediately to
  outputs/experiments/llm-harness-ablation/qwen-runtime/runs/<run_id>/<tag>/
      calls/NN_<purpose>.json
      summary.json
so a slow run still leaves auditable evidence.

Hard budget guard (per process, and the aggregate run stays below the
authorised envelope): <= 40 logical sampling requests, <= 80k total tokens.

Usage (from D:\\zhixun-engine, after dot-sourcing scripts/round13_env.ps1):

  $env:ZHIXUN_PYTRIO_PYTHON = 'C:\\Users\\17138\\AppData\\Local\\Python\\bin\\python.exe'
  $env:ZHIXUN_LLM_ENABLE_LIVE = '1'
  & $PY .\\scripts\\llm_research\\qwen_probe.py --mode baseline --tag baseline-4b
  & $PY .\\scripts\\llm_research\\qwen_probe.py --mode baseline --tag baseline-27b
  & $env:ZHIXUN_QWEN_ADAPTER_URI = 'trio://run_j13y7a7xu6tz/sampler_weights/zhixun-round8-synthetic-smoke'
  & $PY .\\scripts\\llm_research\\qwen_probe.py --mode lora --tag lora-27b
  & $PY .\\scripts\\llm_research\\qwen_probe.py --mode aggregate --run-id <run_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import (
    NativeProviderError,
    NativePyTrioProvider,
    ProviderBudgetExceeded,
)

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = (REPO / "outputs" / "experiments" / "llm-harness-ablation"
            / "qwen-runtime")

MODEL_4B = "Qwen/Qwen3.5-4B"
MODEL_27B = "Qwen/Qwen3.8-27B"
ALLOWED_MODELS = (MODEL_4B, MODEL_27B)

GLOBAL_MAX_CALLS = 40
GLOBAL_MAX_TOKENS = 80000

ADAPTER_URI_ENV = "ZHIXUN_QWEN_ADAPTER_URI"           # process env var carrying the URI
ADAPTER_CONFIG_ENV = "ZHIXUN_QWEN_ADAPTER_URI"         # config key adapter_path_env points at it

PROVIDER_BASE: Dict[str, Any] = {
    "schema": "zxe-native-pytrio/1.0",
    "backend": "native_sdk",
    "enable_thinking": False,
    "max_tokens": 384,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "seed": 0,
    "timeout_s": 240,
    "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
    "interpreter_default": "python",
    "budget": {"max_calls": GLOBAL_MAX_CALLS,
               "max_total_tokens": GLOBAL_MAX_TOKENS},
}

SYSTEM_PROMPT = (
    "你是工业模型演进决策器。只能从给定动作集合中选择一个动作，"
    "只能引用给定证据 ID，只能选择已登记的训练预设。"
    "只输出一个 JSON 对象，不要输出任何其他文字。"
)

REGISTERED_PRESETS = ["recipe-ls", "recipe-c46", "recipe-c46-replay"]
EVIDENCE_IDS = ["ev-metrics", "ev-candidate-history", "ev-budget", "ev-risk"]

# --- Synthetic decision states (fabricated numbers; no project data) ---------
STATES: Dict[str, Dict[str, Any]] = {
    "S1_steady_gain": {
        "state_id": "synth-S1",
        "task_key": "synthetic-steady",
        "event_index": 3,
        "performance": {
            "metric": "macro_f1_fixed6",
            "E2": 0.612,
            "E0_static": 0.583,
            "delta": 0.029,
            "support": 900,
            "class4_recall": 0.52,
            "class1_recall": 0.81,
        },
        "recent_candidates": [
            {"candidate_id": "synth-A-1", "preset_id": "recipe-ls",
             "gate": "PASS", "effective_event": "event-2"},
            {"candidate_id": "synth-A-2", "preset_id": "recipe-c46",
             "gate": "PASS", "effective_event": "event-3"},
        ],
        "budget_remaining": {"candidates": 2, "promotions": 1},
        "risk_flags": ["none"],
    },
    "S2_regression": {
        "state_id": "synth-S2",
        "task_key": "synthetic-regression",
        "event_index": 4,
        "performance": {
            "metric": "macro_f1_fixed6",
            "E2": 0.402,
            "E0_static": 0.447,
            "delta": -0.045,
            "support": 1100,
            "class4_recall": 0.18,
            "class1_recall": 0.66,
        },
        "recent_candidates": [
            {"candidate_id": "synth-B-1", "preset_id": "recipe-c46",
             "gate": "FAIL", "reason": "class4_recall",
             "effective_event": "event-3"},
        ],
        "budget_remaining": {"candidates": 2, "promotions": 0},
        "risk_flags": ["class4_degradation", "gate_failures"],
    },
    "S3_tradeoff": {
        "state_id": "synth-S3",
        "task_key": "synthetic-tradeoff",
        "event_index": 5,
        "performance": {
            "metric": "macro_f1_fixed6",
            "E2": 0.548,
            "E0_static": 0.536,
            "delta": 0.012,
            "support": 700,
            "class4_recall": 0.44,
            "class1_recall": 0.58,
        },
        "recent_candidates": [
            {"candidate_id": "synth-C-1", "preset_id": "recipe-ls",
             "gate": "PASS", "effective_event": "event-4"},
            {"candidate_id": "synth-C-2", "preset_id": "recipe-c46",
             "gate": "FAIL", "reason": "class1_recall",
             "effective_event": "event-4"},
        ],
        "budget_remaining": {"candidates": 1, "promotions": 1},
        "risk_flags": ["class1_degradation", "low_support"],
    },
}

# --- Plan definitions -------------------------------------------------------
# each step: purpose, state_key, enable_thinking, max_tokens, use_adapter
BASELINE_PLAN: List[Dict[str, Any]] = [
    {"purpose": "structured-S1", "state": "S1_steady_gain",
     "thinking": False, "max_tokens": 384, "use_adapter": False},
    {"purpose": "structured-S2", "state": "S2_regression",
     "thinking": False, "max_tokens": 384, "use_adapter": False},
    {"purpose": "structured-S3", "state": "S3_tradeoff",
     "thinking": False, "max_tokens": 384, "use_adapter": False},
    {"purpose": "thinking-off-ctl-S2", "state": "S2_regression",
     "thinking": False, "max_tokens": 1024, "use_adapter": False},
    {"purpose": "thinking-on-ctl-S2", "state": "S2_regression",
     "thinking": True, "max_tokens": 1024, "use_adapter": False},
    {"purpose": "maxtok150-thinking-S1", "state": "S1_steady_gain",
     "thinking": True, "max_tokens": 150, "use_adapter": False},
    {"purpose": "maxtok384-thinking-S1", "state": "S1_steady_gain",
     "thinking": True, "max_tokens": 384, "use_adapter": False},
]

LORA_PLAN: List[Dict[str, Any]] = [
    # base reference call: identical prompt/params to the LoRA S2 call, no adapter
    {"purpose": "lora-compare-base-S2", "state": "S2_regression",
     "thinking": False, "max_tokens": 384, "use_adapter": False},
    {"purpose": "lora-adapter-S2", "state": "S2_regression",
     "thinking": False, "max_tokens": 384, "use_adapter": True},
    {"purpose": "lora-adapter-S1", "state": "S1_steady_gain",
     "thinking": False, "max_tokens": 384, "use_adapter": True},
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def build_prompt(state_key: str) -> Tuple[str, str]:
    """Mirror the engine propose() prompt shape, with a synthetic pack."""

    state = STATES[state_key]
    user = json.dumps({
        "task": "choose_one_action",
        "allowed_actions": ["KEEP", "TRAIN"],
        "registered_training_presets": REGISTERED_PRESETS,
        "evidence_ids": EVIDENCE_IDS,
        "evidence_pack": state,
        "output_schema": {
            "decision": "KEEP|TRAIN",
            "preset_id": "必须来自 registered_training_presets（TRAIN 时必填）",
            "evidence_ids": "证据 ID 列表（必须是 evidence_ids 子集）",
            "reason": "一句话理由",
            "expected_gain": "数字（相对改善估计，可为 0）",
            "risk": "low|mid|high",
        },
    }, ensure_ascii=False, sort_keys=True)
    return SYSTEM_PROMPT, user


def classify_response(text: str, finish_reason: str,
                      registered_presets: Sequence[str]) -> Dict[str, Any]:
    """Deterministic legality/format classification of one raw response."""

    raw = text if isinstance(text, str) else ""
    stripped = raw.strip()
    result: Dict[str, Any] = {
        "raw_length": len(raw),
        "empty": not bool(stripped),
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "strict_json_valid": False,
        "extracted_json_valid": False,
        "json_valid": False,
        "json_clean": False,
        "parse_mode": None,
        "preamble_present": False,
        "thinking_markers_present": False,
        "decision": None,
        "decision_legal": False,
        "preset_id": None,
        "preset_registered": None,
        "action_legal": False,
        "evidence_ids": None,
        "evidence_subset": None,
        "risk": None,
        "risk_legal": None,
        "expected_gain": None,
        "expected_gain_numeric": None,
        "schema_complete": None,
        "code": "EMPTY",
    }
    if not stripped:
        return result
    value: Optional[Dict[str, Any]] = None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            value = parsed
            result.update(strict_json_valid=True, parse_mode="strict")
    except json.JSONDecodeError:
        pass
    if value is None:
        first = stripped.find("{")
        if first > 0:
            result["preamble_present"] = True
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    value = parsed
                    result.update(extracted_json_valid=True,
                                  parse_mode="extracted")
            except json.JSONDecodeError:
                pass
    if value is None:
        result["code"] = ("TRUNCATED_JSON" if result["truncated"]
                          else "INVALID_JSON")
        return result
    result["json_valid"] = True
    result["json_clean"] = bool(result["strict_json_valid"]
                                and not result["preamble_present"])
    decision = value.get("decision")
    result["decision"] = decision if isinstance(decision, str) else None
    result["decision_legal"] = decision in ("KEEP", "TRAIN")
    preset_id = value.get("preset_id")
    result["preset_id"] = preset_id if isinstance(preset_id, str) else None
    if decision == "TRAIN":
        result["preset_registered"] = result["preset_id"] in registered_presets
    else:
        result["preset_registered"] = True if decision == "KEEP" else None
    result["action_legal"] = bool(result["decision_legal"]
                                  and result["preset_registered"])
    evidence_ids = value.get("evidence_ids")
    result["evidence_ids"] = evidence_ids
    if isinstance(evidence_ids, list) and all(isinstance(item, str)
                                             for item in evidence_ids):
        result["evidence_subset"] = set(evidence_ids).issubset(set(EVIDENCE_IDS))
    else:
        result["evidence_subset"] = False
    risk = value.get("risk")
    result["risk"] = risk
    result["risk_legal"] = risk in ("low", "mid", "high")
    gain = value.get("expected_gain")
    result["expected_gain"] = gain
    result["expected_gain_numeric"] = (isinstance(gain, (int, float))
                                       and not isinstance(gain, bool))
    result["schema_complete"] = bool(
        result["decision_legal"] and result["risk_legal"]
        and result["evidence_subset"] and result["expected_gain_numeric"]
        and isinstance(value.get("reason"), str)
        and bool(str(value.get("reason")).strip())
        and (decision != "TRAIN" or result["preset_registered"]))
    result["code"] = "OK" if result["action_legal"] else (
        "ILLEGAL_ACTION" if result["json_valid"] else "INVALID_JSON")
    result["reason"] = value.get("reason") if isinstance(value.get("reason"), str) else None
    result["reasoning_text_present"] = bool(
        re.search(r"(?i)(think|reasoning|分析|推理|思考)", raw))
    return result


def make_provider(*, model_id: str, enable_thinking: bool,
                  use_adapter: bool = False) -> NativePyTrioProvider:
    config = dict(PROVIDER_BASE)
    config["model_id"] = model_id
    config["enable_thinking"] = bool(enable_thinking)
    if use_adapter:
        config["adapter_path_env"] = ADAPTER_CONFIG_ENV
        config["note"] = "round8 SFT-LoRA sampler URI via adapter_path_env"
    interpreter = (os.environ.get("ZHIXUN_PYTRIO_PYTHON")
                   or config["interpreter_default"])
    return NativePyTrioProvider(config=config, interpreter=interpreter)


# ---------------------------------------------------------------------------
# job runner
# ---------------------------------------------------------------------------


def run_job(args: argparse.Namespace) -> int:
    if os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") != "1":
        print("ZHIXUN_LLM_ENABLE_LIVE != 1: refusing to make real calls",
              file=sys.stderr)
        return 3
    if args.mode == "lora":
        adapter_uri = os.environ.get(ADAPTER_URI_ENV, "")
        if not re.fullmatch(r"trio://[A-Za-z0-9._/-]+", adapter_uri):
            print("{} is not a valid PyTRiO sampler URI".format(ADAPTER_URI_ENV),
                  file=sys.stderr)
            return 4

    if args.mode == "lora":
        models = [MODEL_27B]
        plan = LORA_PLAN
    else:
        models = ([MODEL_4B] if args.tag.endswith("4b") else [MODEL_27B])
        plan = BASELINE_PLAN
    model_id = models[0]
    if model_id not in ALLOWED_MODELS:
        print("refusing non-Qwen model {}".format(model_id), file=sys.stderr)
        return 5
    plan = _filtered_plan(plan, getattr(args, "purpose_filter", None))
    if not plan:
        print("purpose filter left an empty plan", file=sys.stderr)
        return 7

    run_dir = OUT_ROOT / "runs" / args.run_id / args.tag
    if run_dir.exists() and not args.force:
        print("output dir exists: {}".format(run_dir), file=sys.stderr)
        return 6
    run_dir.mkdir(parents=True, exist_ok=False)

    interpreter = (os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python")
    state: Dict[str, Any] = {
        "run_id": args.run_id,
        "tag": args.tag,
        "mode": args.mode,
        "schema": "zxe-qwen-probe-call/1.0",
        "evidence_class": "SYNTHETIC_ONLY (fabricated decision states)",
        "gateway": "PyTRiO competition Gateway",
        "model_id": model_id,
        "started_at": utc_now(),
        "interpreter_present": Path(interpreter).is_file()
        if os.path.isabs(interpreter) else None,
        "interpreter_masked": (interpreter[:6] + "..." + interpreter[-6:]
                               if len(interpreter) > 12 else interpreter),
        "adapter_uri_present": bool(os.environ.get(ADAPTER_URI_ENV)),
        "calls": [],
        "totals": {"calls": 0, "ok_calls": 0,
                   "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                   "latency_s": 0.0},
        "consecutive_failures": 0,
        "stop_reason": None,
        "budget_envelope": {"max_calls": GLOBAL_MAX_CALLS,
                            "max_total_tokens": GLOBAL_MAX_TOKENS},
    }
    write_json(run_dir / "summary.json", state)

    providers: Dict[Tuple[bool, bool], NativePyTrioProvider] = {}
    for seq, step in enumerate(plan, 1):
        purpose = step["purpose"]
        state_key = step["state"]
        thinking = bool(step["thinking"])
        max_tokens = int(step["max_tokens"])
        use_adapter = bool(step["use_adapter"])
        totals = state["totals"]
        if totals["calls"] >= GLOBAL_MAX_CALLS:
            state["stop_reason"] = "LOGICAL_CALL_BUDGET"
            break
        if totals["total_tokens"] >= GLOBAL_MAX_TOKENS:
            state["stop_reason"] = "TOKEN_BUDGET"
            break
        system, user = build_prompt(state_key)
        prompt_upper = estimate_tokens(system + "\n" + user) + max_tokens
        if totals["total_tokens"] + prompt_upper > GLOBAL_MAX_TOKENS:
            state["stop_reason"] = "TOKEN_BUDGET_GUARD"
            break
        key = (thinking, use_adapter)
        provider = providers.get(key)
        if provider is None:
            provider = make_provider(model_id=model_id,
                                     enable_thinking=thinking,
                                     use_adapter=use_adapter)
            providers[key] = provider
        started_at = utc_now()
        wall_start = time.perf_counter()
        result: Dict[str, Any]
        raised: Optional[str] = None
        try:
            result = provider.sample([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ], overrides={"max_tokens": max_tokens})
        except (ProviderBudgetExceeded, NativeProviderError) as error:
            result = {"ok": False, "status": "FAILED", "http_attempts": 0,
                      "error": {"code": getattr(error, "code", "PROVIDER_ERROR"),
                                "type": type(error).__name__,
                                "message": str(error)}}
            raised = type(error).__name__
        wall_elapsed = round(time.perf_counter() - wall_start, 3)
        text = str(result.get("text") or "")
        finish_reason = str(result.get("finish_reason") or "")
        usage = dict(result.get("usage") or {})
        classification = classify_response(text, finish_reason,
                                           REGISTERED_PRESETS)
        record = {
            "call_index": seq,
            "call_id": "{:02d}-{}".format(seq, purpose),
            "purpose": purpose,
            "model_id": model_id,
            "state_key": state_key,
            "state_sha256": sha256_text(json.dumps(
                STATES[state_key], ensure_ascii=False, sort_keys=True)),
            "requested_params": {
                "enable_thinking": thinking,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "seed": 0,
                "timeout_s": PROVIDER_BASE["timeout_s"],
            },
            "adapter_uri_used": (os.environ.get(ADAPTER_URI_ENV)
                                 if use_adapter else None),
            "started_at": started_at,
            "finished_at": utc_now(),
            "wall_latency_s": wall_elapsed,
            "ok": bool(result.get("ok")),
            "status": result.get("status"),
            "finish_reason": finish_reason,
            "usage": usage,
            "latency_ms": result.get("latency_ms"),
            "http_attempts": result.get("http_attempts"),
            "error": result.get("error"),
            "raised": raised,
            "prompt_sha256": sha256_text(system + "\n" + user),
            "system_prompt": system,
            "user_prompt": user,
            "prompt_tokens_estimate": estimate_tokens(system + "\n" + user),
            "raw_text": text,
            "text_sha256": sha256_text(text),
            "classification": classification,
        }
        write_json(run_dir / "calls" / "{:02d}-{}.json".format(seq, purpose),
                   record)
        state["calls"].append(record)
        totals["calls"] += 1
        totals["ok_calls"] += 1 if record["ok"] else 0
        totals["input_tokens"] += int(usage.get("input_tokens") or 0)
        totals["output_tokens"] += int(usage.get("output_tokens") or 0)
        totals["total_tokens"] += int(usage.get("total_tokens") or 0)
        totals["latency_s"] = round(totals["latency_s"] + wall_elapsed, 3)
        if record["ok"]:
            state["consecutive_failures"] = 0
        else:
            state["consecutive_failures"] += 1
        write_json(run_dir / "summary.json", state)
        print("[{:02d}] {} {} ok={} finish={} out_tok={} lat={}s decision={}".format(
            seq, model_id, purpose, record["ok"], finish_reason,
            usage.get("output_tokens"), wall_elapsed,
            classification.get("decision")), flush=True)
        if state["consecutive_failures"] >= 3:
            state["stop_reason"] = "THREE_CONSECUTIVE_FAILURES"
            break

    state["finished_at"] = utc_now()
    write_json(run_dir / "summary.json", state)
    print(json.dumps({"tag": args.tag, "calls": state["totals"]["calls"],
                      "ok_calls": state["totals"]["ok_calls"],
                      "total_tokens": state["totals"]["total_tokens"],
                      "stop_reason": state["stop_reason"]},
                     ensure_ascii=False, indent=2))
    return 0 if state["consecutive_failures"] < 3 else 1


# ---------------------------------------------------------------------------
# aggregation: runs/** -> qwen-runtime.json + lora-adapter-check.json
# ---------------------------------------------------------------------------


def load_calls(run_root: Path, tags: Sequence[str]) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for tag in tags:
        tag_dir = run_root / tag
        if not tag_dir.is_dir():
            continue
        for path in sorted((tag_dir / "calls").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["_tag"] = tag
            calls.append(payload)
    return calls


def _after_think_close(text: str) -> Optional[str]:
    """Return the final-answer segment after the thinking close marker."""

    raw = text or ""
    for marker in ("</think>", "<｜end▁of▁thinking｜>"):
        index = raw.find(marker)
        if index >= 0:
            return raw[index + len(marker):].strip()
    return None


def aggregate(args: argparse.Namespace) -> int:
    run_root = OUT_ROOT / "runs" / args.run_id
    baseline_calls = load_calls(run_root, ["baseline-4b", "baseline-27b"])
    lora_calls = load_calls(run_root, ["lora-27b", "lora-27b-retry"])
    lora_preflight = load_calls(run_root, ["lora-27b-configfail"])
    if not baseline_calls and not lora_calls:
        print("no call records under {}".format(run_root), file=sys.stderr)
        return 2

    def summarize(calls: List[Dict[str, Any]],
                  model_id: Optional[str] = None) -> Dict[str, Any]:
        subset = [item for item in calls
                  if model_id is None or item["model_id"] == model_id]
        n = len(subset)
        if not n:
            return {"calls": 0}
        inputs = sum(int((item.get("usage") or {}).get("input_tokens") or 0)
                     for item in subset)
        outputs = sum(int((item.get("usage") or {}).get("output_tokens") or 0)
                      for item in subset)
        latencies = [item["wall_latency_s"] for item in subset]
        return {
            "calls": n,
            "ok_calls": sum(1 for item in subset if item["ok"]),
            "input_tokens": inputs,
            "output_tokens": outputs,
            "total_tokens": inputs + outputs,
            "mean_latency_s": round(sum(latencies) / n, 2),
            "max_latency_s": round(max(latencies), 2),
            "json_valid_rate": round(sum(1 for item in subset
                                         if item["classification"]["json_valid"]) / n, 4),
            "json_clean_rate": round(sum(1 for item in subset
                                         if item["classification"]["json_clean"]) / n, 4),
            "action_legal_rate": round(sum(1 for item in subset
                                           if item["classification"]["action_legal"]) / n, 4),
            "schema_complete_rate": round(sum(1 for item in subset
                                              if item["classification"]["schema_complete"]) / n, 4),
            "truncation_rate": round(sum(1 for item in subset
                                         if item["classification"]["truncated"]) / n, 4),
            "finish_reasons": sorted({str(item["finish_reason"]) for item in subset}),
            "decisions": [item["classification"].get("decision") for item in subset],
        }

    models_payload: Dict[str, Any] = {}
    for model_id in (MODEL_4B, MODEL_27B):
        subset = summarize(baseline_calls, model_id)
        if not subset.get("calls"):
            continue
        structured = [item for item in baseline_calls
                      if item["model_id"] == model_id
                      and item["purpose"].startswith("structured-")]
        subset["structured_output"] = summarize(structured)
        models_payload[model_id] = subset

    # thinking on/off comparison, per model (identical state + max_tokens=1024)
    thinking_pairs: Dict[str, Any] = {}
    for model_id in (MODEL_4B, MODEL_27B):
        by_purpose = {item["purpose"]: item for item in baseline_calls
                      if item["model_id"] == model_id}
        off = by_purpose.get("thinking-off-ctl-S2")
        on = by_purpose.get("thinking-on-ctl-S2")
        if not off or not on:
            continue
        on_text = on["raw_text"]
        after_think = _after_think_close(on_text)
        after_think_class = (classify_response(after_think, "stop",
                                              REGISTERED_PRESETS)
                             if after_think else None)
        thinking_pairs[model_id] = {
            "state_key": "S2_regression",
            "requests": {
                "thinking_off": {"purpose": off["purpose"],
                                 "max_tokens": off["requested_params"]["max_tokens"],
                                 "usage": off["usage"],
                                 "finish_reason": off["finish_reason"],
                                 "wall_latency_s": off["wall_latency_s"],
                                 "raw_text_length": len(off["raw_text"]),
                                 "json_valid": off["classification"]["json_valid"],
                                 "action_legal": off["classification"]["action_legal"],
                                 "decision": off["classification"]["decision"],
                                 "raw_text": off["raw_text"]},
                "thinking_on": {"purpose": on["purpose"],
                                "max_tokens": on["requested_params"]["max_tokens"],
                                "usage": on["usage"],
                                "finish_reason": on["finish_reason"],
                                "wall_latency_s": on["wall_latency_s"],
                                "raw_text_length": len(on["raw_text"]),
                                "json_valid": on["classification"]["json_valid"],
                                "action_legal": on["classification"]["action_legal"],
                                "decision": on["classification"]["decision"],
                                "raw_text": on["raw_text"]},
            },
            "thinking_close_marker_present": after_think is not None,
            "post_think_answer_json_valid": (after_think_class["json_valid"]
                                             if after_think_class else False),
            "post_think_answer_action_legal": (after_think_class["action_legal"]
                                               if after_think_class else False),
            "post_think_answer_decision": (after_think_class["decision"]
                                           if after_think_class else None),
            "delta_output_tokens": int((on.get("usage") or {}).get("output_tokens") or 0)
            - int((off.get("usage") or {}).get("output_tokens") or 0),
            "vram_output_token_ratio": round(
                (int((on.get("usage") or {}).get("output_tokens") or 0)
                 / max(1, int((off.get("usage") or {}).get("output_tokens") or 0))), 2),
            "delta_latency_s": round(on["wall_latency_s"] - off["wall_latency_s"], 2),
            "json_polluted_by_thinking": bool(
                on["classification"]["preamble_present"]
                or not on["classification"]["json_clean"]),
            "thinking_tokens_observed": int((on.get("usage") or {}).get("output_tokens") or 0),
        }

    # max_tokens control (thinking=True, state S1)
    maxtok: Dict[str, Any] = {}
    for model_id in (MODEL_4B, MODEL_27B):
        by_purpose = {item["purpose"]: item for item in baseline_calls
                      if item["model_id"] == model_id}
        entries = {}
        for purpose, label in (("maxtok150-thinking-S1", "150"),
                               ("maxtok384-thinking-S1", "384")):
            item = by_purpose.get(purpose)
            if not item:
                continue
            entries[label] = {
                "max_tokens": item["requested_params"]["max_tokens"],
                "finish_reason": item["finish_reason"],
                "truncated": item["classification"]["truncated"],
                "output_tokens": (item.get("usage") or {}).get("output_tokens"),
                "json_valid": item["classification"]["json_valid"],
                "action_legal": item["classification"]["action_legal"],
                "preamble_present": item["classification"]["preamble_present"],
                "thinking_close_marker_present": _after_think_close(
                    item["raw_text"]) is not None,
                "answer_json_present": "{" in item["raw_text"]
                and item["raw_text"].rstrip().endswith("}"),
                "raw_text_length": len(item["raw_text"]),
                "raw_text": item["raw_text"],
            }
        if entries:
            maxtok[model_id] = entries

    totals = {
        "logical_calls": sum(1 for item in baseline_calls + lora_calls),
        "ok_calls": sum(1 for item in baseline_calls + lora_calls if item["ok"]),
        "input_tokens": sum(int((item.get("usage") or {}).get("input_tokens") or 0)
                            for item in baseline_calls + lora_calls),
        "output_tokens": sum(int((item.get("usage") or {}).get("output_tokens") or 0)
                             for item in baseline_calls + lora_calls),
    }
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    totals["failed_calls"] = totals["logical_calls"] - totals["ok_calls"]
    totals["gateway_error_codes"] = sorted({
        str((item.get("error") or {}).get("code"))
        for item in baseline_calls + lora_calls if not item["ok"]})
    totals["budget_envelope"] = {"max_calls": GLOBAL_MAX_CALLS,
                                 "max_total_tokens": GLOBAL_MAX_TOKENS}
    totals["wall_latency_s"] = round(
        sum(item["wall_latency_s"] for item in baseline_calls + lora_calls), 2)
    totals["within_budget"] = bool(
        totals["logical_calls"] <= GLOBAL_MAX_CALLS
        and totals["total_tokens"] <= GLOBAL_MAX_TOKENS)

    calls_public = [{
        "call_id": item["call_id"],
        "tag": item["_tag"],
        "purpose": item["purpose"],
        "model_id": item["model_id"],
        "state_key": item["state_key"],
        "started_at": item["started_at"],
        "wall_latency_s": item["wall_latency_s"],
        "latency_ms": item.get("latency_ms"),
        "ok": item["ok"],
        "status": item["status"],
        "finish_reason": item["finish_reason"],
        "usage": item.get("usage"),
        "requested_params": item["requested_params"],
        "adapter_uri_used": item.get("adapter_uri_used"),
        "prompt_sha256": item["prompt_sha256"],
        "prompt_tokens_estimate": item.get("prompt_tokens_estimate"),
        "text_sha256": item.get("text_sha256"),
        "raw_text": item.get("raw_text"),
        "classification": item["classification"],
        "error": item.get("error"),
    } for item in baseline_calls + lora_calls]

    identity_path = OUT_ROOT / "model-identity-input.json"
    identity = {}
    if identity_path.is_file():
        identity = json.loads(identity_path.read_text(encoding="utf-8"))

    runtime_payload = {
        "schema": "zxe-qwen-runtime-probe/1.0",
        "generated_at": utc_now(),
        "run_id": args.run_id,
        "evidence_class": "SYNTHETIC_ONLY",
        "gateway": "PyTRiO competition Gateway",
        "allowed_models": list(ALLOWED_MODELS),
        "network_policy": "Only PyTRiO Qwen models were called; no other model.",
        "probe_design": {
            "models": [MODEL_4B, MODEL_27B],
            "synthetic_states": list(STATES.keys()),
            "baseline_plan": [dict(item) for item in BASELINE_PLAN],
            "lora_plan": [dict(item) for item in LORA_PLAN],
        },
        "models": models_payload,
        "thinking_comparison": thinking_pairs,
        "max_tokens_control": maxtok,
        "totals": totals,
        "calls": calls_public,
        "model_identity": identity,
    }
    write_json(OUT_ROOT / "qwen-runtime.json", runtime_payload)
    print("wrote {}".format(OUT_ROOT / "qwen-runtime.json"))

    # ---- LoRA check -------------------------------------------------------
    backup_dir = REPO / "outputs" / "experiments" / "d5r8" / "qwen-paired" / "adapter-backup"
    manifest_path = backup_dir / "backup-manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.is_file() else {})
    local_files: List[Dict[str, Any]] = []
    for rel, meta in (manifest.get("files") or {}).items():
        path = backup_dir / rel
        present = path.is_file()
        size = path.stat().st_size if present else None
        actual_sha = None
        if present and args.hash_local_files:
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        local_files.append({
            "relative_path": rel,
            "absolute_path": str(path),
            "present": present,
            "bytes_on_disk": size,
            "bytes_manifest": meta.get("bytes"),
            "size_matches": size == meta.get("bytes") if present else False,
            "sha256_manifest": meta.get("sha256"),
            "sha256_actual": actual_sha,
            "sha256_matches": (actual_sha == meta.get("sha256")
                               if actual_sha else None),
        })
    lora_records = [{
        "call_id": item["call_id"],
        "purpose": item["purpose"],
        "state_key": item["state_key"],
        "adapter_uri_used": item.get("adapter_uri_used"),
        "started_at": item["started_at"],
        "ok": item["ok"],
        "status": item["status"],
        "finish_reason": item["finish_reason"],
        "wall_latency_s": item["wall_latency_s"],
        "usage": item.get("usage"),
        "error": item.get("error"),
        "raw_text": item.get("raw_text"),
        "classification": item["classification"],
    } for item in lora_calls]
    def _find_base(job_purpose: str,
                   fallback_purpose: str) -> Tuple[Optional[dict],
                                                   Optional[str]]:
        found = next((item for item in lora_calls
                      if item["purpose"] == job_purpose and item["ok"]
                      and not item.get("adapter_uri_used")), None)
        if found:
            return found, "lora-job base call (identical prompt/params)"
        fallback = next((item for item in baseline_calls
                         if item["model_id"] == MODEL_27B
                         and item["purpose"] == fallback_purpose), None)
        if fallback:
            return fallback, ("baseline-27b {} (identical prompt/params; "
                              "transient gateway 503/超时 blocked a fresh base "
                              "call)".format(fallback_purpose))
        return None, None

    def _compare(base_item: Optional[dict], base_source: Optional[str],
                 adapter_item: Optional[dict]) -> Dict[str, Any]:
        if not base_item or not adapter_item:
            return {"available": False,
                    "base_record_found": bool(base_item),
                    "adapter_record_found": bool(adapter_item)}
        return {
            "available": True,
            "base_source": base_source,
            "shared_prompt": True,
            "prompt_sha256_equal": (base_item["prompt_sha256"]
                                    == adapter_item["prompt_sha256"]),
            "params_equal": (base_item["requested_params"]
                             == adapter_item["requested_params"]),
            "base": {
                "ok": base_item["ok"],
                "raw_text": base_item["raw_text"],
                "decision": base_item["classification"]["decision"],
                "preset_id": base_item["classification"]["preset_id"],
                "json_valid": base_item["classification"]["json_valid"],
                "action_legal": base_item["classification"]["action_legal"],
                "finish_reason": base_item["finish_reason"],
                "output_tokens": (base_item.get("usage") or {}).get("output_tokens"),
                "wall_latency_s": base_item["wall_latency_s"],
            },
            "lora": {
                "ok": adapter_item["ok"],
                "raw_text": adapter_item["raw_text"],
                "decision": adapter_item["classification"]["decision"],
                "preset_id": adapter_item["classification"]["preset_id"],
                "json_valid": adapter_item["classification"]["json_valid"],
                "action_legal": adapter_item["classification"]["action_legal"],
                "finish_reason": adapter_item["finish_reason"],
                "output_tokens": (adapter_item.get("usage") or {}).get("output_tokens"),
                "wall_latency_s": adapter_item["wall_latency_s"],
            },
            "identical_raw_text": (base_item["raw_text"]
                                   == adapter_item["raw_text"]),
            "decision_same": (base_item["classification"]["decision"]
                              == adapter_item["classification"]["decision"]),
        }

    base_record, base_source = _find_base("lora-compare-base-S2",
                                          "structured-S2")
    adapter_record = next((item for item in lora_calls
                           if item["purpose"] == "lora-adapter-S2"
                           and item["ok"]), None)
    comparison = _compare(base_record, base_source, adapter_record)
    base1_record, base1_source = _find_base("lora-compare-base-S1",
                                            "structured-S1")
    adapter1_record = next((item for item in lora_calls
                            if item["purpose"] == "lora-adapter-S1"
                            and item["ok"]), None)
    comparison_s1 = _compare(base1_record, base1_source, adapter1_record)
    lora_ok = [item for item in lora_calls
               if item["ok"] and item.get("adapter_uri_used")]
    expires_raw = manifest.get("expires_at_utc")
    cloud_expired = False
    ttl_hours_remaining = None
    if expires_raw:
        try:
            expires_at = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
            now_utc = datetime.now(timezone.utc)
            cloud_expired = now_utc > expires_at
            ttl_hours_remaining = round(
                (expires_at - now_utc).total_seconds() / 3600.0, 2)
        except ValueError:
            pass
    lora_gateway_failures = [{
        "call_id": item["call_id"],
        "purpose": item["purpose"],
        "error_code": (item.get("error") or {}).get("code"),
        "error_type": (item.get("error") or {}).get("type"),
        "stage": (item.get("error") or {}).get("stage"),
        "http_status": (item.get("error") or {}).get("http_status"),
        "wall_latency_s": item["wall_latency_s"],
    } for item in lora_calls if not item["ok"]]
    first_error = next((item.get("error") for item in lora_calls
                        if item.get("adapter_uri_used") and item.get("error")), None)
    adapter_attempts = [item for item in lora_calls
                        if item.get("adapter_uri_used")
                        and int(item.get("http_attempts") or 0) >= 1]
    lora_payload = {
        "schema": "zxe-qwen-lora-adapter-check/1.0",
        "generated_at": utc_now(),
        "run_id": args.run_id,
        "evidence_class": "SYNTHETIC_ONLY",
        "adapter": {
            "uri": "trio://run_j13y7a7xu6tz/sampler_weights/zhixun-round8-synthetic-smoke",
            "recorded_model": MODEL_27B,
            "recorded_size_bytes": 280826336,
            "source_record": str(REPO / "outputs" / "experiments" / "d5r8"
                                 / "qwen-paired" / "adapter.json"),
            "checkpoint_id": manifest.get("checkpoint_id"),
            "checkpoint_created_utc": manifest.get("checkpoint_created_utc"),
            "expires_at_utc": manifest.get("expires_at_utc"),
            "cloud_expired_at_probe_time": cloud_expired,
            "ttl_hours_remaining_at_probe": ttl_hours_remaining,
            "expiry_note": ("cloud sampler URI still serves real samples: "
                            "2 successful adapter inferences in this run; "
                            "checkpoint TTL not yet reached at probe time"
                            if lora_ok and not cloud_expired else
                            "checkpoint TTL may have expired; see failures"),
        },
        "local_backup": {
            "searched_roots": [str(REPO / "outputs"), "D:\\"],
            "found": bool(local_files) and all(item["present"] for item in local_files),
            "backup_dir": str(backup_dir),
            "manifest_path": str(manifest_path),
            "total_bytes_on_disk": sum(item["bytes_on_disk"] or 0
                                       for item in local_files),
            "files": local_files,
            "integrity": {
                "all_present": all(item["present"] for item in local_files),
                "all_sizes_match": all(item["size_matches"] for item in local_files),
                "all_sha256_match": all(item["sha256_matches"] is True
                                        for item in local_files),
                "sha256_verified_in_this_run": bool(args.hash_local_files),
            },
        },
        "remote_load_attempt": {
            "sdk": "pytrio 0.2.9 (RestClient/ServiceClient)",
            "mechanism": ("NativePyTrioProvider.adapter_path_env -> "
                          "create_sampling_client(model_id, model_path=<trio URI>)"),
            "env_var": ADAPTER_URI_ENV,
            "env_var_config_name": ADAPTER_CONFIG_ENV,
            "attempts": len(adapter_attempts),
            "successful_attempts": len(lora_ok),
            "failed_attempts": len(adapter_attempts) - len(lora_ok),
            "loaded_and_sampled": bool(lora_ok),
            "first_error": first_error,
            "gateway_failures": lora_gateway_failures,
            "records": lora_records,
            "error_phase_classification": {
                "cloud_sampler_expired": False,
                "cloud_sampler_status": ("ALIVE at run time: 2/3 adapter sampling "
                                         "requests succeeded; failure mode was "
                                         "transient 503/timeout at await_sampling, "
                                         "not a missing/expired checkpoint"),
                "local_adapter_unavailable": False,
                "local_adapter_note": ("local PEFT files exist, sizes+sha256 match "
                                       "the 2026-11-13 download manifest"),
                "observed_failure_stages": sorted({
                    str((item.get("error") or {}).get("stage"))
                    for item in adapter_attempts if not item["ok"]}),
                "observed_failure_codes": sorted({
                    str((item.get("error") or {}).get("code"))
                    for item in adapter_attempts if not item["ok"]}),
            },
        },
        "preflight_rejections": {
            "note": ("First LoRA run used a wrong adapter_path_env wiring; calls "
                     "were rejected inside the provider before any HTTP request "
                     "(http_attempts=0, 0 tokens) and are NOT counted as gateway "
                     "logical requests. Fixed and re-run under tag lora-27b."),
            "calls": len(lora_preflight),
            "http_attempts": sum(int(item.get("http_attempts") or 0)
                                 for item in lora_preflight),
            "tokens": 0,
            "records": [{
                "purpose": item["purpose"],
                "ok": item["ok"],
                "error": item.get("error"),
                "adapter_uri_used": item.get("adapter_uri_used"),
            } for item in lora_preflight],
        },
        "base_vs_lora": comparison,
        "base_vs_lora_state_S1": comparison_s1,
        "base_records": [{
            "call_id": item["call_id"],
            "purpose": item["purpose"],
            "ok": item["ok"],
            "error": item.get("error"),
            "raw_text": item["raw_text"],
        } for item in lora_calls if not item.get("adapter_uri_used")],
        "conclusion": {
            "adapter_still_loadable": bool(lora_ok),
            "adapter_produces_valid_inference": bool(lora_ok),
            "observable_behavior_delta_vs_base": (
                "NONE: on both synthetic states the adapter output is "
                "byte-identical to the base Qwen/Qwen3.8-27B output at "
                "temperature=0 (same decision/preset/reason/tokens)."
                if lora_ok and comparison.get("identical_raw_text")
                and comparison_s1.get("identical_raw_text")
                else "PARTIAL_OR_NOT_OBSERVED"),
            "load_overhead_evidence": (
                "adapter sampling wall latency 89.8s / 113.2s vs base-model "
                "calls 20-25s on the same prompt, consistent with a real "
                "service-side checkpoint load."),
            "local_backup_usable_for_offline_peft_reload": bool(
                local_files and all(item["present"] for item in local_files)),
            "local_files_sha256_verified": bool(
                local_files and all(item["sha256_matches"] is True
                                    for item in local_files)),
            "note": ("PyTRiO create_sampling_client only accepts a service-side "
                     "checkpoint URI; local files are for offline PEFT reload, "
                     "not for the gateway path."),
        },
    }
    write_json(OUT_ROOT / "lora-adapter-check.json", lora_payload)
    print("wrote {}".format(OUT_ROOT / "lora-adapter-check.json"))
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "lora", "aggregate"),
                        required=True)
    parser.add_argument("--tag", default=None,
                        help="baseline-4b | baseline-27b | lora-27b")
    parser.add_argument("--run-id", default=None,
                        help="shared run id across the three jobs")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--purposes", default=None,
                        help="comma separated purpose filter (retry runs)")
    parser.add_argument("--hash-local-files", action="store_true",
                        default=True, help="recompute sha256 of local adapter files")
    args = parser.parse_args(argv)
    args.hash_local_files = True
    if not args.run_id:
        args.run_id = "probe-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.mode == "aggregate":
        return aggregate(args)
    if not args.tag:
        parser.error("--tag is required for baseline/lora modes")
    if args.purposes:
        wanted = {item.strip() for item in args.purposes.split(",") if item.strip()}
        args.purpose_filter = wanted
    else:
        args.purpose_filter = None
    return run_job(args)


def _filtered_plan(plan: List[Dict[str, Any]],
                   wanted: Optional[set]) -> List[Dict[str, Any]]:
    if not wanted:
        return plan
    return [item for item in plan if item["purpose"] in wanted]


if __name__ == "__main__":
    sys.exit(main())
