"""Unified multi-model decision adapters for the Harness 2.0 research branch.

Every adapter receives **exactly the same** ``payload`` dict (identical
evidence, identical action menu, identical evidence-id whitelist) and returns
the same call-record shape, so the comparison is fair by construction.

Adapters
--------
rule_numeric        strongest deployable numeric rule (R11 S1 frozen trigger)
rule_numeric_enhanced  numeric rule allowed to read the same enhanced fields
rule_text           text-only (lexical) rule
qwen                Qwen via the official PyTRiO Gateway (competition-allowed)
qwen_lora           Qwen3.8-27B + the historical SFT-LoRA sampler adapter
deepseek            offline research control (env-injected key; no key -> NOT_CONFIGURED)
qwen5b              identity not confirmed -> deterministic UNAVAILABLE placeholder
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from zhixun_engine.adapters.llm.live_decision import estimate_tokens

from research_core import (OUTPUT_SCHEMA, SYSTEM_PROMPT, canonical, sha256_text,
                           validate_output)

QWEN_MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B")
LORA_ADAPTER_ENV = "ZHIXUN_RESEARCH_LORA_ADAPTER"
DEEPSEEK_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_BASE_ENV = "DEEPSEEK_BASE_URL"
DEEPSEEK_MODEL_ENV = "DEEPSEEK_MODEL"


# ---------------------------------------------------------------------------
# shared parsing / records
# ---------------------------------------------------------------------------
def parse_json_object(text: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    raw = (text or "").strip()
    if not raw:
        return None, "EMPTY_RESPONSE"
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            return None, "NO_JSON_OBJECT"
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as error:
            return None, "JSON_DECODE_ERROR: {}".format(error)
        if isinstance(value, dict):
            return value, "EXTRACTED_FROM_TEXT"
        return None, "NOT_OBJECT"
    if isinstance(value, dict):
        return value, None
    return None, "NOT_OBJECT"


def _base_record(arm: str, kind: str, state_id: str,
                 model_id: Optional[str]) -> Dict[str, Any]:
    return {"arm": arm, "kind": kind, "state_id": state_id,
            "model_id": model_id, "called": False, "network_used": False,
            "status": "NOT_CALLED", "reason_code": None,
            "raw_text": None, "latency_s": None, "usage": None,
            "prompt_sha256": None, "input_token_estimate": None,
            "fallback": False, "fallback_reason": None}


@dataclass
class AdapterResult:
    record: Dict[str, Any]
    proposal: Optional[Dict[str, Any]]


class UnifiedLedger:
    """Same accounting for every arm: calls, tokens, latency, legality."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, record: Mapping[str, Any]) -> None:
        self.rows.append(dict(record))

    def summary(self) -> Dict[str, Any]:
        calls = [row for row in self.rows if row.get("called")]
        usage = [int((row.get("usage") or {}).get("total_tokens") or 0)
                 for row in calls]
        return {
            "logical_calls": len(calls),
            "network_calls": sum(1 for row in calls if row.get("network_used")),
            "prompt_tokens": sum(int((row.get("usage") or {}).get("input_tokens") or 0)
                                 for row in calls),
            "output_tokens": sum(int((row.get("usage") or {}).get("output_tokens") or 0)
                                 for row in calls),
            "total_tokens": sum(usage),
            "mean_latency_s": (round(sum(float(row.get("latency_s") or 0.0)
                                          for row in calls) / len(calls), 3)
                               if calls else None),
            "by_arm": {arm: sum(1 for row in calls if row.get("arm") == arm)
                       for arm in sorted({str(row.get("arm")) for row in calls})},
        }


# ---------------------------------------------------------------------------
# deterministic rule adapters (they read the *same* payload as the models)
# ---------------------------------------------------------------------------
def _perf(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(((payload.get("evidence_pack") or {}).get("performance")) or {})


def _enhanced(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(((payload.get("evidence_pack") or {}).get("enhanced")) or {})


def _menu_presets(payload: Mapping[str, Any]) -> List[str]:
    return [str(item.get("preset_id")) for item in
            payload.get("registered_training_presets") or []]


def _budget(payload: Mapping[str, Any]) -> Dict[str, Any]:
    pack = payload.get("evidence_pack") or {}
    return dict(pack.get("budget_remaining") or {})


def _candidate_history(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    pack = payload.get("evidence_pack") or {}
    return list((pack.get("candidate_history") or {}).get("candidates") or [])


def _train_allowed(payload: Mapping[str, Any], *,
                   horizon_aware: bool) -> tuple[bool, str]:
    budget = _budget(payload)
    used = int(budget.get("candidates_used") or 0)
    limit = budget.get("candidates_limit")
    if limit is not None and used >= int(limit):
        return False, "BUDGET_EXHAUSTED"
    horizon = (_enhanced(payload).get("horizon") or {})
    if horizon:
        remaining = horizon.get("events_remaining")
    else:
        # h0 has no horizon field; the deployable rule knows the registered
        # protocol horizon from the config (round6.scored_horizon=6).
        event_index = int((payload.get("evidence_pack") or {}).get("event_index") or 0)
        remaining = max(0, 6 - event_index)
    if horizon_aware and remaining is not None and int(remaining) < 2:
        return False, "NO_EFFECTIVE_SCORED_EVENT"
    return True, "OK"


def rule_numeric(payload: Mapping[str, Any], *, enhanced: bool) -> Dict[str, Any]:
    """R11 S1 frozen numeric trigger (the strongest deployable rule)."""

    presets = _menu_presets(payload)
    default_preset = presets[0] if presets else None
    performance = _perf(payload)
    e2 = performance.get("E2")
    e0 = performance.get("E0_static")
    class4 = performance.get("class4_recall")
    class1 = performance.get("class1_recall")
    support = performance.get("support") or 0
    allowed, code = _train_allowed(payload, horizon_aware=True)
    event_index = int((payload.get("evidence_pack") or {}).get("event_index") or 0)

    def decision(train: bool, preset: Optional[str], reason: str,
                 reason_code: str) -> Dict[str, Any]:
        return {"decision": "TRAIN" if train and preset else "KEEP",
                "preset_id": preset if train else None,
                "evidence_ids": list(payload.get("evidence_ids") or [])[:1],
                "reason": reason, "expected_gain": 0.0, "risk": "mid",
                "reason_code": reason_code, "source": "RULE_NUMERIC"}

    if not allowed:
        return decision(False, None, "预算/在途候选/视野不允许训练（{}）".format(code), code)
    # r5 opportunity schedule: train after scored events 1 and 4
    scheduled = event_index in (1, 4)
    triggered = []
    if class4 is not None and float(class4) <= 0.50 and int(support) >= 20:
        triggered.append("class4_recall<=0.50")
    if e2 is not None and float(e2) <= 0.62:
        triggered.append("macro_f1<=0.62")
    if class1 is not None and float(class1) <= 0.60:
        triggered.append("class1_precision<=0.60")
    if not scheduled and not triggered:
        return decision(False, None, "规则未触发：无调度点且三条冻结条款均未命中",
                        "NO_TRIGGER")
    preset = default_preset
    if enhanced:
        # H6: the same information the LLM gets, used by a rule instead
        catalog = [item for item in (_enhanced(payload).get("recipe_catalog") or [])]
        ranked = sorted(
            catalog,
            key=lambda item: (
                -1 * float(((item.get("history_prior") or {}).get("gate_pass_rate")) or 0.0),
                -1 * float(((item.get("history_prior") or {}).get("mean_normalised_gain")) or 0.0),
                list(presets).index(item["preset_id"])
                if item.get("preset_id") in presets else 99),
        )
        if ranked and ranked[0].get("preset_id") in presets:
            preset = ranked[0]["preset_id"]
    reason = "调度训练点" if scheduled else "冻结触发：" + ",".join(triggered)
    return decision(True, preset, reason, "SCHEDULED_TRAINING" if scheduled else "TRIGGERED")


def rule_text(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Lexical rule: decides only from textual tokens (labels), never thresholds."""

    presets = _menu_presets(payload)
    pack = payload.get("evidence_pack") or {}
    performance = _perf(payload)
    mis = performance.get("misclassification") or {}
    top = mis.get("top_confusions") or []
    text = json.dumps({k: v for k, v in pack.items() if isinstance(v, str)},
                      ensure_ascii=False)
    allowed, code = _train_allowed(payload, horizon_aware=True)
    if not allowed:
        return {"decision": "KEEP", "preset_id": None,
                "evidence_ids": list(payload.get("evidence_ids") or [])[:1],
                "reason": "文本规则：预算/视野不允许（{}）".format(code),
                "expected_gain": 0.0, "risk": "mid",
                "reason_code": code, "source": "RULE_TEXT"}
    dominant = ""
    if top and isinstance(top[0], Mapping):
        dominant = str(top[0].get("true") or "")
    if "class4" in dominant or "acetaldehyde" in text.lower():
        return {"decision": "TRAIN", "preset_id": presets[0] if presets else None,
                "evidence_ids": list(payload.get("evidence_ids") or [])[:1],
                "reason": "文本规则：误分对文本以 {} 为主导类".format(dominant),
                "expected_gain": 0.0, "risk": "mid",
                "reason_code": "TEXT_CONFUSION_CLASS4", "source": "RULE_TEXT"}
    return {"decision": "KEEP", "preset_id": None,
            "evidence_ids": list(payload.get("evidence_ids") or [])[:1],
            "reason": "文本规则：文本证据未出现乙醛主导混淆",
            "expected_gain": 0.0, "risk": "low",
            "reason_code": "TEXT_NO_SIGNAL", "source": "RULE_TEXT"}


# ---------------------------------------------------------------------------
# Qwen adapters (PyTRiO official gateway only)
# ---------------------------------------------------------------------------
class QwenDecisionAdapter:
    def __init__(self, *, name: str, model_id: str,
                 max_tokens: int = 384, thinking: bool = False,
                 adapter_env: Optional[str] = None,
                 max_calls: int = 256,
                 max_tokens_budget: int = 2_000_000) -> None:
        self.name = name
        self.model_id = model_id
        self.max_tokens = int(max_tokens)
        self.thinking = bool(thinking)
        self.adapter_env = adapter_env
        self._provider = None
        self._max_calls = max_calls
        self._max_tokens_budget = max_tokens_budget

    def _make_provider(self):
        from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

        config = {
            "schema": "zxe-native-pytrio/1.0", "backend": "native_sdk",
            "model_id": self.model_id, "enable_thinking": self.thinking,
            "max_tokens": self.max_tokens, "temperature": 0.0,
            "top_p": 1.0, "top_k": -1, "seed": 0, "timeout_s": 180,
            "budget": {"max_calls": self._max_calls,
                       "max_total_tokens": self._max_tokens_budget},
            "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
            "interpreter_default": os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python",
        }
        if self.adapter_env:
            config["adapter_path_env"] = self.adapter_env
        return NativePyTrioProvider(
            config=config,
            interpreter=os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python")

    @property
    def provider(self):
        if self._provider is None:
            self._provider = self._make_provider()
        return self._provider

    def available(self) -> tuple[bool, str]:
        if os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") != "1":
            return False, "LIVE_CALLS_DISABLED"
        if self.adapter_env and not re.fullmatch(
                r"trio://[A-Za-z0-9._/-]+", os.environ.get(self.adapter_env, "")):
            return False, "LORA_ADAPTER_URI_MISSING"
        return True, "OK"

    def decide(self, payload: Mapping[str, Any], state_id: str) -> AdapterResult:
        record = _base_record(self.name, "qwen", state_id, self.model_id)
        user = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        record["prompt_sha256"] = sha256_text(SYSTEM_PROMPT + "\n" + user)
        record["input_token_estimate"] = estimate_tokens(SYSTEM_PROMPT + user)
        ok, code = self.available()
        if not ok:
            record.update({"status": "BLOCKED", "reason_code": code})
            return AdapterResult(record, None)
        started = time.perf_counter()
        attempts = 0
        result: Dict[str, Any] = {"ok": False}
        transient = {"PROVIDER_UNAVAILABLE", "PROVIDER_TIMEOUT",
                     "PROVIDER_DEGRADED", "PROVIDER_RATE_LIMITED"}
        while attempts < 2:
            attempts += 1
            result = self.provider.sample([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ])
            code = (dict(result.get("error") or {})).get("code")
            if result.get("ok") or code not in transient:
                break
            time.sleep(2.0)
        record["attempts"] = attempts
        record["latency_s"] = round(time.perf_counter() - started, 3)
        record["called"] = True
        record["network_used"] = True
        record["usage"] = result.get("usage")
        record["status"] = result.get("status")
        record["finish_reason"] = result.get("finish_reason")
        text = str(result.get("text") or "")
        record["raw_text"] = text
        if not result.get("ok"):
            record["reason_code"] = (dict(result.get("error") or {})).get("code") \
                or "PROVIDER_DEGRADED"
            record["error"] = result.get("error")
            return AdapterResult(record, None)
        if record["finish_reason"] == "length":
            record["reason_code"] = "JSON_TRUNCATED"
            return AdapterResult(record, None)
        proposal, parse_error = parse_json_object(text)
        record["parse_error"] = parse_error
        if proposal is None:
            record["reason_code"] = "INVALID_JSON"
            return AdapterResult(record, None)
        record["reason_code"] = "OK"
        return AdapterResult(record, proposal)


# ---------------------------------------------------------------------------
# DeepSeek (offline research control only; never in the formal image)
# ---------------------------------------------------------------------------
DEEPSEEK_SYSTEM = (
    "You are an industrial model training decision maker. Choose exactly one "
    "action from allowed_actions. TRAIN requires a preset_id from "
    "registered_training_presets. Cite only evidence_ids you were given. Output "
    "one JSON object and nothing else.")


class DeepSeekAdapter:
    """HTTP adapter with env-injected credentials and deterministic fallback."""

    name = "d0_deepseek_flash"

    def __init__(self) -> None:
        self.base_url = os.environ.get(DEEPSEEK_BASE_ENV, "https://api.deepseek.com").rstrip("/")
        self.model = os.environ.get(DEEPSEEK_MODEL_ENV, "deepseek-flash")
        self.key = os.environ.get(DEEPSEEK_KEY_ENV, "")

    def available(self) -> tuple[bool, str]:
        if not self.key:
            return False, "NOT_CONFIGURED_NO_API_KEY"
        return True, "OK"

    def decide(self, payload: Mapping[str, Any], state_id: str) -> AdapterResult:
        record = _base_record(self.name, "deepseek", state_id, self.model)
        user = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        record["prompt_sha256"] = sha256_text(DEEPSEEK_SYSTEM + "\n" + user)
        record["input_token_estimate"] = estimate_tokens(DEEPSEEK_SYSTEM + user)
        ok, code = self.available()
        if not ok:
            record.update({"status": "BLOCKED", "reason_code": code,
                           "endpoint": self.base_url})
            return AdapterResult(record, None)
        import requests

        started = time.perf_counter()
        try:
            response = requests.post(
                self.base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + self.key,
                         "Content-Type": "application/json"},
                json={"model": self.model, "temperature": 0.0, "max_tokens": 384,
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "system", "content": DEEPSEEK_SYSTEM},
                                   {"role": "user", "content": user}]},
                timeout=(5, 120))
        except Exception as error:  # noqa: BLE001
            import requests as _requests

            if isinstance(error, _requests.exceptions.Timeout):
                code = "PROVIDER_TIMEOUT"
            elif isinstance(error, _requests.exceptions.ConnectionError):
                code = "PROVIDER_UNAVAILABLE"
            else:
                code = "PROVIDER_DEGRADED"
            record.update({"called": True, "network_used": True,
                           "status": "FAILED", "reason_code": code,
                           "latency_s": round(time.perf_counter() - started, 3),
                           "error": "{}: {}".format(type(error).__name__, error)})
            return AdapterResult(record, None)
        record["latency_s"] = round(time.perf_counter() - started, 3)
        record["called"] = True
        record["network_used"] = True
        record["http_status"] = response.status_code
        if response.status_code != 200:
            record.update({"status": "FAILED",
                           "reason_code": {401: "PROVIDER_AUTH_FAILED",
                                           403: "PROVIDER_AUTH_FAILED",
                                           429: "PROVIDER_RATE_LIMITED"}.get(
                                               response.status_code,
                                               "PROVIDER_UNAVAILABLE"),
                           "error_body": response.text[:400]})
            return AdapterResult(record, None)
        data = response.json()
        text = str(((data.get("choices") or [{}])[0].get("message") or {})
                   .get("content") or "")
        record["raw_text"] = text
        usage = dict(data.get("usage") or {})
        record["usage"] = {"input_tokens": usage.get("prompt_tokens"),
                           "output_tokens": usage.get("completion_tokens"),
                           "total_tokens": usage.get("total_tokens")}
        record["status"] = "SAMPLED"
        record["finish_reason"] = ((data.get("choices") or [{}])[0]
                                   .get("finish_reason"))
        if record["finish_reason"] == "length":
            record["reason_code"] = "JSON_TRUNCATED"
            return AdapterResult(record, None)
        proposal, parse_error = parse_json_object(text)
        record["parse_error"] = parse_error
        if proposal is None:
            record["reason_code"] = "INVALID_JSON"
            return AdapterResult(record, None)
        record["reason_code"] = "OK"
        return AdapterResult(record, proposal)


# ---------------------------------------------------------------------------
# unavailable placeholders (never silently substituted)
# ---------------------------------------------------------------------------
class UnavailableAdapter:
    def __init__(self, *, name: str, reason_code: str, detail: str) -> None:
        self.name = name
        self.reason_code = reason_code
        self.detail = detail

    def available(self) -> tuple[bool, str]:
        return False, self.reason_code

    def decide(self, payload: Mapping[str, Any], state_id: str) -> AdapterResult:
        record = _base_record(self.name, "unavailable", state_id, None)
        record.update({"status": "UNAVAILABLE", "reason_code": self.reason_code,
                       "detail": self.detail})
        return AdapterResult(record, None)


# ---------------------------------------------------------------------------
# decision resolution (model proposal -> applied action with fallback)
# ---------------------------------------------------------------------------
def resolve_decision(adapter_result: AdapterResult, payload: Mapping[str, Any],
                     *, state: Mapping[str, Any], fallback_rule: str = "numeric"
                     ) -> Dict[str, Any]:
    """Apply the same five-level validation + deterministic fallback chain."""

    record = adapter_result.record
    presets = _menu_presets(payload)
    allowed_actions = list(payload.get("allowed_actions") or ["KEEP", "TRAIN"])
    evidence_ids = list(payload.get("evidence_ids") or [])
    proposal = adapter_result.proposal
    validation = validate_output(proposal, state, presets, allowed_actions,
                                 evidence_ids)
    applied: Optional[Dict[str, Any]] = proposal if validation["valid"] else None
    if applied is None:
        record["fallback"] = True
        provider_code = record.get("reason_code")
        if proposal is None and provider_code not in (None, "OK"):
            record["fallback_reason"] = provider_code
        else:
            record["fallback_reason"] = (validation["codes"][0]
                                         if validation["codes"]
                                         else provider_code or "NO_PROPOSAL")
        applied = (rule_numeric(payload, enhanced=fallback_rule == "numeric_enhanced")
                   if fallback_rule in ("numeric", "numeric_enhanced")
                   else rule_text(payload))
        applied = dict(applied)
        applied["source"] = "RULE_FALLBACK"
        record["status"] = record.get("status") or "FALLBACK"
    else:
        applied = dict(applied)
        applied["source"] = record.get("arm")
    record["validation"] = validation
    record["decision"] = str(applied.get("decision") or "").upper()
    record["preset_id"] = applied.get("preset_id")
    record["applied"] = applied
    return record
