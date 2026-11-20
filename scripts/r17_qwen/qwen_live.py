"""R17 Qwen real PyTRiO gateway harness: budget ledger, live calls, production rnd shim.

Hard rules encoded here
-----------------------
* At most ``MAX_LOGICAL_CALLS``=30 logical sampling calls in this round (4B+27B
  combined).  Every call is appended to
  ``outputs/experiments/r17-performance-efficiency/qwen/evidence/call-ledger-qwen.jsonl``
  immediately after the bridge returns and *before* the next one may start.
* A single batch may not exceed ``MAX_BATCH_CALLS``=6 calls.
* Live sampling is refused unless ``ZHIXUN_LLM_ENABLE_LIVE=1``.
* Credentials never enter this process: the PyTRiO SDK loads the global login
  inside the bridge interpreter.  This module never reads
  ``~/.pytrio/config.toml`` and never writes any credential to an evidence file.
* Only the two competition-allowed models are addressable.

The ``RoundShim`` reproduces the subset of the official SDK 1.0.4 ``Round``
contract that ``platform_sdk/training_strategy.py`` and
``platform_sdk/round_decision.py`` rely on (``rnd.model`` option allow-list and
``1 <= max_tokens <= rnd.max_output_tokens`` enforcement), so a production
recommendation can be executed against the real gateway without the competition
host.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "platform_sdk") not in sys.path:
    sys.path.insert(0, str(REPO / "platform_sdk"))

ROOT = REPO / "outputs" / "experiments" / "r17-performance-efficiency"
QROOT = ROOT / "qwen"
EVID = QROOT / "evidence"
LEDGER = EVID / "call-ledger-qwen.jsonl"
RAW_CALLS = EVID / "calls"
PAYLOAD_DIR = EVID / "payloads"
PROVIDER_AUDIT = EVID / "provider-audit"

MAX_LOGICAL_CALLS = 30
MAX_BATCH_CALLS = 6
MODELS = {"4b": "Qwen/Qwen3.5-4B", "27b": "Qwen/Qwen3.8-27B"}
MODEL_IDS = tuple(MODELS.values())
PYTRIO_PY = os.environ.get(
    "ZHIXUN_PYTRIO_PYTHON",
    r"C:\Users\17138\AppData\Local\Python\bin\python.exe")

# Official SDK 1.0.4 harness/round.py:_MODEL_OPTIONS
SDK_MODEL_OPTIONS = frozenset((
    "messages", "tools", "tool_choice", "max_tokens", "temperature", "top_p",
    "stop", "frequency_penalty", "presence_penalty", "response_format",
    "parallel_tool_calls", "enable_thinking", "seed", "n",
))

# Failure taxonomy required by R17 (kept separate: gateway failure vs reply defect).
FAILURE_CODES = (
    "OUTPUT_TRUNCATED", "PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE",
    "INVALID_JSON", "INVALID_EVIDENCE_REFERENCES", "UNSUPPORTED_ACTION",
    "BUDGET_EXHAUSTED",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def ensure_dirs() -> None:
    for path in (EVID, RAW_CALLS, PAYLOAD_DIR, PROVIDER_AUDIT):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Ledger + budget
# ---------------------------------------------------------------------------


def ledger_records() -> List[Dict[str, Any]]:
    if not LEDGER.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def ledger_count() -> int:
    return len(ledger_records())


def used_calls() -> int:
    return ledger_count()


def remaining_calls() -> int:
    return MAX_LOGICAL_CALLS - used_calls()


def assert_live_enabled() -> None:
    if os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") != "1":
        raise SystemExit(
            "ZHIXUN_LLM_ENABLE_LIVE != 1: refusing to make real gateway calls")


def append_ledger(record: Mapping[str, Any]) -> None:
    """Append exactly one logical-call record and flush it to disk."""
    ensure_dirs()
    required = ("call_seq", "at", "batch", "label", "model_id", "max_tokens",
                "enable_thinking", "messages_sha256", "usage",
                "finish_reason", "latency_ms", "text_sha256", "error_code")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError("ledger record missing fields: {}".format(missing))
    payload = {key: record[key] for key in required}
    for extra in ("messages_chars", "ok", "status", "text_chars", "http_attempts",
                  "error_stage", "evidence_class", "payload_id", "prompt_version",
                  "note"):
        if extra in record:
            payload[extra] = record[extra]
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def save_raw_call(record: Mapping[str, Any], result: Mapping[str, Any],
                  messages: Sequence[Mapping[str, str]],
                  extra: Optional[Mapping[str, Any]] = None) -> Path:
    """Persist the full gateway result + the exact prompt (evidence, no credentials)."""
    ensure_dirs()
    batch_dir = RAW_CALLS / "batch-{}".format(record["batch"])
    batch_dir.mkdir(parents=True, exist_ok=True)
    path = batch_dir / "{:02d}_{}.json".format(record["call_seq"], record["label"])
    payload = {
        "schema": "zhixun.r17.qwen.raw-call/1",
        "call_seq": record["call_seq"],
        "at": record["at"],
        "batch": record["batch"],
        "label": record["label"],
        "model_id": record["model_id"],
        "max_tokens": record["max_tokens"],
        "enable_thinking": record["enable_thinking"],
        "messages": [dict(message) for message in messages],
        "gateway_result": dict(result),
    }
    if extra:
        payload.update(dict(extra))
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


def build_provider(model_id: str, *, max_tokens: int, thinking: bool,
                   max_calls: int = MAX_BATCH_CALLS, timeout_s: int = 600,
                   total_tokens: int = 400000, temperature: float = 0.0,
                   top_p: float = 1.0, top_k: int = -1, seed: int = 0):
    from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

    if model_id not in MODEL_IDS:
        raise ValueError("model_id outside the competition allow-list: {}".format(model_id))
    config = {
        "schema": "zxe-native-pytrio/1.0",
        "backend": "native_sdk",
        "model_id": model_id,
        "enable_thinking": bool(thinking),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
        "timeout_s": int(timeout_s),
        "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
        "interpreter_default": "python",
        "budget": {"max_calls": int(max_calls),
                   "max_total_tokens": int(total_tokens)},
        "note": "R17 real-gateway evidence call; credentials stay inside the bridge interpreter",
    }
    provider = NativePyTrioProvider(
        config=config, interpreter=PYTRIO_PY,
        evidence_dir=PROVIDER_AUDIT / model_id.replace("/", "_"))
    return provider


def call_live(provider, messages: Sequence[Mapping[str, str]], *, model_id: str,
              max_tokens: int, thinking: bool, label: str, batch: str,
              payload_id: Optional[str] = None,
              prompt_version: Optional[str] = None,
              evidence_class: str = "REAL_GATEWAY",
              extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """One logical sampling call: budget-check, call, ledger, raw evidence."""
    ensure_dirs()
    if used_calls() >= MAX_LOGICAL_CALLS:
        raise RuntimeError("BUDGET_EXHAUSTED: {}/{} logical calls used".format(
            used_calls(), MAX_LOGICAL_CALLS))
    seq = used_calls() + 1
    prompt_text = canonical_json([dict(message) for message in messages])
    result = provider.sample(
        [dict(message) for message in messages],
        overrides={"max_tokens": int(max_tokens),
                   "enable_thinking": bool(thinking)})
    text = str(result.get("text") or "")
    usage = dict(result.get("usage") or {})
    error = dict(result.get("error") or {})
    record = {
        "call_seq": seq,
        "at": utc_now(),
        "batch": batch,
        "label": label,
        "model_id": model_id,
        "max_tokens": int(max_tokens),
        "enable_thinking": bool(thinking),
        "messages_sha256": sha256_text(prompt_text),
        "messages_chars": len(prompt_text),
        "usage": {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "finish_reason": result.get("finish_reason"),
        "latency_ms": result.get("latency_ms"),
        "text_sha256": sha256_text(text),
        "text_chars": len(text),
        "ok": bool(result.get("ok")),
        "status": result.get("status"),
        "http_attempts": result.get("http_attempts"),
        "error_code": error.get("code"),
        "error_stage": error.get("stage"),
        "evidence_class": evidence_class,
    }
    if payload_id is not None:
        record["payload_id"] = payload_id
    if prompt_version is not None:
        record["prompt_version"] = prompt_version
    save_raw_call(record, result, messages, extra)
    append_ledger(record)
    return {"record": record, "result": dict(result)}


# ---------------------------------------------------------------------------
# Production rnd shim (official SDK 1.0.4 Round subset)
# ---------------------------------------------------------------------------


class ShimError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__("{}: {}".format(code, message) if message else code)
        self.code = code


class LiveCallError(RuntimeError):
    def __init__(self, record: Mapping[str, Any]) -> None:
        self.record = dict(record)
        self.code = str(record.get("error_code") or "PROVIDER_UNAVAILABLE")
        super().__init__("{}: {}".format(self.code, record.get("error_stage") or ""))


class ModelReceiptLike:
    """Same duck type as ``contest_harness.round.ModelReceipt``."""

    def __init__(self, call_id: str, response: Mapping[str, Any]) -> None:
        self.call_id = str(call_id)
        self.response = dict(response)

    @property
    def text(self) -> Optional[str]:
        try:
            content = self.response["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError):
            return None
        return content if isinstance(content, str) else None


class RoundShim:
    """Minimal host stand-in exposing the SDK fields production code reads."""

    def __init__(self, *, dataset_key: str, round_index: int, model_name: str,
                 max_output_tokens: int, validation_path: Path,
                 checkpoint_sha256: str, provider, model_id: str,
                 batch: Optional[str] = None, label_prefix: str = "rnd",
                 payload_id: Optional[str] = None,
                 prompt_version: Optional[str] = None,
                 live: bool = True) -> None:
        self.dataset_key = dataset_key
        self.round_index = int(round_index)
        self.model_name = model_name
        self.max_output_tokens = int(max_output_tokens)
        self.data = SimpleNamespace(validation_path=str(validation_path))
        self.parent = SimpleNamespace(checkpoint_sha256=str(checkpoint_sha256))
        self.limits = {}
        self.calls: List[Dict[str, Any]] = []
        self.records: List[Dict[str, Any]] = []
        self._provider = provider
        self._model_id = model_id
        self._batch = batch
        self._label_prefix = label_prefix
        self._payload_id = payload_id
        self._prompt_version = prompt_version
        self._live = live
        self._live_model = model_id  # for the offline test provider

    def model(self, messages: Sequence[Mapping[str, str]], **options) -> ModelReceiptLike:
        if not isinstance(messages, list) or not messages:
            raise ShimError("MODEL_MESSAGES_REQUIRED")
        unknown = set(options) - (SDK_MODEL_OPTIONS - {"messages"})
        if unknown:
            raise ShimError("MODEL_OPTION_UNSUPPORTED", ",".join(sorted(unknown)))
        if "max_tokens" not in options:
            options = dict(options, max_tokens=self.max_output_tokens)
        limit = options["max_tokens"]
        if type(limit) is not int or not 1 <= limit <= self.max_output_tokens:
            raise ShimError("MAX_TOKENS_INVALID")
        self.calls.append(dict(options))
        if not self._live:
            result = self._provider.sample(
                [dict(message) for message in messages],
                overrides=dict(options))
            return self._receipt_from_result(result, "offline")
        outcome = call_live(
            self._provider, messages,
            model_id=self._model_id,
            max_tokens=int(limit),
            thinking=bool(options.get("enable_thinking", False)),
            label="{}_r{}c{}".format(self._label_prefix, self.round_index,
                                     len(self.calls)),
            batch=self._batch or "unbatched",
            payload_id=self._payload_id,
            prompt_version=self._prompt_version,
            extra={"options": dict(options)})
        record, result = outcome["record"], outcome["result"]
        self.records.append(record)
        if not record["ok"]:
            raise LiveCallError(record)
        return self._receipt_from_result(result, record["call_seq"])

    def _receipt_from_result(self, result: Mapping[str, Any],
                             token: Any) -> ModelReceiptLike:
        usage = dict(result.get("usage") or {})
        call_id = "qwen-{}-{}".format(
            self._model_id.rsplit("-", 1)[-1], token)
        response = {
            "id": call_id,
            "model": self._model_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result.get("text")},
                "finish_reason": result.get("finish_reason") or "stop",
            }],
            "usage": {
                "prompt_tokens": int(usage.get("input_tokens") or 0),
                "completion_tokens": int(usage.get("output_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
        }
        return ModelReceiptLike(call_id, response)


# ---------------------------------------------------------------------------
# Production strategy module (fixed) + R16 frozen module
# ---------------------------------------------------------------------------

R16 = REPO / "outputs" / "experiments" / "r16-trial2-root-cause"
FROZEN_STRATEGY_PATH = R16 / "evidence-refs" / "frozen-training_strategy.py"


def load_module(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_fixed_strategy():
    import training_strategy

    return training_strategy


def load_frozen_strategy():
    return load_module(FROZEN_STRATEGY_PATH, "r16_frozen_training_strategy")


# ---------------------------------------------------------------------------
# Reply analysis / failure classification
# ---------------------------------------------------------------------------


def classify_reply(text: Optional[str], finish_reason: Optional[str],
                   evidence: Mapping[str, Any], allowed: Sequence[str],
                   fixed_strategy) -> Dict[str, Any]:
    """Classify one visible reply against the production contract.

    The returned ``failure_class`` is one of FAILURE_CODES or ``OK``; the raw
    validator error is preserved separately so no channel is conflated.
    """
    raw = text or ""
    stripped = raw.strip()
    out: Dict[str, Any] = {
        "text_chars": len(raw),
        "finish_reason": finish_reason,
        "json_valid": False,
        "answer_fields_ok": False,
        "evidence_references_valid": False,
        "action_legal": False,
        "answer": None,
        "validator_error": None,
        "failure_class": None,
        "think_tag_present": "<think" in raw.lower(),
    }
    if finish_reason == "length":
        out["failure_class"] = "OUTPUT_TRUNCATED"
        out["validator_error"] = "gateway_finish_length"
        return out
    if not stripped:
        out["failure_class"] = "INVALID_JSON"
        out["validator_error"] = "empty_content"
        return out
    try:
        parsed = json.loads(stripped)
        out["json_valid"] = isinstance(parsed, dict)
    except json.JSONDecodeError:
        # Strategy prompts may emit fences; the production parser tolerates them.
        try:
            start = stripped.find("{")
            end = stripped.rfind("}")
            parsed = json.loads(stripped[start:end + 1]) if 0 <= start < end else None
            out["json_valid"] = isinstance(parsed, dict)
        except json.JSONDecodeError:
            parsed = None
    if isinstance(parsed, dict):
        out["answer_fields_ok"] = set(parsed) == set(fixed_strategy.ANSWER_FIELDS)
        action = parsed.get("action")
        out["action_legal"] = (isinstance(action, str)
                               and action.strip().upper() in fixed_strategy.TRAINING_ACTIONS)
        ids = parsed.get("evidence_ids")
        if isinstance(ids, list):
            known = set(evidence)
            out["evidence_references_valid"] = (
                bool(ids) and len(set(map(str, ids))) == len(ids)
                and all(isinstance(item, str) and item.strip() in known for item in ids))
    answer, error = fixed_strategy.strategy_response(raw, evidence, allowed)
    out["validator_error"] = error
    if error is None:
        out["answer"] = answer
        out["failure_class"] = "OK"
        out["evidence_references_valid"] = True
        out["json_valid"] = True
    elif error == "invalid_evidence_references":
        out["failure_class"] = "INVALID_EVIDENCE_REFERENCES"
    elif error == "unsupported_drift_or_strategy":
        out["failure_class"] = "UNSUPPORTED_ACTION"
    else:
        # invalid_json / content_too_long / schema mismatch / comparisons / reason
        out["failure_class"] = "INVALID_JSON"
    return out


def failure_from_record(record: Mapping[str, Any]) -> str:
    if not record.get("ok"):
        code = str(record.get("error_code") or "")
        if "TIMEOUT" in code:
            return "PROVIDER_TIMEOUT"
        if "BUDGET" in code:
            return "BUDGET_EXHAUSTED"
        return "PROVIDER_UNAVAILABLE"
    if record.get("finish_reason") == "length":
        return "OUTPUT_TRUNCATED"
    return "OK"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
