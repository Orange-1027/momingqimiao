"""Real-gateway path for the R17 forward evaluation (27B only).

Hard rules encoded here
-----------------------
* At most ``MAX_LOGICAL_CALLS`` = 20 logical sampling calls in this workstream
  (the Lead's budget; task-5 allowed 24 and this module enforces the stricter
  figure).  Each call is appended to
  ``forward/evidence/call-ledger-forward.jsonl`` and fsynced *before* the next
  call may start; the batch self-check runs between batches.
* A batch is at most 6 calls.
* Live sampling is refused unless ``ZHIXUN_LLM_ENABLE_LIVE=1``.
* Only ``Qwen/Qwen3.8-27B`` is addressable (4B is NOT_RUN: qwen measured 0/3
  legal replies on the production contract, see qwen/07).
* The analysis call is the production ``training_strategy.recommend_training``;
  the selection call reuses the production prompt text and the production
  ``round_decision.receipt_diagnostic`` parser.  No prompt is re-authored here.
* Credentials never enter this process: the PyTRiO SDK loads the global login
  inside the bridge interpreter; this module never reads or writes credentials.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from common import (EVIDENCE, FORWARD, MAX_BATCH_CALLS, MAX_LOGICAL_CALLS,
                    MODEL_27B, REPO, append_ledger, assert_live_enabled,
                    canonical_json, ensure_dirs, read_json, remaining_calls,
                    sha256_text, used_calls, utc_now, write_json)
from gates import (ModelReceiptLike, RndShim, ShimError, decision_prompt)
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

PYTRIO_PY = os.environ.get(
    "ZHIXUN_PYTRIO_PYTHON",
    r"C:\Users\17138\AppData\Local\Python\bin\python.exe")
PROVIDER_AUDIT = EVIDENCE / "provider-audit"
RAW_CALLS = EVIDENCE / "calls"
BATCH_CHECKS = EVIDENCE / "batch-checks"
SDK_MODEL_OPTIONS = frozenset((
    "messages", "tools", "tool_choice", "max_tokens", "temperature", "top_p",
    "stop", "frequency_penalty", "presence_penalty", "response_format",
    "parallel_tool_calls", "enable_thinking", "seed", "n",
))


class StubProvider:
    """Deterministic offline provider for the reproduction self-test.

    It answers *exactly* the two production prompts with valid production
    contract replies; it never contacts the gateway and never writes the ledger.
    Used only by ``--dry-run`` to prove the whole Q27 loop (analysis -> train ->
    gate -> selection -> records) before spending real sampling calls.
    """

    def __init__(self) -> None:
        self.calls = 0

    def readiness(self) -> dict:
        return {"ready": True, "live_enabled": None, "interpreter_present": True,
                "model_id": MODEL_27B, "mode": "dry_run"}

    def sample(self, messages, overrides=None) -> dict:
        self.calls += 1
        content = str((messages or [{}])[-1].get("content") or "")
        if content.startswith("你正在做训练前的漂移诊断"):
            payload = json.loads(content.split("\n", 1)[1])
            allowed = payload["allowed_drift_types"]
            catalog = payload["evidence_catalog"]["required_ids_by_drift_type"]
            drift = allowed[-1]
            required = list(catalog.get(drift) or ["support"])
            action = "TRAIN" if payload.get("round") == 1 else "WAIT"
            reply = {"drift_type": drift, "evidence_ids": required,
                     "comparisons": {"WAIT": "自检：等待不改变父产物。",
                                     "TRAIN": "自检：续训需通过公开守卫。"},
                     "action": action, "reason": f"dry-run self-test reply ({drift})"}
        elif content.startswith("请选择有证据支持的动作"):
            reply = {"action": "KEEP"}
        else:
            raise ShimError("STUB_PROMPT_UNKNOWN")
        text = json.dumps(reply, ensure_ascii=False)
        return {"text": text, "finish_reason": "stop", "ok": True,
                "status": "DRY_RUN", "latency_ms": 1.0, "http_attempts": 1,
                "usage": {"input_tokens": len(content) // 4,
                          "output_tokens": len(text) // 4,
                          "total_tokens": len(content) // 4 + len(text) // 4}}


class LiveCallError(RuntimeError):
    def __init__(self, record: dict) -> None:
        self.record = dict(record)
        self.code = str(record.get("error_code") or "PROVIDER_UNAVAILABLE")
        super().__init__(f"{self.code}: {record.get('error_stage') or ''}")


def build_provider(*, max_tokens: int, thinking: bool = False,
                   max_calls: int = MAX_BATCH_CALLS, timeout_s: int = 600,
                   total_tokens: int = 400000) -> NativePyTrioProvider:
    if not str(PYTRIO_PY) or not Path(PYTRIO_PY).is_file():
        raise SystemExit(f"ZHIXUN_PYTRIO_PYTHON interpreter not found: {PYTRIO_PY}")
    # The native provider's own config default is bounded to [16, 8192]; the
    # per-call override carries the production budget (analysis 4096 / decision
    # 512 for 27B).  The host authorisation (rnd.max_output_tokens) stays the
    # shim's 65536 transport ceiling recorded from the real gateway probe.
    config = {
        "schema": "zxe-native-pytrio/1.0",
        "backend": "native_sdk",
        "model_id": MODEL_27B,
        "enable_thinking": bool(thinking),
        "max_tokens": int(min(8192, max(16, max_tokens))),
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 0,
        "timeout_s": int(timeout_s),
        "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
        "interpreter_default": "python",
        "budget": {"max_calls": int(max_calls), "max_total_tokens": int(total_tokens)},
        "note": "R17 forward evaluation real-gateway call; credentials stay in the bridge",
    }
    return NativePyTrioProvider(config=config, interpreter=str(PYTRIO_PY),
                                evidence_dir=PROVIDER_AUDIT / MODEL_27B.replace("/", "_"))


def save_raw_call(record: dict, result: dict, messages) -> Path:
    batch_dir = RAW_CALLS / ("batch-" + record["batch"])
    batch_dir.mkdir(parents=True, exist_ok=True)
    path = batch_dir / f"{record['call_seq']:02d}_{record['label']}.json"
    write_json(path, {"schema": "zhixun.r17.forward.raw-call/1",
                      "call_seq": record["call_seq"], "at": record["at"],
                      "batch": record["batch"], "arm": record["arm"],
                      "task": record["task"], "round": record["round"],
                      "label": record["label"], "model_id": record["model_id"],
                      "max_tokens": record["max_tokens"],
                      "enable_thinking": record["enable_thinking"],
                      "messages": [dict(message) for message in messages],
                      "gateway_result": dict(result)})
    return path


class ForwardRound(RndShim):
    """Production ``Round`` stand-in that appends every real call to the ledger."""

    def __init__(self, *, task: str, round_index: int, parent_checkpoint: Path,
                 arm: str, batch: str, train_path: Path | None = None,
                 model_name: str = MODEL_27B,
                 max_output_tokens: int = 65536, dry_run: bool = False) -> None:
        super().__init__(task=task, round_index=round_index,
                         parent_checkpoint=parent_checkpoint,
                         model_name=model_name,
                         max_output_tokens=max_output_tokens,
                         train_path=train_path)
        self.arm = arm
        self.batch = batch
        self.dry_run = bool(dry_run)
        self.calls = []
        self.records = []
        self.receipts = []
        self._provider = None
        self._label_prefix = f"fwd-{arm}-{task}-r{round_index:02d}"

    @property
    def provider(self):
        if self._provider is None:
            if self.dry_run:
                self._provider = StubProvider()
            else:
                self._provider = build_provider(max_tokens=self.max_output_tokens,
                                                max_calls=MAX_BATCH_CALLS)
        return self._provider

    def model(self, messages, **options):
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
        if used_calls() >= MAX_LOGICAL_CALLS and not self.dry_run:
            raise ShimError("BUDGET_EXHAUSTED", f"{used_calls()}/{MAX_LOGICAL_CALLS}")
        if len(self.records) >= MAX_BATCH_CALLS:
            raise ShimError("BATCH_CALL_LIMIT", f"{len(self.records)}/{MAX_BATCH_CALLS}")
        seq = len(self.records) + 1 if self.dry_run else used_calls() + 1
        label = f"{self._label_prefix}-c{len(self.calls) + 1}"
        messages = [dict(message) for message in messages]
        started = time.monotonic()
        result = self.provider.sample(
            messages, overrides={"max_tokens": int(limit),
                                 "enable_thinking": bool(options.get("enable_thinking", False))})
        latency_ms = result.get("latency_ms")
        if not isinstance(latency_ms, (int, float)):
            latency_ms = round((time.monotonic() - started) * 1000, 1)
        text = str(result.get("text") or "")
        usage_raw = dict(result.get("usage") or {})
        usage = {"input_tokens": int(usage_raw.get("input_tokens") or 0),
                 "output_tokens": int(usage_raw.get("output_tokens") or 0),
                 "total_tokens": int(usage_raw.get("total_tokens") or 0)}
        error = dict(result.get("error") or {})
        record = {
            "call_seq": seq, "at": utc_now(), "batch": self.batch, "arm": self.arm,
            "task": self.task_key if hasattr(self, "task_key") else self.dataset_key,
            "round": self.round_index, "label": label, "model_id": MODEL_27B,
            "max_tokens": int(limit),
            "enable_thinking": bool(options.get("enable_thinking", False)),
            "temperature": options.get("temperature"),
            "messages_sha256": sha256_text(canonical_json(messages)),
            "messages_chars": len(canonical_json(messages)),
            "usage": usage, "finish_reason": result.get("finish_reason"),
            "latency_ms": latency_ms, "text_sha256": sha256_text(text),
            "text_chars": len(text), "ok": bool(result.get("ok")),
            "status": result.get("status"),
            "http_attempts": result.get("http_attempts"),
            "error_code": error.get("code"), "error_stage": error.get("stage"),
            "evidence_class": "DRY_RUN" if self.dry_run else "REAL_GATEWAY",
        }
        if self.dry_run:
            record["dry_run"] = True
        else:
            save_raw_call(record, result, messages)
            append_ledger(record)
        self.calls.append(dict(options))
        self.records.append(record)
        response = {
            "id": f"qwen-27b-{seq}",
            "model": MODEL_27B,
            "object": "chat.completion",
            "created": int(time.time()),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "finish_reason": result.get("finish_reason") or "stop"}],
            "usage": {"prompt_tokens": usage["input_tokens"],
                      "completion_tokens": usage["output_tokens"],
                      "total_tokens": usage["total_tokens"]},
        }
        receipt = ModelReceiptLike(f"qwen-27b-{seq}", response)
        self.receipts.append({"record": record, "text": text})
        if not record["ok"]:
            raise LiveCallError(record)
        return receipt

    @property
    def task_key(self) -> str:
        return self.dataset_key


def analysis_call(rnd: ForwardRound, parent_path: Path, previous, recent_outcomes):
    """Production analysis path: recommend_training (no re-authored prompt)."""
    import training_strategy

    started = time.monotonic()
    decision, snapshot, seed = training_strategy.recommend_training(
        rnd, parent_path, previous, {"A": 0.0003, "B": 0.0003, "C": 0.0002}[rnd.dataset_key],
        recent_outcomes=recent_outcomes)
    latency = round(time.monotonic() - started, 3)
    return decision, snapshot, seed, latency


def selection_call(rnd: ForwardRound, evidence: dict, options_text: list,
                   decision_history: list, task: str):
    """Production selection path: same prompt text + same receipt parser."""
    import r17_budget
    from round_decision import receipt_diagnostic

    budget = r17_budget.decision_limit(rnd, model_name=MODEL_27B,
                                       options_count=len(options_text),
                                       previous=decision_history)
    token_limit = budget["requested"]
    options = {"max_tokens": token_limit, "temperature": 0, "enable_thinking": False}
    request = {**options, "response_format": None}
    prompt = decision_prompt(evidence, options_text)
    receipt = rnd.model([{"role": "user", "content": prompt}], **options)
    diagnostic = receipt_diagnostic(receipt, token_limit, request=request)
    return {"action": diagnostic["parsed_action"],
            "parse_error": diagnostic["parse_error"],
            "receipt_status": diagnostic["receipt_status"],
            "finish_reason": diagnostic["finish_reason"],
            "output_tokens": diagnostic["output_tokens"],
            "output_at_limit": diagnostic["output_at_limit"],
            "max_output_tokens_requested": token_limit,
            "token_budget": budget,
            "request": request,
            "prompt_sha256": sha256_text(prompt),
            "prompt_chars": len(prompt),
            "visible_output_sha256": diagnostic["visible_output_sha256"],
            "visible_output_preview": diagnostic["visible_output_preview"]}


def batch_self_check(*, batch: str, task: str, arm: str, expected_calls: int,
                     records: list, usage: dict, dry_run: bool = False) -> dict:
    """Between-batch audit: budget, ledger integrity, receipts, batch size."""
    from common import ledger_records

    rows = [] if dry_run else ledger_records()
    checks = {
        "batch": batch, "task": task, "arm": arm, "at": utc_now(),
        "dry_run": bool(dry_run),
        "expected_calls": expected_calls,
        "ledger_calls_total": len(rows),
        "budget_limit": MAX_LOGICAL_CALLS,
        "budget_ok": True if dry_run else len(rows) <= MAX_LOGICAL_CALLS,
        "batch_calls": len(records),
        "batch_limit_ok": len(records) <= MAX_BATCH_CALLS,
        "batch_size_ok": len(records) == expected_calls,
        "ledger_fields_ok": True if dry_run else all(
            all(key in row for key in ("call_seq", "at", "batch", "label", "model_id",
                                       "max_tokens", "enable_thinking",
                                       "messages_sha256", "usage", "finish_reason",
                                       "latency_ms", "text_sha256", "error_code"))
            for row in rows),
        "receipts_ok": all(bool(row.get("ok")) for row in records),
        "truncated_calls": sum(1 for row in records
                               if row.get("finish_reason") == "length"),
        "usage_this_batch": usage,
        "remaining_calls": (None if dry_run else MAX_LOGICAL_CALLS - len(rows)),
    }
    checks["passed"] = all(checks[key] for key in (
        "budget_ok", "batch_limit_ok", "batch_size_ok", "ledger_fields_ok",
        "receipts_ok"))
    write_json(BATCH_CHECKS / f"{batch}.json", checks)
    return checks
