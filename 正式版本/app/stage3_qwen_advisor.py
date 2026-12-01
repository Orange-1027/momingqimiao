"""Shared Stage 3 decision contract for the host SDK, local PyTRiO and fixtures."""
from __future__ import annotations

import hashlib
import json
import os
import signal
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from baselines.data import json_value
from contest_harness.errors import HarnessError

ALLOWED_DECISION_MODES = ("rule_only", "mock_model", "pytrio_qwen_base", "pytrio_qwen_rag", "host_qwen")
ALLOWED_ACTIONS = ("WAIT", "AUX_ONLY", "TRAIN", "MULTI_CANDIDATE", "FALLBACK")
STATEFUL_FAMILIES = frozenset(("engine_v50_verified_lin_ssm", "engine_p9_streamssm_lite_v1", "engine_p9_trackb_lite_v1"))
STATELESS_FAMILIES = frozenset(("engine_p9_lupi_physics_v2", "hgb"))
EXECUTABLE_FAMILIES = STATEFUL_FAMILIES | STATELESS_FAMILIES

_PARAM_BOUNDS: dict[str, tuple[type, Any]] = {
    "k_particles": (int, (4, 8)),
    "thr_shift": (float, (0.95, 1.80)),
    "warmup_offset": (int, (0, 6)),
    "warmup_denom": (float, (2.0, 12.0)),
    "ssm_mse_iter": (int, (80, 240)),
    "ssm_q_iter": (int, (40, 120)),
    "interleave_guard": (bool, (False, True)),
    "prune_phys": (bool, (False, True)),
    "base_type": (str, ("hgb_only", "resnet1")),
}


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    wt = here.parents[1]
    if (wt / "src" / "zhixun_engine" / "adapters" / "llm" / "native_provider.py").is_file():
        return wt
    return here.parents[3]


def resolve_pytrio_interpreter() -> str | None:
    """Discover an interpreter that can import `pytrio` using env or OS-standard locations."""
    candidates: list[str] = []
    env_py = os.environ.get("ZHIXUN_PYTRIO_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    for exe in ("python", "python3"):
        found = shutil.which(exe)
        if found:
            candidates.append(found)
    if sys.platform.startswith("win"):
        home = Path.home()
        candidates.extend(
            [
                str(home / "AppData" / "Local" / "Python" / "bin" / "python.exe"),
                str(home / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe"),
                str(home / "AppData" / "Local" / "Programs" / "Python" / "Python312" / "python.exe"),
            ]
        )
    else:
        candidates.extend(["/usr/bin/python3", "/usr/local/bin/python3"])

    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if os.path.isabs(cand) and not Path(cand).is_file():
            continue
        try:
            res = subprocess.run(
                [cand, "-c", "import pytrio"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if res.returncode == 0:
                return cand
        except Exception:
            continue
    return None


def retrieve_legal_history(
    reviews_path: Path | str | None, *, round_index: int, dataset: str = "C",
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Select reviewed, pre-run methods. A raw experiment SQLite database is outside this contract."""
    path = Path(reviews_path) if reviews_path else Path(__file__).with_name("stage3_experience.json")
    if path.suffix != ".json" or not path.is_file():
        return []
    doc = json_value(path.read_text(encoding="utf-8"))
    if doc.get("schema") != "zhixun.stage3.reviewed-experience/1":
        return []
    return [
        {"id": card["id"], "method": card["method"], "source": card["source"]}
        for card in doc["cards"]
        if card["dataset"] == dataset
        and card["review_status"] == "approved_for_decision"
        and card["source_class"] == "pre_run_method_without_projection_outcomes"
        and card["terminal_data"] == "excluded"
        and 1 <= card["available_from_round"] <= round_index
    ][:max_items]


def _positive_cap(default: int, *values: Any) -> int:
    return min((default, *(n for n in values if type(n) is int and n >= 0)))


def decision_budget(context: dict, remaining_wall_s: float, limit: int, token_room: int | None) -> tuple[int, float]:
    """Allow compact decisions on stable rounds and more room for drift/lineage decisions."""
    complexity = (
        192 + (130 if context.get("delta_fit_rows") else 0)
        + 48 * min(len(context.get("incumbent_by_fd") or {}), 4)
        + 54 * min(len(context.get("recent_attempts") or []), 4)
        + (110 if context["rule_baseline_suggestion"]["action"] in ("MULTI_CANDIDATE", "FALLBACK") else 0)
    )
    if remaining_wall_s < 25:
        complexity = min(complexity, 128)
    elif remaining_wall_s < 75:
        complexity = min(complexity, 256)
    # Reserve capacity for state and finish in the caller. Training is reconsidered after the reply.
    timeout = min(120.0, max(1.0, remaining_wall_s * 0.45))
    return _positive_cap(complexity, limit, token_room), timeout


def _host_sample(round_api, messages, max_tokens, timeout_s):
    def timed_out(_signum, _frame):
        raise TimeoutError("host model request exceeded the decision budget")

    use_timer = hasattr(signal, "setitimer")
    old_handler = None
    if use_timer:
        try:
            old_handler = signal.signal(signal.SIGALRM, timed_out)
        except ValueError:
            use_timer = False  # Only the main thread can install a signal timer.
    if use_timer:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        response = round_api.model(messages, max_tokens=max_tokens, temperature=0, enable_thinking=False)
    except Exception as exc:
        if getattr(round_api, "_outcome_unknown", False):
            raise HarnessError("RPC_OUTCOME_UNKNOWN", "Stage 3 model request did not resolve") from exc
        raise
    finally:
        if use_timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
    payload = getattr(response, "response", None) or {}
    choices = payload.get("choices") or []
    return {
        "ok": True, "call_id": response.call_id, "text": response.text,
        "model_id": getattr(round_api, "model_name", None), "usage": payload.get("usage"),
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "upstream_response_id": payload.get("id"),
    }


def validate_qwen_proposal(
    raw_text: str,
    *,
    allow_train: bool = True,
    finish_reason: str | None = None,
    valid_evidence_ids: set[str] | frozenset[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Strictly parse and permission-check a Qwen proposal JSON (including truncation & evidence refs)."""
    errs: list[str] = []
    if finish_reason is not None and str(finish_reason).strip().lower() == "length":
        errs.append("truncated_output")
    try:
        obj = json_value((raw_text or "").strip())
    except (ValueError, TypeError):
        obj = None
        errs.append("invalid_json")

    if not isinstance(obj, dict):
        if not errs:
            errs.append("proposal_not_dict")
        return None, False, errs

    act = str(obj.get("action") or "").strip().upper()
    if act not in ALLOWED_ACTIONS:
        errs.append(f"invalid_action:{act!r}")
        return obj, False, errs
    if not allow_train and act == "TRAIN":
        errs.append("permission_denied:TRAIN")

    if "evidence_references" in obj:
        errs.append("unsupported_evidence_field")
    raw_ev = obj.get("evidence_ids")
    clean_ev: list[str] = []
    if raw_ev is not None:
        if not isinstance(raw_ev, list) or not all(isinstance(e, str) and e.strip() for e in raw_ev):
            errs.append("invalid_evidence_ids_type")
        else:
            clean_ev = list(dict.fromkeys(e.strip() for e in raw_ev))
            if valid_evidence_ids is not None:
                allowed_ev = set(valid_evidence_ids)
                for eid in clean_ev:
                    if eid not in allowed_ev:
                        errs.append(f"invalid_evidence_ref:{eid}")

    prim = obj.get("primary_family")
    fb = obj.get("fallback_family")
    exec_prim = prim if (isinstance(prim, str) and prim in EXECUTABLE_FAMILIES) else None
    exec_fb = fb if (isinstance(fb, str) and fb in STATELESS_FAMILIES) else None
    if prim is not None and exec_prim is None:
        errs.append(f"unregistered_primary_family_not_auto_executed:{prim}")

    if fb is not None and exec_fb is None:
        errs.append(f"unregistered_fallback_family_not_auto_executed:{str(fb)[:80]}")
    raw_params = obj.get("candidate_params")
    clean_params: dict[str, Any] = {}
    if raw_params is not None and not isinstance(raw_params, dict):
        errs.append("invalid_candidate_params")
    for key, value in (raw_params or {}).items() if isinstance(raw_params, dict) else ():
        if key not in _PARAM_BOUNDS:
            continue
        typ, bounds = _PARAM_BOUNDS[key]
        if typ is str:
            valid = type(value) is str and value in bounds
        elif typ is bool:
            valid = type(value) is bool and (key != "interleave_guard" or value)
        elif key == "k_particles":
            valid = type(value) is int and value in bounds
        else:
            valid = type(value) in ((int, float) if typ is float else (int,)) and bounds[0] <= value <= bounds[1]
        if valid:
            clean_params[key] = value
        else:
            errs.append(f"ignored_unsafe_parameter:{key}")

    norm = {
        "action": act,
        "primary_family_requested": prim,
        "primary_family_executable": exec_prim,
        "fallback_family_executable": exec_fb,
        "candidate_params": clean_params,
        "evidence_ids": clean_ev,
        "architecture_or_feature_suggestion": str(obj.get("architecture_or_feature_suggestion") or "")[:500],
        "reason": str(obj.get("reason") or "")[:300],
        "hypothesis": str(obj.get("hypothesis") or "")[:300],
        "risk_level": str(obj.get("risk_level") or "unknown")[:32],
    }
    fatal = [e for e in errs if not e.startswith(("unregistered_", "ignored_unsafe_parameter:"))]
    return norm, len(fatal) == 0, errs


class Stage3QwenAdvisor:
    """Manages real PyTRiO Qwen calls, RAG retrieval, strict auditing, and rule fallback."""

    def __init__(
        self,
        *,
        mode: str = "rule_only",
        evidence_dir: Path | str | None = None,
        db_path: Path | str | None = None,
        max_calls: int = 12,
        max_total_tokens: int = 24000,
        interpreter: str | None = None,
        mock_fn=None,
        round_api=None,
    ):
        if mode not in ALLOWED_DECISION_MODES:
            raise ValueError(f"Unsupported decision_mode: {mode}")
        self.mode = mode
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        self.calls_log_path = (self.evidence_dir / "qwen_calls.jsonl") if self.evidence_dir else None
        self.mock_fn = mock_fn
        self.round_api = round_api
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens
        self._provider = None
        self._init_error: str | None = None
        self.history_receipts: list[dict[str, Any]] = []

        if mode in ("pytrio_qwen_base", "pytrio_qwen_rag"):
            root = _repo_root()
            src_dir = root / "src"
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

            cfg_p = root / "configs" / "llm" / "native_provider.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg["budget"] = {"max_calls": int(max_calls), "max_total_tokens": int(max_total_tokens)}
            interp = interpreter or resolve_pytrio_interpreter()
            if not interp:
                self._init_error = "PYTRIO_INTERPRETER_NOT_FOUND"
            else:
                self._provider = NativePyTrioProvider(
                    config=cfg, interpreter=interp, evidence_dir=self.evidence_dir
                )

    def _log_receipt(self, rec: dict[str, Any]) -> None:
        self.history_receipts.append(rec)
        if self.calls_log_path is not None:
            self.calls_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.calls_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def advise(
        self,
        *,
        dataset: str,
        round_index: int,
        diag: dict[str, Any],
        prior_memory: list[dict[str, Any]],
        lineage_summary: dict[str, Any],
        remaining_wall_s: float,
        primary_family: str,
        fallback_family: str,
        rule_decision: dict[str, Any],
        fast_wait: bool = False,
    ) -> dict[str, Any]:
        if self.mode == "rule_only":
            return {
                "decision_mode": "rule_only",
                "source": "RULE_ONLY",
                "called": False,
                "degraded_to_rule": False,
                "proposal": None,
                "call_id": None,
            }

        reviewed = retrieve_legal_history(None, round_index=round_index, dataset=dataset)
        recorded_ids = set(lineage_summary.get("history_ids") or [])
        current_id = diag.get("evidence_id")
        valid_ev = {item for item in (lineage_summary.get("parent_artifact_id"), current_id)
                    if isinstance(item, str) and item}
        valid_ev.update(card["id"] for card in reviewed)
        recent = []
        for entry in (prior_memory or [])[-8:]:
            if type(entry.get("round")) is not int or not 1 <= entry["round"] < round_index:
                continue
            hid = entry.get("evidence_id")
            if self.mode == "host_qwen" and hid not in recorded_ids:
                continue
            if hid:
                valid_ev.add(hid)
            recent.append(entry)
        context = {
            "dataset": dataset, "round": round_index,
            "public_validation_id": current_id,
            "fit_rows": diag.get("fit_rows"), "delta_fit_rows": diag.get("delta_fit_rows"),
            "incumbent_metrics": diag.get("deployed"), "incumbent_by_fd": diag.get("by_fd"),
            "incumbent_worst_stage": diag.get("worst_stage"), "incumbent_tail_rmse_75": diag.get("tail_rmse_75"),
            "operating_regime_shift": diag.get("regime_shift"),
            "lineage": {key: value for key, value in lineage_summary.items() if key != "history_ids"},
            "remaining_wall_s": round(float(remaining_wall_s), 1),
            "current_primary_family": primary_family, "current_fallback_family": fallback_family,
            "valid_evidence_ids": sorted(valid_ev), "recent_attempts": recent[-4:],
            "rule_baseline_suggestion": {"action": rule_decision["action"], "reason": rule_decision["reason"]},
            "retrieved_history": reviewed,
        }
        directive = (
            "Task C C-MAPSS autonomous RUL training. Evaluate legal public FIT delta, FD and regime shift, "
            "worst-stage risk, prior training feedback, lineage and remaining resources. Recommend WAIT, "
            "AUX_ONLY, TRAIN, MULTI_CANDIDATE or FALLBACK. A4 is the default. Primary permission: "
            f"{sorted(EXECUTABLE_FAMILIES)}. Slot 2 stateless permission: {sorted(STATELESS_FAMILIES)}. "
            "Cite evidence_ids from valid_evidence_ids for any family/config change or additional work. "
            "SSM parameters: k_particles 4 or 8, thr_shift .95–1.8, ssm_mse_iter 80–240, ssm_q_iter 40–120, "
            "warmup_offset 0–6, warmup_denom 2–12, prune_phys bool, base_type hgb_only or resnet1. "
            "Interleave guard may not be disabled. Record unverified architecture ideas without executing. "
            "Only one JSON object: action, primary_family, fallback_family, candidate_params, evidence_ids, "
            "architecture_or_feature_suggestion, hypothesis, reason, risk_level. Keep prose concise."
        )
        if fast_wait:
            context["fast_wait_risk_review"] = True
            for key in ("recent_attempts", "retrieved_history"):
                context.pop(key)
            directive = (
                "Review the risk of retaining the verified incumbent on identical FIT and public validation. "
                "Choose WAIT only if the supplied FD, worst-stage, tail and lineage evidence supports KEEP; "
                "otherwise propose TRAIN or FALLBACK and cite available evidence. "
                "Return one JSON object with action, evidence_ids and a concise reason."
            )
        body = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        messages = [{"role": "user", "content": directive + "\n" + body}]
        limit = self.round_api.max_output_tokens if self.round_api is not None else self._provider.config.get("max_tokens", 1024) if self._provider else 1024
        limits = getattr(self.round_api, "limits", {}) or {}
        used_calls = len(getattr(self.round_api, "call_ids", []))
        used_tokens = sum((r.get("usage") or {}).get("total_tokens", 0) or 0 for r in self.history_receipts)
        if self.round_api is not None:
            calls_left = _positive_cap(1, limits.get("model_calls_remaining"),
                                       max(0, _positive_cap(1, limits.get("max_model_calls_per_round")) - used_calls))
            token_room = _positive_cap(limit, limits.get("model_output_tokens_remaining"),
                                       limits.get("model_output_tokens_per_round"))
        else:
            calls_left = self.max_calls - len(self.history_receipts)
            # Reserve a conservative estimate for the request before spending the rest.
            token_room = max(0, self.max_total_tokens - used_tokens - len(messages[0]["content"]) // 2)
        if fast_wait:
            limit = min(limit, 160)
        max_tokens, timeout_s = decision_budget(context, remaining_wall_s, limit, token_room)
        rec = {
            "round": round_index, "decision_mode": self.mode, "input_context": context,
            "input_context_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "max_tokens": max_tokens, "timeout_s": timeout_s,
        }
        start = time.perf_counter()
        called = bool(calls_left > 0 and max_tokens > 0)
        source = {"host_qwen": "HOST_GATEWAY_RPC", "mock_model": "MOCK_FIXTURE"}.get(self.mode, "PYTRIO_LIVE")
        res = {"ok": False, "error": "DECISION_BUDGET_EXHAUSTED"}
        if called:
            try:
                if self.round_api is not None:
                    res = _host_sample(self.round_api, messages, max_tokens, timeout_s)
                elif self.mode == "mock_model":
                    result = self.mock_fn(messages) if self.mock_fn else json.dumps({"action": rule_decision["action"]})
                    if isinstance(result, tuple):
                        res = {"ok": True, "text": result[0], "finish_reason": result[1]}
                    elif isinstance(result, dict):
                        res = {"ok": not result.get("error"), "text": result.get("raw_text"), **result}
                    else:
                        res = {"ok": True, "text": str(result), "finish_reason": "stop"}
                elif self._provider is not None:
                    res = self._provider.sample(messages, overrides={
                        "max_tokens": max_tokens, "timeout_s": max(5, timeout_s), "enable_thinking": False,
                    })
                else:
                    called = False
                    res = {"ok": False, "error": self._init_error or "PROVIDER_NOT_INITIALIZED"}
            except HarnessError as exc:
                if exc.code == "RPC_OUTCOME_UNKNOWN":
                    rec.update(source=source, error=exc.code, validation_ok=False, degraded_to_rule=True)
                    self._log_receipt(rec)
                    raise
                res = {"ok": False, "error": exc.code}
            except Exception as exc:
                res = {"ok": False, "error": type(exc).__name__}

        raw = str(res.get("text") or "")
        raw_bytes = raw.encode("utf-8")
        proposal, ok, errors = None, False, []
        if res.get("ok"):
            if len(raw_bytes) > 16 * 1024:
                errors = ["oversized_model_output"]
            else:
                proposal, ok, errors = validate_qwen_proposal(
                    raw, finish_reason=res.get("finish_reason"), valid_evidence_ids=valid_ev
                )
        call_id = res.get("call_id")
        if called and self.round_api is None and not call_id:
            prefix = "mock" if self.mode == "mock_model" else "pytrio"
            call_id = f"{prefix}-r{round_index:02d}-{len(self.history_receipts)+1}"
        rec.update(
            source=source, call_id=call_id, model_id=res.get("model_id"), usage=res.get("usage"),
            raw_output=raw if len(raw_bytes) <= 16 * 1024 else None,
            raw_output_sha256=hashlib.sha256(raw_bytes).hexdigest(), finish_reason=res.get("finish_reason"),
            upstream_response_id=res.get("upstream_response_id"),
            latency_ms=res.get("latency_ms") or round((time.perf_counter() - start) * 1000, 2),
            error=res.get("error"), parsed_proposal=proposal, validation_ok=ok,
            validation_errors=errors, degraded_to_rule=not ok,
        )
        self._log_receipt(rec)
        return {
            "decision_mode": self.mode, "source": source, "called": called, "call_id": call_id,
            "degraded_to_rule": not ok, "proposal": proposal, "validation_ok": ok,
            "validation_errors": errors, "receipt": rec,
        }
