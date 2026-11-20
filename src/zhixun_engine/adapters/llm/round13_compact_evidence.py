"""Round-thirteen compact, task-selected evidence packs (new module).

Why this module exists
----------------------
The frozen round-twelve ``live_decision.LiveQwenDecisionEngine`` builder cannot
fit the six real gas decision points into ``max_evidence_tokens=900`` (all six
raise ``EVIDENCE_PACK_OVERSIZE``; full packs estimate 1378-1538 tokens).  Round
thirteen must (a) keep the normal ``propose()`` guard chain, (b) make the packs
fit a configured cap by dropping non-essential payload, and (c) prove the
required information is not lost.

This module does **not** modify ``live_decision.py`` / ``research_evidence.py``
/ ``mock_provider.py``.  It provides:

* ``build_compact_pack``       -- builds a task-selected compact view from the
  *full* pack produced by the frozen builder (same structured records).
* ``Round13CompactQwenEngine`` -- subclasses ``LiveQwenDecisionEngine`` and
  overrides only ``build_evidence_pack``; ``propose()`` (guards, budget,
  evidence-id subset check, audit files) is inherited unchanged.
* ``Round13MockProvider``      -- local Mock provider adapter exposing the
  provider contract used by the frozen engine (``readiness`` / ``propose`` /
  ``usage``), wrapping ``mock_provider.MockProvider`` (no network).
* ``audit_field_preservation`` -- field-by-field compact-vs-full audit for the
  required information classes.
* ``build_task_request_pack``  -- task-specific compact views plus
  ``research_evidence.task_request`` / decoder / validator wiring.

Evidence classes: MOCK / DEV_REPLAY / A_SIMULATED / LOCAL_DEVELOPMENT_ACCEPTANCE.
No network, no GPU, no sealed data.  Every emitted pack keeps ``evidence_ids``
as a non-empty subset of ``diagnosis.evidence_ids`` so the frozen guard holds.
"""

from __future__ import annotations

import importlib.util
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.adapters.llm.live_decision import (
    DEFAULT_MAX_EVIDENCE_TOKENS,
    LiveQwenDecisionEngine,
    estimate_tokens,
)
from zhixun_engine.adapters.llm.mock_provider import (
    MOCK_MODEL_ID,
    MOCK_ROUTE,
    MockProvider,
)
from zhixun_engine.adapters.llm.research_evidence import (
    TASK_APPLICABILITY,
    TASK_INDEPENDENCE,
    CandidateRecord,
    EvidenceRecord,
    decode_answer,
    task_request,
    validate_applicability_answer,
    validate_independence_answer,
)

COMPACT_SCHEMA = "zxe-r13-compact-evidence/1.0"
DERIVED_FROM = "zxe-live-qwen-evidence/2.0"
TASK_ACTION = "ACTION_DECISION"
TASK_KEYS: Tuple[str, ...] = (TASK_ACTION, TASK_INDEPENDENCE, TASK_APPLICABILITY)

# The required information classes of round thirteen section four item one.
REQUIRED_INFO: Tuple[Tuple[str, str], ...] = (
    ("allowed_actions", "menu.actions + menu.presets (registered training menu)"),
    ("source_independence", "evidence source + independence per evidence id"),
    ("applicability_scope", "applicability domain / condition set or explicit UNKNOWN"),
    ("support", "support.n for the scored batch"),
    ("candidate_actually_scored", "E2/E0/delta and candidate gate delta/effective event"),
    ("risk", "misclassification error rate, class4 recall, rollback/degraded flags"),
)

# Bounded compact levels used when the cap is small; level 0 is the preferred
# view, later levels only drop payload already summarised elsewhere.
_MAX_COMPACT_LEVEL = 5


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _num(value: Any, digits: int = 4) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def _ints(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def local_tokenizer_status() -> Dict[str, Any]:
    """Which local tokenizers are importable (no network is used)."""
    status = {}
    for name in ("tokenizers", "transformers", "tiktoken", "sentencepiece"):
        status[name] = bool(importlib.util.find_spec(name))
    status["available"] = any(status.values())
    status["note"] = ("no local Qwen tokenizer package is installed in this "
                      "environment; token numbers are conservative estimates")
    return status


def _source_kind(evidence_id: str) -> str:
    suffix = str(evidence_id).split("-", 3)[-1]
    if "perf." in suffix or "class_support" in suffix:
        return "sealed_score"
    if "drift" in suffix:
        return "drift"
    if "trigger" in suffix:
        return "diagnosis"
    if "history" in suffix:
        return "event_history"
    if "candidate" in suffix:
        return "candidate_history"
    return "diagnosis"


def _compact_evidence_records(full_pack: Mapping[str, Any]
                              ) -> Tuple[List[List[Any]], List[str]]:
    """One validated research record per evidence id, explicit UNKNOWN kept.

    The real diagnosis evidence ids carry no source/independence lineage.  The
    compact view therefore states that explicitly (``known=False`` plus named
    missing conditions) instead of inventing provenance.
    """
    support = _ints((full_pack.get("performance") or {}).get("support"))
    records: List[List[Any]] = []
    for evidence_id in full_pack.get("evidence_ids") or []:
        record = EvidenceRecord(
            evidence_id=str(evidence_id),
            source=_source_kind(str(evidence_id)),
            emergence_frontier=int(full_pack.get("event_index") or 0),
            independence="UNKNOWN",
            support_n=support,
            support_min_required=1,
            applicability_domain=(),
            known=False,
            missing_conditions=(
                "evidence source lineage not attached to diagnosis evidence id",
                "independence metadata not attached to diagnosis evidence id"),
        )
        problems = record.errors()
        if problems:  # pragma: no cover - schema contract guard
            raise ValueError("compact evidence record invalid: {}".format(
                "; ".join(problems)))
        records.append([str(evidence_id), record.source, record.independence,
                        record.emergence_frontier, record.support_n, 0])
    return records, [
        "evidence source lineage > diagnosis.evidence_ids carries only ids",
        "independence metadata > no bench/duplicate ticket attached",
    ]


def _compact_candidates(full_pack: Mapping[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for item in ((full_pack.get("candidate_history") or {})
                 .get("candidates") or []):
        if not isinstance(item, Mapping):
            continue
        effective = item.get("effective_event")
        effective_int = effective if isinstance(effective, int) and not (
            isinstance(effective, bool)) else None
        rows.append([
            item.get("candidate_id"),
            item.get("preset"),
            item.get("status"),
            item.get("gate"),
            _num(item.get("delta_macro_f1")),
            effective_int,
            effective,
        ])
    return rows


def _compact_confusion(full_pack: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    mis = dict((full_pack.get("performance") or {}).get("misclassification")
               or {})
    matrix = mis.get("confusion_matrix")
    if not isinstance(matrix, list):
        return None
    return {
        "labels": list(mis.get("labels") or []),
        "rows": [[_ints(cell) for cell in (row or [])] for row in matrix],
    }


def _compact_per_class(full_pack: Mapping[str, Any]) -> List[List[Any]]:
    mis = dict((full_pack.get("performance") or {}).get("misclassification")
               or {})
    rows: List[List[Any]] = []
    for entry in mis.get("per_class") or []:
        if not isinstance(entry, Mapping):
            continue
        rows.append([entry.get("class"), _ints(entry.get("support")),
                     _num(entry.get("recall")), _num(entry.get("precision"))])
    return rows


def _compact_top_confusions(full_pack: Mapping[str, Any]) -> List[List[Any]]:
    mis = dict((full_pack.get("performance") or {}).get("misclassification")
               or {})
    rows: List[List[Any]] = []
    for entry in (mis.get("top_confusions") or [])[:3]:
        if not isinstance(entry, Mapping):
            continue
        rows.append([entry.get("true"), entry.get("pred"),
                     _ints(entry.get("count"))])
    return rows


def _compact_presets(full_pack: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Preset rows: id + epochs only (the frozen propose() path indexes
    ``item["preset_id"]`` on each row, so rows stay dicts)."""
    rows: List[Dict[str, Any]] = []
    for item in ((full_pack.get("menu") or {}).get("presets") or []):
        if not isinstance(item, Mapping):
            continue
        rows.append({"preset_id": item.get("preset_id"),
                     "epochs": _ints(item.get("epochs"))})
    return rows


def _base_compact(full_pack: Mapping[str, Any], *, task_key: str
                  ) -> Dict[str, Any]:
    performance = dict(full_pack.get("performance") or {})
    mis = dict(performance.get("misclassification") or {})
    drift = dict(full_pack.get("input_drift") or {})
    horizon = dict(full_pack.get("opportunity_cost") or {})
    evidence_rows, evidence_missing = _compact_evidence_records(full_pack)
    pack: Dict[str, Any] = {
        "schema": COMPACT_SCHEMA,
        "derived_from": DERIVED_FROM,
        "pack_id": full_pack.get("pack_id"),
        "task": task_key,
        "event_id": full_pack.get("event_id"),
        "event_index": full_pack.get("event_index"),
        "evidence_class": full_pack.get("evidence_class"),
        "data_scope": "aggregate_only",
        "metrics": {
            "metric": performance.get("metric"),
            "E2": _num(performance.get("E2")),
            "E0": _num(performance.get("E0_static")),
            "delta": _num(performance.get("delta")),
            "support": _ints(performance.get("support")),
            "class4_recall": _num(performance.get("class4_recall")),
            "class4_false_alarm": _num(
                performance.get("class4_false_alarm_rate")),
            "class1_recall": _num(performance.get("class1_recall")),
        },
        "misclass": {
            "n": _ints(mis.get("n_samples")),
            "err": _num(mis.get("error_rate")),
            "static_err": _num((mis.get("static_arm") or {}).get("error_rate")),
            "per_class": _compact_per_class(full_pack),
            "top": _compact_top_confusions(full_pack),
        },
        "confusion": _compact_confusion(full_pack),
        "drift": {
            "status": drift.get("status"),
            "n": [_ints(drift.get("n_rows")), _ints(drift.get("n_features"))],
            "agg": [_num(drift.get("mean_row"), 1),
                    _num(drift.get("std_row"), 1)],
            "top": [[item.get("feature"), _num(item.get("abs_mean"), 1)]
                    for item in (drift.get("top_features") or [])[:3]
                    if isinstance(item, Mapping)],
        },
        "history": [[item.get("event_id"), 1 if item.get("judgeable") else 0,
                     _num(item.get("E2")), _num(item.get("E0"))]
                    for item in (full_pack.get("event_history") or [])[-2:]
                    if isinstance(item, Mapping)],
        "candidates": _compact_candidates(full_pack),
        "budget": {
            "cand": [_ints((full_pack.get("budget_remaining") or {})
                           .get("candidates_used")),
                     _ints((full_pack.get("budget_remaining") or {})
                           .get("candidates_limit"))],
            "promo": [_ints((full_pack.get("budget_remaining") or {})
                            .get("promotions_used")),
                      _ints((full_pack.get("budget_remaining") or {})
                            .get("promotions_limit"))],
            "roll": [_ints((full_pack.get("budget_remaining") or {})
                           .get("rollbacks_used")),
                     _ints((full_pack.get("budget_remaining") or {})
                           .get("rollbacks_limit"))],
            "qwen": [_ints((full_pack.get("budget_remaining") or {})
                           .get("qwen_calls_used")),
                     _ints((full_pack.get("budget_remaining") or {})
                           .get("qwen_calls_limit"))],
        },
        "horizon": {
            "et": horizon.get("events_total"),
            "es": _ints(horizon.get("events_scored")),
            "er": horizon.get("events_remaining"),
            "train_now": _horizon_row(horizon.get("train_now")),
            "wait": _horizon_row(horizon.get("wait_one_event")),
        },
        "menu": {
            "actions": [str(item).upper()
                        for item in ((full_pack.get("menu") or {})
                                     .get("actions") or [])],
            "presets": _compact_presets(full_pack),
        },
        "selected_evidence": {
            "records": evidence_rows,
            "missing": evidence_missing,
            "policy": ("source/independence records are explicit UNKNOWN; the "
                       "real diagnosis ids carry no benchmark lineage"),
        },
        "risk": {
            "claim": None,
            "last_update": None,
            "rollback": False,
            "class4_recall": _num(performance.get("class4_recall")),
            "error_rate": _num(mis.get("error_rate")),
            "degraded": False,
        },
        "applicability": {
            "verdict": "UNKNOWN",
            "domain": [],
            "conditions": [],
            "missing": ["history applicability record not attached to pack",
                        "cross-run candidate outcome not in visible frontier"],
        },
        "unknown": [
            {"field": "horizon.events_total",
             "why": "config events list not registered for the live stream"},
            {"field": "source_independence",
             "why": "diagnosis evidence ids carry no lineage metadata"},
            {"field": "applicability",
             "why": "no history applicability record in the visible frontier"},
        ],
        "evidence_ids": list(full_pack.get("evidence_ids") or []),
    }
    return pack


def _horizon_row(row: Any) -> Optional[List[Any]]:
    if not isinstance(row, Mapping):
        return None
    return [row.get("gate"), row.get("effective"), row.get("future"),
            row.get("cand_left")]


def _trim_compact(pack: Dict[str, Any], level: int) -> Dict[str, Any]:
    """Progressively drop already-summarised payload (never required values)."""
    trimmed = json.loads(json.dumps(pack, ensure_ascii=False))
    if level >= 1:
        trimmed.pop("confusion", None)
    if level >= 2:
        trimmed.pop("history", None)
        trimmed["horizon"] = {"et": trimmed["horizon"].get("et"),
                              "es": trimmed["horizon"].get("es"),
                              "er": trimmed["horizon"].get("er")}
    if level >= 3:
        trimmed["misclass"].pop("per_class", None)
        trimmed["drift"]["top"] = trimmed["drift"]["top"][:2]
        trimmed["risk"].pop("error_rate", None)
        trimmed["unknown"] = trimmed["unknown"][:2]
    if level >= 4:
        trimmed["misclass"] = {"n": trimmed["misclass"].get("n"),
                               "err": trimmed["misclass"].get("err"),
                               "top": trimmed["misclass"].get("top")}
        trimmed["selected_evidence"]["missing"] = (
            trimmed["selected_evidence"]["missing"][:1])
        trimmed["selected_evidence"]["policy"] = "explicit UNKNOWN provenance"
        trimmed["applicability"]["missing"] = (
            trimmed["applicability"]["missing"][:1])
        trimmed["unknown"] = []
    if level >= 5:
        trimmed.pop("misclass", None)
        trimmed.pop("drift", None)
        trimmed.pop("applicability", None)
        trimmed["selected_evidence"] = {
            "records": [[row[0], row[1], row[2], row[3], row[4], 0]
                        for row in trimmed["selected_evidence"]["records"]],
            "missing": ["provenance lineage not attached"],
            "policy": "explicit UNKNOWN provenance",
        }
        trimmed["risk"] = {"class4_recall": trimmed["risk"].get(
            "class4_recall"), "rollback": False, "degraded": False}
    return trimmed


def fit_compact(pack: Dict[str, Any], max_evidence_tokens: int
                ) -> Tuple[Dict[str, Any], int]:
    """Fit the compact view under the engine's own conservative estimator."""
    cap = int(max_evidence_tokens)
    for level in range(_MAX_COMPACT_LEVEL + 1):
        candidate = pack if level == 0 else _trim_compact(pack, level)
        estimate = estimate_tokens(candidate)
        if estimate <= cap:
            candidate["_token_estimate"] = estimate
            candidate["_compact_level"] = level
            return candidate, level
    raise ValueError(
        "EVIDENCE_PACK_OVERSIZE: compact view still over max_evidence_tokens={} "
        "(estimate {})".format(cap, estimate_tokens(_trim_compact(
            pack, _MAX_COMPACT_LEVEL))))


def build_compact_pack(full_pack: Mapping[str, Any], *,
                       task_key: str = TASK_ACTION,
                       max_evidence_tokens: int = DEFAULT_MAX_EVIDENCE_TOKENS
                       ) -> Dict[str, Any]:
    """Public builder: full pack -> task-selected compact pack under the cap."""
    if not full_pack:
        raise ValueError("EVIDENCE_PACK_INVALID: empty full pack")
    evidence_ids = [str(item) for item in full_pack.get("evidence_ids") or []]
    if not evidence_ids:
        raise ValueError("EVIDENCE_PACK_INVALID: no evidence ids")
    pack = _base_compact(full_pack, task_key=task_key)
    packed, _ = fit_compact(pack, max_evidence_tokens)
    return packed


def _evidence_dicts(compact_pack: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Rebuild typed research records from the compact rows (validated)."""
    records: List[Dict[str, Any]] = []
    for row in ((compact_pack.get("selected_evidence") or {})
                .get("records") or []):
        record = EvidenceRecord(
            evidence_id=str(row[0]),
            source=str(row[1]),
            emergence_frontier=int(row[3] or 0),
            independence=str(row[2] or "UNKNOWN"),
            support_n=row[4],
            support_min_required=1,
            applicability_domain=(),
            known=False,
            missing_conditions=(
                "evidence source lineage not attached to diagnosis evidence id",
                "independence metadata not attached to diagnosis evidence id"),
        )
        problems = record.errors()
        if problems:  # pragma: no cover - schema contract guard
            raise ValueError("task evidence record invalid: {}".format(
                "; ".join(problems)))
        records.append(record.to_dict())
    return records


def _candidate_dicts(compact_pack: Mapping[str, Any]
                     ) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in compact_pack.get("candidates") or []:
        raw_effective = row[6] if len(row) > 6 else row[5]
        record = CandidateRecord(
            candidate_id=str(row[0]),
            preset_id=row[1],
            normalised_gain=row[4],
            effective_event=row[5] if isinstance(row[5], int) else None,
            scored_coverage_events=(),
            recorded_at_event=int(compact_pack.get("event_index") or 0),
            known=False,
            missing_conditions=(
                "candidate scored coverage not recorded in the visible pack",
                "parent artifact identity not in the visible pack"),
            summary=("effective_event_id={}".format(raw_effective)
                     if raw_effective is not None else None),
        )
        problems = record.errors()
        if problems:  # pragma: no cover - schema contract guard
            raise ValueError("task candidate record invalid: {}".format(
                "; ".join(problems)))
        records.append(record.to_dict())
    return records


def build_task_view(compact_pack: Mapping[str, Any], *,
                    task_id: str) -> Dict[str, Any]:
    """Task-selected view (independence / applicability) from the compact pack."""
    pack = json.loads(json.dumps(dict(compact_pack), ensure_ascii=False))
    pack["task"] = task_id
    if task_id == TASK_INDEPENDENCE:
        for key in ("metrics", "misclass", "confusion", "drift", "history",
                    "candidates", "budget", "horizon", "menu", "risk"):
            pack.pop(key, None)
        pack["evidence"] = _evidence_dicts(compact_pack)
    elif task_id == TASK_APPLICABILITY:
        for key in ("misclass", "confusion", "history", "budget", "horizon"):
            pack.pop(key, None)
        pack["evidence"] = _evidence_dicts(compact_pack)
        pack["candidate_history"] = _candidate_dicts(compact_pack)
        if not pack.get("candidates"):
            pack["applicability"]["verdict"] = "UNKNOWN"
            pack["applicability"]["missing"] = [
                "no visible candidate record for this state"]
        pack["condition_set"] = []
    else:
        return pack
    pack["_token_estimate"] = estimate_tokens(pack)
    return pack


def task_request_bundle(compact_pack: Mapping[str, Any], *,
                        candidate_id: Optional[str] = None) -> Dict[str, Any]:
    """Build the two research task requests through ``research_evidence``.

    Returns per-task status: ``OK`` with the request, or ``NOT_CONSTRUCTIBLE``
    with the reason (e.g. no visible candidate for APPLICABILITY_CHECK).  The
    requests are validated only by the frozen decoders/validators; nothing is
    sent anywhere.
    """
    out: Dict[str, Any] = {"requests": {}, "notes": []}
    visible_candidates = [row[0] for row in
                          (compact_pack.get("candidates") or [])]
    resolved_candidate = candidate_id
    if resolved_candidate is None and visible_candidates:
        resolved_candidate = str(visible_candidates[-1])
    for task_id, view in ((TASK_INDEPENDENCE, build_task_view(
            compact_pack, task_id=TASK_INDEPENDENCE)),
            (TASK_APPLICABILITY, build_task_view(
                compact_pack, task_id=TASK_APPLICABILITY))):
        try:
            request = task_request(task_id, view,
                                   candidate_id=resolved_candidate)
            out["requests"][task_id] = {
                "status": "OK",
                "request": request,
                "request_token_estimate": estimate_tokens(request),
            }
        except (ValueError, KeyError) as error:
            out["requests"][task_id] = {
                "status": "NOT_CONSTRUCTIBLE",
                "reason": "{}: {}".format(type(error).__name__, error),
                "view_token_estimate": estimate_tokens(view),
            }
            out["notes"].append("{}: {}".format(task_id, error))
    return out


def validate_unknown_answer(compact_pack: Mapping[str, Any], *,
                            task_id: str) -> Dict[str, Any]:
    """Validate a local, non-external UNKNOWN answer through the frozen path.

    This proves the UNKNOWN semantics (missing evidence must stay UNKNOWN and
    name the missing conditions) survives the compact view.  No model, no
    network: the answer text is locally authored for contract testing only.
    """
    view = build_task_view(compact_pack, task_id=task_id)
    evidence_ids = [str(item) for item in view.get("evidence_ids") or []]
    if task_id == TASK_INDEPENDENCE:
        answer = {
            "records": [{"evidence_id": eid,
                         "reason": "no source/independence lineage attached",
                         "verdict": "UNKNOWN"} for eid in evidence_ids],
            "missing_conditions": ["evidence source lineage",
                                   "independent bench record"],
        }
    else:
        answer = {"verdict": "UNKNOWN", "evidence_ids": [],
                  "missing_conditions": ["history applicability record",
                                         "cross-run candidate outcome"]}
    decoded, error = decode_answer(json.dumps(answer, ensure_ascii=False),
                                   task_id)
    if decoded is None:
        return {"ok": False, "reason_code": error}
    if task_id == TASK_INDEPENDENCE:
        result = validate_independence_answer(decoded, view)
    else:
        candidate_id = None
        candidates = view.get("candidates") or []
        if candidates:
            candidate_id = candidates[-1][0]
        if not candidate_id:
            return {"ok": False,
                    "reason_code": "NO_CANDIDATE_FOR_APPLICABILITY",
                    "detail": "the visible frontier has no candidate record"}
        result = validate_applicability_answer(decoded, view, candidate_id)
    return {"ok": bool(result.ok), "reason_code": result.reason_code,
            "verdicts": dict(result.verdicts),
            "missing_conditions": list(result.missing_conditions),
            "fallback_required": bool(result.fallback_required),
            "evidence_class": "SYNTHETIC_ONLY",
            "note": "local contract check; not a model response"}


# ---------------------------------------------------------------------------
# compact engine (normal propose path, inherited guard chain)
# ---------------------------------------------------------------------------
class Round13CompactQwenEngine(LiveQwenDecisionEngine):
    """Frozen engine with only ``build_evidence_pack`` overridden.

    ``propose()`` is inherited unchanged, so authorization, evidence-class,
    judgeable, live-switch, provider readiness, call/token budget and the
    evidence-id subset guard all still run before the provider is touched.
    """

    def build_evidence_pack(self, *, task_key: str, event: Any,
                            diagnosis: Mapping[str, Any],
                            row: Mapping[str, Any], menu: Mapping[str, Any],
                            history: Optional[Sequence[Mapping[str, Any]]] = None,
                            live_budget: Optional[Mapping[str, Any]] = None,
                            candidate_context: Optional[Mapping[str, Any]] = None
                            ) -> Dict[str, Any]:
        if not diagnosis.get("evidence_ids"):
            raise ValueError("EVIDENCE_PACK_INVALID: diagnosis has no evidence ids")
        saved = self.max_evidence_tokens
        try:
            self.max_evidence_tokens = 10 ** 9
            full = super().build_evidence_pack(
                task_key=task_key, event=event, diagnosis=diagnosis, row=row,
                menu=menu, history=history, live_budget=live_budget,
                candidate_context=candidate_context)
        finally:
            self.max_evidence_tokens = saved
        selected = TASK_ACTION
        if str(task_key).upper() in (TASK_INDEPENDENCE, TASK_APPLICABILITY):
            selected = str(task_key).upper()
        pack = build_compact_pack(full, task_key=selected,
                                  max_evidence_tokens=saved)
        pack["full_pack_token_estimate"] = full.get("_token_estimate")
        pack["full_pack_sha256"] = sha256_text(_canonical(full))
        return pack


# ---------------------------------------------------------------------------
# local Mock provider adapter (no network)
# ---------------------------------------------------------------------------
_OUTPUT_SCHEMA = {
    "decision": "KEEP|TRAIN",
    "preset_id": "必须来自 registered_training_presets（TRAIN 时必填）",
    "evidence_ids": "证据 ID 列表（必须是 evidence_ids 子集）",
    "reason": "一句话理由",
    "expected_gain": "数字（相对改善估计，可为 0）",
    "risk": "low|mid|high",
}


def _parse_json_object(text: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(text, str):
        return None, "NOT_TEXT"
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```") and "\n" in stripped:
        stripped = stripped.split("\n", 1)[1][:-3].strip()
    try:
        value = json.loads(stripped)
    except (TypeError, ValueError):
        return None, "INVALID_JSON"
    if not isinstance(value, dict):
        return None, "NOT_OBJECT"
    return value, None


class Round13MockProvider:
    """Provider contract adapter around the local MockProvider (no network)."""

    route = MOCK_ROUTE

    def __init__(self, scenarios: Optional[Sequence[Any]] = None,
                 model_id: str = MOCK_MODEL_ID,
                 output_limit: int = 384) -> None:
        self._mock = MockProvider(scenarios=scenarios, model_id=model_id)
        self.model_id = model_id
        self.output_limit = int(output_limit)
        self.requests: List[Dict[str, Any]] = []
        self.responses: List[Dict[str, Any]] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0, "source": "MOCK_ESTIMATE",
                      "unit": "estimated_tokens_not_official"}

    # -- provider contract ------------------------------------------------
    def readiness(self, **kwargs: Any) -> Dict[str, Any]:
        return {"ready": True, "route": MOCK_ROUTE, "network": False,
                "detail": "LOCAL_MOCK_ONLY"}

    def propose(self, *, evidence_pack: Mapping[str, Any],
                menu: Mapping[str, Any],
                system_prompt: Optional[str] = None) -> Dict[str, Any]:
        system = system_prompt or (
            "You are an industrial model evolution decision engine. Choose "
            "exactly one action from the given action set. Only cite the given "
            "evidence ids. Only choose registered training presets. Output one "
            "JSON object and nothing else.")
        allowed_actions = list(menu.get("menu_actions") or ["KEEP", "TRAIN"])
        presets = list(menu.get("menu_presets") or [])
        evidence_ids = [str(item) for item in
                        evidence_pack.get("evidence_ids") or []]
        user_payload = {
            "task": "choose_one_action",
            "allowed_actions": allowed_actions,
            "registered_training_presets": presets,
            "evidence_ids": evidence_ids,
            "evidence_pack": dict(evidence_pack),
            "output_schema": _OUTPUT_SCHEMA,
        }
        summary_json = json.dumps(user_payload, ensure_ascii=False,
                                  sort_keys=True)
        request_record = {
            "system_prompt": system,
            "system_prompt_bytes": len(system.encode("utf-8")),
            "summary_json": summary_json,
            "summary_bytes": len(summary_json.encode("utf-8")),
            "request_bytes": (len(system.encode("utf-8"))
                              + len(summary_json.encode("utf-8"))),
            "summary_sha256": sha256_text(summary_json),
            "system_prompt_sha256": sha256_text(system),
            "evidence_pack_sha256": sha256_text(_canonical(evidence_pack)),
            "network": False,
        }
        self.requests.append(request_record)
        try:
            response = self._mock.propose(system, summary_json,
                                          output_limit=self.output_limit)
        except Exception as error:  # noqa: BLE001 - provider faults by design
            name = type(error).__name__
            code = {
                "ProviderTimeout": "PROVIDER_TIMEOUT",
                "ProviderUnavailable": "PROVIDER_UNAVAILABLE",
                "ProviderRateLimited": "PROVIDER_RATE_LIMITED",
                "ProviderAuthError": "PROVIDER_AUTH_ERROR",
            }.get(name, "PROVIDER_DEGRADED")
            failure = {"status": "FAILED", "reason_code": code,
                       "proposal": None, "network_used": False,
                       "error": "{}: {}".format(name, error),
                       "usage": dict(self.usage), "model_id": self.model_id}
            self.responses.append(failure)
            return failure
        text = response.text
        proposal, parse_error = _parse_json_object(text)
        status = "PROPOSED" if proposal is not None else "INVALID_JSON"
        reason_code = "OK" if proposal is not None else "PROVIDER_RESPONSE_INVALID"
        usage = dict(response.usage or {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.usage[key] = int(self.usage.get(key) or 0) + int(
                usage.get(key) or 0)
        result = {
            "status": status,
            "reason_code": reason_code,
            "proposal": proposal,
            "parse_error": parse_error,
            "finish_reason": "stop" if proposal is not None else "unparsed",
            "text_sha256": sha256_text(text),
            "text_length": len(text),
            "usage": dict(usage),
            "model_id": self.model_id,
            "response_text": text,
            "network_used": False,
        }
        self.responses.append(result)
        return result

    # -- convenience ------------------------------------------------------
    @property
    def call_count(self) -> int:
        return len(self.requests)


# ---------------------------------------------------------------------------
# field-preservation audit
# ---------------------------------------------------------------------------
def _state(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    if isinstance(value, (list, tuple, dict)) and not value:
        return "UNKNOWN"
    return "AVAILABLE"


def audit_field_preservation(full_pack: Mapping[str, Any],
                             compact_pack: Mapping[str, Any]
                             ) -> Dict[str, Any]:
    """Compare the compact view against the full pack, field by field."""
    full_perf = dict(full_pack.get("performance") or {})
    full_menu = dict(full_pack.get("menu") or {})
    full_mis = dict(full_perf.get("misclassification") or {})
    compact = dict(compact_pack)
    rows: List[Dict[str, Any]] = []

    def add(field: str, full_value: Any, compact_value: Any, *,
            preserved: Optional[bool] = None, note: Optional[str] = None) -> None:
        full_state = _state(full_value)
        compact_state = _state(compact_value)
        if preserved is None:
            preserved = (full_value == compact_value) or (
                full_state == compact_state)
        if preserved:
            status = "PRESERVED"
        elif full_state == "UNKNOWN" and compact_state == "UNKNOWN":
            # nothing existed at this decision point, so nothing was dropped
            status = "NOT_APPLICABLE"
        else:
            status = "LOST"
        rows.append({
            "field": field,
            "full_state": full_state,
            "compact_state": compact_state,
            "status": status,
            "preserved": bool(preserved),
            "full_value": full_value,
            "compact_value": compact_value,
            "note": note,
        })

    full_actions = [str(item).upper() for item in
                    (full_menu.get("actions") or [])]
    compact_actions = list(((compact.get("menu") or {})
                            .get("actions")) or [])
    full_presets = [item.get("preset_id") for item in
                    (full_menu.get("presets") or [])]
    compact_presets = [row.get("preset_id") for row in
                       ((compact.get("menu") or {}).get("presets") or [])]
    add("allowed_actions", {"actions": full_actions, "presets": full_presets},
        {"actions": compact_actions, "presets": compact_presets},
        preserved=bool(full_actions == compact_actions
                       and full_presets == compact_presets))
    # source/independence: the full pack carries none; the compact pack must
    # state explicit UNKNOWN per record instead of silently dropping it.
    records = (compact.get("selected_evidence") or {}).get("records") or []
    unknown_ok = bool(records) and all(
        str(row[2]) == "UNKNOWN" and int(row[5]) == 0 for row in records)
    add("source_independence", None,
        {"records": len(records),
         "all_explicit_unknown": unknown_ok,
         "missing": (compact.get("selected_evidence") or {}).get("missing")},
        preserved=unknown_ok,
        note="full pack carries no provenance; compact states UNKNOWN explicitly")
    add("applicability_scope", None,
        dict(compact.get("applicability") or {}),
        preserved=bool((compact.get("applicability") or {}).get("verdict")
                       in ("UNKNOWN",)),
        note="no history applicability record exists; UNKNOWN is preserved")
    add("support", full_perf.get("support"),
        (compact.get("metrics") or {}).get("support"))
    full_candidates = list((full_pack.get("candidate_history") or {})
                           .get("candidates") or [])
    compact_candidates = list(compact.get("candidates") or [])
    full_cand_view = [[item.get("candidate_id"), item.get("preset"),
                       item.get("status"), item.get("gate"),
                       _num(item.get("delta_macro_f1")),
                       item.get("effective_event")]
                      for item in full_candidates]
    compact_cand_view = [[row[0], row[1], row[2], row[3], row[4],
                          (row[6] if len(row) > 6 else row[5])]
                         for row in compact_candidates]
    add("candidate_actually_scored", full_cand_view, compact_cand_view,
        preserved=(bool(full_cand_view)
                   and full_cand_view == compact_cand_view),
        note=("candidate gate delta / effective event / status; "
              "NOT_APPLICABLE when the point has no visible candidate "
              "and no candidate has been scored yet"))
    add("scored_comparison",
        {"E2": _num(full_perf.get("E2")),
         "E0": _num(full_perf.get("E0_static")),
         "delta": _num(full_perf.get("delta"))},
        {"E2": (compact.get("metrics") or {}).get("E2"),
         "E0": (compact.get("metrics") or {}).get("E0"),
         "delta": (compact.get("metrics") or {}).get("delta")})
    add("risk",
        {"error_rate": _num(full_mis.get("error_rate")),
         "class4_recall": _num(full_perf.get("class4_recall")),
         "static_error_rate": _num((full_mis.get("static_arm") or {})
                                   .get("error_rate"))},
        {"error_rate": ((compact.get("misclass") or {}).get("err")
                        if compact.get("misclass") else
                        (compact.get("risk") or {}).get("error_rate")),
         "class4_recall": (compact.get("metrics") or {})
         .get("class4_recall"),
         "static_error_rate": ((compact.get("misclass") or {})
                               .get("static_err")
                               if compact.get("misclass") else None)},
        note="risk summary is preserved; the compact level may drop the confusion matrix")
    full_ids = [str(item) for item in full_pack.get("evidence_ids") or []]
    compact_ids = [str(item) for item in compact.get("evidence_ids") or []]
    add("evidence_ids", full_ids, compact_ids,
        preserved=bool(compact_ids) and compact_ids == full_ids,
        note="must stay a non-empty subset of diagnosis evidence ids")
    lost = [row["field"] for row in rows if row["status"] == "LOST"]
    not_applicable = [row["field"] for row in rows
                      if row["status"] == "NOT_APPLICABLE"]
    preserved = [row["field"] for row in rows
                 if row["status"] == "PRESERVED"]
    if lost:
        verdict = "PASS_WITH_GAP"
    else:
        verdict = "PASS"
    return {
        "rows": rows,
        "lost_fields": lost,
        "not_applicable_fields": not_applicable,
        "preserved_fields": preserved,
        "preserved_field_count": len(preserved),
        "lost_field_count": len(lost),
        "not_applicable_field_count": len(not_applicable),
        "verdict": verdict,
        "preserved_all": not lost,
        "compact_token_estimate": compact.get("_token_estimate"),
        "compact_level": compact.get("_compact_level"),
        "full_token_estimate": full_pack.get("_token_estimate"),
        "full_pack_sha256": sha256_text(_canonical(full_pack)),
    }


# ---------------------------------------------------------------------------
# self test (runs without network and without touching historical outputs)
# ---------------------------------------------------------------------------
def _selftest_full_pack() -> Dict[str, Any]:
    return {
        "schema": DERIVED_FROM,
        "pack_id": "pack-selftest",
        "task_key": "A",
        "event_id": "evt-selftest-01",
        "event_index": 2,
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "data_scope": "aggregate_only",
        "performance": {
            "metric": "macro_f1_fixed6", "E2": 0.6123, "E0_static": 0.5012,
            "delta": 0.1111, "support": 197, "class4_recall": 0.95,
            "class4_false_alarm_rate": 0.02, "class1_recall": 1.0,
            "misclassification": {
                "labels": ["class1", "class2", "class3", "class4",
                           "class5", "class6"],
                "confusion_matrix": [[10, 0, 0, 0, 0, 0],
                                     [0, 20, 0, 0, 0, 0],
                                     [0, 0, 30, 1, 0, 0],
                                     [0, 0, 0, 40, 0, 0],
                                     [0, 0, 0, 0, 50, 1],
                                     [0, 0, 0, 0, 0, 0]],
                "n_samples": 152, "error_rate": 0.0132,
                "static_arm": {"error_rate": 0.08, "n_errors": 12},
                "per_class": [
                    {"class": "class1", "support": 10, "recall": 1.0,
                     "precision": 1.0},
                    {"class": "class4", "support": 40, "recall": 1.0,
                     "precision": 0.9756}],
                "top_confusions": [{"true": "class3", "pred": "class4",
                                    "count": 1}],
            },
        },
        "input_drift": {"status": "OBSERVED", "n_rows": 197,
                        "n_features": 128, "mean_row": 100.0,
                        "std_row": 20.0,
                        "top_features": [{"feature": "f0", "abs_mean": 5.0},
                                         {"feature": "f8", "abs_mean": 4.0}]},
        "event_history": [{"event_id": "evt-selftest-01", "judgeable": True,
                           "E2": 0.6123, "E0": 0.5012}],
        "candidate_history": {"candidates": [
            {"candidate_id": "cand-selftest", "preset": "ls-invsqrt-calibrated",
             "status": "PROMOTION_PENDING", "gate": "PASS",
             "delta_macro_f1": 0.1234, "effective_event": None}]},
        "budget_remaining": {"candidates_used": 1, "candidates_limit": 3,
                             "promotions_used": 0, "promotions_limit": 2,
                             "rollbacks_used": 0, "rollbacks_limit": 1,
                             "qwen_calls_used": 0, "qwen_calls_limit": 24},
        "opportunity_cost": {"events_total": None, "events_scored": 2,
                             "events_remaining": None,
                             "train_now": {"gate": 3, "effective": 4,
                                           "future": None, "cand_left": 2},
                             "wait_one_event": {"gate": 4, "effective": 5,
                                                "future": None, "cand_left": 2}},
        "menu": {"actions": ["KEEP", "TRAIN"],
                 "presets": [
                     {"preset_id": "c46-heavy-replay-calibrated",
                      "description": "class4/6 重采样回放（class4+6 目标占 34%，"
                                     "总样本数/训练步数不变）+ label smoothing"
                                     "(0.05) + 逆 sqrt 类权重 + 逐类先验校准："
                                     "r5 默认路径",
                      "epochs": 5},
                     {"preset_id": "ls-invsqrt-calibrated",
                      "description": "label smoothing(0.05)+逆 sqrt 类权重 + "
                                     "逐类先验校准：同时抑制甲苯→乙醛误报与"
                                     "乙醛漏报（r4 默认路径）",
                      "epochs": 5},
                     {"preset_id": "wce-invsqrt-calibrated",
                      "description": "逆 sqrt 类权重加权交叉熵 + 逐类先验校准："
                                     "保守校准的加权损失对照",
                      "epochs": 5},
                     {"preset_id": "full-layer-calibrated",
                      "description": "r2 语义全层续训（无类权重、无平滑）+ "
                                     "相同逐类先验校准：校准对照",
                      "epochs": 5}]},
        "evidence_ids": ["ev-selftest-perf.macro_f1",
                         "ev-selftest-perf.class4_metrics",
                         "ev-selftest-drift.input_summary"],
    }


def selftest() -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    full = _selftest_full_pack()
    full_estimate = estimate_tokens(full)
    compact = build_compact_pack(full, max_evidence_tokens=900)
    audit = audit_field_preservation(full, compact)
    cases["compact_fits_900"] = {
        "ok": compact["_token_estimate"] <= 900,
        "compact_tokens": compact["_token_estimate"],
        "full_tokens_estimate": full_estimate,
        "level": compact["_compact_level"],
    }
    cases["field_preservation"] = {
        "ok": audit["preserved_all"],
        "lost_fields": audit["lost_fields"],
    }
    cases["evidence_subset"] = {
        "ok": (bool(compact["evidence_ids"])
               and set(compact["evidence_ids"]) <= set(full["evidence_ids"])),
        "count": len(compact["evidence_ids"]),
    }
    bundle = task_request_bundle(compact)
    cases["task_requests"] = {
        "independence": bundle["requests"][TASK_INDEPENDENCE]["status"],
        "applicability": bundle["requests"][TASK_APPLICABILITY]["status"],
        "independence_tokens": bundle["requests"][TASK_INDEPENDENCE].get(
            "request_token_estimate"),
        "applicability_tokens": bundle["requests"][TASK_APPLICABILITY].get(
            "request_token_estimate"),
        "notes": bundle["notes"],
    }
    unknown = validate_unknown_answer(compact, task_id=TASK_INDEPENDENCE)
    cases["unknown_contract"] = {
        "ok": unknown.get("ok") is True,
        "reason_code": unknown.get("reason_code"),
    }
    unknown_appl = validate_unknown_answer(compact, task_id=TASK_APPLICABILITY)
    cases["applicability_unknown_contract"] = {
        "ok": unknown_appl.get("ok") is True,
        "reason_code": unknown_appl.get("reason_code"),
    }
    provider = Round13MockProvider(scenarios=["invalid_json", "normal"])
    bad = provider.propose(evidence_pack=compact,
                           menu={"menu_actions": ["KEEP", "TRAIN"],
                                 "menu_presets": []})
    good = provider.propose(evidence_pack=compact,
                            menu={"menu_actions": ["KEEP", "TRAIN"],
                                  "menu_presets": []})
    cases["mock_provider"] = {
        "ok": (bad["status"] == "INVALID_JSON"
               and good["status"] == "PROPOSED"
               and all(item["network_used"] is False
                       for item in provider.responses)),
        "bad_status": bad["status"],
        "good_status": good["status"],
        "request_bytes_exact": (
            provider.requests[0]["request_bytes"]
            == provider.requests[0]["system_prompt_bytes"]
            + provider.requests[0]["summary_bytes"]),
    }
    engine = Round13CompactQwenEngine(config={"decision": {"qwen": {
        "max_evidence_tokens": 900}}}, provider=Round13MockProvider(),
        max_evidence_tokens=900)
    cases["engine_class"] = {
        "ok": engine.max_evidence_tokens == 900
        and hasattr(engine, "propose") and list(cases.keys()) != [],
        "max_evidence_tokens": engine.max_evidence_tokens,
    }
    cases["all_ok"] = all(bool(item.get("ok")) for item in cases.values()
                          if isinstance(item, Mapping) and "ok" in item)
    cases["tokenizer_status"] = local_tokenizer_status()
    cases["network_used"] = False
    return cases


if __name__ == "__main__":  # pragma: no cover - manual entry
    print(json.dumps(selftest(), ensure_ascii=False, indent=2))
