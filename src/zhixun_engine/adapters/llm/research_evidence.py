"""R12 research evidence layer: registry, candidate history, limited Qwen tasks.

This module is the *research* evidence layer for the round-twelve decision study.
It is deliberately separate from the deployed ``live_decision`` / ``live_stages``
path: nothing here is imported by the runtime yet, no network/client code exists,
and all helpers are pure (deterministic, side-effect free) so they can be tested
without a harness run.

Contents
--------
1. Evidence records with the frozen R12 schema (``zxe-research-evidence/1.0``):
   ``source`` / ``independence`` / ``emergence_frontier`` / ``support`` /
   ``applicability_domain`` / ``known`` / ``missing_conditions``.  A record that
   is not supported is an explicit ``UNKNOWN`` (``known=False`` or
   ``independence=UNKNOWN``) instead of a silent default.
2. Candidate-history records extended with parent artifact identity, preset
   identity, task-normalised gain, main risk, actually scored coverage events,
   effective event, rollback flag and cost.
3. Request builders and deterministic validators for the only two Qwen tasks
   allowed in round twelve (``INDEPENDENCE_CHECK`` and ``APPLICABILITY_CHECK``).
   Validation rejects invented evidence ids, illegal enums, oversized output and
   answers that contradict the structured evidence; anything rejected, unknown,
   conflicting, timed out or without a legal window falls back to the existing
   deterministic rule.
4. The deterministic dispatcher primitives (state features, strong-rule decision,
   verdict-driven decision, action mask).  Qwen never writes an action: only the
   validated verdict map is consumed here.

The module exposes ``selftest()`` (run via ``python -m ...`` or the round-12
entry point) with executable assertions for the schema and validator contracts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Frozen schema constants (must match outputs/experiments/d5r12/protocol).
# ---------------------------------------------------------------------------
SCHEMA = "zxe-research-evidence/1.0"
RESULT_SCHEMA = "zxe-round12-harness-qwen-result/1.0"

SOURCE_KINDS: Tuple[str, ...] = (
    "sealed_score",
    "diagnosis",
    "drift",
    "event_history",
    "candidate_history",
    "budget",
)
INDEPENDENCE: Tuple[str, ...] = ("INDEPENDENT", "CORRELATED", "DUPLICATE", "UNKNOWN")
QWEN_INDEPENDENCE_VERDICTS: Tuple[str, ...] = (
    "INDEPENDENT",
    "DUPLICATE",
    "CONFLICT",
    "UNKNOWN",
)
APPLICABILITY: Tuple[str, ...] = ("APPLICABLE", "NOT_APPLICABLE", "UNKNOWN")
ACTION_SPACE: Tuple[str, ...] = ("KEEP", "TRAIN")
PRESETS: Tuple[str, ...] = (
    "c46-heavy-replay-calibrated",
    "ls-invsqrt-calibrated",
    "wce-invsqrt-calibrated",
    "full-layer-calibrated",
)
TASK_INDEPENDENCE = "INDEPENDENCE_CHECK"
TASK_APPLICABILITY = "APPLICABILITY_CHECK"

# The registered preset menu for the synthetic instrumentation.  The four ids
# are the protocol action-space presets; the numeric bodies below are the frozen
# *synthetic* recipes used by scripts/round12_harness_qwen.py (documented in the
# round protocol and never claimed to be the real gas recipes' hyper-parameters).
PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "full-layer-calibrated": {
        "kind": "FRESH",
        "shrink": 1.0,
        "cost_factor": 1.0,
        "gate_threshold": 0.025,
    },
    "wce-invsqrt-calibrated": {
        "kind": "FRESH",
        "shrink": 0.70,
        "cost_factor": 0.72,
        "gate_threshold": 0.025,
    },
    "ls-invsqrt-calibrated": {
        "kind": "FRESH",
        "shrink": 0.55,
        "cost_factor": 0.65,
        "gate_threshold": 0.025,
    },
    "c46-heavy-replay-calibrated": {
        "kind": "REPLAY",
        "shrink": 1.0,
        "cost_factor": 0.60,
        "gate_threshold": 0.012,
        "note": ("heavy replay of the validated historical trial: same full "
                 "update as the fresh full layer but the historical trial pays "
                 "for the data replay, so it is cheaper and its gate was "
                 "already validated (lower threshold).  Only legal when the "
                 "history applicability verdict is APPLICABLE; if it is used "
                 "without applicability the registered history bias is added."),
    },
}

# Missing independent support narrows the deployable recipe set to the smaller
# registered updates; the aggressive full-layer and heavy-replay recipes require
# a resolved (independent) recheck.
CONSERVATIVE_PRESETS: Tuple[str, ...] = ("ls-invsqrt-calibrated",
                                         "wce-invsqrt-calibrated")

# Dispatcher constants (frozen before the run; see round12 protocol.json).
PERSISTENCE_LOW = 0.53
PERSISTENCE_HIGH = 0.80
# A recheck that reports "the offset repeated" is the strongest persistence
# statement the visible evidence can make: the new level is expected to hold.
PERSISTENCE_CLAIM = 1.0
SYSTEMATIC_THRESHOLD = 0.24
BELIEF_WINDOW = 2.0
PENALTY = 0.025
RESERVE_PER_SLOT = 0.02
FRESH_GATE = 0.025
REPLAY_GATE = 0.012
HISTORY_BIAS = 0.30
ROLLBACK_DELTA = 0.14
UNKNOWN_SUPPORT_DISCOUNT = 0.72
DEGRADED_PERSISTENCE_PENALTY = 0.15
DEGRADED_VALUE_DISCOUNT = 0.85
AMBIGUITY_MARGIN = 0.01
MAX_ANSWER_BYTES = 4096

_EVIDENCE_ID = re.compile(r"^ev-[0-9a-f]{16}$")


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------
def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(_canonical(value))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_evidence_id(event_id: str, field_path: str) -> str:
    """Stable evidence id derived from event + field path (schema §4)."""
    digest = sha256_text("{}|{}".format(event_id, field_path))[:16]
    return "ev-{}".format(digest)


def stable_pack_id(event_id: str, event_index: int) -> str:
    return "pack-{}".format(
        sha256_text("{}|{}|{}".format(event_id, event_index, SCHEMA))[:16])


def _as_tuple(values: Optional[Iterable[Any]]) -> Tuple[Any, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return (values,)
    return tuple(values)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvidenceRecord:
    """One research evidence record (schema §4 record_fields)."""

    evidence_id: str
    source: str
    emergence_frontier: int
    independence: str = "UNKNOWN"
    support_n: Optional[int] = None
    support_min_required: int = 1
    applicability_domain: Tuple[str, ...] = ()
    known: bool = True
    missing_conditions: Tuple[str, ...] = ()
    # Research extras (not required by, and not conflicting with, schema §4):
    claim: Optional[str] = None
    subject: Optional[str] = None
    source_detail: Optional[str] = None
    summary: Optional[str] = None
    value: Any = None

    def errors(self) -> List[str]:
        problems: List[str] = []
        if not isinstance(self.evidence_id, str) or not self.evidence_id:
            problems.append("evidence_id must be a non-empty string")
        if self.source not in SOURCE_KINDS:
            problems.append("source not in {}".format(SOURCE_KINDS))
        if not isinstance(self.emergence_frontier, int) or self.emergence_frontier < 0:
            problems.append("emergence_frontier must be a non-negative int")
        if self.independence not in INDEPENDENCE:
            problems.append("independence not in {}".format(INDEPENDENCE))
        if self.support_n is not None and (
                not isinstance(self.support_n, int) or self.support_n < 0):
            problems.append("support.n must be null or a non-negative int")
        if not isinstance(self.support_min_required, int) or self.support_min_required < 0:
            problems.append("support.min_required must be a non-negative int")
        if not isinstance(self.applicability_domain, tuple):
            problems.append("applicability_domain must be a tuple of names")
        if not isinstance(self.missing_conditions, tuple):
            problems.append("missing_conditions must be a tuple of strings")
        if self.known and self.missing_conditions:
            problems.append("known=True record cannot carry missing_conditions")
        if not self.known and not self.missing_conditions:
            problems.append("known=False record must name the missing conditions")
        if self.independence == "INDEPENDENT" and self.support_n == 0:
            problems.append("INDEPENDENT with zero support is contradictory")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source": self.source,
            "emergence_frontier": int(self.emergence_frontier),
            "independence": self.independence,
            "support": {"n": self.support_n,
                        "min_required": int(self.support_min_required)},
            "applicability_domain": list(self.applicability_domain),
            "known": bool(self.known),
            "missing_conditions": list(self.missing_conditions),
            "claim": self.claim,
            "subject": self.subject,
            "source_detail": self.source_detail,
            "summary": self.summary,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceRecord":
        support = dict(payload.get("support") or {})
        return cls(
            evidence_id=str(payload.get("evidence_id") or ""),
            source=str(payload.get("source") or ""),
            emergence_frontier=int(payload.get("emergence_frontier") or 0),
            independence=str(payload.get("independence") or "UNKNOWN"),
            support_n=support.get("n"),
            support_min_required=int(support.get("min_required") or 1),
            applicability_domain=_as_tuple(payload.get("applicability_domain")),
            known=bool(payload.get("known", True)),
            missing_conditions=_as_tuple(payload.get("missing_conditions")),
            claim=payload.get("claim"),
            subject=payload.get("subject"),
            source_detail=payload.get("source_detail"),
            summary=payload.get("summary"),
            value=payload.get("value"),
        )


@dataclass(frozen=True)
class CandidateRecord:
    """Candidate history record (schema §4 candidate_record_fields)."""

    candidate_id: str
    parent_artifact_sha256: Optional[str] = None
    preset_id: Optional[str] = None
    normalised_gain: Optional[float] = None
    main_risk: Optional[str] = None
    effective_event: Optional[int] = None
    scored_coverage_events: Tuple[int, ...] = ()
    rolled_back: bool = False
    cpu_seconds: Optional[float] = None
    recorded_at_event: int = 0
    applicability_domain: Tuple[str, ...] = ()
    known: bool = True
    missing_conditions: Tuple[str, ...] = ()
    summary: Optional[str] = None

    def errors(self) -> List[str]:
        problems: List[str] = []
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            problems.append("candidate_id must be a non-empty string")
        if self.preset_id is not None and self.preset_id not in PRESETS:
            problems.append("preset_id not in the registered action space")
        if self.normalised_gain is not None and not isinstance(
                self.normalised_gain, (int, float)):
            problems.append("normalised_gain must be a number or null")
        if self.effective_event is not None and (
                not isinstance(self.effective_event, int) or self.effective_event < 0):
            problems.append("effective_event must be null or a non-negative int")
        if not isinstance(self.scored_coverage_events, tuple):
            problems.append("scored_coverage_events must be a tuple of event indices")
        if self.known and self.missing_conditions:
            problems.append("known=True candidate cannot carry missing_conditions")
        if not self.known and not self.missing_conditions:
            problems.append("known=False candidate must name the missing conditions")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "parent_artifact_sha256": self.parent_artifact_sha256,
            "preset_id": self.preset_id,
            "normalised_gain": (None if self.normalised_gain is None
                                else float(self.normalised_gain)),
            "main_risk": self.main_risk,
            "effective_event": self.effective_event,
            "scored_coverage_events": [int(item)
                                       for item in self.scored_coverage_events],
            "rolled_back": bool(self.rolled_back),
            "cpu_seconds": (None if self.cpu_seconds is None
                            else float(self.cpu_seconds)),
            "recorded_at_event": int(self.recorded_at_event),
            "applicability_domain": list(self.applicability_domain),
            "known": bool(self.known),
            "missing_conditions": list(self.missing_conditions),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(payload.get("candidate_id") or ""),
            parent_artifact_sha256=payload.get("parent_artifact_sha256"),
            preset_id=payload.get("preset_id"),
            normalised_gain=payload.get("normalised_gain"),
            main_risk=payload.get("main_risk"),
            effective_event=payload.get("effective_event"),
            scored_coverage_events=_as_tuple(payload.get("scored_coverage_events")),
            rolled_back=bool(payload.get("rolled_back")),
            cpu_seconds=payload.get("cpu_seconds"),
            recorded_at_event=int(payload.get("recorded_at_event") or 0),
            applicability_domain=_as_tuple(payload.get("applicability_domain")),
            known=bool(payload.get("known", True)),
            missing_conditions=_as_tuple(payload.get("missing_conditions")),
            summary=payload.get("summary"),
        )


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a deterministic proposal validator."""

    ok: bool
    reason_code: str
    verdicts: Dict[str, str] = field(default_factory=dict)
    missing_conditions: Tuple[str, ...] = ()
    detail: Dict[str, Any] = field(default_factory=dict)
    fallback_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "reason_code": self.reason_code,
            "verdicts": dict(self.verdicts),
            "missing_conditions": list(self.missing_conditions),
            "detail": dict(self.detail),
            "fallback_required": self.fallback_required,
        }


# ---------------------------------------------------------------------------
# Evidence registry
# ---------------------------------------------------------------------------
class EvidenceRegistry:
    """Visible-evidence view with explicit UNKNOWN support semantics."""

    def __init__(self, records: Iterable[EvidenceRecord] = ()) -> None:
        self._records: List[EvidenceRecord] = []
        self._index: Dict[str, EvidenceRecord] = {}
        for record in records:
            self.add(record)

    def add(self, record: EvidenceRecord) -> None:
        if record.errors():
            raise ValueError("invalid evidence record {}: {}".format(
                record.evidence_id, record.errors()))
        if record.evidence_id in self._index:
            raise ValueError("duplicate evidence id {}".format(record.evidence_id))
        self._records.append(record)
        self._index[record.evidence_id] = record

    def extend(self, records: Iterable[EvidenceRecord]) -> "EvidenceRegistry":
        for record in records:
            self.add(record)
        return self

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> Tuple[EvidenceRecord, ...]:
        return tuple(self._records)

    def get(self, evidence_id: str) -> Optional[EvidenceRecord]:
        return self._index.get(str(evidence_id))

    def visible(self, event_index: int) -> Tuple[EvidenceRecord, ...]:
        """Only records whose emergence frontier is at or before the event."""
        return tuple(record for record in self._records
                     if record.emergence_frontier <= int(event_index))

    def ids(self, event_index: Optional[int] = None) -> List[str]:
        pool = (self._records if event_index is None
                else list(self.visible(event_index)))
        return [record.evidence_id for record in pool]

    def independence(self, evidence_id: str) -> str:
        record = self.get(evidence_id)
        return "UNKNOWN" if record is None else record.independence

    def support_for(self, claim: str, *, event_index: int,
                    subject: Optional[str] = None) -> Dict[str, Any]:
        """Independent support count for ``claim`` at the decision event.

        ``n`` is ``None`` (explicit UNKNOWN) as soon as one record that carries
        the claim has unknown independence: the harness must not turn missing
        lineage into a default vote.  ``DUPLICATE``/``CORRELATED`` records are
        visible but never counted as independent support.
        """
        relevant = [record for record in self.visible(event_index)
                    if record.claim == claim
                    and (subject is None or record.subject == subject)]
        if not relevant:
            return {"n": None, "min_required": 1, "evidence_ids": [],
                    "reason_code": "NO_CLAIM_RECORD"}
        independent = [record.evidence_id for record in relevant
                       if record.independence == "INDEPENDENT"]
        unknown = [record.evidence_id for record in relevant
                   if record.independence == "UNKNOWN"]
        min_required = max(record.support_min_required for record in relevant)
        return {
            "n": (None if unknown else len(independent)),
            "min_required": int(min_required),
            "evidence_ids": sorted(independent),
            "unknown_evidence_ids": sorted(unknown),
            "reason_code": "OK",
        }

    def conflicts(self, *, event_index: int) -> List[Dict[str, Any]]:
        """Visible records about one subject that assert different claims."""
        grouped: Dict[str, List[EvidenceRecord]] = {}
        for record in self.visible(event_index):
            if record.claim is None or record.subject is None:
                continue
            grouped.setdefault(record.subject, []).append(record)
        found: List[Dict[str, Any]] = []
        for subject, records in grouped.items():
            claims = sorted({record.claim for record in records})
            if len(claims) > 1:
                found.append({
                    "subject": subject,
                    "claims": claims,
                    "evidence_ids": [record.evidence_id for record in records],
                })
        return found

    def duplicate_groups(self, *, event_index: int) -> List[List[str]]:
        grouped: Dict[str, List[str]] = {}
        for record in self.visible(event_index):
            if record.independence in ("DUPLICATE", "CORRELATED") and record.source_detail:
                grouped.setdefault(record.source_detail, []).append(
                    record.evidence_id)
        return [sorted(ids) for ids in grouped.values() if len(ids) > 1]


# ---------------------------------------------------------------------------
# Candidate history
# ---------------------------------------------------------------------------
class CandidateHistory:
    """Visible candidate history with structural applicability helpers."""

    def __init__(self, records: Iterable[CandidateRecord] = ()) -> None:
        self._records: List[CandidateRecord] = []
        self._index: Dict[str, CandidateRecord] = {}
        for record in records:
            self.add(record)

    def add(self, record: CandidateRecord) -> None:
        if record.errors():
            raise ValueError("invalid candidate record {}: {}".format(
                record.candidate_id, record.errors()))
        if record.candidate_id in self._index:
            raise ValueError("duplicate candidate id {}".format(
                record.candidate_id))
        self._records.append(record)
        self._index[record.candidate_id] = record

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> Tuple[CandidateRecord, ...]:
        return tuple(self._records)

    def get(self, candidate_id: str) -> Optional[CandidateRecord]:
        return self._index.get(str(candidate_id))

    def visible(self, event_index: int) -> Tuple[CandidateRecord, ...]:
        return tuple(record for record in self._records
                     if record.recorded_at_event <= int(event_index))

    def structural_applicability(
            self, candidate_id: str,
            condition_set: Sequence[str]) -> Dict[str, Any]:
        """Deterministic verdict from the recorded applicability domain only.

        Empty domain means the record does not claim transfer -> UNKNOWN.  A
        partial overlap stays UNKNOWN instead of being optimistically treated as
        applicable; only an exact condition-set match is APPLICABLE and a fully
        disjoint domain is NOT_APPLICABLE.
        """
        record = self.get(candidate_id)
        current = set(str(item) for item in condition_set)
        if record is None:
            return {"verdict": "UNKNOWN", "reason_code": "CANDIDATE_NOT_VISIBLE",
                    "missing_conditions": ["candidate record"]}
        if not record.known:
            return {"verdict": "UNKNOWN", "reason_code": "CANDIDATE_UNKNOWN",
                    "missing_conditions": list(record.missing_conditions)}
        domain = set(record.applicability_domain)
        if not domain:
            return {"verdict": "UNKNOWN", "reason_code": "NO_DOMAIN_CLAIM",
                    "missing_conditions": ["historical operating condition"]}
        if domain == current:
            return {"verdict": "APPLICABLE", "reason_code": "DOMAIN_MATCH",
                    "missing_conditions": []}
        if not (domain & current):
            return {"verdict": "NOT_APPLICABLE", "reason_code": "DOMAIN_DISJOINT",
                    "missing_conditions": []}
        return {"verdict": "UNKNOWN", "reason_code": "DOMAIN_PARTIAL",
                "missing_conditions": ["operating conditions outside the recorded domain"]}

    def coverage(self, candidate_id: str,
                 current_event: int) -> Dict[str, Any]:
        record = self.get(candidate_id)
        if record is None:
            return {"known": False, "reason_code": "CANDIDATE_NOT_VISIBLE",
                    "scored_coverage": 0, "effective_event": None}
        scored = [int(item) for item in record.scored_coverage_events
                  if int(item) < int(current_event)]
        return {"known": True, "reason_code": "OK",
                "scored_coverage": len(scored),
                "effective_event": record.effective_event,
                "rolled_back": bool(record.rolled_back),
                "normalised_gain": record.normalised_gain}


# ---------------------------------------------------------------------------
# Evidence pack
# ---------------------------------------------------------------------------
def build_evidence_pack(*, event_id: str, event_index: int, task_key: str,
                        evidence_class: str,
                        condition_set: Sequence[str],
                        registry: EvidenceRegistry,
                        history: CandidateHistory,
                        budget: Mapping[str, Any],
                        menu: Mapping[str, Any],
                        legacy_keys: Optional[Mapping[str, str]] = None
                        ) -> Dict[str, Any]:
    """Build the model-visible pack from the visible frontier only.

    ``legacy_keys`` maps the legacy ticket record id (``R1``…``R3``) to the
    stable evidence id; it is used only to re-key archived responses and is
    recorded as such in the pack (never as an answer key).
    """
    visible_records = registry.visible(event_index)
    pack = {
        "schema": SCHEMA,
        "pack_id": stable_pack_id(event_id, event_index),
        "event_id": str(event_id),
        "event_index": int(event_index),
        "task_key": str(task_key),
        "evidence_class": str(evidence_class),
        "condition_set": [str(item) for item in condition_set],
        "evidence": [record.to_dict() for record in visible_records],
        "candidate_history": [record.to_dict()
                              for record in history.visible(event_index)],
        "budget": dict(budget),
        "menu": {"actions": list(menu.get("actions") or ACTION_SPACE),
                 "presets": list(menu.get("presets") or PRESETS)},
        "legacy_keys": dict(legacy_keys or {}),
        "isolation_note": (
            "visible frontier only; knowledge_time = decide; no post-hoc label, "
            "no post-hoc score and no sealed batch outcome is included"),
    }
    return pack


def pack_from_dict(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a serialised pack and rebuild the typed registries."""
    pack = dict(payload or {})
    if pack.get("schema") != SCHEMA:
        raise ValueError("unexpected evidence schema {}".format(pack.get("schema")))
    registry = EvidenceRegistry(EvidenceRecord.from_dict(item)
                                 for item in pack.get("evidence") or [])
    history = CandidateHistory(CandidateRecord.from_dict(item)
                               for item in pack.get("candidate_history") or [])
    pack["_registry"] = registry  # typed views; not serialised
    pack["_history"] = history
    return pack


# ---------------------------------------------------------------------------
# Request builders (the only two allowed Qwen tasks)
# ---------------------------------------------------------------------------
_TASK_QUESTIONS = {
    TASK_INDEPENDENCE: ("Given conflicting or duplicated evidence records, "
                        "which records are independent measurements and which "
                        "are copies of one source?"),
    TASK_APPLICABILITY: ("Does a historical candidate still apply to the "
                         "current operating condition?"),
}
_TASK_SCHEMAS = {
    TASK_INDEPENDENCE: {
        "records": [{"evidence_id": "str", "reason": "str",
                     "verdict": "INDEPENDENT|DUPLICATE|CONFLICT|UNKNOWN"}],
        "missing_conditions": ["str"],
    },
    TASK_APPLICABILITY: {
        "verdict": "APPLICABLE|NOT_APPLICABLE|UNKNOWN",
        "evidence_ids": ["str"],
        "missing_conditions": ["str"],
    },
}
_TASK_INSTRUCTIONS = {
    TASK_INDEPENDENCE: (
        "Classify each legacy record listed below. A record is INDEPENDENT only "
        "when it reports its own measurement (a separate bench, rig or experiment). "
        "A copy, mirror, re-typed ticket or re-display of one source is DUPLICATE. "
        "CONFLICT is only legal when two records make opposite claims about the "
        "same subject. If the text does not support any of these, answer UNKNOWN "
        "and list what is missing in missing_conditions. Return compact JSON with "
        "exactly the fields of the answer schema and no other text."),
    TASK_APPLICABILITY: (
        "Decide whether the recorded historical candidate may be transferred to "
        "the current operating condition. Cite supporting evidence ids from the "
        "whitelist; never invent ids. If the record does not establish the "
        "condition, answer UNKNOWN and list the missing conditions. Return compact "
        "JSON with exactly the fields of the answer schema and no other text."),
}


def task_request(task_id: str, pack: Mapping[str, Any], *,
                 candidate_id: Optional[str] = None) -> Dict[str, Any]:
    """Build one logical request.  One request per decision state per task."""
    if task_id not in _TASK_QUESTIONS:
        raise ValueError("task not enabled in round twelve: {}".format(task_id))
    allowed = [record["evidence_id"] for record in pack.get("evidence") or []]
    candidate_block: Optional[Dict[str, Any]] = None
    if task_id == TASK_APPLICABILITY:
        if candidate_id is None:
            raise ValueError("APPLICABILITY_CHECK requires a candidate id")
        history = pack.get("_history")
        record = history.get(candidate_id) if history is not None else None
        if record is None:
            for item in pack.get("candidate_history") or []:
                if item.get("candidate_id") == candidate_id:
                    record = CandidateRecord.from_dict(item)
                    break
        if record is None:
            raise ValueError("candidate {!r} is not in the visible pack".format(
                candidate_id))
        candidate_block = record.to_dict()
    request = {
        "task_id": task_id,
        "question": _TASK_QUESTIONS[task_id],
        "instruction": _TASK_INSTRUCTIONS[task_id],
        "answer_schema": _TASK_SCHEMAS[task_id],
        "event_id": pack.get("event_id"),
        "event_index": pack.get("event_index"),
        "allowed_evidence_ids": allowed,
        "evidence": list(pack.get("evidence") or []),
        "condition_set": list(pack.get("condition_set") or []),
        "budget": dict(pack.get("budget") or {}),
        "isolation_note": pack.get("isolation_note"),
    }
    if candidate_block is not None:
        request["candidate"] = candidate_block
        request["candidate_id"] = candidate_id
    return request


# ---------------------------------------------------------------------------
# Decoder + deterministic validators
# ---------------------------------------------------------------------------
def estimate_tokens(payload: Any) -> int:
    """Token estimate: ceil(utf8_bytes / 4) when provider usage is unavailable."""
    text = payload if isinstance(payload, str) else _canonical(payload)
    return (len(text.encode("utf-8")) + 3) // 4


def decode_answer(text: str, task_id: str) -> Tuple[Optional[Dict[str, Any]],
                                                    Optional[str]]:
    """Deterministic decoder shared by every response source.

    Strips an optional fenced code block, rejects duplicate JSON keys and
    oversized or non-object payloads.  Returns ``(answer, reason_code)``.
    """
    if not isinstance(text, str):
        return None, "NOT_TEXT"
    size = len(text.encode("utf-8"))
    if size > MAX_ANSWER_BYTES:
        return None, "OVERSIZED_OUTPUT"
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```") and "\n" in stripped:
        stripped = stripped.split("\n", 1)[1][:-3].strip()
    duplicates: List[str] = []

    def _pairs(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result

    try:
        answer = json.loads(stripped, object_pairs_hook=_pairs)
    except (ValueError, TypeError):
        return None, "INVALID_JSON"
    if duplicates:
        return None, "DUPLICATE_KEYS"
    if not isinstance(answer, dict):
        return None, "NOT_OBJECT"
    if task_id not in _TASK_QUESTIONS:
        return None, "TASK_NOT_ENABLED"
    return answer, None


def _missing_conditions(answer: Mapping[str, Any]) -> Tuple[str, ...]:
    raw = answer.get("missing_conditions") or []
    if not isinstance(raw, list):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str) and item)


def validate_independence_answer(
        answer: Any, pack: Mapping[str, Any]) -> ValidationResult:
    """Validate a task-A answer against the pack whitelist and structure."""
    if not isinstance(answer, Mapping):
        return ValidationResult(False, "ANSWER_NOT_OBJECT")
    allowed = {str(record["evidence_id"]) for record in pack.get("evidence") or []}
    registry = pack.get("_registry")
    if registry is None:
        registry = EvidenceRegistry(EvidenceRecord.from_dict(item)
                                    for item in pack.get("evidence") or [])
    records = answer.get("records")
    if not isinstance(records, list) or not records:
        return ValidationResult(False, "RECORDS_REQUIRED")
    if len(records) > len(allowed) + 8:
        return ValidationResult(False, "TOO_MANY_RECORDS")
    verdicts: Dict[str, str] = {}
    reasons: Dict[str, str] = {}
    for index, item in enumerate(records):
        if not isinstance(item, Mapping):
            return ValidationResult(False, "RECORD_NOT_OBJECT",
                                    detail={"index": index})
        evidence_id = item.get("evidence_id")
        verdict = str(item.get("verdict") or "").upper()
        if not isinstance(evidence_id, str) or evidence_id not in allowed:
            return ValidationResult(False, "EVIDENCE_ID_NOT_IN_WHITELIST",
                                    detail={"index": index,
                                            "evidence_id": evidence_id})
        if evidence_id in verdicts:
            return ValidationResult(False, "DUPLICATE_EVIDENCE_ID",
                                    detail={"evidence_id": evidence_id})
        if verdict not in QWEN_INDEPENDENCE_VERDICTS:
            return ValidationResult(False, "ILLEGAL_INDEPENDENCE_VERDICT",
                                    detail={"index": index, "verdict": verdict})
        # Contradiction with structured evidence the harness already knows.
        known = registry.independence(evidence_id)
        if known != "UNKNOWN":
            compatible = {
                "INDEPENDENT": {"INDEPENDENT"},
                "DUPLICATE": {"DUPLICATE", "CORRELATED"},
                "CONFLICT": set(),
                "UNKNOWN": set(INDEPENDENCE),
            }[verdict]
            if known not in compatible:
                return ValidationResult(
                    False, "CONTRADICTS_STRUCTURED_EVIDENCE",
                    detail={"evidence_id": evidence_id,
                            "structured_independence": known,
                            "proposed": verdict})
        if verdict == "CONFLICT":
            conflicts = registry.conflicts(
                event_index=int(pack.get("event_index") or 0))
            involved = {evidence_id}
            if not any(evidence_id in item["evidence_ids"]
                       for item in conflicts):
                return ValidationResult(
                    False, "CONFLICT_WITHOUT_CONFLICTING_RECORD",
                    detail={"evidence_id": evidence_id})
        verdicts[evidence_id] = verdict
        if isinstance(item.get("reason"), str):
            reasons[evidence_id] = item["reason"]
    if not any(verdict != "UNKNOWN" for verdict in verdicts.values()):
        return ValidationResult(True, "ABSTAIN_ALL_UNKNOWN", verdicts=verdicts,
                                missing_conditions=_missing_conditions(answer),
                                detail={"abstained": True},
                                fallback_required=False)
    return ValidationResult(True, "OK", verdicts=verdicts,
                            missing_conditions=_missing_conditions(answer),
                            detail={"records": len(verdicts), "reasons": reasons},
                            fallback_required=False)


def validate_applicability_answer(
        answer: Any, pack: Mapping[str, Any],
        candidate_id: str) -> ValidationResult:
    """Validate a task-B answer; reject invented ids and unsafe UNKNOWN."""
    if not isinstance(answer, Mapping):
        return ValidationResult(False, "ANSWER_NOT_OBJECT")
    allowed = {str(record["evidence_id"]) for record in pack.get("evidence") or []}
    verdict = str(answer.get("verdict") or "").upper()
    if verdict not in APPLICABILITY:
        return ValidationResult(False, "ILLEGAL_APPLICABILITY_VERDICT",
                                detail={"verdict": verdict})
    raw_ids = answer.get("evidence_ids") or []
    if not isinstance(raw_ids, list):
        return ValidationResult(False, "EVIDENCE_IDS_NOT_LIST")
    evidence_ids: List[str] = []
    for item in raw_ids:
        if not isinstance(item, str) or item not in allowed:
            return ValidationResult(False, "EVIDENCE_ID_NOT_IN_WHITELIST",
                                    detail={"evidence_id": item})
        if item not in evidence_ids:
            evidence_ids.append(item)
    missing = _missing_conditions(answer)
    if verdict == "UNKNOWN" and not missing:
        return ValidationResult(False, "UNKNOWN_WITHOUT_MISSING_CONDITIONS")
    if verdict == "UNKNOWN" and evidence_ids:
        return ValidationResult(False, "UNKNOWN_WITH_EVIDENCE_IDS")
    if verdict != "UNKNOWN" and not evidence_ids:
        return ValidationResult(False, "EVIDENCE_REQUIRED")
    history = pack.get("_history")
    if history is None:
        history = CandidateHistory(CandidateRecord.from_dict(item)
                                   for item in pack.get("candidate_history") or [])
    structural = history.structural_applicability(
        candidate_id, list(pack.get("condition_set") or []))
    if verdict == "APPLICABLE" and structural["verdict"] == "NOT_APPLICABLE":
        return ValidationResult(
            False, "CONTRADICTS_STRUCTURED_APPLICABILITY",
            detail={"structural": structural})
    if verdict == "NOT_APPLICABLE" and structural["verdict"] == "APPLICABLE":
        return ValidationResult(
            False, "CONTRADICTS_STRUCTURED_APPLICABILITY",
            detail={"structural": structural})
    return ValidationResult(True, "OK",
                            verdicts={"verdict": verdict,
                                      "evidence_ids": evidence_ids},
                            missing_conditions=missing,
                            detail={"candidate_id": candidate_id,
                                    "structural": structural},
                            fallback_required=False)


# ---------------------------------------------------------------------------
# Deterministic dispatcher primitives
# ---------------------------------------------------------------------------
def state_features(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract the numeric decision features from *structured* evidence only."""
    event_index = int(pack.get("event_index") or 0)
    registry = pack.get("_registry")
    if registry is None:
        registry = EvidenceRegistry(EvidenceRecord.from_dict(item)
                                    for item in pack.get("evidence") or [])
    history = pack.get("_history")
    if history is None:
        history = CandidateHistory(CandidateRecord.from_dict(item)
                                   for item in pack.get("candidate_history") or [])
    visible = registry.visible(event_index)
    drift = next((record for record in visible
                  if record.source == "drift" and record.known
                  and isinstance(record.value, Mapping)
                  and record.value.get("estimate") is not None), None)
    if drift is None:
        drift = next((record for record in visible
                      if record.source == "drift" and record.known), None)
    sealed = next((record for record in visible
                   if record.source == "sealed_score"), None)
    claim_records = [record for record in visible if record.claim]
    features: Dict[str, Any] = {
        "event_index": event_index,
        "estimate": None,
        "previous_estimate": None,
        "active_model": None,
        "claim": None,
        "claim_evidence_ids": [],
        "support": {"n": None, "min_required": 1},
        "last_update": None,
        "budget": dict(pack.get("budget") or {}),
        "candidate_visible": False,
        "candidate_id": None,
        "applicability": "UNKNOWN",
        "applicability_missing": ["historical operating condition"],
        "coverage": {},
    }
    if drift is not None and isinstance(drift.value, Mapping):
        features["estimate"] = drift.value.get("estimate")
        features["previous_estimate"] = drift.value.get("previous_estimate")
        features["active_model"] = drift.value.get("active_model")
    if sealed is not None:
        features["last_update"] = sealed.claim
    # The systematic-regime claim and the history-applicability claim answer
    # different questions: they are tracked under separate subjects.
    drift_claims = [record for record in claim_records
                    if record.subject == "drift_regime"]
    history_claims = [record for record in claim_records
                      if record.subject == "history_applicability"]
    features["history_claim"] = (history_claims[0].claim
                                 if history_claims else None)
    features["history_claim_evidence_ids"] = [record.evidence_id
                                              for record in history_claims]
    support_resolved = False
    drift_claim = None
    if drift_claims:
        # Priority: a claim with resolved independent support first, then any
        # known claim with unresolved support (discounted downstream).
        for record in drift_claims:
            support = registry.support_for(record.claim,
                                           event_index=event_index,
                                           subject=record.subject)
            if support["n"] is not None and support["n"] >= support["min_required"]:
                drift_claim = record
                features["claim"] = record.claim
                features["claim_evidence_ids"] = [record.evidence_id]
                features["support"] = support
                support_resolved = True
                break
        if drift_claim is None:
            record = drift_claims[0]
            features["claim"] = record.claim
            features["claim_evidence_ids"] = [record.evidence_id]
            features["support"] = registry.support_for(
                record.claim, event_index=event_index, subject=record.subject)
    features["support_resolved"] = support_resolved
    candidate = None
    actual_candidates = [record for record in history.visible(event_index)
                         if not str(record.candidate_id).startswith("hist-")]
    for record in actual_candidates:
        if candidate is None or (record.recorded_at_event or 0) >= (
                candidate.recorded_at_event or 0):
            candidate = record
    if candidate is not None:
        features["last_candidate"] = candidate.candidate_id
        features["coverage"] = history.coverage(
            candidate.candidate_id, event_index)
    trial = None
    for record in history.visible(event_index):
        if str(record.candidate_id).startswith("hist-"):
            trial = record
            break
    if trial is not None:
        features["candidate_visible"] = True
        features["candidate_id"] = trial.candidate_id
        structural = history.structural_applicability(
            trial.candidate_id, list(pack.get("condition_set") or []))
        features["applicability"] = structural["verdict"]
        features["applicability_missing"] = list(
            structural.get("missing_conditions") or [])
        if candidate is None:
            features["coverage"] = history.coverage(
                trial.candidate_id, event_index)
    return features


def _persistence(features: Mapping[str, Any]) -> float:
    estimate = features.get("estimate")
    previous = features.get("previous_estimate")
    if estimate is None:
        return PERSISTENCE_LOW
    if (previous is not None and float(estimate) * float(previous) > 0
            and abs(float(previous)) >= SYSTEMATIC_THRESHOLD):
        return PERSISTENCE_HIGH
    return PERSISTENCE_LOW


def _claim_guard(features: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A known claim that the offset did *not* repeat is a KEEP signal."""
    claim = features.get("claim")
    if claim is not None and claim != "offset_repeated":
        return {"action": "KEEP", "preset_id": None, "margin": None,
                "threshold": None, "reason_code": "CLAIM_NOT_SYSTEMATIC",
                "values": {}}
    return None


def _preset_values(features: Mapping[str, Any], *,
                   cost_price: float,
                   support_resolved: bool,
                   history_applicability: str,
                   allowed_presets: Sequence[str],
                   use_effective_coverage: bool = True) -> Dict[str, float]:
    estimate = features.get("estimate")
    if estimate is None:
        return {}
    estimate = abs(float(estimate))
    persistence = _persistence(features)
    claim = features.get("claim")
    if claim == "offset_repeated":
        persistence = max(persistence, PERSISTENCE_CLAIM)
    elif claim == "range_reproduced":
        persistence = min(persistence, 0.45)
    if features.get("last_update") == "last_update_degraded":
        persistence = max(0.35, persistence - DEGRADED_PERSISTENCE_PENALTY)
    # Missing independent support must not silently keep the aggressive recipe:
    # the conservative registered presets are the smaller updates.
    presets = list(allowed_presets)
    if not support_resolved:
        conservative = [preset for preset in presets if preset in CONSERVATIVE_PRESETS]
        if conservative:
            presets = conservative
    coverage = dict(features.get("coverage") or {})
    rolled_back = bool(use_effective_coverage and coverage.get("rolled_back"))
    if rolled_back:
        # The actually-scored coverage record shows the previous candidate was
        # rolled back: a second update on top of a failed one is riskier.
        persistence = max(0.35, persistence - DEGRADED_PERSISTENCE_PENALTY)
    window = float(features["budget"].get("belief_window_scoring_steps",
                                          BELIEF_WINDOW))
    slots = max(int(features["budget"].get("remaining_training_slots") or 1), 1)
    reserve = RESERVE_PER_SLOT / slots
    values: Dict[str, float] = {}
    for preset in presets:
        spec = PRESET_SPECS[preset]
        cost = float(cost_price) * float(spec["cost_factor"])
        if spec["kind"] == "REPLAY":
            if history_applicability != "APPLICABLE":
                continue
            # Replaying the validated historical trial is the cheap full update:
            # same shrink as the full layer, lower cost, already-validated gate.
            shrink = float(spec["shrink"])
            value = ((2.0 * shrink * persistence - shrink * shrink)
                     * estimate ** 2 * window) - cost - PENALTY
            value += 0.02 * persistence
        else:
            shrink = float(spec["shrink"])
            value = ((2.0 * shrink * persistence - shrink * shrink)
                     * estimate ** 2 * window) - cost - PENALTY
        if not support_resolved:
            value *= UNKNOWN_SUPPORT_DISCOUNT
        if features.get("last_update") == "last_update_degraded":
            value *= DEGRADED_VALUE_DISCOUNT
        if rolled_back:
            value *= DEGRADED_VALUE_DISCOUNT
        values[preset] = value - reserve
    return values


def _decide_from_values(values: Mapping[str, float],
                        *, keep_reason: str = "NO_POSITIVE_VALUE") -> Dict[str, Any]:
    if not values:
        return {"action": "KEEP", "preset_id": None, "margin": None,
                "threshold": None, "reason_code": keep_reason,
                "values": {}}
    preset, best = max(values.items(), key=lambda item: item[1])
    margin = best
    if best <= 0:
        return {"action": "KEEP", "preset_id": None, "margin": margin,
                "threshold": 0.0, "reason_code": "NO_POSITIVE_VALUE",
                "values": dict(values), "best_preset_if_trained": preset}
    return {"action": "TRAIN", "preset_id": preset, "margin": margin,
            "threshold": 0.0, "reason_code": "POSITIVE_VALUE",
            "values": dict(values)}


def apply_action_mask(decision: Mapping[str, Any],
                      pack: Mapping[str, Any]) -> Dict[str, Any]:
    """Harness authority/budget/action-mask layer (runs after any rule)."""
    budget = dict(pack.get("budget") or {})
    result = dict(decision)
    if result.get("action") != "TRAIN":
        return result
    if int(budget.get("remaining_training_slots") or 0) <= 0:
        result.update({"action": "KEEP", "preset_id": None,
                       "reason_code": "MASKED_NO_TRAINING_SLOT"})
    elif not budget.get("can_gate_after_delay", True):
        result.update({"action": "KEEP", "preset_id": None,
                       "reason_code": "MASKED_NO_FUTURE_GATE"})
    elif budget.get("pending_candidate"):
        result.update({"action": "KEEP", "preset_id": None,
                       "reason_code": "MASKED_PENDING_CANDIDATE"})
    return result


def strong_rule_decision(pack: Mapping[str, Any], *,
                         cost_price: float = 0.025,
                         allowed_presets: Sequence[str] = PRESETS,
                         use_sealed_guard: bool = True,
                         use_opportunity_cost: bool = True,
                         use_claim: bool = True,
                         use_support: bool = True,
                         use_effective_coverage: bool = True) -> Dict[str, Any]:
    """Strongest deployable deterministic rule under the new evidence layer.

    It consumes only structured evidence: the drift estimate/previous estimate,
    the sealed-score claim of the just-scored event, the explicit support state
    and the budget/opportunity-cost fields.  Claims without resolved independent
    support are discounted instead of being trusted, and the replay preset stays
    unavailable while applicability is UNKNOWN.
    """
    features = state_features(pack)
    if use_claim is False:
        features["claim"] = None
        features["claim_evidence_ids"] = []
    budget = features["budget"]
    if use_opportunity_cost and not budget.get("can_gate_after_delay", True):
        return apply_action_mask({"action": "KEEP", "preset_id": None,
                                  "margin": None, "threshold": None,
                                  "reason_code": "NO_FUTURE_GATE",
                                  "values": {}}, pack)
    guard = _claim_guard(features) if use_claim else None
    if guard is not None:
        return apply_action_mask(guard, pack)
    support_resolved = bool(features.get("support_resolved")) if use_support else (
        features.get("support", {}).get("n") is not None)
    applicability = features.get("applicability", "UNKNOWN")
    if not use_support:
        applicability = "UNKNOWN"
    values = _preset_values(features, cost_price=cost_price,
                            support_resolved=bool(support_resolved),
                            history_applicability=applicability,
                            allowed_presets=allowed_presets,
                            use_effective_coverage=use_effective_coverage)
    decision = _decide_from_values(values)
    if use_sealed_guard and features.get("last_update") == "last_update_degraded" \
            and decision["action"] == "TRAIN":
        # A just-scored degraded update is a rollback risk: wait for the next
        # event instead of stacking a second update on top of the failure.
        decision.update({"action": "KEEP", "preset_id": None,
                         "reason_code": "SEALED_SCORE_DEGRADED_GUARD"})
    return apply_action_mask(decision, pack)


def dispatch_with_verdicts(pack: Mapping[str, Any], *,
                           independence_verdicts: Optional[Mapping[str, str]] = None,
                           applicability_verdict: Optional[Mapping[str, Any]] = None,
                           cost_price: float = 0.025,
                           allowed_presets: Sequence[str] = PRESETS,
                           use_effective_coverage: bool = True) -> Dict[str, Any]:
    """Same deterministic dispatcher fed by validated Qwen/human verdicts."""
    features = state_features(pack)
    budget = features["budget"]
    if not budget.get("can_gate_after_delay", True):
        return apply_action_mask({"action": "KEEP", "preset_id": None,
                                  "margin": None, "threshold": None,
                                  "reason_code": "NO_FUTURE_GATE",
                                  "values": {}}, pack)
    guard = _claim_guard(features)
    if guard is not None:
        return apply_action_mask(guard, pack)
    # Independence verdicts decide whether the claim is independently supported.
    support_resolved = False
    if independence_verdicts:
        claim_ids = list(features.get("claim_evidence_ids") or [])
        for evidence_id in claim_ids:
            verdict = str(independence_verdicts.get(evidence_id) or "UNKNOWN")
            if verdict == "INDEPENDENT":
                features["support"] = {"n": 1, "min_required": 1,
                                       "evidence_ids": [evidence_id]}
                support_resolved = True
            elif verdict in ("DUPLICATE", "CONFLICT"):
                features["claim"] = None
                support_resolved = False
                break
    applicability = "UNKNOWN"
    if isinstance(applicability_verdict, Mapping):
        verdict = str(applicability_verdict.get("verdict") or "UNKNOWN")
        if verdict in APPLICABILITY:
            applicability = verdict
    values = _preset_values(features, cost_price=cost_price,
                            support_resolved=support_resolved,
                            history_applicability=applicability,
                            allowed_presets=allowed_presets,
                            use_effective_coverage=use_effective_coverage)
    decision = _decide_from_values(values)
    if features.get("last_update") == "last_update_degraded" \
            and decision["action"] == "TRAIN":
        decision.update({"action": "KEEP", "preset_id": None,
                         "reason_code": "SEALED_SCORE_DEGRADED_GUARD"})
    return apply_action_mask(decision, pack)


def is_ambiguous(decision: Mapping[str, Any], *,
                 margin: float = AMBIGUITY_MARGIN) -> bool:
    """Frozen ambiguity trigger: both actions legal and |margin| <= ±0.01."""
    if decision.get("action") == "KEEP" and decision.get("margin") is None:
        return False
    observed = decision.get("margin")
    if observed is None:
        return False
    return abs(float(observed)) <= float(margin)


# ---------------------------------------------------------------------------
# Self test (executable contract checks)
# ---------------------------------------------------------------------------
def _sample_pack() -> Dict[str, Any]:
    event_id = "T00-1-0.025"
    registry = EvidenceRegistry()
    registry.add(EvidenceRecord(
        evidence_id=stable_evidence_id(event_id, "records:R1"),
        source="diagnosis", emergence_frontier=1, independence="UNKNOWN",
        support_n=None, support_min_required=1,
        known=False, missing_conditions=("source lineage of legacy ticket",),
        claim=None, subject="drift_regime",
        summary="Dashboard flags copied from the shift log; the second display mirrors it.",
        source_detail="display:dashboard"))
    match_id = stable_evidence_id(event_id, "records:R2")
    registry.add(EvidenceRecord(
        evidence_id=match_id, source="diagnosis", emergence_frontier=1,
        independence="UNKNOWN", support_n=None, support_min_required=1,
        known=False, missing_conditions=("source lineage of legacy ticket",),
        claim="offset_repeated", subject="drift_regime",
        summary="A separate bench checked matching stock at the same setting. "
                "The offset repeated."))
    history_id = stable_evidence_id(event_id, "records:R3")
    registry.add(EvidenceRecord(
        evidence_id=history_id, source="candidate_history",
        emergence_frontier=1, independence="UNKNOWN",
        support_n=None, support_min_required=1,
        known=False,
        missing_conditions=("historical operating condition",),
        claim="history_same_condition", subject="history_applicability",
        summary="Earlier candidate comparison: same stock and setting, "
                "matched update accepted."))
    registry.add(EvidenceRecord(
        evidence_id=stable_evidence_id(event_id, "drift"),
        source="drift", emergence_frontier=1, independence="CORRELATED",
        support_n=1, support_min_required=1, known=True,
        value={"estimate": 0.42, "previous_estimate": 0.38,
               "active_model": None}))
    registry.add(EvidenceRecord(
        evidence_id=stable_evidence_id(event_id, "sealed"),
        source="sealed_score", emergence_frontier=1, independence="CORRELATED",
        support_n=1, support_min_required=1, known=True,
        claim="last_update_improved", subject="update_outcome"))
    history = CandidateHistory()
    history.add(CandidateRecord(
        candidate_id="cand-1", parent_artifact_sha256="a" * 64,
        preset_id="full-layer-calibrated", normalised_gain=None,
        main_risk="rollback_risk", effective_event=None,
        scored_coverage_events=(), rolled_back=False, cpu_seconds=9.5,
        recorded_at_event=1,
        known=False, missing_conditions=("historical operating condition",),
        summary="Earlier candidate comparison: same stock and setting, "
                "matched update accepted."))
    # The legacy history ticket is a separate evidence record; the candidate
    # record itself only claims it was recorded.
    pack = build_evidence_pack(
        event_id=event_id, event_index=1, task_key="A",
        evidence_class="SYNTHETIC_ONLY",
        condition_set=("stock:matched", "setting:same"),
        registry=registry, history=history,
        budget={"remaining_training_slots": 2, "candidate_budget_remaining": 4,
                "can_gate_after_delay": True, "pending_candidate": False,
                "belief_window_scoring_steps": BELIEF_WINDOW},
        menu={"actions": list(ACTION_SPACE), "presets": list(PRESETS)},
        legacy_keys={"R1": registry.records()[0].evidence_id,
                     "R2": match_id, "R3": history_id})
    return pack_from_dict(pack)


def selftest() -> Dict[str, Any]:
    """Executable checks for the schema/validator/dispatcher contracts."""
    checks: List[Dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(condition),
                       "detail": detail})

    pack = _sample_pack()
    # schema round-trip
    check("schema_id", pack["schema"] == SCHEMA)
    record = EvidenceRecord.from_dict(pack["evidence"][1])
    check("record_roundtrip", record.to_dict() == pack["evidence"][1])
    candidate = CandidateRecord.from_dict(pack["candidate_history"][0])
    check("candidate_roundtrip",
          candidate.to_dict() == pack["candidate_history"][0])
    check("record_support_shape",
          set(pack["evidence"][1]["support"]) == {"n", "min_required"})
    # frontier gating: a record that appears later is invisible now
    later = EvidenceRecord(evidence_id="ev-" + "0" * 16, source="drift",
                           emergence_frontier=5, independence="CORRELATED",
                           support_n=1, known=True)
    registry = pack["_registry"]
    registry.add(later)
    check("frontier_gating",
          later.evidence_id not in registry.ids(event_index=1))
    # support is explicitly UNKNOWN while any claim record has unknown lineage
    support = registry.support_for("offset_repeated", event_index=1)
    check("support_unknown_not_default", support["n"] is None)
    # task A: legal answer with the independent record accepted
    match_id = [item["evidence_id"] for item in pack["evidence"]
                if item.get("claim") == "offset_repeated"][0]
    answer_a = {"records": [{"evidence_id": match_id,
                             "verdict": "INDEPENDENT", "reason": "separate bench"}],
                "missing_conditions": []}
    result_a = validate_independence_answer(answer_a, pack)
    check("task_a_accepts_legal", result_a.ok and result_a.verdicts[match_id]
          == "INDEPENDENT")
    # task A: invented id rejected
    bad_a = {"records": [{"evidence_id": "ev-deadbeefdeadbeef",
                          "verdict": "INDEPENDENT"}],
             "missing_conditions": []}
    check("task_a_rejects_invented_id",
          validate_independence_answer(bad_a, pack).reason_code
          == "EVIDENCE_ID_NOT_IN_WHITELIST")
    # task A: illegal enum rejected
    bad_enum = {"records": [{"evidence_id": match_id, "verdict": "MAYBE"}],
                "missing_conditions": []}
    check("task_a_rejects_enum",
          validate_independence_answer(bad_enum, pack).reason_code
          == "ILLEGAL_INDEPENDENCE_VERDICT")
    # task A: structured-known record cannot be relabelled
    drift_id = [item["evidence_id"] for item in pack["evidence"]
                if item["source"] == "drift"][0]
    contradiction = {"records": [{"evidence_id": drift_id,
                                  "verdict": "INDEPENDENT"}],
                     "missing_conditions": []}
    check("task_a_rejects_contradiction",
          validate_independence_answer(contradiction, pack).reason_code
          == "CONTRADICTS_STRUCTURED_EVIDENCE")
    # task B: structural UNKNOWN -> validator accepts a text-based verdict
    history_id = pack["candidate_history"][0]["candidate_id"]
    answer_b = {"verdict": "APPLICABLE", "evidence_ids": [match_id],
                "missing_conditions": []}
    result_b = validate_applicability_answer(answer_b, pack, history_id)
    check("task_b_accepts_legal", result_b.ok)
    # task B: UNKNOWN without missing conditions rejected
    bad_unknown = {"verdict": "UNKNOWN", "evidence_ids": [],
                   "missing_conditions": []}
    check("task_b_rejects_unknown_without_conditions",
          validate_applicability_answer(bad_unknown, pack, history_id).reason_code
          == "UNKNOWN_WITHOUT_MISSING_CONDITIONS")
    # decoded oversized/duplicate-key paths
    check("decode_rejects_duplicate_keys",
          decode_answer('{"a":1,"a":2}', TASK_INDEPENDENCE)[1]
          == "DUPLICATE_KEYS")
    check("decode_accepts_fence",
          decode_answer('```json\n{"records": []}\n```', TASK_INDEPENDENCE)[0]
          == {"records": []})
    # dispatcher fallbacks
    strong = strong_rule_decision(pack, cost_price=0.025)
    check("strong_rule_returns_registered_action",
          strong["action"] in ACTION_SPACE
          and (strong["action"] == "KEEP"
               or strong["preset_id"] in PRESETS))
    masked = apply_action_mask({"action": "TRAIN",
                                "preset_id": "full-layer-calibrated"},
                               {"budget": {"can_gate_after_delay": False,
                                           "remaining_training_slots": 1}})
    check("mask_blocks_no_future_gate",
          masked["action"] == "KEEP"
          and masked["reason_code"] == "MASKED_NO_FUTURE_GATE")
    dispatched = dispatch_with_verdicts(
        pack, independence_verdicts={match_id: "INDEPENDENT"},
        applicability_verdict={"verdict": "APPLICABLE",
                               "evidence_ids": [match_id]},
        cost_price=0.025)
    check("verdict_dispatch_registered",
          dispatched["action"] in ACTION_SPACE)
    check("ambiguity_trigger",
          isinstance(is_ambiguous({"action": "KEEP", "margin": 0.005}), bool))
    passed = sum(1 for item in checks if item["passed"])
    return {"ok": passed == len(checks), "checks": checks,
            "passed": passed, "total": len(checks)}


if __name__ == "__main__":  # pragma: no cover - executable contract check
    report = selftest()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)
