"""R17 adaptive output-token budget for the two production model calls.

Why this module exists
----------------------
The second official trial shipped with two **self-imposed** output caps:

* analysis call  : ``limit = min(1024, rnd.max_output_tokens)``
* decision call  : ``token_limit = min(256, rnd.max_output_tokens)``

The platform contract (SDK 1.0.4, ``rnd.max_output_tokens`` = "本轮允许的单次输出
上限"; omitting ``max_tokens`` uses that authorised limit) makes those two numbers
*our* soft caps, not platform limits.  A too-small soft cap silently converts a
complete structured answer into ``finish_reason=length`` — the R16 audit found
``output_truncated`` in local acceptance and the official trial never recorded
per-round finish reasons at all.

Design rules (R17 task book §7)
-------------------------------
1. Platform hard limits are obeyed: the request never exceeds
   ``rnd.max_output_tokens``.
2. The real Gateway capability is recorded, not guessed: both approved models
   advertise ``sampling_max_tokens = 65536`` on 2026-11-20 (REAL_GATEWAY probe,
   ``outputs/experiments/r17-performance-efficiency/gateway-probe/models-raw.json``).
3. 4B and 27B are configured **separately**; the complex-analysis call keeps a
   generous ceiling so 27B can finish its reasoning and structured output.
4. The budget is adaptive: previous rounds' ``output_tokens / requested`` ratios
   are fed back in; near-exhaustion raises the ceiling (bounded), persistent
   under-use keeps it.
5. Everything is auditable: the caller records ``{"requested", "authorised",
   "ceiling", "reason", "version"}`` next to the receipt.

This module is pure (no I/O, no env reads) so it can be unit-tested and replayed.
"""
from __future__ import annotations

SCHEMA = "zhixun-r17-token-budget/1.0"
POLICY_VERSION = "r17-v1"

#: Measured on the real PyTRiO Gateway on 2026-11-20 (REAL_GATEWAY).  This is the
#: transport ceiling, NOT the per-round authorisation the host grants.
GATEWAY_SAMPLING_MAX_TOKENS = 65536
GATEWAY_CONTEXT_TOKENS = 65536

#: Our ceilings.  They are deliberately well above the observed production output
#: lengths (official trial: 4,610 output tokens over 30 rounds -> ~154/round) and
#: only bound pathological generations.  Calibrated from the R17 real-gateway
#: measurement run recorded in ``qwen/``; raise only with new evidence.
DEFAULT_ANALYSIS_CEILING = {
    "Qwen/Qwen3.8-27B": 4096,
    "Qwen/Qwen3.5-4B": 2048,
}
DEFAULT_DECISION_CEILING = {
    "Qwen/Qwen3.8-27B": 512,
    "Qwen/Qwen3.5-4B": 512,
}
FALLBACK_ANALYSIS_CEILING = 2048
FALLBACK_DECISION_CEILING = 512

#: A structured JSON answer cannot be produced below this; a platform
#: authorisation below it is still obeyed (it is the hard limit).
MIN_USEFUL_ANALYSIS_TOKENS = 512
MIN_USEFUL_DECISION_TOKENS = 128

#: Feedback thresholds: at/above this fraction of the request the last answer may
#: have been cut short, so the next round raises the ceiling; at/below the low
#: fraction after several rounds the answer fits comfortably and we keep the cap.
EXHAUSTED_FRACTION = 0.85
COMFORTABLE_FRACTION = 0.25
#: How many of the most recent observations feed the adaptation.
HISTORY_WINDOW = 3
#: Hard stop for doubling: never exceed the transport ceiling or this ceiling.
ADAPTIVE_HARD_CAP = 8192


def _authorised(rnd) -> int:
    """The host-authorised per-call output budget (hard platform limit)."""
    value = getattr(rnd, "max_output_tokens", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _model_ceiling(model_name, table, fallback) -> int:
    name = str(model_name or "")
    if name in table:
        return int(table[name])
    # Accept the bare suffix (some hosts bind the model by short name).
    suffix = name.rsplit("/", 1)[-1]
    for key, value in table.items():
        if key.rsplit("/", 1)[-1] == suffix:
            return int(value)
    return int(fallback)


def _observations(previous):
    """Normalise the feedback rows this module consumes.

    Each row is a mapping with optional ``requested``/``output_tokens``/
    ``finish_reason`` keys (exactly what the call sites already record).
    """
    rows = []
    for item in previous or ():
        if not isinstance(item, dict):
            continue
        requested = item.get("requested")
        output = item.get("output_tokens")
        if not isinstance(output, int) or isinstance(output, bool) or output < 0:
            continue
        rows.append({
            "requested": requested if isinstance(requested, int) and requested > 0 else None,
            "output_tokens": output,
            "finish_reason": item.get("finish_reason"),
        })
    return rows[-HISTORY_WINDOW:]


def _budget(rnd, *, model_name, ceiling_table, fallback_ceiling, minimum, kind,
            previous):
    authorised = _authorised(rnd)
    ceiling = _model_ceiling(model_name, ceiling_table, fallback_ceiling)
    observations = _observations(previous)
    reasons = []

    exhausted = [row for row in observations
                 if row["finish_reason"] == "length"
                 or (row["requested"] and
                     row["output_tokens"] / row["requested"] >= EXHAUSTED_FRACTION)]
    if exhausted:
        raised = min(ceiling * 2, ADAPTIVE_HARD_CAP)
        if raised > ceiling:
            reasons.append("observed_near_exhaustion_raise_ceiling")
            ceiling = raised
        else:
            reasons.append("observed_near_exhaustion_at_adaptive_cap")
    elif observations:
        comfortable = [row for row in observations
                       if row["requested"] and
                       row["output_tokens"] / row["requested"] <= COMFORTABLE_FRACTION]
        if len(comfortable) == len(observations):
            reasons.append("observed_comfortable_keep_ceiling")
        else:
            reasons.append("observed_within_range_keep_ceiling")

    cap = min(ceiling, GATEWAY_SAMPLING_MAX_TOKENS)
    if authorised > 0:
        # The host authorisation is a hard limit: obey it, but never request less
        # than the useful minimum *unless* the host itself allows less.
        requested = min(cap, authorised)
        if requested < min(minimum, authorised) and authorised >= minimum:
            requested = min(minimum, cap)
        reasons.append("host_authorisation_applied")
    else:
        # No host announcement at all: fall back to our ceiling (the real gateway
        # ceiling is the only hard bound we know of).
        requested = cap
        reasons.append("no_host_authorisation_use_ceiling")

    return {
        "schema": SCHEMA,
        "version": POLICY_VERSION,
        "kind": kind,
        "model_name": str(model_name or ""),
        "requested": int(requested),
        "authorised": int(authorised),
        "ceiling": int(cap),
        "gateway_sampling_max_tokens": GATEWAY_SAMPLING_MAX_TOKENS,
        "observations": len(observations),
        "reason": "+".join(reasons) or "default",
    }


def analysis_limit(rnd, *, model_name, previous=None) -> dict:
    """Budget for the pre-training drift/strategy analysis call.

    ``previous`` are this dataset's earlier analysis receipts (bounded list).
    """
    return _budget(rnd, model_name=model_name,
                   ceiling_table=DEFAULT_ANALYSIS_CEILING,
                   fallback_ceiling=FALLBACK_ANALYSIS_CEILING,
                   minimum=MIN_USEFUL_ANALYSIS_TOKENS, kind="analysis",
                   previous=previous)


def decision_limit(rnd, *, model_name, options_count=1, previous=None) -> dict:
    """Budget for the candidate-selection decision call (KEEP/PROMOTE/ROLLBACK)."""
    budget = _budget(rnd, model_name=model_name,
                     ceiling_table=DEFAULT_DECISION_CEILING,
                     fallback_ceiling=FALLBACK_DECISION_CEILING,
                     minimum=MIN_USEFUL_DECISION_TOKENS, kind="decision",
                     previous=previous)
    # The answer is one small JSON object; every extra legal option adds a few
    # tokens of prompt, not of answer, so the option count never raises the cap.
    budget["options_count"] = int(options_count)
    return budget


def is_truncation(receipt) -> bool:
    """True when a receipt reports a length-limited answer (OUTPUT_TRUNCATED)."""
    if receipt is None:
        return False
    finish = getattr(receipt, "finish_reason", None)
    if isinstance(receipt, dict):
        finish = receipt.get("finish_reason", finish)
    return str(finish or "").lower() == "length"
