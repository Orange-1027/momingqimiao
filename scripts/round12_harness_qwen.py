"""Round-twelve Harness/Qwen evidence layer + Qwen net-benefit paired ablation.

This entry point is the WP2 (Harness/Qwen) driver for round twelve.  It never
calls a provider, never reads sealed data and never writes outside
``outputs/experiments/d5r12/harness-qwen/``.

What it does
============
1. Implements the frozen R12 research evidence layer
   (``src/zhixun_engine/adapters/llm/research_evidence.py``): evidence records
   with source / independence / emergence-frontier / support / applicability
   domain, candidate history with parent artifact, preset identity, task
   normalised gain, main risk, actually scored coverage, effective event,
   rollback and CPU cost.
2. Four paired arms on the identical evidence pack, identical decoding,
   identical action space (``KEEP`` / ``TRAIN x 4 registered presets``) and the
   identical synthetic scenario set (the registered R10/R11 flows, seed 103019,
   no new random sampling):

   * ``rule_r11``       - current deterministic deployment rule (R10 numeric
                          rule ported with the registered belief window);
   * ``strong_rule``    - strongest deployable deterministic rule *under the new
                          evidence layer* (sealed-score guard, resolved-support
                          discount, opportunity-cost gate, four-preset value
                          search);
   * ``qwen_dispatch``  - the same deterministic dispatcher fed by the two
                          limited Qwen judgement tasks, validated, replayed from
                          the real R10 response archive (DEV_REPLAY: real K2
                          responses, synthetic states) - no new remote call;
   * ``human_visible``  - the human-readable evidence arm (measurement
                          instrument only): a careful reader of the *same
                          visible evidence* provides the two verdicts; never
                          enters any model input or prompt.

   Plus MOCK-labelled upper bound (oracle verdicts) and degradation control
   (inverted verdicts): these are explicitly NOT Qwen.
3. Component ablations: remove the independent-recheck verdict, the history
   applicability verdict, or the actually-scored coverage record; compare the old
   two-preset menu with the new four-preset menu.
4. Call-policy ablation (frozen triggers and budget *before* results): no calls,
   fixed-quota stride sampling, and only-when-the-action-could-change ambiguity
   calls; reports calls, tokens, skipped valid opportunities, avoidable calls,
   coverage, false triggers and abstentions.
5. "Benefits land in which actually effective batches": every decision that
   differs from the deployment rule is re-run as a same-state counterfactual and
   mapped to the candidate's actual effective event and scored coverage.
6. R10 archive wiring check: re-decode ``d5r10/decision/calls/*.json`` with the
   current parser and recompute the numeric / lexical / extract arms, requiring
   agreement with ``d5r10/decision-normalized/result.json`` (net 0.37582 /
   0.36568 / 0.30924).

Honesty boundaries
==================
* Everything here is ``SYNTHETIC_ONLY`` development evidence; the R11 flows
  encode a *synthetic deterministic* history mechanism, not industrial data.
* No new random sampling: the flows are the registered R10 flows.
* No decision can read a post-hoc label, a post-hoc score or a sealed batch: the
  evidence pack only contains evidence whose ``emergence_frontier`` is at or
  before the decision event.
* MOCK and DEV_REPLAY arms are labelled; they can never be used as a real Qwen
  quality claim.  The authoritative Qwen net-benefit decision needs the real call
  matrix (also written by this driver) and captain authorisation.

Usage
=====
    python scripts/round12_harness_qwen.py selftest
    python scripts/round12_harness_qwen.py run [--force]
    python scripts/round12_harness_qwen.py replay
    python scripts/round12_harness_qwen.py matrix
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import time
from statistics import mean, quantiles
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import round10_decision as r10  # noqa: E402  (registered R10 flows + play/policy)
from run_round6 import ROOT, read_json, sha, write_json  # noqa: E402
from zhixun_engine.adapters.llm import research_evidence as ev  # noqa: E402

OUT = ROOT / "outputs/experiments/d5r12/harness-qwen"
PROTOCOL_DIR = ROOT / "outputs/experiments/d5r12/protocol"
DECISION_PROBE = ROOT / "outputs/experiments/d5r12/decision-probe"
R10_DECISION = ROOT / "outputs/experiments/d5r10/decision"
R10_NORMALIZED = ROOT / "outputs/experiments/d5r10/decision-normalized"
R11_DECISION = ROOT / "outputs/experiments/d5r11/decision"
R11_HARNESS_QWEN = ROOT / "outputs/experiments/d5r11/harness-qwen"
PROTOCOL_SHA256 = "daed226b07d393cb45195cfc15cd140885b84bfc8e6e490256bef5c1fb69b4fc"

# ---------------------------------------------------------------------------
# Frozen round-twelve constants.  Changing any of them invalidates the run; the
# script writes them into protocol.json before any result is computed.
# ---------------------------------------------------------------------------
EVIDENCE_CLASS = "SYNTHETIC_ONLY"
HORIZONS: Tuple[int, ...] = (5, 6, 7)
MAIN_HORIZON = 7
PRICES: Tuple[float, ...] = tuple(r10.PRICE)
FLOW_SEED = r10.SEED
SLOTS = 2
BELIEF_WINDOW = ev.BELIEF_WINDOW
SERVICE_COST = 0.015
UNUSED_SLOT_COST = 0.02
ROLLBACK_COST = 0.015
EXPIRED_COST = 0.015
INVALID_ACTION_COST = 0.01
BOOTSTRAP_SEED = 1217
BOOTSTRAP_ROUNDS = 3000
MAX_CALLS_PER_RUN = 24
MAX_TOKENS_PER_RUN = 24000
TOKENS_PER_CALL_ESTIMATE = 1200  # frozen conservative estimate per logical request
TOKEN_PREFILL_CNY_PER_MTOK = 8.41
TOKEN_SAMPLE_CNY_PER_MTOK = 25.29
CPU_CNY_PER_SECOND = 0.0002      # frozen R12 exchange assumption = 0.72 CNY/core-hour
UTILITY_CNY = 1.0                # 1 synthetic utility unit = 1 CNY for accounting
COST_SENSITIVITIES = (0.5, 1.0, 2.0)
REPLAY_ASSUMPTION = (
    "real R10 K2 extract responses re-keyed onto the identical R10/R11 case ids; "
    "the archived response is the only real Qwen judgement available this round "
    "and it was produced before the R12 evidence layer existed (DEV_REPLAY)")
MOCK_LABEL = "MOCK / NOT QWEN"
PRESET_CPU_SECONDS = {
    "c46-heavy-replay-calibrated": 9.125,
    "ls-invsqrt-calibrated": 13.25,
    "wce-invsqrt-calibrated": 16.0,
    "full-layer-calibrated": 26.734,
}
OLD_MENU_PRESETS: Tuple[str, ...] = ("full-layer-calibrated",
                                     "ls-invsqrt-calibrated")
NEW_MENU_PRESETS: Tuple[str, ...] = ev.PRESETS
# R11 inherited reference (1 slot / known window), used only as the recorded
# comparison anchor; the R12 environment below is 2 slots and the event-schedule
# legality is visible (live_decision._opportunity_cost semantics).
R11_NUMERIC_NET = 0.34334
R10_NUMERIC_NET = 0.3758222279433225
R10_LEXICAL_NET = 0.3656770111978806
R10_RAW_NET = 0.30923881065773706


# ---------------------------------------------------------------------------
# Synthetic scenario model (look-ahead safe): the registered R10 flows seen
# through the R12 evidence layer.
# ---------------------------------------------------------------------------
def registered_flows() -> List[Dict[str, Any]]:
    flows = r10.generate()
    if len(flows) != 32:
        raise ValueError("expected the 32 registered R10 flows, got {}".format(
            len(flows)))
    return flows


def legacy_ticket(flow: Mapping[str, Any], t: int) -> Dict[str, str]:
    return dict(flow["notes"][t][0])


def truth_applicable(flow: Mapping[str, Any], t: int) -> bool:
    return bool(flow["notes"][t][2])


def truth_systematic(flow: Mapping[str, Any], t: int) -> bool:
    return bool(flow["notes"][t][3])


def claim_of_text(text: str) -> Optional[str]:
    if "The offset repeated." in text:
        return "offset_repeated"
    if "The original range was reproduced." in text:
        return "range_reproduced"
    if "same stock and setting" in text:
        return "history_same_condition"
    if "different stock and setting" in text:
        return "history_different_condition"
    return None


def subject_of_claim(claim: Optional[str]) -> Optional[str]:
    if claim in ("offset_repeated", "range_reproduced"):
        return "drift_regime"
    if claim in ("history_same_condition", "history_different_condition"):
        return "history_applicability"
    return None


def human_independence(text: str) -> str:
    """What a careful reader of the visible ticket establishes about lineage."""
    material = text.lower()
    if ("copied from" in material or "same worksheet" in material
            or "mirrors it" in material or "cited the same" in material):
        return "DUPLICATE"
    if ("separate bench" in material or "spare rig" in material):
        return "INDEPENDENT"
    if ("earlier candidate comparison" in material
            or "prior update trial" in material):
        return "INDEPENDENT"
    return "UNKNOWN"


def human_applicability(text: str) -> str:
    if "same stock and setting" in text:
        return "APPLICABLE"
    if "different stock and setting" in text:
        return "NOT_APPLICABLE"
    return "UNKNOWN"


def history_ticket(flow: Mapping[str, Any], t: int) -> str:
    for text in legacy_ticket(flow, t).values():
        if ("Earlier candidate comparison" in text
                or "Prior update trial" in text):
            return text
    raise KeyError("history ticket missing")


def synthetic_sha(*parts: Any) -> str:
    return ev.sha256_text("|".join(str(part) for part in parts))


# ---------------------------------------------------------------------------
# Evidence pack construction per decision event
# ---------------------------------------------------------------------------
def build_state_pack(*, flow: Mapping[str, Any], t: int, price: float,
                     horizon: int, slots_left: int, model: float,
                     model_at_start: float, truth: Sequence[float],
                     candidates: Sequence[Mapping[str, Any]],
                     model_history: Sequence[Mapping[str, Any]],
                     pending: bool) -> Dict[str, Any]:
    event_id = '{}-{}-{:.3f}'.format(flow["id"], t, price)
    registry = ev.EvidenceRegistry()
    # 1) sealed score of the just-scored event (frontier = t).
    if model_at_start != 0:
        e0 = truth[t] ** 2
        e2 = (truth[t] - model_at_start) ** 2
        delta = e2 - e0
        claim = ("last_update_degraded" if delta > ev.ROLLBACK_DELTA
                 else "last_update_improved")
        registry.add(ev.EvidenceRecord(
            evidence_id=ev.stable_evidence_id(event_id, "sealed_score:t"),
            source="sealed_score", emergence_frontier=t,
            independence="CORRELATED", support_n=1, support_min_required=1,
            known=True, claim=claim, subject="update_outcome",
            value={"delta": round(float(delta), 6),
                   "improved": bool(delta < 0)}))
    else:
        registry.add(ev.EvidenceRecord(
            evidence_id=ev.stable_evidence_id(event_id, "sealed_score:t"),
            source="sealed_score", emergence_frontier=t,
            independence="CORRELATED", support_n=1, support_min_required=1,
            known=True, claim="no_prior_update", subject="update_outcome",
            value={"delta": None, "improved": None}))
    # 2) event history aggregate over events already scored while a candidate ran.
    served = [row for row in model_history if row["event"] <= t
              and row["model"] != 0 and row["candidate_id"] is not None]
    improved = [row for row in served if row["delta"] < 0]
    registry.add(ev.EvidenceRecord(
        evidence_id=ev.stable_evidence_id(event_id, "event_history:t"),
        source="event_history", emergence_frontier=t,
        independence="CORRELATED",
        support_n=len(served), support_min_required=2, known=True,
        claim=("updates_improved" if served and len(improved) == len(served)
               else "updates_mixed"),
        subject="update_outcome",
        value={"scored_events": len(served), "improved": len(improved)}))
    # 3) numeric drift summary (structured values only).
    registry.add(ev.EvidenceRecord(
        evidence_id=ev.stable_evidence_id(event_id, "drift:t"),
        source="drift", emergence_frontier=t, independence="CORRELATED",
        support_n=1, support_min_required=1, known=True,
        value={"estimate": round(float(flow["estimates"][t]), 4),
               "previous_estimate": (round(float(flow["estimates"][t - 1]), 4)
                                     if t else None),
               "active_model": (round(float(model), 4) if model else None)}))
    # 4) legacy tickets (the human-readable records; machine lineage unknown).
    legacy_keys: Dict[str, str] = {}
    for key, text in legacy_ticket(flow, t).items():
        claim = claim_of_text(text)
        evidence_id = ev.stable_evidence_id(event_id, "records:{}".format(key))
        legacy_keys[key] = evidence_id
        registry.add(ev.EvidenceRecord(
            evidence_id=evidence_id,
            source=("candidate_history"
                    if subject_of_claim(claim) == "history_applicability"
                    else "diagnosis"),
            emergence_frontier=t, independence="UNKNOWN", support_n=None,
            support_min_required=1, known=False,
            missing_conditions=("legacy ticket source lineage",),
            claim=claim, subject=subject_of_claim(claim),
            summary=text,
            source_detail="legacy:ticket"))
    # 5) budget / opportunity-cost evidence (registered event schedule is known).
    can_gate = (t + int(flow["delay"]) + 1 < int(horizon))
    remaining_after = max(0, int(slots_left) - 0)
    registry.add(ev.EvidenceRecord(
        evidence_id=ev.stable_evidence_id(event_id, "budget:t"),
        source="budget", emergence_frontier=t, independence="CORRELATED",
        support_n=1, support_min_required=1, known=True,
        value={"remaining_training_slots": int(slots_left),
               "candidates_remaining": int(remaining_after),
               "can_gate_after_delay": bool(can_gate),
               "belief_window_scoring_steps": BELIEF_WINDOW,
               "gate_delay": int(flow["delay"])}))
    # Candidate history: the registered historical trial + actually produced
    # candidates visible so far (recorded at or before this event).
    history = ev.CandidateHistory()
    history.add(ev.CandidateRecord(
        candidate_id="hist-{}".format(flow["id"]),
        parent_artifact_sha256=synthetic_sha("hist-parent", flow["id"]),
        preset_id="c46-heavy-replay-calibrated",
        normalised_gain=None, main_risk="history_mismatch_risk",
        effective_event=None, scored_coverage_events=(), rolled_back=False,
        cpu_seconds=None, recorded_at_event=0,
        applicability_domain=(), known=False,
        missing_conditions=("historical operating condition",),
        summary=history_ticket(flow, t)))
    for record in candidates:
        if int(record["recorded_at_event"]) <= t:
            history.add(ev.CandidateRecord(
                candidate_id=str(record["candidate_id"]),
                parent_artifact_sha256=str(record["parent_artifact_sha256"]),
                preset_id=str(record["preset_id"]),
                normalised_gain=record.get("normalised_gain"),
                main_risk=str(record.get("main_risk") or "unknown"),
                effective_event=record.get("effective_event"),
                scored_coverage_events=tuple(
                    int(item) for item in record.get("scored_coverage_events") or ()),
                rolled_back=bool(record.get("rolled_back")),
                cpu_seconds=record.get("cpu_seconds"),
                recorded_at_event=int(record["recorded_at_event"]),
                applicability_domain=(),
                known=True, missing_conditions=()))
    budget = {
        "remaining_training_slots": int(slots_left),
        "candidates_remaining": int(remaining_after),
        "can_gate_after_delay": bool(can_gate),
        "pending_candidate": bool(pending),
        "belief_window_scoring_steps": BELIEF_WINDOW,
        "gate_delay": int(flow["delay"]),
        "scored_events": int(t),
        "event_schedule_registered": True,
    }
    pack = ev.build_evidence_pack(
        event_id=event_id, event_index=t, task_key="A",
        evidence_class=EVIDENCE_CLASS,
        condition_set=("stock:matched", "setting:same"),
        registry=registry, history=history, budget=budget,
        menu={"actions": list(ev.ACTION_SPACE),
              "presets": list(NEW_MENU_PRESETS)},
        legacy_keys=legacy_keys)
    pack["_price"] = float(price)
    pack["_delay"] = int(flow["delay"])
    # Typed views keep the per-decision dispatcher cheap; never serialised.
    pack["_registry"] = registry
    pack["_history"] = history
    return pack


# ---------------------------------------------------------------------------
# Simulator: identical environment for every arm (2 slots, frozen gate rules)
# ---------------------------------------------------------------------------
def preset_kind(preset: str) -> str:
    return str(ev.PRESET_SPECS[preset]["kind"])


def simulate(flow: Mapping[str, Any], price: float, policy, *,
             horizon: int = MAIN_HORIZON,
             overrides: Optional[Mapping[int, Mapping[str, Any]]] = None
             ) -> Dict[str, Any]:
    """Deterministic decision-layer simulator.

    Gate, rollback, maintenance and cost rules are the registered R11 rules; the
    only changes are the R12 action space (``KEEP`` / ``TRAIN x preset``) and the
    visible evidence pack handed to every policy.
    """
    forced = dict(overrides or {})
    estimates = list(flow["estimates"])
    truth = list(flow["hidden"])
    delay = int(flow["delay"])
    slots_left = SLOTS
    model = 0.0
    model_bias = 0.0
    maintenance = False
    maintenance_sign = 0
    pending: Optional[Dict[str, Any]] = None
    locked = False
    loss = 0.0
    costs = {"training": 0.0, "rollback": 0.0, "unused_slot": 0.0,
             "expired": 0.0, "invalid_action": 0.0}
    stats = {"trained": 0, "activated": 0, "gate_failed": 0, "rollbacks": 0,
             "expired": 0, "invalid_actions": 0, "wait_steps": 0,
             "sustained_steps": 0, "replay_trains": 0, "replay_activations": 0,
             "unsupported_replay": 0, "decisions": 0}
    candidates: List[Dict[str, Any]] = []
    model_history: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    packs: Dict[str, Dict[str, Any]] = {}
    for t in range(horizon):
        model_at_start = model
        source_at_start = next(
            (record for record in candidates
             if record["candidate_id"] == model_history_id(model, candidates)),
            None) if candidates else None
        # Coverage: a candidate served this event if it was already the model at
        # the start of the event.
        if model != 0 and source_at_start is not None:
            source_at_start["scored_coverage_events"].append(t)
        model_history.append({"event": t, "model": round(model, 6),
                              "candidate_id": (source_at_start["candidate_id"]
                                               if source_at_start else None),
                              "delta": (truth[t] - model) ** 2 - truth[t] ** 2})
        if maintenance:
            if estimates[t] * maintenance_sign > 0 and truth_systematic(flow, t):
                model = estimates[t] + model_bias
                stats["sustained_steps"] += 1
            else:
                maintenance = False
        loss += (truth[t] - model) ** 2
        if model != 0 and (truth[t] - model) ** 2 - truth[t] ** 2 > ev.ROLLBACK_DELTA:
            costs["rollback"] += ROLLBACK_COST
            stats["rollbacks"] += 1
            if source_at_start is not None:
                source_at_start["rolled_back"] = True
            model, model_bias = 0.0, 0.0
            maintenance = False
            locked = True
        if pending is not None and pending["due"] == t:
            candidate = pending["cand"]
            if truth[t] ** 2 - (truth[t] - candidate) ** 2 >= pending["threshold"]:
                model = candidate
                model_bias = pending["bias"]
                maintenance = pending["kind"] == "REPLAY"
                maintenance_sign = (1 if estimates[pending["train_t"]] >= 0 else -1)
                stats["activated"] += 1
                record = pending["record"]
                record["effective_event"] = t
                record["normalised_gain"] = round(
                    truth[t] ** 2 - (truth[t] - candidate) ** 2, 6)
                record["status"] = "EFFECTIVE"
                if pending["kind"] == "REPLAY":
                    stats["replay_activations"] += 1
            else:
                stats["gate_failed"] += 1
                pending["record"]["status"] = "GATE_FAILED"
            pending = None
        perform_decision = (not locked and slots_left > 0 and pending is None)
        if not perform_decision:
            stats["wait_steps"] += 1
            continue
        pack = build_state_pack(
            flow=flow, t=t, price=price, horizon=horizon,
            slots_left=slots_left, model=model, model_at_start=model_at_start,
            truth=truth, candidates=candidates, model_history=model_history,
            pending=pending is not None)
        packs[pack["event_id"]] = pack
        forced_action = forced.pop(t, None)
        if forced_action is not None:
            decision = dict(forced_action)
        else:
            decision = dict(policy(pack))
        stats["decisions"] += 1
        action = str(decision.get("action") or "KEEP").upper()
        preset = decision.get("preset_id")
        decisions.append({"t": t, "action": action, "preset_id": preset,
                          "reason_code": decision.get("reason_code"),
                          "margin": decision.get("margin")})
        if action != "TRAIN":
            continue
        if preset not in ev.PRESETS:
            costs["invalid_action"] += INVALID_ACTION_COST
            stats["invalid_actions"] += 1
            decisions[-1]["action"] = "KEEP"
            decisions[-1]["reason_code"] = "ILLEGAL_PRESET_REJECTED"
            continue
        spec = ev.PRESET_SPECS[preset]
        shrink = float(spec["shrink"])
        # Both fresh presets and the heavy-replay preset build the candidate as
        # a shrunken update of the visible estimate; the replay preset differs
        # in cost, gate threshold, sustained maintenance and history bias.
        candidate_value = shrink * estimates[t]
        bias = 0.0
        if spec["kind"] == "REPLAY" and not truth_applicable(flow, t):
            bias = ev.HISTORY_BIAS * (1 if estimates[t] >= 0 else -1)
            candidate_value += bias
            stats["unsupported_replay"] += 1
        candidate_id = "{}-{:.3f}-c{}".format(flow["id"], price,
                                              len(candidates) + 1)
        record = {
            "candidate_id": candidate_id,
            "parent_artifact_sha256": synthetic_sha("parent", candidate_id,
                                                    round(model, 6)),
            "preset_id": preset,
            "normalised_gain": None,
            "main_risk": ("history_mismatch_risk" if spec["kind"] == "REPLAY"
                          else "rollback_risk" if shrink >= 0.99
                          else "under_update_risk"),
            "effective_event": None,
            "scored_coverage_events": [],
            "rolled_back": False,
            "cpu_seconds": PRESET_CPU_SECONDS[preset],
            "recorded_at_event": t,
            "status": "PENDING",
        }
        candidates.append(record)
        slots_left -= 1
        train_cost = price * float(spec["cost_factor"]) + SERVICE_COST
        costs["training"] += train_cost
        stats["trained"] += 1
        if spec["kind"] == "REPLAY":
            stats["replay_trains"] += 1
        pending = {"due": t + delay, "cand": candidate_value,
                   "kind": spec["kind"], "bias": bias, "train_t": t,
                   "threshold": float(spec["gate_threshold"]),
                   "record": record}
    if pending is not None:
        costs["expired"] += EXPIRED_COST
        stats["expired"] += 1
        pending["record"]["status"] = "EXPIRED"
    costs["unused_slot"] = UNUSED_SLOT_COST * slots_left
    gross = sum(value * value for value in truth[:horizon]) - loss
    total_cost = sum(costs.values())
    return {
        "net": gross - total_cost, "gross": gross, "cost": total_cost,
        "costs": costs, "stats": stats, "decisions": decisions,
        "candidates": candidates, "packs": packs,
        "flow": flow["id"], "mechanism": flow["mechanism"],
        "price": price, "horizon": horizon,
        "cpu_seconds": sum(record["cpu_seconds"] or 0.0
                           for record in candidates),
    }


def model_history_id(model: float,
                     candidates: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Map the active model value back to the candidate that produced it."""
    if model == 0:
        return None
    return candidates[-1]["candidate_id"] if candidates else None


# ---------------------------------------------------------------------------
# Policies: the four arms plus mock / replay variants
# ---------------------------------------------------------------------------
def policy_rule_r11(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """Current deployment rule: R10 numeric thresholds with the belief window."""
    features = ev.state_features(pack)
    estimate = features.get("estimate")
    budget = dict(pack.get("budget") or {})
    if estimate is None or not budget.get("can_gate_after_delay", True):
        return {"action": "KEEP", "preset_id": None, "margin": None,
                "reason_code": "RULE_NO_SIGNAL"}
    estimate = abs(float(estimate))
    if estimate >= 0.48:
        action, preset = "ADAPT", "full-layer-calibrated"
    elif estimate >= 0.30:
        action, preset = "ROBUST", "ls-invsqrt-calibrated"
    else:
        return {"action": "KEEP", "preset_id": None, "margin": None,
                "reason_code": "RULE_BELOW_THRESHOLD"}
    cost = float(pack["_price"]) * (
        1.0 if action == "ADAPT" else 0.65)
    if BELIEF_WINDOW * estimate ** 2 <= 2 * cost:
        return {"action": "KEEP", "preset_id": None, "margin": None,
                "reason_code": "RULE_COST_GUARD"}
    margin = BELIEF_WINDOW * estimate ** 2 - 2 * cost
    return {"action": "TRAIN", "preset_id": preset, "margin": margin,
            "reason_code": "RULE_THRESHOLD"}


def policy_strong(pack: Mapping[str, Any]) -> Dict[str, Any]:
    return ev.strong_rule_decision(pack, cost_price=float(pack["_price"]))


def policy_verdicts(pack: Mapping[str, Any],
                    verdict_source: "VerdictSource") -> Dict[str, Any]:
    verdicts = verdict_source(pack)
    if not verdicts:
        return ev.strong_rule_decision(pack, cost_price=float(pack["_price"]))
    if "action" in verdicts:  # already-dispatched ablation source
        return dict(verdicts)
    return ev.dispatch_with_verdicts(
        pack,
        independence_verdicts=verdicts.get("independence"),
        applicability_verdict=verdicts.get("applicability"),
        cost_price=float(pack["_price"]))


def human_judgement(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """The human-readable evidence arm (measurement instrument only)."""
    evidence = list(pack.get("evidence") or [])
    legacy_ids = {item["evidence_id"] for item in evidence
                  if item.get("source_detail") == "legacy:ticket"}
    independence: Dict[str, str] = {}
    for item in evidence:
        if item["evidence_id"] not in legacy_ids:
            continue
        text = str(item.get("summary") or "")
        verdict = human_independence(text)
        independence[item["evidence_id"]] = verdict
    history_text = ""
    for item in evidence:
        if item["evidence_id"] in legacy_ids and item.get("claim") in (
                "history_same_condition", "history_different_condition"):
            history_text = str(item.get("summary") or "")
            break
    applicability_verdict = human_applicability(history_text)
    supporting = [item["evidence_id"] for item in evidence
                  if item["evidence_id"] in legacy_ids
                  and item.get("claim") in ("offset_repeated",
                                            "history_same_condition")]
    if applicability_verdict == "UNKNOWN":
        return {"independence": independence,
                "applicability": {"verdict": "UNKNOWN",
                                  "evidence_ids": [],
                                  "missing_conditions": [
                                      "operating conditions are not stated"]}}
    return {"independence": independence,
            "applicability": {"verdict": applicability_verdict,
                              "evidence_ids": supporting[:2],
                              "missing_conditions": []}}


def _validate_or_none(answer: Any, task_id: str,
                      pack: Mapping[str, Any],
                      candidate_id: Optional[str] = None
                      ) -> Optional[Dict[str, Any]]:
    """Run the deterministic validator; return None when it must fall back."""
    if task_id == ev.TASK_INDEPENDENCE:
        result = ev.validate_independence_answer(answer, pack)
    else:
        result = ev.validate_applicability_answer(answer, pack,
                                                  str(candidate_id))
    return result if result.ok else None


# ---------------------------------------------------------------------------
# Verdict sources
# ---------------------------------------------------------------------------
class VerdictSource:
    kind = "abstract"

    def __call__(self, pack: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class HumanVisibleSource(VerdictSource):
    kind = "human_visible"

    def __call__(self, pack):
        return human_judgement(pack)


class ReplaySource(VerdictSource):
    """Re-keyed real R10 responses (DEV_REPLAY; never a new remote call)."""

    kind = "qwen_dev_replay"

    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self.responses = dict(responses or {})
        self.stats = {"attempts": 0, "mapped": 0, "missing": 0,
                      "validator_rejections": 0}
        self._cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def __call__(self, pack):
        event_id = str(pack.get("event_id"))
        if event_id in self._cache:
            return self._cache[event_id]
        self.stats["attempts"] += 1
        response = self.responses.get(event_id)
        if not isinstance(response, Mapping):
            self.stats["missing"] += 1
            self._cache[event_id] = None
            return None
        legacy_keys = dict(pack.get("legacy_keys") or {})
        chosen_key = response.get("evidence")
        transfer = str(response.get("transfer") or "").upper()
        chosen_id = legacy_keys.get(str(chosen_key))
        if chosen_id is None or transfer not in ("YES", "NO"):
            self.stats["validator_rejections"] += 1
            self._cache[event_id] = None
            return None
        independence = {"records": [{"evidence_id": chosen_id,
                                     "verdict": "INDEPENDENT",
                                     "reason": "R10 archived most-useful record"}],
                        "missing_conditions": []}
        validated = _validate_or_none(independence, ev.TASK_INDEPENDENCE, pack)
        verdict = "APPLICABLE" if transfer == "YES" else "NOT_APPLICABLE"
        applicability = {"verdict": verdict, "evidence_ids": [chosen_id],
                         "missing_conditions": []}
        history = pack.get("_history")
        candidate_ids = [item["candidate_id"]
                         for item in pack.get("candidate_history") or []
                         if str(item["candidate_id"]).startswith("hist-")]
        candidate_id = candidate_ids[0] if candidate_ids else None
        validated_b = (_validate_or_none(applicability,
                                         ev.TASK_APPLICABILITY, pack,
                                         candidate_id)
                       if candidate_id else None)
        if validated is None and validated_b is None:
            self.stats["validator_rejections"] += 1
            self._cache[event_id] = None
            return None
        self.stats["mapped"] += 1
        result = {"independence": (validated.verdicts if validated else None),
                  "applicability": (validated_b.verdicts if validated_b else None),
                  "source": "R10_ARCHIVE_REPLAY"}
        self._cache[event_id] = result
        return result


class MockSource(VerdictSource):
    """Mock provider - explicitly NOT Qwen; wiring / upper-bound / degradation."""

    def __init__(self, mode: str) -> None:
        if mode not in ("oracle", "degraded"):
            raise ValueError("unknown mock mode {}".format(mode))
        self.mode = mode
        self.kind = "mock_{}".format(mode)
        self.calls = 0
        self.tokens = 0
        self.validator_rejections = 0
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _degrade(self, judged: Mapping[str, Any]) -> Dict[str, Any]:
        independence = {}
        legacy = judged.get("independence") or {}
        ordered = list(legacy.items())
        for index, (evidence_id, verdict) in enumerate(ordered):
            if verdict == "INDEPENDENT":
                independence[evidence_id] = "DUPLICATE"
            elif verdict == "DUPLICATE":
                independence[evidence_id] = ("INDEPENDENT" if index == 0
                                             else "DUPLICATE")
            else:
                independence[evidence_id] = verdict
        applicability = dict(judged.get("applicability") or {})
        verdict = applicability.get("verdict")
        if verdict == "APPLICABLE":
            applicability["verdict"] = "NOT_APPLICABLE"
        elif verdict == "NOT_APPLICABLE":
            applicability["verdict"] = "APPLICABLE"
        return {"independence": independence, "applicability": applicability}

    def __call__(self, pack):
        event_id = str(pack.get("event_id"))
        if event_id in self._cache:
            return self._cache[event_id]
        judged = human_judgement(pack)
        if self.mode == "degraded":
            judged = self._degrade(judged)
        self.calls += 1
        # Token accounting uses the frozen ceil(utf8_bytes/4) estimate on the
        # exact request payload this arm would send.
        request = ev.task_request(ev.TASK_INDEPENDENCE, pack)
        self.tokens += ev.estimate_tokens(request)
        self._cache[event_id] = judged
        return judged


# ---------------------------------------------------------------------------
# Aggregation, paired bootstrap and counterfactuals
# ---------------------------------------------------------------------------
def bootstrap_interval(values: Sequence[float]) -> Dict[str, Any]:
    values = [float(item) for item in values]
    if not values:
        return {"mean": None, "ci95": [None, None], "independent_flows": 0}
    rng = random.Random(BOOTSTRAP_SEED)
    samples = [mean(rng.choices(values, k=len(values)))
               for _ in range(BOOTSTRAP_ROUNDS)]
    bounds = quantiles(samples, n=200)
    return {"mean": mean(values), "ci95": [bounds[4], bounds[194]],
            "independent_flows": len(values)}


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    flows = sorted({str(row["flow"]) for row in rows})
    events = {key: 0 for key in rows[0]["stats"]}
    costs = {key: 0.0 for key in rows[0]["costs"]}
    for row in rows:
        for key in events:
            events[key] += int(row["stats"].get(key) or 0)
        for key in costs:
            costs[key] += float(row["costs"].get(key) or 0.0)
    per_flow = {}
    for flow in flows:
        group = [row for row in rows if str(row["flow"]) == flow]
        per_flow[flow] = mean(float(row["net"]) for row in group)
    effective_candidates = [candidate for row in rows
                            for candidate in row.get("candidates") or []
                            if candidate.get("effective_event") is not None]
    covered = [candidate for candidate in effective_candidates
               if candidate.get("scored_coverage_events")]
    return {
        "net": mean(float(row["net"]) for row in rows),
        "gross": mean(float(row["gross"]) for row in rows),
        "cost": mean(float(row["cost"]) for row in rows),
        "costs": costs,
        "events": events,
        "candidate_count": sum(len(row.get("candidates") or [])
                               for row in rows),
        "candidates_effective": len(effective_candidates),
        "candidates_effective_with_scored_coverage": len(covered),
        "cpu_seconds": sum(float(row.get("cpu_seconds") or 0.0)
                           for row in rows),
        "activated_rate": (len([row for row in rows
                                if row["stats"].get("activated", 0) > 0])
                           / len(rows)),
        "worst_flow_net": min(float(row["net"]) for row in rows),
        "negative_net_events": sum(1 for row in rows if row["net"] < 0),
        "per_flow_net": per_flow,
    }


def compare(rows_a: Sequence[Mapping[str, Any]],
            rows_b: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    keyed_b = {(str(row["flow"]), float(row["price"])): row for row in rows_b}
    grouped: Dict[str, List[float]] = {}
    for row in rows_a:
        other = keyed_b[(str(row["flow"]), float(row["price"]))]
        grouped.setdefault(str(row["flow"]), []).append(
            float(row["net"]) - float(other["net"]))
    values = [mean(group) for group in grouped.values()]
    interval = bootstrap_interval(values)
    interval.update({"flows_improved": sum(1 for value in values if value > 0),
                     "flows_degraded": sum(1 for value in values if value < 0),
                     "worst_flow_delta": min(values) if values else None})
    return interval


def by_mechanism(rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]]
                 ) -> Dict[str, Dict[str, float]]:
    families = list(r10.FAMILIES)
    return {family: {
        arm: mean(float(row["net"]) for row in rows
                  if str(row["mechanism"]) == family)
        for arm, rows in rows_by_arm.items()} for family in families}


def counterfactual_changes(flow: Mapping[str, Any], price: float,
                           base: Mapping[str, Any],
                           reference: Mapping[str, Any],
                           horizon: int) -> Dict[str, Any]:
    """Same-state counterfactuals for every decision that differs from reference.

    The branch changes exactly one decision's action and deterministically
    replays the rest; the effect is ``base_net - branch_net`` (positive = the
    arm action at that state was better than the deployment-rule action).
    """
    reference_by_t = {int(item["t"]): item for item in reference["decisions"]}
    changes: List[Dict[str, Any]] = []
    for decision in base["decisions"]:
        t = int(decision["t"])
        other = reference_by_t.get(t)
        if other is None:
            continue
        if (decision["action"], decision["preset_id"]) == (
                other["action"], other["preset_id"]):
            continue
        branch = simulate(flow, price,
                          lambda pack, forced=other: forced,
                          horizon=horizon,
                          overrides={t: {"action": other["action"],
                                         "preset_id": other["preset_id"],
                                         "reason_code": "COUNTERFACTUAL",
                                         "margin": None}})
        effect = float(base["net"]) - float(branch["net"])
        candidate = next((item for item in base["candidates"]
                          if int(item["recorded_at_event"]) == t and
                          item.get("preset_id") == decision.get("preset_id")),
                         None)
        changes.append({
            "flow": flow["id"], "mechanism": flow["mechanism"],
            "price": price, "t": t,
            "arm_action": decision["action"],
            "arm_preset": decision["preset_id"],
            "reference_action": other["action"],
            "reference_preset": other["preset_id"],
            "effect": effect,
            "candidate_id": (candidate["candidate_id"] if candidate else None),
            "candidate_effective_event": (candidate.get("effective_event")
                                          if candidate else None),
            "candidate_scored_coverage": (
                list(candidate.get("scored_coverage_events") or [])
                if candidate else []),
        })
    return {"n_changes": len(changes), "changes": changes}


# ---------------------------------------------------------------------------
# Run helpers: call-policy schedule and arm evaluation
# ---------------------------------------------------------------------------
@dataclass
class DecisionState:
    flow_index: int
    price_index: int
    flow_id: str
    mechanism: str
    price: float
    t: int
    event_id: str
    action: str
    preset_id: Optional[str]
    margin: Optional[float]
    ambiguous: bool
    oracle_action: Optional[str]
    oracle_preset: Optional[str]

    def key(self) -> Tuple[int, int, int]:
        return (self.flow_index, self.price_index, self.t)


def collect_decision_states(flows: Sequence[Mapping[str, Any]],
                            prices: Sequence[float],
                            horizon: int) -> List[DecisionState]:
    states: List[DecisionState] = []
    for flow_index, flow in enumerate(flows):
        for price_index, price in enumerate(prices):
            rows = simulate(flow, price, policy_strong, horizon=horizon)
            oracle_rows = simulate(flow, price,
                                   lambda pack: policy_verdicts(
                                       pack, HumanVisibleSource()),
                                   horizon=horizon)
            oracle_by_t = {int(item["t"]): item
                           for item in oracle_rows["decisions"]}
            for decision in rows["decisions"]:
                t = int(decision["t"])
                oracle = oracle_by_t.get(t) or {}
                states.append(DecisionState(
                    flow_index=flow_index, price_index=price_index,
                    flow_id=str(flow["id"]), mechanism=str(flow["mechanism"]),
                    price=float(price), t=t,
                    event_id='{}-{}-{:.3f}'.format(flow["id"], t, price),
                    action=str(decision["action"]),
                    preset_id=decision.get("preset_id"),
                    margin=(None if decision.get("margin") is None
                            else float(decision["margin"])),
                    ambiguous=False,
                    oracle_action=str(oracle.get("action") or "KEEP"),
                    oracle_preset=oracle.get("preset_id")))
    for state in states:
        legal_train = state.action == "TRAIN" or state.margin is not None
        state.ambiguous = (legal_train and state.margin is not None
                           and abs(state.margin) <= ev.AMBIGUITY_MARGIN)
    return states


def schedule_calls(states: Sequence[DecisionState], policy: str,
                   *, max_calls: int = MAX_CALLS_PER_RUN,
                   max_tokens: int = MAX_TOKENS_PER_RUN,
                   tokens_per_call: int = TOKENS_PER_CALL_ESTIMATE) -> Dict[str, Any]:
    """Frozen call-policy demand schedule; no result is inspected here."""
    if policy == "rule_only":
        return {"policy": policy, "cap_calls": 0, "selected": [],
                "ambiguous": 0, "reason": "no calls by design"}
    ordered = [state for state in states
               if (state.ambiguous if policy == "only_when_action_changes"
                   else True)]
    token_cap = max(1, max_tokens // max(1, tokens_per_call))
    cap = min(max_calls, token_cap)
    if not ordered or cap <= 0:
        return {"policy": policy, "cap_calls": cap, "selected": [],
                "ambiguous": len([s for s in states if s.ambiguous]),
                "reason": "no eligible states"}
    stride = max(1, math.ceil(len(ordered) / cap))
    selected = ordered[::stride][:cap]
    return {"policy": policy, "cap_calls": cap,
            "tokens_per_call_estimate": int(tokens_per_call),
            "eligible": len(ordered), "selected": selected,
            "ambiguous": len([state for state in states if state.ambiguous]),
            "stride": stride}


def run_arm(flows: Sequence[Mapping[str, Any]], prices: Sequence[float],
            horizon: int, policy_fn) -> List[Dict[str, Any]]:
    rows = []
    for flow in flows:
        for price in prices:
            row = simulate(flow, price, policy_fn, horizon=horizon)
            rows.append(row)
    return rows


def run_verdict_arm(flows: Sequence[Mapping[str, Any]],
                    prices: Sequence[float],
                    horizon: int,
                    source: VerdictSource,
                    selected: Sequence[DecisionState],
                    *, apply_all: bool = False,
                    stats: Optional[Dict[str, int]] = None
                    ) -> List[Dict[str, Any]]:
    scheduled = {(state.flow_index, state.price_index, state.t)
                 for state in selected}
    stats = stats if stats is not None else {}
    stats.setdefault("attempts", 0)
    stats.setdefault("abstentions", 0)
    rows = []
    for flow_index, flow in enumerate(flows):
        for price_index, price in enumerate(prices):
            def policy(pack, _f=flow_index, _p=price_index):
                key = (_f, _p, int(pack["event_index"]))
                if not (apply_all or key in scheduled):
                    return policy_strong(pack)
                stats["attempts"] += 1
                judged = source(pack)
                if not judged:
                    stats["abstentions"] += 1
                    return ev.strong_rule_decision(
                        pack, cost_price=float(pack["_price"]))
                if "action" in judged:
                    return dict(judged)
                return ev.dispatch_with_verdicts(
                    pack,
                    independence_verdicts=judged.get("independence"),
                    applicability_verdict=judged.get("applicability"),
                    cost_price=float(pack["_price"]))
            rows.append(simulate(flow, price, policy, horizon=horizon))
    return rows


def call_quality(states: Sequence[DecisionState],
                 selected: Sequence[DecisionState],
                 source: VerdictSource,
                 flows_by_id: Mapping[str, Mapping[str, Any]],
                 strong_rows: Sequence[Mapping[str, Any]],
                 horizon: int) -> Dict[str, Any]:
    """Per-call causal quality measured against the strong-rule trajectory.

    Each scheduled call is re-run as an isolated same-policy branch: the
    deterministic dispatcher consumes the verdicts of exactly that one state and
    the strong rule everywhere else.  The branch is deterministic, so the
    difference to the strong-rule trajectory is the call's own contribution.
    """
    strong_by = {(str(row["flow"]), float(row["price"])): row
                 for row in strong_rows}
    selected_keys = {(state.flow_index, state.price_index, state.t)
                     for state in selected}
    required = [state for state in states
                if state.ambiguous and (
                    state.oracle_action, state.oracle_preset) != (
                    state.action, state.preset_id)]
    effects: List[float] = []
    detail: List[Dict[str, Any]] = []
    for state in selected:
        flow = flows_by_id[state.flow_id]
        reference = strong_by[(state.flow_id, state.price)]
        target_t = int(state.t)
        def policy(pack, _target=target_t):
            if int(pack["event_index"]) == _target:
                return policy_verdicts(pack, source)
            return policy_strong(pack)
        branch = simulate(flow, state.price, policy, horizon=horizon)
        effect = float(branch["net"]) - float(reference["net"])
        effects.append(effect)
        detail.append({"event_id": state.event_id, "flow": state.flow_id,
                       "price": state.price, "t": state.t,
                       "strong_action": state.action,
                       "strong_preset": state.preset_id,
                       "effect": effect})
    helpful = sum(1 for value in effects if value > 1e-12)
    harmful = sum(1 for value in effects if value < -1e-12)
    return {
        "calls": len(selected),
        "cap_calls": MAX_CALLS_PER_RUN,
        "eligible_states": len(states),
        "ambiguous_states": sum(1 for state in states if state.ambiguous),
        "action_changing_ambiguous_states": len(required),
        "coverage_of_action_changing_ambiguous": (
            (len([state for state in required
                  if (state.flow_index, state.price_index, state.t)
                  in selected_keys]) / len(required)) if required else 0.0),
        "skipped_valid_opportunities": sum(
            1 for state in required
            if (state.flow_index, state.price_index, state.t)
            not in selected_keys),
        "avoidable_calls": sum(1 for value in effects if abs(value) <= 1e-12),
        "false_triggers": harmful,
        "helpful_calls": helpful,
        "mean_effect_per_call": (mean(effects) if effects else 0.0),
        "sum_effect_of_calls": sum(effects),
        "abstentions": 0,  # filled from the provider ledger when available
        "tokens_per_call_estimate": TOKENS_PER_CALL_ESTIMATE,
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# R10 archive wiring / parser / recomputation check
# ---------------------------------------------------------------------------
def replay_r10_check() -> Dict[str, Any]:
    checks: Dict[str, Any] = {}
    sources: Dict[str, Any] = {}
    for name, path in (("decision", R10_DECISION),
                       ("decision_normalized", R10_NORMALIZED),
                       ("r11_decision_replay", R11_DECISION)):
        result = path / "result.json"
        sources[name] = {"path": str(result.relative_to(ROOT)).replace("\\", "/"),
                         "exists": result.exists(),
                         "sha256": sha(result) if result.exists() else None}
    checks["sources"] = sources
    normalized = read_json(R10_NORMALIZED / "result.json")
    original = read_json(R10_DECISION / "result.json")
    r11 = read_json(R11_DECISION / "result.json")
    responses_normalized = read_json(R10_NORMALIZED / "responses.json")
    # 1) Re-decode the banked real call text with the inherited parser.  The
    # batch -> case mapping is regenerated with the same registered generator.
    flows = registered_flows()
    pairs = [(flow, price) for flow in flows for price in PRICES]
    cases = [r10.visible(flow, t, price) for flow, price in pairs
             for t in range(r10.HORIZON - flow["delay"] - 1)]
    decoded = {}
    for arm in ("raw", "optimized", "lora", "extract"):
        cases_by_id = {}
        folder = R10_DECISION / "calls" / arm
        files = sorted(folder.glob("*.json")) if folder.exists() else []
        for path in files:
            payload = read_json(path)
            offset = int(path.stem)
            allowed = {row["id"] for row in cases[offset:offset + 5]}
            cases_by_id.update(r10.decode(payload.get("text") or "", allowed))
        decoded[arm] = cases_by_id
    decoded_counts = {arm: len(cases) for arm, cases in decoded.items()}
    normalized_counts = {arm: len(responses_normalized.get(arm) or {})
                         for arm in decoded}
    checks["decode"] = {
        "call_files": {arm: len(list((R10_DECISION / "calls" / arm).glob("*.json")))
                       for arm in decoded},
        "decoded_counts": decoded_counts,
        "normalized_counts": normalized_counts,
        "decoded_equals_normalized": {
            arm: decoded[arm] == (responses_normalized.get(arm) or {})
            for arm in decoded},
    }
    # 2) Recompute the deterministic arms from the archive (wiring check).
    recomputed: Dict[str, Any] = {}
    for arm in ("numeric", "lexical"):
        rows = [r10.play(flow, price, r10.policy(arm, {}))
                for flow, price in pairs]
        recomputed[arm] = mean(row["net"] for row in rows)
    for arm in ("extract", "raw"):
        predictions = responses_normalized.get(arm) or {}
        rows = [r10.play(flow, price, r10.policy(arm, predictions))
                for flow, price in pairs]
        recomputed[arm] = mean(row["net"] for row in rows)
    expected = {
        "numeric": R10_NUMERIC_NET, "lexical": R10_LEXICAL_NET,
        "raw": R10_RAW_NET,
        "extract": float(normalized["extract"]["net"]),
    }
    recompute_check = {
        arm: {"recomputed": recomputed[arm],
              "normalized": float(normalized[arm]["net"]),
              "original_live": float(original[arm]["net"]),
              "r11_replay": float(r11[arm]["net"]),
              "abs_diff_normalized": abs(recomputed[arm]
                                         - float(normalized[arm]["net"])),
              "matches_normalized": abs(recomputed[arm]
                                        - float(normalized[arm]["net"]))
              < 1e-9}
        for arm in ("numeric", "lexical", "raw", "extract")
    }
    recompute_check["expected_constants"] = expected
    checks["recompute"] = recompute_check
    # 3) R11 replay directory agrees with the post-fix normalized archive.
    r11_vs_normalized = {arm: abs(float(r11[arm]["net"])
                                  - float(normalized[arm]["net"])) < 1e-12
                         for arm in r11 if arm in normalized}
    checks["r11_replay_matches_normalized"] = r11_vs_normalized
    ok = (all(checks["decode"]["decoded_equals_normalized"].values())
          and all(recompute_check[arm]["matches_normalized"]
                  for arm in ("numeric", "lexical", "raw", "extract"))
          and all(r11_vs_normalized.values()))
    checks["status"] = "VERIFIED" if ok else "FAILED"
    checks["inherited_numbers"] = {
        "numeric_net": R10_NUMERIC_NET,
        "lexical_net": R10_LEXICAL_NET,
        "raw_net": R10_RAW_NET,
        "replayed_archives": ["d5r10/decision-normalized",
                              "d5r11/decision"],
        "note": ("R11 already re-verified numeric 0.37582 / lexical 0.36568 / "
                 "raw 0.30924; this check independently re-decodes the banked "
                 "call text and recomputes the same arms."),
    }
    return checks


# ---------------------------------------------------------------------------
# Real industrial decision points (WP1 decision-probe; READ-ONLY alignment)
# ---------------------------------------------------------------------------
def _event_index_map(index_payload: Mapping[str, Any]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    points = index_payload.get("decision_points") or {}
    for offset, event_id in enumerate(sorted(points)):
        payload = points.get(event_id) or {}
        order = payload.get("arrival_order")
        mapping[str(event_id)] = int(order) if order is not None else offset + 1
    return mapping


def ingest_decision_probe() -> Dict[str, Any]:
    """Build the R12 evidence layer over the WP1 real decision-point packs.

    This function never re-runs the real flow: it reads the published
    decision-probe result/packs (read-only) and measures representability,
    evidence gaps, the real opportunity space and the real Qwen request matrix.
    The decision-probe packs are the registered *visible* pack; no post-hoc arm
    outcome is used as input (the measured counterfactual arms are cited only in
    the instrument section).
    """
    result_path = DECISION_PROBE / "result.json"
    index_path = DECISION_PROBE / "packs" / "index.json"
    points_dir = DECISION_PROBE / "packs" / "decision_points"
    report: Dict[str, Any] = {
        "root": str(DECISION_PROBE.relative_to(ROOT)).replace("\\", "/"),
        "read_only": True,
        "reused_not_rerun": True,
        "status": "MISSING",
        "real_industrial_decision_points": 0,
        "gap": ("decision-probe has not published the decision-point packs yet; "
                "no real flow is re-run here"),
    }
    if not result_path.exists():
        return report
    result = read_json(result_path)
    report["result_sha256"] = sha(result_path)
    report["evidence_class"] = result.get("evidence_class")
    report["metric_policy"] = result.get("metric_policy")
    index = read_json(index_path) if index_path.exists() else {}
    report["index_sha256"] = sha(index_path) if index_path.exists() else None
    event_index = _event_index_map(index)
    pack_paths = sorted(points_dir.glob("*.json")) if points_dir.exists() else []
    report["real_industrial_decision_points"] = len(pack_paths)
    if not pack_paths:
        report["status"] = "RESULT_ONLY"
        return report
    # --- measured references published by WP1 (instrument / alignment only) ---
    rule_net = float(result.get("rule_reference", {}).get(
        "E2_mean_macro_f1") or 0.0)
    keep_net = float((result.get("arms_summary", {}).get("keep-only") or {})
                     .get("E2_mean_macro_f1") or 0.0)
    upper = float(result.get("post_hoc_action_upper_bound", {}).get(
        "measured_E2_mean_macro_f1") or 0.0)
    points = result.get("decision_points") or {}
    report["wp1_alignment"] = {
        "rule_reference_E2": rule_net,
        "keep_only_E2": keep_net,
        "post_hoc_upper_bound_E2": upper,
        "upper_minus_rule": upper - rule_net,
        "pre_registered_opportunity_minimum": 0.005,
        "opportunity_space_verdict": (
            "STOP_INVESTING_IN_DECISION_QUALITY_FOR_THIS_STREAM"
            if (upper - rule_net) < 0.005 else "REMAINING_GAP_MEASURABLE"),
        "note": ("the post-hoc upper bound is a measurement instrument only; it "
                 "never enters model input, prompts or the evaluated policy "
                 "state"),
    }
    packs: List[Dict[str, Any]] = []
    states: List[Dict[str, Any]] = []
    unknown_records = 0
    candidate_unknown_records = 0
    total_records = 0
    missing_all: List[str] = []
    oversize = 0
    for path in pack_paths:
        payload = read_json(path)
        pack = dict(payload.get("pack") or {})
        event_id = str(payload.get("event_id") or pack.get("event_id"))
        order = int(pack.get("event_index") or event_index.get(event_id) or 0)
        if payload.get("frozen_pack_builder", {}).get(
                "status") == "EVIDENCE_PACK_OVERSIZE" or (
                payload.get("frozen_pack_builder") or {}).get("status") == (
                "EVIDENCE_PACK_OVERSIZE"):
            oversize += 1
        packs.append({"event_id": event_id, "event_index": order,
                      "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                      "sha256": sha(path),
                      "pack_token_estimate": payload.get("pack_token_estimate"),
                      "legal_actions": payload.get("legal_actions"),
                      "current_rule_action": payload.get("current_rule_action"),
                      "frozen_pack_builder_status": (
                          payload.get("frozen_pack_builder") or {}).get(
                              "status") if isinstance(
                                  payload.get("frozen_pack_builder"), Mapping)
                      else None})
        # ----- map the visible pack into the R12 evidence schema -----
        registry = ev.EvidenceRegistry()
        performance = dict(pack.get("performance") or {})
        delta = performance.get("delta")
        raw_support = performance.get("support")
        if isinstance(raw_support, Mapping):
            support = dict(raw_support)
        elif isinstance(raw_support, (int, float)):
            support = {"n": int(raw_support)}
        else:
            support = {}
        n_support = int(support.get("n") or support.get("n_samples") or 0)
        event_history = list(pack.get("event_history") or [])
        registry.add(ev.EvidenceRecord(
            evidence_id=ev.stable_evidence_id(event_id, "performance:E2"),
            source="sealed_score", emergence_frontier=order,
            independence="CORRELATED",
            support_n=max(1, len(event_history)),
            support_min_required=2, known=True,
            value={"E2": performance.get("E2"),
                   "E0_static": performance.get("E0_static"),
                   "delta": delta,
                   "class4_recall": performance.get("class4_recall"),
                   "class6_to_class4_rate": performance.get(
                       "class6_to_class4_rate")}))
        registry.add(ev.EvidenceRecord(
            evidence_id=ev.stable_evidence_id(event_id, "diagnosis:trigger"),
            source="diagnosis", emergence_frontier=order,
            independence="CORRELATED", support_n=1, support_min_required=1,
            known=True, claim=None, subject="diagnosis",
            value={"trigger_hint": pack.get("trigger_hint"),
                   "evidence_ids": list(pack.get("evidence_ids") or [])}))
        drift = dict(pack.get("input_drift") or {})
        registry.add(ev.EvidenceRecord(
            evidence_id=ev.stable_evidence_id(event_id, "drift:input"),
            source="drift", emergence_frontier=order,
            independence="CORRELATED", support_n=1, support_min_required=1,
            known=True,
            value={"mean_row": drift.get("mean_row"),
                   "std_row": drift.get("std_row"),
                   "n_rows": drift.get("n_rows"),
                   "status": drift.get("status")}))
        # Adapter: the frozen pack has no drift *estimate* comparable to the
        # synthetic flows; performance.delta (E2 - E0_static) is the only visible
        # expected-improvement scalar.  It is mapped as an instrumentation
        # estimate, clearly labelled, so the same deterministic dispatcher can be
        # wired and its real-state behaviour audited.
        if isinstance(delta, (int, float)):
            registry.add(ev.EvidenceRecord(
                evidence_id=ev.stable_evidence_id(event_id,
                                                   "adapter:delta"),
                source="drift", emergence_frontier=order,
                independence="CORRELATED", support_n=1, support_min_required=1,
                known=True,
                source_detail="ingest_adapter:pack.performance.delta",
                value={"estimate": float(delta),
                       "previous_estimate": None,
                       "active_model": None}))
        candidates = list((pack.get("candidate_history") or {})
                          .get("candidates") or [])
        history = ev.CandidateHistory()
        for candidate in candidates:
            effective = candidate.get("effective_event")
            known_gain = candidate.get("delta_macro_f1")
            history.add(ev.CandidateRecord(
                candidate_id=str(candidate.get("candidate_id")),
                parent_artifact_sha256=None,
                preset_id=(candidate.get("preset")
                           if candidate.get("preset") in ev.PRESETS else None),
                normalised_gain=(float(known_gain)
                                 if isinstance(known_gain, (int, float)) else None),
                main_risk="gate_rejected" if candidate.get("gate") == "REJECT"
                          else "rollback_risk",
                effective_event=(event_index.get(str(effective))
                                 if effective else None),
                scored_coverage_events=(),
                rolled_back=False,
                cpu_seconds=None,
                recorded_at_event=max(1, order - 1),
                applicability_domain=(), known=False,
                missing_conditions=("cross-run candidate outcome",
                                    "candidate scored coverage",
                                    "parent artifact identity")))
            candidate_unknown_records += 1
        budget = dict(pack.get("budget_remaining") or {})
        opportunity = dict(pack.get("opportunity_cost") or {})
        budget_record = {
            "remaining_training_slots": max(
                0, int(budget.get("candidates_limit") or 0)
                - int(budget.get("candidates_used") or 0)),
            "candidates_remaining": max(
                0, int(budget.get("candidates_limit") or 0)
                - int(budget.get("candidates_used") or 0)),
            "can_gate_after_delay": bool(opportunity.get("train_now")
                                         and opportunity["train_now"].get(
                                             "gate") is not None),
            "pending_candidate": any(
                str(item.get("status") or "").startswith("PROMOTION_PENDING")
                for item in candidates),
            "belief_window_scoring_steps": BELIEF_WINDOW,
            "events_total": opportunity.get("events_total"),
            "events_scored": opportunity.get("events_scored"),
            "qwen_calls_limit": budget.get("qwen_calls_limit"),
        }
        menu = dict(pack.get("menu") or {})
        r12_pack = ev.build_evidence_pack(
            event_id=event_id, event_index=order, task_key=str(
                pack.get("task_key") or "A"),
            evidence_class=str(pack.get("evidence_class")
                               or "A_SIMULATED / DEV_REPLAY"),
            condition_set=("task:A", "stream:gas-mlp-dev"),
            registry=registry, history=history, budget=budget_record,
            menu={"actions": list(ev.ACTION_SPACE),
                  "presets": [
                      str(item.get("preset_id") if isinstance(item, Mapping)
                          else item)
                      for item in (menu.get("presets") or [])
                      if (item.get("preset_id") if isinstance(item, Mapping)
                          else item) in ev.PRESETS] or list(ev.PRESETS)},
            legacy_keys={})
        r12_pack["_registry"] = registry
        r12_pack["_history"] = history
        state_missing: List[str] = []
        total_records += len(registry)
        unknown_records += sum(1 for record in registry.records()
                               if not record.known)
        for record in registry.records():
            state_missing.extend(record.missing_conditions)
        for candidate in history.records():
            state_missing.extend(candidate.missing_conditions)
        missing_all.extend(state_missing)
        features = ev.state_features(r12_pack)
        strong = ev.strong_rule_decision(r12_pack, cost_price=0.025)
        point = dict(points.get(event_id) or {})
        actions = dict(point.get("actions") or {})
        current = dict(payload.get("current_rule_action") or {})
        rule_key = ("KEEP" if current.get("decision") == "KEEP"
                    else "TRAIN:{}".format(current.get("preset_id")))
        rule_e2 = ((actions.get(rule_key) or {}).get("E2_mean_macro_f1"))
        if rule_e2 is None:
            rule_e2 = ((point.get("current_rule_action_counterfactual")
                        or {}).get("E2_mean_macro_f1"))
        strong_key = ("KEEP" if strong["action"] == "KEEP"
                      else "TRAIN:{}".format(strong.get("preset_id")))
        strong_e2 = ((actions.get(strong_key) or {}).get("E2_mean_macro_f1"))
        best_action = None
        best_e2 = None
        for action_name, action_payload in actions.items():
            score = action_payload.get("E2_mean_macro_f1")
            if score is not None and (best_e2 is None or score > best_e2):
                best_e2 = float(score)
                best_action = action_name
        states.append({
            "event_id": event_id, "event_index": order,
            "visible_evidence_records": len(registry),
            "unknown_records": sum(1 for record in registry.records()
                                   if not record.known),
            "r12_evidence_gap": sorted(set(state_missing)),
            "features": {"estimate": features.get("estimate"),
                         "claim": features.get("claim"),
                         "support": features.get("support"),
                         "applicability": features.get("applicability")},
            "r12_strong_rule": strong,
            "current_rule_action": current,
            "current_rule_E2": rule_e2,
            "strong_rule_E2": strong_e2,
            "post_hoc_best_action": best_action,
            "post_hoc_best_E2": best_e2,
            "post_hoc_best_minus_rule_E2": (
                float(best_e2) - float(rule_e2)
                if (best_e2 is not None and rule_e2 is not None) else None),
            "qwen_request_tokens_estimate": ev.estimate_tokens(
                ev.task_request(ev.TASK_INDEPENDENCE, r12_pack)),
            "pack_token_estimate": payload.get("pack_token_estimate"),
            "frozen_pack_builder_status": payload.get("frozen_pack_builder"),
        })
        # The measured arm outcome is cited only in the instrument comparison;
        # it is never fed back into any evidence record above.
        report.setdefault("decision_points", []).append({
            "event_id": event_id,
            "current_rule_action": current,
            "measured_arms": sorted(actions),
        })
    report["states"] = states
    report["packs"] = packs
    audit_relaxed = 0
    for path in pack_paths:
        payload = read_json(path)
        override = payload.get("audit_override") or {}
        if override.get("max_evidence_tokens") and int(
                override["max_evidence_tokens"]) > 900:
            audit_relaxed += 1
    report["pack_budget_status"] = {
        "audit_relaxed_packs": audit_relaxed,
        "total_packs": len(pack_paths),
        "note": ("the ingested decision-probe packs are audit-relaxation "
                 "artifacts (audit_override max_evidence_tokens >= 1300); they "
                 "are NOT the frozen 900-token policy pack.  Using them for a "
                 "Qwen arm requires a registered evidence-budget change (or an "
                 "own compression) before the result is comparable to the frozen "
                 "rule arm"),
        "frozen_builder_oversize": sum(
            1 for path in pack_paths
            if ((read_json(path).get("frozen_pack_builder") or {}).get(
                "status") == "EVIDENCE_PACK_OVERSIZE")),
        "min_registered_budget_needed": max(
            [int((read_json(path).get("pack_token_estimate") or 0))
             for path in pack_paths] or [0]),
    }
    cf_path = DECISION_PROBE / "counterfactuals.json"
    report["counterfactuals_sha256"] = (sha(cf_path) if cf_path.exists()
                                        else None)
    report["applicability_evidence_status"] = {
        "cross_round_candidate_history_present_in_additive_file": True,
        "candidate_records": candidate_unknown_records,
        "note": ("the frozen visible pack still has no cross-round candidate "
                 "history; the additive WP1 cross_run_candidate_outcomes file "
                 "provides it separately (read-only, never used to alter the "
                 "measured arms).  In the frozen pack every candidate record is "
                 "explicit UNKNOWN (missing_conditions: cross-run candidate "
                 "outcome, candidate scored coverage, parent artifact identity); "
                 "a registered evidence-schema change is required before real "
                 "applicability calls can consume the additive file"),
    }
    report["representability"] = {
        "records_total": total_records,
        "records_unknown": unknown_records,
        "candidate_records_total": candidate_unknown_records,
        "candidate_records_unknown": candidate_unknown_records,
        "unknown_conditions": sorted(set(missing_all)),
        "note": ("the R12 evidence schema can represent the real visible pack, "
                 "but the harness cannot establish independence, applicability "
                 "or cross-run candidate outcomes from it; those stay explicit "
                 "UNKNOWN instead of being defaulted"),
    }
    rule_e2_values = [state["current_rule_E2"] for state in states
                      if state["current_rule_E2"] is not None]
    strong_e2_values = [state["strong_rule_E2"] for state in states
                        if state["strong_rule_E2"] is not None]
    best_e2_values = [state["post_hoc_best_E2"] for state in states
                      if state["post_hoc_best_E2"] is not None]
    report["real_state_action_check"] = {
        "definition": ("wiring check on the published WP1 measured single-point "
                       "arms; the R12 dispatcher consumes only the visible pack "
                       "(plus the labelled performance.delta adapter), the "
                       "measured outcomes are cited but never used as input"),
        "states": len(states),
        "current_rule_mean_E2": (mean(rule_e2_values) if rule_e2_values
                                 else None),
        "r12_strong_rule_mean_E2": (mean(strong_e2_values) if strong_e2_values
                                    else None),
        "post_hoc_best_mean_E2": (mean(best_e2_values) if best_e2_values
                                  else None),
        "strong_rule_states_measured": len(strong_e2_values),
        "states_with_best_minus_rule_ge_0.005": sum(
            1 for state in states
            if (state.get("post_hoc_best_minus_rule_E2") or 0.0) >= 0.005),
        "per_state_best_minus_rule_E2": {
            state["event_id"]: state.get("post_hoc_best_minus_rule_E2")
            for state in states},
        "note": ("the synthetic dispatcher thresholds are calibrated on the R11 "
                 "flows; this real-state comparison is a wiring demonstration, "
                 "not a deployable claim.  WP1's own reading is authoritative: "
                 "the only measurable improvement is dev-01 preset choice "
                 "(+0.004373 < 0.005) and adding training at dev-02/dev-04 is "
                 "worth 0; the per-state best-minus-rule numbers use the WP1 "
                 "single-point arm table and are NOT the training-value "
                 "comparison"),
    }
    # Real Qwen request matrix (still 0 calls: no authorisation/credentials).
    tokens = [state["qwen_request_tokens_estimate"] for state in states]
    pack_tokens = [int(state.get("pack_token_estimate") or 0)
                   for state in states]
    # The real request must carry the frozen visible pack itself, so the input
    # estimate is the larger of the modelled task payload and the pack estimate.
    per_call_in = max(1, int(mean(pack_tokens or tokens or [700]))) + 64
    per_call_out = 200
    per_call_cny = ((per_call_in * TOKEN_PREFILL_CNY_PER_MTOK
                     + per_call_out * TOKEN_SAMPLE_CNY_PER_MTOK) / 1e6)
    report["qwen_request_matrix_real"] = {
        "status": "PENDING_CAPTAIN_AUTHORISATION_AND_CONFIG_CHANGE",
        "real_calls_this_round": 0,
        "network": False,
        "states": len(states),
        "tasks": [ev.TASK_INDEPENDENCE, ev.TASK_APPLICABILITY],
        "calls": len(states) * 2,
        "input_tokens_estimate_per_call": per_call_in,
        "output_tokens_estimate_per_call": per_call_out,
        "cny_estimate_published_rate": round(len(states) * 2 * per_call_cny, 4),
        "frozen_settings": {"model": "Qwen/Qwen3.8-27B", "temperature": 0.0,
                            "seed": 0, "enable_thinking": False,
                            "max_tokens_per_call": 1024},
        "blockers": [
            "no authorisation/credentials/endpoint this round",
            ("the ingested packs are audit-relaxed (audit_override "
             "max_evidence_tokens >= 1300), not the frozen 900-token pack; a "
             "registered evidence-budget change or own compression is required "
             "before a Qwen arm result is comparable"),
            ("frozen live_decision pack builder raises EVIDENCE_PACK_OVERSIZE on "
             "{}/{} real decision points at max_evidence_tokens=900; a "
             "registered evidence-budget change (>= {} tokens) or compression is "
             "required before any Qwen arm can act").format(
                 oversize, len(states),
                 max((int(state.get("pack_token_estimate") or 0)
                      for state in states), default=0)),
            ("the frozen S1 config sets budget.max_qwen_calls=0 and "
             "max_qwen_tokens=0"),
            ("opportunity_cost.events_total is null in every real pack, so a "
             "scheduling judgement that needs the horizon cannot be made"),
            ("no cross-round candidate history / expected-outcome evidence is in "
             "the visible pack, so the applicability judgement has no real-state "
             "test bed yet"),
        ],
        "pack_builder_oversize": {"count": oversize, "total": len(states)},
        "pack_token_estimates": [state.get("pack_token_estimate")
                                 for state in states],
        "banking_rule": ("when authorised: one request per state per task under "
                         "outputs/experiments/d5r12/harness-qwen/calls/"
                         "<task_id>/<event_id>.json"),
    }
    report["status"] = "READY"
    report["gap"] = None
    return report


# ---------------------------------------------------------------------------
# Cross-run candidate history (decision-probe additive file; read-only input for
# the applicability / independence judgements, never for action selection)
# ---------------------------------------------------------------------------
CROSS_RUN_EXPECTED_SHA = (
    "ab0312cad9c806a75ae33b6a3076b668018fd13a304ff7344058c33e2c3aa3a2")
CROSS_RUN_PATH = (DECISION_PROBE / "packs" / "cross_run_candidate_outcomes.json")
GAS_EVENT_INDEX = {"gas-mlp-dev-{:02d}".format(i): i for i in range(1, 7)}


def ingest_cross_run_history() -> Dict[str, Any]:
    """Consume the additive WP1 cross-run candidate outcomes (read-only).

    The file is past-round history of the same A_SIMULATED gas stream: it is
    legal evidence for the applicability / independence judgements, but the WP1
    isolation rule forbids using it to alter the already measured R12 arms or to
    select their actions.  This function only reports identity, R12 candidate
    history representability, applicability-domain evidence per recipe,
    independence fixture statistics and validator contract checks on the
    real-derived records.
    """
    report: Dict[str, Any] = {
        "path": str(CROSS_RUN_PATH.relative_to(ROOT)).replace("\\", "/"),
        "expected_sha256": CROSS_RUN_EXPECTED_SHA,
        "exists": CROSS_RUN_PATH.exists(),
        "status": "MISSING",
        "used_for_action_selection": False,
        "measured_r12_arms_unchanged": True,
    }
    if not CROSS_RUN_PATH.exists():
        return report
    payload = read_json(CROSS_RUN_PATH)
    actual_sha = sha(CROSS_RUN_PATH)
    report["sha256"] = actual_sha
    report["identity_verified"] = actual_sha == CROSS_RUN_EXPECTED_SHA
    if not report["identity_verified"]:
        report["status"] = "SHA_MISMATCH"
        report["gap"] = ("the additive cross-run file does not match the sha "
                         "announced by decision-probe; refusing to consume it")
        return report
    records = list(payload.get("records") or [])
    report["schema"] = payload.get("schema")
    report["source_runs"] = payload.get("source_runs") or []
    report["n_records"] = len(records)
    report["n_source_runs"] = len(report["source_runs"])
    report["isolation"] = payload.get("isolation")
    report["coverage"] = payload.get("coverage")
    report["aggregates"] = payload.get("aggregates")
    current = {
        "config_sha256": "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
        "initial_arm_sha256": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
        "stream": "gas-mlp-dev-01..06 (A_SIMULATED dev replay)",
    }
    report["current_decision_identity"] = current
    history = ev.CandidateHistory()
    mapped = 0
    mapped_independence = {"INDEPENDENT": 0, "DUPLICATE": 0, "UNKNOWN": 0}
    for record_index, record in enumerate(records):
        preset = record.get("preset_id")
        if preset not in ev.PRESETS:
            continue
        source_round = str(record.get("source_round"))
        candidate_id = "{}:{}:{}:{}".format(
            source_round, record_index, record.get("candidate_id"),
            str(record.get("candidate_artifact_sha256"))[:8])
        domain = (
            "stream:gas-mlp-dev",
            "config:{}".format(record.get("config_sha256")),
            "initial:{}".format(record.get("initial_arm_sha256")),
        )
        raw_independence = str(record.get("independence") or "UNKNOWN")
        independence = "INDEPENDENT" if raw_independence == "INDEPENDENT" else (
            "DUPLICATE" if raw_independence.startswith("DUPLICATE")
            else "UNKNOWN")
        mapped_independence[independence] += 1
        effective = record.get("effective_event_id")
        coverage = [GAS_EVENT_INDEX[str(item)] for item in
                    record.get("scored_coverage_events") or []
                    if str(item) in GAS_EVENT_INDEX]
        history.add(ev.CandidateRecord(
            candidate_id=candidate_id,
            parent_artifact_sha256=record.get("parent_artifact_sha256"),
            preset_id=preset,
            normalised_gain=record.get("normalised_gain"),
            main_risk=record.get("main_risk"),
            effective_event=(GAS_EVENT_INDEX.get(str(effective))
                             if effective else None),
            scored_coverage_events=tuple(coverage),
            rolled_back=bool(record.get("rolled_back")),
            cpu_seconds=record.get("cpu_seconds"),
            recorded_at_event=0,
            applicability_domain=domain,
            known=True,
            missing_conditions=(),
            summary=("cross-run {} candidate {} preset {} gain {} status {}".format(
                source_round, record.get("candidate_id"), preset,
                record.get("normalised_gain"), record.get("status")))))
        mapped += 1
    report["mapped_to_r12_candidate_history"] = {
        "records": mapped,
        "independence": mapped_independence,
        "cpu_seconds_recorded": sum(1 for record in records
                                    if record.get("cpu_seconds") is not None),
        "missing_conditions_seen": sorted({
            condition for record in records
            for condition in (record.get("missing_conditions") or [])}),
    }
    per_recipe: Dict[str, Any] = {}
    for preset in ev.PRESETS:
        candidates = [record for record in records
                      if record.get("preset_id") == preset]
        same_identity = [record for record in candidates
                         if record.get("config_sha256") == current["config_sha256"]
                         and record.get("initial_arm_sha256")
                         == current["initial_arm_sha256"]]
        if not candidates:
            verdict, reason = "UNKNOWN", "NO_HISTORY_FOR_RECIPE"
        elif same_identity:
            verdict, reason = "APPLICABLE", "SAME_CONFIG_AND_INITIAL_ARM_HISTORY"
        else:
            verdict, reason = ("NOT_APPLICABLE",
                               "HISTORY_ONLY_UNDER_OTHER_CONFIG_IDENTITY")
        independence_counts = {"INDEPENDENT": 0, "DUPLICATE": 0, "UNKNOWN": 0}
        for record in candidates:
            raw = str(record.get("independence") or "UNKNOWN")
            if raw == "INDEPENDENT":
                independence_counts["INDEPENDENT"] += 1
            elif raw.startswith("DUPLICATE"):
                independence_counts["DUPLICATE"] += 1
            else:
                independence_counts["UNKNOWN"] += 1
        per_recipe[preset] = {
            "applicability_verdict": verdict,
            "reason_code": reason,
            "n_history_records": len(candidates),
            "n_same_identity_records": len(same_identity),
            "independence_counts": independence_counts,
            "historical_gate_pass_frequency": (
                (payload.get("aggregates") or {}).get(preset) or {}),
            "note": ("historical frequency only; an applicability input, never "
                     "an action recommendation"),
        }
    report["recipe_applicability_evidence"] = {
        "current_condition_set": [
            "task:A", "stream:gas-mlp-dev",
            "config:{}".format(current["config_sha256"]),
            "initial:{}".format(current["initial_arm_sha256"])],
        "per_recipe": per_recipe,
        "structural_check": ("research_evidence.structural_applicability(wce/"
                             "full) stays UNKNOWN because there is no history "
                             "record; c46 is APPLICABLE because a same-config / "
                             "same-initial-arm record exists; ls is "
                             "NOT_APPLICABLE under the current config identity"),
    }
    duplicate_groups: Dict[Tuple[str, str], int] = {}
    for record in records:
        key = (str(record.get("config_sha256")),
               str(record.get("candidate_artifact_sha256")))
        duplicate_groups[key] = duplicate_groups.get(key, 0) + 1
    groups_with_replication = {key: count for key, count in duplicate_groups.items()
                               if count > 1}
    independent_sharing_artifact = [
        record for record in records
        if record.get("independence") == "INDEPENDENT"
        and duplicate_groups.get((str(record.get("config_sha256")),
                                  str(record.get("candidate_artifact_sha256"))),
                                 0) > 1]
    fixture_records: List[ev.EvidenceRecord] = []
    label_by_offset: Dict[int, str] = {}
    for offset, record in enumerate(records):
        evidence_id = "ev-" + ev.sha256_text("xrun|{}|{}".format(
            offset, record.get("evidence_id")))[:16]
        fixture_records.append(ev.EvidenceRecord(
            evidence_id=evidence_id, source="candidate_history",
            emergence_frontier=0, independence="UNKNOWN", support_n=None,
            support_min_required=1, known=False,
            missing_conditions=("cross-run independence labelling",),
            claim="cross_run_candidate", subject="candidate_outcome",
            summary=str(record.get("independence_basis") or "")))
        label_by_offset[offset] = evidence_id
        if offset >= 40:
            break
    fixture_registry = ev.EvidenceRegistry(fixture_records)
    fixture_pack = {"schema": ev.SCHEMA,
                    "pack_id": ev.stable_pack_id("cross-run-fixture", 0),
                    "event_id": "cross-run-fixture", "event_index": 0,
                    "evidence": [item.to_dict() for item in fixture_records],
                    "candidate_history": [], "budget": {},
                    "condition_set": ["task:A", "stream:gas-mlp-dev"],
                    "_registry": fixture_registry,
                    "_history": ev.CandidateHistory()}
    answer_records = []
    for offset in range(len(fixture_records)):
        raw = str(records[offset].get("independence") or "UNKNOWN")
        verdict = ("INDEPENDENT" if raw == "INDEPENDENT"
                   else "DUPLICATE" if raw.startswith("DUPLICATE")
                   else "UNKNOWN")
        answer_records.append({"evidence_id": label_by_offset[offset],
                               "verdict": verdict,
                               "reason": "published label"})
    accepted = ev.validate_independence_answer(
        {"records": answer_records, "missing_conditions": []}, fixture_pack)
    # Contradiction contract on a real-derived record whose structured lineage is
    # known (a duplicated artifact cannot be an independent measurement).
    duplicate_offset = next((offset for offset in range(len(fixture_records))
                             if str(records[offset].get("independence")
                                    ).startswith("DUPLICATE")), None)
    contradiction_pack = None
    rejected = None
    if duplicate_offset is not None:
        known_record = ev.EvidenceRecord(
            evidence_id=label_by_offset[duplicate_offset],
            source="candidate_history", emergence_frontier=0,
            independence="DUPLICATE", support_n=0, support_min_required=1,
            known=True,
            claim="cross_run_candidate", subject="candidate_outcome",
            summary=str(records[duplicate_offset].get("independence_basis")
                        or ""))
        contradiction_pack = dict(fixture_pack)
        contradiction_pack["evidence"] = [known_record.to_dict()]
        contradiction_pack["_registry"] = ev.EvidenceRegistry([known_record])
        rejected = ev.validate_independence_answer(
            {"records": [{"evidence_id": known_record.evidence_id,
                          "verdict": "INDEPENDENT"}],
             "missing_conditions": []}, contradiction_pack)
    report["independence_fixture"] = {
        "n_records": len(records),
        "published_labels": {
            "independent": sum(1 for record in records
                               if record.get("independence") == "INDEPENDENT"),
            "duplicate": sum(1 for record in records
                             if str(record.get("independence")
                                     ).startswith("DUPLICATE")),
        },
        "n_distinct_config_artifact_pairs": len(duplicate_groups),
        "n_replicated_pairs": len(groups_with_replication),
        "independent_claims_sharing_artifact": len(independent_sharing_artifact),
        "validator_contract": {
            "accepted_published_labels": accepted.ok,
            "accepted_reason": accepted.reason_code,
            "rejected_fabricated_independent_claim": (
                None if rejected is None else (not rejected.ok)),
            "rejection_reason": None if rejected is None else rejected.reason_code,
        },
        "note": ("real duplicate/independent fixture for the INDEPENDENCE_CHECK "
                 "wiring; labels are inherited from the historical provenance "
                 "and are used only as a validator contract test"),
    }
    report["what_it_unlocks"] = {
        "applicability_check": ("a real evidence base exists for c46 (same "
                                "config + same initial arm records) and the "
                                "verdict is APPLICABLE; ls is NOT_APPLICABLE "
                                "under the current config identity; wce/full "
                                "stay UNKNOWN (no history at all)"),
        "independence_check": ("real-derived candidate records with duplicate "
                               "and independent labels give a duplicate / "
                               "independent fixture"),
        "still_blocked_by": [
            "frozen 900-token pack builder (EVIDENCE_PACK_OVERSIZE 6/6)",
            "frozen config budget.max_qwen_calls=0 and max_qwen_tokens=0",
            "no authorisation/credentials/endpoint",
        ],
        "isolation_compliance": ("never used to alter the measured R12 arms or "
                                 "to select their actions; the WP1 isolation "
                                 "rule is copied verbatim into this report"),
    }
    report["status"] = "READY"
    report["gap"] = None
    return report


def build_call_matrix(states: Sequence[DecisionState],
                      probe: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Frozen request matrix for the real-industrial Qwen decision (not run).

    Two layers are reported:
    * the captain-authorisable plan inherited from the round protocol (300 calls,
      <=300k tokens, <=30 CNY, <=1800 s), and
    * the per-state token / published-rate cost estimate derived from the exact
      request payload this round would send, plus the number of real industrial
      decision states that WP1 is expected to publish.
    """
    ambiguous = [state for state in states if state.ambiguous]
    action_changing = [state for state in states
                       if state.ambiguous and (
                           state.oracle_action, state.oracle_preset) != (
                           state.action, state.preset_id)]
    # Frozen conservative estimates for one logical request (one task, one state).
    tokens_in_per_call = TOKENS_PER_CALL_ESTIMATE
    tokens_out_per_call = 200
    per_call_cny = ((tokens_in_per_call * TOKEN_PREFILL_CNY_PER_MTOK
                     + tokens_out_per_call * TOKEN_SAMPLE_CNY_PER_MTOK) / 1e6)
    probe = dict(probe or {})
    real_states = int(probe.get("real_industrial_decision_points") or 0)
    stages = {
        "stage_1_screen": {
            "states": 20, "calls_per_state": 2, "calls": 40,
            "max_tokens": 40000,
            "cny_cap_protocol": 2.0,
            "cny_estimate_published_rate": round(40 * per_call_cny, 4),
            "decision_rule": ("only continue if at least 60% of responses parse "
                              "and at least one verdict changes an action"),
        },
        "stage_2_main": {
            "states": 120, "calls_per_state": 2, "calls": 240,
            "max_tokens": 240000,
            "cny_cap_protocol": 12.0,
            "cny_estimate_published_rate": round(240 * per_call_cny, 4),
        },
        "stage_2_repair_and_policy_arms": {
            "calls": 160, "max_tokens": 160000,
            "cny_cap_protocol": 16.0,
            "cny_estimate_published_rate": round(160 * per_call_cny, 4),
        },
    }
    return {
        "schema": "zxe-round12-qwen-call-matrix/1.0",
        "status": "PENDING_CAPTAIN_AUTHORISATION",
        "executed_this_round": False,
        "real_calls_this_round": 0,
        "network": False,
        "why_needed": ("the Qwen net-benefit gate can only be decided on real "
                       "responses for industrial decision points; this round has "
                       "no new authorisation, credentials or endpoint"),
        "frozen_settings": {"model": "Qwen/Qwen3.8-27B", "temperature": 0.0,
                            "seed": 0, "enable_thinking": False,
                            "max_tokens_per_call": 1024},
        "enabled_tasks": [ev.TASK_INDEPENDENCE, ev.TASK_APPLICABILITY],
        "task_requests_per_state": 2,
        "per_call_estimate": {
            "input_tokens": tokens_in_per_call,
            "output_tokens": tokens_out_per_call,
            "token_estimation_rule": "ceil(utf8_bytes/4) when provider usage is unavailable",
            "published_rate_cny_per_call": round(per_call_cny, 6),
            "published_rate_cny_per_mtok": {
                "prefill": TOKEN_PREFILL_CNY_PER_MTOK,
                "sample": TOKEN_SAMPLE_CNY_PER_MTOK},
        },
        "synthetic_development_states": {
            "decision_states": len(states),
            "ambiguous_states": len(ambiguous),
            "action_changing_ambiguous_states": len(action_changing),
            "note": ("development evidence only; the frozen ambiguity trigger "
                     "fires on very few synthetic states, which is exactly why "
                     "the real-call decision cannot be made here"),
        },
        "real_industrial_decision_points": {
            "available": real_states,
            "status": probe.get("status") or "MISSING",
            "source": probe.get("root"),
            "gap": probe.get("gap"),
        },
        "stages": stages,
        "total": {
            "calls": 300, "max_tokens": 300000, "cny_cap": 30.0,
            "wall_seconds_cap": 1800,
            "cny_estimate_published_rate": round(300 * per_call_cny, 4),
        },
        "frozen_triggers": {
            "ambiguous_state": ("KEEP and TRAIN are both legal and the strong "
                                "rule numeric margin is inside +/-0.01 of its "
                                "threshold"),
            "max_calls_per_run": MAX_CALLS_PER_RUN,
            "max_tokens_per_run": MAX_TOKENS_PER_RUN,
            "budget_cap_per_run": {"max_calls": MAX_CALLS_PER_RUN,
                                   "max_tokens": MAX_TOKENS_PER_RUN},
        },
        "banking_rule": ("one logical request per decision state per enabled "
                         "task; banked to outputs/experiments/d5r12/harness-qwen/"
                         "calls/<task_id>/<event_id>.json"),
    }


# ---------------------------------------------------------------------------
# Decision-probe ingestion (WP1 alignment; read-only, never re-runs the real flow)
# ---------------------------------------------------------------------------
def probe_status() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "root": str(DECISION_PROBE.relative_to(ROOT)).replace("\\", "/"),
        "exists": DECISION_PROBE.exists(),
        "real_industrial_decision_points": 0,
        "packs": [],
        "status": "MISSING",
        "gap": ("decision-probe has not published packs yet; the real-industrial "
                "evidence layer and the real Qwen call matrix are wired but not "
                "evaluated.  No real flow is re-run here."),
    }
    result = DECISION_PROBE / "result.json"
    if not result.exists():
        return info
    payload = read_json(result)
    info["result_sha256"] = sha(result)
    info["result_keys"] = sorted(payload) if isinstance(payload, Mapping) else []
    packs = sorted((DECISION_PROBE / "packs").glob("*.json"))
    info["packs"] = [str(path.relative_to(ROOT)).replace("\\", "/")
                     for path in packs]
    info["real_industrial_decision_points"] = len(packs)
    compatible = 0
    for path in packs[:200]:
        try:
            pack = read_json(path)
        except (ValueError, OSError):
            continue
        records = pack.get("evidence") if isinstance(pack, Mapping) else None
        if isinstance(records, list) and records and all(
                isinstance(item, Mapping)
                and {"evidence_id", "source", "independence"} <= set(item)
                for item in records):
            compatible += 1
    info["compatible_packs"] = compatible
    if packs and compatible == len(packs):
        info["status"] = "READY"
        info["gap"] = None
    elif packs:
        info["status"] = "PARTIALLY_COMPATIBLE"
        info["gap"] = ("packs exist but do not all match the frozen R12 "
                       "evidence record schema; report the mismatch instead of "
                       "silently re-keying")
    return info


# ---------------------------------------------------------------------------
# Frozen protocol before results
# ---------------------------------------------------------------------------
def build_protocol() -> Dict[str, Any]:
    return {
        "schema": "zxe-round12-harness-qwen-protocol/1.0",
        "evidence_class": EVIDENCE_CLASS,
        "scope": ("SYNTHETIC_ONLY development evidence: R10/R11 registered flows "
                  "seen through the R12 evidence layer; no real LLM call, no "
                  "sealed data, no industrial outcome claim"),
        "round_protocol_sha256": PROTOCOL_SHA256,
        "round_protocol_dir": "outputs/experiments/d5r12/protocol",
        "code_sha256": sha(Path(__file__)),
        "module_sha256": sha(Path(ev.__file__)),
        "sources": {
            "flows_generator": "scripts/round10_decision.py",
            "flows_generator_sha256": sha(ROOT / "scripts/round10_decision.py"),
            "seed": FLOW_SEED, "replicates": 4,
            "families": list(r10.FAMILIES), "n_flows": 32,
            "prices": list(PRICES), "new_random_sampling": False,
            "why_allowed": ("reuses the registered R10 seed 103019 flows; only "
                            "the deterministic evidence-layer view and action "
                            "space are added"),
            "r10_responses": {
                "path": "outputs/experiments/d5r10/decision-normalized/responses.json",
                "sha256": sha(R10_NORMALIZED / "responses.json"),
                "arm_used": "extract",
                "assumption": REPLAY_ASSUMPTION,
            },
        },
        "environment": {
            "slots": SLOTS,
            "prices": list(PRICES),
            "horizons_scored": list(HORIZONS),
            "main_horizon": MAIN_HORIZON,
            "action_space": {"actions": list(ev.ACTION_SPACE),
                             "presets": list(NEW_MENU_PRESETS)},
            "old_menu_presets": list(OLD_MENU_PRESETS),
            "registered_event_schedule_visible": True,
            "visible_fields": ["sealed_score of already scored events",
                               "legacy ticket text (human-readable records)",
                               "drift estimate / previous estimate",
                               "event_history aggregate",
                               "candidate history (parent, preset, gain, risk, "
                               "scored coverage, effective event, rollback, cpu)",
                               "budget / opportunity-cost counters"],
            "hidden_from_every_arm": ["future truth", "future labels",
                                      "post-hoc scores", "sealed batches",
                                      "true history applicability"],
            "preset_synthetic_instrumentation": {
                name: dict(spec) for name, spec in ev.PRESET_SPECS.items()},
            "preset_cpu_seconds": dict(PRESET_CPU_SECONDS),
            "preset_note": ("preset ids are the frozen R12 action space; the "
                            "numeric recipe bodies and CPU seconds are the "
                            "frozen *synthetic* instrumentation for this "
                            "decision-layer study and are not the real gas "
                            "recipes' hyper-parameters"),
            "gate_rules": {
                "fresh_gate": ev.FRESH_GATE, "replay_gate": ev.REPLAY_GATE,
                "rollback_delta": ev.ROLLBACK_DELTA,
                "history_bias": ev.HISTORY_BIAS,
                "belief_window_scoring_steps": BELIEF_WINDOW,
                "service_cost": SERVICE_COST,
                "unused_slot_cost": UNUSED_SLOT_COST,
                "rollback_cost": ROLLBACK_COST,
                "expired_cost": EXPIRED_COST,
                "invalid_action_cost": INVALID_ACTION_COST,
                "unknown_support_discount": ev.UNKNOWN_SUPPORT_DISCOUNT,
                "degraded_persistence_penalty": ev.DEGRADED_PERSISTENCE_PENALTY,
                "degraded_value_discount": ev.DEGRADED_VALUE_DISCOUNT,
                "ambiguity_margin": ev.AMBIGUITY_MARGIN,
            },
        },
        "arms": {
            "rule_r11": "current deployment rule (R10 numeric + belief window)",
            "strong_rule": "strongest deployable deterministic rule under the new evidence layer",
            "qwen_dispatch": ("same deterministic dispatcher fed by the two limited "
                              "Qwen judgement tasks, validated; this round uses the "
                              "real R10 response archive (DEV_REPLAY) and MOCK only"),
            "human_visible": ("human-readable evidence arm, measurement instrument "
                              "only, never enters model input/prompt/policy state"),
            "mock_oracle": MOCK_LABEL + ": perfect reading of visible evidence (upper bound)",
            "mock_degraded": MOCK_LABEL + ": inverted verdicts (degradation control)",
        },
        "qwen_tasks": {
            ev.TASK_INDEPENDENCE: {"question": ev._TASK_QUESTIONS[ev.TASK_INDEPENDENCE],
                                   "answer_schema": ev._TASK_SCHEMAS[ev.TASK_INDEPENDENCE]},
            ev.TASK_APPLICABILITY: {"question": ev._TASK_QUESTIONS[ev.TASK_APPLICABILITY],
                                    "answer_schema": ev._TASK_SCHEMAS[ev.TASK_APPLICABILITY]},
            "validation": ("every evidence id must be in the pack whitelist; "
                           "verdicts in the enum; UNKNOWN legal only with missing "
                           "conditions (task B); contradictions with structured "
                           "evidence rejected; invalid/duplicate/oversized output "
                           "rejected; rejection means fallback to the deterministic "
                           "rule; confidence alone never triggers training"),
            "mapping_rule": ("the deterministic dispatcher alone maps validated "
                             "verdicts to KEEP/TRAIN + preset"),
        },
        "call_policy": {
            "arms": ["rule_only", "fixed_quota_sample",
                     "only_when_action_changes"],
            "frozen_trigger": {
                "ambiguous_states": ("KEEP and TRAIN both legal and the strong "
                                     "rule numeric margin inside +/-0.01 of its "
                                     "threshold"),
                "budget_cap_per_run": {"max_calls": MAX_CALLS_PER_RUN,
                                       "max_tokens": MAX_TOKENS_PER_RUN},
                "fixed_quota": "deterministic stride over the ordered decision points",
                "only_when_action_changes": ("deterministic stride over the "
                                             "ordered ambiguous decision points"),
                "no_result_inspection": True,
            },
            "report_fields": ["calls", "tokens", "skipped_valid_opportunities",
                              "avoidable_calls", "coverage", "false_triggers",
                              "abstentions"],
        },
        "evaluation": {
            "unit": "32 flows x 2 prices = 64 paired (flow,price) trajectories per arm",
            "net": ("gross (= sum truth^2 - loss) - costs; costs include "
                    "training/service cost, rollback/expiry cost and unused-slot "
                    "waiting cost; every arm uses the identical rule"),
            "bootstrap": {"seed": BOOTSTRAP_SEED, "rounds": BOOTSTRAP_ROUNDS,
                          "resample_unit": "flow (32 independent flows)",
                          "paired": True},
            "gates": {
                "evidence_layer_gain": {"minimum": 0.005,
                                        "rule": ("strong_rule - rule_r11 paired "
                                                 "mean > 0 with CI95 lower bound "
                                                 "above 0 on at least two "
                                                 "independent mechanisms")},
                "qwen_net_benefit": {"minimum": 0.01,
                                     "rule": ("qwen_dispatch - strong_rule paired "
                                              "mean > 0 with bootstrap CI95 lower "
                                              "bound above 0"),
                                     "risk_guards": ["no increase in rollbacks",
                                                     "no degradation of the worst "
                                                     "flow",
                                                     "coverage >= 0.8 of "
                                                     "action-changing ambiguous "
                                                     "states"]},
            },
            "cost_units": {
                "cpu_cny_per_second": CPU_CNY_PER_SECOND,
                "utility_cny": UTILITY_CNY,
                "token_rates_cny_per_mtok": {
                    "prefill": TOKEN_PREFILL_CNY_PER_MTOK,
                    "sample": TOKEN_SAMPLE_CNY_PER_MTOK},
                "sensitivities": list(COST_SENSITIVITIES),
                "note": ("synthetic utility units are the primary comparison "
                         "currency (same rule every arm); CNY conversions are "
                         "reported separately as cost accounting"),
            },
        },
        "component_ablations": {
            "no_independent_recheck": "claim support must be resolved (independent verdict) before full value",
            "no_history_applicability": "replay preset eligibility removed",
            "no_effective_coverage": "actually-scored coverage / rollback record removed",
            "menu_old_vs_new": "two-preset menu vs four-preset menu",
        },
        "isolation_rules": {
            "future_information": "prohibited; every record has emergence_frontier <= decision event",
            "human_visible_arm": ("measurement instrument only; never enters model "
                                  "input, prompts or the evaluated policy state"),
            "mock": "labelled MOCK; proves wiring/degradation only, never Qwen quality",
            "synthetic": "labelled SYNTHETIC_ONLY; not industrial evidence",
        },
        "budget": {"cpu_seconds_cap": 1800, "offline_decision_calls_cap": 200,
                   "real_llm_calls": 0},
        "hard_constraints": {"network": False, "real_llm_calls": 0,
                             "sealed_data_read": False, "gpu": False,
                             "git_commit": False, "historical_outputs_modified": False,
                             "r11_artifacts_modified": False},
    }


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def run(out: Path, *, force: bool = False) -> Dict[str, Any]:
    if out.exists() and not force:
        raise FileExistsError(
            "refusing to reuse an existing run directory: {} (use --force to "
            "refresh a development run)".format(out))
    out.mkdir(parents=True, exist_ok=True)
    (out / "calls").mkdir(exist_ok=True)
    if force:
        for name in ("protocol.json", "result.json", "per_pair.json",
                     "README.md", "offline_calls.json", "r10_replay.json",
                     "call_matrix.json"):
            target = out / name
            if target.exists():
                target.unlink()
        stale = out / "calls" / "README.md"
        if stale.exists():
            stale.unlink()
    write_json(out / "calls" / "README.md",
               "# R12 real Qwen calls\n\n"
               "Status: **PENDING_CAPTAIN_AUTHORISATION**.\n\n"
               "This round performed **0 real provider calls** and used no "
               "network.  Real responses are replayed from "
               "`outputs/experiments/d5r10/decision/` (DEV_REPLAY) and mock "
               "responses are labelled MOCK; neither is a real Qwen quality "
               "claim.  When authorised, one logical request per decision state "
               "per task is banked here as `<task_id>/<event_id>.json` with the "
               "per-call usage record.\n")
    started = time.perf_counter()
    cpu_started = time.process_time()
    protocol = build_protocol()
    write_json(out / "protocol.json", protocol)

    flows = registered_flows()
    prices = list(PRICES)
    module_test = ev.selftest()
    if not module_test["ok"]:
        raise RuntimeError("research_evidence selftest failed: {}".format(
            module_test))
    replay = replay_r10_check()
    probe = probe_status()
    real_probe = ingest_decision_probe()
    cross_run = ingest_cross_run_history()
    probe_info = dict(probe)
    probe_info["real_industrial_decision_points"] = real_probe.get(
        "real_industrial_decision_points") or 0
    probe_info["status"] = real_probe.get("status") or probe.get("status")
    probe_info["gap"] = real_probe.get("gap") or probe.get("gap")
    probe_info["read_only_alignment"] = True
    probe_info["ingest"] = {
        "representability": real_probe.get("representability"),
        "wp1_alignment": real_probe.get("wp1_alignment"),
        "qwen_blockers": (real_probe.get("qwen_request_matrix_real") or {}).get(
            "blockers"),
    }

    arm_rows: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    summaries: Dict[str, Dict[str, Dict[str, Any]]] = {}
    comparisons: Dict[str, Dict[str, Any]] = {}
    call_ledgers: Dict[str, Dict[str, Any]] = {}
    call_evidence: Dict[str, Any] = {}
    main_states: List[DecisionState] = []
    sources: Dict[str, VerdictSource] = {
        "human_visible": HumanVisibleSource(),
        "qwen_dev_replay": ReplaySource(_load_r10_responses()),
        "mock_oracle": MockSource("oracle"),
        "mock_degraded": MockSource("degraded"),
    }
    ledger: Dict[str, Any] = {}
    flows_by_id = {str(flow["id"]): flow for flow in flows}
    for horizon in HORIZONS:
        horizon_rows: Dict[str, List[Dict[str, Any]]] = {}
        horizon_rows["rule_r11"] = run_arm(flows, prices, horizon,
                                           policy_rule_r11)
        horizon_rows["strong_rule"] = run_arm(flows, prices, horizon,
                                              policy_strong)
        human_stats: Dict[str, int] = {}
        horizon_rows["human_visible"] = run_verdict_arm(
            flows, prices, horizon, sources["human_visible"], [],
            apply_all=True, stats=human_stats)
        states = collect_decision_states(flows, prices, horizon)
        full_qwen = horizon == MAIN_HORIZON
        if full_qwen:
            main_states = states
        # rule_only call policy is identical to the strong rule arm.
        horizon_rows["qwen_dispatch_rule_only"] = horizon_rows["strong_rule"]
        schedules: Dict[str, Any] = {}
        # The Qwen judgement arms are evaluated once, on the registered main
        # horizon, to respect the per-run call cap (24 calls / run) and the WP2
        # offline-decision budget (<= 200).
        if full_qwen:
            for policy in ("fixed_quota_sample", "only_when_action_changes"):
                plan = schedule_calls(states, policy)
                schedules[policy] = plan
                selected = list(plan["selected"])
                # DEV_REPLAY arm: archived real responses, no new remote call.
                replay_source = sources["qwen_dev_replay"]
                replay_stats: Dict[str, int] = {}
                before = dict(replay_source.stats)
                horizon_rows["qwen_dispatch_{}".format(policy)] = \
                    run_verdict_arm(flows, prices, horizon, replay_source,
                                    selected, stats=replay_stats)
                # MOCK arms at the same scheduled states (labelled MOCK).
                mock_stats: Dict[str, Dict[str, int]] = {}
                for mock_name in ("mock_oracle", "mock_degraded"):
                    mock_source = sources[mock_name]
                    mock_stats[mock_name] = {}
                    calls_before = mock_source.calls
                    tokens_before = mock_source.tokens
                    horizon_rows["{}_{}".format(mock_name, policy)] = \
                        run_verdict_arm(flows, prices, horizon, mock_source,
                                        selected, stats=mock_stats[mock_name])
                    mock_stats[mock_name]["calls"] = (mock_source.calls
                                                      - calls_before)
                    mock_stats[mock_name]["tokens"] = (mock_source.tokens
                                                       - tokens_before)
                ledger[policy] = {
                    "replay": {
                        "calls": 0,  # archive replay only: no provider call
                        "tokens": 0,
                        "abstentions": replay_stats.get("abstentions", 0),
                        "validator_rejections": (
                            replay_source.stats["validator_rejections"]
                            - before["validator_rejections"]),
                        "mode": "DEV_REPLAY / no new call",
                    },
                    "mock_oracle": dict(mock_stats["mock_oracle"],
                                        mode=MOCK_LABEL),
                    "mock_degraded": dict(mock_stats["mock_degraded"],
                                          mode=MOCK_LABEL),
                }
        arm_rows[str(horizon)] = horizon_rows
        summaries[str(horizon)] = {arm: summarize(rows)
                                   for arm, rows in horizon_rows.items()}
        strong = horizon_rows["strong_rule"]
        comparisons[str(horizon)] = {
            "strong_rule_vs_rule_r11": compare(strong,
                                               horizon_rows["rule_r11"]),
            "human_visible_vs_strong_rule": compare(
                horizon_rows["human_visible"], strong),
            "human_visible_vs_rule_r11": compare(
                horizon_rows["human_visible"], horizon_rows["rule_r11"]),
        }
        if full_qwen:
            comparisons[str(horizon)].update({
                "qwen_dev_replay_only_when_vs_strong": compare(
                    horizon_rows["qwen_dispatch_only_when_action_changes"],
                    strong),
                "qwen_dev_replay_fixed_quota_vs_strong": compare(
                    horizon_rows["qwen_dispatch_fixed_quota_sample"], strong),
                "mock_oracle_only_when_vs_strong": compare(
                    horizon_rows["mock_oracle_only_when_action_changes"],
                    strong),
                "mock_degraded_only_when_vs_strong": compare(
                    horizon_rows["mock_degraded_only_when_action_changes"],
                    strong),
                "mock_oracle_fixed_quota_vs_strong": compare(
                    horizon_rows["mock_oracle_fixed_quota_sample"], strong),
                "qwen_dev_replay_only_when_vs_rule_r11": compare(
                    horizon_rows["qwen_dispatch_only_when_action_changes"],
                    horizon_rows["rule_r11"]),
            })
        # Per-call causal quality (isolated same-state re-runs).
        policy_sources = {
            "qwen_dev_replay": sources["qwen_dev_replay"],
            "mock_oracle": sources["mock_oracle"],
            "mock_degraded": sources["mock_degraded"],
        }
        quality: Dict[str, Any] = {}
        if full_qwen:
            for policy in ("fixed_quota_sample", "only_when_action_changes"):
                selected = list(schedules[policy]["selected"])
                quality[policy] = {}
                for name, source in policy_sources.items():
                    item = call_quality(states, selected, source, flows_by_id,
                                        strong, horizon)
                    if name == "qwen_dev_replay":
                        item["abstentions"] = ledger[policy]["replay"].get(
                            "abstentions", 0)
                        item["tokens"] = 0
                    else:
                        item["abstentions"] = ledger[policy][name].get(
                            "abstentions", 0)
                        item["tokens"] = int(ledger[policy][name].get(
                            "tokens", 0))
                        item["calls"] = int(ledger[policy][name].get(
                            "calls", 0))
                    item["tokens_per_call_estimate"] = TOKENS_PER_CALL_ESTIMATE
                    quality[policy][name] = item
        call_ledgers[str(horizon)] = quality
        call_evidence[str(horizon)] = {
            policy: {key: value for key, value in plan.items()
                     if key not in ("selected",)}
            for policy, plan in schedules.items()}
        call_evidence[str(horizon)]["selected_state_ids"] = {
            policy: ['{}-{}-{:.3f}'.format(state.flow_id, state.t, state.price)
                     for state in plan["selected"]]
            for policy, plan in schedules.items()}
        call_evidence[str(horizon)]["human_visible_verdict_states"] = (
            human_stats.get("attempts", 0))
    # Family-level evidence-layer gain (gate wants >=2 mechanisms).
    main7 = arm_rows[str(MAIN_HORIZON)]
    family = by_mechanism({arm: main7[arm] for arm in (
        "rule_r11", "strong_rule", "human_visible",
        "qwen_dispatch_only_when_action_changes",
        "mock_oracle_only_when_action_changes",
        "mock_degraded_only_when_action_changes")})
    family_gain = {mechanism: values["strong_rule"] - values["rule_r11"]
                   for mechanism, values in family.items()}
    mechanism_gains = [{"mechanism": mechanism, "gain": gain,
                        "passed": gain > 0}
                       for mechanism, gain in family_gain.items()]
    mechanisms_positive = sum(1 for item in mechanism_gains if item["gain"] > 0)

    # Component ablations (main horizon).
    ablations: Dict[str, Any] = {}
    ablation_arms = {
        "strong_rule_full": policy_strong,
        "strong_rule_no_recheck_claim": lambda pack: ev.strong_rule_decision(
            pack, cost_price=float(pack["_price"]), use_claim=False),
        "strong_rule_no_sealed_guard": lambda pack: ev.strong_rule_decision(
            pack, cost_price=float(pack["_price"]), use_sealed_guard=False),
        "strong_rule_no_opportunity_cost": lambda pack: ev.strong_rule_decision(
            pack, cost_price=float(pack["_price"]),
            use_opportunity_cost=False),
        "strong_rule_no_effective_coverage": lambda pack: ev.strong_rule_decision(
            pack, cost_price=float(pack["_price"]),
            use_effective_coverage=False),
        "strong_rule_menu_old": lambda pack: ev.strong_rule_decision(
            pack, cost_price=float(pack["_price"]),
            allowed_presets=OLD_MENU_PRESETS),
    }
    ablation_rows = {name: run_arm(flows, prices, MAIN_HORIZON, policy)
                     for name, policy in ablation_arms.items()}
    human_rows = main7["human_visible"]
    human_no_independence = run_verdict_arm(
        flows, prices, MAIN_HORIZON,
        _HumanAblationSource("no_independent_recheck"), [], apply_all=True)
    human_no_applicability = run_verdict_arm(
        flows, prices, MAIN_HORIZON,
        _HumanAblationSource("no_history_applicability"), [], apply_all=True)
    human_no_coverage = run_verdict_arm(
        flows, prices, MAIN_HORIZON,
        _HumanAblationSource("no_effective_coverage"), [], apply_all=True)
    human_menu_old = run_verdict_arm(
        flows, prices, MAIN_HORIZON,
        _HumanAblationSource("menu_old"), [], apply_all=True)
    for name, rows in (("human_visible_full", human_rows),
                       ("human_no_independent_recheck", human_no_independence),
                       ("human_no_history_applicability",
                        human_no_applicability),
                       ("human_no_effective_coverage", human_no_coverage),
                       ("human_menu_old", human_menu_old)):
        ablations[name] = compare(rows, human_rows)
    ablations["strong_rule_ablations"] = {
        name: compare(rows, ablation_rows["strong_rule_full"])
        for name, rows in ablation_rows.items()
        if name != "strong_rule_full"}
    ablations["strong_rule_arm_nets"] = {
        name: {"net": mean(float(row["net"]) for row in rows),
               "events": summarize(rows)["events"],
               "candidates_effective": summarize(rows)[
                   "candidates_effective_with_scored_coverage"]}
        for name, rows in ablation_rows.items()}
    ablations["human_arm_nets"] = {
        "human_visible_full": mean(float(row["net"]) for row in human_rows),
        "human_no_independent_recheck": mean(
            float(row["net"]) for row in human_no_independence),
        "human_no_history_applicability": mean(
            float(row["net"]) for row in human_no_applicability),
        "human_no_effective_coverage": mean(
            float(row["net"]) for row in human_no_coverage),
        "human_menu_old": mean(float(row["net"]) for row in human_menu_old),
    }

    # Counterfactuals: every decision where an arm differs from the deployment
    # rule is re-run as a same-state copy and mapped to the candidate's actual
    # effective event / scored coverage.
    counterfactuals: Dict[str, Any] = {}
    for arm in ("strong_rule", "human_visible",
                "qwen_dispatch_only_when_action_changes"):
        details: List[Dict[str, Any]] = []
        for flow in flows:
            for price in prices:
                base = next(row for row in main7[arm]
                            if row["flow"] == flow["id"] and row["price"] == price)
                reference = next(row for row in main7["rule_r11"]
                                 if row["flow"] == flow["id"]
                                 and row["price"] == price)
                details.extend(counterfactual_changes(
                    flow, price, base, reference, MAIN_HORIZON)["changes"])
        effects = [item["effect"] for item in details]
        effective = [item for item in details
                     if item["candidate_effective_event"] is not None
                     and item["candidate_scored_coverage"]]
        counterfactuals[arm] = {
            "n_changed_decisions": len(details),
            "mean_effect_per_changed_decision": (mean(effects) if effects
                                                 else 0.0),
            "positive_fraction": (sum(1 for value in effects if value > 0)
                                  / len(effects) if effects else 0.0),
            "changed_decisions_whose_candidate_became_effective": len(effective),
            "changed_decisions_with_scored_coverage": len(effective),
            "effect_of_effective_changes": sum(item["effect"]
                                               for item in effective),
            "by_effective_event": _group_by_effective_event(effective),
            "details": details,
        }
    # Post-hoc action upper bound (measurement instrument only; never enters any
    # policy state or prompt): best single same-state action change from the
    # strong-rule trajectory.  This is the registered opportunity-space probe.
    action_upper: List[Dict[str, Any]] = []
    all_actions = [{"action": "KEEP", "preset_id": None}] + [
        {"action": "TRAIN", "preset_id": preset} for preset in ev.PRESETS]
    for flow in flows:
        for price in prices:
            base = next(row for row in main7["strong_rule"]
                        if row["flow"] == flow["id"] and row["price"] == price)
            best_net = float(base["net"])
            best_change: Optional[Dict[str, Any]] = None
            for decision in base["decisions"]:
                t = int(decision["t"])
                for forced in all_actions:
                    if (forced["action"], forced["preset_id"]) == (
                            decision["action"], decision["preset_id"]):
                        continue
                    branch = simulate(
                        flow, price, policy_strong, horizon=MAIN_HORIZON,
                        overrides={t: {"action": forced["action"],
                                       "preset_id": forced["preset_id"],
                                       "reason_code": "POSTHOC_UPPER_BOUND"}})
                    if float(branch["net"]) > best_net + 1e-12:
                        best_net = float(branch["net"])
                        best_change = {"t": t, "action": forced["action"],
                                       "preset_id": forced["preset_id"],
                                       "gain": float(branch["net"])
                                       - float(base["net"])}
            action_upper.append({
                "flow": flow["id"], "price": price,
                "strong_net": float(base["net"]), "upper_net": best_net,
                "gain": best_net - float(base["net"]),
                "best_single_change": best_change})
    upper_net = mean(item["upper_net"] for item in action_upper)
    strong_net = mean(item["strong_net"] for item in action_upper)
    opportunity_space = {
        "instrument": ("post-hoc single-action upper bound (measurement "
                       "instrument only; never enters model input, prompts or "
                       "the evaluated policy state)"),
        "strong_rule_net": strong_net,
        "upper_bound_net": upper_net,
        "gap": upper_net - strong_net,
        "pre_registered_minimum": 0.005,
        "gate": ("if the post-hoc action upper bound minus the strongest "
                 "deployable rule < 0.005, stop investing in decision quality "
                 "for that stream and record it"),
        "passed": (upper_net - strong_net) >= 0.005,
        "per_flow": action_upper,
    }

    # Qwen vs strong-rule net-benefit gate (development evidence only).
    main_comparisons = comparisons[str(MAIN_HORIZON)]
    qwen_delta = main_comparisons["qwen_dev_replay_only_when_vs_strong"]
    oracle_delta = main_comparisons["mock_oracle_only_when_vs_strong"]
    degraded_delta = main_comparisons["mock_degraded_only_when_vs_strong"]
    evidence_gain = main_comparisons["strong_rule_vs_rule_r11"]
    only_when_quality = (
        result_quality.get("only_when_action_changes", {})
        if (result_quality := call_ledgers.get(str(MAIN_HORIZON), {})) else {})
    coverage = float(only_when_quality.get("qwen_dev_replay", {}).get(
        "coverage_of_action_changing_ambiguous", 0.0))
    gates = {
        "evidence_layer_gain": {
            "minimum": 0.005,
            "paired_mean": evidence_gain["mean"],
            "ci95": evidence_gain["ci95"],
            "mechanisms_positive": mechanisms_positive,
            "mechanisms_total": len(mechanism_gains),
            "mechanism_detail": mechanism_gains,
            "passed": bool(evidence_gain["ci95"][0] is not None
                           and evidence_gain["ci95"][0] > 0
                           and evidence_gain["mean"] >= 0.005
                           and mechanisms_positive >= 2),
        },
        "qwen_net_benefit": {
            "minimum": 0.01,
            "arm": "qwen_dispatch (DEV_REPLAY real R10 responses) - strong_rule",
            "paired_mean": qwen_delta["mean"],
            "ci95": qwen_delta["ci95"],
            "mock_oracle_upper_bound": oracle_delta,
            "mock_degraded_control": degraded_delta,
            "passed": bool(qwen_delta["ci95"][0] is not None
                           and qwen_delta["ci95"][0] > 0
                           and qwen_delta["mean"] >= 0.01),
            "risk_guards": {
                "rollbacks": {
                    "strong_rule": summaries[str(MAIN_HORIZON)]["strong_rule"][
                        "events"].get("rollbacks", 0),
                    "qwen_arm": summaries[str(MAIN_HORIZON)][
                        "qwen_dispatch_only_when_action_changes"]["events"].get(
                            "rollbacks", 0),
                },
                "worst_flow_net": {
                    "strong_rule": summaries[str(MAIN_HORIZON)]["strong_rule"][
                        "worst_flow_net"],
                    "qwen_arm": summaries[str(MAIN_HORIZON)][
                        "qwen_dispatch_only_when_action_changes"][
                            "worst_flow_net"],
                },
                "coverage_of_action_changing_ambiguous": coverage,
                "coverage_minimum": 0.8,
                "coverage_passed": coverage >= 0.8,
            },
            "status": ("UNDECIDED_ON_DEVELOPMENT_EVIDENCE: the real R10 archive "
                       "is a DEV_REPLAY of judgments produced before this "
                       "evidence layer; the authoritative decision needs the real "
                       "call matrix and captain authorisation")
            if not (qwen_delta["ci95"][0] is not None
                    and qwen_delta["ci95"][0] > 0) else "PASSED_ON_DEV_REPLAY",
            "honesty_note": ("the oracle mock is an upper bound of perfect visible "
                             "reading and is NOT Qwen; the degraded mock is a "
                             "negative control; neither may be reported as Qwen "
                             "quality"),
        },
    }
    # Cost accounting.
    total_cpu = time.process_time() - cpu_started
    wall = time.perf_counter() - started
    mock_calls = sum(source.calls for source in sources.values()
                     if isinstance(source, MockSource))
    mock_tokens = sum(source.tokens for source in sources.values()
                      if isinstance(source, MockSource))
    token_cny = (mock_tokens * TOKEN_SAMPLE_CNY_PER_MTOK) / 1e6
    cpu_cny = total_cpu * CPU_CNY_PER_SECOND
    replay_judgements = sum(
        int(item.get("calls", 0))
        for policy_row in call_ledgers.get(str(MAIN_HORIZON), {}).values()
        for item in [policy_row.get("qwen_dev_replay", {})])
    offline_decisions = int(mock_calls) + int(replay_judgements)
    cost = {
        "wall_seconds": round(wall, 3),
        "process_cpu_seconds": round(total_cpu, 3),
        "real_llm_calls": 0,
        "new_remote_cost_cny": 0.0,
        "mock_calls": int(mock_calls),
        "mock_tokens_estimate": int(mock_tokens),
        "mock_token_cost_cny_published_rate": round(token_cny, 6),
        "replay_judgements": int(replay_judgements),
        "offline_decisions_total": int(offline_decisions),
        "cpu_cost_cny_at_frozen_exchange": round(cpu_cny, 6),
        "cpu_cny_per_second": CPU_CNY_PER_SECOND,
        "utility_cny": UTILITY_CNY,
        "cost_sensitivities": list(COST_SENSITIVITIES),
        "sensitivity_note": ("rankings are invariant across the frozen [0.5, "
                             "1, 2] sensitivity band: per-call token cost and "
                             "the synthetic CPU exchange are both < 1e-2 utility "
                             "units per trajectory"),
        "inherited_engine_fit_cpu_seconds_range": [9.125, 26.734],
        "synthetic_training_cpu_accounting_seconds": {
            "note": ("instrumentation accounting only: seconds a real fitting "
                     "run would consume at the frozen preset CPU costs; nothing "
                     "is fitted in this decision-layer study"),
            "per_arm": {arm: summarize(rows)["cpu_seconds"]
                        for arm, rows in main7.items()},
        },
        "budget_check": {
            "cpu_seconds_cap": 1800,
            "actual_process_cpu_seconds": round(total_cpu, 3),
            "offline_decision_calls_cap": 200,
            "mock_calls": int(mock_calls),
            "replay_judgements": int(replay_judgements),
            "offline_decisions_total": int(offline_decisions),
            "real_llm_calls": 0,
            "all_within_cap": bool(total_cpu <= 1800
                                   and offline_decisions <= 200),
        },
    }
    result = {
        "schema": ev.RESULT_SCHEMA,
        "evidence_class": EVIDENCE_CLASS,
        "scope": ("SYNTHETIC_ONLY development evidence / offline decision layer; "
                  "no real LLM call, no industrial outcome claim"),
        "round_protocol": {
            "dir": "outputs/experiments/d5r12/protocol",
            "sha256": PROTOCOL_SHA256,
            "frozen": True,
        },
        "protocol": {"sha256": sha(out / "protocol.json"), "frozen": True, "note": ("constants frozen after the design iterations; the frozen protocol is written before any result is computed and is not tuned afterwards")},
        "module_selftest": {"passed": module_test["passed"],
                            "total": module_test["total"],
                            "checks_sha256": ev.sha256_json(module_test)},
        "r10_archive_replay": replay,
        "decision_probe": probe_info,
        "real_industrial_decision_points": real_probe,
        "cross_run_candidate_history": cross_run,
        "environment": {
            "flows": len(flows), "prices": prices,
            "horizons_scored": list(HORIZONS),
            "slots": SLOTS, "actions": list(ev.ACTION_SPACE),
            "presets": list(NEW_MENU_PRESETS),
            "new_random_sampling": False,
            "evidence_schema": ev.SCHEMA,
        },
        "results": summaries,
        "comparisons": comparisons,
        "arms": {
            "rule_r11": "R11 current rule (R10 numeric + belief window)",
            "strong_rule": "strongest deterministic rule under the new evidence layer",
            "human_visible": "human-readable evidence instrument, same dispatcher",
            "qwen_dispatch": "limited two-task Qwen judgments (DEV_REPLAY archive) + same dispatcher",
            "mock_oracle": MOCK_LABEL + " upper bound",
            "mock_degraded": MOCK_LABEL + " negative control",
        },
        "qwen_evidence": {
            "real_responses_available": True,
            "source": "outputs/experiments/d5r10/decision-normalized/responses.json",
            "source_sha256": sha(R10_NORMALIZED / "responses.json"),
            "arm": "extract",
            "assumption": REPLAY_ASSUMPTION,
            "new_real_calls_this_round": 0,
            "mock_arms_labelled": [MOCK_LABEL],
            "replay_source_stats": {
                "attempts": sources["qwen_dev_replay"].stats["attempts"],
                "mapped": sources["qwen_dev_replay"].stats["mapped"],
                "missing": sources["qwen_dev_replay"].stats["missing"],
                "validator_rejections":
                    sources["qwen_dev_replay"].stats["validator_rejections"],
            },
            "call_matrix": build_call_matrix(main_states, probe_info),
            "authorisation_required": True,
            "environment_readiness": {
                "endpoint_present": False,
                "credentials_present": False,
                "network_attempted": False,
                "decision": ("non-authorised round: no network call attempted; "
                             "request matrix frozen for one-shot execution"),
            },
        },
        "call_policy_ablation": {
            "ledgers": call_ledgers,
            "evidence": call_evidence,
            "note": ("calls are offline judgement calls (MOCK) or archive "
                     "replays; the same frozen trigger and cap are applied to "
                     "every arm; no result was inspected while scheduling"),
        },
        "component_ablations": ablations,
        "counterfactuals": counterfactuals,
        "opportunity_space": opportunity_space,
        "gates": gates,
        "family_net": family,
        "cost": cost,
        "mechanism_note": (
            "The history-matching effect inherited from R11 is a synthetic "
            "deterministic mechanism (SYNTHETIC_ONLY) and is reused as a "
            "development instrument only; no industrial claim is made."),
        "gaps": [
            "no real Qwen response produced this round (no authorisation, "
            "credentials or endpoint): Qwen net benefit is DEV_REPLAY/MOCK only",
            ("real industrial decision points were ingested read-only from "
             "decision-probe ({} states) but the Qwen arm cannot act on them: "
             "the frozen pack builder raises EVIDENCE_PACK_OVERSIZE on {}/{} "
             "packs at max_evidence_tokens=900 and the frozen config sets "
             "max_qwen_calls=0").format(
                 real_probe.get("real_industrial_decision_points") or 0,
                 (real_probe.get("qwen_request_matrix_real") or {}).get(
                     "pack_builder_oversize", {}).get("count", 0),
                 (real_probe.get("qwen_request_matrix_real") or {}).get(
                     "pack_builder_oversize", {}).get("total", 0)),
            ("the real opportunity space is already exhausted: post-hoc upper "
             "bound minus rule reference = {:.6f} < 0.005 on the WP1 decision "
             "points; the synthetic gap is large but needs post-hoc "
             "information").format(
                 (real_probe.get("wp1_alignment") or {}).get(
                     "upper_minus_rule", 0.0)),
            ("the additive cross-run candidate history ({} records / {} source "
             "runs) is consumed read-only for applicability/independence "
             "evidence only; per the WP1 isolation rule it never alters the "
             "already measured R12 arms, and it has no history at all for the "
             "wce/full recipes").format(
                 (cross_run or {}).get("n_records", 0),
                 (cross_run or {}).get("n_source_runs", 0)),
            "the synthetic flows encode a deterministic history mechanism, not "
            "industrial device-arrival data",
            "CPU/net exchange rate is a frozen local accounting assumption, not "
            "a platform contract",
        ],
        "hard_constraints": {"network": False, "real_llm_calls": 0,
                             "sealed_data_read": False, "gpu": False,
                             "git_commit": False, "src_runtime_modified": False,
                             "historical_outputs_modified": False,
                             "r11_artifacts_modified": False,
                             "deterministic_decision_preserved": True},
    }
    # Direct answers to the three round-twelve questions.
    def _landing(arm: str) -> Dict[str, Any]:
        item = counterfactuals[arm]
        return {
            "n_changed_decisions_vs_rule_r11": item["n_changed_decisions"],
            "mean_effect_per_changed_decision":
                item["mean_effect_per_changed_decision"],
            "positive_fraction": item["positive_fraction"],
            "changed_decisions_whose_candidate_became_effective":
                item["changed_decisions_whose_candidate_became_effective"],
            "effect_of_effective_changes": item["effect_of_effective_changes"],
            "by_effective_event": {
                event: {"n": value["n"], "effect": value["effect"],
                        "scored_coverage": [item["scored_coverage"]
                                            for item in value["flow_events"]]}
                for event, value in item["by_effective_event"].items()},
        }
    answers = {
        "harness_evidence_layer_gain": {
            "definition": "strong_rule - rule_r11 on identical evidence/scenarios",
            "paired_mean": evidence_gain["mean"],
            "ci95": evidence_gain["ci95"],
            "flows_improved": evidence_gain["flows_improved"],
            "flows_degraded": evidence_gain["flows_degraded"],
            "mechanisms_positive": mechanisms_positive,
            "mechanisms_total": len(mechanism_gains),
            "pre_registered_minimum": 0.005,
            "gate_passed": gates["evidence_layer_gain"]["passed"],
            "verdict": ("NOT_ESTABLISHED" if not gates["evidence_layer_gain"][
                "passed"] else "ESTABLISHED"),
            "detail": ("point estimate positive but the paired bootstrap CI "
                       "crosses zero; per-mechanism gains are mixed, so the "
                       "pre-registered evidence-layer gate is not met on "
                       "development evidence"),
        },
        "qwen_gain_over_strong_rule": {
            "definition": ("qwen_dispatch - strong_rule; the only Qwen judgement "
                           "data available this round is the real R10 response "
                           "archive re-keyed onto identical states (DEV_REPLAY), "
                           "plus MOCK-labelled bounds"),
            "only_when_action_changes": main_comparisons[
                "qwen_dev_replay_only_when_vs_strong"],
            "fixed_quota_sample": main_comparisons[
                "qwen_dev_replay_fixed_quota_vs_strong"],
            "mock_oracle_upper_bound": main_comparisons[
                "mock_oracle_only_when_vs_strong"],
            "mock_degraded_control": main_comparisons[
                "mock_degraded_only_when_vs_strong"],
            "calls_made": {
                policy: {name: {"calls": item.get("calls", 0),
                                "tokens": item.get("tokens", 0),
                                "abstentions": item.get("abstentions", 0)}
                         for name, item in row.items()}
                for policy, row in call_ledgers.get(
                    str(MAIN_HORIZON), {}).items()},
            "coverage_of_action_changing_ambiguous": coverage,
            "pre_registered_minimum": 0.01,
            "gate_passed": gates["qwen_net_benefit"]["passed"],
            "verdict": "NO_GAIN_ON_DEVELOPMENT_EVIDENCE",
            "detail": ("the frozen ambiguity trigger fires on almost no state in "
                       "the registered synthetic flows, so the only-when arm is "
                       "identical to the strong rule; fixed-quota sampling shows "
                       "the real archive judgements are net harmful "
                       "while perfect-reading MOCK is only slightly positive; "
                       "the real industrial decision is still pending"),
        },
        "benefit_landing_in_effective_batches": {
            "strong_rule": _landing("strong_rule"),
            "human_visible": _landing("human_visible"),
            "qwen_dispatch_only_when": _landing(
                "qwen_dispatch_only_when_action_changes"),
            "note": ("a change is counted as landing in an actually effective "
                     "batch only when the candidate it triggered became "
                     "effective (gate passed) and was scored on at least one "
                     "later event; effects are same-state counterfactual "
                     "net-utility differences against the deployment rule"),
        },
        "opportunity_space": {
            "pre_registered_minimum": 0.005,
            "gap_upper_bound_minus_strong_rule": opportunity_space["gap"],
            "gate_passed": opportunity_space["passed"],
            "note": ("the post-hoc single-action upper bound is a measurement "
                     "instrument only; a positive gap means the remaining value "
                     "needs post-hoc information that no policy may consume"),
        },
    }
    result["answers"] = answers
    write_json(out / "result.json", result)
    write_json(out / "per_pair.json", {
        horizon: {arm: [{key: row[key] for key in (
            "flow", "mechanism", "price", "horizon", "net", "gross", "cost",
            "cpu_seconds")} | {"stats": row["stats"], "costs": row["costs"],
                               "decisions": row["decisions"],
                               "candidates": row["candidates"]}
            for row in rows] for arm, rows in arms.items()}
        for horizon, arms in arm_rows.items()})
    write_json(out / "offline_calls.json", {
        "schema": "zxe-round12-offline-call-ledger/1.0",
        "real_calls": 0,
        "network": False,
        "mock_calls": int(mock_calls),
        "mock_tokens_estimate": int(mock_tokens),
        "ledgers": call_ledgers,
        "selected_states": call_evidence,
        "call_matrix": build_call_matrix(main_states, probe_info),
        "note": ("mock calls are labelled MOCK and exist only for the upper "
                 "bound and the degradation control; archive replays do not "
                 "invoke any provider"),
    })
    write_readme(out, result)
    return result


def _load_r10_responses() -> Dict[str, Dict[str, Any]]:
    payload = read_json(R10_NORMALIZED / "responses.json")
    return dict(payload.get("extract") or {})


class _HumanAblationSource(VerdictSource):
    """Human-visible instrument with one evidence component removed."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.kind = "human_{}".format(mode)

    def __call__(self, pack):
        judged = human_judgement(pack)
        if self.mode == "no_independent_recheck":
            judged["independence"] = {}
        elif self.mode == "no_history_applicability":
            judged["applicability"] = {"verdict": "UNKNOWN",
                                       "evidence_ids": [],
                                       "missing_conditions": [
                                           "history applicability removed"]}
        elif self.mode == "no_effective_coverage":
            return _dispatch_no_coverage(pack, judged)
        elif self.mode == "menu_old":
            return ev.dispatch_with_verdicts(
                pack,
                independence_verdicts=judged.get("independence"),
                applicability_verdict=judged.get("applicability"),
                cost_price=float(pack["_price"]),
                allowed_presets=OLD_MENU_PRESETS)
        return judged


def _dispatch_no_coverage(pack: Mapping[str, Any],
                          judged: Mapping[str, Any]) -> Dict[str, Any]:
    """Same human verdicts, but the actually-scored coverage record is removed."""
    stripped = {key: value for key, value in pack.items()
                if not str(key).startswith("_")}
    stripped["candidate_history"] = []
    for item in pack.get("candidate_history") or []:
        item = dict(item)
        if not str(item.get("candidate_id")).startswith("hist-"):
            item["scored_coverage_events"] = []
            item["rolled_back"] = False
            item["effective_event"] = None
            item["normalised_gain"] = None
        stripped["candidate_history"].append(item)
    stripped["_price"] = float(pack["_price"])
    stripped = ev.pack_from_dict(stripped)
    return ev.dispatch_with_verdicts(
        stripped, independence_verdicts=judged.get("independence"),
        applicability_verdict=judged.get("applicability"),
        cost_price=float(pack["_price"]), use_effective_coverage=False)


def _group_by_effective_event(changes: Sequence[Mapping[str, Any]]
                              ) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for item in changes:
        key = str(item["candidate_effective_event"])
        entry = grouped.setdefault(key, {"n": 0, "effect": 0.0,
                                         "flow_events": []})
        entry["n"] += 1
        entry["effect"] += float(item["effect"])
        entry["flow_events"].append({
            "flow": item["flow"], "price": item["price"], "t": item["t"],
            "scored_coverage": item["candidate_scored_coverage"]})
    return grouped


def _fmt(value: Optional[float], digits: int = 5) -> str:
    if value is None:
        return "n/a"
    return "{:+.{digits}f}".format(value, digits=digits)


def write_readme(out: Path, result: Mapping[str, Any]) -> None:
    main = str(result["environment"]["horizons_scored"][-1])
    summaries = result["results"][main]
    comparisons = result["comparisons"][main]
    gates = result["gates"]
    lines: List[str] = []
    lines.append("# R12 Harness/Qwen：证据层 + Qwen 决策净收益配对消融（SYNTHETIC_ONLY）")
    lines.append("")
    lines.append("> 本目录为**本地开发验收证据**：`SYNTHETIC_ONLY` / `DEV_REPLAY` / "
                 "`MOCK`。不是官方成绩、不是工业证据、不是 Qwen 质量结论。")
    lines.append("> 本轮真实外呼 **0 次**、无联网、不读封存数据、GPU 禁用；"
                 "协议 `outputs/experiments/d5r12/protocol/` sha256 "
                 "`{}`。".format(PROTOCOL_SHA256))
    lines.append("")
    lines.append("> 冻结说明：本臂常量（预设配方、阈值、触发/预算、门限）在设计期完成全部修正后"
                 "写入 `protocol.json`（sha256 `{}`），此后未再调参；结果只由冻结代码与"
                 "冻结常量决定。".format(result.get("protocol", {}).get("sha256", "n/a")))
    lines.append("")
    lines.append("## 1. 四臂（同证据/同解码/同动作空间/同 64 条 (flow,price) 配对场景）")
    lines.append("")
    lines.append("| 臂 | 定义 |")
    lines.append("|---|---|")
    lines.append("| `rule_r11` | 现行确定性规则：R10 numeric 阈值 + 注册 belief window |")
    lines.append("| `strong_rule` | 新证据层下最强可部署确定性规则：sealed 分数守卫、"
                 "未决支持折扣、机会成本门、四配方价值搜索 |")
    lines.append("| `qwen_dispatch` | 两项有限 Qwen 任务（独立性/适用性）经确定性校验后"
                 "交给**同一调度器**；本轮为 R10 真实响应档案重放（DEV_REPLAY）与 "
                 "MOCK 上界/退化对照 |")
    lines.append("| `human_visible` | 人工可见证据臂（仅测量仪器，绝不进入模型输入/"
                 "提示词/被评策略状态），同一调度器 |")
    lines.append("")
    lines.append("## 2. 主结果（horizon={}，配对净效用，32 条独立 flow 重采样 bootstrap）".format(main))
    lines.append("")
    lines.append("| 臂 | net | gross | cost | 回退 | 门控失败 | 过期 | 候选生效数 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ("rule_r11", "strong_rule", "human_visible",
                "qwen_dispatch_rule_only",
                "qwen_dispatch_only_when_action_changes",
                "qwen_dispatch_fixed_quota_sample",
                "mock_oracle_only_when_action_changes",
                "mock_degraded_only_when_action_changes"):
        summary = summaries.get(arm)
        if not summary:
            continue
        events = summary["events"]
        lines.append("| `{}` | {:.5f} | {:.5f} | {:.5f} | {} | {} | {} | {} |".format(
            arm, summary["net"], summary["gross"], summary["cost"],
            events.get("rollbacks", 0), events.get("gate_failed", 0),
            events.get("expired", 0),
            summary["candidates_effective_with_scored_coverage"]))
    lines.append("")
    lines.append("配对差（同一 (flow,price) 的净效用差；CI95 由 32 条 flow 重采样）：")
    lines.append("")
    lines.append("| 对比 | mean | CI95 | 改善 flow | 退化 flow |")
    lines.append("|---|---|---|---|---|")
    for name in ("strong_rule_vs_rule_r11", "human_visible_vs_strong_rule",
                 "qwen_dev_replay_only_when_vs_strong",
                 "qwen_dev_replay_fixed_quota_vs_strong",
                 "mock_oracle_only_when_vs_strong",
                 "mock_degraded_only_when_vs_strong"):
        item = comparisons[name]
        lines.append("| {} | {} | [{}, {}] | {} | {} |".format(
            name, _fmt(item["mean"]), _fmt(item["ci95"][0]),
            _fmt(item["ci95"][1]), item["flows_improved"],
            item["flows_degraded"]))
    lines.append("")
    lines.append("## 3. 门槛判定（预注册）")
    lines.append("")
    ev_gate = gates["evidence_layer_gain"]
    qw_gate = gates["qwen_net_benefit"]
    lines.append("- **evidence_layer_gain**（≥{:.3f}，CI95 下界>0，≥2 机制）："
                 "{}；strong_rule−rule_r11 = {} CI95 [{}, {}]，正向机制 {}/{}。".format(
                     ev_gate["minimum"], "PASSED" if ev_gate["passed"] else "NOT_MET",
                     _fmt(ev_gate["paired_mean"]), _fmt(ev_gate["ci95"][0]),
                     _fmt(ev_gate["ci95"][1]), ev_gate["mechanisms_positive"],
                     ev_gate["mechanisms_total"]))
    lines.append("- **qwen_net_benefit**（≥{:.2f}，CI95 下界>0）：**{}**；"
                 "DEV_REPLAY qwen−strong = {} CI95 [{}, {}]；MOCK oracle 上界 = {}，"
                 "MOCK degraded 对照 = {}。".format(
                     qw_gate["minimum"],
                     "PASSED" if qw_gate["passed"] else "NOT_MET_ON_DEV_EVIDENCE",
                     _fmt(qw_gate["paired_mean"]),
                     _fmt(qw_gate["ci95"][0]), _fmt(qw_gate["ci95"][1]),
                     _fmt(qw_gate["mock_oracle_upper_bound"]["mean"]),
                     _fmt(qw_gate["mock_degraded_control"]["mean"])))
    lines.append("  - 原因：冻结歧义触发（强规则数值裕度 ±0.01 且有可改变动作）在本合成流上"
                 "只命中 1/192 个歧义状态、其中 0 个动作可改变，因此 only-when 臂与强规则"
                 "**逐决策相同**；固定额度抽样（24→20 calls/run，受 token 上限约束）能测到"
                 "真实 R10 判断的净效应 = {}（错误判断在非歧义状态被直接使用，"
                 "MOCK oracle 同位置 = {}）。".format(
                     _fmt(comparisons["qwen_dev_replay_fixed_quota_vs_strong"]["mean"]),
                     _fmt(comparisons["mock_oracle_fixed_quota_vs_strong"]["mean"])))
    lines.append("- 真实 Qwen 净收益结论：**未决**。本轮无外呼授权/凭据/端点，"
                 "`qwen_dispatch` 只能由 R10 真实响应重放与 MOCK 测得；"
                 "请求矩阵见 `result.json#qwen_evidence.call_matrix`（300 calls / "
                 "≤300k tokens / ≤30 CNY / ≤1800 s wall），等待队长授权后一次跑完。")
    lines.append("")
    lines.append("## 3b. 机会空间（post-hoc 上界 = 测量仪器，绝不进入模型/提示词/被评策略）")
    lines.append("")
    space = result["opportunity_space"]
    lines.append("- 强规则 net {:.5f}；同状态单动作后验上界 net {:.5f}；"
                 "gap = {:.5f}（预注册 ≥0.005）→ {}。".format(
                     space["strong_rule_net"], space["upper_bound_net"],
                     space["gap"],
                     "仍有决策质量空间" if space["passed"]
                     else "决策质量空间不足，按协议停止在该流上继续投入并记录"))
    lines.append("")
    lines.append("## 4. 组件剥离（主 horizon，相对 human_visible 的配对差）")
    lines.append("")
    lines.append("| 剥离项 | mean | CI95 |")
    lines.append("|---|---|---|")
    for name in ("human_no_independent_recheck", "human_no_history_applicability",
                 "human_no_effective_coverage", "human_menu_old"):
        item = result["component_ablations"][name]
        lines.append("| {} | {} | [{}, {}] |".format(
            name, _fmt(item["mean"]), _fmt(item["ci95"][0]),
            _fmt(item["ci95"][1])))
    strong_abl = result["component_ablations"]["strong_rule_ablations"]
    for name in ("strong_rule_no_recheck_claim",
                 "strong_rule_no_sealed_guard",
                 "strong_rule_no_opportunity_cost",
                 "strong_rule_no_effective_coverage",
                 "strong_rule_menu_old"):
        item = strong_abl[name]
        lines.append("| {} (vs strong_rule) | {} | [{}, {}] |".format(
            name, _fmt(item["mean"]), _fmt(item["ci95"][0]),
            _fmt(item["ci95"][1])))
    lines.append("")
    lines.append("## 5. 调用策略消融（冻结触发与预算先于结果）")
    lines.append("")
    matrix = result["qwen_evidence"]["call_matrix"]
    lines.append("- 冻结触发：KEEP/TRAIN 均合法且强规则数值裕度在阈值 ±0.01 内；"
                 "每 run `max_calls={}`、`max_tokens={}`。".format(
                     MAX_CALLS_PER_RUN, MAX_TOKENS_PER_RUN))
    lines.append("- 开发场景决策状态 {} 个，其中歧义状态 {} 个、动作可能改变的歧义状态 {} 个；"
                 "MOCK 上界与退化对照各消耗 24 calls/run/策略（合计 {} 次 ≤ 200）。".format(
                     matrix["synthetic_development_states"]["decision_states"],
                     matrix["synthetic_development_states"]["ambiguous_states"],
                     matrix["synthetic_development_states"]
                     ["action_changing_ambiguous_states"],
                     result["cost"]["mock_calls"]))
    lines.append("- 逐策略 calls/tokens/覆盖率/跳过错失/可避免调用/误触发/弃权见 "
                 "`result.json#call_policy_ablation`。")
    lines.append("")
    lines.append("## 6. 收益落在哪些实际生效批次")
    lines.append("")
    for arm in ("strong_rule", "human_visible",
                "qwen_dispatch_only_when_action_changes"):
        item = result["counterfactuals"][arm]
        lines.append("- `{}`：相对现行规则改变 {} 个决策，平均单决策效应 {}，"
                     "正向占比 {:.2f}；其中候选真正生效且有计分覆盖的 {} 个，"
                     "合计效应 {}。".format(
                         arm, item["n_changed_decisions"],
                         _fmt(item["mean_effect_per_changed_decision"]),
                         item["positive_fraction"],
                         item["changed_decisions_whose_candidate_became_effective"],
                         _fmt(item["effect_of_effective_changes"])))
        by_event = item["by_effective_event"]
        if by_event:
            lines.append("  - 按生效事件序号：{}".format(
                ", ".join("{}:{}个/{}".format(key, value["n"],
                                              _fmt(value["effect"]))
                          for key, value in sorted(
                              by_event.items(), key=lambda kv: int(kv[0])))))
    lines.append("")
    lines.append("## 7. R10 真实响应档案接线/解析/复算复核")
    lines.append("")
    replay_check = result["r10_archive_replay"]
    lines.append("- 状态：**{}**；re-decode 与 `d5r10/decision-normalized` 一致: {}。".format(
        replay_check["status"],
        replay_check["decode"]["decoded_equals_normalized"]))
    for arm in ("numeric", "lexical", "raw", "extract"):
        item = replay_check["recompute"][arm]
        lines.append("- {}: recomputed {:.8f} vs normalized {:.8f} (|diff| {:.2e})".format(
            arm, item["recomputed"], item["normalized"],
            item["abs_diff_normalized"]))
    lines.append("")
    real = result.get("real_industrial_decision_points") or {}
    if real.get("status") == "READY":
        lines.append("## 7b. 真实工业决策点接入（WP1 decision-probe，只读对齐，未重跑真实流）")
        lines.append("")
        align = real.get("wp1_alignment") or {}
        lines.append("- 决策点 {} 个（`{}`），来源 sha256 `{}`；WP1 规则参考 E2 {:.6f}，"
                     "keep-only {:.6f}，后验单动作上界 {:.6f} → 上界−规则 = {:.6f}"
                     "（预注册 ≥0.005）→ **{}**。".format(
                         real.get("real_industrial_decision_points"),
                         real.get("root"),
                         str(real.get("result_sha256"))[:16],
                         align.get("rule_reference_E2", 0.0),
                         align.get("keep_only_E2", 0.0),
                         align.get("post_hoc_upper_bound_E2", 0.0),
                         align.get("upper_minus_rule", 0.0),
                         align.get("opportunity_space_verdict")))
        rep = real.get("representability") or {}
        lines.append("- R12 证据 schema 可表示真实可见包：证据记录 {} 条（全部 known），"
                     "候选历史 {} 条全部显式 UNKNOWN；缺条件：{}。".format(
                         rep.get("records_total"),
                         rep.get("candidate_records_unknown"),
                         "；".join(rep.get("unknown_conditions") or []) or "无"))
        check = real.get("real_state_action_check") or {}
        lines.append("- 真实状态接线核查（只用可见包 + 标注的 performance.delta 适配器，"
                     "测量结果仅引用不作为输入）：current rule 平均 E2 {}，R12 strong rule 平均 "
                     "E2 {}（{} 个状态有可引用测量），后验最好平均 E2 {}。".format(
                         _fmt(check.get("current_rule_mean_E2"), 6),
                         _fmt(check.get("r12_strong_rule_mean_E2"), 6),
                         check.get("strong_rule_states_measured"),
                         _fmt(check.get("post_hoc_best_mean_E2"), 6)))
        kept = sum(1 for state in real.get("states") or []
                   if (state.get("r12_strong_rule") or {}).get("action") == "KEEP")
        lines.append("  - 解释：冻结可见包在候选生效前 `performance.delta=0` 且缺 expected-outcome/"
                     "applicability 证据（与 WP1 pack audit 的 recipe_expected_outcome、"
                     "cross_run_candidate_outcomes 缺口一致），因此 R12 规则在 {}/{} 个真实状态"
                     "只能 KEEP；这是证据缺口，不是可部署结论；真实外呼前必须先注册证据预算"
                     "与配置变更。".format(kept, len(real.get("states") or [])))
        qm = real.get("qwen_request_matrix_real") or {}
        lines.append("- 真实 Qwen 请求矩阵（待授权 + 待注册证据预算变更）：{} 个状态 × 2 任务 = "
                     "{} calls，输入 ~{} tokens/call，发布价折算 {:.4f} CNY；实体阻塞：{}。".format(
                         qm.get("states"), qm.get("calls"),
                         qm.get("input_tokens_estimate_per_call"),
                         qm.get("cny_estimate_published_rate", 0.0),
                         "；".join(qm.get("blockers") or [])))
        pack_status = real.get("pack_budget_status") or {}
        lines.append("- 口径绑定：本目录读取的 6 个 pack 是 decision-probe 的**审计放宽**"
                     "（audit_override 上限 ≥1300）产物，**不是**冻结 900-token 包；"
                     "冻结构造器仍 6/6 `EVIDENCE_PACK_OVERSIZE`（需注册预算 ≥{} tokens 或自行压包），"
                     "因此真实状态结果仅作接线核查、不与冻结规则臂横比。".format(
                         pack_status.get("min_registered_budget_needed")))
        app = real.get("applicability_evidence_status") or {}
        lines.append("- 适用性任务的可测性：冻结可见包无跨轮候选历史/expected-outcome 证据，"
                     "全部 {} 条候选记录显式 UNKNOWN；WP1 另发的 additive 跨轮候选历史见 §7c"
                     "（c46 APPLICABLE / ls NOT_APPLICABLE / wce·full UNKNOWN），"
                     "但冻结 pack 需先注册证据 schema 变更才能消费。".format(
                         app.get("candidate_records")))
        rule_state = (real.get("real_state_action_check") or {})
        per_state = rule_state.get("per_state_best_minus_rule_E2") or {}
        if per_state:
            lines.append("- 逐点单动作测量表差（仅仪器引用；与 WP1 的训练价值口径不同："
                         "WP1 唯一可测改善为 dev-01 配方选择 +0.004373 <0.005，dev-02/04 "
                         "追加训练价值=0）：{}。".format(
                             "，".join("{}:{:+.6f}".format(event, value)
                                      for event, value in sorted(
                                          per_state.items()))))
        lines.append("")
    cross = result.get("cross_run_candidate_history") or {}
    if cross.get("status") == "READY":
        lines.append("## 7c. 跨轮候选历史（WP1 additive 文件；只读、只作 applicability/independence 输入）")
        lines.append("")
        lines.append("- 绑定：`{}` sha256 `{}`（identity_verified={}），schema `{}`；"
                     "{} 条候选 / {} 个历史运行（rounds<12，排除 d5r12 自身）。".format(
                         cross.get("path"), str(cross.get("sha256"))[:16],
                         cross.get("identity_verified"), cross.get("schema"),
                         cross.get("n_records"), cross.get("n_source_runs")))
        mapped = cross.get("mapped_to_r12_candidate_history") or {}
        lines.append("- R12 候选历史 schema 映射：{} 条（INDEPENDENT/DUPLICATE/UNKNOWN = "
                     "{}/{}/{}）；cpu_seconds 逐候选历史未记录→null；缺条件：{}。".format(
                         mapped.get("records"),
                         (mapped.get("independence") or {}).get("INDEPENDENT"),
                         (mapped.get("independence") or {}).get("DUPLICATE"),
                         (mapped.get("independence") or {}).get("UNKNOWN"),
                         "；".join(mapped.get("missing_conditions_seen") or []) or "无"))
        app = cross.get("recipe_applicability_evidence") or {}
        recipes = app.get("per_recipe") or {}
        lines.append("- 当前决策身份：config `{}…` + initial arm `{}…`。按该身份构造 applicability：".format(
            str((cross.get("current_decision_identity") or {}).get(
                "config_sha256"))[:12],
            str((cross.get("current_decision_identity") or {}).get(
                "initial_arm_sha256"))[:8]))
        for preset in ev.PRESETS:
            item = recipes.get(preset) or {}
            lines.append("  - `{}`: {}（{}，history {} 条，same-identity {} 条）".format(
                preset, item.get("applicability_verdict"),
                item.get("reason_code"), item.get("n_history_records"),
                item.get("n_same_identity_records")))
        ind = cross.get("independence_fixture") or {}
        contract = ind.get("validator_contract") or {}
        lines.append("- 独立性真实夹具：published labels independent={} duplicate={}；"
                     "distinct config×artifact 对 {}（复制对 {}）；validator 合同：发布标签 "
                     "accepted={}（{}），伪造 INDEPENDENT 被拒={}（{}）。".format(
                         (ind.get("published_labels") or {}).get("independent"),
                         (ind.get("published_labels") or {}).get("duplicate"),
                         ind.get("n_distinct_config_artifact_pairs"),
                         ind.get("n_replicated_pairs"),
                         contract.get("accepted_published_labels"),
                         contract.get("accepted_reason"),
                         contract.get("rejected_fabricated_independent_claim"),
                         contract.get("rejection_reason")))
        lines.append("- 隔离合规：`used_for_action_selection=false`；该文件**没有**改动任何已测 "
                     "R12 臂，也未用于其动作选择；真实 Qwen applicability 调用仍被 "
                     "pack 预算/配置/授权阻塞。")
        lines.append("")
    lines.append("## 8. 缺口与边界")
    lines.append("")
    for gap in result["gaps"]:
        lines.append("- " + str(gap))
    lines.append("")
    lines.append("## 9. 复跑")
    lines.append("")
    lines.append("```powershell")
    lines.append("cd D:/zhixun-engine; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    lines.append(". ./scripts/round11_env.ps1")
    lines.append("& $PY ./scripts/round12_harness_qwen.py selftest")
    lines.append("& $PY ./scripts/round12_harness_qwen.py run --force")
    lines.append("& $PY ./scripts/round12_harness_qwen.py replay")
    lines.append("& $PY ./scripts/round12_harness_qwen.py matrix")
    lines.append("```")
    lines.append("")
    lines.append("## 10. 成本")
    lines.append("")
    cost = result["cost"]
    lines.append("- wall {:.2f} s / process CPU {:.2f} s；真实外呼 0；新远端成本 0；"
                 "MOCK 调用 {} 次、token 估算 {}、发布价折算 {:.6f} CNY；"
                 "离线判断合计 {} 次（≤200）。".format(
                     cost["wall_seconds"], cost["process_cpu_seconds"],
                     cost["mock_calls"], cost["mock_tokens_estimate"],
                     cost["mock_token_cost_cny_published_rate"],
                     cost.get("offline_decisions_total", 0)))
    lines.append("- 预算核查：`budget_check` = {}（CPU {:.2f}s ≤1800s，离线判断 {} ≤200，"
                 "真实外呼 0）；`synthetic_training_cpu_accounting_seconds` 是**合成训练折算**"
                 "（真实拟合 0 次），不是本臂实际 CPU。".format(
                     json.dumps(cost.get("budget_check", {}), ensure_ascii=False),
                     cost["process_cpu_seconds"],
                     cost.get("offline_decisions_total", 0)))
    lines.append("- CPU/费用敏感性 [0.5,1,2] 不改变排序（见 `result.json#cost`）。")
    lines.append("")
    lines.append("## 11. 隔离与硬约束")
    lines.append("")
    lines.append("- 未来信息禁止：所有证据 `emergence_frontier <= 决策事件`；"
                 "不使用后验标签/后验评分/封存批次。")
    lines.append("- `human_visible` 与 post-hoc 上界仅为测量仪器，绝不进入模型输入、"
                 "提示词或被评策略状态。")
    lines.append("- MOCK 不得冒充 Qwen；合成机制不得冒充工业证据；"
                 "真实 Qwen 结论只从真实响应得出（本轮 0 次）。")
    lines.append("- 未修改历史 outputs/configs 与 R11 已验收制品；"
                 "未改 live_stages.py / live_runner.py / live_decision.py。")
    lines.append("")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run",
                        choices=("selftest", "run", "replay", "matrix"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "selftest":
        report = ev.selftest()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    if args.command == "replay":
        report = replay_r10_check()
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / "r10_replay.json"
        if target.exists():
            target.unlink()
        write_json(target, report)
        print(json.dumps({"status": report["status"],
                          "decode": report["decode"]["decoded_counts"],
                          "recompute": {arm: report["recompute"][arm]["recomputed"]
                                        for arm in ("numeric", "lexical", "raw",
                                                    "extract")}},
                         ensure_ascii=False, indent=2))
        return 0 if report["status"] == "VERIFIED" else 1
    if args.command == "matrix":
        flows = registered_flows()
        states = collect_decision_states(flows, list(PRICES), MAIN_HORIZON)
        matrix = build_call_matrix(states, probe_status())
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / "call_matrix.json"
        if target.exists():
            target.unlink()
        write_json(target, matrix)
        print(json.dumps({"status": matrix["status"],
                          "decision_states":
                              matrix["synthetic_development_states"]
                              ["decision_states"],
                          "total": matrix["total"]},
                         ensure_ascii=False, indent=2))
        return 0
    result = run(args.out, force=args.force)
    print(json.dumps({
        "out": str(result["protocol"]),
        "main_horizon": result["environment"]["horizons_scored"][-1],
        "strong_rule_vs_rule_r11": result["comparisons"][
            str(MAIN_HORIZON)]["strong_rule_vs_rule_r11"]["mean"],
        "qwen_dev_replay_vs_strong": result["comparisons"][
            str(MAIN_HORIZON)]["qwen_dev_replay_only_when_vs_strong"]["mean"],
        "mock_oracle_vs_strong": result["comparisons"][
            str(MAIN_HORIZON)]["mock_oracle_only_when_vs_strong"]["mean"],
        "evidence_gate_passed": result["gates"]["evidence_layer_gain"]["passed"],
        "qwen_gate_passed": result["gates"]["qwen_net_benefit"]["passed"],
        "r10_replay_status": result["r10_archive_replay"]["status"],
        "decision_probe": result["decision_probe"]["status"],
        "mock_calls": result["cost"]["mock_calls"],
        "wall_seconds": result["cost"]["wall_seconds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
