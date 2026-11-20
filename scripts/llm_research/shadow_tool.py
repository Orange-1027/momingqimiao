"""Controlled shadow-experiment tool (Harness 2.0 research prototype).

Design contract
---------------
1. The LLM may emit ``REQUEST_SHADOW`` with a registered ``preset_id`` (and an
   optional ``epochs`` within the registered range).
2. The deterministic Harness - never the model - decides whether the request is
   admissible: preset registration, shadow budget, released-data frontier and
   future-label prohibition are all checked here.
3. A shadow candidate is trained on **released** data only and evaluated on a
   held-out split **inside the released frontier**.  No gate-block label, no
   future event and no locked test is touched.
4. The result returns a *legal validation summary*; the model then makes the
   real KEEP/TRAIN decision in a second call.
5. Shadows are isolated from promotion: they cannot PROMOTE, cannot consume the
   candidate budget and cannot modify the champion.

This module implements the deterministic guard/budget/validation layer plus a
self-test.  Real shadow training inside the live stream is **not executed** in
this round (marked PENDING in the report); the training entry it will call is
``driver.train_candidate`` with the released fit pool.

Usage:
  & $PY .\\scripts\\llm_research\\shadow_tool.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
OUT = (REPO / "outputs" / "experiments" / "llm-harness-ablation" / "shadow")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------
@dataclass
class ResourceBudget:
    """Single deterministic budget authority for one decision episode."""

    max_qwen_calls: int = 8
    max_qwen_tokens: int = 60000
    max_candidates: int = 3
    max_shadows: int = 2
    max_shadow_epochs: int = 2
    max_wall_seconds: int = 900
    used: Dict[str, int] = field(default_factory=lambda: {
        "qwen_calls": 0, "qwen_tokens": 0, "candidates": 0, "shadows": 0,
        "wall_seconds": 0})

    def remaining(self, key: str) -> int:
        limit = {"qwen_calls": self.max_qwen_calls,
                 "qwen_tokens": self.max_qwen_tokens,
                 "candidates": self.max_candidates,
                 "shadows": self.max_shadows,
                 "wall_seconds": self.max_wall_seconds}[key]
        return max(0, int(limit) - int(self.used.get(key, 0)))

    def reserve(self, key: str, amount: int = 1) -> bool:
        if amount <= 0:
            return False
        if self.remaining(key) < amount:
            return False
        self.used[key] = int(self.used.get(key, 0)) + amount
        return True

    def snapshot(self) -> Dict[str, Any]:
        return {
            "limits": {"qwen_calls": self.max_qwen_calls,
                       "qwen_tokens": self.max_qwen_tokens,
                       "candidates": self.max_candidates,
                       "shadows": self.max_shadows,
                       "shadow_epochs": self.max_shadow_epochs,
                       "wall_seconds": self.max_wall_seconds},
            "used": dict(self.used),
            "remaining": {key: self.remaining(key) for key in
                          ("qwen_calls", "qwen_tokens", "candidates",
                           "shadows", "wall_seconds")},
        }


# ---------------------------------------------------------------------------
# deterministic validation
# ---------------------------------------------------------------------------
class ShadowRejected(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__("{}: {}".format(code, message))
        self.code = code


def validate_request(proposal: Mapping[str, Any], *,
                     registered_presets: Sequence[str],
                     released_events: Sequence[str],
                     gate_events: Sequence[str],
                     budget: ResourceBudget) -> Dict[str, Any]:
    """Validate one shadow request; raises ShadowRejected on any violation."""

    if not isinstance(proposal, Mapping):
        raise ShadowRejected("PROPOSAL_NOT_OBJECT", "shahdow request must be a JSON object")
    decision = str(proposal.get("decision") or "").upper()
    if decision != "REQUEST_SHADOW":
        raise ShadowRejected("NOT_A_SHADOW_REQUEST",
                             "decision is {!r}".format(decision))
    preset_id = proposal.get("preset_id")
    if preset_id not in registered_presets:
        raise ShadowRejected("UNREGISTERED_PRESET_REJECTED",
                             "preset {!r} not registered".format(preset_id))
    epochs = proposal.get("epochs")
    if epochs is not None:
        if not isinstance(epochs, int) or epochs < 1 or epochs > budget.max_shadow_epochs:
            raise ShadowRejected(
                "SHADOW_EPOCHS_OUT_OF_RANGE",
                "epochs must be 1..{}".format(budget.max_shadow_epochs))
    requested_events = [str(item) for item in proposal.get("fit_events") or []]
    illegal = [item for item in requested_events
               if item not in released_events or item in gate_events]
    if illegal:
        raise ShadowRejected(
            "FUTURE_OR_GATE_DATA_FORBIDDEN",
            "shadow may only fit released scoring events; illegal={}".format(illegal))
    if not budget.reserve("shadows", 1):
        raise ShadowRejected("SHADOW_BUDGET_EXHAUSTED",
                             "no shadow training left in this episode")
    return {
        "status": "ADMITTED",
        "preset_id": preset_id,
        "epochs": int(epochs or budget.max_shadow_epochs),
        "fit_events": requested_events or list(released_events),
        "validation_frontier": "released scoring events only; gate block and "
                               "locked sets are unreachable",
        "budget_after_reserve": budget.snapshot(),
        "promotion_allowed": False,
        "candidate_budget_untouched": True,
    }


def validate_result(result: Mapping[str, Any], *,
                    released_events: Sequence[str]) -> Dict[str, Any]:
    """Validate the legal validation summary returned to the model."""

    required = ("shadow_id", "preset_id", "fit_events", "n_fit",
                "heldout_macro_f1", "delta_vs_champion_heldout",
                "train_seconds")
    missing = [key for key in required if key not in result]
    if missing:
        raise ShadowRejected("SHADOW_RESULT_INCOMPLETE", str(missing))
    events = [str(item) for item in result.get("fit_events") or []]
    illegal = [item for item in events if item not in released_events]
    if illegal:
        raise ShadowRejected("SHADOW_RESULT_USED_NONRELEASED_DATA", str(illegal))
    forbidden = [key for key in result
                 if str(key).lower() in ("labels", "y_true", "y_pred",
                                         "per_sample", "sample_ids",
                                         "locked_final", "gate_labels")]
    if forbidden:
        raise ShadowRejected("SHADOW_RESULT_LEAKS_DATA", str(forbidden))
    if result.get("promotion") not in (None, "FORBIDDEN"):
        raise ShadowRejected("SHADOW_TRIED_TO_PROMOTE", str(result.get("promotion")))
    return dict(result)


def second_round_menu(base_actions: Sequence[str]) -> List[str]:
    """After a shadow result the model may only choose the real action set."""

    return [str(action).upper() for action in base_actions
            if str(action).upper() in ("KEEP", "TRAIN")]


# ---------------------------------------------------------------------------
# self-test: deterministic evidence that the guards work
# ---------------------------------------------------------------------------
def self_test() -> Dict[str, Any]:
    presets = ["c46-heavy-replay-calibrated", "ls-invsqrt-calibrated"]
    released = ["gas-mlp-dev-01", "gas-mlp-dev-02"]
    gate = ["gate-block-01"]
    cases: List[Dict[str, Any]] = []

    def run(name: str, proposal: Mapping[str, Any], *,
            budget: Optional[ResourceBudget] = None) -> None:
        active = budget or ResourceBudget()
        try:
            admitted = validate_request(
                proposal, registered_presets=presets, released_events=released,
                gate_events=gate, budget=active)
            cases.append({"case": name, "status": "ADMITTED",
                          "budget": admitted["budget_after_reserve"]})
        except ShadowRejected as error:
            cases.append({"case": name, "status": "REJECTED",
                          "code": error.code})

    run("legal_shadow_request", {"decision": "REQUEST_SHADOW",
                                 "preset_id": presets[1],
                                 "fit_events": ["gas-mlp-dev-01"]})
    run("illegal_action_typed", {"decision": "TRAIN", "preset_id": presets[0]})
    run("unregistered_preset", {"decision": "REQUEST_SHADOW",
                                "preset_id": "invented-preset"})
    run("future_gate_event", {"decision": "REQUEST_SHADOW",
                              "preset_id": presets[0],
                              "fit_events": ["gate-block-01"]})
    run("epochs_too_large", {"decision": "REQUEST_SHADOW",
                             "preset_id": presets[0], "epochs": 50})
    exhausted = ResourceBudget(max_shadows=1)
    run("shadow_budget_first", {"decision": "REQUEST_SHADOW",
                                "preset_id": presets[0]}, budget=exhausted)
    run("shadow_budget_second", {"decision": "REQUEST_SHADOW",
                                 "preset_id": presets[0]}, budget=exhausted)

    # result validation
    result_cases: List[Dict[str, Any]] = []
    good = {"shadow_id": "shadow-001", "preset_id": presets[0],
            "fit_events": ["gas-mlp-dev-01"], "n_fit": 1000,
            "heldout_macro_f1": 0.61, "delta_vs_champion_heldout": 0.02,
            "train_seconds": 4.2}
    for name, payload in (
            ("legal_result", good),
            ("result_with_future_event",
             dict(good, fit_events=["gas-mlp-dev-04"])),
            ("result_with_labels", dict(good, labels=[1, 2, 3])),
            ("result_tries_promotion", dict(good, promotion="PROMOTED"))):
        try:
            validate_result(payload, released_events=released)
            result_cases.append({"case": name, "status": "ACCEPTED"})
        except ShadowRejected as error:
            result_cases.append({"case": name, "status": "REJECTED",
                                 "code": error.code})

    guard_budget = ResourceBudget(max_shadows=2)
    admitted = validate_request(
        {"decision": "REQUEST_SHADOW", "preset_id": presets[0]},
        registered_presets=presets, released_events=released,
        gate_events=gate, budget=guard_budget)
    # a shadow must not be able to consume candidate/promotion budget
    promotion_blocked = True
    try:
        validate_request({"decision": "PROMOTE", "preset_id": presets[0]},
                         registered_presets=presets, released_events=released,
                         gate_events=gate, budget=guard_budget)
        promotion_blocked = False
    except ShadowRejected:
        promotion_blocked = True

    expected = {"legal_shadow_request": "ADMITTED",
                "illegal_action_typed": "REJECTED",
                "unregistered_preset": "REJECTED",
                "future_gate_event": "REJECTED",
                "epochs_too_large": "REJECTED",
                "shadow_budget_first": "ADMITTED",
                "shadow_budget_second": "REJECTED"}
    expected_results = {"legal_result": "ACCEPTED",
                        "result_with_future_event": "REJECTED",
                        "result_with_labels": "REJECTED",
                        "result_tries_promotion": "REJECTED"}
    passed = (all(item["status"] == expected.get(item["case"])
                  for item in cases)
              and all(item["status"] == expected_results.get(item["case"])
                      for item in result_cases)
              and promotion_blocked
              and admitted["candidate_budget_untouched"]
              and admitted["promotion_allowed"] is False)
    return {
        "schema": "zxe-shadow-tool-selftest/1.0",
        "at": utc(),
        "protocol": {
            "actions": ["REQUEST_SHADOW (tool, one round)", "KEEP", "TRAIN"],
            "shadow_training": "released fit pool only, held-out split inside "
                               "the released frontier",
            "promotion": "FORBIDDEN - shadow results can never PROMOTE",
            "budget_authority": "deterministic Harness, not the model",
            "real_shadow_training_executed": False,
            "status": "PROTOTYPE_VALIDATED / REAL_TRAINING_PENDING",
        },
        "request_cases": cases,
        "result_cases": result_cases,
        "promotion_blocked": promotion_blocked,
        "admitted_example": admitted,
        "second_round_menu": second_round_menu(["KEEP", "TRAIN"]),
        "all_passed": passed,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    payload = self_test()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(args.out / ("shadow-selftest-" + stamp + ".json"), payload)
    write_json(args.out / "latest.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2)[:5000])
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
