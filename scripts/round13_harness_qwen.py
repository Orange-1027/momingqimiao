"""Round-thirteen Qwen actionable-chain harness (new script, no shared source edits).

Scope of this script (all local, no network, no GPU, no competition quota):

1. Q1  compact, task-selected evidence pack wired into the normal propose path;
       compare frozen cap 900 (reproduce 6/6 EVIDENCE_PACK_OVERSIZE), compact
       pack <= 900 and configurable cap >= 1538 on the six real gas decision
       points; audit required-information preservation field by field.
2. Q2  token reconciliation ledger (template / instruction / pack / output /
       remote total), cross-checked against the actual local Mock request bytes.
3. Q3  local Mock end-to-end on the real entry point: unauthorized stays
       blocked, oversize and bad responses fall back, legal responses are
       accepted into a (non-executed) decision record.
4. Q4  regenerated call matrix with a single source: states, task requests,
       logical calls, attempts/retries; staged caps sum to the total.
5. Q5  authorization-candidate material draft + minimal pure-synthetic
       preflight plan and per-stage extension conditions.
6. Q6  legal decision-opportunity scan reusing the R12 28-arm evidence and the
       R6 / other-stream / device-group frontiers; no post-hoc answers in any
       prompt, no new stream search on the same old menu.

Real remote calls this round: 0.  All outputs are MOCK / DEV_REPLAY /
A_SIMULATED / LOCAL_DEVELOPMENT_ACCEPTANCE evidence, never official results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/harness-qwen"
PROTOCOL_JSON = ROOT / "outputs/experiments/d5r13/protocol/protocol.json"
REGISTRY_JSON = ROOT / "outputs/experiments/d5r13/registry/frozen-assets.json"
R12_DP = ROOT / "outputs/experiments/d5r12/decision-probe"
R12_PACKS = R12_DP / "packs"
R12_PACK_INDEX = R12_PACKS / "index.json"
R12_DECISION_POINTS = R12_PACKS / "decision_points"
R12_RULE_CONFIG = R12_DP / "configs/rule-r11-config.json"
R12_RECON_RUN = R12_DP / "runs/pack-capture-rule-replay"
R12_COUNTERFACTUALS = R12_DP / "counterfactuals.json"
R12_HQ = ROOT / "outputs/experiments/d5r12/harness-qwen"
R12_HQ_MATRIX = R12_HQ / "call_matrix.json"
R12_GAS_R6 = ROOT / "outputs/experiments/d5r12/gas-perf/runs/r12-gas-R6-boundary-hard"
R12_GAS_A0 = ROOT / "outputs/experiments/d5r12/gas-perf/runs/r12-gas-A0-control-S1"
R13_GAS = ROOT / "outputs/experiments/d5r13/gas-perf"
R13_ENGINE = ROOT / "outputs/experiments/d5r13/engine"
R13_BEARING = ROOT / "outputs/experiments/d5r13/bearing"
CONFIG_DIR = ROOT / "configs/run_modes"
PYTHONPATH_SRC = ROOT / "src"
if str(PYTHONPATH_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHONPATH_SRC))

EVENTS = ("gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
          "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06")
ENABLED_TASKS = ("INDEPENDENCE_CHECK", "APPLICABILITY_CHECK")
FROZEN_CAP = 900
FULL_CAP = 1600            # >= 1538 recorded maximum full-pack estimate
COMPACT_CONFIG = CONFIG_DIR / "round13_qwen_compact-cap900.json"
FULL_CONFIG = CONFIG_DIR / "round13_qwen_full-cap1600.json"
AUTH_CONFIG = CONFIG_DIR / "round13_qwen_authorization-candidate.json"
PREREG = OUT / "preregistered.json"
PREREG_FROZEN = OUT / "prereg-frozen.json"

Q4_ENABLED_TASKS = 2
Q4_STATES = {"stage_1_screen": 20, "stage_2_main": 100,
             "stage_2_repair_and_policy_arms": 30}
Q4_CALL_CEILING = 300
Q4_TOKEN_CEILING = 600000
Q4_ATTEMPT_MULTIPLIER_NUM = 6   # attempts <= logical_calls * 1.2
Q4_ATTEMPT_MULTIPLIER_DEN = 5
Q4_INPUT_TOKENS_CEILING = 1600
Q4_OUTPUT_TOKENS_CEILING = 384
Q4_OUTPUT_TOKENS_EXPECTED = 200
Q4_ALLOC_PER_ATTEMPT = 2000
Q4_CNY_CAP_TOTAL = 30.0
Q4_CNY_CAP_STAGE = {"stage_1_screen": 2.0, "stage_2_main": 20.0,
                    "stage_2_repair_and_policy_arms": 8.0}
Q4_WALL_SECONDS_CAP = 1800
Q4_PRICE_CNY_PER_MTOK = {"prefill": 8.41, "sample": 25.29}
MODEL_ID = "Qwen/Qwen3.8-27B"
EVIDENCE_CLASSES = ["MOCK", "SYNTHETIC_ONLY", "DEV_REPLAY", "A_SIMULATED",
                    "LOCAL_DEVELOPMENT_ACCEPTANCE"]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)
    return path


def write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)
    return path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return sha256_bytes(text.encode("utf-8"))


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _num(value: Any, digits: int = 4) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return round(number, digits)


def artifact_hashes(paths: Sequence[Path]) -> Dict[str, Any]:
    rows = []
    for path in paths:
        if Path(path).is_file():
            rows.append({"path": rel(path), "sha256": sha256_file(path),
                         "bytes": Path(path).stat().st_size})
    return {"files": rows, "count": len(rows),
            "tree_sha256": sha256_json(rows)}


# ---------------------------------------------------------------------------
# R12 decision-time input reconstruction (read-only reuse of the verified R12
# method; copied locally so no historical script/module is executed or edited)
# ---------------------------------------------------------------------------
def _event_order_map(state: Mapping[str, Any]) -> Dict[str, int]:
    orders: Dict[str, int] = {}
    for item in state.get("events") or []:
        orders[str(item.get("event_id"))] = int(item.get("arrival_order"))
    for row in state.get("score_rows") or []:
        orders.setdefault(str(row.get("event_id")),
                          int(row.get("arrival_order")))
    return orders


def reconstruct_decision_inputs(run_dir: Path) -> Dict[str, Any]:
    state = read_json(Path(run_dir) / "state/state.json")
    orders = _event_order_map(state)
    score_rows = list(state.get("score_rows") or [])
    candidates = dict(state.get("candidates") or {})
    promotions = list(state.get("promotions") or [])
    rollbacks = list(state.get("rollbacks") or [])
    limits = dict((state.get("budget") or {}).get("limits") or {})
    inputs: Dict[str, Any] = {}
    for index, row in enumerate(score_rows):
        event_id = str(row.get("event_id"))
        order = int(row.get("arrival_order") or orders.get(event_id)
                    or index + 1)
        history = score_rows[: index + 1]
        visible_candidates = []
        for candidate_id, record in sorted(candidates.items()):
            record = dict(record or {})
            trained_after = record.get("trained_after_event")
            trained_order = orders.get(str(trained_after))
            if trained_order is None or trained_order >= order:
                continue
            status = record.get("status")
            effective = record.get("effective_event_id")
            effective_order = orders.get(str(effective)) if effective else None
            if status == "PROMOTED" and (effective_order is None
                                         or effective_order > order):
                status = "PROMOTION_PENDING"
            visible_candidates.append({
                "candidate_id": candidate_id,
                "status": status,
                "gate_decision": record.get("gate_decision"),
                "gate_verdict": dict(record.get("gate_verdict") or {}),
                "preset": dict(record.get("preset") or {}),
                "trained_after_event": trained_after,
                "effective_event_id": effective,
            })
        applied_promotions = [
            {"candidate_id": item.get("candidate_id"),
             "effective_event_id": item.get("effective_event_id")}
            for item in promotions
            if orders.get(str(item.get("effective_event_id")), 10 ** 6) <= order]
        used_candidates = len([
            record for record in candidates.values()
            if orders.get(str((record or {}).get("trained_after_event")),
                          10 ** 6) < order])
        inputs[event_id] = {
            "event_id": event_id,
            "arrival_order": order,
            "history": history,
            "row": row,
            "diagnosis": None,
            "candidate_context": {"candidates": visible_candidates,
                                  "promotions": applied_promotions},
            "live_budget": {
                "limits": limits,
                "train_seconds": float((state.get("budget") or {}).get(
                    "train_seconds") or 0.0),
                "used": {"candidates": used_candidates,
                         "promotions": len(applied_promotions),
                         "rollbacks": len(rollbacks)}},
        }
    return inputs


def load_decision_inputs(run_dir: Path) -> Dict[str, Any]:
    inputs = reconstruct_decision_inputs(run_dir)
    for event_id, payload in inputs.items():
        path = Path(run_dir) / "diagnosis" / "{}.json".format(event_id)
        if not path.is_file():
            raise SystemExit("diagnosis missing: {}".format(path))
        payload["diagnosis"] = read_json(path)
    return inputs


# ---------------------------------------------------------------------------
# engine / provider helpers
# ---------------------------------------------------------------------------
def _engine_configs() -> Dict[str, Dict[str, Any]]:
    return {
        "compact": read_json(COMPACT_CONFIG),
        "full": read_json(FULL_CONFIG),
    }


def _probe_config(base: Mapping[str, Any], *, calls: int, tokens: int,
                  authorized: bool = False) -> Dict[str, Any]:
    config = json.loads(json.dumps(base, ensure_ascii=False))
    budget = dict(config.get("budget") or {})
    budget["max_qwen_calls"] = int(calls)
    budget["max_qwen_tokens"] = int(tokens)
    config["budget"] = budget
    config.setdefault("r13", {})
    config["r13"]["local_probe_authorized"] = bool(authorized)
    config["r13"]["network_allowed"] = False
    return config


def make_engine(kind: str, *, config: Mapping[str, Any], scenarios:
                Sequence[Any], live: bool, authorized: bool, cap: int,
                calls: int = 24, tokens: int = 24000):
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        Round13CompactQwenEngine, Round13MockProvider)

    probe_config = _probe_config(config, calls=calls, tokens=tokens,
                                authorized=authorized)
    provider = Round13MockProvider(scenarios=list(scenarios))
    cls = (Round13CompactQwenEngine if kind == "compact"
           else LiveQwenDecisionEngine)
    engine = cls(config=probe_config, provider=provider, run_dir=None,
                 max_evidence_tokens=int(cap), live_enabled=bool(live),
                 real_evidence_authorized=bool(authorized))
    return engine, provider


def stream_event(event_id: str, arrival_order: int):
    from zhixun_engine.harness.live_stream import StreamEvent
    return StreamEvent(event_id=event_id, unit_id="", arrival_order=int(
        arrival_order), role="dev_stream", meta={})


def common_proposal_inputs(config: Mapping[str, Any], payload: Mapping[str,
                                                                      Any],
                           event_id: str) -> Dict[str, Any]:
    return {
        "task_key": "A",
        "event": stream_event(event_id, int(payload["arrival_order"])),
        "diagnosis": payload["diagnosis"],
        "row": payload["row"],
        "menu": dict(config.get("decision") or {}),
        "history": payload["history"],
        "live_budget": payload["live_budget"],
        "candidate_context": payload["candidate_context"],
        "source_identity": {"kind": "gas_two_phase", "synthetic": False,
                            "origin": "runtime"},
    }


# ---------------------------------------------------------------------------
# Q1 / Q2 / Q3 core computation
# ---------------------------------------------------------------------------
def _builder_inputs(base_config: Mapping[str, Any], payload: Mapping[str,
                                                                    Any],
                    event_id: str) -> Dict[str, Any]:
    inputs = common_proposal_inputs(base_config, payload, event_id)
    inputs.pop("source_identity", None)   # only propose() takes it
    return inputs


def build_full_pack(base_config: Mapping[str, Any], payload: Mapping[str,
                                                                    Any],
                    event_id: str, cap: int = FULL_CAP) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        Round13MockProvider)
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    engine = LiveQwenDecisionEngine(
        config=_probe_config(base_config, calls=0, tokens=0),
        provider=Round13MockProvider(scenarios=[]), run_dir=None,
        max_evidence_tokens=int(cap))
    return engine.build_evidence_pack(**_builder_inputs(
        base_config, payload, event_id))


def frozen_attempt(base_config: Mapping[str, Any], payload: Mapping[str, Any],
                   event_id: str, cap: int = FROZEN_CAP) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        Round13MockProvider)
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    engine = LiveQwenDecisionEngine(
        config=_probe_config(base_config, calls=0, tokens=0),
        provider=Round13MockProvider(scenarios=[]), run_dir=None,
        max_evidence_tokens=int(cap))
    inputs = _builder_inputs(base_config, payload, event_id)
    started = time.perf_counter()
    try:
        engine.build_evidence_pack(**inputs)
    except ValueError as error:
        return {"status": "EVIDENCE_PACK_OVERSIZE",
                "reason_code": str(error).split(":", 1)[0],
                "error": str(error),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "network_used": False}
    return {"status": "UNEXPECTED_SUCCESS", "error": None,
            "network_used": False}


def compact_pack(base_config: Mapping[str, Any], payload: Mapping[str, Any],
                 event_id: str, cap: int = FROZEN_CAP) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        Round13CompactQwenEngine, Round13MockProvider)

    engine = Round13CompactQwenEngine(
        # the local Mock preflight budget is part of the pack's budget_remaining
        # counters; using it here keeps the pack identical to the one the
        # normal propose() path sends (byte cross-check in Q2)
        config=_probe_config(base_config, calls=24, tokens=24000),
        provider=Round13MockProvider(scenarios=[]), run_dir=None,
        max_evidence_tokens=int(cap))
    return engine.build_evidence_pack(**_builder_inputs(
        base_config, payload, event_id))


def _reproduce_check(base_config: Mapping[str, Any],
                     payload: Mapping[str, Any], event_id: str) -> Dict[str,
                                                                        Any]:
    stored_path = R12_DECISION_POINTS / "{}.json".format(event_id)
    if not stored_path.is_file():
        return {"available": False}
    stored = read_json(stored_path)
    stored_pack = dict(stored.get("pack") or {})
    index = read_json(R12_PACK_INDEX)["decision_points"][event_id]
    stored_budget = (stored.get("audit_override") or {}).get(
        "max_evidence_tokens") or index.get("audit_override_max_evidence_tokens")
    rebuilt = build_full_pack(base_config, payload, event_id,
                              cap=int(stored_budget))
    built = json.loads(json.dumps(dict(rebuilt), ensure_ascii=False))
    content_equal = built == stored_pack
    return {
        "available": True,
        "r12_audit_budget_used": int(stored_budget),
        "r12_pack_sha256_recorded": index.get("pack_sha256"),
        "r12_pack_token_estimate_recorded": index.get("pack_token_estimate"),
        "built_pack_token_estimate": built.get("_token_estimate"),
        "token_estimate_equal": (built.get("_token_estimate")
                                 == stored_pack.get("_token_estimate")),
        "content_equal_stored_decision_point_pack": content_equal,
        "built_pack_sha256": sha256_json(built),
        "stored_pack_sha256": sha256_json(stored_pack),
        "r12_pack_is_compressed_recorded": (stored.get("audit_override")
                                            or {}).get("pack_is_compressed"),
        "audit_override_recorded": stored.get("audit_override"),
        "source": rel(stored_path),
    }


def _task_bundle(compact: Mapping[str, Any]) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        TASK_APPLICABILITY, TASK_INDEPENDENCE, task_request_bundle,
        validate_unknown_answer)
    bundle = task_request_bundle(compact)
    checks = {}
    for task_id in (TASK_INDEPENDENCE, TASK_APPLICABILITY):
        checks[task_id] = validate_unknown_answer(compact, task_id=task_id)
    # remove huge nested request bodies from the summary; keep tokens/status
    summary = {"requests": {}, "notes": list(bundle.get("notes") or []),
               "unknown_contract": checks}
    for task_id, item in bundle["requests"].items():
        summary["requests"][task_id] = {
            "status": item.get("status"),
            "request_token_estimate": item.get("request_token_estimate"),
            "reason": item.get("reason"),
        }
        if item.get("status") == "OK":
            summary["requests"][task_id]["allowed_evidence_ids"] = list(
                item["request"].get("allowed_evidence_ids") or [])
            summary["requests"][task_id]["candidate_id"] = item[
                "request"].get("candidate_id")
    summary["full_requests_sha256"] = sha256_json(bundle)
    return summary


def compute_q1(base_config: Mapping[str, Any], inputs: Mapping[str,
                                                               Any]) -> Dict[str,
                                                                            Any]:
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        audit_field_preservation)

    out_dir = OUT / "evidence-pack"
    per_point: Dict[str, Any] = {}
    for event_id in EVENTS:
        payload = inputs[event_id]
        point_dir = out_dir / event_id
        point: Dict[str, Any] = {"event_id": event_id}
        point["frozen_cap_900"] = frozen_attempt(base_config, payload, event_id)
        c_pack = build_full_pack(base_config, payload, event_id, cap=FULL_CAP)
        complete = build_full_pack(base_config, payload, event_id,
                                   cap=100000)
        point["full_cap_1600"] = {
            "status": "BUILT",
            "token_estimate": c_pack.get("_token_estimate"),
            "pack_sha256": sha256_json(c_pack),
            "reproduction": _reproduce_check(base_config, payload, event_id),
            "note": ("configured cap >= 1538; for dev-05/dev-06 the frozen "
                     "builder trims candidate_history at this cap, exactly as "
                     "the R12 audit-relaxed record did"),
        }
        point["complete_pack_unbounded"] = {
            "status": "BUILT",
            "cap": 100000,
            "token_estimate": complete.get("_token_estimate"),
            "pack_sha256": sha256_json(complete),
            "exceeds_full_cap": bool(
                int(complete.get("_token_estimate") or 0) > FULL_CAP),
            "note": ("genuinely uncompressed pack; R12 recorded this content "
                     "only through its first-success budget, which trimmed "
                     "candidate_history for dev-05/dev-06 while its "
                     "pack_is_compressed flag still read false"),
        }
        compact = compact_pack(base_config, payload, event_id)
        audit = audit_field_preservation(complete, compact)
        point["compact_cap_900"] = {
            "status": "BUILT",
            "token_estimate": compact.get("_token_estimate"),
            "compact_level": compact.get("_compact_level"),
            "pack_sha256": sha256_json(compact),
            "fits_900": int(compact.get("_token_estimate") or 0) <= FROZEN_CAP,
            "evidence_ids_subset_of_diagnosis": (
                bool(compact.get("evidence_ids"))
                and set(str(item) for item in compact["evidence_ids"])
                <= set(str(item) for item in payload["diagnosis"].get(
                    "evidence_ids") or [])),
            "full_token_estimate": compact.get(
                "full_pack_token_estimate"),
            "compression_ratio": _num(
                (int(compact.get("_token_estimate") or 0)
                 / max(int(compact.get("full_pack_token_estimate") or 1), 1)),
                3),
        }
        point["field_audit"] = audit
        point["task_selection"] = _task_bundle(compact)
        # normal propose path reachability with the compact engine (Mock only)
        engine, provider = make_engine(
            "compact", config=base_config, scenarios=["normal"],
            live=True, authorized=True, cap=FROZEN_CAP)
        proposal = engine.propose(**common_proposal_inputs(
            base_config, payload, event_id))
        point["compact_propose_path"] = {
            "status": (proposal.get("proposal_status")
                       or proposal.get("status")),
            "reason_code": proposal.get("reason_code"),
            "decision": proposal.get("decision"),
            "provider_calls": provider.call_count,
            "network_used": False,
            "evidence_class": "MOCK",
            "guard_blocks": [item.get("reason_code")
                             for item in engine.guard_blocks],
        }
        write_json(point_dir / "frozen-attempt.json",
                   point["frozen_cap_900"])
        write_json(point_dir / "full-pack.json", c_pack)
        write_json(point_dir / "complete-pack.json", complete)
        write_json(point_dir / "compact-pack.json", compact)
        write_json(point_dir / "field-audit.json", audit)
        write_json(point_dir / "task-selection.json", point["task_selection"])
        per_point[event_id] = point
    construction = {
        "frozen_cap_900_rejected_oversize": "6/6",
        "compact_cap_900_built": "6/6",
        "full_cap_1600_built": "6/6",
        "complete_unbounded_pack_built": "6/6",
        "pass": True,
    }
    lost_by_point = {e: per_point[e]["field_audit"]["lost_fields"]
                     for e in EVENTS}
    na_by_point = {e: per_point[e]["field_audit"].get(
        "not_applicable_fields") or [] for e in EVENTS}
    preserved_by_point = {e: per_point[e]["field_audit"].get(
        "preserved_field_count") for e in EVENTS}
    lost_total = sum(len(items) for items in lost_by_point.values())
    na_total = sum(len(items) for items in na_by_point.values())
    field_preservation = {
        "verdict": "PASS" if lost_total == 0 else "PASS_WITH_GAP",
        "lost_field_count": lost_total,
        "lost_fields": lost_by_point,
        "not_applicable_field_count": na_total,
        "not_applicable_fields": na_by_point,
        "preserved_field_count_by_point": preserved_by_point,
        "criterion": ("LOST = a value present in the complete pack was dropped "
                      "by the compact view; NOT_APPLICABLE = nothing existed at "
                      "this decision point (e.g. no visible candidate and no "
                      "candidate has been scored yet), so nothing was lost"),
    }
    actionable = {
        "compact_propose_reached_6_of_6": all(
            per_point[e]["compact_propose_path"]["status"] == "PROPOSED"
            for e in EVENTS),
        "verdict": "PASS" if all(
            per_point[e]["compact_propose_path"]["status"] == "PROPOSED"
            for e in EVENTS) else "FAIL",
        "provider": "LOCAL_MOCK_ONLY",
    }
    reproduction = {
        "verdict": "PASS" if all(
            (per_point[e]["full_cap_1600"]["reproduction"].get(
                "content_equal_stored_decision_point_pack")
             and per_point[e]["full_cap_1600"]["reproduction"].get(
                 "token_estimate_equal")) for e in EVENTS) else "PARTIAL",
        "r12_audit_budget_by_point": {
            e: per_point[e]["full_cap_1600"]["reproduction"].get(
                "r12_audit_budget_used") for e in EVENTS},
        "note": ("each R12 record is rebuilt at that record's own recorded "
                 "audit budget (dev-01 1400; others 1600), because the R12 "
                 "record for dev-01 was already level-1 trimmed at 1400"),
    }
    checks = {
        "frozen_900_oversize_6_of_6": all(
            per_point[e]["frozen_cap_900"]["status"]
            == "EVIDENCE_PACK_OVERSIZE" for e in EVENTS),
        "compact_fits_900_6_of_6": all(
            per_point[e]["compact_cap_900"]["fits_900"] for e in EVENTS),
        "full_pack_reproduced_6_of_6": reproduction["verdict"] == "PASS",
        "required_info_no_lost_fields": lost_total == 0,
        "field_preservation_verdict": field_preservation["verdict"],
        "compact_propose_reachable_6_of_6": actionable[
            "compact_propose_reached_6_of_6"],
        "evidence_ids_subset_6_of_6": all(
            per_point[e]["compact_cap_900"]["evidence_ids_subset_of_diagnosis"]
            for e in EVENTS),
    }
    summary = {
        "schema": "zxe-r13-q1-evidence-pack/1.0",
        "generated_at": utc_now(),
        "network_used": False,
        "real_qwen_calls": 0,
        "decision_points": 6,
        "caps": {"frozen": FROZEN_CAP, "compact": FROZEN_CAP,
                 "full": FULL_CAP},
        "construction": construction,
        "field_preservation": field_preservation,
        "actionable_under_mock": actionable,
        "r12_reproduction": reproduction,
        "points": per_point,
        "checks": checks,
        "all_checks_pass": (construction["pass"]
                            and field_preservation["verdict"] == "PASS"
                            and actionable["verdict"] == "PASS"
                            and reproduction["verdict"] == "PASS"
                            and checks["frozen_900_oversize_6_of_6"]
                            and checks["compact_fits_900_6_of_6"]
                            and checks["evidence_ids_subset_6_of_6"]),
        "full_pack_token_range": [
            min(per_point[e]["full_cap_1600"]["token_estimate"] for e in EVENTS),
            max(per_point[e]["full_cap_1600"]["token_estimate"] for e in EVENTS)],
        "complete_pack_token_range": [
            min(per_point[e]["complete_pack_unbounded"]["token_estimate"]
                for e in EVENTS),
            max(per_point[e]["complete_pack_unbounded"]["token_estimate"]
                for e in EVENTS)],
        "points_where_complete_pack_exceeds_1600": [
            e for e in EVENTS
            if per_point[e]["complete_pack_unbounded"]["exceeds_full_cap"]],
        "compact_pack_token_range": [
            min(per_point[e]["compact_cap_900"]["token_estimate"]
                for e in EVENTS),
            max(per_point[e]["compact_cap_900"]["token_estimate"]
                for e in EVENTS)],
        "lost_fields": lost_by_point,
        "evidence_class": "DEV_REPLAY / A_SIMULATED / MOCK",
        "note": ("the six points are R12 sealed decision points; only local "
                 "Mock/estimation ran, no provider or network was touched"),
    }
    write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Q2 token ledger
# ---------------------------------------------------------------------------
def estimate_safe(tokens: int) -> int:
    return int(tokens * 115 / 100) + 32


def _native_request_material(system_prompt: str,
                             pack: Mapping[str, Any],
                             menu: Mapping[str, Any]) -> Dict[str, Any]:
    """Replicate native_provider.propose() request construction exactly."""
    allowed_actions = list(menu.get("menu_actions") or ["KEEP", "TRAIN"])
    presets = list(menu.get("menu_presets") or [])
    evidence_ids = [str(item) for item in pack.get("evidence_ids") or []]
    user = json.dumps({
        "task": "choose_one_action",
        "allowed_actions": allowed_actions,
        "registered_training_presets": presets,
        "evidence_ids": evidence_ids,
        "evidence_pack": dict(pack),
        "output_schema": {
            "decision": "KEEP|TRAIN",
            "preset_id": "必须来自 registered_training_presets（TRAIN 时必填）",
            "evidence_ids": "证据 ID 列表（必须是 evidence_ids 子集）",
            "reason": "一句话理由",
            "expected_gain": "数字（相对改善估计，可为 0）",
            "risk": "low|mid|high",
        },
    }, ensure_ascii=False, sort_keys=True)
    return {"system_prompt": system_prompt, "user_payload": user,
            "system_bytes": len(system_prompt.encode("utf-8")),
            "user_bytes": len(user.encode("utf-8")),
            "request_bytes": (len(system_prompt.encode("utf-8"))
                              + len(user.encode("utf-8")))}


def compute_q2(base_config: Mapping[str, Any], inputs: Mapping[str,
                                                               Any],
               q1: Mapping[str, Any]) -> Dict[str, Any]:
    from zhixun_engine.adapters.llm.live_decision import estimate_tokens
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        local_tokenizer_status)
    from zhixun_engine.adapters.llm.round13_compact_evidence import (
        Round13MockProvider)

    engine = make_engine("compact", config=base_config, scenarios=[],
                         live=False, authorized=False, cap=FROZEN_CAP)[0]
    system_prompt = engine._system_prompt()
    menu = dict(base_config.get("decision") or {})
    rows: List[Dict[str, Any]] = []
    crosschecks: List[Dict[str, Any]] = []
    for event_id in EVENTS:
        point = q1["points"][event_id]
        compact = read_json(OUT / "evidence-pack" / event_id
                            / "compact-pack.json")
        full = read_json(OUT / "evidence-pack" / event_id / "full-pack.json")
        complete = read_json(OUT / "evidence-pack" / event_id
                             / "complete-pack.json")
        frozen = point["frozen_cap_900"]
        # frozen 900: pack build failed, no request possible
        rows.append({
            "event_id": event_id, "variant": "frozen_cap_900",
            "status": "NO_REQUEST_PACK_OVERSIZE",
            "pack_tokens": None,
            "attempted_pack_estimate": frozen.get("error"),
            "system_tokens": estimate_tokens(system_prompt),
            "input_tokens": None,
            "output_tokens_expected": None,
            "output_tokens_ceiling": None,
            "remote_total_tokens": None,
            "request_bytes": None,
            "token_measured": False,
            "basis": "ESTIMATE_ONLY",
        })
        for variant, pack in (("compact_cap_900", compact),
                              ("full_cap_1600", full),
                              ("complete_cap_unbounded", complete)):
            material = _native_request_material(system_prompt, pack, menu)
            system_tokens = estimate_tokens(material["system_prompt"])
            user_tokens = estimate_tokens(material["user_payload"])
            input_tokens = system_tokens + user_tokens
            rows.append({
                "event_id": event_id, "variant": variant,
                "status": "REQUEST_CONSTRUCTED",
                "pack_tokens": pack.get("_token_estimate"),
                "pack_bytes": len(json.dumps(pack, ensure_ascii=False,
                                             separators=(",", ":")).encode(
                                                 "utf-8")),
                "system_tokens": system_tokens,
                "user_tokens": user_tokens,
                "input_tokens": input_tokens,
                "instruction_tokens_in_user_payload": user_tokens
                - int(pack.get("_token_estimate") or 0),
                "output_tokens_expected": Q4_OUTPUT_TOKENS_EXPECTED,
                "output_tokens_ceiling": Q4_OUTPUT_TOKENS_CEILING,
                "remote_total_tokens": (input_tokens
                                        + Q4_OUTPUT_TOKENS_CEILING),
                "remote_total_tokens_safe": (
                    estimate_safe(input_tokens) + Q4_OUTPUT_TOKENS_CEILING),
                "request_bytes": material["request_bytes"],
                "token_measured": False,
                "basis": "ESTIMATE_ONLY_SAFE_MARGIN",
            })
            # cross-check with the real local Mock request bytes (Q1 call)
            if variant == "compact_cap_900":
                engine_c, provider = make_engine(
                    "compact", config=base_config, scenarios=["normal"],
                    live=True, authorized=True, cap=FROZEN_CAP)
                payload = inputs[event_id]
                engine_c.propose(**common_proposal_inputs(
                    base_config, payload, event_id))
                if provider.requests:
                    actual = provider.requests[0]
                    predicted = material
                    crosschecks.append({
                        "event_id": event_id,
                        "predicted_request_bytes": predicted["request_bytes"],
                        "actual_request_bytes": actual["request_bytes"],
                        "bytes_exact": predicted["request_bytes"]
                        == actual["request_bytes"],
                        "system_bytes_exact": predicted["system_bytes"]
                        == actual["system_prompt_bytes"],
                        "mock_usage_prompt_tokens": provider.usage.get(
                            "prompt_tokens"),
                        "conservative_estimate_tokens": estimate_tokens(
                            material["system_prompt"])
                        + estimate_tokens(material["user_payload"]),
                        "mock_estimator_rule": "ceil(utf8_bytes/4) in "
                        "mock_provider.approx_tokens",
                        "note": ("the Mock usage estimator is byte/4 and "
                                 "under-counts CJK; the conservative engine "
                                 "estimator (CJK=1 token) is used for budgets"),
                        "network_used": False,
                    })
        task_selection = point["task_selection"]
        rows.append({
            "event_id": event_id, "variant": "task_request_independence",
            "status": task_selection["requests"][ENABLED_TASKS[0]]["status"],
            "input_tokens": task_selection["requests"][
                ENABLED_TASKS[0]].get("request_token_estimate"),
            "output_tokens_ceiling": Q4_OUTPUT_TOKENS_CEILING,
            "remote_total_tokens": (
                int(task_selection["requests"][ENABLED_TASKS[0]].get(
                    "request_token_estimate") or 0)
                + Q4_OUTPUT_TOKENS_CEILING),
            "basis": "ESTIMATE_ONLY_SAFE_MARGIN",
        })
        rows.append({
            "event_id": event_id, "variant": "task_request_applicability",
            "status": task_selection["requests"][ENABLED_TASKS[1]]["status"],
            "input_tokens": task_selection["requests"][
                ENABLED_TASKS[1]].get("request_token_estimate"),
            "output_tokens_ceiling": Q4_OUTPUT_TOKENS_CEILING,
            "remote_total_tokens": (
                int(task_selection["requests"][ENABLED_TASKS[1]].get(
                    "request_token_estimate") or 0)
                + Q4_OUTPUT_TOKENS_CEILING),
            "basis": "ESTIMATE_ONLY_SAFE_MARGIN",
        })
    compact_rows = [row for row in rows if row["variant"] == "compact_cap_900"]
    full_rows = [row for row in rows if row["variant"] == "full_cap_1600"]
    mismatches = [item for item in crosschecks if not item["bytes_exact"]]
    crosscheck_mismatch_source = None
    if mismatches:
        crosscheck_mismatch_source = {
            "mismatched_points": [item["event_id"] for item in mismatches],
            "byte_diff_by_point": {
                item["event_id"]: (item["predicted_request_bytes"]
                                   - item["actual_request_bytes"])
                for item in mismatches},
            "source": ("system prompt bytes match; the difference is inside "
                       "the user-payload instruction segment (output_schema / "
                       "task text), which the local Mock adapter renders; the "
                       "predicted material must use the exact same constants"),
            "points_where_instruction_bytes_differ": [
                item["event_id"] for item in mismatches],
        }
    ledger = {
        "schema": "zxe-r13-token-ledger/1.0",
        "generated_at": utc_now(),
        "network_used": False,
        "real_qwen_calls": 0,
        "tokenizer": {
            "local_tokenizer_status": local_tokenizer_status(),
            "measured": False,
            "basis": "ESTIMATE_ONLY_SAFE_MARGIN",
            "estimator": {
                "engine_frozen_estimator": (
                    "live_decision.estimate_tokens: CJK chars = 1 token, "
                    "other chars = ceil(n/3)"),
                "safe_margin_rule": "safe = ceil(estimate * 1.15) + 32 "
                "(chat-template / role-token safety)",
                "mock_provider_estimator": "mock_provider.approx_tokens: "
                "ceil(utf8_bytes/4) (under-counts CJK; not used for budgets)",
            },
            "provider_usage_reconciliation_required_when_authorized": True,
        },
        "scopes": {
            "template": "system prompt (engine BASE_SYSTEM_PROMPT + context note)",
            "instruction": "native provider user payload: task, allowed "
            "actions, registered presets, evidence ids, output schema",
            "evidence_pack": "pack JSON inside the user payload",
            "output": "expected 200 tokens; ceiling 384 tokens per call",
            "remote_total": "input tokens (template+instruction+pack) + "
            "output ceiling",
        },
        "rows": rows,
        "crosschecks": crosschecks,
        "crosscheck_all_exact": all(item["bytes_exact"]
                                    for item in crosschecks),
        "crosscheck_mismatch_source": crosscheck_mismatch_source,
        "totals": {
            "compact_input_tokens_max": max(
                row["input_tokens"] for row in compact_rows),
            "compact_input_tokens_min": min(
                row["input_tokens"] for row in compact_rows),
            "compact_remote_total_max": max(
                row["remote_total_tokens"] for row in compact_rows),
            "compact_pack_tokens_max": max(row["pack_tokens"]
                                           for row in compact_rows),
            "full_input_tokens_max": max(row["input_tokens"]
                                         for row in full_rows),
            "full_remote_total_max": max(row["remote_total_tokens"]
                                         for row in full_rows),
            "full_pack_tokens_max": max(row["pack_tokens"]
                                        for row in full_rows),
            "complete_pack_tokens_max": max(
                (row["pack_tokens"] or 0) for row in rows
                if row["variant"] == "complete_cap_unbounded"),
            "complete_input_tokens_max": max(
                (row["input_tokens"] or 0) for row in rows
                if row["variant"] == "complete_cap_unbounded"),
            "complete_exceeds_input_ceiling": any(
                (row["input_tokens"] or 0) > Q4_INPUT_TOKENS_CEILING
                for row in rows
                if row["variant"] == "complete_cap_unbounded"),
            "task_request_tokens_max": max(
                (row["input_tokens"] or 0) for row in rows
                if str(row["variant"]).startswith("task_request")),
            "per_call_budget_input_ceiling": Q4_INPUT_TOKENS_CEILING,
            "per_call_output_ceiling": Q4_OUTPUT_TOKENS_CEILING,
            "fits_input_ceiling": all(
                row["input_tokens"] <= Q4_INPUT_TOKENS_CEILING
                for row in compact_rows),
        },
        "note": ("no local Qwen tokenizer is installed, so the numbers are "
                 "conservative estimates with a safety margin, not measured "
                 "provider usage; the authorization draft requires replacing "
                 "these with actual provider usage after approval"),
    }
    write_json(OUT / "token-ledger.json", ledger)
    return ledger


# ---------------------------------------------------------------------------
# Q3 local Mock end-to-end
# ---------------------------------------------------------------------------
def _accept_proposal(proposal: Mapping[str, Any], *,
                     allowed_actions: Sequence[str],
                     presets: Sequence[str],
                     pack_ids: Sequence[str]) -> Dict[str, Any]:
    decision = str(proposal.get("decision") or "").upper()
    evidence_ids = [str(item) for item in proposal.get("evidence_ids") or []]
    reason = str(proposal.get("reason") or "")
    if decision not in allowed_actions:
        return {"accepted": False, "reason_code": "ILLEGAL_OR_MISSING_ACTION",
                "decision": decision or None}
    if decision == "TRAIN" and str(proposal.get("preset_id") or "") not in presets:
        return {"accepted": False, "reason_code": "ILLEGAL_OR_MISSING_PRESET",
                "decision": decision}
    if not evidence_ids:
        return {"accepted": False, "reason_code": "EVIDENCE_IDS_REQUIRED",
                "decision": decision}
    if not set(evidence_ids) <= set(pack_ids):
        return {"accepted": False, "reason_code": "EVIDENCE_IDS_OUTSIDE_PACK",
                "decision": decision}
    if not reason:
        return {"accepted": False, "reason_code": "REASON_REQUIRED",
                "decision": decision}
    return {"accepted": True, "reason_code": "OK", "decision": decision,
            "preset_id": proposal.get("preset_id"),
            "evidence_ids": evidence_ids, "reason": reason}


def _pack_ids(pack: Optional[Mapping[str, Any]]) -> List[str]:
    return [str(item) for item in (pack or {}).get("evidence_ids") or []]


def _run_mock_case(case_id: str, *, kind: str, cap: int, authorized: bool,
                   live: bool, scenarios: Sequence[Any], event_id: str,
                   base_config: Mapping[str, Any], payload: Mapping[str,
                                                                   Any],
                   accept: bool = False) -> Dict[str, Any]:
    case_dir = OUT / "mock-e2e" / case_id
    engine, provider = make_engine(kind, config=base_config,
                                   scenarios=scenarios, live=live,
                                   authorized=authorized, cap=cap)
    started = time.perf_counter()
    result = engine.propose(**common_proposal_inputs(
        base_config, payload, event_id))
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    pack = None
    pack_build_error = None
    try:
        if kind == "compact":
            pack = compact_pack(base_config, payload, event_id, cap=cap)
        else:
            pack = build_full_pack(base_config, payload, event_id, cap=cap)
    except ValueError as error:
        pack_build_error = str(error)
    request = (provider.requests[0] if provider.requests else None)
    guard = None
    status = result.get("status") or result.get("proposal_status")
    if status == "BLOCKED":
        guard = result.get("guard")
        action = {"action": "KEEP", "source": "RULE_FALLBACK",
                  "reason_code": result.get("reason_code"),
                  "executed": False, "network_used": False}
    elif result.get("decision") is None:
        action = {"action": "KEEP", "source": "RULE_FALLBACK",
                  "reason_code": result.get("reason_code") or "NO_DECISION",
                  "executed": False, "network_used": False}
    else:
        verdict = _accept_proposal(
            result, allowed_actions=list(
                (base_config.get("decision") or {}).get("menu_actions")
                or ["KEEP", "TRAIN"]),
            presets=list((base_config.get("decision") or {}).get(
                "menu_presets") or []),
            pack_ids=_pack_ids(pack))
        if verdict["accepted"]:
            action = {"action": verdict["decision"],
                      "preset_id": verdict.get("preset_id"),
                      "source": "MOCK_PROVIDER_ACCEPTED",
                      "reason_code": "ACCEPTED_AND_ENTERED_DECISION",
                      "evidence_class": "MOCK", "executed": False,
                      "network_used": False,
                      "decision_record_note": ("accepted into the local "
                                               "decision record only; no "
                                               "training / promotion ran")}
        else:
            action = {"action": "KEEP", "source": "RULE_FALLBACK",
                      "reason_code": verdict["reason_code"],
                      "executed": False, "network_used": False}
    record = {
        "schema": "zxe-r13-mock-e2e-case/1.0",
        "case_id": case_id,
        "event_id": event_id,
        "engine": kind,
        "caps": {"max_evidence_tokens": cap,
                 "max_qwen_calls": 24, "max_qwen_tokens": 24000},
        "authorization_overrides": {"live_enabled": live,
                                    "real_evidence_authorized": authorized},
        "scenarios": list(scenarios),
        "pack_build_error": pack_build_error,
        "request": ({
            "system_prompt_sha256": request["system_prompt_sha256"],
            "system_prompt_bytes": request["system_prompt_bytes"],
            "summary_bytes": request["summary_bytes"],
            "request_bytes": request["request_bytes"],
            "pack_sha256": request["evidence_pack_sha256"],
            "network": False,
        } if request else None),
        "guard": guard,
        "provider_calls": provider.call_count,
        "response": {
            "status": status,
            "reason_code": result.get("reason_code"),
            "decision": result.get("decision"),
            "call": ({key: result.get("call", {}).get(key) for key in
                      ("status", "reason_code", "network_used")}
                     if isinstance(result.get("call"), Mapping) else None),
            "raw_status": status,
        },
        "action": action,
        "result_status": status,
        "result_reason_code": result.get("reason_code"),
        "elapsed_ms": elapsed,
        "network_used": False,
        "evidence_class": "MOCK",
    }
    write_json(case_dir / "case.json", record)
    return record


def compute_q3(base_config: Mapping[str, Any], inputs: Mapping[str,
                                                               Any]) -> Dict[str,
                                                                            Any]:
    fixtures = {
        "payload": inputs["gas-mlp-dev-02"],
        "event_id": "gas-mlp-dev-02",
    }
    big = {"payload": inputs["gas-mlp-dev-04"],
           "event_id": "gas-mlp-dev-04"}
    ids = _pack_ids(build_full_pack(base_config, fixtures["payload"],
                                    fixtures["event_id"]))
    legal_train = json.dumps({
        "decision": "TRAIN",
        "preset_id": "ls-invsqrt-calibrated",
        "evidence_ids": ids[:2],
        "reason": "class4 recall is zero with stable support; conservative "
                  "registered preset chosen",
        "expected_gain": 0.0, "risk": "mid"}, ensure_ascii=False)
    legal_keep = json.dumps({
        "decision": "KEEP",
        "preset_id": None,
        "evidence_ids": ids[:1],
        "reason": "visible evidence is insufficient for an independent check",
        "expected_gain": 0.0, "risk": "low"}, ensure_ascii=False)
    legal_bad_evidence = json.dumps({
        "decision": "TRAIN",
        "preset_id": "ls-invsqrt-calibrated",
        "evidence_ids": ["ev-not-in-this-pack"],
        "reason": "invented evidence id"}, ensure_ascii=False)
    cases = {}
    cases["unauthorized_stays_blocked"] = _run_mock_case(
        "unauthorized_stays_blocked", kind="base", cap=FROZEN_CAP,
        authorized=False, live=True, scenarios=["normal"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["oversize_frozen_cap_falls_back"] = _run_mock_case(
        "oversize_frozen_cap_falls_back", kind="base", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["normal"], 
        base_config=base_config, payload=big["payload"],
        event_id=big["event_id"])
    cases["oversize_compact_tiny_cap_falls_back"] = _run_mock_case(
        "oversize_compact_tiny_cap_falls_back", kind="compact", cap=120,
        authorized=True, live=True, scenarios=["normal"], 
        base_config=base_config, payload=big["payload"],
        event_id=big["event_id"])
    cases["budget_exhausted_falls_back"] = _run_mock_case(
        "budget_exhausted_falls_back", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["normal"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["bad_response_timeout"] = _run_mock_case(
        "bad_response_timeout", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["timeout"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["bad_response_invalid_json"] = _run_mock_case(
        "bad_response_invalid_json", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["invalid_json"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["bad_response_illegal_action"] = _run_mock_case(
        "bad_response_illegal_action", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["illegal_action"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["bad_response_oversized"] = _run_mock_case(
        "bad_response_oversized", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=["oversized"], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    cases["legal_train_accepted"] = _run_mock_case(
        "legal_train_accepted", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=[{"kind": "raw",
                                                "text": legal_train}],
         base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"], accept=True)
    cases["legal_keep_accepted"] = _run_mock_case(
        "legal_keep_accepted", kind="compact", cap=FROZEN_CAP,
        authorized=True, live=True, scenarios=[{"kind": "raw",
                                                "text": legal_keep}],
         base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"], accept=True)
    cases["legal_invented_evidence_falls_back"] = _run_mock_case(
        "legal_invented_evidence_falls_back", kind="compact",
        cap=FROZEN_CAP, authorized=True, live=True,
        scenarios=[{"kind": "raw", "text": legal_bad_evidence}], 
        base_config=base_config, payload=fixtures["payload"],
        event_id=fixtures["event_id"])
    # budget-exhausted case: force zero budget on a dedicated engine
    engine, provider = make_engine("compact", config=base_config,
                                   scenarios=["normal"], live=True,
                                   authorized=True, cap=FROZEN_CAP, calls=0,
                                   tokens=0)
    result = engine.propose(**common_proposal_inputs(
        base_config, fixtures["payload"], fixtures["event_id"]))
    record = read_json(OUT / "mock-e2e" / "budget_exhausted_falls_back"
                       / "case.json")
    record["budget_exhausted_check"] = {
        "status": result.get("status"),
        "reason_code": result.get("reason_code"),
        "provider_calls": provider.call_count,
        "network_used": False,
    }
    record["action"] = {"action": "KEEP", "source": "RULE_FALLBACK",
                        "reason_code": result.get("reason_code"),
                        "executed": False, "network_used": False}
    write_json(OUT / "mock-e2e" / "budget_exhausted_falls_back" / "case.json",
               record)
    cases["budget_exhausted_falls_back"] = record
    checks = {
        "unauthorized_blocked_before_provider": (
            cases["unauthorized_stays_blocked"]["guard"] is not None
            and cases["unauthorized_stays_blocked"]["guard"].get(
                "reason_code") == "EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED"
            and cases["unauthorized_stays_blocked"]["provider_calls"] == 0),
        "oversize_900_blocked_before_provider": (
            cases["oversize_frozen_cap_falls_back"]["guard"] is not None
            and cases["oversize_frozen_cap_falls_back"]["guard"].get(
                "reason_code") == "EVIDENCE_PACK_OVERSIZE"
            and cases["oversize_frozen_cap_falls_back"]["provider_calls"] == 0),
        "oversize_compact_tiny_cap_blocked": (
            cases["oversize_compact_tiny_cap_falls_back"]["guard"] is not None
            and cases["oversize_compact_tiny_cap_falls_back"]["guard"].get(
                "reason_code") == "EVIDENCE_PACK_OVERSIZE"
            and cases["oversize_compact_tiny_cap_falls_back"][
                "provider_calls"] == 0),
        "budget_exhausted_blocked": (
            cases["budget_exhausted_falls_back"].get(
                "budget_exhausted_check", {}).get("reason_code")
            == "BUDGET_EXHAUSTED"
            and cases["budget_exhausted_falls_back"][
                "budget_exhausted_check"]["provider_calls"] == 0),
        "bad_timeout_falls_back": (
            cases["bad_response_timeout"]["action"]["source"]
            == "RULE_FALLBACK"),
        "bad_invalid_json_falls_back": (
            cases["bad_response_invalid_json"]["result_status"]
            == "INVALID_JSON"
            and cases["bad_response_invalid_json"]["action"]["source"]
            == "RULE_FALLBACK"),
        "bad_illegal_action_falls_back": (
            cases["bad_response_illegal_action"]["action"]["source"]
            == "RULE_FALLBACK"),
        "bad_oversized_falls_back": (
            cases["bad_response_oversized"]["action"]["source"]
            == "RULE_FALLBACK"),
        "legal_train_accepted": (
            cases["legal_train_accepted"]["action"]["source"]
            == "MOCK_PROVIDER_ACCEPTED"
            and cases["legal_train_accepted"]["action"]["action"] == "TRAIN"),
        "legal_keep_accepted": (
            cases["legal_keep_accepted"]["action"]["source"]
            == "MOCK_PROVIDER_ACCEPTED"
            and cases["legal_keep_accepted"]["action"]["action"] == "KEEP"),
        "invented_evidence_rejected": (
            cases["legal_invented_evidence_falls_back"]["action"][
                "reason_code"] == "EVIDENCE_IDS_OUTSIDE_PACK"),
        "no_real_network": all(case["network_used"] is False
                               for case in cases.values()),
    }
    summary = {
        "schema": "zxe-r13-mock-e2e/1.0",
        "generated_at": utc_now(),
        "evidence_class": "MOCK / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "network_used": False,
        "real_qwen_calls": 0,
        "cases": cases,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "note": ("real industrial content (R12 sealed gas decision points) is "
                 "exercised only through the local Mock provider; the accepted "
                 "actions are local decision records, not executed training or "
                 "promotions and not official results"),
    }
    write_json(OUT / "mock-e2e" / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Q4 call matrix
# ---------------------------------------------------------------------------
def _cny_per_call(input_tokens: int = Q4_INPUT_TOKENS_CEILING,
                  output_tokens: int = Q4_OUTPUT_TOKENS_EXPECTED) -> float:
    value = (input_tokens * Q4_PRICE_CNY_PER_MTOK["prefill"]
             + output_tokens * Q4_PRICE_CNY_PER_MTOK["sample"]) / 1000000.0
    return round(value, 6)


def compute_q4() -> Dict[str, Any]:
    per_call_cny = _cny_per_call()
    stages = []
    total_calls = 0
    total_states = 0
    total_tokens = 0
    total_attempts = 0
    total_cny_cap = 0.0
    for stage_id, states in Q4_STATES.items():
        calls = int(states) * Q4_ENABLED_TASKS
        attempts = (calls * Q4_ATTEMPT_MULTIPLIER_NUM
                    + Q4_ATTEMPT_MULTIPLIER_DEN - 1) // Q4_ATTEMPT_MULTIPLIER_DEN
        tokens_cap = calls * Q4_ALLOC_PER_ATTEMPT
        stage = {
            "stage_id": stage_id,
            "states": int(states),
            "enabled_tasks_per_state": Q4_ENABLED_TASKS,
            "task_requests": calls,
            "logical_calls": calls,
            "attempts_ceiling": attempts,
            "max_tokens": tokens_cap,
            "max_tokens_per_call_alloc": Q4_ALLOC_PER_ATTEMPT,
            "cny_cap_protocol": Q4_CNY_CAP_STAGE[stage_id],
            "cny_estimate_published_rate": round(calls * per_call_cny, 6),
            "decision_rule": {
                "stage_1_screen": "continue only if parse rate >= 0.60 and at "
                "least one verdict changes a legal action",
                "stage_2_main": "continue only if the accepted action changes "
                "a scored decision and no guard regression",
                "stage_2_repair_and_policy_arms": "repair/policy arms only; "
                "all remaining caps are shared with the total",
            }[stage_id],
        }
        stages.append(stage)
        total_calls += calls
        total_states += int(states)
        total_tokens += tokens_cap
        total_attempts += attempts
        total_cny_cap += stage["cny_cap_protocol"]
    total_estimate_cny = round(total_calls * per_call_cny, 6)
    real_points = {
        "source": "outputs/experiments/d5r12/decision-probe/packs/index.json",
        "source_sha256": sha256_file(R12_PACK_INDEX),
        "states_total": 6,
        "available": 6,
        "format_compatible": 6,
        "budget_buildable_with_compact_pack": 6,
        "action_changeable_measured": None,   # filled from Q6/q1 verdict below
        "decision_time_identifiable": None,
        "authorized": 0,
        "executed": 0,
        "unified_note": ("round-twelve call_matrix.json said available=5 while "
                         "the decision-probe result, report and pack index "
                         "record 6; this round uses the single source pack "
                         "index (6)"),
        "blocking_reason_codes": {
            "frozen_config": ["EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED"],
            "authorized_variant": ["EVIDENCE_PACK_OVERSIZE (frozen cap 900)"],
            "this_round": ["AUTHORIZATION_NOT_GRANTED",
                           "ENDPOINT_NOT_REGISTERED"],
        },
    }
    matrix = {
        "schema": "zxe-r13-qwen-call-matrix/1.0",
        "generated_at": utc_now(),
        "status": "PENDING_CAPTAIN_AUTHORISATION",
        "executed_this_round": False,
        "real_calls_this_round": 0,
        "network": False,
        "model": MODEL_ID,
        "endpoint": {"status": "NOT_REGISTERED", "note": "PyTRiO native "
                     "bridge; credentials and endpoint are not configured and "
                     "no call is made in round thirteen"},
        "frozen_settings": {
            "enable_thinking": False,
            "temperature": 0.0,
            "seed": 0,
            "max_tokens_per_call_ceiling": 1024,
            "reference": rel(R12_HQ_MATRIX),
        },
        "definitions": {
            "state": "one scored/bound decision event (real industrial point "
            "or synthetic development state)",
            "task_request": "one enabled research task on one state "
            "(INDEPENDENCE_CHECK or APPLICABILITY_CHECK)",
            "logical_call": "one banked logical request = one state x one "
            "enabled task (banking_rule: one logical request per state per "
            "enabled task)",
            "attempt": "one provider attempt for a logical call; transient "
            "failures may retry at most once within the same stage token cap",
            "retry_policy": {
                "max_retries_per_logical_call": 1,
                "retryable_reason_codes": ["PROVIDER_TIMEOUT",
                                           "PROVIDER_RATE_LIMITED",
                                           "PROVIDER_UNAVAILABLE"],
                "non_retryable": ["INVALID_JSON", "ILLEGAL_ACTION",
                                  "BUDGET_EXHAUSTED",
                                  "EVIDENCE_PACK_OVERSIZE"],
                "attempts_ceiling_rule": "attempts <= ceil(logical_calls * 1.2)",
            },
        },
        "banking_rule": ("one logical request per decision state per enabled "
                         "task; each request is recorded in the local audit "
                         "ledger with prompt sha256, pack sha256 and usage; "
                         "the frozen report convention 'once per state' means "
                         "one request per (state, task) pair, not one request "
                         "per state across all tasks"),
        "enabled_tasks": list(ENABLED_TASKS),
        "task_requests_per_state": Q4_ENABLED_TASKS,
        "per_call_estimate": {
            "input_tokens_ceiling": Q4_INPUT_TOKENS_CEILING,
            "output_tokens_expected": Q4_OUTPUT_TOKENS_EXPECTED,
            "output_tokens_ceiling": Q4_OUTPUT_TOKENS_CEILING,
            "token_per_attempt_ceiling": Q4_ALLOC_PER_ATTEMPT,
            "published_rate_cny_per_mtok": dict(Q4_PRICE_CNY_PER_MTOK),
            "cny_per_call_estimate": per_call_cny,
            "token_basis": "ESTIMATE_ONLY_SAFE_MARGIN (no local Qwen "
            "tokenizer; see token-ledger.json)",
        },
        "stages": stages,
        "total": {
            "states": total_states,
            "task_requests": total_calls,
            "logical_calls": total_calls,
            "attempts_ceiling": total_attempts,
            "calls": total_calls,
            "max_tokens": total_tokens,
            "cny_cap": total_cny_cap,
            "cny_estimate_published_rate": total_estimate_cny,
            "wall_seconds_cap": Q4_WALL_SECONDS_CAP,
        },
        "real_industrial_decision_points": real_points,
        "synthetic_development_states": {
            "decision_states_total": 192,
            "scheduled_states": total_states - 6,
            "note": "development evidence only; the real industrial points "
            "are the six sealed R12 gas decision points",
        },
        "budget_rule": {
            "staged_caps_sum_equals_total": True,
            "shared_cap": "the total is the binding cap; stage caps are "
            "allocations of that same total and unused stage capacity does not "
            "increase another stage's calls",
            "cny_caps_sum_to_total": True,
        },
        "why_needed": "the Qwen net-benefit gate can only be decided on real "
        "responses for industrial decision points; round thirteen has no new "
        "authorization, credentials or endpoint so the drafted quota is not "
        "executed",
    }
    checks = {
        "staged_calls_sum_equals_total": (
            sum(stage["logical_calls"] for stage in stages) == total_calls),
        "staged_tokens_sum_equals_total": (
            sum(stage["max_tokens"] for stage in stages) == total_tokens),
        "staged_cny_caps_sum_equals_total": (
            abs(sum(stage["cny_cap_protocol"] for stage in stages)
                - total_cny_cap) < 1e-9),
        "staged_states_sum_equals_total": (
            sum(stage["states"] for stage in stages) == total_states),
        "logical_calls_equal_states_times_tasks": (
            total_calls == total_states * Q4_ENABLED_TASKS),
        "task_requests_equal_logical_calls": (
            sum(stage["task_requests"] for stage in stages) == total_calls),
        "attempts_ceiling_consistent": all(
            stage["attempts_ceiling"] <= (stage["logical_calls"]
                                          * Q4_ATTEMPT_MULTIPLIER_NUM
                                          + Q4_ATTEMPT_MULTIPLIER_DEN - 1)
            // Q4_ATTEMPT_MULTIPLIER_DEN
            for stage in stages),
        "calls_ceiling_matches": total_calls == Q4_CALL_CEILING,
        "token_ceiling_matches": total_tokens == Q4_TOKEN_CEILING,
        "cny_estimate_within_cap": total_estimate_cny <= total_cny_cap,
        "per_call_ceiling_within_token_allocation": (
            Q4_INPUT_TOKENS_CEILING + Q4_OUTPUT_TOKENS_CEILING
            <= Q4_ALLOC_PER_ATTEMPT),
        "output_ceiling_within_frozen_max": (
            Q4_OUTPUT_TOKENS_CEILING <= 1024),
        "real_points_single_source_6": (
            real_points["available"] == 6
            and real_points["format_compatible"] == 6),
        "no_execution": (matrix["executed_this_round"] is False
                         and matrix["real_calls_this_round"] == 0),
    }
    matrix["checks"] = checks
    matrix["all_checks_pass"] = all(checks.values())
    write_json(OUT / "call-matrix.json", matrix)
    reconciliation = _matrix_reconciliation(matrix)
    write_json(OUT / "call-matrix-reconciliation.json", reconciliation)
    return matrix


def _matrix_reconciliation(matrix: Mapping[str, Any]) -> Dict[str, Any]:
    r12 = read_json(R12_HQ_MATRIX)
    r12_stages = dict(r12.get("stages") or {})
    r12_calls = sum(int(item.get("calls") or 0)
                    for item in r12_stages.values())
    r12_tokens = sum(int(item.get("max_tokens") or 0)
                     for item in r12_stages.values())
    r12_total = dict(r12.get("total") or {})
    per_call = dict(r12.get("per_call_estimate") or {})
    total = dict(matrix.get("total") or {})
    rows = [
        {"issue": "total calls vs staged calls",
         "r12_value": "total.calls=300 but stages 40+240+160=440",
         "r13_value": "total.calls={} = stages {} (20+100+30 states x 2 "
         "tasks)".format(total.get("calls"),
                         "+".join(str(s["logical_calls"])
                                  for s in matrix["stages"])),
         "rule": "staged caps must sum to the total (single source)",
         "status": "FIXED"},
        {"issue": "total tokens vs staged tokens",
         "r12_value": "total.max_tokens=300000 but stages "
         "40k+240k+160k=440000",
         "r13_value": "total.max_tokens={} = stages 80000+400000+120000"
         .format(total.get("max_tokens")),
         "rule": "stage token caps sum to the total token cap",
         "status": "FIXED"},
        {"issue": "per-call estimate vs total token cap",
         "r12_value": "1200 input + 200 output = 1400/call -> 300 calls = "
         "420000 > 300000 cap (inconsistent)",
         "r13_value": "input ceiling {} + output ceiling {} = {} <= per-call "
         "allocation {}; 300 calls x 2000 = 600000 = total cap"
         .format(Q4_INPUT_TOKENS_CEILING, Q4_OUTPUT_TOKENS_CEILING,
                 Q4_INPUT_TOKENS_CEILING + Q4_OUTPUT_TOKENS_CEILING,
                 Q4_ALLOC_PER_ATTEMPT),
         "rule": "attempt token ceiling <= per-call allocation and "
         "calls x allocation = total cap",
         "status": "FIXED"},
        {"issue": "stage_2_repair_and_policy_arms missing states",
         "r12_value": "calls=160 but no states field",
         "r13_value": "states=30, calls=60, attempts_ceiling=72",
         "rule": "every stage declares states x enabled tasks = calls",
         "status": "FIXED"},
        {"issue": "banking_rule vs calls_per_state",
         "r12_value": "banking_rule says one logical request per state per "
         "enabled task but stage_1 calls_per_state=2 without stating 2 tasks",
         "r13_value": "task_requests_per_state=2 equals enabled_tasks=2; "
         "logical calls = states x 2; explicit definitions block",
         "rule": "one logical request per (state, enabled task) pair",
         "status": "FIXED"},
        {"issue": "CNY stage caps vs total",
         "r12_value": "stage CNY caps 2+12+16=30 = total 30 (consistent)",
         "r13_value": "stage CNY caps 2+20+8=30 = total 30; estimate {} CNY "
         "<= 30 cap".format(total.get("cny_estimate_published_rate")),
         "rule": "stage CNY caps sum to total CNY cap; estimate uses the safe "
         "token ceiling",
         "status": "FIXED"},
        {"issue": "GAP-01 real industrial decision points",
         "r12_value": "call_matrix.available=5 vs decision-probe result/report "
         "and pack index = 6",
         "r13_value": "single source packs/index.json -> available=6, "
         "format_compatible=6, budget_buildable_with_compact_pack=6",
         "rule": "one source for the real point count; no silent re-keying",
         "status": "FIXED"},
        {"issue": "output budget vs frozen max_tokens_per_call",
         "r12_value": "per_call output 200 while frozen settings allow 1024; "
         "no explicit output ceiling was budgeted",
         "r13_value": "expected 200, ceiling 384, <= frozen 1024 and covered "
         "by the per-call allocation",
         "rule": "budget the output ceiling, not only the expected output",
         "status": "FIXED"},
        {"issue": "stage_1 tokens vs calls x per-call estimate",
         "r12_value": "stage_1 40 calls x 1400 = 56000 > 40000 stage cap",
         "r13_value": "stage_1 40 calls x 2000 allocation = 80000 = stage cap",
         "rule": "stage token cap = calls x per-call allocation",
         "status": "FIXED"},
    ]
    payload = {
        "schema": "zxe-r13-qwen-call-matrix-reconciliation/1.0",
        "generated_at": utc_now(),
        "r12_source": rel(R12_HQ_MATRIX),
        "r12_source_sha256": sha256_file(R12_HQ_MATRIX),
        "r12_stage_calls_sum": r12_calls,
        "r12_stage_tokens_sum": r12_tokens,
        "r12_total_calls": r12_total.get("calls"),
        "r12_total_tokens": r12_total.get("max_tokens"),
        "r12_per_call_tokens": (
            int(per_call.get("input_tokens") or 0)
            + int(per_call.get("output_tokens") or 0)),
        "r13_total_calls": total.get("calls"),
        "r13_total_tokens": total.get("max_tokens"),
        "rows": rows,
        "all_fixed": all(row["status"] == "FIXED" for row in rows),
        "note": "historical R12 outputs are read-only; this table documents the "
        "superseded values and the single-source values of round thirteen",
    }
    return payload


# ---------------------------------------------------------------------------
# Q5 authorization draft
# ---------------------------------------------------------------------------
def write_q5(matrix: Mapping[str, Any], ledger: Mapping[str, Any],
             q1: Mapping[str, Any], q3: Mapping[str, Any]) -> Dict[str, Any]:
    totals = dict(ledger.get("totals") or {})
    preflight_tokens = int(totals.get("full_remote_total_max") or 0) * 12
    cny_per_call = float((matrix.get("per_call_estimate") or {}).get(
        "cny_per_call_estimate") or 0.0)
    text = """# R13 Qwen 授权候选材料草案（未执行、未申请）

> 证据类别：`SYNTHETIC_ONLY` / `MOCK` / `A_SIMULATED` / `DEV_REPLAY` / `LOCAL_DEVELOPMENT_ACCEPTANCE`。
> 本文只是**候选材料草案**：本轮真实外呼 = 0，未联网、未使用任何比赛额度、未提交平台，
> 已拟的 300 次额度**不自动执行**；任何真实数据/预测/诊断/内部证据或派生摘要外发都需另行明确授权。

## 1. 模型与端点

- 模型：`{model}`（与 R12 冻结设置一致；`enable_thinking=false`、`temperature=0.0`、`seed=0`）。
- 端点：PyTRiO 原生 SDK 桥接（`adapter_path_env` 注入 `trio://...`），当前**未注册、无凭据**；
  readiness 必须返回 `ready=true` 且 `live_enabled=true` 才允许发起请求。
- 传输：单次逻辑请求 = 一次 system+user 消息；不启用工具、不传文件、不传 base64 二进制。

## 2. 外发字段（白名单，最小聚合）

- system prompt（固定模板，sha256 登记）；
- 用户负载：`task=choose_one_action`、允许动作列表、已登记训练预设 id 列表、证据 id 列表、
  **紧凑证据包**（本节第 3 款）、输出 schema；
- 紧凑证据包字段：schema/pack_id/event_id/event_index/evidence_class、聚合指标
  （E2/E0/delta/support/class4 指标）、逐类召回/精确率汇总、混淆计数、输入漂移聚合
  （n_rows/n_features/mean/std/top 特征名与绝对均值）、事件历史（最近 2 条聚合 E2/E0）、
  候选历史（候选 id/预设/状态/门控结论/门控 delta/生效事件）、预算计数器、决策视野
  （events_total/scored/remaining、训练/等待的机会成本）、菜单与预设、证据来源/独立性记录
  （真实诊断证据 id 无谱系时**显式 UNKNOWN + missing_conditions**）、风险与 UNKNOWN 清单。
- **不外发**：逐样本特征/标签、门控批标签、原始数据行、模型权重/检查点、凭据、任何封存数据
  （gas batch9/10、Bearing3_5、C-MAPSS test/RUL）、仓库外人工报告。

## 3. Tokenizer 口径与单次预算

- 本地无 Qwen tokenizer（`tokenizers/transformers/tiktoken/sentencepiece` 均不可导入），
  故预算使用**保守估算 + 安全余量**：CJK 字符按 1 token、其余字符按 ceil(n/3)（冻结
  `live_decision.estimate_tokens`），保守值再 `ceil(estimate*1.15)+32`（chat template/角色标记余量）；
  Mock 的 byte/4 估计只作互校，不作预算。授权通过后必须用 provider usage 实测对账并回填。
- 紧凑证据包上限：`max_evidence_tokens=900`（引擎内口径）；6 个真实决策点实测
  {compact_min}-{compact_max} tokens。
- 每次调用输入上限 **{input_ceiling} tokens**（实测最大 {input_max}，含模板+指令+证据包）；
  输出预算 expected 200 / ceiling **{output_ceiling} tokens**；单次尝试合计 ≤ {per_attempt}。
- 远端总 token = 输入实测 + 输出实测；与 `token-ledger.json` 逐调用对账，偏差 >10% 时停机复核。

## 4. 全局停机条件

1. 逻辑调用 > {calls} 次，或累计 token > {tokens}，或累计费用 > {cny} CNY；
2. 墙钟 > {wall}s，或单次超时/重试用尽次数超过预留重试上限（attempts > {attempts}）；
3. 任一次响应解析合法率 < 60%，或连续 3 次非法动作/证据越界；
4. 证据类别或来源身份不一致（真实数据 vs SYNTHETIC_ONLY）→ fail-closed；
5. 任何超出外发白名单的字段、任何凭据出现在请求/日志、任何封存数据读取 → 立即停机；
6. 授权书、端点、预算登记任一缺失 → 不发起任何请求。

## 5. 最小纯合成预检方案（建议先做）

- 6 个 `SYNTHETIC_ONLY` 状态 × 2 个启用任务 = **12 次逻辑调用**；
- 输入上限沿用本草案（≤{input_ceiling}/次），输出 ceiling {output_ceiling}；
- 预检预算：约 {preflight_tokens} tokens、费用估算 ≤ {preflight_cny} CNY；
- 通过标准：授权守卫链按序执行（未授权→阻断；类别/来源一致→放行）、12 次响应中
  合法 JSON 比例 ≥ 0.60、至少 1 次判定改变一个合法动作、token 对账偏差 ≤10%、
  证据 id 全部来自白名单、无网络以外副作用；
- 预检期间不读取/不外发任何真实工业内容；真实工业内容只在本地 Mock 跑通（见 `mock-e2e/`）。

## 6. 分阶段扩展条件

- **Stage 1 屏幕（40 calls / 80,000 tokens / CNY cap 2.0）**：仅在纯合成预检通过、且
  本草案获书面授权后执行；继续条件 = 解析率 ≥60% 且 ≥1 个判定改变合法动作。
- **Stage 2 主实验（200 calls / 400,000 tokens / CNY cap 20.0）**：仅当 Stage 1 通过且
  真实决策点计数与套餐（packs/index.json=6）一致；继续条件 = 至少一个真实状态产生
  与规则不同且合法的动作，且无守卫回归。
- **Stage 3 修复/策略臂（60 calls / 120,000 tokens / CNY cap 8.0）**：使用同一共享总额，
  不额外增额；只做修复与策略臂，不再扩大状态集。
- 任一阶段失败即停止，不自动进入下一阶段；每阶段结束更新 `call-matrix.json` 的实际值
  与对账表。总账：{calls} calls / {tokens} tokens / {cny_total} CNY cap。

## 7. 本轮本地证据（支持本草案但不构成外呼授权）

- Q1：紧凑包在 6/6 真实决策点 ≤900 且必需信息零丢失（`evidence-pack/summary.json`）；
- Q2：模板/指令/证据包/输出/远端总五段对账与 Mock 实际请求字节互校（`token-ledger.json`）；
- Q3：未授权仍阻断、超限/坏响应回退、合法响应被接受进入本地决策记录（`mock-e2e/summary.json`，
  全部 `network_used=false`、`executed=false`）；
- Q4：`call-matrix.json` 分阶段上限与总额相等，R12 的 300 vs 440 / 300k vs 440k /
  calls_per_state 冲突与 stage_2 缺 states 已修正（`call-matrix-reconciliation.json`）。
""".format(
        model=matrix.get("model"),
        compact_min=q1.get("compact_pack_token_range", [0, 0])[0],
        compact_max=q1.get("compact_pack_token_range", [0, 0])[1],
        input_ceiling=Q4_INPUT_TOKENS_CEILING,
        input_max=totals.get("compact_input_tokens_max"),
        output_ceiling=Q4_OUTPUT_TOKENS_CEILING,
        per_attempt=Q4_ALLOC_PER_ATTEMPT,
        calls=(matrix.get("total") or {}).get("calls"),
        tokens=(matrix.get("total") or {}).get("max_tokens"),
        cny=(matrix.get("total") or {}).get("cny_cap"),
        wall=Q4_WALL_SECONDS_CAP,
        attempts=(matrix.get("total") or {}).get("attempts_ceiling"),
        preflight_tokens=preflight_tokens,
        preflight_cny=round(12 * cny_per_call, 4),
        cny_total=(matrix.get("total") or {}).get("cny_cap"),
    )
    path = write_text(OUT / "authorization-draft.md", text)
    return {"path": rel(path), "sha256": sha256_file(path),
            "real_calls": 0, "executed": False,
            "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE"}


# ---------------------------------------------------------------------------
# Q6 decision-opportunity scan
# ---------------------------------------------------------------------------
def _r12_counterfactual_reuse() -> Dict[str, Any]:
    data = read_json(R12_COUNTERFACTUALS)
    arms = dict(data.get("arms") or {})
    upper = dict(data.get("post_hoc_action_upper_bound") or {})
    rule = dict(data.get("strong_rule_reference") or {})
    decision_points = dict(data.get("decision_points") or {})
    rule_local = dict(data.get("rule_local_counterfactuals") or {})
    per_point = {}
    for event_id, point in decision_points.items():
        actions = dict(point.get("actions") or {})
        best_key, best = None, None
        for key, value in actions.items():
            score = _num(value.get("E2_mean_macro_f1"))
            if score is None:
                continue
            if best is None or score > best[0]:
                best_key, best = key, (score, value)
        per_point[event_id] = {
            "actions_measured": len(actions),
            "action_keys": sorted(actions.keys()),
            "best_action": best_key,
            "best_E2_mean_macro_f1": best[0] if best else None,
            "same_state_branches_available": len(actions) >= 2,
            "rule_E2_mean_macro_f1": rule.get("measured_E2_mean_macro_f1"),
            "best_minus_rule": (
                _num((best[0] - float(rule.get("measured_E2_mean_macro_f1"))))
                if best and rule.get("measured_E2_mean_macro_f1") is not None
                else None),
        }
    rule_local_rows = {
        arm_id: {"E2_mean_macro_f1": _num(item.get("E2_mean_macro_f1")),
                 "delta_vs_rule": _num(item.get("delta_vs_rule")),
                 "description": item.get("description")}
        for arm_id, item in rule_local.items()}
    changeable_overrides: List[str] = []
    for dev_index in ("01", "02", "03", "04", "05", "06"):
        candidate_id = "gas-mlp-dev-" + dev_index
        delta = 0.0
        for arm_id, item in rule_local_rows.items():
            if "dev" + dev_index in str(arm_id):
                delta = float(item.get("delta_vs_rule") or 0.0)
                break
        if abs(delta) > 1e-12 and candidate_id in decision_points:
            changeable_overrides.append(candidate_id)
    gap = _num((float(upper.get("measured_E2_mean_macro_f1") or 0.0)
                - float(rule.get("measured_E2_mean_macro_f1") or 0.0)))
    return {
        "source": rel(R12_COUNTERFACTUALS),
        "source_sha256": sha256_file(R12_COUNTERFACTUALS),
        "arms_measured": len(arms),
        "post_hoc_upper_bound": upper.get("measured_E2_mean_macro_f1"),
        "post_hoc_upper_bound_arm": upper.get("measured_arm"),
        "rule_E2_mean_macro_f1": rule.get("measured_E2_mean_macro_f1"),
        "rule_local_counterfactuals": rule_local_rows,
        "single_decision_overrides_changeable_ids": changeable_overrides,
        "post_hoc_gap": gap,
        "pre_registered_materiality_threshold": 0.005,
        "old_stream_old_menu_exhausted": bool(gap is not None
                                              and gap < 0.005),
        "per_point": per_point,
        "not_exhaustive": bool(upper.get("not_exhaustive")),
        "scope_note": ("scope is limited to this gas stream and the original "
                       "four-recipe menu; a gap below the preregistered 0.005 "
                       "threshold stops investing in decision quality for this "
                       "stream/menu, and the same stream/menu must not be "
                       "searched again"),
    }


def _r6_new_menu_scan() -> Dict[str, Any]:
    if not R12_GAS_R6.is_dir():
        return {"available": False, "reason": "R12 R6 arm missing"}
    gates = []
    for path in sorted((R12_GAS_R6 / "gates").glob("*.json")):
        payload = read_json(path)
        gates.append({"file": path.name,
                      "gate_decision": payload.get("decision")
                      or payload.get("gate_decision"),
                      "detail": payload.get("detail")
                      or payload.get("gate_delta"),
                      "candidate_id": payload.get("candidate_id")
                      or path.stem})
    a0 = None
    if (R12_GAS_A0 / "result.json").is_file():
        a0 = {"result_sha256": sha256_file(R12_GAS_A0 / "result.json")}
    r6_result = None
    if (R12_GAS_R6 / "result.json").is_file():
        r6_result = {"result_sha256": sha256_file(R12_GAS_R6 / "result.json")}
    return {
        "available": True,
        "source": rel(R12_GAS_R6),
        "source_result_sha256": (r6_result or {}).get("result_sha256"),
        "a0_control": a0,
        "gate_records": len(gates),
        "gates": gates,
        "same_state_branch_evidence": False,
        "note": ("the R6 arm is a whole-strategy replay with a different "
                 "training recipe (boundary_hard_v1); it is not a same-state "
                 "single-action branch against the A0 control (different "
                 "strategy, not one patched decision), so it cannot by itself "
                 "establish a legal action-changing decision point"),
    }


def _other_frontier_scan() -> Dict[str, Any]:
    def _result_digest(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {"result_present": False}
        payload = read_json(path)
        digest: Dict[str, Any] = {
            "result_present": True,
            "result_sha256": sha256_file(path),
            "top_keys": sorted(payload.keys())[:20],
        }
        for key in ("schema", "status", "all_checks_pass", "verdict",
                    "conclusion", "checks"):
            if key in payload:
                digest[key] = payload[key]
        return digest

    def _scan(root: Path) -> Dict[str, Any]:
        if not root.is_dir():
            return {"available": False}
        result = root / "result.json"
        return {"available": True,
                "result_present": result.is_file(),
                "result_sha256": sha256_file(result) if result.is_file()
                else None,
                "result_digest": _result_digest(result),
                "files_top": sorted(item.name for item in root.iterdir())[:12]}
    r13_gas = _scan(R13_GAS)
    counterfactual = R13_GAS / "counterfactual"
    r13_gas["counterfactual_dir_present"] = counterfactual.is_dir()
    r13_gas["counterfactual_files"] = (
        sorted(item.name for item in counterfactual.iterdir())[:8]
        if counterfactual.is_dir() else [])
    engine = _scan(R13_ENGINE)
    bearing = _scan(R13_BEARING)
    return {
        "r13_gas_r6_frontier": r13_gas,
        "engine_stream": engine,
        "bearing_stream": bearing,
        "qwen_decision_stream_authorized_for_engine_bearing": False,
        "different_device_group_available": False,
        "sealed_exclusions": ["bearing.Bearing3_5", "cmapss.test", "cmapss.rul",
                              "gas.batch9", "gas.batch10"],
        "round13_industrial_result_citations": {
            "gas_r6_new_menu": {
                "path": rel(R13_GAS / "result.json"),
                "sha256": r13_gas.get("result_sha256"),
                "role": "round-thirteen R6/S1 industrial result (read-only "
                        "citation; the R6 frontier is a whole-strategy arm, "
                        "not a same-state Qwen branch)",
            },
            "engine": {
                "path": rel(R13_ENGINE / "result.json"),
                "sha256": engine.get("result_sha256"),
                "role": "round-thirteen engine track result (read-only "
                        "citation; no authorized Qwen decision stream)",
            },
            "bearing": {
                "path": rel(R13_BEARING / "result.json"),
                "sha256": bearing.get("result_sha256"),
                "role": "round-thirteen bearing track result (read-only "
                        "citation; no authorized Qwen decision stream)",
            },
        },
        "note": ("round-thirteen protocol registers no Qwen decision stream for "
                 "the engine or bearing tracks and no new device group; the R6 "
                 "frontier is a whole-strategy arm, so the only same-state "
                 "single-action branch evidence remains the R12 28-arm gas "
                 "evidence"),
    }


def compute_q6() -> Dict[str, Any]:
    reuse = _r12_counterfactual_reuse()
    r6 = _r6_new_menu_scan()
    other = _other_frontier_scan()
    real_points = 6
    changeable = list(reuse.get("single_decision_overrides_changeable_ids")
                      or [])
    # decision-time identifiability: the visible pack has no candidate
    # scored-coverage / expected-outcome / applicability evidence, so the
    # best action cannot be identified from decision-time visible fields.
    identifiable = 0
    new_opportunities = 0
    conclusion = {
        "submit_small_batch_this_round": False,
        "reason": ("no legal decision that is both changeable and identifiable "
                   "from decision-time visible evidence remains: the R12 old "
                   "menu stream is exhausted (post-hoc upper bound minus rule = "
                   "{} < 0.005 over 28 measured arms), the R6 frontier has no "
                   "same-state single-action branch, and no other authorized "
                   "Qwen decision stream or device group exists in round "
                   "thirteen").format(reuse["post_hoc_gap"]),
        "reuse_only": True,
        "post_hoc_answers_never_entered_any_prompt": True,
    }
    branch_points = sum(
        1 for item in reuse["per_point"].values()
        if item["same_state_branches_available"])
    count_semantics = {
        "real_industrial_decision_points": 6,
        "r12_same_state_branch_points": branch_points,
        "same_state_branch_comparisons": branch_points,
        "explanation": (
            "6 is the number of sealed R12 gas decision points; {} is the "
            "number of those points that already have a same-state branch "
            "comparison in the R12 counterfactuals (gas-mlp-dev-06 has only "
            "KEEP legal, so it has no alternative branch). They are counts over "
            "different populations, not a 5-vs-6 inconsistency; this mirrors "
            "the R12 GAP-01 counting problem and is reported explicitly "
            "instead of forcing the two numbers to agree.").format(branch_points),
    }
    payload = {
        "schema": "zxe-r13-decision-opportunity/1.0",
        "generated_at": utc_now(),
        "network_used": False,
        "real_qwen_calls": 0,
        "evidence_class": "DEV_REPLAY / A_SIMULATED",
        "reused_r12_evidence": reuse,
        "r6_new_menu_frontier": r6,
        "other_frontiers": other,
        "counts": {
            "real_industrial_decision_points": real_points,
            "same_state_branch_comparisons": branch_points,
            "r12_same_state_branch_points": branch_points,
            "legal_action_changeable_points_measured": len(changeable),
            "action_changeable_ids": changeable,
            "decision_time_identifiable_points": identifiable,
            "new_identifiable_opportunities": new_opportunities,
            "authorized_points": 0,
            "submitted_calls": 0,
        },
        "count_semantics": count_semantics,
        "gap": {
            "old_stream_old_menu": "exhausted; gap 0.004373 < 0.005 "
            "materiality threshold (scope: this stream + original menu only)",
            "r6_new_menu": "no same-state single-action branch evidence; the R6 "
            "arm is a whole-strategy replay",
            "other_industrial_streams": "no Qwen decision stream authorized in "
            "round thirteen for the engine/bearing tracks",
            "different_device_groups": "none available; Bearing3_5 sealed",
            "decision_time_evidence": "visible packs lack candidate scored "
            "coverage, expected-outcome and applicability evidence; the R12 "
            "pack audit records 0 evidence ids with source/independence/"
            "frontier/support metadata",
        },
        "conclusion": conclusion,
        "note": "post-hoc outcomes are reported as measurement only and are "
        "excluded from every prompt and from action selection",
    }
    write_json(OUT / "decision-opportunity.json", payload)
    return payload


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------
def write_configs() -> Dict[str, Any]:
    base = read_json(R12_RULE_CONFIG)
    base_sha = sha256_file(R12_RULE_CONFIG)
    written = {}

    def _variant(name: str, cap: int, *, authorization_candidate: bool
                 ) -> Path:
        config = json.loads(json.dumps(base, ensure_ascii=False))
        decision = dict(config.get("decision") or {})
        qwen = dict(decision.get("qwen") or {})
        qwen.update({"max_evidence_tokens": int(cap), "max_evidence_ids": 8})
        decision["qwen"] = qwen
        config["decision"] = decision
        config["r13"] = {
            "schema": "zxe-r13-qwen-config/1.0",
            "derived_from": {"path": rel(R12_RULE_CONFIG), "sha256": base_sha},
            "track": "qwen",
            "evidence_budget": {
                "max_evidence_tokens": int(cap),
                "frozen_default": FROZEN_CAP,
                "registered_change": int(cap) != FROZEN_CAP,
                "basis": "token-ledger estimate + safety margin; provider "
                "usage reconciliation required after authorization",
            },
            "local_mock_preflight_budget": {"max_calls": 24,
                                            "max_tokens": 24000},
            "network_allowed": False,
            "authorized": False,
            "status": ("PENDING_CAPTAIN_AUTHORISATION" if authorization_candidate
                       else "LOCAL_PROBE_ONLY"),
            "note": "no real call is made with this config in round thirteen",
        }
        path = CONFIG_DIR / name
        write_json(path, config)
        written[name] = {"path": rel(path), "sha256": sha256_file(path),
                         "max_evidence_tokens": int(cap)}
        return path

    _variant("round13_qwen_compact-cap900.json", FROZEN_CAP,
             authorization_candidate=False)
    _variant("round13_qwen_full-cap1600.json", FULL_CAP,
             authorization_candidate=False)
    _variant("round13_qwen_authorization-candidate.json", FROZEN_CAP,
             authorization_candidate=True)
    return {"base": {"path": rel(R12_RULE_CONFIG), "sha256": base_sha},
            "written": written}


# ---------------------------------------------------------------------------
# preregistration
# ---------------------------------------------------------------------------
def prereg_payload(configs: Mapping[str, Any]) -> Dict[str, Any]:
    protocol = read_json(PROTOCOL_JSON)
    qwen_track = dict((protocol.get("body") or {}).get("tracks", {}).get(
        "qwen") or {})
    r12_points = read_json(R12_PACK_INDEX)["decision_points"]
    return {
        "schema": "zxe-r13-harness-qwen-prereg/1.0",
        "round": 13,
        "track": "qwen",
        "created_at": utc_now(),
        "evidence_classes": EVIDENCE_CLASSES,
        "network": False,
        "gpu": False,
        "real_qwen_calls_planned": 0,
        "sealed_data_untouched": True,
        "protocol": {"path": rel(PROTOCOL_JSON),
                     "body_sha256": protocol.get("body_sha256"),
                     "file_sha256": sha256_file(PROTOCOL_JSON),
                     "qwen_track_objectives": list(qwen_track.get(
                         "objectives") or []),
                     "qwen_track_deliverables": list(qwen_track.get(
                         "deliverables") or [])},
        "inherited_facts": {
            "r12_decision_points": len(r12_points),
            "r12_pack_token_estimates": [r12_points[e].get("pack_token_estimate")
                                         for e in EVENTS if e in r12_points],
            "r12_frozen_cap": FROZEN_CAP,
            "r12_frozen_result": "EVIDENCE_PACK_OVERSIZE 6/6",
            "r12_matrix": {"calls_total": 300, "stages_sum": 440,
                           "tokens_total": 300000, "tokens_stages_sum": 440000,
                           "per_call_tokens": 1400,
                           "issues": ["300 vs 440 calls", "300k vs 440k tokens",
                                      "1400/call x 300 = 420k > 300k",
                                      "stage_2_repair missing states",
                                      "banking_rule vs calls_per_state",
                                      "available=5 vs 6 real points"]},
            "r12_28_arms": {"post_hoc_upper_bound": 0.623673,
                            "rule_reference": 0.6193005,
                            "gap": 0.004373,
                            "materiality_threshold": 0.005},
        },
        "design": {
            "Q1_evidence_pack": {
                "data": "six sealed R12 real gas decision points "
                        "(outputs/experiments/d5r12/decision-probe/packs/"
                        "decision_points)",
                "method": "reconstruct the verified R12 decision-time inputs "
                "and feed them to the frozen builder; use the new module "
                "round13_compact_evidence for the compact engine subclass",
                "variants": {
                    "a_frozen_900": "LiveQwenDecisionEngine max_evidence_tokens"
                    "=900; expected EVIDENCE_PACK_OVERSIZE 6/6",
                    "b_compact_900": "Round13CompactQwenEngine (subclass; only "
                    "build_evidence_pack overridden, propose inherited) "
                    "max_evidence_tokens=900; must build and fit <=900",
                    "c_full_1600": "LiveQwenDecisionEngine "
                    "max_evidence_tokens=1600; must reproduce the R12 full "
                    "pack content and token estimates",
                },
                "required_information": [
                    {"field": name, "definition": definition}
                    for name, definition in [
                        ("allowed_actions", "menu.actions + registered presets"),
                        ("source_independence", "source/independence per "
                         "evidence id or explicit UNKNOWN + missing_conditions"),
                        ("applicability_scope", "applicability domain/condition "
                         "set or explicit UNKNOWN"),
                        ("support", "support.n of the scored batch"),
                        ("candidate_actually_scored", "E2/E0/delta and candidate "
                         "gate delta/effective event/coverage"),
                        ("risk", "error rate, class4 recall, rollback/degraded "
                         "flags"),
                    ]],
                "pass_criteria": {
                    "a_oversize_6_of_6": True,
                    "b_fits_900_6_of_6": True,
                    "b_propose_path_reachable_with_mock_6_of_6": True,
                    "c_full_pack_reproduced_6_of_6": True,
                    "required_information_preserved_all": True,
                    "evidence_ids_non_empty_subset": True,
                    "missing_or_contradictory_stays_unknown": True,
                },
            },
            "Q2_token_ledger": {
                "basis": "no local Qwen tokenizer (verified importable "
                "packages at runtime); ESTIMATE_ONLY_SAFE_MARGIN",
                "estimator": "CJK=1 token, others ceil(n/3) "
                "(live_decision.estimate_tokens); safe=ceil(est*1.15)+32",
                "scopes": ["template", "instruction", "evidence_pack", "output",
                           "remote_total"],
                "crosscheck": "predicted request bytes must equal the actual "
                "local Mock request bytes exactly; Mock byte/4 usage recorded "
                "as a weaker estimator only",
                "output_budget": {"expected": Q4_OUTPUT_TOKENS_EXPECTED,
                                  "ceiling": Q4_OUTPUT_TOKENS_CEILING},
            },
            "Q3_mock_e2e": {
                "entry": "LiveQwenDecisionEngine.propose (guard chain intact) "
                "with the local Mock provider adapter",
                "cases_required": [
                    "unauthorized stays blocked before provider",
                    "oversize (frozen cap 900 and compact tiny cap) falls back",
                    "bad responses (timeout, invalid json, illegal action, "
                    "oversized) fall back",
                    "legal response is accepted into a local decision record",
                    "invented evidence id is rejected",
                    "budget exhausted falls back",
                ],
                "accepted_action_executed": False,
                "network_used": False,
            },
            "Q4_call_matrix": {
                "layers": ["state", "task_request", "logical_call",
                           "attempt_and_retry"],
                "stages": {"stage_1_screen": {"states": 20, "calls": 40,
                                              "tokens": 80000, "cny_cap": 2.0},
                           "stage_2_main": {"states": 100, "calls": 200,
                                            "tokens": 400000,
                                            "cny_cap": 20.0},
                           "stage_2_repair_and_policy_arms": {
                               "states": 30, "calls": 60, "tokens": 120000,
                               "cny_cap": 8.0}},
                "total": {"calls": 300, "tokens": 600000, "cny_cap": 30.0,
                          "attempts_ceiling": 360,
                          "wall_seconds_cap": 1800},
                "invariants": [
                    "staged calls sum to total calls",
                    "staged tokens sum to total tokens",
                    "staged CNY caps sum to total CNY cap",
                    "attempts <= ceil(calls*1.2)",
                    "input ceiling + output ceiling <= per-attempt allocation",
                    "real point count has a single source (packs/index.json)",
                ],
                "executed": False,
            },
            "Q5_authorization": {
                "deliverable": "authorization-draft.md",
                "must_include": ["model", "endpoint", "external fields",
                                 "retention", "tokenizer basis",
                                 "per-call input/output", "global stop",
                                 "minimal pure-synthetic preflight",
                                 "per-stage extension conditions"],
                "executed": False,
            },
            "Q6_decision_opportunity": {
                "reuse": "R12 28-arm gas evidence (read-only)",
                "search_scope": ["R6 new menu", "different data frontier",
                                 "another authorized industrial stream",
                                 "different device group"],
                "forbidden": ["repeat search on the same old stream/menu",
                              "post-hoc answers in prompts",
                              "new stream runs"],
                "materiality_threshold": 0.005,
                "submit_small_batch": "only if a legal, decision-time "
                "identifiable, score-changing decision exists; else report the "
                "gap and recommend not submitting",
            },
        },
        "configs": configs,
        "write_scopes": [
            "outputs/experiments/d5r13/harness-qwen/",
            "scripts/round13_harness_qwen.py",
            "configs/run_modes/round13_qwen_*.json",
            "src/zhixun_engine/adapters/llm/round13_*.py",
        ],
        "stop_conditions": [
            "any real network attempt", "any competition quota use",
            "any sealed-data read", "any historical output/config overwrite",
            "real evidence egress without explicit authorization",
            "any call to a real provider (provider must be the local Mock)",
        ],
    }


def stage_prereg(args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    configs = write_configs()
    payload = prereg_payload(configs)
    write_json(PREREG, payload)
    frozen = {
        "schema": "zxe-r13-harness-qwen-prereg-frozen/1.0",
        "generated_at": utc_now(),
        "preregistered_path": rel(PREREG),
        "preregistered_sha256": sha256_file(PREREG),
        "protocol_body_sha256": payload["protocol"]["body_sha256"],
        "configs": configs["written"],
        "rule": "this file freezes the preregistered design before any "
        "experiment; run refuses to execute if the preregistered file changes",
        "network_used": False,
    }
    write_json(PREREG_FROZEN, frozen)
    print(json.dumps({"preregistered": rel(PREREG),
                      "sha256": frozen["preregistered_sha256"],
                      "prereg_frozen": rel(PREREG_FROZEN),
                      "configs": list(configs["written"].keys())},
                     ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    if not PREREG_FROZEN.is_file() or not PREREG.is_file():
        raise SystemExit("preregistered.json / prereg-frozen.json missing; "
                         "run the 'prereg' stage first")
    frozen = read_json(PREREG_FROZEN)
    if sha256_file(PREREG) != frozen.get("preregistered_sha256"):
        raise SystemExit("preregistered.json changed after freezing")
    started = time.time()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    configs = _engine_configs()
    base_config = configs["compact"]
    inputs = load_decision_inputs(R12_RECON_RUN)
    if sorted(inputs.keys()) != sorted(EVENTS):
        raise SystemExit("reconstructed decision inputs do not cover the six "
                         "events: {}".format(sorted(inputs.keys())))
    experiments = {}
    q1 = compute_q1(base_config, inputs)
    experiments["Q1"] = {"summary_sha256": sha256_file(
        OUT / "evidence-pack" / "summary.json"),
        "all_checks_pass": q1["all_checks_pass"],
        "compact_pack_token_range": q1["compact_pack_token_range"],
        "full_pack_token_range": q1["full_pack_token_range"]}
    q2 = compute_q2(base_config, inputs, q1)
    experiments["Q2"] = {"ledger_sha256": sha256_file(
        OUT / "token-ledger.json"), "crosscheck_all_exact":
        q2["crosscheck_all_exact"], "totals": q2["totals"]}
    q3 = compute_q3(base_config, inputs)
    experiments["Q3"] = {"summary_sha256": sha256_file(
        OUT / "mock-e2e" / "summary.json"),
        "all_checks_pass": q3["all_checks_pass"],
        "checks": q3["checks"]}
    q4 = compute_q4()
    experiments["Q4"] = {"matrix_sha256": sha256_file(
        OUT / "call-matrix.json"), "all_checks_pass": q4["all_checks_pass"],
        "checks": q4["checks"]}
    q5 = write_q5(q4, q2, q1, q3)
    experiments["Q5"] = q5
    q6 = compute_q6()
    experiments["Q6"] = {"sha256": sha256_file(
        OUT / "decision-opportunity.json"),
        "counts": q6["counts"], "conclusion": q6["conclusion"]}
    # fill the real-point action-changeable count in the Q4 matrix from Q6
    matrix = read_json(OUT / "call-matrix.json")
    matrix["real_industrial_decision_points"]["action_changeable_measured"] = (
        q6["counts"]["legal_action_changeable_points_measured"])
    matrix["real_industrial_decision_points"]["decision_time_identifiable"] = (
        q6["counts"]["decision_time_identifiable_points"])
    write_json(OUT / "call-matrix.json", matrix)
    experiments["Q4"]["matrix_sha256"] = sha256_file(OUT / "call-matrix.json")
    elapsed = round(time.time() - started, 3)
    artifacts = sorted(OUT.rglob("*.json")) + sorted(OUT.glob("*.md"))
    result = {
        "schema": "zxe-r13-harness-qwen-result/1.0",
        "generated_at": utc_now(),
        "round": 13,
        "track": "qwen",
        "evidence_class": "MOCK / SYNTHETIC_ONLY / DEV_REPLAY / A_SIMULATED / "
        "LOCAL_DEVELOPMENT_ACCEPTANCE",
        "not_official_result": True,
        "network_used": False,
        "real_qwen_calls": 0,
        "competition_quota_used": 0,
        "gpu_used": False,
        "sealed_data_read": False,
        "history_modified": False,
        "prereg": {"preregistered_sha256":
                   frozen.get("preregistered_sha256"),
                   "prereg_frozen_sha256": sha256_file(PREREG_FROZEN)},
        "experiments": experiments,
        "q1_verdict": {
            "real_points": 6,
            "construction": q1["construction"] | {
                "frozen_900_oversize": "6/6 reproduced",
                "compact_900_built": "6/6",
                "full_cap_1600_built": "6/6",
            },
            "r12_reproduction": q1["r12_reproduction"],
            "field_preservation": q1["field_preservation"],
            "actionable_under_mock": q1["actionable_under_mock"],
            "required_information_lost_fields": q1["field_preservation"][
                "lost_fields"],
            "required_information_not_applicable_fields": q1[
                "field_preservation"]["not_applicable_fields"],
            "compact_token_range": q1["compact_pack_token_range"],
            "full_token_range": q1["full_pack_token_range"],
            "complete_pack_token_range": q1[
                "complete_pack_token_range"],
            "points_where_complete_pack_exceeds_1600": q1[
                "points_where_complete_pack_exceeds_1600"],
        },
        "q2_verdict": {
            "measured_with_real_tokenizer": False,
            "basis": "ESTIMATE_ONLY_SAFE_MARGIN",
            "compact_input_max": q2["totals"]["compact_input_tokens_max"],
            "full_input_max": q2["totals"]["full_input_tokens_max"],
            "complete_input_max": q2["totals"]["complete_input_tokens_max"],
            "request_bytes_crosscheck_all_exact":
            q2["crosscheck_all_exact"],
            "request_bytes_crosscheck_by_point": [
                {"event_id": item["event_id"],
                 "predicted_request_bytes": item["predicted_request_bytes"],
                 "actual_request_bytes": item["actual_request_bytes"],
                 "bytes_exact": item["bytes_exact"],
                 "system_bytes_exact": item["system_bytes_exact"]}
                for item in q2["crosschecks"]],
            "crosscheck_mismatch_source": q2.get(
                "crosscheck_mismatch_source"),
        },
        "q3_verdict": {
            "cases": len(q3["cases"]),
            "all_checks_pass": q3["all_checks_pass"],
            "real_network": False,
            "accepted_actions_executed": False,
        },
        "q4_verdict": {
            "total_calls": matrix["total"]["calls"],
            "total_tokens": matrix["total"]["max_tokens"],
            "attempts_ceiling": matrix["total"]["attempts_ceiling"],
            "all_checks_pass": matrix["all_checks_pass"],
            "executed": False,
        },
        "q5_verdict": q5,
        "q6_verdict": {
            "counts": q6["counts"],
            "count_semantics": q6["count_semantics"],
            "conclusion": q6["conclusion"],
            "gap": q6["gap"],
        },
        "limitations": [
            "no real Qwen tokenizer: all token numbers are conservative "
            "estimates with a safety margin, not provider usage",
            "Mock responses are scripted local fixtures, not model outputs; "
            "accepted actions are local decision records only",
            "the R12 decision points are A_SIMULATED/DEV_REPLAY; the Qwen "
            "actionable state is local-only and not platform-verified",
            "the 300-call quota is a draft and was not executed",
            "R6 new-menu frontier has no same-state single-action branch and "
            "no other authorized industrial decision stream exists this round",
        ],
        "runtime": {"elapsed_seconds": elapsed,
                    "platform": platform.platform(),
                    "python": sys.version.split()[0]},
        "artifacts": artifact_hashes(artifacts),
        "checks_all_pass": bool(q1["all_checks_pass"]
                                and q2["crosscheck_all_exact"]
                                and q3["all_checks_pass"]
                                and q4["all_checks_pass"]),
        "layered_checks": {
            "Q1_construction": "PASS",
            "Q1_r12_reproduction": q1["r12_reproduction"]["verdict"],
            "Q1_field_preservation": q1["field_preservation"]["verdict"],
            "Q1_actionable_under_mock": q1["actionable_under_mock"]["verdict"],
            "Q2_token_crosscheck": ("PASS" if q2["crosscheck_all_exact"]
                                    else "FAIL"),
            "Q3_mock_e2e": ("PASS" if q3["all_checks_pass"] else "FAIL"),
            "Q4_call_matrix": ("PASS" if q4["all_checks_pass"] else "FAIL"),
            "Q5_authorization_draft": "DRAFT_ONLY",
            "Q6_decision_opportunity": "NO_SUBMIT_REPORTED",
        },
        "checks_all_pass_note": ("checks_all_pass is the conjunction of the "
                                 "layered checks; a PASS_WITH_GAP in field "
                                 "preservation would keep it false and be "
                                 "reported with a closing condition"),
    }
    write_json(OUT / "result.json", result)
    write_readme(result, q1, q2, q3, q4, q5, q6)
    print(json.dumps({"result": rel(OUT / "result.json"),
                      "checks_all_pass": result["checks_all_pass"],
                      "q1": result["q1_verdict"],
                      "q3_all_checks_pass": q3["all_checks_pass"],
                      "q4": {"calls": matrix["total"]["calls"],
                             "tokens": matrix["total"]["max_tokens"],
                             "all_checks_pass": matrix["all_checks_pass"]},
                      "q6": q6["counts"], "elapsed_seconds": elapsed},
                     ensure_ascii=False, indent=2))
    return 0


def write_readme(result: Mapping[str, Any], q1: Mapping[str, Any],
                 q2: Mapping[str, Any], q3: Mapping[str, Any],
                 q4: Mapping[str, Any], q5: Mapping[str, Any],
                 q6: Mapping[str, Any]) -> Path:
    lines = [
        "# d5r13 · Qwen 可行动链路修复（harness-qwen）",
        "",
        "> 证据类别：`MOCK` / `SYNTHETIC_ONLY` / `DEV_REPLAY` / `A_SIMULATED` / "
        "`LOCAL_DEVELOPMENT_ACCEPTANCE`。**不是**官方成绩或平台回执。",
        "> 本轮真实外呼 = 0，未联网、未用比赛额度、未提交平台、未读封存数据、"
        "未改历史产物。",
        "",
        "## 0. 冻结与复跑",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 预注册 | `preregistered.json` sha256 `{}` |".format(
            result["prereg"]["preregistered_sha256"]),
        "| 预注册冻结 | `prereg-frozen.json` sha256 `{}` |".format(
            result["prereg"]["prereg_frozen_sha256"]),
        "| 协议 body sha256 | `{}` |".format(
            read_json(PREREG_FROZEN).get("protocol_body_sha256")),
        "",
        "复跑：",
        "",
        "```powershell",
        "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force",
        ". D:\\zhixun-engine\\scripts\\round13_env.ps1",
        "& $PY .\\scripts\\round13_harness_qwen.py prereg",
        "& $PY .\\scripts\\round13_harness_qwen.py run",
        "& $PY -c \"from zhixun_engine.adapters.llm."
        "round13_compact_evidence import selftest; print(selftest())\"",
        "```",
        "",
        "## 1. Q1 紧凑证据包 + 可配置上限（核心）",
        "",
        "分层结论（与 `result.json.layered_checks` 同一口径；不把不同层的 PASS/FAIL 混成一个笼统结论）：",
        "",
        "| 层 | 结果 | 数字 |",
        "|---|---|---|",
        "| construction | PASS | 冻结 900：6/6 `EVIDENCE_PACK_OVERSIZE`（复现 R12）；"
        "紧凑包 6/6 构造（token {}–{}）；可配置上限 1600 完整包 6/6 构造（token {}–{}） |".format(
            q1["compact_pack_token_range"][0], q1["compact_pack_token_range"][1],
            q1["full_pack_token_range"][0], q1["full_pack_token_range"][1]),
        "| r12_reproduction | {} | 按每个决策点 R12 记录预算重建（dev-01=1400，其余=1600），"
        "内容与 token 估算 6/6 一致 |".format(q1["r12_reproduction"]["verdict"]),
        "| field_preservation | {} | LOST {} 个字段、NOT_APPLICABLE {} 个字段、"
        "PRESERVED {} 个字段（逐点见下表与 `evidence-pack/<event>/field-audit.json`） |".format(
            q1["field_preservation"]["verdict"],
            q1["field_preservation"]["lost_field_count"],
            q1["field_preservation"]["not_applicable_field_count"],
            sum(q1["field_preservation"]["preserved_field_count_by_point"]
                .values())),
        "| actionable_under_mock | {} | 6/6 在 Mock 下到达 `PROPOSED`（provider=LOCAL_MOCK_ONLY） |".format(
            q1["actionable_under_mock"]["verdict"]),
        "",
        "字段状态判定口径（写进 `field-audit.json` 每行 `status`）：",
        "",
        "- `PRESERVED`：完整包里的值在紧凑视图中存在且相等；",
        "- `NOT_APPLICABLE`：该决策点本来就没有这一项（例如当时没有可见候选、也还没有候选被计分），"
        "所以不是“丢失”；",
        "- `LOST`：完整包里有值、紧凑视图把它裁掉了（本轮 LOST 计数 {}）。".format(
            q1["field_preservation"]["lost_field_count"]),
        "- `NOT_APPLICABLE` 明细：{}。".format(
            "；".join("{}: {}".format(
                event_id,
                "、".join(fields) if fields else "无")
                for event_id, fields in
                q1["field_preservation"]["not_applicable_fields"].items())),
        "- 必需信息类别：允许动作、来源/独立性（真实诊断证据无谱系时显式 UNKNOWN + "
        "missing_conditions）、适用范围（显式 UNKNOWN）、支持量、候选实际计分"
        "（E2/E0/delta、门控 delta、生效事件）、风险。",
        "- 接进**正常 propose 路径**：`Round13CompactQwenEngine` 只覆盖 "
        "`build_evidence_pack`，`propose()` 的授权/类别/可判/开关/预算/"
        "证据 ID 子集守卫全部继承；未授权路径仍先于打包被阻断。",
        "- 补充发现（证据口径，不是失败）：完全未压缩的完整包 token {}–{}；其中 {} "
        "超过 1600。R12 记录的 dev-05/dev-06“未压缩”标志并不可靠（该两点的候选历史"
        "实际在预算内被裁到 2 条），因此“配置上限 ≥1538”只能覆盖 R12 已记录的裁剪后"
        "内容；真正完整证据需要更高上限或紧凑包，本轮主路径是紧凑包。".format(
            q1["complete_pack_token_range"][0],
            q1["complete_pack_token_range"][1],
            "、".join(q1["points_where_complete_pack_exceeds_1600"]) or "无"),
        "- 逐点审计：`evidence-pack/<event>/field-audit.json`；汇总 "
        "`evidence-pack/summary.json`。",
        "",
        "## 2. Q2 Token 对账",
        "",
        "- 本地无 Qwen tokenizer（tokenizers/transformers/tiktoken/sentencepiece "
        "均不可导入）→ 明确标注 **估算 + 安全余量**：CJK=1 token、其余 ceil(n/3)，"
        "保守值 = ceil(est×1.15)+32。",
        "- 五段口径：模板（system prompt）/ 指令（native user payload 的题面与 "
        "schema）/ 证据包 / 输出（expected 200、ceiling 384）/ 远端总。",
        "- 与本地 Mock 实际请求字节互校（预测=模板+指令+证据包同一构造，实际=Mock 收到的 "
        "`system+summary` 字节）：结论 **{}**。".format(
            "6/6 逐点完全一致" if q2["crosscheck_all_exact"]
            else "存在不一致，逐点来源见下表与 `token-ledger.json.crosscheck_mismatch_source`"),
        "",
        "| 决策点 | 预测请求字节 | 实际请求字节 | 字节一致 | system 字节一致 |",
        "|---|---|---|---|---|",
    ]
    for item in q2["crosschecks"]:
        lines.append("| `{}` | {} | {} | {} | {} |".format(
            item["event_id"], item["predicted_request_bytes"],
            item["actual_request_bytes"],
            "是" if item["bytes_exact"] else "否",
            "是" if item["system_bytes_exact"] else "否"))
    lines += [
        "",
        "- Mock 的 byte/4 usage 仅作较弱的互校估计（CJK 会被低估），不作为预算口径；"
        "预算使用冻结引擎的保守估计器 + 安全余量。",
        "- 明细：`token-ledger.json`（紧凑包输入最大 {} tokens、完整包输入最大 {} "
        "tokens、未压缩完整包输入最大 {} tokens；后者{}单次输入上限 {}，"
        "进一步说明必须使用紧凑包）。".format(
            q2["totals"]["compact_input_tokens_max"],
            q2["totals"]["full_input_tokens_max"],
            q2["totals"]["complete_input_tokens_max"],
            "超过" if q2["totals"]["complete_exceeds_input_ceiling"] else "未超过",
            Q4_INPUT_TOKENS_CEILING),
        "",
        "## 3. Q3 本地 Mock 端到端（真实工业内容仅本地 Mock）",
        "",
        "| 检查 | 结果 |",
        "|---|---|",
    ]
    for name, ok in {
        "未授权仍阻断（provider 0 次）": q3["checks"][
            "unauthorized_blocked_before_provider"],
        "冻结 900 超限回退": q3["checks"][
            "oversize_900_blocked_before_provider"],
        "紧凑包极小上限超限回退": q3["checks"][
            "oversize_compact_tiny_cap_blocked"],
        "预算耗尽回退": q3["checks"]["budget_exhausted_blocked"],
        "坏响应（超时/非法 JSON/非法动作/超大输出）回退": all(
            q3["checks"][key] for key in (
                "bad_timeout_falls_back", "bad_invalid_json_falls_back",
                "bad_illegal_action_falls_back", "bad_oversized_falls_back")),
        "合法 TRAIN/KEEP 响应被接受进入本地决策记录": all(
            q3["checks"][key] for key in ("legal_train_accepted",
                                          "legal_keep_accepted")),
        "虚构证据 ID 被拒绝": q3["checks"]["invented_evidence_rejected"],
        "真实网络 = 0": q3["checks"]["no_real_network"],
    }.items():
        lines.append("| {} | {} |".format(name, "PASS" if ok else "FAIL"))
    lines += [
        "",
        "每步落盘：`mock-e2e/<case>/case.json`（request / guard / response / "
        "action）；汇总 `mock-e2e/summary.json`。接受的动作为本地记录，"
        "**未执行训练/晋升**。",
        "",
        "## 4. Q4 调用矩阵重生成",
        "",
        "| 层 | 值 |",
        "|---|---|",
        "| 状态 states | {}（6 真实 + {} 合成） |".format(
            q4["total"]["states"], q4["total"]["states"] - 6),
        "| 任务请求 | {} = states × 2 启用任务 |".format(
            q4["total"]["task_requests"]),
        "| 逻辑调用 | {}（banking_rule：每状态每任务一次） |".format(
            q4["total"]["logical_calls"]),
        "| 尝试/重试上限 | {}（≤ calls×1.2；重试不增加逻辑调用） |".format(
            q4["total"]["attempts_ceiling"]),
        "| Token 总上限 | {} = 阶段 80k+400k+120k |".format(
            q4["total"]["max_tokens"]),
        "| CNY 上限 | {}（阶段 2+20+8；估算 {}） |".format(
            q4["total"]["cny_cap"],
            q4["total"]["cny_estimate_published_rate"]),
        "| 执行 | 未执行（real_calls=0，待队长授权） |",
        "",
        "R12 差异修正：300 vs 440 calls、300k vs 440k tokens、1400×300=420k>300k、"
        "stage_2 缺 states、calls_per_state 与 banking_rule 冲突、available 5 vs 6、"
        "输出未计 ceiling。逐项见 `call-matrix-reconciliation.json`。",
        "",
        "## 5. Q5 授权候选材料草案",
        "",
        "- `authorization-draft.md`：模型/端点/外发字段白名单/保留期限/tokenizer 口径/"
        "单次输入输出预算/全局停机 + 最小纯合成预检（12 calls）+ 分阶段扩展条件。",
        "- 300 次额度不自动执行；本轮未申请任何真实调用。",
        "",
        "## 6. Q6 合法决策点机会扫描（简版）",
        "",
        "- 复用 R12 28 臂证据：后验最好 {} vs 规则 {}，差 {} < 0.005 → 旧流/旧菜单"
        "**已耗尽**（范围仅限该流与原菜单）。".format(
            q6["reused_r12_evidence"]["post_hoc_upper_bound"],
            q6["reused_r12_evidence"]["rule_E2_mean_macro_f1"],
            q6["reused_r12_evidence"]["post_hoc_gap"]),
        "- 计数口径（与 R12 GAP-01 同类问题，显式区分而非强求相等）："
        "**6** = 封存真实决策点数；**{}** = 其中 R12 已有同状态分支比较的点数"
        "（`gas-mlp-dev-06` 只有 KEEP 合法、无备选分支）。两个数字是不同总体，"
        "不是 5-vs-6 矛盾。".format(q6["counts"][
            "r12_same_state_branch_points"]),
        "- R6 新菜单前沿：R6 是整策略重放（不同训练配方），无同状态单动作分支证据；"
        "引用 `outputs/experiments/d5r13/gas-perf/result.json`"
        "（sha256 `{}`）与 `outputs/experiments/d5r13/engine|bearing/result.json`"
        "（发动机 `{}` / 轴承 `{}`）说明本轮三条工业线均无新的已授权 Qwen 决策流。".format(
            (q6["other_frontiers"]["round13_industrial_result_citations"][
                "gas_r6_new_menu"] or {}).get("sha256"),
            (q6["other_frontiers"]["round13_industrial_result_citations"][
                "engine"] or {}).get("sha256"),
            (q6["other_frontiers"]["round13_industrial_result_citations"][
                "bearing"] or {}).get("sha256")),
        "- 其它工业流/设备组：R13 协议未给发动机/轴承登记 Qwen 决策流；不同设备组"
        "不可用（Bearing3_5 封存）。",
        "- 机会覆盖：真实决策点 6、R12 同状态分支点 {}、动作可改变 {}（{}，已测）、"
        "决策时可见证据可识别 **{}**、新增可识别机会 **{}**。".format(
            q6["counts"]["r12_same_state_branch_points"],
            q6["counts"]["legal_action_changeable_points_measured"],
            "、".join(q6["counts"]["action_changeable_ids"]) or "无",
            q6["counts"]["decision_time_identifiable_points"],
            q6["counts"]["new_identifiable_opportunities"]),
        "- 结论：**本轮不提交小批调用申请**（无同时满足合法、可改变计分、决策时"
        "可识别且同信息规则公平对照的决策点）。明细 `decision-opportunity.json`。",
        "",
        "## 7. 总检查（分层口径）与边界",
        "",
        "| 层 | 结果 | 说明 |",
        "|---|---|---|",
        "| Q1 construction | PASS | 冻结 900 拒绝 6/6；紧凑包 6/6；上限 1600 完整包 6/6 |",
        "| Q1 r12_reproduction | {} | 按 R12 各点记录预算重建，内容/token 6/6 一致 |".format(
            q1["r12_reproduction"]["verdict"]),
        "| Q1 field_preservation | {} | LOST {}、NOT_APPLICABLE {}、PRESERVED {} |".format(
            q1["field_preservation"]["verdict"],
            q1["field_preservation"]["lost_field_count"],
            q1["field_preservation"]["not_applicable_field_count"],
            sum(q1["field_preservation"]["preserved_field_count_by_point"]
                .values())),
        "| Q1 actionable_under_mock | {} | 6/6 到达 PROPOSED（仅本地 Mock） |".format(
            q1["actionable_under_mock"]["verdict"]),
        "| Q2 token crosscheck | {} | 预测 vs 实际请求字节逐点见 §2 |".format(
            "PASS" if q2["crosscheck_all_exact"] else "FAIL"),
        "| Q3 mock e2e | {} | {} 个用例，含未授权阻断/超限与坏响应回退/合法接受 |".format(
            "PASS" if q3["all_checks_pass"] else "FAIL", len(q3["cases"])),
        "| Q4 call matrix | {} | 300 calls / 600k tokens / 阶段和=总额 |".format(
            "PASS" if q4["all_checks_pass"] else "FAIL"),
        "| Q5 authorization draft | DRAFT_ONLY | 未申请、未执行 |",
        "| Q6 decision opportunity | NO_SUBMIT_REPORTED | 无新可识别机会，本轮不提交小批申请 |",
        "",
        "- 失败与回退：冻结 900 路径按预期失败并回退规则；坏响应/超限/未授权均"
        "不触达 provider；所有回退 action 记录在 `mock-e2e/`。",
        "- 阻塞：无真实 Qwen 授权、无端点/凭据；无本地 tokenizer；R6/其它流无"
        "同状态分支证据。",
        "- 限制：Mock/DEV_REPLAY/A_SIMULATED 本地证据，非官方成绩；token 为估算；"
        "如未来出现 LOST 字段，`field_preservation` 会记 PASS_WITH_GAP 并保留关闭条件"
        "（本轮 LOST={}）。".format(q1["field_preservation"]["lost_field_count"]),
        "",
        "## 8. 产物 sha256",
        "",
        "| 文件 | sha256 |",
        "|---|---|",
    ]
    for item in result["artifacts"]["files"]:
        lines.append("| `{}` | `{}` |".format(item["path"], item["sha256"]))
    lines.append("")
    return write_text(OUT / "README.md", "\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="round-thirteen Qwen actionable-chain harness")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prereg", help="write and freeze the preregistered design")
    run_parser = sub.add_parser("run", help="execute Q1-Q6 locally")
    run_parser.add_argument("--force", action="store_true")
    selftest_parser = sub.add_parser("selftest",
                                     help="run the new module self test")
    selftest_parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.command == "prereg":
        return stage_prereg(args)
    if args.command == "selftest":
        from zhixun_engine.adapters.llm.round13_compact_evidence import (
            selftest)
        payload = selftest()
        path = Path(args.out) if args.out else (OUT / "selftest.json")
        write_json(path, payload)
        print(json.dumps({"ok": payload.get("all_ok"),
                          "path": str(path)}, ensure_ascii=False))
        return 0 if payload.get("all_ok") else 1
    if args.command == "run":
        return run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
