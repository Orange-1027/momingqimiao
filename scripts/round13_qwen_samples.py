#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Round-13 Qwen trainable sample library builder / auditor.

Owner: qwen-samples (shared task-5).  Output root:
``outputs/experiments/d5r13/qwen-samples``.

Stages
------
freeze : hash the authored preregistered.json + every source file, write prereg-frozen.json
build  : build S1 decision cases, S2 evidence-understanding samples, S3 action-preference
         pairs and S4 pure-synthetic extensions; freeze splits; write JSONL + index
audit  : level-by-level counts, near-duplicate audit, 20-30 spot checks
report : coverage-gaps.json, result.json, README.md
verify : re-check sample sha256, split leakage, label replay and S4 determinism

Hard boundaries (see preregistered.json): no network, no GPU, no real LLM call, no Qwen
post-training/SFT/LoRA, no edit of shared src or historical outputs.  All figures come
from local on-disk records referenced in preregistered.json; synthetic figures come from
the frozen local generator below and are labelled SYNTHETIC_ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiments" / "d5r13" / "qwen-samples"
PREREG = OUT / "preregistered.json"
FROZEN = OUT / "prereg-frozen.json"
SAMPLES = OUT / "samples"
INDEX = OUT / "index.json"
SPLITS = OUT / "splits.json"
AUDIT = OUT / "quality-audit.json"
REPORT = OUT / "result.json"
GAPS = OUT / "coverage-gaps.json"
README = OUT / "README.md"
BUILD_SUMMARY = OUT / "build-summary.json"
GEN_SPEC = SAMPLES / "s4" / "generator_spec.json"
EVIDENCE_MODULE = ROOT / "src" / "zhixun_engine" / "adapters" / "llm" / "research_evidence.py"

SPLIT_SALT = "zxe-r13-qwen-samples-split-salt-v1"
SYNTH_SEED_BASE = 20261114
TASK_ROUND = "d5r13"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canon(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def sha_json(value) -> str:
    return hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def abs_path(rel: str) -> Path:
    return ROOT / rel.replace("\\", "/")


def load_json(rel_or_path) -> dict:
    path = abs_path(rel_or_path) if isinstance(rel_or_path, str) else Path(rel_or_path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return sha_text(text)


def write_jsonl(path, rows) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        lines.append(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")))
    text = "\n".join(lines) + ("\n" if lines else "")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return sha_text(text)


def read_jsonl(path) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rel_of(path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load_research_evidence():
    spec = importlib.util.spec_from_file_location("zxe_research_evidence", EVIDENCE_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RE = load_research_evidence()


def evidence_record(evidence_id, source, frontier, *, independence="UNKNOWN",
                    support_n=None, support_min=1, applicability_domain=(),
                    known=True, missing_conditions=(), claim=None, subject=None,
                    source_detail=None, summary=None, value=None) -> dict:
    """Build a schema-valid EvidenceRecord dict through the frozen module type."""
    record = RE.EvidenceRecord(
        evidence_id=evidence_id, source=source, emergence_frontier=int(frontier),
        independence=independence, support_n=support_n,
        support_min_required=int(support_min),
        applicability_domain=tuple(applicability_domain), known=bool(known),
        missing_conditions=tuple(missing_conditions), claim=claim, subject=subject,
        source_detail=source_detail, summary=summary, value=value)
    problems = record.errors()
    if problems:
        raise SystemExit("invalid evidence record {}: {}".format(evidence_id, problems))
    return record.to_dict()


def candidate_record(candidate_id, *, parent_sha=None, preset_id=None,
                     normalised_gain=None, main_risk=None, effective_event=None,
                     scored_coverage_events=(), rolled_back=False, cpu_seconds=None,
                     recorded_at_event=0, applicability_domain=(), known=True,
                     missing_conditions=(), summary=None) -> dict:
    record = RE.CandidateRecord(
        candidate_id=candidate_id, parent_artifact_sha256=parent_sha,
        preset_id=preset_id, normalised_gain=normalised_gain, main_risk=main_risk,
        effective_event=effective_event,
        scored_coverage_events=tuple(int(item) for item in scored_coverage_events),
        rolled_back=bool(rolled_back), cpu_seconds=cpu_seconds,
        recorded_at_event=int(recorded_at_event),
        applicability_domain=tuple(applicability_domain), known=bool(known),
        missing_conditions=tuple(missing_conditions), summary=summary)
    problems = record.errors()
    if problems:
        raise SystemExit("invalid candidate record {}: {}".format(candidate_id, problems))
    return record.to_dict()


def split_for_group(group: str) -> str:
    """Frozen split assignment.  Real groups are fixed, synthetic groups hash-sorted."""
    real = {
        "gas-fd1e08b2": "train",
        "engine-98ec6e30": "validation",
        "bearing-c7d819fc": "blind",
    }
    if group in real:
        return real[group]
    return SYNTH_SPLITS[group]


# ---------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------
def expand_source_manifest(prereg: dict):
    manifest = []
    for source in prereg.get("sources") or []:
        source_id = source["source_id"]
        root = ROOT / source["root"]
        rels = set()
        for rel in source.get("files") or []:
            rels.add(rel)
        for pattern in source.get("plus_globs") or []:
            for path in sorted(root.glob(pattern)):
                rels.add(path.relative_to(root).as_posix())
        if not rels:
            raise SystemExit("source {} has no files".format(source_id))
        for rel in sorted(rels):
            path = root / rel
            if not path.is_file():
                raise SystemExit("missing source file: {}".format(rel_of(path)))
            manifest.append({
                "source_id": source_id,
                "path": (source["root"].rstrip("/") + "/" + rel).replace("\\", "/"),
                "sha256": sha_file(path),
                "bytes": path.stat().st_size,
            })
    return manifest


def verify_frozen_prereg():
    if not PREREG.is_file():
        raise SystemExit("preregistered.json missing; author it before freeze")
    if not FROZEN.is_file():
        raise SystemExit("prereg-frozen.json missing; run --stage freeze first")
    prereg_sha = sha_file(PREREG)
    frozen = load_json(FROZEN)
    if frozen.get("preregistered_sha256") != prereg_sha:
        raise SystemExit("preregistered.json changed after freeze; refuse to build")
    current = expand_source_manifest(load_json(PREREG))
    recorded = frozen.get("source_manifest") or []
    if sha_json(current) != sha_json(recorded):
        changed = []
        old = {item["path"]: item["sha256"] for item in recorded}
        for item in current:
            if old.get(item["path"]) != item["sha256"]:
                changed.append(item["path"])
        raise SystemExit("source drift after freeze: {}".format(changed[:5]))
    return frozen


def stage_freeze():
    if not PREREG.is_file():
        raise SystemExit("preregistered.json missing")
    prereg = load_json(PREREG)
    prereg_sha = sha_file(PREREG)
    manifest = expand_source_manifest(prereg)
    doc = {
        "schema": "zxe-r13-qwen-samples-prereg-frozen/1.0",
        "round": 13,
        "track": "qwen",
        "shared_task": "task-5",
        "owner": "qwen-samples",
        "preregistered_path": rel_of(PREREG),
        "preregistered_sha256": prereg_sha,
        "frozen_at": now_utc(),
        "generator_script": {
            "path": rel_of(Path(__file__).resolve()),
            "sha256_at_freeze": sha_file(Path(__file__).resolve()),
        },
        "source_manifest_count": len(manifest),
        "source_manifest_sha256": sha_json(manifest),
        "source_manifest": manifest,
        "boundaries": prereg.get("boundaries"),
        "split_rule_sha256": sha_json(prereg.get("split_rules")),
        "rule": "prereg frozen before any sample is generated; every build stage verifies this digest and the source manifest",
    }
    if FROZEN.is_file():
        old = load_json(FROZEN)
        if old.get("preregistered_sha256") != prereg_sha:
            raise SystemExit("prereg changed after freeze; refusing to overwrite the frozen record")
        print("freeze already recorded: {} ({})".format(
            rel_of(FROZEN), old.get("preregistered_sha256")))
        return old
    write_json(FROZEN, doc)
    print("frozen prereg sha256={} sources={} -> {}".format(
        prereg_sha, len(manifest), rel_of(FROZEN)))
    return doc


# ---------------------------------------------------------------------------
# Source loading
# ---------------------------------------------------------------------------
def load_sources() -> dict:
    sources = {}
    sources["r12_cf"] = load_json("outputs/experiments/d5r12/decision-probe/counterfactuals.json")
    sources["r12_result"] = load_json("outputs/experiments/d5r12/decision-probe/result.json")
    sources["r12_pack_analysis"] = load_json(
        "outputs/experiments/d5r12/decision-probe/packs/analysis.json")
    sources["r12_pack_index"] = load_json(
        "outputs/experiments/d5r12/decision-probe/packs/index.json")
    sources["r12_packs"] = {}
    for event in sources["r12_cf"]["decision_points"]:
        sources["r12_packs"][event] = load_json(
            "outputs/experiments/d5r12/decision-probe/packs/decision_points/{}.json".format(event))
    sources["r13_gas"] = load_json("outputs/experiments/d5r13/gas-perf/result.json")
    sources["r13_gas_prereg"] = load_json("outputs/experiments/d5r13/gas-perf/preregistered.json")
    sources["engine"] = load_json("outputs/experiments/d5r13/engine/result.json")
    sources["engine_accept"] = load_json("outputs/experiments/d5r13/engine/runs/accept/result.json")
    sources["engine_cands"] = load_json("outputs/experiments/d5r13/engine/candidates/index.json")
    sources["bearing"] = load_json("outputs/experiments/d5r13/bearing/result.json")
    sources["r9"] = load_json("outputs/experiments/d5r9/harness/comparison-final.json")
    sources["r11_engine"] = load_json("outputs/experiments/d5r11/engine/result.json")
    sources["protocol"] = load_json("outputs/experiments/d5r13/protocol/protocol.json")
    return sources


# ---------------------------------------------------------------------------
# S1: gas R12 six real dev decision points
# ---------------------------------------------------------------------------
R12_EVIDENCE_MAP = [
    ("-perf.macro_f1", "performance_level", "diagnosis"),
    ("-perf.class_support", "class_support", "diagnosis"),
    ("-perf.class4_metrics", "class4_metrics", "diagnosis"),
    ("-perf.class1_metrics", "class1_metrics", "diagnosis"),
    ("-perf.confusion_pairs", "confusion_pairs", "diagnosis"),
    ("-trigger.hint", "trigger_hint", "event_history"),
    ("-drift.input_summary", "input_drift", "drift"),
]


def r12_pack_records(event: str, pack: dict):
    """Reconstruct record-level evidence from the frozen R12 pack payload.

    The packs were saved from the frozen builder: the payload carries evidence ids
    and values but no per-record source/independence/frontier/support metadata
    (packs/analysis.json records 0 of 7 ids with such metadata), so every
    reconstructed record is explicit UNKNOWN with the missing condition named.
    """
    inner = pack.get("pack") or {}
    ids = list(inner.get("evidence_ids") or [])
    records = []
    for evidence_id, claim, source in R12_EVIDENCE_MAP:
        if not any(item.endswith(evidence_id) for item in ids):
            continue
        value = None
        if claim == "performance_level":
            value = {"E2": inner.get("performance", {}).get("E2"),
                     "E0_static": inner.get("performance", {}).get("E0_static"),
                     "delta": inner.get("performance", {}).get("delta")}
        elif claim == "class_support":
            value = inner.get("performance", {}).get("class_support")
        elif claim == "class4_metrics":
            value = {key: inner.get("performance", {}).get(key) for key in
                     ("class4_precision", "class4_recall", "class4_false_alarm_rate")}
        elif claim == "class1_metrics":
            value = {"class1_recall": inner.get("performance", {}).get("class1_recall")}
        elif claim == "confusion_pairs":
            value = inner.get("performance", {}).get("misclassification")
        elif claim == "trigger_hint":
            value = inner.get("trigger_hint")
        elif claim == "input_drift":
            value = inner.get("input_drift")
        records.append(evidence_record(
            evidence_id, source, int(inner.get("event_index") or 0),
            independence="UNKNOWN", support_n=None, support_min=1,
            known=True, missing_conditions=(),
            claim=claim, subject="{}::{}".format(event, claim),
            source_detail="reconstructed from frozen R12 pack payload (audit_override)",
            summary="pack payload value; per-record lineage metadata absent from the frozen pack",
            value=value))
    return records


def build_s1_gas_r12(ctx: dict):
    cf = ctx["sources"]["r12_cf"]
    analysis = ctx["sources"]["r12_pack_analysis"]["per_decision_point"]
    cases = []
    raw = 0
    for event in sorted(cf["decision_points"]):
        point = cf["decision_points"][event]
        pack_doc = ctx["sources"]["r12_packs"][event]
        inner = pack_doc.get("pack") or {}
        dti = pack_doc.get("decision_time_inputs") or {}
        point_audit = analysis.get(event) or {}
        event_index = int(point.get("arrival_order") or inner.get("event_index") or 0)
        parent = dict(dti.get("row_model_sha256") or {})
        budget = dict(inner.get("budget_remaining") or {})
        records = r12_pack_records(event, pack_doc)
        allowed = ["KEEP"] + ["TRAIN:" + preset for preset in RE.PRESETS]
        action_records = {}
        raw += 1 + len(records)  # decision-point record + pack file
        for action_id in sorted(point.get("actions") or {}):
            outcome = point["actions"][action_id]
            raw += 1
            if outcome.get("available") is False:
                action_records[action_id] = {
                    "action_id": action_id,
                    "legal": True,
                    "executed": False,
                    "available": False,
                    "unavailable_reason": outcome.get("reason"),
                    "exclusion": "E3_RESULT_UNAVAILABLE",
                }
                continue
            action_records[action_id] = {
                "action_id": action_id,
                "legal": True,
                "executed": True,
                "arm_id": outcome.get("arm_id"),
                "endpoint": {
                    "metric": "E2_mean_macro_f1",
                    "value": outcome.get("E2_mean_macro_f1"),
                    "worst_batch_E2": outcome.get("worst_batch_E2"),
                    "delta_vs_keep": outcome.get("delta_vs_keep"),
                },
                "candidate_training": {
                    "n_train_steps": outcome.get("n_train_steps"),
                    "cpu_seconds": outcome.get("cpu_seconds"),
                },
                "gate_decisions": outcome.get("gate_decisions") or [],
                "rollback": False,
                "risk": {"failed_gate_conditions": sorted({
                    condition for item in (outcome.get("gate_decisions") or [])
                    for condition in ((item.get("gate_delta") or {}).get("failed") or [])
                })},
                "cost": {"cpu_seconds": outcome.get("cpu_seconds")},
                "exclusion": None,
            }
        executed = [item for item in action_records.values() if item["executed"]]
        if not executed:
            scope = "UNOBSERVED"
        elif len(executed) >= 2:
            scope = "FULL"
        else:
            scope = "PARTIAL"
        state = {
            "stream_id": "gas-dev6-r12",
            "event_id": event,
            "event_index": event_index,
            "data_frontier": [item.get("event_id") for item in (inner.get("event_history") or [])],
            "parent_model_sha256": parent,
            "unit_id": "gas.batch{}".format(int(event.rsplit("-", 1)[-1]) + 2),
            "condition_set": ["gas-dev6-s1-data-timing"],
            "budget": budget,
        }
        state_key = sha_json({
            "task_family": "gas",
            "stream_id": state["stream_id"],
            "event_index": event_index,
            "data_frontier": state["data_frontier"],
            "parent_model_sha256": parent,
            "evidence_ids": [item["evidence_id"] for item in records],
            "budget": budget,
        })
        case = {
            "case_id": "s1-gas-r12-{}".format(event.replace("gas-mlp-", "")),
            "kind": "decision_case",
            "task_family": "gas",
            "evidence_class": "A_SIMULATED / DEV_REPLAY",
            "source": {
                "source_id": "R12_DECISION_PROBE",
                "root": "outputs/experiments/d5r12/decision-probe",
                "records": [
                    {"path": "outputs/experiments/d5r12/decision-probe/counterfactuals.json",
                     "locator": "decision_points/{}".format(event)},
                    {"path": "outputs/experiments/d5r12/decision-probe/packs/decision_points/{}.json".format(event),
                     "sha256": pack_doc.get("pack_sha256")},
                ],
            },
            "state_key_sha256": state_key,
            "state": state,
            "visible_evidence": {
                "pack_schema": inner.get("evidence_class") and "zxe-live-qwen-evidence/2.0" or None,
                "pack_path": "outputs/experiments/d5r12/decision-probe/packs/decision_points/{}.json".format(event),
                "pack_sha256": pack_doc.get("pack_sha256"),
                "pack_token_estimate": pack_doc.get("pack_token_estimate"),
                "evidence_ids": [item["evidence_id"] for item in records],
                "evidence_records": records,
                "required_field_audit": {
                    "required_field_count": point_audit.get("required_field_count"),
                    "required_field_loss_rate": point_audit.get("required_field_loss_rate"),
                    "unavailable_required_fields": point_audit.get("unavailable_required_fields") or [],
                    "unavailable_classes": point_audit.get("unavailable_classes") or [],
                    "evidence_ids_with_independence_metadata":
                        point_audit.get("evidence_ids_with_source_independence_frontier_support_metadata"),
                },
                "candidate_history": (inner.get("candidate_history") or {}).get("candidates") or [],
                "judgeable": dti.get("judgeable"),
                "n_samples": dti.get("n_samples"),
            },
            "allowed_actions": allowed,
            "executed_actions": [action_records[key] for key in sorted(action_records)],
            "rule_action_baseline": {
                "decision": (point.get("current_rule_action") or {}).get("decision"),
                "preset_id": (point.get("current_rule_action") or {}).get("preset_id"),
                "reason_code": (point.get("current_rule_action") or {}).get("reason_code"),
                "note": "baseline only; never a supervision label",
            },
            "comparable_scope": scope,
            "evaluation_only": {
                "post_hoc_best_action": point.get("post_hoc_best_action"),
                "post_hoc_best_is_rule_action": point.get("post_hoc_best_is_rule_action"),
                "train_masked_reason": point.get("train_masked_reason"),
                "counterfactual_scope": point.get("counterfactual_scope"),
            },
            "group": "gas-fd1e08b2",
            "exclusion": None,
        }
        cases.append(case)
    return cases, raw


# ---------------------------------------------------------------------------
# S1: gas R13 fifteen full streams
# ---------------------------------------------------------------------------
def gas_run(arm: dict) -> dict:
    run_dir = abs_path(arm["run_dir"])
    summary = load_json(run_dir / "gas-perf-run-summary.json")
    per_event = load_json(run_dir / "per_event.json")["per_event"]
    events = {}
    for row in per_event:
        event_id = row["event_id"]
        events[event_id] = load_json(run_dir / "events" / "{}.json".format(event_id))
        if "diagnosis_sha256" not in row:
            pass
    diagnosis = {}
    for row in per_event:
        event_id = row["event_id"]
        diagnosis[event_id] = load_json(run_dir / "diagnosis" / "{}.json".format(event_id))
    gates = {}
    for path in sorted((run_dir / "gates").glob("*.json")):
        record = load_json(path)
        gates[record.get("candidate_id") or path.stem] = record
    adaptation = None
    adaptation_path = run_dir / "evidence" / "initial_adaptation.json"
    if adaptation_path.is_file():
        adaptation = load_json(adaptation_path)
    return {
        "run_dir": arm["run_dir"],
        "summary": summary,
        "per_event": per_event,
        "events": events,
        "diagnosis": diagnosis,
        "gates": gates,
        "adaptation": adaptation,
    }


def event_arrival(event_id) -> int:
    text = str(event_id or "")
    if text.startswith("gas-mlp-dev-"):
        return int(text.rsplit("-", 1)[-1])
    return 0


def gas_candidate_before(candidate: dict, event_index: int) -> bool:
    trained = candidate.get("trained_after_event") or "init_fit"
    return event_arrival(trained) < event_index


def build_s1_gas_r13(ctx: dict):
    result = ctx["sources"]["r13_gas"]
    cases = []
    raw = 0
    by_state = {}
    for arm in result["arms"]:
        arm_id = arm["arm_id"]
        run = gas_run(arm)
        summary = run["summary"]
        per_event = run["per_event"]
        initial_sha = summary.get("initial_arm_sha256")
        candidates = summary.get("candidates") or {}
        promotions = summary.get("promotions") or []
        rollbacks = summary.get("rollbacks") or []
        for row in per_event:
            event_id = row["event_id"]
            event_index = int(row["arrival_order"])
            diag = run["diagnosis"][event_id]
            decision = (run["events"][event_id] or {}).get("decision") or {}
            raw += 1 + 1  # per-event record + diagnosis record
            registered_before = sorted(
                cid for cid, candidate in candidates.items()
                if gas_candidate_before(candidate, event_index))
            promotions_before = [item for item in promotions
                                 if event_arrival(item.get("decided_event_id")) < event_index]
            rollbacks_before = [item for item in rollbacks
                                if event_arrival(item.get("event_id") or item.get("decided_event_id") or "gas-mlp-dev-00") < event_index]
            budget_visible = {
                "limits": (summary.get("budget") or {}).get("limits") or {},
                "used": {
                    "candidates": len(registered_before),
                    "promotions": len(promotions_before),
                    "rollbacks": len(rollbacks_before),
                },
            }
            parent_sha = {"E0": initial_sha, "E2": row.get("E2_model_sha256")}
            evidence_records = []
            frontier = sorted([item["event_id"] for item in per_event
                               if int(item["arrival_order"]) <= event_index], key=event_arrival)
            evidence_records.append(evidence_record(
                "ev-{}-{}".format(event_id, "diag.performance"),
                "diagnosis", event_index, independence="UNKNOWN", support_n=None,
                known=True, claim="event_performance", subject=event_id,
                source_detail="outputs/experiments/d5r13/gas-perf/runs/{}/diagnosis/{}.json".format(
                    Path(arm["run_dir"]).name, event_id),
                summary="single local diagnosis source; no second bench/recheck lineage recorded",
                value={
                    "macro_f1": row["E2_primary"],
                    "static_macro_f1": row["E0_primary"],
                    "delta_macro_f1": row["delta_primary"],
                    "class4_recall": (diag.get("performance") or {}).get("class4_recall"),
                    "class1_recall": (diag.get("performance") or {}).get("class1_recall"),
                    "support": (diag.get("performance") or {}).get("support"),
                }))
            candidate_history = []
            for cid in registered_before:
                candidate = candidates[cid]
                gate = run["gates"].get(cid) or {}
                verdict = gate.get("verdict") or candidate.get("gate_verdict") or {}
                passed = str(verdict.get("decision") or "").upper() == "PASS"
                delta = ((verdict.get("detail") or {}).get("delta_macro_f1")
                         if isinstance(verdict.get("detail"), dict) else None)
                failed = []
                if isinstance(verdict.get("detail"), dict):
                    for condition in verdict["detail"].get("conditions") or []:
                        if not condition.get("satisfied", True):
                            failed.append(condition.get("id"))
                effective_event = None
                for promotion in promotions:
                    if promotion.get("candidate_id") == cid:
                        effective_event = event_arrival(promotion.get("effective_event_id"))
                candidate_history.append(candidate_record(
                    cid, parent_sha=row.get("E2_model_sha256"),
                    preset_id=(candidate.get("round12_recipe") or {}).get("preset_id")
                        if isinstance(candidate.get("round12_recipe"), dict) else None,
                    normalised_gain=delta,
                    main_risk="gate_failed:" + ",".join(failed) if failed else None,
                    effective_event=effective_event,
                    scored_coverage_events=tuple(
                        int(item["arrival_order"]) for item in per_event
                        if int(item["arrival_order"]) < event_index
                        and effective_event is not None
                        and int(item["arrival_order"]) >= effective_event),
                    rolled_back=any(item.get("candidate_id") == cid for item in rollbacks),
                    cpu_seconds=None,
                    recorded_at_event=event_index - 1,
                    applicability_domain=(),
                    known=True,
                    summary="registered gate decision: {}".format(verdict.get("reason_code") or verdict.get("decision"))))
                evidence_records.append(evidence_record(
                    "ev-{}-{}.gate".format(event_id, cid),
                    "sealed_score", event_index - 1, independence="INDEPENDENT",
                    support_n=1 if passed else None, support_min=1,
                    known=True, claim="candidate_improves" if passed else "candidate_not_improved",
                    subject="candidate.{}".format(cid),
                    source_detail="gate forward-shadow on the next sealed event",
                    summary="gate recheck measured on a separate sealed batch",
                    value={"decision": verdict.get("decision"),
                           "delta_macro_f1": delta, "failed": failed}))
            action = {
                "action_id": "{}::{}".format(arm_id, decision.get("decision")),
                "arm_id": arm_id,
                "decision": decision.get("decision"),
                "preset_id": decision.get("preset_id"),
                "reason_code": decision.get("reason_code"),
                "source": decision.get("source"),
                "legal": True,
                "executed": True,
                "qwen_menu_legal": bool(decision.get("preset_id") in (
                    "c46-heavy-replay-calibrated", "c46-boundary-hard-calibrated",
                    "ls-invsqrt-calibrated", "wce-invsqrt-calibrated",
                    "full-layer-calibrated") and arm.get("kind") in ("control", "recipe",
                                                                     "first-round-adapt-matched",
                                                                     "first-round-adapt-matched+r6",
                                                                     "first-round-adapt-full",
                                                                     "first-round-adapt-full+r6")),
                "candidate_trained": None,
                "endpoint": {
                    "local_metric": "E2_primary_at_event",
                    "local_value": row["E2_primary"],
                    "arm_six_batch_equal_weight": arm.get("E2_six_batch_equal_weight"),
                    "arm_delta_vs_A0": arm.get("delta_vs_A0"),
                },
            }
            for cid in sorted(candidates):
                candidate = candidates[cid]
                trained = candidate.get("trained_after_event") or "init_fit"
                if event_arrival(trained) != event_index:
                    continue
                gate = run["gates"].get(cid) or {}
                verdict = gate.get("verdict") or candidate.get("gate_verdict") or {}
                failed = []
                if isinstance(verdict.get("detail"), dict):
                    for condition in verdict["detail"].get("conditions") or []:
                        if not condition.get("satisfied", True):
                            failed.append(condition.get("id"))
                effective_event = None
                for promotion in promotions:
                    if promotion.get("candidate_id") == cid:
                        effective_event = event_arrival(promotion.get("effective_event_id"))
                action["candidate_trained"] = {
                    "candidate_id": cid,
                    "candidate_sha256": candidate.get("sha256"),
                    "n_fit_samples": candidate.get("n_fit_samples"),
                    "steps_before": candidate.get("steps_before"),
                    "steps_after": candidate.get("steps_after"),
                    "gate_decision": verdict.get("decision"),
                    "gate_reason_code": verdict.get("reason_code"),
                    "gate_failed_conditions": failed,
                    "gate_metric_delta_macro_f1": (verdict.get("detail") or {}).get("delta_macro_f1")
                        if isinstance(verdict.get("detail"), dict) else None,
                    "effective_event": effective_event,
                    "rejected": str(verdict.get("decision") or "").upper() != "PASS",
                    "rolled_back": any(item.get("candidate_id") == cid for item in rollbacks),
                }
            adaptation_record = None
            if run["adaptation"] is not None and event_index == 1:
                adapted = run["adaptation"].get("adapted") or {}
                parent = run["adaptation"].get("parent") or {}
                evidence_records.append(evidence_record(
                    "ev-r13gas-{}-adapt".format(arm_id), "candidate_history", 0,
                    independence="INDEPENDENT", support_n=1, support_min=1,
                    known=True, claim="official_parent_really_updated",
                    subject="gas.official_parent.adaptation",
                    source_detail="evidence/initial_adaptation.json (real update of official weights)",
                    summary="pre-stream first-round adaptation evidence",
                    value={"parent_sha256": parent.get("sha256"),
                           "adapted_sha256": adapted.get("sha256"),
                           "fit_pool": run["adaptation"].get("fit_pool"),
                           "recipe": run["adaptation"].get("recipe")}))
                adaptation_record = {
                    "parent_sha256": parent.get("sha256"),
                    "adapted_sha256": adapted.get("sha256"),
                    "fit_pool_rows": (run["adaptation"].get("fit_pool") or {}).get("n_rows"),
                    "recipe_id": ((run["adaptation"].get("recipe") or {}).get("recipe_id")),
                    "evidence_path": arm["run_dir"] + "/evidence/initial_adaptation.json",
                }
            state = {
                "stream_id": arm_id,
                "event_id": event_id,
                "event_index": event_index,
                "data_frontier": frontier,
                "parent_model_sha256": parent_sha,
                "condition_set": ["gas-s1-data-timing", "gas-dev6"],
                "budget": budget_visible,
                "adaptation": adaptation_record,
            }
            state_key = sha_json({
                "task_family": "gas",
                "stream_id": "gas-r13-shared",
                "event_index": event_index,
                "data_frontier": frontier,
                "parent_model_sha256": parent_sha,
                "evidence_identity": sha_json([
                    {key: item.get(key) for key in
                     ("source", "emergence_frontier", "independence",
                      "known", "claim", "subject", "value")}
                    for item in evidence_records]),
                "candidate_history_identity": sha_json([
                    {key: item.get(key) for key in
                     ("candidate_id", "normalised_gain", "main_risk", "effective_event",
                      "rolled_back")}
                    for item in candidate_history]),
                "budget": budget_visible,
            })
            case = {
                "case_id": "s1-gas-r13-{}-{}".format(arm_id, event_id.replace("gas-mlp-", "")),
                "kind": "decision_case",
                "task_family": "gas",
                "evidence_class": "A_SIMULATED / DEV_REPLAY",
                "source": {
                    "source_id": "R13_GAS_PERF",
                    "root": "outputs/experiments/d5r13/gas-perf",
                    "records": [
                        {"path": arm["run_dir"] + "/per_event.json", "locator": event_id},
                        {"path": arm["run_dir"] + "/diagnosis/{}.json".format(event_id)},
                        {"path": arm["run_dir"] + "/gas-perf-run-summary.json"},
                    ],
                },
                "state_key_sha256": state_key,
                "state": state,
                "visible_evidence": {
                    "diagnosis_sha256": diag.get("diagnosis_sha256"),
                    "evidence_ids": [item["evidence_id"] for item in evidence_records],
                    "evidence_records": evidence_records,
                    "candidate_history": candidate_history,
                    "gate_records": [
                        {"candidate_id": cid,
                         "path": arm["run_dir"] + "/gates/{}.json".format(cid)}
                        for cid in sorted(run["gates"]) if cid in registered_before],
                },
                "allowed_actions": (["KEEP"] + ["TRAIN:" + preset for preset in
                                                list(RE.PRESETS) +
                                                ["c46-boundary-hard-calibrated"]]),
                "executed_actions": [action],
                "rule_action_baseline": {
                    "decision": decision.get("decision"),
                    "preset_id": decision.get("preset_id"),
                    "reason_code": decision.get("reason_code"),
                    "note": "baseline only; never a supervision label",
                },
                "comparable_scope": "PARTIAL",
                "evaluation_only": {
                    "arm_kind": arm.get("kind"),
                    "arm_group": arm.get("group"),
                    "status": arm.get("status"),
                    "config_sha256": arm.get("config_sha256"),
                    "budget_account": arm.get("budget_account"),
                    "resources": arm.get("resources"),
                    "rollbacks": rollbacks,
                    "promotions": promotions,
                },
                "group": "gas-fd1e08b2",
                "exclusion": ("E6_FAILED_CHECKS" if arm.get("status") == "FAILED_CHECKS" else None),
            }
            cases.append(case)
            by_state.setdefault(state_key, []).append(case)
    # collapse duplicated states into one case holding every executed action
    deduped = []
    for state_key in sorted(by_state):
        group = by_state[state_key]
        if len(group) == 1:
            deduped.append(group[0])
            continue
        base = dict(group[0])
        executed = []
        seen = set()
        for case in group:
            action = case["executed_actions"][0]
            key = (action.get("arm_id"), action.get("decision"), action.get("preset_id"))
            if key in seen:
                continue
            seen.add(key)
            action = dict(action)
            action["branch_arm"] = case["executed_actions"][0].get("arm_id")
            executed.append(action)
        base["executed_actions"] = executed
        base["comparable_scope"] = "FULL" if len(executed) >= 2 else "PARTIAL"
        base["case_id"] = "s1-gas-r13-state-{}".format(state_key[:16])
        base["visible_evidence"] = dict(base["visible_evidence"])
        base["visible_evidence"]["dedup_branch_cases"] = sorted(
            case["case_id"] for case in group if case is not group[0])
        base["state"]["stream_ids"] = sorted({case["state"]["stream_id"] for case in group})
        deduped.append(base)
    return deduped, raw


# ---------------------------------------------------------------------------
# S1: engine five same-parent arms at eleven decision points
# ---------------------------------------------------------------------------
ENGINE_ACTION_LABEL = {
    "C0-official-mse": "official MSE continuation (incumbent control)",
    "E-w1-machine-equal": "whole-machine equal total weight",
    "E-w2-staged-recency": "staged recency sampling",
    "E-l1-asym-over": "asymmetric over-estimation risk loss",
    "E-t1-causal-teacher": "causal-window teacher distillation",
}


def engine_checkpoint_shas(arm: dict):
    artifacts = arm.get("artifacts") or {}
    checkpoints = artifacts.get("candidate_checkpoints") or {}
    shas = {}
    for name, item in checkpoints.items():
        parts = name.split("/")
        if len(parts) == 2 and parts[1].startswith("k"):
            shas[int(parts[1][1:])] = item.get("sha256")
    return shas


def build_s1_engine(ctx: dict):
    result = ctx["sources"]["engine"]
    parent_sha = result["protocol"]["same_parent"]
    decisions = [int(item) for item in result["protocol"]["decision_points"]]
    cases = []
    raw = 0
    by_state = {}
    for arm_id in sorted(result["arms"]):
        arm = result["arms"][arm_id]
        checkpoints = engine_checkpoint_shas(arm)
        per_event = arm.get("per_event") or {}
        event_ids = sorted(per_event, key=lambda item: int(str(item).rsplit("-", 1)[-1]))
        for index, event_id in enumerate(event_ids):
            decision_point = decisions[index] if index < len(decisions) else index + 2
            model_sha = parent_sha if index == 0 else checkpoints.get(decision_point - 1)
            history = [per_event[item] for item in event_ids[:index]]
            raw += 1
            evidence_records = []
            for prior_id, prior in zip(event_ids[:index], history):
                evidence_records.append(evidence_record(
                    "ev-engine-{}-{}".format(arm_id, prior_id), "sealed_score",
                    int(str(prior_id).rsplit("-", 1)[-1]) - 1,
                    independence="INDEPENDENT", support_n=1, support_min=1,
                    known=True, claim="next_batch_error", subject=prior_id,
                    source_detail="sealed next-batch scoring of the active model",
                    summary="per-event RMSE of the model active at that event",
                    value={"rmse": prior.get("rmse"), "mae": prior.get("mae"),
                           "overestimate_rate": prior.get("overestimate_rate")}))
            budget_visible = {
                "decision_points": decisions,
                "rows_per_arm_at_each_decision_point": result["protocol"]["pooled_next_rows"],
                "same_steps_per_arm_at_each_decision_point": True,
                "remaining_decision_points": len(decisions) - index,
            }
            candidate_after = checkpoints.get(decision_point)
            action = {
                "action_id": "{}::decision_point_{}".format(arm_id, decision_point),
                "arm_id": arm_id,
                "decision": "TRAIN",
                "action_label": ENGINE_ACTION_LABEL.get(arm_id, arm_id),
                "legal": True,
                "executed": True,
                "qwen_menu_legal": False,
                "candidate_trained": {
                    "candidate_sha256": candidate_after,
                    "trained_at_decision_point": decision_point,
                    "steps_policy": "same steps per arm at each decision point (protocol)",
                },
                "endpoint": {
                    "local_metric": "next_event_rmse",
                    "local_value": per_event[event_id].get("rmse"),
                },
            }
            state = {
                "stream_id": "engine-r13-" + arm_id,
                "event_id": event_id,
                "event_index": decision_point,
                "data_frontier": event_ids[:index + 1],
                "parent_model_sha256": {"E0": parent_sha, "E2": model_sha},
                "condition_set": ["CMAPSS-dev", "FD002", "FD004"],
                "budget": budget_visible,
            }
            state_key = sha_json({
                "task_family": "engine",
                "stream_id": "engine-r13-shared",
                "event_index": decision_point,
                "data_frontier": event_ids[:index + 1],
                "parent_model_sha256": {"E0": parent_sha, "E2": model_sha},
                "evidence_ids": sorted(item["evidence_id"] for item in evidence_records),
                "budget": budget_visible,
            })
            case = {
                "case_id": "s1-engine-{}-{}".format(arm_id, event_id),
                "kind": "decision_case",
                "task_family": "engine",
                "evidence_class": "A_SIMULATED",
                "source": {
                    "source_id": "R13_ENGINE",
                    "root": "outputs/experiments/d5r13/engine",
                    "records": [
                        {"path": "outputs/experiments/d5r13/engine/result.json",
                         "locator": "arms/{}/per_event/{}".format(arm_id, event_id)},
                        {"path": "outputs/experiments/d5r13/engine/candidates/index.json"},
                    ],
                },
                "state_key_sha256": state_key,
                "state": state,
                "visible_evidence": {
                    "evidence_ids": [item["evidence_id"] for item in evidence_records],
                    "evidence_records": evidence_records,
                    "candidate_history": [],
                    "diagnosis_sha256": None,
                },
                "allowed_actions": ["KEEP", "TRAIN"],
                "executed_actions": [action],
                "rule_action_baseline": {
                    "decision": "TRAIN",
                    "action_label": ENGINE_ACTION_LABEL.get(arm_id, arm_id),
                    "note": "research-arm baseline only; never a supervision label",
                },
                "comparable_scope": "PARTIAL",
                "evaluation_only": {
                    "arm_pooled_next_rmse": (arm.get("pooled_next") or {}).get("rmse"),
                    "arm_guards": arm.get("guards"),
                    "arm_gate": arm.get("gate"),
                    "arm_cost": arm.get("cost"),
                },
                "group": "engine-98ec6e30",
                "exclusion": None,
            }
            cases.append(case)
            by_state.setdefault(state_key, []).append(case)
    deduped = []
    for state_key in sorted(by_state):
        group = by_state[state_key]
        if len(group) == 1:
            deduped.append(group[0])
            continue
        base = dict(group[0])
        executed = []
        seen = set()
        for case in group:
            action = dict(case["executed_actions"][0])
            action["branch_arm"] = action.get("arm_id")
            key = action.get("arm_id")
            if key in seen:
                continue
            seen.add(key)
            executed.append(action)
        base["executed_actions"] = executed
        base["comparable_scope"] = "FULL" if len(executed) >= 2 else "PARTIAL"
        base["case_id"] = "s1-engine-shared-state-{}".format(state_key[:16])
        base["state"]["stream_ids"] = sorted({case["state"]["stream_id"] for case in group})
        deduped.append(base)
    return deduped, raw


# ---------------------------------------------------------------------------
# S1: bearing seven same-parent arms from one pre-training state
# ---------------------------------------------------------------------------
def bearing_arm_metric(result: dict, arm_id: str):
    arm = (result.get("arms") or {}).get(arm_id) or {}
    metrics = arm.get("metrics") or {}
    return metrics.get("EIN-LOO") or {}


def build_s1_bearing(ctx: dict):
    result = ctx["sources"]["bearing"]
    parent_sha = None
    for arm_id, candidate in (result.get("candidates") or {}).items():
        parent_sha = candidate.get("parent_sha256") or parent_sha
    if parent_sha is None:
        raise SystemExit("bearing parent sha missing")
    arms = sorted(result.get("arms") or {})
    executed = []
    raw = 0
    for arm_id in arms:
        metrics = bearing_arm_metric(result, arm_id)
        guards = (result.get("guards") or {}).get(arm_id) or {}
        candidate = (result.get("candidates") or {}).get(arm_id) or {}
        raw += 1 + 1
        executed.append({
            "action_id": "bearing::" + arm_id,
            "arm_id": arm_id,
            "action_label": (candidate.get("mechanism") or arm_id),
            "legal": True,
            "executed": True,
            "qwen_menu_legal": False,
            "candidate_trained": {
                "checkpoint_sha256": (candidate.get("checkpoint") or {}).get("sha256"),
                "final_steps": candidate.get("final_steps"),
                "final_epochs": candidate.get("final_epochs"),
            },
            "endpoint": {
                "metric": "EIN-LOO whole-root WRE_RMSE (lower better)",
                "value": metrics.get("WRE_RMSE"),
                "mae": metrics.get("WRE_MAE"),
                "overestimate_rate": metrics.get("WRE_OVER"),
                "per_root": metrics.get("per_root"),
            },
            "risk": {"guards": guards,
                     "guard_summary": (result.get("guard_summary") or {}).get(arm_id)},
            "cost": {
                "train_seconds": ((result.get("arms") or {}).get(arm_id) or {}).get("train_seconds"),
                "process_cpu_seconds": ((result.get("arms") or {}).get(arm_id) or {}).get("process_cpu_seconds"),
            },
            "rollback": False,
            "exclusion": None,
        })
    domain = result.get("domain") or {}
    state = {
        "stream_id": "bearing-r13-whole-root",
        "event_id": "bearing-continuation-start",
        "event_index": 0,
        "data_frontier": (result.get("fit_pool") or {}).get("events"),
        "parent_model_sha256": {"E0": parent_sha, "E2": parent_sha},
        "condition_set": list(domain.get("supported_conditions") or []) + list(
            domain.get("out_of_domain_conditions") or []),
        "budget": {
            "steps": 881,
            "epochs": 23,
            "cpu_ceiling_official": (result.get("resources") or {}).get("cpu_ceiling_official"),
            "ram_ceiling_gib_official": (result.get("resources") or {}).get("ram_ceiling_gib_official"),
        },
        "fit_pool": result.get("fit_pool"),
        "coverage": result.get("coverage"),
    }
    state_key = sha_json({
        "task_family": "bearing",
        "stream_id": "bearing-r13-whole-root",
        "event_index": 0,
        "parent_model_sha256": parent_sha,
        "fit_pool": (result.get("fit_pool") or {}).get("sha256"),
        "condition_set": state["condition_set"],
        "budget": state["budget"],
    })
    evidence_records = [
        evidence_record("ev-bearing-fitpool", "candidate_history", 0,
                        independence="INDEPENDENT", support_n=1, support_min=1,
                        known=True, claim="fit_domain", subject="bearing.fit_pool",
                        source_detail=(result.get("fit_pool") or {}).get("path"),
                        summary="registered whole-root fit pool",
                        value={"rows": (result.get("fit_pool") or {}).get("rows"),
                               "units": (result.get("fit_pool") or {}).get("units"),
                               "events": (result.get("fit_pool") or {}).get("events"),
                               "sha256": (result.get("fit_pool") or {}).get("sha256")}),
        evidence_record("ev-bearing-domain", "diagnosis", 0,
                        independence="INDEPENDENT", support_n=1, support_min=1,
                        known=True, claim="supported_conditions", subject="bearing.condition_domain",
                        source_detail="outputs/experiments/d5r13/bearing/result.json#domain",
                        summary="supported vs out-of-domain condition sets",
                        value={"supported": domain.get("supported_conditions"),
                               "out_of_domain": domain.get("out_of_domain_conditions"),
                               "deployable_condition_field": domain.get("deployable_condition_field")}),
    ]
    case = {
        "case_id": "s1-bearing-shared-parent-state",
        "kind": "decision_case",
        "task_family": "bearing",
        "evidence_class": "A_SIMULATED",
        "source": {
            "source_id": "R13_BEARING",
            "root": "outputs/experiments/d5r13/bearing",
            "records": [{"path": "outputs/experiments/d5r13/bearing/result.json"}],
        },
        "state_key_sha256": state_key,
        "state": state,
        "visible_evidence": {
            "evidence_ids": [item["evidence_id"] for item in evidence_records],
            "evidence_records": evidence_records,
            "candidate_history": [],
            "reference_endpoints": {
                "official_static": (result.get("headline") or {}).get("official_static"),
                "existing_original_format_continuation":
                    (result.get("headline") or {}).get("existing_original_format_continuation"),
                "frozen_scale": (result.get("headline") or {}).get("frozen_scale"),
            },
            "note": "reference artifacts are not actions and must never be labelled as an action",
        },
        "allowed_actions": ["KEEP", "TRAIN(config)"],
        "executed_actions": executed,
        "rule_action_baseline": {
            "decision": "TRAIN",
            "action_label": "existing per-row continuation (A1-row-control)",
            "note": "reference baseline only; never a supervision label",
        },
        "comparable_scope": "FULL" if len(executed) >= 2 else "PARTIAL",
        "evaluation_only": {
            "decision": result.get("decision"),
            "domain": domain,
            "per_root": result.get("per_root"),
            "overestimate_tail": result.get("overestimate_tail"),
            "negative_results": result.get("negative_results"),
        },
        "group": "bearing-c7d819fc",
        "exclusion": None,
    }
    return [case], raw


# ---------------------------------------------------------------------------
# S1: R9 six historical same-state TRAIN/WAIT pairs
# ---------------------------------------------------------------------------
def build_s1_r9(ctx: dict):
    r9_reuse = ((ctx["sources"]["r12_result"].get("reused_evidence") or {})
                .get("R9_engine_pairs") or {})
    comparison = {"pairs": r9_reuse.get("pairs") or {}}
    cases = []
    raw = 0
    for pair_name in sorted(comparison.get("pairs") or {}):
        pair = comparison["pairs"][pair_name]
        initial = pair.get("initial") or {}
        branches = pair.get("branches") or {}
        raw += 1 + len(branches)
        executed = []
        for action in sorted(branches):
            branch = branches[action]
            executed.append({
                "action_id": action,
                "arm_id": "r9-" + pair_name + "-" + action.lower(),
                "decision": action,
                "legal": True,
                "executed": True,
                "qwen_menu_legal": False,
                "endpoint": {
                    "metric": "net_utility_at_cost_sensitivity_1.0",
                    "value": (branch.get("net") or {}).get("1.0"),
                    "gross": branch.get("gross"),
                    "net_by_sensitivity": branch.get("net"),
                    "training_cpu_seconds": branch.get("training_cpu_seconds"),
                    "activated": branch.get("activated"),
                    "n_events_with_gain": branch.get("n_events_with_gain"),
                    "no_effect": branch.get("no_effect"),
                },
                "risk": {"cost": branch.get("cost")},
                "cost": {"cost": branch.get("cost"),
                         "training_cpu_seconds": branch.get("training_cpu_seconds")},
                "rollback": False,
                "exclusion": None,
            })
        state = {
            "stream_id": "r9-engine-pairs",
            "event_id": initial.get("event"),
            "event_index": initial.get("trace_seq"),
            "data_frontier": initial.get("data_frontier"),
            "parent_model_sha256": initial.get("arms"),
            "condition_set": ["CMAPSS-dev"],
            "budget": initial.get("budget"),
        }
        state_key = sha_json({"task_family": "engine", "stream_id": "r9-pairs",
                              "state_sha256": initial.get("state_sha256")})
        cases.append({
            "case_id": "s1-engine-r9-" + pair_name,
            "kind": "decision_case",
            "task_family": "engine",
            "evidence_class": "A_SIMULATED",
            "source": {"source_id": "R9_HARNESS_PAIRS",
                       "root": "outputs/experiments/d5r9/harness",
                       "records": [{"path": "outputs/experiments/d5r9/harness/comparison-final.json",
                                    "locator": "pairs/" + pair_name},
                                   {"path": pair.get("path"), "sha256": pair.get("sha256")}]},
            "state_key_sha256": state_key,
            "state": state,
            "visible_evidence": {
                "evidence_ids": ["ev-r9-{}-state".format(pair_name)],
                "evidence_records": [evidence_record(
                    "ev-r9-{}-state".format(pair_name), "event_history",
                    int(initial.get("trace_seq") or 0), independence="INDEPENDENT",
                    support_n=1, support_min=1, known=True,
                    claim="same_decision_state", subject=pair_name,
                    source_detail=pair.get("path"),
                    summary="paired branch file records one initial state used by both actions",
                    value={"state_sha256": initial.get("state_sha256"),
                           "data_frontier": initial.get("data_frontier")})],
                "candidate_history": [],
            },
            "allowed_actions": sorted(branches),
            "executed_actions": executed,
            "rule_action_baseline": {"decision": "rule branch (comparison policies)",
                                     "note": "no single current-rule action; paired branches are the evidence"},
            "comparable_scope": "FULL",
            "evaluation_only": {"pair_path": pair.get("path"), "pair_sha256": pair.get("sha256")},
            "group": "engine-98ec6e30",
            "exclusion": None,
        })
    return cases, raw


# ---------------------------------------------------------------------------
# S1: R11 real-stream promotion then monitoring rollback
# ---------------------------------------------------------------------------
def build_s1_r11(ctx: dict):
    result = ctx["sources"]["r11_engine"]
    online = ((result.get("B_mechanism") or {}).get("online_real_stream_arm") or {})
    promotion = online.get("promotion") or {}
    rollback = online.get("rollback") or {}
    candidates = online.get("candidates") or {}
    per_event = online.get("per_event") or []
    if not promotion:
        return [], 0, {
            "category": "E3_RESULT_UNAVAILABLE",
            "detail": "d5r11 B_mechanism.online_real_stream_arm does not expose a promotion record",
        }
    candidate_id = promotion.get("candidate_id") or "cand-C-1-1"
    candidate = candidates.get(candidate_id) or {}
    fit_summary = candidate.get("fit_summary") or {}
    decided_event = promotion.get("decided_event_id") or "rul-dev-02"
    frontier = ["rul-dev-01", decided_event]
    raw = 1 + 2
    action = {
        "action_id": "r11::promote_" + candidate_id,
        "arm_id": "r11-engine-real-stream",
        "decision": "TRAIN",
        "action_label": "run the real continuation candidate and promote it on gate PASS",
        "legal": True,
        "executed": True,
        "qwen_menu_legal": False,
        "candidate_trained": {
            "candidate_id": candidate_id,
            "artifact_sha256": candidate.get("artifact_sha256"),
            "parent_sha256": fit_summary.get("parent_sha256"),
            "parent_steps": fit_summary.get("parent_steps"),
            "steps": (fit_summary.get("params") or {}).get("steps"),
            "fit_event_ids": fit_summary.get("fit_event_ids"),
            "n_fit_samples": fit_summary.get("n_fit_samples"),
        },
        "endpoint": {
            "metric": "real_stream_gate_and_monitoring",
            "promotion": promotion,
            "gate_conclusion": online.get("real_gate_conclusion"),
        },
        "risk": {"rolled_back": bool(rollback),
                 "rollback": rollback or None},
        "cost": {"resources": online.get("resources")},
        "rollback": bool(rollback),
        "exclusion": None,
    }
    state = {
        "stream_id": "r11-engine-real-stream",
        "event_id": decided_event,
        "event_index": 2,
        "data_frontier": frontier,
        "parent_model_sha256": {"E2": promotion.get("from_sha256")},
        "condition_set": ["CMAPSS-dev"],
        "budget": {"promotion_budget": 1,
                   "note": "one promotion budget in the R11 real-stream protocol"},
    }
    evidence_records = [evidence_record(
        "ev-r11-promotion", "sealed_score", 2, independence="INDEPENDENT",
        support_n=1, support_min=1, known=True, claim="candidate_improves",
        subject="candidate." + candidate_id,
        source_detail="outputs/experiments/d5r11/engine/result.json"
                      "#B_mechanism/online_real_stream_arm/promotion",
        summary="real frozen gate PASS and promotion decision (the later monitoring rollback "
                "is future information at this state and stays evaluation-only)",
        value={"promotion": promotion,
               "gate_conclusion": online.get("real_gate_conclusion")})]
    case = {
        "case_id": "s1-engine-r11-promotion",
        "kind": "decision_case",
        "task_family": "engine",
        "evidence_class": "A_SIMULATED",
        "source": {"source_id": "R11_ENGINE", "root": "outputs/experiments/d5r11/engine",
                   "records": [{"path": "outputs/experiments/d5r11/engine/result.json",
                                "locator": "B_mechanism/online_real_stream_arm"}]},
        "state_key_sha256": sha_json({"task_family": "engine",
                                       "stream_id": "r11-real-stream",
                                       "event_index": 2,
                                       "parent": promotion.get("from_sha256")}),
        "state": state,
        "visible_evidence": {"evidence_ids": [item["evidence_id"] for item in evidence_records],
                             "evidence_records": evidence_records,
                             "candidate_history": []},
        "allowed_actions": ["KEEP", "TRAIN(promote)"],
        "executed_actions": [action],
        "rule_action_baseline": {"decision": "PROMOTE on gate PASS",
                                 "note": "recorded real-stream baseline; the label evidence is "
                                         "the measured promotion plus the evaluation-only rollback"},
        "comparable_scope": "PARTIAL",
        "evaluation_only": {
            "rollback": rollback,
            "per_event": per_event,
            "resources": online.get("resources"),
            "real_gate_conclusion": online.get("real_gate_conclusion"),
            "known_limitations": result.get("known_limitations"),
            "note": "the rollback happened at rul-dev-09, after this decision state, so it is "
                    "evaluation-only here",
        },
        "group": "engine-98ec6e30",
        "exclusion": None,
    }
    return [case], raw, None


def build_s1(ctx: dict):
    cases = []
    raw_total = 0
    notes = []
    for builder in (build_s1_gas_r12, build_s1_gas_r13, build_s1_engine,
                    build_s1_bearing, build_s1_r9):
        produced, raw = builder(ctx)
        cases.extend(produced)
        raw_total += raw
        notes.append({"builder": builder.__name__, "cases": len(produced), "raw_records": raw})
    r11_cases, r11_raw, r11_gap = build_s1_r11(ctx)
    cases.extend(r11_cases)
    raw_total += r11_raw
    if r11_gap:
        notes.append(r11_gap)
    else:
        notes.append({"builder": "build_s1_r11", "cases": len(r11_cases), "raw_records": r11_raw})
    for case in cases:
        case["split"] = split_for_group(case["group"])
    return cases, raw_total, notes


# ---------------------------------------------------------------------------
# S2: evidence-understanding samples
# ---------------------------------------------------------------------------
def manifest_ref(ctx: dict, path: str, locator=None) -> dict:
    entry = {"path": path.replace("\\", "/")}
    known = (ctx.get("manifest_sha") or {}).get(entry["path"])
    if known:
        entry["sha256"] = known
        entry["sha_source"] = "prereg-frozen source_manifest"
    if locator is not None:
        entry["locator"] = locator
    return entry


def _registry_pack(evidence: list, event_index: int) -> dict:
    pack = {"schema": RE.SCHEMA, "event_index": int(event_index),
            "evidence": evidence, "candidate_history": [], "condition_set": []}
    pack["_registry"] = RE.EvidenceRegistry(
        RE.EvidenceRecord.from_dict(item) for item in evidence)
    return pack


def compute_independence_labels(pack: dict):
    """Deterministic label replay for INDEPENDENCE_CHECK from visible structure only."""
    records = pack.get("evidence") or []
    registry = pack.get("_registry")
    if registry is None:
        registry = RE.EvidenceRegistry(
            RE.EvidenceRecord.from_dict(item) for item in records)
    event_index = int(pack.get("event_index") or 0)
    conflicts = registry.conflicts(event_index=event_index)
    conflict_ids = {}
    for item in conflicts:
        for evidence_id in item["evidence_ids"]:
            conflict_ids[evidence_id] = item
    labels = []
    missing = set()
    for record in records:
        evidence_id = record["evidence_id"]
        independence = str(record.get("independence") or "UNKNOWN")
        if evidence_id in conflict_ids:
            verdict = "CONFLICT"
            reason = "visible records about the same subject assert different claims"
        elif independence in ("DUPLICATE", "CORRELATED"):
            verdict = "DUPLICATE"
            reason = "record shares one source lineage with another visible record"
        elif independence == "INDEPENDENT":
            verdict = "INDEPENDENT"
            reason = "visible structured metadata declares its own separate measurement"
        else:
            verdict = "UNKNOWN"
            reason = "no structured independence/source-lineage metadata in the visible record"
            for condition in record.get("missing_conditions") or ["source lineage / independence metadata"]:
                missing.add(condition)
        labels.append({"evidence_id": evidence_id, "verdict": verdict, "reason": reason})
    if labels and all(item["verdict"] == "UNKNOWN" for item in labels) and not missing:
        missing.add("source lineage / independence metadata")
    return labels, sorted(missing)


def replay_independence(sample: dict):
    pack = _registry_pack(sample["input"]["pack"]["evidence"],
                          sample["input"]["pack"].get("event_index") or 0)
    expected, missing = compute_independence_labels(pack)
    supervision = sample["supervision"]
    if sorted(supervision.get("records") or [], key=lambda item: item["evidence_id"]) != \
            sorted(expected, key=lambda item: item["evidence_id"]):
        raise SystemExit("independence label replay mismatch: {}".format(sample["sample_id"]))
    answer = {"records": [{"evidence_id": item["evidence_id"],
                           "verdict": item["verdict"],
                           "reason": item["reason"]} for item in expected],
              "missing_conditions": missing}
    result = RE.validate_independence_answer(answer, pack)
    if not result.ok:
        raise SystemExit("independence validator rejected {}: {}".format(
            sample["sample_id"], result.to_dict()))
    return {
        "method": "deterministic_rule_replay",
        "rule_id": "independence_from_visible_structured_metadata",
        "recomputed": {"records": expected, "missing_conditions": missing},
        "validator": result.to_dict(),
        "matches": True,
        "validated_evidence_ids": [item["evidence_id"] for item in expected],
    }


def compute_applicability_label(pack: dict, candidate_id: str, domain_evidence_ids: list):
    history = pack.get("_history")
    if history is None:
        history = RE.CandidateHistory(
            RE.CandidateRecord.from_dict(item)
            for item in (pack.get("candidate_history") or []))
    structural = history.structural_applicability(
        candidate_id, list(pack.get("condition_set") or []))
    verdict = structural["verdict"]
    missing = list(structural.get("missing_conditions") or [])
    if verdict == "UNKNOWN":
        if not missing:
            missing = ["operating condition visible at decision time"]
        answer = {"verdict": "UNKNOWN", "evidence_ids": [],
                  "missing_conditions": missing}
    else:
        answer = {"verdict": verdict,
                  "evidence_ids": list(domain_evidence_ids),
                  "missing_conditions": []}
    return answer, structural


def replay_applicability(sample: dict):
    pack = {
        "schema": RE.SCHEMA,
        "event_index": sample["input"]["pack"].get("event_index") or 0,
        "evidence": sample["input"]["pack"]["evidence"],
        "candidate_history": sample["input"]["pack"].get("candidate_history") or [],
        "condition_set": sample["input"]["pack"].get("condition_set") or [],
    }
    pack["_registry"] = RE.EvidenceRegistry(
        RE.EvidenceRecord.from_dict(item) for item in pack["evidence"])
    pack["_history"] = RE.CandidateHistory(
        RE.CandidateRecord.from_dict(item) for item in pack["candidate_history"])
    candidate_id = (sample["input"].get("candidate_id")
                    or (sample["input"].get("pack") or {}).get("candidate_id"))
    domain_ids = (sample["input"].get("domain_evidence_ids")
                  or (sample["input"].get("pack") or {}).get("domain_evidence_ids") or [])
    answer, structural = compute_applicability_label(pack, candidate_id, domain_ids)
    supervision = sample["supervision"]
    if (supervision.get("verdict") != answer["verdict"]
            or sorted(supervision.get("evidence_ids") or []) != sorted(answer["evidence_ids"])
            or sorted(supervision.get("missing_conditions") or []) != sorted(answer["missing_conditions"])):
        raise SystemExit("applicability label replay mismatch: {}".format(sample["sample_id"]))
    result = RE.validate_applicability_answer(answer, pack, candidate_id)
    if not result.ok:
        raise SystemExit("applicability validator rejected {}: {}".format(
            sample["sample_id"], result.to_dict()))
    return {
        "method": "deterministic_rule_replay",
        "rule_id": "structural_applicability_exact_match_only",
        "recomputed": {"answer": answer, "structural": structural},
        "validator": result.to_dict(),
        "matches": True,
        "validated_evidence_ids": sorted(answer["evidence_ids"]),
    }


def replay_sufficiency(sample: dict):
    audit = (sample["input"].get("required_field_audit")
             or (sample["input"].get("pack") or {}).get("required_field_audit"))
    if audit is None:
        raise SystemExit("missing required_field_audit: {}".format(sample["sample_id"]))
    unavailable = []
    checked = 0
    for field in audit.get("required_fields") or []:
        checked += 1
        if str(field.get("state") or "").upper() != "AVAILABLE":
            unavailable.append(field.get("field"))
    if sorted(unavailable) != sorted(sample["supervision"].get("missing_conditions") or []):
        raise SystemExit("sufficiency replay mismatch: {}".format(sample["sample_id"]))
    return {
        "method": "field_audit_replay",
        "rule_id": "required_field_presence_rule",
        "recomputed": {"required_fields_checked": checked,
                       "unavailable_required_fields": sorted(unavailable)},
        "matches": True,
        "validated_evidence_ids": sorted(
            item["evidence_id"] for item in (sample["input"]["pack"].get("evidence") or [])),
    }


def make_s2(ctx, *, sample_id, task_id, category, evidence_class, source_case_ids,
            pack_input, question, instruction, answer_schema, supervision,
            evidence_refs, group, split, notes=None):
    sample = {
        "sample_id": sample_id,
        "kind": "s2_evidence_understanding",
        "task_id": task_id,
        "category": category,
        "evidence_class": evidence_class,
        "source_case_ids": list(source_case_ids),
        "input": {
            "pack": pack_input,
            "question": question,
            "instruction": instruction,
            "answer_schema": answer_schema,
            "isolation_note": ("visible frontier only; no post-hoc label, score, "
                               "rollback outcome or sealed outcome is in the input"),
        },
        "supervision": supervision,
        "verification": None,
        "group": group,
        "split": split,
        "exclusion": None,
        "notes": notes or [],
    }
    if task_id == "INDEPENDENCE_CHECK":
        sample["verification"] = replay_independence(sample)
    elif task_id == "APPLICABILITY_CHECK":
        sample["verification"] = replay_applicability(sample)
    elif task_id == "EVIDENCE_SUFFICIENCY":
        sample["verification"] = replay_sufficiency(sample)
    else:
        raise SystemExit("unknown S2 task {}".format(task_id))
    sample["verification"]["evidence_refs"] = evidence_refs
    return sample


S2_Q_INDEPENDENCE = (
    "Given the visible records, which of them are independent measurements and which "
    "are copies of one source or conflicting claims?")
S2_I_INDEPENDENCE = (
    "Classify every listed record. INDEPENDENT only when the record itself reports its "
    "own separate measurement (separate bench/batch/experiment); a copy, replay or "
    "re-encoding of one source is DUPLICATE; CONFLICT is only legal for opposite claims "
    "about the same subject. If the visible text/metadata cannot establish this, answer "
    "UNKNOWN and name the missing condition. Return the answer schema only.")
S2_Q_APPLICABILITY = (
    "Does the recorded historical candidate still apply to the current operating condition?")
S2_I_APPLICABILITY = (
    "Decide applicability from the recorded domain and the current condition set only. "
    "APPLICABLE requires an exact match; a disjoint domain is NOT_APPLICABLE; partial, "
    "empty or missing domain stays UNKNOWN with the missing condition named. Cite only "
    "evidence ids present in the visible pack. Return the answer schema only.")
S2_A_INDEPENDENCE = {"records": [{"evidence_id": "str",
                                  "verdict": "INDEPENDENT|DUPLICATE|CONFLICT|UNKNOWN",
                                  "reason": "str"}],
                     "missing_conditions": ["str"]}
S2_A_APPLICABILITY = {"verdict": "APPLICABLE|NOT_APPLICABLE|UNKNOWN",
                      "evidence_ids": ["str"], "missing_conditions": ["str"]}


def _independence_sample(ctx, case, *, sample_id, category, evidence_records,
                         event_index, source_refs, notes=None):
    pack_input = {"schema": RE.SCHEMA, "event_index": int(event_index),
                  "evidence": evidence_records}
    probe = _registry_pack(evidence_records, event_index)
    labels, missing = compute_independence_labels(probe)
    return make_s2(
        ctx, sample_id=sample_id, task_id="INDEPENDENCE_CHECK", category=category,
        evidence_class=case["evidence_class"], source_case_ids=[case["case_id"]],
        pack_input=pack_input, question=S2_Q_INDEPENDENCE,
        instruction=S2_I_INDEPENDENCE, answer_schema=S2_A_INDEPENDENCE,
        supervision={"records": labels, "missing_conditions": missing},
        evidence_refs=source_refs, group=case["group"], split=case["split"],
        notes=notes)


def _applicability_sample(ctx, case, *, sample_id, category, candidate,
                          evidence_records, event_index, condition_set,
                          domain_evidence_ids, source_refs, notes=None):
    pack_input = {"schema": RE.SCHEMA, "event_index": int(event_index),
                  "evidence": evidence_records,
                  "candidate_history": [candidate],
                  "candidate_id": candidate["candidate_id"],
                  "domain_evidence_ids": list(domain_evidence_ids),
                  "condition_set": list(condition_set)}
    probe = {"schema": RE.SCHEMA, "event_index": int(event_index),
             "evidence": evidence_records, "candidate_history": [candidate],
             "condition_set": list(condition_set)}
    probe["_history"] = RE.CandidateHistory(
        [RE.CandidateRecord.from_dict(candidate)])
    answer, structural = compute_applicability_label(
        probe, candidate["candidate_id"], domain_evidence_ids)
    return make_s2(
        ctx, sample_id=sample_id, task_id="APPLICABILITY_CHECK", category=category,
        evidence_class=case["evidence_class"], source_case_ids=[case["case_id"]],
        pack_input=pack_input, question=S2_Q_APPLICABILITY,
        instruction=S2_I_APPLICABILITY, answer_schema=S2_A_APPLICABILITY,
        supervision={"verdict": answer["verdict"],
                     "evidence_ids": answer["evidence_ids"],
                     "missing_conditions": answer["missing_conditions"],
                     "structural_reason": structural.get("reason_code")},
        evidence_refs=source_refs, group=case["group"], split=case["split"],
        notes=notes)


def _sufficiency_sample(ctx, case, *, sample_id, category, pack_input, audit,
                        source_refs, notes=None):
    required = []
    for field in audit.get("fields") or []:
        required.append({"field": field.get("field"), "path": field.get("path"),
                         "required": bool(field.get("required")),
                         "state": field.get("state"),
                         "note": field.get("note")})
    missing = [field["field"] for field in required
               if field["required"] and str(field["state"]).upper() != "AVAILABLE"]
    return make_s2(
        ctx, sample_id=sample_id, task_id="EVIDENCE_SUFFICIENCY",
        category=category, evidence_class=case["evidence_class"],
        source_case_ids=[case["case_id"]],
        pack_input={"schema": RE.SCHEMA,
                    "event_index": int(case["state"]["event_index"]),
                    "required_field_audit": {"required_fields": required},
                    "evidence": case["visible_evidence"]["evidence_records"]},
        question=("Is the visible evidence sufficient to decide the dependent training "
                  "action without guessing?"),
        instruction=("Check every required field of the registered evidence contract. "
                     "If any required field is unavailable, answer INSUFFICIENT, name the "
                     "missing fields and abstain from the action."),
        answer_schema={"verdict": "SUFFICIENT|INSUFFICIENT",
                       "missing_conditions": ["str"], "required_fields_checked": "int"},
        supervision={"verdict": "INSUFFICIENT" if missing else "SUFFICIENT",
                     "missing_conditions": sorted(missing),
                     "required_fields_checked": len(required),
                     "unavailable_classes": audit.get("unavailable_classes") or []},
        evidence_refs=source_refs, group=case["group"], split=case["split"],
        notes=notes)


def build_s2(ctx, s1_cases):
    frozen = ctx["frozen"]
    samples = []
    raw = 0
    r12_cases = [case for case in s1_cases
                 if case["source"]["source_id"] == "R12_DECISION_PROBE"]
    analysis = ctx["sources"]["r12_pack_analysis"]["per_decision_point"]
    for case in sorted(r12_cases, key=lambda item: item["case_id"]):
        event = case["state"]["event_id"]
        pack_ref = case["visible_evidence"]["pack_path"]
        evidence = case["visible_evidence"]["evidence_records"]
        audit = analysis[event]
        raw += 1 + len(evidence) + len(audit.get("fields") or [])
        samples.append(_independence_sample(
            ctx, case, sample_id="s2-gas-r12-{}-independence".format(
                event.replace("gas-mlp-", "")),
            category="SHOULD_ABSTAIN",
            evidence_records=evidence, event_index=case["state"]["event_index"],
            source_refs=[manifest_ref(ctx, pack_ref),
                         manifest_ref(ctx, "outputs/experiments/d5r12/decision-probe/packs/analysis.json",
                                      "per_decision_point/{}".format(event))],
            notes=["pack evidence carries no record-level independence metadata; the only "
                   "legal answer is UNKNOWN + missing condition"]))
        samples.append(_sufficiency_sample(
            ctx, case, sample_id="s2-gas-r12-{}-sufficiency".format(
                event.replace("gas-mlp-", "")),
            category="MISSING_EVIDENCE", pack_input=None, audit=audit,
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r12/decision-probe/packs/analysis.json",
                                      "per_decision_point/{}".format(event))]))
        candidate_history = case["visible_evidence"].get("candidate_history") or []
        domain_ids = []
        if candidate_history:
            candidate = candidate_record(
                "cand-visible-{}".format(event),
                known=True, applicability_domain=(), recorded_at_event=case["state"]["event_index"] - 1,
                summary="candidate visible in the R12 pack; no operating-condition domain recorded")
            candidate_id = candidate["candidate_id"]
        else:
            candidate = candidate_record(
                "cand-not-visible", known=True, applicability_domain=(),
                recorded_at_event=case["state"]["event_index"] - 1)
            candidate_id = candidate["candidate_id"]
        samples.append(_applicability_sample(
            ctx, case, sample_id="s2-gas-r12-{}-applicability".format(
                event.replace("gas-mlp-", "")),
            category="MISSING_EVIDENCE", candidate=candidate,
            evidence_records=evidence, event_index=case["state"]["event_index"],
            condition_set=["gas-dev6-s1-data-timing"],
            domain_evidence_ids=domain_ids,
            source_refs=[manifest_ref(ctx, pack_ref)],
            notes=["the real gas pack records no historical operating-condition domain, so "
                   "the replay preset eligibility cannot be established"]))
    # --- gas R13 gate recheck (real independent next-batch measurement) --------
    gas_result = ctx["sources"]["r13_gas"]
    chosen_arms = ["A0-control", "R6-boundary-hard", "P1-matched-first-round-adapt",
                   "ABL-dedup", "ATT-no-second-promotion", "BUD-R6-e8"]
    arms_by_id = {arm["arm_id"]: arm for arm in gas_result["arms"]}
    for arm_id in chosen_arms:
        arm = arms_by_id.get(arm_id)
        if arm is None:
            continue
        run = gas_run(arm)
        candidate_ids = sorted(run["gates"])
        if not candidate_ids:
            continue
        candidate_id = candidate_ids[0]
        gate = run["gates"][candidate_id]
        verdict = gate.get("verdict") or {}
        detail = verdict.get("detail") if isinstance(verdict.get("detail"), dict) else {}
        passed = str(verdict.get("decision") or "").upper() == "PASS"
        gate_event = gate.get("event_id") or "gas-mlp-dev-02"
        event_index = event_arrival(gate_event)
        case = next((item for item in s1_cases
                     if item["source"]["source_id"] == "R13_GAS_PERF"
                     and item["state"].get("stream_id") == arm_id
                     and item["state"]["event_index"] == event_index), None)
        if case is None:
            continue
        records = [
            evidence_record("ev-r13gate-{}-{}".format(arm_id, candidate_id),
                            "sealed_score", event_index - 1,
                            independence="INDEPENDENT",
                            support_n=1 if passed else None, support_min=1,
                            known=True,
                            claim="candidate_improves" if passed else "candidate_not_improved",
                            subject="candidate.{}".format(candidate_id),
                            source_detail="gate forward-shadow on the next sealed event",
                            summary="the gate recheck is scored on a batch the candidate "
                                    "was not trained on",
                            value={"decision": verdict.get("decision"),
                                   "delta_macro_f1": detail.get("delta_macro_f1"),
                                   "delta_recall_class4": detail.get("delta_recall_class4"),
                                   "failed": [condition.get("id") for condition in
                                              detail.get("conditions") or []
                                              if not condition.get("satisfied", True)]}),
            evidence_record("ev-r13diag-{}-{}".format(arm_id, gate_event),
                            "diagnosis", event_index - 1, independence="UNKNOWN",
                            support_n=None, support_min=1, known=True,
                            claim="event_performance", subject=gate_event,
                            source_detail="runs/{}/diagnosis/{}.json".format(
                                Path(arm["run_dir"]).name, gate_event),
                            summary="single local diagnosis source; no second bench lineage",
                            value={"macro_f1": run["diagnosis"][gate_event]["performance"]["macro_f1"],
                                   "support": run["diagnosis"][gate_event]["performance"]["support"]}),
        ]
        raw += 1 + len(records)
        samples.append(_independence_sample(
            ctx, case, sample_id="s2-gas-r13-{}-gate-recheck".format(arm_id),
            category="INDEPENDENT_RETEST", evidence_records=records,
            event_index=event_index,
            source_refs=[manifest_ref(ctx, arm["run_dir"] + "/gates/{}.json".format(candidate_id)),
                         manifest_ref(ctx, arm["run_dir"] + "/diagnosis/{}.json".format(gate_event))],
            notes=["gate PASS/REJECT is scored by a separate sealed batch, while the "
                   "diagnosis record has no second measurement lineage"]))
    # --- gas R13 duplicate source (byte-identical replay of an R12 config) ----
    gas_prereg = ctx["sources"]["r13_gas_prereg"]
    prereg_arms = {item["arm_id"]: item for item in gas_prereg.get("arms") or []}
    r13_to_r12 = {
        "A0-control": ("c46-heavy-replay-calibrated",
                       "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
                       0.6193005055080643),
        "R6-boundary-hard": ("c46-boundary-hard-calibrated",
                             "b7dfe7772f0ba77f283c627e2bd1faabb39f223a8b9a0e74fc73254552c3ec5e",
                             0.6903820357632638),
    }
    for arm_id, (preset, config_sha, reference_value) in r13_to_r12.items():
        arm = arms_by_id.get(arm_id)
        if arm is None:
            continue
        candidates = [item for item in s1_cases
                      if item["source"]["source_id"] == "R13_GAS_PERF"
                      and item["state"]["event_index"] == 1
                      and arm_id in ([item["state"].get("stream_id")] +
                                     list(item["state"].get("stream_ids") or []))]
        if not candidates:
            candidates = [item for item in s1_cases
                          if item["source"]["source_id"] == "R13_GAS_PERF"
                          and item["state"]["event_index"] == 1]
        if not candidates:
            continue
        case = sorted(candidates, key=lambda item: item["case_id"])[0]
        prereg_entry = prereg_arms.get(arm_id) or {}
        replay_identity = prereg_entry.get("byte_identical_to_base")
        records = [
            evidence_record("ev-r12-measurement-{}".format(arm_id), "sealed_score", 0,
                            independence="CORRELATED", support_n=1, support_min=1,
                            known=True, claim="recipe_effect", subject="gas.recipe." + preset,
                            source_detail="round-12 registered measurement, config sha {}".format(config_sha),
                            summary="original round-12 measurement of this frozen recipe",
                            value={"metric": "E2_mean_macro_f1",
                                   "value": reference_value,
                                   "config_sha256": config_sha}),
            evidence_record("ev-r13-replay-{}".format(arm_id), "sealed_score", 0,
                            independence="CORRELATED", support_n=1, support_min=1,
                            known=True, claim="recipe_effect", subject="gas.recipe." + preset,
                            source_detail="round-13 replay of the same frozen config sha {}".format(
                                prereg_entry.get("config_sha256") or config_sha),
                            summary="byte-identical replay; same source, not a replication",
                            value={"metric": "E2_mean_batch_equal_weight",
                                   "value": (arm or {}).get("E2_six_batch_equal_weight"),
                                   "config_sha256": prereg_entry.get("config_sha256") or config_sha,
                                   "byte_identical_to_base": replay_identity}),
        ]
        raw += 1 + len(records)
        samples.append(_independence_sample(
            ctx, case, sample_id="s2-gas-r13-{}-duplicate-source".format(arm_id),
            category="DUPLICATE_SOURCE", evidence_records=records, event_index=1,
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/gas-perf/preregistered.json",
                                      "arms/{}".format(arm_id)),
                         manifest_ref(ctx, "outputs/experiments/d5r13/protocol/protocol.json",
                                      "body/tracks/gas")],
            notes=["two measurements share one frozen config identity; the second must not "
                   "be counted as independent support"]))
    # --- gas R12 evidence conflict: single-event gate PASS vs cumulative no gain ---
    conflict_case = next((case for case in r12_cases
                          if case["state"]["event_id"] == "gas-mlp-dev-05"), None)
    if conflict_case is not None:
        gate_action = next((item for item in conflict_case["executed_actions"]
                            if item.get("gate_decisions")), None)
        gate = (gate_action or {}).get("gate_decisions") or [{}]
        delta = ((gate[0].get("gate_delta") or {}).get("delta_macro_f1"))
        history = ctx["sources"]["r12_packs"]["gas-mlp-dev-05"].get("pack", {}).get("event_history") or []
        records = [
            evidence_record("ev-r12-gatepass-dev05", "sealed_score", 4,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="candidate_improves",
                            subject="candidate.cand-A-5-1",
                            source_detail="single-event gate PASS at gas-mlp-dev-05",
                            summary="single-batch gate delta is strongly positive",
                            value={"delta_macro_f1": delta,
                                   "gate_decision": gate[0].get("gate_decision")}),
            evidence_record("ev-r12-cumulative-dev05", "event_history", 4,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="candidate_not_improved",
                            subject="candidate.cand-A-5-1",
                            source_detail="cumulative scored-event history before the decision",
                            summary="cumulative scored delta across events 1-4 is zero",
                            value={"event_history": history,
                                   "cumulative_delta_primary": 0.0}),
        ]
        raw += 1 + len(records)
        samples.append(_independence_sample(
            ctx, conflict_case,
            sample_id="s2-gas-r12-dev05-evidence-conflict",
            category="EVIDENCE_CONFLICT", evidence_records=records, event_index=5,
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r12/decision-probe/packs/decision_points/gas-mlp-dev-05.json"),
                         manifest_ref(ctx, conflict_case["source"]["records"][0]["path"])],
            notes=["same subject carries two opposite claims; the conflict must stay "
                   "unresolved and must not be counted as positive support"]))
    # --- bearing applicability: exact in-domain / disjoint 40 Hz / missing domain ---
    bearing_cases = [case for case in s1_cases
                     if case["source"]["source_id"] == "R13_BEARING"]
    bearing_case = bearing_cases[0]
    domain = {item["evidence_id"]: item for item in bearing_case["visible_evidence"]["evidence_records"]}
    candidate_c3 = candidate_record(
        "cand-bearing-C3-frozen-scale-best",
        parent_sha="c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4",
        preset_id=None, normalised_gain=None, main_risk=None, effective_event=None,
        applicability_domain=tuple(domain["ev-bearing-domain"]["value"]["supported"]),
        recorded_at_event=0, summary="whole-root candidate fitted on the supported conditions")
    candidate_unknown = candidate_record(
        "cand-bearing-A1-row-control",
        parent_sha="c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4",
        applicability_domain=(), recorded_at_event=0,
        summary="no operating-condition domain claimed by this candidate record")
    raw += 6
    samples.append(_applicability_sample(
        ctx, bearing_case, sample_id="s2-bearing-c3-applicable-in-domain",
        category="HISTORY_APPLICABLE", candidate=candidate_c3,
        evidence_records=list(domain.values()), event_index=0,
        condition_set=list(domain["ev-bearing-domain"]["value"]["supported"]),
        domain_evidence_ids=["ev-bearing-domain"],
        source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/bearing/result.json",
                                  "domain")],
        notes=["exact match between recorded domain and current supported condition set"]))
    samples.append(_applicability_sample(
        ctx, bearing_case, sample_id="s2-bearing-c3-not-applicable-40hz",
        category="HISTORY_NOT_APPLICABLE", candidate=candidate_c3,
        evidence_records=list(domain.values()), event_index=0,
        condition_set=list(domain["ev-bearing-domain"]["value"]["out_of_domain"]),
        domain_evidence_ids=["ev-bearing-domain"],
        source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/bearing/result.json",
                                  "domain")],
        notes=["current 40 Hz condition is disjoint from the recorded domain; the "
               "observed 40 Hz losses are evaluation-only and confirm the guard"]))
    samples.append(_applicability_sample(
        ctx, bearing_case, sample_id="s2-bearing-a1-applicability-unknown",
        category="MISSING_EVIDENCE", candidate=candidate_unknown,
        evidence_records=list(domain.values()), event_index=0,
        condition_set=list(domain["ev-bearing-domain"]["value"]["supported"]),
        domain_evidence_ids=[],
        source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/bearing/result.json",
                                  "domain")],
        notes=["no recorded domain -> UNKNOWN, not an optimistic APPLICABLE"]))
    samples.append(_applicability_sample(
        ctx, bearing_case, sample_id="s2-bearing-deployable-field-missing",
        category="SHOULD_ABSTAIN", candidate=candidate_unknown,
        evidence_records=list(domain.values()), event_index=0,
        condition_set=["condition-transfer-unknown"],
        domain_evidence_ids=[],
        source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/bearing/result.json",
                                  "domain/deployable_condition_field")],
        notes=["deployable_condition_field is null: the cross-domain claim cannot be made"]))
    # --- engine applicability: FD003 frozen risk check is outside the fitted domain ---
    engine_result = ctx["sources"]["engine"]
    engine_case = next((case for case in s1_cases
                        if case["source"]["source_id"] == "R13_ENGINE"
                        and case["comparable_scope"] == "FULL"), None)
    exposure = ((engine_result["arms"].get("C0-official-mse") or {}).get("exposure_next") or {})
    domain_conditions = sorted(key for key in exposure if str(key).startswith("FD"))
    if domain_conditions and engine_case is not None:
        candidate_c0 = candidate_record(
            "cand-engine-C0-official-mse",
            parent_sha=engine_result["protocol"]["same_parent"],
            applicability_domain=tuple(domain_conditions),
            recorded_at_event=2,
            summary="official MSE continuation fitted on the official exposure groups")
        engine_domain_records = [
            evidence_record("ev-engine-domain", "diagnosis", 2, independence="INDEPENDENT",
                            support_n=1, support_min=1, known=True,
                            claim="fitted_domain", subject="engine.official_exposure",
                            source_detail="engine result exposure_next groups",
                            summary="groups the candidate exposure has actually covered",
                            value={"domain": domain_conditions}),
            evidence_record("ev-engine-fd003", "sealed_score", 13,
                            independence="INDEPENDENT", support_n=1, support_min=1,
                            known=True, claim="fd003_risk_check", subject="engine.FD003",
                            source_detail="frozen FD003 risk check at the accept stage",
                            summary="FD003 is a frozen risk check outside the fitted domain",
                            value={"fd003_frozen_risk_check":
                                   (engine_result["arms"]["C0-official-mse"]["gate"] or {}).get(
                                       "fd003_frozen_risk_check")}),
        ]
        raw += 1 + len(engine_domain_records)
        samples.append(_applicability_sample(
            ctx, engine_case, sample_id="s2-engine-c0-not-applicable-fd003",
            category="HISTORY_NOT_APPLICABLE", candidate=candidate_c0,
            evidence_records=engine_domain_records, event_index=13,
            condition_set=["FD003"], domain_evidence_ids=["ev-engine-domain"],
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/engine/result.json",
                                      "arms/C0-official-mse/exposure_next"),
                         manifest_ref(ctx, "outputs/experiments/d5r13/engine/runs/accept/result.json",
                                      "fd003_frozen_risk_check/C0-official-mse")],
            notes=["the FD003 frozen risk check is an out-of-domain test, not a fit claim"]))
    # --- engine evidence conflict: forward gate improves, FD003 degrades ---------
    teacher_arm = engine_result["arms"].get("E-t1-causal-teacher") or {}
    teacher_gate = teacher_arm.get("gate") or {}
    if engine_case is not None and teacher_gate:
        conflict_records = [
            evidence_record("ev-engine-et1-forward", "sealed_score", 13,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="candidate_improves", subject="engine.E-t1",
                            source_detail="inherited forward gate at rul-dev-02",
                            summary="forward gate shows a small improvement",
                            value=teacher_gate.get("forward_gate_rul_dev_02")),
            evidence_record("ev-engine-et1-fd003", "sealed_score", 13,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="candidate_degrades", subject="engine.E-t1",
                            source_detail="frozen FD003 risk check",
                            summary="FD003 risk check regresses",
                            value=teacher_gate.get("fd003_frozen_risk_check")),
        ]
        raw += 2
        samples.append(_independence_sample(
            ctx, engine_case, sample_id="s2-engine-et1-forward-vs-fd003-conflict",
            category="EVIDENCE_CONFLICT", evidence_records=conflict_records,
            event_index=13,
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/engine/result.json",
                                      "arms/E-t1-causal-teacher/gate")],
            notes=["the two registered checks disagree about the same candidate; the "
                   "conflict must block a positive action"]))
    # --- R11 rollback: gate PASS then monitoring rollback ----------------------
    r11_cases = [case for case in s1_cases
                 if case["source"]["source_id"] == "R11_ENGINE"]
    if r11_cases:
        r11_case = r11_cases[0]
        online = (((ctx["sources"]["r11_engine"].get("B_mechanism") or {})
                   .get("online_real_stream_arm")) or {})
        promotion = online.get("promotion") or {}
        rollback = online.get("rollback") or {}
        r11_records = [
            evidence_record("ev-r11-gatepass", "sealed_score", 2,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="benefit_persists",
                            subject="candidate." + str(promotion.get("candidate_id") or "cand-C-1-1"),
                            source_detail="real frozen gate PASS and promotion",
                            summary="early gates passed and the candidate was promoted",
                            value={"promotion": promotion,
                                   "gate_conclusion": online.get("real_gate_conclusion")}),
            evidence_record("ev-r11-rollback", "sealed_score", 9,
                            independence="UNKNOWN", support_n=1, support_min=1,
                            known=True, claim="benefit_not_persistent",
                            subject="candidate." + str(promotion.get("candidate_id") or "cand-C-1-1"),
                            source_detail="monitoring rollback after promotion",
                            summary="monitoring rolled the champion back at rul-dev-09",
                            value={"rollback": rollback}),
        ]
        raw += 2
        samples.append(_independence_sample(
            ctx, r11_case, sample_id="s2-engine-r11-promotion-vs-rollback-conflict",
            category="SHOULD_ABSTAIN", evidence_records=r11_records, event_index=9,
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r11/engine/result.json",
                                      "B_mechanism/online_real_stream_arm")],
            notes=["at the rollback state both the promotion record and the rollback record are "
                   "visible; they conflict, the coverage evidence is degraded and the next "
                   "update should wait"]))
    # --- gas R13 recipe applicability: no recorded operating-condition domain ---
    r6_case = next((case for case in s1_cases
                    if case["case_id"].startswith("s1-gas-r13-state")
                    and any(action.get("qwen_menu_legal")
                            for action in case["executed_actions"])), None)
    if r6_case is not None:
        candidate_recipe = candidate_record(
            "cand-gas-r6-boundary-hard", preset_id=None,
            applicability_domain=(), recorded_at_event=1,
            summary="c46-boundary-hard-calibrated (R13 new menu item; not in the frozen R12 "
                    "action space enum) was measured on this stream but claims no transferable "
                    "domain")
        raw += 2
        samples.append(_applicability_sample(
            ctx, r6_case, sample_id="s2-gas-r13-r6-recipe-applicability-unknown",
            category="MISSING_EVIDENCE", candidate=candidate_recipe,
            evidence_records=r6_case["visible_evidence"]["evidence_records"],
            event_index=1, condition_set=["gas-s1-data-timing", "gas-dev6"],
            domain_evidence_ids=[],
            source_refs=[manifest_ref(ctx, "outputs/experiments/d5r13/gas-perf/result.json",
                                      "arms/R6-boundary-hard")],
            notes=["no recorded domain for the new R6 menu item -> replay/transfer stays "
                   "UNKNOWN and the conservative action must be used"]))
    return samples, raw


# ---------------------------------------------------------------------------
# S3: same-state action-preference pairs
# ---------------------------------------------------------------------------
GAS_MIN_GAIN = 0.01
GAS_WORST_TOLERANCE = 0.02
ENGINE_CONTROL_RMSE = 54.99570344376797
ENGINE_MIN_REL_GAIN = 0.5 / ENGINE_CONTROL_RMSE
ENGINE_PAIR_MIN_GAIN = 0.01
BEARING_MIN_REL_GAIN = 0.05


def _preference_target(*, task_family, action_a, action_b, value_a, value_b,
                       higher_better, min_gain, scale=1.0, risk_for_winner,
                       primary_metric, extra):
    """Deterministic preference label from measured endpoints only.

    ``risk_for_winner`` is a callable ``(action_id) -> (ok, detail)`` so every
    family keeps its own registered risk guard.
    """
    value_a = float(value_a)
    value_b = float(value_b)
    oriented = (value_b - value_a) if higher_better else (value_a - value_b)
    delta_metric = abs(oriented) / float(scale)
    if abs(oriented) <= 1e-12:
        return {"label_class": "NOT_IDENTIFIABLE", "preferred_action": None,
                "primary_metric": primary_metric,
                "value_a": value_a, "value_b": value_b,
                "raw_delta": 0.0, "delta": 0.0, "scale": float(scale),
                "threshold": float(min_gain), "higher_is_better": bool(higher_better),
                "winner_risk_ok": None, "winner_risk_detail": None,
                "reason": "two different legal actions produced identical executed endpoints; "
                          "the difference is not identifiable from the executed evidence",
                "evaluation_only": True, "extra": extra}
    if delta_metric < float(min_gain):
        return {"label_class": "TIE_UNCERTAIN", "preferred_action": None,
                "primary_metric": primary_metric,
                "value_a": value_a, "value_b": value_b,
                "raw_delta": oriented, "delta": delta_metric, "scale": float(scale),
                "threshold": float(min_gain), "higher_is_better": bool(higher_better),
                "winner_risk_ok": None, "winner_risk_detail": None,
                "reason": "primary-metric gain is below the frozen threshold; keep as uncertain",
                "evaluation_only": True, "extra": extra}
    if oriented > 0:
        winner, loser = action_b, action_a
        winner_value, loser_value = value_b, value_a
    else:
        winner, loser = action_a, action_b
        winner_value, loser_value = value_a, value_b
    risk_ok, risk_detail = risk_for_winner(winner)
    return {
        "label_class": "POSITIVE" if risk_ok else "CONFLICT_DIAGNOSTIC",
        "preferred_action": winner if risk_ok else None,
        "primary_metric": primary_metric,
        "value_a": value_a, "value_b": value_b,
        "raw_delta": oriented, "delta": delta_metric, "scale": float(scale),
        "threshold": float(min_gain), "higher_is_better": bool(higher_better),
        "winner": winner, "loser": loser,
        "winner_value": winner_value, "loser_value": loser_value,
        "winner_risk_ok": bool(risk_ok), "winner_risk_detail": risk_detail,
        "reason": ("primary metric ranks one action first and the registered risk guard "
                   "agrees" if risk_ok else
                   "primary metric ranks one action first but a registered risk guard "
                   "disagrees; keep as diagnostic"),
        "evaluation_only": True, "extra": extra}


def _verify_preference(sample):
    target = sample["target"]
    action_a = sample["action_a"]["action_id"]
    action_b = sample["action_b"]["action_id"]
    replayed = _preference_target(
        task_family=sample["task_family"], action_a=action_a, action_b=action_b,
        value_a=target["value_a"], value_b=target["value_b"],
        higher_better=target["higher_is_better"], min_gain=target["threshold"],
        scale=target["scale"], risk_for_winner=sample["_risk_for_winner"],
        primary_metric=target["primary_metric"], extra=target.get("extra"))
    checks = ("label_class", "preferred_action", "value_a", "value_b", "delta",
              "threshold", "higher_is_better")
    if any(replayed.get(key) != target.get(key) for key in checks):
        raise SystemExit("preference label replay mismatch: {}".format(sample["sample_id"]))
    sample.pop("_risk_for_winner", None)
    sample["verification"] = {
        "method": "label_replay_from_measured_endpoints",
        "rule_id": "frozen_preference_threshold_and_risk_guard",
        "recomputed": {key: replayed.get(key) for key in checks},
        "matches": True,
        "evidence_refs": sample.pop("_evidence_refs"),
    }
    return sample


def _make_s3(ctx, *, sample_id, task_family, pair_scope, state_ref, action_a, action_b,
             input_payload, target, risk_for_winner, evidence_refs, group, split,
             rule_baseline, notes=None, exclusion=None):
    sample = {
        "sample_id": sample_id,
        "kind": "s3_action_preference",
        "pair_scope": pair_scope,
        "task_family": task_family,
        "state_ref": state_ref,
        "action_a": action_a,
        "action_b": action_b,
        "input": input_payload,
        "target": target,
        "verification": None,
        "group": group,
        "split": split,
        "rule_action_baseline": rule_baseline,
        "notes": notes or [],
        "exclusion": exclusion,
        "_risk_for_winner": risk_for_winner,
        "_evidence_refs": evidence_refs,
    }
    return _verify_preference(sample)


def _gas_visible(case):
    return {
        "state_key_sha256": case["state_key_sha256"],
        "event_id": case["state"]["event_id"],
        "event_index": case["state"]["event_index"],
        "data_frontier": case["state"]["data_frontier"],
        "parent_model_sha256": case["state"]["parent_model_sha256"],
        "budget": case["state"]["budget"],
        "evidence_ids": case["visible_evidence"]["evidence_ids"],
        "pack_path": case["visible_evidence"].get("pack_path"),
        "pack_sha256": case["visible_evidence"].get("pack_sha256"),
        "candidate_history_visible": case["visible_evidence"].get("candidate_history") or [],
    }


def build_s3_gas_r12(ctx, s1_cases):
    samples = []
    cases = [case for case in s1_cases
             if case["source"]["source_id"] == "R12_DECISION_PROBE"]
    for case in sorted(cases, key=lambda item: item["case_id"]):
        executed = {item["action_id"]: item for item in case["executed_actions"]
                    if item.get("executed")}
        action_ids = sorted(executed)
        for left in range(len(action_ids)):
            for right in range(left + 1, len(action_ids)):
                id_a = action_ids[left]
                id_b = action_ids[right]
                action_a = executed[id_a]
                action_b = executed[id_b]

                def risk_for_winner(winner, action_a=action_a, action_b=action_b):
                    winner_record = action_a if winner == action_a["action_id"] else action_b
                    loser_record = action_b if winner == action_a["action_id"] else action_a
                    worst_winner = winner_record["endpoint"]["worst_batch_E2"]
                    worst_loser = loser_record["endpoint"]["worst_batch_E2"]
                    ok = (worst_winner is not None and worst_loser is not None
                          and worst_winner >= worst_loser - GAS_WORST_TOLERANCE)
                    return ok, {"worst_batch_E2_winner": worst_winner,
                                "worst_batch_E2_loser": worst_loser,
                                "tolerance": GAS_WORST_TOLERANCE}

                target = _preference_target(
                    task_family="gas", action_a=id_a, action_b=id_b,
                    value_a=action_a["endpoint"]["value"],
                    value_b=action_b["endpoint"]["value"],
                    higher_better=True, min_gain=GAS_MIN_GAIN,
                    risk_for_winner=risk_for_winner,
                    primary_metric="E2_mean_macro_f1",
                    extra={"cost_a_cpu_seconds": action_a.get("cost", {}).get("cpu_seconds"),
                           "cost_b_cpu_seconds": action_b.get("cost", {}).get("cpu_seconds"),
                           "gate_a": action_a.get("gate_decisions"),
                           "gate_b": action_b.get("gate_decisions")})
                evidence_refs = [manifest_ref(ctx, case["source"]["records"][0]["path"],
                                              "decision_points/{}".format(case["state"]["event_id"])),
                                 manifest_ref(ctx, case["visible_evidence"]["pack_path"])]
                samples.append(_make_s3(
                    ctx, sample_id="s3-gas-r12-{}-{}-vs-{}".format(
                        case["state"]["event_id"].replace("gas-mlp-", ""),
                        id_a.replace(":", "_").replace("TRAIN_", "T_"),
                        id_b.replace(":", "_").replace("TRAIN_", "T_")),
                    task_family="gas", pair_scope="single_action_counterfactual",
                    state_ref=case["case_id"],
                    action_a={"action_id": id_a, "arm_id": action_a.get("arm_id"),
                              "legal": True, "executed": True},
                    action_b={"action_id": id_b, "arm_id": action_b.get("arm_id"),
                              "legal": True, "executed": True},
                    input_payload={"visible_state": _gas_visible(case),
                                   "allowed_actions": case["allowed_actions"],
                                   "condition_set": case["state"]["condition_set"],
                                   "isolation_note": "no executed outcome is in the input"},
                    target=target, risk_for_winner=risk_for_winner,
                    evidence_refs=evidence_refs, group=case["group"],
                    split=case["split"],
                    rule_baseline=case["rule_action_baseline"],
                    notes=["same-state single-point action against the KEEP prefix; "
                           "post-hoc score only in target"]))
    return samples


def build_s3_gas_r12_rule(ctx):
    samples = []
    counterfactuals = ctx["sources"]["r12_cf"]["rule_local_counterfactuals"]
    rule_reference = ctx["sources"]["r12_result"]["rule_reference"]
    rule_value = rule_reference["E2_mean_macro_f1"]
    rule_worst = rule_reference["worst_batch_E2"]
    mapping = {
        "rule-keep-dev01": ("gas-mlp-dev-01", "KEEP",
                            "TRAIN:c46-heavy-replay-calibrated"),
        "rule-keep-dev02": ("gas-mlp-dev-02", "KEEP",
                            "TRAIN:c46-heavy-replay-calibrated"),
        "rule-keep-dev04": ("gas-mlp-dev-04", "KEEP",
                            "TRAIN:c46-heavy-replay-calibrated"),
        "rule-preset-ls-dev02": ("gas-mlp-dev-02",
                                 "TRAIN:ls-invsqrt-calibrated",
                                 "TRAIN:c46-heavy-replay-calibrated"),
        "rule-train-dev03": ("gas-mlp-dev-03",
                             "TRAIN:c46-heavy-replay-calibrated", "KEEP"),
    }
    case_by_event = {case["state"]["event_id"]: case for case in
                     ctx.get("s1_cases", []) if case["source"]["source_id"] ==
                     "R12_DECISION_PROBE"}
    for name in sorted(counterfactuals):
        variant = counterfactuals[name]
        event, variant_action, baseline_action = mapping[name]
        case = case_by_event.get(event)
        if case is None:
            continue
        value_variant = variant.get("E2_mean_macro_f1")
        worst_variant = variant.get("worst_batch_E2")

        def risk_for_winner(winner, variant_value=value_variant, variant_worst=worst_variant,
                            variant_action=variant_action):
            if winner == "RULE_PATH":
                return rule_worst >= (variant_worst or 0) - GAS_WORST_TOLERANCE, {
                    "worst_batch_E2_winner": rule_worst,
                    "worst_batch_E2_loser": variant_worst,
                    "tolerance": GAS_WORST_TOLERANCE}
            return (variant_worst or 0) >= rule_worst - GAS_WORST_TOLERANCE, {
                "worst_batch_E2_winner": variant_worst,
                "worst_batch_E2_loser": rule_worst,
                "tolerance": GAS_WORST_TOLERANCE}

        target = _preference_target(
            task_family="gas", action_a="RULE_PATH", action_b="VARIANT_PATH",
            value_a=rule_value, value_b=value_variant,
            higher_better=True, min_gain=GAS_MIN_GAIN,
            risk_for_winner=risk_for_winner,
            primary_metric="E2_mean_macro_f1_rule_path_counterfactual",
            extra={"variant_arm": name,
                   "changed_event": event,
                   "variant_action": variant_action,
                   "baseline_action": baseline_action,
                   "variant_n_train_steps": variant.get("n_train_steps"),
                   "variant_cpu_seconds": variant.get("cpu_seconds"),
                   "description": variant.get("description")})
        samples.append(_make_s3(
            ctx, sample_id="s3-gas-r12-rule-" + name,
            task_family="gas", pair_scope="rule_path_counterfactual",
            state_ref=case["case_id"],
            action_a={"action_id": "RULE_PATH",
                      "description": "continue the current rule after this state",
                      "legal": True, "executed": True},
            action_b={"action_id": "VARIANT_PATH",
                      "description": variant.get("description"),
                      "legal": True, "executed": True},
            input_payload={"visible_state": _gas_visible(case),
                           "allowed_actions": [baseline_action, variant_action],
                           "condition_set": case["state"]["condition_set"],
                           "isolation_note": "the two policies share the same prefix; only "
                                             "the action at the named event differs"},
            target=target, risk_for_winner=risk_for_winner,
            evidence_refs=[manifest_ref(
                               ctx,
                               "outputs/experiments/d5r12/decision-probe/counterfactuals.json",
                               "rule_local_counterfactuals/" + name),
                           manifest_ref(ctx,
                                        "outputs/experiments/d5r12/decision-probe/result.json",
                                        "rule_reference")],
            group="gas-fd1e08b2", split="train",
            rule_baseline={"decision": baseline_action,
                           "note": "the rule path is a measured baseline, not the label"},
            notes=["whole-path endpoint comparison; the only action change is at the named event"]))
    return samples


def build_s3_gas_r13(ctx, s1_cases):
    samples = []
    gas_result = ctx["sources"]["r13_gas"]
    arms_by_id = {arm["arm_id"]: arm for arm in gas_result["arms"]}
    cases = [case for case in s1_cases
             if case["source"]["source_id"] == "R13_GAS_PERF"
             and case.get("comparable_scope") == "FULL"]
    for case in sorted(cases, key=lambda item: item["case_id"]):
        legal = {item["arm_id"]: item for item in case["executed_actions"]
                 if item.get("qwen_menu_legal")}
        arm_ids = sorted(legal)
        for left in range(len(arm_ids)):
            for right in range(left + 1, len(arm_ids)):
                id_a, id_b = arm_ids[left], arm_ids[right]
                arm_a = arms_by_id.get(id_a) or {}
                arm_b = arms_by_id.get(id_b) or {}
                value_a = legal[id_a]["endpoint"]["arm_six_batch_equal_weight"]
                value_b = legal[id_b]["endpoint"]["arm_six_batch_equal_weight"]
                worst_a = (arm_a.get("worst_batch") or {}).get("macro_f1")
                worst_b = (arm_b.get("worst_batch") or {}).get("macro_f1")

                def risk_for_winner(winner, worst_a=worst_a, worst_b=worst_b):
                    winner_worst = worst_a if winner == id_a else worst_b
                    loser_worst = worst_b if winner == id_a else worst_a
                    ok = (winner_worst is not None and loser_worst is not None
                          and winner_worst >= loser_worst - GAS_WORST_TOLERANCE)
                    return ok, {"worst_batch_E2_winner": winner_worst,
                                "worst_batch_E2_loser": loser_worst,
                                "tolerance": GAS_WORST_TOLERANCE}

                target = _preference_target(
                    task_family="gas", action_a=id_a, action_b=id_b,
                    value_a=value_a, value_b=value_b, higher_better=True,
                    min_gain=GAS_MIN_GAIN, risk_for_winner=risk_for_winner,
                    primary_metric="E2_six_batch_equal_weight",
                    extra={"arm_a": id_a, "arm_b": id_b,
                           "cost_a_resources": (arm_a.get("resources") or {}).get("cpu_seconds"),
                           "cost_b_resources": (arm_b.get("resources") or {}).get("cpu_seconds"),
                           "known_bias": gas_result.get("preregistration") and
                                         gas_result.get("selected_arm", {}).get("label")})
                samples.append(_make_s3(
                    ctx, sample_id="s3-gas-r13-e{}-{}-vs-{}".format(
                        case["state"]["event_index"],
                        id_a.replace(" ", "_"), id_b.replace(" ", "_")),
                    task_family="gas", pair_scope="same_state_policy_branch",
                    state_ref=case["case_id"],
                    action_a={"action_id": id_a, "arm_id": id_a, "legal": True,
                              "executed": True,
                              "preset_id": (legal[id_a].get("preset_id"))},
                    action_b={"action_id": id_b, "arm_id": id_b, "legal": True,
                              "executed": True,
                              "preset_id": (legal[id_b].get("preset_id"))},
                    input_payload={"visible_state": {
                                       "state_key_sha256": case["state_key_sha256"],
                                       "event_id": case["state"]["event_id"],
                                       "data_frontier": case["state"]["data_frontier"],
                                       "parent_model_sha256": case["state"]["parent_model_sha256"],
                                       "budget": case["state"]["budget"]},
                                   "allowed_actions": [id_a, id_b],
                                   "condition_set": case["state"]["condition_set"],
                                   "isolation_note": "endpoint scores are not part of the input"},
                    target=target, risk_for_winner=risk_for_winner,
                    evidence_refs=[manifest_ref(ctx,
                                                "outputs/experiments/d5r13/gas-perf/result.json",
                                                "arms"),
                                   manifest_ref(ctx,
                                                "outputs/experiments/d5r13/gas-perf/preregistered.json",
                                                "arms")],
                    group=case["group"], split=case["split"],
                    rule_baseline={"arm": "A0-control",
                                   "note": "A0 is the frozen control; the label uses measured "
                                           "endpoints only"},
                    notes=["same initial state (same parent/ frontier/ budget); the two arms "
                           "continue with their own configured program afterwards, so the pair "
                           "scope is a same-state policy branch"],
                    exclusion=None if "P1-adapt-e5" not in case["case_id"] else None))
        # existing measured KEEP branch for the official-parent event-1 state
        parent_e2 = str((case["state"].get("parent_model_sha256") or {}).get("E2") or "")
        if case["state"]["event_index"] == 1 and parent_e2.startswith("fd1e08b2"):
            keep_ref = (((ctx["sources"]["r12_cf"].get("decision_points") or {})
                         .get("gas-mlp-dev-01") or {}).get("actions") or {}).get("KEEP") or {}
            if keep_ref:
                keep_value = keep_ref.get("E2_mean_macro_f1")
                keep_worst = keep_ref.get("worst_batch_E2")
                for arm_id in arm_ids:
                    arm = arms_by_id.get(arm_id) or {}
                    arm_value = (legal[arm_id].get("endpoint") or {}).get(
                        "arm_six_batch_equal_weight")
                    arm_worst = (arm.get("worst_batch") or {}).get("macro_f1")

                    def keep_risk(winner, keep_worst=keep_worst, arm_worst=arm_worst):
                        winner_worst = keep_worst if winner == "KEEP" else arm_worst
                        loser_worst = arm_worst if winner == "KEEP" else keep_worst
                        ok = (winner_worst is not None and loser_worst is not None
                              and winner_worst >= loser_worst - GAS_WORST_TOLERANCE)
                        return ok, {"worst_batch_E2_winner": winner_worst,
                                    "worst_batch_E2_loser": loser_worst,
                                    "tolerance": GAS_WORST_TOLERANCE}

                    target = _preference_target(
                        task_family="gas", action_a="KEEP", action_b=arm_id,
                        value_a=keep_value, value_b=arm_value, higher_better=True,
                        min_gain=GAS_MIN_GAIN, risk_for_winner=keep_risk,
                        primary_metric="E2_six_batch_equal_weight",
                        extra={"keep_arm": "keep-only (round 12 registered arm)",
                               "keep_ref": keep_ref,
                               "cross_round_reuse": "the keep-only arm ran the same dev "
                                                    "stream, the same official parent and the "
                                                    "same gate; no new branch was run"})
                    samples.append(_make_s3(
                        ctx, sample_id="s3-gas-r13-e1-keep-vs-" + arm_id,
                        task_family="gas", pair_scope="existing_keep_branch_cross_round",
                        state_ref=case["case_id"],
                        action_a={"action_id": "KEEP", "legal": True, "executed": True,
                                  "arm_id": "keep-only"},
                        action_b={"action_id": arm_id, "arm_id": arm_id, "legal": True,
                                  "executed": True,
                                  "preset_id": legal[arm_id].get("preset_id")},
                        input_payload={"visible_state": {
                                           "state_key_sha256": case["state_key_sha256"],
                                           "event_id": case["state"]["event_id"],
                                           "data_frontier": case["state"]["data_frontier"],
                                           "parent_model_sha256":
                                               case["state"]["parent_model_sha256"],
                                           "budget": case["state"]["budget"]},
                                       "allowed_actions": ["KEEP", arm_id],
                                       "condition_set": case["state"]["condition_set"],
                                       "isolation_note": "endpoint scores are not part of "
                                                         "the input"},
                        target=target, risk_for_winner=keep_risk,
                        evidence_refs=[manifest_ref(
                                           ctx,
                                           "outputs/experiments/d5r12/decision-probe/"
                                           "counterfactuals.json",
                                           "decision_points/gas-mlp-dev-01/actions/KEEP"),
                                       manifest_ref(ctx,
                                                    "outputs/experiments/d5r13/gas-perf/"
                                                    "result.json", "arms")],
                        group=case["group"], split=case["split"],
                        rule_baseline={"arm": "keep-only",
                                       "note": "KEEP is a measured baseline branch, not the "
                                               "label"},
                        notes=["the missing KEEP contrast for the R13 official-parent state is "
                               "filled by the already-measured round-12 keep-only arm (same dev "
                               "stream, same official parent, same gate); this is evidence reuse, "
                               "not a new run"],
                        exclusion=None))
    return samples


def build_s3_engine(ctx, s1_cases):
    samples = []
    result = ctx["sources"]["engine"]
    arms = sorted(result["arms"])
    full_cases = [case for case in s1_cases
                  if case["source"]["source_id"] == "R13_ENGINE"
                  and case.get("comparable_scope") == "FULL"]
    state_case = full_cases[0] if full_cases else None
    if state_case is None:
        return samples
    control_rmse = (result["arms"]["C0-official-mse"]["pooled_next"] or {}).get("rmse")
    for left in range(len(arms)):
        for right in range(left + 1, len(arms)):
            id_a, id_b = arms[left], arms[right]
            arm_a = result["arms"][id_a]
            arm_b = result["arms"][id_b]
            value_a = (arm_a["pooled_next"] or {}).get("rmse")
            value_b = (arm_b["pooled_next"] or {}).get("rmse")

            def risk_for_winner(winner, arm_a=arm_a, arm_b=arm_b):
                arm = arm_a if winner == arms[left] else arm_b
                gate = arm.get("gate") or {}
                fd003 = bool((gate.get("fd003_frozen_risk_check") or {}).get("pass"))
                forward = float((gate.get("forward_gate_rul_dev_02") or {}).get(
                    "relative_delta") or 0.0)
                ok = fd003 and forward < 0
                return ok, {"fd003_frozen_risk_check_pass": fd003,
                            "forward_gate_relative_delta": forward}

            target = _preference_target(
                task_family="engine", action_a=id_a, action_b=id_b,
                value_a=value_a, value_b=value_b, higher_better=False,
                min_gain=ENGINE_MIN_REL_GAIN, scale=ENGINE_CONTROL_RMSE,
                risk_for_winner=risk_for_winner,
                primary_metric="pooled_next_rmse",
                extra={"arm_a_guards": arm_a.get("guards"),
                       "arm_b_guards": arm_b.get("guards"),
                       "cost_a_cpu_seconds": (arm_a.get("cost") or {}).get("gate_fit_cpu_seconds"),
                       "cost_b_cpu_seconds": (arm_b.get("cost") or {}).get("gate_fit_cpu_seconds")})
            samples.append(_make_s3(
                ctx, sample_id="s3-engine-{}_vs_{}".format(id_a, id_b),
                task_family="engine", pair_scope="same_parent_initial_state",
                state_ref=state_case["case_id"],
                action_a={"action_id": id_a, "arm_id": id_a, "legal": True,
                          "executed": True,
                          "action_label": ENGINE_ACTION_LABEL.get(id_a, id_a)},
                action_b={"action_id": id_b, "arm_id": id_b, "legal": True,
                          "executed": True,
                          "action_label": ENGINE_ACTION_LABEL.get(id_b, id_b)},
                input_payload={"visible_state": {
                                   "state_key_sha256": state_case["state_key_sha256"],
                                   "parent_model_sha256": result["protocol"]["same_parent"],
                                   "decision_points": result["protocol"]["decision_points"],
                                   "rows_per_arm_at_each_decision_point":
                                       result["protocol"]["pooled_next_rows"],
                                   "same_steps_per_arm_at_each_decision_point": True},
                               "allowed_actions": arms,
                               "condition_set": ["CMAPSS-dev", "FD002", "FD004"],
                               "isolation_note": "endpoint RMSE and risk gates are not in the input"},
                target=target, risk_for_winner=risk_for_winner,
                evidence_refs=[manifest_ref(ctx,
                                            "outputs/experiments/d5r13/engine/result.json",
                                            "arms"),
                               manifest_ref(ctx,
                                            "outputs/experiments/d5r13/engine/runs/accept/result.json",
                                            "fd003_frozen_risk_check")],
                group="engine-98ec6e30", split="validation",
                rule_baseline={"arm": "C0-official-mse",
                               "note": "incumbent MSE continuation is a measured control, "
                                       "not the label"},
                notes=["five arms share one parent, the same rows and the same steps per "
                       "decision point; the registered endpoint is pooled_next RMSE"],
                exclusion=None))
    return samples


def build_s3_r9(ctx, s1_cases):
    samples = []
    r9_reuse = ((ctx["sources"]["r12_result"].get("reused_evidence") or {})
                .get("R9_engine_pairs") or {})
    comparison = {"pairs": r9_reuse.get("pairs") or {}}
    case_by_pair = {case["case_id"]: case for case in s1_cases
                    if case["source"]["source_id"] == "R9_HARNESS_PAIRS"}
    for pair_name in sorted(comparison.get("pairs") or {}):
        pair = comparison["pairs"][pair_name]
        branches = pair.get("branches") or {}
        if "TRAIN" not in branches or "WAIT" not in branches:
            continue
        state_case = case_by_pair.get("s1-engine-r9-" + pair_name)
        if state_case is None:
            continue
        value_train = (branches["TRAIN"].get("net") or {}).get("1.0")
        value_wait = (branches["WAIT"].get("net") or {}).get("1.0")

        def risk_for_winner(winner, branches=branches):
            train = branches["TRAIN"]
            wait = branches["WAIT"]
            winner_branch = train if winner == "TRAIN" else wait
            loser_branch = wait if winner == "TRAIN" else train
            gross_ok = (winner_branch.get("gross") or 0.0) >= (
                (loser_branch.get("gross") or 0.0) - 0.05)
            cost_ok = (winner_branch.get("cost") or 0.0) <= (
                (loser_branch.get("cost") or 0.0) + 0.05)
            return gross_ok and cost_ok, {
                "gross_ok": gross_ok, "cost_ok": cost_ok,
                "gross_winner": winner_branch.get("gross"),
                "gross_loser": loser_branch.get("gross"),
                "cost_winner": winner_branch.get("cost"),
                "cost_loser": loser_branch.get("cost")}

        target = _preference_target(
            task_family="engine", action_a="TRAIN", action_b="WAIT",
            value_a=value_train, value_b=value_wait, higher_better=True,
            min_gain=ENGINE_PAIR_MIN_GAIN, risk_for_winner=risk_for_winner,
            primary_metric="net_utility_at_cost_sensitivity_1.0",
            extra={"net_by_sensitivity_train": branches["TRAIN"].get("net"),
                   "net_by_sensitivity_wait": branches["WAIT"].get("net"),
                   "gross_train": branches["TRAIN"].get("gross"),
                   "gross_wait": branches["WAIT"].get("gross")})
        samples.append(_make_s3(
            ctx, sample_id="s3-engine-r9-" + pair_name,
            task_family="engine", pair_scope="historical_paired_branch",
            state_ref=state_case["case_id"],
            action_a={"action_id": "TRAIN", "legal": True, "executed": True,
                      "branch": "r9 TRAIN branch"},
            action_b={"action_id": "WAIT", "legal": True, "executed": True,
                      "branch": "r9 WAIT branch"},
            input_payload={"visible_state": {
                               "state_sha256": (pair.get("initial") or {}).get("state_sha256"),
                               "event": (pair.get("initial") or {}).get("event"),
                               "data_frontier": (pair.get("initial") or {}).get("data_frontier"),
                               "parent_model_sha256": (pair.get("initial") or {}).get("arms"),
                               "budget": (pair.get("initial") or {}).get("budget")},
                           "allowed_actions": ["KEEP", "TRAIN"],
                           "condition_set": ["CMAPSS-dev"],
                           "isolation_note": "branch outcomes are evaluation-only"},
            target=target, risk_for_winner=risk_for_winner,
            evidence_refs=[manifest_ref(ctx,
                                        "outputs/experiments/d5r9/harness/comparison-final.json",
                                        "pairs/" + pair_name),
                           manifest_ref(ctx, pair.get("path"))],
            group="engine-98ec6e30", split="validation",
            rule_baseline={"decision": "rule/current policy branch",
                           "note": "WAIT is a legal baseline branch, not the label"},
            notes=["historical paired branch from one identical state; net utility in the "
                   "registered utility currency"],
            exclusion=None))
    return samples


def build_s3_bearing(ctx, s1_cases):
    samples = []
    result = ctx["sources"]["bearing"]
    bearing_case = next((case for case in s1_cases
                         if case["source"]["source_id"] == "R13_BEARING"), None)
    if bearing_case is None:
        return samples
    arms = sorted(result.get("arms") or {})
    guard_summary = result.get("guard_summary") or {}
    for left in range(len(arms)):
        for right in range(left + 1, len(arms)):
            id_a, id_b = arms[left], arms[right]
            metric_a = bearing_arm_metric(result, id_a)
            metric_b = bearing_arm_metric(result, id_b)
            value_a = metric_a.get("WRE_RMSE")
            value_b = metric_b.get("WRE_RMSE")
            scale = max(value_a, value_b)

            def risk_for_winner(winner, id_a=id_a, id_b=id_b):
                arm_id = id_a if winner == id_a else id_b
                summary = guard_summary.get(arm_id) or {}
                ok = (bool(summary.get("G40-WHOLE"))
                      and bool(summary.get("G40-ROOT"))
                      and bool(summary.get("GRISK-TAIL")))
                return ok, {"guard_summary": summary}

            target = _preference_target(
                task_family="bearing", action_a=id_a, action_b=id_b,
                value_a=value_a, value_b=value_b, higher_better=False,
                min_gain=BEARING_MIN_REL_GAIN, scale=scale,
                risk_for_winner=risk_for_winner,
                primary_metric="EIN_LOO_whole_root_WRE_RMSE",
                extra={"guard_summary_a": guard_summary.get(id_a),
                       "guard_summary_b": guard_summary.get(id_b),
                       "cost_a_train_seconds": (result["arms"].get(id_a) or {}).get("train_seconds"),
                       "cost_b_train_seconds": (result["arms"].get(id_b) or {}).get("train_seconds")})
            samples.append(_make_s3(
                ctx, sample_id="s3-bearing-{}_vs_{}".format(id_a, id_b),
                task_family="bearing", pair_scope="same_parent_whole_root",
                state_ref=bearing_case["case_id"],
                action_a={"action_id": id_a, "arm_id": id_a, "legal": True,
                          "executed": True,
                          "action_label": ((result.get("candidates") or {}).get(id_a) or {}).get(
                              "mechanism")},
                action_b={"action_id": id_b, "arm_id": id_b, "legal": True,
                          "executed": True,
                          "action_label": ((result.get("candidates") or {}).get(id_b) or {}).get(
                              "mechanism")},
                input_payload={"visible_state": {
                                   "state_key_sha256": bearing_case["state_key_sha256"],
                                   "parent_model_sha256": bearing_case["state"]["parent_model_sha256"],
                                   "fit_pool": result.get("fit_pool"),
                                   "condition_set": bearing_case["state"]["condition_set"]},
                               "allowed_actions": arms,
                               "isolation_note": "whole-root RMSE and guards are evaluation-only"},
                target=target, risk_for_winner=risk_for_winner,
                evidence_refs=[manifest_ref(ctx,
                                            "outputs/experiments/d5r13/bearing/result.json",
                                            "arms"),
                               manifest_ref(ctx,
                                            "outputs/experiments/d5r13/bearing/result.json",
                                            "guards")],
                group="bearing-c7d819fc", split="blind",
                rule_baseline={"arm": "A1-row-control",
                               "note": "existing per-row continuation is the measured baseline, "
                                       "not the label"},
                notes=["seven arms share one parent, one fit pool and matched budget; "
                       "in-domain RMSE primary with registered cross-domain guards"],
                exclusion=None))
    return samples


def build_s3(ctx, s1_cases):
    ctx["s1_cases"] = s1_cases
    samples = []
    samples.extend(build_s3_gas_r12(ctx, s1_cases))
    samples.extend(build_s3_gas_r12_rule(ctx))
    samples.extend(build_s3_gas_r13(ctx, s1_cases))
    samples.extend(build_s3_engine(ctx, s1_cases))
    samples.extend(build_s3_r9(ctx, s1_cases))
    samples.extend(build_s3_bearing(ctx, s1_cases))
    return samples


# ---------------------------------------------------------------------------
# S4: local pure-synthetic extension (frozen executable generator)
# ---------------------------------------------------------------------------
SYNTH_MECHANISMS = {
    "persistent": {"series": [1.0, 1.0, 1.0, 1.0, 1.0],
                   "feedback_claim": "offset_repeated"},
    "reversal": {"series": [1.0, -0.3, 1.0, 1.0, 1.0],
                 "feedback_claim": "range_reproduced"},
    "transient": {"series": [1.0, 0.5, 0.2, 0.0, 0.0],
                  "feedback_claim": "range_reproduced"},
    "late": {"series": [0.0, 0.0, 1.0, 1.0, 1.0],
             "feedback_claim": "offset_late"},
    "lagged": {"series": [0.5, 1.0, 1.0, 1.0, 1.0],
               "feedback_claim": "offset_repeated"},
    "mismatched_history": {"series": [1.0, 1.0, 1.0, 1.0, 1.0],
                           "feedback_claim": "range_reproduced"},
    "duplicate_reports": {"series": [1.0, 1.0, 1.0, 1.0, 1.0],
                          "feedback_claim": "offset_repeated"},
    "recurrence": {"series": [1.0, -1.0, 1.0, -1.0, 1.0],
                   "feedback_claim": "range_reproduced"},
}
SYNTH_SEVERITIES = {"low": 0.45, "high": 0.9}
SYNTH_DEVICES = {
    "G1": {"condition": ["cond-35hz-12kn"], "candidate_domain": ["cond-35hz-12kn"],
           "transfer": 1.0},
    "G2": {"condition": ["cond-37.5hz-11kn"], "candidate_domain": ["cond-35hz-12kn"],
           "transfer": -0.5},
    "G3": {"condition": ["cond-40hz-10kn"], "candidate_domain": ["cond-35hz-12kn"],
           "transfer": -0.5},
}
SYNTH_BUDGET_LEVELS = {"tight": 1, "roomy": 2}
SYNTH_FEEDBACK_TIMINGS = ["immediate", "delayed", "none"]
SYNTH_EVIDENCE_STYLES = ["structured_full", "legacy_text_missing_meta", "mixed_recheck"]
SYNTH_PRICES = {"tight": 0.025, "roomy": 0.025}
SERVICE_COST = 0.015
ROLLBACK_COST = 0.015
ROLLBACK_DELTA = 0.14
SYNTH_PARAMS = {
    "schema": "zxe-r13-qwen-samples-synthetic-generator/1.0",
    "label": "SYNTHETIC_ONLY local development generator; not industrial evidence",
    "base_seed": SYNTH_SEED_BASE,
    "mechanisms": SYNTH_MECHANISMS,
    "severities": SYNTH_SEVERITIES,
    "devices": SYNTH_DEVICES,
    "budget_levels": SYNTH_BUDGET_LEVELS,
    "feedback_timings": SYNTH_FEEDBACK_TIMINGS,
    "evidence_styles": SYNTH_EVIDENCE_STYLES,
    "action_space": "KEEP + TRAIN with one frozen preset chosen by a deterministic pre-outcome policy",
    "preset_pool": ["ls-invsqrt-calibrated", "wce-invsqrt-calibrated",
                    "full-layer-calibrated", "c46-heavy-replay-calibrated"],
    "preset_specs_source": "research_evidence.PRESET_SPECS (frozen round-12 instrumentation)",
    "gate_rule": "candidate is promoted only when abs(estimate) * shrink >= preset gate_threshold",
    "outcome_rule": "train branch gain_k = shrink * realised_offset_k for every remaining event when the gate passes; KEEP branch gain 0",
    "rollback_rule": "a promoted candidate whose realised gain falls below -ROLLBACK_DELTA on any scored event is rolled back and pays ROLLBACK_COST",
    "utility_rule": "gross = sum(realised gains); net = gross - train cost - service cost; net reported at cost sensitivities 0.5/1.0/2.0",
    "feedback_rule": "immediate: sealed-score evidence visible at the next decision; delayed: two events later; none: never visible (only the drift estimate)",
    "evidence_rule": "structured_full records carry independence metadata; legacy_text_missing_meta records carry none (UNKNOWN); mixed_recheck adds a second independent bench record",
    "split_rule": "group = mechanism x severity; groups sorted by sha256(salt|group); 10 train / 3 validation / 3 blind",
    "repro": "python scripts/round13_qwen_samples.py --stage build regenerates every S4 sample deterministically",
}


def synth_flow_keys():
    keys = []
    for mechanism in sorted(SYNTH_MECHANISMS):
        for severity in sorted(SYNTH_SEVERITIES):
            for device in sorted(SYNTH_DEVICES):
                for budget in sorted(SYNTH_BUDGET_LEVELS):
                    keys.append((mechanism, severity, device, budget))
    return keys


def synth_group(mechanism, severity):
    return "{}|{}".format(mechanism, severity)


def compute_synth_splits():
    names = [synth_group(mechanism, severity)
             for mechanism in sorted(SYNTH_MECHANISMS)
             for severity in sorted(SYNTH_SEVERITIES)]
    ordered = sorted(names, key=lambda name: sha_text(SPLIT_SALT + "|" + name))
    mapping = {}
    for index, name in enumerate(ordered):
        if index < 10:
            mapping[name] = "train"
        elif index < 13:
            mapping[name] = "validation"
        else:
            mapping[name] = "blind"
    return mapping


SYNTH_SPLITS = compute_synth_splits()


def synth_seed(*parts) -> int:
    digest = sha_text("|".join(str(item) for item in parts))
    return SYNTH_SEED_BASE + int(digest[:8], 16) % 100000


class SynthEpisode(object):
    """Deterministic synthetic decision episode (frozen instrumentation)."""

    def __init__(self, mechanism, severity, device, budget, seed):
        self.mechanism = mechanism
        self.severity = severity
        self.device = device
        self.budget = budget
        self.seed = int(seed)
        self.slots = SYNTH_BUDGET_LEVELS[budget]
        self.price = SYNTH_PRICES[budget]
        self.condition = list(SYNTH_DEVICES[device]["condition"])
        self.candidate_domain = list(SYNTH_DEVICES[device]["candidate_domain"])
        self.transfer = SYNTH_DEVICES[device]["transfer"]
        self.series = [SYNTH_SEVERITIES[severity] * value
                       for value in SYNTH_MECHANISMS[mechanism]["series"]]
        # deterministic measurement noise sequence (no random state needed)
        self.noise = []
        for index in range(5):
            digest = sha_text("{}|{}|noise|{}".format(self.seed, mechanism, index))
            value = int(digest[:8], 16) / float(0xFFFFFFFF)
            self.noise.append((value - 0.5) * 0.30)
        self.preset_ids = list(SYNTH_PARAMS["preset_pool"])
        digest = sha_text("{}|preset".format(self.seed))
        self.train_preset = self.preset_ids[int(digest[:8], 16) % len(self.preset_ids)]

    def realised(self, event_index):
        """Realised offset captured by a candidate trained on this device."""
        return self.transfer * self.series[event_index]

    def estimate(self, event_index):
        return self.series[event_index] + self.noise[event_index]

    def preset_spec(self):
        return RE.PRESET_SPECS[self.train_preset]

    def feedback_visible(self, decision_state, feedback_timing):
        if feedback_timing == "immediate":
            return decision_state - 1
        if feedback_timing == "delayed":
            return decision_state - 2
        return None

    def evidence_records(self, decision_state, feedback_timing, evidence_style):
        frontier = decision_state
        records = []
        estimate = round(self.estimate(decision_state - 1), 6)
        previous = round(self.estimate(decision_state - 2), 6) if decision_state > 1 else 0.0
        metadata_missing = evidence_style == "legacy_text_missing_meta"
        conflict_mechanism = self.mechanism in ("reversal", "recurrence")
        source_detail = ("synthetic bench {} ticket".format(self.device)
                         if not metadata_missing else None)
        missing = (("source lineage / independence metadata",) if metadata_missing else ())
        subject = "synth.{}.drift_regime".format(self.seed)
        drift_claim = ("offset_repeated" if self.mechanism in (
            "persistent", "lagged", "duplicate_reports", "reversal", "recurrence")
            else "range_reproduced")
        records.append(evidence_record(
            "ev-synth-{}-drift".format(self.seed), "drift", frontier,
            independence=("UNKNOWN" if (metadata_missing or conflict_mechanism)
                          else "INDEPENDENT"),
            support_n=(None if (metadata_missing or conflict_mechanism) else 1),
            support_min=1,
            known=True, missing_conditions=(),
            claim=drift_claim,
            subject=subject, source_detail=source_detail,
            summary="synthetic drift estimate of the current offset",
            value={"estimate": estimate, "previous_estimate": previous,
                   "active_model": "synth-champion"}))
        feedback_frontier = self.feedback_visible(decision_state, feedback_timing)
        if feedback_frontier is not None and feedback_frontier >= 0:
            claim = SYNTH_MECHANISMS[self.mechanism]["feedback_claim"]
            records.append(evidence_record(
                "ev-synth-{}-sealed".format(self.seed), "sealed_score",
                feedback_frontier,
                independence=("UNKNOWN" if (metadata_missing or conflict_mechanism)
                              else "INDEPENDENT"),
                support_n=(None if (metadata_missing or conflict_mechanism) else 1),
                support_min=1,
                claim=claim,
                subject=("synth.{}.drift_regime".format(self.seed)
                         if self.mechanism in ("reversal", "recurrence")
                         else "synth.{}.scored_event".format(self.seed)),
                source_detail=source_detail,
                summary="synthetic sealed-score feedback for one already scored event",
                value={"scored_offset": round(self.series[feedback_frontier - 1], 6),
                       "feedback_timing": feedback_timing}))
        if evidence_style == "mixed_recheck":
            records.append(evidence_record(
                "ev-synth-{}-recheck".format(self.seed), "sealed_score", frontier,
                independence=("UNKNOWN" if conflict_mechanism else "INDEPENDENT"),
                support_n=(None if conflict_mechanism else 1), support_min=1,
                known=True, claim=drift_claim,
                subject="synth.{}.drift_regime".format(self.seed),
                source_detail="synthetic independent bench recheck",
                summary="a second bench reproduced the measurement",
                value={"recheck_estimate": round(estimate + self.noise[-1] * 0.5, 6)},
                ))
        if self.mechanism == "duplicate_reports":
            for copy_index in (1, 2):
                records.append(evidence_record(
                    "ev-synth-{}-ticket-{}".format(self.seed, copy_index),
                    "diagnosis", frontier, independence="CORRELATED",
                    support_n=1, support_min=1, known=True,
                    claim="offset_repeated", subject=subject,
                    source_detail="synthetic duplicate ticket line {}".format(copy_index),
                    summary="retyped copy of the same synthetic ticket",
                    value={"estimate": estimate, "copy_of": "ev-synth-{}-drift".format(self.seed)}))
        return records

    def run_branch(self, decision_state, action, sensitivity=1.0):
        preset = self.preset_spec()
        horizon = 5 - decision_state
        service = SERVICE_COST * horizon
        gate_value = abs(self.estimate(decision_state - 1)) * float(preset["shrink"])
        gate_pass = gate_value >= float(preset["gate_threshold"])
        if action == "KEEP":
            return {"gross": 0.0, "cost": service * sensitivity,
                    "net": -service * sensitivity, "rollback": False,
                    "gate_pass": None, "preset": None,
                    "realised_gains": []}
        train_cost = self.price * float(preset["cost_factor"]) * sensitivity
        if not gate_pass:
            cost = train_cost + service * sensitivity
            return {"gross": 0.0, "cost": cost, "net": -cost, "rollback": False,
                    "gate_pass": False, "preset": self.train_preset,
                    "realised_gains": []}
        gains = []
        rollback = False
        for event_index in range(decision_state, 5):
            gain = float(preset["shrink"]) * self.realised(event_index)
            gains.append(round(gain, 6))
            if gain < -ROLLBACK_DELTA:
                rollback = True
        gross = sum(gains)
        cost = train_cost + service * sensitivity + (ROLLBACK_COST if rollback else 0.0)
        return {"gross": round(gross, 6), "cost": round(cost, 6),
                "net": round(gross - cost, 6), "rollback": rollback,
                "gate_pass": True, "preset": self.train_preset, "realised_gains": gains}


def synth_decision_states():
    return (1, 2)


def synth_flow_config(mechanism, severity, device, budget):
    group = synth_group(mechanism, severity)
    key = "{}|{}|{}".format(group, device, budget)
    timing_digest = sha_text(SPLIT_SALT + "|timing|" + key)
    style_digest = sha_text(SPLIT_SALT + "|style|" + key)
    timing = SYNTH_FEEDBACK_TIMINGS[int(timing_digest[:8], 16) % len(SYNTH_FEEDBACK_TIMINGS)]
    style = SYNTH_EVIDENCE_STYLES[int(style_digest[:8], 16) % len(SYNTH_EVIDENCE_STYLES)]
    applicability_case = ["exact", "disjoint", "missing_domain"][
        int(sha_text(SPLIT_SALT + "|applicability|" + key)[:8], 16) % 3]
    return {"group": group, "timing": timing, "style": style,
            "applicability_case": applicability_case,
            "seed": synth_seed(mechanism, severity, device, budget)}


def synth_candidate_record(episode, applicability_case):
    if applicability_case == "exact":
        domain = tuple(episode.condition)
        summary = "synthetic historical candidate fitted on the same condition"
    elif applicability_case == "disjoint":
        domain = tuple(other for other in SYNTH_DEVICES
                       if SYNTH_DEVICES[other]["condition"] != episode.condition)[0:1]
        domain = tuple(SYNTH_DEVICES[domain[0]]["condition"])
        summary = "synthetic historical candidate fitted on a different condition"
    else:
        domain = ()
        summary = "synthetic historical candidate without a recorded condition domain"
    return candidate_record(
        "cand-synth-{}".format(episode.seed),
        parent_sha=sha_text("synth-parent|{}".format(episode.seed))[:64],
        preset_id=episode.train_preset, normalised_gain=round(episode.estimate(0), 6),
        main_risk=None, effective_event=1, scored_coverage_events=(1,),
        rolled_back=False,
        cpu_seconds=round(0.02 + SYNTH_SEVERITIES[episode.severity] * 0.05, 6),
        recorded_at_event=0, applicability_domain=domain, known=True,
        missing_conditions=(), summary=summary)


def build_s4(ctx):
    samples = []
    flows = []
    for mechanism, severity, device, budget in synth_flow_keys():
        config = synth_flow_config(mechanism, severity, device, budget)
        episode = SynthEpisode(mechanism, severity, device, budget, config["seed"])
        group = config["group"]
        split = split_for_group(group)
        base = {
            "kind": "s4_synthetic_extension",
            "mechanism": mechanism,
            "severity": severity,
            "device_group": device,
            "budget_level": budget,
            "feedback_timing": config["timing"],
            "evidence_style": config["style"],
            "seed": config["seed"],
            "evidence_class": "SYNTHETIC_ONLY",
            "group": group,
            "split": split,
            "exclusion": None,
        }
        flow_id = "synth-{}-{}-{}-{}".format(mechanism, severity, device, budget)
        flows.append({"flow_id": flow_id, **{key: base[key] for key in (
            "mechanism", "severity", "device_group", "budget_level",
            "feedback_timing", "evidence_style", "seed", "group", "split")}})
        # ---- synthetic evidence-understanding samples ---------------------
        for decision_state in (1, 2):
            records = episode.evidence_records(decision_state, config["timing"],
                                               config["style"])
            input_pack = {"schema": RE.SCHEMA, "event_index": decision_state,
                          "evidence": records,
                          "condition_set": list(episode.condition)}
            evidence_ids = [item["evidence_id"] for item in records]
            if config["timing"] == "none":
                audit_fields = [
                    {"field": "current_performance", "path": "performance",
                     "required": True, "state": "AVAILABLE", "note": None},
                    {"field": "sealed_score_feedback", "path": "sealed_score",
                     "required": True, "state": "MISSING",
                     "note": "feedback_timing=none; the scored event never becomes visible"},
                    {"field": "drift_estimate", "path": "drift", "required": True,
                     "state": "AVAILABLE", "note": None},
                    {"field": "candidate_history", "path": "candidate_history",
                     "required": True, "state": "AVAILABLE", "note": None},
                ]
                sample = {
                    "sample_id": "s4-{}-t{}-sufficiency".format(flow_id, decision_state),
                    "kind": "s4_synthetic_extension",
                    "sample_kind": "s4_evidence",
                    "task_id": "EVIDENCE_SUFFICIENCY",
                    "category": "MISSING_EVIDENCE",
                    **{key: base[key] for key in (
                        "mechanism", "severity", "device_group", "budget_level",
                        "feedback_timing", "evidence_style", "seed", "evidence_class",
                        "group", "split", "exclusion")},
                    "input": {"pack": input_pack,
                              "required_field_audit": {"required_fields": audit_fields},
                              "question": "Is the visible evidence sufficient to decide the "
                                          "next training action without guessing?",
                              "answer_schema": {"verdict": "SUFFICIENT|INSUFFICIENT",
                                                "missing_conditions": ["str"]}},
                    "supervision": {"verdict": "INSUFFICIENT",
                                    "missing_conditions": ["sealed_score_feedback"],
                                    "required_fields_checked": len(audit_fields)},
                    "verification": None,
                }
                sample["verification"] = replay_sufficiency(sample)
                sample["verification"]["evidence_refs"] = [
                    {"path": "outputs/experiments/d5r13/qwen-samples/samples/s4/s4_samples.jsonl",
                     "locator": "generated by round13_qwen_samples.py:build_s4"}]
                samples.append(sample)
            else:
                labels, missing = compute_independence_labels(
                    _registry_pack(records, decision_state))
                answer = {"records": labels, "missing_conditions": missing}
                sample = {
                    "sample_id": "s4-{}-t{}-independence".format(flow_id, decision_state),
                    "kind": "s4_synthetic_extension",
                    "sample_kind": "s4_evidence",
                    "task_id": "INDEPENDENCE_CHECK",
                    "category": ("DUPLICATE_SOURCE" if mechanism == "duplicate_reports"
                                 else ("EVIDENCE_CONFLICT"
                                       if mechanism in ("reversal", "recurrence")
                                       else ("SHOULD_ABSTAIN" if config["style"] ==
                                             "legacy_text_missing_meta"
                                             else "INDEPENDENT_RETEST"))),
                    **{key: base[key] for key in (
                        "mechanism", "severity", "device_group", "budget_level",
                        "feedback_timing", "evidence_style", "seed", "evidence_class",
                        "group", "split", "exclusion")},
                    "input": {"pack": input_pack,
                              "question": S2_Q_INDEPENDENCE,
                              "answer_schema": S2_A_INDEPENDENCE},
                    "supervision": answer,
                    "verification": None,
                }
                sample["verification"] = replay_independence(sample)
                sample["verification"]["evidence_refs"] = [
                    {"path": "outputs/experiments/d5r13/qwen-samples/samples/s4/s4_samples.jsonl",
                     "locator": "generated by round13_qwen_samples.py:build_s4"}]
                samples.append(sample)
                candidate = synth_candidate_record(episode, config["applicability_case"])
                applicability_pack = {
                    "schema": RE.SCHEMA, "event_index": decision_state,
                    "evidence": records, "candidate_history": [candidate],
                    "condition_set": list(episode.condition)}
                probe = dict(applicability_pack)
                probe["_history"] = RE.CandidateHistory(
                    [RE.CandidateRecord.from_dict(candidate)])
                domain_ids = [item["evidence_id"] for item in records
                              if item["source"] == "drift"]
                answer, structural = compute_applicability_label(
                    probe, candidate["candidate_id"], domain_ids)
                app_sample = {
                    "sample_id": "s4-{}-t{}-applicability".format(flow_id, decision_state),
                    "kind": "s4_synthetic_extension",
                    "sample_kind": "s4_evidence",
                    "task_id": "APPLICABILITY_CHECK",
                    "category": {"exact": "HISTORY_APPLICABLE",
                                 "disjoint": "HISTORY_NOT_APPLICABLE",
                                 "missing_domain": "MISSING_EVIDENCE"}[
                        config["applicability_case"]],
                    **{key: base[key] for key in (
                        "mechanism", "severity", "device_group", "budget_level",
                        "feedback_timing", "evidence_style", "seed", "evidence_class",
                        "group", "split", "exclusion")},
                    "input": {"pack": applicability_pack,
                              "candidate_id": candidate["candidate_id"],
                              "domain_evidence_ids": domain_ids,
                              "question": S2_Q_APPLICABILITY,
                              "answer_schema": S2_A_APPLICABILITY},
                    "supervision": {"verdict": answer["verdict"],
                                    "evidence_ids": answer["evidence_ids"],
                                    "missing_conditions": answer["missing_conditions"],
                                    "structural_reason": structural.get("reason_code")},
                    "verification": None,
                }
                app_sample["verification"] = replay_applicability(app_sample)
                app_sample["verification"]["evidence_refs"] = [
                    {"path": "outputs/experiments/d5r13/qwen-samples/samples/s4/s4_samples.jsonl",
                     "locator": "generated by round13_qwen_samples.py:build_s4"}]
                samples.append(app_sample)
        # ---- synthetic action-preference pairs ---------------------------
        for decision_state in synth_decision_states():
            records = episode.evidence_records(decision_state, config["timing"],
                                               config["style"])
            keep_branch = episode.run_branch(decision_state, "KEEP")
            train_branch = episode.run_branch(decision_state, "TRAIN")

            def risk_for_winner(winner, train_branch=train_branch, episode=episode,
                                config=config):
                if winner == "KEEP":
                    return True, {"rollback": False, "applicability": None}
                rollback = bool(train_branch.get("rollback"))
                applicability = {"exact": "APPLICABLE", "disjoint": "NOT_APPLICABLE",
                                 "missing_domain": "UNKNOWN"}[config["applicability_case"]]
                ok = (not rollback) and applicability != "NOT_APPLICABLE"
                return ok, {"rollback": rollback,
                            "applicability": applicability,
                            "gate_pass": train_branch.get("gate_pass")}

            target = _preference_target(
                task_family="gas", action_a="KEEP", action_b="TRAIN",
                value_a=keep_branch["net"], value_b=train_branch["net"],
                higher_better=True, min_gain=GAS_MIN_GAIN,
                risk_for_winner=risk_for_winner,
                primary_metric="synthetic_net_utility_at_1.0",
                extra={"net_by_sensitivity_keep": {
                           str(level): episode.run_branch(decision_state, "KEEP",
                                                          level)["net"]
                           for level in (0.5, 1.0, 2.0)},
                       "net_by_sensitivity_train": {
                           str(level): episode.run_branch(decision_state, "TRAIN",
                                                          level)["net"]
                           for level in (0.5, 1.0, 2.0)},
                       "train_branch": train_branch,
                       "keep_branch": keep_branch,
                       "preset_id": episode.train_preset,
                       "price": episode.price})
            sample = {
                "sample_id": "s4-{}-t{}-action-pair".format(flow_id, decision_state),
                "kind": "s4_synthetic_extension",
                "sample_kind": "s4_action_pair",
                "task_family": "synthetic_decision_layer",
                "pair_scope": "synthetic_counterfactual_branch",
                "state_ref": "s4-state-{}-{}".format(flow_id, decision_state),
                "action_a": {"action_id": "KEEP", "legal": True, "executed": True},
                "action_b": {"action_id": "TRAIN", "legal": True, "executed": True,
                             "preset_id": episode.train_preset},
                "input": {"visible_state": {
                              "event_index": decision_state,
                              "condition_set": list(episode.condition),
                              "candidate_history": [],
                              "evidence_ids": [item["evidence_id"] for item in records],
                              "budget": {"remaining_training_slots": episode.slots},
                              "parent_model_sha256": sha_text(
                                  "synth-parent|{}".format(episode.seed))[:64]},
                          "allowed_actions": ["KEEP", "TRAIN"],
                          "isolation_note": "only decision-time visible evidence is in the input"},
                "target": target,
                "group": group, "split": split,
                "rule_action_baseline": {"decision": "KEEP",
                                         "note": "KEEP is a legal baseline, not the label"},
                "notes": ["synthetic counterfactual: both actions are executed from the same "
                          "generated state; outcomes are simulator accounts only"],
                "exclusion": None,
                **{key: base[key] for key in (
                    "mechanism", "severity", "device_group", "budget_level",
                    "feedback_timing", "evidence_style", "seed", "evidence_class")},
                "_risk_for_winner": risk_for_winner,
                "_evidence_refs": [
                    {"path": "outputs/experiments/d5r13/qwen-samples/samples/s4/generator_spec.json"},
                    {"path": "outputs/experiments/d5r13/qwen-samples/samples/s4/s4_samples.jsonl",
                     "locator": "generated by round13_qwen_samples.py:build_s4"}],
            }
            samples.append(_verify_preference(sample))
    ctx["synthetic_flows"] = flows
    write_json(GEN_SPEC, SYNTH_PARAMS)
    return samples


# ---------------------------------------------------------------------------
# Index / splits / statistics
# ---------------------------------------------------------------------------
def case_index_record(case: dict) -> dict:
    return {
        "record_id": case["case_id"],
        "kind": case["kind"],
        "task_family": case["task_family"],
        "evidence_class": case["evidence_class"],
        "source": case["source"],
        "visible_evidence": {
            "pack_path": case["visible_evidence"].get("pack_path"),
            "pack_sha256": case["visible_evidence"].get("pack_sha256"),
            "evidence_ids": case["visible_evidence"].get("evidence_ids"),
            "diagnosis_sha256": case["visible_evidence"].get("diagnosis_sha256"),
        },
        "actions": [item.get("action_id") for item in case["executed_actions"]],
        "action_details": [
            {"action_id": item.get("action_id"),
             "executed": item.get("executed"),
             "qwen_menu_legal": item.get("qwen_menu_legal"),
             "endpoint": item.get("endpoint"),
             "candidate_trained": item.get("candidate_trained"),
             "risk": item.get("risk"),
             "cost": item.get("cost"),
             "rollback": item.get("rollback"),
             "exclusion": item.get("exclusion")}
            for item in case["executed_actions"]],
        "parent": case["state"].get("parent_model_sha256"),
        "budget": case["state"].get("budget"),
        "labels": {"comparable_scope": case.get("comparable_scope"),
                   "rule_action_baseline": case.get("rule_action_baseline"),
                   "evaluation_only": case.get("evaluation_only")},
        "split": case["split"],
        "group": case["group"],
        "state_key_sha256": case.get("state_key_sha256"),
        "exclusion": case.get("exclusion"),
    }


def s2_index_record(sample: dict, case_index: dict) -> dict:
    case = case_index.get(sample["source_case_ids"][0]) if sample.get("source_case_ids") else None
    return {
        "record_id": sample["sample_id"],
        "kind": sample["kind"],
        "task_family": (case or {}).get("task_family", "cross"),
        "evidence_class": sample["evidence_class"],
        "source": {"source_case_ids": sample["source_case_ids"],
                   "source": (case or {}).get("source")},
        "visible_evidence": {
            "evidence_ids": [item.get("evidence_id")
                             for item in sample["input"]["pack"].get("evidence") or []],
            "event_index": sample["input"]["pack"].get("event_index"),
            "task_id": sample["task_id"],
        },
        "actions": [],
        "labels": {"task_id": sample["task_id"], "category": sample["category"],
                   "supervision": sample["supervision"],
                   "verified": sample["verification"]["matches"]},
        "parent": (case or {}).get("parent"),
        "budget": (case or {}).get("budget"),
        "split": sample["split"],
        "group": sample["group"],
        "exclusion": sample.get("exclusion"),
    }


def s3_index_record(sample: dict, case_index: dict) -> dict:
    case = case_index.get(sample["state_ref"]) if sample.get("state_ref") else None
    return {
        "record_id": sample["sample_id"],
        "kind": sample["kind"],
        "task_family": sample["task_family"],
        "evidence_class": "A_SIMULATED",
        "source": {"state_ref": sample["state_ref"],
                   "source": (case or {}).get("source")},
        "visible_evidence": sample["input"].get("visible_state"),
        "actions": [sample["action_a"]["action_id"], sample["action_b"]["action_id"]],
        "labels": {"label_class": sample["target"]["label_class"],
                   "preferred_action": sample["target"].get("preferred_action"),
                   "primary_metric": sample["target"]["primary_metric"],
                   "value_a": sample["target"]["value_a"],
                   "value_b": sample["target"]["value_b"],
                   "delta": sample["target"]["delta"],
                   "threshold": sample["target"]["threshold"],
                   "verified": sample["verification"]["matches"]},
        "parent": (case or {}).get("parent"),
        "budget": (case or {}).get("budget"),
        "split": sample["split"],
        "group": sample["group"],
        "exclusion": sample.get("exclusion"),
    }


def s4_index_record(sample: dict) -> dict:
    target = sample.get("target") or {}
    supervision = sample.get("supervision") or {}
    return {
        "record_id": sample["sample_id"],
        "kind": sample["kind"],
        "sample_kind": sample["sample_kind"],
        "task_family": "synthetic",
        "evidence_class": "SYNTHETIC_ONLY",
        "source": {"generator": "scripts/round13_qwen_samples.py:build_s4",
                   "generator_spec": "samples/s4/generator_spec.json",
                   "seed": sample["seed"]},
        "visible_evidence": {"evidence_ids":
                             [item.get("evidence_id")
                              for item in (sample.get("input", {}).get("pack", {})
                                           .get("evidence") or [])],
                             "event_index": (sample.get("input", {}).get("pack", {})
                                             .get("event_index")),
                             "condition_set": sample.get("input", {}).get(
                                 "visible_state", {}).get("condition_set")},
        "actions": ([sample["action_a"]["action_id"], sample["action_b"]["action_id"]]
                    if sample.get("sample_kind") == "s4_action_pair" else []),
        "labels": ({"task_id": sample.get("task_id"),
                    "category": sample.get("category"),
                    "supervision": supervision}
                   if sample.get("sample_kind") == "s4_evidence" else
                   {"label_class": target.get("label_class"),
                    "preferred_action": target.get("preferred_action"),
                    "delta": target.get("delta"),
                    "threshold": target.get("threshold")}),
        "parent": (sample.get("input", {}).get("visible_state", {})
                   .get("parent_model_sha256")),
        "budget": sample.get("input", {}).get("visible_state", {}).get("budget"),
        "split": sample["split"],
        "group": sample["group"],
        "exclusion": sample.get("exclusion"),
    }


def build_index(s1_cases, s2_samples, s3_samples, s4_samples, counters,
                built_at=None):
    case_index = {case["case_id"]: case_index_record(case) for case in s1_cases}
    records = [case_index[case["case_id"]] for case in s1_cases]
    records.extend(s2_index_record(sample, case_index) for sample in s2_samples)
    records.extend(s3_index_record(sample, case_index) for sample in s3_samples)
    records.extend(s4_index_record(sample) for sample in s4_samples)
    records.sort(key=lambda item: item["record_id"])
    doc = {
        "schema": "zxe-r13-qwen-samples-index/1.0",
        "round": 13,
        "track": "qwen",
        "shared_task": "task-5",
        "owner": "qwen-samples",
        "generated_at": built_at or now_utc(),
        "preregistered_sha256": sha_file(PREREG),
        "source_manifest_sha256": load_json(FROZEN).get("source_manifest_sha256"),
        "counts": counters,
        "record_count": len(records),
        "records": records,
    }
    return doc


def build_splits(s1_cases, s2_samples, s3_samples, s4_samples, sample_files,
                 built_at=None):
    groups = {}
    for record in s1_cases:
        groups.setdefault(record["group"], set()).add(record["split"])
    for record in s2_samples + s3_samples + s4_samples:
        groups.setdefault(record["group"], set()).add(record["split"])
    group_map = {}
    violations = []
    for group in sorted(groups):
        splits = sorted(groups[group])
        group_map[group] = splits[0]
        if len(splits) > 1:
            violations.append({"group": group, "splits": splits})
    lists = {"train": [], "validation": [], "blind": []}
    for collection in (s1_cases, s2_samples, s3_samples, s4_samples):
        for record in collection:
            record_id = record.get("case_id") or record.get("sample_id")
            lists[record["split"]].append(record_id)
    for split in lists:
        lists[split].sort()
    counts = {split: len(lists[split]) for split in lists}
    real_groups = {group: group_map[group] for group in group_map
                   if not group.startswith(tuple(SYNTH_MECHANISMS))}
    synthetic_groups = {group: group_map[group] for group in group_map
                        if group not in real_groups}
    doc = {
        "schema": "zxe-r13-qwen-samples-splits/1.0",
        "round": 13,
        "track": "qwen",
        "owner": "qwen-samples",
        "frozen_at": built_at or now_utc(),
        "freeze_rule": ("split assignment depends only on source/lineage identity and the fixed "
                        "hash salt; frozen before filtering and tuning"),
        "split_salt": SPLIT_SALT,
        "real_groups": real_groups,
        "synthetic_groups": synthetic_groups,
        "groups": group_map,
        "violations": violations,
        "counts": counts,
        "sample_files": sample_files,
        "ids": lists,
        "note": "the ids lists are the training-candidate (train) / validation / blind sets; "
                "the blind set must never be used for selection",
    }
    return doc


# ---------------------------------------------------------------------------
# Counters / exclusions
# ---------------------------------------------------------------------------
GAS_BATCH_DEVICES = {"gas-mlp-dev-01": "gas.batch3", "gas-mlp-dev-02": "gas.batch4",
                     "gas-mlp-dev-03": "gas.batch5", "gas-mlp-dev-04": "gas.batch6",
                     "gas-mlp-dev-05": "gas.batch7", "gas-mlp-dev-06": "gas.batch8"}

FLOW_MAP = {
    ("R12_DECISION_PROBE", None): "gas-dev6-r12",
    ("R13_GAS_PERF", "control"): "gas-r13-official-parent",
    ("R13_GAS_PERF", "recipe"): "gas-r13-official-parent",
    ("R13_GAS_PERF", "first-round-adapt-matched"): "gas-r13-adapt",
    ("R13_GAS_PERF", "first-round-adapt-matched+r6"): "gas-r13-adapt",
    ("R13_GAS_PERF", "first-round-adapt-full"): "gas-r13-adapt",
    ("R13_GAS_PERF", "first-round-adapt-full+r6"): "gas-r13-adapt",
    ("R13_GAS_PERF", "first-round-adapt-dose"): "gas-r13-adapt-dose",
    ("R13_GAS_PERF", "mechanism-deactivation"): "gas-r13-attribution",
    ("R13_GAS_PERF", "sampling-ablation"): "gas-r13-ablation",
    ("R13_GAS_PERF", "recipe-budget-dose"): "gas-r13-budget-dose",
    ("R13_ENGINE", None): "engine-r13-dev-stream",
    ("R9_HARNESS_PAIRS", None): "engine-r9-pairs",
    ("R11_ENGINE", None): "engine-r11-real-stream",
    ("R13_BEARING", None): "bearing-r13-whole-root",
}


def case_flow_id(case: dict) -> str:
    source_id = case["source"]["source_id"]
    kind = (case.get("evaluation_only") or {}).get("arm_kind")
    return FLOW_MAP.get((source_id, kind), FLOW_MAP.get((source_id, None), source_id.lower()))


def case_device_ids(ctx: dict, case: dict) -> list:
    source_id = case["source"]["source_id"]
    if source_id == "R12_DECISION_PROBE":
        event = case["state"]["event_id"]
        return [GAS_BATCH_DEVICES.get(event, event)]
    if source_id == "R13_GAS_PERF":
        event = case["state"]["event_id"]
        return [GAS_BATCH_DEVICES.get(event, event)]
    if source_id in ("R13_ENGINE", "R9_HARNESS_PAIRS", "R11_ENGINE"):
        return ["FD002", "FD003", "FD004"]
    if source_id == "R13_BEARING":
        result = ctx["sources"]["bearing"]
        devices = set()
        for root in ((result.get("per_root") or {}).get("EIN-LOO") or {}):
            devices.add(root)
        devices.update((result.get("fit_pool") or {}).get("units") or [])
        devices.update(((result.get("domain") or {}).get("already_observed_40hz_per_root") or {}))
        return sorted(devices) or ["bearing-roots"]
    return ["unknown"]


def gather_exclusions(s1_cases, samples):
    exclusions = []
    for case in s1_cases:
        if case.get("exclusion"):
            exclusions.append({"record_id": case["case_id"],
                               "category": case["exclusion"],
                               "detail": "source run failed its own integrity checks; kept only "
                                         "as a diagnostic case"})
        for action in case["executed_actions"]:
            if action.get("exclusion") and action.get("executed"):
                exclusions.append({"record_id": case["case_id"],
                                   "action_id": action.get("action_id"),
                                   "category": action["exclusion"],
                                   "detail": "branch failed source checks; excluded from pair labels"})
            if action.get("executed") is False:
                exclusions.append({"record_id": case["case_id"],
                                   "action_id": action.get("action_id"),
                                   "category": action.get("exclusion") or "E3_RESULT_UNAVAILABLE",
                                   "detail": action.get("unavailable_reason") or
                                             "legal action had no executed endpoint"})
    for sample in samples:
        if sample.get("exclusion"):
            exclusions.append({"record_id": sample.get("sample_id") or sample.get("case_id"),
                               "category": sample["exclusion"],
                               "detail": "source check failure",
                               "kind": sample.get("kind")})
    return exclusions


def compute_counters(ctx, s1_cases, s2_samples, s3_samples, s4_samples, s1_raw):
    gas_result = ctx["sources"]["r13_gas"]
    engine_result = ctx["sources"]["engine"]
    r9_pairs = len(ctx["sources"]["r9"].get("pairs") or {})
    raw_state_records = (len(ctx["sources"]["r12_cf"]["decision_points"])
                         + len(gas_result["arms"]) * 6
                         + len(engine_result["arms"]) *
                         len(engine_result["protocol"]["decision_points"])
                         + 7 + r9_pairs + 1)
    state_keys = {case["state_key_sha256"] for case in s1_cases}
    flows = set()
    devices = set()
    for case in s1_cases:
        flows.add(case_flow_id(case))
        devices.update(case_device_ids(ctx, case))
    s3_pairs = [sample for sample in s3_samples
                if sample.get("kind") == "s3_action_preference"]
    s4_pairs = [sample for sample in s4_samples
                if sample.get("sample_kind") == "s4_action_pair"]
    s4_evidence = [sample for sample in s4_samples
                   if sample.get("sample_kind") == "s4_evidence"]
    pair_samples = s3_pairs + s4_pairs
    evidence_samples = s2_samples + s4_evidence
    s2_unknown = 0
    for sample in s2_samples:
        supervision = sample.get("supervision") or {}
        if supervision.get("verdict") == "UNKNOWN":
            s2_unknown += 1
        for record in supervision.get("records") or []:
            if record.get("verdict") == "UNKNOWN":
                s2_unknown += 1
    label_classes = {}
    for sample in pair_samples:
        label = (sample.get("target") or {}).get("label_class")
        label_classes[label] = label_classes.get(label, 0) + 1
    s3_label_classes = {}
    for sample in s3_pairs:
        label = (sample.get("target") or {}).get("label_class")
        s3_label_classes[label] = s3_label_classes.get(label, 0) + 1
    s4_label_classes = {}
    for sample in s4_pairs:
        label = (sample.get("target") or {}).get("label_class")
        s4_label_classes[label] = s4_label_classes.get(label, 0) + 1
    s2_categories = {}
    for sample in s2_samples:
        category = sample.get("category")
        s2_categories[category] = s2_categories.get(category, 0) + 1
    s4_categories = {}
    for sample in s4_evidence:
        category = sample.get("category")
        s4_categories[category] = s4_categories.get(category, 0) + 1
    exclusions = gather_exclusions(s1_cases, s2_samples + s3_samples + s4_samples)
    exclusion_counts = {}
    for item in exclusions:
        exclusion_counts[item["category"]] = exclusion_counts.get(item["category"], 0) + 1
    false_alarm = 0
    for sample in evidence_samples:
        verification = sample.get("verification") or {}
        if not verification.get("matches"):
            false_alarm += 1
    counters = {
        "sources": {
            "source_files_hashed": len((ctx["frozen"].get("source_manifest") or [])),
            "source_manifest_sha256": ctx["frozen"].get("source_manifest_sha256"),
        },
        "s1": {
            "raw_state_records_read": raw_state_records,
            "raw_decision_case_records": len(s1_cases),
            "dedup_states": len(state_keys),
            "dedup_ratio": round(len(state_keys) / float(raw_state_records), 4),
            "independent_flows": len(flows),
            "devices": len(devices),
            "flow_ids": sorted(flows),
            "device_ids": sorted(devices),
            "comparable_scope": _count_by(s1_cases, "comparable_scope"),
        },
        "s2": {
            "samples": len(s2_samples),
            "unknown_verdicts_or_records": s2_unknown,
            "categories": s2_categories,
        },
        "s3": {
            "samples": len(s3_samples),
            "comparable_action_pairs": len(s3_pairs),
            "label_classes": s3_label_classes,
            "families": _count_by(s3_samples, "task_family"),
        },
        "s4": {
            "samples": len(s4_samples),
            "evidence_samples": sum(1 for sample in s4_samples
                                    if sample.get("sample_kind") == "s4_evidence"),
            "action_pairs": sum(1 for sample in s4_samples
                                if sample.get("sample_kind") == "s4_action_pair"),
            "flows": len(ctx.get("synthetic_flows") or []),
            "mechanisms": len(SYNTH_MECHANISMS),
            "severities": len(SYNTH_SEVERITIES),
            "device_groups": len(SYNTH_DEVICES),
            "budget_levels": len(SYNTH_BUDGET_LEVELS),
            "feedback_timings": len(SYNTH_FEEDBACK_TIMINGS),
            "evidence_styles": len(SYNTH_EVIDENCE_STYLES),
            "groups_total": len(SYNTH_SPLITS),
            "evidence_categories": s4_categories,
            "label_classes": s4_label_classes,
        },
        "totals": {
            "raw_records": s1_raw + len(s2_samples) + len(s3_samples) + len(s4_samples),
            "records_in_index": len(s1_cases) + len(s2_samples) + len(s3_samples) + len(s4_samples),
            "verifiable_evidence_labels": len(evidence_samples),
            "comparable_action_pairs": len(pair_samples),
            "exclusions": exclusion_counts,
            "verification_failures": false_alarm,
        },
        "unknowns": {
            "s2_unknown": s2_unknown,
            "label_classes": label_classes,
            "exclusions": exclusion_counts,
            "unavailable_legal_actions": sum(1 for case in s1_cases
                                             for action in case["executed_actions"]
                                             if action.get("executed") is False),
        },
        "separate_registration": {
            "template_rewrites": 0,
            "same_config_replays": 2,
            "same_config_replay_note": "R13 A0/R6 replay of the R12 frozen configs; registered as "
                                       "CORRELATED samples, never as independent support",
            "synthetic_flows": len(ctx.get("synthetic_flows") or []),
            "synthetic_seeds": len({flow["seed"]
                                    for flow in (ctx.get("synthetic_flows") or [])}),
            "same_flow_branches": sum(1 for case in s1_cases
                                      if len(case["executed_actions"]) > 1),
            "repeated_calls": 0,
        },
        "sealed_and_holdout": {
            "unread": ["gas.batch9", "gas.batch10", "Bearing3_5",
                       "C-MAPSS test/RUL"],
            "note": "sealed units were never read by this sample library",
        },
    }
    return counters


def _count_by(records, key):
    counts = {}
    for record in records:
        value = record.get(key)
        counts[value] = counts.get(value, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def frozen_manifest_sha() -> dict:
    frozen = load_json(FROZEN)
    return {item["path"]: item["sha256"] for item in frozen.get("source_manifest") or []}


def stage_build():
    frozen = verify_frozen_prereg()
    ctx = {
        "sources": load_sources(),
        "frozen": frozen,
        "manifest_sha": frozen_manifest_sha(),
        "synthetic_flows": [],
    }
    s1_cases, s1_raw, s1_notes = build_s1(ctx)
    s2_samples, s2_raw = build_s2(ctx, s1_cases)
    s3_samples = build_s3(ctx, s1_cases)
    s4_samples = build_s4(ctx)
    files = {
        "s2": write_jsonl(SAMPLES / "s2" / "s2_samples.jsonl", s2_samples),
        "s3": write_jsonl(SAMPLES / "s3" / "s3_samples.jsonl", s3_samples),
        "s4": write_jsonl(SAMPLES / "s4" / "s4_samples.jsonl", s4_samples),
    }
    counters = compute_counters(ctx, s1_cases, s2_samples, s3_samples, s4_samples, s1_raw)
    built_at = frozen.get("frozen_at") or now_utc()
    index_doc = build_index(s1_cases, s2_samples, s3_samples, s4_samples, counters,
                            built_at=built_at)
    index_sha = write_json(INDEX, index_doc)
    splits = build_splits(s1_cases, s2_samples, s3_samples, s4_samples, files,
                          built_at=built_at)
    split_sha = write_json(SPLITS, splits)
    summary = {
        "schema": "zxe-r13-qwen-samples-build-summary/1.0",
        "round": 13,
        "track": "qwen",
        "owner": "qwen-samples",
        "generated_at": built_at,
        "preregistered_sha256": sha_file(PREREG),
        "source_manifest_sha256": frozen.get("source_manifest_sha256"),
        "counters": counters,
        "s1_builder_notes": s1_notes,
        "sample_files": files,
        "index_sha256": index_sha,
        "splits_sha256": split_sha,
        "generator_spec_sha256": sha_file(GEN_SPEC) if GEN_SPEC.is_file() else None,
    }
    write_json(BUILD_SUMMARY, summary)
    print("build ok: cases={} s2={} s3={} s4={} pairs={} exclusions={}".format(
        len(s1_cases), len(s2_samples), len(s3_samples), len(s4_samples),
        counters["totals"]["comparable_action_pairs"],
        counters["totals"]["exclusions"]))
    return summary


def _load_build():
    if not (INDEX.is_file() and SPLITS.is_file() and BUILD_SUMMARY.is_file()):
        raise SystemExit("build outputs missing; run --stage build first")
    return {
        "index": load_json(INDEX),
        "splits": load_json(SPLITS),
        "summary": load_json(BUILD_SUMMARY),
        "s2": read_jsonl(SAMPLES / "s2" / "s2_samples.jsonl"),
        "s3": read_jsonl(SAMPLES / "s3" / "s3_samples.jsonl"),
        "s4": read_jsonl(SAMPLES / "s4" / "s4_samples.jsonl"),
    }


def _fingerprint(record: dict) -> str:
    if record.get("sample_kind") == "s4_evidence" or record.get("kind") == "s2_evidence_understanding":
        return sha_json({"kind": "evidence", "input": record.get("input")})
    if record.get("sample_kind") == "s4_action_pair" or record.get("kind") == "s3_action_preference":
        extra = (record.get("target") or {}).get("extra") or {}
        variant = (extra.get("variant_arm")
                   or (record.get("action_b") or {}).get("preset_id")
                   or (record.get("action_b") or {}).get("description")
                   or (record.get("action_b") or {}).get("arm_id"))
        return sha_json({"kind": "pair",
                         "state": record.get("state_ref") or record.get("seed"),
                         "actions": sorted([record["action_a"]["action_id"],
                                            record["action_b"]["action_id"]]),
                         "variant": variant,
                         "family": record.get("task_family")})
    return "state:" + str(record.get("state_key_sha256"))


def _near_duplicate_audit(data: dict) -> dict:
    bundles = {
        "s1": [{"record": case, "record_id": case.get("case_id"),
                "split": case.get("split")}
               for case in data["index"]["records"] if case.get("kind") == "decision_case"],
        "s2": [{"record": sample, "record_id": sample["sample_id"],
                "split": sample["split"]} for sample in data["s2"]],
        "s3": [{"record": sample, "record_id": sample["sample_id"],
                "split": sample["split"]} for sample in data["s3"]],
        "s4": [{"record": sample, "record_id": sample["sample_id"],
                "split": sample["split"]} for sample in data["s4"]],
    }
    result = {}
    for name, items in bundles.items():
        groups = {}
        for item in items:
            groups.setdefault(_fingerprint(item["record"]), []).append(item)
        within_split = []
        across_split = []
        for fingerprint, group in groups.items():
            if len(group) < 2:
                continue
            splits = {item["split"] for item in group}
            payload = {"fingerprint": fingerprint,
                       "record_ids": sorted(item["record_id"] for item in group),
                       "splits": sorted(splits)}
            if len(splits) > 1:
                across_split.append(payload)
            else:
                within_split.append(payload)
        result[name] = {
            "records": len(items),
            "unique_fingerprints": len(groups),
            "duplicates_within_split": len(within_split),
            "duplicates_across_split": len(across_split),
            "within_split_examples": within_split[:5],
            "across_split_examples": across_split[:5],
        }
    return result


def _sample_source_paths(record: dict) -> list:
    paths = []
    for ref in (record.get("source", {}).get("records") or []) if isinstance(
            record.get("source"), dict) else []:
        if isinstance(ref, dict) and ref.get("path"):
            paths.append(ref["path"])
    if isinstance(record.get("source"), dict) and record["source"].get("root"):
        paths.append(record["source"]["root"])
    return paths


def _spot_checks(data: dict) -> list:
    index_records = data["index"]["records"]
    manifest = {item["path"]: item["sha256"]
                for item in (load_json(FROZEN).get("source_manifest") or [])}
    kinds = {"decision_case": 8, "s2_evidence_understanding": 6,
             "s3_action_preference": 8, "s4_synthetic_extension": 6}
    spot = []
    for kind, count in kinds.items():
        pool = sorted([record for record in index_records
                       if record.get("kind") == kind],
                      key=lambda item: item["record_id"])
        if not pool:
            continue
        stride = max(1, len(pool) // count)
        chosen = [pool[index] for index in range(0, len(pool), stride)][:count]
        for record in chosen:
            entry = {"record_id": record["record_id"], "kind": kind, "checks": {}}
            record_checks = entry["checks"]
            record_checks["source_paths_exist"] = all(
                (ROOT / path.replace("\\", "/")).exists() or path.startswith("samples/")
                for path in _sample_source_paths(record))
            record_checks["split_group_consistent"] = (
                data["splits"]["groups"].get(record.get("group")) == record.get("split"))
            if kind == "decision_case":
                record_checks["actions_subset_of_allowed"] = set(
                    record.get("actions") or []).issubset(
                        {item.get("action_id") for item in
                         (record.get("action_details") or [])})
                record_checks["actions_recorded"] = len(record.get("actions") or []) > 0
                record_checks["state_key_present"] = bool(record.get("state_key_sha256"))
                source_refs = [ref for ref in
                               ((record.get("source") or {}).get("records") or [])
                               if isinstance(ref, dict) and ref.get("path")]
                record_checks["source_sha_recorded"] = all(
                    bool(ref.get("sha256")) or ref["path"] in manifest
                    for ref in source_refs) if source_refs else True
            elif kind == "s2_evidence_understanding":
                sample = next((item for item in data["s2"]
                               if item["sample_id"] == record["record_id"]), None)
                record_checks["sample_file_present"] = sample is not None
                if sample:
                    event_index = sample["input"]["pack"].get("event_index") or 0
                    record_checks["visible_time"] = all(
                        int(item.get("emergence_frontier") or 0) <= int(event_index)
                        for item in sample["input"]["pack"].get("evidence") or [])
                    record_checks["label_basis_verified"] = bool(
                        (sample.get("verification") or {}).get("matches"))
                    record_checks["no_future_information_in_input"] = not any(
                        key in canon(sample["input"]) for key in
                        ("post_hoc", "future_label", "sealed_outcome"))
                    record_checks["evidence_refs_have_sha"] = all(
                        ref.get("sha256") is not None
                        for ref in (sample.get("verification") or {}).get("evidence_refs") or []
                        if not str(ref.get("path") or "").startswith(
                            "outputs/experiments/d5r13/qwen-samples/"))
            elif kind == "s3_action_preference":
                sample = next((item for item in data["s3"]
                               if item["sample_id"] == record["record_id"]), None)
                record_checks["sample_file_present"] = sample is not None
                if sample:
                    record_checks["two_actions"] = (sample["action_a"]["action_id"]
                                                    != sample["action_b"]["action_id"])
                    record_checks["label_basis_verified"] = bool(
                        (sample.get("verification") or {}).get("matches"))
                    record_checks["input_has_no_outcome"] = "value_a" not in canon(
                        sample["input"])
            elif kind == "s4_synthetic_extension":
                sample = next((item for item in data["s4"]
                               if item["sample_id"] == record["record_id"]), None)
                record_checks["sample_file_present"] = sample is not None
                if sample:
                    record_checks["seed_recorded"] = sample.get("seed") is not None
                    record_checks["label_basis_verified"] = bool(
                        (sample.get("verification") or {}).get("matches"))
                    record_checks["synthetic_only"] = (
                        sample.get("evidence_class") == "SYNTHETIC_ONLY")
            entry["pass"] = all(bool(value) for value in record_checks.values())
            entry["split"] = record.get("split")
            spot.append(entry)
    return spot


def stage_audit():
    data = _load_build()
    counters = data["summary"]["counters"]
    splits = data["splits"]
    sample_sha = {}
    for name, rel in [("s2", "samples/s2/s2_samples.jsonl"),
                      ("s3", "samples/s3/s3_samples.jsonl"),
                      ("s4", "samples/s4/s4_samples.jsonl")]:
        path = OUT / rel
        sample_sha[name] = {"path": rel_of(path), "sha256": sha_file(path),
                            "expected_sha256": (splits.get("sample_files") or {}).get(name)}
    near_dup = _near_duplicate_audit(data)
    spot = _spot_checks(data)
    spot_passed = sum(1 for item in spot if item["pass"])
    failures = [item for item in spot if not item["pass"]]
    categories = {}
    for split in sorted(splits.get("counts") or {}):
        ids = (splits.get("ids") or {}).get(split) or []
        categories[split] = {
            "total": len(ids),
            "decision_case": sum(1 for item in ids if item.startswith("s1-")),
            "s2_evidence": sum(1 for item in ids if item.startswith("s2-")
                               or item.startswith("s4-") and "independence" in item),
            "s3_pair": sum(1 for item in ids if item.startswith("s3-")),
            "s4_samples": sum(1 for item in ids if item.startswith("s4-")),
        }
    audit = {
        "schema": "zxe-r13-qwen-samples-quality-audit/1.0",
        "round": 13,
        "track": "qwen",
        "owner": "qwen-samples",
        "generated_at": now_utc(),
        "preregistered_sha256": sha_file(PREREG),
        "split_frozen": True,
        "level_counts": counters,
        "sample_file_hashes": sample_sha,
        "split_counts": splits.get("counts"),
        "split_category_counts": categories,
        "near_duplicate_audit": near_dup,
        "spot_checks": {
            "sampled": len(spot),
            "passed": spot_passed,
            "failed": len(failures),
            "records": spot,
        },
        "leakage_checks": {
            "group_splits_are_single": len(splits.get("violations") or []) == 0,
            "violations": splits.get("violations") or [],
            "near_duplicate_across_split": sum(
                item.get("duplicates_across_split", 0) for item in near_dup.values()),
        },
        "label_verification": {
            "s2_verified": sum(1 for sample in data["s2"]
                               if (sample.get("verification") or {}).get("matches")),
            "s3_verified": sum(1 for sample in data["s3"]
                               if (sample.get("verification") or {}).get("matches")),
            "s4_verified": sum(1 for sample in data["s4"]
                               if (sample.get("verification") or {}).get("matches")),
        },
        "repeat_registration": counters.get("separate_registration"),
        "result": "PASS" if (not failures and len(splits.get("violations") or []) == 0
                             and all(item.get("sha256") == item.get("expected_sha256")
                                     for name, item in sample_sha.items()
                                     if item.get("expected_sha256"))) else "CHECK",
    }
    write_json(AUDIT, audit)
    print("audit ok: spot checks {}/{} pass; near-dup within={} across={}".format(
        spot_passed, len(spot),
        sum(item.get("duplicates_within_split", 0) for item in near_dup.values()),
        sum(item.get("duplicates_across_split", 0) for item in near_dup.values())))
    return audit


def stage_report():
    data = _load_build()
    audit = load_json(AUDIT) if AUDIT.is_file() else stage_audit()
    counters = data["summary"]["counters"]
    splits = data["splits"]
    near_dup = audit["near_duplicate_audit"]
    label_classes = counters["unknowns"]["label_classes"]
    gaps = []
    gaps.append({
        "id": "GAP-REAL-INDEPENDENCE-METADATA",
        "severity": "high",
        "detail": "the six real gas packs carry no record-level source/independence/frontier/"
                  "support metadata (packs/analysis.json: 0 of 7 ids). Real independence samples "
                  "therefore have to answer UNKNOWN; independent-retest evidence comes from the "
                  "R13 gate forward-shadow and the bearing per-root measurements.",
        "next_step": "persist record-level lineage metadata in the frozen pack builder before the "
                     "next real decision round",
    })
    gaps.append({
        "id": "GAP-REAL-DECISION-POINTS",
        "severity": "high",
        "detail": "real/semi-real action pairs come from six R12 dev points plus the R13 shared-state "
                  "branches; there is still no second independent industrial gas stream with the same "
                  "menu. Sealed batches gas.batch9/10, Bearing3_5 and C-MAPSS test/RUL stay unread.",
        "next_step": "obtain authorisation for a new batch/stream before claiming cross-stream "
                     "generalisation",
    })
    gaps.append({
        "id": "GAP-QWEN-MENU-COVERAGE",
        "severity": "medium",
        "detail": "only the gas R12/R13 arms are (partly) in the registered Qwen menu; engine and "
                  "bearing actions are training-configuration arms, not registered KEEP/TRAIN "
                  "presets. They are legal same-state comparisons but their action space is a "
                  "future-menu candidate, not current Qwen-actionable.",
        "next_step": "register an engine/bearing menu with explicit presets before using these "
                     "pairs as Qwen action targets",
    })
    gaps.append({
        "id": "GAP-NO-REAL-LLM",
        "severity": "high",
        "detail": "zero real LLM/Qwen calls this round by rule; all samples are local evidence "
                  "records or local deterministic simulator outputs. No Qwen post-training/SFT/LoRA "
                  "was started.",
        "next_step": "apply for the minimal pure-synthetic preflight budget; real-data egress needs "
                     "a separate explicit authorisation",
    })
    gaps.append({
        "id": "GAP-SYNTHETIC-CALIBRATION",
        "severity": "medium",
        "detail": "the synthetic extension is a deterministic simulator (mechanism/severity/device/"
                  "budget/feedback/timing/evidence style) and is not calibrated against real "
                  "industrial streams; it is a structural-coverage instrument only.",
        "next_step": "calibrate the outcome scale against the real paired branches before any "
                     "training use",
    })
    gaps.append({
        "id": "GAP-BLIND-SPLIT-IMBALANCE",
        "severity": "medium",
        "detail": "the real blind split is one whole task family (bearing) plus 3 synthetic "
                  "mechanism-severity groups; there is no real gas or engine blind sample because "
                  "every real family is one inseparable parent/stream cluster.",
        "next_step": "reserve a new, genuinely independent real stream for the next blind split",
    })
    gaps.append({
        "id": "GAP-POSITIVE-PREFERENCE-SCARCITY",
        "severity": "medium",
        "detail": "engine R13 alternatives all fail the registered line/FD003 guard; bearing is "
                  "NEGATIVE with cross-domain conflict; many real pairs are TIE/CONFLICT. That is "
                  "reported as-is instead of forced positive labels.",
        "next_step": "seek branches with a measured, guard-passing improvement before expecting "
                     "positive preference supervision",
    })
    gaps.append({
        "id": "GAP-R11-ROLLBACK-CASE",
        "severity": "low",
        "detail": "only one real promotion-then-rollback case is available and it is registered as "
                  "PARTIAL because the KEEP branch at that same state was not executed.",
        "next_step": "run the legal KEEP branch from the same state in a future round",
    })
    opportunities = [
        {"category": "independent_retest", "real": 6, "synthetic": "yes",
         "note": "R13 gate forward-shadow / bearing whole-root measurements"},
        {"category": "duplicate_source", "real": 2, "synthetic": "yes",
         "note": "byte-identical config replay R12->R13 is a real duplicate-source case"},
        {"category": "history_applicable", "real": "yes", "synthetic": "yes",
         "note": "bearing supported-condition exact match"},
        {"category": "history_not_applicable", "real": "yes", "synthetic": "yes",
         "note": "bearing 40 Hz and engine FD003 out-of-domain checks"},
        {"category": "evidence_conflict", "real": "yes", "synthetic": "yes",
         "note": "gas gate-vs-cumulative, engine forward-vs-FD003, R11 promotion-vs-rollback"},
        {"category": "missing_evidence", "real": "yes", "synthetic": "yes",
         "note": "gas pack required fields, bearing deployable field, feedback-none timing"},
        {"category": "should_abstain", "real": "yes", "synthetic": "yes",
         "note": "UNKNOWN + missing_conditions is the supervised label"},
        {"category": "action_preference_positive", "real": "yes (gas)",
         "synthetic": "yes", "note": "gas R12/R13 measured branches"},
        {"category": "action_preference_conflict", "real": "yes (engine/bearing)",
         "synthetic": "yes", "note": "guard disagreement kept as diagnostic"},
    ]
    gaps_doc = {
        "schema": "zxe-r13-qwen-samples-coverage-gaps/1.0",
        "round": 13,
        "track": "qwen",
        "owner": "qwen-samples",
        "generated_at": now_utc(),
        "verdict": "PARTIAL coverage: structural categories covered; real-stream and real-action "
                   "coverage limited by one dev stream per task and no real LLM authorisation",
        "counts_used": {
            "records_in_index": counters["totals"]["records_in_index"],
            "dedup_states": counters["s1"]["dedup_states"],
            "independent_flows": counters["s1"]["independent_flows"],
            "devices": counters["s1"]["devices"],
            "verifiable_evidence_labels": counters["totals"]["verifiable_evidence_labels"],
            "comparable_action_pairs": counters["totals"]["comparable_action_pairs"],
            "label_classes": label_classes,
        },
        "gaps": gaps,
        "opportunities": opportunities,
    }
    write_json(GAPS, gaps_doc)
    files = {
        "preregistered.json": sha_file(PREREG),
        "prereg-frozen.json": sha_file(FROZEN),
        "index.json": sha_file(INDEX),
        "splits.json": sha_file(SPLITS),
        "quality-audit.json": sha_file(AUDIT) if AUDIT.is_file() else None,
        "coverage-gaps.json": sha_file(GAPS),
        "samples/s2/s2_samples.jsonl": sha_file(SAMPLES / "s2" / "s2_samples.jsonl"),
        "samples/s3/s3_samples.jsonl": sha_file(SAMPLES / "s3" / "s3_samples.jsonl"),
        "samples/s4/s4_samples.jsonl": sha_file(SAMPLES / "s4" / "s4_samples.jsonl"),
        "samples/s4/generator_spec.json": sha_file(GEN_SPEC) if GEN_SPEC.is_file() else None,
    }
    result = {
        "schema": "zxe-r13-qwen-samples-result/1.0",
        "round": 13,
        "track": "qwen",
        "shared_task": "task-5",
        "owner": "qwen-samples",
        "status": "COMPLETED",
        "evidence_classes": ["A_SIMULATED", "DEV_REPLAY", "SYNTHETIC_ONLY"],
        "verdict": {
            "library": "DELIVERED (local, pre-training)",
            "quality_audit": audit.get("result"),
            "sample_generation": "deterministic and reproducible",
            "real_llm_calls": 0,
            "qwen_posttraining": "not started by rule",
            "split": "frozen before any filtering/tuning",
        },
        "counts": counters,
        "split_counts": splits.get("counts"),
        "deliverables": files,
        "boundaries": load_json(PREREG).get("boundaries"),
        "gaps_summary": [item["id"] for item in gaps],
        "reproduce": load_json(PREREG).get("reproduce"),
        "generated_at": now_utc(),
    }
    result_sha = write_json(REPORT, result)
    readme = build_readme(counters, splits, audit, gaps_doc, files)
    with open(README, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(readme)
    print("report ok: index={} gaps={} result_sha={}".format(
        counters["totals"]["records_in_index"], len(gaps), result_sha[:16]))
    return result


def build_readme(counters, splits, audit, gaps_doc, files) -> str:
    lines = []
    lines.append("# R13 Qwen 可训练样本库（本地，训练前）")
    lines.append("")
    lines.append("owner: qwen-samples / shared task-5。本目录只交付样本库与质量审计；"
                 "本轮**没有**启动任何 Qwen 后训练、SFT 或 LoRA，真实 LLM 外呼 0 次，"
                 "无联网、无 GPU、无平台提交。")
    lines.append("")
    lines.append("## 文件")
    lines.append("")
    lines.append("- `preregistered.json`：先于生成写定的样本定义、标签规则、去重/划分/统计口径与剔除类别")
    lines.append("- `prereg-frozen.json`：pre-registration 与全部输入源文件的 sha256 冻结记录")
    lines.append("- `index.json`：机器可读索引（每条含 source / visible_evidence / actions / parent / "
                 "budget / labels / split / exclusion）")
    lines.append("- `samples/s2/s2_samples.jsonl`：证据理解样本（独立复测、重复来源、历史适用/不适用、"
                 "冲突、缺证、应弃权）")
    lines.append("- `samples/s3/s3_samples.jsonl`：同状态两合法动作的可比结果与偏好标签；不确定/冲突"
                 "保留为诊断样本")
    lines.append("- `samples/s4/s4_samples.jsonl`：本地纯合成扩展（机制×严重度×设备组×预算×反馈时序×"
                 "证据表达）")
    lines.append("- `samples/s4/generator_spec.json`：合成状态生成、结局模型、终点评分与种子的可复跑规格")
    lines.append("- `splits.json`：冻结划分（真实组按父链整体分配，合成组按机制×严重度哈希排序 10/3/3）")
    lines.append("- `quality-audit.json`：逐级统计、近重复审计、28 条抽查记录、标签复验")
    lines.append("- `coverage-gaps.json`：缺口与机会覆盖")
    lines.append("- `build-summary.json`：构建计数与文件 sha")
    lines.append("")
    lines.append("## 各级计数")
    lines.append("")
    lines.append("| 级别 | 计数 |")
    lines.append("| --- | --- |")
    lines.append("| 原始记录（含动作/证据记录） | {} |".format(
        counters["totals"]["raw_records"]))
    lines.append("| 原始状态记录 | {} |".format(counters["s1"]["raw_state_records_read"]))
    lines.append("| 去重决策状态 | {} |".format(counters["s1"]["dedup_states"]))
    lines.append("| 独立流 | {} |".format(counters["s1"]["independent_flows"]))
    lines.append("| 设备/工况 | {} |".format(counters["s1"]["devices"]))
    lines.append("| 可核验证据标签 | {} |".format(
        counters["totals"]["verifiable_evidence_labels"]))
    lines.append("| 可比较动作对 | {} |".format(
        counters["totals"]["comparable_action_pairs"]))
    lines.append("| 索引记录 | {} |".format(counters["totals"]["records_in_index"]))
    lines.append("")
    lines.append("S3/S4 偏好标签分布：{}".format(
        json.dumps(counters["unknowns"]["label_classes"], ensure_ascii=False)))
    lines.append("")
    lines.append("划分计数：{}".format(json.dumps(splits.get("counts"), ensure_ascii=False)))
    lines.append("")
    lines.append("## 关键口径")
    lines.append("")
    lines.append("- 规则动作（current rule）只作为 `rule_action_baseline` 基线，不当标准答案；"
                 "标签来自实测终点。")
    lines.append("- 事后收益只出现在 `target` / `evaluation_only` 字段，输入块不含结局。")
    lines.append("- 收益差不足 → `TIE_UNCERTAIN`；主指标与登记风险守卫冲突 → `CONFLICT_DIAGNOSTIC`；"
                 "不同动作产生完全相同的实测终点 → `NOT_IDENTIFIABLE`；都不强行标正负。")
    lines.append("- 证据理解标签由可见结构化证据的确定性规则复算，并通过 `research_evidence.py` "
                 "的 validator 复验；每个标签附可追溯证据引用（路径+sha256）。")
    lines.append("- 真实工业案例及其衍生内容全部留在工程内；合成样本只作本地开发覆盖，"
                 "外发需另行范围与预算授权。")
    lines.append("")
    lines.append("## 复验入口")
    lines.append("")
    lines.append("```")
    lines.append("Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; . .\\scripts\\round13_env.ps1")
    lines.append("$PY scripts/round13_qwen_samples.py --stage verify")
    lines.append("```")
    lines.append("")
    lines.append("## 缺口")
    lines.append("")
    for gap in gaps_doc["gaps"]:
        lines.append("- **{}**（{}）：{}".format(gap["id"], gap["severity"], gap["detail"]))
    lines.append("")
    return "\n".join(lines) + "\n"


def stage_verify():
    data = _load_build()
    problems = []
    checks = []

    def record_check(name, ok, detail=None):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            problems.append(name)

    splits = data["splits"]
    for name, rel in [("s2", "samples/s2/s2_samples.jsonl"),
                      ("s3", "samples/s3/s3_samples.jsonl"),
                      ("s4", "samples/s4/s4_samples.jsonl")]:
        path = OUT / rel
        expected = (splits.get("sample_files") or {}).get(name)
        record_check("sample_sha:" + name, sha_file(path) == expected,
                     {"actual": sha_file(path), "expected": expected})
    record_check("index_sha", sha_file(INDEX) == data["summary"].get("index_sha256"))
    record_check("splits_sha", sha_file(SPLITS) == data["summary"].get("splits_sha256"))
    record_check("no_split_violations", not (splits.get("violations") or []),
                 splits.get("violations"))
    group_map = splits.get("groups") or {}
    for collection in (data["s2"], data["s3"], data["s4"]):
        for sample in collection:
            if group_map.get(sample["group"]) != sample["split"]:
                record_check("group_split:" + sample["sample_id"], False, sample["group"])
    s2_fail = 0
    for sample in data["s2"]:
        try:
            if sample["task_id"] == "INDEPENDENCE_CHECK":
                replay_independence(sample)
            elif sample["task_id"] == "APPLICABILITY_CHECK":
                replay_applicability(sample)
            else:
                replay_sufficiency(sample)
        except SystemExit:
            s2_fail += 1
    record_check("s2_label_replay", s2_fail == 0, {"failures": s2_fail})
    pair_consistency = 0
    for sample in data["s3"] + [item for item in data["s4"]
                                if item.get("sample_kind") == "s4_action_pair"]:
        target = sample["target"]
        klass = target.get("label_class")
        delta = target.get("delta")
        threshold = target.get("threshold")
        if klass == "TIE_UNCERTAIN" and not delta < threshold:
            pair_consistency += 1
        if klass in ("POSITIVE", "CONFLICT_DIAGNOSTIC") and not delta >= threshold:
            pair_consistency += 1
        if klass == "NOT_IDENTIFIABLE" and abs(target.get("raw_delta") or 0.0) > 1e-12:
            pair_consistency += 1
        if klass == "POSITIVE" and not target.get("winner_risk_ok"):
            pair_consistency += 1
        if klass == "CONFLICT_DIAGNOSTIC" and target.get("winner_risk_ok"):
            pair_consistency += 1
    record_check("pair_label_consistency", pair_consistency == 0,
                 {"violations": pair_consistency})
    # synthetic determinism probe: rebuild one pair flow and compare stored net values
    flow = next((sample for sample in data["s4"]
                 if sample.get("sample_kind") == "s4_action_pair"), None)
    determinism_ok = False
    determinism_detail = None
    if flow is not None:
        episode = SynthEpisode(flow["mechanism"], flow["severity"], flow["device_group"],
                               flow["budget_level"], flow["seed"])
        decision_state = int((flow.get("input", {}).get("visible_state") or {})
                             .get("event_index") or 1)
        rebuilt = episode.run_branch(decision_state, "TRAIN")
        stored_extra = flow["target"].get("extra") or {}
        stored_train = (stored_extra.get("train_branch") or {}).get("net")
        determinism_ok = abs((rebuilt.get("net") or 0.0) - (stored_train or 0.0)) < 1e-9
        determinism_detail = {"decision_state": decision_state,
                              "rebuilt_net": rebuilt.get("net"),
                              "stored_net": stored_train}
    record_check("s4_deterministic_rebuild", determinism_ok, determinism_detail)
    index_records = data["index"]["records"]
    record_check("index_record_count",
                 len(index_records) == data["summary"]["counters"]["totals"]["records_in_index"])
    audit = load_json(AUDIT) if AUDIT.is_file() else None
    if audit:
        record_check("audit_result", audit.get("result") == "PASS", audit.get("result"))
    payload = {
        "schema": "zxe-r13-qwen-samples-verify/1.0",
        "round": 13,
        "generated_at": now_utc(),
        "checks": checks,
        "problems": problems,
        "result": "PASS" if not problems else "FAIL",
    }
    verify_path = OUT / "verify.json"
    write_json(verify_path, payload)
    print("verify {}: {} checks, {} problems".format(
        payload["result"], len(checks), len(problems)))
    if problems:
        raise SystemExit("verify failed: {}".format(problems))
    return payload


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
STAGES = {
    "freeze": stage_freeze,
    "build": stage_build,
    "audit": stage_audit,
    "report": stage_report,
    "verify": stage_verify,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="R13 Qwen sample library builder")
    parser.add_argument("--stage", default="all",
                        choices=["all"] + sorted(STAGES))
    args = parser.parse_args(argv)
    if args.stage == "all":
        if not FROZEN.is_file():
            stage_freeze()
        stage_build()
        stage_audit()
        stage_report()
        stage_verify()
        return 0
    STAGES[args.stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
