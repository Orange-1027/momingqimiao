"""Round-twelve decision probe (WP1): real industrial decision points and the
industrial-action opportunity space, on the real A_SIMULATED gas dev stream.

What this script does (no shared source is modified):

1. derives two byte-controlled configs from the R11 frozen S1 gas config
   (``outputs/experiments/d5r11/gas-frontier/configs/gas-frontier-S1-config.json``,
   sha256 867073496996...): the rule arm config is a byte copy, the engine arms
   only change ``decision.policy`` from ``rule`` to ``mock``;
2. pre-registers the analysis plan (metric, legal decision points, action space,
   counterfactual definition, strong-rule predicate, upper-bound definition,
   isolation rules) *before* any stream run;
3. runs whole strategies from the first event to the common endpoint (event 6)
   through the real ``run_live_stream`` entry, with a custom decision engine that
   returns only legal proposals (``decision`` in menu actions, ``preset_id`` in
   the registered menu, ``evidence_ids`` a non-empty subset of the diagnosis
   evidence ids).  Arms: the R11 rule, a rule-replay arm that also captures the
   real evidence packs, a KEEP-only arm, one registered recipe per key decision
   point (single-point action arms), rule-with-one-override arms, and the full
   TRAIN x recipe matrix for decision points 2..5;
4. audits the evidence packs built by ``live_decision.build_evidence_pack`` on
   the deployed rule path: field loss rate, unavailable fields, action-relevant
   information gaps and states the current rule cannot distinguish;
5. assembles ``counterfactuals.json`` (including reused R9/R10/R11 paired
   results, marked as reused), ``result.json`` and ``README.md``.

Every number is produced by an actual local run recorded under
``outputs/experiments/d5r12/decision-probe/``.  Boundaries: A_SIMULATED /
DEV_REPLAY only; gas batch9/10 never opened; no network; no real LLM call; GPU
disabled; historical outputs/configs are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

# Single-threaded BLAS matches the official worker setup.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r12/decision-probe"
PROTOCOL_DIR = ROOT / "outputs/experiments/d5r12/protocol"
PROTOCOL_JSON = PROTOCOL_DIR / "protocol.json"
R11 = ROOT / "outputs/experiments/d5r11"
R11_GAS = R11 / "gas-frontier"
S1_CONFIG = R11_GAS / "configs/gas-frontier-S1-config.json"
S1_RUN = R11_GAS / "runs/S1-first-round-available"
S1_RESULT_PATH = S1_RUN / "result.json"
S2_RUNS = {
    "S2-k2": R11_GAS / "runs/S2-deferred-release-k2",
    "S2-k3": R11_GAS / "runs/S2-deferred-release-k3",
}
FROZEN_PLAN = ROOT / "configs/data_splits/gas_e0e2_mlp_full.json"
R9_HARNESS = ROOT / "outputs/experiments/d5r9/harness"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", ""))
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))
OFFICIAL_CHECKPOINT = BASELINE_ROOT / "cpu-a-guide-20261110-v1/checkpoint.npz"

EVENTS = (
    "gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
    "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06")
EVENT_SHORT = {
    "gas-mlp-dev-01": "dev01", "gas-mlp-dev-02": "dev02",
    "gas-mlp-dev-03": "dev03", "gas-mlp-dev-04": "dev04",
    "gas-mlp-dev-05": "dev05", "gas-mlp-dev-06": "dev06"}
PRESETS = (
    "c46-heavy-replay-calibrated",
    "ls-invsqrt-calibrated",
    "wce-invsqrt-calibrated",
    "full-layer-calibrated")
PRESET_SHORT = {
    "c46-heavy-replay-calibrated": "c46",
    "ls-invsqrt-calibrated": "ls",
    "wce-invsqrt-calibrated": "wce",
    "full-layer-calibrated": "full"}
# Legal decision points = the harness can still TRAIN (a future gate event
# exists) and the action can still change a scored batch.  Event 6 has no future
# event; TRAIN at event 5 is legal at harness level but cannot become effective
# (gate at event 6, effective would be event 7), so it is kept as an explicit
# zero-value action probe.
LEGAL_TRAIN_EVENTS = EVENTS[:5]
N_EVENTS = len(EVENTS)
S1_EXPECTED_SHA = "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd"
S1_EXPECTED_RESULT_SHA = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
S1_EXPECTED_MACRO_F1 = 0.619300506
PROBE_ENGINE_SCHEMA = "zxe-r12-probe-engine/1.0"
ANALYSIS_PLAN_SCHEMA = "zxe-r12-probe-analysis-plan/1.0"
ARM_SCHEMA = "zxe-r12-probe-arm/1.0"
PACK_CAPTURE_SCHEMA = "zxe-r12-pack-capture/1.0"
PACK_INDEX_SCHEMA = "zxe-r12-pack-index/1.0"
COUNTERFACTUAL_SCHEMA = "zxe-r12-counterfactuals/1.0"
RESULT_SCHEMA = "zxe-r12-decision-probe-result/1.0"
EVIDENCE_CLASS = "A_SIMULATED / DEV_REPLAY"

BUDGET_LIMITS = {
    "cpu_seconds": 3600.0, "wall_seconds": 5400.0,
    "candidate_trainings": 40, "real_llm_calls": 0,
}
# Safety margins so a partially failed run can always be stopped and reported.
CPU_GUARD = 3300.0
WALL_GUARD = 4800.0
CANDIDATE_GUARD = 38


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)
    return path


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest_json(payload) -> str:
    return sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8"))


def rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def utc_now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def round4(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, 6)


def flat_get(payload, dotted_path):
    """Read a dotted path; supports list indices via ``[0]``."""
    node = payload
    token = ""
    parts = []
    for char in str(dotted_path):
        if char == ".":
            if token:
                parts.append(token)
                token = ""
        elif char == "[":
            if token:
                parts.append(token)
                token = ""
        elif char == "]":
            if token:
                parts.append(token)
                token = ""
        else:
            token += char
    if token:
        parts.append(token)
    for part in parts:
        if isinstance(node, list):
            try:
                index = int(part)
            except ValueError:
                return None
            if index >= len(node):
                return None
            node = node[index]
        elif isinstance(node, dict):
            if part not in node:
                return None
            node = node[part]
        else:
            return None
    return node


# ---------------------------------------------------------------------------
# environment / inputs
# ---------------------------------------------------------------------------
CODE_FILES = (
    "src/zhixun_engine/harness/live_runner.py",
    "src/zhixun_engine/harness/live_stages.py",
    "src/zhixun_engine/harness/live_stream.py",
    "src/zhixun_engine/harness/data_source.py",
    "src/zhixun_engine/harness/resumable.py",
    "src/zhixun_engine/harness/ledger.py",
    "src/zhixun_engine/harness/runtime.py",
    "src/zhixun_engine/adapters/llm/live_decision.py",
    "src/zhixun_engine/tasks/gas/stream_driver.py",
    "src/zhixun_engine/tasks/gas/round6.py",
    "src/zhixun_engine/core/task_contract.py",
    "scripts/round12_decision_probe.py",
)


def input_identity() -> dict:
    files = list(CODE_FILES) + [
        rel(S1_CONFIG), rel(FROZEN_PLAN), rel(PROTOCOL_JSON),
        "outputs/experiments/d5r11/gas-frontier/configs/gas-frontier-S1-config.json"]
    shas = {}
    for item in dict.fromkeys(files):
        path = ROOT / item if not Path(item).is_absolute() else Path(item)
        shas[item] = sha256_file(path) if path.is_file() else None
    return {
        "generated_at": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "env": {
            "BASELINE_ROOT": str(BASELINE_ROOT),
            "ZHIXUN_DATA_ROOT": str(DATA_ROOT),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        },
        "baseline_root_exists": BASELINE_ROOT.is_dir(),
        "data_root_exists": DATA_ROOT.is_dir(),
        "official_checkpoint": {
            "path": rel(OFFICIAL_CHECKPOINT),
            "sha256": (sha256_file(OFFICIAL_CHECKPOINT)
                       if OFFICIAL_CHECKPOINT.is_file() else None),
            "bytes": (OFFICIAL_CHECKPOINT.stat().st_size
                      if OFFICIAL_CHECKPOINT.is_file() else None),
        },
        "s1_frozen_config": {"path": rel(S1_CONFIG),
                             "sha256": sha256_file(S1_CONFIG)},
        "frozen_plan": {"path": rel(FROZEN_PLAN),
                        "sha256": sha256_file(FROZEN_PLAN)},
        "protocol": {"path": rel(PROTOCOL_JSON),
                     "sha256": sha256_file(PROTOCOL_JSON)},
        "file_sha256": shas,
    }


def require_environment() -> None:
    problems = []
    if not BASELINE_ROOT.is_dir():
        problems.append("BASELINE_ROOT is not a directory: {}".format(
            BASELINE_ROOT))
    if not DATA_ROOT.is_dir():
        problems.append("ZHIXUN_DATA_ROOT is not a directory: {}".format(
            DATA_ROOT))
    if not OFFICIAL_CHECKPOINT.is_file():
        problems.append("official checkpoint missing: {}".format(
            OFFICIAL_CHECKPOINT))
    if not S1_CONFIG.is_file():
        problems.append("R11 S1 config missing: {}".format(S1_CONFIG))
    if problems:
        raise SystemExit("environment problems:\n  " + "\n  ".join(problems))
    if sha256_file(S1_CONFIG) != S1_EXPECTED_SHA:
        raise SystemExit("R11 S1 config sha256 changed: {}".format(
            sha256_file(S1_CONFIG)))
    if sha256_file(OFFICIAL_CHECKPOINT) != S1_EXPECTED_RESULT_SHA:
        raise SystemExit("official checkpoint sha256 changed: {}".format(
            sha256_file(OFFICIAL_CHECKPOINT)))


# ---------------------------------------------------------------------------
# stage: configs + pre-registered analysis plan
# ---------------------------------------------------------------------------
def strong_rule_sr1(decision_state: dict) -> dict:
    """Pre-registered strong rule SR1 (decision-time visible information only).

    Predicate (frozen in analysis_plan.json before any run):

    TRAIN iff the event is judgeable, a future gate *and* an effective scored
    event still exist (protocol structure: 6 scored events), the candidate
    budget is not exhausted, no candidate is pending, AND either
    (a) the adaptive macro-F1 <= 0.62 or the static macro-F1 <= 0.62, and
    (b) class4 recall <= 0.5 or class4 precision <= 0.25 or
        class4 false-alarm rate > 0.10.
    Preset = first registered preset (c46-heavy-replay-calibrated); there is no
    decision-time evidence that distinguishes the four registered recipes, so a
    deterministic default is the only deployable choice.

    ``decision_state`` carries the fields visible at decision time from the
    harness: E2/E0 macro-F1, class4 recall/precision/false-alarm, event index,
    remaining candidate budget.  This function never reads future labels.
    """
    event_index = int(decision_state.get("event_index") or 0)
    budget_left = int(decision_state.get("candidates_left") or 0)
    if decision_state.get("pending_candidate"):
        return {"decision": "KEEP", "preset_id": None,
                "reason_code": "SR1_PENDING_CANDIDATE"}
    if event_index >= N_EVENTS - 1:
        return {"decision": "KEEP", "preset_id": None,
                "reason_code": "SR1_NO_FUTURE_GATE"}
    if event_index + 1 >= N_EVENTS - 1:
        # TRAIN at the second-to-last event is gated at the last event, which is
        # the last scored event: the candidate can never become effective.
        return {"decision": "KEEP", "preset_id": None,
                "reason_code": "SR1_NO_EFFECTIVE_EVENT"}
    if budget_left <= 0:
        return {"decision": "KEEP", "preset_id": None,
                "reason_code": "SR1_BUDGET_EXHAUSTED"}
    e2 = decision_state.get("E2_macro_f1")
    e0 = decision_state.get("E0_macro_f1")
    recall4 = decision_state.get("class4_recall")
    precision4 = decision_state.get("class4_precision")
    false_alarm4 = decision_state.get("class4_false_alarm_rate")
    macro_trigger = ((e2 is not None and float(e2) <= 0.62)
                     or (e0 is not None and float(e0) <= 0.62))
    class4_trigger = (
        (recall4 is not None and float(recall4) <= 0.5)
        or (precision4 is not None and float(precision4) <= 0.25)
        or (false_alarm4 is not None and float(false_alarm4) > 0.10))
    if macro_trigger and class4_trigger:
        return {"decision": "TRAIN", "preset_id": PRESETS[0],
                "reason_code": "SR1_EVIDENCE_TRIGGERED"}
    return {"decision": "KEEP", "preset_id": None,
            "reason_code": "SR1_NO_TRIGGER"}


def analysis_plan(identity: dict) -> dict:
    return {
        "schema": ANALYSIS_PLAN_SCHEMA,
        "frozen_at": utc_now(),
        "frozen_before_any_stream_run": True,
        "evidence_class": EVIDENCE_CLASS,
        "primary_metric": {
            "policy_id": "gas-fixed6-r2",
            "per_event": "fixed six-class macro-F1 (zero_division=0)",
            "aggregation": "equal weight over the six dev events (event 1..6)",
            "field": "aggregation.E2_mean_macro_f1",
            "source": "driver.aggregate (frozen, unchanged)",
        },
        "secondary_metrics": [
            "worst-batch E2 fixed-six macro-F1",
            "mean per-event E2-E0 delta",
            "per-event E2/E0 and E2 model sha256 timeline",
            "gate PASS/REJECT, promotion, effective event, rollback",
            "training CPU seconds, harness CPU seconds, candidate count",
        ],
        "common_endpoint": {"n_events": N_EVENTS,
                            "events": list(EVENTS),
                            "definition": "all six dev events scored with the "
                                          "same event sequence, budget, data and "
                                          "gate/monitoring/rollback config"},
        "legal_decision_points": {
            "events": list(LEGAL_TRAIN_EVENTS),
            "mask": {
                "event_6": "TRAIN masked: no future gate event",
                "event_5": "TRAIN legal at harness level but cannot become "
                           "effective (gate at event 6); kept as an explicit "
                           "zero-value action probe",
            },
        },
        "action_space": {
            "actions": ["KEEP", "TRAIN"],
            "presets": list(PRESETS),
            "single_change_rule": "each arm differs from the R11 frozen control "
                                  "only in the evidence-to-action mapping "
                                  "(decision engine schedule); budget, plan, "
                                  "presets, gate, monitoring, rollback and seed "
                                  "are byte-identical",
        },
        "arm_families": {
            "rule-r11": "the R11 frozen rule path (policy=rule), reference",
            "pack-capture-rule-replay": "policy=mock; engine replays the rule "
                                        "decision and captures the real "
                                        "live_decision evidence pack",
            "keep-only": "policy=mock; engine returns KEEP at every point",
            "recipe-at-dev01": "policy=mock; TRAIN only at event 1, one arm per "
                               "registered recipe, KEEP elsewhere",
            "rule-override": "policy=mock; replay the rule but override exactly "
                             "one decision (KEEP at dev-01/02/04, TRAIN at "
                             "dev-03, recipe substitution at dev-02)",
            "matrix": "policy=mock; TRAIN only at event k (k=2..5), one arm per "
                      "registered recipe, KEEP elsewhere",
        },
        "counterfactual_definition": (
            "At decision point k the counterfactual is the whole strategy that "
            "KEEPs at every other decision point and takes the given action at "
            "k, run from event 1 to the common endpoint; the KEEP outcome is "
            "the keep-only arm because every other arm has exactly the same "
            "KEEP prefix. Rule-local counterfactuals use the rule-override "
            "family."),
        "upper_bound_definition": (
            "Measured post-hoc action upper bound = maximum equal-weight E2 "
            "macro-F1 over all measured arms. It is a MEASUREMENT INSTRUMENT "
            "ONLY: it never enters model input, prompts or the evaluated policy "
            "state, and it is not exhaustive over unmeasured action sequences."),
        "strong_rule_preregistered": {
            "id": "SR1",
            "description": "deterministic rule using only decision-time visible "
                           "fields; predicate frozen before any run",
            "predicate": "TRAIN iff future gate+effective event exist, budget "
                         "left, no pending candidate, and "
                         "(E2 macro<=0.62 or E0 macro<=0.62) and "
                         "(class4 recall<=0.5 or class4 precision<=0.25 or "
                         "class4 false-alarm>0.10); preset=first registered "
                         "preset (no decision-time recipe evidence exists)",
            "expected_action_sequence": [
                "TRAIN@dev-01", "TRAIN@dev-02", "KEEP@dev-03",
                "KEEP@dev-04", "KEEP@dev-05", "KEEP@dev-06"],
            "measurement_arm": "rule-keep-dev04",
            "note": "SR1 must map to an already measured arm; if the predicate "
                    "evaluation on the real rule-path states does not match the "
                    "expected sequence, the mismatch is reported instead of "
                    "being patched.",
        },
        "isolation_rules": {
            "future_information": "no post-hoc label, batch 7/8 outcome or sealed "
                                  "data is used to choose any action; policy "
                                  "arms only use decision-time visible fields",
            "upper_bound": "measurement only; forbidden in model input, prompts, "
                           "or evaluated policy state",
            "reuse": "R9/R10/R11 results are cited with their source path and "
                     "never merged into a new measurement without the flag "
                     "reused=true",
            "sealed": ["gas.batch9", "gas.batch10"],
        },
        "budget": {**BUDGET_LIMITS, "guards": {
            "cpu_seconds": CPU_GUARD, "wall_seconds": WALL_GUARD,
            "candidate_trainings": CANDIDATE_GUARD}},
        "identity": identity,
    }


def stage_configs(_args) -> dict:
    require_environment()
    configs_dir = OUT / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    identity = input_identity()
    plan = analysis_plan(identity)
    plan_path = write_json(configs_dir / "analysis_plan.json", plan)

    frozen = read_json(S1_CONFIG)
    rule_path = configs_dir / "rule-r11-config.json"
    shutil.copyfile(S1_CONFIG, rule_path)
    if sha256_file(rule_path) != S1_EXPECTED_SHA:
        raise SystemExit("rule config copy sha mismatch")

    mock = json.loads(json.dumps(frozen))
    mock["decision"]["policy"] = "mock"
    mock_path = write_json(configs_dir / "engine-mock-config.json", mock)
    diff = [
        {"field": "decision.policy", "rule": frozen["decision"].get("policy"),
         "mock": mock["decision"].get("policy")},
    ]
    one_field = json.loads(json.dumps(frozen))
    one_field["decision"]["policy"] = "mock"
    only_decision_policy = (json.dumps(one_field, sort_keys=True)
                            == json.dumps(mock, sort_keys=True))
    manifest = {
        "schema": "zxe-r12-probe-configs/1.0",
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "source_config": {"path": rel(S1_CONFIG),
                          "sha256": sha256_file(S1_CONFIG)},
        "analysis_plan": {"path": rel(plan_path),
                          "sha256": sha256_file(plan_path)},
        "configs": {
            "rule-r11": {"path": rel(rule_path),
                         "sha256": sha256_file(rule_path),
                         "bytes": rule_path.stat().st_size,
                         "identical_to_r11_frozen_s1": (
                             sha256_file(rule_path) == S1_EXPECTED_SHA)},
            "engine-mock": {"path": rel(mock_path),
                            "sha256": sha256_file(mock_path),
                            "bytes": mock_path.stat().st_size,
                            "diff_vs_r11_frozen_s1": diff,
                            "only_decision_policy_changed": only_decision_policy},
        },
        "registered_presets": list(PRESETS),
        "menu_presets": frozen["decision"].get("menu_presets"),
        "input_identity": identity,
        "notes": [
            "rule-r11 config is a byte copy of the R11 frozen S1 config; its "
            "sha256 equals the R11 recorded config sha256.",
            "engine arms change exactly one field, decision.policy rule->mock, "
            "so that run_live_stream calls the custom decision engine; all "
            "budget/plan/preset/gate/monitoring/rollback fields are otherwise "
            "byte-identical.",
            "menu_presets already contains all four registered recipes and all "
            "four are registered in fit_rule.presets.",
        ],
    }
    manifest_path = write_json(configs_dir / "configs-manifest.json", manifest)
    print(json.dumps({"stage": "configs", "plan": rel(plan_path),
                      "plan_sha256": sha256_file(plan_path),
                      "rule_config_sha256": sha256_file(rule_path),
                      "mock_config_sha256": sha256_file(mock_path),
                      "only_decision_policy_changed": only_decision_policy,
                      "manifest": rel(manifest_path)}, ensure_ascii=False))
    return manifest


# ---------------------------------------------------------------------------
# decision engines (legal proposals only, no network)
# ---------------------------------------------------------------------------
class NullProvider:
    """Placeholder provider: the pack builder never calls the provider."""

    usage = None


def metric_primary(metrics) -> float:
    metrics = dict(metrics or {})
    display = dict(metrics.get("display") or {})
    for key in ("primary", "macro_f1_fixed6", "rmse"):
        value = display.get(key, metrics.get(key))
        if isinstance(value, (int, float)):
            return float(value)
    return None


def slim_history(history) -> list:
    rows = []
    for item in history or []:
        scores = dict(item.get("scores") or {})
        rows.append({
            "event_id": item.get("event_id"),
            "judgeable": item.get("judgeable"),
            "E2": metric_primary(scores.get("E2")),
            "E0": metric_primary(scores.get("E0")),
        })
    return rows


def slim_candidate_context(context) -> dict:
    context = dict(context or {})
    candidates = []
    for record in list(context.get("candidates") or [])[-3:]:
        record = dict(record or {})
        preset = dict(record.get("preset") or {})
        gate = dict(record.get("gate_verdict") or {})
        detail = dict(gate.get("detail") or {})
        candidates.append({
            "candidate_id": record.get("candidate_id"),
            "preset_id": preset.get("preset_id"),
            "status": record.get("status"),
            "gate_decision": record.get("gate_decision"),
            "trained_after_event": record.get("trained_after_event"),
            "effective_event_id": record.get("effective_event_id"),
            "gate_delta_macro_f1": detail.get("delta_macro_f1"),
        })
    promotions = []
    for promo in list(context.get("promotions") or []):
        promotions.append({"candidate_id": promo.get("candidate_id"),
                           "effective_event_id": promo.get("effective_event_id")})
    return {"candidates": candidates, "promotions": promotions}


def context_fields(row, diagnosis) -> dict:
    scores = dict(row.get("scores") or {})
    e2 = dict(scores.get("E2") or {})
    e0 = dict(scores.get("E0") or {})
    return {
        "E2_macro_f1": metric_primary(e2),
        "E0_macro_f1": metric_primary(e0),
        "E2_class4_recall": e2.get("recall_c4"),
        "E2_class4_precision": e2.get("precision_c4"),
        "E2_class4_false_alarm_rate": e2.get("false_alarm_rate_c4"),
        "E2_class1_recall": e2.get("class1_recall"),
        "E2_class1_precision": e2.get("class1_precision"),
        "E2_class6_to_class4_rate": e2.get("class6_to_class4_rate"),
        "diagnosis_performance": dict(diagnosis.get("performance") or {}),
        "diagnosis_class_support": dict(diagnosis.get("class_support") or {}),
        "diagnosis_trigger_hint": dict(diagnosis.get("trigger_hint") or {}),
    }


class ProbeDecisionEngine:
    """Custom DecisionEngine: returns only legal proposals (KEEP / TRAIN+preset).

    Sub-classes define ``_action``; every call optionally captures the real
    evidence pack built by ``live_decision``'s frozen pack builder (read-only
    use of the shared module; no network, provider is a NullProvider).
    """

    source_label = "PROBE"

    def __init__(self, *, config, pack_engine=None) -> None:
        self.config = dict(config)
        self.pack_engine = pack_engine
        self.audit_pack_budget = None
        self.calls = []
        self.packs = {}
        self.captures = {}

    def _capture_pack(self, *, task_key, event, diagnosis, row, menu, history,
                      live_budget, candidate_context) -> None:
        snapshot = {
            "event_id": event.event_id,
            "arrival_order": int(event.arrival_order),
            "diagnosis_keys": sorted(diagnosis.keys()),
            "diagnosis_evidence_ids": [str(item) for item in
                                       diagnosis.get("evidence_ids") or []],
            "diagnosis_performance": dict(diagnosis.get("performance") or {}),
            "diagnosis_class_support": dict(diagnosis.get("class_support") or {}),
            "diagnosis_trigger_hint": dict(diagnosis.get("trigger_hint") or {}),
            "diagnosis_history_summary": dict(
                diagnosis.get("history_summary") or {}),
            "diagnosis_data_quality": dict(
                diagnosis.get("data_quality") or {}),
            "history_len": len(history or []),
            "history_slim": slim_history(history),
            "judgeable": row.get("judgeable"),
            "availability": row.get("availability"),
            "n_samples": row.get("n_samples"),
            "row_model_sha256": row.get("model_sha256"),
            "row_E2_sha256": row.get("candidate_sha256"),
            "scores_E0_keys": sorted(((row.get("scores") or {}).get("E0")
                                      or {}).keys()),
            "scores_E2_keys": sorted(((row.get("scores") or {}).get("E2")
                                      or {}).keys()),
            "E2_display": dict((((row.get("scores") or {}).get("E2")
                                 or {}).get("display")) or {}),
            "E0_display": dict((((row.get("scores") or {}).get("E0")
                                 or {}).get("display")) or {}),
            "misclassification_present": bool(row.get("misclassification")),
            "supports": dict(row.get("supports") or {}),
            "candidate_context_slim": slim_candidate_context(candidate_context),
            "live_budget": dict(live_budget or {}),
            "visible_fields": context_fields(row, diagnosis),
        }
        attempts = []
        pack = None
        if self.pack_engine is not None:
            try:
                pack = self.pack_engine.build_evidence_pack(
                    task_key=task_key, event=event, diagnosis=diagnosis, row=row,
                    menu=menu, history=history, live_budget=live_budget,
                    candidate_context=candidate_context)
                attempts.append({"max_evidence_tokens": 900, "ok": True,
                                 "token_estimate": pack.get("_token_estimate")})
            except ValueError as error:
                attempts.append({"max_evidence_tokens": 900, "ok": False,
                                 "error": str(error)})
            if pack is None and self.audit_pack_budget is not None:
                from zhixun_engine.adapters.llm.live_decision import (
                    LiveQwenDecisionEngine,
                )
                audit_engine = LiveQwenDecisionEngine(
                    config=self.config, provider=NullProvider(), run_dir=None,
                    max_evidence_tokens=int(self.audit_pack_budget))
                try:
                    pack = audit_engine.build_evidence_pack(
                        task_key=task_key, event=event, diagnosis=diagnosis,
                        row=row, menu=menu, history=history,
                        live_budget=live_budget,
                        candidate_context=candidate_context)
                    attempts.append({
                        "max_evidence_tokens": int(self.audit_pack_budget),
                        "ok": True, "audit_override": True,
                        "token_estimate": pack.get("_token_estimate")})
                except ValueError as error:
                    attempts.append({
                        "max_evidence_tokens": int(self.audit_pack_budget),
                        "ok": False, "audit_override": True,
                        "error": str(error)})
        snapshot["pack_attempts"] = attempts
        self.packs[event.event_id] = pack
        self.captures[event.event_id] = snapshot

    def propose(self, *, task_key, event, diagnosis, row, menu,
                history=None, live_budget=None, candidate_context=None,
                source_identity=None):
        self._capture_pack(
            task_key=task_key, event=event, diagnosis=diagnosis, row=row,
            menu=menu, history=history, live_budget=live_budget,
            candidate_context=candidate_context)
        evidence = [str(item) for item in diagnosis.get("evidence_ids") or []]
        action = dict(self._action(
            event=event, diagnosis=diagnosis, row=row, menu=menu,
            history=history, live_budget=live_budget,
            candidate_context=candidate_context))
        self.calls.append({
            "event_id": event.event_id,
            "arrival_order": int(event.arrival_order),
            "decision": action["decision"],
            "preset_id": action.get("preset_id"),
            "reason_code": action.get("reason_code"),
            "n_evidence_ids": len(evidence),
            "candidates_used": int(((live_budget or {}).get("used") or {})
                                   .get("candidates", 0)),
        })
        return {
            "status": "OK",
            "decision": action["decision"],
            "preset_id": action.get("preset_id"),
            "evidence_ids": evidence[:3] if len(evidence) >= 3 else evidence,
            "source": self.source_label,
            "reason": str(action.get("reason") or action.get("reason_code")
                          or "probe action"),
            "reason_code": action.get("reason_code"),
        }

    def _action(self, *, event, diagnosis, row, menu, history, live_budget,
                candidate_context):
        raise NotImplementedError


class ScriptedDecisionEngine(ProbeDecisionEngine):
    """Take the scheduled action at the scheduled events, KEEP everywhere else."""

    source_label = "PROBE_SCRIPTED"

    def __init__(self, *, config, schedule, pack_engine=None,
                 audit_pack_budget=None) -> None:
        super().__init__(config=config, pack_engine=pack_engine)
        self.schedule = {str(key): dict(value)
                         for key, value in dict(schedule or {}).items()}
        self.audit_pack_budget = (int(audit_pack_budget)
                                  if audit_pack_budget is not None else None)

    def _action(self, *, event, diagnosis, row, menu, history, live_budget,
                candidate_context):
        spec = self.schedule.get(event.event_id)
        if spec is None:
            return {"decision": "KEEP", "preset_id": None,
                    "reason_code": "KEEP_SCHEDULE",
                    "reason": "scripted arm: KEEP at this decision point"}
        return {"decision": str(spec.get("decision") or "KEEP").upper(),
                "preset_id": spec.get("preset_id"),
                "reason_code": spec.get("reason_code") or "SCRIPTED_ACTION",
                "reason": str(spec.get("reason") or "scripted arm action")}


class RuleReplayDecisionEngine(ProbeDecisionEngine):
    """Replay the frozen rule decision, with optional single-point overrides.

    The rule decision is computed by calling the same driver ``trigger`` with
    exactly the arguments ``_rule_decision`` uses; the resulting proposal is a
    legal action that reproduces the rule path byte-numerically.
    """

    source_label = "PROBE_RULE_REPLAY"

    def __init__(self, *, config, driver, overrides=None, pack_engine=None
                 ) -> None:
        super().__init__(config=config, pack_engine=pack_engine)
        self.driver = driver
        self.overrides = {str(key): dict(value)
                          for key, value in dict(overrides or {}).items()}
        self.rule_records = {}

    def _action(self, *, event, diagnosis, row, menu, history, live_budget,
                candidate_context):
        override = self.overrides.get(event.event_id)
        if override is not None:
            return {"decision": str(override.get("decision") or "KEEP").upper(),
                    "preset_id": override.get("preset_id"),
                    "reason_code": override.get("reason_code")
                    or "RULE_OVERRIDE",
                    "reason": str(override.get("reason")
                                  or "single-point rule override")}
        scores = dict(row.get("scores") or {})
        record = self.driver.trigger(
            event=event, arm_metrics=dict(scores.get("E2") or {}),
            static_metrics=dict(scores.get("E0") or {}),
            history=history,
            trigger_rule=dict(self.config.get("trigger_rule") or {}))
        self.rule_records[event.event_id] = {
            "decision": record.decision, "preset_id": record.preset_id,
            "reason_code": record.reason_code, "reason": record.reason}
        return {"decision": record.decision,
                "preset_id": record.preset_id,
                "reason_code": record.reason_code,
                "reason": record.reason}


def build_pack_engine(config):
    """Frozen live_decision pack builder with a null provider (no network)."""
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    return LiveQwenDecisionEngine(config=config, provider=NullProvider(),
                                  run_dir=None)


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------
def arm_definitions():
    arms = []

    def add(arm_id, family, kind, description, schedule=None, overrides=None,
            expected_candidates=0, audit_pack_budget=None):
        arms.append({
            "arm_id": arm_id, "family": family, "kind": kind,
            "description": description, "schedule": schedule or {},
            "overrides": overrides or {},
            "expected_candidates": int(expected_candidates),
            "audit_pack_budget": audit_pack_budget,
        })

    add("rule-r11", "rule", "rule",
        "R11 frozen rule path (policy=rule): TRAIN at dev-01/dev-02/dev-04 "
        "according to the frozen schedule+clause trigger; reference arm",
        expected_candidates=3)
    add("pack-capture-rule-replay", "pack", "replay",
        "policy=mock; engine replays the rule decision and captures the real "
        "live_decision evidence pack at every decision point",
        expected_candidates=3)
    add("pack-capture-keep-audit", "pack-verify", "scripted",
        "policy=mock; KEEP everywhere; captures decision-time inputs plus the "
        "evidence pack built with an audit-only token-budget override; zero "
        "candidates, used to verify the pack reconstruction method live",
        schedule={}, expected_candidates=0, audit_pack_budget=4096)
    add("keep-only", "keep", "scripted",
        "policy=mock; KEEP at every decision point; E2 stays the official "
        "parent (equals E0)", schedule={}, expected_candidates=0)
    for preset in PRESETS:
        add("train-dev01-{}".format(PRESET_SHORT[preset]), "recipe-at-dev01",
            "scripted", "policy=mock; TRAIN only at dev-01 with recipe {}; "
            "KEEP everywhere else".format(preset),
            schedule={EVENTS[0]: {"decision": "TRAIN", "preset_id": preset,
                                  "reason_code": "PROBE_SINGLE_POINT"}},
            expected_candidates=1)
    add("rule-keep-dev01", "rule-override", "replay",
        "replay the rule but KEEP at dev-01 (cost of missing the bootstrap "
        "candidate)", overrides={EVENTS[0]: {"decision": "KEEP",
                                             "reason_code": "OVERRIDE_KEEP"}},
        expected_candidates=2)
    add("rule-keep-dev02", "rule-override", "replay",
        "replay the rule but KEEP at dev-02 (value of candidate trained at "
        "dev-02 in the deployed chain)",
        overrides={EVENTS[1]: {"decision": "KEEP",
                               "reason_code": "OVERRIDE_KEEP"}},
        expected_candidates=2)
    add("rule-keep-dev04", "rule-override", "replay",
        "replay the rule but KEEP at dev-04; this is the pre-registered SR1 "
        "strong-rule action sequence",
        overrides={EVENTS[3]: {"decision": "KEEP",
                               "reason_code": "OVERRIDE_KEEP"}},
        expected_candidates=2)
    add("rule-train-dev03", "rule-override", "replay",
        "replay the rule but TRAIN at dev-03 (replace the dev-02 candidate "
        "with a later-data candidate; budget-capped at 3)",
        overrides={EVENTS[2]: {"decision": "TRAIN", "preset_id": PRESETS[0],
                               "reason_code": "OVERRIDE_TRAIN"}},
        expected_candidates=3)
    add("rule-preset-ls-dev02", "rule-override", "replay",
        "replay the rule but train the dev-02 candidate with recipe "
        "ls-invsqrt-calibrated instead of c46",
        overrides={EVENTS[1]: {"decision": "TRAIN",
                               "preset_id": "ls-invsqrt-calibrated",
                               "reason_code": "OVERRIDE_PRESET"}},
        expected_candidates=3)
    for event in LEGAL_TRAIN_EVENTS[1:]:
        for preset in PRESETS:
            add("train-{}-{}".format(EVENT_SHORT[event], PRESET_SHORT[preset]),
                "matrix", "scripted",
                "policy=mock; TRAIN only at {} with recipe {}; KEEP "
                "everywhere else".format(event, preset),
                schedule={event: {"decision": "TRAIN", "preset_id": preset,
                                  "reason_code": "PROBE_SINGLE_POINT"}},
                expected_candidates=1)
    return arms


# ---------------------------------------------------------------------------
# stage: stream runs
# ---------------------------------------------------------------------------
def load_manifest() -> dict:
    path = OUT / "configs/configs-manifest.json"
    if not path.is_file():
        raise SystemExit("configs manifest missing; run --stage configs first")
    return read_json(path)


def budget_used(summaries) -> dict:
    cpu = 0.0
    wall = 0.0
    candidates = 0
    for summary in summaries:
        resources = dict(summary.get("resources") or {})
        cpu += float(resources.get("cpu_seconds") or 0.0)
        wall += float(resources.get("wall_seconds") or 0.0)
        candidates += int(((summary.get("budget") or {}).get("used") or {})
                          .get("candidates", 0))
    return {"cpu_seconds": round(cpu, 3), "wall_seconds": round(wall, 3),
            "candidate_trainings": candidates,
            "remaining_cpu_seconds": round(CPU_GUARD - cpu, 3),
            "remaining_wall_seconds": round(WALL_GUARD - wall, 3),
            "remaining_candidates": CANDIDATE_GUARD - candidates}


def scan_summaries() -> dict:
    summaries = {}
    runs_dir = OUT / "runs"
    if not runs_dir.is_dir():
        return summaries
    for arm_dir in sorted(runs_dir.iterdir()):
        if not arm_dir.is_dir():
            continue
        path = arm_dir / "r12-arm-summary.json"
        if path.is_file():
            summaries[arm_dir.name] = read_json(path)
    return summaries


def extract_candidates(result) -> dict:
    out = {}
    for candidate_id, record in sorted(
            (result.get("candidates") or {}).items()):
        record = dict(record or {})
        fit = dict(record.get("fit_summary") or {})
        gate = dict(record.get("gate_verdict") or {})
        detail = dict(gate.get("detail") or {})
        digests = dict(record.get("digests") or {})
        out[candidate_id] = {
            "candidate_id": candidate_id,
            "preset_id": (record.get("preset") or {}).get("preset_id"),
            "parent_sha256": digests.get("parent_sha256"),
            "sha256": record.get("sha256"),
            "trained_after_event": record.get("trained_after_event"),
            "gate_target_event_id": record.get("gate_target_event_id"),
            "gate_decision": record.get("gate_decision"),
            "gate_reason_code": gate.get("reason_code"),
            "gate_detail": detail,
            "status": record.get("status"),
            "effective_event_id": record.get("effective_event_id"),
            "steps": record.get("steps"),
            "n_fit_samples": fit.get("n_fit_samples"),
            "fit_event_ids": fit.get("fit_event_ids"),
            "steps_before": fit.get("steps_before"),
            "steps_after": fit.get("steps_after"),
            "replay": fit.get("replay"),
            "predict_calibration": fit.get("predict_calibration"),
        }
    return out


def effective_timeline(per_event_rows) -> list:
    timeline = []
    previous = None
    for row in per_event_rows:
        sha = row.get("E2_model_sha256")
        if sha != previous:
            timeline.append({"event_id": row.get("event_id"),
                             "E2_model_sha256": sha})
            previous = sha
    return timeline


def extract_per_event(result) -> list:
    rows = []
    for row in result.get("per_event") or []:
        rows.append({
            "event_id": row.get("event_id"),
            "unit_id": row.get("unit_id"),
            "arrival_order": row.get("arrival_order"),
            "n_samples": row.get("n_samples"),
            "judgeable": row.get("judgeable"),
            "E0_primary": row.get("E0_primary"),
            "E2_primary": row.get("E2_primary"),
            "delta_primary": row.get("delta_primary"),
            "E2_model_sha256": row.get("E2_model_sha256"),
            "candidate_sha256": row.get("candidate_sha256"),
            "candidate_id": row.get("candidate_id"),
            "decision": row.get("decision"),
            "decision_source": row.get("decision_source"),
            "reason_code": row.get("reason_code"),
            "monitor_verdict": row.get("monitor_verdict"),
            "promotion": row.get("promotion"),
        })
    return rows


def run_one_arm(arm, *, manifest, plan_sha) -> dict:
    from zhixun_engine.harness.live_runner import run_live_stream
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver

    runs_root = OUT / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / arm["arm_id"]
    summary_path = run_dir / "r12-arm-summary.json"
    if summary_path.is_file():
        summary = read_json(summary_path)
        summary["reused_existing_run"] = True
        return summary
    if run_dir.exists():
        raise SystemExit("run dir exists without summary (refusing to "
                         "overwrite): {}".format(run_dir))

    configs = manifest["configs"]
    if arm["kind"] == "rule":
        config_path = ROOT / configs["rule-r11"]["path"]
    else:
        config_path = ROOT / configs["engine-mock"]["path"]
    config = read_json(config_path)
    driver = Round6GasDriver(config=config, baseline_root=BASELINE_ROOT)
    pack_engine = build_pack_engine(config)
    engine = None
    if arm["kind"] == "scripted":
        engine = ScriptedDecisionEngine(
            config=config, schedule=arm["schedule"], pack_engine=pack_engine,
            audit_pack_budget=arm.get("audit_pack_budget"))
    elif arm["kind"] == "replay":
        engine = RuleReplayDecisionEngine(config=config, driver=driver,
                                          overrides=arm["overrides"],
                                          pack_engine=pack_engine)
    started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, baseline_root=BASELINE_ROOT,
        data_root=DATA_ROOT, out_root=runs_root,
        experiment_id=arm["arm_id"], driver=driver,
        decision_engine=engine)
    wall = time.perf_counter() - started
    checks = list(result.get("checks") or [])
    check_failures = [{"id": item.get("id"), "detail": item.get("detail")}
                      for item in checks if not item.get("ok")]
    per_event = extract_per_event(result)
    candidates = extract_candidates(result)
    resources = dict(result.get("resources") or {})
    summary = {
        "schema": ARM_SCHEMA,
        "arm_id": arm["arm_id"],
        "family": arm["family"],
        "kind": arm["kind"],
        "description": arm["description"],
        "analysis_plan_sha256": plan_sha,
        "schedule": arm["schedule"],
        "overrides": arm["overrides"],
        "config_kind": "rule" if arm["kind"] == "rule" else "engine-mock",
        "config_path": rel(config_path),
        "config_sha256": sha256_file(config_path),
        "experiment_id": result.get("run_id"),
        "run_dir": rel(run_dir),
        "status": result.get("status"),
        "checks_pass": (result.get("status") == "COMPLETED"
                        and not check_failures),
        "check_failures": check_failures,
        "n_events": result.get("n_events"),
        "n_gate_events": result.get("n_gate_events"),
        "n_scored_events": result.get("n_scored_events"),
        "per_event": per_event,
        "aggregation": dict(result.get("aggregation") or {}),
        "E2_mean_macro_f1": (result.get("aggregation") or {}).get(
            "E2_mean_macro_f1"),
        "E0_mean_macro_f1": (result.get("aggregation") or {}).get(
            "E0_mean_macro_f1"),
        "worst_batch_E2": min((row["E2_primary"] for row in per_event),
                              default=None),
        "candidates": candidates,
        "candidate_id_by_event": {
            row["event_id"]: row.get("candidate_id") for row in per_event},
        "effective_timeline": effective_timeline(per_event),
        "promotions": [{"candidate_id": item.get("candidate_id"),
                        "decided_event_id": item.get("decided_event_id"),
                        "effective_event_id": item.get("effective_event_id"),
                        "to_sha256": item.get("to_sha256")}
                       for item in result.get("promotions") or []],
        "rollbacks": list(result.get("rollbacks") or []),
        "budget": dict(result.get("budget") or {}),
        "resources": {
            "wall_seconds": resources.get("wall_seconds"),
            "cpu_seconds": resources.get("cpu_seconds"),
            "peak_rss_mib": resources.get("peak_rss_mib"),
            "training_seconds": resources.get("training_seconds"),
            "inference_seconds": resources.get("inference_seconds"),
            "n_candidates_used": resources.get("n_candidates_used"),
            "n_promotions": resources.get("n_promotions"),
            "n_train_steps": resources.get("n_train_steps"),
        },
        "verdict": dict(result.get("verdict") or {}),
        "semantic_digest": result.get("semantic_digest"),
        "decision_runtime": dict(result.get("decision_runtime") or {}),
        "probe_engine_calls": list(engine.calls) if engine is not None else [],
        "rule_replay_records": (dict(engine.rule_records)
                                if isinstance(engine, RuleReplayDecisionEngine)
                                else {}),
        "evidence_class": EVIDENCE_CLASS,
        "elapsed_seconds": round(wall, 3),
        "completed_at": utc_now(),
    }
    # persisted evidence packs of this arm (decision-time snapshots)
    if engine is not None and engine.packs:
        packs_dir = run_dir / "packs"
        for event_id in EVENTS:
            if event_id not in engine.packs:
                continue
            write_json(packs_dir / "{}.json".format(event_id), {
                "schema": PACK_CAPTURE_SCHEMA,
                "arm_id": arm["arm_id"],
                "event_id": event_id,
                "pack": engine.packs[event_id],
                "pack_sha256": (digest_json(engine.packs[event_id])
                                if engine.packs[event_id] is not None else None),
                "decision_time_inputs": engine.captures.get(event_id),
                "evidence_class": EVIDENCE_CLASS,
            })
        write_json(run_dir / "decisions/probe-engine-calls.json", {
            "schema": PROBE_ENGINE_SCHEMA,
            "arm_id": arm["arm_id"],
            "source_label": type(engine).__name__,
            "network_used": False,
            "calls": engine.calls,
            "rule_replay_records": summary["rule_replay_records"],
        })
    summary_path = write_json(summary_path, summary)
    print(json.dumps({
        "stage": "stream", "arm": arm["arm_id"], "status": summary["status"],
        "checks_pass": summary["checks_pass"],
        "E2_mean_macro_f1": summary["E2_mean_macro_f1"],
        "cpu_seconds": summary["resources"]["cpu_seconds"],
        "candidates": (summary["budget"].get("used") or {}).get("candidates"),
        "wall_seconds": summary["resources"]["wall_seconds"]},
        ensure_ascii=False), flush=True)
    return summary


def stage_stream(args) -> dict:
    manifest = load_manifest()
    require_environment()
    plan_sha = manifest["analysis_plan"]["sha256"]
    plan_path = ROOT / manifest["analysis_plan"]["path"]
    if sha256_file(plan_path) != plan_sha:
        raise SystemExit("analysis plan changed after freeze; refusing to run")
    arms = arm_definitions()
    if args.arms:
        wanted = {item.strip() for item in args.arms.split(",") if item.strip()}
        unknown = wanted - {arm["arm_id"] for arm in arms}
        if unknown:
            raise SystemExit("unknown arm ids: {}".format(sorted(unknown)))
        arms = [arm for arm in arms if arm["arm_id"] in wanted]
    if args.families:
        families = {item.strip() for item in args.families.split(",")
                    if item.strip()}
        arms = [arm for arm in arms if arm["family"] in families]
    summaries = scan_summaries()
    for arm in arms:
        used = budget_used(summaries.values())
        planned = int(arm["expected_candidates"])
        if (used["cpu_seconds"] > CPU_GUARD
                or used["wall_seconds"] > WALL_GUARD
                or used["candidate_trainings"] + planned > CANDIDATE_GUARD):
            print(json.dumps({"stage": "stream", "skipped": arm["arm_id"],
                              "reason": "budget guard",
                              "budget": used}, ensure_ascii=False),
                  flush=True)
            continue
        summary = run_one_arm(arm, manifest=manifest, plan_sha=plan_sha)
        summaries[arm["arm_id"]] = summary
    index = {
        "schema": "zxe-r12-probe-runs-index/1.0",
        "generated_at": utc_now(),
        "analysis_plan_sha256": plan_sha,
        "budget_used": budget_used(summaries.values()),
        "budget_limits": BUDGET_LIMITS,
        "arms": {
            arm_id: {
                "family": summary["family"],
                "status": summary["status"],
                "checks_pass": summary["checks_pass"],
                "config_kind": summary["config_kind"],
                "config_sha256": summary["config_sha256"],
                "run_dir": summary["run_dir"],
                "E2_mean_macro_f1": summary["E2_mean_macro_f1"],
                "worst_batch_E2": summary["worst_batch_E2"],
                "cpu_seconds": summary["resources"]["cpu_seconds"],
                "wall_seconds": summary["resources"]["wall_seconds"],
                "candidates_used": (summary.get("budget") or {}).get(
                    "used", {}).get("candidates"),
                "promotions": len(summary.get("promotions") or []),
            }
            for arm_id, summary in sorted(summaries.items())},
    }
    write_json(OUT / "runs/index.json", index)
    print(json.dumps({"stage": "stream", "n_arms_defined":
                      len(arm_definitions()), "n_arms_done": len(summaries),
                      "budget_used": index["budget_used"]},
                     ensure_ascii=False))
    return index


# ---------------------------------------------------------------------------
# pack audit helpers
# ---------------------------------------------------------------------------
FIELD_AUDIT_ITEMS = (
    ("E2_primary", "performance.E2", True),
    ("E0_primary", "performance.E0_static", True),
    ("delta", "performance.delta", True),
    ("support", "performance.support", True),
    ("metric_label", "performance.metric", True),
    ("class4_precision", "performance.class4_precision", True),
    ("class4_recall", "performance.class4_recall", True),
    ("class4_false_alarm_rate", "performance.class4_false_alarm_rate", True),
    ("class1_recall", "performance.class1_recall", True),
    ("class6_to_class4_rate", "performance.class6_to_class4_rate", True),
    ("confusion_matrix",
     "performance.misclassification.confusion_matrix", True),
    ("per_class_table", "performance.misclassification.per_class", True),
    ("top_confusions", "performance.misclassification.top_confusions", True),
    ("input_drift_status", "input_drift.status", True),
    ("input_drift_top_features", "input_drift.top_features", True),
    ("event_history", "event_history", True),
    ("candidate_history", "candidate_history.candidates", True),
    ("budget_remaining", "budget_remaining", True),
    ("opportunity_cost_horizon", "opportunity_cost.events_remaining", True),
    ("menu_actions", "menu.actions", True),
    ("menu_presets", "menu.presets", True),
    ("evidence_ids", "evidence_ids", True),
    ("trigger_hint", "trigger_hint", False),
    ("diagnosis_sha", "diagnosis.diagnosis_sha256", True),
)

EVIDENCE_ID_MAP = (
    ("-perf.macro_f1",
     "performance.E2 + performance.E0_static + performance.delta"),
    ("-perf.class_support",
     "performance.misclassification.per_class[].support"),
    ("-perf.class4_metrics",
     "performance.class4_* + per_class[class4]"),
    ("-perf.class1_metrics",
     "performance.class1_recall + per_class[class1]"),
    ("-perf.confusion_pairs",
     "performance.misclassification.top_confusions/confusion_matrix"),
    ("-trigger.hint", "trigger_hint"),
    ("-drift.input_summary", "input_drift"),
)

ACTION_RELEVANT_GAPS = (
    {"id": "recipe_expected_outcome", "affects": "TRAIN preset choice",
     "present": False,
     "why": "pack.menu.presets carries only description/epochs; there is no "
            "per-recipe expected gain, historical gate pass rate or "
            "applicability domain, so the four registered recipes are "
            "indistinguishable at decision time"},
    {"id": "recipe_prior_calibration", "affects": "TRAIN preset choice",
     "present": False,
     "why": "fit_rule.presets predict_calibration (tau / per-class tau / "
            "extra_boost / fit_prior) is not in the pack; the policy cannot "
            "know how a recipe changes the output distribution"},
    {"id": "cross_run_candidate_outcomes", "affects":
     "TRAIN preset choice / candidate applicability", "present": False,
     "why": "candidate_history only contains candidates of the current run; "
            "there is no cross-round record of what a recipe did when it was "
            "tried before, which is exactly the evidence an applicability "
            "judgement would need"},
    {"id": "current_champion_identity", "affects": "TRAIN/KEEP risk",
     "present": False,
     "why": "the pack has no sha256/effective-event of the current E2 champion; "
            "a consumer cannot verify which artifact produced the sealed score "
            "or whether a candidate is already effective"},
    {"id": "pending_effect_horizon", "affects": "TRAIN timing",
     "present": False,
     "why": "candidate_history.status is PROMOTION_PENDING but effective_event "
            "is null (the planned effective event is not exposed), so the "
            "policy cannot know the pending candidate will replace the champion "
            "at the next event"},
    {"id": "events_total", "affects": "TRAIN/KEEP timing", "present": False,
     "why": "the S1 config has no events list, so opportunity_cost.events_total "
            "and events_remaining are null; a policy can neither read the "
            "horizon nor reason about whether training is worth a slot "
            "(config.round6.scored_horizon=6 carries this fact but the pack "
            "builder does not read it)"},
    {"id": "gate_thresholds", "affects": "TRAIN expected value",
     "present": False,
     "why": "gate_rule thresholds and the candidate gate condition detail are "
            "not in the pack; the policy cannot estimate whether a candidate "
            "would pass the forward gate"},
    {"id": "label_release_frontier", "affects": "TRAIN timing",
     "present": False,
     "why": "the pack does not expose which scored batches are already released "
            "for fitting or when the next labels become available"},
    {"id": "class6_evidence", "affects": "risk metric class6->class4",
     "present": False,
     "why": "class6 support is 0 on dev-01..dev-03, so class6_to_class4_rate "
            "is null: the toluene->acetaldehyde failure mode that the safety "
            "guard cares about is invisible in the first three decision "
            "points"},
    {"id": "per_class_support_small", "affects": "support threshold check",
     "present": True,
     "why": "per-class support is carried, but on dev-02/dev-03 several classes "
            "have support below the gate min_support_c4=20, so their metric "
            "values are noisy and the recall for zero-support classes is null"},
)


def classify_value(value) -> str:
    if value is None:
        return "UNAVAILABLE"
    if isinstance(value, (list, tuple, dict)) and len(value) == 0:
        return "UNAVAILABLE"
    return "AVAILABLE"


def pack_field_audit(pack) -> dict:
    rows = []
    for field_id, path, required in FIELD_AUDIT_ITEMS:
        value = flat_get(pack, path)
        state = classify_value(value)
        rows.append({"field": field_id, "path": path, "required": required,
                     "state": state,
                     "note": None if state == "AVAILABLE" else
                     "value is null/empty at this decision point"})
    required_rows = [row for row in rows if row["required"]]
    loss = sum(1 for row in required_rows
               if row["state"] != "AVAILABLE") / max(1, len(required_rows))
    per_class = (flat_get(pack, "performance.misclassification.per_class")
                 or [])
    unavailable_classes = [item.get("class") for item in per_class
                           if item.get("recall") is None]
    drift_top = flat_get(pack, "input_drift.top_features") or []
    n_features = flat_get(pack, "input_drift.n_features")
    drift_coverage = (len(drift_top) / int(n_features)) if n_features else None
    evidence_ids = flat_get(pack, "evidence_ids") or []
    mapped = 0
    for evidence_id in evidence_ids:
        if any(str(evidence_id).endswith(suffix) for suffix, _ in EVIDENCE_ID_MAP):
            mapped += 1
    return {
        "fields": rows,
        "required_field_count": len(required_rows),
        "required_field_loss_rate": round(loss, 6),
        "unavailable_required_fields": [row["field"] for row in required_rows
                                        if row["state"] != "AVAILABLE"],
        "unavailable_classes": unavailable_classes,
        "drift_feature_coverage": (round(drift_coverage, 6)
                                   if drift_coverage is not None else None),
        "drift_features_carried": len(drift_top),
        "drift_features_total": n_features,
        "evidence_id_count": len(evidence_ids),
        "evidence_id_mapped_to_pack_payload": mapped,
        "evidence_ids_with_source_independence_frontier_support_metadata": 0,
        "evidence_id_map": [{"suffix": suffix, "payload": payload}
                            for suffix, payload in EVIDENCE_ID_MAP],
        "token_estimate": pack.get("_token_estimate"),
        "pack_schema": pack.get("schema"),
    }


def pack_visible_features(capture) -> dict:
    visible = dict((capture or {}).get("visible_fields") or {})
    inputs = dict(capture or {})
    budget = dict(inputs.get("live_budget") or {})
    used = dict(budget.get("used") or {})
    limits = dict(budget.get("limits") or {})
    candidates = list((inputs.get("candidate_context_slim") or {})
                      .get("candidates") or [])
    return {
        "event_index": inputs.get("arrival_order"),
        "n_samples": inputs.get("n_samples"),
        "judgeable": inputs.get("judgeable"),
        "E2_macro_f1": round4(visible.get("E2_macro_f1")),
        "E0_macro_f1": round4(visible.get("E0_macro_f1")),
        "E2_minus_E0": (round4(float(visible["E2_macro_f1"])
                               - float(visible["E0_macro_f1"]))
                        if visible.get("E2_macro_f1") is not None
                        and visible.get("E0_macro_f1") is not None else None),
        "class4_recall": round4(visible.get("E2_class4_recall")),
        "class4_precision": round4(visible.get("E2_class4_precision")),
        "class4_false_alarm_rate": round4(
            visible.get("E2_class4_false_alarm_rate")),
        "class1_recall": round4(visible.get("E2_class1_recall")),
        "class1_precision": round4(visible.get("E2_class1_precision")),
        "class6_to_class4_rate": round4(
            visible.get("E2_class6_to_class4_rate")),
        "class_support": dict(visible.get("diagnosis_class_support") or {}),
        "trigger_hint": dict(visible.get("diagnosis_trigger_hint") or {}),
        "history_len": inputs.get("history_len"),
        "candidates_used": int(used.get("candidates", 0) or 0),
        "candidates_limit": limits.get("max_total_candidates"),
        "remaining_candidates": (
            int(limits.get("max_total_candidates", 0))
            - int(used.get("candidates", 0) or 0)
            if limits.get("max_total_candidates") is not None else None),
        "promotions_used": int(used.get("promotions", 0) or 0),
        "candidate_history": candidates,
        "candidate_history_empty": not candidates,
        "current_E2_model_sha256_in_pack": False,
        "events_total_in_pack": False,
    }


# ---------------------------------------------------------------------------
# stage: evidence packs
# ---------------------------------------------------------------------------
def load_rule_path_captures() -> dict:
    capture_dir = OUT / "runs/pack-capture-rule-replay/packs"
    if not capture_dir.is_dir():
        raise SystemExit("rule-path pack capture missing; run --stage stream "
                         "first (arm pack-capture-rule-replay)")
    captures = {}
    for event_id in EVENTS:
        path = capture_dir / "{}.json".format(event_id)
        if path.is_file():
            captures[event_id] = read_json(path)
    missing = [event_id for event_id in EVENTS if event_id not in captures]
    if missing:
        raise SystemExit("missing pack captures: {}".format(missing))
    return captures


def stage_packs(_args) -> dict:
    summaries = scan_summaries()
    try:
        captures = load_rule_path_captures()
    except SystemExit:
        captures = None
    if not captures or any(captures[event].get("pack") is None
                           for event in EVENTS if event in captures):
        print(json.dumps({
            "stage": "packs",
            "mode": "reconstruction",
            "reason": "the frozen pack builder raised EVIDENCE_PACK_OVERSIZE "
                      "at the default 900-token budget on this real stream; "
                      "decision-time inputs are reconstructed from the "
                      "persisted run and an audit-only token-budget override "
                      "is recorded explicitly",
        }, ensure_ascii=False))
        return stage_packs_from_reconstruction(_args, summaries)
    rule_summary = summaries.get("rule-r11")
    if rule_summary is None:
        raise SystemExit("rule-r11 summary missing")
    rule_decisions = {row["event_id"]: {
        "decision": row.get("decision"),
        "preset_id": (summary_decision_preset(rule_summary, row.get("event_id"))),
        "reason_code": row.get("reason_code"),
        "source": row.get("decision_source")}
        for row in rule_summary["per_event"]}

    decision_points = {}
    visible_features = {}
    audit_rows = {}
    for index, event_id in enumerate(EVENTS, start=1):
        capture = captures[event_id]
        pack = capture.get("pack")
        if not pack:
            raise SystemExit("captured pack missing for {}".format(event_id))
        audit = pack_field_audit(pack)
        audit_rows[event_id] = audit
        visible = pack_visible_features(capture.get("decision_time_inputs"))
        visible["legal_actions"] = (
            ["KEEP", "TRAIN(recipe x4)"] if index <= len(LEGAL_TRAIN_EVENTS)
            else ["KEEP"])
        visible["train_mask_reason"] = (
            None if index <= len(LEGAL_TRAIN_EVENTS)
            else "NO_FUTURE_GATE_EVENT")
        visible["current_rule_action"] = rule_decisions[event_id]
        visible_features[event_id] = visible
        pack_path = OUT / "packs/decision_points" / "{}.json".format(event_id)
        decision_point = {
            "schema": "zxe-r12-decision-pack/1.0",
            "evidence_class": EVIDENCE_CLASS,
            "arm_id": "pack-capture-rule-replay",
            "event_id": event_id,
            "arrival_order": index,
            "unit_id": capture.get("decision_time_inputs", {}).get(
                "diagnosis_class_support") and None,
            "legal_actions": visible["legal_actions"],
            "current_rule_action": rule_decisions[event_id],
            "pack": pack,
            "pack_sha256": capture.get("pack_sha256"),
            "pack_token_estimate": pack.get("_token_estimate"),
            "decision_time_inputs": capture.get("decision_time_inputs"),
            "field_audit_summary": {
                "required_field_loss_rate": audit[
                    "required_field_loss_rate"],
                "unavailable_required_fields": audit[
                    "unavailable_required_fields"],
                "unavailable_classes": audit["unavailable_classes"],
                "drift_feature_coverage": audit["drift_feature_coverage"],
                "evidence_id_mapped_to_pack_payload": audit[
                    "evidence_id_mapped_to_pack_payload"],
            },
        }
        write_json(pack_path, decision_point)
        decision_points[event_id] = {
            "schema": "zxe-r12-decision-pack/1.0",
            "path": rel(pack_path),
            "sha256": sha256_file(pack_path),
            "pack_sha256": capture.get("pack_sha256"),
            "pack_token_estimate": pack.get("_token_estimate"),
            "current_rule_action": rule_decisions[event_id],
            "legal_actions": visible["legal_actions"],
        }
    index_payload = {
        "schema": PACK_INDEX_SCHEMA,
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "source_arm": "pack-capture-rule-replay",
        "source_arm_note": "replays the exact R11 rule path and captures the "
                           "real live_decision.build_evidence_pack output at "
                           "decision time; verified numerically identical to "
                           "the rule-r11 arm",
        "pack_builder": {
            "module": "src/zhixun_engine/adapters/llm/live_decision.py",
            "schema_emitted": "zxe-live-qwen-evidence/2.0",
            "constructor": "LiveQwenDecisionEngine(config=.., provider=NullProvider)",
            "network_used": False,
            "max_evidence_tokens": 900,
        },
        "decision_points": decision_points,
        "field_audit": audit_rows,
        "visible_features": visible_features,
    }
    write_json(OUT / "packs/index.json", index_payload)
    write_json(OUT / "packs/visible_features.json", {
        "schema": "zxe-r12-visible-features/1.0",
        "generated_at": utc_now(),
        "note": "fields visible at each decision point on the deployed rule "
                "path; only decision-time information, no future labels",
        "decision_points": visible_features})
    write_json(OUT / "packs/analysis.json", {
        "schema": "zxe-r12-pack-analysis/1.0",
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "summary": {
            "n_decision_points": len(EVENTS),
            "required_field_loss_rate_by_point": {
                event_id: audit_rows[event_id]["required_field_loss_rate"]
                for event_id in EVENTS},
            "mean_required_field_loss_rate": round(
                sum(audit_rows[event_id]["required_field_loss_rate"]
                    for event_id in EVENTS) / len(EVENTS), 6),
            "unavailable_required_fields_union": sorted({
                field for event_id in EVENTS
                for field in audit_rows[event_id]["unavailable_required_fields"]}),
            "drift_feature_coverage": {
                event_id: audit_rows[event_id]["drift_feature_coverage"]
                for event_id in EVENTS},
            "evidence_ids_total": sum(
                audit_rows[event_id]["evidence_id_count"]
                for event_id in EVENTS),
            "evidence_ids_mapped": sum(
                audit_rows[event_id]["evidence_id_mapped_to_pack_payload"]
                for event_id in EVENTS),
            "evidence_ids_with_required_metadata": 0,
        },
        "action_relevant_information_gaps": list(ACTION_RELEVANT_GAPS),
        "per_decision_point": audit_rows,
        "boundary": "this audit reads only decision-time visible information "
                    "produced by the harness; it never reads future labels",
    })
    print(json.dumps({"stage": "packs", "n_points": len(EVENTS),
                      "mean_loss_rate": index_payload and
                      read_json(OUT / "packs/analysis.json")["summary"][
                          "mean_required_field_loss_rate"],
                      "index": rel(OUT / "packs/index.json")},
                     ensure_ascii=False))
    return index_payload


def summary_decision_preset(summary, event_id):
    for row in summary["per_event"]:
        if row["event_id"] != event_id:
            continue
        candidate_id = row.get("candidate_id")
        # The preset of a decision is the preset of the candidate it trained.
        for candidate in (summary.get("candidates") or {}).values():
            if candidate.get("trained_after_event") == event_id:
                return candidate.get("preset_id")
        return None
    return None


# ---------------------------------------------------------------------------
# reuse of R9/R10/R11 paired results
# ---------------------------------------------------------------------------
def load_r9_pairs() -> dict:
    pairs = {}
    pattern = "pair-rul-dev-*-final.json"
    for path in sorted(R9_HARNESS.glob(pattern)):
        payload = read_json(path)
        branches = dict(payload.get("branches") or {})
        pairs[path.stem] = {
            "path": rel(path),
            "sha256": sha256_file(path),
            "initial": payload.get("initial"),
            "branches": {
                name: {
                    "gross": branch.get("gross"),
                    "cost": branch.get("cost"),
                    "activated": branch.get("activated"),
                    "no_effect": branch.get("no_effect"),
                    "training_cpu_seconds": branch.get("training_cpu_seconds"),
                    "net": branch.get("net"),
                    "n_events_with_gain": sum(
                        1 for item in branch.get("events") or []
                        if item.get("gain")),
                }
                for name, branch in branches.items()},
        }
    comparison_path = R9_HARNESS / "comparison-final.json"
    comparison = read_json(comparison_path) if comparison_path.is_file() else {}
    return {
        "source": "outputs/experiments/d5r9/harness/",
        "task_key": "B",
        "n_pairs_reported_by_comparison": len(comparison.get("pairs") or []),
        "comparison_path": rel(comparison_path),
        "comparison_sha256": (sha256_file(comparison_path)
                              if comparison_path.is_file() else None),
        "pairs": pairs,
        "reused": True,
        "reused_note": "R9 engine TRAIN/WAIT pairs from the same decision state "
                       "are cited, not re-run; R12 protocol §3 designates them "
                       "as the engine validation line. The local artifact set "
                       "contains six pair-rul-dev-*-final.json files while the "
                       "protocol registers seven paired states, so the count "
                       "mismatch stays visible instead of being papered over. "
                       "Local interpretation only (same state, different "
                       "action).",
    }


def load_r11_engine_reuse() -> dict:
    path = R11 / "engine/result.json"
    if not path.is_file():
        return {"available": False, "path": rel(path)}
    payload = read_json(path)
    online = dict(((payload.get("B_mechanism") or {})
                   .get("online_real_stream_arm") or {}))
    candidates = {}
    for candidate_id, record in (online.get("candidates") or {}).items():
        record = dict(record or {})
        candidates[candidate_id] = {
            "status": record.get("status"),
            "gate_decision": record.get("gate_decision"),
            "effective_event_id": record.get("effective_event_id"),
            "trained_after_event": record.get("trained_after_event"),
            "fit_events": (record.get("fit_summary") or {}).get(
                "fit_event_ids"),
            "fit_cpu_seconds": (record.get("fit_summary") or {}).get(
                "fit_cpu_seconds"),
        }
    return {
        "available": True,
        "path": rel(path),
        "sha256": sha256_file(path),
        "run_dir": online.get("run_dir"),
        "config_sha256": online.get("config_sha256"),
        "run_status": online.get("run_status"),
        "real_gate_conclusion": online.get("real_gate_conclusion"),
        "candidates": candidates,
        "promotion": online.get("promotion"),
        "rollback": online.get("rollback"),
        "resources": online.get("resources"),
        "reused": True,
        "reused_note": "R11 engine real-stream arm is cited, not re-run; it is "
                       "the existing engine-side action evidence (two real "
                       "gate PASS, one promotion, one monitoring rollback) and "
                       "is used only as local interpretation for the engine "
                       "validation line",
    }


def load_r11_reuse() -> dict:
    s1 = read_json(S1_RESULT_PATH)
    s2 = {label: (read_json(run / "result.json")
                  if (run / "result.json").is_file() else None)
          for label, run in S2_RUNS.items()}
    return {
        "source": "outputs/experiments/d5r11/gas-frontier/",
        "reused": True,
        "S1": {
            "path": rel(S1_RESULT_PATH), "sha256": sha256_file(S1_RESULT_PATH),
            "config_sha256": s1.get("config_sha256"),
            "E2_mean_macro_f1": (s1.get("aggregation") or {}).get(
                "E2_mean_macro_f1"),
            "E0_mean_macro_f1": (s1.get("aggregation") or {}).get(
                "E0_mean_macro_f1"),
            "worst_batch_E2": (s1.get("aggregation") or {}).get(
                "worst_batch_E2"),
            "per_event": [{"event_id": row.get("event_id"),
                           "E2": row.get("E2_primary"),
                           "E0": row.get("E0_primary")}
                          for row in s1.get("per_event") or []],
            "candidates": {
                candidate_id: {
                    "preset_id": (record.get("preset") or {}).get("preset_id"),
                    "sha256": record.get("sha256"),
                    "trained_after_event": record.get("trained_after_event"),
                    "gate_decision": record.get("gate_decision"),
                    "gate_reason_code": ((record.get("gate_verdict") or {})
                                         .get("reason_code")),
                    "status": record.get("status"),
                    "effective_event_id": record.get("effective_event_id"),
                }
                for candidate_id, record in (s1.get("candidates") or {})
                .items()},
            "promotions": s1.get("promotions"),
            "reuse_note": "the R11 S1 official-parent chain is the same config "
                          "as rule-r11; its candidate gate records cand-A-2-2 / "
                          "cand-A-4-3 are cited instead of being reinterpreted",
        },
        "S2": {
            label: (None if payload is None else {
                "path": rel(S2_RUNS[label] / "result.json"),
                "sha256": sha256_file(S2_RUNS[label] / "result.json"),
                "E2_mean_macro_f1": (payload.get("aggregation") or {}).get(
                    "E2_mean_macro_f1"),
                "worst_batch_E2": (payload.get("aggregation") or {}).get(
                    "worst_batch_E2"),
            })
            for label, payload in s2.items()},
        "data_timing_pair": {
            "value": "S2-k2 minus S1 equal-weight Macro-F1",
            "delta": (None if s2.get("S2-k2") is None else
                      (s2["S2-k2"].get("aggregation") or {}).get(
                          "E2_mean_macro_f1")
                      - (s1.get("aggregation") or {}).get("E2_mean_macro_f1")),
            "interpretation": "data-timing sensitivity, not an action pair; "
                              "only used as a local reference for the overlap "
                              "tail of the same stream",
        },
    }


def scan_historical_candidate_outcomes() -> dict:
    """Cross-run candidate-outcome record from past-round gas runs (rounds < 12).

    Additive evidence supplement requested by the harness-qwen consumer: a
    real, machine-readable history of what each registered recipe actually did
    when it was tried in earlier rounds (gate PASS/REJECT, delta, effective
    event, scored coverage, dependency structure).  It only reads historical
    ``result.json`` files; no run is executed and no current-round result is
    used as input.
    """
    targets = set(PRESETS)
    experiment_root = ROOT / "outputs/experiments"
    paths = [path for path in experiment_root.glob("*/**/result.json")
             if "d5r12" not in path.parts]
    records = []
    source_runs = []
    skipped = {"not_task_a": 0, "not_gas_units": 0, "no_registered_recipe": 0,
               "unreadable": 0}
    for path in sorted(paths):
        try:
            data = read_json(path)
        except Exception:  # noqa: BLE001
            skipped["unreadable"] += 1
            continue
        if not isinstance(data, dict):
            skipped["unreadable"] += 1
            continue
        if str(data.get("task_key")) != "A":
            skipped["not_task_a"] += 1
            continue
        per_event = list(data.get("per_event") or [])
        units = {str(row.get("unit_id")) for row in per_event
                 if row.get("unit_id")}
        if not units or not all(unit.startswith("gas.") for unit in units):
            skipped["not_gas_units"] += 1
            continue
        candidates = data.get("candidates") or {}
        hits = {cid: record for cid, record in candidates.items()
                if isinstance(record, dict)
                and (record.get("preset") or {}).get("preset_id") in targets}
        if not hits:
            skipped["no_registered_recipe"] += 1
            continue
        source_result_sha = sha256_file(path)
        rel_path = rel(path)
        parts = rel_path.split("/")
        source_round = parts[2] if len(parts) > 2 else "unknown"
        rollbacks = list(data.get("rollbacks") or [])
        rollback_ids = {str(item.get("candidate_id"))
                        for item in rollbacks if isinstance(item, dict)}
        per_event_rows = [{
            "event_id": row.get("event_id"),
            "arrival_order": row.get("arrival_order"),
            "E2_model_sha256": row.get("E2_model_sha256"),
            "E2_primary": row.get("E2_primary"),
            "E0_primary": row.get("E0_primary")} for row in per_event]
        source_runs.append({
            "source_path": rel_path,
            "source_result_sha256": source_result_sha,
            "source_round": source_round,
            "config_sha256": data.get("config_sha256"),
            "initial_arm_sha256": data.get("initial_arm_sha256"),
            "status": data.get("status"),
            "evidence_class": data.get("evidence_class"),
            "n_events": data.get("n_events"),
            "n_candidate_records_with_registered_recipe": len(hits),
        })
        for candidate_id, record in sorted(hits.items()):
            record = dict(record)
            preset = dict(record.get("preset") or {})
            gate = dict(record.get("gate_verdict") or {})
            detail = dict(gate.get("detail") or {})
            gate_decision = record.get("gate_decision") or gate.get("decision")
            gate_reason = gate.get("reason_code")
            if not detail:
                # older result schemas keep the gate evidence only in
                # <run>/gates/<candidate_id>.json; fill the delta from there.
                gate_path = (path.parent / "gates"
                             / "{}.json".format(candidate_id))
                if gate_path.is_file():
                    gate_file = read_json(gate_path)
                    candidate_metrics = dict(
                        gate_file.get("candidate_metrics") or {})
                    incumbent_metrics = dict(
                        gate_file.get("incumbent_metrics") or {})
                    verdict_file = dict(gate_file.get("verdict") or {})
                    file_detail = dict(verdict_file.get("detail") or {})
                    if not file_detail:
                        macro = candidate_metrics.get("macro_f1_fixed6")
                        incumbent = incumbent_metrics.get("macro_f1_fixed6")
                        if macro is not None and incumbent is not None:
                            file_detail["delta_macro_f1"] = (
                                float(macro) - float(incumbent))
                        c4 = (candidate_metrics.get("classes") or {}).get("4") or {}
                        i4 = (incumbent_metrics.get("classes") or {}).get("4") or {}
                        if c4.get("recall") is not None and i4.get("recall") is not None:
                            file_detail["delta_recall_class4"] = (
                                float(c4["recall"]) - float(i4["recall"]))
                    detail = file_detail
                    gate_decision = gate_decision or verdict_file.get(
                        "decision")
                    gate_reason = gate_reason or verdict_file.get(
                        "reason_code")
            condition_actuals = {}
            failed_conditions = list(detail.get("failed") or [])
            for item in detail.get("conditions") or []:
                if not isinstance(item, dict):
                    continue
                condition_actuals[item.get("id")] = item.get("actual")
                if (item.get("satisfied") is False
                        and item.get("id") not in failed_conditions):
                    failed_conditions.append(item.get("id"))
            delta_macro = detail.get("delta_macro_f1")
            if delta_macro is None:
                delta_macro = condition_actuals.get("delta_macro_f1")
            delta_recall4 = detail.get("delta_recall_class4")
            if delta_recall4 is None:
                delta_recall4 = condition_actuals.get("delta_recall_class4")
            fit = dict(record.get("fit_summary") or {})
            digests = dict(record.get("digests") or {})
            meta = dict(record.get("meta") or {})
            effective_event = record.get("effective_event_id")
            candidate_sha = record.get("sha256")
            served_events = [row["event_id"] for row in per_event_rows
                             if candidate_sha is not None
                             and row.get("E2_model_sha256") == candidate_sha]
            missing = []
            if record.get("trained_after_event") is None:
                missing.append("trained_after_event")
            if candidate_sha is None:
                missing.append("candidate sha256")
            missing.append("per-candidate training CPU not recorded by the "
                           "historical harness")
            records.append({
                "schema": "zxe-cross-run-candidate-record/1.0",
                "evidence_id": "xrun-{}-{}-{}".format(
                    (data.get("config_sha256") or source_result_sha)[:12],
                    candidate_id, (candidate_sha or "")[:8]),
                "source_round": source_round,
                "source_path": rel_path,
                "source_result_sha256": source_result_sha,
                "task_key": data.get("task_key"),
                "config_sha256": data.get("config_sha256"),
                "initial_arm_sha256": data.get("initial_arm_sha256"),
                "candidate_id": candidate_id,
                "preset_id": preset.get("preset_id"),
                "parent_artifact_sha256": digests.get("parent_sha256")
                or meta.get("parent_sha256"),
                "candidate_artifact_sha256": candidate_sha,
                "trained_after_event": record.get("trained_after_event"),
                "gate_target_event_id": record.get("gate_target_event_id"),
                "gate_decision": gate_decision,
                "gate_reason_code": gate_reason,
                "gate_delta_macro_f1": delta_macro,
                "gate_delta_recall_class4": delta_recall4,
                "gate_failed_conditions": failed_conditions,
                "normalised_gain": delta_macro,
                "main_risk": ("|".join(str(item) for item in failed_conditions)
                              if failed_conditions else "none_observed"),
                "effective_event_id": effective_event,
                "status": record.get("status"),
                "rolled_back": candidate_id in rollback_ids,
                "steps": record.get("steps"),
                "n_fit_samples": fit.get("n_fit_samples"),
                "fit_event_ids": fit.get("fit_event_ids"),
                "steps_before": fit.get("steps_before"),
                "steps_after": fit.get("steps_after"),
                "scored_coverage_events": served_events,
                "scored_coverage_count": len(served_events),
                "cpu_seconds": None,
                "known": bool(record.get("trained_after_event") is not None
                              and candidate_sha is not None),
                "missing_conditions": missing,
                "applicability_domain": {
                    "stream": "gas-mlp-dev-01..06 (A_SIMULATED dev replay)",
                    "evidence_class": data.get("evidence_class"),
                    "config_sha256": data.get("config_sha256"),
                    "initial_artifact_sha256": data.get("initial_arm_sha256"),
                    "source_round": source_round,
                },
            })

    # dependency structure: same config sha + same candidate artifact means the
    # historical run is a deterministic replay, i.e. DUPLICATE, not INDEPENDENT.
    groups = {}
    for record in records:
        key = (record["config_sha256"], record["candidate_id"],
               record["candidate_artifact_sha256"])
        groups.setdefault(key, []).append(record)
    for key, group in groups.items():
        group = sorted(group, key=lambda item: item["source_path"])
        canonical = group[0]["evidence_id"]
        for index, record in enumerate(group):
            record["independence"] = ("INDEPENDENT" if len(group) == 1
                                      else ("DUPLICATE" if index > 0
                                            else "DUPLICATE_CANONICAL"))
            record["independence_basis"] = (
                "unique (config_sha256, candidate_id, candidate artifact)"
                if len(group) == 1 else
                "same config sha256 + same candidate artifact: deterministic "
                "rerun of one protocol, not an independent measurement")
            record["duplicate_of"] = None if index == 0 else canonical
            record["replication_count"] = len(group)

    aggregates = {}
    for preset in PRESETS:
        subset = [record for record in records
                  if record["preset_id"] == preset]
        canonical = [record for record in subset
                     if record["independence"] != "DUPLICATE"]
        bootstrap = [record for record in canonical
                     if record["trained_after_event"] == EVENTS[0]]
        later = [record for record in canonical
                 if record["trained_after_event"] != EVENTS[0]]
        deltas = [record["gate_delta_macro_f1"] for record in canonical
                  if record["gate_delta_macro_f1"] is not None]
        aggregates[preset] = {
            "n_raw_records": len(subset),
            "n_canonical_records": len(canonical),
            "n_source_configs": len({record["config_sha256"]
                                     for record in canonical}),
            "n_source_rounds": len({record["source_round"]
                                    for record in canonical}),
            "gate_decision_counts_canonical": {
                decision: sum(1 for record in canonical
                              if record["gate_decision"] == decision)
                for decision in sorted({record["gate_decision"]
                                        for record in canonical})},
            "bootstrap_slot": {"n": len(bootstrap),
                               "gate_pass": sum(1 for record in bootstrap
                                                if record["gate_decision"]
                                                == "PASS"),
                               "trained_after_event": EVENTS[0]},
            "later_slot": {"n": len(later),
                           "gate_pass": sum(1 for record in later
                                            if record["gate_decision"]
                                            == "PASS")},
            "mean_gate_delta_macro_f1_where_measured": (
                round(sum(deltas) / len(deltas), 6) if deltas else None),
            "scored_coverage_events_total": sum(
                record["scored_coverage_count"] for record in canonical),
            "recipes_known": bool(canonical),
            "note": "historical frequency only; a recipe-level expected "
                    "outcome, not an action recommendation",
        }

    return {
        "schema": "zxe-r12-cross-run-candidate-outcomes/1.0",
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "purpose": "past-round candidate-outcome history for the registered "
                   "gas recipes, consumable by the WP2 research_evidence "
                   "applicability checker (one record per real historical "
                   "candidate, with dependency structure)",
        "requested_by": "harness-qwen (WP2) after binding the WP1 evidence "
                        "packs; additive file, existing bound artifacts "
                        "(result.json / counterfactuals.json / decision_points "
                        "packs) are NOT modified",
        "isolation": {
            "source_rounds": sorted({record["source_round"]
                                     for record in records}),
            "excluded": ["outputs/experiments/d5r12/** (this round's own runs)"],
            "no_new_runs": True,
            "no_network": True,
            "overlap_note": "every source run replays the same A_SIMULATED gas "
                            "dev-01..06 stream, so these are past-round "
                            "outcomes (rounds 4-11) that are history for round "
                            "12, not independent evaluation data; they must "
                            "never be used to alter the already-measured R12 "
                            "arms or to select actions for them",
            "decision_time_visibility": "usable only as historical candidate "
                                        "evidence in the WP2 applicability "
                                        "judgement; not as a policy input to "
                                        "any R12 arm",
        },
        "coverage": {
            "n_raw_records": len(records),
            "n_source_runs": len(source_runs),
            "recipes_with_history": [preset for preset in PRESETS
                                     if aggregates[preset]["recipes_known"]],
            "recipes_without_history": [
                preset for preset in PRESETS
                if not aggregates[preset]["recipes_known"]],
            "skipped_result_files": skipped,
        },
        "field_provenance": {
            "gate_*": "from the historical candidate gate_verdict detail",
            "normalised_gain": "gate detail delta_macro_f1 (task-normalised "
                               "E2-E0 delta at the gate event)",
            "scored_coverage_events": "events whose sealed E2 model sha256 "
                                      "equals the candidate artifact sha256",
            "cpu_seconds": "not recorded per candidate in historical harness "
                           "outputs -> explicit null + missing_conditions",
        },
        "records": sorted(records, key=lambda item: (item["preset_id"],
                                                    item["source_round"],
                                                    item["source_path"],
                                                    item["candidate_id"])),
        "aggregates": aggregates,
        "source_runs": source_runs,
    }


def stage_crossrun(_args) -> dict:
    """Write the additive cross-run candidate-outcome supplement."""
    doc = scan_historical_candidate_outcomes()
    path = write_json(OUT / "packs/cross_run_candidate_outcomes.json", doc)
    print(json.dumps({
        "stage": "crossrun",
        "path": rel(path),
        "sha256": sha256_file(path),
        "n_raw_records": doc["coverage"]["n_raw_records"],
        "n_source_runs": doc["coverage"]["n_source_runs"],
        "recipes_with_history": doc["coverage"]["recipes_with_history"],
        "recipes_without_history": doc["coverage"]["recipes_without_history"],
        "aggregates": {preset: {
            "n_canonical": value["n_canonical_records"],
            "bootstrap_pass": "{}/{}".format(
                value["bootstrap_slot"]["gate_pass"],
                value["bootstrap_slot"]["n"]),
            "later_pass": "{}/{}".format(
                value["later_slot"]["gate_pass"],
                value["later_slot"]["n"])}
            for preset, value in doc["aggregates"].items()},
    }, ensure_ascii=False))
    return doc


# ---------------------------------------------------------------------------
# pack reconstruction: the frozen builder raises EVIDENCE_PACK_OVERSIZE at its
# default 900-token budget on every real gas decision point.  Decision-time
# inputs are rebuilt from the persisted run (diagnosis files are the exact
# decision-time artifacts, score rows are append-only), verified against the
# live capture that the engine stored while failing, and the builder is then
# exercised again with explicit, recorded token-budget overrides.
# ---------------------------------------------------------------------------
def event_order_map(state) -> dict:
    orders = {}
    for item in state.get("events") or []:
        orders[str(item.get("event_id"))] = int(item.get("arrival_order"))
    for row in state.get("score_rows") or []:
        orders.setdefault(str(row.get("event_id")),
                          int(row.get("arrival_order")))
    return orders


def reconstruct_decision_inputs(run_dir, config) -> dict:
    state = read_json(Path(run_dir) / "state/state.json")
    orders = event_order_map(state)
    score_rows = list(state.get("score_rows") or [])
    candidates = dict(state.get("candidates") or {})
    promotions = list(state.get("promotions") or [])
    rollbacks = list(state.get("rollbacks") or [])
    limits = dict((state.get("budget") or {}).get("limits") or {})
    inputs = {}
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


def load_decision_inputs(run_dir, config) -> dict:
    inputs = reconstruct_decision_inputs(run_dir, config)
    for event_id, payload in inputs.items():
        path = Path(run_dir) / "diagnosis" / "{}.json".format(event_id)
        if not path.is_file():
            raise SystemExit("diagnosis missing: {}".format(path))
        payload["diagnosis"] = read_json(path)
    return inputs


def verify_reconstruction(run_dir, inputs) -> dict:
    capture_dir = Path(run_dir) / "packs"
    checks = {}
    for event_id in EVENTS:
        captured_path = capture_dir / "{}.json".format(event_id)
        if not captured_path.is_file():
            checks[event_id] = {"captured": False}
            continue
        captured = (read_json(captured_path).get("decision_time_inputs")
                    or {})
        payload = inputs[event_id]
        e2_display = dict((((payload["row"].get("scores") or {}).get("E2")
                            or {}).get("display")) or {})
        row_check = {
            "history_slim_equal": (captured.get("history_slim")
                                   == slim_history(payload["history"])),
            "candidate_context_slim_equal": (
                captured.get("candidate_context_slim")
                == slim_candidate_context(payload["candidate_context"])),
            "live_budget_equal": (captured.get("live_budget")
                                  == payload["live_budget"]),
            "n_samples_equal": (captured.get("n_samples")
                                == payload["row"].get("n_samples")),
            "E2_display_equal": (captured.get("E2_display") == e2_display),
            "diagnosis_evidence_ids_equal": (
                captured.get("diagnosis_evidence_ids")
                == [str(item) for item in
                    (payload["diagnosis"].get("evidence_ids") or [])]),
        }
        row_check["captured"] = True
        row_check["all_equal"] = all(value for key, value in row_check.items()
                                     if key not in ("captured", "all_equal"))
        checks[event_id] = row_check
    return checks


class GuardTestProvider:
    """Provider stub for the guard-path test only; never performs I/O."""

    usage = None

    def __init__(self) -> None:
        self.calls = 0

    def readiness(self, **kwargs):
        return {"ready": True, "detail": "GUARD_PATH_TEST_LOCAL_ONLY"}

    def complete(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("GUARD_PATH_TEST_NO_NETWORK")


def qwen_pack_probe(config, inputs) -> dict:
    """Exercise the real LiveQwenDecisionEngine path on real decision points.

    No network is possible: the frozen config blocks first
    (EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED); the authorized variant reaches the
    evidence-pack builder and is blocked by EVIDENCE_PACK_OVERSIZE before any
    provider call.  The provider stub counts calls and must stay at 0.
    """
    from zhixun_engine.harness.live_stream import StreamEvent
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    probes = {}
    authorized_calls = 0
    for event_id in EVENTS:
        payload = inputs[event_id]
        event = StreamEvent(event_id=event_id, unit_id="", arrival_order=int(
            payload["arrival_order"]), role="dev_stream", meta={})
        common = {
            "task_key": "A", "event": event,
            "diagnosis": payload["diagnosis"], "row": payload["row"],
            "menu": dict(config.get("decision") or {}),
            "history": payload["history"],
            "live_budget": payload["live_budget"],
            "candidate_context": payload["candidate_context"],
            "source_identity": {"kind": "gas_two_phase", "synthetic": False,
                                "origin": "runtime"},
        }
        frozen = LiveQwenDecisionEngine(config=config, provider=NullProvider(),
                                        run_dir=None)
        try:
            proposal = frozen.propose(**common)
            frozen_record = {"returned": True,
                             "status": proposal.get("status"),
                             "reason_code": proposal.get("reason_code"),
                             "decision": proposal.get("decision")}
        except Exception as error:  # noqa: BLE001
            frozen_record = {"returned": False,
                             "error": "{}: {}".format(
                                 type(error).__name__, error)}
        test_config = json.loads(json.dumps(config))
        test_config.setdefault("budget", {})
        test_config["budget"]["max_qwen_calls"] = 24
        test_config["budget"]["max_qwen_tokens"] = 24000
        provider = GuardTestProvider()
        authorized = LiveQwenDecisionEngine(
            config=test_config, provider=provider, run_dir=None,
            live_enabled=True, real_evidence_authorized=True)
        try:
            proposal = authorized.propose(**common)
            authorized_record = {
                "returned": True, "status": proposal.get("status"),
                "reason_code": proposal.get("reason_code"),
                "decision": proposal.get("decision"),
                "provider_calls": provider.calls,
                "guard_blocks": [item.get("reason_code")
                                 for item in authorized.guard_blocks]}
        except Exception as error:  # noqa: BLE001
            authorized_record = {"returned": False,
                                 "error": "{}: {}".format(
                                     type(error).__name__, error),
                                 "provider_calls": provider.calls}
        authorized_calls += provider.calls
        probes[event_id] = {
            "frozen_config_path": frozen_record,
            "authorized_variant_path": authorized_record,
            "network_used": False,
        }
    return {"probes": probes, "authorized_provider_calls": authorized_calls,
            "network_used": False,
            "note": "guard-path probe only; the authorized variant changes "
                    "budget.max_qwen_calls/max_qwen_tokens and the two guard "
                    "override flags, it is not a Qwen arm and never calls a "
                    "provider"}


def build_audit_pack(config, inputs, event_id,
                     budgets=(None, 1100, 1200, 1300, 1400, 1600, 1800, 2048,
                              4096)) -> dict:
    from zhixun_engine.harness.live_stream import StreamEvent
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    payload = inputs[event_id]
    event = StreamEvent(event_id=event_id, unit_id="", arrival_order=int(
        payload["arrival_order"]), role="dev_stream", meta={})
    attempts = []
    minimal_budget = None
    full_pack = None
    full_budget = None
    for budget in budgets:
        engine = LiveQwenDecisionEngine(config=config, provider=NullProvider(),
                                        run_dir=None,
                                        max_evidence_tokens=budget)
        label = 900 if budget is None else int(budget)
        try:
            pack = engine.build_evidence_pack(
                task_key="A", event=event, diagnosis=payload["diagnosis"],
                row=payload["row"], menu=dict(config.get("decision") or {}),
                history=payload["history"], live_budget=payload["live_budget"],
                candidate_context=payload["candidate_context"])
            attempts.append({"max_evidence_tokens": label, "ok": True,
                             "token_estimate": pack.get("_token_estimate")})
            if minimal_budget is None:
                minimal_budget = label
            # The first successful budget may still have triggered the builder's
            # compression levels (event_history/diagnosis/top_confusions are
            # dropped there).  Keep looking for a budget that yields the
            # uncompressed pack: it carries every field the audit must see.
            has_event_history = bool(pack.get("event_history"))
            has_top_confusions = bool(
                ((pack.get("performance") or {}).get("misclassification")
                 or {}).get("top_confusions"))
            if has_event_history and has_top_confusions:
                full_pack = pack
                full_budget = label
                break
            if full_pack is None:
                full_pack = pack
                full_budget = label
        except ValueError as error:
            attempts.append({"max_evidence_tokens": label, "ok": False,
                             "error": str(error)})
    return {
        "pack": full_pack,
        "attempts": attempts,
        "minimal_successful_budget": minimal_budget,
        "full_pack_budget": full_budget,
        "full_pack_token_estimate": (full_pack or {}).get("_token_estimate"),
        "pack_is_compressed": not bool((full_pack or {}).get("event_history")),
        "network_used": False,
    }


def stage_packs_from_reconstruction(_args, summaries) -> dict:
    manifest = load_manifest()
    rule_config = read_json(ROOT / manifest["configs"]["rule-r11"]["path"])
    replay_summary = summaries.get("pack-capture-rule-replay")
    if replay_summary is None:
        raise SystemExit("pack-capture-rule-replay arm missing")
    run_dir = ROOT / replay_summary["run_dir"]
    inputs = load_decision_inputs(run_dir, rule_config)
    rule_summary = summaries.get("rule-r11")
    if rule_summary is None:
        raise SystemExit("rule-r11 summary missing")
    probe = qwen_pack_probe(rule_config, inputs)
    # The rule path itself could not capture packs live (the frozen builder
    # failed); the reconstruction method is verified on the zero-candidate
    # keep-prefix arm, which records the same decision-time inputs live.
    method_verification = {"available": False}
    verify_summary = summaries.get("pack-capture-keep-audit")
    if verify_summary is not None:
        verify_dir = ROOT / verify_summary["run_dir"]
        verify_inputs = load_decision_inputs(verify_dir, rule_config)
        per_point = verify_reconstruction(verify_dir, verify_inputs)
        captured_path = verify_dir / "packs" / "{}.json".format(EVENTS[0])
        live_capture = {}
        if captured_path.is_file():
            live_capture = (read_json(captured_path).get(
                "decision_time_inputs") or {})
        payload01 = inputs[EVENTS[0]]
        dev01_check = {
            "history_slim_equal": (live_capture.get("history_slim")
                                   == slim_history(payload01["history"])),
            "candidate_context_slim_equal": (
                live_capture.get("candidate_context_slim")
                == slim_candidate_context(payload01["candidate_context"])),
            "live_budget_equal": (live_capture.get("live_budget")
                                  == payload01["live_budget"]),
            "n_samples_equal": (live_capture.get("n_samples")
                                == payload01["row"].get("n_samples")),
            "diagnosis_evidence_ids_equal": (
                live_capture.get("diagnosis_evidence_ids")
                == [str(item) for item in
                    (payload01["diagnosis"].get("evidence_ids") or [])]),
        }
        dev01_check["all_equal"] = all(dev01_check.values())
        method_verification = {
            "available": True,
            "source_run": verify_summary["run_dir"],
            "purpose": "zero-candidate keep-prefix arm captures the real "
                       "decision-time inputs live; the same reconstruction "
                       "logic is applied to its persisted state and compared "
                       "field by field",
            "all_points_verified": all(item.get("all_equal")
                                       for item in per_point.values()),
            "per_point": per_point,
            "rule_path_dev01_vs_live_capture": dev01_check,
            "rule_path_dev01_note": "at dev-01 the rule path and the keep path "
                                    "are the same state (no prior action), so "
                                    "this check directly verifies the rule-path "
                                    "dev-01 reconstruction",
        }

    decision_points = {}
    visible_features = {}
    audit_rows = {}
    minimal_budgets = {}
    for index, event_id in enumerate(EVENTS, start=1):
        audit_attempt = build_audit_pack(rule_config, inputs, event_id)
        pack = audit_attempt["pack"]
        if pack is None:
            raise SystemExit("audit pack failed for {}: {}".format(
                event_id, audit_attempt["attempts"]))
        audit = pack_field_audit(pack)
        audit_rows[event_id] = audit
        minimal_budgets[event_id] = audit_attempt["minimal_successful_budget"]
        visible = pack_visible_features({
            "visible_fields": context_fields(inputs[event_id]["row"],
                                             inputs[event_id]["diagnosis"]),
            "arrival_order": inputs[event_id]["arrival_order"],
            "n_samples": inputs[event_id]["row"].get("n_samples"),
            "judgeable": inputs[event_id]["row"].get("judgeable"),
            "history_len": len(inputs[event_id]["history"]),
            "live_budget": inputs[event_id]["live_budget"],
            "candidate_context_slim": slim_candidate_context(
                inputs[event_id]["candidate_context"]),
        })
        visible["legal_actions"] = (
            ["KEEP", "TRAIN(recipe x4)"] if index <= len(LEGAL_TRAIN_EVENTS)
            else ["KEEP"])
        visible["train_mask_reason"] = (
            None if index <= len(LEGAL_TRAIN_EVENTS)
            else "NO_FUTURE_GATE_EVENT")
        visible["current_rule_action"] = {
            "decision": next(row["decision"] for row in rule_summary["per_event"]
                             if row["event_id"] == event_id),
            "preset_id": summary_decision_preset(rule_summary, event_id),
            "reason_code": next(row["reason_code"]
                                for row in rule_summary["per_event"]
                                if row["event_id"] == event_id),
        }
        visible_features[event_id] = visible
        pack_path = OUT / "packs/decision_points" / "{}.json".format(event_id)
        decision_point = {
            "schema": "zxe-r12-decision-pack/1.0",
            "evidence_class": EVIDENCE_CLASS,
            "arm_id": "pack-capture-rule-replay",
            "event_id": event_id,
            "arrival_order": index,
            "legal_actions": visible["legal_actions"],
            "current_rule_action": visible["current_rule_action"],
            "pack": pack,
            "pack_sha256": digest_json(pack),
            "pack_token_estimate": pack.get("_token_estimate"),
            "frozen_pack_builder": {
                "max_evidence_tokens": 900,
                "status": "EVIDENCE_PACK_OVERSIZE",
                "attempts": audit_attempt["attempts"],
                "consequence": "in the real LiveQwenDecisionEngine.propose path "
                               "this exception becomes a guard block "
                               "EVIDENCE_PACK_OVERSIZE and the runner falls "
                               "back to the rule decision",
            },
            "audit_override": {
                "max_evidence_tokens": audit_attempt["full_pack_budget"],
                "minimal_successful_max_evidence_tokens": audit_attempt[
                    "minimal_successful_budget"],
                "full_pack_token_estimate": audit_attempt[
                    "full_pack_token_estimate"],
                "pack_is_compressed": audit_attempt["pack_is_compressed"],
                "note": "audit-only relaxation used to obtain the uncompressed "
                        "pack content; it is NOT the frozen 900-token pack and "
                        "must be registered as a config change before any "
                        "policy arm may consume it",
                "network_used": False,
            },
            "qwen_guard_path": probe["probes"][event_id],
            "reconstruction_verification": {
                "method_verified_on_live_run": method_verification.get(
                    "available"),
                "method_all_points_verified": method_verification.get(
                    "all_points_verified"),
                "rule_path_dev01_vs_live_capture": method_verification.get(
                    "rule_path_dev01_vs_live_capture"),
            },
            "decision_time_inputs": {
                "history_slim": slim_history(inputs[event_id]["history"]),
                "candidate_context_slim": slim_candidate_context(
                    inputs[event_id]["candidate_context"]),
                "live_budget": inputs[event_id]["live_budget"],
                "row_model_sha256": inputs[event_id]["row"].get(
                    "model_sha256"),
                "n_samples": inputs[event_id]["row"].get("n_samples"),
                "judgeable": inputs[event_id]["row"].get("judgeable"),
            },
            "field_audit_summary": {
                "required_field_loss_rate": audit[
                    "required_field_loss_rate"],
                "unavailable_required_fields": audit[
                    "unavailable_required_fields"],
                "unavailable_classes": audit["unavailable_classes"],
                "drift_feature_coverage": audit["drift_feature_coverage"],
                "evidence_id_mapped_to_pack_payload": audit[
                    "evidence_id_mapped_to_pack_payload"],
            },
        }
        write_json(pack_path, decision_point)
        decision_points[event_id] = {
            "schema": "zxe-r12-decision-pack/1.0",
            "path": rel(pack_path),
            "sha256": sha256_file(pack_path),
            "pack_sha256": digest_json(pack),
            "pack_token_estimate": pack.get("_token_estimate"),
            "frozen_pack_builder_status": "EVIDENCE_PACK_OVERSIZE",
            "audit_override_max_evidence_tokens": audit_attempt[
                "full_pack_budget"],
            "minimal_successful_max_evidence_tokens": audit_attempt[
                "minimal_successful_budget"],
            "current_rule_action": visible["current_rule_action"],
            "legal_actions": visible["legal_actions"],
        }

    # operational reachability of a real Qwen decision on these states
    frozen_blocked = {}
    authorized_blocked = {}
    for event_id, item in probe["probes"].items():
        frozen_code = item["frozen_config_path"].get("reason_code")
        frozen_blocked[frozen_code] = frozen_blocked.get(frozen_code, 0) + 1
        authorized_code = item["authorized_variant_path"].get("reason_code")
        authorized_blocked[authorized_code] = authorized_blocked.get(
            authorized_code, 0) + 1
    reachability = {
        "states_total": len(EVENTS),
        "states_where_frozen_config_qwen_can_act": sum(
            1 for item in probe["probes"].values()
            if item["frozen_config_path"].get("decision") in ("KEEP", "TRAIN")),
        "frozen_config_blocking_reason_codes": frozen_blocked,
        "states_where_authorized_qwen_can_act_with_frozen_pack_budget": sum(
            1 for item in probe["probes"].values()
            if item["authorized_variant_path"].get("decision")
            in ("KEEP", "TRAIN")),
        "authorized_path_blocking_reason_codes": authorized_blocked,
        "states_where_pack_build_succeeds_with_audit_budget": sum(
            1 for value in minimal_budgets.values() if value is not None),
        "authorized_provider_calls": probe["authorized_provider_calls"],
        "minimal_token_budget_by_point": minimal_budgets,
        "minimal_token_budget_max": max(
            value for value in minimal_budgets.values() if value is not None),
        "guard_chain_frozen_config": [
            "EVIDENCE_CLASS_SOURCE_MISMATCH (passes: A_SIMULATED == real source)",
            "EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED (blocks: real evidence "
            "externalization not authorized)",
            "LIVE_CALLS_DISABLED (blocks: no live-call switch)",
            "PROVIDER_NOT_CONFIGURED (blocks: no provider)",
            "BUDGET_EXHAUSTED (blocks: frozen budget.max_qwen_calls=0)",
            "EVIDENCE_PACK_OVERSIZE (blocks: 1177-1302 estimated tokens > 900)",
        ],
        "note": "this is the real propose() guard path, not a mock Qwen answer; "
                "no network and no provider call happened",
    }

    index_payload = {
        "schema": PACK_INDEX_SCHEMA,
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "source_arm": "pack-capture-rule-replay",
        "source_arm_note": "replays the exact R11 rule path; pack content is "
                           "reconstructed from the persisted decision-time "
                           "artifacts and verified against the live capture "
                           "stored while the frozen builder was failing",
        "pack_builder": {
            "module": "src/zhixun_engine/adapters/llm/live_decision.py",
            "schema_emitted": "zxe-live-qwen-evidence/2.0",
            "frozen_default_max_evidence_tokens": 900,
            "frozen_result_on_this_stream": "EVIDENCE_PACK_OVERSIZE at 6/6 "
                                            "decision points",
            "audit_override_note": "packs in this directory were built with the "
                                   "explicitly recorded audit token-budget "
                                   "override; see each decision point",
            "network_used": False,
        },
        "decision_points": decision_points,
        "field_audit": audit_rows,
        "visible_features": visible_features,
        "qwen_operational_reachability": reachability,
        "reconstruction_verification": {
            "source_run": replay_summary["run_dir"],
            "method_verification": method_verification,
            "method": "reconstructed history/row/diagnosis/candidate_context/"
                      "budget from the persisted run state; the method is "
                      "verified on the zero-candidate keep-prefix live capture "
                      "and directly at dev-01 for the rule path",
        },
    }
    write_json(OUT / "packs/index.json", index_payload)
    write_json(OUT / "packs/visible_features.json", {
        "schema": "zxe-r12-visible-features/1.0",
        "generated_at": utc_now(),
        "note": "fields visible at each decision point on the deployed rule "
                "path; only decision-time information, no future labels",
        "decision_points": visible_features})
    write_json(OUT / "packs/reconstruction_verification.json", {
        "schema": "zxe-r12-pack-reconstruction/1.0",
        "generated_at": utc_now(),
        "rule_path_source_run": replay_summary["run_dir"],
        "method_verification": method_verification,
        "dev01_direct_check": method_verification.get(
            "rule_path_dev01_vs_live_capture")})
    analysis_payload = {
        "schema": "zxe-r12-pack-analysis/1.0",
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "frozen_pack_builder": {
            "max_evidence_tokens_default": 900,
            "oversize_points": len(EVENTS),
            "token_estimate_of_compressed_pack_by_point": {
                event_id: next(
                    (item.get("error", "").split("估算 ")[-1].rstrip("）")
                     for item in (read_json(
                         OUT / "packs/decision_points"
                         / "{}.json".format(event_id)
                     ).get("frozen_pack_builder") or {}).get("attempts") or []
                     if not item.get("ok")), None)
                for event_id in EVENTS},
            "minimal_successful_max_evidence_tokens_by_point": minimal_budgets,
            "full_pack_token_estimate_by_point": {
                event_id: read_json(
                    OUT / "packs/decision_points"
                    / "{}.json".format(event_id)).get(
                        "audit_override", {}).get(
                            "full_pack_token_estimate")
                for event_id in EVENTS},
            "consequence": "0/6 real gas decision points can produce a frozen "
                           "900-token pack; the real Qwen engine turns the "
                           "ValueError into a guard block and falls back to the "
                           "rule decision",
        },
        "qwen_operational_reachability": reachability,
        "reconstruction_method_verification": method_verification,
        "summary": {
            "n_decision_points": len(EVENTS),
            "required_field_loss_rate_by_point": {
                event_id: audit_rows[event_id]["required_field_loss_rate"]
                for event_id in EVENTS},
            "mean_required_field_loss_rate": round(
                sum(audit_rows[event_id]["required_field_loss_rate"]
                    for event_id in EVENTS) / len(EVENTS), 6),
            "unavailable_required_fields_union": sorted({
                field for event_id in EVENTS
                for field in audit_rows[event_id][
                    "unavailable_required_fields"]}),
            "drift_feature_coverage": {
                event_id: audit_rows[event_id]["drift_feature_coverage"]
                for event_id in EVENTS},
            "evidence_ids_total": sum(
                audit_rows[event_id]["evidence_id_count"]
                for event_id in EVENTS),
            "evidence_ids_mapped": sum(
                audit_rows[event_id]["evidence_id_mapped_to_pack_payload"]
                for event_id in EVENTS),
            "evidence_ids_with_required_metadata": 0,
            "qwen_reachable_states_frozen_config": reachability[
                "states_where_frozen_config_qwen_can_act"],
            "qwen_reachable_states_authorized_frozen_pack": reachability[
                "states_where_authorized_qwen_can_act_with_frozen_pack_budget"],
            "states_where_pack_build_succeeds_with_audit_budget": reachability[
                "states_where_pack_build_succeeds_with_audit_budget"],
        },
        "action_relevant_information_gaps": list(ACTION_RELEVANT_GAPS),
        "per_decision_point": audit_rows,
        "boundary": "this audit reads only decision-time visible information "
                    "produced by the harness; it never reads future labels",
    }
    write_json(OUT / "packs/analysis.json", analysis_payload)
    print(json.dumps({
        "stage": "packs", "mode": "reconstruction",
        "n_points": len(EVENTS),
        "frozen_oversize_points": len(EVENTS),
        "min_token_budget_max": reachability["minimal_token_budget_max"],
        "qwen_reachable_frozen": reachability[
            "states_where_frozen_config_qwen_can_act"],
        "mean_loss_rate": analysis_payload["summary"][
            "mean_required_field_loss_rate"],
        "index": rel(OUT / "packs/index.json")}, ensure_ascii=False))
    return index_payload


# ---------------------------------------------------------------------------
# stage: summarize (counterfactuals + result + README)
# ---------------------------------------------------------------------------
def one_arm_outcome(summary) -> dict:
    per_event = summary["per_event"]
    return {
        "arm_id": summary["arm_id"],
        "family": summary["family"],
        "description": summary["description"],
        "status": summary["status"],
        "checks_pass": summary["checks_pass"],
        "E2_mean_macro_f1": summary["E2_mean_macro_f1"],
        "E0_mean_macro_f1": summary["E0_mean_macro_f1"],
        "worst_batch_E2": summary["worst_batch_E2"],
        "mean_delta_E2_minus_E0": (
            round(sum((row["E2_primary"] or 0) - (row["E0_primary"] or 0)
                      for row in per_event) / max(1, len(per_event)), 6)
            if per_event else None),
        "per_event": [{"event_id": row["event_id"],
                       "E2": row["E2_primary"], "E0": row["E0_primary"],
                       "decision": row["decision"],
                       "reason_code": row["reason_code"],
                       "E2_model_sha256": row["E2_model_sha256"]}
                      for row in per_event],
        "effective_timeline": summary["effective_timeline"],
        "candidates": summary["candidates"],
        "promotions": summary["promotions"],
        "rollbacks": summary["rollbacks"],
        "budget_used": (summary.get("budget") or {}).get("used"),
        "cpu_seconds": summary["resources"]["cpu_seconds"],
        "wall_seconds": summary["resources"]["wall_seconds"],
        "training_seconds": summary["resources"]["training_seconds"],
        "n_train_steps": summary["resources"]["n_train_steps"],
        "run_dir": summary["run_dir"],
        "config_kind": summary["config_kind"],
        "config_sha256": summary["config_sha256"],
    }


def compare_arm_pair(left_summary, right_summary, *, label) -> dict:
    left = {row["event_id"]: row for row in left_summary["per_event"]}
    right = {row["event_id"]: row for row in right_summary["per_event"]}
    per_event = []
    for event_id in EVENTS:
        a = left.get(event_id) or {}
        b = right.get(event_id) or {}
        per_event.append({
            "event_id": event_id,
            "E2_delta": ((None if a.get("E2_primary") is None
                          or b.get("E2_primary") is None
                          else round(b["E2_primary"] - a["E2_primary"], 9))),
            "E0_delta": ((None if a.get("E0_primary") is None
                          or b.get("E0_primary") is None
                          else round(b["E0_primary"] - a["E0_primary"], 9))),
            "decision_equal": a.get("decision") == b.get("decision"),
            "reason_code_equal": a.get("reason_code") == b.get("reason_code"),
            "E2_model_sha_equal": (a.get("E2_model_sha256")
                                   == b.get("E2_model_sha256")),
        })
    candidate_sha_equal = {}
    for candidate_id in (left_summary.get("candidates") or {}):
        if candidate_id in (right_summary.get("candidates") or {}):
            candidate_sha_equal[candidate_id] = (
                left_summary["candidates"][candidate_id].get("sha256")
                == right_summary["candidates"][candidate_id].get("sha256"))
    max_delta = max((abs(row["E2_delta"]) for row in per_event
                     if row["E2_delta"] is not None), default=0.0)
    return {
        "label": label,
        "left": left_summary["arm_id"],
        "right": right_summary["arm_id"],
        "left_config_sha256": left_summary["config_sha256"],
        "right_config_sha256": right_summary["config_sha256"],
        "E2_mean_delta": (
            None if left_summary.get("E2_mean_macro_f1") is None
            or right_summary.get("E2_mean_macro_f1") is None else
            round(right_summary["E2_mean_macro_f1"]
                  - left_summary["E2_mean_macro_f1"], 9)),
        "max_abs_per_event_E2_delta": round(max_delta, 9),
        "all_per_event_E2_equal": all(
            row["E2_delta"] == 0 for row in per_event
            if row["E2_delta"] is not None),
        "all_decisions_equal": all(row["decision_equal"] for row in per_event),
        "candidate_sha_equal": candidate_sha_equal,
        "all_common_candidate_sha_equal": all(candidate_sha_equal.values()),
        "per_event": per_event,
    }


def gate_delta(candidate) -> dict:
    detail = dict(candidate.get("gate_detail") or {})
    return {
        "delta_macro_f1": detail.get("delta_macro_f1"),
        "delta_recall_class4": detail.get("delta_recall_class4"),
        "failed": detail.get("failed"),
    }


def build_counterfactuals(summaries: dict) -> dict:
    arms = {arm_id: one_arm_outcome(summary)
            for arm_id, summary in sorted(summaries.items())}
    rule = summaries.get("rule-r11")
    keep = summaries.get("keep-only")
    if rule is None or keep is None:
        raise SystemExit("rule-r11 and keep-only arms are required")
    keep_outcome = arms["keep-only"]

    decision_points = {}
    for index, event_id in enumerate(EVENTS, start=1):
        legal = index <= len(LEGAL_TRAIN_EVENTS)
        rule_action = {
            "decision": next(row["decision"] for row in rule["per_event"]
                             if row["event_id"] == event_id),
            "preset_id": summary_decision_preset(rule, event_id),
            "reason_code": next(row["reason_code"] for row in rule["per_event"]
                                if row["event_id"] == event_id),
        }
        actions = {"KEEP": {
            "arm_id": "keep-only",
            "E2_mean_macro_f1": keep_outcome["E2_mean_macro_f1"],
            "worst_batch_E2": keep_outcome["worst_batch_E2"],
            "promotions": len(keep_outcome["promotions"]),
        }}
        if legal:
            for preset in PRESETS:
                if index == 1:
                    arm_id = "train-dev01-{}".format(PRESET_SHORT[preset])
                else:
                    arm_id = "train-{}-{}".format(EVENT_SHORT[event_id],
                                                  PRESET_SHORT[preset])
                if arm_id not in arms:
                    actions["TRAIN:{}".format(preset)] = {
                        "arm_id": arm_id, "available": False,
                        "reason": "arm not run (budget guard or filtered)"}
                    continue
                outcome = arms[arm_id]
                actions["TRAIN:{}".format(preset)] = {
                    "arm_id": arm_id,
                    "E2_mean_macro_f1": outcome["E2_mean_macro_f1"],
                    "worst_batch_E2": outcome["worst_batch_E2"],
                    "delta_vs_keep": (
                        None if outcome["E2_mean_macro_f1"] is None
                        else round(outcome["E2_mean_macro_f1"]
                                   - keep_outcome["E2_mean_macro_f1"], 9)),
                    "gate_decisions": [
                        {"candidate_id": candidate["candidate_id"],
                         "preset_id": candidate.get("preset_id"),
                         "gate_decision": candidate.get("gate_decision"),
                         "gate_reason_code": candidate.get("gate_reason_code"),
                         "effective_event_id": candidate.get(
                             "effective_event_id"),
                         "status": candidate.get("status"),
                         "gate_delta": gate_delta(candidate)}
                        for candidate in (outcome.get("candidates") or {}).values()],
                    "cpu_seconds": outcome["cpu_seconds"],
                    "n_train_steps": outcome["n_train_steps"],
                }
        available = {name: value for name, value in actions.items()
                     if value.get("E2_mean_macro_f1") is not None}
        best_action = max(available.items(),
                          key=lambda item: item[1]["E2_mean_macro_f1"])
        rule_action_outcome = None
        if rule_action["decision"] == "TRAIN":
            arm_id = "train-{}-{}".format(
                EVENT_SHORT[event_id],
                PRESET_SHORT.get(rule_action.get("preset_id"), "c46"))
            if arm_id in arms:
                rule_action_outcome = {
                    "arm_id": arm_id,
                    "E2_mean_macro_f1": arms[arm_id]["E2_mean_macro_f1"],
                    "delta_vs_keep": (
                        None if arms[arm_id]["E2_mean_macro_f1"] is None else
                        round(arms[arm_id]["E2_mean_macro_f1"]
                              - keep_outcome["E2_mean_macro_f1"], 9))}
        else:
            rule_action_outcome = {
                "arm_id": "keep-only",
                "E2_mean_macro_f1": keep_outcome["E2_mean_macro_f1"],
                "delta_vs_keep": 0.0}
        decision_points[event_id] = {
            "arrival_order": index,
            "legal_actions": (["KEEP"] + ["TRAIN:{}".format(preset)
                                          for preset in PRESETS]
                              if legal else ["KEEP"]),
            "train_masked_reason": (None if legal else "NO_FUTURE_GATE_EVENT"),
            "current_rule_action": rule_action,
            "current_rule_action_counterfactual": rule_action_outcome,
            "counterfactual_scope": (
                "single-point action against the KEEP prefix; KEEP outcome = "
                "keep-only arm"),
            "actions": actions,
            "post_hoc_best_action": {
                "action": best_action[0],
                "arm_id": best_action[1].get("arm_id"),
                "E2_mean_macro_f1": best_action[1].get("E2_mean_macro_f1"),
                "delta_vs_keep": (None if best_action[1].get(
                    "E2_mean_macro_f1") is None else
                    round(best_action[1]["E2_mean_macro_f1"]
                          - keep_outcome["E2_mean_macro_f1"], 9))},
            "post_hoc_best_is_rule_action": (
                (best_action[0] == "KEEP"
                 and rule_action["decision"] == "KEEP")
                or (rule_action["decision"] == "TRAIN"
                    and best_action[0] == "TRAIN:{}".format(
                        rule_action.get("preset_id")))),
        }

    rule_overrides = {}
    rule_e2 = rule.get("E2_mean_macro_f1")
    for arm_id in ("rule-keep-dev01", "rule-keep-dev02", "rule-keep-dev04",
                   "rule-train-dev03", "rule-preset-ls-dev02"):
        summary = summaries.get(arm_id)
        if summary is None:
            continue
        outcome = arms[arm_id]
        rule_overrides[arm_id] = {
            "description": summary["description"],
            "E2_mean_macro_f1": outcome["E2_mean_macro_f1"],
            "delta_vs_rule": (None if rule_e2 is None
                              or outcome["E2_mean_macro_f1"] is None else
                              round(outcome["E2_mean_macro_f1"] - rule_e2, 9)),
            "worst_batch_E2": outcome["worst_batch_E2"],
            "candidates": [
                {"candidate_id": candidate["candidate_id"],
                 "preset_id": candidate.get("preset_id"),
                 "trained_after_event": candidate.get("trained_after_event"),
                 "gate_decision": candidate.get("gate_decision"),
                 "gate_reason_code": candidate.get("gate_reason_code"),
                 "effective_event_id": candidate.get("effective_event_id"),
                 "status": candidate.get("status")}
                for candidate in (outcome.get("candidates") or {}).values()],
            "cpu_seconds": outcome["cpu_seconds"],
            "n_train_steps": outcome["n_train_steps"],
            "run_dir": outcome["run_dir"],
        }

    all_e2 = {arm_id: outcome["E2_mean_macro_f1"]
              for arm_id, outcome in arms.items()
              if outcome["E2_mean_macro_f1"] is not None}
    if not all_e2:
        raise SystemExit("no measured arm outcome")
    upper_arm = max(all_e2.items(), key=lambda item: item[1])
    sr1_arm = "rule-keep-dev04"
    sd1_arm = "train-dev01-c46"
    strong_rule = {
        "id": "SR1",
        "definition": "pre-registered deterministic strong rule using only "
                      "decision-time visible fields (analysis_plan.json)",
        "expected_action_sequence": ["TRAIN@dev-01", "TRAIN@dev-02",
                                     "KEEP@dev-03", "KEEP@dev-04",
                                     "KEEP@dev-05", "KEEP@dev-06"],
        "measurement_arm": sr1_arm,
        "measured_E2_mean_macro_f1": arms.get(sr1_arm, {}).get(
            "E2_mean_macro_f1"),
        "note": "SR1 drops the dev-04 scheduled training because the visible "
                "evidence no longer indicates a weak model; the arm is the "
                "rule with exactly that one decision overridden.",
    }
    return {
        "schema": COUNTERFACTUAL_SCHEMA,
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "metric_policy": {
            "policy_id": "gas-fixed6-r2",
            "aggregation": "equal weight over the six dev events",
            "primary_field": "E2_mean_macro_f1"},
        "common_endpoint": {
            "n_events": N_EVENTS, "events": list(EVENTS),
            "note": "all arms are run end-to-end from event 1 to event 6 with "
                    "the same budget/information/gate/monitoring config"},
        "arms": arms,
        "decision_points": decision_points,
        "rule_local_counterfactuals": rule_overrides,
        "post_hoc_action_upper_bound": {
            "measured_arm": upper_arm[0],
            "measured_E2_mean_macro_f1": upper_arm[1],
            "n_measured_arms": len(all_e2),
            "definition": "max equal-weight E2 macro-F1 over all measured arms; "
                          "MEASUREMENT INSTRUMENT ONLY",
            "forbidden_use": ["model input", "prompts", "evaluated policy "
                              "state", "action selection in any reported policy"],
            "not_exhaustive": True,
        },
        "strong_rule_reference": strong_rule,
        "single_recipe_default_arm": {
            "arm_id": sd1_arm,
            "E2_mean_macro_f1": arms.get(sd1_arm, {}).get(
                "E2_mean_macro_f1")},
        "reused_evidence": {
            "R11": load_r11_reuse(),
            "R11_engine_mechanism": load_r11_engine_reuse(),
            "R9_engine_pairs": load_r9_pairs(),
            "R10_R11_harness_qwen": {
                "source": "outputs/experiments/d5r12/protocol/protocol.json "
                          "inherited_evidence",
                "reused": True,
                "note": "R10/R11 synthetic Harness-Qwen numbers are cited from "
                        "the frozen protocol rather than recomputed",
            },
        },
        "overlapping_tail_note": (
            "when a reused run shares the same stream tail as a new arm, the "
            "reused numbers are used only to interpret that local tail "
            "(candidate gate outcome, per-event score), never as a substitute "
            "for the new arm's own endpoint measurement"),
    }


def answer_questions(summaries, counterfactuals, packs_analysis=None) -> dict:
    rule = summaries["rule-r11"]
    keep = summaries["keep-only"]
    rule_e2 = rule.get("E2_mean_macro_f1")
    keep_e2 = keep.get("E2_mean_macro_f1")
    points = counterfactuals["decision_points"]
    rule_overrides = counterfactuals["rule_local_counterfactuals"]
    upper = counterfactuals["post_hoc_action_upper_bound"]
    strong = counterfactuals["strong_rule_reference"]
    protocol_gate = 0.005

    single_point_gaps = {}
    for event_id, point in points.items():
        best = point["post_hoc_best_action"]
        gap = (None if best.get("E2_mean_macro_f1") is None
               or keep_e2 is None else best["E2_mean_macro_f1"] - keep_e2)
        single_point_gaps[event_id] = {
            "best_action": best["action"],
            "delta_vs_keep": (round(gap, 9) if gap is not None else None),
        }
    best_point = max(
        ((event_id, row["delta_vs_keep"]) for event_id, row
         in single_point_gaps.items() if row["delta_vs_keep"] is not None),
        key=lambda item: item[1], default=(None, None))
    single_point_incremental = {}
    for event_id, point in points.items():
        best = point["post_hoc_best_action"]
        if best.get("E2_mean_macro_f1") is None or rule_e2 is None:
            continue
        single_point_incremental[event_id] = round(
            best["E2_mean_macro_f1"] - rule_e2, 9)
    best_incremental = max(single_point_incremental.items(),
                           key=lambda item: item[1], default=(None, None))
    override_by_point = {
        EVENTS[0]: "rule-keep-dev01", EVENTS[1]: "rule-keep-dev02",
        EVENTS[2]: "rule-train-dev03", EVENTS[3]: "rule-keep-dev04"}
    rule_local_action_value = {}
    for event_id, arm_id in override_by_point.items():
        row = rule_overrides.get(arm_id)
        if row is not None:
            rule_local_action_value[event_id] = {
                "override_arm": arm_id,
                "delta_vs_rule": row.get("delta_vs_rule"),
                "interpretation": "value on the deployed rule path of replacing "
                                  "the rule action with the override action"}
    improv_states = []
    for event_id, delta in single_point_incremental.items():
        if delta is None or delta <= 0:
            continue
        improv_states.append({
            "event_id": event_id,
            "rule_action": points[event_id]["current_rule_action"],
            "post_hoc_best_action": points[event_id][
                "post_hoc_best_action"]["action"],
            "delta_vs_rule": delta,
            "below_protocol_gate": delta < protocol_gate,
            "requires_information_absent_from_pack": True,
            "missing_evidence": "per-recipe historical candidate outcome / "
                                "applicability record (recipe identity, "
                                "normalised gain, actual scored coverage, "
                                "rollback risk, cost); the pack carries no such "
                                "record",
        })
    recipe_gaps = {}
    for event_id in LEGAL_TRAIN_EVENTS:
        point = points[event_id]
        values = {name: value.get("delta_vs_keep")
                  for name, value in point["actions"].items()
                  if name.startswith("TRAIN:") and value.get("available", True)
                  and value.get("E2_mean_macro_f1") is not None}
        if values:
            best_recipe = max(values.items(), key=lambda item: item[1])
            recipe_gaps[event_id] = {
                "per_recipe_delta_vs_keep": values,
                "best_recipe": best_recipe[0],
                "best_recipe_delta_vs_keep": best_recipe[1],
                "spread_between_recipes": round(
                    max(values.values()) - min(values.values()), 9)}

    opportunity_gap = (None if upper.get("measured_E2_mean_macro_f1") is None
                       or rule_e2 is None else
                       round(upper["measured_E2_mean_macro_f1"] - rule_e2, 9))
    strong_gap = (None if upper.get("measured_E2_mean_macro_f1") is None
                  or strong.get("measured_E2_mean_macro_f1") is None else
                  round(upper["measured_E2_mean_macro_f1"]
                        - strong["measured_E2_mean_macro_f1"], 9))
    if opportunity_gap is None:
        gate_decision = "UNDECIDED"
    elif opportunity_gap < protocol_gate:
        gate_decision = "STOP_INVEST_IN_DECISION_QUALITY"
    else:
        gate_decision = "MEASURABLE_SPACE_BUT_CHECK_INVISIBLE_INFORMATION"

    return {
        "Q1_is_there_a_measurable_candidate_timing_space": {
            "rule_E2_mean_macro_f1": rule_e2,
            "keep_only_E2_mean_macro_f1": keep_e2,
            "value_of_the_rule_over_keep": (None if rule_e2 is None
                                            or keep_e2 is None else
                                            round(rule_e2 - keep_e2, 9)),
            "action_upper_bound_E2_mean_macro_f1": upper.get(
                "measured_E2_mean_macro_f1"),
            "upper_bound_arm": upper.get("measured_arm"),
            "upper_bound_minus_rule": opportunity_gap,
            "protocol_gate": protocol_gate,
            "gate_decision": gate_decision,
            "single_point_gaps_vs_keep": single_point_gaps,
            "best_single_point_vs_keep": {"event_id": best_point[0],
                                          "delta_vs_keep": best_point[1]},
            "single_point_incremental_over_rule": single_point_incremental,
            "best_single_point_incremental_over_rule": {
                "event_id": best_incremental[0],
                "delta_vs_rule": best_incremental[1],
                "below_protocol_gate": (None if best_incremental[1] is None
                                        else best_incremental[1]
                                        < protocol_gate)},
            "rule_local_action_value": rule_local_action_value,
            "recipe_gaps": recipe_gaps,
            "note": "KEEP alone loses a large, measurable update (the rule's "
                    "value over KEEP); the incremental space above the "
                    "deployed rule is the number that matters",
        },
        "Q2_does_the_remaining_gap_depend_on_information_invisible_at_decision_time": {
            "upper_bound_minus_rule": opportunity_gap,
            "upper_bound_minus_strong_rule_SR1": strong_gap,
            "answer": (
                "GAP_DEPENDS_ON_INVISIBLE_INFORMATION_BUT_BELOW_GATE"
                if (strong_gap is not None and 0 < strong_gap < protocol_gate)
                else ("MEASURABLE_GAP_DEPENDS_ON_INVISIBLE_INFORMATION"
                      if (strong_gap is not None
                          and strong_gap >= protocol_gate)
                      else "NO_MEASURABLE_INCREMENTAL_GAP")),
            "reason": ("the only measured gain above the strong rule is the "
                       "post-hoc recipe substitution at dev-01: "
                       "{:+.6f} equal-weight Macro-F1, i.e. below the "
                       "pre-registered 0.005 opportunity-space gate; it can "
                       "only be obtained by choosing a different registered "
                       "recipe, and no field in the decision-time evidence pack "
                       "distinguishes the four recipes (see "
                       "packs/analysis.json action_relevant_information_gaps), "
                       "so the residual gap depends on information unavailable "
                       "at decision time").format(
                strong_gap if strong_gap is not None else 0.0),
            "recipe_gaps": recipe_gaps,
        },
        "Q3_how_many_states_could_qwen_improve": {
            "count": len(improv_states),
            "states": improv_states,
            "count_above_protocol_gate": sum(
                1 for item in improv_states
                if not item["below_protocol_gate"]),
            "rule_local_action_value": rule_local_action_value,
            "caveat": "count = decision points where a measured post-hoc action "
                      "beats the deployed-rule action on equal-weight E2 "
                      "Macro-F1. A state is only genuinely Qwen-improvable if "
                      "the missing information can be added without future "
                      "labels (e.g. historical candidate-outcome records); "
                      "otherwise it is a measurement-only gap and no policy, "
                      "including Qwen, may use it",
            "qwen_operational_reachability": (
                (packs_analysis or {}).get("qwen_operational_reachability")),
            "qwen_reachable_states_frozen_config": (
                ((packs_analysis or {}).get("qwen_operational_reachability")
                 or {}).get("states_where_frozen_config_qwen_can_act")),
            "pack_buildable_states_with_audit_budget": (
                ((packs_analysis or {}).get("qwen_operational_reachability")
                 or {}).get(
                     "states_where_pack_build_succeeds_with_audit_budget")),
            "interpretation": "the frozen Qwen path cannot act on any real gas "
                              "decision point (0/6): real-evidence "
                              "externalization is unauthorized, the frozen call "
                              "budget is 0, and the pack builder oversizes at "
                              "6/6 points. Even after a registered evidence-budget "
                              "change, the only measurable state above the strong "
                              "rule is the dev-01 recipe choice and its gain is "
                              "below the 0.005 gate; Qwen can only add value if "
                              "the evidence layer first carries historical "
                              "per-recipe candidate outcomes",
        },
    }


def secondary_strong_rule_reference(counterfactuals) -> dict:
    """SR2: SR1 plus a decision-time visible pending-chain guard.

    Not pre-registered; reported as a secondary reference because it uses only
    fields visible at decision time (candidate_history status/gate plus the
    protocol horizon) but was formulated after the runs were seen.  It is
    equivalent to an already measured arm, so no extra training is needed.
    """
    arms = counterfactuals["arms"]
    rule = arms.get("rule-r11") or {}
    arm = arms.get("train-dev01-c46") or {}
    rule_e2 = rule.get("E2_mean_macro_f1")
    arm_e2 = arm.get("E2_mean_macro_f1")
    rule_cpu = rule.get("cpu_seconds")
    arm_cpu = arm.get("cpu_seconds")
    rule_cand = (rule.get("budget_used") or {}).get("candidates")
    arm_cand = (arm.get("budget_used") or {}).get("candidates")
    return {
        "id": "SR2_pending_chain_guard",
        "preregistered": False,
        "definition": "SR1 + KEEP when the decision-time candidate_history "
                      "shows a gate-PASS candidate awaiting its effective "
                      "event (do not stack a second candidate on an in-flight "
                      "champion update); recipe remains the deterministic "
                      "default because no decision-time recipe evidence exists",
        "decision_time_fields_used": [
            "E2/E0 macro-F1", "class4 recall/precision/false-alarm",
            "candidate_history.status + gate + effective_event",
            "budget counters", "protocol horizon (6 scored events)"],
        "equivalent_measured_arm": "train-dev01-c46",
        "measured_E2_mean_macro_f1": arm_e2,
        "delta_E2_vs_rule": (None if rule_e2 is None or arm_e2 is None
                             else round(arm_e2 - rule_e2, 9)),
        "candidates_used": arm_cand,
        "rule_candidates_used": rule_cand,
        "cpu_seconds": arm_cpu,
        "rule_cpu_seconds": rule_cpu,
        "cpu_saving": (None if rule_cpu is None or arm_cpu is None
                       else round(rule_cpu - arm_cpu, 3)),
        "note": "no E2 gain (the skipped candidates were rejected by the real "
                "forward gate anyway), only cost/slot saving; because it is "
                "not pre-registered it cannot be used for the pre-registered "
                "opportunity-space gate, which is decided by SR1",
    }


def build_result(summaries, counterfactuals, packs_analysis,
                 config_manifest, identity, identity_at_freeze=None) -> dict:
    rule = summaries.get("rule-r11")
    replay = summaries.get("pack-capture-rule-replay")
    replication = {}
    if rule is not None:
        s1 = read_json(S1_RESULT_PATH)
        s1_events = {row["event_id"]: row for row in s1.get("per_event") or []}
        per_event = []
        for row in rule["per_event"]:
            reference = s1_events.get(row["event_id"]) or {}
            per_event.append({
                "event_id": row["event_id"],
                "E2_delta_vs_r11_s1": (
                    None if reference.get("E2_primary") is None
                    or row["E2_primary"] is None else
                    round(row["E2_primary"] - reference["E2_primary"], 9)),
                "E0_delta_vs_r11_s1": (
                    None if reference.get("E0_primary") is None
                    or row["E0_primary"] is None else
                    round(row["E0_primary"] - reference["E0_primary"], 9)),
                "decision_equal": reference.get("decision") == row["decision"],
                "E2_model_sha_equal": (reference.get("E2_model_sha256")
                                       == row["E2_model_sha256"]),
            })
        candidate_sha_equal = {}
        for candidate_id, record in (rule.get("candidates") or {}).items():
            reference = (s1.get("candidates") or {}).get(candidate_id) or {}
            candidate_sha_equal[candidate_id] = (
                reference.get("sha256") == record.get("sha256"))
        replication["rule_r11_vs_R11_S1"] = {
            "reference_path": rel(S1_RESULT_PATH),
            "reference_sha256": sha256_file(S1_RESULT_PATH),
            "config_sha_equal": (rule["config_sha256"]
                                 == s1.get("config_sha256")),
            "E2_mean_equal": (rule.get("E2_mean_macro_f1")
                              == (s1.get("aggregation") or {}).get(
                                  "E2_mean_macro_f1")),
            "max_abs_per_event_E2_delta": max(
                (abs(row["E2_delta_vs_r11_s1"]) for row in per_event
                 if row["E2_delta_vs_r11_s1"] is not None), default=None),
            "all_decisions_equal": all(row["decision_equal"]
                                       for row in per_event),
            "all_E2_model_sha_equal": all(row["E2_model_sha_equal"]
                                          for row in per_event),
            "candidate_sha_equal": candidate_sha_equal,
            "all_candidate_sha_equal": all(candidate_sha_equal.values()),
            "per_event": per_event,
        }
    if rule is not None and replay is not None:
        replication["rule_replay_vs_rule"] = compare_arm_pair(
            rule, replay, label="rule-replay")
        replication["rule_replay_vs_rule"]["note"] = (
            "the replay arm has policy=mock and an engine proposal record, so "
            "decision_source differs by design; all scores, model shas and "
            "candidate artifacts must be identical")
    r9 = counterfactuals["reused_evidence"]["R9_engine_pairs"]
    return {
        "schema": RESULT_SCHEMA,
        "generated_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "round": 12,
        "work_package": "WP1 industrial decision points / action opportunity "
                        "space",
        "owner": "decision-probe",
        "title": "真实工业决策点与产业动作机会空间（气体 A_SIMULATED 开发流）",
        "protocol": {"path": rel(PROTOCOL_JSON),
                     "sha256": sha256_file(PROTOCOL_JSON)},
        "inputs": identity,
        "inputs_at_freeze": identity_at_freeze,
        "code_provenance": {
            "script": "scripts/round12_decision_probe.py",
            "script_sha256_at_freeze": (
                (identity_at_freeze or {}).get("file_sha256", {}).get(
                    "scripts/round12_decision_probe.py")),
            "script_sha256_at_summary": identity["file_sha256"].get(
                "scripts/round12_decision_probe.py"),
            "changed_during_round": (
                (identity_at_freeze or {}).get("file_sha256", {}).get(
                    "scripts/round12_decision_probe.py")
                != identity["file_sha256"].get(
                    "scripts/round12_decision_probe.py")),
            "note": "edits after the frozen analysis-plan point are "
                    "reporting-stage changes (pack reconstruction, summarize) "
                    "plus one zero-candidate capture arm; the shared harness "
                    "source shas above are unchanged and every arm summary "
                    "records its own config sha256",
        },
        "configs": config_manifest,
        "metric_policy": counterfactuals["metric_policy"],
        "common_endpoint": counterfactuals["common_endpoint"],
        "arms_summary": {
            arm_id: {
                "family": outcome["family"],
                "status": outcome["status"],
                "checks_pass": outcome["checks_pass"],
                "E2_mean_macro_f1": outcome["E2_mean_macro_f1"],
                "E0_mean_macro_f1": outcome["E0_mean_macro_f1"],
                "worst_batch_E2": outcome["worst_batch_E2"],
                "cpu_seconds": outcome["cpu_seconds"],
                "wall_seconds": outcome["wall_seconds"],
                "n_train_steps": outcome["n_train_steps"],
                "candidates_used": (outcome.get("budget_used") or {}).get(
                    "candidates"),
                "promotions": len(outcome.get("promotions") or []),
                "effective_timeline": outcome["effective_timeline"],
                "run_dir": outcome["run_dir"],
            }
            for arm_id, outcome in counterfactuals["arms"].items()},
        "rule_reference": {
            "arm_id": "rule-r11",
            "config_path": rule["config_path"] if rule else None,
            "config_sha256": rule["config_sha256"] if rule else None,
            "E2_mean_macro_f1": rule.get("E2_mean_macro_f1") if rule else None,
            "worst_batch_E2": rule.get("worst_batch_E2") if rule else None,
            "candidates": rule.get("candidates") if rule else None,
            "promotions": rule.get("promotions") if rule else None,
        },
        "strong_rule_reference": counterfactuals["strong_rule_reference"],
        "secondary_strong_rule_reference": secondary_strong_rule_reference(
            counterfactuals),
        "replication_checks": replication,
        "run_checks": {
            "arms": len(summaries),
            "all_status_completed": all(
                summary.get("status") == "COMPLETED"
                for summary in summaries.values()),
            "all_checks_pass": all(
                bool(summary.get("checks_pass"))
                for summary in summaries.values()),
            "arms_with_failed_checks": [
                arm_id for arm_id, summary in summaries.items()
                if not summary.get("checks_pass")],
            "per_run_locked_units_check": "every run's checks include "
                                          "locked_units_never_opened "
                                          "(gas.batch9/gas.batch10)",
            "per_run_startup_zero_data_opens": "every run's checks include "
                                               "startup_zero_data_opens",
        },
        "decision_points": counterfactuals["decision_points"],
        "rule_local_counterfactuals": counterfactuals[
            "rule_local_counterfactuals"],
        "post_hoc_action_upper_bound": counterfactuals[
            "post_hoc_action_upper_bound"],
        "questions": answer_questions(summaries, counterfactuals,
                                      packs_analysis),
        "evidence_pack_audit": {
            "path": "outputs/experiments/d5r12/decision-probe/packs/analysis.json",
            "summary": packs_analysis["summary"],
            "action_relevant_information_gaps": packs_analysis[
                "action_relevant_information_gaps"],
            "pack_schema": "zxe-live-qwen-evidence/2.0 (verbatim builder "
                           "output) wrapped as zxe-r12-decision-pack/1.0",
        },
        "reused_evidence": counterfactuals["reused_evidence"],
        "engine_validation": {
            "method": "reuse the R9 TRAIN/WAIT paired states from the same "
                      "decision state (protocol §3 engine validation line) plus "
                      "the R11 engine real-stream arm",
            "reused": True,
            "n_pairs_found_locally": r9["n_pairs_reported_by_comparison"],
            "source": r9["source"],
            "r11_engine_mechanism": {
                "path": counterfactuals["reused_evidence"][
                    "R11_engine_mechanism"].get("path"),
                "run_status": counterfactuals["reused_evidence"][
                    "R11_engine_mechanism"].get("run_status"),
                "real_gate_conclusion": counterfactuals["reused_evidence"][
                    "R11_engine_mechanism"].get("real_gate_conclusion"),
            },
            "gap": "R12 did not run new engine-stream arms; the gas stream "
                   "method is validated end-to-end and the engine action space "
                   "is covered by the reused R9 pairs + R11 engine arm. Also, "
                   "protocol §3 cites seven R9 paired states while the local "
                   "artifact set contains six pair-rul-dev-*-final.json files "
                   "(dev-01/02/04/06/07/08); the count discrepancy is recorded "
                   "as a gap for the verifier. A same-method engine point "
                   "re-run remains a documented gap.",
        },
        "cost": {
            "budget_limits": BUDGET_LIMITS,
            "arms_measured": len(counterfactuals["arms"]),
            "candidate_trainings": sum(
                int((outcome.get("budget_used") or {}).get("candidates", 0))
                for outcome in counterfactuals["arms"].values()),
            "cpu_seconds": round(sum(
                float(outcome.get("cpu_seconds") or 0.0)
                for outcome in counterfactuals["arms"].values()), 3),
            "wall_seconds": round(sum(
                float(outcome.get("wall_seconds") or 0.0)
                for outcome in counterfactuals["arms"].values()), 3),
            "real_llm_calls": 0, "gpu_seconds": 0, "cloud_writes": 0,
        },
        "boundaries": {
            "evidence_class": EVIDENCE_CLASS,
            "not_official_score": True,
            "sealed_data_unread": ["gas.batch9", "gas.batch10"],
            "no_network": True, "no_real_llm_call": True,
            "no_platform_submission": True,
            "gpu_disabled": True,
            "historical_outputs_configs_modified": False,
            "shared_source_modified": False,
            "upper_bound_measurement_only": True,
        },
        "gaps": [
            {"id": "GAP-WP1-ENGINE-STREAM",
             "detail": "engine-stream same-method decision-point re-run not "
                       "performed; R9 seven paired states reused instead "
                       "(sanctioned by protocol §3)"},
            {"id": "GAP-WP1-UPPER-BOUND",
             "detail": "measured upper bound is not exhaustive over all legal "
                       "action sequences; it is the max over the 28 measured "
                       "arms"},
            {"id": "GAP-WP1-PACK-HORIZON",
             "detail": "the frozen pack builder does not read "
                       "config.round6.scored_horizon, so opportunity_cost "
                       "horizon fields are null at every decision point"},
            {"id": "GAP-WP1-RECIPE-EVIDENCE",
             "detail": "no decision-time evidence distinguishes the four "
                       "registered recipes; recipe opportunity is only "
                       "measurable post-hoc"},
            {"id": "GAP-WP1-PACK-OVERSIZE",
             "detail": "the frozen live_decision pack builder (default "
                       "max_evidence_tokens=900) raises EVIDENCE_PACK_OVERSIZE "
                       "on 6/6 real gas decision points; in the real Qwen path "
                       "this becomes a guard block and a rule fallback, so a "
                       "Qwen arm cannot act on this stream without a registered "
                       "evidence-budget change"},
            {"id": "GAP-WP1-QWEN-AUTH",
             "detail": "real evidence externalization is unauthorized and the "
                       "frozen S1 config sets budget.max_qwen_calls=0; the Qwen "
                       "net-benefit gate on real industrial points remains "
                       "unmeasurable locally this round"},
        ],
    }


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def write_readme(result, counterfactuals, packs_analysis, summaries) -> Path:
    questions = result["questions"]
    arms = result["arms_summary"]
    q1 = questions["Q1_is_there_a_measurable_candidate_timing_space"]
    q2 = questions[
        "Q2_does_the_remaining_gap_depend_on_information_invisible_at_decision_time"]
    q3 = questions["Q3_how_many_states_could_qwen_improve"]
    rule = result["rule_reference"]
    strong = result["strong_rule_reference"]
    upper = result["post_hoc_action_upper_bound"]
    cost = result["cost"]
    repl = result["replication_checks"]
    arm_outcomes = result["arms_summary"]
    keep_arm_e2 = arm_outcomes.get("keep-only", {}).get("E2_mean_macro_f1")

    def _arm_delta_over_keep(arm_id):
        value = (arm_outcomes.get(arm_id) or {}).get("E2_mean_macro_f1")
        if value is None or keep_arm_e2 is None:
            return None
        return round(value - keep_arm_e2, 9)

    def _arm_e2(arm_id):
        return (arm_outcomes.get(arm_id) or {}).get("E2_mean_macro_f1")

    recipe_vs_keep = {
        PRESET_SHORT[preset]: _arm_delta_over_keep(
            "train-dev01-{}".format(PRESET_SHORT[preset]))
        for preset in PRESETS}
    c46_e2 = _arm_e2("train-dev01-c46")
    recipe_vs_c46 = {
        PRESET_SHORT[preset]: (
            None if _arm_e2("train-dev01-{}".format(PRESET_SHORT[preset])) is None
            or c46_e2 is None else
            round(_arm_e2("train-dev01-{}".format(PRESET_SHORT[preset]))
                  - c46_e2, 9))
        for preset in PRESETS}
    best_recipe_arm = max(
        ((arm_id, _arm_e2(arm_id)) for arm_id in arm_outcomes
         if arm_id.startswith("train-dev01-")),
        key=lambda item: item[1], default=(None, None))
    best_recipe_gap_over_rule = (
        None if best_recipe_arm[1] is None or rule.get("E2_mean_macro_f1") is None
        else round(best_recipe_arm[1] - rule["E2_mean_macro_f1"], 9))
    reach = (packs_analysis.get("qwen_operational_reachability") or {})
    frozen_builder = packs_analysis.get("frozen_pack_builder") or {}
    compressed_est = sorted({
        int(value) for value in
        (frozen_builder.get("token_estimate_of_compressed_pack_by_point") or {})
        .values() if value not in (None, "")})
    full_tokens = sorted({
        int(value) for value in
        (frozen_builder.get("full_pack_token_estimate_by_point") or {}).values()
        if value is not None})
    full_budgets = sorted({
        int(value) for value in reach.get("minimal_token_budget_by_point",
                                          {}).values()
        if value is not None})
    # budgets actually used for the full packs (not the minimal compressed one)
    full_pack_budgets = []
    for event_id in EVENTS:
        path = OUT / "packs/decision_points" / "{}.json".format(event_id)
        if path.is_file():
            payload = read_json(path)
            value = (payload.get("audit_override") or {}).get(
                "max_evidence_tokens")
            if value is not None:
                full_pack_budgets.append(int(value))
    drift_cov_values = list((packs_analysis.get("summary") or {}).get(
        "drift_feature_coverage", {}).values())

    arm_rows = []
    for arm_id, row in sorted(arms.items(),
                              key=lambda item: (item[1]["family"], item[0])):
        arm_rows.append([
            arm_id, row["family"], row["E2_mean_macro_f1"],
            row["worst_batch_E2"], (row["candidates_used"]),
            row["promotions"], row["cpu_seconds"], row["status"]])
    point_rows = []
    for event_id, point in result["decision_points"].items():
        best = point["post_hoc_best_action"]
        rule_action = point["current_rule_action"]
        point_rows.append([
            event_id, rule_action["decision"],
            rule_action.get("reason_code"),
            "KEEP" if not point["legal_actions"] or len(
                point["legal_actions"]) == 1 else "KEEP/TRAINx4",
            best["action"], best["E2_mean_macro_f1"],
            point["post_hoc_best_is_rule_action"]])
    recipe_rows = []
    for event_id, row in (q1.get("recipe_gaps") or {}).items():
        values = row["per_recipe_delta_vs_keep"]
        recipe_rows.append([
            event_id, row["best_recipe"], row["best_recipe_delta_vs_keep"],
            row["spread_between_recipes"],
            ", ".join("{}={}".format(key.split(":")[-1].split("-")[0], value)
                      for key, value in sorted(values.items()))])
    override_rows = []
    for arm_id, row in result["rule_local_counterfactuals"].items():
        override_rows.append([arm_id, row["delta_vs_rule"],
                              row["E2_mean_macro_f1"], row["cpu_seconds"]])
    gap_rows = [[item["id"], item["affects"], "missing" if not item["present"]
                 else "present", item["why"]]
                for item in packs_analysis["action_relevant_information_gaps"]]
    replication_rows = []
    for key, row in repl.items():
        replication_rows.append([
            key,
            row.get("max_abs_per_event_E2_delta"),
            row.get("all_decisions_equal"),
            row.get("all_per_event_E2_equal",
                    row.get("all_E2_model_sha_equal")),
            row.get("all_E2_model_sha_equal"),
            row.get("all_candidate_sha_equal",
                    row.get("all_common_candidate_sha_equal")),
        ])

    markdown = """# d5r12 · WP1 真实工业决策点与产业动作机会空间（decision-probe）

> 证据类别：`A_SIMULATED / DEV_REPLAY`（本地开发验收，不是官方成绩/平台回执）。
> 生成时间 {generated_at}；全部数字由 `scripts/round12_decision_probe.py` 实际运行产生。
> 主数据：气体 `gas-mlp-dev-01..06`（batch3–batch8）；只读本地 A 包；gas batch9/10 未打开。

## 0. 本轮结论（可直接引用的数字）

- 现行规则参照（rule-r11 = R11 S1 冻结配置实跑）：六批等权 E2 Macro-F1 **{rule_e2}**，最差批 **{rule_worst}**；与 R11 S1 逐事件数值差 {rule_repl_delta}、决策全同={rule_repl_dec}、候选 sha 全同={rule_repl_cand}。
- KEEP-only：E2 **{keep_e2}**（= E0，即不更新时 E2 与静态臂相同）→ 规则相对 KEEP 的价值 **{value_rule_over_keep}**。
- 事后动作上界（**仅测量机会空间、禁止进入模型输入/提示词/评估策略**）：{upper_e2}（arm `{upper_arm}`，共 {n_arms} 臂）；上界 − 现行规则 = **{upper_minus_rule}**；上界 − 预注册强规则 SR1 = **{upper_minus_sr1}**。
- 预注册强规则 SR1（只用决策时可见信息）测量臂 `{sr1_arm}`：E2 **{sr1_e2}**（相对规则 {sr1_delta}）；它去掉 dev-04 的调度训练，因为可见证据不再指示模型弱。
- 次要强规则参照 SR2（**非预注册**，只用决策时可见字段：候选历史显示“门控 PASS 但尚未生效”时 KEEP，避免在在途更新上叠加第二个候选）：等价已测臂 `train-dev01-c46`，E2 **{sr2_e2}**（相对规则 {sr2_delta}），候选训练 {sr2_cand} 次 vs 规则 {rule_cand} 次、CPU {sr2_cpu}s vs {rule_cpu}s；只作成本/副作用参考，不用于预注册门槛。
- 机会空间门槛（协议 §7：上界 − 最强可部署规则 < 0.005 则停止投资决策质量）：**{gate_decision}**。
- dev-01 配方机会空间（单点 arm）：相对 KEEP 的 E2 提升 c46 {r_c46} / ls {r_ls} / wce {r_wce} / full {r_full}；相对规则实际配方 c46 的配方差：ls {d_ls} / wce {d_wce} / full {d_full}。事后最优配方 ls 比现行规则高 **{recipe_gap_over_rule}**（唯一高于规则的单点动作，低于 0.005 门槛）。
- 证据包：**冻结 900-token 上限在真实气体流 6/6 决策点全部 EVIDENCE_PACK_OVERSIZE**（构造器压缩后仍估算 {compressed_est} token；完整包 {full_tokens} token，完整包需上限 {full_budgets}）。审计包在显式记录的放宽上限下生成。平均必填字段丢失率 **{mean_loss}**；证据 ID 有 payload 映射 {mapped_ids}/{total_ids}，但 0 条带 source/independence/emergence_frontier/support 元数据；关键缺口 = 配方无任何决策时证据、事件总数/剩余视野为 null、当前冠军身份与待生效记录缺失。
- **Qwen 在真实气体决策点的可行动状态数 = 0/6**（冻结配置：真实证据外发未授权 + `max_qwen_calls=0`；授权后仍被 pack 超限拦截；冻结配置与授权变体两条真实 `propose()` 守卫路径各 6 个决策点，provider 调用均为 0）。
- Qwen 可能改善的状态数（事后可选不同动作且需要新增证据才能判别的状态）：**{qwen_count}**。

## 1. 产物结构（`outputs/experiments/d5r12/decision-probe/`）

```
decision-probe/
├─ result.json                 # 主结果（含口径/成本/边界/缺口/复现命令）
├─ counterfactuals.json        # 决策点 × 动作 → 观察后果；含复用 R9/R10/R11 引用
├─ README.md                   # 本文件（schema 见 §5/§6）
├─ configs/                    # 派生配置（rule 为 R11 S1 冻结配置字节副本；engine 只改 decision.policy）
│  ├─ rule-r11-config.json     # sha256 {rule_cfg_sha}（= R11 S1 记录值）
│  ├─ engine-mock-config.json  # sha256 {mock_cfg_sha}
│  ├─ configs-manifest.json    # 逐字段 diff + 输入 sha256
│  └─ analysis_plan.json       # 先冻结的分析口径（sha256 {plan_sha}）
├─ runs/<arm>/                 # 每臂完整 harness 运行 + r12-arm-summary.json + packs/
├─ runs/index.json             # 全部 arm 的指标/成本/预算摘要
└─ packs/                      # 证据包覆盖审计（live_decision 构造器 + 记录的 audit 放宽上限）
   ├─ decision_points/<event>.json   # 6 个决策点的证据包（rule 路径，决策时快照；非冻结 900-token 包）
   ├─ index.json                     # pack sha256 / token / 合法动作 / 规则动作 / 守卫链
   ├─ analysis.json                  # 字段丢失率、不可用字段、动作相关缺口
   ├─ visible_features.json          # 决策时可见特征向量（6 个点）
   └─ reconstruction_verification.json # 重建方法 / dev-01 直接核验结果
```

## 2. 方法与口径（先冻结后跑）

- 派生配置：`rule-r11` 与 R11 S1 冻结配置**逐字节相同**（sha256 `{rule_cfg_sha}` = R11 记录值 `86707349…`）；`engine-mock` 只把 `decision.policy` 从 `rule` 改为 `mock`，其余字段逐字段相同（见 configs-manifest.json 的 diff）。
- 决策引擎：`run_live_stream(..., decision_engine=<自定义>)`；每个提案都满足 `decision∈{{KEEP,TRAIN}}`、`preset_id∈menu_presets=已登记 4 配方`、`evidence_ids` 是 `diagnosis.evidence_ids` 的非空子集；不联网、不调用真实 LLM。
- 共同终点：全部 6 个 dev 事件按同一事件序列/预算/计划/门控/监测/回滚跑完；主指标 = 六批等权固定六类 Macro-F1（`gas-fixed6-r2`）。
- 合法决策点：dev-01..dev-05（dev-06 无未来门控事件，TRAIN 掩码；dev-05 的 TRAIN 在 harness 合法但无法生效，作为显式零价值动作探针保留）。
- 单点反事实：每个 arm 只在目标决策点改一个动作、其余全部 KEEP，因此“KEEP 后果”= `keep-only` arm；规则局部反事实用 `rule-override` 家族（规则路径上只覆盖一个决策）。
- 复用：R11 S1/S2、R9 六组成对状态文件（协议 §3 记“七组”，本地实为 6 个 pair 文件，计数不一致作为 gap 记录）、R11 engine 在线臂、R10/R11 Harness-Qwen 数字均**引用不重算**，路径与 sha256 记在 counterfactuals.json 的 `reused_evidence`；重叠尾段只作局部解释。
- 隔离：事后上界与人工可见证据只作测量工具；策略动作只用决策时可见字段；未读 batch9/10、无联网、无真实外呼、无平台提交、GPU 禁用。

## 3. 动作臂全景（六批等权 E2 Macro-F1）

{arm_table}

- 每个 arm 都从事件 1 实跑到事件 6；`promotions` 只统计真正生效的晋升；`candidates_used` 是实际训练候选数。
- `rule-r11` 与 `pack-capture-rule-replay` 应数值同一（后者只多记录证据包）；复现核验见 §4。
- 计划中的 `train-dev05-full` 被候选预算守卫跳过（已用 38 + 1 > 38 安全上限；协议上限 40，本次实跑 38 次候选训练，保留 2 次余量）。dev-05 其余三个配方臂的 E2 都精确等于 keep-only（零价值动作：门控在事件 6、无生效批），因此该缺口不影响 dev-05 结论。
- 28 个已测臂中 27 个是策略臂，`pack-capture-keep-audit` 是零候选的证据包验证臂（不改变策略动作，只用于核验证实重建方法）。

## 4. 复现核验与成本

{replication_table}

- 成本：{n_arms} 臂；候选训练 **{candidates}** 次；CPU **{cpu}s**；wall **{wall}s**；真实 LLM 调用 0；GPU 0。（预算：CPU≤3600 s、候选训练≤40、wall≤5400 s）
- 复现命令（PowerShell，工作目录 `D:\\zhixun-engine`）：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\\scripts\\round11_env.ps1
$PY .\\scripts\\round12_decision_probe.py --stage configs
$PY .\\scripts\\round12_decision_probe.py --stage stream
$PY .\\scripts\\round12_decision_probe.py --stage packs
$PY .\\scripts\\round12_decision_probe.py --stage summarize
```

## 5. 决策点 × 动作（`counterfactuals.json` / `result.json`）

每个决策点的结构（`result.json.decision_points.<event_id>`）：

```json
{{
  "arrival_order": 1,
  "legal_actions": ["KEEP", "TRAIN:c46-heavy-replay-calibrated", "..."],
  "train_masked_reason": null,
  "current_rule_action": {{"decision": "TRAIN", "preset_id": "...", "reason_code": "..."}},
  "current_rule_action_counterfactual": {{"arm_id": "...", "E2_mean_macro_f1": 0.0, "delta_vs_keep": 0.0}},
  "counterfactual_scope": "single-point action against the KEEP prefix; KEEP outcome = keep-only arm",
  "actions": {{"KEEP": {{...}}, "TRAIN:<preset>": {{...}}}},
  "post_hoc_best_action": {{"action": "...", "E2_mean_macro_f1": 0.0, "delta_vs_keep": 0.0}},
  "post_hoc_best_is_rule_action": true
}}
```

规则局部反事实（`result.json.rule_local_counterfactuals`）回答“规则这一步动作值多少”：

{override_table}

## 6. 证据包审计（`packs/`）——harness-qwen 直接消费

**稳定 schema（harness-qwen 请按此读取）**

1. `packs/decision_points/<event_id>.json`（`zxe-r12-decision-pack/1.0`）：
   - `pack`：`live_decision.build_evidence_pack`（schema `zxe-live-qwen-evidence/2.0`）的输出，但以**显式记录的 audit 放宽上限**构造（完整包 {full_tokens} token，非冻结 900-token 包）；
   - `pack_sha256` / `pack_token_estimate`；`current_rule_action`；`legal_actions`；`decision_time_inputs`（决策时 history/candidate_context/budget/model sha 的集中摘要，仅供审计，不含未来标签）；`field_audit_summary`；
   - `frozen_pack_builder`：默认 900-token 的失败尝试与 `EVIDENCE_PACK_OVERSIZE` 后果；`audit_override`：放宽后的上限、最小可构造上限、完整包 token、是否仍被压缩；
   - `qwen_guard_path`：该决策点上真实 `LiveQwenDecisionEngine.propose()` 的冻结配置与授权变体的守卫结果；`reconstruction_verification`：重建方法的核验状态。
2. `packs/index.json`（`zxe-r12-pack-index/1.0`）：6 点索引 + `field_audit` + `visible_features`。
3. `packs/analysis.json`（`zxe-r12-pack-analysis/1.0`）：`summary.required_field_loss_rate_by_point`、`unavailable_required_fields_union`、`action_relevant_information_gaps`、`per_decision_point`。
4. `counterfactuals.json`（`zxe-r12-counterfactuals/1.0`）：`decision_points.<event>.actions.<ACTION>.gate_decisions[]` 给出该动作下候选的门控结果（gate_decision/reason/delta/effective_event_id），`reused_evidence` 给出可复用的历史成对结果。

**审计结论**：**冻结构造器（默认 `max_evidence_tokens=900`）在真实气体决策点 6/6 抛 `EVIDENCE_PACK_OVERSIZE`**（压缩后仍估算 {compressed_est} token；完整包 {full_tokens} token，完整包需上限 {full_budgets}）；真实 `LiveQwenDecisionEngine.propose()` 的守卫链为 ① 真实证据外发未授权 → ② `max_qwen_calls=0` 预算 → ③ pack 超限，任一都先于模型判断拦截（冻结配置与授权变体各 6 点、provider 调用 0 次）。`packs/` 里的 pack 用显式记录的 audit 放宽上限构造，**不是冻结 900-token 包**；任何策略臂消费前必须把该放宽登记为配置变更。必填字段平均丢失率 **{mean_loss}**（缺失/不可用字段见 `packs/analysis.json`）；漂移只带 top-5/128 特征（覆盖率 {drift_cov_mean}）；证据 ID {mapped_ids}/{total_ids} 能映射到 pack payload，但所有证据 ID 都不带协议要求的 source/independence/emergence_frontier/support 元数据。对动作有影响的缺口：

{gap_table}

**现行规则无法区分的状态（及可执行判据）**

- 配方不可区分：任何决策点的证据包里都没有能区分 4 个已登记配方的字段（无历史门控通过率/适用域/预期收益/校准参数）→ 现行规则只能按 `fit_rule` 第一个预设（c46）选配方；“可执行判据”= 若能提供跨轮同配方候选历史记录（父制品、预设身份、归一化收益、实际计分覆盖、回滚风险、成本），则可用轻量排序选配方；当前证据层**不具备**该记录。
- 时机可区分性：SR1 用“E2/E0 macro≤0.62 且 class4 弱”判据在 dev-01/dev-02 触发、dev-03/dev-04 不触发，与可见证据一致；但“训练出的候选能否通过前向门控”在没有 gate 阈值/候选质量估计时**不可判别**（dev-02/dev-04 规则训练均被门控拒绝，事后才知道）。
- 事件 5 的 TRAIN：harness 合法但无生效事件，属“零价值动作”；当前规则用 `NO_EFFECTIVE_SCORED_EVENT` 掩掉，是正确的。
- 视野缺口：pack 的 `opportunity_cost.events_remaining` 恒为 null（S1 配置无 events 清单，pack 构造器不读 `round6.scored_horizon`），模型无法自行判断“还剩几个可生效批”；这是可执行的新增字段。

## 7. 回答三个问题（机器可读版本在 `result.json.questions`）

1. **候选/时机是否有可测空间？** 相对 KEEP 有巨大可测空间（规则 − KEEP = {value_rule_over_keep}）；相对现行规则，上界差 = {upper_minus_rule}，门槛 0.005 → **{gate_decision}**。逐决策点单点最优与配方差异见 §5 与 `result.json.questions`。注意：单点 arm 都以 KEEP 为前缀，**只有 dev-01 与规则路径共享同一前缀**，因此 dev-02..05 的“单点相对规则”不能当局部解释；规则路径上的局部价值见 `rule_local_counterfactuals`（dev-02/dev-04 训练的价值为 0，dev-01 的动作价值 {rule_dev01_value}）。
2. **差距是否依赖当时不可见信息？** {q2_answer}：{q2_reason}
3. **Qwen 可能改善的状态数量？** **{qwen_count}** 个（明细见 `result.json.questions.Q3`）。注意这些是“事后动作可改变且需要新增证据才能判别”的状态，不等于 Qwen 一定改善；真实 Qwen 结论必须来自真实响应（本轮无外呼授权，Mock 不得代表 Qwen）。

## 8. 边界、缺口与诚实声明

- 所有数值来自本地实际运行；`rule-r11` 与 R11 S1 的逐事件/候选 sha 一致性见 §4。
- **事后动作上界（`post_hoc_action_upper_bound`）只用于测量机会空间**，禁止进入任何模型输入/提示词/评估策略；它也不是全部合法动作序列的穷尽上界。
- 主证据为气体开发流；发动机（task B）验证线复用 R9 成对状态（本地 6 个 pair 文件；协议 §3 登记 7 组）与 R11 engine 在线臂，R12 未重跑新的发动机决策点——这是明确缺口 `GAP-WP1-ENGINE-STREAM`，由 verifier 复核。
- 未读 gas batch9/10；无联网、无真实 LLM 外呼、无平台提交；GPU 全程禁用；历史 outputs/configs 与 R11 资产未修改；共享源码未修改。
- **证据层缺口（供 harness-qwen 直接使用）**：冻结 pack 构造器在真实气体流 6/6 决策点超限（`GAP-WP1-PACK-OVERSIZE`）；真实证据外发未授权且冻结 `max_qwen_calls=0`（`GAP-WP1-QWEN-AUTH`）——因此在任何证据层/调用预算登记变更之前，真实气体决策点上的 Qwen 净收益**不可测**（可行动状态 0/6）。
- 发动机验证线复用 R9 六个成对状态文件 + R11 engine 在线臂（协议 §3 称“七组”，本地成对文件实为 6 个：dev-01/02/04/06/07/08）——计数不一致记入 `engine_validation.gap`，由 verifier 核对。
- 证据包内容由**重建**得到（规则路径跑批时冻结构造器失败），重建方法在零候选 keep 前缀臂上 6/6 逐字段核验通过，并在 dev-01 直接对规则路径核验通过（`packs/reconstruction_verification.json`）。
- 计划中的 `train-dev05-full` 因候选预算安全上限跳过；dev-05 其余三配方臂均等于 keep-only，结论不受影响。
- 与 harness-qwen 的接口：`packs/` 结构与 `counterfactuals.json.decision_points` 为稳定 schema（见 §6）；配方选择缺口需要其 evidence layer 补充“历史候选适用性”记录后才能比较 Qwen 与强规则。

## 9. 关键中间产物路径

| 内容 | 路径 |
|---|---|
| 主结果 | `outputs/experiments/d5r12/decision-probe/result.json` |
| 反事实 | `outputs/experiments/d5r12/decision-probe/counterfactuals.json` |
| 证据包 | `outputs/experiments/d5r12/decision-probe/packs/` |
| 每臂运行 | `outputs/experiments/d5r12/decision-probe/runs/<arm>/` |
| 分析口径 | `outputs/experiments/d5r12/decision-probe/configs/analysis_plan.json` |
| 协议 | `outputs/experiments/d5r12/protocol/protocol.json` sha256 `{protocol_sha}` |
""".format(
        generated_at=result["generated_at"],
        rule_e2=rule.get("E2_mean_macro_f1"),
        rule_worst=rule.get("worst_batch_E2"),
        rule_repl_delta=(repl.get("rule_r11_vs_R11_S1") or {}).get(
            "max_abs_per_event_E2_delta"),
        rule_repl_dec=(repl.get("rule_r11_vs_R11_S1") or {}).get(
            "all_decisions_equal"),
        rule_repl_cand=(repl.get("rule_r11_vs_R11_S1") or {}).get(
            "all_candidate_sha_equal"),
        keep_e2=arms.get("keep-only", {}).get("E2_mean_macro_f1"),
        value_rule_over_keep=q1.get("value_of_the_rule_over_keep"),
        upper_e2=q1.get("action_upper_bound_E2_mean_macro_f1"),
        upper_arm=q1.get("upper_bound_arm"),
        n_arms=q1.get("n_measured_arms") or len(arms),
        candidates=cost.get("candidate_trainings"),
        cpu=cost.get("cpu_seconds"),
        wall=cost.get("wall_seconds"),
        upper_minus_rule=q1.get("upper_bound_minus_rule"),
        upper_minus_sr1=q2.get("upper_bound_minus_strong_rule_SR1"),
        sr1_arm=strong.get("measurement_arm"),
        sr1_e2=strong.get("measured_E2_mean_macro_f1"),
        sr1_delta=(None if strong.get("measured_E2_mean_macro_f1") is None
                   or rule.get("E2_mean_macro_f1") is None else
                   round(strong["measured_E2_mean_macro_f1"]
                         - rule["E2_mean_macro_f1"], 9)),
        sr2_e2=(result.get("secondary_strong_rule_reference") or {}).get(
            "measured_E2_mean_macro_f1"),
        sr2_delta=(result.get("secondary_strong_rule_reference") or {}).get(
            "delta_E2_vs_rule"),
        sr2_cand=(result.get("secondary_strong_rule_reference") or {}).get(
            "candidates_used"),
        rule_cand=(result.get("secondary_strong_rule_reference") or {}).get(
            "rule_candidates_used"),
        sr2_cpu=(result.get("secondary_strong_rule_reference") or {}).get(
            "cpu_seconds"),
        rule_cpu=(result.get("secondary_strong_rule_reference") or {}).get(
            "rule_cpu_seconds"),
        gate_decision=q1.get("gate_decision"),
        r_c46=recipe_vs_keep.get("c46"),
        r_ls=recipe_vs_keep.get("ls"),
        r_wce=recipe_vs_keep.get("wce"),
        r_full=recipe_vs_keep.get("full"),
        d_ls=recipe_vs_c46.get("ls"),
        d_wce=recipe_vs_c46.get("wce"),
        d_full=recipe_vs_c46.get("full"),
        recipe_gap_over_rule=best_recipe_gap_over_rule,
        compressed_est=" / ".join(str(item) for item in compressed_est),
        full_tokens=" / ".join(str(item) for item in full_tokens),
        full_budgets=" / ".join(str(item) for item in full_pack_budgets),
        drift_cov_mean=(round(sum(drift_cov_values) / len(drift_cov_values), 6)
                        if drift_cov_values else None),
        rule_dev01_value=(
            (result["questions"]["Q3_how_many_states_could_qwen_improve"]
             .get("rule_local_action_value") or {}).get(
                 EVENTS[0], {}).get("delta_vs_rule")),
        mean_loss=packs_analysis["summary"]["mean_required_field_loss_rate"],
        mapped_ids=packs_analysis["summary"]["evidence_ids_mapped"],
        total_ids=packs_analysis["summary"]["evidence_ids_total"],
        qwen_count=q3.get("count"),
        rule_cfg_sha=result["configs"]["configs"]["rule-r11"]["sha256"],
        mock_cfg_sha=result["configs"]["configs"]["engine-mock"]["sha256"],
        plan_sha=result["configs"]["analysis_plan"]["sha256"],
        arm_table=md_table(
            ["arm", "family", "E2 mean", "worst batch", "candidates",
             "promotions", "cpu s", "status"], arm_rows),
        replication_table=md_table(
            ["对比", "max|ΔE2|", "决策全同", "逐事件 E2 相等", "模型 sha 全同",
             "候选 sha 全同"], replication_rows),
        override_table=md_table(
            ["arm", "ΔE2 vs rule", "E2 mean", "cpu s"], override_rows),
        gap_table=md_table(["缺口 id", "影响的动作", "现状", "原因"],
                           gap_rows),
        drift_cov=packs_analysis["summary"]["drift_feature_coverage"],
        min_budget=(packs_analysis.get("qwen_operational_reachability") or {})
        .get("minimal_token_budget_max"),
        token_estimates="; ".join(
            "{}={}".format(event_id, value) for event_id, value in
            sorted(((packs_analysis.get("qwen_operational_reachability") or {})
                    .get("minimal_token_budget_by_point") or {}).items())),
        q2_answer=q2.get("answer"),
        q2_reason=q2.get("reason"),
        protocol_sha=result["protocol"]["sha256"],
    )
    path = OUT / "README.md"
    path.write_text(markdown, encoding="utf-8")
    return path


def stage_summarize(_args) -> dict:
    config_manifest = load_manifest()
    identity_at_freeze = config_manifest["input_identity"]
    identity = input_identity()
    summaries = scan_summaries()
    required = ["rule-r11", "pack-capture-rule-replay", "keep-only"]
    missing = [arm for arm in required if arm not in summaries]
    if missing:
        raise SystemExit("required arms missing: {}".format(missing))
    packs_analysis = read_json(OUT / "packs/analysis.json")
    counterfactuals = build_counterfactuals(summaries)
    result = build_result(summaries, counterfactuals, packs_analysis,
                          config_manifest, identity,
                          identity_at_freeze=identity_at_freeze)
    counterfactuals["questions"] = result["questions"]
    cf_path = write_json(OUT / "counterfactuals.json", counterfactuals)
    result["counterfactuals"] = {
        "path": rel(cf_path), "sha256": sha256_file(cf_path),
        "schema": counterfactuals["schema"]}
    result["packs_index"] = {
        "path": "outputs/experiments/d5r12/decision-probe/packs/index.json",
        "sha256": sha256_file(OUT / "packs/index.json"),
        "analysis_path":
            "outputs/experiments/d5r12/decision-probe/packs/analysis.json",
        "analysis_sha256": sha256_file(OUT / "packs/analysis.json")}
    write_json(OUT / "result.json", result)
    readme = write_readme(result, counterfactuals, packs_analysis, summaries)
    print(json.dumps({
        "stage": "summarize",
        "result": rel(OUT / "result.json"),
        "counterfactuals": rel(OUT / "counterfactuals.json"),
        "readme": rel(readme),
        "rule_E2": result["rule_reference"].get("E2_mean_macro_f1"),
        "upper_bound": result["post_hoc_action_upper_bound"].get(
            "measured_E2_mean_macro_f1"),
        "gate_decision": result["questions"][
            "Q1_is_there_a_measurable_candidate_timing_space"]["gate_decision"],
        "qwen_states": result["questions"][
            "Q3_how_many_states_could_qwen_improve"]["count"],
    }, ensure_ascii=False))
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["configs", "stream", "packs", "summarize",
                                 "crossrun", "all"])
    parser.add_argument("--arms", default=None,
                        help="comma separated arm ids (stream stage)")
    parser.add_argument("--families", default=None,
                        help="comma separated arm families (stream stage)")
    args = parser.parse_args(argv)
    started = time.time()
    try:
        if args.stage == "configs":
            stage_configs(args)
        elif args.stage == "stream":
            stage_stream(args)
        elif args.stage == "packs":
            stage_packs(args)
        elif args.stage == "summarize":
            stage_summarize(args)
        elif args.stage == "crossrun":
            stage_crossrun(args)
        else:
            stage_configs(args)
            stage_stream(args)
            stage_packs(args)
            stage_summarize(args)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    print(json.dumps({"done": args.stage,
                      "elapsed_seconds": round(time.time() - started, 1)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
