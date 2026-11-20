"""Round-thirteen frozen protocol (WP0).

Writes the round-wide contract that every round-thirteen work package must obey
*before* any round-thirteen run is executed, and can re-check it afterwards so
the contract cannot drift silently.

The protocol is deliberately declarative: it names the inherited references, the
per-track hypothesis registry, the matched-budget rules, the pre-registered
selection lines, the risk guards, the resource ceilings, the data freezes and
the forbidden actions.  Per-track ``preregistered.json`` files (written by each
work package before its own runs) must be a refinement of this document, not a
contradiction of it.

Usage:
    python scripts/round13_protocol.py            # write protocol.json
    python scripts/round13_protocol.py --check    # verify it did not drift
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/protocol"
PROTOCOL = OUT / "protocol.json"

ROUND = "d5r13"
CREATED_AT = "2026-11-14T00:00:00+08:00"

# Official artefacts inherited from earlier rounds (referenced, never rewritten).
INHERITED_REFERENCES = [
    {
        "id": "gas.official-parent",
        "sha256": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
        "where": "baseline cpu-a-guide-20261110-v1 checkpoint.npz (gas)",
        "role": "real parent checkpoint for gas continuation",
    },
    {
        "id": "gas.s1-rule",
        "macro_f1_six_batch_equal_weight": 0.6193005055080643,
        "worst_batch": 0.33401599481436003,
        "where": "outputs/experiments/d5r12/gas-perf/runs/r12-gas-A0-control-S1",
        "role": "frozen S1 control (A0-control)",
    },
    {
        "id": "gas.r6-boundary-hard",
        "macro_f1_six_batch_equal_weight": 0.6903820357632638,
        "delta_vs_control": 0.07108153025519959,
        "where": "outputs/experiments/d5r12/gas-perf/runs/r12-gas-R6-boundary-hard",
        "role": "frozen R6 candidate recipe (dev selection from ten arms)",
    },
    {
        "id": "gas.m0-local",
        "macro_f1": 0.754392,
        "role": "local from-scratch M0 trajectory: strong performance reference "
                "and source of the first-round training method; not a formal "
                "initial artefact unless the platform explicitly accepts it",
    },
    {
        "id": "engine.official-parent",
        "sha256": "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e",
        "role": "real official parent checkpoint for engine continuation",
    },
    {
        "id": "engine.static-reference",
        "rmse_pooled": 54.449464,
        "role": "official static baseline on the same development stream",
    },
    {
        "id": "engine.temporal-strong-control",
        "rmse_pooled": 50.396472,
        "role": "frozen temporal strong control",
    },
    {
        "id": "engine.r11-candidate",
        "sha256": "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c",
        "steps": "6630->6711",
        "role": "original-format real continuation candidate, industrial gate "
                "not promoted (46.1182 vs 46.5769 forward, FD003 77.8005 vs "
                "73.5814); controlled acceptance continuation to 6862 steps",
    },
    {
        "id": "bearing.scale-correction",
        "five_event_mean_minutes": 339.231810,
        "where": "outputs/experiments/d5r11/bearing, d5r10/bearing-gate-repro",
        "role": "frozen scale-corrected delivery reference and evidence binding",
    },
]

# Data that must not be opened in this round.
SEALED_DATA = ["gas.batch9", "gas.batch10", "bearing.Bearing3_5",
               "cmapss.test", "cmapss.rul"]
# Old-domain holdout rows kept isolated.
ISOLATED_HOLDOUT = {
    "gas.old_domain": {"batch1": 90, "batch2": 250, "n_rows": 340,
                       "role": "old-domain holdout; never used for fitting"},
}

EVIDENCE_CLASSES = ["A_SIMULATED", "DEV_REPLAY", "SYNTHETIC_ONLY", "MOCK",
                    "LOCAL_DEVELOPMENT_ACCEPTANCE"]

FORBIDDEN_ACTIONS = [
    "network access of any kind (no HTTP, no package install, no cloud write)",
    "real LLM/Qwen remote calls or competition quota use",
    "platform submission or production receipt claims",
    "GPU use (CUDA_VISIBLE_DEVICES is forced empty)",
    "reading sealed data: gas batch9/10, Bearing3_5, C-MAPSS test/RUL",
    "overwriting or deleting historical results, configs, models or reports",
    "using the isolated old-domain holdout at fitting time",
    "claiming platform-compliant data timing where the platform contract is unknown",
    "writing any round-thirteen output outside outputs/experiments/d5r13/ "
    "(except versioned configs/run_modes/round13_* and scripts/round13_*)",
]

WRITE_LAYOUT = {
    "root": "outputs/experiments/d5r13",
    "per_track": {
        "gas": "outputs/experiments/d5r13/gas-perf",
        "engine": "outputs/experiments/d5r13/engine",
        "bearing": "outputs/experiments/d5r13/bearing",
        "qwen": "outputs/experiments/d5r13/harness-qwen",
        "sampling_index": "outputs/experiments/d5r13/sampling-index",
        "registry": "outputs/experiments/d5r13/registry",
        "tables": "outputs/experiments/d5r13/tables",
        "verification": "outputs/experiments/d5r13/verification",
    },
    "config_prefix": "configs/run_modes/round13_",
    "script_prefix": "scripts/round13_",
}

# --- Track contracts ------------------------------------------------------

GAS_TRACK = {
    "track": "gas",
    "mainline": "S1 first-round-usable data timing (R11/R12 frozen arms are the "
                "baseline pair); official parent checkpoint is the only formal "
                "continuation start; the local from-scratch M0 stays a "
                "performance reference and training-method source.",
    "data_timing": {
        "initial_fit_pool_rows": 1349,
        "batch1_rows": 355,
        "batch2_rows": 994,
        "old_domain_holdout_rows": 340,
        "rule": "rows used to fit a candidate cannot independently validate that "
                "candidate; the 340 old-domain holdout rows and internal sealed "
                "sets keep their original roles; a candidate using batch3 labels "
                "must be trained only after batch3 predictions are sealed.",
    },
    "arms": [
        {"arm_id": "A0-control", "status": "inherited", "ref_macro_f1": 0.6193005055080643},
        {"arm_id": "R6-boundary-hard", "status": "inherited", "ref_macro_f1": 0.6903820357632638},
        {"arm_id": "P1-first-round-adapt", "status": "new",
         "hypothesis": "an explicit R5-style first supervised first-round fit on "
                       "the 1349-row batch1+batch2 pool, applied to the real "
                       "official parent, improves the frozen six-batch "
                       "equal-weight Macro-F1 relative to A0-control at matched "
                       "total budget."},
        {"arm_id": "P2-first-round-adapt-then-R6", "status": "new",
         "hypothesis": "composing the first-round adaptation with the R6 "
                       "boundary-hard update recipe improves over R6 alone."},
    ],
    "matched_budget": "same official parent, same actually allowed fit pool, "
                      "same seeds, same gate/trigger/rollback and same scoring; "
                      "the main comparison matches total budget (candidates, "
                      "promotions, CPU); a second block reports the return of "
                      "extra compute.",
    "selection_line": {"min_delta_macro_f1": 0.01,
                       "note": "historical same-condition development "
                               "selection line; candidate must also pass the "
                               "risk guards"},
    "acceptance_metrics": [
        "per-batch Macro-F1 (six batches) and six-batch equal-weight Macro-F1",
        "worst batch Macro-F1",
        "acetaldehyde (class 4) support / precision / recall / false-alarm rate",
        "event-level precision for events where a class-4 positive is predicted, "
        "plus events with a true positive class but zero predictions, plus "
        "zero-recall situations",
        "old-domain holdout retention (batch1-90 / batch2-250)",
        "candidate-training rows, parent chain, effective batch, CPU/wall/RSS",
        "independent NumPy prediction entry reproduction",
    ],
    "mechanism_attribution": [
        "first-generation candidate difference (does the initial adaptation "
        "change what the first candidate can do)",
        "second promotion (whether the second candidate is promoted and whether "
        "it is trained on a different frontier)",
        "final batch8 gain (whether the end-state gain equals the sum of the "
        "attributed parts)",
    ],
    "attribution_design": "hold first-generation state equal on a shared "
                          "frontier branch, or deactivate the second-generation "
                          "candidate to measure its contribution.",
    "negative_result_inheritance": [
        "R12 recipe family: calibration R1-R3 negative, class-conditional R4 "
        "negative, class-weight R5 negative, adaptive-boundary R7 smaller gain",
        "R12 schedule family: C1-retest negative (-0.097675), C2-reserve zero",
    ],
    "known_bias_disclosure": [
        "the +0.071082 gain is a post-hoc selection from ten arms",
        "the gain is concentrated in batch8 (+0.478843)",
        "the gain holds only under the S1 data timing",
    ],
}

ENGINE_TRACK = {
    "track": "engine",
    "mainline": "on the already verified official original-format real "
                "continuation, change only the sampling or the training "
                "objective; keep the same official parent, same allowed whole "
                "machines and an approximately matched budget.",
    "first_hypotheses": [
        {"id": "E-w1", "mechanism": "whole-machine equal total weight",
         "hypothesis": "equalising the total weight per machine removes long-life "
                       "dominance of the gradient and lowers pooled RMSE without "
                       "raising the overestimation tail."},
        {"id": "E-w2", "mechanism": "staged sampling",
         "hypothesis": "stage-dependent whole-machine sampling improves the next "
                       "batch at equal total rows."},
        {"id": "E-l1", "mechanism": "training-side overestimation-risk loss",
         "hypothesis": "an asymmetric loss that penalises overestimation more "
                       "than underestimation lowers the overestimation rate "
                       "without inflating RMSE or the underestimation tail."},
    ],
    "second_hypothesis": {
        "id": "E-t1",
        "mechanism": "causal-window teacher for the same input and the same "
                     "original output format",
        "hypothesis": "a deployable temporal mechanism (causal-window teacher "
                      "trained only on then-permitted whole machines, cross-fitted "
                      "to avoid handing over-fit results to the student) improves "
                      "the single-point official student over same-sample "
                      "same-budget true-label supervision; inference still needs "
                      "only the official 24-dimensional input.",
    },
    "selection_line": {
        "min_pooled_rmse_improvement_cycles": 0.5,
        "note": "research shortlist versus same-budget original-format "
                "continuation; must pass the frozen risk gate and be same-"
                "direction outside official exposure",
    },
    "acceptance_metrics": [
        "pooled RMSE and gap versus 50.396472",
        "FD003 two-sided tails (overestimation and underestimation)",
        "worst machine",
        "pre-registered causal truncation-point device error",
        "independent loading and 4 CPU / 8 GiB cost",
        "officially exposed versus outside-official-exposure split",
    ],
    "frozen_gate_policy": "the old FD003 gate stays a frozen risk check; later "
                          "parameter selection must not re-use its labels.",
    "negative_result_inheritance": [
        "R11 mechanism D (zero-init parent-residual causal branch): pooled "
        "50.3965 -> 51.2332, FD003 71.9017 -> 73.3820, rejected",
        "R9/R10 residual, Huber, slope and clipping experiments",
    ],
}

BEARING_TRACK = {
    "track": "bearing",
    "references": [
        "official static",
        "existing original-format continuation",
        "frozen scale correction (five-event mean 339.231810 minutes)",
    ],
    "first_hypotheses": [
        {"id": "B-w1", "mechanism": "whole-device balanced fitting",
         "hypothesis": "equalising per-device contribution at fixed total "
                       "steps improves whole-root equal-weight RMSE over the "
                       "current per-row sampling."},
        {"id": "B-s1", "mechanism": "partial-layer update or parent-prediction-"
                                    "anchored shrinkage",
         "hypothesis": "shrinking the continuation toward the parent prediction "
                       "protects the root-level tail at equal budget."},
    ],
    "selection_line": {
        "min_whole_root_equal_weight_rmse_improvement": 0.05,
        "max_single_root_degradation": 0.02,
        "note": "40 Hz research screening line; in-domain risk guard must pass "
                "before the normal Harness shadow / full replay",
    },
    "acceptance_metrics": [
        "whole-root equal-weight RMSE and MAE",
        "per-operating-condition (35 / 37.5 / 40 Hz) results",
        "worst device and overestimation tail",
        "per-root results for the already-observed public 40 Hz data, with "
        "base-model-seen devices listed separately",
        "actual promotion/rollback, parent weights, Adam real update, "
        "independent loading, resource cost",
    ],
    "domain_policy": "out-of-domain claims may use only fields visible and "
                    "verifiable at prediction time; with no trustworthy speed, "
                    "load or independent device, use whole-condition outer "
                    "falsification, default to official fallback or DEFER, and "
                    "never declare cross-domain generalisation from a single "
                    "amplitude threshold.",
}

QWEN_TRACK = {
    "track": "qwen",
    "objectives": [
        "repair the actionable chain: the round-twelve 900-token guard rejected "
        "all six real gas decision points; the complete evidence pack is "
        "estimated at 1378-1538 local tokens and the remote total also contains "
        "message templates, instructions and output",
        "reuse the structured records and validators of research_evidence.py, "
        "feed a task-selected compact evidence pack into the normal propose() "
        "path, and allow a configurable per-call cap chosen from evidence and "
        "the already-authorized total budget",
        "verify on the actually available frontier that the required "
        "information (allowed actions, source/independence, applicability "
        "scope, support, candidate actually-scored result, risk) is not lost; "
        "missing or contradictory evidence stays UNKNOWN",
    ],
    "token_accounting": {
        "measure": "prefer a real local tokenizer on the actual request; when it "
                   "cannot be measured, mark the value as an estimate and keep a "
                   "safety margin",
        "reconcile": "unify 'state, task request, logical call, attempt and "
                     "retry'; check that staged limits sum to the total or are "
                     "governed by an explicit shared cap",
        "known_inconsistency": "round-twelve call matrix JSON total 300 calls / "
                               "300,000 tokens versus staged 40+240+160 calls and "
                               "40k+240k+160k tokens, with the report also using "
                               "a once-per-state convention",
    },
    "safety": [
        "real industrial content is exercised only locally through MOCK; "
        "unauthorized egress stays blocked",
        "oversize requests and bad responses fall back safely",
        "no real remote call in this round; the drafted 300-call quota is not "
        "automatically executed",
        "any real data / prediction / diagnosis / internal evidence or derived "
        "summary egress needs a separate explicit authorization",
    ],
    "deliverables": [
        "compact evidence pack builder wired into the normal propose path",
        "field-preservation / loss audit versus the complete pack",
        "token reconciliation table with a single source",
        "per-stage and per-total call/token matrix with a shared cap",
        "authorization draft: model, endpoint, external fields, retention "
        "period, actual tokenizer basis, per-call input/output and a global stop",
        "a minimal pure-synthetic preflight plan plus per-stage extension "
        "conditions",
        "local MOCK end-to-end test of the real entry point",
    ],
}

SAMPLING_INDEX_TRACK = {
    "track": "sampling-index",
    "gas": "per-round sample index starting from the first-round-allowed 1349 "
           "rows, adding batch3-batch8 rows that are eligible at the actual "
           "release frontier; register only the original reference, sample "
           "identity, batch, class, first fittable round and use",
    "engine_bearing": "register available / actually fitted / scoring-only "
                      "coverage per whole machine and per whole root",
    "counts_required": ["available unique rows", "actually trained unique rows",
                        "repeat draws", "per-class and per-batch coverage"],
    "ablation": "fix total training steps, class quota, gate and timing; compare "
                "the current sampling, a wider de-duplicated coverage and a "
                "history-batch / class-stratified sampling; only then add "
                "training budget to branches with confirmed gains and plot "
                "coverage versus performance and CPU cost.",
    "order_rule": "sample expansion must respect seal -> feedback release -> fit "
                  "eligibility -> effective order; extra seeds only measure "
                  "stability, repeated replays of one batch count as one source.",
}

RESOURCE_CEILINGS = {
    "cpu_cores": 32,
    "ram_gib": 31.6,
    "gpu": "disabled",
    "per_report_gpu_gib": 0,
    "target_wall_minutes": 240,
    "note": "local development acceptance; the official limit remains 4 CPU / "
            "8 GiB and must be reported per candidate",
}

PROTOCOL_BODY = {
    "schema": "zxe-round13-protocol/1.0",
    "round": ROUND,
    "created_at": CREATED_AT,
    "evidence_classes": EVIDENCE_CLASSES,
    "a_simulated_declaration": "all three industrial tracks are A_SIMULATED / "
                               "DEV_REPLAY; no PLATFORM evidence exists in this "
                               "round",
    "inherited_references": INHERITED_REFERENCES,
    "sealed_data": SEALED_DATA,
    "isolated_holdout": ISOLATED_HOLDOUT,
    "forbidden_actions": FORBIDDEN_ACTIONS,
    "write_layout": WRITE_LAYOUT,
    "tracks": {
        "gas": GAS_TRACK,
        "engine": ENGINE_TRACK,
        "bearing": BEARING_TRACK,
        "qwen": QWEN_TRACK,
        "sampling_index": SAMPLING_INDEX_TRACK,
    },
    "resource_ceilings": RESOURCE_CEILINGS,
    "preregistration_rule": "each work package writes its own "
                            "preregistered.json before executing its runs and "
                            "records its sha256 in the shared ledger; the "
                            "protocol here is frozen first and may not be edited "
                            "afterwards",
    "independent_verification": {
        "who": "independent verifier work stream; must not read production "
               "conclusions as data",
        "must_recompute_from": ["sealed predictions", "released labels",
                                "ledgers", "frozen snapshots"],
        "must_include": ["new-directory rerun of every headline claim",
                         "chain trace", "forbidden-unit and egress audit",
                         "historical integrity check against the frozen snapshot"],
    },
}


def protocol_sha256(body: dict) -> str:
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default=str(PROTOCOL))
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.check:
        if not out.is_file():
            print(json.dumps({"ok": False, "error": "protocol.json missing"}))
            return 2
        stored = json.loads(out.read_text(encoding="utf-8"))
        body = stored.get("body")
        recomputed = protocol_sha256(body) if body is not None else None
        ok = bool(body is not None
                  and recomputed == stored.get("body_sha256"))
        print(json.dumps({"ok": ok,
                          "stored_body_sha256": stored.get("body_sha256"),
                          "recomputed_body_sha256": recomputed},
                         ensure_ascii=False))
        return 0 if ok else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    body_sha = protocol_sha256(PROTOCOL_BODY)
    document = {
        "schema": "zxe-round13-protocol-document/1.0",
        "body_sha256": body_sha,
        "body": PROTOCOL_BODY,
    }
    out.write_text(json.dumps(document, ensure_ascii=False, indent=2,
                              sort_keys=True) + "\n", encoding="utf-8")
    file_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({"protocol": out.as_posix(),
                      "body_sha256": body_sha,
                      "file_sha256": file_sha,
                      "tracks": sorted(PROTOCOL_BODY["tracks"])},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
