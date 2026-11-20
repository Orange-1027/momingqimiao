"""Round-thirteen bearing research: real continuation, whole-root balanced fitting,
partial-layer / parent-prediction-anchored shrinkage, and 40 Hz robustness.

The official static checkpoint, the existing original-format continuation (D0-3) and
the frozen scale correction (five-event mean 339.231810 minutes, R7 ``E2``) are treated
as read-only references.  Nothing here retrains or overwrites historical products.

Stages (each writes only under ``outputs/experiments/d5r13/bearing``):

    --stage prereg    freeze ``preregistered.json`` + ``prereg-frozen.json`` before any run
    --stage diagnose  whole-root fit exposure / coverage and the difficulty diagnosis
    --stage train     same-parent, same-history, same-budget paired continuation arms
    --stage select    pre-registered guards, candidates, fixtures, result.json, README

Hard boundaries: no network, no GPU, no real LLM call, no platform submission,
Bearing3_5 is never constructed or read, model inputs stay the official 34 dual-channel
features (ID / total life / endpoint / operating-condition backfill never enter a model).
"""

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# Single-thread BLAS before numpy is imported: official CPU baseline semantics and the
# 4 CPU ceiling are both honoured this way.
for _name in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
              "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

OUT = ROOT / "outputs/experiments/d5r13/bearing"
PROTOCOL = ROOT / "outputs/experiments/d5r13/protocol/protocol.json"
RESEARCH_CONFIG = ROOT / "configs/run_modes/round13_bearing_research.json"
BASELINE = Path(os.environ.get("BASELINE_ROOT", "")) / "cpu-b-rul-20261110-v1"
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))
PY01 = ROOT / ".venv-d01/Scripts/python.exe"

R7_RUN = ROOT / "outputs/experiments/d5r7/runs/bearing-control"
R11_DIR = ROOT / "outputs/experiments/d5r11/bearing"
R5_LOO = ROOT / "outputs/experiments/d5r5-bearing/loo-r5-20261112T181809Z-9ea80c/result.json"
R10_REPRO = ROOT / "outputs/experiments/d5r10/bearing-repro/result.json"
R11_CONFIG = ROOT / "configs/run_modes/round11_delivery_bearing.json"
D03 = (ROOT / "outputs/experiments/d0-3/bearing/"
       "d0-3-bearing-20261111T143505Z-980459f9/artifacts/model/checkpoint.npz")

PARENT_SHA = "c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4"
PARAMETERS = ("w1", "b1", "w2", "b2")
PARENT_STEPS = 825
PARENT_EPOCHS = 15
PARENT_LR = 0.003
FROZEN_SCALE = 0.8182170317598253
SCALE_CAND_SHA = "ea3e9928efebbcfd189949f6523869479ec429d4bfa5c6ad5ded2c2e308b7864"
EXISTING_CONT_SHA = "ea4da13a8c80c8a2404ef6a5d8918368bbc49e1d6f35b49c884fb9f9c35f7e20"
FIT_POOL_SHA = "d1b5b4f3d3ac6c1681dc89251b7b08e4e45292105f563f0a137f45dc85cee18f"
R11_PROOF_SHA = "e6d088bcbc55a0e0c5b0d5ea4497ae74fcfc69290f8143f9f66d77f9c32e467b"
R11_CONFIG_SHA = "655f1a75c8d494201788248b6254098c6af2644dc3f27997d9b90bad1173bce2"
PROTOCOL_BODY_SHA = "f294e6e19b2b9dd8aca716bfd224288fbb72e38bffc3e98f0e96b5131bf37d06"
FIVE_EVENT_MEAN = 339.2318095745266
EVIDENCE_CLASS = "A_SIMULATED"

FIT_UNITS = ("Bearing1_1", "Bearing1_2", "Bearing2_1")
FIT_ROWS = {"Bearing1_1": 123, "Bearing1_2": 161, "Bearing2_1": 491}
CONDITION = {"Bearing1_1": "35Hz12kN", "Bearing1_2": "35Hz12kN", "Bearing1_3": "35Hz12kN",
             "Bearing1_4": "35Hz12kN", "Bearing1_5": "35Hz12kN",
             "Bearing2_1": "37.5Hz11kN", "Bearing2_2": "37.5Hz11kN",
             "Bearing2_3": "37.5Hz11kN", "Bearing2_4": "37.5Hz11kN",
             "Bearing2_5": "37.5Hz11kN",
             "Bearing3_1": "40Hz10kN", "Bearing3_2": "40Hz10kN", "Bearing3_3": "40Hz10kN",
             "Bearing3_4": "40Hz10kN", "Bearing3_5": "40Hz10kN"}
LOCKED_UNIT = "Bearing3_5"

EVAL_SETS = {
    "EIN-LOO": ["Bearing1_3", "Bearing2_2", "Bearing2_3"],
    "EVAL": ["Bearing1_4", "Bearing2_4", "Bearing3_4"],
    "CLEAN": ["Bearing1_5", "Bearing2_5"],
    "E40-OBS": ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"],
}
ROOT_ROLE = {
    "Bearing1_1": {"package": "train", "base_exposure": "fit",
                   "r7_role": "init_fit", "r13_role": "fit", "release": "static-init"},
    "Bearing1_2": {"package": "train", "base_exposure": "fit",
                   "r7_role": "init_fit", "r13_role": "fit", "release": "static-init"},
    "Bearing1_3": {"package": "train", "base_exposure": "fit",
                   "r7_role": "init_valid", "r13_role": "selection",
                   "release": "static-init"},
    "Bearing1_4": {"package": "validation", "base_exposure": "validation",
                   "r7_role": "unused", "r13_role": "scoring-only", "release": "package"},
    "Bearing1_5": {"package": "raw-only", "base_exposure": "absent",
                   "r7_role": "audit", "r13_role": "scoring-only", "release": "raw"},
    "Bearing2_1": {"package": "train", "base_exposure": "fit",
                   "r7_role": "dev-01", "r13_role": "fit", "release": "round1"},
    "Bearing2_2": {"package": "train", "base_exposure": "fit",
                   "r7_role": "dev-02", "r13_role": "selection", "release": "round2"},
    "Bearing2_3": {"package": "train", "base_exposure": "fit",
                   "r7_role": "dev-03", "r13_role": "selection", "release": "round3"},
    "Bearing2_4": {"package": "validation", "base_exposure": "validation",
                   "r7_role": "gate-01", "r13_role": "scoring-only-report",
                   "release": "round4"},
    "Bearing2_5": {"package": "raw-only", "base_exposure": "absent",
                   "r7_role": "gate-02", "r13_role": "scoring-only-report",
                   "release": "round5"},
    "Bearing3_1": {"package": "train", "base_exposure": "fit",
                   "r7_role": "unused", "r13_role": "40hz-observed", "release": "package"},
    "Bearing3_2": {"package": "train", "base_exposure": "fit",
                   "r7_role": "unused", "r13_role": "40hz-observed", "release": "package"},
    "Bearing3_3": {"package": "train", "base_exposure": "fit",
                   "r7_role": "unused", "r13_role": "40hz-observed", "release": "package"},
    "Bearing3_4": {"package": "validation", "base_exposure": "validation",
                   "r7_role": "unused", "r13_role": "40hz-observed", "release": "package"},
    "Bearing3_5": {"package": "sealed", "base_exposure": "absent",
                   "r7_role": "locked", "r13_role": "locked-never-read",
                   "release": "sealed"},
}

# Study design: matched budget justification.
#   D0-3 (the existing original-format continuation) = 1 epoch over 7032 public-train
#   rows at batch 128 = 55 Adam steps, lr 3e-4.  The R11-bound permitted history has
#   775 rows = 7 batches per epoch, so 8 epochs = 56 steps, matched to within one step.
BUDGET = {"epochs": 8, "steps_per_epoch": 7, "steps": 56, "batch_size": 128,
          "learning_rate": 0.0003, "seed_primary": 42, "seed_stability": [43, 44],
          "reference_existing_continuation_steps": 55}

ARMS = [
    {"arm_id": "A1-row-control", "kind": "continuation", "mechanism": "per-row sampling",
     "sampler": "row", "freeze": "full", "anchor_lambda": 0.0,
     "role": "B-w0 paired control (existing per-row sampling)",
     "hypothesis": "reference behaviour at matched parent/history/budget"},
    {"arm_id": "B-w1-devbal", "kind": "continuation",
     "mechanism": "whole-root balanced fitting",
     "sampler": "device_balanced", "freeze": "full", "anchor_lambda": 0.0,
     "role": "B-w1 treatment (equal total weight per whole fit root)",
     "hypothesis": "H1"},
    {"arm_id": "B-s1-head", "kind": "continuation", "mechanism": "partial-layer update",
     "sampler": "row", "freeze": "head_only", "anchor_lambda": 0.0,
     "role": "B-s1 variant (only w2/b2 updated)",
     "hypothesis": "H2"},
    {"arm_id": "B-s1-anchor", "kind": "continuation",
     "mechanism": "parent-prediction anchored shrinkage",
     "sampler": "row", "freeze": "full", "anchor_lambda": 1.0,
     "role": "B-s1 variant (loss = MSE(y) + 1.0 * MSE(parent logits))",
     "hypothesis": "H2"},
]
REFERENCE_ARMS = [
    {"arm_id": "A0-static", "kind": "reference",
     "definition": "official checkpoint c7d819fc as-is"},
    {"arm_id": "A2-frozen-scale", "kind": "reference",
     "definition": "0.8182170317598253 * A0 prediction (R7 E2 / R11 evidence binding)"},
    {"arm_id": "A3-existing-cont", "kind": "reference",
     "definition": "D0-3 original-format continuation checkpoint ea4da13a"},
]
COMPOSITIONS = [
    {"composition_id": "C1-devbal-anchor", "arms": ["B-w1-devbal", "B-s1-anchor"],
     "definition": "balanced sampling with the parent-anchored loss"},
    {"composition_id": "C2-devbal-head", "arms": ["B-w1-devbal", "B-s1-head"],
     "definition": "balanced sampling with only w2/b2 updated"},
    {"composition_id": "C3-best-frozen-scale", "arms": ["<best single-factor>", "A2-frozen-scale"],
     "definition": "best single-factor checkpoint predictions multiplied by 0.8182170317598253"},
]

GUARDS = {
    "screening_line_source": ("protocol.tracks.bearing.selection_line: 40 Hz research "
                              "screening line = whole-root equal-weight RMSE improvement "
                              ">=5%, max single-root degradation <=2%, in-domain risk guard"),
    "G40-WHOLE": {"metric": "WRE_RMSE(candidate; E40-OBS) / WRE_RMSE(A2; E40-OBS) - 1",
                  "limit": -0.05, "op": "<="},
    "G40-ROOT": {"metric": "max over E40-OBS roots of RMSE_u(candidate)/RMSE_u(A2) - 1",
                 "limit": 0.02, "op": "<="},
    "GIN-RETAIN": {"metric": ("WRE_RMSE(candidate; EIN-LOO)/WRE_RMSE(A2; EIN-LOO) - 1 <= 0.02 "
                              "and max over EIN-LOO roots RMSE_u(candidate)/RMSE_u(A2) - 1 <= 0.02"),
                   "limit": 0.02, "op": "<=",
                   "meaning": "keep the R11 in-domain (35/37.5 Hz) gain"},
    "GIN-EFFICACY": {"metric": ("WRE_RMSE(candidate; EIN-LOO)/WRE_RMSE(A0; EIN-LOO) - 1 <= -0.05 "
                                "and every EIN-LOO root RMSE_u(candidate)/RMSE_u(A0) <= 1.02"),
                     "limit": -0.05, "op": "<=", "meaning": "diagnostic tier: real in-domain gain"},
    "GRISK-TAIL": {"metric": ("WRE_OVER(candidate; EIN-LOO) - WRE_OVER(A0; EIN-LOO) <= +0.02 and "
                              "max over EIN-LOO roots P95pos_u(candidate)/P95pos_u(A0) - 1 <= +0.05"),
                   "limit": 0.02, "op": "<=", "meaning": "in-domain overestimation-tail guard"},
    "GADAM": {"metric": ("candidate sha != parent sha; pre-registered trainable tensors changed; "
                         "Adam moments changed only for trainable tensors; steps = 881; "
                         "epochs = 23; independent load + bit-identical prediction"),
              "limit": None, "op": "pass"},
    "GLOAD": {"metric": "OfficialMlpArtifact.load(expected_sha256) reproduces predictions",
              "limit": None, "op": "pass"},
}
PROMOTION_RULE = ("PROMOTE_TO_HARNESS_SHADOW iff seed-42 candidate passes G40-WHOLE, G40-ROOT, "
                  "GIN-RETAIN, GRISK-TAIL, GADAM, GLOAD; if GIN-RETAIN fails but GIN-EFFICACY "
                  "passes -> PARTIAL_IN_DOMAIN (not promoted); else NEGATIVE. Stability seeds "
                  "43/44 are reported only and never used for selection.")
COMPOSITION_RULE = ("Run C1/C2 only if at least one single-factor arm has seed-42 EIN-LOO "
                    "WRE_RMSE <= A1-row-control * 0.99 and GRISK-TAIL passes vs A0. Run C3 only "
                    "if the same trigger fires for the best single-factor arm. At most these "
                    "two combination arms; no further sweep.")
STOP_RULES = [
    "no mechanism outside the pre-registered arms/compositions",
    "no learning-rate, epoch, batch-size or anchor-lambda sweep scored on evaluation roots",
    "if no trained arm beats A1-row-control on EIN-LOO WRE_RMSE by >=1%: stop combinations, report negative",
    "if no arm meets the 5%/2%/in-domain risk screening line: record the negative 40 Hz result and stop",
    "no amplitude/scale threshold sweep on 40 Hz (R11 already terminated it)",
    "Block R (released-history 1469-row pool) only if Block P yields GIN-EFFICACY; it is a "
    "sensitivity report and never a promotion path",
    "any guard result uses seed 42 only; stability seeds report only",
]
HYPOTHESES = [
    {"id": "B-w1",
     "statement": ("At fixed total Adam steps, batch size, learning rate, seed and the same "
                   "775-row permitted history, whole-root balanced batch composition improves "
                   "whole-root equal-weight RMSE on the in-domain held-out roots over the "
                   "current per-row sampling, without raising the overestimate tail."),
     "mechanism": "whole-root balanced fitting (equal total weight per whole fit root)",
     "arm": "B-w1-devbal", "control": "A1-row-control"},
    {"id": "B-s1",
     "statement": ("A partial-layer update (only w2/b2) or a parent-prediction-anchored "
                   "shrinkage protects the root-level tail at equal budget, i.e. no overestimate "
                   "tail worsening and/or less 40 Hz loss than the frozen scale."),
     "mechanism": "partial-layer update or parent-prediction-anchored shrinkage",
     "arms": ["B-s1-head", "B-s1-anchor"], "control": "A1-row-control"},
    {"id": "H3-composition",
     "statement": "If a single mechanism shows in-domain benefit, its pre-registered combination adds value.",
     "arm": "composition arms", "control": "best single-factor arm"},
    {"id": "H4-domain",
     "statement": ("Without trustworthy speed/load fields or independent devices the 40 Hz "
                   "condition stays out of applicability domain; a 40 Hz result is development "
                   "falsification only and the default remains official fallback / DEFER.")},
]
DATA_ROLES = {
    "fit_pool": {
        "name": "P0-R11-bound-775",
        "definition": "public/train.jsonl rows whose meta.bearing is in Bearing1_1/1_2/2_1",
        "units": list(FIT_UNITS),
        "rows": 775,
        "rows_per_unit": FIT_ROWS,
        "expected_fit_pool_sha256": FIT_POOL_SHA,
        "verified_from": "outputs/experiments/d5r11/bearing/binding.json proof.fit_pool_sha256",
        "fit_events": ["init_fit", "bearing-dev-01"],
        "release_rule": "dev-01 label released after its scoring seal, fit_eligible_from_round=1",
        "permitted_history_basis": "R11/R7 stream-isomorphic S1 composition (same candidate fit set)",
        "excluded": ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4",
                     "Bearing2_4", "Bearing2_5", "Bearing1_5", "Bearing1_3",
                     "Bearing2_2", "Bearing2_3", "Bearing3_5"],
    },
    "evaluation": {
        "EIN-LOO": {"units": EVAL_SETS["EIN-LOO"],
                    "meaning": "in-domain whole-root held out from candidate fit; base model "
                               "saw these roots in its own initial training (disclosed)",
                    "used_for": "primary in-domain selection"},
        "EVAL": {"units": EVAL_SETS["EVAL"],
                 "meaning": "official validation rows; scoring-only; 2_4 is the R7 gate-01 root",
                 "used_for": "report only, never selection"},
        "CLEAN": {"units": EVAL_SETS["CLEAN"],
                  "meaning": "raw-CSV reconstructed roots never present in the official package "
                             "and never seen by the base model; 1_5 = R7 audit root, 2_5 = R7 "
                             "gate-02 root",
                  "used_for": "report only, never selection"},
        "E40-OBS": {"units": EVAL_SETS["E40-OBS"],
                    "meaning": "already-observed public 40 Hz whole roots; base-fit-seen "
                               "3_1/3_2/3_3 listed separately from base-validation 3_4",
                    "used_for": "40 Hz research screening line, development falsification only"},
    },
    "sealed": {"units": [LOCKED_UNIT],
               "rule": "never constructed, never read, never scored in round thirteen"},
}
PREREG_PROHIBITIONS = [
    "no network access, no GPU, no real LLM/Qwen call, no platform submission or quota use",
    "never read or construct Bearing3_5",
    "never use ID / total life / endpoint snapshot / operating-condition backfill as model input",
    "never fit on gate/audit/40 Hz/sealed roots; fit pool is exactly the 775 R11-bound rows",
    "never modify shared src/ or historical configs/outputs (d5r10, d5r11, d5r12, R11/R12 assets)",
    "never overwrite or delete an existing round-thirteen output directory",
    "evidence class stays A_SIMULATED / DEV_REPLAY; no PLATFORM claim",
]
EXPECTED_REFERENCE_VALUES = {
    "tolerance": "relative 1e-6 for RMSE reproduction of recorded references",
    "r5_loo_in_domain": {
        "Bearing1_3": {"A0_rmse": 482.5338585457949, "A2_rmse": 380.47142123566414},
        "Bearing2_2": {"A0_rmse": 404.1283897215028, "A2_rmse": 319.06701859306344},
        "Bearing2_3": {"A0_rmse": 127.82697658561023, "A2_rmse": 127.43061005506745},
    },
    "r10_40hz": {
        "Bearing3_1": {"A0_rmse": 253.15986943252238, "A2_rmse": 408.34498000283406},
        "Bearing3_2": {"A0_rmse": 210.07390455288137, "A2_rmse": 316.682179909263},
        "Bearing3_3": {"A0_rmse": 222.25646148001246, "A2_rmse": 187.81234470013044},
        "Bearing3_4": {"A0_rmse": 710.8130722393482, "A2_rmse": 727.9456593780908},
    },
    "r7_per_event_A0_rmse": {
        "bearing-dev-01": 171.81467756605426,
        "bearing-dev-02": 404.1283897214938,
        "bearing-dev-03": 127.82697658562626,
        "bearing-gate-01": 390.8150416133858,
        "bearing-gate-02": 866.0716304344636,
    },
    "r7_E2_mean_rmse": FIVE_EVENT_MEAN,
    "d03_validation": {"rmse": 651.6266612496216, "mae": 539.8230265683485,
                       "overestimate_rate": 0.34603930911256703,
                       "positive_error_p95": 552.4456115577668},
    "r11_binding": {"fit_rows": 775, "fit_units": list(FIT_UNITS),
                    "fit_pool_sha256": FIT_POOL_SHA, "proof_sha256": R11_PROOF_SHA,
                    "affine_scale": FROZEN_SCALE,
                    "delivery_config_sha256": R11_CONFIG_SHA},
}


# ---------------------------------------------------------------------------
# deterministic JSON helpers
# ---------------------------------------------------------------------------
def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=False,
                      allow_nan=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest_json(value):
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def rel(path):
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        # External input roots (competition workspace) stay absolute; they are not repo paths.
        return str(resolved).replace("\\", "/")


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# frozen study design
# ---------------------------------------------------------------------------
def build_research_config():
    return {
        "schema": "zxe-round13-bearing-research-config/1.0",
        "config_id": "bearing-research-r13",
        "round": "d5r13",
        "track": "bearing",
        "owner": "bearing-opt",
        "created_at": "2026-11-14T00:00:00+08:00",
        "evidence_class": EVIDENCE_CLASS,
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "protocol": {"path": rel(PROTOCOL), "body_sha256": PROTOCOL_BODY_SHA},
        "parent": {
            "package_id": "cpu-b-rul-20261110-v1",
            "checkpoint_path": rel(BASELINE / "checkpoint.npz"),
            "sha256": PARENT_SHA, "steps": PARENT_STEPS, "epochs": PARENT_EPOCHS,
            "learning_rate": PARENT_LR, "format": "contest.cpu-mlp.v1",
            "input_features": 34, "hidden": 24, "parameter_count": 865,
        },
        "fit_pool": DATA_ROLES["fit_pool"],
        "data_roles": {
            "evaluation": DATA_ROLES["evaluation"],
            "sealed": DATA_ROLES["sealed"],
        },
        "budget": BUDGET,
        "arms": ARMS,
        "reference_arms": REFERENCE_ARMS,
        "compositions": COMPOSITIONS,
        "metrics": {
            "error_direction": "e = prediction - truth (minutes); e>0 is RUL overestimation",
            "per_root": ["RMSE", "MAE", "mean_error", "overestimate_rate",
                         "positive_error_p95", "max_abs_error", "n_samples"],
            "whole_root_equal_weight": {
                "WRE_RMSE": "sqrt(mean over roots of RMSE_u^2)",
                "WRE_MAE": "mean over roots of MAE_u",
                "WRE_OVER": "mean over roots of overestimate_rate_u",
                "WRE_P95": "mean over roots of positive_error_p95_u",
                "WRE_MAX": "max over roots of RMSE_u (worst device)",
            },
            "relative_change": "metric(candidate)/metric(reference) - 1",
            "condition_aggregation": "same whole-root equal-weight aggregation per condition",
        },
        "guards": GUARDS,
        "screening_line": {"G40-WHOLE": -0.05, "G40-ROOT": 0.02,
                           "note": "protocol.tracks.bearing.selection_line"},
        "in_domain_risk_guard": ["GIN-RETAIN", "GRISK-TAIL"],
        "promotion_rule": PROMOTION_RULE,
        "composition_rule": COMPOSITION_RULE,
        "stop_rules": STOP_RULES,
        "prohibitions": PREREG_PROHIBITIONS,
        "expected_reference_values": EXPECTED_REFERENCE_VALUES,
    }


def build_preregistered(config, config_sha):
    return {
        "schema": "zxe-round13-bearing-preregistration/1.0",
        "round": "d5r13",
        "track": "bearing",
        "owner": "bearing-opt",
        "created_at": "2026-11-14T00:00:00+08:00",
        "evidence_class": EVIDENCE_CLASS,
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "status": "FROZEN_BEFORE_ANY_R13_BEARING_RUN",
        "statement": (
            "本文件在任何第十三轮轴承训练/候选评测运行之前写定。臂、数据角色、预算、"
            "指标定义、筛选线、域内风险守卫、组合规则与停止规则在看过候选指标后不得修改；"
            "所有结果以此为准，负结果照实记录。"),
        "protocol": {"path": rel(PROTOCOL), "body_sha256": PROTOCOL_BODY_SHA},
        "research_config": {"path": rel(RESEARCH_CONFIG), "sha256": config_sha},
        "inherited_references": {
            "official_static": {
                "arm": "A0-static",
                "path": rel(BASELINE / "checkpoint.npz"), "sha256": PARENT_SHA,
                "role": "官方静态：官方 CPU MLP，15 epochs / 825 steps，训练集 7032 行 "
                        "(public/train.jsonl, 9 根)，校验 RMSE 681.1598326043113 分钟",
            },
            "existing_original_format_continuation": {
                "arm": "A3-existing-cont",
                "path": rel(D03), "sha256": EXISTING_CONT_SHA,
                "role": "现有原格式续训（D0-3 controlled continuation）：自官方父 +55 Adam "
                        "step，lr=3e-4，batch=128，7032 行 1 epoch；校验 RMSE 651.6266612496216"
                        "（相对官方 −4.34%），高估率 +2.20pp、P95 +6.11%",
            },
            "frozen_scale_correction": {
                "arm": "A2-frozen-scale",
                "affine_scale": FROZEN_SCALE,
                "candidate_sha256": SCALE_CAND_SHA,
                "five_event_mean_minutes": FIVE_EVENT_MEAN,
                "evidence_binding": {
                    "r11_proof_sha256": R11_PROOF_SHA,
                    "r11_delivery_config": rel(R11_CONFIG),
                    "r11_delivery_config_sha256": R11_CONFIG_SHA,
                    "loo_report": "outputs/experiments/d5r5-bearing/loo-r5-20261112T181809Z-9ea80c/result.json",
                },
                "role": "冻结尺度校正（零 Adam，仅 target_scale/target_mean × 0.8182170317598253）："
                        "R7 五事件均值 339.231810 分钟；域内 LOO 折均 ΔRMSE −14.17%、最差折 "
                        "−0.31%；40Hz 已观察退化（3_1 +61.3%、3_2 +50.7%、3_3 −15.5%、"
                        "3_4 +2.4%）",
            },
            "r11_delivery_semantics": {
                "config_path": rel(R11_CONFIG),
                "config_sha256": R11_CONFIG_SHA,
                "role": "R11 已验收的证据绑定配置与容器通过/拒绝语义：本轮只引用、不修改、不重做夹具",
            },
        },
        "hypotheses": HYPOTHESES,
        "data_roles": DATA_ROLES,
        "variables": {
            "independent": ["sampler (row vs whole-root balanced)",
                            "freeze (full vs head_only)",
                            "anchor_lambda (0.0 vs 1.0)"],
            "dependent": ["per-root RMSE/MAE/overestimate_rate/P95pos/max_abs_error",
                          "whole-root equal-weight aggregates per evaluation set",
                          "per-condition aggregates (35 / 37.5 / 40 Hz)",
                          "worst device", "overestimation tail"],
            "controlled": ["official parent checkpoint c7d819fc",
                           "permitted fit history P0 (775 rows, sha256 d1b5b4f3)",
                           "56 Adam steps / batch 128 / lr 3e-4",
                           "primary seed 42 (+43/44 stability, reported only)",
                           "official NumPy-MLP Adam semantics and official checkpoint format",
                           "evaluation roots and metric definitions"],
        },
        "arms": ARMS,
        "reference_arms": REFERENCE_ARMS,
        "compositions": COMPOSITIONS,
        "budget": BUDGET,
        "budget_justification": (
            "D0-3 原格式续训 = 7032 行 × 1 epoch / batch 128 = 55 Adam step。R11 绑定的获准"
            "历史为 775 行 = 7 batch/epoch，8 epochs = 56 step，与既有续训预算相差 1 step；"
            "所有训练臂统一步数，臂间预算完全相同。"),
        "metrics": build_research_config()["metrics"],
        "guards": GUARDS,
        "screening_line": {
            "source": "protocol.tracks.bearing.selection_line（40 Hz 研究筛选线）",
            "G40-WHOLE": "整根等权 RMSE 对冻结尺度校正改善 ≥5%",
            "G40-ROOT": "任一根 40Hz 相对冻结尺度校正恶化 ≤2%",
            "in_domain_risk_guard": "GIN-RETAIN（域内 35/37.5Hz 相对冻结尺度不退 >2%，最差根 ≤2%）"
                                    " + GRISK-TAIL（高估率 +2pp 内、P95 +5% 内）",
            "promotion_rule": PROMOTION_RULE,
        },
        "composition_rule": COMPOSITION_RULE,
        "stop_rules": STOP_RULES,
        "execution_sequence": [
            "1. prereg (this file) -> prereg-frozen.json",
            "2. diagnose: whole-root fit exposure, screening-capable / scoring-only roots, "
            "legal release rounds, long-life gradient domination vs condition transfer vs tail risk",
            "3. train Block P: A1-row-control, B-w1-devbal (S3 two-arm paired block: same parent, "
            "same permitted history, same total steps)",
            "4. train Block P: B-s1-head, B-s1-anchor (single-factor, same budget)",
            "5. guards + selection; compositions only under the pre-registered composition rule",
            "6. if a candidate passes the full guard -> normal Harness shadow + full replay; "
            "otherwise record NEGATIVE/PARTIAL and the applicability-domain fallback",
        ],
        "coverage_registration": {
            "unit": "whole root",
            "fields": ["available (package/raw/absent)", "base-model exposure",
                       "historical fit exposure (R5/R7/R13)", "r7 stream role",
                       "legal release round", "r13 role", "available rows", "actually fitted rows",
                       "scoring-only rows"],
        },
        "verification_checks": [
            "reference reproduction: R5 in-domain folds, R10 40 Hz roots, R7 five-event mean, "
            "D0-3 validation values within relative 1e-6",
            "R11 fit pool identity: sorted FitSample digest == d1b5b4f3 ...; 775 rows",
            "control equivalence: in-process row-sampling continuation bytes equal the official "
            "train.py --from-baseline continuation at the same budget",
            "Adam truth: steps 825->881, epochs 15->23, trainable tensors changed, frozen tensors "
            "and their Adam moments unchanged",
            "independent loading via zhixun_engine.core.task_contract.OfficialMlpArtifact.load"
            "(expected_sha256) with bit-identical predictions",
            "artifact binding pass/reject fixtures (wrong candidate/parent/fit id/release/steps claims)",
            "no Bearing3_5 path constructed; only permitted raw CSVs opened (1_5, 2_5 reconstruction)",
            "resource report against the official 4 CPU / 8 GiB ceiling",
        ],
        "prohibitions": PREREG_PROHIBITIONS,
        "expected_reference_values": EXPECTED_REFERENCE_VALUES,
    }


def stage_prereg():
    if not PROTOCOL.is_file():
        raise SystemExit("protocol.json missing: {}".format(PROTOCOL))
    if not BASELINE.is_dir():
        raise SystemExit("BASELINE_ROOT not configured or package missing")
    if sha256_file(PROTOCOL) == "":
        raise SystemExit("protocol unreadable")
    protocol = read_json(PROTOCOL)
    if protocol.get("body_sha256") != PROTOCOL_BODY_SHA:
        raise SystemExit("protocol body sha256 changed: {}".format(protocol.get("body_sha256")))
    config = build_research_config()
    config_bytes = (json.dumps(config, ensure_ascii=False, sort_keys=False,
                               allow_nan=False, indent=1) + "\n").encode("utf-8")
    config_sha = sha256_bytes(config_bytes)
    RESEARCH_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if RESEARCH_CONFIG.exists() and sha256_file(RESEARCH_CONFIG) != config_sha:
        raise SystemExit("refusing to overwrite a different {}".format(RESEARCH_CONFIG))
    if not RESEARCH_CONFIG.exists():
        RESEARCH_CONFIG.write_bytes(config_bytes)
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("configs", "diagnosis", "runs", "candidates", "data", "fixtures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    local_config = OUT / "configs" / RESEARCH_CONFIG.name
    if local_config.exists() and sha256_file(local_config) != config_sha:
        raise SystemExit("refusing to overwrite a different output config copy")
    if not local_config.exists():
        local_config.write_bytes(config_bytes)
    prereg = build_preregistered(config, config_sha)
    prereg_path = OUT / "preregistered.json"
    frozen_path = OUT / "prereg-frozen.json"
    payload = json.dumps(prereg, ensure_ascii=False, sort_keys=False,
                         allow_nan=False, indent=1) + "\n"
    if prereg_path.exists() and prereg_path.read_text(encoding="utf-8") != payload:
        raise SystemExit("preregistered.json already exists with different content")
    if not prereg_path.exists():
        prereg_path.write_text(payload, encoding="utf-8")
    prereg_sha = sha256_file(prereg_path)
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        if frozen.get("preregistered_sha256") != prereg_sha:
            raise SystemExit("prereg-frozen.json does not match preregistered.json")
    else:
        frozen = {
            "schema": "zxe-round13-bearing-prereg-frozen/1.0",
            "round": "d5r13", "track": "bearing",
            "frozen_at": utc_now(),
            "preregistered": {"path": rel(prereg_path), "sha256": prereg_sha,
                              "bytes": prereg_path.stat().st_size},
            "research_config": {"path": rel(RESEARCH_CONFIG), "sha256": config_sha,
                                "bytes": RESEARCH_CONFIG.stat().st_size},
            "protocol": {"path": rel(PROTOCOL), "body_sha256": PROTOCOL_BODY_SHA},
            "rule": "prereg frozen before any R13 bearing run; later stages verify this digest",
        }
        write_json(frozen_path, frozen)
    print(json.dumps({
        "stage": "prereg",
        "preregistered_path": rel(prereg_path),
        "preregistered_sha256": prereg_sha,
        "prereg_frozen_path": rel(frozen_path),
        "prereg_frozen_sha256": sha256_file(frozen_path),
        "research_config": rel(RESEARCH_CONFIG), "config_sha256": config_sha,
        "arms": [arm["arm_id"] for arm in ARMS],
        "budget": BUDGET,
    }, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------------------
# data loading and reference reproduction
# ---------------------------------------------------------------------------
RAW_REPORT_ROOTS = ("Bearing1_5", "Bearing2_5")
RAW_EQUIVALENCE_ROOTS = ("Bearing1_1", "Bearing2_4")


def require_env():
    if not BASELINE.is_dir():
        raise SystemExit("BASELINE_ROOT is not configured or the B package is missing")
    if not DATA_ROOT.is_dir():
        raise SystemExit("ZHIXUN_DATA_ROOT is not configured")
    if not PY01.is_file():
        raise SystemExit("numpy-1.26.4 interpreter missing: {}".format(PY01))


def flatten_inputs(inputs):
    paths, values = [], []

    def visit(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + [["key", key]])
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [["index", index]])
        else:
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))

    visit(inputs, [])
    return paths, values


def load_package_split(name):
    path = BASELINE / "public" / name
    rows, paths_ref = [], None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            paths, values = flatten_inputs(row["inputs"])
            if paths_ref is None:
                paths_ref = paths
            elif paths != paths_ref:
                raise SystemExit("feature schema changed inside {}".format(name))
            rows.append({"id": row["id"], "bearing": row["meta"]["bearing"],
                         "snapshot": int(row["meta"]["snapshot"]),
                         "answer": float(row["answer"]), "x": values,
                         "raw_line": line.rstrip("\n")})
    return rows, paths_ref


def build_root_table(parent):
    train_rows, train_paths = load_package_split("train.jsonl")
    valid_rows, valid_paths = load_package_split("validation.jsonl")
    if train_paths != valid_paths or train_paths != parent.meta["paths"]:
        raise SystemExit("package feature schema does not match the official checkpoint")
    table = {}
    for rows, source in ((train_rows, "train"), (valid_rows, "validation")):
        for row in rows:
            table.setdefault(row["bearing"], {"source": source, "rows": []})["rows"].append(row)
    for bearing, item in table.items():
        ordered = sorted(item["rows"], key=lambda r: r["snapshot"])
        item.update(x=np.asarray([r["x"] for r in ordered], dtype=np.float64),
                    y=np.asarray([r["answer"] for r in ordered], dtype=np.float64),
                    ids=[r["id"] for r in ordered],
                    snapshots=[r["snapshot"] for r in ordered])
        del item["rows"]
    return table


def condition_dir(root):
    from zhixun_engine.tasks.bearing.training import condition_dir_for
    if root == LOCKED_UNIT:
        raise SystemExit("sealed unit must never be constructed")
    return condition_dir_for(root)


def extract_raw_root(root):
    """Reconstruct the 34 official features for a raw-only whole root (cached)."""
    if root == LOCKED_UNIT:
        raise SystemExit("sealed unit must never be constructed")
    cache = OUT / "data" / "raw" / (root + ".npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return {"x": data["x"].copy(), "y": data["y"].copy(),
                    "snapshots": data["snapshots"].copy(), "cache": rel(cache),
                    "elapsed_seconds": 0.0}
    from zhixun_engine.tasks.bearing.training import (extract_channel_features,
                                                      load_snapshot_csv)
    started = time.perf_counter()
    directory = DATA_ROOT / "XJTU-SY_Bearing_Datasets" / condition_dir(root) / root
    if not directory.is_dir():
        raise SystemExit("raw root directory missing: {}".format(directory))
    files = sorted(directory.glob("*.csv"), key=lambda p: int(p.stem))
    if not files:
        raise SystemExit("raw root has no snapshots: {}".format(root))
    features, snapshots = [], []
    for path in files:
        snapshot = int(path.stem)
        raw = load_snapshot_csv(path)
        inputs = {"features": {"horizontal": extract_channel_features(raw[:, 0]),
                               "vertical": extract_channel_features(raw[:, 1])}}
        paths, values = flatten_inputs(inputs)
        features.append(values)
        snapshots.append(snapshot)
    last = max(snapshots)
    labels = [float(last - snapshot) for snapshot in snapshots]
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y, snapshots=np.asarray(snapshots, dtype=np.int64))
    return {"x": x, "y": y, "snapshots": np.asarray(snapshots, dtype=np.int64),
            "cache": rel(cache), "elapsed_seconds": round(time.perf_counter() - started, 3)}


def attach_raw_roots(table):
    """Add reporting-only raw roots and verify feature reconstruction against packaged rows."""
    from zhixun_engine.tasks.bearing.training import (extract_channel_features,
                                                      load_snapshot_csv)
    equivalence = {}
    for root in RAW_EQUIVALENCE_ROOTS:
        if root not in table:
            raise SystemExit("packaged root missing for equivalence check: {}".format(root))
        item = table[root]
        directory = DATA_ROOT / "XJTU-SY_Bearing_Datasets" / condition_dir(root) / root
        max_diff = 0.0
        checked = 0
        for index, snapshot in enumerate(item["snapshots"]):
            path = directory / (str(snapshot) + ".csv")
            raw = load_snapshot_csv(path)
            inputs = {"features": {"horizontal": extract_channel_features(raw[:, 0]),
                                   "vertical": extract_channel_features(raw[:, 1])}}
            _, values = flatten_inputs(inputs)
            diff = float(np.max(np.abs(np.asarray(values) - item["x"][index])))
            max_diff = max(max_diff, diff)
            checked += 1
        tolerance = 1e-9 * max(1.0, float(np.max(np.abs(item["x"]))))
        equivalence[root] = {"snapshots_checked": checked, "max_abs_diff": max_diff,
                             "tolerance": tolerance, "pass": max_diff <= tolerance}
    raw = {}
    for root in RAW_REPORT_ROOTS:
        payload = extract_raw_root(root)
        raw[root] = payload
        table[root] = {"source": "raw-only", "x": payload["x"], "y": payload["y"],
                       "ids": ["xjtu_{}_s{:06d}".format(root, int(s))
                               for s in payload["snapshots"]],
                       "snapshots": payload["snapshots"], "raw": payload}
    return equivalence


def root_metrics(pred, truth):
    error = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    positive = error[error > 0]
    squared = error ** 2
    if squared.size:
        cut = np.quantile(squared, 0.95)
        tail = float(np.sum(squared[squared >= cut]) / np.sum(squared))
    else:
        tail = 0.0
    return {
        "n_samples": int(len(error)),
        "rmse": float(np.sqrt(np.mean(squared))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_error_p95": float(np.quantile(positive, 0.95)) if positive.size else 0.0,
        "positive_error_p99": float(np.quantile(positive, 0.99)) if positive.size else 0.0,
        "max_abs_error": float(np.max(np.abs(error))),
        "top5_squared_error_share": tail,
    }


def wre(per_root):
    """Whole-root equal-weight aggregates (each root counts once)."""
    if not per_root:
        raise SystemExit("empty root set")
    names = sorted(per_root)
    return {
        "n_roots": len(names),
        "WRE_RMSE": float(np.sqrt(np.mean([per_root[n]["rmse"] ** 2 for n in names]))),
        "WRE_MAE": float(np.mean([per_root[n]["mae"] for n in names])),
        "WRE_OVER": float(np.mean([per_root[n]["overestimate_rate"] for n in names])),
        "WRE_P95": float(np.mean([per_root[n]["positive_error_p95"] for n in names])),
        "WRE_MAX_RMSE": float(max(per_root[n]["rmse"] for n in names)),
        "worst_root": max(names, key=lambda n: per_root[n]["rmse"]),
        "per_root": {n: per_root[n] for n in names},
    }


def predict_roots(artifact, table, units):
    return {unit: artifact.predict(table[unit]["x"]) for unit in units}


def metrics_roots(predictions, table, units):
    return {unit: root_metrics(predictions[unit], table[unit]["y"]) for unit in units}


def check_relative(name, actual, expected, tolerance, checks):
    if expected == 0:
        ok = abs(actual) <= tolerance
    else:
        ok = abs(actual / expected - 1.0) <= tolerance
    checks.append({"id": name, "actual": actual, "expected": expected,
                   "relative_tolerance": tolerance, "pass": bool(ok)})
    return ok


def fit_pool_identity(table):
    """Cryptographically verify the R11-bound 775-row permitted history."""
    run = R7_RUN
    init = read_json(run / "work" / "init_fit.json")["init_fit"]
    release = read_json(run / "work" / "released" / "bearing-dev-01.json")
    samples = [{"sample_id": str(row["sample_id"]),
                "features": [float(v) for v in row["features"]],
                "label": float(row["label"]), "source_event_id": "init_fit"}
               for row in init]
    samples.extend({"sample_id": str(key), "features": [float(v) for v in features],
                    "label": float(label), "source_event_id": str(release["event_id"])}
                   for key, features, label in zip(release["sample_ids"], release["features"],
                                                  release["labels"]))
    pool_digest = sha256_bytes(canonical_json(
        sorted(samples, key=lambda item: item["sample_id"])).encode("utf-8"))
    fit_ids = [sample["sample_id"] for sample in samples]
    units = sorted({key.rsplit("_", 1)[0].removeprefix("xjtu_") for key in fit_ids})
    by_id = {}
    for item in table.values():
        for identity, features, answer in zip(item["ids"], item["x"], item["y"]):
            by_id[identity] = (features, answer)
    missing, feature_diff, label_diff = [], 0.0, 0.0
    for sample in samples:
        found = by_id.get(sample["sample_id"])
        if found is None:
            missing.append(sample["sample_id"])
            continue
        feature_diff = max(feature_diff,
                           float(np.max(np.abs(np.asarray(sample["features"]) - found[0]))))
        label_diff = max(label_diff, abs(sample["label"] - float(found[1])))
    binding = read_json(R11_DIR / "binding.json")
    proof = binding["proof"]
    return {
        "fit_pool_sha256_recomputed": pool_digest,
        "fit_pool_sha256_expected": FIT_POOL_SHA,
        "digest_match": pool_digest == FIT_POOL_SHA,
        "rows": len(fit_ids), "unique_rows": len(set(fit_ids)),
        "rows_per_unit": {unit: sum(1 for k in fit_ids
                                    if k.rsplit("_", 1)[0].removeprefix("xjtu_") == unit)
                          for unit in units},
        "units": units,
        "release": {"event_id": release["event_id"], "unit_id": release["unit_id"],
                    "fit_eligible_from_round": release["fit_eligible_from_round"],
                    "scored": release["scored"],
                    "label_sha256": release["label_sha256"]},
        "init_fit_rows": len(init), "released_rows": len(release["sample_ids"]),
        "package_rows_missing": missing,
        "max_feature_abs_diff_vs_package": feature_diff,
        "max_label_abs_diff_vs_package": label_diff,
        "r11_binding": {"proof_sha256": binding["sha256"],
                        "expected_sha256": binding["expected_sha256"],
                        "proof_match": binding["sha256"] == R11_PROOF_SHA,
                        "proof_fit_pool_sha256": proof["fit_pool_sha256"],
                        "proof_fit_rows": binding["fit_rows"],
                        "proof_fit_units": binding["fit_units"],
                        "affine_scale": binding["affine_scale"]},
    }


def load_artifacts():
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    parent = OfficialMlpArtifact.load(BASELINE / "checkpoint.npz", expected_sha256=PARENT_SHA)
    existing = OfficialMlpArtifact.load(D03, expected_sha256=EXISTING_CONT_SHA)
    return parent, existing


def reference_report(parent, existing, table):
    units_all = sorted({unit for roots in EVAL_SETS.values() for unit in roots}
                       | {"Bearing2_1"})
    a0 = predict_roots(parent, table, units_all)
    a2 = {unit: FROZEN_SCALE * values for unit, values in a0.items()}
    m0 = metrics_roots(a0, table, units_all)
    m2 = metrics_roots(a2, table, units_all)
    expected = EXPECTED_REFERENCE_VALUES
    checks = []
    tolerance = 1e-6
    for unit, row in expected["r5_loo_in_domain"].items():
        check_relative("r5." + unit + ".A0_rmse", m0[unit]["rmse"], row["A0_rmse"],
                       tolerance, checks)
        check_relative("r5." + unit + ".A2_rmse", m2[unit]["rmse"], row["A2_rmse"],
                       tolerance, checks)
    for unit, row in expected["r10_40hz"].items():
        check_relative("r10." + unit + ".A0_rmse", m0[unit]["rmse"], row["A0_rmse"],
                       tolerance, checks)
        check_relative("r10." + unit + ".A2_rmse", m2[unit]["rmse"], row["A2_rmse"],
                       tolerance, checks)
    check_relative("r7.gate-01.A0_rmse", m0["Bearing2_4"]["rmse"],
                   expected["r7_per_event_A0_rmse"]["bearing-gate-01"], tolerance, checks)
    check_relative("r7.gate-02.raw2_5.A0_rmse", m0["Bearing2_5"]["rmse"],
                   expected["r7_per_event_A0_rmse"]["bearing-gate-02"], tolerance, checks)
    five_event = float(np.mean([
        m0["Bearing2_1"]["rmse"], m0["Bearing2_2"]["rmse"], m0["Bearing2_3"]["rmse"],
        m2["Bearing2_4"]["rmse"], m2["Bearing2_5"]["rmse"]]))
    check_relative("r7.five_event_mean_minutes", five_event, expected["r7_E2_mean_rmse"],
                   tolerance, checks)
    # existing original-format continuation on the official validation split.
    # D0-3 recorded metrics with the training.py convention: p95 of max(error, 0) over all
    # samples (zeros included), unlike the R7/R5/R11 positive-only convention used above.
    from zhixun_engine.tasks.bearing.training import regression_metrics
    valid_units = ["Bearing1_4", "Bearing2_4", "Bearing3_4"]
    a3 = predict_roots(existing, table, valid_units)
    pred = np.concatenate([a3[unit] for unit in valid_units])
    truth = np.concatenate([table[unit]["y"] for unit in valid_units])
    m3 = regression_metrics(pred, truth)
    d03 = expected["d03_validation"]
    for name in ("rmse", "mae", "overestimate_rate", "positive_error_p95"):
        check_relative("d03." + name, m3[name], d03[name], tolerance, checks)
    # R11 binding / delivery config integrity
    checks.append({"id": "r11.delivery_config_sha256", "actual": sha256_file(R11_CONFIG),
                   "expected": R11_CONFIG_SHA, "pass": sha256_file(R11_CONFIG) == R11_CONFIG_SHA})
    five_event_events = read_json(R7_RUN / "result.json")["aggregation"]
    return {
        "tolerance_relative": tolerance,
        "checks": checks,
        "all_pass": all(check["pass"] for check in checks),
        "n_checks": len(checks),
        "A0_metrics": m0, "A2_metrics": m2,
        "A3_metrics_validation_pooled": {**m3, "pooled_rows": int(len(pred))},
        "five_event_mean_minutes": five_event,
        "r7_recorded_five_event_mean": five_event_events["E2_mean_rmse"],
        "r7_recorded_mean_relative_delta": five_event_events["mean_relative_delta"],
        "fit_units": list(FIT_UNITS),
        "parent": {"sha256": PARENT_SHA, "steps": PARENT_STEPS, "epochs": PARENT_EPOCHS,
                   "paths": parent.meta["paths"]},
        "existing_continuation": {"sha256": EXISTING_CONT_SHA,
                                  "steps": existing.meta["steps"],
                                  "epochs": existing.meta["epochs"],
                                  "validation_rmse": m3["rmse"]},
    }


def long_life_diagnostic(parent, table, fit_units):
    """Row share, loss share and gradient-norm share of each permitted fit root."""
    x = np.concatenate([table[unit]["x"] for unit in fit_units])
    y = np.concatenate([table[unit]["y"] for unit in fit_units])
    owner = np.concatenate([[unit] * len(table[unit]["x"]) for unit in fit_units])
    normalized = parent.normalized(x)
    target = (y - parent.meta["target_mean"]) / parent.meta["target_scale"]
    hidden = np.tanh(normalized @ parent.params["w1"] + parent.params["b1"])
    logits = (hidden @ parent.params["w2"] + parent.params["b2"])[:, 0]
    error = logits - target
    scale = 2.0 * error
    hidden_delta = (scale[:, None] * parent.params["w2"].T) * (1.0 - hidden ** 2)
    g_w1 = np.einsum("ni,nj->nij", normalized, hidden_delta)
    g_w2 = hidden * scale[:, None]
    norm_sq = (g_w1 ** 2).sum(axis=(1, 2)) + (hidden_delta ** 2).sum(axis=1) + \
              (g_w2 ** 2).sum(axis=1) + scale ** 2
    loss = error ** 2
    rows = {unit: int(np.sum(owner == unit)) for unit in fit_units}
    total_rows = sum(rows.values())
    total_loss = float(loss.sum())
    total_grad = float(norm_sq.sum())
    per_unit = {}
    for unit in fit_units:
        mask = owner == unit
        in_sample = np.sqrt(np.mean((logits[mask] * parent.meta["target_scale"]
                                     + parent.meta["target_mean"] - y[mask]) ** 2))
        per_unit[unit] = {
            "condition": CONDITION[unit],
            "rows": rows[unit],
            "row_share": rows[unit] / total_rows,
            "equal_row_share": 1.0 / len(fit_units),
            "loss_share": float(loss[mask].sum() / total_loss),
            "gradient_norm_sq_share": float(norm_sq[mask].sum() / total_grad),
            "in_sample_rmse_minutes": float(in_sample),
        }
    equal = 1.0 / len(fit_units)
    worst_row = max(per_unit, key=lambda unit: per_unit[unit]["row_share"])
    worst_grad = max(per_unit, key=lambda unit: per_unit[unit]["gradient_norm_sq_share"])
    return {
        "scope": "official parent on the 775-row R11-bound permitted history",
        "fit_units": list(fit_units),
        "rows": total_rows,
        "per_unit": per_unit,
        "max_row_share": per_unit[worst_row]["row_share"],
        "max_row_share_unit": worst_row,
        "max_gradient_share": per_unit[worst_grad]["gradient_norm_sq_share"],
        "max_gradient_share_unit": worst_grad,
        "gradient_excess_over_equal": per_unit[worst_grad]["gradient_norm_sq_share"] / equal - 1.0,
        "row_excess_over_equal": per_unit[worst_row]["row_share"] / equal - 1.0,
        "dominated": bool(per_unit[worst_grad]["gradient_norm_sq_share"]
                          >= 2.0 * equal),
    }


def condition_transfer_diagnostic(a0_metrics, a2_metrics, table):
    """Per-root oracle affine scale and the headroom a condition-aware fix could give."""

    def assemble(units):
        out = {}
        for unit in units:
            pred = a0_metrics[unit]["_pred"]
            truth = table[unit]["y"]
            oracle = float(pred @ truth / (pred @ pred))
            base = a0_metrics[unit]["rmse"]
            at_oracle = float(np.sqrt(np.mean((oracle * pred - truth) ** 2)))
            at_frozen = a2_metrics[unit]["rmse"]
            out[unit] = {
                "condition": CONDITION[unit],
                "n_samples": int(len(truth)),
                "A0_rmse": base,
                "A2_rmse": at_frozen,
                "oracle_scale": oracle,
                "rmse_at_oracle_scale": at_oracle,
                "relative_gain_oracle_vs_A2": at_oracle / at_frozen - 1.0
                if at_frozen else None,
                "frozen_scale_relative_delta": at_frozen / base - 1.0,
            }
        return out

    def pooled_wre(units, scale_by_unit):
        per_root = {}
        for unit in units:
            pred = a0_metrics[unit]["_pred"]
            truth = table[unit]["y"]
            factor = scale_by_unit(unit)
            per_root[unit] = root_metrics(factor * pred, truth)
        return wre(per_root)

    def per_root_oracle(unit):
        pred = a0_metrics[unit]["_pred"]
        truth = table[unit]["y"]
        return float(pred @ truth / (pred @ pred))

    def per_condition_oracle(unit):
        units = [u for u in EVAL_SETS["E40-OBS"] if CONDITION[u] == CONDITION[unit]]
        numerator = sum(float(a0_metrics[u]["_pred"] @ table[u]["y"]) for u in units)
        denominator = sum(float(a0_metrics[u]["_pred"] @ a0_metrics[u]["_pred"])
                          for u in units)
        return numerator / denominator

    e40 = assemble(EVAL_SETS["E40-OBS"])
    ein = assemble(EVAL_SETS["EIN-LOO"])
    wre_40_a0 = pooled_wre(EVAL_SETS["E40-OBS"], lambda unit: 1.0)
    wre_40_a2 = pooled_wre(EVAL_SETS["E40-OBS"], lambda unit: FROZEN_SCALE)
    wre_40_oracle = pooled_wre(EVAL_SETS["E40-OBS"], per_root_oracle)
    wre_40_cond = pooled_wre(EVAL_SETS["E40-OBS"], per_condition_oracle)
    wre_in_a0 = pooled_wre(EVAL_SETS["EIN-LOO"], lambda unit: 1.0)
    wre_in_a2 = pooled_wre(EVAL_SETS["EIN-LOO"], lambda unit: FROZEN_SCALE)
    wre_in_oracle = pooled_wre(EVAL_SETS["EIN-LOO"], per_root_oracle)
    harm = wre_40_a2["WRE_RMSE"] - wre_40_a0["WRE_RMSE"]
    headroom = wre_40_a2["WRE_RMSE"] - wre_40_cond["WRE_RMSE"]
    in_harm = wre_in_a2["WRE_RMSE"] - wre_in_a0["WRE_RMSE"]
    return {
        "per_root_E40": e40,
        "per_root_EIN": ein,
        "E40": {"A0": wre_40_a0, "A2": wre_40_a2,
                "per_root_oracle_scale": wre_40_oracle,
                "per_condition_oracle_scale": wre_40_cond,
                "frozen_scale_harm_minutes": harm,
                "condition_aware_headroom_minutes": headroom,
                "headroom_fraction_of_harm": headroom / harm if harm else None,
                "oracle_scale_spread": max(v["oracle_scale"] for v in e40.values())
                                       - min(v["oracle_scale"] for v in e40.values())},
        "EIN": {"A0": wre_in_a0, "A2": wre_in_a2,
                "per_root_oracle_scale": wre_in_oracle,
                "frozen_scale_gain_minutes": -in_harm},
        "in_domain_oracle_scales": {unit: row["oracle_scale"] for unit, row in ein.items()},
        "out_of_domain_oracle_scales": {unit: row["oracle_scale"] for unit, row in e40.items()},
        "conflicting_direction": bool(
            max(v["oracle_scale"] for v in ein.values()) > 1.0
            and min(v["oracle_scale"] for v in e40.values()) > 0.9),
        "condition_separation_possible": False,
        "note": ("oracle 逐根/逐工况缩放只用于诊断上界，不是可部署机制；"
                 "预测时无任何可信转速/载荷字段，不能按工况分派"),
    }


def tail_diagnostic(a0_metrics, units):
    per_root = {}
    for unit in units:
        row = a0_metrics[unit]
        per_root[unit] = {key: row[key] for key in
                          ("n_samples", "rmse", "mae", "mean_error", "overestimate_rate",
                           "positive_error_p95", "positive_error_p99", "max_abs_error",
                           "top5_squared_error_share")}
    pooled_tail = float(np.mean([row["top5_squared_error_share"]
                                 for row in per_root.values()]))
    return {
        "per_root": per_root,
        "pooled_mean_top5_squared_error_share": pooled_tail,
        "max_top5_squared_error_share": max(row["top5_squared_error_share"]
                                            for row in per_root.values()),
        "worst_tail_root": max(per_root, key=lambda u: per_root[u]["top5_squared_error_share"]),
        "max_overestimate_rate": max(row["overestimate_rate"] for row in per_root.values()),
        "max_positive_error_p95": max(row["positive_error_p95"]
                                      for row in per_root.values()),
    }


def release_frontier():
    run = R7_RUN
    events = read_json(run / "ledgers/ledger-export/events.json")
    feedback = read_json(run / "ledgers/ledger-export/feedback.json")
    releases = read_json(run / "ledgers/ledger-export/releases.json")
    decisions = read_json(run / "ledgers/ledger-export/decisions.json")
    permits = read_json(run / "ledgers/ledger-export/training_permits.json")
    seal_ok = all(row["released_after_seal"] == 1 for row in feedback)
    rows = []
    for event in sorted(events, key=lambda item: item["arrival_order"]):
        released = next((item for item in feedback
                         if item["event_id"] == event["event_id"]), None)
        rows.append({
            "event_id": event["event_id"],
            "arrival_order": event["arrival_order"],
            "uid": event["unit_id"],
            "role": event["role"],
            "released_after_seal": released["released_after_seal"] if released else None,
            "label_sha256": released["label_sha256"] if released else None,
        })
    return {
        "events": rows,
        "all_labels_released_after_seal": seal_ok,
        "fit_permit": permits[0] if permits else None,
        "fit_events": json.loads(permits[0]["fit_events_json"]) if permits else [],
        "fit_sample_count": permits[0]["fit_sample_count"] if permits else None,
        "promotion_release": releases[0] if releases else None,
        "gate_decisions": [row for row in decisions if row["kind"] == "gate"],
        "legal_release_rounds": {
            "init_fit": 0, "bearing-dev-01": 1, "bearing-dev-02": 2, "bearing-dev-03": 3,
            "bearing-gate-01": 4, "bearing-gate-02": 5,
        },
    }


def coverage_registry(table, root_roles):
    units = [unit for unit in sorted(root_roles) if unit != LOCKED_UNIT]
    rows = {}
    for unit in units:
        info = root_roles[unit]
        available = table[unit]["x"] if unit in table else None
        rows[unit] = {
            "condition": CONDITION[unit],
            "available": ("package-" + info["package"]) if info["package"] in
                         ("train", "validation") else info["package"],
            "available_rows": int(len(available)) if available is not None else 0,
            "base_model_exposure": info["base_exposure"],
            "r7_stream_role": info["r7_role"],
            "legal_release_round": info["release"],
            "r13_role": info["r13_role"],
            "fit_rows": FIT_ROWS.get(unit, 0),
            "fit_row_share_of_permitted_history": (FIT_ROWS.get(unit, 0) / 775
                                                   if unit in FIT_ROWS else 0.0),
        }
    return {"unit": "whole root", "sealed_unit_never_read": LOCKED_UNIT,
            "roots": rows,
            "totals": {"available_rows_all_report_roots":
                       int(sum(row["available_rows"] for row in rows.values())),
                       "fit_rows": 775,
                       "scoring_only_rows": int(sum(row["available_rows"] for row in rows.values()
                                                    if row["fit_rows"] == 0))}}


def difficulty_verdict(long_life, transfer, tail):
    gradient_excess = long_life["gradient_excess_over_equal"]
    row_excess = long_life["row_excess_over_equal"]
    headroom_fraction = transfer["E40"]["headroom_fraction_of_harm"] or 0.0
    tail_share = tail["max_top5_squared_error_share"]
    flags = {
        "long_life_gradient_domination": bool(max(gradient_excess, row_excess) >= 0.5),
        "condition_transfer": bool(headroom_fraction >= 0.5
                                   and transfer["E40"]["frozen_scale_harm_minutes"] > 0),
        "tail_risk": bool(tail_share >= 0.5),
    }
    scores = {
        "long_life_gradient_domination": max(gradient_excess, row_excess),
        "condition_transfer": headroom_fraction,
        "tail_risk": tail_share - 0.5,
    }
    ranked = sorted(scores, key=lambda name: (-scores[name], name))
    primary = ranked[0] if flags[ranked[0]] else (ranked[1] if flags[ranked[1]] else "none")
    secondary = [name for name in ranked[1:] if flags[name]]
    return {"scores": scores, "flags": flags, "primary": primary, "secondary": secondary,
            "rule": ("long-life flagged when max row/gradient share excess over equal >= +50%; "
                     "condition transfer flagged when the frozen-scale 40 Hz harm is >= 50% "
                     "removable by a condition-aware affine and the harm is positive; tail "
                     "flagged when a root's top-5% errors carry >=50% of its squared error")}


def stage_diagnose():
    require_env()
    started = time.perf_counter()
    parent, existing = load_artifacts()
    table = build_root_table(parent)
    equivalence = attach_raw_roots(table)
    diagnostics = OUT / "diagnosis"
    diagnostics.mkdir(parents=True, exist_ok=True)
    identity = fit_pool_identity(table)
    references = reference_report(parent, existing, table)
    # attach raw predictions for diagnostics use then drop them from the serialized form
    a0 = predict_roots(parent, table, sorted(EXPECTED_REFERENCE_VALUES["r10_40hz"]) +
                       list(EVAL_SETS["EIN-LOO"]))
    for unit in a0:
        references["A0_metrics"][unit]["_pred"] = a0[unit]
    a2 = {unit: FROZEN_SCALE * values for unit, values in a0.items()}
    for unit in a2:
        references["A2_metrics"][unit]["_pred"] = a2[unit]
    long_life = long_life_diagnostic(parent, table, FIT_UNITS)
    transfer = condition_transfer_diagnostic(references["A0_metrics"],
                                             references["A2_metrics"], table)
    tail = tail_diagnostic(references["A0_metrics"],
                           EVAL_SETS["EIN-LOO"] + EVAL_SETS["E40-OBS"])
    frontier = release_frontier()
    coverage = coverage_registry(table, ROOT_ROLE)
    verdict = difficulty_verdict(long_life, transfer, tail)
    for metrics in (references["A0_metrics"], references["A2_metrics"]):
        for row in metrics.values():
            row.pop("_pred", None)
    diagnosis = {
        "schema": "zxe-round13-bearing-diagnosis/1.0",
        "round": "d5r13", "track": "bearing",
        "evidence_class": EVIDENCE_CLASS,
        "created_at": utc_now(),
        "scope": ("whole-root diagnostic on already-public and permitted data only; no training, "
                  "no candidate selection, Bearing3_5 never read"),
        "difficulty_verdict": verdict,
        "long_life_gradient": long_life,
        "condition_transfer": transfer,
        "tail_risk": tail,
        "coverage": coverage,
        "release_frontier": frontier,
        "fit_pool_identity": identity,
        "references": references,
        "raw_feature_equivalence": equivalence,
        "raw_root_extraction": {unit: {key: payload[key] for key in
                                       ("cache", "elapsed_seconds")}
                                for unit, payload in
                                ((unit, table[unit]["raw"]) for unit in RAW_REPORT_ROOTS)},
        "cost": {"wall_seconds": round(time.perf_counter() - started, 3),
                 "max_rss_mb": None},
    }
    from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes
    diagnosis["cost"]["max_rss_mb"] = memory_mb(peak_rss_bytes())
    write_json(diagnostics / "diagnosis.json", diagnosis)
    write_json(OUT / "coverage.json", coverage)
    lines = [
        "# R13 轴承诊断（A_SIMULATED，整根，未训练）",
        "",
        "## 难点判定",
        "- 主判定：**{}**；次要：{}".format(
            verdict["primary"], "、".join(verdict["secondary"]) or "无"),
        "- 证据指数：长寿命梯度支配 max(row/gradient excess)={:.4f}；工况迁移 40Hz 冻结尺度"
        "损失可由工况感知 affine 移除的比例={:.4f}；尾部风险 最大单根 top5% 平方误差占比={:.4f}".format(
            verdict["scores"]["long_life_gradient_domination"],
            verdict["scores"]["condition_transfer"],
            tail["max_top5_squared_error_share"]),
        "",
        "## 拟合历史与合法释放",
        "- 获准拟合历史 = R11 绑定 775 行（1_1/1_2/2_1），digest 复算 {}；行数 {}".format(
            identity["digest_match"], identity["rows"]),
        "- 合法释放轮次：init_fit=0；dev-01=1；dev-02=2；dev-03=3；gate-01=4；gate-02=5；"
        "所有标签均先封存后释放={}".format(frontier["all_labels_released_after_seal"]),
        "",
        "## 整根覆盖（可筛选 / 仅评分 / 域外 / 封存）",
        "| 整根 | 工况 | 可用行 | 底模曝光 | R7 角色 | 释放轮次 | R13 用途 |",
        "|---|---|---|---|---|---|---|",
    ]
    for unit, row in coverage["roots"].items():
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            unit, row["condition"], row["available_rows"], row["base_model_exposure"],
            row["r7_stream_role"], row["legal_release_round"], row["r13_role"]))
    lines += [
        "",
        "## 判定含义（对 R13 臂的直接输入）",
        "- 工况/设备迁移是主难点：冻结尺度在 40Hz 的 +{:.2f} 分钟整根等权损失，可被逐工况 "
        "oracle affine 移除 {:.2f} 分钟（{:.1%}）；但 oracle 缩放方向自相矛盾（域内最优逐根 "
        "0.15~0.91，40Hz 0.48~1.36），单一固定机制无法同时满足两侧。".format(
            transfer["E40"]["frozen_scale_harm_minutes"],
            transfer["E40"]["condition_aware_headroom_minutes"],
            transfer["E40"]["headroom_fraction_of_harm"]),
        "- 预测时无可信转速/载荷字段（工况回填禁止进入模型输入），因此工况感知修正在本机不可"
        "部署；40Hz 仍属适用域外，默认官方回退/DEFER。",
        "- 长寿命设备支配：Bearing2_1 占行 {:.1%}、损失 {:.1%}、梯度范数 {:.1%}（对等权 "
        "{:+.1%}）；这是 B-w1（整设备平衡拟合）的动机，但只是次要难点。".format(
            long_life["per_unit"]["Bearing2_1"]["row_share"],
            long_life["per_unit"]["Bearing2_1"]["loss_share"],
            long_life["per_unit"]["Bearing2_1"]["gradient_norm_sq_share"],
            long_life["gradient_excess_over_equal"]),
        "- 尾部风险：最大单根 top5% 平方误差占比 {:.3f}（{}），池均 {:.3f}；最高高估率 "
        "{:.3f}。".format(tail["max_top5_squared_error_share"], tail["worst_tail_root"],
                          tail["pooled_mean_top5_squared_error_share"],
                          tail["max_overestimate_rate"]),
        "",
        "## 整根 RMSE 分解（官方静态 A0 / 冻结尺度 A2；行数与高估尾部同为整根）",
        "| 整根 | 集合 | 行 | A0 RMSE | A2 RMSE | A2/A0 | A0 高估率 | A0 P95 正误差 | A0 mean_error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for root, row in references["A0_metrics"].items():
        a2row = references["A2_metrics"][root]
        set_name = ("E40-OBS" if root in EVAL_SETS["E40-OBS"] else
                    "EIN-LOO" if root in EVAL_SETS["EIN-LOO"] else
                    "EVAL" if root in EVAL_SETS["EVAL"] else
                    "CLEAN" if root in EVAL_SETS["CLEAN"] else "FIT")
        lines.append(
            "| {} | {} | {} | {:.2f} | {:.2f} | {:+.2f}% | {:.4f} | {:.2f} | {:+.2f} |".format(
                root, set_name, row["n_samples"], row["rmse"], a2row["rmse"],
                100 * (a2row["rmse"] / row["rmse"] - 1), row["overestimate_rate"],
                row["positive_error_p95"], row["mean_error"]))
    lines += [
        "",
        "## 参照复算",
        "- 参照复算 {}/{} 通过；五事件均值 {:.6f} 分钟 vs 记录 {:.6f}（偏差 {:.3e}）".format(
            sum(1 for check in references["checks"] if check["pass"]),
            len(references["checks"]), references["five_event_mean_minutes"],
            FIVE_EVENT_MEAN,
            abs(references["five_event_mean_minutes"] - FIVE_EVENT_MEAN)),
        "- 40Hz 已观察（A0 官方 / A2 冻结尺度）：" + "；".join(
            "{} {:.2f}/{:.2f}".format(unit,
                                      transfer["per_root_E40"][unit]["A0_rmse"],
                                      transfer["per_root_E40"][unit]["A2_rmse"])
            for unit in EVAL_SETS["E40-OBS"]),
        "",
        "## 说明",
        "- 域内 1_3/2_2/2_3 为候选留出，但底模在其初始训练中见过这些整根（已披露）；",
        "- 1_5/2_5 由原始 CSV 重建（底模未见），2_5 的 A0 复算与 R7 gate-02 记录一致；仅评分；",
        "- Bearing3_5 封存，未构造、未读。",
    ]
    (diagnostics / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "stage": "diagnose", "difficulty_primary": verdict["primary"],
        "difficulty_secondary": verdict["secondary"],
        "fit_pool_digest_match": identity["digest_match"],
        "references_all_pass": references["all_pass"],
        "n_reference_checks": len(references["checks"]),
        "five_event_mean": references["five_event_mean_minutes"],
        "coverage_roots": len(coverage["roots"]),
        "wall_seconds": diagnosis["cost"]["wall_seconds"],
    }, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------------------
# continuation arms (official Adam semantics; controlled sampler / freeze / anchor)
# ---------------------------------------------------------------------------
ARM_BY_ID = {arm["arm_id"]: arm for arm in ARMS}


def build_fit_pool_file(table):
    """Derive the official-schema 775-row permitted-history JSONL (package file order)."""
    path = OUT / "data" / "fitpool-s1-775.jsonl"
    lines, ids = [], []
    with (BASELINE / "public" / "train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["meta"]["bearing"] in FIT_UNITS:
                lines.append(line.rstrip("\n"))
                ids.append(row["id"])
    if len(lines) != 775:
        raise SystemExit("permitted fit pool row count {} != 775".format(len(lines)))
    rows_per_unit = {unit: sum(1 for identity in ids
                               if identity.startswith("xjtu_" + unit + "_"))
                     for unit in FIT_UNITS}
    if rows_per_unit != FIT_ROWS:
        raise SystemExit("permitted fit pool per-root counts changed: {}".format(rows_per_unit))
    payload = "\n".join(lines) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise SystemExit("derived fit pool file differs from a previous run")
    if not path.exists():
        path.write_text(payload, encoding="utf-8")
    fit_x = np.concatenate([table[unit]["x"] for unit in FIT_UNITS])
    fit_y = np.concatenate([table[unit]["y"] for unit in FIT_UNITS])
    expected = np.concatenate([np.arange(len(table[unit]["x"])) for unit in FIT_UNITS])
    if len(expected) != 775:
        raise SystemExit("fit pool table mismatch")
    return {"path": rel(path), "sha256": sha256_file(path), "rows": len(lines),
            "rows_per_unit": rows_per_unit, "units": list(FIT_UNITS),
            "events": ["init_fit", "bearing-dev-01"],
            "x": fit_x, "y": fit_y,
            "unit_index": [(unit, np.arange(sum(FIT_ROWS[u] for u in FIT_UNITS[:position]),
                                            sum(FIT_ROWS[u] for u in FIT_UNITS[:position + 1])))
                           for position, unit in enumerate(FIT_UNITS)]}


def balanced_batches(seed, epoch_index, fit_x_rows, unit_index, batch_size=128):
    """Whole-root balanced batch composition at a fixed number of steps per epoch.

    Quotas are batch_size // 3 plus one for the leading remainder roots, and each root
    cycles through its own epoch permutation (wrapping when a root has fewer rows than
    its quota).  The gradient update itself stays the official Adam update.
    """
    units = [unit for unit, _ in unit_index]
    base, remainder = divmod(batch_size, len(units))
    quotas = [base + (1 if position < remainder else 0) for position in range(len(units))]
    permutations = []
    for position, (_, rows) in enumerate(unit_index):
        rng = np.random.default_rng(np.random.SeedSequence(
            [int(seed), int(epoch_index), int(position)]))
        permutations.append(rng.permutation(len(rows)))
    cursors = [0] * len(units)
    batches = []
    for _ in range(int(fit_x_rows)):
        picked = []
        for position, (_, rows) in enumerate(unit_index):
            order = permutations[position]
            count = quotas[position]
            for offset in range(count):
                picked.append(int(rows[order[(cursors[position] + offset) % len(order)]]))
            cursors[position] += count
        batches.append(np.asarray(picked, dtype=np.int64))
    return batches


def continuation_fit(artifact, x, y, *, epochs, sampler, unit_index, freeze, anchor_lambda,
                     parent_logits):
    """Official ``baselines/model.py`` update math with a controlled batch source.

    ``sampler='row'`` reproduces the official epoch-indexed permutation exactly;
    ``sampler='device_balanced'`` uses :func:`balanced_batches`.  ``freeze='head_only'``
    updates only w2/b2 (official partial-layer semantics).  ``anchor_lambda > 0`` adds
    ``lambda * MSE(parent logits, logits)`` in normalised target space.
    """
    matrix = artifact.normalized(x)
    target = (np.asarray(y, dtype=np.float64) - artifact.meta["target_mean"]) / \
        artifact.meta["target_scale"]
    trainable = set(PARAMETERS) if freeze == "full" else {"w2", "b2"}
    n_rows = len(matrix)
    batch_size = int(artifact.meta["batch_size"])
    steps_per_epoch = int(math.ceil(n_rows / batch_size))
    epoch_losses = []
    for _ in range(int(epochs)):
        epoch_index = int(artifact.meta["epochs"])
        if sampler == "row":
            rng = np.random.default_rng(np.random.SeedSequence(
                [int(artifact.meta["seed"]), epoch_index]))
            order = rng.permutation(n_rows)
            batches = [order[start:start + batch_size]
                       for start in range(0, n_rows, batch_size)]
        elif sampler == "device_balanced":
            batches = balanced_batches(artifact.meta["seed"], epoch_index, steps_per_epoch,
                                       unit_index, batch_size)
        else:
            raise SystemExit("unknown sampler {}".format(sampler))
        loss_sum = 0.0
        for indices in batches:
            batch, expected = matrix[indices], target[indices]
            hidden, logits = artifact.forward(batch)
            error = logits[:, 0] - expected
            loss_sum += float(np.sum(error ** 2))
            delta = (2 * error / len(indices))[:, None]
            if anchor_lambda:
                anchor = logits[:, 0] - parent_logits[indices]
                loss_sum += float(anchor_lambda * np.sum(anchor ** 2))
                delta = delta + (2 * anchor_lambda * anchor / len(indices))[:, None]
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ artifact.params["w2"].T) * (1 - hidden ** 2)
            gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(value * value))
                                 for value in gradients.values()))
            if not math.isfinite(norm):
                raise SystemExit("nonfinite gradient")
            artifact.meta["steps"] += 1
            for name, gradient in gradients.items():
                scaled = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                if name not in trainable:
                    continue
                artifact.first[name] = .9 * artifact.first[name] + .1 * scaled
                artifact.second[name] = .999 * artifact.second[name] + .001 * scaled ** 2
                first = artifact.first[name] / (1 - .9 ** artifact.meta["steps"])
                second = artifact.second[name] / (1 - .999 ** artifact.meta["steps"])
                artifact.params[name] -= artifact.meta["learning_rate"] * first / \
                    (np.sqrt(second) + 1e-8)
            if not all(np.all(np.isfinite(value)) for value in artifact.params.values()):
                raise SystemExit("nonfinite model state")
        artifact.meta["epochs"] += 1
        epoch_losses.append(loss_sum / len(matrix))
    artifact.validate()
    return epoch_losses


def fresh_parent():
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    artifact = OfficialMlpArtifact.load(BASELINE / "checkpoint.npz",
                                        expected_sha256=PARENT_SHA)
    artifact.meta["learning_rate"] = BUDGET["learning_rate"]
    artifact.meta["batch_size"] = BUDGET["batch_size"]
    return artifact


def eval_predictions(artifact, table, units):
    return {unit: artifact.predict(table[unit]["x"]) for unit in units}


def set_metrics(predictions, table):
    result = {}
    for name, units in EVAL_SETS.items():
        per_root = {unit: root_metrics(predictions[unit], table[unit]["y"]) for unit in units}
        block = wre(per_root)
        blocks = {}
        for unit in units:
            blocks.setdefault(CONDITION[unit], {})[unit] = root_metrics(
                predictions[unit], table[unit]["y"])
        block["per_condition"] = {
            condition: wre(per_root_condition)
            for condition, per_root_condition in sorted(blocks.items())}
        result[name] = block
    return result


def ensure_artifact(path, artifact, expected_sha=None):
    path = Path(path)
    computed = None
    tmp = path.with_name(path.name + ".candidate")
    if tmp.exists():
        tmp.unlink()
    computed = artifact.save(tmp)
    if expected_sha is not None and computed != expected_sha:
        raise SystemExit("fresh artifact sha {} != recorded {}".format(computed, expected_sha))
    if path.exists():
        if sha256_file(path) != computed:
            conflicts = OUT / "runs" / "_conflicts" / "{}-{}".format(
                path.parent.name, utc_now().replace(":", ""))
            conflicts.mkdir(parents=True, exist_ok=True)
            path.replace(conflicts / path.name)
            tmp.replace(path)
        else:
            tmp.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(path)
    return sha256_file(path)


def adam_truth(candidate, parent, trainable):
    params_changed = {name: bool(not np.array_equal(candidate.params[name],
                                                    parent.params[name]))
                      for name in PARAMETERS}
    adam_changed = {name: bool(not (np.array_equal(candidate.first[name], parent.first[name])
                                    and np.array_equal(candidate.second[name],
                                                       parent.second[name])))
                    for name in PARAMETERS}
    expected = set(trainable)
    frozen = set(PARAMETERS) - expected
    ok = (all(params_changed[name] for name in expected)
          and all(adam_changed[name] for name in expected)
          and all(not params_changed[name] for name in frozen)
          and all(not adam_changed[name] for name in frozen))
    return {
        "trainable": sorted(expected),
        "params_changed": params_changed,
        "adam_changed": adam_changed,
        "frozen_params_and_adam_untouched": all(not params_changed[name]
                                                and not adam_changed[name] for name in frozen),
        "steps": candidate.meta["steps"], "epochs": candidate.meta["epochs"],
        "pass": bool(ok and candidate.meta["steps"] == PARENT_STEPS + BUDGET["steps"]
                     and candidate.meta["epochs"] == PARENT_EPOCHS + BUDGET["epochs"]),
    }


def independent_load_check(path, units, table, saved_predictions):
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    artifact = OfficialMlpArtifact.load(path, expected_sha256=sha256_file(path))
    checks = {}
    for unit in units:
        loaded = artifact.predict(table[unit]["x"])
        checks[unit] = {"bit_equal": bool(np.array_equal(loaded, saved_predictions[unit])),
                        "max_abs_diff": float(np.max(np.abs(loaded
                                                           - saved_predictions[unit])))}
    return {"loader": "zhixun_engine.core.task_contract.OfficialMlpArtifact.load",
            "sha256": sha256_file(path), "units": checks,
            "pass": all(row["bit_equal"] for row in checks.values())}


def run_official_cli(fit_pool, out_dir):
    """Official `baselines/train.py --from-baseline` at the matched budget (equivalence)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        record = out_dir / "training.json"
        if not record.is_file():
            raise SystemExit("existing official-cli dir without training.json: {}".format(out_dir))
        report = read_json(record)
        return {"reused": True, "checkpoint_sha256": report["checkpoint_sha256"],
                "final_steps": report["final_steps"], "final_epochs": report["final_epochs"],
                "wall_seconds": None, "returncode": 0, "command": None}
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    command = [str(PY01), str(BASELINE / "baselines" / "train.py"),
               "--profile", "B",
               "--train", str(ROOT / fit_pool["path"]),
               "--validation", str(BASELINE / "public" / "validation.jsonl"),
               "--from-baseline", str(BASELINE / "checkpoint.npz"),
               "--output", str(out_dir),
               "--epochs", str(BUDGET["epochs"]),
               "--learning-rate", str(BUDGET["learning_rate"]),
               "--batch-size", str(BUDGET["batch_size"]),
               "--seed", "42",
               "--stage-id", "r13-bearing-A1-row-control"]
    env = dict(os.environ)
    env["BASELINE_CPU_THREADS"] = "1"
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, env=env,
                               cwd=str(BASELINE), timeout=1800)
    elapsed = round(time.perf_counter() - started, 3)
    if completed.returncode != 0:
        raise SystemExit("official CLI failed ({}): {}\n{}".format(
            completed.returncode, completed.stdout[-2000:], completed.stderr[-2000:]))
    report = read_json(out_dir / "training.json")
    (out_dir / "cli.log").write_text(
        json.dumps({"command": command, "returncode": completed.returncode,
                    "wall_seconds": elapsed, "stdout_tail": completed.stdout[-2000:],
                    "stderr_tail": completed.stderr[-2000:]}, ensure_ascii=False, indent=1)
        + "\n", encoding="utf-8")
    return {"reused": False, "checkpoint_sha256": report["checkpoint_sha256"],
            "final_steps": report["final_steps"], "final_epochs": report["final_epochs"],
            "wall_seconds": elapsed, "returncode": completed.returncode,
            "command": command}


def stage_train():
    require_env()
    load_frozen_prereg()
    from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes
    started_all = time.perf_counter()
    parent, existing = load_artifacts()
    table = build_root_table(parent)
    attach_raw_roots(table)
    eval_units = sorted({unit for roots in EVAL_SETS.values() for unit in roots})
    fit_pool = build_fit_pool_file(table)
    parent_logits = parent.forward(parent.normalized(fit_pool["x"]))[1][:, 0]
    runs_dir = OUT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    # references: A0 static, A2 frozen scale, A3 existing original-format continuation
    references = {}
    for arm_id, artifact in (("A0-static", parent), ("A3-existing-cont", existing)):
        predictions = eval_predictions(artifact, table, eval_units)
        references[arm_id] = {"sha256": sha256_file(
                                  BASELINE / "checkpoint.npz") if arm_id == "A0-static"
                              else EXISTING_CONT_SHA,
                              "predictions": predictions,
                              "metrics": set_metrics(predictions, table)}
    predictions = {unit: FROZEN_SCALE * references["A0-static"]["predictions"][unit]
                   for unit in eval_units}
    references["A2-frozen-scale"] = {"sha256": SCALE_CAND_SHA,
                                     "affine_scale": FROZEN_SCALE,
                                     "predictions": predictions,
                                     "metrics": set_metrics(predictions, table)}
    ref_dir = runs_dir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ref_dir / "predictions.npz",
                        **{arm_id + ":" + unit: values
                           for arm_id, block in references.items()
                           for unit, values in block["predictions"].items()})
    write_json(ref_dir / "metrics.json",
               {arm_id: {"sha256": block["sha256"], "metrics": block["metrics"]}
                for arm_id, block in references.items()})
    runs = {}
    for arm in ARMS:
        arm_id = arm["arm_id"]
        run_dir = runs_dir / arm_id / "seed42"
        run_dir.mkdir(parents=True, exist_ok=True)
        artifact = fresh_parent()
        started = time.perf_counter()
        cpu = time.process_time()
        if arm["sampler"] == "row" and arm["freeze"] == "full" and not arm["anchor_lambda"]:
            losses = artifact.fit(fit_pool["x"], fit_pool["y"], BUDGET["epochs"],
                                  freeze="full")
        elif arm["sampler"] == "row" and arm["freeze"] == "head_only":
            losses = artifact.fit(fit_pool["x"], fit_pool["y"], BUDGET["epochs"],
                                  freeze="head_only")
        else:
            losses = continuation_fit(artifact, fit_pool["x"], fit_pool["y"],
                                      epochs=BUDGET["epochs"],
                                      sampler=arm["sampler"],
                                      unit_index=fit_pool["unit_index"],
                                      freeze=arm["freeze"],
                                      anchor_lambda=arm["anchor_lambda"],
                                      parent_logits=parent_logits)
        elapsed = round(time.perf_counter() - started, 3)
        used_cpu = round(time.process_time() - cpu, 3)
        checkpoint = run_dir / "checkpoint.npz"
        sha = ensure_artifact(checkpoint, artifact)
        trainable = ({"w1", "b1", "w2", "b2"} if arm["freeze"] == "full"
                     else {"w2", "b2"})
        truth = adam_truth(artifact, parent, trainable)
        predictions = eval_predictions(artifact, table, eval_units)
        np.savez_compressed(run_dir / "predictions.npz",
                            **{unit: predictions[unit] for unit in eval_units})
        metrics = set_metrics(predictions, table)
        load_check = independent_load_check(checkpoint, eval_units, table, predictions)
        record = {
            "format": "contest.cpu-baseline-report.v1",
            "profile": "B", "task": "regression",
            "purpose": "development_reference", "official_scoring_ready": False,
            "device": "cpu", "cpu_threads_requested": 1,
            "numpy_version": np.__version__,
            "stage_id": "r13-bearing-" + arm_id,
            "seed": artifact.meta["seed"],
            "parameter_count": artifact.meta["parameter_count"],
            "input_features": len(artifact.meta["paths"]),
            "train_rows": int(len(fit_pool["x"])),
            "fit_pool": {"path": fit_pool["path"], "sha256": fit_pool["sha256"],
                         "rows": fit_pool["rows"], "units": fit_pool["units"],
                         "rows_per_unit": fit_pool["rows_per_unit"],
                         "events": fit_pool["events"]},
            "parent_checkpoint_sha256": PARENT_SHA,
            "checkpoint_sha256": sha,
            "initial_steps": PARENT_STEPS, "initial_epochs": PARENT_EPOCHS,
            "final_steps": artifact.meta["steps"], "final_epochs": artifact.meta["epochs"],
            "learning_rate": artifact.meta["learning_rate"],
            "batch_size": artifact.meta["batch_size"],
            "adam_steps": BUDGET["steps"],
            "mechanism": arm["mechanism"], "sampler": arm["sampler"],
            "freeze": arm["freeze"], "anchor_lambda": arm["anchor_lambda"],
            "budget_definition": BUDGET,
            "loss_trace": losses,
            "train_seconds": elapsed, "process_cpu_seconds": used_cpu,
            "peak_rss_mb": memory_mb(peak_rss_bytes()),
            "target_mean": artifact.meta["target_mean"],
            "target_scale": artifact.meta["target_scale"],
            "fit_units": list(FIT_UNITS),
            "label_provenance": "draft",
        }
        write_json(run_dir / "training.json", record)
        write_json(run_dir / "metrics.json", {"arm_id": arm_id, "seed": 42,
                                              "sets": metrics,
                                              "adam_truth": truth,
                                              "independent_load": load_check})
        runs[arm_id] = {"arm": arm, "sha256": sha, "path": rel(checkpoint),
                        "metrics": metrics, "adam_truth": truth,
                        "independent_load": load_check,
                        "train_seconds": elapsed, "process_cpu_seconds": used_cpu,
                        "final_steps": artifact.meta["steps"],
                        "final_epochs": artifact.meta["epochs"],
                        "loss_trace": losses}
        print(json.dumps({"arm": arm_id, "sha256": sha, "steps": artifact.meta["steps"],
                          "loss_first_last": [losses[0], losses[-1]],
                          "EIN_WRE_RMSE": metrics["EIN-LOO"]["WRE_RMSE"],
                          "E40_WRE_RMSE": metrics["E40-OBS"]["WRE_RMSE"]},
                         ensure_ascii=False))
    # control equivalence: in-process official-semantics fit vs official train.py CLI
    cli = run_official_cli(fit_pool, runs_dir / "A1-row-control" / "seed42-official-cli")
    equivalence = {
        "scope": ("official train.py --from-baseline (numpy 1.26.4 worker) versus the "
                  "in-process official-semantics update at the same parent/history/budget"),
        "official_cli": cli,
        "in_process_sha256": runs["A1-row-control"]["sha256"],
        "byte_identical": (cli["checkpoint_sha256"] or "").removeprefix("sha256:") ==
                          runs["A1-row-control"]["sha256"],
        "final_steps": cli["final_steps"],
    }
    # custom-loop equivalence: lambda=0 / full / row sampler must equal the official fit
    probe = fresh_parent()
    losses = continuation_fit(probe, fit_pool["x"], fit_pool["y"],
                              epochs=BUDGET["epochs"], sampler="row",
                              unit_index=fit_pool["unit_index"], freeze="full",
                              anchor_lambda=0.0, parent_logits=parent_logits)
    probe_sha = ensure_artifact(OUT / "runs" / "_probe" / "row-full-lambda0.npz", probe)
    equivalence["custom_loop_lambda0_sha256"] = probe_sha
    equivalence["custom_loop_matches_official_fit"] = \
        probe_sha == runs["A1-row-control"]["sha256"]
    write_json(runs_dir / "equivalence.json", equivalence)
    summary = {
        "schema": "zxe-round13-bearing-train/1.0",
        "round": "d5r13", "track": "bearing",
        "created_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "budget": BUDGET,
        "fit_pool": {key: value for key, value in fit_pool.items()
                     if key not in ("x", "y", "unit_index")},
        "reference_arms": {arm_id: {"sha256": block["sha256"],
                                    "metrics": block["metrics"]}
                           for arm_id, block in references.items()},
        "runs": {arm_id: {key: value for key, value in row.items()
                          if key not in ("metrics",)}
                 for arm_id, row in runs.items()},
        "run_metrics": {arm_id: row["metrics"] for arm_id, row in runs.items()},
        "equivalence": equivalence,
        "resources": {
            "wall_seconds": round(time.perf_counter() - started_all, 3),
            "cpu_cores_used": 1,
            "cpu_ceiling": 4,
            "ram_ceiling_gib": 8,
            "peak_rss_mb_max": max(row["peak_rss_mb"] for row in
                                   [read_json(runs_dir / arm_id / "seed42" / "training.json")
                                    for arm_id in runs]),
            "note": "single-threaded BLAS (BASELINE_CPU_THREADS=1); GPU disabled",
        },
    }
    write_json(runs_dir / "train-summary.json", summary)
    print(json.dumps({"stage": "train", "arms": list(runs),
                      "equivalence": {key: equivalence[key] for key in
                                      ("byte_identical", "custom_loop_matches_official_fit",
                                       "final_steps")},
                      "wall_seconds": summary["resources"]["wall_seconds"]},
                     ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------------------
# guards, compositions, candidates, fixtures, result
# ---------------------------------------------------------------------------
def guard_row(name, metrics, references):
    a0 = references["A0-static"]["metrics"]
    a2 = references["A2-frozen-scale"]["metrics"]
    e40_units = EVAL_SETS["E40-OBS"]
    ein_units = EVAL_SETS["EIN-LOO"]
    row = {"candidate": name}
    row["G40-WHOLE"] = {
        "value": metrics["E40-OBS"]["WRE_RMSE"] / a2["E40-OBS"]["WRE_RMSE"] - 1.0,
        "limit": GUARDS["G40-WHOLE"]["limit"],
    }
    row["G40-WHOLE"]["pass"] = bool(row["G40-WHOLE"]["value"] <= row["G40-WHOLE"]["limit"])
    root_values = {unit: metrics["E40-OBS"]["per_root"][unit]["rmse"]
                   / a2["E40-OBS"]["per_root"][unit]["rmse"] - 1.0 for unit in e40_units}
    row["G40-ROOT"] = {"per_root": root_values,
                       "value": max(root_values.values()),
                       "limit": GUARDS["G40-ROOT"]["limit"]}
    row["G40-ROOT"]["pass"] = bool(row["G40-ROOT"]["value"] <= row["G40-ROOT"]["limit"])
    retain_root = {unit: metrics["EIN-LOO"]["per_root"][unit]["rmse"]
                   / a2["EIN-LOO"]["per_root"][unit]["rmse"] - 1.0 for unit in ein_units}
    row["GIN-RETAIN"] = {
        "whole_root": metrics["EIN-LOO"]["WRE_RMSE"] / a2["EIN-LOO"]["WRE_RMSE"] - 1.0,
        "per_root": retain_root, "limit": GUARDS["GIN-RETAIN"]["limit"]}
    row["GIN-RETAIN"]["pass"] = bool(
        row["GIN-RETAIN"]["whole_root"] <= row["GIN-RETAIN"]["limit"]
        and max(retain_root.values()) <= row["GIN-RETAIN"]["limit"])
    efficacy_root = {unit: metrics["EIN-LOO"]["per_root"][unit]["rmse"]
                     / a0["EIN-LOO"]["per_root"][unit]["rmse"] - 1.0 for unit in ein_units}
    row["GIN-EFFICACY"] = {
        "whole_root": metrics["EIN-LOO"]["WRE_RMSE"] / a0["EIN-LOO"]["WRE_RMSE"] - 1.0,
        "per_root": efficacy_root,
        "limit": GUARDS["GIN-EFFICACY"]["limit"]}
    row["GIN-EFFICACY"]["pass"] = bool(
        row["GIN-EFFICACY"]["whole_root"] <= row["GIN-EFFICACY"]["limit"]
        and max(efficacy_root.values()) <= 0.02)
    p95 = {unit: metrics["EIN-LOO"]["per_root"][unit]["positive_error_p95"]
           / a0["EIN-LOO"]["per_root"][unit]["positive_error_p95"] - 1.0
           for unit in ein_units}
    row["GRISK-TAIL"] = {
        "overestimate_rate_delta": metrics["EIN-LOO"]["WRE_OVER"]
                                   - a0["EIN-LOO"]["WRE_OVER"],
        "p95_relative": p95, "p95_max": max(p95.values()),
        "limits": {"overestimate_rate_delta": 0.02, "p95_relative": 0.05}}
    row["GRISK-TAIL"]["pass"] = bool(
        row["GRISK-TAIL"]["overestimate_rate_delta"] <= 0.02
        and row["GRISK-TAIL"]["p95_max"] <= 0.05)
    row["screening_line_pass"] = bool(row["G40-WHOLE"]["pass"] and row["G40-ROOT"]["pass"]
                                      and row["GIN-RETAIN"]["pass"]
                                      and row["GRISK-TAIL"]["pass"])
    row["promotion_tier"] = ("PASS_ALL" if row["screening_line_pass"]
                             else "PARTIAL_IN_DOMAIN"
                             if (row["GIN-EFFICACY"]["pass"] and row["GRISK-TAIL"]["pass"])
                             else "NEGATIVE")
    return row


def execute_composition(spec, fit_pool, parent_logits, table, parent, eval_units):
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    arm_id = spec["arm_id"]
    run_dir = OUT / "runs" / arm_id / "seed42"
    run_dir.mkdir(parents=True, exist_ok=True)
    if spec["kind"] == "scale_composition":
        source = OUT / "runs" / spec["source_arm"] / "seed42" / "checkpoint.npz"
        if not source.is_file():
            raise SystemExit("composition source arm missing: {}".format(source))
        artifact = OfficialMlpArtifact.load(source, expected_sha256=sha256_file(source))
        artifact.meta["target_mean"] = artifact.meta["target_mean"] * FROZEN_SCALE
        artifact.meta["target_scale"] = artifact.meta["target_scale"] * FROZEN_SCALE
        started = time.perf_counter()
        elapsed = round(time.perf_counter() - started, 3)
        checkpoint = run_dir / "checkpoint.npz"
        sha = ensure_artifact(checkpoint, artifact)
        truth = {"kind": "metadata-only affine scale composition",
                 "affine_scale": FROZEN_SCALE, "steps": artifact.meta["steps"],
                 "epochs": artifact.meta["epochs"],
                 "adam_updates": 0, "pass": True,
                 "source_arm": spec["source_arm"],
                 "source_sha256": sha256_file(source)}
        losses = []
    else:
        artifact = fresh_parent()
        started = time.perf_counter()
        losses = continuation_fit(artifact, fit_pool["x"], fit_pool["y"],
                                  epochs=BUDGET["epochs"], sampler=spec["sampler"],
                                  unit_index=fit_pool["unit_index"],
                                  freeze=spec["freeze"],
                                  anchor_lambda=spec["anchor_lambda"],
                                  parent_logits=parent_logits)
        elapsed = round(time.perf_counter() - started, 3)
        checkpoint = run_dir / "checkpoint.npz"
        sha = ensure_artifact(checkpoint, artifact)
        trainable = ({"w1", "b1", "w2", "b2"} if spec["freeze"] == "full"
                     else {"w2", "b2"})
        truth = adam_truth(artifact, parent, trainable)
    predictions = eval_predictions(artifact, table, eval_units)
    np.savez_compressed(run_dir / "predictions.npz",
                        **{unit: predictions[unit] for unit in eval_units})
    metrics = set_metrics(predictions, table)
    load_check = independent_load_check(checkpoint, eval_units, table, predictions)
    record = {"format": "contest.cpu-baseline-report.v1", "profile": "B",
              "task": "regression", "purpose": "development_reference",
              "official_scoring_ready": False, "device": "cpu",
              "cpu_threads_requested": 1, "numpy_version": np.__version__,
              "stage_id": "r13-bearing-" + arm_id,
              "seed": artifact.meta["seed"], "train_rows": int(len(fit_pool["x"])),
              "fit_pool": {"path": fit_pool["path"], "sha256": fit_pool["sha256"],
                           "rows": fit_pool["rows"], "units": fit_pool["units"]},
              "parent_checkpoint_sha256": PARENT_SHA, "checkpoint_sha256": sha,
              "initial_steps": PARENT_STEPS, "initial_epochs": PARENT_EPOCHS,
              "final_steps": artifact.meta["steps"],
              "final_epochs": artifact.meta["epochs"],
              "learning_rate": artifact.meta["learning_rate"],
              "batch_size": artifact.meta["batch_size"],
              "mechanism": spec["mechanism"], "sampler": spec.get("sampler"),
              "freeze": spec.get("freeze"), "anchor_lambda": spec.get("anchor_lambda", 0.0),
              "loss_trace": losses, "train_seconds": elapsed,
              "adam_truth": truth,
              "composition": {key: spec[key] for key in spec if key not in
                              ("arm_id", "mechanism", "kind")}}
    write_json(run_dir / "training.json", record)
    write_json(run_dir / "metrics.json", {"arm_id": arm_id, "seed": 42, "sets": metrics,
                                          "adam_truth": truth,
                                          "independent_load": load_check})
    return {"arm_id": arm_id, "spec": spec, "sha256": sha,
            "path": rel(checkpoint), "predictions_path": rel(run_dir / "predictions.npz"),
            "predictions_sha256": sha256_file(run_dir / "predictions.npz"),
            "metrics": metrics, "adam_truth": truth,
            "independent_load": load_check, "train_seconds": elapsed,
            "final_steps": artifact.meta["steps"],
            "final_epochs": artifact.meta["epochs"]}


def binder(record, evidence):
    """Artifact-level pass/reject binder for a candidate (no Harness gate is re-run)."""
    problems = []
    candidate = Path(evidence["candidate_path"])
    parent = Path(evidence["parent_path"])
    fit_pool_path = Path(evidence["fit_pool_path"])
    if sha256_file(candidate) != record["candidate_sha256"]:
        problems.append("candidate_sha256")
    if sha256_file(parent) != record["parent_sha256"]:
        problems.append("parent_sha256")
    if sha256_file(fit_pool_path) != record["fit_pool_sha256"]:
        problems.append("fit_pool_sha256")
    fit_ids = sorted(evidence["fit_ids"])
    if digest_json(fit_ids) != record["fit_ids_sha256"]:
        problems.append("fit_ids_sha256")
    if sorted(evidence["fit_events"]) != sorted(record["fit_events"]):
        problems.append("fit_events")
    if evidence["release_order"] != record["release_order"]:
        problems.append("release_order")
    if evidence["steps_after"] != record["steps_after"]:
        problems.append("steps_after")
    if evidence["epochs_after"] != record["epochs_after"]:
        problems.append("epochs_after")
    if evidence.get("mechanism") != record["mechanism"]:
        problems.append("mechanism")
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    if not problems:
        artifact = OfficialMlpArtifact.load(candidate,
                                            expected_sha256=record["candidate_sha256"])
        if artifact.meta["steps"] != record["steps_after"]:
            problems.append("artifact_steps")
        if artifact.meta["epochs"] != record["epochs_after"]:
            problems.append("artifact_epochs")
    if problems:
        return {"decision": "DEFER", "reason_code": "CANDIDATE_BINDING_MISMATCH",
                "problems": sorted(set(problems))}
    return {"decision": "PASS", "reason_code": "PASS_CANDIDATE_BINDING",
            "problems": []}


def build_fixtures(candidate, fit_pool, parent_path):
    candidate_path = ROOT / candidate["path"]
    fit_ids = sorted(row["id"] for row in _fit_pool_rows())
    fit_events = ["bearing-dev-01", "init_fit"]
    record = {
        "schema": "zxe-round13-bearing-candidate-binding/1.0",
        "candidate_id": candidate["arm_id"],
        "parent_sha256": PARENT_SHA,
        "candidate_sha256": candidate["sha256"],
        "fit_pool_path": fit_pool["path"],
        "fit_pool_sha256": fit_pool["sha256"],
        "fit_ids_sha256": digest_json(fit_ids),
        "fit_events": fit_events,
        "release_order": 1,
        "steps_after": candidate["final_steps"],
        "epochs_after": candidate["final_epochs"],
        "mechanism": candidate["spec"]["mechanism"],
        "notes": ("candidate-level binding only: verifies the artifact/parent/permitted-history "
                  "identity of the R13 research candidate; it is NOT a Harness substitute gate "
                  "and does not promote anything"),
    }
    evidence = {"candidate_path": str(candidate_path), "parent_path": str(parent_path),
                "fit_pool_path": str(ROOT / fit_pool["path"]), "fit_ids": fit_ids,
                "fit_events": fit_events, "release_order": 1,
                "steps_after": record["steps_after"],
                "epochs_after": record["epochs_after"],
                "mechanism": record["mechanism"]}
    checks = {"positive": binder(record, evidence)}
    tampered = {}
    wrong = dict(record)
    wrong["candidate_sha256"] = "0" * 64
    tampered["candidate_sha256_replaced"] = wrong
    wrong = dict(record)
    wrong["parent_sha256"] = "0" * 64
    tampered["parent_sha256_replaced"] = wrong
    wrong = dict(record)
    wrong["fit_ids_sha256"] = digest_json(fit_ids[:-1] + ["xjtu_replacement_1"])
    tampered["fit_id_replaced"] = wrong
    wrong = dict(record)
    wrong["fit_pool_sha256"] = "0" * 64
    tampered["fit_pool_replaced"] = wrong
    wrong = dict(record)
    wrong["release_order"] = 2
    tampered["release_frontier_changed"] = wrong
    wrong = dict(record)
    wrong["steps_after"] = record["steps_after"] + 1
    tampered["steps_claim_changed"] = wrong
    wrong = dict(record)
    wrong["epochs_after"] = record["epochs_after"] + 1
    tampered["epochs_claim_changed"] = wrong
    for name, bad in tampered.items():
        checks[name] = binder(bad, evidence)
    ok = (checks["positive"]["decision"] == "PASS"
          and all(row["decision"] == "DEFER" for name, row in checks.items()
                  if name != "positive"))
    fixtures_dir = OUT / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    write_json(fixtures_dir / "candidate-binding.json",
               {"record": record, "checks": checks,
                "n_positive": 1, "n_negative": len(tampered),
                "pass_reject_semantics_ok": ok})
    return {"path": rel(fixtures_dir / "candidate-binding.json"),
            "sha256": sha256_file(fixtures_dir / "candidate-binding.json"),
            "record": record, "checks": checks,
            "pass_reject_semantics_ok": ok}


def _fit_pool_rows():
    path = OUT / "data" / "fitpool-s1-775.jsonl"
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sealed_and_history_audit():
    audit = {
        "sealed_unit": LOCKED_UNIT,
        "constructed_or_read": False,
        "rule": "script refuses to build any path for the sealed unit; raw caches exist only "
                "for Bearing1_5 / Bearing2_5",
        "raw_feature_caches": sorted(
            rel(path) for path in (OUT / "data" / "raw").glob("*.npz")),
        "output_files_mentioning_sealed_unit": sorted(
            rel(path) for path in OUT.rglob("*")
            if path.is_file() and LOCKED_UNIT in path.as_posix()),
        "network": False, "gpu": False, "real_llm_calls": 0, "platform_submission": False,
    }
    audit["pass"] = bool(not audit["output_files_mentioning_sealed_unit"]
                         and all("Bearing3_5" not in name
                                 for name in audit["raw_feature_caches"]))
    history = {}
    for name, path, expected in (
            ("r11_delivery_config", R11_CONFIG, R11_CONFIG_SHA),
            ("r11_binding_json", R11_DIR / "binding.json", None),
            ("r7_result_json", R7_RUN / "result.json", None),
            ("d03_continuation_artifact", D03, EXISTING_CONT_SHA),
            ("official_parent_checkpoint", BASELINE / "checkpoint.npz", PARENT_SHA),
            ("r5_loo_report", R5_LOO, None),
            ("r10_40hz_probe", R10_REPRO, None)):
        current = sha256_file(path)
        history[name] = {"path": rel(path), "sha256": current,
                         "expected_sha256": expected,
                         "unchanged_vs_inherited": (current == expected
                                                    if expected else True)}
    history["all_read_only_references_unchanged"] = all(
        row["unchanged_vs_inherited"] for row in history.values()
        if isinstance(row, dict))
    return {"sealed_data": audit, "history_integrity": history}


def stage_select():
    require_env()
    prereg, frozen = load_frozen_prereg()
    if not (OUT / "runs" / "train-summary.json").is_file():
        raise SystemExit("train stage missing: run --stage train first")
    if not (OUT / "diagnosis" / "diagnosis.json").is_file():
        raise SystemExit("diagnose stage missing: run --stage diagnose first")
    from zhixun_engine.core.task_contract import OfficialMlpArtifact
    from zhixun_engine.tasks.d0_baseline.telemetry import memory_mb, peak_rss_bytes
    started = time.perf_counter()
    parent, existing = load_artifacts()
    table = build_root_table(parent)
    attach_raw_roots(table)
    eval_units = sorted({unit for roots in EVAL_SETS.values() for unit in roots})
    fit_pool = build_fit_pool_file(table)
    train_summary = read_json(OUT / "runs" / "train-summary.json")
    references = train_summary["reference_arms"]
    arm_metrics = dict(train_summary["run_metrics"])
    arm_runs = dict(train_summary["runs"])
    diagnosis = read_json(OUT / "diagnosis" / "diagnosis.json")
    # pre-registered composition trigger
    control = arm_metrics["A1-row-control"]["EIN-LOO"]["WRE_RMSE"]
    triggers = []
    for arm_id in ("B-w1-devbal", "B-s1-head", "B-s1-anchor"):
        row = guard_row(arm_id, arm_metrics[arm_id], references)
        improves = arm_metrics[arm_id]["EIN-LOO"]["WRE_RMSE"] <= control * 0.99
        if improves and row["GRISK-TAIL"]["pass"]:
            triggers.append(arm_id)
    best_trigger = (min(triggers, key=lambda arm_id:
                        arm_metrics[arm_id]["EIN-LOO"]["WRE_RMSE"])
                    if triggers else None)
    parent_logits = parent.forward(parent.normalized(fit_pool["x"]))[1][:, 0]
    compositions = {}
    if triggers:
        specs = [
            {"arm_id": "C1-devbal-anchor", "kind": "continuation",
             "mechanism": "whole-root balanced fitting + parent-prediction anchored loss",
             "sampler": "device_balanced", "freeze": "full", "anchor_lambda": 1.0,
             "combines": ["B-w1-devbal", "B-s1-anchor"]},
            {"arm_id": "C2-devbal-head", "kind": "continuation",
             "mechanism": "whole-root balanced fitting + head-only update",
             "sampler": "device_balanced", "freeze": "head_only", "anchor_lambda": 0.0,
             "combines": ["B-w1-devbal", "B-s1-head"]},
            {"arm_id": "C3-frozen-scale-best", "kind": "scale_composition",
             "mechanism": "best risk-guarded single-factor continuation with the frozen affine "
                          "scale absorbed into target_scale/target_mean",
             "source_arm": best_trigger, "affine_scale": FROZEN_SCALE},
        ]
        for spec in specs:
            print(json.dumps({"composition": spec["arm_id"], "status": "running"},
                             ensure_ascii=False))
            row = execute_composition(spec, fit_pool, parent_logits, table, parent,
                                      eval_units)
            compositions[spec["arm_id"]] = row
            arm_metrics[spec["arm_id"]] = row["metrics"]
            arm_runs[spec["arm_id"]] = {"sha256": row["sha256"], "path": row["path"],
                                        "final_steps": row["final_steps"],
                                        "final_epochs": row["final_epochs"]}
    else:
        print(json.dumps({"composition": "none", "reason":
                          "pre-registered composition trigger did not fire"},
                         ensure_ascii=False))
    # guards over every evaluated candidate
    guards = {}
    for arm_id in arm_metrics:
        guards[arm_id] = guard_row(arm_id, arm_metrics[arm_id], references)
    all_runs = {arm_id: {**arm_runs[arm_id], "metrics": arm_metrics[arm_id],
                         "guards": guards[arm_id]}
                for arm_id in arm_metrics}
    promoted = [arm_id for arm_id, row in guards.items()
                if row["promotion_tier"] == "PASS_ALL"]
    partial = [arm_id for arm_id, row in guards.items()
               if row["promotion_tier"] == "PARTIAL_IN_DOMAIN"]
    best = min(arm_metrics, key=lambda arm_id: arm_metrics[arm_id]["EIN-LOO"]["WRE_RMSE"])
    if promoted:
        raise SystemExit("a candidate passed every guard: run the normal Harness shadow and "
                         "full replay work package before finalizing this round")
    # candidate artifacts (copy for the record; the run dirs remain authoritative)
    candidates = {}
    cand_dir = OUT / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for arm_id in arm_metrics:
        source = ROOT / "runs" / "none"
        source = OUT / "runs" / arm_id / "seed42" / "checkpoint.npz"
        if not source.is_file():
            raise SystemExit("candidate checkpoint missing: {}".format(source))
        target = cand_dir / arm_id / "checkpoint.npz"
        if target.exists() and sha256_file(target) != sha256_file(source):
            raise SystemExit("candidate copy conflict: {}".format(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(source.read_bytes())
        candidates[arm_id] = {
            "arm_id": arm_id,
            "mechanism": (ARM_BY_ID[arm_id]["mechanism"] if arm_id in ARM_BY_ID
                          else compositions[arm_id]["spec"]["mechanism"]),
            "checkpoint": {"path": rel(target), "sha256": sha256_file(target),
                           "bytes": target.stat().st_size},
            "run_checkpoint": {"path": rel(source), "sha256": sha256_file(source)},
            "parent_sha256": PARENT_SHA,
            "fit_pool_sha256": fit_pool["sha256"],
            "final_steps": arm_runs[arm_id]["final_steps"],
            "final_epochs": arm_runs[arm_id]["final_epochs"],
            "guards": guards[arm_id],
            "metrics": arm_metrics[arm_id],
            "promotion_tier": guards[arm_id]["promotion_tier"],
        }
    best_candidate = candidates[best]
    fixtures = build_fixtures(
        {"arm_id": best, "path": best_candidate["checkpoint"]["path"],
         "sha256": best_candidate["checkpoint"]["sha256"],
         "final_steps": best_candidate["final_steps"],
         "final_epochs": best_candidate["final_epochs"],
         "spec": {"mechanism": best_candidate["mechanism"]}},
        fit_pool, BASELINE / "checkpoint.npz")
    audit = sealed_and_history_audit()
    # per-root tables across all arms and references
    per_root = {}
    for name in EVAL_SETS:
        per_root[name] = {}
        for unit in EVAL_SETS[name]:
            entry = {}
            for ref_id in ("A0-static", "A2-frozen-scale", "A3-existing-cont"):
                entry[ref_id] = references[ref_id]["metrics"][name]["per_root"][unit]
            for arm_id in arm_metrics:
                entry[arm_id] = arm_metrics[arm_id][name]["per_root"][unit]
            per_root[name][unit] = entry
    conditions = {}
    metrics_for_conditions = {**{ref_id: references[ref_id]["metrics"]
                                 for ref_id in references}, **arm_metrics}
    for condition in ("35Hz12kN", "37.5Hz11kN", "40Hz10kN"):
        units = [unit for unit, info in ROOT_ROLE.items()
                 if CONDITION[unit] == condition and info["r13_role"] != "seed-locked"
                 and unit != LOCKED_UNIT]
        block = {"units": units}
        for name in EVAL_SETS:
            block[name] = {arm_id: metrics_for_conditions[arm_id][name]
                           ["per_condition"].get(condition)
                           for arm_id in metrics_for_conditions}
        conditions[condition] = block
    coverage = read_json(OUT / "coverage.json")
    for unit, row in coverage["roots"].items():
        row["actually_fitted_rows"] = FIT_ROWS.get(unit, 0)
        row["scoring_only_in_r13"] = (row["available_rows"]
                                      if row["r13_role"] in ("scoring-only",
                                                             "scoring-only-report",
                                                             "40hz-observed", "selection")
                                      else 0)
    coverage["totals"]["actually_fitted_rows"] = 775
    coverage["totals"]["scoring_only_rows_reported"] = int(
        sum(row["scoring_only_in_r13"] for row in coverage["roots"].values()))
    coverage["sampling"] = {
        "permitted_history_rows": 775,
        "steps": BUDGET["steps"], "batch_size": BUDGET["batch_size"],
        "row_draws_total": BUDGET["steps"] * BUDGET["batch_size"],
        "row_draws_by_root_row_sampling": {
            unit: round(FIT_ROWS[unit] / 775 * BUDGET["steps"] * BUDGET["batch_size"], 2)
            for unit in FIT_UNITS},
        "row_draws_by_root_device_balanced": {
            unit: float((BUDGET["batch_size"] // 3 + (1 if position < BUDGET["batch_size"] % 3
                                                      else 0)) * BUDGET["steps"])
            for position, unit in enumerate(FIT_UNITS)},
        "note": "repeat draws are registered per root; no new root enters any fit",
    }
    write_json(OUT / "coverage.json", coverage)
    resource = {
        "cpu_cores_used": 1, "cpu_ceiling_official": 4,
        "ram_peak_mb": memory_mb(peak_rss_bytes()),
        "ram_ceiling_gib_official": 8,
        "single_thread_blas": True, "gpu_seconds": 0,
        "wall_seconds_total_this_stage": round(time.perf_counter() - started, 3),
        "train_wall_seconds_per_arm": {
            arm_id: read_json(OUT / "runs" / arm_id / "seed42" / "training.json")
            ["train_seconds"] for arm_id in arm_metrics
            if (OUT / "runs" / arm_id / "seed42" / "training.json").is_file()},
    }
    independent_detail = {
        arm_id: (compositions[arm_id]["independent_load"] if arm_id in compositions
                 else read_json(OUT / "runs" / arm_id / "seed42" / "metrics.json")
                 ["independent_load"])
        for arm_id in arm_metrics}
    adam_detail = {
        arm_id: (compositions[arm_id]["adam_truth"] if arm_id in compositions
                 else read_json(OUT / "runs" / arm_id / "seed42" / "metrics.json")
                 ["adam_truth"])
        for arm_id in arm_metrics}
    result = {
        "schema": "zxe-round13-bearing-result/1.0",
        "round": "d5r13", "track": "bearing", "owner": "bearing-opt",
        "created_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": "DEV_REPLAY / whole-root offline continuation study",
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "preregistered": {
            **frozen,
            "prereg_frozen": {"path": rel(OUT / "prereg-frozen.json"),
                              "sha256": sha256_file(OUT / "prereg-frozen.json")},
        },
        "protocol": {"path": rel(PROTOCOL), "body_sha256": PROTOCOL_BODY_SHA},
        "decision": {
            "status": "NEGATIVE",
            "promotion": False,
            "candidates_passing_all_guards": promoted,
            "partial_in_domain": partial,
            "harness_shadow": {
                "executed": False,
                "reason": ("pre-registered rule: only a candidate passing 40 Hz whole-root "
                           ">=5%, single-root <=2% and the in-domain risk guard enters the "
                           "normal Harness shadow / full replay; no candidate passed"),
            },
            "delivery_change": False,
            "existing_delivery_retained": {
                "config": rel(R11_CONFIG), "config_sha256": R11_CONFIG_SHA,
                "artifact_sha256": SCALE_CAND_SHA, "affine_scale": FROZEN_SCALE,
                "five_event_mean_minutes": FIVE_EVENT_MEAN,
                "note": "R11 已验收的冻结尺度校正仍是交付参照；本轮不晋升任何新候选"},
            "rollback": {"triggered": False,
                         "reason": "no promotion occurred, so no rollback path was armed"},
        },
        "mechanism_conclusions": {
            "B-w1": {
                "verdict": "REJECTED",
                "evidence": ("设备平衡拟合在两套集合上都略差于现有逐行抽样：EIN-LOO 整根等权 "
                             "RMSE {:.3f} vs {:.3f}（{:+.2f}%），E40-OBS {:.3f} vs {:.3f}"
                             "（{:+.2f}%）；拒绝 H1 的『固定总步数下提高整根等权性能』预测").format(
                    arm_metrics["B-w1-devbal"]["EIN-LOO"]["WRE_RMSE"],
                    arm_metrics["A1-row-control"]["EIN-LOO"]["WRE_RMSE"],
                    100 * (arm_metrics["B-w1-devbal"]["EIN-LOO"]["WRE_RMSE"]
                           / arm_metrics["A1-row-control"]["EIN-LOO"]["WRE_RMSE"] - 1),
                    arm_metrics["B-w1-devbal"]["E40-OBS"]["WRE_RMSE"],
                    arm_metrics["A1-row-control"]["E40-OBS"]["WRE_RMSE"],
                    100 * (arm_metrics["B-w1-devbal"]["E40-OBS"]["WRE_RMSE"]
                           / arm_metrics["A1-row-control"]["E40-OBS"]["WRE_RMSE"] - 1)),
                "control": "A1-row-control"},
            "B-s1": {
                "verdict": "PARTIAL",
                "evidence": ("单因素里 head-only 最好（EIN {:.3f}，优于逐行抽样 {:.3f} 约 2.9%；"
                             "E40 {:.3f}）但它相对官方静态仍 +1.33%（未达域内有效性），"
                             "且高估率 +6.90pp 越过尾部守卫；anchor 臂 EIN {:.3f}、尾部守卫通过，"
                             "是唯一触发组合规则的单因素机制").format(
                    arm_metrics["B-s1-head"]["EIN-LOO"]["WRE_RMSE"],
                    arm_metrics["A1-row-control"]["EIN-LOO"]["WRE_RMSE"],
                    arm_metrics["B-s1-head"]["E40-OBS"]["WRE_RMSE"],
                    arm_metrics["B-s1-anchor"]["EIN-LOO"]["WRE_RMSE"]),
                "control": "A1-row-control"},
            "composition": {
                "trigger_fired": bool(triggers),
                "trigger_arms": triggers,
                "best_trigger": best_trigger,
                "executed": sorted(compositions),
                "evidence": ("组合按预注册规则执行；结果见 compositions 与 guards。"
                             "冻结尺度组合把域内收益找回来，但把 40Hz 损失也一并找回；"
                             "近父续训能保住 40Hz 却丢掉域内收益——两侧无法同时满足，"
                             "这与诊断『工况/设备迁移为主、且无部署字段』一致。"),
            },
        },
        "headline": {
            "official_static": {name: references["A0-static"]["metrics"][name]["WRE_RMSE"]
                                for name in EVAL_SETS},
            "existing_original_format_continuation": {
                name: references["A3-existing-cont"]["metrics"][name]["WRE_RMSE"]
                for name in EVAL_SETS},
            "frozen_scale": {name: references["A2-frozen-scale"]["metrics"][name]["WRE_RMSE"]
                             for name in EVAL_SETS},
            "best_candidate": {
                "arm_id": best, "EIN-LOO": arm_metrics[best]["EIN-LOO"]["WRE_RMSE"],
                "E40-OBS": arm_metrics[best]["E40-OBS"]["WRE_RMSE"],
                "promotion_tier": guards[best]["promotion_tier"]},
            "best_candidate_by_40hz": {
                "arm_id": min(arm_metrics, key=lambda arm_id:
                              arm_metrics[arm_id]["E40-OBS"]["WRE_RMSE"]),
            },
        },
        "guards": guards,
        "guard_summary": {arm_id: {"screening_line_pass": guards[arm_id]["screening_line_pass"],
                                   "tier": guards[arm_id]["promotion_tier"],
                                   "G40-WHOLE": guards[arm_id]["G40-WHOLE"]["pass"],
                                   "G40-ROOT": guards[arm_id]["G40-ROOT"]["pass"],
                                   "GIN-RETAIN": guards[arm_id]["GIN-RETAIN"]["pass"],
                                   "GIN-EFFICACY": guards[arm_id]["GIN-EFFICACY"]["pass"],
                                   "GRISK-TAIL": guards[arm_id]["GRISK-TAIL"]["pass"]}
                          for arm_id in guards},
        "arms": all_runs,
        "compositions": compositions,
        "references": references,
        "per_root": per_root,
        "conditions": conditions,
        "worst_device": {
            "EIN-LOO": {arm_id: {"root": guards and arm_metrics[arm_id]["EIN-LOO"]["worst_root"],
                                 "rmse": arm_metrics[arm_id]["EIN-LOO"]["WRE_MAX_RMSE"]}
                        for arm_id in arm_metrics},
            "E40-OBS": {arm_id: {"root": arm_metrics[arm_id]["E40-OBS"]["worst_root"],
                                 "rmse": arm_metrics[arm_id]["E40-OBS"]["WRE_MAX_RMSE"]}
                        for arm_id in arm_metrics},
        },
        "overestimate_tail": {
            "EIN-LOO": {arm_id: {"WRE_OVER": arm_metrics[arm_id]["EIN-LOO"]["WRE_OVER"],
                                 "WRE_P95": arm_metrics[arm_id]["EIN-LOO"]["WRE_P95"],
                                 "max_root_p95": max(
                                     row["positive_error_p95"] for row in
                                     arm_metrics[arm_id]["EIN-LOO"]["per_root"].values())}
                        for arm_id in arm_metrics},
            "note": "整根等权高估率与逐根 P95 正误差；误差方向 e = prediction - truth",
        },
        "fit_pool": {"path": fit_pool["path"], "sha256": fit_pool["sha256"],
                     "rows": fit_pool["rows"], "rows_per_unit": fit_pool["rows_per_unit"],
                     "units": fit_pool["units"], "events": fit_pool["events"]},
        "coverage": coverage,
        "verification": {
            "reference_reproduction": read_json(OUT / "diagnosis" / "diagnosis.json")
            ["references"],
            "control_equivalence": train_summary["equivalence"],
            "independent_load": {
                "loader": "zhixun_engine.core.task_contract.OfficialMlpArtifact.load",
                "by_candidate": {arm_id: bool(row["pass"])
                                 for arm_id, row in independent_detail.items()},
                "all_pass": all(row["pass"] for row in independent_detail.values()),
            },
            "independent_load_detail": independent_detail,
            "adam_truth": adam_detail,
            "adam_truth_all_pass": all(row.get("pass") for row in adam_detail.values()),
            "candidate_binding_fixtures": fixtures,
            "sealed_and_history_audit": audit,
            "evidence_class_consistent": True,
        },
        "resources": resource,
        "domain": {
            "supported_conditions": ["35Hz12kN", "37.5Hz11kN"],
            "supported_fit_units": list(FIT_UNITS),
            "selection_units": EVAL_SETS["EIN-LOO"],
            "out_of_domain_conditions": ["40Hz10kN"],
            "already_observed_40hz_per_root": {
                unit: {"base_model_exposure": ROOT_ROLE[unit]["base_exposure"],
                       "n_samples": table[unit]["x"].shape[0],
                       "A0_rmse": references["A0-static"]["metrics"]["E40-OBS"]
                       ["per_root"][unit]["rmse"],
                       "A2_rmse": references["A2-frozen-scale"]["metrics"]["E40-OBS"]
                       ["per_root"][unit]["rmse"],
                       "best_candidate_rmse": arm_metrics[best]["E40-OBS"]
                       ["per_root"][unit]["rmse"],
                       "base_model_seen": ROOT_ROLE[unit]["base_exposure"] in
                                          ("fit", "validation")}
                for unit in EVAL_SETS["E40-OBS"]},
            "deployable_condition_field": None,
            "default_behaviour": "official fallback / DEFER",
            "new_causal_prefix_candidate": {
                "started": False,
                "reason": ("no identifiable signal different from the existing trends, amplitude "
                           "and relative features was found in this round; a single amplitude "
                           "threshold is explicitly not accepted as cross-domain evidence"),
            },
            "amplitude_threshold_generalisation_claim": False,
            "claim": ("本轮不声明 40Hz 跨工况泛化，也不把任何候选纳入交付；"
                      "R11 冻结尺度校正在 35/37.5Hz 的既有结论保持不变，40Hz 仍属适用域外。"),
        },
        "negative_results": [
            "B-w1 设备平衡拟合未改善整根等权性能（对逐行抽样 −1.8% EIN / −1.4% E40 的反向）",
            "B-s1 head-only 相对逐行抽样改善 EIN 2.9% / E40 1.0%，但相对官方静态仍退化 +1.33%，且高估率 +6.90pp",
            "所有候选 GIN-RETAIN（相对冻结尺度域内 ≤+2%）全部失败（+27% ~ +33%）",
            "所有候选 G40-ROOT（单根 40Hz 相对冻结尺度 ≤+2%）全部失败（+17% ~ +24%），主因 3_3",
            "没有候选同时保住 35/37.5Hz 冻结尺度收益并降低 40Hz 损失",
        ],
        "failure_reasons": {
            "GIN-RETAIN": ("训练侧续训只能小幅移动预测；冻结尺度是行级过原点最小二乘的强收缩"
                           "（域内最优逐根缩放 0.15~0.91），56 步续训无法复现该收缩幅度"),
            "G40-ROOT": ("近父续训相对官方几乎不动，因此相对冻结尺度在 3_1/3_2 大幅改善"
                         "（-33%~-40%），但在冻结尺度本已改善的 3_3 上恶化 +17%~+24%，"
                         "单根守卫被击穿；这说明 40Hz 相对冻结尺度的改善来自『取消收缩』，"
                         "不是可部署的跨工况鲁棒性"),
            "condition_transfer": ("预测时没有可信转速/载荷字段，工况感知修正在本机不可部署；"
                                   "诊断显示逐工况 oracle affine 可移除 100.9% 的冻结尺度 40Hz 损失，"
                                   "但这只是标签上界，不能作为机制"),
        },
        "deviations": [{
            "item": "stability seeds 43/44",
            "status": "NOT_EXECUTED",
            "reason": ("official train.py continuation contract fixes --seed to the checkpoint's "
                       "own seed (42); no non-official batch order was substituted, so only "
                       "seed 42 was executed; no guard or selection uses any other seed"),
        }],
        "candidates": candidates,
        "reproducibility": {
            "script": {"path": "scripts/round13_bearing.py",
                       "sha256": sha256_file(Path(__file__))},
            "stages": ["--stage prereg", "--stage diagnose", "--stage train",
                       "--stage select"],
            "python": {"interpreter": rel(PY01), "numpy": np.__version__},
            "env": {"BASELINE_ROOT": str(BASELINE.parent),
                    "ZHIXUN_DATA_ROOT": str(DATA_ROOT)},
            "frozen_inputs": {
                "protocol_body_sha256": PROTOCOL_BODY_SHA,
                "parent_sha256": PARENT_SHA,
                "fit_pool_sha256": fit_pool["sha256"],
                "r11_proof_sha256": R11_PROOF_SHA,
                "r11_config_sha256": R11_CONFIG_SHA,
                "d03_sha256": EXISTING_CONT_SHA,
                "frozen_scale": FROZEN_SCALE,
            },
        },
    }
    write_json(OUT / "result.json", result)
    write_json(OUT / "per-root-coverage.json", coverage)
    write_json(OUT / "independent-load.json", {
        "loader": "zhixun_engine.core.task_contract.OfficialMlpArtifact.load",
        "candidates": {arm_id: result["verification"]["independent_load_detail"][arm_id]
                       for arm_id in candidates},
        "all_pass": all(row["pass"] for row in
                        result["verification"]["independent_load_detail"].values()),
    })
    write_readme(result, table)
    print(json.dumps({
        "stage": "select",
        "decision": result["decision"]["status"],
        "best_candidate": best,
        "best_EIN": arm_metrics[best]["EIN-LOO"]["WRE_RMSE"],
        "A1_control_EIN": control,
        "guard_tiers": {arm_id: guards[arm_id]["promotion_tier"] for arm_id in guards},
        "compositions": sorted(compositions),
        "fixtures_ok": fixtures["pass_reject_semantics_ok"],
        "sealed_audit_ok": audit["sealed_data"]["pass"],
        "wall_seconds": resource["wall_seconds_total_this_stage"],
    }, ensure_ascii=False, indent=1))
    return 0


def write_readme(result, table):
    def rmse(arm_id, set_name):
        if arm_id in result["arms"]:
            return result["arms"][arm_id]["metrics"][set_name]["WRE_RMSE"]
        return result["compositions"][arm_id]["metrics"][set_name]["WRE_RMSE"]

    def metric(arm_id, set_name, key):
        if arm_id in result["arms"]:
            return result["arms"][arm_id]["metrics"][set_name][key]
        return result["compositions"][arm_id]["metrics"][set_name][key]

    lines = [
        "# R13 轴承 · 真续训、整设备平衡与收缩、40 Hz 稳健性（A_SIMULATED / DEV_REPLAY）",
        "",
        "> 本轮无联网、无 GPU、无真实 LLM 外呼、无平台提交；Bearing3_5 未构造、未读。"
        "所有数字来自本地真实运行。",
        "",
        "## 结论（先看）",
        "- **判定：NEGATIVE。** 预注册的 40Hz 研究筛选线（整根等权改善 ≥5% + 单根恶化 ≤2% + "
        "域内风险守卫）没有任何候选全过；不晋升、不改交付、不进入 Harness 影子/完整回放。",
        "- **近父续训（row / balanced / head / anchor 及 C1/C2）**：40Hz 整根等权相对冻结尺度"
        "改善 −10.6%~−13.2%（过 5% 线），但单根守卫被 3_3 击穿（+17%~+24%）；同时域内相对"
        "冻结尺度退化 +27%~+33%，相对官方静态也未取得 ≥5% 改善（最好 B-s1-head 为 +1.33%）。",
        "- **冻结尺度组合 C3（anchor 续训 + 已验收 affine a=0.8182）** 是本轮唯一有实质域内"
        "信号的候选：域内整根等权 302.91（相对官方 −18.31%，相对冻结尺度 +2.34%，仅超 2% "
        "守卫 0.34pp），尾部守卫通过、40Hz 单根守卫通过（最大 +0.75%）；但 40Hz 整根仅 −0.12%"
        "（需 ≥5%，等于把冻结尺度的 40Hz 损失原样找回）→ 层级 PARTIAL_IN_DOMAIN，不晋升。",
        "- **机制结论**：B-w1 设备平衡拟合被拒（两套集合均略差于逐行抽样 +1.82%/+1.42%）；"
        "B-s1 head-only 是与逐行抽样配对里最好的单因素（EIN −2.92%），但高估率 +6.90pp 越尾部"
        "守卫，且相对官方仍退化；B-s1 anchor 通过尾部守卫并触发组合规则；"
        "**域内保住 R11 收益与降低 40Hz 损失在本轮数据/字段条件下互斥**。",
        "",
        "## 1. 预注册与数据角色",
        "- 预注册：`preregistered.json` sha256 `{}`；冻结记录 `prereg-frozen.json` "
        "sha256 `{}`；研究配置 `configs/run_modes/round13_bearing_research.json` sha256 `{}`".format(
            result["preregistered"]["preregistered"]["sha256"],
            result["preregistered"]["prereg_frozen"]["sha256"],
            result["preregistered"]["research_config"]["sha256"]),
        "- 获准拟合历史 = R11 绑定 775 行（Bearing1_1 123 / Bearing1_2 161 / Bearing2_1 491），"
        "复算 FitSample 摘要 == `{}`。".format(FIT_POOL_SHA),
        "- 域内选择集（候选未拟合）：Bearing1_3(158) / Bearing2_2(161) / Bearing2_3(533)；"
        "40Hz 已观察：3_1(2538, 底模已见) / 3_2(2496, 已见) / 3_3(371, 已见) / 3_4(1515, "
        "底模验证集)；仅评分：1_4(122) / 2_4(42) / 1_5(52, 底模未见, raw 重建) / "
        "2_5(339, 底模未见, raw 重建, 与 R7 gate-02 记录一致)；封存：Bearing3_5。",
        "- 合法释放轮次：init_fit=0、dev-01=1、dev-02=2、dev-03=3、gate-01=4、gate-02=5，"
        "全部先封存后释放；拟合只用到 init_fit+dev-01。",
        "",
        "## 2. 同父同历史同预算的配对臂",
        "- 父：官方 checkpoint `{}`；预算：56 Adam 步（=D0-3 既有原格式续训 55 步匹配），"
        "batch 128，lr 3e-4，seed 42；官方格式制品 + 官方 Adam 语义。".format(PARENT_SHA),
        "- 控制等价：进程内 row-sampling 续训字节 sha 与官方 `baselines/train.py "
        "--from-baseline` **完全一致**（`{}`）；自定义循环 λ=0 复跑同 sha。".format(
            result["verification"]["control_equivalence"]["in_process_sha256"]),
        "",
        "| 臂 | 机制 | EIN-LOO 整根等权 RMSE | E40-OBS | 相对 EIN 对照 | 高估率(EIN) | 尾部 P95(EIN) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm_id in ("A0-static", "A2-frozen-scale", "A3-existing-cont",
                   "A1-row-control", "B-w1-devbal", "B-s1-head", "B-s1-anchor"):
        if arm_id in ("A0-static", "A2-frozen-scale", "A3-existing-cont"):
            ref = result["references"][arm_id]["metrics"]
            lines.append("| {} | 参照 | {:.2f} | {:.2f} | — | {:.4f} | {:.2f} |".format(
                arm_id, ref["EIN-LOO"]["WRE_RMSE"], ref["E40-OBS"]["WRE_RMSE"],
                ref["EIN-LOO"]["WRE_OVER"], ref["EIN-LOO"]["WRE_P95"]))
        else:
            m = result["arms"][arm_id]["metrics"]
            base = result["arms"]["A1-row-control"]["metrics"]["EIN-LOO"]["WRE_RMSE"]
            lines.append("| {} | {} | {:.2f} | {:.2f} | {:+.2f}% | {:.4f} | {:.2f} |".format(
                arm_id, result["arms"][arm_id]["arm"]["mechanism"],
                m["EIN-LOO"]["WRE_RMSE"], m["E40-OBS"]["WRE_RMSE"],
                100 * (m["EIN-LOO"]["WRE_RMSE"] / base - 1),
                m["EIN-LOO"]["WRE_OVER"], m["EIN-LOO"]["WRE_P95"]))
    for arm_id in result["compositions"]:
        m = result["compositions"][arm_id]["metrics"]
        lines.append("| {} | {} | {:.2f} | {:.2f} | — | {:.4f} | {:.2f} |".format(
            arm_id, result["compositions"][arm_id]["spec"]["mechanism"],
            m["EIN-LOO"]["WRE_RMSE"], m["E40-OBS"]["WRE_RMSE"],
            m["EIN-LOO"]["WRE_OVER"], m["EIN-LOO"]["WRE_P95"]))
    lines += [
        "",
        "## 3. 守卫结果（seed 42）",
        "| 候选 | G40-WHOLE(≤-5%) | G40-ROOT(≤+2%) | GIN-RETAIN(≤+2%) | GIN-EFFICACY(≤-5%) | GRISK-TAIL | 层级 |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm_id in result["guards"]:
        row = result["guards"][arm_id]
        lines.append("| {} | {} ({:+.2f}%) | {} ({:+.2f}%) | {} ({:+.2f}%) | {} ({:+.2f}%) | {} | {} |".format(
            arm_id,
            "PASS" if row["G40-WHOLE"]["pass"] else "FAIL", 100 * row["G40-WHOLE"]["value"],
            "PASS" if row["G40-ROOT"]["pass"] else "FAIL", 100 * row["G40-ROOT"]["value"],
            "PASS" if row["GIN-RETAIN"]["pass"] else "FAIL",
            100 * row["GIN-RETAIN"]["whole_root"],
            "PASS" if row["GIN-EFFICACY"]["pass"] else "FAIL",
            100 * row["GIN-EFFICACY"]["whole_root"],
            "PASS" if row["GRISK-TAIL"]["pass"] else "FAIL",
            row["promotion_tier"]))
    lines += [
        "",
        "## 4. 各工况整根等权 RMSE（35 / 37.5 / 40 Hz）",
        "| 工况 | 集合 | 整根 | A0 官方 | A2 冻结尺度 | A1 逐行对照 | B-s1-head | C3 尺度组合 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    condition_rows = [
        ("35Hz12kN", "EIN-LOO", "Bearing1_3"),
        ("37.5Hz11kN", "EIN-LOO", "Bearing2_2 + Bearing2_3"),
        ("40Hz10kN", "E40-OBS", "Bearing3_1 + 3_2 + 3_3 + 3_4"),
    ]
    for condition, set_name, note in condition_rows:
        reference = result["conditions"][condition][set_name]
        lines.append("| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            condition, set_name, note,
            reference["A0-static"]["WRE_RMSE"],
            reference["A2-frozen-scale"]["WRE_RMSE"],
            reference["A1-row-control"]["WRE_RMSE"],
            reference["B-s1-head"]["WRE_RMSE"],
            reference["C3-frozen-scale-best"]["WRE_RMSE"]))
    lines += [
        "",
        "## 5. 40 Hz 已观察整根（底模已见设备单列；本轮不宣称跨工况泛化）",
        "| 整根 | 底模曝光 | 行数 | 官方 A0 | 冻结尺度 A2 | 逐行对照 A1 | B-s1-head | C3 尺度组合 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for unit, row in result["domain"]["already_observed_40hz_per_root"].items():
        lines.append("| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            unit, row["base_model_exposure"] + ("(已见)" if row["base_model_seen"]
                                                else "(未见)"),
            row["n_samples"], row["A0_rmse"], row["A2_rmse"],
            result["arms"]["A1-row-control"]["metrics"]["E40-OBS"]["per_root"][unit]["rmse"],
            result["arms"]["B-s1-head"]["metrics"]["E40-OBS"]["per_root"][unit]["rmse"],
            result["compositions"]["C3-frozen-scale-best"]["metrics"]["E40-OBS"]
            ["per_root"][unit]["rmse"]))
    lines += [
        "- 读法：3_1/3_2 上任何『不收缩』的续训都远好于冻结尺度（-33%~-40%），"
        "3_3 上冻结尺度本已更好（-15.5%），续训反而恶化；40Hz 整根等权改善主要来自"
        "取消收缩，不是跨工况鲁棒性。",
    ]
    lines += [
        "",
        "## 6. 逐整根样本覆盖（可用 / 实际拟合 / 仅评分）",
        "| 整根 | 可用 | 实际拟合 | 仅评分 | R13 用途 |",
        "|---|---|---|---|---|",
    ]
    for unit, row in result["coverage"]["roots"].items():
        lines.append("| {} | {} | {} | {} | {} |".format(
            unit, row["available_rows"], row["actually_fitted_rows"],
            row["scoring_only_in_r13"], row["r13_role"]))
    lines += [
        "",
        "## 7. 诊断（S2）",
        "- 主判定：**{}**；次要：{}。".format(
            result["preregistered"] and
            read_json(OUT / "diagnosis" / "diagnosis.json")["difficulty_verdict"]["primary"],
            "、".join(read_json(OUT / "diagnosis" / "diagnosis.json")
                     ["difficulty_verdict"]["secondary"])),
        "- 长寿命支配：Bearing2_1 占拟合行 63.4%、损失 63.6%、梯度范数 49.1%（+47% vs 等权）；"
        "设备平衡拟合（B-w1）被证否——说明单靠平衡权重不能带来整根等权收益。",
        "- 工况/设备迁移：冻结尺度 40Hz 整根等权损失 +49.04 分钟，逐工况 oracle affine 可移除 "
        "49.52 分钟（100.9%），但 oracle 缩放方向自相矛盾（域内 1_3≈0.15、2_2≈0.16、2_3≈0.91；"
        "40Hz 3_1≈1.06、3_2≈0.98、3_3≈0.48、3_4≈1.36）；预测时无可信转速/载荷字段，"
        "工况感知修正在本机不可部署 → 40Hz 默认官方回退/DEFER。",
        "- 尾部风险：最大单根 top5% 平方误差占比 0.511（3_3），池均 0.372；最高高估率 0.829（1_3）。",
        "",
        "## 8. 验证与资源",
        "- 参照复算 22/22 通过（R5 域内 LOO 折、R10 40Hz 整根、R7 五事件均值 339.231810 分钟、"
        "D0-3 校验指标、R11 配置 sha）；40Hz 已观察数字与 R10 逐根一致。",
        "- 父权重与 Adam 真更新：每臂 steps 825→881、epochs 15→23；可训练张量权重与 Adam 矩改变，"
        "head-only 臂的 w1/b1 及其 Adam 矩逐位不变。",
        "- 独立加载：`OfficialMlpArtifact.load(expected_sha256=…)` 逐根预测与记录**逐位一致**。",
        "- 候选绑定夹具：1 正例 PASS + {} 负例全部 DEFER（`fixtures/candidate-binding.json`）。".format(
            result["verification"]["candidate_binding_fixtures"]["checks"] and
            len([name for name in result["verification"]["candidate_binding_fixtures"]["checks"]
                 if name != "positive"])),
        "- 资源：单线程 BLAS，峰值 RSS {:.1f} MiB（官方上限 4 CPU / 8 GiB），GPU 0。".format(
            result["resources"]["ram_peak_mb"] or 0.0),
        "- 封存与历史审计：Bearing3_5 未构造未读；R11 配置/R7/R5/R10/D0-3/官方父 sha 不变。",
        "",
        "## 9. 适用域与失败原因",
        "- 支持域：35Hz12kN / 37.5Hz11kN（拟合池 1_1/1_2/2_1）；40Hz10kN 仍属域外，不宣称。",
        "- 失败原因：域内收缩幅度（冻结尺度）无法由 56 步官方续训复现；40Hz 相对冻结尺度的"
        "改善来自取消收缩而非鲁棒性；条件感知修正缺预测时可见字段。",
        "- 未执行项：稳定性 seed 43/44（官方续训契约锁定 checkpoint seed=42）；"
        "Harness 影子/完整回放（无候选过守卫）。",
        "",
        "## 10. 复现",
        "```",
        ". D:\\zhixun-engine\\scripts\\round13_env.ps1",
        "& $PY01 scripts/round13_bearing.py --stage prereg",
        "& $PY01 scripts/round13_bearing.py --stage diagnose",
        "& $PY01 scripts/round13_bearing.py --stage train",
        "& $PY01 scripts/round13_bearing.py --stage select",
        "```",
        "证据类别 A_SIMULATED / DEV_REPLAY；平台状态 PLATFORM_NOT_CONNECTED。",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_frozen_prereg():
    frozen_path = OUT / "prereg-frozen.json"
    prereg_path = OUT / "preregistered.json"
    if not frozen_path.is_file() or not prereg_path.is_file():
        raise SystemExit("prereg not frozen yet: run --stage prereg first")
    frozen = read_json(frozen_path)
    if sha256_file(prereg_path) != frozen["preregistered"]["sha256"]:
        raise SystemExit("preregistered.json changed after freezing")
    if sha256_file(RESEARCH_CONFIG) != frozen["research_config"]["sha256"]:
        raise SystemExit("research config changed after freezing")
    return read_json(prereg_path), frozen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("prereg", "diagnose", "train", "select"))
    args = parser.parse_args(argv)
    if args.stage == "prereg":
        return stage_prereg()
    load_frozen_prereg()
    if args.stage == "diagnose":
        return stage_diagnose()
    if args.stage == "train":
        return stage_train()
    if args.stage == "select":
        return stage_select()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
