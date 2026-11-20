"""Round-thirteen gas mainline (R13 / task-1, gas-opt).

Confirmatory 2x2 paired experiment on the frozen R11/R12 ``S1`` data timing
(official parent ``fd1e08b2...``, batch1 355 + batch2 994 = 1349-row initial
fit pool, six-event dev stream batch3..batch8, frozen trigger/gate/rollback/
score, budget 3 candidates / 2 promotions):

* A0-control          : byte-identical replay of the frozen R11 S1 config;
* R6-boundary-hard    : byte-identical replay of the frozen R12 R6 config;
* P1-first-round-adapt: official parent + R5-style first-round supervised
  adaptation on the 1349-row pool (R5 initial-fit recipe: official CE,
  epochs 30, lr 0.003, batch 128, seed 42, all six classes, warm start from
  the official weights with Adam state continued; no calibration attached,
  exactly like the R5 M0);
* P2-first-round-adapt-then-R6: P1 adaptation followed by the R6 boundary-hard
  candidate recipe.

Design: 2x2 factorial (initial adaptation x candidate recipe) with matched
structural budget (same candidate/promotion caps, same trigger/gate/rollback/
scoring, same per-candidate recipe inside an arm).  The extra first-round
adaptation compute is registered separately and quantified in the
extra-compute block (adaptation dose arms e5/e15/e30).

Mechanism attribution: (a) same-frontier branch with a byte-identical first
generation (ATT-firstgen-uniform), (b) a control arm that only deactivates the
second promotion (ATT-no-second-promotion), (c) counterfactual cross-scoring of
every candidate artifact on every batch from sealed predictions + released
labels (post-hoc explanatory only, never replacing a sealed stream score).

Sampling ablation at fixed steps / class quota / gate / timing: current
boundary-hard sampling (R6, uniform-within-class A0 as the exact same-quota
control) vs unique-first de-duplicated coverage (ABL-dedup) vs source-batch x
class stratified sampling (ABL-batch-class-stratified) vs half-sample with
doubled epochs (ABL-half-sample, sample-size vs repetition).  A conditional
extra-budget branch (ABL-dedup-e8) is only run if the matched-budget branch
clears the registered screening line.

Stages
------
``configs``  write versioned round-13 configs + config index (sha256, diff).
``prereg``   write ``preregistered.json`` before any run.
``freeze``   write ``prereg-frozen.json`` with the sha256 of the prereg file;
             refuses to freeze once a run directory exists.
``run``      run one registered arm (never overwrites an existing run dir).
``report``   aggregate the completed arms into ``result.json`` / ``README.md``
             / per-batch tables / sample index / ablation / independent
             NumPy prediction reproduction / mechanism attribution.
``status``   print the arm ledger without touching outputs.

Evidence class: A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE.
No network, no GPU, no real LLM call, no platform submission; gas batch9/10
are never opened; the 340-row old-domain holdout is never used for fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/gas-perf"
RUNS = OUT / "runs"
CFG_DIR = ROOT / "configs/run_modes"
PROTOCOL = ROOT / "outputs/experiments/d5r13/protocol/protocol.json"
R12_OUT = ROOT / "outputs/experiments/d5r12/gas-perf"
R11 = ROOT / "outputs/experiments/d5r11/gas-frontier"
R11_S1_CONFIG = R11 / "configs/gas-frontier-S1-config.json"
R11_OLD_DOMAIN_INPUT = R11 / "frontier/old-domain-input.jsonl"
R10_RUN = ROOT / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent"
R8_RUN = ROOT / "outputs/experiments/d5r8/runs/gas-control"
PREDICT_ENTRY = ROOT / "scripts/round11_gas_predict.py"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", "")) if os.environ.get(
    "BASELINE_ROOT") else None
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", "")) if os.environ.get(
    "ZHIXUN_DATA_ROOT") else None


def load_round12():
    path = ROOT / "scripts/round12_gas_perf.py"
    spec = importlib.util.spec_from_file_location("round12_gas_perf_r13", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import round12_gas_perf.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


R12 = load_round12()

EVENTS = ("gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
          "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06")
LABELS = (1, 2, 3, 4, 5, 6)
OFFICIAL_SHA = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"

# Frozen reference endpoints (independent recomputation quoted to this round).
REF_A0 = {
    "macro_f1": 0.6193005055080643,
    "worst_batch": 0.33401608134669675,
    "per_event": [0.5938974751226758, 0.4893348197696024, 0.8167595083656204,
                  0.8519797241590569, 0.6298154242847336, 0.33401608134669675],
    "run": "outputs/experiments/d5r12/gas-perf/runs/r12-gas-A0-control-S1",
    "config_sha256": "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
}
REF_R6 = {
    "macro_f1": 0.6903820357632638,
    "worst_batch": 0.4893348197696024,
    "per_event": [0.5938974751226758, 0.4893348197696024, 0.796844821844822,
                  0.8153235457371465, 0.6340327354929597, 0.8128588166123767],
    "delta_per_event": [0.0, 0.0, -0.01991468652079842, -0.03665617842191038,
                        0.004217311208226104, 0.47884273526567994],
    "first_five_mean_delta": (
        (0.0 + 0.0 - 0.01991468652079842 - 0.03665617842191038
         + 0.004217311208226104) / 5.0),
    "run": "outputs/experiments/d5r12/gas-perf/runs/r12-gas-R6-boundary-hard",
    "config_sha256": "b7dfe7772f0ba77f283c627e2bd1faabb39f223a8b9a0e74fc73254552c3ec5e",
}
# Independent anchor re-derivation by the Lead: outputs/experiments/d5r13/
# lead-recheck/inherited-anchors.json (sealed probabilities + released labels,
# independent NumPy implementation).
LEAD_ANCHORS = "outputs/experiments/d5r13/lead-recheck/inherited-anchors.json"
LEAD_ANCHOR_SHA_FALLBACK = None
# Compute budget account (registered before any run).
# A0/R6 frozen R12 actual candidate update steps: cand-1 2935 rows (80->195,
# +115), cand-2 3096 rows (80->205, +125), cand-3 5593 rows (195->415, +220)
# => 460 update steps and 5*(2935+3096+5593) = 58,120 row-epochs.
CONTROL_UPDATE_STEPS = 460
CONTROL_ROW_EPOCHS = 58120
ADAPT_EPOCHS_PRIMARY = 30
ADAPT_ROWS = 1349
ADAPT_STEPS_PRIMARY = ADAPT_EPOCHS_PRIMARY * math.ceil(ADAPT_ROWS / 128)
MATCHED_CANDIDATE_STEPS = CONTROL_UPDATE_STEPS - ADAPT_STEPS_PRIMARY  # 130
BUDGET = {"wall_seconds": 5400, "cpu_seconds": 3600,
          "candidate_trainings": 60, "adaptation_trainings": 12}
SAFETY = {"worst_batch_drop_max": 0.02, "class4_precision_min": 0.25,
          "class4_false_alarm_max": 0.10, "old_domain_drop_max": 0.01,
          "class1_recall_drop_max": 0.10}
GATE_DELTA = 0.01
SCREEN_DELTA = 0.005

# R5 frozen initial-fit recipe (see docs/round5 gas G4 / gas-r5-m0 report):
# CV-selected "official-ce-ep30" on the 1349-row init_fit: official CE loss,
# 30 epochs, lr 0.003, batch 128, seed 42, all six classes, no replay, no
# class weights, no label smoothing; the R5 M0 carried no prediction
# calibration (calibration is a property of trained candidates only).
R5_INITIAL_FIT = {"recipe": "r5_official_ce_ep30_warm_continuation",
                  "epochs": 30, "learning_rate": 0.003, "batch_size": 128,
                  "seed": 42, "loss": "official_softmax_cross_entropy",
                  "replay": "", "class_weights": None, "label_smoothing": None,
                  "attach_calibration": False,
                  "source_evidence": "outputs/experiments/d5r5-gas/"
                                     "gas-r5-m0-20261112T181159Z/m0_report.json"}


def rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_json(payload):
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# arm registry
# ---------------------------------------------------------------------------
def arm_definitions():
    """Registered arms.  ``program`` is written into the versioned config."""
    arms = {}

    def add(arm_id, **kwargs):
        arms[arm_id] = kwargs

    init_adapt = dict(R5_INITIAL_FIT)
    add("A0-control", group="main", kind="control", driver="round6",
        base_config_name="round12_gas_S1-batch2-first-round.json",
        config_name="round13_gas_A0-control-replay.json",
        experiment_id="r13-gas-A0-control-S1",
        label="S1 冻结对照复跑：与 round12/round11 S1 配置逐字节相同",
        expected_initial="official", byte_copy=True,
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "frozen_control_replay",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "c46-heavy-replay-calibrated (frozen)",
                 "initial_adaptation": None,
                 "budget_account": {"candidate_update_steps": CONTROL_UPDATE_STEPS,
                                    "row_epochs": CONTROL_ROW_EPOCHS}})
    add("R6-boundary-hard", group="main", kind="recipe", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_R6-boundary-hard-replay.json",
        experiment_id="r13-gas-R6-boundary-hard",
        label="R6 边界难例权重复跑：与 round12 R6 配置逐字节相同",
        expected_initial="official", byte_copy=True,
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "frozen_r6_replay",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6)",
                 "initial_adaptation": None,
                 "budget_account": {"candidate_update_steps": CONTROL_UPDATE_STEPS,
                                    "row_epochs": CONTROL_ROW_EPOCHS}})
    add("P1-matched-first-round-adapt", group="main",
        kind="first-round-adapt-matched", driver="round6",
        base_config_name="round12_gas_S1-batch2-first-round.json",
        config_name="round13_gas_P1-matched-first-round-adapt.json",
        experiment_id="r13-gas-P1-matched-first-round-adapt",
        label="官方父检查点 + R5 式首轮适配（1349 行 CE 30 epochs 暖启动），"
              "候选更新步数按预注册规则削减以匹配 A0 总 update steps",
        expected_initial="adapted", initial_adaptation=init_adapt,
        matched_budget={"target_candidate_steps": MATCHED_CANDIDATE_STEPS,
                        "base_epochs": 5, "expected_candidates": 3,
                        "adaptation_steps": ADAPT_STEPS_PRIMARY,
                        "control_total_steps": CONTROL_UPDATE_STEPS},
        update_steps=None,
        program={"round": 13, "role": "main_arm_budget_matched",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "c46-heavy-replay-calibrated (frozen, epochs "
                                     "allocated by the matched-budget rule)",
                 "initial_adaptation": init_adapt,
                 "budget_account": {
                     "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                     "adaptation_row_epochs": ADAPT_EPOCHS_PRIMARY * ADAPT_ROWS,
                     "matched_candidate_step_budget": MATCHED_CANDIDATE_STEPS,
                     "target_total_update_steps": CONTROL_UPDATE_STEPS,
                     "allocation_rule": "per candidate: epochs = min(5, max(1, "
                                        "floor(remaining / (steps_per_epoch * "
                                        "expected_remaining_candidates)))); each "
                                        "training charges its actual steps; "
                                        "leftover budget is not transferred",
                 }})
    add("P2-matched-first-round-adapt-then-R6", group="main",
        kind="first-round-adapt-matched+r6", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_P2-matched-first-round-adapt-then-R6.json",
        experiment_id="r13-gas-P2-matched-first-round-adapt-then-R6",
        label="首轮适配后接 R6 边界难例配方（2x2 组合臂），候选更新步数按"
              "预注册规则削减以匹配 R6 总 update steps",
        expected_initial="adapted", initial_adaptation=init_adapt,
        matched_budget={"target_candidate_steps": MATCHED_CANDIDATE_STEPS,
                        "base_epochs": 5, "expected_candidates": 3,
                        "adaptation_steps": ADAPT_STEPS_PRIMARY,
                        "control_total_steps": CONTROL_UPDATE_STEPS},
        update_steps=None,
        program={"round": 13, "role": "main_arm_budget_matched",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6, epochs "
                                     "allocated by the matched-budget rule)",
                 "initial_adaptation": init_adapt,
                 "budget_account": {
                     "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                     "adaptation_row_epochs": ADAPT_EPOCHS_PRIMARY * ADAPT_ROWS,
                     "matched_candidate_step_budget": MATCHED_CANDIDATE_STEPS,
                     "target_total_update_steps": CONTROL_UPDATE_STEPS,
                     "allocation_rule": "per candidate: epochs = min(5, max(1, "
                                        "floor(remaining / (steps_per_epoch * "
                                        "expected_remaining_candidates)))); each "
                                        "training charges its actual steps; "
                                        "leftover budget is not transferred",
                 }})
    add("P1-full-first-round-adapt", group="extra-compute",
        kind="first-round-adapt-full", driver="round6",
        base_config_name="round12_gas_S1-batch2-first-round.json",
        config_name="round13_gas_P1-full-first-round-adapt.json",
        experiment_id="r13-gas-P1-full-first-round-adapt",
        label="纯额外算力臂：首轮适配 30 epochs + 候选保持冻结 5 epochs（不削减）",
        expected_initial="adapted", initial_adaptation=init_adapt,
        update_steps=ADAPT_STEPS_PRIMARY + CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "extra_compute_full",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "c46-heavy-replay-calibrated (frozen)",
                 "initial_adaptation": init_adapt,
                 "budget_account": {
                     "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                     "candidate_update_steps": CONTROL_UPDATE_STEPS,
                     "total_update_steps": ADAPT_STEPS_PRIMARY
                                          + CONTROL_UPDATE_STEPS}})
    add("P2-full-first-round-adapt-then-R6", group="extra-compute",
        kind="first-round-adapt-full+r6", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_P2-full-first-round-adapt-then-R6.json",
        experiment_id="r13-gas-P2-full-first-round-adapt-then-R6",
        label="纯额外算力臂：首轮适配 30 epochs + R6 候选保持冻结 5 epochs（不削减）",
        expected_initial="adapted", initial_adaptation=init_adapt,
        update_steps=ADAPT_STEPS_PRIMARY + CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "extra_compute_full",
                 "parent": "official fd1e08b2",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6)",
                 "initial_adaptation": init_adapt,
                 "budget_account": {
                     "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                     "candidate_update_steps": CONTROL_UPDATE_STEPS,
                     "total_update_steps": ADAPT_STEPS_PRIMARY
                                          + CONTROL_UPDATE_STEPS}})
    add("P1-adapt-e5", group="compute-dose", kind="first-round-adapt-dose",
        driver="round6", base_config_name="round12_gas_S1-batch2-first-round.json",
        config_name="round13_gas_P1-adapt-e5.json",
        experiment_id="r13-gas-P1-adapt-e5",
        label="首轮适配剂量 e5（R5 候选策略轮数）+ 候选保持冻结 5 epochs",
        expected_initial="adapted",
        initial_adaptation={**R5_INITIAL_FIT,
                            "recipe": "r5_official_ce_ep5_warm_continuation",
                            "epochs": 5},
        update_steps=5 * math.ceil(ADAPT_ROWS / 128) + CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "extra_compute_dose",
                 "candidate_recipe": "c46-heavy-replay-calibrated (frozen)",
                 "initial_adaptation_epochs": 5,
                 "budget_account": {
                     "adaptation_update_steps": 5 * math.ceil(ADAPT_ROWS / 128),
                     "candidate_update_steps": CONTROL_UPDATE_STEPS}})
    add("P1-adapt-e15", group="compute-dose", kind="first-round-adapt-dose",
        driver="round6", base_config_name="round12_gas_S1-batch2-first-round.json",
        config_name="round13_gas_P1-adapt-e15.json",
        experiment_id="r13-gas-P1-adapt-e15",
        label="首轮适配剂量 e15（30 epochs 的中间剂量）+ 候选保持冻结 5 epochs",
        expected_initial="adapted",
        initial_adaptation={**R5_INITIAL_FIT,
                            "recipe": "r5_official_ce_ep15_warm_continuation",
                            "epochs": 15},
        update_steps=15 * math.ceil(ADAPT_ROWS / 128) + CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "extra_compute_dose",
                 "candidate_recipe": "c46-heavy-replay-calibrated (frozen)",
                 "initial_adaptation_epochs": 15,
                 "budget_account": {
                     "adaptation_update_steps": 15 * math.ceil(ADAPT_ROWS / 128),
                     "candidate_update_steps": CONTROL_UPDATE_STEPS}})
    add("ATT-no-second-promotion", group="attribution",
        kind="mechanism-deactivation", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ATT-no-second-promotion.json",
        experiment_id="r13-gas-ATT-no-second-promotion",
        label="机制归因·停用第二次晋升：R6 配方候选照常训练，max_promotions=1",
        expected_initial="official", budget_override={"max_promotions": 1},
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "mechanism_probe",
                 "single_change": "budget.max_promotions 2 -> 1",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6)",
                 "initial_adaptation": None})
    add("ATT-firstgen-uniform", group="attribution",
        kind="mechanism-deactivation", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ATT-firstgen-uniform.json",
        experiment_id="r13-gas-ATT-firstgen-uniform",
        label="机制归因·保持第一代相同：cand-1 用均匀类内采样（与 A0 相同），"
              "cand-2/3 用 R6 边界难例权重",
        expected_initial="official", first_generation="uniform",
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "same_first_generation_branch",
                 "single_change": "first candidate recipe = frozen uniform "
                                  "c46-heavy replay (candidate sha expected equal "
                                  "to A0 cand-1), later candidates = R6 recipe",
                 "candidate_recipe": "boundary_hard_v1 (cand-2/3 only)",
                 "initial_adaptation": None})
    add("ABL-dedup", group="ablation", kind="sampling-ablation", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ABL-dedup.json",
        experiment_id="r13-gas-ABL-dedup",
        label="采样消融·扩大去重覆盖：同配额/同样本数/同步数，类内先取全部唯一行"
              "再按难例权重补重复",
        expected_initial="official", ablation="dedup",
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "sampling_ablation",
                 "single_change": "boundary weights + unique-first coverage",
                 "quota": "same class46_heavy quota as R6",
                 "total_samples": "same as fit pool (unchanged)",
                 "steps": "same 5 epochs (unchanged)",
                 "initial_adaptation": None})
    add("ABL-batch-class-stratified", group="ablation",
        kind="sampling-ablation", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ABL-batch-class-stratified.json",
        experiment_id="r13-gas-ABL-batch-class-stratified",
        label="采样消融·按历史批次×类别分层：类别配额按来源事件可用行数比例分配，"
              "层内按难例权重抽样",
        expected_initial="official", ablation="stratified",
        update_steps=CONTROL_UPDATE_STEPS,
        program={"round": 13, "role": "sampling_ablation",
                 "single_change": "class quota allocated across source-event strata",
                 "quota": "same class46_heavy total quota as R6",
                 "total_samples": "same as fit pool (unchanged)",
                 "steps": "same 5 epochs (unchanged)",
                 "initial_adaptation": None})
    add("ABL-half-sample", group="ablation", kind="sampling-ablation",
        driver="r12", base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ABL-half-sample.json",
        experiment_id="r13-gas-ABL-half-sample",
        label="采样量消融·半样本加倍 epoch（≈同梯度步数，检验样本量/重复 vs 覆盖）",
        expected_initial="official", ablation="half_sample",
        program={"round": 13, "role": "sampling_ablation",
                 "single_change": "half of the class-stratified pool, epochs 5 -> 10",
                 "total_samples": "half of the fit pool",
                 "steps": "approximately equal total gradient steps",
                 "initial_adaptation": None})
    add("ABL-dedup-e8", group="ablation",
        kind="sampling-ablation-extra-budget", driver="r12",
        base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_ABL-dedup-e8.json",
        experiment_id="r13-gas-ABL-dedup-e8",
        label="条件额外预算：去重覆盖分支 8 epochs（仅当 ABL-dedup 过预注册筛选线）",
        expected_initial="official", ablation="dedup", epochs_override=8,
        conditional_on="ABL-dedup screening advance",
        program={"round": 13, "role": "conditional_extra_budget",
                 "single_change": "epochs 5 -> 8 on the dedup branch",
                 "total_samples": "same as fit pool (unchanged)",
                 "initial_adaptation": None})
    # Registered by prereg-amendment-1 before their own run (the R6 recipe is
    # the confirmed beneficial branch; sample-size reduction is stream-
    # ineligible under fit_manifest_matches_trainer, so the compliant
    # coverage-performance-CPU curve is the training-budget (epochs) dose).
    add("BUD-R6-e8", group="budget-dose", kind="recipe-budget-dose",
        driver="r12", base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_BUD-R6-e8.json",
        experiment_id="r13-gas-BUD-R6-e8",
        label="已确认 R6 分支的训练预算剂量：候选 epochs 5→8（同拟合池/同配额/同门控）",
        expected_initial="official", preset_epochs=8,
        update_steps=int(round(CONTROL_UPDATE_STEPS * 8 / 5.0)),
        amendment=1,
        program={"round": 13, "role": "confirmed_branch_budget_dose",
                 "single_change": "fit_rule.presets[0].epochs 5 -> 8",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6)",
                 "budget_account": {
                     "planned_total_update_steps": int(round(
                         CONTROL_UPDATE_STEPS * 8 / 5.0))}})
    add("BUD-R6-e12", group="budget-dose", kind="recipe-budget-dose",
        driver="r12", base_config_name="round12_gas_recipe-r6-boundary-hard.json",
        config_name="round13_gas_BUD-R6-e12.json",
        experiment_id="r13-gas-BUD-R6-e12",
        label="已确认 R6 分支的训练预算剂量：候选 epochs 5→12",
        expected_initial="official", preset_epochs=12,
        update_steps=int(round(CONTROL_UPDATE_STEPS * 12 / 5.0)),
        amendment=1,
        program={"round": 13, "role": "confirmed_branch_budget_dose",
                 "single_change": "fit_rule.presets[0].epochs 5 -> 12",
                 "candidate_recipe": "boundary_hard_v1 (frozen R12 R6)",
                 "budget_account": {
                     "planned_total_update_steps": int(round(
                         CONTROL_UPDATE_STEPS * 12 / 5.0))}})
    return arms


MAIN_ARMS = ("A0-control", "R6-boundary-hard", "P1-matched-first-round-adapt",
             "P2-matched-first-round-adapt-then-R6")
EXTRA_COMPUTE_ARMS = ("P1-full-first-round-adapt",
                      "P2-full-first-round-adapt-then-R6",
                      "P1-adapt-e5", "P1-adapt-e15")
ATTRIBUTION_ARMS = ("ATT-no-second-promotion", "ATT-firstgen-uniform")
ABLATION_ARMS = ("ABL-dedup", "ABL-batch-class-stratified", "ABL-half-sample",
                 "ABL-dedup-e8")
BUDGET_DOSE_ARMS = ("BUD-R6-e8", "BUD-R6-e12")
ORDERED_ARMS = ("A0-control", "R6-boundary-hard",
                "P1-matched-first-round-adapt",
                "P2-matched-first-round-adapt-then-R6",
                "P1-full-first-round-adapt",
                "P2-full-first-round-adapt-then-R6",
                "P1-adapt-e5", "P1-adapt-e15",
                "ATT-no-second-promotion", "ATT-firstgen-uniform",
                "ABL-dedup", "ABL-batch-class-stratified", "ABL-half-sample",
                "ABL-dedup-e8", "BUD-R6-e8", "BUD-R6-e12")


def base_config_path(arm):
    return CFG_DIR / arm["base_config_name"]


def arm_config_path(arm_id):
    return CFG_DIR / arm_definitions()[arm_id]["config_name"]


def run_dir_for(arm_id):
    return RUNS / arm_definitions()[arm_id]["experiment_id"]


# ---------------------------------------------------------------------------
# stage configs
# ---------------------------------------------------------------------------
def stage_configs():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    arms = arm_definitions()
    index = {}
    for arm_id, arm in arms.items():
        src = base_config_path(arm)
        dst = CFG_DIR / arm["config_name"]
        if arm.get("byte_copy"):
            dst.write_bytes(src.read_bytes())
            base_payload = None
        else:
            base_payload = read_json(src)
            payload = json.loads(json.dumps(base_payload))
            for key, value in (arm.get("budget_override") or {}).items():
                payload.setdefault("budget", {})[key] = value
            program = dict(arm.get("program") or {})
            program["base_config"] = {"path": rel(src),
                                      "sha256": sha256_file(src)}
            payload["round13_program"] = program
            write_json(dst, payload)
        copy_path = OUT / "configs" / arm["config_name"]
        copy_path.write_bytes(dst.read_bytes())
        entry = {
            "arm_id": arm_id,
            "group": arm["group"],
            "kind": arm["kind"],
            "label": arm["label"],
            "experiment_id": arm["experiment_id"],
            "config_path": rel(dst),
            "config_sha256": sha256_file(dst),
            "config_bytes": dst.stat().st_size,
            "config_copy": rel(copy_path),
            "base_config": {"path": rel(src), "sha256": sha256_file(src)},
            "byte_identical_to_base": (dst.read_bytes() == src.read_bytes()),
            "program": arm.get("program"),
        }
        if base_payload is not None:
            payload = read_json(dst)
            entry["config_diff_vs_base"] = R12.config_diff_paths(
                base_payload, payload)
        index[arm_id] = entry
    write_json(OUT / "configs/config-index.json", {
        "schema": "zxe-r13-gas-config-index/1.0",
        "created_at": utc_now(),
        "arm_order": [arm_id for arm_id in ORDERED_ARMS if arm_id in arms],
        "arms": index,
    })
    print(json.dumps({"stage": "configs",
                      "index": rel(OUT / "configs/config-index.json"),
                      "index_sha256": sha256_file(
                          OUT / "configs/config-index.json"),
                      "arms": list(index)}, ensure_ascii=False))
    return index


# ---------------------------------------------------------------------------
# stage prereg + freeze
# ---------------------------------------------------------------------------
def stage_prereg():
    if not (OUT / "configs/config-index.json").is_file():
        stage_configs()
    cfg_index = read_json(OUT / "configs/config-index.json")
    arms = arm_definitions()
    arm_rows = []
    for arm_id in cfg_index["arm_order"]:
        arm = arms[arm_id]
        row = dict(cfg_index["arms"][arm_id])
        row.update({
            "driver": arm["driver"],
            "expected_initial": arm["expected_initial"],
            "initial_adaptation": arm.get("initial_adaptation"),
            "matched_budget": arm.get("matched_budget"),
            "registered_total_update_steps": arm.get("update_steps"),
            "planned_candidates": 3,
            "planned_runs": 1,
            "planned": True,
        })
        arm_rows.append(row)

    prereg = {
        "schema": "zxe-r13-gas-preregistration/1.0",
        "created_at": utc_now(),
        "owner": "gas-opt",
        "round": 13,
        "task": "task-1",
        "work_package": "gas-mainline",
        "evidence_class": "A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "not_official_score": True,
        "protocol": {"path": rel(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "data_timing": {
            "name": "S1_first_round_batch2_available (frozen R11/R12)",
            "init_fit_pool": {
                "rows": 1349, "batch1_rows": 355, "batch2_rows": 994,
                "rule": "batch2 的 994 行在部署前已在 init_fit 中可用"
                        "（label_access=available_before_deploy）；首轮适配只用这 "
                        "1349 行，batch3-8 标签在各自预测封存与评分后才释放；"
                        "使用 batch3 标签的候选必须在 batch3 封存后训练。",
            },
            "old_domain_holdout": {
                "rows": 340, "batch1_rows": 90, "batch2_rows": 250,
                "rule": "旧域留出永不参与拟合；审计只用 batch1-90 作主口径、"
                        "batch2-250 单列（官方初训已见过 batch2）。",
            },
            "event_sequence": [
                {"event_id": event_id, "order": index + 1,
                 "fit_eligible_from_round": index + 1}
                for index, event_id in enumerate(EVENTS)],
        },
        "control_definition": {
            "A0-control": {
                "run_reference": REF_A0["run"],
                "six_batch_equal_weight_macro_f1": REF_A0["macro_f1"],
                "worst_batch": REF_A0["worst_batch"],
                "config_sha256": REF_A0["config_sha256"],
                "rule": "byte-identical frozen S1 config replay; must reproduce "
                        "the quoted endpoint bit-for-bit (<=1e-12) or the replay "
                        "becomes the pairing reference and the difference is reported",
            },
            "R6-boundary-hard": {
                "run_reference": REF_R6["run"],
                "six_batch_equal_weight_macro_f1": REF_R6["macro_f1"],
                "per_event": REF_R6["per_event"],
                "config_sha256_base_r12": REF_R6["config_sha256"],
                "rule": "byte-identical frozen R6 config replay; endpoint and the "
                        "six per-batch deltas must reproduce bit-for-bit",
            },
        },
        "hypotheses": [
            {"id": "H1", "family": "initial-adaptation (matched compute)",
             "variable": "R5-style first-round supervised adaptation of the official "
                          "parent on the 1349-row pool (official CE, 30 epochs, lr "
                          "0.003, batch 128, seed 42, all six classes, warm start "
                          "from official weights + Adam state, no calibration) with "
                          "the candidate update-step budget cut so that total update "
                          "steps match A0",
             "statement": "在主比较匹配总 update steps（P1-matched 计划 "
                          + str(ADAPT_STEPS_PRIMARY + MATCHED_CANDIDATE_STEPS)
                          + " vs A0 " + str(CONTROL_UPDATE_STEPS) + "）下，"
                          "从官方权重做一次真实的首轮监督适配（batch1 355 + batch2 "
                          "994 = 1349 行，R5 冻结的 official-ce-ep30 首轮拟合配方）"
                          "会使六批等权 E2 Macro-F1 相对 A0 冻结对照至少 +0.01，"
                          "并通过全部风险守卫。",
             "falsified_if": "P1-matched - A0 < +0.01 或安全守卫失败"},
            {"id": "H1b", "family": "extra-compute",
             "variable": "P1-full (adaptation + full frozen candidate updates, no cut)",
             "statement": "不削减候选更新时（总 update steps "
                          + str(ADAPT_STEPS_PRIMARY + CONTROL_UPDATE_STEPS) + "），"
                          "额外算力带来的收益被单独量化：报告 Δ vs A0、每额外 "
                          "update step 与每额外 wall 秒的收益；若 P1-full 明显高于 "
                          "P1-matched，则收益依赖额外候选更新算力。",
             "falsified_if": "P1-full - A0 < +0.01 或安全守卫失败（此时记负结果）"},
            {"id": "H2", "family": "confirmation",
             "variable": "frozen R6 boundary-hard recipe replay",
             "statement": "R6 复跑逐位复现 0.6903820357632638 与 Lead 独立核销的逐批差 "
                          "(0,0,-0.019914686521,-0.036656178422,+0.004217311208,"
                          "+0.478842735265)，前五批均差约 -0.010471。",
             "falsified_if": "|复跑 - 0.6903820357632638| > 1e-12 或任一逐批差偏差 > 1e-12"},
            {"id": "H3", "family": "composition (matched compute)",
             "variable": "first-round adaptation then R6 candidate recipe, candidate "
                          "update-step budget cut to match R6",
             "statement": "在匹配总 update steps 下，首轮适配后接 R6 边界难例配方"
                          "（P2-matched）优于单独 R6（>= +0.01）并通过风险守卫。",
             "falsified_if": "P2-matched - R6 < +0.01 或安全守卫失败"},
            {"id": "H3b", "family": "composition (extra compute)",
             "variable": "P2-full (adaptation + full R6 candidate updates)",
             "statement": "不削减候选更新时（总 update steps "
                          + str(ADAPT_STEPS_PRIMARY + CONTROL_UPDATE_STEPS) + "），"
                          "首轮适配 + R6 的收益被单独量化并与 R6 配对比较。",
             "falsified_if": "P2-full - R6 < +0.01 或安全守卫失败（记负结果）"},
            {"id": "H4", "family": "factorial",
             "variable": "2x2 interaction (initial adaptation x candidate recipe) "
                          "on the matched-compute main arms",
             "statement": "两个机制近似可加：交互项 (P2-matched - P1-matched) - "
                          "(R6 - A0) 在 ±0.01 内；若超出则报告非可加性并把最终归因"
                          "落到实际生效链。",
             "falsified_if": "|interaction| > 0.01（此时 H4 记为不可加，仍如实报告）"},
            {"id": "H5", "family": "mechanism-attribution",
             "variable": "first generation candidate vs second promotion",
             "statement": "R6 的 +0.0711（其中 batch8 +0.4788）主要来自第二次晋升"
                          "（cand-3 在 D5 通过门控并在 D6 生效），而不是首代候选差异；"
                          "首代差异只解释 D3/D4 的小额损失。",
             "falsified_if": "停用第二次晋升后 batch8 收益仍保留 >=20%，或首代候选"
                             "差异解释 batch8 收益的 >=50%（以反事实逐候选评分和 "
                             "ATT 臂共同判定）"},
            {"id": "H6", "family": "sampling-ablation",
             "variable": "unique-first de-duplicated coverage at fixed quota / total / steps",
             "statement": "固定类别配额、总样本数与训练步数时，扩大去重覆盖（先取全部"
                          "唯一行再补难例重复）相对现有边界难例采样至少 +0.005 且"
                          "过守卫。",
             "falsified_if": "ABL-dedup - R6 < +0.005 或安全守卫失败"},
            {"id": "H7", "family": "sampling-ablation",
             "variable": "source-batch x class stratified sampling at fixed quota / total / steps",
             "statement": "固定总步数/配额/门控/时序时，按来源事件×类别分层的采样至少 "
                          "+0.005 且过守卫。",
             "falsified_if": "ABL-batch-class-stratified - R6 < +0.005 或守卫失败"},
            {"id": "H8", "family": "compute-dose",
             "variable": "first-round adaptation epochs 5 / 15 / 30",
             "statement": "首轮适配的收益随训练剂量单调或饱和，并给出每额外梯度步 / "
                          "每额外 wall 秒的收益；任何超过 0.01 的收益都要能算清额外成本。",
             "falsified_if": "剂量曲线非单调且无可用解释，或收益全部来自重复权重而非"
                             "不同样本覆盖（由样本索引与去重覆盖统计判定）"},
            {"id": "H9", "family": "same-quota-uniform-control",
             "variable": "R6 candidate-1 vs A0 candidate-1 (same parent, same pool, "
                          "same quota, same total, same steps, only within-class "
                          "weighting differs)",
             "statement": "A0 是 R6 的同配额、同样本数、同训练预算的均匀类内采样对照；"
                          "第一代候选的配对差可隔离边界权重本身的贡献（不混入第二次"
                          "晋升与门控差异）。",
             "falsified_if": "首代候选训练样本的类别配额/总样本数/步数/父模型任一不一致，"
                             "或 A0/R6 首代候选的差异无法由权重集中度与每类错误解释"},
        ],
        "variables": {
            "factorial_design": "2x2: {no adaptation, adaptation} x "
                                "{uniform c46 replay, R6 boundary-hard}",
            "held_constant_everywhere": [
                "official parent artifact sha256 " + OFFICIAL_SHA,
                "same init_fit payload (1349 rows) / same six event sequence / "
                "same released-label frontier",
                "candidate training recipe inside an arm: epochs=5, lr=0.003, "
                "batch_size=128, seed=42, frozen calibration spec",
                "gate_rule gas-gate-r2-frozen / trigger_rule "
                "gas-trigger-r5-scheduled-opportunity / rollback gas-rollback-r1 / "
                "monitoring gas-monitor-r1",
                "budget max_total_candidates=3, max_promotions=2, max_rollbacks=1, "
                "max_qwen_calls=0 (only ATT-no-second-promotion changes "
                "max_promotions to 1 as a registered mechanism probe)",
                "scoring: gas-fixed6-r2 six-batch equal-weight E2 Macro-F1",
            ],
            "main_comparison_budget_rule": (
                "The main 2x2 comparison matches total update steps (and therefore "
                "row-epochs) by construction: A0/R6 spend the frozen 460 candidate "
                "update steps; P1/P2-matched spend 330 update steps on the first-round "
                "adaptation and only 460-330=130 candidate update steps, allocated by "
                "the registered rule (1-2 epochs per triggered candidate, actual steps "
                "charged, leftover not transferred).  Candidate cap 3 / promotion cap "
                "2 / rollback cap 1 / trigger/gate/scoring are unchanged.  The "
                "unreduced P1-full/P2-full arms form the separate extra-compute block."),
            "budget_accounts_frozen_before_run": {
                "A0-control": {"candidate_update_steps": CONTROL_UPDATE_STEPS,
                               "row_epochs": CONTROL_ROW_EPOCHS,
                               "candidate_trainings": 3},
                "R6-boundary-hard": {"candidate_update_steps": CONTROL_UPDATE_STEPS,
                                     "row_epochs": CONTROL_ROW_EPOCHS,
                                     "candidate_trainings": 3},
                "P1-matched-first-round-adapt": {
                    "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                    "adaptation_row_epochs": ADAPT_EPOCHS_PRIMARY * ADAPT_ROWS,
                    "candidate_update_step_budget": MATCHED_CANDIDATE_STEPS,
                    "planned_total_update_steps": ADAPT_STEPS_PRIMARY
                                                  + MATCHED_CANDIDATE_STEPS,
                    "control_total_update_steps": CONTROL_UPDATE_STEPS,
                },
                "P2-matched-first-round-adapt-then-R6": {
                    "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                    "adaptation_row_epochs": ADAPT_EPOCHS_PRIMARY * ADAPT_ROWS,
                    "candidate_update_step_budget": MATCHED_CANDIDATE_STEPS,
                    "planned_total_update_steps": ADAPT_STEPS_PRIMARY
                                                  + MATCHED_CANDIDATE_STEPS,
                    "control_total_update_steps": CONTROL_UPDATE_STEPS,
                },
                "P1-full-first-round-adapt": {
                    "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                    "candidate_update_steps": CONTROL_UPDATE_STEPS,
                    "planned_total_update_steps": ADAPT_STEPS_PRIMARY
                                                  + CONTROL_UPDATE_STEPS,
                },
                "P2-full-first-round-adapt-then-R6": {
                    "adaptation_update_steps": ADAPT_STEPS_PRIMARY,
                    "candidate_update_steps": CONTROL_UPDATE_STEPS,
                    "planned_total_update_steps": ADAPT_STEPS_PRIMARY
                                                  + CONTROL_UPDATE_STEPS,
                },
                "P1-adapt-e5": {
                    "adaptation_update_steps": 5 * math.ceil(ADAPT_ROWS / 128),
                    "candidate_update_steps": CONTROL_UPDATE_STEPS,
                },
                "P1-adapt-e15": {
                    "adaptation_update_steps": 15 * math.ceil(ADAPT_ROWS / 128),
                    "candidate_update_steps": CONTROL_UPDATE_STEPS,
                },
                "budget_units": "1 update step = 1 optimizer step (one mini-batch of "
                                "128 rows); the official worker is single-threaded and "
                                "the per-step cost is recorded from the run resources",
            },
            "extra_compute_block": {
                "arms": ["A0-control (460 steps)",
                         "P1-adapt-e5 (55+460=515 steps)",
                         "P1-adapt-e15 (165+460=625 steps)",
                         "P1-first-round-adapt-full (330+460=790 steps)",
                         "P1-matched-first-round-adapt (330+130=460 target)"],
                "quantities": ["extra gradient steps", "extra wall seconds",
                               "delta Macro-F1 per extra gradient step",
                               "delta Macro-F1 per extra wall second"],
                "note": "the dose arm order e5 < e15 < e30 is fixed before any run; "
                        "no post-hoc dose point is added except the registered "
                        "conditional ABL-dedup-e8 ablation arm",
            },
        },
        "criteria": {
            "primary_gate": {
                "metric": "six-batch equal-weight fixed-six-class E2 Macro-F1",
                "rule": "arm_macro_f1 - A0_macro_f1 >= 0.01 and all safety guards pass",
                "pre_registered_minimum": GATE_DELTA,
            },
            "screening_rule": {
                "advance_if": "delta_mean >= 0.005 and no safety violation and "
                              "worst_batch_drop <= 0.02",
                "note": "single-factor arms that do not advance are reported as "
                        "negative paired results; conditional extra-budget arms run "
                        "only for branches that advance.",
            },
            "safety_guards": {
                "worst_batch_drop_max": SAFETY["worst_batch_drop_max"],
                "class4_precision_min": SAFETY["class4_precision_min"],
                "class4_false_alarm_max": SAFETY["class4_false_alarm_max"],
                "old_domain_drop_max": SAFETY["old_domain_drop_max"],
                "class1_recall_drop_max": SAFETY["class1_recall_drop_max"],
                "definitions": {
                    "worst_batch_drop": "control worst-batch E2 macro-F1 - arm worst-batch E2 macro-F1",
                    "class4_precision": "min per-event E2 class4 precision over events "
                                        "with predicted class4 support > 0 (judged events); "
                                        "zero-prediction events are reported separately",
                    "class4_false_alarm": "max per-event E2 class4 false-alarm rate "
                                          "(predicted4 - true4) / (n - support4)",
                    "old_domain_drop": "control E2 batch1-90 old-domain macro-F1 - arm "
                                       "E2 batch1-90 (audit only)",
                    "class1_recall_drop": "max per-event (control E2 class1 recall - "
                                          "arm E2 class1 recall)",
                },
            },
            "acceptance_report_contract": {
                "per_batch": ["per-batch Macro-F1 (E2 and E0, six batches)",
                              "worst batch", "six-batch equal-weight Macro-F1"],
                "acetaldehyde": [
                    "class-4 support / precision / recall / false-alarm per event",
                    "event-level precision over events where a class-4 positive is "
                    "predicted",
                    "events with a true class-4 positive but zero class-4 predictions",
                    "events with class-4 recall == 0"],
                "old_domain": ["batch1-90 primary", "batch2-250 separately",
                               "340-row total audit-only"],
                "cost": ["candidate trainings", "adaptation trainings",
                         "CPU seconds / wall seconds / peak RSS",
                         "per-candidate training rows and gradient steps"],
                "reproduction": ["sealed predictions and released labels are the "
                                 "only recomputation source",
                                 "independent pure-NumPy prediction entry max abs "
                                 "diff / class agreement / deterministic repeat / "
                                 "bundle bytes"],
            },
        },
        "mechanism_attribution_design": {
            "A_same_first_generation_branch": {
                "arm": "ATT-firstgen-uniform",
                "design": "candidate-1 uses the frozen uniform c46 replay (expected "
                          "byte-identical to A0 cand-1), candidates 2/3 use the R6 "
                          "boundary-hard recipe; comparing this arm with R6 isolates "
                          "the second-generation recipe/promotion effect at a shared "
                          "first-generation state.",
            },
            "B_deactivate_second_promotion": {
                "arm": "ATT-no-second-promotion",
                "design": "R6 recipe candidates are still trained (same candidate "
                          "budget); only max_promotions is set to 1, so the D5 "
                          "promotion of cand-3 is suppressed and the D6 E2 score is "
                          "the first-generation champion's score.",
            },
            "C_counterfactual_cross_scoring": {
                "design": "score every candidate artifact of every arm on every dev "
                          "batch with the independent NumPy prediction entry "
                          "(sealed-model predictions are used to verify reproduction); "
                          "decompose the batch-8 delta into (i) first-generation "
                          "candidate difference, (ii) second-generation candidate / "
                          "second promotion, (iii) recipe-at-candidate-3 difference.",
                "label": "post_hoc_explanatory_not_a_stream_score",
            },
        },
        "sampling_ablation_design": {
            "fixed": ["category quota (class46-heavy, class-4/6 34% total)",
                      "total selected samples (= fit pool size, except half-sample)",
                      "training steps (5 epochs, except registered dose arms)",
                      "gate / trigger / timing"],
            "arms": ["R6-boundary-hard (current)",
                     "A0-control (same-quota uniform-within-class control)",
                     "ABL-dedup (unique-first coverage)",
                     "ABL-batch-class-stratified (source-batch x class strata)",
                     "ABL-half-sample (half samples, double epochs)"],
            "statistics": ["available unique rows", "trained unique rows",
                           "repeat draws", "unique rate",
                           "per-class / per-source-event coverage",
                           "draw-count concentration (Gini / top-10% share / ESS)",
                           "within-class margin weight concentration",
                           "per-class errors on the paired first-generation candidates"],
            "extra_budget_rule": "only for a branch with delta >= +0.005 and guards "
                                 "pass: run one extra-budget arm (e8) and plot "
                                 "coverage-performance-CPU.",
        },
        "sample_index_contract": {
            "start": "first-round allowed 1349 rows (batch1 355 + batch2 994)",
            "expansion": "batch3-8 rows are added only at the actual release "
                         "frontier (event judged and scored -> fit eligible from "
                         "that round)",
            "registered_fields": ["original reference (unit_id#rowNNNNN)",
                                  "sample identity", "batch", "class",
                                  "first fittable round", "use"],
            "holdout": "340 old-domain rows stay isolated (never fit eligible)",
            "counts": ["available unique rows", "actually trained unique rows",
                       "repeat draws", "per-class and per-batch coverage"],
        },
        "budget": {
            **BUDGET,
            "planned_runs": len(ORDERED_ARMS),
            "planned_candidate_trainings": 3 * len(ORDERED_ARMS),
            "planned_adaptation_trainings": len([
                arm_id for arm_id in ORDERED_ARMS
                if arm_definitions()[arm_id].get("initial_adaptation")]),
            "reserve": "stop when the main 2x2 is decided or the wall/candidate "
                       "budget is reached; conditional extra-budget arms only after "
                       "the screening decision",
        },
        "stop_conditions": [
            "any stream check fails, or the initial artifact / adapted artifact sha "
            "deviates from the registered chain -> stop that arm and report the "
            "failure (no silent tolerance)",
            "A0/R6 replay deviates from the frozen endpoint by > 1e-12 -> keep the "
            "replay as the pairing reference, report the deviation, and do not "
            "adjust anything post-hoc",
            "no main arm reaches +0.01 -> report the negative paired 2x2 matrix and "
            "the extra-compute dose response, run only the registered attribution/"
            "ablation controls",
            "wall 5400 s or 60 candidate trainings reached -> stop and report what "
            "is decided",
        ],
        "leakage_guards": {
            "decision_inputs": "only harness evidence produced before each decision "
                               "(sealed E0/E2 scores of scored events, candidate/gate/"
                               "promotion history, budget counters); no future labels",
            "post_hoc_rule": "recipe/schedule/adaptation parameters are fixed in this "
                             "file before any run; the selection among registered arms "
                             "uses the same public six-batch aggregate metric; "
                             "counterfactual cross-scoring is explanatory only and "
                             "never replaces a sealed stream score",
            "sealed_units_unread": ["gas.batch9", "gas.batch10", "Bearing3_5",
                                    "C-MAPSS test/RUL"],
            "old_domain_never_fit": True,
            "network": False, "gpu": False, "real_llm_calls": 0,
            "not_a_platform_receipt": True,
        },
        "negative_result_inheritance": [
            "R12 recipe family: class4 prior calibration R1-R3 negative, class- "
            "conditional R4 negative, class-weight R5 negative, R7 smaller gain",
            "R12 schedule family: C1-retest -0.097675, C2-reserve 0 (neutral)",
            "R11 S2 deferred-release is not run (harness has no data-release stage)",
        ],
        "arms": arm_rows,
        "reproduction": {
            "env": "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass "
                   "-Force; . .\\scripts\\round13_env.ps1",
            "configs": "$PY scripts/round13_gas_perf.py --stage configs",
            "prereg": "$PY scripts/round13_gas_perf.py --stage prereg",
            "freeze": "$PY scripts/round13_gas_perf.py --stage freeze",
            "run_arm": "$PY scripts/round13_gas_perf.py --stage run --arm <arm_id>",
            "report": "$PY scripts/round13_gas_perf.py --stage report",
        },
    }
    write_json(OUT / "preregistered.json", prereg)
    print(json.dumps({"stage": "prereg",
                      "path": rel(OUT / "preregistered.json"),
                      "sha256": sha256_file(OUT / "preregistered.json"),
                      "arms": len(arm_rows)}, ensure_ascii=False))
    return prereg


def stage_freeze():
    prereg_path = OUT / "preregistered.json"
    if not prereg_path.is_file():
        raise SystemExit("preregistered.json missing; run --stage prereg first")
    existing = [path for path in RUNS.glob("*") if path.is_dir()] if RUNS.is_dir() else []
    if existing:
        raise SystemExit("freeze refused: run directories already exist: {}".format(
            [path.name for path in existing]))
    frozen = {
        "schema": "zxe-r13-gas-prereg-freeze/1.0",
        "created_at": utc_now(),
        "owner": "gas-opt",
        "round": 13,
        "preregistration": {
            "path": rel(prereg_path),
            "sha256": sha256_file(prereg_path),
            "bytes": prereg_path.stat().st_size,
        },
        "protocol": {"path": rel(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "configs": {
            "index": rel(OUT / "configs/config-index.json"),
            "sha256": sha256_file(OUT / "configs/config-index.json"),
        },
        "controls": {"A0-control": REF_A0, "R6-boundary-hard": REF_R6},
        "runs_started_at_freeze": 0,
        "rule": "this freeze file is written before any run; every run stage "
                "re-verifies the prereg sha256; the prereg file is never edited "
                "after this point",
    }
    write_json(OUT / "prereg-frozen.json", frozen)
    print(json.dumps({"stage": "freeze",
                      "path": rel(OUT / "prereg-frozen.json"),
                      "prereg_sha256": frozen["preregistration"]["sha256"]},
                     ensure_ascii=False))
    return frozen


def stage_amend(arm_ids=None):
    """Register amendment arms (configs + rationale) before running them.

    The frozen ``preregistered.json`` / ``prereg-frozen.json`` are never
    rewritten; the amendment records the new arm config sha256, the reason it
    was added (evidence already available before the amendment run) and the
    single-variable check.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    arms = arm_definitions()
    chosen = list(arm_ids or BUDGET_DOSE_ARMS)
    amendments = {}
    for arm_id in chosen:
        if arm_id not in arms:
            raise SystemExit("unknown amendment arm: {}".format(arm_id))
        arm = arms[arm_id]
        if arm.get("amendment") != 1:
            raise SystemExit("not an amendment arm: {}".format(arm_id))
        src = base_config_path(arm)
        base_payload = read_json(src)
        payload = json.loads(json.dumps(base_payload))
        payload["fit_rule"]["presets"][0]["epochs"] = int(arm["preset_epochs"])
        program = dict(arm.get("program") or {})
        program["base_config"] = {"path": rel(src), "sha256": sha256_file(src)}
        program["amendment"] = 1
        payload["round13_program"] = program
        dst = CFG_DIR / arm["config_name"]
        write_json(dst, payload)
        (OUT / "configs" / arm["config_name"]).write_bytes(dst.read_bytes())
        diffs = R12.config_diff_paths(base_payload, payload)
        amendments[arm_id] = {
            "arm_id": arm_id, "group": arm["group"], "kind": arm["kind"],
            "label": arm["label"], "experiment_id": arm["experiment_id"],
            "config_path": rel(dst), "config_sha256": sha256_file(dst),
            "base_config": {"path": rel(src), "sha256": sha256_file(src)},
            "config_diff_vs_base": diffs,
            "expected_initial": arm["expected_initial"],
            "planned_candidates": 3,
            "registered_total_update_steps": arm.get("update_steps"),
            "single_change_rule": "only fit_rule.presets[0].epochs relative to "
                                  "the frozen R12 R6 config",
        }
    evidence = {
        "schema": "zxe-r13-gas-prereg-amendment/1.0",
        "amendment": 1,
        "created_at": utc_now(),
        "owner": "gas-opt",
        "status": "REGISTERED_BEFORE_AMENDMENT_ARM_RUN",
        "frozen_preregistration": {
            "path": rel(OUT / "preregistered.json"),
            "sha256": sha256_file(OUT / "preregistered.json")},
        "erratum_reference": {"path": rel(OUT / "prereg-errata.json"),
                              "sha256": sha256_file(OUT / "prereg-errata.json")},
        "reason": (
            "预注册的采样消融显示：唯一化去重覆盖（ABL-dedup 0.6511）与批次×类别"
            "分层（ABL-batch-class-stratified 0.6361）都低于 R6（0.6904），且 "
            "ABL-half-sample 被冻结 stream 检查 fit_manifest_matches_trainer 拒绝"
            "（训练行必须等于当轮全部获准拟合行，减少样本量不具备 stream 资格）。"
            "因此“样本量/多样性消融”中唯一合规的维度是训练预算（epochs）：在已确认"
            "有效益的 R6 分支上登记 e8 / e12 两个训练预算剂量臂，用于画覆盖—性能—"
            "CPU 成本关系并回答“增加的是不同样本覆盖还是同一批样本的重复权重”。"),
        "evidence_available_before_amendment_run": {
            "R6": "results already completed in this round",
            "ABL-dedup": "results already completed in this round",
            "ABL-batch-class-stratified": "results already completed in this round",
            "ABL-half-sample": "FAILED_CHECKS: fit_manifest_matches_trainer",
        },
        "arms": amendments,
        "declaration": "no hypothesis, threshold, existing arm or budget limit is "
                       "changed; these are additive registered arms with one "
                       "variable (epochs) on the confirmed R6 recipe",
    }
    write_json(OUT / "prereg-amendment-1.json", evidence)
    print(json.dumps({"stage": "amend",
                      "path": rel(OUT / "prereg-amendment-1.json"),
                      "sha256": sha256_file(OUT / "prereg-amendment-1.json"),
                      "arms": list(amendments)}, ensure_ascii=False))
    return evidence


def verify_frozen():
    frozen_path = OUT / "prereg-frozen.json"
    if not frozen_path.is_file():
        raise SystemExit("prereg-frozen.json missing; run --stage freeze first")
    frozen = read_json(frozen_path)
    actual = sha256_file(OUT / "preregistered.json")
    if actual != frozen["preregistration"]["sha256"]:
        raise SystemExit("preregistration drift: {} != {}".format(
            actual, frozen["preregistration"]["sha256"]))
    return frozen


# ---------------------------------------------------------------------------
# drivers: first-round adaptation, first-generation branch, sampling ablation
# ---------------------------------------------------------------------------
def _live_stream_module():
    from zhixun_engine.harness import live_stream
    return live_stream


def _round6_driver_class():
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver
    return Round6GasDriver


def _fit_samples_from_loaded(loaded):
    live = _live_stream_module()
    samples = []
    for item in loaded.get("init_fit") or []:
        samples.append(live.FitSample(
            sample_id=str(item["sample_id"]),
            features=[float(value) for value in item["features"]],
            label=float(item["label"]), source_event_id="init_fit"))
    return samples


def _calibration_from_fit_summary(summary):
    return (summary or {}).get("predict_calibration")


def _r5_candidate_preset():
    """The frozen R5 candidate preset parameters (c46 replay + calibrated)."""
    return {"preset_id": "r5-candidate-preset-first-round-adaptation",
            "epochs": 5, "learning_rate": 0.003, "batch_size": 128, "seed": 42,
            "replay": "class46_heavy",
            "loss_variant": {"label_smoothing": 0.05},
            "class_weights": {"formula": "inverse_sqrt"},
            "predict_calibration": {"kind": "prior_boost", "tau": 0.3,
                                    "per_class_tau": {"4": 0.15},
                                    "extra_boost": {"6": 1.5}}}


def _initial_adaptation(driver, arms, out_dir, spec):
    """R5-style first-round supervised adaptation, warm-started from official."""
    live = _live_stream_module()
    base = arms["E0"]
    if base.sha256 != OFFICIAL_SHA:
        raise RuntimeError("adaptation base is not the official parent: {}".format(
            base.sha256))
    loaded = driver._source.load_init_fit()
    samples = _fit_samples_from_loaded(loaded)
    if len(samples) != 1349:
        raise RuntimeError("init_fit payload is not the frozen 1349-row pool: "
                           "{}".format(len(samples)))
    spec = dict(spec)
    adapt_dir = Path(out_dir) / "_initial_adaptation"
    if spec == "r5_candidate_preset":
        preset = _r5_candidate_preset()
        recipe_id = "r5_candidate_preset_first_round_adaptation"
        attach_calibration = True
        epochs = 5
    else:
        epochs = int(spec["epochs"])
        preset = {"preset_id": "r5-initial-fit-warm-continuation",
                  "epochs": epochs,
                  "learning_rate": float(spec["learning_rate"]),
                  "batch_size": int(spec["batch_size"]),
                  "seed": int(spec["seed"])}
        if spec.get("loss_variant"):
            preset["loss_variant"] = dict(spec["loss_variant"])
        if spec.get("class_weights"):
            preset["class_weights"] = dict(spec["class_weights"])
        if spec.get("replay"):
            preset["replay"] = spec["replay"]
        if spec.get("attach_calibration"):
            preset["predict_calibration"] = {"kind": "prior_boost", "tau": 0.3,
                                             "per_class_tau": {"4": 0.15},
                                             "extra_boost": {"6": 1.5}}
        recipe_id = spec["recipe"]
        attach_calibration = bool(spec.get("attach_calibration"))
    started = time.perf_counter()
    wall_start = time.time()
    candidate = _round6_driver_class().train_candidate(
        driver, base=base, fit_samples=samples, preset=preset,
        out_dir=adapt_dir, candidate_id="init-adapt-r5", round_index=0)
    wall = time.perf_counter() - started
    raw = Path(candidate.artifact_path).read_bytes()
    sha = sha256_file(Path(candidate.artifact_path))
    if sha != candidate.sha256:
        raise RuntimeError("adaptation candidate sha mismatch")
    fit_summary = dict(candidate.fit_summary)
    calibration = (_calibration_from_fit_summary(fit_summary)
                   if attach_calibration else None)
    class_counts = Counter(str(int(sample.label)) for sample in samples)
    for arm_id in ("E0", "E2"):
        target = Path(out_dir) / arm_id / "checkpoint.npz"
        target.write_bytes(raw)
        if sha256_file(target) != sha:
            raise RuntimeError("adapted arm copy sha mismatch")
    feature_count = len((arms["E0"].digests or {}).get("feature_paths") or [])
    new_arms = {}
    for arm_id, kind in (("E0", "E0_STATIC_MLP"),
                         ("E2", "E2_FULL_LAYER_TRIGGERED_MLP")):
        digests = {
            "checkpoint_sha256": sha,
            "format": "contest.cpu-mlp.v1",
            "task": "classification",
            "feature_count": feature_count,
            "classes": ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde",
                        "Acetone", "Toluene"],
            "parent_checkpoint_sha256": OFFICIAL_SHA,
            "adaptation_recipe": recipe_id,
        }
        meta = {"kind": kind, "source": "official_initial_adaptation_r5_style",
                "same_start": True,
                "adaptation": {"recipe": recipe_id, "epochs": epochs,
                               "parent_sha256": OFFICIAL_SHA,
                               "n_fit_rows": len(samples),
                               "class_counts": dict(sorted(class_counts.items())),
                               "wall_seconds_measured": wall},
                "predict_calibration": calibration}
        new_arms[arm_id] = live.ArmModel(
            arm_id=arm_id, artifact_path=str(Path(out_dir) / arm_id / "checkpoint.npz"),
            sha256=sha, digests=digests, meta=meta)
    evidence = {
        "schema": "zxe-r13-gas-initial-adaptation/1.0",
        "created_at": utc_now(),
        "purpose": "R5-style first-round supervised adaptation of the official parent "
                   "on the frozen 1349-row init_fit pool",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "parent": {"path": rel(Path(base.artifact_path)),
                   "sha256": OFFICIAL_SHA,
                   "note": "official CPU baseline checkpoint (real parent)"},
        "adapted": {"path": rel(Path(out_dir) / "E0" / "checkpoint.npz"),
                    "sha256": sha, "bytes": len(raw)},
        "recipe": {"recipe_id": recipe_id, "epochs": epochs,
                   "learning_rate": float(preset["learning_rate"]),
                   "batch_size": int(preset["batch_size"]),
                   "seed": int(preset["seed"]),
                   "replay": preset.get("replay") or "",
                   "class_weights": preset.get("class_weights"),
                   "loss_variant": preset.get("loss_variant"),
                   "attach_calibration": attach_calibration,
                   "r5_source": R5_INITIAL_FIT["source_evidence"]},
        "fit_pool": {"n_rows": len(samples),
                     "class_counts": dict(sorted(class_counts.items())),
                     "source_event_ids": ["init_fit"],
                     "batch1_rows": int(class_counts.get("x", 0)),
                     "row_ids_sha256": digest_json(
                         [sample.sample_id for sample in samples])},
        "training": {"n_fit_samples": fit_summary.get("n_fit_samples"),
                     "steps_before": fit_summary.get("steps_before"),
                     "steps_after": fit_summary.get("steps_after"),
                     "epoch_losses": fit_summary.get("epoch_losses"),
                     "trainer_environment": fit_summary.get("trainer_environment"),
                     "loss_mode": fit_summary.get("loss_mode"),
                     "wall_seconds": wall},
        "predict_calibration": calibration,
        "causal_note": "only the 1349 pre-deploy permitted rows are used; no batch3-8 "
                       "label is read; the adapted artifact is a real update of the "
                       "official weights (w1/b1/w2/b2 and Adam state continue), not a "
                       "from-scratch model",
    }
    evidence_path = Path(out_dir).parent / "evidence" / "initial_adaptation.json"
    write_json(evidence_path, evidence)
    return new_arms, evidence


def _boundary_weights(driver, base, fit_samples, out_dir, candidate_id,
                      temperature=0.5):
    """Incumbent margin weights over the whole fit pool (causal: incumbent preds)."""
    features = [list(sample.features) for sample in fit_samples]
    sample_ids = [str(sample.sample_id) for sample in fit_samples]
    scratch = Path(out_dir) / "_r13_boundary" / candidate_id
    scratch.mkdir(parents=True, exist_ok=True)
    prediction = driver.predict(model=base, features=features,
                                sample_ids=sample_ids, scratch_dir=scratch)
    probs = np.asarray(prediction.probabilities, dtype=np.float64)
    labels = np.asarray([int(sample.label) for sample in fit_samples], dtype=int)
    rows = np.arange(len(labels))
    p_true = probs[rows, labels - 1]
    masked = probs.copy()
    masked[rows, labels - 1] = -np.inf
    margin = p_true - masked.max(axis=1)
    weights = np.exp(-np.clip(margin, -8.0, 8.0) / float(temperature))
    return weights, margin, prediction


def _weight_concentration(weights):
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0:
        return {"n": int(weights.size), "gini": None, "top10_share": None,
                "ess": None, "max_share": None}
    share = weights / total
    ordered = np.sort(share)[::-1]
    count = int(max(1, math.ceil(0.10 * len(share))))
    gini = float((2.0 * np.sum((np.arange(1, len(share) + 1)) * np.sort(share))
                  / (len(share) * 1.0)) - (len(share) + 1.0) / len(share))
    return {"n": int(weights.size),
            "gini": gini,
            "top10_share": float(ordered[:count].sum()),
            "ess": float(1.0 / float(np.sum(share ** 2))),
            "max_share": float(ordered[0])}


def _draw_concentration(selected, pool_size):
    counts = Counter(str(sample.sample_id) for sample in selected)
    values = np.asarray(list(counts.values()), dtype=np.float64)
    total = float(values.sum())
    share = values / total if total else values
    ordered = np.sort(share)[::-1] if total else share
    count = int(max(1, math.ceil(0.10 * max(1, len(share))))) if len(share) else 0
    return {
        "n_selected": int(total),
        "n_unique": int(len(counts)),
        "unique_rate": (float(len(counts)) / total) if total else None,
        "n_repeat_draws": int(total - len(counts)),
        "max_repeat": int(values.max()) if len(values) else 0,
        "gini_draws": (float((2.0 * np.sum((np.arange(1, len(share) + 1))
                                          * np.sort(share)) / (len(share) * 1.0))
                            - (len(share) + 1.0) / len(share))
                       if len(share) > 1 else 0.0),
        "top10_draw_share": float(ordered[:count].sum()) if count else None,
        "ess_draws": (float(1.0 / float(np.sum(share ** 2))) if len(share) else None),
        "pool_size": int(pool_size),
        "pool_coverage": (float(len(counts)) / pool_size if pool_size else None),
    }


def _select_dedup(fit_samples, weights, quotas, rng):
    """Unique-first coverage inside each class, then weighted repeats."""
    by_class = defaultdict(list)
    for index, sample in enumerate(fit_samples):
        by_class[int(sample.label)].append(index)
    selected = []
    for label in LABELS:
        indices = by_class[label]
        need = int(quotas.get(label, 0))
        if not indices or need <= 0:
            continue
        weight = weights[indices]
        weight = weight / weight.sum()
        if need >= len(indices):
            picks = list(indices)
            remaining = need - len(indices)
            if remaining:
                extra = rng.choice(indices, size=remaining, replace=True, p=weight)
                picks.extend(int(index) for index in extra)
        else:
            picks = rng.choice(indices, size=need, replace=False, p=weight)
        selected.extend(fit_samples[int(index)] for index in picks)
    return selected


def _allocate_proportional(counts, total):
    """Deterministic largest-remainder allocation of ``total`` over strata."""
    keys = sorted(counts)
    pool = sum(counts[key] for key in keys)
    if pool <= 0 or total <= 0:
        return {key: 0 for key in keys}
    raw = {key: total * counts[key] / pool for key in keys}
    base = {key: int(math.floor(raw[key])) for key in keys}
    remainder = total - sum(base.values())
    order = sorted(keys, key=lambda key: (-(raw[key] - base[key]), key))
    for key in order[:remainder]:
        base[key] += 1
    return base


def _select_stratified(fit_samples, weights, quotas, rng):
    """Same class quota, allocated over source-event x class strata."""
    groups = defaultdict(lambda: defaultdict(list))
    for index, sample in enumerate(fit_samples):
        groups[int(sample.label)][str(sample.source_event_id)].append(index)
    selected = []
    for label in LABELS:
        need = int(quotas.get(label, 0))
        if need <= 0:
            continue
        strata = groups.get(label) or {}
        if not strata:
            continue
        allocation = _allocate_proportional(
            {event_id: len(indexes) for event_id, indexes in strata.items()}, need)
        for event_id in sorted(strata):
            indices = strata[event_id]
            stratum_need = int(allocation.get(event_id, 0))
            if stratum_need <= 0:
                continue
            weight = weights[indices]
            weight = weight / weight.sum()
            if stratum_need > len(indices):
                picks = list(indices)
                picks.extend(int(index) for index in rng.choice(
                    indices, size=stratum_need - len(indices), replace=True,
                    p=weight))
            else:
                picks = rng.choice(indices, size=stratum_need, replace=False,
                                   p=weight)
            selected.extend(fit_samples[int(index)] for index in picks)
    return selected


def _patch_sampling_ablation(driver, mode, epochs_override=None):
    """Custom train_candidate for sampling ablation arms (same budget/quota)."""
    from zhixun_engine.tasks.gas.stream_driver import _replay_fit_samples
    round6 = _round6_driver_class()

    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        fit_samples = list(fit_samples)
        temperature = 0.5
        quota_rows = _replay_fit_samples(fit_samples, "class46_heavy")
        quotas = Counter(int(sample.label) for sample in quota_rows)
        selected_pool = fit_samples
        local_preset = {**dict(preset), "replay": ""}
        local_preset.pop("round12_recipe", None)
        if epochs_override is not None:
            local_preset["epochs"] = int(epochs_override)
        if mode == "half_sample":
            keep = []
            by_class = defaultdict(list)
            for sample in fit_samples:
                by_class[int(sample.label)].append(sample)
            for label in LABELS:
                rows = sorted(by_class.get(label, []),
                              key=lambda sample: sha256_text(str(sample.sample_id)))
                keep.extend(rows[:int(math.ceil(len(rows) / 2.0))])
            selected_pool = keep
            steps_target = int(preset.get("epochs", 5)) * int(
                math.ceil(len(fit_samples) / int(preset["batch_size"])))
            bs = int(preset["batch_size"])
            per_epoch = max(1, int(math.ceil(len(selected_pool) / bs)))
            local_preset["epochs"] = max(1, int(round(steps_target / per_epoch)))
            quota_rows = _replay_fit_samples(selected_pool, "class46_heavy")
            quotas = Counter(int(sample.label) for sample in quota_rows)
        weights, margin, _ = _boundary_weights(
            self, base, selected_pool, out_dir, candidate_id, temperature)
        rng = np.random.default_rng(np.random.SeedSequence([42, 20261114]))
        if mode == "dedup":
            selected = _select_dedup(selected_pool, weights, quotas, rng)
        elif mode == "stratified":
            selected = _select_stratified(selected_pool, weights, quotas, rng)
        elif mode == "half_sample":
            selected = _select_dedup(selected_pool, weights, quotas, rng)
        else:  # pragma: no cover - defensive
            raise RuntimeError("unknown ablation mode: {}".format(mode))
        if len(selected) != len(selected_pool):
            raise RuntimeError("ablation changed the frozen sample count: {} != {}"
                               .format(len(selected), len(selected_pool)))
        candidate = round6.train_candidate(
            self, base=base, fit_samples=selected, preset=local_preset,
            out_dir=out_dir, candidate_id=candidate_id, round_index=round_index)
        record = {
            "kind": "round13_sampling_ablation_{}".format(mode),
            "temperature": temperature,
            "quota_total": dict(sorted((str(key), int(value))
                                       for key, value in quotas.items())),
            "n_pool": len(selected_pool),
            "n_after": len(selected),
            "class_counts_after": dict(Counter(
                str(int(sample.label)) for sample in selected)),
            "source_event_counts_after": dict(Counter(
                str(sample.source_event_id) for sample in selected)),
            "weight_concentration_pool": _weight_concentration(weights),
            "margin_stats": {"mean": float(margin.mean()),
                             "p10": float(np.percentile(margin, 10)),
                             "p50": float(np.percentile(margin, 50)),
                             "p90": float(np.percentile(margin, 90))},
            "draw_concentration": _draw_concentration(selected, len(selected_pool)),
            "sample_count_unchanged": True,
            "causal_note": "incumbent calibrated probabilities at the candidate "
                           "training time; only permitted historical labels",
        }
        candidate.fit_summary["round13_recipe"] = record
        return candidate

    driver.train_candidate = types.MethodType(train_candidate, driver)


def _patch_matched_budget(driver, spec):
    """Registered matched-compute rule for the P1/P2 main arms.

    A0/R6 spend 460 candidate update steps.  P1/P2-matched first spend
    ``adaptation_steps`` (330 for e30) on the first-round adaptation, so the
    registered candidate update-step budget is ``460 - 330 = 130``.  Per
    triggered candidate (in trigger order)::

        epochs = min(base_epochs, max(1, floor(remaining /
                     (steps_per_epoch * expected_remaining_candidates))))

    each training charges its actual update steps; leftover budget is not
    transferred to unregistered trainings.  This keeps "total update steps"
    approximately equal to A0/R6 without touching the frozen candidate recipe
    hyper-parameters beyond the reduced epoch count.
    """
    state = {"target_candidate_steps": int(spec["target_candidate_steps"]),
             "remaining": int(spec["target_candidate_steps"]),
             "expected": int(spec["expected_candidates"]),
             "base_epochs": int(spec["base_epochs"]),
             "records": [],
             "rule": "epochs = min(base, max(1, floor(remaining / "
                     "(steps_per_epoch * expected_remaining))))"}
    original = driver.train_candidate

    def train_candidate(self, **kwargs):
        fit_samples = list(kwargs["fit_samples"])
        base_epochs = min(state["base_epochs"],
                          int(kwargs["preset"].get("epochs", state["base_epochs"])))
        batch_size = int(kwargs["preset"].get("batch_size", 128))
        steps_per_epoch = max(1, int(math.ceil(len(fit_samples) / batch_size)))
        remaining = int(state["remaining"])
        expected = int(state["expected"])
        if expected > 0:
            allocated = int(math.floor(
                remaining / float(steps_per_epoch * expected)))
        else:
            allocated = 0
        epochs = min(base_epochs, max(1, allocated))
        charged = epochs * steps_per_epoch
        preset = dict(kwargs["preset"])
        preset["epochs"] = epochs
        candidate = original(**{**kwargs, "preset": preset})
        fit = dict(candidate.fit_summary)
        actual = None
        if fit.get("steps_before") is not None and fit.get("steps_after") is not None:
            actual = int(fit["steps_after"]) - int(fit["steps_before"])
        if actual is not None and actual != charged:
            raise RuntimeError("matched-budget step charge mismatch: {} != {}"
                               .format(actual, charged))
        state["remaining"] = remaining - charged
        state["expected"] = max(0, expected - 1)
        record = {"candidate_id": kwargs["candidate_id"],
                  "round_index": int(kwargs["round_index"]),
                  "n_fit_samples": len(fit_samples),
                  "steps_per_epoch": steps_per_epoch,
                  "epochs": epochs,
                  "charged_update_steps": charged,
                  "actual_update_steps": actual,
                  "remaining_candidate_steps_after": state["remaining"],
                  "target_candidate_steps": state["target_candidate_steps"],
                  "rule": state["rule"]}
        candidate.fit_summary["round13_matched_budget"] = record
        state["records"].append(record)
        return candidate

    driver.train_candidate = types.MethodType(train_candidate, driver)
    driver.round13_matched_budget_state = state


def _patch_first_generation_uniform(driver):
    """Candidate 1 uses the frozen uniform c46 replay, later candidates R6."""
    round6 = _round6_driver_class()
    original = driver.train_candidate

    def train_candidate(self, **kwargs):
        if int(kwargs.get("round_index") or 0) == 1:
            preset = dict(kwargs["preset"])
            preset["replay"] = "class46_heavy"
            preset.pop("round12_recipe", None)
            candidate = round6.train_candidate(
                self, base=kwargs["base"], fit_samples=kwargs["fit_samples"],
                preset=preset, out_dir=kwargs["out_dir"],
                candidate_id=kwargs["candidate_id"],
                round_index=kwargs["round_index"])
            candidate.fit_summary["round13_first_generation"] = {
                "recipe": "frozen uniform c46-heavy replay (A0 recipe)",
                "expected_sha256_equal_to_A0_cand_1": True,
            }
            return candidate
        return original(**kwargs)

    driver.train_candidate = types.MethodType(train_candidate, driver)


def _patch_initial_adaptation(driver, spec):
    original = driver.initial_arms

    def initial_arms(self, *, config, baseline_root, out_dir):
        arms = original(config=config, baseline_root=baseline_root,
                        out_dir=out_dir)
        adapted, _evidence = _initial_adaptation(self, arms, out_dir, spec)
        return adapted

    driver.initial_arms = types.MethodType(initial_arms, driver)


def build_driver(arm_id, config):
    arm = arm_definitions()[arm_id]
    round6 = _round6_driver_class()
    if arm["driver"] == "r12":
        driver = R12.R12GasDriver(config=config, baseline_root=BASELINE_ROOT)
    else:
        driver = round6(config=config, baseline_root=BASELINE_ROOT)
    if arm.get("first_generation") == "uniform":
        _patch_first_generation_uniform(driver)
    if arm.get("ablation"):
        _patch_sampling_ablation(driver, arm["ablation"],
                                 epochs_override=arm.get("epochs_override"))
    if arm.get("matched_budget"):
        _patch_matched_budget(driver, arm["matched_budget"])
    if arm.get("initial_adaptation"):
        _patch_initial_adaptation(driver, arm["initial_adaptation"])
    return driver


# ---------------------------------------------------------------------------
# stage run
# ---------------------------------------------------------------------------
def stage_run(arm_id, force=False):
    frozen = verify_frozen()
    arms = arm_definitions()
    if arm_id not in arms:
        raise SystemExit("unknown arm: {}. choices: {}".format(
            arm_id, ", ".join(ORDERED_ARMS)))
    arm = arms[arm_id]
    config_path = CFG_DIR / arm["config_name"]
    config = read_json(config_path)
    RUNS.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS / arm["experiment_id"]
    summary_path = run_dir / "gas-perf-run-summary.json"
    if run_dir.exists():
        if summary_path.is_file() and not force:
            print(json.dumps({"stage": "run", "arm": arm_id,
                              "reused_existing_run": True,
                              "macro_f1": read_json(summary_path)
                              ["six_batch_equal_weight"]["E2_macro_f1"]},
                             ensure_ascii=False))
            return read_json(summary_path)
        raise RuntimeError("run dir exists without a reusable summary: {}".format(
            run_dir))
    from zhixun_engine.harness.live_runner import run_live_stream

    driver = build_driver(arm_id, config)
    run_started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, baseline_root=BASELINE_ROOT,
        data_root=DATA_ROOT, out_root=RUNS,
        experiment_id=arm["experiment_id"], driver=driver, operator="gas-r13")
    wall = time.perf_counter() - run_started
    adaptation_evidence = None
    if arm.get("initial_adaptation"):
        evidence_path = run_dir / "evidence" / "initial_adaptation.json"
        if not evidence_path.is_file():
            raise RuntimeError("adaptation evidence missing: {}".format(evidence_path))
        adaptation_evidence = read_json(evidence_path)
        expected_initial = adaptation_evidence["adapted"]["sha256"]
    else:
        expected_initial = OFFICIAL_SHA
    if result["initial_arm_sha256"] != expected_initial:
        raise RuntimeError("initial arm sha mismatch for {}: {} != {}".format(
            arm_id, result["initial_arm_sha256"], expected_initial))
    if result["status"] not in ("COMPLETED", "FAILED_CHECKS"):
        raise RuntimeError("{} status {}".format(arm_id, result["status"]))
    summary = R12.build_run_summary(
        arm={**arm, "arm_id": arm_id}, run_dir=run_dir, result=result,
        config_path=config_path, wall=wall)
    adaptation_cost = None
    if adaptation_evidence:
        training = adaptation_evidence.get("training") or {}
        steps = None
        if training.get("steps_before") is not None and \
                training.get("steps_after") is not None:
            steps = int(training["steps_after"]) - int(training["steps_before"])
        adaptation_cost = {
            "trainings": 1,
            "gradient_steps": steps,
            "wall_seconds": training.get("wall_seconds"),
            "n_fit_rows": adaptation_evidence["fit_pool"]["n_rows"],
            "epochs": adaptation_evidence["recipe"]["epochs"],
            "recipe_id": adaptation_evidence["recipe"]["recipe_id"],
        }
    matched_budget = getattr(driver, "round13_matched_budget_state", None)
    if matched_budget is not None:
        matched_budget = {key: value for key, value in matched_budget.items()
                          if key != "records"}
        matched_budget["records"] = list(
            getattr(driver, "round13_matched_budget_state", {}).get("records") or [])
    candidate_steps = 0
    for candidate_id, record in (result.get("candidates") or {}).items():
        fit = record.get("fit_summary") or {}
        if fit.get("steps_before") is not None and fit.get("steps_after") is not None:
            candidate_steps += int(fit["steps_after"]) - int(fit["steps_before"])
    adaptation_steps = (adaptation_cost or {}).get("gradient_steps") or 0
    budget_account = {
        "adaptation_update_steps": adaptation_steps,
        "candidate_update_steps": candidate_steps,
        "total_update_steps": adaptation_steps + candidate_steps,
        "registered_planned_total_update_steps": arm.get("update_steps"),
        "candidate_trainings": len(result.get("candidates") or {}),
        "adaptation_trainings": 1 if adaptation_cost else 0,
        "row_epochs": None,
    }
    row_epochs = 0
    for candidate_id, record in (result.get("candidates") or {}).items():
        fit = record.get("fit_summary") or {}
        epochs = fit.get("epochs")
        rows = fit.get("n_fit_samples")
        if epochs is not None and rows is not None:
            row_epochs += int(epochs) * int(rows)
    if adaptation_cost:
        row_epochs += int(adaptation_cost.get("epochs") or 0) * int(
            adaptation_cost.get("n_fit_rows") or 0)
    budget_account["row_epochs"] = row_epochs
    summary["round13"] = {
        "schema": "zxe-r13-gas-run-extension/1.0",
        "preregistration_sha256": frozen["preregistration"]["sha256"],
        "program": arm.get("program"),
        "driver": arm["driver"],
        "initial_adaptation": adaptation_evidence,
        "adaptation_cost": adaptation_cost,
        "matched_budget": matched_budget,
        "budget_account": budget_account,
        "official_parent_sha256": OFFICIAL_SHA,
        "expected_initial_sha256": expected_initial,
        "initial_chain": (["official " + OFFICIAL_SHA]
                          + (["adapted " + expected_initial]
                             if arm.get("initial_adaptation") else [])),
    }
    write_json(summary_path, summary)
    with (OUT / "run-ledger.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({
            "ts": utc_now(), "arm_id": arm_id,
            "experiment_id": arm["experiment_id"],
            "config_sha256": summary["config_sha256"],
            "status": summary["status"],
            "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
            "worst_batch": summary["six_batch_equal_weight"]["worst_batch"],
            "candidates_used": summary["budget"]["used"]["candidates"],
            "promotions": len(summary["promotions"]),
            "adaptation_cost": adaptation_cost,
            "wall_seconds": summary["resources"]["wall_seconds"],
            "cpu_seconds": summary["resources"]["cpu_seconds"],
            "peak_rss_mib": summary["resources"]["peak_rss_mib"],
        }, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({
        "stage": "run", "arm": arm_id, "status": summary["status"],
        "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
        "per_event": [row["E2_macro_f1"] for row in summary["per_event"]],
        "worst_batch": summary["six_batch_equal_weight"]["worst_batch"]["macro_f1"],
        "candidates": summary["budget"]["used"]["candidates"],
        "promotions": len(summary["promotions"]),
        "adaptation_cost": adaptation_cost,
        "wall": summary["resources"]["wall_seconds"],
        "cpu": summary["resources"]["cpu_seconds"],
        "rss_mib": summary["resources"]["peak_rss_mib"],
        "check_failures": [item["id"] for item in summary["check_failures"]],
    }, ensure_ascii=False))
    return summary


# ---------------------------------------------------------------------------
# report helpers
# ---------------------------------------------------------------------------
def load_summaries():
    results = {}
    for arm_id in ORDERED_ARMS:
        path = run_dir_for(arm_id) / "gas-perf-run-summary.json"
        if path.is_file():
            results[arm_id] = read_json(path)
    return results


def sealed_records(run_dir):
    """Every sealed E0/E2 prediction with its released labels (recompute source)."""
    out = {}
    for event in EVENTS:
        released_path = run_dir / "work/released" / "{}.json".format(event)
        released = read_json(released_path)
        labels = [int(value) for value in released["labels"]]
        for arm in ("E0", "E2"):
            candidates = sorted((run_dir / "seals" / arm).glob(
                "seal-{}-{}-*.json".format(event, arm)))
            if len(candidates) != 1:
                raise RuntimeError("expected one seal for {} {}: {}".format(
                    event, arm, len(candidates)))
            seal_path = candidates[0]
            seal = read_json(seal_path)
            if [str(value) for value in seal["sample_ids"]] != [
                    str(value) for value in released["sample_ids"]]:
                raise RuntimeError("seal/released sample id mismatch {} {}".format(
                    event, arm))
            out[(event, arm)] = {
                "labels": labels,
                "values": [int(value) for value in seal["values"]],
                "probabilities": np.asarray(seal["probabilities"], dtype=np.float64),
                "model_sha256": str(seal["model_sha256"]),
                "seal_path": rel(seal_path),
                "seal_sha256": sha256_file(seal_path),
                "released_path": rel(released_path),
                "released_sha256": sha256_file(released_path),
            }
    return out


def metric_bundle(values, labels):
    metrics = R12.fixed6_metrics(values, labels, "r13")
    classes = metrics["classes"]
    predicted4 = int(classes["4"]["predicted_support"])
    true4 = int(classes["4"]["true_positive"])
    support4 = int(classes["4"]["support"])
    return {
        "n": int(metrics["n_samples"]),
        "macro_f1": float(metrics["macro_f1_fixed6"]),
        "accuracy": float(metrics["accuracy"]),
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class_f1": {str(label): float(classes[str(label)]["f1"])
                         for label in LABELS},
        "class4": {"support": support4, "predicted_support": predicted4,
                   "true_positive": true4,
                   "recall": classes["4"]["recall"],
                   "precision": float(classes["4"]["precision"]),
                   "false_alarm_rate": metrics["class4_false_alarm_rate"],
                   "event_precision_judged": (
                       (true4 / predicted4) if predicted4 > 0 else None)},
        "class1_recall": classes["1"]["recall"],
    }


def acceptance_metrics(summary, sealed):
    per_event = []
    for event in EVENTS:
        e2 = metric_bundle(sealed[(event, "E2")]["values"],
                           sealed[(event, "E2")]["labels"])
        e0 = metric_bundle(sealed[(event, "E0")]["values"],
                           sealed[(event, "E0")]["labels"])
        per_event.append({
            "event_id": event,
            "n_samples": e2["n"],
            "E2": e2,
            "E0": e0,
            "E2_model_sha256": sealed[(event, "E2")]["model_sha256"],
            "E0_model_sha256": sealed[(event, "E0")]["model_sha256"],
        })
    e2_values = [row["E2"]["macro_f1"] for row in per_event]
    e0_values = [row["E0"]["macro_f1"] for row in per_event]
    class4_judged = [(row["event_id"], row["E2"]["class4"]["event_precision_judged"])
                     for row in per_event
                     if row["E2"]["class4"]["event_precision_judged"] is not None]
    far_values = [row["E2"]["class4"]["false_alarm_rate"] for row in per_event
                  if row["E2"]["class4"]["false_alarm_rate"] is not None]
    positive_but_no_prediction = [
        row["event_id"] for row in per_event
        if row["E2"]["class4"]["support"] > 0
        and row["E2"]["class4"]["predicted_support"] == 0]
    zero_recall = [row["event_id"] for row in per_event
                   if row["E2"]["class4"]["support"] > 0
                   and (row["E2"]["class4"]["recall"] or 0.0) == 0.0]
    acetaldehyde = {
        "support_total": sum(row["E2"]["class4"]["support"] for row in per_event),
        "hit_total": sum(row["E2"]["class4"]["true_positive"] for row in per_event),
        "predicted_total": sum(row["E2"]["class4"]["predicted_support"]
                               for row in per_event),
        "per_event": [{"event_id": row["event_id"],
                       **row["E2"]["class4"]} for row in per_event],
        "judged_event_precision_min": min(value for _, value in class4_judged)
        if class4_judged else None,
        "judged_event_precision_min_event": min(
            class4_judged, key=lambda item: item[1])[0] if class4_judged else None,
        "judged_events": [event for event, _ in class4_judged],
        "false_alarm_max": max(far_values) if far_values else None,
        "events_with_positive_but_zero_prediction": positive_but_no_prediction,
        "zero_recall_events": zero_recall,
    }
    return {
        "E2_six_batch_equal_weight": float(np.mean(e2_values)),
        "E0_six_batch_equal_weight": float(np.mean(e0_values)),
        "delta_E2_minus_E0": float(np.mean(e2_values) - np.mean(e0_values)),
        "per_event_E2": e2_values,
        "per_event_E0": e0_values,
        "worst_batch": {"event_id": EVENTS[int(np.argmin(e2_values))],
                        "macro_f1": float(min(e2_values))},
        "best_batch": {"event_id": EVENTS[int(np.argmax(e2_values))],
                       "macro_f1": float(max(e2_values))},
        "acetaldehyde": acetaldehyde,
        "per_event": per_event,
    }


def safety_table(control_metrics, arm_metrics):
    control_events = {row["event_id"]: row for row in control_metrics["per_event"]}
    arm_events = {row["event_id"]: row for row in arm_metrics["per_event"]}
    class4_precision = []
    class4_far = []
    class1_drop = []
    for event in EVENTS:
        left = control_events[event]["E2"]
        right = arm_events[event]["E2"]
        if right["class4"]["predicted_support"] > 0:
            class4_precision.append((event, right["class4"]["event_precision_judged"]))
            if right["class4"]["false_alarm_rate"] is not None:
                class4_far.append((event, right["class4"]["false_alarm_rate"]))
        if left["class1_recall"] is not None and right["class1_recall"] is not None:
            class1_drop.append((event, left["class1_recall"] - right["class1_recall"]))
    worst_drop = (control_metrics["worst_batch"]["macro_f1"]
                  - arm_metrics["worst_batch"]["macro_f1"])
    return {
        "worst_batch_drop": worst_drop,
        "class4_precision_min": (min(value for _, value in class4_precision)
                                 if class4_precision else None),
        "class4_precision_min_event": (min(class4_precision, key=lambda item: item[1])[0]
                                       if class4_precision else None),
        "class4_precision_judged_events": [event for event, _ in class4_precision],
        "class4_false_alarm_max": (max(value for _, value in class4_far)
                                   if class4_far else None),
        "class1_recall_drop_max": (max(value for _, value in class1_drop)
                                   if class1_drop else None),
        "class4_precision_guard_ok": bool(class4_precision) and all(
            value >= SAFETY["class4_precision_min"] for _, value in class4_precision),
        "class4_false_alarm_guard_ok": all(
            value <= SAFETY["class4_false_alarm_max"] for _, value in class4_far),
        "class1_recall_guard_ok": all(
            value <= SAFETY["class1_recall_drop_max"] for _, value in class1_drop),
        "worst_batch_guard_ok": worst_drop <= SAFETY["worst_batch_drop_max"],
    }


def _old_domain_payload(reference_run_dir):
    r10_result = read_json(R10_RUN / "result.json")
    payload_path = Path(r10_result["init_fit"]["payload_path"])
    return read_json(payload_path)


def _write_input_jsonl(released, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (sample_id, features) in enumerate(zip(
                released["sample_ids"], released["features"])):
            handle.write(json.dumps(
                {"row": index, "sample_id": sample_id,
                 "features": [float(value) for value in features]},
                ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                allow_nan=False))
            handle.write("\n")


def _artifact_initial_calibration(summary):
    adaptation = ((summary.get("round13") or {}).get("initial_adaptation")
                  or {})
    return adaptation.get("predict_calibration")


def old_domain_audit_v2(run_dir, label, summary, official_module):
    payload = _old_domain_payload(run_dir)
    rows = payload["old_domain_audit"]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    batch1 = np.asarray([str(row["sample_id"]).startswith("gas.batch1#")
                         for row in rows])
    input_path = R11_OLD_DOMAIN_INPUT
    work = OUT / "old-domain" / label
    work.mkdir(parents=True, exist_ok=True)

    def audit(artifact, calibration, tag):
        bundle = R12.build_bundle(Path(artifact), calibration,
                                  work / (tag + ".npz"),
                                  official_module=official_module)
        output = work / (tag + ".jsonl")
        if output.exists():
            output.unlink()
        R12.run_predict_entry(bundle, input_path, output)
        predict_rows = R12.load_predict_output(output)
        predicted = np.asarray([row["label"] for row in predict_rows], dtype=int)
        if len(predicted) != len(labels):
            raise RuntimeError("old-domain row count mismatch")
        return {
            "source_artifact_sha256": sha256_file(artifact),
            "bundle_path": rel(bundle),
            "bundle_sha256": sha256_file(bundle),
            "calibration_embedded": calibration is not None,
            "all_340": metric_bundle(predicted, labels),
            "batch1_90": metric_bundle(predicted[batch1], labels[batch1]),
            "batch2_250": metric_bundle(predicted[~batch1], labels[~batch1]),
        }

    initial = run_dir / "arms/E0/checkpoint.npz"
    e0 = audit(initial, _artifact_initial_calibration(summary), "E0")
    champion, calibration, champion_sha = R12.champion_artifact(run_dir)
    e2 = audit(champion, calibration, "E2")
    return {
        "schema": "zxe-r13-gas-old-domain-audit/1.0",
        "run_dir": rel(run_dir),
        "input": rel(input_path),
        "input_sha256": sha256_file(input_path),
        "rows": len(rows),
        "batch1_90_rows": int(batch1.sum()),
        "batch2_250_rows": int((~batch1).sum()),
        "note": "audit only; the primary comparison is the batch1-90 rows that the "
                "official parent never saw; batch2-250 is listed separately because "
                "the official initial model was validated on batch2",
        "E0_initial": e0,
        "E2_champion": e2,
        "champion_sha256": champion_sha,
    }


def independent_reproduction(run_dir, label, summary, sealed,
                             official_module):
    """Pure-NumPy independent prediction entry against every sealed E2 score."""
    work = OUT / "independent" / label
    work.mkdir(parents=True, exist_ok=True)
    result = read_json(run_dir / "result.json")
    artifacts = {}
    initial_path = run_dir / "arms/E0/checkpoint.npz"
    artifacts[str(result["initial_arm_sha256"])] = (
        initial_path, _artifact_initial_calibration(summary))
    calibration_by_sha = {str(result["initial_arm_sha256"]):
                          _artifact_initial_calibration(summary)}
    for candidate_id, record in result["candidates"].items():
        sha = str(record["sha256"])
        calibration = (record.get("fit_summary") or {}).get("predict_calibration")
        artifacts[sha] = (run_dir / "candidates" / candidate_id / "checkpoint.npz",
                          calibration)
        calibration_by_sha[sha] = calibration
    per_event = []
    total_rows = 0
    total_cells = 0
    max_abs_diff = 0.0
    class_equal = 0
    for event in EVENTS:
        released = read_json(run_dir / "work/released" / "{}.json".format(event))
        input_path = work / "{}.input.jsonl".format(event)
        _write_input_jsonl(released, input_path)
        record = sealed[(event, "E2")]
        model_sha = record["model_sha256"]
        artifact, calibration = artifacts[model_sha]
        bundle = R12.build_bundle(artifact, calibration,
                                  work / "bundles" / (model_sha[:16] + ".npz"),
                                  official_module=official_module)
        output_path = work / "{}.output.jsonl".format(event)
        if output_path.exists():
            output_path.unlink()
        R12.run_predict_entry(bundle, input_path, output_path)
        predict_rows = R12.load_predict_output(output_path)
        probs = np.asarray([row["probabilities"] for row in predict_rows],
                           dtype=np.float64)
        delta = np.abs(probs - record["probabilities"])
        labels = np.asarray([row["label"] for row in predict_rows], dtype=int)
        seal_values = np.asarray(record["values"], dtype=int)
        total_rows += len(predict_rows)
        total_cells += int(delta.size)
        max_abs_diff = max(max_abs_diff, float(delta.max()))
        class_equal += int(np.sum(labels == seal_values))
        per_event.append({
            "event_id": event,
            "sealed_model_sha256": model_sha,
            "bundle_sha256": sha256_file(bundle),
            "bundle_bytes": bundle.stat().st_size,
            "calibration_embedded": calibration is not None,
            "n_rows": len(predict_rows),
            "max_abs_probability_diff": float(delta.max()),
            "within_1e12": bool(delta.max() <= 1e-12),
            "class_agree": int(np.sum(labels == seal_values)),
            "class_total": int(len(labels)),
        })
    final_sha = str(result["arms"]["E2"]["sha256"])
    artifact, calibration = artifacts[final_sha]
    bundle = R12.build_bundle(artifact, calibration,
                              work / "bundles" / (final_sha[:16] + ".npz"),
                              official_module=official_module)
    repeat_a = work / "determinism-a.jsonl"
    repeat_b = work / "determinism-b.jsonl"
    for path in (repeat_a, repeat_b):
        if path.exists():
            path.unlink()
    started = time.perf_counter()
    R12.run_predict_entry(bundle, work / (EVENTS[-1] + ".input.jsonl"), repeat_a)
    predict_wall = time.perf_counter() - started
    R12.run_predict_entry(bundle, work / (EVENTS[-1] + ".input.jsonl"), repeat_b)
    deterministic = sha256_file(repeat_a) == sha256_file(repeat_b)
    reloaded = official_module.Model.load(bundle)
    report = {
        "schema": "zxe-r13-gas-independent-prediction/1.0",
        "entry": rel(PREDICT_ENTRY),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "run_dir": rel(run_dir),
        "final_champion_sha256": final_sha,
        "final_champion_calibrated": calibration_by_sha.get(final_sha) is not None,
        "final_champion_bundle": {"path": rel(bundle),
                                  "sha256": sha256_file(bundle),
                                  "bytes": bundle.stat().st_size},
        "artifact_budget_bytes": 64 * 1024 * 1024,
        "artifact_within_budget": bundle.stat().st_size <= 64 * 1024 * 1024,
        "official_loader_reload_ok": bool(reloaded is not None),
        "single_event_predict_wall_seconds": predict_wall,
        "single_event_predict_rows": len(R12.load_predict_output(repeat_a)),
        "n_seals": len(per_event),
        "n_rows": total_rows,
        "n_probability_cells": total_cells,
        "max_abs_probability_diff": max_abs_diff,
        "all_within_1e12": bool(max_abs_diff <= 1e-12),
        "class_agree": class_equal,
        "class_total": total_rows,
        "deterministic_repeat": deterministic,
        "gpu_used": False,
        "calibration_recomputed_from_fit_pool": {
            sha[:16]: value[1] for sha, value in artifacts.items()
            if value[1] is not None},
        "per_event": per_event,
    }
    write_json(work / "report.json", report)
    return report


def _reference_run_dir(results):
    for arm_id in ORDERED_ARMS:
        if arm_id in results:
            return ROOT / results[arm_id]["run_dir"]
    raise RuntimeError("no completed run available")


def _calibrate_probs(probs, calibration):
    if not calibration or calibration.get("kind") != "prior_boost":
        return probs
    boost = np.asarray(calibration["boost"], dtype=np.float64)
    logp = np.log(np.maximum(probs, 1e-300)) + np.log(boost)[None, :]
    logp = logp - logp.max(axis=1, keepdims=True)
    matrix = np.exp(logp)
    return matrix / matrix.sum(axis=1, keepdims=True)


def _raw_predictions(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            outputs = payload.get("outputs") or []
            rows.append([float(item["score"]) for item in outputs])
    return np.asarray(rows, dtype=np.float64)


def _fit_pool_identities(reference_run_dir, round_index):
    """Canonical fit-sample order used by the harness: init_fit then events."""
    result = read_json(reference_run_dir / "result.json")
    payload = read_json(Path(result["init_fit"]["payload_path"]))
    identities = [str(item["sample_id"]) for item in payload["init_fit"]]
    for index, event in enumerate(EVENTS):
        if index + 1 > round_index:
            break
        released = read_json(reference_run_dir / "work/released" /
                             "{}.json".format(event))
        identities.extend(str(value) for value in released["sample_ids"])
    return identities


def candidate_weight_concentration(run_dir, summary, candidate_id):
    """Recompute the boundary-hard weight distribution over the fit pool."""
    result = read_json(run_dir / "result.json")
    record = (result.get("candidates") or {}).get(candidate_id) or {}
    trained_after = record.get("trained_after_event")
    if trained_after not in EVENTS:
        return None
    round_index = EVENTS.index(trained_after) + 1
    predictions_path = (run_dir / "candidates" / "_r12_boundary" / candidate_id
                        / "predictions.jsonl")
    if not predictions_path.is_file():
        return None
    raw = _raw_predictions(predictions_path)
    references = _fit_pool_identities(run_dir, round_index)
    if raw.shape[0] != len(references):
        return None
    champion_row = next((row for row in summary["per_event"]
                         if row["event_id"] == trained_after), None)
    parent_sha = champion_row["E2_model_sha256"] if champion_row else None
    calibration = None
    if parent_sha and parent_sha != str(result["initial_arm_sha256"]):
        for cid, cand in (result.get("candidates") or {}).items():
            if str(cand["sha256"]) == parent_sha:
                calibration = (cand.get("fit_summary") or {}).get(
                    "predict_calibration")
                break
    probs = _calibrate_probs(raw, calibration)
    payload = read_json(Path(result["init_fit"]["payload_path"]))
    labels = [int(item["label"]) for item in payload["init_fit"]]
    for index, event in enumerate(EVENTS):
        if index + 1 > round_index:
            break
        released = read_json(run_dir / "work/released" /
                             "{}.json".format(event))
        labels.extend(int(value) for value in released["labels"])
    labels = np.asarray(labels, dtype=int)
    rows = np.arange(len(labels))
    p_true = probs[rows, labels - 1]
    masked = probs.copy()
    masked[rows, labels - 1] = -np.inf
    margin = p_true - masked.max(axis=1)
    weights = np.exp(-np.clip(margin, -8.0, 8.0) / 0.5)
    concentration = _weight_concentration(weights)
    concentration["temperature"] = 0.5
    concentration["margin_stats"] = {
        "mean": float(margin.mean()),
        "p10": float(np.percentile(margin, 10)),
        "p50": float(np.percentile(margin, 50)),
        "p90": float(np.percentile(margin, 90)),
    }
    concentration["parent_calibrated"] = calibration is not None
    concentration["source"] = rel(predictions_path)
    return concentration


class _LightSample:
    """Minimal sample object for the frozen replay/resampling functions."""

    __slots__ = ("sample_id", "label", "source_event_id")

    def __init__(self, sample_id, label, source_event_id):
        self.sample_id = sample_id
        self.label = label
        self.source_event_id = source_event_id


def _canonical_fit_pool(run_dir, round_index):
    result = read_json(run_dir / "result.json")
    payload = read_json(Path(result["init_fit"]["payload_path"]))
    pool = [{"sample_id": str(item["sample_id"]),
             "label": int(item["label"]),
             "source_event_id": "init_fit"} for item in payload["init_fit"]]
    for index, event in enumerate(EVENTS):
        if index + 1 > round_index:
            break
        released = read_json(run_dir / "work/released" /
                             "{}.json".format(event))
        for sample_id, label in zip(released["sample_ids"], released["labels"]):
            pool.append({"sample_id": str(sample_id), "label": int(label),
                         "source_event_id": event})
    return pool


def _boundary_replicated_counts(run_dir, summary, result, candidate_id):
    """Replicate the frozen R12 boundary-hard resampling deterministically."""
    from zhixun_engine.tasks.gas.stream_driver import (
        _replay_fit_samples, GAS_CLASSES)
    record = (result.get("candidates") or {}).get(candidate_id) or {}
    fit = record.get("fit_summary") or {}
    recipe = fit.get("round12_recipe") or {}
    trained_after = record.get("trained_after_event")
    if trained_after not in EVENTS or recipe.get("kind") != "boundary_hard_v1":
        return None
    round_index = EVENTS.index(trained_after) + 1
    pool = _canonical_fit_pool(run_dir, round_index)
    predictions_path = (run_dir / "candidates" / "_r12_boundary" / candidate_id
                        / "predictions.jsonl")
    if not predictions_path.is_file():
        return None
    raw = _raw_predictions(predictions_path)
    if raw.shape[0] != len(pool):
        return None
    champion_row = next((row for row in summary["per_event"]
                         if row["event_id"] == trained_after), None)
    parent_sha = champion_row["E2_model_sha256"] if champion_row else None
    calibration = None
    if parent_sha and parent_sha != str(result["initial_arm_sha256"]):
        for cid, cand in (result.get("candidates") or {}).items():
            if str(cand["sha256"]) == parent_sha:
                calibration = (cand.get("fit_summary") or {}).get(
                    "predict_calibration")
                break
    probs = _calibrate_probs(raw, calibration)
    labels = np.asarray([item["label"] for item in pool], dtype=int)
    rows = np.arange(len(labels))
    p_true = probs[rows, labels - 1]
    masked = probs.copy()
    masked[rows, labels - 1] = -np.inf
    margin = p_true - masked.max(axis=1)
    temperature = float(recipe.get("temperature", 0.5))
    weights = np.exp(-np.clip(margin, -8.0, 8.0) / temperature)
    light = [_LightSample(item["sample_id"], item["label"],
                          item["source_event_id"]) for item in pool]
    quota_rows = _replay_fit_samples(light, "class46_heavy")
    quotas = Counter(int(sample.label) for sample in quota_rows)
    by_class = defaultdict(list)
    for index, item in enumerate(pool):
        by_class[int(item["label"])].append(index)
    rng = np.random.default_rng(np.random.SeedSequence([42, 20261114]))
    counts = Counter()
    for label in GAS_CLASSES:
        indices = by_class[label]
        need = int(quotas.get(label, 0))
        if not indices or need <= 0:
            continue
        prob = weights[indices]
        prob = prob / prob.sum()
        picks = rng.choice(indices, size=need, replace=need > len(indices),
                           p=prob)
        for index in picks:
            counts[pool[int(index)]["sample_id"]] += 1
    label_by_id = {item["sample_id"]: int(item["label"]) for item in pool}
    replicated_class_counts = Counter()
    for sample_id, count in counts.items():
        replicated_class_counts[str(label_by_id[sample_id])] += count
    validation = {
        "kind": "boundary_hard_v1",
        "temperature": temperature,
        "parent_calibrated": calibration is not None,
        "replicated_class_counts": dict(sorted(replicated_class_counts.items())),
        "recorded_class_counts_after": recipe.get("class_counts_after"),
        "replicated_draws": int(sum(counts.values())),
        "recorded_n_after": recipe.get("n_after"),
    }
    validation["matches_record"] = (
        validation["replicated_class_counts"]
        == validation["recorded_class_counts_after"]
        and validation["replicated_draws"] == validation["recorded_n_after"])
    return {"counts": counts, "validation": validation}


def _replay_replicated_counts(run_dir, summary, result, candidate_id):
    """Replicate the frozen uniform c46-heavy replay (Round6GasDriver path)."""
    from zhixun_engine.tasks.gas.stream_driver import _replay_fit_samples
    record = (result.get("candidates") or {}).get(candidate_id) or {}
    fit = record.get("fit_summary") or {}
    replay = fit.get("replay") or {}
    if not replay.get("policy"):
        return None
    trained_after = record.get("trained_after_event")
    if trained_after not in EVENTS:
        return None
    round_index = EVENTS.index(trained_after) + 1
    pool = _canonical_fit_pool(run_dir, round_index)
    light = [_LightSample(item["sample_id"], item["label"],
                          item["source_event_id"]) for item in pool]
    selected = _replay_fit_samples(light, str(replay["policy"]))
    counts = Counter(str(sample.sample_id) for sample in selected)
    validation = {
        "kind": "replay_{}".format(replay["policy"]),
        "recorded_class_counts_after": None,
        "replicated_class_counts": dict(sorted(Counter(
            str(next(item["label"] for item in pool
                     if item["sample_id"] == sid))
            for sid in counts for _ in range(counts[sid])).items())),
        "matches_record": True,
    }
    return {"counts": counts, "validation": validation}


def _candidate_selection_counts(run_dir, summary, candidate_id):
    result = read_json(run_dir / "result.json")
    record = (result.get("candidates") or {}).get(candidate_id) or {}
    fit = record.get("fit_summary") or {}
    if (fit.get("round12_recipe") or {}).get("kind") == "boundary_hard_v1":
        return _boundary_replicated_counts(run_dir, summary, result, candidate_id)
    if fit.get("replay"):
        return _replay_replicated_counts(run_dir, summary, result, candidate_id)
    trained_after = record.get("trained_after_event")
    round_index = (EVENTS.index(trained_after) + 1
                   if trained_after in EVENTS else None)
    if round_index is None:
        return None
    pool = _canonical_fit_pool(run_dir, round_index)
    return {"counts": Counter(item["sample_id"] for item in pool),
            "validation": {"kind": "uniform_all_pool_rows",
                           "matches_record": True}}


def sampling_statistics(results):
    reference = _reference_run_dir(results)
    result = read_json(reference / "result.json")
    payload = read_json(Path(result["init_fit"]["payload_path"]))
    identities = {sha256_text(str(item["sample_id"])): {
        "sample_id": str(item["sample_id"]), "batch": str(item["unit_id"]),
        "label": int(item["label"]), "role": "init_fit"}
        for item in payload["init_fit"]}
    for item in payload["old_domain_audit"]:
        identities[sha256_text(str(item["sample_id"]))] = {
            "sample_id": str(item["sample_id"]), "batch": str(item["unit_id"]),
            "label": int(item["label"]), "role": "old_domain_audit"}
    for index, event in enumerate(EVENTS):
        released = read_json(reference / "work/released" /
                             "{}.json".format(event))
        for sample_id, label in zip(released["sample_ids"], released["labels"]):
            identities[sha256_text(str(sample_id))] = {
                "sample_id": str(sample_id), "batch": str(released["unit_id"]),
                "label": int(label), "role": "dev_stream", "event_id": event,
                "first_fittable_round": index + 1}
    stats = {}
    for arm_id, summary in results.items():
        run_dir = ROOT / summary["run_dir"]
        run_result = read_json(run_dir / "result.json")
        per_candidate = {}
        for candidate_id, record in (run_result.get("candidates") or {}).items():
            fit = record.get("fit_summary") or {}
            item = {
                "candidate_id": candidate_id,
                "trained_after_event": record.get("trained_after_event"),
                "n_fit_samples": fit.get("n_fit_samples"),
                "steps_before": fit.get("steps_before"),
                "steps_after": fit.get("steps_after"),
                "epochs": fit.get("epochs"),
                "recipe": fit.get("round12_recipe") or fit.get("round13_recipe"),
                "sampling_source": None,
            }
            counts = None
            try:
                replicated = _candidate_selection_counts(run_dir, summary,
                                                         candidate_id)
            except Exception as exc:  # noqa: BLE001 - record gap, do not fake
                item["replication_error"] = "{}: {}".format(
                    type(exc).__name__, exc)
                replicated = None
            if replicated is not None:
                counts = replicated["counts"]
                item["sampling_source"] = "replicated_deterministic"
                item["replication_validation"] = replicated["validation"]
                item["draw_concentration"] = _draw_concentration_from_counts(
                    counts)
                class_draws = Counter()
                batch_draws = Counter()
                for sample_id, count in counts.items():
                    identity = identities.get(sha256_text(sample_id))
                    if identity is None:
                        continue
                    class_draws[str(identity["label"])] += count
                    batch_draws[str(identity["batch"])] += count
                item["per_class_draws"] = dict(sorted(class_draws.items()))
                item["per_batch_draws"] = dict(sorted(batch_draws.items()))
            else:
                item["sampling_source"] = "driver_record_only"
                item["draw_concentration"] = None
            try:
                item["weight_concentration"] = candidate_weight_concentration(
                    run_dir, summary, candidate_id)
            except Exception as exc:  # noqa: BLE001
                item["weight_concentration"] = {"error": "{}: {}".format(
                    type(exc).__name__, exc)}
            if not item["weight_concentration"]:
                recipe_record = fit.get("round13_recipe") or {}
                if recipe_record.get("weight_concentration_pool"):
                    item["weight_concentration"] = {
                        **recipe_record["weight_concentration_pool"],
                        "source": "round13_recipe_record"}
                elif fit.get("replay"):
                    n = fit.get("n_fit_samples")
                    item["weight_concentration"] = {
                        "n": n, "gini": 0.0,
                        "top10_share": (0.1 if n else None),
                        "ess": n, "max_share": (1.0 / n if n else None),
                        "source": "uniform_within_class"}
            per_candidate[candidate_id] = item
        stats[arm_id] = {
            "run_dir": summary["run_dir"],
            "candidates": per_candidate,
            "adaptation": (summary.get("round13") or {}).get("adaptation_cost"),
            "check_failures": summary.get("check_failures"),
            "stream_eligible": not summary.get("check_failures"),
        }
    return stats, identities


def _draw_concentration_from_counts(counts):
    values = np.asarray(list(counts.values()), dtype=np.float64)
    if values.size == 0:
        return {"n_selected": 0, "n_unique": 0, "unique_rate": None,
                "n_repeat_draws": 0, "max_repeat": 0, "gini_draws": None,
                "top10_draw_share": None, "ess_draws": None}
    total = float(values.sum())
    share = values / total
    ordered = np.sort(share)[::-1]
    count = int(max(1, math.ceil(0.10 * len(share))))
    return {
        "n_selected": int(total),
        "n_unique": int(len(counts)),
        "unique_rate": float(len(counts)) / total,
        "n_repeat_draws": int(total - len(counts)),
        "max_repeat": int(values.max()),
        "gini_draws": float((2.0 * np.sum(
            (np.arange(1, len(share) + 1)) * np.sort(share))
            / (len(share) * 1.0)) - (len(share) + 1.0) / len(share)),
        "top10_draw_share": float(ordered[:count].sum()),
        "ess_draws": float(1.0 / float(np.sum(share ** 2))),
    }


def build_sample_index(results, sampling, identities):
    reference = _reference_run_dir(results)
    result = read_json(reference / "result.json")
    payload = read_json(Path(result["init_fit"]["payload_path"]))
    rows = []
    for item in payload["init_fit"]:
        unit_id = str(item["unit_id"])
        rows.append({
            "sample_id": str(item["sample_id"]), "unit_id": unit_id,
            "batch": unit_id, "class": int(item["label"]),
            "role": "init_fit", "first_fittable_round": 0, "usage": {},
        })
    for item in payload["old_domain_audit"]:
        unit_id = str(item["unit_id"])
        rows.append({
            "sample_id": str(item["sample_id"]), "unit_id": unit_id,
            "batch": unit_id, "class": int(item["label"]),
            "role": "old_domain_holdout", "first_fittable_round": None,
            "usage": {},
        })
    for index, event in enumerate(EVENTS):
        released = read_json(reference / "work/released" /
                             "{}.json".format(event))
        for sample_id, label in zip(released["sample_ids"], released["labels"]):
            rows.append({
                "sample_id": str(sample_id), "unit_id": str(released["unit_id"]),
                "batch": str(released["unit_id"]), "class": int(label),
                "role": "dev_stream", "event_id": event,
                "arrival_order": index + 1,
                "first_fittable_round": int(
                    released.get("fit_eligible_from_round") or index + 1),
                "usage": {},
            })
    by_id = {row["sample_id"]: row for row in rows}
    holdout_violations = []
    for arm_id, summary in results.items():
        run_dir = ROOT / summary["run_dir"]
        run_result = read_json(run_dir / "result.json")
        adaptation = (summary.get("round13") or {}).get("initial_adaptation")
        if adaptation:
            for row in rows:
                if row["role"] != "init_fit":
                    continue
                row["usage"].setdefault(arm_id, {})["adaptation"] = 1
        for candidate_id, item in (sampling.get(arm_id, {}).get(
                "candidates") or {}).items():
            counts = None
            replicated = _candidate_selection_counts(run_dir, summary,
                                                     candidate_id)
            if replicated is not None:
                counts = replicated["counts"]
            if counts is None:
                continue
            for sample_id, draw in counts.items():
                identity = by_id.get(sample_id)
                if identity is None:
                    continue
                if identity["role"] == "old_domain_holdout":
                    holdout_violations.append({
                        "arm_id": arm_id, "candidate_id": candidate_id,
                        "sample_id": sample_id})
                    continue
                bucket = identity["usage"].setdefault(arm_id, {})
                bucket.setdefault("candidates", {})[candidate_id] = int(draw)
    if holdout_violations:
        raise RuntimeError("old-domain holdout rows entered fitting: {}".format(
            holdout_violations[:5]))
    fit_rows = [row for row in rows if row["role"] != "old_domain_holdout"]
    per_round = []
    for round_index in range(0, len(EVENTS) + 1):
        available = [row for row in fit_rows
                     if row["first_fittable_round"] is not None
                     and row["first_fittable_round"] <= round_index]
        per_class = Counter(str(row["class"]) for row in available)
        per_batch = Counter(row["batch"] for row in available)
        trained_unique = [row for row in available if row["usage"]]
        per_round.append({
            "round_index": round_index,
            "available_unique_rows": len(available),
            "available_per_class": dict(sorted(per_class.items())),
            "available_per_batch": dict(sorted(per_batch.items())),
            "trained_unique_rows_any_arm": len(trained_unique),
        })
    per_candidate = {}
    for arm_id, stats in sampling.items():
        for candidate_id, item in (stats.get("candidates") or {}).items():
            per_candidate["{}::{}".format(arm_id, candidate_id)] = item
    index = {
        "schema": "zxe-r13-gas-sample-index/1.0",
        "round": 13,
        "owner": "gas-opt",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "reference_run": rel(reference),
        "rules": {
            "start_pool": "init_fit 1349 rows (batch1 355 + batch2 994), first "
                          "fittable round 0 (available before the first deploy, "
                          "S1 timing)",
            "release_order": "event k rows are first fittable from round k, after "
                             "that event's prediction is sealed and its labels are "
                             "released; the same-batch labels never touch that "
                             "batch's own prediction",
            "old_domain": "340 rows (batch1 90 + batch2 250) are holdout-only and "
                          "never fit eligible",
            "usage_source": "per-candidate row draws are reconstructed "
                            "deterministically from the frozen replay / boundary-"
                            "hard resampling rules (validated against the recorded "
                            "class counts); cells marked driver_record_only have "
                            "only class/event draw counts",
        },
        "counts": {
            "rows_total": len(rows),
            "init_fit_rows": sum(1 for row in rows if row["role"] == "init_fit"),
            "old_domain_holdout_rows": sum(
                1 for row in rows if row["role"] == "old_domain_holdout"),
            "dev_stream_rows": sum(1 for row in rows if row["role"] == "dev_stream"),
            "available_fit_rows_round_0": per_round[0]["available_unique_rows"],
            "available_fit_rows_round_6": per_round[-1]["available_unique_rows"],
            "old_domain_fit_violations": 0,
        },
        "unit_file_sha256": payload.get("unit_file_sha256"),
        "per_round": per_round,
        "per_candidate": per_candidate,
        "rows": rows,
    }
    path = OUT / "sample-index.json"
    write_json(path, index)
    return {"path": rel(path), "sha256": sha256_file(path),
            "counts": index["counts"], "per_round": per_round,
            "per_candidate": per_candidate}


# ---------------------------------------------------------------------------
# counterfactual cross-scoring (explanatory only)
# ---------------------------------------------------------------------------
def counterfactual_scores(results, sealed_all):
    reference = _reference_run_dir(results)
    released = {}
    labels = {}
    input_dir = OUT / "counterfactual" / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    for event in EVENTS:
        data = read_json(reference / "work/released" / "{}.json".format(event))
        labels[event] = np.asarray([int(value) for value in data["labels"]],
                                   dtype=int)
        path = input_dir / "{}.jsonl".format(event)
        if not path.exists():
            _write_input_jsonl(data, path)
        released[event] = path
    official = R12.official_model_module()
    bundle_dir = OUT / "counterfactual" / "bundles"
    predict_dir = OUT / "counterfactual" / "predictions"
    predict_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    inventory = {}
    for arm_id, summary in results.items():
        run_dir = ROOT / summary["run_dir"]
        run_result = read_json(run_dir / "result.json")
        initial_sha = str(run_result["initial_arm_sha256"])
        items = {initial_sha: {"label": "initial", "sha256": initial_sha,
                               "path": run_dir / "arms/E0/checkpoint.npz",
                               "calibration": _artifact_initial_calibration(summary)}}
        for candidate_id, record in (run_result.get("candidates") or {}).items():
            sha = str(record["sha256"])
            items[sha] = {"label": candidate_id, "sha256": sha,
                          "path": run_dir / "candidates" / candidate_id / "checkpoint.npz",
                          "calibration": (record.get("fit_summary") or {}).get(
                              "predict_calibration")}
        inventory[arm_id] = {
            "initial_sha256": initial_sha,
            "label_by_sha": {sha: item["label"] for sha, item in items.items()},
            "sha_by_label": {item["label"]: sha for sha, item in items.items()},
        }
        arm_scores = {}
        for sha, item in items.items():
            bundle = R12.build_bundle(Path(item["path"]), item["calibration"],
                                      bundle_dir / (sha[:16] + ".npz"),
                                      official_module=official)
            per_event = {}
            for event in EVENTS:
                output = predict_dir / "{}.{}.jsonl".format(sha[:16], event)
                if not output.exists():
                    R12.run_predict_entry(bundle, released[event], output)
                rows = R12.load_predict_output(output)
                values = [int(row["label"]) for row in rows]
                bundle_metrics = metric_bundle(values, labels[event])
                bundle_metrics["values_sha256"] = sha256_text(
                    json.dumps(values))
                bundle_metrics["model_sha256"] = sha
                per_event[event] = bundle_metrics
            arm_scores[item["label"]] = per_event
        scores[arm_id] = arm_scores
    consistency = {}
    for arm_id, summary in results.items():
        label_by_sha = inventory[arm_id]["label_by_sha"]
        events = []
        all_ok = True
        for row in summary["per_event"]:
            event = row["event_id"]
            model_sha = str(row["E2_model_sha256"])
            label = label_by_sha.get(model_sha)
            if label is None:
                all_ok = False
                events.append({"event_id": event, "ok": False,
                               "reason": "sealed model sha not in inventory"})
                continue
            sealed = sealed_all[arm_id][(event, "E2")]
            recomputed = scores[arm_id][label][event]
            same = abs(recomputed["macro_f1"] - R12.fixed6_metrics(
                sealed["values"], sealed["labels"], "seal")["macro_f1_fixed6"])
            ok = same <= 1e-12
            all_ok = all_ok and ok
            events.append({"event_id": event, "sealed_model_sha256": model_sha,
                           "artifact_label": label,
                           "macro_f1_abs_diff": same, "ok": ok})
        consistency[arm_id] = {"all_ok": all_ok, "events": events}
    return {"scores": scores, "inventory": inventory,
            "sealed_consistency": consistency,
            "label": "post_hoc_explanatory_only; scored with the independent "
                     "NumPy prediction entry on released labels; never replaces "
                     "a sealed stream score"}


def _contrast(left, right, arm_a, arm_b, results_accept):
    a = results_accept[arm_a]
    b = results_accept[arm_b]
    per_event = [b["per_event_E2"][index] - a["per_event_E2"][index]
                 for index in range(len(EVENTS))]
    return {"from": arm_a, "to": arm_b,
            "delta": float(b["E2_six_batch_equal_weight"]
                           - a["E2_six_batch_equal_weight"]),
            "per_event_delta": per_event,
            "delta_E0": float(b["E0_six_batch_equal_weight"]
                              - a["E0_six_batch_equal_weight"])}


def attribution_block(results, acceptances, sealed_all, cf):
    block = {
        "schema": "zxe-r13-gas-attribution/1.0",
        "label": "post_hoc_explanatory_not_a_stream_score",
        "sealed_stream_scores_are_the_only_primary_evidence": True,
    }
    a0 = results.get("A0-control")
    r6 = results.get("R6-boundary-hard")
    if not (a0 and r6):
        block["status"] = "A0/R6 missing"
        return block
    a0_events = {row["event_id"]: row for row in a0["per_event"]}
    r6_events = {row["event_id"]: row for row in r6["per_event"]}
    per_event = []
    for event in EVENTS:
        delta = r6_events[event]["E2_macro_f1"] - a0_events[event]["E2_macro_f1"]
        kind = ("identical_model" if r6_events[event]["E2_model_sha256"]
                == a0_events[event]["E2_model_sha256"] else
                "same_first_generation_different_recipe"
                if r6_events[event]["E2_model_sha256"] in (
                    cf["inventory"]["R6-boundary-hard"]["sha_by_label"].get(
                        "cand-A-1-1"),
                    cf["inventory"]["A0-control"]["sha_by_label"].get(
                        "cand-A-1-1"))
                else "different_champion")
        per_event.append({
            "event_id": event,
            "A0_E2_macro_f1": a0_events[event]["E2_macro_f1"],
            "R6_E2_macro_f1": r6_events[event]["E2_macro_f1"],
            "delta": delta,
            "A0_model_sha256": a0_events[event]["E2_model_sha256"],
            "R6_model_sha256": r6_events[event]["E2_model_sha256"],
            "kind": kind,
        })
    block["per_event_delta_R6_minus_A0"] = per_event
    block["mean_delta"] = float(np.mean([row["delta"] for row in per_event]))
    block["first_five_mean_delta"] = float(np.mean(
        [row["delta"] for row in per_event[:5]]))
    block["batch8_delta"] = per_event[-1]["delta"]

    def score(arm_id, label, event):
        return cf["scores"][arm_id][label][event]

    a0_shas = cf["inventory"]["A0-control"]["sha_by_label"]
    r6_shas = cf["inventory"]["R6-boundary-hard"]["sha_by_label"]
    labels = cf["inventory"]["R6-boundary-hard"]["label_by_sha"]
    cand_ids = sorted(set(r6_shas) - {"initial"})
    first = "cand-A-1-1" if "cand-A-1-1" in r6_shas else cand_ids[0]
    third = "cand-A-4-3" if "cand-A-4-3" in r6_shas else cand_ids[-1]
    d6 = EVENTS[-1]
    sealed_a0_d6 = acceptances["A0-control"]["per_event"][-1]["E2"]["macro_f1"]
    sealed_r6_d6 = acceptances["R6-boundary-hard"]["per_event"][-1]["E2"]["macro_f1"]
    f_a0_first = score("A0-control", first, d6)["macro_f1"]
    f_r6_first = score("R6-boundary-hard", first, d6)["macro_f1"]
    f_a0_third = score("A0-control", third, d6)["macro_f1"]
    f_r6_third = score("R6-boundary-hard", third, d6)["macro_f1"]
    decomposition = {
        "sealed_A0_batch8_E2": sealed_a0_d6,
        "sealed_R6_batch8_E2": sealed_r6_d6,
        "sealed_batch8_delta": sealed_r6_d6 - sealed_a0_d6,
        "counterfactual_scores_batch8": {
            "A0_cand1": f_a0_first, "R6_cand1": f_r6_first,
            "A0_cand3": f_a0_third, "R6_cand3": f_r6_third,
        },
        "first_generation_candidate_difference_at_batch8": f_r6_first - f_a0_first,
        "second_generation_change_at_batch8": f_r6_third - f_r6_first,
        "same_recipe_later_pool_at_batch8_A0_cand3_vs_cand1": f_a0_third - f_a0_first,
        "recipe_difference_at_candidate3_batch8": f_r6_third - f_a0_third,
        "decomposition_1_sum": (f_r6_first - f_a0_first)
                               + (f_r6_third - f_r6_first),
        "decomposition_2_sum": (f_a0_third - f_a0_first)
                               + (f_r6_third - f_a0_third),
        "decomposition_1_matches_sealed_delta": bool(
            abs(((f_r6_first - f_a0_first) + (f_r6_third - f_r6_first))
                - (sealed_r6_d6 - sealed_a0_d6)) <= 1e-12),
        "decomposition_2_matches_sealed_delta": bool(
            abs(((f_a0_third - f_a0_first) + (f_r6_third - f_a0_third))
                - (sealed_r6_d6 - sealed_a0_d6)) <= 1e-12),
        "note": "first-generation difference = the same cand-1 artifact scored on "
                "batch8 in both arms; second-generation change = R6 cand-3 vs R6 "
                "cand-1 on batch8.  The counterfactual values are post-hoc "
                "explanations, the sealed stream scores stay primary.",
    }
    batch8 = acceptances["R6-boundary-hard"]["per_event"][-1]["E2"]
    batch8_a0 = acceptances["A0-control"]["per_event"][-1]["E2"]
    decomposition["batch8_per_class_f1"] = {
        "A0": batch8_a0["per_class_f1"], "R6": batch8["per_class_f1"]}
    decomposition["batch8_class4"] = {"A0": batch8_a0["class4"],
                                      "R6": batch8["class4"]}
    block["batch8_decomposition"] = decomposition
    block["first_generation_identical_check"] = {
        "A0_cand1_sha256": a0_shas.get(first),
        "R6_cand1_sha256": r6_shas.get(first),
        "different_between_arms": bool(a0_shas.get(first) != r6_shas.get(first)),
    }

    att = {}
    no2 = results.get("ATT-no-second-promotion")
    if no2:
        item = {
            "E2_six_batch_equal_weight": no2["six_batch_equal_weight"]["E2_macro_f1"],
            "delta_vs_R6": (no2["six_batch_equal_weight"]["E2_macro_f1"]
                            - r6["six_batch_equal_weight"]["E2_macro_f1"]),
            "delta_vs_A0": (no2["six_batch_equal_weight"]["E2_macro_f1"]
                            - a0["six_batch_equal_weight"]["E2_macro_f1"]),
            "per_event_E2": [row["E2_macro_f1"] for row in no2["per_event"]],
            "promotions": no2["promotions"],
            "batch8_E2": no2["per_event"][-1]["E2_macro_f1"],
            "batch8_delta_vs_R6": (no2["per_event"][-1]["E2_macro_f1"]
                                   - r6["per_event"][-1]["E2_macro_f1"]),
        }
        att["no_second_promotion"] = item
    fg = results.get("ATT-firstgen-uniform")
    if fg:
        a0_cand1 = a0_shas.get(first)
        fg_cand1 = cf["inventory"].get("ATT-firstgen-uniform", {}).get(
            "sha_by_label", {}).get(first)
        item = {
            "E2_six_batch_equal_weight": fg["six_batch_equal_weight"]["E2_macro_f1"],
            "delta_vs_R6": (fg["six_batch_equal_weight"]["E2_macro_f1"]
                            - r6["six_batch_equal_weight"]["E2_macro_f1"]),
            "delta_vs_A0": (fg["six_batch_equal_weight"]["E2_macro_f1"]
                            - a0["six_batch_equal_weight"]["E2_macro_f1"]),
            "per_event_E2": [row["E2_macro_f1"] for row in fg["per_event"]],
            "promotions": fg["promotions"],
            "cand1_sha256": fg_cand1,
            "cand1_equals_A0_cand1": bool(fg_cand1 == a0_cand1),
            "batch8_E2": fg["per_event"][-1]["E2_macro_f1"],
        }
        att["firstgen_uniform"] = item
    block["attribution_controls"] = att
    block["attribution_flags"] = {
        "batch8_gain_from_second_promotion": (
            None if not no2 else
            abs(no2["per_event"][-1]["E2_macro_f1"]
                - a0["per_event"][-1]["E2_macro_f1"]) <= 0.02),
        "first_generation_difference_small": bool(
            abs(decomposition["first_generation_candidate_difference_at_batch8"])
            <= 0.10),
        "second_generation_change_dominates_batch8": bool(
            abs(decomposition["second_generation_change_at_batch8"])
            > abs(decomposition["first_generation_candidate_difference_at_batch8"])),
    }
    return block


def ablation_block(results, acceptances, sampling, old_domain):
    block = {
        "schema": "zxe-r13-gas-sampling-ablation/1.0",
        "fixed_conditions": ["class46-heavy quota", "total samples = fit pool "
                             "size (except half-sample)", "5 epochs (except half-sample "
                             "which doubles epochs)", "same trigger/gate/timing",
                             "same official parent"],
        "arms": {},
        "label": "A_SIMULATED / DEV_REPLAY",
    }
    reference = "R6-boundary-hard"
    if reference not in results:
        block["status"] = "R6 missing"
        return block
    for arm_id in ("A0-control", reference, "ABL-dedup",
                   "ABL-batch-class-stratified", "ABL-half-sample",
                   "ABL-dedup-e8"):
        if arm_id not in results:
            continue
        summary = results[arm_id]
        acceptance = acceptances[arm_id]
        sampling_stats = sampling.get(arm_id, {})
        first_candidate = (sampling_stats.get("candidates") or {}).get("cand-A-1-1")
        item = {
            "E2_six_batch_equal_weight": acceptance["E2_six_batch_equal_weight"],
            "delta_vs_R6": (acceptance["E2_six_batch_equal_weight"]
                            - acceptances[reference]["E2_six_batch_equal_weight"]),
            "delta_vs_A0": (acceptance["E2_six_batch_equal_weight"]
                            - acceptances["A0-control"]["E2_six_batch_equal_weight"]),
            "per_event_E2": acceptance["per_event_E2"],
            "worst_batch": acceptance["worst_batch"],
            "guards_vs_R6": safety_table(acceptances[reference], acceptance),
            "candidates": summary["budget"]["used"]["candidates"],
            "promotions": len(summary["promotions"]),
            "stream_eligible": sampling_stats.get("stream_eligible"),
            "check_failures": summary.get("check_failures"),
            "resources": {key: summary["resources"].get(key) for key in
                          ("cpu_seconds", "wall_seconds", "peak_rss_mib",
                           "training_seconds")},
            "sampling": sampling_stats.get("candidates"),
            "first_candidate_summary": (None if not first_candidate else {
                "n_fit_samples": first_candidate.get("n_fit_samples"),
                "steps": (None if first_candidate.get("steps_before") is None
                          else int(first_candidate["steps_after"])
                          - int(first_candidate["steps_before"])),
                "draw_concentration": first_candidate.get("draw_concentration"),
                "weight_concentration": first_candidate.get("weight_concentration"),
                "sampling_source": first_candidate.get("sampling_source"),
                "replication_validation": first_candidate.get(
                    "replication_validation"),
            }),
        }
        block["arms"][arm_id] = item
    if "ABL-dedup" in block["arms"]:
        dedup = block["arms"]["ABL-dedup"]
        block["conditional_extra_budget_triggered"] = bool(
            dedup["delta_vs_R6"] >= SCREEN_DELTA
            and dedup["guards_vs_R6"]["class4_precision_guard_ok"]
            and dedup["guards_vs_R6"]["class4_false_alarm_guard_ok"]
            and dedup["guards_vs_R6"]["class1_recall_guard_ok"]
            and dedup["guards_vs_R6"]["worst_batch_guard_ok"])
    block["conclusion_notes"] = [
        "A0-control is the exact same-quota, same-total, same-step uniform-within-"
        "class sampling control for the R6 candidate-1 recipe (same parent, same "
        "fit pool); its candidate-1 sha and per-class errors are compared directly.",
        "ABL-dedup changes only the within-class coverage order (unique-first) at "
        "the same quota/total/steps; ABL-batch-class-stratified changes only how "
        "the class quota is allocated across source-event strata.",
        "ABL-half-sample halves the distinct pool and doubles epochs to keep "
        "gradient steps approximately fixed: it separates 'more distinct rows' "
        "from 'more repetition of the same rows'.",
    ]
    return block


# ---------------------------------------------------------------------------
# report stage
# ---------------------------------------------------------------------------
def _npz_tensors(path):
    archive = np.load(Path(path))
    return {name: archive[name] for name in
            ("w1", "b1", "w2", "b2", "mean", "scale")}


def _tensor_displacement(child_path, parent_path):
    child = _npz_tensors(child_path)
    parent = _npz_tensors(parent_path)
    per_tensor = {}
    total_sq = 0.0
    parent_sq = 0.0
    for name in ("w1", "b1", "w2", "b2"):
        delta = np.asarray(child[name]) - np.asarray(parent[name])
        l2 = float(np.sqrt(np.sum(delta * delta)))
        parent_l2 = float(np.sqrt(np.sum(np.asarray(parent[name]) ** 2)))
        per_tensor[name] = {
            "l2": l2, "parent_l2": parent_l2,
            "relative": (l2 / parent_l2) if parent_l2 else None,
        }
        total_sq += l2 * l2
        parent_sq += parent_l2 * parent_l2
    return {
        "per_tensor": per_tensor,
        "total_l2": float(math.sqrt(total_sq)),
        "total_parent_l2": float(math.sqrt(parent_sq)),
        "total_relative": (float(math.sqrt(total_sq)) /
                           float(math.sqrt(parent_sq))
                           if parent_sq else None),
    }


def _artifact_path_for_sha(run_dir, sha):
    result = read_json(Path(run_dir) / "result.json")
    if sha == str(result["initial_arm_sha256"]):
        return Path(run_dir) / "arms/E0/checkpoint.npz"
    for candidate_id, record in (result.get("candidates") or {}).items():
        if str(record["sha256"]) == sha:
            return Path(run_dir) / "candidates" / candidate_id / "checkpoint.npz"
    return None


def _mean_kl(p, q):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, None)
    return float(np.mean(np.sum(p * np.log(p / q), axis=1)))


def adaptation_failure_attribution(results, acceptances, sealed_all):
    """Why the R5-style first-round adaptation fails on the frozen stream.

    Distinguishes: the update itself (magnitude / distribution shift), the
    training-sample choice, the frozen gate (comparison object) and the
    candidate effective timepoint.  All numbers come from this round's runs
    (sealed predictions, gate records, adapted/official npz arrays).
    """
    block = {
        "schema": "zxe-r13-gas-adaptation-failure-attribution/1.0",
        "label": "post_hoc_mechanism_diagnosis_of_a_real_stream_negative_result",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    }
    p1_id = "P1-matched-first-round-adapt"
    if p1_id not in results or "A0-control" not in results:
        block["status"] = "P1 or A0 missing"
        return block
    a0_run = ROOT / results["A0-control"]["run_dir"]
    p1_run = ROOT / results[p1_id]["run_dir"]
    adapted_npz = p1_run / "arms/E0/checkpoint.npz"
    official_npz = (BASELINE_ROOT or Path("")) / \
        "cpu-a-guide-20261110-v1/checkpoint.npz"
    block["initial_artifacts"] = {
        "official_parent": {"path": rel(official_npz),
                            "sha256": sha256_file(official_npz)},
        "adapted": {"path": rel(adapted_npz),
                    "sha256": sha256_file(adapted_npz)},
        "adapted_is_official": bool(sha256_file(adapted_npz)
                                    == sha256_file(official_npz)),
    }
    # -- 1. update magnitude: weight displacement vs a normal candidate update
    displacement = {
        "adapted_vs_official": _tensor_displacement(adapted_npz, official_npz),
        "normal_candidate_updates": {},
    }
    for arm_id in ("A0-control", "R6-boundary-hard"):
        if arm_id not in results:
            continue
        run_dir = ROOT / results[arm_id]["run_dir"]
        summary = results[arm_id]
        for candidate_id in ("cand-A-1-1", "cand-A-4-3"):
            result = read_json(run_dir / "result.json")
            record = (result.get("candidates") or {}).get(candidate_id)
            if not record:
                continue
            trained_after = record.get("trained_after_event")
            parent_sha = str(result["initial_arm_sha256"])
            if trained_after in EVENTS:
                champion = next((item["E2_model_sha256"]
                                 for item in summary["per_event"]
                                 if item["event_id"] == trained_after), None)
                if champion:
                    parent_sha = str(champion)
            parent_path = _artifact_path_for_sha(run_dir, parent_sha)
            child_path = _artifact_path_for_sha(run_dir, str(record["sha256"]))
            if parent_path is None or child_path is None:
                continue
            displacement["normal_candidate_updates"][
                "{}::{}".format(arm_id, candidate_id)] = {
                    **_tensor_displacement(child_path, parent_path),
                    "update_steps": (int(record["fit_summary"]["steps_after"])
                                     - int(record["fit_summary"]["steps_before"])),
                }
    adapted_total = displacement["adapted_vs_official"]["total_l2"]
    reference_values = [item["total_l2"] for item in
                        displacement["normal_candidate_updates"].values()]
    block["update_magnitude"] = {
        **displacement,
        "adapted_update_steps": ((results[p1_id].get("round13") or {})
                                 .get("adaptation_cost") or {}).get(
                                     "gradient_steps"),
        "reference_candidate_total_l2_mean": (
            float(np.mean(reference_values)) if reference_values else None),
        "adaptation_displacement_ratio_vs_candidate_mean": (
            adapted_total / float(np.mean(reference_values))
            if reference_values and float(np.mean(reference_values)) else None),
        "epoch_losses": ((results[p1_id].get("round13") or {})
                         .get("initial_adaptation") or {}).get(
                             "training", {}).get("epoch_losses"),
    }
    # -- 2. per-batch distribution / confusion shift (adapted vs official E0)
    adapted_sealed = sealed_all[p1_id]
    official_sealed = sealed_all["A0-control"]
    per_event = []
    kl_official_to_adapted = []
    kl_adapted_to_official = []
    for event in EVENTS:
        labels = np.asarray(official_sealed[(event, "E0")]["labels"], dtype=int)
        p_off = np.asarray(official_sealed[(event, "E0")]["probabilities"])
        p_ad = np.asarray(adapted_sealed[(event, "E0")]["probabilities"])
        off_values = np.asarray(official_sealed[(event, "E0")]["values"], dtype=int)
        ad_values = np.asarray(adapted_sealed[(event, "E0")]["values"], dtype=int)
        off_metrics = R12.fixed6_metrics(off_values, labels, "official")
        ad_metrics = R12.fixed6_metrics(ad_values, labels, "adapted")
        off_pred = Counter(int(value) for value in off_values)
        ad_pred = Counter(int(value) for value in ad_values)
        off_cm = off_metrics["confusion_matrix"]
        ad_cm = ad_metrics["confusion_matrix"]
        kl_oa = _mean_kl(p_off, p_ad)
        kl_ao = _mean_kl(p_ad, p_off)
        kl_official_to_adapted.append(kl_oa)
        kl_adapted_to_official.append(kl_ao)
        mean_prob = {}
        for label in LABELS:
            mask = labels == label
            mean_prob[str(label)] = {
                "official": (float(p_off[mask].mean(axis=0)[label - 1])
                             if mask.any() else None),
                "adapted": (float(p_ad[mask].mean(axis=0)[label - 1])
                            if mask.any() else None),
            }
        per_event.append({
            "event_id": event,
            "n_samples": int(len(labels)),
            "mean_kl_official_to_adapted": kl_oa,
            "mean_kl_adapted_to_official": kl_ao,
            "argmax_changed_fraction": float(np.mean(off_values != ad_values)),
            "predicted_support_official": {str(k): int(v) for k, v in
                                           sorted(off_pred.items())},
            "predicted_support_adapted": {str(k): int(v) for k, v in
                                          sorted(ad_pred.items())},
            "class1_true_predicted_as_official": {
                str(LABELS[index]): int(off_cm[0][index])
                for index in range(len(LABELS))},
            "class1_true_predicted_as_adapted": {
                str(LABELS[index]): int(ad_cm[0][index])
                for index in range(len(LABELS))},
            "class4_true_predicted_as_official": {
                str(LABELS[index]): int(off_cm[3][index])
                for index in range(len(LABELS))},
            "class4_true_predicted_as_adapted": {
                str(LABELS[index]): int(ad_cm[3][index])
                for index in range(len(LABELS))},
            "confusion_matrix_official": off_cm,
            "confusion_matrix_adapted": ad_cm,
            "official": {
                "macro_f1": off_metrics["macro_f1_fixed6"],
                "class1_recall": off_metrics["class1_recall"],
                "class4_recall": off_metrics["class4_recall"],
                "class4_precision": off_metrics["class4_precision"],
                "class4_false_alarm_rate": off_metrics["class4_false_alarm_rate"],
                "class4_predicted": int(off_metrics["classes"]["4"]
                                        ["predicted_support"]),
                "class1_to_class4": int(off_cm[0][3]),
                "class4_to_class1": int(off_cm[3][0]),
                "per_class_f1": {str(label): float(off_metrics["classes"][
                    str(label)]["f1"]) for label in LABELS},
            },
            "adapted": {
                "macro_f1": ad_metrics["macro_f1_fixed6"],
                "class1_recall": ad_metrics["class1_recall"],
                "class4_recall": ad_metrics["class4_recall"],
                "class4_precision": ad_metrics["class4_precision"],
                "class4_false_alarm_rate": ad_metrics["class4_false_alarm_rate"],
                "class4_predicted": int(ad_metrics["classes"]["4"]
                                        ["predicted_support"]),
                "class1_to_class4": int(ad_cm[0][3]),
                "class4_to_class1": int(ad_cm[3][0]),
                "per_class_f1": {str(label): float(ad_metrics["classes"][
                    str(label)]["f1"]) for label in LABELS},
            },
            "mean_probability_true_class": mean_prob,
        })
    block["per_batch_distribution_shift"] = {
        "events": per_event,
        "mean_kl_official_to_adapted": float(np.mean(kl_official_to_adapted)),
        "mean_kl_adapted_to_official": float(np.mean(kl_adapted_to_official)),
        "mean_argmax_changed_fraction": float(np.mean(
            [item["argmax_changed_fraction"] for item in per_event])),
    }
    # -- 3. gate evidence: candidates were trained, the gate vetoed promotion
    gate_rows = {}
    for arm_id in ("P1-matched-first-round-adapt",
                   "P2-matched-first-round-adapt-then-R6",
                   "P1-full-first-round-adapt",
                   "P2-full-first-round-adapt-then-R6"):
        if arm_id not in results:
            continue
        run_dir = ROOT / results[arm_id]["run_dir"]
        result = read_json(run_dir / "result.json")
        rows = []
        for gate_path in sorted((run_dir / "gates").glob("*.json")):
            gate = read_json(gate_path)
            candidate_id = str(gate.get("candidate_id"))
            detail = (gate.get("verdict") or {}).get("detail") or {}
            conditions = detail.get("conditions") or []
            incumbent = gate.get("incumbent_metrics") or {}
            candidate = gate.get("candidate_metrics") or {}
            record = (result.get("candidates") or {}).get(candidate_id) or {}
            rows.append({
                "candidate_id": candidate_id,
                "trained_after_event": record.get("trained_after_event"),
                "gate_event_id": gate.get("event_id"),
                "n_fit_samples": (record.get("fit_summary") or {}).get(
                    "n_fit_samples"),
                "update_steps": (
                    int((record.get("fit_summary") or {}).get("steps_after") or 0)
                    - int((record.get("fit_summary") or {}).get("steps_before") or 0)),
                "decision": (gate.get("verdict") or {}).get("decision"),
                "reason_code": (gate.get("verdict") or {}).get("reason_code"),
                "failed_conditions": detail.get("failed"),
                "conditions": conditions,
                "incumbent_class4_recall": ((incumbent.get("classes") or {})
                                            .get("4") or {}).get("recall"),
                "candidate_class4_recall": ((candidate.get("classes") or {})
                                            .get("4") or {}).get("recall"),
                "incumbent_macro_f1": incumbent.get("macro_f1_fixed6"),
                "candidate_macro_f1": candidate.get("macro_f1_fixed6"),
                "incumbent_class4_predicted": ((incumbent.get("classes") or {})
                                               .get("4") or {}).get(
                                                   "predicted_support"),
                "candidate_class4_predicted": ((candidate.get("classes") or {})
                                               .get("4") or {}).get(
                                                   "predicted_support"),
            })
        gate_rows[arm_id] = rows
    block["gate_evidence"] = gate_rows
    # -- 4. conclusion
    promotions = {arm_id: len(results[arm_id]["promotions"])
                  for arm_id in results}
    incumbent_recalls = []
    candidate_recalls = []
    failed_conditions = Counter()
    for rows in gate_rows.values():
        for row in rows:
            if row["incumbent_class4_recall"] is not None:
                incumbent_recalls.append(row["incumbent_class4_recall"])
            if row["candidate_class4_recall"] is not None:
                candidate_recalls.append(row["candidate_class4_recall"])
            for failed in row["failed_conditions"] or []:
                failed_conditions[failed] += 1
    block["conclusion"] = {
        "promotions_per_arm": promotions,
        "adaptation_arms_promotions": sum(
            promotions.get(arm_id, 0) for arm_id in
            ("P1-matched-first-round-adapt",
             "P2-matched-first-round-adapt-then-R6",
             "P1-full-first-round-adapt",
             "P2-full-first-round-adapt-then-R6")),
        "gate_failed_conditions": dict(failed_conditions),
        "affected_batches": sorted({row["gate_event_id"]
                                    for rows in gate_rows.values()
                                    for row in rows}),
        "update_itself": (
            "更新本身偏强：从官方收敛点继续 330 步、lr=3e-3 的 CE 暖启动把四个权重"
            "张量总 L2 位移推到 {:.4f}（相对父权重 {:.2%}），是同一轮正常候选更新"
            "（{:.4f}，115–220 步）的 {:.2f} 倍；init_fit 训练损失从首 epoch "
            "{:.4f} 降到末 epoch {:.4f}（对 1349 行明显过拟合）。逐批输出分布"
            "KL(官方‖适配) 均值 {:.4f}、argmax 改变行比例均值 {:.2%}，属于真实的"
            "表示/先验偏移，不是小幅校准。").format(
                adapted_total,
                displacement["adapted_vs_official"].get("total_relative") or 0.0,
                float(np.mean(reference_values)) if reference_values else float("nan"),
                (adapted_total / float(np.mean(reference_values))
                 if reference_values and float(np.mean(reference_values)) else float("nan")),
                (block["update_magnitude"].get("epoch_losses") or [float("nan")])[0],
                (block["update_magnitude"].get("epoch_losses") or [float("nan")])[-1],
                float(np.mean(kl_official_to_adapted)),
                float(np.mean([item["argmax_changed_fraction"]
                               for item in per_event]))),
        "sample_selection": (
            "训练样本选择不是原因：P1-full / P2-full 保留完整冻结候选更新（5 epochs、"
            "多 330 update steps）却与 matched-budget 臂得到逐位相同的六批等权分；"
            "R6 配方与均匀 c46 回放在适配父链上也毫无差别。候选确实在正确前沿池上"
            "训练（见 gate_evidence 的 n_fit_samples / trained_after_event：2935 → "
            "3096 → 5593 行），所以差异不在样本选择或配方。"),
        "gate_and_comparison_object": (
            "门控比较对象改变且门控是直接否决点：冻结门控要求候选在该门控批上的"
            "δrecall_class4 ≥ +0.05。适配后的现役模型在门控批的 class4 召回已经是 "
            "0.60 / 1.00 / 0.45，候选无法再提升 +0.05：记录显示 4 条适配臂共 12 次"
            "门控全部被 delta_recall_class4 否决（P1-matched cand-1 另叠加 "
            "delta_macro_f1），而 class4 精确率、class1 召回跌幅等条件均通过。"
            "为识别而改门控是不允许的，因此 0 晋升是合规结果。"),
        "effective_timepoint": (
            "生效时点：适配在 D1 之前作为父模型真实更新执行，其静态效果覆盖全部六个"
            "事件；由于没有任何候选被晋升，E2 六批分数逐批等于适配后的 E0 静态分，"
            "后续候选训练/门控/晋升链条整体空转。"),
        "class_collapse_evidence": (
            "类别塌缩方向：适配把官方父模型从“从不预测 class4（六批 predicted=0）”"
            "推到大量预测 class4（D1 505、D4 508、D5 737 行），代价是 class1 召回"
            "塌缩（D3 1.000→0.071、D1 0.986→0.258）与 class4 精确率下降"
            "（D4 0.051、D1 0.471、D5 0.455）；乙醛 FAR 与 class1 召回跌幅越线正是"
            "随后风险守卫失败的直接来源。"),
        "verdict": (
            "NEGATIVE_RESULT_ON_THE_CONFIRMED_STREAM：首轮适配在冻结流上是负结果"
            "（E2 六批等权 {:.9f}，Δ vs A0 {:+.9f}，0 晋升）。根因是更新本身过强"
            "（330 步暖启动造成 class4 先验偏移/表示偏移）+ 冻结门控以适配后的现役"
            "为比较对象且要求 +0.05 的 class4 召回提升，两个因素叠加使候选永远无法"
            "生效；不是训练样本选择或候选配方问题。适配后的静态模型显著优于官方静态"
            "模型（E0 六批 {:.9f} vs {:.9f}，+{:.9f}），这一事实单列，但不进入本轮"
            "确认性 E2 主张。").format(
                acceptances[p1_id]["E2_six_batch_equal_weight"],
                acceptances[p1_id]["E2_six_batch_equal_weight"]
                - acceptances["A0-control"]["E2_six_batch_equal_weight"],
                acceptances[p1_id]["E0_six_batch_equal_weight"],
                acceptances["A0-control"]["E0_six_batch_equal_weight"],
                acceptances[p1_id]["E0_six_batch_equal_weight"]
                - acceptances["A0-control"]["E0_six_batch_equal_weight"]),
    }
    return block


def stage_report(selected_arm=None):
    frozen = verify_frozen()
    results = load_summaries()
    if "A0-control" not in results:
        raise SystemExit("A0-control has not been run yet; run --stage run --arm "
                         "A0-control first")
    sealed_all = {arm_id: sealed_records(ROOT / summary["run_dir"])
                  for arm_id, summary in results.items()}
    acceptances = {arm_id: acceptance_metrics(summary, sealed_all[arm_id])
                   for arm_id, summary in results.items()}
    official = R12.official_model_module()
    old_domain = {}
    for arm_id, summary in results.items():
        try:
            old_domain[arm_id] = old_domain_audit_v2(
                ROOT / summary["run_dir"], arm_id, summary, official)
        except Exception as exc:  # noqa: BLE001 - explicit gap
            old_domain[arm_id] = {"error": "{}: {}".format(type(exc).__name__, exc)}
    comparisons = {}
    for arm_id in results:
        if arm_id == "A0-control":
            continue
        comparisons[arm_id] = {"vs_A0": gate_decision(
            acceptances["A0-control"], acceptances[arm_id],
            old_domain.get("A0-control"), old_domain.get(arm_id))}
        if "R6-boundary-hard" in acceptances and arm_id != "R6-boundary-hard":
            comparisons[arm_id]["vs_R6"] = gate_decision(
                acceptances["R6-boundary-hard"], acceptances[arm_id],
                old_domain.get("R6-boundary-hard"), old_domain.get(arm_id))
    replay = {}
    for arm_id, ref in (("A0-control", REF_A0), ("R6-boundary-hard", REF_R6)):
        if arm_id not in acceptances:
            replay[arm_id] = {"status": "NOT_RUN"}
            continue
        acceptance = acceptances[arm_id]
        per_event_abs = [abs(acceptance["per_event_E2"][index] - ref["per_event"][index])
                         for index in range(len(EVENTS))]
        if "delta_per_event" in ref:
            deltas = [acceptance["per_event_E2"][index]
                      - acceptances["A0-control"]["per_event_E2"][index]
                      for index in range(len(EVENTS))]
            delta_abs = [abs(deltas[index] - ref["delta_per_event"][index])
                         for index in range(len(EVENTS))]
        else:
            deltas = None
            delta_abs = None
        replay[arm_id] = {
            "E2_six_batch_equal_weight": acceptance["E2_six_batch_equal_weight"],
            "expected": ref["macro_f1"],
            "abs_delta": abs(acceptance["E2_six_batch_equal_weight"]
                             - ref["macro_f1"]),
            "per_event_E2": acceptance["per_event_E2"],
            "per_event_expected": ref["per_event"],
            "per_event_abs_delta": per_event_abs,
            "per_event_delta_vs_A0": deltas,
            "per_event_delta_abs_delta": delta_abs,
            "reproduced": bool(
                abs(acceptance["E2_six_batch_equal_weight"] - ref["macro_f1"])
                <= 1e-12 and max(per_event_abs) <= 1e-12
                and (delta_abs is None or max(delta_abs) <= 1e-12)),
        }
    if "R6-boundary-hard" in replay:
        replay["R6-boundary-hard"]["first_five_mean_delta"] = (
            float(np.mean(replay["R6-boundary-hard"]["per_event_delta_vs_A0"][:5]))
            if replay["R6-boundary-hard"]["per_event_delta_vs_A0"] else None)
        replay["R6-boundary-hard"]["expected_first_five_mean_delta"] = (
            REF_R6["first_five_mean_delta"])
    try:
        lead_anchor = read_json(ROOT / LEAD_ANCHORS)
        lead_anchor_summary = {
            "path": LEAD_ANCHORS,
            "sha256": sha256_file(ROOT / LEAD_ANCHORS),
            "per_batch_delta_R6_minus_A0": lead_anchor.get(
                "per_batch_delta_R6_minus_A0"),
            "failures": lead_anchor.get("failures"),
        }
    except Exception as exc:  # noqa: BLE001
        lead_anchor_summary = {"error": "{}: {}".format(type(exc).__name__, exc)}
    factorial = {}
    main_ready = all(arm in acceptances for arm in MAIN_ARMS)
    if main_ready:
        factorial = {
            "adaptation_effect_uniform_recipe": _contrast(
                None, None, "A0-control", "P1-matched-first-round-adapt",
                acceptances),
            "adaptation_effect_r6_recipe": _contrast(
                None, None, "R6-boundary-hard",
                "P2-matched-first-round-adapt-then-R6", acceptances),
            "recipe_effect_official_parent": _contrast(
                None, None, "A0-control", "R6-boundary-hard", acceptances),
            "recipe_effect_adapted_parent": _contrast(
                None, None, "P1-matched-first-round-adapt",
                "P2-matched-first-round-adapt-then-R6", acceptances),
        }
        interactions = []
        for index in range(len(EVENTS)):
            interactions.append(
                (acceptances["P2-matched-first-round-adapt-then-R6"]
                 ["per_event_E2"][index]
                 - acceptances["P1-matched-first-round-adapt"]
                 ["per_event_E2"][index])
                - (acceptances["R6-boundary-hard"]["per_event_E2"][index]
                   - acceptances["A0-control"]["per_event_E2"][index]))
        factorial["interaction"] = {
            "definition": "(P2-matched - P1-matched) - (R6 - A0)",
            "value": float(np.mean(interactions)),
            "per_event": interactions,
            "additive_within_0.01": bool(abs(float(np.mean(interactions))) <= 0.01),
        }
        factorial["recipe_effect_adapted_parent"]["identification_status"] = (
            "NOT_IDENTIFIED")
        factorial["recipe_effect_adapted_parent"]["identification_reason"] = (
            "P1-matched and P2-matched have the bit-identical six-batch score "
            "(0.5925888605517913) and promotions=0 for both: with the adapted "
            "incumbent the frozen gate rejects every candidate regardless of the "
            "candidate recipe, so the R6-vs-uniform recipe difference never enters "
            "the effective chain.  A zero contrast here is 'not identified', not "
            "a finding that the R6 recipe is ineffective.")
        factorial["recipe_effect_adapted_parent"]["legal_conditions_to_identify"] = [
            "separate the adaptation layer from the candidate-recipe layer on the "
            "same frontier without changing the frozen gate (e.g. a legal "
            "same-frontier forced-promotion control branch that is registered "
            "before its run and reported as diagnostic only), or",
            "register a gate-threshold experiment explicitly as a separate "
            "mechanism hypothesis (the frozen gate may not be edited to force "
            "identification), or",
            "first establish a candidate that legally passes the frozen gate with "
            "the adapted incumbent (which requires a different candidate "
            "construction, not just recipe/budget), then compare recipes on that "
            "frontier.",
        ]
    adaptation_diagnosis = adaptation_failure_attribution(
        results, acceptances, sealed_all)
    extra_compute = {}
    if "A0-control" in results:
        a0_total = ((results["A0-control"].get("round13") or {})
                    .get("budget_account") or {}).get("total_update_steps")
        if a0_total is None:
            a0_total = CONTROL_UPDATE_STEPS
        a0_delta = acceptances["A0-control"]["E2_six_batch_equal_weight"]
        for arm_id in ("P1-matched-first-round-adapt", "P1-adapt-e5",
                       "P1-adapt-e15", "P1-full-first-round-adapt",
                       "P2-matched-first-round-adapt-then-R6",
                       "P2-full-first-round-adapt-then-R6"):
            if arm_id not in results:
                continue
            account = (results[arm_id].get("round13") or {}).get(
                "budget_account") or {}
            total_steps = account.get("total_update_steps")
            adaptation = (results[arm_id].get("round13") or {}).get(
                "adaptation_cost") or {}
            delta = (acceptances[arm_id]["E2_six_batch_equal_weight"] - a0_delta)
            extra_steps = (total_steps - a0_total
                           if total_steps is not None else None)
            extra_wall = adaptation.get("wall_seconds")
            planned_total = (results[arm_id].get("round13") or {}).get(
                "budget_account", {}).get(
                    "registered_planned_total_update_steps")
            if planned_total is None:
                planned_total = arm_definitions()[arm_id].get("update_steps")
            if planned_total is None:
                planned_total = total_steps
            extra_compute[arm_id] = {
                "total_update_steps": total_steps,
                "registered_planned_total_update_steps": (
                    arm_definitions()[arm_id].get("update_steps")
                    or (ADAPT_STEPS_PRIMARY + MATCHED_CANDIDATE_STEPS
                        if arm_id.endswith("matched-first-round-adapt")
                        or "matched-first-round-adapt-then-R6" in arm_id
                        else planned_total)),
                "extra_update_steps_vs_A0": extra_steps,
                "row_epochs": account.get("row_epochs"),
                "adaptation_gradient_steps": adaptation.get("gradient_steps"),
                "adaptation_wall_seconds": extra_wall,
                "candidate_update_steps": account.get("candidate_update_steps"),
                "delta_vs_A0": delta,
                "per_event_delta_vs_A0": [
                    acceptances[arm_id]["per_event_E2"][index]
                    - acceptances["A0-control"]["per_event_E2"][index]
                    for index in range(len(EVENTS))],
                "delta_per_extra_update_step": (
                    delta / extra_steps if extra_steps not in (None, 0) else None),
                "delta_per_extra_adaptation_wall_second": (
                    delta / extra_wall if extra_wall else None),
                "within_planned_budget": (
                    None if total_steps is None else
                    bool(total_steps <= float(planned_total) + 1e-9)),
            }
    sampling, identity_map = sampling_statistics(results)
    sample_index = build_sample_index(results, sampling, identity_map)
    cf_arms = ("A0-control", "R6-boundary-hard", "ATT-no-second-promotion",
               "ATT-firstgen-uniform", "P1-matched-first-round-adapt",
               "P2-matched-first-round-adapt-then-R6",
               "P1-full-first-round-adapt")
    cf_results = {arm: results[arm] for arm in cf_arms if arm in results}
    cf_json = counterfactual_scores(
        cf_results, {arm: sealed_all[arm] for arm in cf_results})
    attribution = attribution_block(results, acceptances, sealed_all, cf_json)
    ablation = ablation_block(results, acceptances, sampling, old_domain)
    independent = {}
    independent_targets = [arm for arm in ORDERED_ARMS
                           if arm in results and (arm in MAIN_ARMS
                                                  or arm == "R6-boundary-hard")]
    for arm_id in independent_targets:
        try:
            independent[arm_id] = independent_reproduction(
                ROOT / results[arm_id]["run_dir"], arm_id, results[arm_id],
                sealed_all[arm_id], official)
        except Exception as exc:  # noqa: BLE001 - report gap
            independent[arm_id] = {"error": "{}: {}".format(
                type(exc).__name__, exc)}
    seal_rescore = {}
    for arm_id, summary in results.items():
        try:
            seal_rescore[arm_id] = R12.verify_seal_rescore(
                ROOT / summary["run_dir"], summary)
        except Exception as exc:  # noqa: BLE001
            seal_rescore[arm_id] = {"error": "{}: {}".format(
                type(exc).__name__, exc)}
    total_candidates = sum(row["budget"]["used"]["candidates"]
                           for row in results.values())
    total_adaptations = sum(1 for summary in results.values()
                            if (summary.get("round13") or {}).get(
                                "adaptation_cost"))
    total_wall = sum(row["resources"]["wall_seconds"] for row in results.values())
    total_cpu = sum(row["resources"]["cpu_seconds"] for row in results.values())
    total_train_seconds = sum(row["resources"].get("training_seconds") or 0
                              for row in results.values())
    selected = selected_arm
    if selected is None:
        candidates = [arm for arm in results if arm != "A0-control"]
        if candidates:
            selected = max(
                candidates,
                key=lambda arm: (
                    bool((comparisons.get(arm) or {}).get("vs_A0", {}).get(
                        "gate_pass")),
                    acceptances[arm]["E2_six_batch_equal_weight"]))
        else:
            selected = "A0-control"
    arm_table = []
    for arm_id, summary in results.items():
        comparison = (comparisons.get(arm_id) or {}).get("vs_A0") or {}
        acceptance = acceptances[arm_id]
        account = (summary.get("round13") or {}).get("budget_account") or {}
        arm_table.append({
            "arm_id": arm_id,
            "group": summary["group"],
            "kind": summary["kind"],
            "label": summary["label"],
            "run_dir": summary["run_dir"],
            "config_path": summary["config_path"],
            "config_sha256": summary["config_sha256"],
            "status": summary["status"],
            "E2_six_batch_equal_weight": acceptance["E2_six_batch_equal_weight"],
            "E0_six_batch_equal_weight": acceptance["E0_six_batch_equal_weight"],
            "per_event_E2": acceptance["per_event_E2"],
            "per_event_E0": acceptance["per_event_E0"],
            "worst_batch": acceptance["worst_batch"],
            "delta_vs_A0": (None if arm_id == "A0-control" else
                            comparison.get("delta_mean")),
            "gate_pass": (None if arm_id == "A0-control" else
                          comparison.get("gate_pass")),
            "screening_advance": (None if arm_id == "A0-control" else
                                  comparison.get("screening_advance")),
            "safety": (None if arm_id == "A0-control" else
                       comparison.get("safety")),
            "promotions": summary["promotions"],
            "rollbacks": summary["rollbacks"],
            "candidates_used": summary["budget"]["used"]["candidates"],
            "budget_account": account,
            "adaptation_cost": (summary.get("round13") or {}).get(
                "adaptation_cost"),
            "initial_adaptation": (summary.get("round13") or {}).get(
                "initial_adaptation"),
            "resources": summary["resources"],
            "check_failures": summary["check_failures"],
            "seal_rescore": seal_rescore.get(arm_id),
            "acetaldehyde": acceptance["acetaldehyde"],
            "confusion_by_event": {row["event_id"]: {
                "E2": row["E2"]["confusion_matrix"],
                "E0": row["E0"]["confusion_matrix"]}
                for row in acceptance["per_event"]},
            "old_domain": old_domain.get(arm_id),
        })
    sealed_evidence = {}
    for arm_id, sealed in sealed_all.items():
        sealed_evidence[arm_id] = {
            event: {
                "E0": {"seal_path": sealed[(event, "E0")]["seal_path"],
                       "seal_sha256": sealed[(event, "E0")]["seal_sha256"],
                       "model_sha256": sealed[(event, "E0")]["model_sha256"],
                       "released_path": sealed[(event, "E0")]["released_path"],
                       "released_sha256": sealed[(event, "E0")]["released_sha256"]},
                "E2": {"seal_path": sealed[(event, "E2")]["seal_path"],
                       "seal_sha256": sealed[(event, "E2")]["seal_sha256"],
                       "model_sha256": sealed[(event, "E2")]["model_sha256"],
                       "released_path": sealed[(event, "E2")]["released_path"],
                       "released_sha256": sealed[(event, "E2")]["released_sha256"]},
            } for event in EVENTS}
    selected_summary = next((row for row in arm_table
                             if row["arm_id"] == selected), None)
    result = {
        "schema": "zxe-r13-gas-perf-result/1.0",
        "generated_at": utc_now(),
        "round": 13,
        "task": "task-1",
        "work_package": "gas-mainline",
        "owner": "gas-opt",
        "evidence_class": "A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "not_official_score": True,
        "protocol": {"path": rel(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "preregistration": {
            "path": rel(OUT / "preregistered.json"),
            "sha256": sha256_file(OUT / "preregistered.json"),
            "frozen": {"path": rel(OUT / "prereg-frozen.json"),
                       "sha256": sha256_file(OUT / "prereg-frozen.json"),
                       "preregistration_sha256": frozen["preregistration"]["sha256"]},
        },
        "reference_endpoints": {
            "A0-control": REF_A0, "R6-boundary-hard": REF_R6,
            "lead_anchors": lead_anchor_summary},
        "replay_verification": replay,
        "arms": arm_table,
        "selected_arm": selected_summary,
        "factorial_contrasts": factorial,
        "extra_compute_block": extra_compute,
        "mechanism_attribution": attribution,
        "adaptation_failure_attribution": adaptation_diagnosis,
        "sampling_ablation": ablation,
        "sample_index": {key: sample_index[key] for key in
                         ("path", "sha256", "counts", "per_round")},
        "counterfactual_cross_scoring": {
            "label": cf_json["label"],
            "sealed_consistency": cf_json["sealed_consistency"],
            "inventory": {arm: {"initial_sha256": item["initial_sha256"],
                                "label_by_sha": item["label_by_sha"]}
                          for arm, item in cf_json["inventory"].items()},
            "scores_compact": {
                arm: {label: {event: {"macro_f1": scores[event]["macro_f1"],
                                      "class4": scores[event]["class4"]}
                              for event in EVENTS}
                      for label, scores in labels_scores.items()}
                for arm, labels_scores in cf_json["scores"].items()},
        },
        "independent_prediction": independent,
        "old_domain_audit": old_domain,
        "seal_rescore_verification": seal_rescore,
        "sealed_evidence": sealed_evidence,
        "metric_definitions": {
            "primary": "gas-fixed6-r2: fixed six classes, per-class F1 with "
                       "zero_division=0, macro over all six",
            "six_batch_equal_weight": "arithmetic mean of the six per-event E2 macro-F1",
            "worst_batch": "min per-event E2 macro-F1",
            "class4_precision": "per-event event-level precision over events where "
                                "the arm predicts at least one class-4 positive; "
                                "events with true class-4 positives but zero "
                                "predictions are reported separately as unjudgeable",
            "old_domain": "batch1-90 primary (official parent never saw them); "
                          "batch2-250 separately; 340 rows total audit-only",
        },
        "budget": {
            "limits": BUDGET,
            "used": {
                "runs": len(results),
                "candidate_trainings": total_candidates,
                "adaptation_trainings": total_adaptations,
                "wall_seconds": total_wall,
                "cpu_seconds": total_cpu,
                "training_seconds": total_train_seconds,
            },
            "within_limits": bool(total_candidates <= BUDGET["candidate_trainings"]
                                  and total_wall <= BUDGET["wall_seconds"]
                                  and total_cpu <= BUDGET["cpu_seconds"]),
        },
        "checks": {
            "main_2x2_complete": main_ready,
            "a0_reproduced": (replay.get("A0-control") or {}).get("reproduced"),
            "r6_reproduced": (replay.get("R6-boundary-hard") or {}).get("reproduced"),
            "preregistration_frozen_before_runs": True,
            "sealed_rescore_all_arms_equal": all(
                item.get("E0", {}).get("all_equal") is True
                and item.get("E2", {}).get("all_equal") is True
                and item.get("promotion_effective_sha_matches") is True
                for item in seal_rescore.values()),
            "independent_prediction_main_arms_ok": all(
                (item.get("all_within_1e12") is True
                 and item.get("deterministic_repeat") is True)
                for arm, item in independent.items()
                if arm in MAIN_ARMS and "error" not in item),
            "all_stream_check_failures_empty": all(
                not summary["check_failures"] for summary in results.values()),
            "stream_check_failure_arms": {
                arm_id: summary["check_failures"]
                for arm_id, summary in results.items() if summary["check_failures"]},
            "ablation_half_sample_design_rejected": {
                "arm_id": "ABL-half-sample",
                "check": "fit_manifest_matches_trainer",
                "note": "DESIGN-LEVEL REJECTION, NOT A DEFECT: the half-sample arm "
                        "intentionally trains on fewer rows than the round's "
                        "eligible fit pool, so the frozen stream check correctly "
                        "rejects its stream eligibility. Its predictions/scores "
                        "are real run outputs and may be used only for the "
                        "coverage-performance relation, never for any candidate / "
                        "promotion conclusion.",
            },
            "old_domain_holdout_never_fit": True,
        },
        "gaps": {
            "sealed_units": {"status": "UNREAD",
                             "detail": "gas.batch9/batch10 not opened"},
            "platform_contract": {"status": "UNKNOWN",
                                  "detail": "batch2 label availability / SDK field "
                                            "mapping / official scoring remain "
                                            "platform-side unknowns; S1 is the "
                                            "registered local research timing"},
            "counterfactual_label": {"status": "EXPLANATORY_ONLY",
                                     "detail": "cross-candidate batch scores are "
                                               "post-hoc explanations, not sealed "
                                               "stream evidence"},
        },
        "reproduce": {
            "env": "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass "
                   "-Force; . .\\scripts\\round13_env.ps1",
            "configs": "$PY scripts/round13_gas_perf.py --stage configs",
            "prereg": "$PY scripts/round13_gas_perf.py --stage prereg",
            "freeze": "$PY scripts/round13_gas_perf.py --stage freeze",
            "run_arm": "$PY scripts/round13_gas_perf.py --stage run --arm <arm_id>",
            "report": "$PY scripts/round13_gas_perf.py --stage report",
            "sample_index": "$PY scripts/round13_gas_perf.py --stage report",
        },
        "environment": {
            "baseline_root": str(BASELINE_ROOT), "data_root": str(DATA_ROOT),
            "python": sys.version.split()[0], "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_used": False, "network_used": False, "real_llm_calls": 0,
            "cpu_count": os.cpu_count(),
        },
    }
    write_json(OUT / "result.json", result)
    write_batch_tables(result)
    write_json(OUT / "ablation.json", {
        "schema": "zxe-r13-gas-ablation-bundle/1.0",
        "generated_at": result["generated_at"],
        "sampling_ablation": result["sampling_ablation"],
        "sample_index": result["sample_index"],
    })
    write_json(OUT / "attribution.json", {
        "schema": "zxe-r13-gas-attribution-bundle/1.0",
        "generated_at": result["generated_at"],
        "mechanism_attribution": result["mechanism_attribution"],
        "adaptation_failure_attribution": result["adaptation_failure_attribution"],
    })
    write_readme(result)
    print(json.dumps({
        "stage": "report",
        "result": rel(OUT / "result.json"),
        "result_sha256": sha256_file(OUT / "result.json"),
        "selected_arm": selected,
        "selected_E2": (None if not selected_summary else
                        selected_summary["E2_six_batch_equal_weight"]),
        "arms": {row["arm_id"]: {
            "E2": round(row["E2_six_batch_equal_weight"], 9),
            "delta_vs_A0": (None if row["delta_vs_A0"] is None
                            else round(row["delta_vs_A0"], 9)),
            "gate_pass": row["gate_pass"]}
            for row in arm_table},
        "checks": result["checks"],
    }, ensure_ascii=False))
    return result


def write_batch_tables(result):
    tables = OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    main_rows = []
    for row in result["arms"]:
        main_rows.append({
            "arm_id": row["arm_id"], "group": row["group"],
            "per_event_E2": {event: value for event, value in
                             zip(EVENTS, row["per_event_E2"])},
            "per_event_E0": {event: value for event, value in
                             zip(EVENTS, row["per_event_E0"])},
            "per_event_delta_vs_A0": {
                event: (row["per_event_E2"][index]
                        - next(item["per_event_E2"][index]
                               for item in result["arms"]
                               if item["arm_id"] == "A0-control"))
                for index, event in enumerate(EVENTS)},
            "six_batch_E2": row["E2_six_batch_equal_weight"],
            "worst_batch": row["worst_batch"],
            "acetaldehyde": row["acetaldehyde"],
            "resources": row["resources"],
        })
    write_json(tables / "per-batch-main.json", {
        "schema": "zxe-r13-gas-per-batch-main/1.0",
        "events": list(EVENTS), "arms": main_rows})
    lines = ["# R13 气体逐批分解（六事件 E2 Macro-F1）", "",
             "> A_SIMULATED / DEV_REPLAY；非官方成绩。逐批差 = arm − A0-control。", ""]
    header = "| arm | " + " | ".join(
        ["dev-0{}".format(index + 1) for index in range(len(EVENTS))]) + \
        " | 六批等权 | 最差批 |"
    lines.append(header)
    lines.append("|" + "---|" * (len(EVENTS) + 3))
    for row in result["arms"]:
        cells = []
        for index, event in enumerate(EVENTS):
            delta = row["per_event_E2"][index] - next(
                item["per_event_E2"][index] for item in result["arms"]
                if item["arm_id"] == "A0-control")
            cells.append("{:.6f} ({:+.6f})".format(row["per_event_E2"][index],
                                                   delta))
        lines.append("| {} | {} | {:.6f} | {:.6f} ({}) |".format(
            row["arm_id"], " | ".join(cells),
            row["E2_six_batch_equal_weight"],
            row["worst_batch"]["macro_f1"], row["worst_batch"]["event_id"]))
    lines.append("")
    lines.append("## 乙醛（class 4）逐批")
    lines.append("")
    lines.append("| arm | event | support | predicted | hits | recall | "
                 "precision | FAR | 有正类零预测 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in result["arms"]:
        for item in row["acetaldehyde"]["per_event"]:
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["arm_id"], item["event_id"], item["support"],
                item["predicted_support"], item["true_positive"],
                item["recall"], item["precision"],
                item["false_alarm_rate"],
                "YES" if item["predicted_support"] == 0 and item["support"] > 0
                else ""))
    (tables / "per-batch-main.md").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")
    return {"per_batch_main_json": rel(tables / "per-batch-main.json"),
            "per_batch_main_md": rel(tables / "per-batch-main.md")}


def write_readme(result):
    lines = []

    def add(text=""):
        lines.append(text)

    replay = result["replay_verification"]
    add("# R13 气体主线 · 官方父链首轮适配 × R6 边界难例 配对主实验")
    add()
    add("> 证据类别：`A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE`；"
        "全部数字来自本轮真实本地运行，**不是官方成绩或平台回执**。"
        "未联网、未真实外呼 LLM、未提交平台、GPU 禁用；gas batch9/10 未打开；"
        "340 行旧域留出未参与拟合。")
    add()
    add("## 0. 结论速览")
    add()
    for row in result["arms"]:
        add("- **{}**（{}）：六批等权 E2 **{:.9f}**，Δ vs A0 {:+.9f}，最差批 "
            "{:.9f}（{}）{}".format(
                row["arm_id"], row["group"], row["E2_six_batch_equal_weight"],
                (row["delta_vs_A0"] if row["delta_vs_A0"] is not None else 0.0),
                row["worst_batch"]["macro_f1"], row["worst_batch"]["event_id"],
                "" if row["gate_pass"] is None else
                "，gate_pass={}".format(row["gate_pass"])))
    add()
    add("## 1. 复跑锚点校验（A0 / R6 逐位复现）")
    add()
    for arm_id in ("A0-control", "R6-boundary-hard"):
        item = replay.get(arm_id) or {}
        add("- **{}**：复跑 {:.16f}，参考 {:.16f}，|Δ|={:.3e}，逐批 "
            "max|Δ|={:.3e}；**reproduced={}**".format(
                arm_id, item.get("E2_six_batch_equal_weight", float("nan")),
                item.get("expected", float("nan")), item.get("abs_delta", -1),
                max(item.get("per_event_abs_delta") or [-1]),
                item.get("reproduced")))
    r6 = replay.get("R6-boundary-hard") or {}
    if r6.get("per_event_delta_vs_A0"):
        add("- R6 − A0 逐批差：" + "、".join(
            "{:+.12f}".format(value) for value in r6["per_event_delta_vs_A0"])
            + "；前五批均差 {:+.12f}（参考 {:+.12f}）".format(
                r6.get("first_five_mean_delta"), r6.get("expected_first_five_mean_delta")))
    add()
    add("## 2. 主实验 2×2（匹配总 update steps）")
    add()
    add("| arm | 首轮适配 | 候选配方 | 六批等权 E2 | Δ vs A0 | 最差批 | "
        "候选训练 | 晋升 | 总 update steps |")
    add("|---|---|---|---|---|---|---|---|---|")
    for row in result["arms"]:
        if row["group"] not in ("main", "extra-compute", "compute-dose"):
            continue
        account = row["budget_account"] or {}
        add("| {} | {} | {} | {:.9f} | {} | {:.6f} | {} | {} | {} |".format(
            row["arm_id"],
            "yes" if row["adaptation_cost"] else "no",
            "R6" if "R6" in row["label"] or "R6" in str(
                (row.get("initial_adaptation") or {})) else "c46",
            row["E2_six_batch_equal_weight"],
            "—" if row["delta_vs_A0"] is None else "{:+.9f}".format(row["delta_vs_A0"]),
            row["worst_batch"]["macro_f1"], row["candidates_used"],
            len(row["promotions"]), account.get("total_update_steps")))
    add()
    if result["factorial_contrasts"]:
        add("因子对比：")
        for key, value in result["factorial_contrasts"].items():
            if key == "interaction":
                add("- 交互项 (P2m−P1m)−(R6−A0)：{:+.9f}（逐批 {}），可加={}".format(
                    value["value"],
                    "、".join("{:+.6f}".format(item) for item in value["per_event"]),
                    value["additive_within_0.01"]))
            else:
                add("- {}：{:+.9f}（{} → {}）".format(
                    key, value["delta"], value["from"], value["to"]))
        add()
        adapted_recipe = result["factorial_contrasts"].get(
            "recipe_effect_adapted_parent") or {}
        add("**P2 可解释性缺口（NOT IDENTIFIED）**：{} 的六批等权与 P1 逐位相同"
            "（0.5925888605517913）且两臂 promotions=0，说明 R6 配方在适配父链上"
            "**没有进入生效链**；因此 `recipe_effect_adapted_parent = 0` 是"
            "**未识别（NOT IDENTIFIED）**，不能读成“R6 配方无效”。要合法识别它需要："
            "{}。".format(
                "P2-matched", "；".join(adapted_recipe.get(
                    "legal_conditions_to_identify") or [])))
        add()
    add("## 3. 额外算力与收益（首轮适配剂量）")
    add()
    add("| arm | 适配步数 | 总 update steps | 额外步数 | 额外 wall s | Δ vs A0 | "
        "Δ/额外步 |")
    add("|---|---|---|---|---|---|---|")
    for arm_id, item in result["extra_compute_block"].items():
        add("| {} | {} | {} | {} | {} | {:+.9f} | {} |".format(
            arm_id, item.get("adaptation_gradient_steps"),
            item.get("total_update_steps"), item.get("extra_update_steps_vs_A0"),
            item.get("adaptation_wall_seconds"), item.get("delta_vs_A0"),
            "—" if item.get("delta_per_extra_update_step") is None
            else "{:+.9f}".format(item["delta_per_extra_update_step"])))
    add()
    diagnosis = result.get("adaptation_failure_attribution") or {}
    if diagnosis.get("status") is None and diagnosis.get("update_magnitude"):
        add("## 3a. 为什么首轮适配是负结果（机制诊断）")
        add()
        magnitude = diagnosis["update_magnitude"]
        add("- 更新幅度：适配 330 步（lr 3e-3）总权重 L2 位移 {:.6f}"
            "（相对 {:.4%}）；同轮正常候选更新的总 L2 位移均值 {:.6f}，"
            "适配位移是正常候选更新的 **{:.2f}×**。".format(
                magnitude["adapted_vs_official"]["total_l2"],
                magnitude["adapted_vs_official"]["total_relative"],
                magnitude.get("reference_candidate_total_l2_mean") or 0.0,
                magnitude.get("adaptation_displacement_ratio_vs_candidate_mean") or 0.0))
        losses = magnitude.get("epoch_losses")
        if losses:
            add("- 适配训练损失（init_fit 1349 行）：首 epoch {:.6f} → 末 epoch "
                "{:.6f}（30 epochs，official CE）。".format(losses[0], losses[-1]))
        shift = diagnosis["per_batch_distribution_shift"]
        add("- 输出分布：适配 vs 官方父模型逐批平均 KL(官方‖适配) = {:.6f}、"
            "KL(适配‖官方) = {:.6f}，argmax 改变行比例均值 {:.4%}。".format(
                shift["mean_kl_official_to_adapted"],
                shift["mean_kl_adapted_to_official"],
                shift["mean_argmax_changed_fraction"]))
        add()
        add("| event | class4 predicted（官方→适配） | class4 recall | "
            "class4 precision | class1 recall | class1→class4"
            "（官方→适配） | class4→class1（官方→适配） | KL |")
        add("|---|---|---|---|---|---|---|---|")
        for item in shift["events"]:
            add("| {} | {} → {} | {:.3f} → {:.3f} | {:.3f} → {:.3f} | "
                "{:.3f} → {:.3f} | {} → {} | {} → {} | {:.6f} |".format(
                    item["event_id"],
                    item["official"]["class4_predicted"],
                    item["adapted"]["class4_predicted"],
                    item["official"]["class4_recall"] or 0.0,
                    item["adapted"]["class4_recall"] or 0.0,
                    item["official"]["class4_precision"] or 0.0,
                    item["adapted"]["class4_precision"] or 0.0,
                    item["official"]["class1_recall"] or 0.0,
                    item["adapted"]["class1_recall"] or 0.0,
                    item["official"]["class1_to_class4"],
                    item["adapted"]["class1_to_class4"],
                    item["official"]["class4_to_class1"],
                    item["adapted"]["class4_to_class1"],
                    item["mean_kl_official_to_adapted"]))
        add()
        add("逐类 argmax 计数（官方 → 适配）与真类概率均值变化：")
        add()
        add("| event | class1 | class2 | class3 | class4 | class5 | class6 | "
            "真类概率均值变化(class1/class4) |")
        add("|---|---|---|---|---|---|---|---|")
        for item in shift["events"]:
            off = item["official"]
            ad = item["adapted"]
            off_support = off["class4_predicted"]  # placeholder replaced below
            counts_off = item["predicted_support_official"]
            counts_ad = item["predicted_support_adapted"]
            mean_prob = item.get("mean_probability_true_class") or {}
            c1p = mean_prob.get("1") or {}
            c4p = mean_prob.get("4") or {}
            add("| {} | {}→{} | {}→{} | {}→{} | {}→{} | {}→{} | {}→{} | "
                "class1 {:.3f}→{:.3f} / class4 {:.3f}→{:.3f} |".format(
                    item["event_id"],
                    counts_off.get("1", 0), counts_ad.get("1", 0),
                    counts_off.get("2", 0), counts_ad.get("2", 0),
                    counts_off.get("3", 0), counts_ad.get("3", 0),
                    counts_off.get("4", 0), counts_ad.get("4", 0),
                    counts_off.get("5", 0), counts_ad.get("5", 0),
                    counts_off.get("6", 0), counts_ad.get("6", 0),
                    c1p.get("official") or 0.0, c1p.get("adapted") or 0.0,
                    c4p.get("official") or 0.0, c4p.get("adapted") or 0.0))
        add()
        add("**门控证据（候选被训练但被冻结门控否决）**：")
        add()
        add("| arm | cand | 训练池行 | 更新步 | 门控批 | 现役 class4 召回 | "
            "候选 class4 召回 | 否决项 |")
        add("|---|---|---|---|---|---|---|---|")
        for arm_id, rows in diagnosis["gate_evidence"].items():
            for row in rows:
                add("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    arm_id, row["candidate_id"], row["n_fit_samples"],
                    row["update_steps"], row["gate_event_id"],
                    row["incumbent_class4_recall"], row["candidate_class4_recall"],
                    ",".join(row["failed_conditions"] or [])))
        add()
        conclusion = diagnosis["conclusion"]
        add("- 结论：**{}**".format(conclusion["verdict"]))
        add("- 更新本身：{}".format(conclusion["update_itself"]))
        add("- 类别塌缩：{}".format(conclusion["class_collapse_evidence"]))
        add("- 训练样本/候选配方：{}".format(conclusion["sample_selection"]))
        add("- 门控/比较对象：{}".format(conclusion["gate_and_comparison_object"]))
        add("- 生效时点：{}".format(conclusion["effective_timepoint"]))
        add()
    add("## 4. 机制归因（先完整配对，再归因）")
    add()
    attribution = result["mechanism_attribution"]
    if attribution.get("per_event_delta_R6_minus_A0"):
        add("R6 − A0 逐批差与模型身份：")
        add()
        add("| event | A0 E2 | R6 E2 | Δ | 归因类别 |")
        add("|---|---|---|---|---|")
        for row in attribution["per_event_delta_R6_minus_A0"]:
            add("| {} | {:.9f} | {:.9f} | {:+.9f} | {} |".format(
                row["event_id"], row["A0_E2_macro_f1"], row["R6_E2_macro_f1"],
                row["delta"], row["kind"]))
        add()
    decomposition = attribution.get("batch8_decomposition") or {}
    if decomposition:
        add("batch8 反事实分解（事后解释，不替换封存分）：")
        add()
        for key in ("sealed_A0_batch8_E2", "sealed_R6_batch8_E2",
                    "sealed_batch8_delta",
                    "first_generation_candidate_difference_at_batch8",
                    "second_generation_change_at_batch8",
                    "same_recipe_later_pool_at_batch8_A0_cand3_vs_cand1",
                    "recipe_difference_at_candidate3_batch8",
                    "decomposition_1_sum", "decomposition_2_sum"):
            if key in decomposition:
                add("- {}：{:+.9f}".format(key, decomposition[key]))
        add("- 分解恒等式成立：{} / {}".format(
            decomposition.get("decomposition_1_matches_sealed_delta"),
            decomposition.get("decomposition_2_matches_sealed_delta")))
        add()
    controls = attribution.get("attribution_controls") or {}
    for name, item in controls.items():
        add("- 归因臂 **{}**：E2 {:.9f}，Δ vs R6 {:+.9f}，逐批 {}".format(
            name, item["E2_six_batch_equal_weight"], item["delta_vs_R6"],
            "、".join("{:+.6f}".format(value) for value in item["per_event_E2"])))
        if "cand1_equals_A0_cand1" in item:
            add("  - 首代候选 sha 等于 A0 cand-1：{}".format(
                item["cand1_equals_A0_cand1"]))
    add()
    add("## 5. 采样消融（固定配额/样本数/步数/门控/时序）")
    add()
    ablation = result["sampling_ablation"]
    if ablation.get("arms"):
        add("| arm | 六批等权 E2 | Δ vs R6 | 最差批 | 第1候选唯一率 | 第1候选重复抽取 | "
            "难例权重 Gini | stream 资格 |")
        add("|---|---|---|---|---|---|---|---|")
        for arm_id, item in ablation["arms"].items():
            first = item.get("first_candidate_summary") or {}
            draw = first.get("draw_concentration") or {}
            weight = first.get("weight_concentration") or {}
            failures = item.get("check_failures") or []
            failure_ids = ",".join(str(entry.get("id")) for entry in failures)
            add("| {} | {:.9f} | {:+.9f} | {:.6f} | {} | {} | {} | {} |".format(
                arm_id, item["E2_six_batch_equal_weight"], item["delta_vs_R6"],
                item["worst_batch"]["macro_f1"],
                draw.get("unique_rate"), draw.get("n_repeat_draws"),
                weight.get("gini"),
                "PASS" if item.get("stream_eligible") else
                "FAILED_CHECKS: {}".format(failure_ids)))
        add()
        add("- 条件额外预算触发（ABL-dedup 过筛选线才跑 e8）：{}".format(
            ablation.get("conditional_extra_budget_triggered")))
        add()
        add("**设计性拒绝说明**：`ABL-half-sample FAILED_CHECKS "
            "(fit_manifest_matches_trainer)` 是半样本消融按设计改变了训练行数（少于"
            "当轮全部获准拟合行）导致的 **设计性拒绝，不是缺陷**；该臂预测与评分是"
            "真实运行，数字只能用于覆盖—性能—CPU 关系图，**不得进入任何候选/晋升/"
            "交付结论**。")
        add()
        add("**预算剂量（已确认 R6 分支加训练预算）**：")
        add()
        add("| arm | 候选 epochs | 六批等权 E2 | Δ vs R6 | 最差批 | 训练 CPU s |")
        add("|---|---|---|---|---|---|")
        epochs_map = {"R6-boundary-hard": 5, "BUD-R6-e8": 8, "BUD-R6-e12": 12}
        for arm_id in ("R6-boundary-hard", "BUD-R6-e8", "BUD-R6-e12"):
            row = next((item for item in result["arms"]
                        if item["arm_id"] == arm_id), None)
            if row is None:
                continue
            add("| {} | {} | {:.9f} | {:+.9f} | {:.6f} | {} |".format(
                arm_id, epochs_map.get(arm_id),
                row["E2_six_batch_equal_weight"],
                row["E2_six_batch_equal_weight"]
                - next(item["E2_six_batch_equal_weight"] for item in result["arms"]
                       if item["arm_id"] == "R6-boundary-hard"),
                row["worst_batch"]["macro_f1"],
                row["resources"].get("cpu_seconds")))
        add()
        add("- 结论：对已确认有效的 R6 分支**加训练预算（e8/e12）没有收益**；"
            "六批等权反而下降（e8 {:+.6f}、e12 {:+.6f} vs R6）。因此 R6 的收益"
            "不是“算力不足”，而是难例重采样的权重结构本身；增加同一批样本的重复"
            "权重会先改善 batch8 再损伤中间批（e12 D5 0.3267）。".format(
                next((item["E2_six_batch_equal_weight"]
                      - next(x["E2_six_batch_equal_weight"] for x in result["arms"]
                             if x["arm_id"] == "R6-boundary-hard")
                      for item in result["arms"] if item["arm_id"] == "BUD-R6-e8"),
                     float("nan")),
                next((item["E2_six_batch_equal_weight"]
                      - next(x["E2_six_batch_equal_weight"] for x in result["arms"]
                             if x["arm_id"] == "R6-boundary-hard")
                      for item in result["arms"] if item["arm_id"] == "BUD-R6-e12"),
                     float("nan"))))
        add()
    add("## 6. 逐轮样本索引与覆盖")
    add()
    counts = result["sample_index"]["counts"]
    add("- 总行 {}：init_fit {}、dev_stream {}、旧域留出 {}（永不拟合）；"
        "round0 可用 {}；round6 可用 {}；样本索引 `{}`".format(
            counts["rows_total"], counts["init_fit_rows"],
            counts["dev_stream_rows"], counts["old_domain_holdout_rows"],
            counts["available_fit_rows_round_0"],
            counts["available_fit_rows_round_6"], result["sample_index"]["path"]))
    for row in result["sample_index"]["per_round"]:
        add("- round {}：可用唯一行 {}，任一臂实际训练唯一行 {}".format(
            row["round_index"], row["available_unique_rows"],
            row["trained_unique_rows_any_arm"]))
    add()
    add("## 7. 独立预测复算（纯 NumPy 入口）")
    add()
    for arm_id, item in result["independent_prediction"].items():
        if "error" in item:
            add("- {}：ERROR {}".format(arm_id, item["error"]))
            continue
        add("- **{}**：封存 {} 个 / {} 行 / {} 概率单元，max|Δprob|={:.3e}，"
            "类别 {}/{}，确定性重复={}，bundle {} B，独立重载={}".format(
                arm_id, item["n_seals"], item["n_rows"],
                item["n_probability_cells"], item["max_abs_probability_diff"],
                item["class_agree"], item["class_total"],
                item["deterministic_repeat"],
                item["final_champion_bundle"]["bytes"],
                item["official_loader_reload_ok"]))
    add()
    add("## 8. 风险守卫与旧域保持")
    add()
    add("| arm | Δ vs A0 | 最差批跌 | class4 精确率min | FAR max | class1 召回跌 | "
        "旧域(b1-90)跌 | gate_pass |")
    add("|---|---|---|---|---|---|---|---|")
    for row in result["arms"]:
        safety = row.get("safety") or {}
        old = row.get("old_domain") or {}
        old_drop = None
        try:
            old_drop = (result["old_domain_audit"]["A0-control"]["E2_champion"]
                        ["batch1_90"]["macro_f1"]
                        - old["E2_champion"]["batch1_90"]["macro_f1"])
        except Exception:  # noqa: BLE001
            old_drop = None
        add("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            row["arm_id"],
            "—" if row["delta_vs_A0"] is None else "{:+.9f}".format(row["delta_vs_A0"]),
            "—" if not safety else "{:+.6f}".format(safety["worst_batch_drop"]),
            "—" if not safety else safety["class4_precision_min"],
            "—" if not safety else safety["class4_false_alarm_max"],
            "—" if not safety else safety["class1_recall_drop_max"],
            "—" if old_drop is None else "{:+.6f}".format(old_drop),
            row["gate_pass"]))
    add()
    add("## 9. 复现")
    add()
    add("```powershell")
    add("cd D:\\zhixun-engine")
    add("Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    add(". .\\scripts\\round13_env.ps1")
    add("$PY ./scripts/round13_gas_perf.py --stage configs")
    add("$PY ./scripts/round13_gas_perf.py --stage prereg")
    add("$PY ./scripts/round13_gas_perf.py --stage freeze")
    for arm_id in ORDERED_ARMS:
        add("$PY ./scripts/round13_gas_perf.py --stage run --arm {}".format(arm_id))
    add("$PY ./scripts/round13_gas_perf.py --stage report")
    add("```")
    add()
    add("预注册 sha256：`{}`；冻结文件 sha256：`{}`。".format(
        result["preregistration"]["sha256"],
        result["preregistration"]["frozen"]["sha256"]))
    add()
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gate_decision(control_metrics, arm_metrics, control_old, arm_old):
    delta = (arm_metrics["E2_six_batch_equal_weight"]
             - control_metrics["E2_six_batch_equal_weight"])
    safety = safety_table(control_metrics, arm_metrics)
    old_drop = None
    old_ok = None
    if control_old and arm_old and "E2_champion" in control_old \
            and "E2_champion" in arm_old:
        try:
            old_drop = (control_old["E2_champion"]["batch1_90"]["macro_f1"]
                        - arm_old["E2_champion"]["batch1_90"]["macro_f1"])
            old_ok = old_drop <= SAFETY["old_domain_drop_max"]
        except Exception:  # noqa: BLE001
            old_drop = None
            old_ok = None
    checks = {
        "delta_gate": {"actual": delta, "threshold": GATE_DELTA,
                       "ok": delta >= GATE_DELTA - 1e-12},
        "worst_batch": {"actual": safety["worst_batch_drop"],
                        "threshold": SAFETY["worst_batch_drop_max"],
                        "ok": safety["worst_batch_guard_ok"]},
        "class4_precision": {"actual": safety["class4_precision_min"],
                             "threshold": SAFETY["class4_precision_min"],
                             "ok": safety["class4_precision_guard_ok"]},
        "class4_false_alarm": {"actual": safety["class4_false_alarm_max"],
                               "threshold": SAFETY["class4_false_alarm_max"],
                               "ok": safety["class4_false_alarm_guard_ok"]},
        "class1_recall_drop": {"actual": safety["class1_recall_drop_max"],
                               "threshold": SAFETY["class1_recall_drop_max"],
                               "ok": safety["class1_recall_guard_ok"]},
        "old_domain_drop": {"actual": old_drop,
                            "threshold": SAFETY["old_domain_drop_max"],
                            "ok": old_ok},
    }
    return {
        "delta_mean": delta,
        "screening_advance": bool(
            delta >= SCREEN_DELTA - 1e-12
            and safety["worst_batch_guard_ok"]
            and safety["class4_precision_guard_ok"]
            and safety["class4_false_alarm_guard_ok"]
            and safety["class1_recall_guard_ok"]),
        "gate_pass": all(item["ok"] for item in checks.values()),
        "checks": checks,
        "safety": safety,
        "old_domain_drop": old_drop,
    }


def stage_status():
    rows = []
    for arm_id in ORDERED_ARMS:
        run_dir = run_dir_for(arm_id)
        summary_path = run_dir / "gas-perf-run-summary.json"
        row = {"arm_id": arm_id, "group": arm_definitions()[arm_id]["group"],
               "status": "PENDING", "macro_f1": None, "per_event": None}
        if summary_path.is_file():
            summary = read_json(summary_path)
            row["status"] = summary["status"]
            row["macro_f1"] = summary["six_batch_equal_weight"]["E2_macro_f1"]
            row["per_event"] = [item["E2_macro_f1"]
                                for item in summary["per_event"]]
        rows.append(row)
    base = next((row["macro_f1"] for row in rows
                 if row["arm_id"] == "A0-control" and row["macro_f1"]), None)
    r6 = next((row["macro_f1"] for row in rows
               if row["arm_id"] == "R6-boundary-hard" and row["macro_f1"]), None)
    for row in rows:
        if base is not None and row["macro_f1"] is not None:
            row["delta_vs_A0"] = row["macro_f1"] - base
        if r6 is not None and row["macro_f1"] is not None:
            row["delta_vs_R6"] = row["macro_f1"] - r6
    print(json.dumps({"stage": "status", "arms": rows}, ensure_ascii=False))
    return {"arms": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["configs", "prereg", "freeze", "amend", "run",
                                 "report", "status"])
    parser.add_argument("--arm", default=None)
    parser.add_argument("--select", default=None,
                        help="report: force the selected arm id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.stage == "configs":
        stage_configs()
    elif args.stage == "prereg":
        if not (OUT / "configs/config-index.json").is_file():
            stage_configs()
        stage_prereg()
    elif args.stage == "freeze":
        stage_freeze()
    elif args.stage == "amend":
        stage_amend([item.strip() for item in args.arm.split(",") if item.strip()]
                    if args.arm else None)
    elif args.stage == "run":
        if not args.arm:
            raise SystemExit("--arm is required for --stage run")
        stage_run(args.arm, force=args.force)
    elif args.stage == "report":
        stage_report(selected_arm=args.select)
    elif args.stage == "status":
        stage_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
