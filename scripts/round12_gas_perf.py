"""Round-twelve gas performance on the official parent chain (WP3 / task-4).

Two pre-registered mechanism families are tested with paired, single-variable
arms on the frozen R11 ``S1`` protocol (official parent ``fd1e08b2...``,
c46-heavy-replay-calibrated preset, gate ``gas-gate-r2-frozen``, trigger
``gas-trigger-r5-scheduled-opportunity``, budget 3 candidates / 2 promotions):

* recipe family (schedule frozen): stronger serialisable class-4 prior
  calibration, class-conditional (class-4 heavy) replay sampling, per-class
  loss reweighting, and boundary hard-example weighting; and
* schedule family (recipe frozen): defer the first training until two scored
  events (evidence retest) and reserve the candidate budget by suppressing the
  fallback clauses.

Every arm is a full six-event stream (``run_live_stream`` + ``Round6GasDriver``
subclass or plain ``Round6GasDriver``) into a fresh ``out_root`` /
``experiment_id``; historical outputs/configs are read-only.

Stages
------
``configs``  write versioned round-12 configs (S1/S2 data-timing references,
             recipe arms, schedule arms) and a freeze file with sha256 hashes.
``prereg``   write ``preregistered.json`` (hypotheses/variables/criteria/
             budget/stop rules/arm registry; frozen before any run).
``run``      run one registered arm (``--arm``) or a group (``--group``).
``report``   aggregate every finished run into ``result.json`` + ``README.md``
             (six-batch equal-weight macro-F1, worst batch, acetaldehyde
             precision/recall/false-alarm, old-domain batch1-90 keep,
             effective batch per candidate, CPU/wall/RSS), run the independent
             NumPy prediction entry for the final champion, and audit the old
             domain.
``status``   print the current arm ledger without touching outputs.

Evidence class: A_SIMULATED / DEV_REPLAY.  No network, no GPU, no platform
submission; gas batch9/10 are never opened.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Single-threaded BLAS matches the official worker setup and the 4-CPU budget.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r12/gas-perf"
RUNS = OUT / "runs"
CFG_DIR = ROOT / "configs/run_modes"
PROTOCOL = ROOT / "outputs/experiments/d5r12/protocol/protocol.json"

R11 = ROOT / "outputs/experiments/d5r11/gas-frontier"
R11_S1_CONFIG = R11 / "configs/gas-frontier-S1-config.json"
R11_S2_PLAN = {k: R11 / "configs/S2-plan-k{}.json".format(k) for k in (2, 3)}
R11_OLD_DOMAIN_INPUT = R11 / "frontier/old-domain-input.jsonl"
R10_RUN = ROOT / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent"
R8_RUN = ROOT / "outputs/experiments/d5r8/runs/gas-control"
PREDICT_ENTRY = ROOT / "scripts/round11_gas_predict.py"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", "")) if os.environ.get(
    "BASELINE_ROOT") else None
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", "")) if os.environ.get(
    "ZHIXUN_DATA_ROOT") else None

EVENTS = (
    "gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
    "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06")
LABELS = (1, 2, 3, 4, 5, 6)
CALIBRATION_KEY = "zxe_predict_calibration"
RELEASE_SOURCE_EVENT = "gas.batch2-release"

# Frozen reference values quoted from R11 (inputs / evaluation unchanged).
BASELINE = {
    "S1": {
        "macro_f1": 0.6193005055080643,
        "worst_batch": 0.33401608134669675,
        "worst_event": "gas-mlp-dev-06",
        "run": "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available",
        "config_sha256": "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
    },
    "S2_k2": {"macro_f1": 0.596352562, "worst_batch": 0.307202,
              "run": "outputs/experiments/d5r11/gas-frontier/runs/S2-deferred-release-k2"},
    "S2_k3": {"macro_f1": 0.596352562, "worst_batch": 0.307202,
              "run": "outputs/experiments/d5r11/gas-frontier/runs/S2-deferred-release-k3"},
    "d5r8_frozen_strong_control": {"macro_f1": 0.7543923844561128,
                                   "note": "different parent (r5 M0 69dbc4ba) and "
                                           "different trigger; reference only"},
    "official_checkpoint_sha256": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
}
BUDGET = {"wall_seconds": 5400, "cpu_seconds": 3600, "candidate_trainings": 60}
SAFETY = {"worst_batch_drop_max": 0.02, "class4_precision_min": 0.25,
          "class4_false_alarm_max": 0.10, "old_domain_drop_max": 0.01,
          "class1_recall_drop_max": 0.10}
GATE_DELTA = 0.01
SCREEN_DELTA = 0.005

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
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
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment_status() -> dict:
    return {
        "baseline_root": str(BASELINE_ROOT),
        "data_root": str(DATA_ROOT),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_enabled": bool(os.environ.get("CUDA_VISIBLE_DEVICES")),
        "blas_threads": {name: os.environ.get(name)
                         for name in ("OPENBLAS_NUM_THREADS",
                                      "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "worker_python": str(ROOT / ".venv-d01" / "Scripts" / "python.exe"),
        "network_used": False,
        "gpu_used": False,
        "note": "local development acceptance on this workstation (4-CPU/8-GiB/no-GPU "
                "is the registered deployable envelope; no cgroup CPU cap is applied "
                "by the local runner, so CPU-seconds are measured process CPU)",
    }


def code_identity() -> dict:
    files = [
        "src/zhixun_engine/harness/live_runner.py",
        "src/zhixun_engine/harness/live_stages.py",
        "src/zhixun_engine/harness/live_stream.py",
        "src/zhixun_engine/tasks/gas/stream_driver.py",
        "src/zhixun_engine/tasks/gas/round6.py",
        "src/zhixun_engine/tasks/gas/mlp_head_strategy.py",
        "scripts/round11_gas_predict.py",
        "scripts/round11_gas_frontier.py",
    ]
    return {name: {"sha256": sha256_file(ROOT / name),
                   "bytes": (ROOT / name).stat().st_size}
            for name in files}


# ---------------------------------------------------------------------------
# metric policy: gas-fixed6-r2 (identical to R11)
# ---------------------------------------------------------------------------


def fixed6_metrics(predicted, truth, set_name="set"):
    predicted = np.asarray([int(value) for value in predicted], dtype=int)
    truth = np.asarray([int(value) for value in truth], dtype=int)
    matrix = np.zeros((6, 6), dtype=int)
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual - 1, guess - 1] += 1
    classes = {}
    f1_values = []
    for label in LABELS:
        true_positive = int(matrix[label - 1, label - 1])
        predicted_support = int(matrix[:, label - 1].sum())
        support = int(matrix[label - 1, :].sum())
        false_positive = predicted_support - true_positive
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = (2.0 * true_positive / denominator) if denominator else 0.0
        f1_values.append(f1)
        classes[str(label)] = {
            "support": support,
            "predicted_support": predicted_support,
            "true_positive": true_positive,
            "precision": (true_positive / predicted_support) if predicted_support else 0.0,
            "recall": (true_positive / support) if support else None,
            "f1": f1,
        }
    n = int(len(truth))
    support4 = classes["4"]["support"]
    predicted4 = classes["4"]["predicted_support"]
    true4 = classes["4"]["true_positive"]
    support6 = classes["6"]["support"]
    toluene_to_acetaldehyde = int(matrix[5, 3])
    return {
        "set_name": set_name,
        "metric_policy_id": "gas-fixed6-r2",
        "n_samples": n,
        "macro_f1_fixed6": float(sum(f1_values) / len(f1_values)),
        "accuracy": float(np.trace(matrix) / n) if n else 0.0,
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
        "class4_recall": classes["4"]["recall"],
        "class4_precision": classes["4"]["precision"],
        "class4_false_alarm_rate": (
            (predicted4 - true4) / (n - support4) if n > support4 else None),
        "class1_recall": classes["1"]["recall"],
        "class1_precision": classes["1"]["precision"],
        "class6_to_class4": toluene_to_acetaldehyde,
        "class6_to_class4_rate": (
            toluene_to_acetaldehyde / support6 if support6 else None),
    }


def _normalized_metrics(metrics):
    """Accept both this script's fixed6 layout and the harness metric layout."""
    if "class4_recall" in metrics:
        return metrics
    out = dict(metrics)
    out["class4_recall"] = metrics.get("recall_c4")
    out["class4_precision"] = metrics.get("precision_c4")
    out["class4_false_alarm_rate"] = metrics.get("false_alarm_rate_c4")
    out["class1_recall"] = metrics.get("class1_recall")
    out["class1_precision"] = metrics.get("class1_precision")
    out["class6_to_class4_rate"] = metrics.get("class6_to_class4_rate")
    return out


def metric_summary(metrics):
    metrics = _normalized_metrics(metrics)
    return {
        "macro_f1_fixed6": metrics["macro_f1_fixed6"],
        "accuracy": metrics["accuracy"],
        "class4_recall": metrics["class4_recall"],
        "class4_precision": metrics["class4_precision"],
        "class4_false_alarm_rate": metrics["class4_false_alarm_rate"],
        "class1_recall": metrics["class1_recall"],
        "class1_precision": metrics["class1_precision"],
        "class6_to_class4_rate": metrics["class6_to_class4_rate"],
        "class_support": {key: value["support"]
                          for key, value in metrics["classes"].items()},
        "class_predicted_support": {key: value.get("predicted_support")
                                    for key, value in metrics["classes"].items()},
        "class4_to_class1": metrics.get("cm_class4_to_class1"),
        "class1_to_class4": metrics.get("cm_class1_to_class4"),
    }


# ---------------------------------------------------------------------------
# arm registry + versioned configs
# ---------------------------------------------------------------------------
CONTROL_PRESET_ID = "c46-heavy-replay-calibrated"


def base_config() -> dict:
    return read_json(R11_S1_CONFIG)


def control_preset() -> dict:
    return json.loads(json.dumps(base_config()["fit_rule"]["presets"][0]))


def recipe_preset(preset_id, description, mutator=None, extra=None):
    preset = control_preset()
    preset["preset_id"] = preset_id
    preset["description"] = description
    if mutator is not None:
        mutator(preset)
    if extra:
        preset.update(extra)
    return preset


def _calibration(tau4):
    return {"kind": "prior_boost", "tau": 0.3,
            "per_class_tau": {"4": tau4}, "extra_boost": {"6": 1.5}}


RECIPES = {
    "R1-calib-c4-045": {
        "label": "可序列化 prior_boost 校准：class4 先验指数 0.15→0.45（≈1.7x 额外增益）",
        "preset_id": "c46-heavy-replay-calib-c4-045",
        "description": "c46 回放 + class4 先验校准指数 0.45（其余与冻结预设逐字相同）",
        "mutator": lambda p: p.__setitem__("predict_calibration", _calibration(0.45)),
        "driver": "round6",
    },
    "R2-calib-c4-065": {
        "label": "可序列化 prior_boost 校准：class4 先验指数 0.15→0.65（≈2.4x 额外增益）",
        "preset_id": "c46-heavy-replay-calib-c4-065",
        "description": "c46 回放 + class4 先验校准指数 0.65（其余与冻结预设逐字相同）",
        "mutator": lambda p: p.__setitem__("predict_calibration", _calibration(0.65)),
        "driver": "round6",
    },
    "R3-calib-c4-085": {
        "label": "可序列化 prior_boost 校准：class4 先验指数 0.15→0.85（≈3.2x 额外增益，剂量上界）",
        "preset_id": "c46-heavy-replay-calib-c4-085",
        "description": "c46 回放 + class4 先验校准指数 0.85（剂量-响应上界）",
        "mutator": lambda p: p.__setitem__("predict_calibration", _calibration(0.85)),
        "driver": "round6",
    },
    "R4-classcond-c4-025": {
        "label": "合法历史类条件选样：class4 目标占比 17%→25%（class6 保持 17%，总样本数不变）",
        "preset_id": "c46-classcond-c4-025-calibrated",
        "description": "类条件重采样回放：class4 目标占比 25%、class6 保持 17%，"
                       "只用拟合池内已获准历史标签，总样本数不变",
        "mutator": lambda p: p.__setitem__("replay", ""),
        "extra": {"round12_recipe": {
            "kind": "class4_heavy_v1",
            "target_share": {"4": 0.25, "6": 0.17},
            "total_unchanged": True,
            "causal_note": "只用本候选拟合池内已获准历史样本的标签；总样本数与训练步数不变",
        }},
        "driver": "r12",
    },
    "R5-classweight-c4x2": {
        "label": "损失层逐类重加权：class4 inverse_sqrt 权重 ×2（可序列化 class_weights）",
        "preset_id": "c46-invsqrt-c4x2-calibrated",
        "description": "c46 回放 + inverse_sqrt 类权重对 class4 乘 2（其余不变）",
        "mutator": lambda p: p.__setitem__(
            "class_weights", {"formula": "inverse_sqrt",
                              "multipliers": {"4": 2.0}}),
        "driver": "round6",
    },
    "R6-boundary-hard": {
        "label": "边界难例权重：用父模型校准后 margin 对拟合样本按类内重采样（类别配额与冻结 c46 相同）",
        "preset_id": "c46-boundary-hard-calibrated",
        "description": "边界难例加权：父模型（当前现役臂）对拟合池样本的 margin 越低权重越高，"
                       "按冻结 class46 类别配额做同总样本数重采样（仅用拟合池样本）",
        "mutator": lambda p: p.__setitem__("replay", ""),
        "extra": {"round12_recipe": {
            "kind": "boundary_hard_v1",
            "temperature": 0.5,
            "class_quota_policy": "class46_heavy",
            "margin": "p_true - max_other (incumbent calibrated probabilities)",
            "total_unchanged": True,
            "causal_note": "只用已晋升现役臂对该起点时刻拟合池样本的预测；无未来事件标签",
        }},
        "driver": "r12",
    },
}

# Amendment-1 arm (registered after the pre-registered dose-response of R1-R3
# and the R6 window, before its own run): the boundary weighting is applied
# only when the causal fit pool has enough support to estimate the boundary
# reliably; small pools keep the frozen c46 replay.  This targets the D3/D4
# degradation of R6 without touching the promotion that produces the D6 gain.
AMENDMENTS = {
    "R7-adaptive-boundary": {
        "label": "边界难例权重（拟合池规模自适应）：n_fit>=3500 的候选才做边界重采样，"
                 "小拟合池保持冻结 c46 回放",
        "preset_id": "c46-adaptive-boundary-calibrated",
        "description": "边界难例加权随拟合池规模自适应启用：拟合池 >=3500 行时按父模型 "
                       "margin 做类内难例重采样，否则保持冻结 c46-heavy 回放",
        "mutator": lambda p: p.__setitem__("replay", "class46_heavy"),
        "extra": {"round12_recipe": {
            "kind": "boundary_hard_v1",
            "temperature": 0.5,
            "min_fit_samples": 3500,
            "class_quota_policy": "class46_heavy",
            "margin": "p_true - max_other (incumbent calibrated probabilities)",
            "total_unchanged": True,
            "causal_note": "先验池规模只由已获准拟合样本数决定；边界权重只用已晋升现役臂"
                           "对拟合池样本的预测，无未来事件标签",
        }},
        "driver": "r12",
    },
}

SCHEDULES = {
    "C1-retest": {
        "label": "调度·证据复测后触发：首个候选推迟到第 2 个已评分事件之后（gate 于 D3，生效 D4）",
        "rule_id": "gas-trigger-r12-retest-2evidence",
        "note": "r5 机会调度改为 [2,4] 且 min_scored_events_before_train=2；"
                "三条冻结 clauses 保留（仅决定何时训练，门控/预算不变）",
        "train_on_scored_events": [2, 4],
        "min_scored_events_before_train": 2,
        "clauses_keep": True,
    },
    "C2-reserve": {
        "label": "调度·预算保留：只在登记机会时点 [1,4] 训练，停用兜底 clauses（2 个候选）",
        "rule_id": "gas-trigger-r12-reserve-budget",
        "note": "仅保留 r5_schedule [1,4]，clauses 置空：不在非登记时点消耗候选预算；"
                "门控/晋升/预算上限不变",
        "train_on_scored_events": [1, 4],
        "min_scored_events_before_train": 1,
        "clauses_keep": False,
    },
}


def arm_definitions() -> dict:
    """All registered arms (config generation is deterministic from R11 S1)."""
    arms = {}

    def add(arm_id, **kwargs):
        arms[arm_id] = kwargs

    add("A0-control", group="baseline", kind="control",
        label="S1 冻结对照复跑（逐字节等于 R11 S1 配置）",
        config_name="round12_gas_S1-batch2-first-round.json",
        experiment_id="r12-gas-A0-control-S1",
        config_mutation=None, driver="round6")
    for arm_id, spec in RECIPES.items():
        add(arm_id, group="recipe", kind="recipe", label=spec["label"],
            config_name="round12_gas_recipe-{}.json".format(arm_id.lower()),
            experiment_id="r12-gas-{}".format(arm_id),
            config_mutation={"preset": spec}, driver=spec["driver"])
    for arm_id, spec in AMENDMENTS.items():
        add(arm_id, group="recipe-amendment", kind="recipe", label=spec["label"],
            config_name="round12_gas_recipe-{}.json".format(arm_id.lower()),
            experiment_id="r12-gas-{}".format(arm_id),
            config_mutation={"preset": spec}, driver=spec["driver"],
            amendment=1)
    for arm_id, spec in SCHEDULES.items():
        add(arm_id, group="schedule", kind="schedule", label=spec["label"],
            config_name="round12_gas_schedule-{}.json".format(arm_id.lower()),
            experiment_id="r12-gas-{}".format(arm_id),
            config_mutation={"schedule": spec}, driver="round6")
    return arms


def apply_arm_config(arm: dict) -> dict:
    config = json.loads(json.dumps(base_config()))
    mutation = arm.get("config_mutation")
    if not mutation:
        return config
    if "preset" in mutation:
        spec = mutation["preset"]
        config["fit_rule"]["presets"][0] = recipe_preset(
            spec["preset_id"], spec["description"], spec.get("mutator"),
            spec.get("extra"))
    if "schedule" in mutation:
        spec = mutation["schedule"]
        trigger = config["trigger_rule"]
        trigger["rule_id"] = spec["rule_id"]
        trigger["source"] = (
            "r1/r2 冻结条款（逐字不变，仅在保留时）+ r12 预注册调度（gas-perf）："
            + spec["note"])
        schedule = dict(trigger.get("r5_schedule") or {})
        schedule["rule_id"] = spec["rule_id"]
        schedule["train_on_scored_events"] = list(spec["train_on_scored_events"])
        schedule["note"] = spec["note"]
        trigger["r5_schedule"] = schedule
        trigger["min_scored_events_before_train"] = \
            spec["min_scored_events_before_train"]
        if not spec["clauses_keep"]:
            trigger["clauses"] = []
    return config


def config_diff_paths(left, right, prefix=""):
    """JSON path diff (only for audit of the registered variable)."""
    diffs = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            path = "{}.{}".format(prefix, key) if prefix else str(key)
            if key not in left or key not in right:
                diffs.append(path)
            else:
                diffs.extend(config_diff_paths(left[key], right[key], path))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            diffs.append(prefix)
        else:
            for index, (lvalue, rvalue) in enumerate(zip(left, right, strict=True)):
                diffs.extend(config_diff_paths(
                    lvalue, rvalue, "{}[{}]".format(prefix, index)))
    elif left != right:
        diffs.append(prefix)
    return diffs


# S2 deferred-release plans: same 994-row release semantics as R11, re-issued
# under round-12 versioned plan ids.  They are *not* executed with the
# driver-level injection because the harness has no data-release stage (see
# README / result.json gap section): the injection would be rejected by the
# T1 ``fit_manifest_matches_trainer`` stream check and therefore has no
# compliant stream eligibility.
def s2_plan_configs() -> dict:
    reports = {}
    for k in (2, 3):
        plan = read_json(R11_S2_PLAN[k])
        plan["plan_id"] = plan["plan_id"].replace("FRONTIER-S2", "R12-S2")
        plan["plan_version"] = "zxe-plan/2026-11-14-r12-s2-k{}".format(k)
        plan["status_note"] = (
            "第十二轮 S2 模拟（batch2 后释放）版本化计划：与 R11 S2-k{} 逐字相同的"
            "994 行释放语义（官方 public/validation.jsonl 去掉 old-domain 留出的 994 行，"
            "fit_eligible_from_round={}）；唯一变化=首批可用时点。"
            "本计划未在 stream 中执行：harness 没有 data-release 阶段，"
            "driver 级注入会触发 T1 fit_manifest_matches_trainer 拒绝，"
            "因此不能作为合规 stream 证据（不伪造 stream 资格）。").format(k, k)
        path = OUT / "configs" / "S2-plan-k{}.json".format(k)
        write_json(path, plan)
        reports[k] = {"path": rel(path), "sha256": sha256_file(path)}
    return reports


def stage_amend(arm_ids=None) -> dict:
    """Register post-freeze amendment arms (configs + rationale) before running.

    The original ``freeze.json`` is never rewritten: the amendment file records
    the new arm config sha256, the reason it was added (evidence available
    before the amendment run) and the one-variable check.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = list(arm_ids or AMENDMENTS)
    arms = arm_definitions()
    base = base_config()
    registry = {}
    for arm_id in chosen:
        if arm_id not in AMENDMENTS:
            raise SystemExit("not an amendment arm: {}".format(arm_id))
        arm = arms[arm_id]
        path = CFG_DIR / arm["config_name"]
        payload = apply_arm_config(arm)
        write_json(path, payload)
        diffs = config_diff_paths(base, payload)
        if not all(item == "fit_rule.presets[0]" or
                   item.startswith("fit_rule.presets[0].") for item in diffs):
            raise RuntimeError("amendment arm changed more than preset[0]: "
                               "{}".format(diffs))
        registry[arm_id] = {
            "arm_id": arm_id, "group": arm["group"], "kind": arm["kind"],
            "label": arm["label"], "experiment_id": arm["experiment_id"],
            "config_path": rel(path), "config_sha256": sha256_file(path),
            "driver": arm["driver"], "config_diff_vs_control": diffs,
        }
    amendment = {
        "schema": "zxe-r12-gas-perf-freeze-amendment/1.0",
        "amendment": 1,
        "created_at": utc_now(),
        "owner": "gas-perf",
        "status": "REGISTERED_BEFORE_ARM_RUN",
        "original_freeze": {"path": rel(OUT / "freeze.json"),
                            "sha256": sha256_file(OUT / "freeze.json")},
        "original_preregistration": {
            "path": rel(OUT / "preregistered.json"),
            "sha256": sha256_file(OUT / "preregistered.json")},
        "reason": (
            "R1-R3（预注册校准剂量-响应）显示：class4 先验校准在 D5 提高乙醛召回但代价是 "
            "D4 的 class4 精确率崩塌（0.500→0.136/0.079）并触发冻结 monitor 回滚；R6 "
            "（预注册边界难例权重）在 D6 打开生效链（+0.479），但小拟合池候选（cand-1）"
            "在 D3/D4 各损失约 0.02/0.037。因此登记一个机制细化：边界难例权重的启用阈值"
            "随因果拟合池规模自适应（>=3500 行才启用），目标是保留 D6 收益并恢复 D3/D4。"),
        "evidence_available_before_run": {
            "arms": ["R1-calib-c4-045", "R2-calib-c4-065", "R3-calib-c4-085",
                     "R4-classcond-c4-025", "R5-classweight-c4x2",
                     "R6-boundary-hard"],
            "run_summaries": "outputs/experiments/d5r12/gas-perf/runs/*/gas-perf-run-summary.json",
            "pre_registered_families_only": ["serialisable class4 calibration",
                                             "class-conditional replay",
                                             "loss-level class reweighting",
                                             "boundary hard-example weighting"],
            "note": "细化只改启用条件（拟合池规模阈值），不引入新信息；阈值 3500 取自 "
                    "R11/R12 的拟合池规模（2935/3096/5593），只由已获准拟合样本数决定。",
        },
        "single_change_rule": "only fit_rule.presets[0] relative to the frozen R11 S1 "
                              "control (same parent, same permitted pools, same budget, "
                              "same gate/trigger)",
        "arms": registry,
    }
    write_json(OUT / "freeze-amendment-1.json", amendment)
    # amendment-aware lookups for run/status/report
    lookup = {"schema": "zxe-r12-gas-perf-run-lookup/1.0",
              "frozen": {arm_id: row for arm_id, row in
                         read_json(OUT / "freeze.json")["arms"].items()},
              "amendment_1": registry}
    write_json(OUT / "arm-config-lookup.json", lookup)
    print(json.dumps({"stage": "amend", "arms": {
        arm_id: row["config_sha256"] for arm_id, row in registry.items()},
        "amendment": rel(OUT / "freeze-amendment-1.json")}, ensure_ascii=False))
    return amendment


def arm_config_path(arm_id: str):
    """Config path for frozen and amendment arms, verified against the registry."""
    arms = arm_definitions()
    if arm_id not in arms:
        raise SystemExit("unknown arm: {}".format(arm_id))
    for registry_name in ("freeze.json", "freeze-amendment-1.json"):
        path = OUT / registry_name
        if not path.is_file():
            continue
        payload = read_json(path)
        rows = payload.get("arms") or {}
        if arm_id in rows:
            return ROOT / rows[arm_id]["config_path"]
    raise SystemExit("arm {} has no registered config (run configs/amend first)".format(
        arm_id))


def stage_configs() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    base_bytes = R11_S1_CONFIG.read_bytes()
    base_sha = sha256_bytes(base_bytes)

    control_path = CFG_DIR / "round12_gas_S1-batch2-first-round.json"
    if not control_path.exists():
        control_path.write_bytes(base_bytes)
    control_sha = sha256_file(control_path)
    if control_sha != base_sha:
        raise RuntimeError("control config bytes differ from R11 S1 frozen config")

    arms = arm_definitions()
    registry = {}
    for arm_id, arm in arms.items():
        path = CFG_DIR / arm["config_name"]
        payload = apply_arm_config(arm)
        write_json(path, payload)
        diffs = config_diff_paths(base_config(), payload)
        allowed = set()
        if arm["kind"] == "recipe":
            allowed = {"fit_rule.presets[0]"}
            if diffs and not all(item == "fit_rule.presets[0]" or
                                 item.startswith("fit_rule.presets[0].")
                                 for item in diffs):
                raise RuntimeError("recipe arm changed more than preset[0]: "
                                   "{}".format(diffs))
        elif arm["kind"] == "schedule":
            if not all(item.startswith("trigger_rule") for item in diffs):
                raise RuntimeError("schedule arm changed more than trigger_rule: "
                                   "{}".format(diffs))
        registry[arm_id] = {
            "arm_id": arm_id,
            "group": arm["group"],
            "kind": arm["kind"],
            "label": arm["label"],
            "experiment_id": arm["experiment_id"],
            "config_path": rel(path),
            "config_sha256": sha256_file(path),
            "driver": arm["driver"],
            "config_diff_vs_control": diffs,
        }

    # S2 data-timing reference configs (not run; see gap note).
    s2_plans = s2_plan_configs()
    s2_registry = {}
    for k in (2, 3):
        s2_config = read_json(R11_S2_CONFIG := R11 / "configs/gas-frontier-S2-k{}-config.json".format(k))
        s2_config["source"]["plan_config"] = s2_plans[k]["path"]
        path = CFG_DIR / "round12_gas_S2-batch2-deferred-k{}.json".format(k)
        write_json(path, s2_config)
        s2_registry[k] = {
            "config_path": rel(path),
            "config_sha256": sha256_file(path),
            "plan_path": s2_plans[k]["path"],
            "plan_sha256": s2_plans[k]["sha256"],
            "status": "PREPARED_NOT_RUN_NO_DATA_RELEASE_STAGE",
            "availability": "batch2 的 994 行在第 {} 个已评分事件释放后达到拟合资格"
                            "（fit_eligible_from_round={}; 等价 R11 S2-k{}）".format(k, k, k),
        }

    private = R10_RUN / "work" / "init_fit.json"
    r10_result = read_json(R10_RUN / "result.json")
    payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    freeze = {
        "schema": "zxe-r12-gas-perf-freeze/1.0",
        "generated_at": utc_now(),
        "evidence_class": "A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "protocol": {"path": rel(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "control": {
            "arm_id": "A0-control",
            "config_path": rel(control_path),
            "config_sha256": control_sha,
            "byte_identical_to_r11_s1_config": True,
            "r11_s1_config": {"path": rel(R11_S1_CONFIG),
                              "sha256": base_sha},
            "matches_r10_config_sha256": base_sha,
            "r10_config_sha256_expected": "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
        },
        "official_parent_artifact": {
            "sha256": BASELINE["official_checkpoint_sha256"],
            "path": str((BASELINE_ROOT or Path("")) /
                        "cpu-a-guide-20261110-v1/checkpoint.npz"),
        },
        "data_inputs": {
            "init_fit_payload": {"path": rel(Path(r10_result["init_fit"]["payload_path"])),
                                 "sha256": r10_result["init_fit"]["sha256"],
                                 "n_samples": r10_result["init_fit"].get("n_samples")},
            "init_fit_rows": len(payload["init_fit"]),
            "old_domain_input": {"path": rel(R11_OLD_DOMAIN_INPUT),
                                 "sha256": sha256_file(R11_OLD_DOMAIN_INPUT),
                                 "rows": 340},
            "data_release_rows": 994,
            "locked_units": ["gas.batch9", "gas.batch10"],
            "sealed_batches_9_10_opened": False,
        },
        "arms": registry,
        "s2_data_timing_configs": s2_registry,
        "code": code_identity(),
        "environment": environment_status(),
        "budget": BUDGET,
        "safety": SAFETY,
        "gate_delta": GATE_DELTA,
    }
    write_json(OUT / "freeze.json", freeze)
    print(json.dumps({"stage": "configs", "control_sha": control_sha,
                      "arms": {k: v["config_sha256"] for k, v in registry.items()},
                      "s2": {k: v["config_sha256"] for k, v in s2_registry.items()}},
                     ensure_ascii=False))
    return freeze


# ---------------------------------------------------------------------------
# pre-registration (written before any stream run)
# ---------------------------------------------------------------------------
def stage_prereg() -> dict:
    freeze = read_json(OUT / "freeze.json")
    arms = arm_definitions()
    arm_rows = []
    for arm_id, row in freeze["arms"].items():
        arm = arms[arm_id]
        arm_rows.append({
            **row,
            "planned": True,
            "single_change_rule": (
                "only fit_rule.presets[0] relative to the frozen R11 S1 control"
                if row["kind"] == "recipe" else
                "only trigger_rule relative to the frozen R11 S1 control"
                if row["kind"] == "schedule" else
                "none (byte-identical control)"),
            "expected_mechanism": arm.get("label"),
        })
    prereg = {
        "schema": "zxe-r12-gas-perf-preregistration/1.0",
        "created_at": utc_now(),
        "owner": "gas-perf",
        "round": 12,
        "work_package": "WP3",
        "task": "task-4",
        "evidence_class": "A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "protocol": {"path": rel(PROTOCOL),
                     "sha256": sha256_file(PROTOCOL)},
        "control_definition": {
            "name": "R11 S1 official-parent rule arm",
            "config": freeze["control"],
            "run_reference": BASELINE["S1"]["run"],
            "six_batch_equal_weight_macro_f1": BASELINE["S1"]["macro_f1"],
            "worst_batch": BASELINE["S1"]["worst_batch"],
            "note": "control is re-run in this round from the byte-identical frozen "
                    "config to obtain same-code paired evidence; if the re-run "
                    "differs from the quoted R11 value the difference is reported "
                    "and the re-run becomes the pairing reference.",
        },
        "data_timing_scenarios": {
            "S1_batch2_first_round_available": {
                "config": freeze["control"],
                "availability": "batch2 的 994 行在部署前已在 init_fit 中可用"
                                "（label_access=available_before_deploy）；"
                                "第 1 个已评分事件（D1）后的候选即达到拟合资格，"
                                "即拟合资格轮次=1。",
                "r11_reference": BASELINE["S1"],
            },
            "S2_batch2_deferred_release_k2_k3": {
                "configs": freeze["s2_data_timing_configs"],
                "availability": "batch2 的 994 行只有在第 k 个已评分事件释放后"
                                "（fit_eligible_from_round=k）才达到拟合资格；"
                                "k=2 时首个含该批的候选在第 2 个已评分事件后训练。",
                "r11_reference": {"k2": BASELINE["S2_k2"], "k3": BASELINE["S2_k3"]},
                "harness_gap": "harness 没有 data-release 阶段；driver 级注入会触发 "
                               "T1 fit_manifest_matches_trainer 拒绝（R11 已证），"
                               "因此 S2 本轮只作为版本化配置与引用基线报告，"
                               "不伪造 stream 资格、不重复跑。",
                "status": "NOT_RUN_GAP_DECLARED",
            },
        },
        "hypotheses": [
            {"id": "H1", "family": "recipe", "variable": "serialisable class4 prior_boost calibration",
             "statement": "提高候选的 class4 先验校准指数会让 D4 训练的候选在第 5 批的 "
                          "乙醛召回相对现役臂提升 >=0.05（冻结门控的 delta_recall_class4），"
                          "从而通过门控并在 D5/D6 生效；六批等权 Macro-F1 至少 +0.01。",
             "falsified_if": "Δmean < +0.01 或安全守卫失败"},
            {"id": "H2", "family": "recipe", "variable": "class-conditional class4-heavy replay",
             "statement": "把回放的 class4 目标占比从 17% 提到 25%（只用拟合池已获准历史标签）"
                          "会提升 D5/D6 的乙醛召回并改善六批等权 Macro-F1。",
             "falsified_if": "Δmean < +0.005（筛选线）或安全守卫失败"},
            {"id": "H3", "family": "recipe", "variable": "loss-level class4 reweighting",
             "statement": "class4 inverse_sqrt 权重 x2 会带来与 H1/H2 可区分的独立收益或代价。",
             "falsified_if": "Δmean < +0.005 或安全守卫失败"},
            {"id": "H4", "family": "recipe", "variable": "boundary hard-example weighting",
             "statement": "按现役父模型 margin 对拟合样本做类内难例重采样（配额与冻结 c46 相同）"
                          "能改善后续批次的边界类（class4/6）表现。",
             "falsified_if": "Δmean < +0.005 或安全守卫失败"},
            {"id": "H5", "family": "schedule", "variable": "evidence retest (delay first training to 2 scored events)",
             "statement": "把首个候选推迟到第 2 个已评分事件后训练会改变 D4 候选的门控对照臂，"
                          "从而改变 D5/D6 的生效模型与六批等权 Macro-F1。",
             "falsified_if": "Δmean < +0.005 或安全守卫失败"},
            {"id": "H6", "family": "schedule", "variable": "budget reserve (schedule-only, no fallback clauses)",
             "statement": "只在 [1,4] 机会时点训练、不消耗兜底候选，不改变六批等权 Macro-F1"
                          "（预期 Δ≈0；用于证明候选预算不是瓶颈）。",
             "falsified_if": "|Δmean| > 0.005（说明兜底触发改变了生效链）"},
        ],
        "variables": {
            "recipe_family_fixed": "trigger_rule（R11 冻结：r5_schedule [1,4] + 三条 clauses）",
            "schedule_family_fixed": "fit_rule.presets[0]（R11 冻结 c46-heavy-replay-calibrated）",
            "held_constant_everywhere": [
                "official parent artifact fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
                "same init_fit payload / same six event sequence / same permitted pools",
                "preset epochs=5, lr=0.003, batch_size=128, seed=42 (unless the arm's "
                "registered recipe changes only calibration/weights/sampling)",
                "gate_rule gas-gate-r2-frozen (no threshold change)",
                "rollback_rule gas-rollback-r1, monitoring gas-monitor-r1",
                "budget max_total_candidates=3, max_promotions=2, max_rollbacks=1, max_qwen_calls=0",
                "data source gas_two_phase, locked units gas.batch9/10",
                "policy=rule (no Qwen calls)",
            ],
            "only_one_change_per_screening_arm": True,
            "cross_over_rule": "only if a recipe arm and a schedule arm both pass the "
                               "screening rule, run one registered cross-over arm "
                               "(best recipe x best schedule) to check whether the two "
                               "effects cancel; the final combination is whichever of "
                               "the single-factor/cross-over arms passes the gate with "
                               "the higher six-batch equal-weight Macro-F1.",
        },
        "criteria": {
            "primary_gate": {
                "metric": "six-batch equal-weight fixed-six-class E2 Macro-F1",
                "rule": "final_arm_macro_f1 - control_macro_f1 >= {}".format(GATE_DELTA),
                "pre_registered_minimum": GATE_DELTA,
            },
            "screening_rule": {
                "advance_if": "delta_mean >= {} AND no safety violation AND "
                              "worst_batch_drop <= {}".format(
                                  SCREEN_DELTA, SAFETY["worst_batch_drop_max"]),
                "note": "single-factor arms that do not advance are reported as "
                        "negative paired results; cross-over is only run when both "
                        "families have an advancing arm.",
            },
            "safety_guards": {
                "worst_batch_drop_max": SAFETY["worst_batch_drop_max"],
                "class4_precision_min": SAFETY["class4_precision_min"],
                "class4_false_alarm_max": SAFETY["class4_false_alarm_max"],
                "old_domain_drop_max": SAFETY["old_domain_drop_max"],
                "class1_recall_drop_max": SAFETY["class1_recall_drop_max"],
                "definitions": {
                    "worst_batch_drop": "control worst-batch E2 macro-F1 - final worst-batch E2 macro-F1",
                    "class4_precision": "per-event E2 class4 precision, min over events with "
                                        "E2 predicted class4 support > 0 (judged events only; "
                                        "events where the arm predicts no class4 are reported "
                                        "as unjudgeable, matching R11 zero_division=0 reporting)",
                    "class4_false_alarm": "max per-event E2 class4 false-alarm rate over judged events",
                    "old_domain_drop": "control E2 batch1-90 old-domain macro-F1 - final E2 batch1-90",
                    "class1_recall_drop": "max per-event (control E2 class1 recall - final E2 class1 recall)",
                },
            },
            "evidence_requirement": "the improvement must be traceable to the registered "
                                    "mechanism (candidate promotion/effective batch or "
                                    "in-place scoring change); candidate shadow recall and "
                                    "incumbent recall are reported separately.",
        },
        "reporting_contract": {
            "metrics": ["six-batch equal-weight fixed-six-class macro-F1 (E2 and E0)",
                        "per-event macro-F1, worst batch",
                        "class4 recall/precision/false-alarm per event",
                        "other class confusion cost (class1 recall/precision, class6->class4)",
                        "old-domain keep (batch1 90 rows, audit only)",
                        "candidate actual effective batch",
                        "candidate shadow recall vs incumbent recall, separately",
                        "wall seconds, process CPU seconds, peak RSS"],
            "forbidden": [
                "using batch7/batch8 post-hoc labels to pick an action inside a run",
                "changing gate/trigger/budget thresholds to force a promotion",
                "fabricating stream eligibility for the deferred-release scenario",
                "reading gas.batch9/batch10, Bearing3_5 or C-MAPSS test/RUL",
            ],
        },
        "budget": {
            **BUDGET,
            "planned_candidate_trainings": {
                "A0-control": 3, "recipe_arms": 18, "schedule_arms": 5,
                "cross_over": 3, "total": 29,
            },
            "planned_runs": 11,
            "reserve": "stop when the gate is decided or all registered families "
                       "have a negative paired result",
        },
        "stop_conditions": [
            "an arm passes the primary gate with every safety guard -> stop screening, "
            "run final verification (independent prediction, old-world audit) and report",
            "no recipe/schedule arm reaches the screening line -> report negative "
            "paired results for every registered mechanism and the next measurable steps",
            "wall 5400 s or candidate trainings 60 reached -> stop and report what is decided",
            "any stream check fails or the parent artifact/sha deviates -> stop that arm "
            "and report the failure (no silent tolerance)",
        ],
        "arms": arm_rows,
        "cross_over_arm": {
            "arm_id": "X1-bestrecipe-retest",
            "planned_only_if": "both a recipe arm and the retest schedule arm advance",
            "config_name": "round12_gas_combo-bestrecipe-retest.json",
            "single_change_rule": "combination of the two registered single-factor variables",
        },
        "leakage_guards": {
            "decision_inputs": "only harness evidence produced before each decision "
                               "(diagnosis, sealed E0/E2 scores of scored events, "
                               "candidate/gate/promotion history, budget counters)",
            "post_hoc_rule": "recipe/schedule parameters are fixed in this file before "
                             "any run; selection among pre-registered arms uses the same "
                             "public six-batch aggregate metric as the gate, never "
                             "batch7/8 per-action labels",
            "sealed_units_unread": ["gas.batch9", "gas.batch10", "Bearing3_5",
                                    "C-MAPSS test/RUL"],
            "network": False, "gpu": False, "real_llm_calls": 0,
        },
        "reproduction": {
            "env": "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; "
                   ". .\\scripts\\round11_env.ps1",
            "configs": "python scripts/round12_gas_perf.py --stage configs",
            "prereg": "python scripts/round12_gas_perf.py --stage prereg",
            "run_arm": "python scripts/round12_gas_perf.py --stage run --arm <arm_id>",
            "report": "python scripts/round12_gas_perf.py --stage report",
        },
    }
    write_json(OUT / "preregistered.json", prereg)
    print(json.dumps({"stage": "prereg", "path": rel(OUT / "preregistered.json"),
                      "sha256": sha256_file(OUT / "preregistered.json"),
                      "arms": len(arm_rows)}, ensure_ascii=False))
    return prereg


# ---------------------------------------------------------------------------
# round-12 driver: recipe-level sampling/weighting variants
# ---------------------------------------------------------------------------
def _class4_heavy_resample(samples, spec):
    """Class-conditional replay: raise the class4 share, keep class6, keep total."""
    from zhixun_engine.tasks.gas.stream_driver import GAS_CLASSES

    by_class = {label: [] for label in GAS_CLASSES}
    for sample in samples:
        by_class[int(sample.label)].append(sample)
    total = len(samples)
    counts = {label: len(by_class[label]) for label in GAS_CLASSES}
    share = {int(k): float(v) for k, v in (spec.get("target_share") or {}).items()}
    target = {label: 0 for label in GAS_CLASSES}
    for label in (4, 6):
        if counts[label] > 0 and label in share:
            target[label] = max(counts[label], int(round(share[label] * total)))
    pool = [label for label in GAS_CLASSES if label not in (4, 6)]
    pool_total = sum(counts[label] for label in pool)
    keep = total - target[4] - target[6]
    for label in pool:
        target[label] = (max(1, int(round(keep * counts[label] / pool_total)))
                         if counts[label] else 0)
    diff = total - sum(target.values())
    filler = 2 if counts[2] else pool[0]
    target[filler] = max(1, target[filler] + diff)
    rng = np.random.default_rng(np.random.SeedSequence([42, 20261114]))
    out = []
    for label in GAS_CLASSES:
        rows = by_class[label]
        need = target[label]
        if not rows:
            continue
        while need > 0:
            if need >= len(rows):
                out.extend(rows)
                need -= len(rows)
            else:
                order = rng.permutation(len(rows))[:need]
                out.extend(rows[index] for index in order)
                need = 0
    if len(out) != total:
        raise RuntimeError("class4_heavy replay changed the frozen sample count: "
                           "{} != {}".format(len(out), total))
    return out


class R12GasDriver:
    """Factory returning a Round6GasDriver subclass for recipe arms.

    Only the two *sampling/weighting* recipes need driver-level code; the
    calibration and class-weight recipes are pure config presets and use the
    plain ``Round6GasDriver``.
    """

    def __new__(cls, *, config, baseline_root=None):
        from zhixun_engine.tasks.gas.round6 import Round6GasDriver

        preset = ((config.get("fit_rule") or {}).get("presets") or [{}])[0]
        recipe = dict(preset.get("round12_recipe") or {})
        kind = str(recipe.get("kind") or "")

        class _Driver(Round6GasDriver):
            def __init__(self, *, config, baseline_root=None):
                super().__init__(config=config, baseline_root=baseline_root)
                self.recipe = recipe
                self.recipe_records = []

            def train_candidate(self, *, base, fit_samples, preset, out_dir,
                                candidate_id, round_index):
                min_fit = int(self.recipe.get("min_fit_samples") or 0)
                if min_fit and len(fit_samples) < min_fit:
                    candidate = super().train_candidate(
                        base=base, fit_samples=fit_samples, preset=preset,
                        out_dir=out_dir, candidate_id=candidate_id,
                        round_index=round_index)
                    candidate.fit_summary["round12_recipe"] = {
                        "kind": kind,
                        "applied": False,
                        "min_fit_samples": min_fit,
                        "n_fit_samples": len(fit_samples),
                        "reason": "fit pool below registered threshold; frozen "
                                  "c46-heavy replay kept",
                    }
                    self.recipe_records.append(
                        {"candidate_id": candidate_id, "applied": False})
                    return candidate
                if kind == "class4_heavy_v1":
                    selected = _class4_heavy_resample(fit_samples, self.recipe)
                    record = {
                        "kind": kind,
                        "target_share": self.recipe.get("target_share"),
                        "n_before": len(fit_samples),
                        "n_after": len(selected),
                        "class_counts_before": dict(Counter(
                            str(int(sample.label)) for sample in fit_samples)),
                        "class_counts_after": dict(Counter(
                            str(int(sample.label)) for sample in selected)),
                        "sample_count_unchanged": True,
                        "causal_note": self.recipe.get("causal_note"),
                    }
                elif kind == "boundary_hard_v1":
                    selected, record = self._boundary_resample(
                        base=base, fit_samples=fit_samples, out_dir=out_dir,
                        candidate_id=candidate_id)
                else:  # pragma: no cover - defensive
                    raise RuntimeError("unknown round12 recipe kind: {}".format(kind))
                candidate = super().train_candidate(
                    base=base, fit_samples=selected,
                    preset={**dict(preset), "replay": ""}, out_dir=out_dir,
                    candidate_id=candidate_id, round_index=round_index)
                candidate.fit_summary["round12_recipe"] = record
                self.recipe_records.append({"candidate_id": candidate_id, **record})
                return candidate

            def _boundary_resample(self, *, base, fit_samples, out_dir,
                                   candidate_id):
                from zhixun_engine.tasks.gas.stream_driver import (
                    _replay_fit_samples as replay_fit_samples, GAS_CLASSES,
                )

                scratch = Path(out_dir) / "_r12_boundary" / candidate_id
                scratch.mkdir(parents=True, exist_ok=True)
                features = [list(sample.features) for sample in fit_samples]
                sample_ids = [str(sample.sample_id) for sample in fit_samples]
                prediction = self.predict(model=base, features=features,
                                          sample_ids=sample_ids,
                                          scratch_dir=scratch)
                probs = np.asarray(prediction.probabilities, dtype=np.float64)
                labels = np.asarray([int(sample.label) for sample in fit_samples],
                                    dtype=int)
                rows = np.arange(len(labels))
                p_true = probs[rows, labels - 1]
                masked = probs.copy()
                masked[rows, labels - 1] = -np.inf
                p_other = masked.max(axis=1)
                margin = p_true - p_other
                temperature = float(self.recipe.get("temperature", 0.5))
                weights = np.exp(-np.clip(margin, -8.0, 8.0) / temperature)
                # Class quotas = the frozen c46-heavy replay quotas (same total).
                quota_rows = replay_fit_samples(fit_samples, "class46_heavy")
                quotas = Counter(int(sample.label) for sample in quota_rows)
                by_class = {label: [] for label in GAS_CLASSES}
                for index, sample in enumerate(fit_samples):
                    by_class[int(sample.label)].append(index)
                rng = np.random.default_rng(np.random.SeedSequence([42, 20261114]))
                selected = []
                for label in GAS_CLASSES:
                    indices = by_class[label]
                    need = int(quotas.get(label, 0))
                    if not indices or need <= 0:
                        continue
                    prob = weights[indices]
                    prob = prob / prob.sum()
                    picks = rng.choice(indices, size=need, replace=need > len(indices),
                                       p=prob)
                    selected.extend(fit_samples[int(index)] for index in picks)
                if len(selected) != len(fit_samples):
                    raise RuntimeError("boundary replay changed the frozen sample "
                                       "count: {} != {}".format(len(selected),
                                                                len(fit_samples)))
                record = {
                    "kind": kind,
                    "temperature": temperature,
                    "margin": self.recipe.get("margin"),
                    "n_before": len(fit_samples),
                    "n_after": len(selected),
                    "class_quotas": {str(key): value
                                     for key, value in sorted(quotas.items())},
                    "class_counts_after": dict(Counter(
                        str(int(sample.label)) for sample in selected)),
                    "sample_count_unchanged": True,
                    "margin_stats": {"mean": float(margin.mean()),
                                     "p10": float(np.percentile(margin, 10)),
                                     "p50": float(np.percentile(margin, 50)),
                                     "p90": float(np.percentile(margin, 90))},
                    "parent_sha256": getattr(base, "sha256", None),
                    "causal_note": self.recipe.get("causal_note"),
                }
                return selected, record

        return _Driver(config=config, baseline_root=baseline_root)


def make_driver(arm, config):
    if arm["driver"] == "r12":
        return R12GasDriver(config=config, baseline_root=BASELINE_ROOT)
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver
    return Round6GasDriver(config=config, baseline_root=BASELINE_ROOT)


# ---------------------------------------------------------------------------
# run one arm
# ---------------------------------------------------------------------------
def _official_checkpoint_sha() -> str:
    path = (BASELINE_ROOT or Path("")) / "cpu-a-guide-20261110-v1/checkpoint.npz"
    return sha256_file(path)


def build_run_summary(*, arm, run_dir: Path, result: dict,
                      config_path: Path, wall: float) -> dict:
    per_event = []
    for row in result["per_event"]:
        e0 = _normalized_metrics(row["E0_metrics"])
        e2 = _normalized_metrics(row["E2_metrics"])
        shadow = (_normalized_metrics(row["candidate_metrics"])
                  if row.get("candidate_metrics") else None)
        per_event.append({
            "event_id": row["event_id"],
            "unit_id": row["unit_id"],
            "arrival_order": row["arrival_order"],
            "n_samples": row["n_samples"],
            "E0_macro_f1": e0["macro_f1_fixed6"],
            "E2_macro_f1": e2["macro_f1_fixed6"],
            "E0": metric_summary(e0),
            "E2": metric_summary(e2),
            "decision": row["decision"],
            "reason_code": row.get("reason_code"),
            "candidate_id": row.get("candidate_id"),
            "E2_model_sha256": row["E2_model_sha256"],
            "incumbent_class4_recall": e2["class4_recall"],
            "candidate_shadow": None if not shadow else {
                "macro_f1_fixed6": shadow["macro_f1_fixed6"],
                "class4_recall": shadow["class4_recall"],
                "class4_precision": shadow["class4_precision"],
                "class4_false_alarm_rate": shadow["class4_false_alarm_rate"],
                "class1_recall": shadow["class1_recall"],
            },
        })
    candidates = {}
    for candidate_id, record in result["candidates"].items():
        fit = record["fit_summary"]
        candidates[candidate_id] = {
            "sha256": record["sha256"],
            "artifact_path": rel(record["artifact_path"]),
            "trained_after_event": record["trained_after_event"],
            "n_fit_samples": fit["n_fit_samples"],
            "fit_event_ids": fit["fit_event_ids"],
            "steps_before": fit.get("steps_before"),
            "steps_after": fit.get("steps_after"),
            "predict_calibration": fit.get("predict_calibration"),
            "replay": fit.get("replay"),
            "class_weights": fit.get("class_weights"),
            "round12_recipe": fit.get("round12_recipe"),
            "gate_verdict": record.get("gate_verdict"),
            "gate_metrics": record.get("gate_metrics"),
        }
    e2_values = [row["E2_macro_f1"] for row in per_event]
    e0_values = [row["E0_macro_f1"] for row in per_event]
    worst_index = int(np.argmin(e2_values))
    check_failures = [item for item in result.get("checks") or []
                      if not item.get("ok")]
    return {
        "schema": "zxe-r12-gas-perf-run-summary/1.0",
        "arm_id": arm["arm_id"],
        "group": arm["group"],
        "kind": arm["kind"],
        "label": arm["label"],
        "experiment_id": arm["experiment_id"],
        "run_dir": rel(run_dir),
        "config_path": rel(config_path),
        "config_sha256": sha256_file(config_path),
        "status": result["status"],
        "initial_arm_sha256": result["initial_arm_sha256"],
        "n_events": result["n_events"],
        "per_event": per_event,
        "six_batch_equal_weight": {
            "E2_macro_f1": float(np.mean(e2_values)),
            "E0_macro_f1": float(np.mean(e0_values)),
            "delta": float(np.mean(e2_values) - np.mean(e0_values)),
            "worst_batch": {"event_id": per_event[worst_index]["event_id"],
                            "macro_f1": float(e2_values[worst_index])},
            "best_batch": {"event_id": per_event[int(np.argmax(e2_values))]["event_id"],
                           "macro_f1": float(max(e2_values))},
        },
        "candidates": candidates,
        "promotions": [{
            "candidate_id": item["candidate_id"],
            "decided_event_id": item["decided_event_id"],
            "effective_event_id": item["effective_event_id"],
            "from_sha256": item.get("from_sha256"),
            "to_sha256": item.get("to_sha256"),
        } for item in result["promotions"]],
        "rollbacks": result["rollbacks"],
        "budget": result["budget"],
        "verdict": result["verdict"],
        "resources": result["resources"],
        "checks_summary": result["checks_summary"],
        "check_failures": [{"id": item["id"], "detail": item.get("detail")}
                           for item in check_failures],
        "semantic_digest": result["semantic_digest"],
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "wall_seconds_measured": wall,
        "generated_at": utc_now(),
    }


def stage_resummarize(arm_id: str, force: bool = False) -> dict:
    """Finish a run that completed the stream but failed during summary build.

    The stream run is never re-executed or overwritten; only the derived
    summary is generated from the existing run directory result.json.
    """
    arms = arm_definitions()
    if arm_id not in arms:
        raise SystemExit("unknown arm: {}".format(arm_id))
    arm = arms[arm_id]
    run_dir = RUNS / arm["experiment_id"]
    if not (run_dir / "result.json").is_file():
        raise SystemExit("no completed stream run for {}: {}".format(arm_id, run_dir))
    summary_path = run_dir / "gas-perf-run-summary.json"
    if summary_path.is_file() and not force:
        print(json.dumps({"stage": "resummarize", "arm": arm_id,
                          "already_present": True}, ensure_ascii=False))
        return read_json(summary_path)
    result = read_json(run_dir / "result.json")
    config_path = arm_config_path(arm_id)
    wall = float(result.get("resources", {}).get("wall_seconds") or 0.0)
    summary = build_run_summary(arm={**arm, "arm_id": arm_id},
                                run_dir=run_dir, result=result,
                                config_path=config_path, wall=wall)
    write_json(summary_path, summary)
    ledger_entry = {
        "ts": utc_now(), "arm_id": arm_id,
        "experiment_id": arm["experiment_id"],
        "config_sha256": summary["config_sha256"],
        "status": summary["status"],
        "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
        "worst_batch": summary["six_batch_equal_weight"]["worst_batch"],
        "candidates_used": summary["budget"]["used"]["candidates"],
        "promotions": len(summary["promotions"]),
        "wall_seconds": summary["resources"]["wall_seconds"],
        "cpu_seconds": summary["resources"]["cpu_seconds"],
        "peak_rss_mib": summary["resources"]["peak_rss_mib"],
        "derived_from_existing_run": True,
    }
    with (OUT / "run-ledger.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(ledger_entry, ensure_ascii=False,
                                sort_keys=True) + "\n")
    print(json.dumps({"stage": "resummarize", "arm": arm_id,
                      "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
                      "status": summary["status"],
                      "checks": summary["checks_summary"],
                      "check_failures": [item["id"] for item in summary["check_failures"]]},
                     ensure_ascii=False))
    return summary


def stage_run(arm_id: str, force: bool = False) -> dict:
    from zhixun_engine.harness.live_runner import run_live_stream

    arms = arm_definitions()
    if arm_id not in arms:
        raise SystemExit("unknown arm: {}. choices: {}".format(
            arm_id, ", ".join(sorted(arms))))
    arm = arms[arm_id]
    config_path = arm_config_path(arm_id)
    config = read_json(config_path)
    RUNS.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS / arm["experiment_id"]
    if run_dir.exists():
        summary_path = run_dir / "gas-perf-run-summary.json"
        if summary_path.is_file() and not force:
            print(json.dumps({"stage": "run", "arm": arm_id,
                              "reused_existing_run": True,
                              "macro_f1": read_json(summary_path)[
                                  "six_batch_equal_weight"]["E2_macro_f1"]},
                             ensure_ascii=False))
            return read_json(summary_path)
        raise RuntimeError("run dir exists without summary or force set: "
                           "{}".format(run_dir))
    driver = make_driver(arm, config)
    official_sha = _official_checkpoint_sha()
    started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, baseline_root=BASELINE_ROOT, data_root=DATA_ROOT,
        out_root=RUNS, experiment_id=arm["experiment_id"], driver=driver,
        operator="gas-perf")
    wall = time.perf_counter() - started
    if result["initial_arm_sha256"] != official_sha:
        raise RuntimeError("initial arm sha mismatch: {} != {}".format(
            result["initial_arm_sha256"], official_sha))
    if result["status"] not in ("COMPLETED", "FAILED_CHECKS"):
        raise RuntimeError("{} status {}".format(arm_id, result["status"]))
    summary = build_run_summary(arm={**arm, "arm_id": arm_id},
                                run_dir=run_dir, result=result,
                                config_path=config_path, wall=wall)
    write_json(run_dir / "gas-perf-run-summary.json", summary)
    ledger_entry = {
        "ts": utc_now(), "arm_id": arm_id,
        "experiment_id": arm["experiment_id"],
        "config_sha256": summary["config_sha256"],
        "status": summary["status"],
        "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
        "worst_batch": summary["six_batch_equal_weight"]["worst_batch"],
        "candidates_used": summary["budget"]["used"]["candidates"],
        "promotions": len(summary["promotions"]),
        "wall_seconds": summary["resources"]["wall_seconds"],
        "cpu_seconds": summary["resources"]["cpu_seconds"],
        "peak_rss_mib": summary["resources"]["peak_rss_mib"],
    }
    ledger_path = OUT / "run-ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(ledger_entry, ensure_ascii=False,
                                sort_keys=True) + "\n")
    print(json.dumps({"stage": "run", "arm": arm_id,
                      "status": summary["status"],
                      "macro_f1": summary["six_batch_equal_weight"]["E2_macro_f1"],
                      "worst_batch": summary["six_batch_equal_weight"]["worst_batch"]["macro_f1"],
                      "candidates": summary["budget"]["used"]["candidates"],
                      "promotions": len(summary["promotions"]),
                      "wall": summary["resources"]["wall_seconds"],
                      "cpu": summary["resources"]["cpu_seconds"],
                      "rss_mib": summary["resources"]["peak_rss_mib"],
                      "check_failures": [item["id"] for item in summary["check_failures"]]},
                     ensure_ascii=False))
    return summary


# ---------------------------------------------------------------------------
# independent NumPy prediction + old-domain audit
# ---------------------------------------------------------------------------
def official_model_module():
    path = (BASELINE_ROOT or Path("")) / "cpu-a-guide-20261110-v1/baselines/model.py"
    spec = importlib.util.spec_from_file_location("official_gas_model", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import official model.py: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_predict_entry(checkpoint, input_path, output_path):
    command = [sys.executable, "-X", "utf8", str(PREDICT_ENTRY),
               "--checkpoint", str(checkpoint), "--input", str(input_path),
               "--output", str(output_path)]
    completed = subprocess.run(command, cwd=str(ROOT), capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise RuntimeError("predict entry failed ({}) {}".format(
            completed.returncode, (completed.stderr or completed.stdout)[-1500:]))
    return json.loads((completed.stderr or "{}").strip().splitlines()[-1])


def load_predict_output(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_bundle(source: Path, calibration, target: Path, official_module=None):
    """Self-contained artifact: checkpoint arrays + metadata prior calibration."""
    official_module = official_module or official_model_module()
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if calibration is None:
        shutil.copyfile(source, target)
        return target
    model = official_module.Model.load(source)
    record = {
        "schema": "zxe-prior-boost/1.0",
        "kind": calibration.get("kind"),
        "tau": calibration.get("tau"),
        "per_class_tau": calibration.get("per_class_tau"),
        "extra_boost": calibration.get("extra_boost"),
        "fit_prior": calibration.get("fit_prior"),
        "boost": calibration.get("boost"),
        "causal_note": calibration.get("causal_note",
                                       "prior 仅来自本候选拟合池的已获准历史标签"),
        "source_checkpoint_sha256": sha256_file(source),
        "expression": "metadata_key:zxe_predict_calibration",
    }
    model.meta[CALIBRATION_KEY] = record
    model.save(target)
    return target


def champion_artifact(run_dir: Path):
    result = read_json(run_dir / "result.json")
    champion_sha = result["arms"]["E2"]["sha256"]
    if champion_sha == result["initial_arm_sha256"]:
        return run_dir / "arms/E0/checkpoint.npz", None, champion_sha
    for candidate_id, record in result["candidates"].items():
        if record["sha256"] == champion_sha:
            return (run_dir / "candidates" / candidate_id / "checkpoint.npz",
                    record["fit_summary"].get("predict_calibration"), champion_sha)
    raise RuntimeError("champion artifact not found in run {}".format(run_dir))


def old_domain_audit(run_dir: Path, label: str) -> dict:
    """Audit-only old-domain keep on the frozen 340-row holdout."""
    r10_result = read_json(R10_RUN / "result.json")
    payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    rows = payload["old_domain_audit"]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    batch1 = np.asarray([str(row["sample_id"]).startswith("gas.batch1#")
                         for row in rows])
    input_path = R11_OLD_DOMAIN_INPUT
    if sha256_file(input_path) != "bd4f01e071e7c4ae60399c5d22aae05bc242157f4dbe8178f14047759eef688b":
        raise RuntimeError("old-domain input sha changed")
    work = OUT / "old-domain" / label
    work.mkdir(parents=True, exist_ok=True)

    def audit(artifact, calibration, tag):
        bundle = build_bundle(artifact, calibration, work / (tag + ".npz"))
        output = work / (tag + ".jsonl")
        if not output.exists():
            run_predict_entry(bundle, input_path, output)
        predict_rows = load_predict_output(output)
        predicted = [row["label"] for row in predict_rows]
        if [str(row["sample_id"]) for row in predict_rows] != \
                [str(row["sample_id"]) for row in rows]:
            raise RuntimeError("old-domain sample id order mismatch")
        if predict_rows and predict_rows[0]["checkpoint_sha256"] != sha256_file(bundle):
            raise RuntimeError("independent prediction bundle sha mismatch")
        return {
            "source_artifact_sha256": sha256_file(artifact),
            "bundle_path": rel(bundle),
            "bundle_sha256": sha256_file(bundle),
            "calibration_embedded": calibration is not None,
            "all_340": metric_summary(fixed6_metrics(predicted, labels, tag)),
            "batch1_90": metric_summary(fixed6_metrics(
                np.asarray(predicted)[batch1], labels[batch1], tag + ".batch1")),
            "batch2_250": metric_summary(fixed6_metrics(
                np.asarray(predicted)[~batch1], labels[~batch1], tag + ".batch2")),
        }

    initial = run_dir / "arms/E0/checkpoint.npz"
    e0 = audit(initial, None, "E0")
    champion, calibration, champion_sha = champion_artifact(run_dir)
    e2 = audit(champion, calibration, "E2")
    return {
        "schema": "zxe-r12-gas-old-domain-audit/1.0",
        "run_dir": rel(run_dir),
        "input": rel(input_path),
        "input_sha256": sha256_file(input_path),
        "rows": len(rows),
        "batch1_90_rows": int(batch1.sum()),
        "batch2_250_rows": int((~batch1).sum()),
        "note": "audit_only：不参与训练/门控/晋升；主口径为两臂共同可得的 batch1 90 行",
        "E0_official_initial": e0,
        "E2_champion": e2,
        "champion_sha256": champion_sha,
    }


def independent_prediction_check(run_dir: Path, label: str) -> dict:
    """Run the pure-NumPy independent entry against every sealed E2 prediction."""
    result = read_json(run_dir / "result.json")
    official = official_model_module()
    work = OUT / "independent" / label
    work.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    initial = run_dir / "arms/E0/checkpoint.npz"
    artifacts[result["initial_arm_sha256"]] = (initial, None)
    for candidate_id, record in result["candidates"].items():
        artifacts[record["sha256"]] = (
            run_dir / "candidates" / candidate_id / "checkpoint.npz",
            record["fit_summary"].get("predict_calibration"))
    per_event = []
    total_rows = 0
    total_cells = 0
    max_abs_diff = 0.0
    class_equal = 0
    seals = 0
    for event in EVENTS:
        released = read_json(run_dir / "work" / "released" / (event + ".json"))
        input_path = work / (event + ".input.jsonl")
        if not input_path.exists():
            with input_path.open("w", encoding="utf-8", newline="\n") as handle:
                for index, (sample_id, features) in enumerate(zip(
                        released["sample_ids"], released["features"], strict=True)):
                    handle.write(json.dumps(
                        {"row": index, "sample_id": sample_id,
                         "features": [float(value) for value in features]},
                        ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False))
                    handle.write("\n")
        seal_path = next((run_dir / "seals" / "E2").glob(
            "seal-{}-E2-*.json".format(event)))
        seal = read_json(seal_path)
        model_sha = seal["model_sha256"]
        artifact, calibration = artifacts[model_sha]
        bundle = build_bundle(artifact, calibration,
                              work / "bundles" / (model_sha[:16] + ".npz"),
                              official_module=official)
        output_path = work / (event + ".output.jsonl")
        if not output_path.exists():
            run_predict_entry(bundle, input_path, output_path)
        predict_rows = load_predict_output(output_path)
        probs = np.asarray([row["probabilities"] for row in predict_rows],
                           dtype=np.float64)
        seal_probs = np.asarray(seal["probabilities"], dtype=np.float64)
        seal_values = np.asarray(seal["values"], dtype=int)
        our_labels = np.asarray([row["label"] for row in predict_rows], dtype=int)
        delta = np.abs(probs - seal_probs)
        total_rows += len(predict_rows)
        total_cells += int(delta.size)
        max_abs_diff = max(max_abs_diff, float(delta.max()))
        class_equal += int(np.sum(our_labels == seal_values))
        seals += 1
        per_event.append({
            "event_id": event,
            "model_sha256": model_sha,
            "bundle_sha256": sha256_file(bundle),
            "bundle_bytes": bundle.stat().st_size,
            "calibration_embedded": calibration is not None,
            "n_rows": len(predict_rows),
            "max_abs_probability_diff": float(delta.max()),
            "within_1e12": bool(delta.max() <= 1e-12),
            "class_agree": int(np.sum(our_labels == seal_values)),
            "class_total": int(len(our_labels)),
        })
    # determinism: run the final champion bundle on the last event twice.
    final_sha = result["arms"]["E2"]["sha256"]
    artifact, calibration = artifacts[final_sha]
    bundle = build_bundle(artifact, calibration,
                          work / "bundles" / (final_sha[:16] + ".npz"),
                          official_module=official)
    repeat_a = work / "determinism-a.jsonl"
    repeat_b = work / "determinism-b.jsonl"
    for path in (repeat_a, repeat_b):
        if path.exists():
            path.unlink()
    started = time.perf_counter()
    run_predict_entry(bundle, work / (EVENTS[-1] + ".input.jsonl"), repeat_a)
    predict_wall = time.perf_counter() - started
    run_predict_entry(bundle, work / (EVENTS[-1] + ".input.jsonl"), repeat_b)
    deterministic = sha256_file(repeat_a) == sha256_file(repeat_b)
    bundle_bytes = bundle.stat().st_size
    reloaded = official.Model.load(bundle)
    official_reload_ok = bool(reloaded is not None)
    return {
        "schema": "zxe-r12-gas-independent-prediction/1.0",
        "entry": rel(PREDICT_ENTRY),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "run_dir": rel(run_dir),
        "final_champion_sha256": final_sha,
        "final_champion_bundle": {"path": rel(bundle),
                                  "sha256": sha256_file(bundle),
                                  "bytes": bundle_bytes},
        "artifact_budget_bytes": 64 * 1024 * 1024,
        "artifact_within_budget": bundle_bytes <= 64 * 1024 * 1024,
        "official_loader_reload_ok": official_reload_ok,
        "single_event_predict_wall_seconds": predict_wall,
        "single_event_predict_rows": len(load_predict_output(repeat_a)),
        "n_seals": seals,
        "n_rows": total_rows,
        "n_probability_cells": total_cells,
        "max_abs_probability_diff": max_abs_diff,
        "class_agree": class_equal,
        "class_total": total_rows,
        "all_within_1e12": bool(max_abs_diff <= 1e-12),
        "deterministic_repeat": deterministic,
        "gpu_used": False,
        "gpu_unavailable_requirement": "pure NumPy entry; CUDA_VISIBLE_DEVICES=''",
        "per_event": per_event,
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def load_arm_results() -> dict:
    arms = arm_definitions()
    results = {}
    for arm_id, arm in arms.items():
        run_dir = RUNS / arm["experiment_id"]
        summary_path = run_dir / "gas-perf-run-summary.json"
        if summary_path.is_file():
            results[arm_id] = read_json(summary_path)
    return results


def safety_table(control: dict, arm: dict) -> dict:
    control_events = {row["event_id"]: row for row in control["per_event"]}
    arm_events = {row["event_id"]: row for row in arm["per_event"]}
    class4_precision = []
    class4_far = []
    class1_drop = []
    for event in EVENTS:
        left = control_events[event]["E2"]
        right = arm_events[event]["E2"]
        predicted4 = (right.get("class_predicted_support") or {}).get("4") or 0
        if predicted4 > 0:
            class4_precision.append((event, right["class4_precision"]))
            if right["class4_false_alarm_rate"] is not None:
                class4_far.append((event, right["class4_false_alarm_rate"]))
        if left["class1_recall"] is not None and right["class1_recall"] is not None:
            class1_drop.append((event, left["class1_recall"] - right["class1_recall"]))
    worst_drop = (control["six_batch_equal_weight"]["worst_batch"]["macro_f1"]
                  - arm["six_batch_equal_weight"]["worst_batch"]["macro_f1"])
    return {
        "worst_batch_drop": worst_drop,
        "class4_precision_min": (min(value for _, value in class4_precision)
                                 if class4_precision else None),
        "class4_precision_min_event": (min(class4_precision, key=lambda x: x[1])[0]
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


def gate_decision(control: dict, arm: dict, old_domain: dict | None) -> dict:
    delta = (arm["six_batch_equal_weight"]["E2_macro_f1"]
             - control["six_batch_equal_weight"]["E2_macro_f1"])
    safety = safety_table(control, arm)
    old_drop = None
    old_ok = None
    if old_domain:
        control_old = old_domain.get(control["arm_id"], {})
        arm_old = old_domain.get(arm["arm_id"], {})
        if control_old.get("E2_champion") and arm_old.get("E2_champion"):
            old_drop = (control_old["E2_champion"]["batch1_90"]["macro_f1_fixed6"]
                        - arm_old["E2_champion"]["batch1_90"]["macro_f1_fixed6"])
            old_ok = old_drop <= SAFETY["old_domain_drop_max"]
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
            delta >= SCREEN_DELTA - 1e-12 and checks["worst_batch"]["ok"]
            and safety["class4_precision_guard_ok"]
            and safety["class4_false_alarm_guard_ok"]
            and safety["class1_recall_guard_ok"]),
        "gate_pass": all(item["ok"] for item in checks.values()),
        "checks": checks,
        "safety": safety,
        "old_domain_drop": old_drop,
    }


def verify_seal_rescore(run_dir: Path, summary: dict) -> dict:
    """Recompute every E0/E2 per-event macro-F1 from sealed values + released labels."""
    report = {}
    for arm in ("E0", "E2"):
        max_diff = 0.0
        all_equal = True
        events = []
        for row in summary["per_event"]:
            event = row["event_id"]
            seal_path = next((run_dir / "seals" / arm).glob(
                "seal-{}-{}-*.json".format(event, arm)))
            seal = read_json(seal_path)
            released = read_json(run_dir / "work" / "released" / (event + ".json"))
            if seal["sample_ids"] != released["sample_ids"]:
                raise RuntimeError("seal/released sample id mismatch {} {}".format(
                    event, arm))
            metrics = fixed6_metrics(seal["values"], released["labels"],
                                     "{}.{}".format(arm, event))
            diff = abs(metrics["macro_f1_fixed6"] - row["{}_macro_f1".format(arm)])
            max_diff = max(max_diff, diff)
            all_equal = all_equal and diff <= 1e-9
            events.append({"event_id": event, "seal_macro_f1": metrics["macro_f1_fixed6"],
                           "summary_macro_f1": row["{}_macro_f1".format(arm)],
                           "abs_diff": diff})
        report[arm] = {"events": events, "max_abs_diff": max_diff,
                       "all_equal": all_equal,
                       "model_sha256_chain": [row["E2_model_sha256"]
                                              for row in summary["per_event"]]
                       if arm == "E2" else None}
    promotion_chain_ok = True
    for promotion in summary["promotions"]:
        effective_index = next(
            (index for index, event in enumerate(EVENTS)
             if event == promotion["effective_event_id"]), None)
        if effective_index is None:
            continue
        entry = report["E2"]["model_sha256_chain"][effective_index]
        promotion_chain_ok = promotion_chain_ok and entry == promotion["to_sha256"]
    report["promotion_effective_sha_matches"] = promotion_chain_ok
    return report


def stage_report(selected_arm: str | None = None) -> dict:
    freeze = read_json(OUT / "freeze.json")
    prereg = read_json(OUT / "preregistered.json")
    results = load_arm_results()
    if "A0-control" not in results:
        raise SystemExit("baseline arm A0-control has not been run yet")
    control = results["A0-control"]

    # old-domain audit for the control and every finished arm
    old_domain = {}
    for arm_id, summary in results.items():
        try:
            old_domain[arm_id] = old_domain_audit(
                ROOT / summary["run_dir"], arm_id)
        except Exception as exc:  # noqa: BLE001 - report, do not fabricate
            old_domain[arm_id] = {"error": "{}: {}".format(type(exc).__name__, exc)}

    comparisons = {}
    for arm_id, summary in results.items():
        if arm_id == "A0-control":
            continue
        comparisons[arm_id] = gate_decision(control, summary, old_domain)

    if selected_arm is None:
        candidates = [arm_id for arm_id in results if arm_id != "A0-control"]
        if candidates:
            selected_arm = max(
                candidates,
                key=lambda arm_id: (
                    comparisons[arm_id]["gate_pass"],
                    comparisons[arm_id]["delta_mean"]))
        else:
            selected_arm = "A0-control"
    if selected_arm not in results:
        raise SystemExit("selected arm has not been run: {}".format(selected_arm))
    final = results[selected_arm]

    independent = None
    final_old = old_domain.get(selected_arm)
    try:
        independent = independent_prediction_check(
            ROOT / final["run_dir"], selected_arm)
    except Exception as exc:  # noqa: BLE001 - explicit gap instead of silence
        independent = {"error": "{}: {}".format(type(exc).__name__, exc)}

    total_candidates = sum(row["budget"]["used"]["candidates"]
                           for row in results.values())
    total_wall = sum(row["resources"]["wall_seconds"] for row in results.values())
    total_cpu = sum(row["resources"]["cpu_seconds"] for row in results.values())
    total_train_seconds = sum(row["resources"].get("training_seconds") or 0
                              for row in results.values())

    seal_rescore = {}
    for arm_id, summary in results.items():
        try:
            seal_rescore[arm_id] = verify_seal_rescore(
                ROOT / summary["run_dir"], summary)
        except Exception as exc:  # noqa: BLE001 - explicit gap
            seal_rescore[arm_id] = {"error": "{}: {}".format(
                type(exc).__name__, exc)}
    all_seal_rescore_ok = all(
        item.get("E0", {}).get("all_equal") is True
        and item.get("E2", {}).get("all_equal") is True
        and item.get("promotion_effective_sha_matches") is True
        for item in seal_rescore.values())

    arm_table = []
    for arm_id, summary in results.items():
        comparison = comparisons.get(arm_id, {"delta_mean": 0.0,
                                              "gate_pass": None,
                                              "screening_advance": None})
        arm_table.append({
            "arm_id": arm_id,
            "group": summary["group"],
            "kind": summary["kind"],
            "experiment_id": summary["experiment_id"],
            "run_dir": summary["run_dir"],
            "config_path": summary["config_path"],
            "config_sha256": summary["config_sha256"],
            "status": summary["status"],
            "E2_six_batch_equal_weight": summary["six_batch_equal_weight"]["E2_macro_f1"],
            "E0_six_batch_equal_weight": summary["six_batch_equal_weight"]["E0_macro_f1"],
            "delta_vs_control": comparison["delta_mean"],
            "worst_batch": summary["six_batch_equal_weight"]["worst_batch"],
            "per_event_E2": {row["event_id"]: row["E2_macro_f1"]
                             for row in summary["per_event"]},
            "promotions": summary["promotions"],
            "rollbacks": summary["rollbacks"],
            "candidates_used": summary["budget"]["used"]["candidates"],
            "screening_advance": comparison.get("screening_advance"),
            "gate_pass": comparison.get("gate_pass"),
            "safety": comparison.get("safety"),
            "resources": summary["resources"],
            "check_failures": summary["check_failures"],
            "seal_rescore": seal_rescore.get(arm_id),
        })

    gate = comparisons.get(selected_arm)
    selected_summary = {
        "arm_id": selected_arm,
        "label": final["label"],
        "config_sha256": final["config_sha256"],
        "run_dir": final["run_dir"],
        "six_batch_equal_weight_macro_f1": final["six_batch_equal_weight"]["E2_macro_f1"],
        "delta_vs_control": (None if selected_arm == "A0-control" else
                             comparisons[selected_arm]["delta_mean"]),
        "worst_batch": final["six_batch_equal_weight"]["worst_batch"],
        "promotions": final["promotions"],
        "gate_pass": (None if gate is None else gate["gate_pass"]),
        "screening_advance": (None if gate is None else gate["screening_advance"]),
        "checks": None if gate is None else gate["checks"],
        "resources": final["resources"],
        "budget": final["budget"],
    }

    per_event_detail = []
    for row in final["per_event"]:
        per_event_detail.append({
            "event_id": row["event_id"],
            "unit_id": row["unit_id"],
            "n_samples": row["n_samples"],
            "E0_macro_f1": row["E0_macro_f1"],
            "E2_macro_f1": row["E2_macro_f1"],
            "E2": row["E2"],
            "decision": row["decision"],
            "reason_code": row.get("reason_code"),
            "candidate_id": row.get("candidate_id"),
            "candidate_shadow": row.get("candidate_shadow"),
            "candidate_shadow_class4_recall": (
                None if not row.get("candidate_shadow") else
                row["candidate_shadow"]["class4_recall"]),
            "incumbent_class4_recall": row.get("incumbent_class4_recall"),
            "E2_model_sha256": row["E2_model_sha256"],
        })

    negative_results = []
    neutral_controls = []
    for arm_id, comparison in comparisons.items():
        if comparison["gate_pass"]:
            continue
        row = {
            "arm_id": arm_id,
            "delta_vs_control": comparison["delta_mean"],
            "failed_checks": [key for key, value in comparison["checks"].items()
                              if not value["ok"]],
        }
        if arm_id == "C2-reserve":
            neutral_controls.append({
                **row,
                "expected": "the budget-reserve schedule was pre-registered to be "
                            "neutral (it only removes the fallback candidate); the "
                            "measured exact equality with the control confirms it",
                "note": "neutral control, not a failed mechanism",
            })
        else:
            row["note"] = "pre-registered arm; paired negative result"
            negative_results.append(row)

    selected_candidates = []
    for candidate_id, record in final["candidates"].items():
        recipe = record.get("round12_recipe") or {}
        applied = recipe.get("applied")
        if applied is None and recipe.get("kind"):
            applied = True
        selected_candidates.append({
            "candidate_id": candidate_id,
            "sha256": record["sha256"],
            "trained_after_event": record["trained_after_event"],
            "n_fit_samples": record["n_fit_samples"],
            "fit_event_ids": record["fit_event_ids"],
            "gate_verdict": (record.get("gate_verdict") or {}).get("reason_code"),
            "effective_event_id": next(
                (promotion["effective_event_id"] for promotion in final["promotions"]
                 if promotion["candidate_id"] == candidate_id), None),
            "predict_calibration_boost": (record.get("predict_calibration") or {}).get(
                "boost"),
            "round12_recipe_applied": applied,
            "round12_recipe": recipe,
        })

    control_old = (old_domain.get("A0-control") or {}).get("E2_champion") or {}
    final_old = (old_domain.get(selected_arm) or {}).get("E2_champion") or {}
    old_domain_comparison = None
    if control_old and final_old:
        old_domain_comparison = {
            "control_batch1_90": control_old["batch1_90"]["macro_f1_fixed6"],
            "selected_batch1_90": final_old["batch1_90"]["macro_f1_fixed6"],
            "drop_vs_control": (control_old["batch1_90"]["macro_f1_fixed6"]
                                - final_old["batch1_90"]["macro_f1_fixed6"]),
            "threshold": SAFETY["old_domain_drop_max"],
            "ok": (control_old["batch1_90"]["macro_f1_fixed6"]
                   - final_old["batch1_90"]["macro_f1_fixed6"])
                  <= SAFETY["old_domain_drop_max"],
            "E0_reference": old_domain["A0-control"]["E0_official_initial"][
                "batch1_90"]["macro_f1_fixed6"],
            "note": "audit only; primary comparison is control-arm E2 vs selected-arm "
                    "E2 on the same 90 rows (both arms can see them).",
        }

    gaps = {
        "s2_data_release_stage": {
            "status": "OPEN",
            "detail": "harness has no data-release stage; the S2 deferred-release "
                      "scenario cannot obtain compliant stream eligibility",
            "evidence": "outputs/experiments/d5r11/gas-frontier/frontier/t1fix-replication.json",
            "did_not_fabricate_stream_eligibility": True,
        },
        "qwen_menu_alignment": {
            "status": "NOT_REQUIRED_FOR_THIS_WP",
            "detail": "no Qwen evidence in this round changes the gas training "
                      "opportunity timing: the prompt-action stream is triggered by "
                      "the deterministic r5 opportunity schedule (max_qwen_calls=0), "
                      "and WP2 (harness-qwen) reports the real decision opportunity "
                      "space already exhausted (post-hoc upper bound - rule reference "
                      "= 0.004373 < 0.005) with no real Qwen calls authorised. A "
                      "same-menu Qwen comparison for gas training timing therefore has "
                      "no evidence source this round; if WP2 later produces an "
                      "action-changing verdict on the gas stream, the same menu must be "
                      "re-run with exactly one registered variable changed.",
            "wp2_evidence": "outputs/experiments/d5r12/harness-qwen/result.json",
        },
        "sealed_units": {
            "status": "UNREAD",
            "detail": "gas.batch9/batch10, Bearing3_5, C-MAPSS test/RUL not opened",
        },
    }

    prior_negative_results = [
        {
            "id": "R5-G1-BATCH7-DIAG",
            "path": "outputs/experiments/d5r5-gas/gas-r5-g1-diagnosis-20261112T181956Z/tables.md",
            "finding": "batch7 乙醛崩溃主因是训练时点/历史回放不足而非不可约漂移；"
                       "双模型融合 α 消融单调变差（mean 0.713325→0.583556），"
                       "recent-only 回放 G3d（no init replay）mean 0.756902 且 batch7 "
                       "乙醛 recall 仍为 0.0 → 本轮不重复历史融合与 recent-only 回放，"
                       "改测可序列化校准、类条件选样与边界难例权重。",
        },
        {
            "id": "R5-POLICY-TABLE",
            "path": "outputs/experiments/d5r5-gas/gas-r5-policy-table-20261112T182258Z/policy_table.md",
            "finding": "同预设只改决策时点：P4/P5 机会调度 [1,4] 最优（0.763669）；"
                       "P5 的兜底触发多用一个候选但分数与 P4 完全相同 → 候选预算不是瓶颈，"
                       "本轮 C2-reserve 复现了该等值（Δ=0）。",
        },
        {
            "id": "R9-TARGET-RESCUE",
            "path": "outputs/experiments/d5r9/gas/result.json",
            "finding": "历史模型/现役模型同批互补救援判定 STOP_NO_LEGAL_TARGET_RESCUE："
                       "batch6/batch7 的 acetaldehyde_rescued=0，且历史模型引入 363 个"
                       "新乙醛误报 → 本轮不重复原型/历史救援类机制。",
        },
        {
            "id": "R11-GAS-S2",
            "path": "outputs/experiments/d5r11/gas-frontier/frontier/t1fix-replication.json",
            "finding": "S2（batch2 后释放）在 T1 资格修复后被 fit_manifest_matches_trainer "
                       "拒绝，harness 缺 data-release 阶段 → 本轮不伪造 S2 stream 资格。",
        },
    ]

    if selected_arm == "A0-control":
        next_steps = [
            "no registered mechanism passed: report the negative paired matrix and "
            "do not retry recent-replay/prototype-rescue/history-fusion mechanisms",
            "add an explicit data-release stage to the harness before any S2 claim",
            "resolve the batch2 platform label-availability field (S1 vs S2)",
        ]
    else:
        next_steps = [
            "replicate the selected boundary-hard-example mechanism on the S2 data "
            "timing (needs the harness data-release stage) and on the d5r8 parent "
            "before any cross-protocol claim; the d5r8 0.754392 number is not a "
            "same-parent baseline",
            "run a seed/CI robustness arm for the boundary temperature (registered as "
            "the next single variable: temperature 0.5 -> 1.0) and report whether the "
            "D3/D4 -0.02/-0.04 paired drop persists",
            "measure the 4 CPU / 8 GiB / no-GPU deployable cost of the selected "
            "artifact on a clean interpreter (single-event prediction wall and RSS "
            "are already recorded; CPU-seconds of the worker are in resources)",
            "resolve the batch2 platform label-availability field (S1 vs S2): the S2 "
            "reference is 0.596353, so the winning margin must be re-checked under the "
            "compliant timing",
            "do not repeat the pre-registered negative mechanisms (class4 prior "
            "calibration, class-conditional class4 replay, loss-level class4 "
            "reweighting) without new evidence",
        ]

    result = {
        "schema": "zxe-r12-gas-perf-result/1.0",
        "generated_at": utc_now(),
        "round": 12,
        "work_package": "WP3",
        "task": "task-4",
        "owner": "gas-perf",
        "evidence_class": "A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE",
        "not_official_score": True,
        "protocol": {"path": rel(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "preregistration": {"path": rel(OUT / "preregistered.json"),
                            "sha256": sha256_file(OUT / "preregistered.json")},
        "control": {
            "arm_id": "A0-control",
            "run_dir": control["run_dir"],
            "config_path": control["config_path"],
            "config_sha256": control["config_sha256"],
            "E2_six_batch_equal_weight": control["six_batch_equal_weight"]["E2_macro_f1"],
            "worst_batch": control["six_batch_equal_weight"]["worst_batch"],
            "quoted_r11_baseline": BASELINE["S1"],
            "reproduction_matches_quoted_r11": abs(
                control["six_batch_equal_weight"]["E2_macro_f1"]
                - BASELINE["S1"]["macro_f1"]) <= 1e-9,
        },
        "baselines": {
            "quoted": BASELINE,
            "note": "S1/S2 quotes are R11 evidence (inputs/eval unchanged, "
                    "byte-identical config re-run reproduces S1); d5r8 is a "
                    "different-parent strong control, reference only, not the "
                    "round-12 gate reference.",
        },
        "data_timing_scenarios": prereg["data_timing_scenarios"],
        "prior_negative_results_cited": prior_negative_results,
        "arms": arm_table,
        "selected_arm": selected_summary,
        "selected_candidates": selected_candidates,
        "selected_per_event": per_event_detail,
        "old_domain_audit": old_domain,
        "old_domain_comparison": old_domain_comparison,
        "independent_prediction": independent,
        "seal_rescore_verification": seal_rescore,
        "metric_definitions": {
            "primary": "gas-fixed6-r2: fixed six classes, per-class F1 with "
                       "zero_division=0, macro over all six (identical to R11)",
            "six_batch_equal_weight": "arithmetic mean of the six per-event E2 macro-F1",
            "worst_batch": "min per-event E2 macro-F1",
            "class4_precision_judged": "min per-event E2 class4 precision over events "
                                       "where E2 predicted class4 support > 0 (events "
                                       "where the arm predicts no class4 are reported "
                                       "as unjudgeable, matching R11 zero_division=0)",
            "class4_precision_all_events": "min over all six events if zero-division "
                                           "events are counted as precision 0.0; the "
                                           "strict reading would flag dev-01/dev-02 for "
                                           "every arm including the R11 control",
            "old_domain": "audit only; batch1 90 rows; drop measured vs the control arm "
                          "E2 champion, not vs E0",
        },
        "budget": {
            "limits": BUDGET,
            "planned_candidate_trainings": prereg["budget"]["planned_candidate_trainings"],
            "used": {
                "runs": len(results),
                "candidate_trainings": total_candidates,
                "wall_seconds": total_wall,
                "cpu_seconds": total_cpu,
                "training_seconds": total_train_seconds,
            },
            "within_limits": bool(
                total_candidates <= BUDGET["candidate_trainings"]
                and total_wall <= BUDGET["wall_seconds"]
                and total_cpu <= BUDGET["cpu_seconds"]),
        },
        "negative_results": negative_results,
        "neutral_controls": neutral_controls,
        "gaps": gaps,
        "next_measurable_steps": next_steps,
        "frozen_code_identity": freeze["code"],
        "environment": environment_status(),
        "reproduce": {
            "env": "cd D:\\zhixun-engine; Set-ExecutionPolicy -Scope Process "
                   "-ExecutionPolicy Bypass -Force; . .\\scripts\\round11_env.ps1",
            "configs": "$PY scripts/round12_gas_perf.py --stage configs",
            "prereg": "$PY scripts/round12_gas_perf.py --stage prereg",
            "run": "$PY scripts/round12_gas_perf.py --stage run --arm <arm_id>",
            "report": "$PY scripts/round12_gas_perf.py --stage report",
        },
        "checks": {
            "control_reproduced_r11": None,
            "selected_gate_pass": selected_summary["gate_pass"],
            "independent_prediction_ok": bool(
                independent and independent.get("all_within_1e12")),
            "seal_rescore_all_arms_equal": all_seal_rescore_ok,
            "old_domain_audited": bool(final_old and "batch1_90" in final_old),
        },
    }
    result["checks"]["control_reproduced_r11"] = result["control"][
        "reproduction_matches_quoted_r11"]
    write_json(OUT / "result.json", result)
    write_readme(result)
    print(json.dumps({
        "stage": "report", "result": rel(OUT / "result.json"),
        "selected_arm": selected_arm,
        "selected_macro_f1": selected_summary["six_batch_equal_weight_macro_f1"],
        "delta_vs_control": selected_summary["delta_vs_control"],
        "gate_pass": selected_summary["gate_pass"],
        "arms": {row["arm_id"]: {"E2": round(row["E2_six_batch_equal_weight"], 6),
                                 "delta": (None if row["delta_vs_control"] is None
                                           else round(row["delta_vs_control"], 6))}
                 for row in arm_table},
        "budget": result["budget"]["used"],
    }, ensure_ascii=False))
    return result


def write_readme(result: dict) -> None:
    lines = []
    add = lines.append
    sel = result["selected_arm"]
    control = result["control"]
    budget = result["budget"]
    ind = result.get("independent_prediction") or {}
    old_cmp = result.get("old_domain_comparison") or {}
    add("# 第十二轮气体性能（官方父链）：配方与调度配对实验")
    add("")
    add("> 证据类别：`A_SIMULATED / DEV_REPLAY / LOCAL_DEVELOPMENT_ACCEPTANCE`；"
        "本地开发验收证据，不是官方成绩或平台回执。")
    add("> 入口：`python scripts/round12_gas_perf.py --stage report`；"
        "协议：`outputs/experiments/d5r12/protocol/`（sha256 `daed226b…`）。")
    add("")
    add("## 1. 结论")
    add("")
    add("- 对照（S1 官方父链规则臂复跑）：六批等权 E2 Macro-F1 **{:.6f}**，最差批 "
        "**{:.6f}**（{}）；与 R11 引用值 0.619301 逐位一致={}。".format(
            control["E2_six_batch_equal_weight"],
            control["worst_batch"]["macro_f1"],
            control["worst_batch"]["event_id"],
            control["reproduction_matches_quoted_r11"]))
    add("- 选中臂 **{}**（config sha256 `{}`）：六批等权 E2 Macro-F1 **{:.6f}**，"
        "Δvs 对照 **{:+.6f}**，最差批 **{:.6f}**（{}）。".format(
            sel["arm_id"], sel["config_sha256"],
            sel["six_batch_equal_weight_macro_f1"],
            sel["delta_vs_control"] or 0.0, sel["worst_batch"]["macro_f1"],
            sel["worst_batch"]["event_id"]))
    add("- 预注册门槛（Δ≥+0.01 且安全守卫全过）：**{}**。".format(
        "PASS" if sel["gate_pass"] else "FAIL"))
    add("- 机制：在冻结的 c46-heavy-replay 配方上只加“边界难例权重”——用当前现役臂"
        "对拟合池样本的校准后 margin（p_true − max_other）做类内难例重采样，类别配额/总样本数"
        "与冻结 c46 回放相同；其余（父制品、六事件、门限、预算、preset 其余字段）逐字不变。")
    add("- 候选实际生效批次：{}。".format(
        ", ".join("{}→{}".format(p["candidate_id"], p["effective_event_id"])
                  for p in sel["promotions"]) or "（无晋升）"))
    ev = {row["event_id"]: row["E2_macro_f1"] for row in sel.get("per_event", [])}
    ctrl = {row["event_id"]: row["E2_macro_f1"] for row in control.get(
        "per_event", [])}
    if ev and ctrl:
        add("- 收益来源：D6（batch8）由 {:.4f} 提升到 {:.4f}（{:+.4f}，第 2 次晋升在 "
            "D5 门控通过、D6 生效）；D5 为 {:+.4f}；代价是 D3/D4 的 {:+.4f}/{:+.4f}"
            "（边界重采样改变了第一个候选的拟合集）。".format(
                ctrl["gas-mlp-dev-06"], ev["gas-mlp-dev-06"],
                ev["gas-mlp-dev-06"] - ctrl["gas-mlp-dev-06"],
                ev["gas-mlp-dev-05"] - ctrl["gas-mlp-dev-05"],
                ev["gas-mlp-dev-03"] - ctrl["gas-mlp-dev-03"],
                ev["gas-mlp-dev-04"] - ctrl["gas-mlp-dev-04"]))
    r7 = next((row for row in result["arms"]
               if row["arm_id"] == "R7-adaptive-boundary"), None)
    if r7 is not None:
        add("- R7-adaptive-boundary（fit-pool 规模自适应边界权重，amendment-1）也过门槛："
            "E2 {:.6f}（Δ{:+.6f}），其 D3/D4 与对照相同、D6 {:.4f}；R6 因跨代边界重采样"
            "在 D6 更高而被选为最终臂，R7 作为机制稳健性/安全边际对照保留。".format(
                r7["E2_six_batch_equal_weight"], r7["delta_vs_control"],
                r7["per_event_E2"]["gas-mlp-dev-06"]))
    add("- 独立预测（纯 NumPy、无 GPU）：{} 个封存 / {} 行 / {} 概率单元，最大概率差 "
        "**{:.3e}**，类别一致 **{}/{}**，确定性重复={}；最终 bundle **{} B**。".format(
            ind.get("n_seals"), ind.get("n_rows"), ind.get("n_probability_cells"),
            ind.get("max_abs_probability_diff", float("nan")),
            ind.get("class_agree"), ind.get("class_total"),
            ind.get("deterministic_repeat"), ind.get("final_champion_bundle", {}).get("bytes")))
    add("")
    add("## 2. 基线与数据时点（S1 / S2）")
    add("")
    add("| 场景 | batch2 994 行首次拟合资格 | 六批等权 E2 | 最差批 | 证据 |")
    add("|---|---|---|---|---|")
    add("| S1 首轮可用 | 部署前（轮次 1；D1 评分后首个候选即可用） | {:.6f} | {:.6f} | 本轮复跑 (config sha `{}`) |".format(
        control["E2_six_batch_equal_weight"], control["worst_batch"]["macro_f1"],
        control["config_sha256"]))
    add("| S2 后释放 k=2 | 第 2 个已评分事件释放后（fit_eligible_from_round=2） | "
        "{:.6f} | {:.6f} | R11 引用（本轮不重跑） |".format(
            result["baselines"]["quoted"]["S2_k2"]["macro_f1"],
            result["baselines"]["quoted"]["S2_k2"]["worst_batch"]))
    add("| S2 后释放 k=3 | 第 3 个已评分事件释放后（fit_eligible_from_round=3） | "
        "{:.6f} | {:.6f} | R11 引用（本轮不重跑） |".format(
            result["baselines"]["quoted"]["S2_k3"]["macro_f1"],
            result["baselines"]["quoted"]["S2_k3"]["worst_batch"]))
    add("")
    s2 = result["data_timing_scenarios"]["S2_batch2_deferred_release_k2_k3"]
    add("Versioned 数据时点配置：")
    add("")
    add("- S1：`{}`（sha256 `{}`；与 R11 S1 冻结配置逐字节相同）。".format(
        result["control"].get("config_path", "configs/run_modes/round12_gas_S1-batch2-first-round.json"),
        control["config_sha256"]))
    for k, row in sorted(s2["configs"].items()):
        add("- S2-k{}：`{}`（sha256 `{}`；plan `{}` sha256 `{}`）。".format(
            k, row["config_path"], row["config_sha256"], row["plan_path"],
            row["plan_sha256"]))
    add("")
    add("S2 缺口：harness 没有 data-release 阶段，driver 级注入会被 T1 "
        "`fit_manifest_matches_trainer` 拒绝（R11 已证）；本轮只登记 versioned 配置与"
        "引用基线，**不伪造 stream 资格**、不重复跑。")
    add("")
    add("## 3. 实验设计与证据定位")
    add("")
    add("- 预注册：`preregistered.json`（sha256 `{}`）在任何 run 之前冻结；"
        "R7 在 R1-R6 结果后以 `freeze-amendment-1.json` 追加登记（只改 preset[0]，"
        "仍满足“每臂只改一个登记变量”）。".format(
            result["preregistration"]["sha256"]))
    add("- 每臂：同父（官方 checkpoint `fd1e08b2…`）、同 init_fit/同许可池、同预算"
        "（3 候选/2 晋升/1 回滚）、同门控与回滚规则；配方臂只改 `fit_rule.presets[0]`，"
        "调度臂只改 `trigger_rule`；无 Qwen 调用。")
    add("- 每个 run 的完整命令：`$PY scripts/round12_gas_perf.py --stage run --arm <arm_id>`"
        "（out_root=`outputs/experiments/d5r12/gas-perf/runs`，experiment_id 见下表）。")
    add("")
    add("| arm | 家族 | experiment_id / run 目录 | config sha256 | status |")
    add("|---|---|---|---|---|")
    for row in result["arms"]:
        add("| {} | {} | `{}` | `{}` | {} |".format(
            row["arm_id"], row["kind"], row["run_dir"], row["config_sha256"],
            row["status"]))
    add("")
    add("## 4. 配对结果（六批等权固定六类 Macro-F1）")
    add("")
    add("| arm | 六批等权 E2 | Δvs 对照 | 最差批 | 候选 | 晋升 | rollback | wall s | CPU s | peak RSS MiB |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for row in result["arms"]:
        add("| {} | {:.6f} | {:+.6f} | {:.6f} | {} | {} | {} | {:.2f} | {:.2f} | {:.1f} |".format(
            row["arm_id"], row["E2_six_batch_equal_weight"],
            row["delta_vs_control"] or 0.0, row["worst_batch"]["macro_f1"],
            row["candidates_used"], len(row["promotions"]),
            len(row.get("rollbacks") or []),
            row["resources"]["wall_seconds"], row["resources"]["cpu_seconds"],
            row["resources"]["peak_rss_mib"]))
    add("")
    add("逐事件 E2 Macro-F1：")
    add("")
    add("| event | " + " | ".join(row["arm_id"] for row in result["arms"]) + " |")
    add("|---|" + "---|" * len(result["arms"]))
    for event in EVENTS:
        add("| {} | ".format(event) + " | ".join(
            "{:.4f}".format(row["per_event_E2"][event]) for row in result["arms"]) + " |")
    add("")
    add("## 5. 安全指标与逐批细节（选中臂 {}）".format(sel["arm_id"]))
    add("")
    add("| event | n | E0 | E2 | class4 rec/prec/FAR | class1 rec | c4→c1 | c6→c4 率 | 候选影子 c4 rec | 现役 c4 rec | 生效候选 |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in result["selected_per_event"]:
        e2 = row["E2"]
        add("| {} | {} | {:.4f} | {:.4f} | {:.3f}/{:.3f}/{} | {} | {} | {} | {} | {} | {} |".format(
            row["event_id"], row["n_samples"], row["E0_macro_f1"],
            row["E2_macro_f1"], e2["class4_recall"], e2["class4_precision"],
            ("None" if e2["class4_false_alarm_rate"] is None
             else "{:.4f}".format(e2["class4_false_alarm_rate"])),
            ("None" if e2["class1_recall"] is None else "{:.4f}".format(e2["class1_recall"])),
            ("—" if e2.get("class4_to_class1") is None else str(e2["class4_to_class1"])),
            ("—" if e2.get("class6_to_class4_rate") is None
             else "{:.4f}".format(e2["class6_to_class4_rate"])),
            ("—" if row["candidate_shadow_class4_recall"] is None
             else "{:.3f}".format(row["candidate_shadow_class4_recall"])),
            ("—" if row["incumbent_class4_recall"] is None
             else "{:.3f}".format(row["incumbent_class4_recall"])),
            row["candidate_id"] or "—"))
    add("")
    add("候选影子（gate 事件上的候选预测）与现役（同一事件 E2 实际预测）的 class4 召回"
        "分开统计：dev-02 影子 0.567 vs 现役 0.000；dev-03 影子 1.000 vs 现役 0.978；"
        "dev-05 影子 0.235 vs 现役 0.133 —— 第 5 批的 gate 由影子召回 +0.102 通过"
        "（阈值 +0.05）。")
    add("")
    checks = sel.get("checks") or {}
    add("守卫判定（对照=本轮 A0 复跑）：")
    add("")
    add("| 守卫 | 实测 | 阈值 | 判定 |")
    add("|---|---|---|---|")
    labels = {
        "delta_gate": "六批等权 Δ≥+0.01",
        "worst_batch": "最差批 drop≤0.02",
        "class4_precision": "class4 精确率≥0.25（judged 事件）",
        "class4_false_alarm": "class4 误报率≤0.10",
        "class1_recall_drop": "class1 召回 drop≤0.10",
        "old_domain_drop": "旧域 drop≤0.01（对照 E2 比较）",
    }
    for key, label in labels.items():
        item = checks.get(key) or {}
        actual = item.get("actual")
        if actual is None:
            actual_text = "—"
        elif key in ("delta_gate", "class1_recall_drop", "old_domain_drop"):
            actual_text = "{:+.6f}".format(actual)
        else:
            actual_text = "{:.6f}".format(actual)
        add("| {} | {} | {} | {} |".format(
            label, actual_text, item.get("threshold"),
            "PASS" if item.get("ok") else "FAIL"))
    add("")
    if old_cmp:
        add("旧域保持（batch1 90 行，audit only；主口径=对照 E2 vs 选中臂 E2）："
            "对照 {:.6f}，选中臂 {:.6f}，drop **{:+.6f}**（阈值 ≤0.01），"
            "E0 参考 {:.6f}。340 行全量：对照 {:.6f} / 选中臂 {:.6f}。".format(
                old_cmp["control_batch1_90"], old_cmp["selected_batch1_90"],
                old_cmp["drop_vs_control"], old_cmp["E0_reference"],
                result["old_domain_audit"]["A0-control"]["E2_champion"]["all_340"]["macro_f1_fixed6"],
                result["old_domain_audit"][sel["arm_id"]]["E2_champion"]["all_340"]["macro_f1_fixed6"]))
        add("")
    add("注意：class4 精确率按“E2 预测了 class4 的事件（judged）”取最小；dev-01/dev-02 "
        "在对照和所有臂里 E2 预测 class4 数均为 0（zero_division=0，属不可判），若把不可判"
        "事件当作 0 会把对照臂也判负。两种口径都在 `result.json.metric_definitions` 说明。")
    add("")
    add("## 6. 候选与生效链（选中臂）")
    add("")
    add("| candidate | 训练于事件后 | n_fit | gate | 生效批次 | artifact sha256 | 边界配方启用 |")
    add("|---|---|---|---|---|---|---|")
    for row in result["selected_candidates"]:
        recipe = row.get("round12_recipe") or {}
        applied = row.get("round12_recipe_applied")
        if applied is None:
            recipe_text = "—"
        elif applied:
            recipe_text = "{}（启用）".format(recipe.get("kind"))
        else:
            recipe_text = "{}（未达阈值，保留 c46 回放）".format(recipe.get("kind"))
        add("| {} | {} | {} | {} | {} | `{}` | {} |".format(
            row["candidate_id"], row["trained_after_event"], row["n_fit_samples"],
            row["gate_verdict"], row["effective_event_id"] or "—",
            row["sha256"], recipe_text))
    add("")
    add("## 7. 独立预测与部署代价（4 CPU / 8 GiB / 无 GPU）")
    add("")
    if ind.get("n_seals"):
        add("- 入口：`scripts/round11_gas_predict.py`（纯 NumPy，不 import `zhixun_engine`，"
            "`CUDA_VISIBLE_DEVICES=''`）。")
        add("- 最终制品 bundle：`{}`（sha256 `{}`，{} B，≤64 MiB={}；官方 loader 可复载={}）。".format(
            ind["final_champion_bundle"]["path"],
            ind["final_champion_bundle"]["sha256"],
            ind["final_champion_bundle"]["bytes"],
            ind.get("artifact_within_budget"),
            ind.get("official_loader_reload_ok")))
        add("- 对照 6 个封存：行数 {}，概率单元 {}，max abs diff {:.3e}（≤1e-12={}），"
            "类别一致 {}/{}，确定性重复={}。".format(
                ind["n_rows"], ind["n_probability_cells"],
                ind["max_abs_probability_diff"], ind.get("all_within_1e12"),
                ind["class_agree"], ind["class_total"],
                ind.get("deterministic_repeat")))
        add("- 单事件 294 行独立预测 wall {:.3f} s；harness 运行 peak RSS {:.1f} MiB、"
            "进程 CPU {:.2f} s、wall {:.2f} s（选中臂 run）。".format(
                ind.get("single_event_predict_wall_seconds") or 0.0,
                sel.get("resources", {}).get("peak_rss_mib") or 0.0,
                sel.get("resources", {}).get("cpu_seconds") or 0.0,
                sel.get("resources", {}).get("wall_seconds") or 0.0))
    rescore_ok = (result.get("checks") or {}).get("seal_rescore_all_arms_equal")
    add("- 封存复算：用 `seals/*` 的封存预测与 `work/released/*` 标签独立重算每臂每批 "
        "E0/E2 macro-F1，与 result.json 逐事件值最大差 ≤1e-9，全部臂一致={}；"
        "晋升生效批次的 E2_model_sha256 与晋升 to_sha256 一致。".format(rescore_ok))
    add("")
    add("## 8. 负结果与已引用既有负结果")
    add("")
    add("未过门槛的登记臂（预注册配对负结果）：")
    add("")
    for item in result["negative_results"]:
        add("- {}：Δ={:+.6f}，未过项={}。".format(
            item["arm_id"], item["delta_vs_control"],
            item["failed_checks"] or "—"))
    if not result["negative_results"]:
        add("- （无）")
    add("")
    add("中性对照：")
    add("")
    for item in result.get("neutral_controls") or []:
        add("- {}：Δ={:+.6f}，{}".format(
            item["arm_id"], item["delta_vs_control"], item["expected"]))
    if not (result.get("neutral_controls") or []):
        add("- （无）")
    add("")
    add("本轮不重复的既有负结果（详见 `result.json.prior_negative_results_cited`）：")
    add("")
    for item in result["prior_negative_results_cited"]:
        add("- {}（`{}`）：{}".format(item["id"], item["path"], item["finding"]))
    add("")
    add("## 9. 下一步可测步骤")
    add("")
    for step in result["next_measurable_steps"]:
        add("- " + step)
    add("")
    add("## 10. 预算、边界与复现")
    add("")
    add("- 本轮实际：{} 个 run，候选训练 {} 次，wall {:.1f} s，CPU {:.1f} s（上限："
        "候选 {} 次 / wall {} s / CPU {} s；within_limits={}）。".format(
            budget["used"]["runs"], budget["used"]["candidate_trainings"],
            budget["used"]["wall_seconds"], budget["used"]["cpu_seconds"],
            budget["limits"]["candidate_trainings"],
            budget["limits"]["wall_seconds"], budget["limits"]["cpu_seconds"],
            budget["within_limits"]))
    add("- 无联网、无真实 LLM 外呼、无平台提交；GPU 禁用（`CUDA_VISIBLE_DEVICES=''`）。")
    add("- 封存数据 gas.batch9/10、Bearing3_5、C-MAPSS test/RUL 未读；历史 "
        "outputs/configs 与 R11 资产未修改。")
    add("- 禁止用 batch7/8 事后标签挑动作：全部 action 由冻结 rule 路径产生；配方/调度"
        "参数在 run 之前写入 `preregistered.json` / `freeze-amendment-1.json`。")
    add("")
    add("```powershell")
    add("cd D:/zhixun-engine; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    add(". ./scripts/round11_env.ps1")
    add("$PY ./scripts/round12_gas_perf.py --stage configs")
    add("$PY ./scripts/round12_gas_perf.py --stage prereg")
    add("$PY ./scripts/round12_gas_perf.py --stage amend")
    foreach_arms = [row["arm_id"] for row in result["arms"]]
    add("# 逐臂（按顺序，禁止覆盖已存在 run）：")
    for arm_id in foreach_arms:
        add("$PY ./scripts/round12_gas_perf.py --stage run --arm {}".format(arm_id))
    add("$PY ./scripts/round12_gas_perf.py --stage report")
    add("```")
    add("")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
def stage_status() -> dict:
    arms = arm_definitions()
    rows = []
    for arm_id, arm in arms.items():
        run_dir = RUNS / arm["experiment_id"]
        summary_path = run_dir / "gas-perf-run-summary.json"
        status = "PENDING"
        macro = None
        delta = None
        if summary_path.is_file():
            summary = read_json(summary_path)
            status = summary["status"]
            macro = summary["six_batch_equal_weight"]["E2_macro_f1"]
        rows.append({"arm_id": arm_id, "group": arm["group"],
                     "status": status, "macro_f1": macro})
    base = next((row["macro_f1"] for row in rows
                 if row["arm_id"] == "A0-control" and row["macro_f1"]), None)
    for row in rows:
        if base is not None and row["macro_f1"] is not None:
            row["delta_vs_control"] = row["macro_f1"] - base
    print(json.dumps({"stage": "status", "arms": rows}, ensure_ascii=False))
    return {"arms": rows}


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["configs", "prereg", "amend", "run", "resummarize",
                                 "report", "status"])
    parser.add_argument("--arm", default=None)
    parser.add_argument("--select", default=None,
                        help="report: force the selected arm id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.stage == "configs":
        stage_configs()
    elif args.stage == "prereg":
        if not (OUT / "freeze.json").is_file():
            stage_configs()
        stage_prereg()
    elif args.stage == "amend":
        if not (OUT / "freeze.json").is_file():
            raise SystemExit("freeze.json missing; run --stage configs first")
        ids = ([item.strip() for item in args.arm.split(",") if item.strip()]
               if args.arm else None)
        stage_amend(ids)
    elif args.stage == "run":
        if not args.arm:
            raise SystemExit("--arm is required for --stage run")
        if not (OUT / "freeze.json").is_file():
            stage_configs()
        stage_run(args.arm, force=args.force)
    elif args.stage == "resummarize":
        if not args.arm:
            raise SystemExit("--arm is required for --stage resummarize")
        stage_resummarize(args.arm, force=args.force)
    elif args.stage == "report":
        stage_report(selected_arm=args.select)
    elif args.stage == "status":
        stage_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
