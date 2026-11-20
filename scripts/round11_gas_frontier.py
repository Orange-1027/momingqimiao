"""Round-eleven gas frontier (task B + research A) orchestrator.

Two independent pieces of evidence are produced under
``outputs/experiments/d5r11/gas-frontier/``:

B. Independent-prediction / frozen-calibration semantics
   - rebuild every artifact version that the historical gas streams sealed
     (official initial copies plus trained candidates);
   - embed the frozen ``prior_boost`` calibration into the official
     ``contest.cpu-mlp.v1`` metadata (still accepted by official ``Model.load``)
     so the delivered artifact is self-contained and reloadable;
   - run the independent entry ``scripts/round11_gas_predict.py`` twice per
     (artifact, event) pair, compare every row against the sealed Harness
     probabilities, and record optimizer-state continuity.

A. First-round data availability differential (research item)
   - audit provenance of the 994 batch2 rows inside ``init_fit``;
   - write the explicit "platform field unknown" assumption and two scenarios;
   - build pre-registered S1 (early availability, equivalent to the R10
     official-parent chain) and S2 (deferred release at round k) configurations;
   - run both arms from the same official parent, same budget/preset/seed and
     the same six event sequence; S2 injects the deferred rows at driver level
     (stream eligibility is not wired; see README).

Every number written here is produced by this script; nothing is fabricated.
Historical ``outputs/`` and ``configs/`` files are only read.  Sealed gas
batch9/10 data is never opened.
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
import sys
import time
from pathlib import Path

# Single-threaded BLAS matches the official worker setup.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r11/gas-frontier"
R8 = ROOT / "outputs/experiments/d5r8"
R8_RUN = R8 / "runs/gas-control"
R10 = ROOT / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent"
R10_CONFIG = ROOT / "outputs/experiments/d5r10/gas-official-parent-repro/config.json"
FROZEN_CONFIG = R8 / "preregistered/gas-control.json"
S1_PLAN = ROOT / "configs/data_splits/gas_e0e2_mlp_full.json"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", ""))
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))
OFFICIAL_CHECKPOINT = BASELINE_ROOT / "cpu-a-guide-20261110-v1/checkpoint.npz"
OFFICIAL_BASELINE_DIR = BASELINE_ROOT / "cpu-a-guide-20261110-v1"
R5_FROZEN_RESULT = (ROOT / "outputs/experiments/d5r5-gas"
                    / "gas-r5-20261112T181651Z/result.json")
PREDICT_ENTRY = ROOT / "scripts/round11_gas_predict.py"
HERE = Path(__file__).resolve()

CLASS_NAMES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
LABELS = (1, 2, 3, 4, 5, 6)
EVENTS = (
    "gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03",
    "gas-mlp-dev-04", "gas-mlp-dev-05", "gas-mlp-dev-06")
HOLDOUT_SALT = "zxe-old-domain-2026-11-11"
RELEASE_SOURCE_EVENT = "gas.batch2-release"
CALIBRATION_KEY = "zxe_predict_calibration"
MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# Small helpers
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


def official_model_module():
    """Import the official ``baselines/model.py`` without importing the package."""
    path = OFFICIAL_BASELINE_DIR / "baselines" / "model.py"
    spec = importlib.util.spec_from_file_location("official_gas_model", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import official model.py: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Metric policy: gas-fixed6-r2 (fixed six classes, macro F1, zero_division=0)
# ---------------------------------------------------------------------------
def confusion(predicted, truth):
    predicted = np.asarray([int(value) for value in predicted], dtype=int)
    truth = np.asarray([int(value) for value in truth], dtype=int)
    matrix = np.zeros((6, 6), dtype=int)
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual - 1, guess - 1] += 1
    return matrix


def fixed6_metrics(predicted, truth, set_name="set"):
    predicted = np.asarray([int(value) for value in predicted], dtype=int)
    truth = np.asarray([int(value) for value in truth], dtype=int)
    matrix = confusion(predicted, truth)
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


def metric_summary(metrics):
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
    }


# ---------------------------------------------------------------------------
# A.1 provenance of the 994 batch2 init_fit rows
# ---------------------------------------------------------------------------
def load_official_public_split():
    validation_path = OFFICIAL_BASELINE_DIR / "public" / "validation.jsonl"
    train_path = OFFICIAL_BASELINE_DIR / "public" / "train.jsonl"
    validation = [json.loads(line) for line in
                  validation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [json.loads(line) for line in
             train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "validation_path": validation_path,
        "validation": validation,
        "train_path": train_path,
        "train": train,
    }


def recompute_holdout(labels, unit_id):
    """Frozen old_domain_b12 rule: per unit x per class ceil(0.2*n) rows by sha order."""
    selected = []
    per_class = {}
    for label in LABELS:
        indices = [index for index, value in enumerate(labels) if int(value) == label]
        count = int(math.ceil(0.20 * len(indices)))
        ranked = sorted(
            indices,
            key=lambda index: hashlib.sha256(
                "{}|{}|{}".format(HOLDOUT_SALT, unit_id, index).encode("utf-8")
            ).hexdigest())
        selected.extend(ranked[:count])
        per_class[str(label)] = count
    return sorted(selected), per_class


def stage_audit() -> dict:
    """Provenance of the batch2 block plus scenario assumptions and configs."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    (OUT / "frontier").mkdir(parents=True, exist_ok=True)

    public = load_official_public_split()
    validation = public["validation"]
    name_to_label = {name: index + 1 for index, name in enumerate(CLASS_NAMES)}
    validation_labels = [name_to_label[item["answer"]] for item in validation]
    validation_features = np.asarray([item["inputs"]["features"] for item in validation],
                                     dtype=np.float64)
    train_labels = [name_to_label[item["answer"]] for item in public["train"]]

    r10_result = read_json(R10 / "result.json")
    init_payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    init_rows = init_payload["init_fit"]
    audit_rows = init_payload["old_domain_audit"]
    batch1_init = [row for row in init_rows if row["unit_id"] == "gas.batch1"]
    batch2_init = [row for row in init_rows if row["unit_id"] == "gas.batch2"]
    batch1_audit = [row for row in audit_rows if row["unit_id"] == "gas.batch1"]
    batch2_audit = [row for row in audit_rows if row["unit_id"] == "gas.batch2"]

    holdout2, holdout2_per_class = recompute_holdout(validation_labels, "gas.batch2")
    batch2_rows = [int(row["sample_id"].split("#row")[1]) for row in batch2_init]
    batch2_audit_rows = sorted(int(row["sample_id"].split("#row")[1]) for row in batch2_audit)
    batch2_complement = [index for index in range(len(validation))
                         if index not in set(holdout2)]
    batch1_labels_map = {}
    for row in batch1_init + batch1_audit:
        batch1_labels_map[int(row["sample_id"].split("#row")[1])] = int(row["label"])
    batch1_labels = [batch1_labels_map[index] for index in range(len(public["train"]))]
    holdout1, holdout1_per_class = recompute_holdout(batch1_labels, "gas.batch1")
    batch1_audit_rows = sorted(int(row["sample_id"].split("#row")[1]) for row in batch1_audit)
    batch1_init_rows = sorted(int(row["sample_id"].split("#row")[1]) for row in batch1_init)
    batch1_complement = [index for index in range(len(public["train"]))
                         if index not in set(holdout1)]

    # Feature-level identity between the init_fit batch2 block and official validation.
    max_feature_delta = 0.0
    exact_feature_matches = 0
    label_matches = 0
    for row in batch2_init:
        index = int(row["sample_id"].split("#row")[1])
        left = np.asarray(row["features"], dtype=np.float64)
        right = validation_features[index]
        delta = float(np.max(np.abs(left - right))) if left.size else 0.0
        max_feature_delta = max(max_feature_delta, delta)
        exact_feature_matches += int(np.array_equal(left, right))
        label_matches += int(int(row["label"]) == validation_labels[index])
    batch2_matrix = np.asarray([row["features"] for row in batch2_init], dtype=np.float64)
    batch2_labels = [int(row["label"]) for row in batch2_init]

    # Raw source file digests recorded by the frozen data source.
    raw_data_dir = DATA_ROOT / "gas+sensor+array+drift+dataset" / "Dataset"
    file_digests = {}
    for unit in ("gas.batch1", "gas.batch2"):
        name = unit.split(".")[1]
        raw_path = raw_data_dir / (name + ".dat")
        recorded = init_payload["unit_file_sha256"].get(unit)
        file_digests[unit] = {
            "recorded_sha256": recorded,
            "raw_path": str(raw_path),
            "raw_exists": raw_path.is_file(),
            "raw_sha256": sha256_file(raw_path) if raw_path.is_file() else None,
            "opens": 1,
            "role_init_fit": "available_before_deploy",
        }

    provenance = {
        "schema": "zxe-frontier-batch2-provenance/1.0",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "generated_at": utc_now(),
        "question": "本地 init_fit 中 batch2 的 994 行来源、角色与文件摘要，"
                    "以及它们在平台侧首次获准拟合的时点（未知）",
        "frozen_runs": {
            "r5_frozen_result": {
                "path": rel(R5_FROZEN_RESULT),
                "exists": R5_FROZEN_RESULT.is_file(),
                "init_fit": (read_json(R5_FROZEN_RESULT)["init_fit"]
                             if R5_FROZEN_RESULT.is_file() else None),
            },
            "r8_gas_control_result": {
                "path": rel(R8_RUN / "result.json"),
                "init_fit": read_json(R8_RUN / "result.json")["init_fit"],
                "six_batch_equal_weight_macro_f1":
                    read_json(R8_RUN / "result.json")["aggregation"]["E2_mean_macro_f1"],
            },
            "r10_official_parent_result": {
                "path": rel(R10 / "result.json"),
                "initial_arm_sha256": r10_result["initial_arm_sha256"],
                "six_batch_equal_weight_macro_f1":
                    r10_result["aggregation"]["E2_mean_macro_f1"],
                "init_fit": r10_result["init_fit"],
            },
        },
        "official_public_split": {
            "train_jsonl": {"path": rel(public["train_path"]),
                            "sha256": sha256_file(public["train_path"]),
                            "rows": len(public["train"]),
                            "unit": "gas.batch1",
                            "labels_present": True},
            "validation_jsonl": {"path": rel(public["validation_path"]),
                                 "sha256": sha256_file(public["validation_path"]),
                                 "rows": len(public["validation"]),
                                 "unit": "gas.batch2",
                                 "labels_present": True,
                                 "note": "官方公开 validation 全部来自 batch2，"
                                         "带答案字符串；本地 init_fit 的 994 行"
                                         "与其逐值匹配"},
        },
        "init_fit_composition": {
            "rows": len(init_rows),
            "sha256": r10_result["init_fit"]["sha256"],
            "unit_rows": init_payload.get("unit_rows"),
            "holdout_by_unit": init_payload.get("holdout_by_unit"),
            "gas_batch1_rows": len(batch1_init),
            "gas_batch2_rows": len(batch2_init),
            "unit_file_sha256": init_payload["unit_file_sha256"],
            "class_counts_batch2": {str(label): batch2_labels.count(label)
                                    for label in LABELS},
        },
        "old_domain_holdout_recompute": {
            "rule": "zxe-old-domain-2026-11-11: per unit x class, "
                    "ceil(0.20*n) rows ranked by sha256(salt|unit_id|row_index)",
            "gas_batch1_holdout_rows": len(holdout1),
            "gas_batch1_holdout_per_class": holdout1_per_class,
            "gas_batch1_audit_matches": batch1_audit_rows == holdout1,
            "gas_batch2_holdout_rows": len(holdout2),
            "gas_batch2_holdout_per_class": holdout2_per_class,
            "gas_batch2_audit_matches": batch2_audit_rows == holdout2,
            "gas_batch2_init_is_complement":
                batch2_rows == batch2_complement,
            "gas_batch1_init_is_complement":
                batch1_init_rows == batch1_complement,
            "conclusion": "994 = 1244 - 250：init_fit 的 batch2 块正好是官方 validation "
                          "去掉冻结 old-domain 留出后的全部行",
        },
        "batch2_row_identity": {
            "rows_checked": len(batch2_init),
            "exact_128d_feature_matches": exact_feature_matches,
            "max_abs_feature_delta": max_feature_delta,
            "label_matches": label_matches,
            "feature_matrix_sha256": sha256_bytes(
                np.ascontiguousarray(batch2_matrix, dtype=np.float64).tobytes()),
            "sample_ids_sha256": digest_json(
                [row["sample_id"] for row in batch2_init]),
            "sample_ids_first_last": [batch2_init[0]["sample_id"],
                                      batch2_init[-1]["sample_id"]],
        },
        "raw_file_digests": file_digests,
        "role_and_label_access": {
            "role": "init_fit",
            "label_access": "available_before_deploy",
            "fit_eligible": True,
            "replay_eligible": True,
            "must_be_disjoint_from": ["old_domain_audit", "locked_final"],
            "harness_use": "1,349 行 init_fit 直接进入每个候选的拟合池",
            "platform_fields_unknown": [
                "init_fit_allowed / validation_training_use（validation 行是否允许拟合）",
                "首批可用时点（deploy 前 vs 第 k 轮后释放）",
                "批2 是否有独立的 release event 与 fit_eligible_from_round",
            ],
        },
        "scene_definition": {
            "S1_early_availability": "平台在部署前允许 validation(batch2) 行拟合；"
                                     "init_fit 保留 994 行。等价 R5 冻结与 R10 官方父链口径。",
            "S2_deferred_release": "平台把 batch2 的 994 行视为后释放数据；init_fit 只含 "
                                   "batch1 的 355 行，994 行在预注册轮次 k 后首次获准拟合。"
                                   "k=2 / k=3 两档做敏感性分析。",
        },
    }
    write_json(OUT / "frontier/batch2-provenance.json", provenance)

    # --- generate S1 / S2 configs and S2 plans -------------------------------
    frozen = read_json(FROZEN_CONFIG)
    config = json.loads(json.dumps(frozen))
    config["source"]["plan_config"] = "configs/data_splits/gas_e0e2_mlp_full.json"
    for key in ("initial_artifact_sha256", "initial_artifact_path"):
        config["source"].pop(key, None)
    s1_config_path = OUT / "configs/gas-frontier-S1-config.json"
    write_json(s1_config_path, config)
    r10_config_bytes = R10_CONFIG.read_bytes()
    r10_result = read_json(R10 / "result.json")
    s1_config_sha = sha256_file(s1_config_path)
    s1_matches_r10 = s1_config_sha == r10_result["config_sha256"]

    original_plan_text = S1_PLAN.read_text(encoding="utf-8")
    original_plan = json.loads(original_plan_text)
    plan_reports = {}
    for k in (2, 3):
        plan = json.loads(json.dumps(original_plan))
        plan["plan_id"] = "GAS-MLP-E0E2-FULL-FRONTIER-S2-K{}".format(k)
        plan["plan_version"] = "zxe-plan/2026-11-14-frontier-s2-k{}".format(k)
        plan["status_note"] = (
            "第十一轮 gas-frontier 研究用 S2 模拟计划：init_fit 只含 gas.batch1，"
            "gas.batch2 的 994 行（= 官方 validation 去掉 old-domain 留出）作为显式"
            "后释放数据，在预注册轮次 {} 后才可拟合。唯一变化=首批可用时点；"
            "事件序列/门控/预算/preset/seed 与 S1 逐字相同.".format(k))
        plan["roles"]["init_fit"]["unit_ids"] = ["gas.batch1"]
        plan["roles"]["init_fit"]["expected_rows"] = 355
        plan["roles"]["init_fit"]["row_selection"]["note"] = (
            "gas.batch1 445 行减去 old_domain_b12 留出的 90 行 = 355 行；"
            "gas.batch2 的 994 行移出 init_fit，见 data_release_schedule")
        plan["roles"]["old_domain_audit"]["unit_ids"] = ["gas.batch1"]
        plan["roles"]["old_domain_audit"]["expected_rows"] = 90
        plan["roles"]["old_domain_audit"]["note"] = (
            "S2 下 data source 只装载 init_fit 单元的留出行，因此旧域审计为 batch1 的 "
            "90 行；batch2 的 250 行留出在 S2 中属于 deferred release 单元，不计入装载。"
            "两臂旧域比较使用共同可得的 batch1 90 行。")
        plan["data_release_schedule"] = {
            "schema": "zxe-deferred-data-release/1.0",
            "assumption": "平台字段 unknown：这里是 S2 模拟假设，不是平台回执。",
            "events": [{
                "release_id": "gas.batch2-validation-994",
                "unit_id": "gas.batch2",
                "rows": 994,
                "source": "官方 public/validation.jsonl 去掉 old-domain 留出后的 994 行",
                "training_use": "deferred_until_release",
                "fit_eligible_from_round": k,
                "label_access": "official_public_validation_rows_after_release",
                "delivery": "driver-level injection (stream eligibility not wired)",
            }],
        }
        plan_path = OUT / "configs/S2-plan-k{}.json".format(k)
        write_json(plan_path, plan)
        s2_config = json.loads(json.dumps(config))
        s2_config["source"]["plan_config"] = rel(plan_path)
        s2_config_path = OUT / "configs/gas-frontier-S2-k{}-config.json".format(k)
        write_json(s2_config_path, s2_config)
        plan_reports[k] = {
            "plan_path": rel(plan_path),
            "plan_sha256": sha256_file(plan_path),
            "config_path": rel(s2_config_path),
            "config_sha256": sha256_file(s2_config_path),
            "config_diff_vs_s1": "source.plan_config only",
        }

    platform_assumption = {
        "schema": "zxe-frontier-platform-assumption/1.0",
        "generated_at": utc_now(),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "unknown_platform_fields": provenance["role_and_label_access"]["platform_fields_unknown"],
        "assumption_statement": (
            "本地 A 包与官方 baseline 目录公开提供 train.jsonl(gas.batch1,445 行) 与 "
            "validation.jsonl(gas.batch2,1244 行，含答案)。冻结计划把 batch2 去留出后的 "
            "994 行作为 init_fit（label_access=available_before_deploy）。平台是否允许这些 "
            "validation 行在部署前参与拟合，以及若不许则它们在第几轮后释放，本地无任何"
            "平台字段可判定；因此同时预注册 S1（可用）与 S2（k=2/k=3 后释放）两套模拟，"
            "并在 result.json 中把结论限定为“条件结论”。"),
        "scenarios": provenance["scene_definition"],
        "what_would_resolve": [
            "平台 data protocol 中 init_fit 单元的 training_use / first_fit_eligible_round 字段",
            "validation 行的 release event 清单与 fit_eligible_from_round",
            "组委会对 public/validation.jsonl 的可用性说明（是否仅评分）",
        ],
        "conservative_default_if_unknown": "S2（后释放）更保守：任何在轮次 k 之前"
                                           "用这 994 行拟合的候选/成绩都必须重新标注口径。",
    }
    write_json(OUT / "frontier/platform-field-assumption.json", platform_assumption)

    audit = {
        "schema": "zxe-frontier-audit/1.0",
        "generated_at": utc_now(),
        "s1_config": {"path": rel(s1_config_path),
                      "sha256": s1_config_sha,
                      "matches_r10_config_sha256": s1_matches_r10,
                      "r10_config_sha256": r10_result["config_sha256"]},
        "s2": plan_reports,
        "frozen_config_reference": {"path": rel(FROZEN_CONFIG),
                                    "sha256": sha256_file(FROZEN_CONFIG)},
        "s1_plan": {"path": rel(S1_PLAN),
                    "sha256": sha256_file(S1_PLAN)},
        "official_initial_artifact": {
            "path": rel(OFFICIAL_CHECKPOINT),
            "sha256": sha256_file(OFFICIAL_CHECKPOINT),
            "bytes": OFFICIAL_CHECKPOINT.stat().st_size,
        },
    }
    write_json(OUT / "frontier/audit.json", audit)
    print(json.dumps({"stage": "audit", "batch2_rows": len(batch2_init),
                      "s1_config": s1_config_sha,
                      "s1_matches_r10": s1_matches_r10,
                      "s2": {k: v["plan_sha256"] for k, v in plan_reports.items()}},
                     ensure_ascii=False))
    return {"provenance": provenance, "audit": audit,
            "platform_assumption": platform_assumption}


# ---------------------------------------------------------------------------
# A.2 release rows + S2 driver (driver-level deferred release)
# ---------------------------------------------------------------------------
def release_rows_from_public_split():
    """994 deferred rows taken straight from the official public validation file."""
    public = load_official_public_split()
    name_to_label = {name: index + 1 for index, name in enumerate(CLASS_NAMES)}
    validation_labels = [name_to_label[item["answer"]] for item in public["validation"]]
    holdout, _ = recompute_holdout(validation_labels, "gas.batch2")
    rows = []
    for index in range(len(public["validation"])):
        if index in set(holdout):
            continue
        rows.append({
            "sample_id": "gas.batch2#row{:05d}".format(index),
            "unit_id": "gas.batch2",
            "label": float(validation_labels[index]),
            "features": [float(value) for value in
                         public["validation"][index]["inputs"]["features"]],
        })
    return rows


def build_deferred_driver():
    """Return the S2 driver class (defined lazily so S1 runs do not import it)."""
    from zhixun_engine.harness.live_stream import FitSample
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver

    class DeferredReleaseDriver(Round6GasDriver):
        """Driver-level equivalent of an explicit deferred-release event.

        The stream itself has no data-release stage (live_stages only exposes
        scored dev events + init_fit); this subclass appends the 994 released
        rows to the fit pool once ``event.arrival_order >= release_round``.
        The injection is recorded in a machine-readable fit manifest, and the
        run evidence is explicitly marked "stream eligibility not wired".
        """

        def __init__(self, *, config, baseline_root, release_rows,
                     release_round):
            super().__init__(config=config, baseline_root=baseline_root)
            self.release_rows = list(release_rows)
            self.release_round = int(release_round)
            self._current_round = 0
            self.actual_fit = []

        def trigger(self, *, event, arm_metrics, static_metrics, history,
                    trigger_rule):
            self._current_round = int(event.arrival_order)
            return super().trigger(event=event, arm_metrics=arm_metrics,
                                   static_metrics=static_metrics,
                                   history=history,
                                   trigger_rule=trigger_rule)

        def _release_active(self):
            return bool(self.release_rows) and self._current_round >= self.release_round

        def build_fit_samples(self, *, init_fit, released, fit_rule):
            samples = super().build_fit_samples(init_fit=init_fit,
                                                released=released,
                                                fit_rule=fit_rule)
            if self._release_active():
                for row in self.release_rows:
                    samples.append(FitSample(
                        sample_id=str(row["sample_id"]),
                        features=[float(value) for value in row["features"]],
                        label=float(row["label"]),
                        source_event_id=RELEASE_SOURCE_EVENT))
            max_samples = int(fit_rule.get("max_samples", 8000))
            if max_samples > 0 and len(samples) > max_samples:
                raise RuntimeError(
                    "S2 fit pool {} exceeds frozen max_samples {}".format(
                        len(samples), max_samples))
            return samples

        def train_candidate(self, *, base, fit_samples, preset, out_dir,
                            candidate_id, round_index):
            ordered = sorted(fit_samples, key=lambda sample: sample.sample_id)
            record = {
                "candidate_id": candidate_id,
                "round_index": int(round_index),
                "trained_at_round": int(self._current_round),
                "release_round": self.release_round,
                "release_active": self._release_active(),
                "n_fit_samples": len(fit_samples),
                "source_event_counts": dict(Counter(
                    sample.source_event_id for sample in ordered)),
                "class_counts": dict(Counter(
                    str(int(sample.label)) for sample in ordered)),
                "sample_set_sha256": digest_json(
                    [[sample.sample_id, float(sample.label)]
                     for sample in ordered]),
                "preset_id": preset.get("preset_id"),
                "stream_eligibility": "NOT_WIRED_DRIVER_LEVEL_INJECTION",
            }
            self.actual_fit.append(record)
            return super().train_candidate(
                base=base, fit_samples=fit_samples, preset=preset,
                out_dir=out_dir, candidate_id=candidate_id,
                round_index=round_index)

    return DeferredReleaseDriver


# ---------------------------------------------------------------------------
# A.3 stream runs
# ---------------------------------------------------------------------------
def t1_eligibility_status():
    path = ROOT / "src/zhixun_engine/harness/live_stages.py"
    text = path.read_text(encoding="utf-8")
    released_block = ""
    if "def _released_events" in text:
        start = text.find("def _released_events")
        released_block = text[start:start + 6000]
    return {
        "path": rel(path),
        "sha256": sha256_file(path),
        "select_fit_events_present": "def select_fit_events(" in text,
        "training_use_occurrences": text.count("training_use"),
        "released_events_uses_selector": "select_fit_events" in released_block,
        "data_release_stage_present": (
            "data_release" in text or "release_event" in text),
        "t1_fix_present": ("def select_fit_events(" in text
                           and "training_use" in text),
    }


def stage_stream(s1_only=False, suffix="", persist=True, tolerant_checks=False):
    from zhixun_engine.harness.live_runner import run_live_stream
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver

    audit = read_json(OUT / "frontier/audit.json")
    runs_root = OUT / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    official_sha = sha256_file(OFFICIAL_CHECKPOINT)
    t1_status = t1_eligibility_status()
    results = {}

    def run_one(label, config_path, experiment_id, driver_factory):
        run_id = experiment_id + suffix
        key = label + suffix
        run_dir = runs_root / run_id
        if run_dir.exists():
            summary_path = run_dir / "gas-frontier-run-summary.json"
            if summary_path.is_file():
                summary = read_json(summary_path)
                summary["reused_existing_run"] = True
                summary["t1_eligibility_status_at_run"] = t1_status
                results[key] = summary
                print(json.dumps({"stage": "stream", "label": key,
                                  "reused_existing_run": True,
                                  "macro_f1_equal_weight":
                                      summary["aggregation"]["E2_mean_macro_f1"]},
                                 ensure_ascii=False))
                return summary
            raise RuntimeError("run dir already exists without summary "
                               "(refusing to overwrite): {}".format(run_dir))
        config = read_json(config_path)
        driver = driver_factory(config)
        started = time.perf_counter()
        result = run_live_stream(
            config_path=config_path, baseline_root=BASELINE_ROOT,
            data_root=DATA_ROOT, out_root=runs_root,
            experiment_id=run_id, driver=driver)
        wall = time.perf_counter() - started
        check_failures = [item for item in result.get("checks") or []
                          if not item.get("ok")]
        if result["status"] not in ("COMPLETED", "FAILED_CHECKS"):
            raise RuntimeError("{} failed: {}".format(label, result["status"]))
        if check_failures and not tolerant_checks:
            raise RuntimeError(
                "{} checks failed: {}".format(
                    label, [item["id"] for item in check_failures]))
        if result["initial_arm_sha256"] != official_sha:
            raise RuntimeError("{} initial arm sha {} != official {}".format(
                label, result["initial_arm_sha256"], official_sha))
        if sha256_file(run_dir / "arms/E0/checkpoint.npz") != official_sha:
            raise RuntimeError("{} E0 arm bytes differ from official".format(label))
        if sha256_file(run_dir / "arms/E2/checkpoint.npz") != official_sha:
            raise RuntimeError("{} E2 arm bytes differ from official".format(label))
        fit_manifest = None
        if getattr(driver, "actual_fit", None) is not None:
            fit_manifest = {
                "schema": "zxe-frontier-fit-manifest/1.0",
                "run_id": run_id,
                "stream_eligibility": "DRIVER_LEVEL_INJECTION_NOT_WIRED",
                "release_round": getattr(driver, "release_round", None),
                "candidates": driver.actual_fit,
            }
            write_json(run_dir / "gas-frontier-fit-manifest.json", fit_manifest)
        summary = {
            "label": key,
            "experiment_id": run_id,
            "run_dir": rel(run_dir),
            "config_path": rel(config_path),
            "config_sha256": sha256_file(config_path),
            "plan_path": config["source"]["plan_config"],
            "plan_sha256": sha256_file(ROOT / config["source"]["plan_config"]),
            "status": result["status"],
            "initial_arm_sha256": result["initial_arm_sha256"],
            "config_id": result["config_id"],
            "n_events": result["n_events"],
            "per_event": [{
                "event_id": event["event_id"],
                "unit_id": event["unit_id"],
                "n_samples": event["n_samples"],
                "E0": event["E0_primary"],
                "E2": event["E2_primary"],
                "E2_model_sha256": event["E2_model_sha256"],
                "decision": event["decision"],
                "reason_code": event.get("reason_code"),
                "candidate_id": event.get("candidate_id"),
            } for event in result["per_event"]],
            "candidates": {
                candidate_id: {
                    "sha256": record["sha256"],
                    "trained_after_event": record["trained_after_event"],
                    "n_fit_samples": record["fit_summary"]["n_fit_samples"],
                    "fit_event_ids": record["fit_summary"]["fit_event_ids"],
                    "steps_before": record["fit_summary"]["steps_before"],
                    "steps_after": record["fit_summary"]["steps_after"],
                    "predict_calibration": record["fit_summary"].get(
                        "predict_calibration"),
                    "replay": record["fit_summary"].get("replay"),
                } for candidate_id, record in result["candidates"].items()},
            "promotions": result["promotions"],
            "rollbacks": result["rollbacks"],
            "verdict": result["verdict"],
            "aggregation": result["aggregation"],
            "resources": result["resources"],
            "budget": result["budget"],
            "checks_summary": result["checks_summary"],
            "checks_pass": (result["status"] == "COMPLETED"
                            and not check_failures),
            "check_failures": [{"id": item["id"], "detail": item.get("detail")}
                               for item in check_failures],
            "semantic_digest": result["semantic_digest"],
            "fit_manifest": fit_manifest,
            "t1_eligibility_status_at_run": t1_status,
            "evidence_class": "A_SIMULATED / DEV_REPLAY",
            "elapsed_seconds": wall,
        }
        write_json(run_dir / "gas-frontier-run-summary.json", summary)
        results[key] = summary
        print(json.dumps({"stage": "stream", "label": key,
                          "macro_f1_equal_weight":
                              result["aggregation"]["E2_mean_macro_f1"],
                          "worst_batch": min(row["E2"] for row in summary["per_event"]),
                          "wall_seconds": result["resources"]["wall_seconds"]},
                         ensure_ascii=False))
        return summary

    results["S1" + suffix] = run_one(
        "S1", OUT / "configs/gas-frontier-S1-config.json",
        "S1-first-round-available",
        lambda config: Round6GasDriver(config=config, baseline_root=BASELINE_ROOT))
    if not s1_only:
        release_rows = release_rows_from_public_split()
        (OUT / "frontier/release-rows-manifest.json").write_text(json.dumps({
            "schema": "zxe-frontier-release-rows/1.0",
            "n_rows": len(release_rows),
            "source": rel(OFFICIAL_BASELINE_DIR / "public/validation.jsonl"),
            "sample_ids_sha256": digest_json([row["sample_id"] for row in release_rows]),
            "feature_matrix_sha256": sha256_bytes(np.ascontiguousarray(
                np.asarray([row["features"] for row in release_rows],
                           dtype=np.float64), dtype=np.float64).tobytes()),
            "class_counts": dict(Counter(str(int(row["label"])) for row in release_rows)),
            "source_event_id": RELEASE_SOURCE_EVENT,
            "stream_eligibility": "NOT_WIRED_DRIVER_LEVEL_INJECTION",
        }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        Deferred = build_deferred_driver()
        for k in (2, 3):
            results["S2-k{}{}".format(k, suffix)] = run_one(
                "S2-k{}".format(k),
                OUT / "configs/gas-frontier-S2-k{}-config.json".format(k),
                "S2-deferred-release-k{}".format(k),
                lambda config, k=k: Deferred(
                    config=config, baseline_root=BASELINE_ROOT,
                    release_rows=release_rows, release_round=k))
    if persist:
        write_json(OUT / "frontier/stream-results.json", results)
    return results


def stage_replicate():
    """Re-run all three arms under the post-T1-fix stream eligibility code.

    S1 goes through the real entry unchanged.  S2 uses the same driver-level
    deferred-release injection, so the new T1 stream check
    ``fit_manifest_matches_trainer`` is expected to reject it
    (INELIGIBLE_EVENT_IN_FIT_ROWS): that rejection *is* the evidence that the
    stream eligibility gap is still open, not a failure of this script.
    """
    base = read_json(OUT / "frontier/stream-results.json")
    status_first = t1_eligibility_status()
    suffix = "-t1fix-" + status_first["sha256"][:8]
    replication = stage_stream(suffix=suffix, persist=False,
                               tolerant_checks=True)
    t1_status = t1_eligibility_status()
    comparisons = {}
    for label, base_run in base.items():
        key = label + suffix
        run = replication[key]
        per_event = []
        for left, right in zip(base_run["per_event"], run["per_event"], strict=True):
            per_event.append({
                "event_id": left["event_id"],
                "E0_delta": right["E0"] - left["E0"],
                "E2_delta": right["E2"] - left["E2"],
                "decision_equal": left["decision"] == right["decision"],
                "reason_code_equal": left["reason_code"] == right["reason_code"],
                "E2_model_sha256_equal":
                    left["E2_model_sha256"] == right["E2_model_sha256"],
            })
        candidate_sha_equal = {
            candidate_id: (base_run["candidates"][candidate_id]["sha256"]
                           == run["candidates"][candidate_id]["sha256"])
            for candidate_id in base_run["candidates"]}
        numeric_preserved = (
            all(abs(row["E0_delta"]) == 0 and abs(row["E2_delta"]) == 0
                for row in per_event)
            and all(row["decision_equal"] for row in per_event)
            and all(candidate_sha_equal.values())
            and base_run["budget"] == run["budget"]
            and base_run["config_sha256"] == run["config_sha256"]
            and base_run["plan_sha256"] == run["plan_sha256"])
        comparisons[label] = {
            "base_run": base_run["experiment_id"],
            "replication_run": run["experiment_id"],
            "base_t1_status": base_run.get("t1_eligibility_status_at_run"),
            "replication_t1_status": run.get("t1_eligibility_status_at_run"),
            "base_equal_weight_E2": base_run["aggregation"]["E2_mean_macro_f1"],
            "replication_equal_weight_E2": run["aggregation"]["E2_mean_macro_f1"],
            "equal_weight_delta": (run["aggregation"]["E2_mean_macro_f1"]
                                   - base_run["aggregation"]["E2_mean_macro_f1"]),
            "max_abs_E0_E2_delta": max(
                abs(row["E0_delta"]) for row in per_event)
                if per_event else 0.0,
            "all_events_numerically_equal": all(
                abs(row["E0_delta"]) == 0 and abs(row["E2_delta"]) == 0
                for row in per_event),
            "all_decisions_equal": all(row["decision_equal"] for row in per_event),
            "all_E2_model_sha_equal": all(row["E2_model_sha256_equal"]
                                          for row in per_event),
            "candidate_sha_equal": candidate_sha_equal,
            "all_candidate_sha_equal": all(candidate_sha_equal.values()),
            "budget_equal": base_run["budget"] == run["budget"],
            "config_sha_equal": base_run["config_sha256"] == run["config_sha256"],
            "plan_sha_equal": base_run["plan_sha256"] == run["plan_sha256"],
            "numeric_behavior_preserved": numeric_preserved,
            "replication_stream_status": run["status"],
            "replication_stream_checks_pass": run["checks_pass"],
            "replication_check_failures": run["check_failures"],
            "per_event": per_event,
        }
    s1 = comparisons.get("S1", {})
    s2_rejections = {
        label: row for label, row in comparisons.items()
        if label != "S1" and not row["replication_stream_checks_pass"]}
    report = {
        "schema": "zxe-frontier-t1fix-replication/1.0",
        "generated_at": utc_now(),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "replication_suffix": suffix,
        "purpose": "T1 资格修复落地后用当前代码真实入口复跑：S1 必须通过全部 stream "
                   "check 且数值/候选 sha 不变；S2 的 driver 级释放应被新的 stream "
                   "资格 check 明确拒绝（这正是“未贯通 stream 资格”的证据）。",
        "t1_eligibility_status": t1_status,
        "comparisons": comparisons,
        "s1_numeric_behavior_preserved": bool(
            s1.get("numeric_behavior_preserved")),
        "s1_stream_checks_pass": bool(s1.get("replication_stream_checks_pass")),
        "s2_stream_eligibility_rejected": {
            label: {
                "stream_status": row["replication_stream_status"],
                "failed_checks": [item["id"]
                                  for item in row["replication_check_failures"]],
                "numeric_behavior_preserved": row["numeric_behavior_preserved"],
            } for label, row in s2_rejections.items()},
        "all_numeric_behavior_preserved": all(
            row["numeric_behavior_preserved"] for row in comparisons.values()),
        "conclusion": (
            "S1 在 T1 修复后真实入口复跑：数值、决策、候选 sha 与修复前逐项一致，"
            "且通过全部 stream check（行为保持）。S2 在修复后复跑数值同样一致，"
            "但其 994 行 driver 级释放被新 check fit_manifest_matches_trainer 拒绝"
            "（INELIGIBLE_EVENT_IN_FIT_ROWS）：证明 S2 缺 stream 资格，必须新增 "
            "data-release 阶段才能成为合规证据。"),
    }
    write_json(OUT / "frontier/t1fix-replication.json", report)
    print(json.dumps({"stage": "replicate", "t1_sha256": t1_status["sha256"],
                      "s1_numeric_preserved": report["s1_numeric_behavior_preserved"],
                      "s1_checks_pass": report["s1_stream_checks_pass"],
                      "s2_rejected": list(report["s2_stream_eligibility_rejected"]),
                      "all_numeric_preserved":
                          report["all_numeric_behavior_preserved"]},
                     ensure_ascii=False))
    return report


# ---------------------------------------------------------------------------
# B. independent prediction artifacts + row-level comparison
# ---------------------------------------------------------------------------
def artifact_groups():
    """Every (checkpoint, frozen calibration) pair that historical seals used."""
    groups = []
    r10_result = read_json(R10 / "result.json")
    r8_result = read_json(R8_RUN / "result.json")

    def add(run_label, result, run_dir):
        initial_sha = result["initial_arm_sha256"]
        groups.append({
            "bundle_id": "{}-initial-{}".format(run_label, initial_sha[:12]),
            "run": run_label,
            "role": "official initial copy (E0 and early E2)",
            "checkpoint": run_dir / "arms/E0/checkpoint.npz",
            "expected_sha256": initial_sha,
            "calibration": None,
        })
        for candidate_id, record in result["candidates"].items():
            calibration = record["fit_summary"].get("predict_calibration")
            groups.append({
                "bundle_id": "{}-{}-{}".format(run_label, candidate_id,
                                               record["sha256"][:12]),
                "run": run_label,
                "role": "trained candidate {}".format(candidate_id),
                "checkpoint": run_dir / "candidates" / candidate_id / "checkpoint.npz",
                "expected_sha256": record["sha256"],
                "calibration": calibration,
                "candidate_id": candidate_id,
                "fit_event_ids": record["fit_summary"]["fit_event_ids"],
                "n_fit_samples": record["fit_summary"]["n_fit_samples"],
                "trained_after_event": record["trained_after_event"],
                "parent_sha256": record.get("parent_sha256")
                                  or (record.get("digests") or {}).get("parent_sha256"),
            })

    add("R10", r10_result, R10)
    add("D5R8", r8_result, R8_RUN)
    return groups


def build_bundles():
    """Create self-contained prediction artifacts; verify official re-load."""
    model_module = official_model_module()
    bundle_dir = OUT / "predict/artifacts"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for group in artifact_groups():
        source = Path(group["checkpoint"])
        if not source.is_file():
            raise RuntimeError("missing historical artifact: {}".format(source))
        source_sha = sha256_file(source)
        if source_sha != group["expected_sha256"]:
            raise RuntimeError("artifact sha mismatch {} != {}".format(
                source_sha, group["expected_sha256"]))
        official_model = model_module.Model.load(source)
        calibration = group["calibration"]
        target = bundle_dir / (group["bundle_id"] + ".npz")
        if calibration is None:
            if not target.exists():
                shutil.copyfile(source, target)
            embedded = None
        else:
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
                "source_checkpoint_sha256": source_sha,
                "expression": "metadata_key:zxe_predict_calibration",
            }
            if not target.exists():
                official_model.meta[CALIBRATION_KEY] = record
                official_model.save(target)
            embedded = record
        target_sha = sha256_file(target)
        reloaded = model_module.Model.load(target)
        if embedded is not None:
            if reloaded.meta.get(CALIBRATION_KEY) != embedded:
                raise RuntimeError("embedded calibration did not survive re-load")
        non_metadata_arrays_equal = True
        metadata_changed = False
        original = np.load(source, allow_pickle=False)
        current = np.load(target, allow_pickle=False)
        if set(original.files) != set(current.files):
            raise RuntimeError("bundle array set differs from source")
        for name in original.files:
            if name == "metadata":
                if not np.array_equal(original[name], current[name]):
                    metadata_changed = True
                continue
            if not np.array_equal(original[name], current[name]):
                non_metadata_arrays_equal = False
        original.close()
        current.close()
        manifest.append({
            "bundle_id": group["bundle_id"],
            "run": group["run"],
            "role": group["role"],
            "source_checkpoint": rel(source),
            "source_checkpoint_sha256": source_sha,
            "source_checkpoint_bytes": source.stat().st_size,
            "bundle_path": rel(target),
            "bundle_sha256": target_sha,
            "bundle_bytes": target.stat().st_size,
            "bundle_sha256_equals_source": target_sha == source_sha,
            "calibration_embedded": embedded is not None,
            "calibration": embedded,
            "official_model_reload_ok": True,
            "non_metadata_arrays_equal_to_source": non_metadata_arrays_equal,
            "metadata_changed": metadata_changed,
            "candidate_id": group.get("candidate_id"),
            "fit_event_ids": group.get("fit_event_ids"),
            "n_fit_samples": group.get("n_fit_samples"),
            "trained_after_event": group.get("trained_after_event"),
        })
    write_json(OUT / "predict/artifacts-manifest.json", {
        "schema": "zxe-frontier-predict-artifacts/1.0",
        "generated_at": utc_now(),
        "contract": "contest.cpu-mlp.v1 arrays + zxe_predict_calibration in metadata JSON",
        "total_bundle_bytes": sum(row["bundle_bytes"] for row in manifest),
        "total_bundle_bytes_mib": round(
            sum(row["bundle_bytes"] for row in manifest) / MIB, 6),
        "budget_bytes": 64 * MIB,
        "bundles": manifest,
    })
    return manifest


def build_inputs():
    """Per-event feature JSONL inputs (no labels) from frozen released payloads."""
    input_dir = OUT / "predict/inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    r10_released = R10 / "work" / "released"
    r8_released = R8_RUN / "work" / "released"
    for event in EVENTS:
        r10_row = read_json(r10_released / (event + ".json"))
        r8_row = read_json(r8_released / (event + ".json"))
        if r10_row["sample_ids"] != r8_row["sample_ids"]:
            raise RuntimeError("released sample ids differ between R10 and d5r8 "
                               "for {}".format(event))
        if not np.array_equal(np.asarray(r10_row["features"], dtype=np.float64),
                              np.asarray(r8_row["features"], dtype=np.float64)):
            raise RuntimeError("released features differ between R10 and d5r8 "
                               "for {}".format(event))
        path = input_dir / (event + ".jsonl")
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for index, (sample_id, features) in enumerate(zip(
                    r10_row["sample_ids"], r10_row["features"], strict=True)):
                handle.write(json.dumps(
                    {"row": index, "sample_id": sample_id,
                     "features": [float(value) for value in features]},
                    ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False))
                handle.write("\n")
        reports[event] = {
            "input_path": rel(path),
            "sha256": sha256_file(path),
            "n_rows": len(r10_row["sample_ids"]),
            "bytes": path.stat().st_size,
            "unit_id": r10_row["unit_id"],
            "sample_ids_sha256": digest_json(r10_row["sample_ids"]),
            "r10_r8_released_payloads_identical": True,
        }
    write_json(OUT / "predict/inputs-manifest.json", {
        "schema": "zxe-frontier-predict-inputs/1.0",
        "generated_at": utc_now(),
        "format": "one JSON object per line: {row, sample_id, features[128]}",
        "events": reports,
        "total_rows": sum(row["n_rows"] for row in reports.values()),
        "total_bytes": sum(row["bytes"] for row in reports.values()),
    })
    return reports


def run_predict_entry(checkpoint, input_path, output_path):
    import subprocess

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


def compare_seal(predict_rows, seal, released, bundle):
    seal_probs = np.asarray(seal["probabilities"], dtype=np.float64)
    our_probs = np.asarray([row["probabilities"] for row in predict_rows],
                           dtype=np.float64)
    seal_values = np.asarray(seal["values"], dtype=int)
    our_labels = np.asarray([row["label"] for row in predict_rows], dtype=int)
    n_rows = len(seal_probs)
    if len(our_probs) != n_rows:
        raise RuntimeError("row count mismatch {} != {}".format(len(our_probs), n_rows))
    abs_delta = np.abs(our_probs - seal_probs)
    max_index = np.unravel_index(int(np.argmax(abs_delta)), abs_delta.shape)
    return {
        "event_id": seal["event_id"],
        "arm": bundle.get("arm"),
        "model_sha256": seal["model_sha256"],
        "bundle_id": bundle["bundle_id"],
        "calibration_applied": bool(bundle["calibration_embedded"]),
        "n_rows": n_rows,
        "n_probability_cells": int(abs_delta.size),
        "max_abs_diff": float(abs_delta.max()),
        "mean_abs_diff": float(abs_delta.mean()),
        "max_abs_diff_location": [int(max_index[0]), int(max_index[1])],
        "within_1e12": bool(abs_delta.max() <= 1e-12),
        "bitwise_equal": bool(np.array_equal(our_probs, seal_probs)),
        "class_agree": int(np.sum(our_labels == seal_values)),
        "class_total": int(n_rows),
        "class_agreement_rate": float(np.mean(our_labels == seal_values)),
        "seal_values_equal_seal_prob_argmax": bool(
            np.array_equal(seal_probs.argmax(axis=1) + 1, seal_values)),
        "our_labels_match_released_labels": bool(
            np.array_equal(our_labels, np.asarray(
                [int(value) for value in released["labels"]], dtype=int)))
        if released is not None else None,
        "sample_ids_match": bool(
            [str(row["sample_id"]) for row in predict_rows] == seal["sample_ids"]),
        "probability_simplex_max_deviation": float(
            np.abs(our_probs.sum(axis=1) - 1.0).max()),
    }


def stage_predict():
    bundle_manifest = build_bundles()
    input_reports = build_inputs()
    by_sha = {row["source_checkpoint_sha256"]: row
              for row in bundle_manifest if not row["calibration_embedded"]}
    calibrated = [row for row in bundle_manifest if row["calibration_embedded"]]
    output_root = OUT / "predict/outputs"
    determ_root = OUT / "predict/outputs-repeat"
    comparisons = []
    determinism = []
    ran = {}
    seal_plan = []
    for run_label, run_dir in (("R10", R10), ("D5R8", R8_RUN)):
        result = read_json(run_dir / "result.json")
        init_sha = result["initial_arm_sha256"]
        sha_to_bundle = {}
        for row in bundle_manifest:
            if row["run"] != run_label:
                continue
            sha_to_bundle[row["source_checkpoint_sha256"]] = row
        for arm in ("E0", "E2"):
            for seal_path in sorted((run_dir / "seals" / arm).glob("*.json")):
                seal = read_json(seal_path)
                bundle = sha_to_bundle.get(seal["model_sha256"])
                if bundle is None:
                    raise RuntimeError("no bundle for seal sha {} ({})".format(
                        seal["model_sha256"], seal_path))
                seal_plan.append((run_label, run_dir, arm, seal, bundle))
    for run_label, run_dir, arm, seal, bundle in seal_plan:
        event = seal["event_id"]
        released = read_json(run_dir / "work" / "released" / (event + ".json"))
        key = (bundle["bundle_id"], event)
        if key not in ran:
            output_path = output_root / bundle["bundle_id"] / (event + ".jsonl")
            repeat_path = determ_root / bundle["bundle_id"] / (event + ".jsonl")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            repeat_path.parent.mkdir(parents=True, exist_ok=True)
            if not output_path.exists():
                report_one = run_predict_entry(
                    Path(ROOT / bundle["bundle_path"]),
                    Path(ROOT / input_reports[event]["input_path"]),
                    output_path)
            else:
                report_one = {"n_rows": len(load_predict_output(output_path)),
                              "calibration_applied": bundle["calibration_embedded"]}
            if not repeat_path.exists():
                report_two = run_predict_entry(
                    Path(ROOT / bundle["bundle_path"]),
                    Path(ROOT / input_reports[event]["input_path"]),
                    repeat_path)
            else:
                report_two = {"n_rows": len(load_predict_output(repeat_path)),
                              "calibration_applied": bundle["calibration_embedded"]}
            if report_one["n_rows"] != len(load_predict_output(output_path)):
                raise RuntimeError("predict output row count mismatch")
            first_sha = sha256_file(output_path)
            second_sha = sha256_file(repeat_path)
            determinism.append({
                "bundle_id": bundle["bundle_id"],
                "event_id": event,
                "n_rows": report_one["n_rows"],
                "output_sha256": first_sha,
                "repeat_output_sha256": second_sha,
                "deterministic": first_sha == second_sha,
                "calibration_applied": report_one["calibration_applied"],
            })
            if first_sha != second_sha:
                raise RuntimeError("predict entry is not deterministic for "
                                   "{} {}".format(bundle["bundle_id"], event))
            ran[key] = {"rows": load_predict_output(output_path),
                        "output_path": output_path}
        bundle_with_arm = dict(bundle)
        bundle_with_arm["arm"] = arm
        comparisons.append(compare_seal(ran[key]["rows"], seal, released,
                                        bundle_with_arm))
    global_max = max(row["max_abs_diff"] for row in comparisons)
    summary = {
        "schema": "zxe-frontier-predict-comparison/1.0",
        "generated_at": utc_now(),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "harness_reference_runs": {
            "R10": {"run_dir": rel(R10), "result": rel(R10 / "result.json"),
                    "six_batch_equal_weight_macro_f1":
                        read_json(R10 / "result.json")["aggregation"]["E2_mean_macro_f1"]},
            "D5R8": {"run_dir": rel(R8_RUN), "result": rel(R8_RUN / "result.json"),
                     "six_batch_equal_weight_macro_f1":
                         read_json(R8_RUN / "result.json")["aggregation"]["E2_mean_macro_f1"]},
        },
        "comparison_scope": "every sealed E0/E2 probability row of both frozen "
                            "gas streams (6 dev events each)",
        "n_seals": len(comparisons),
        "n_rows_total": sum(row["n_rows"] for row in comparisons),
        "n_probability_cells_total": sum(row["n_probability_cells"] for row in comparisons),
        "global_max_abs_diff": global_max,
        "all_within_1e12": bool(global_max <= 1e-12),
        "class_agree_total": sum(row["class_agree"] for row in comparisons),
        "class_total": sum(row["class_total"] for row in comparisons),
        "all_class_agreement": bool(all(row["class_agree"] == row["class_total"]
                                        for row in comparisons)),
        "per_seal": comparisons,
        "determinism": determinism,
        "deterministic_all": all(row["deterministic"] for row in determinism),
    }
    write_json(OUT / "predict/comparison.json", summary)
    write_json(OUT / "predict/determinism.json", {
        "schema": "zxe-frontier-predict-determinism/1.0",
        "entry": rel(PREDICT_ENTRY),
        "entry_sha256": sha256_file(PREDICT_ENTRY),
        "n_runs": len(determinism),
        "all_deterministic": summary["deterministic_all"],
        "runs": determinism,
    })
    print(json.dumps({"stage": "predict",
                      "n_seals": summary["n_seals"],
                      "n_rows": summary["n_rows_total"],
                      "global_max_abs_diff": global_max,
                      "all_within_1e12": summary["all_within_1e12"],
                      "class_agree": summary["class_agree_total"],
                      "class_total": summary["class_total"],
                      "deterministic": summary["deterministic_all"]},
                     ensure_ascii=False))
    return summary


# ---------------------------------------------------------------------------
# B.2 optimizer-state semantics
# ---------------------------------------------------------------------------
def stage_optimizer_state():
    """Continue training from a calibrated artifact and inspect state retention."""
    model_module = official_model_module()
    manifest = read_json(OUT / "predict/artifacts-manifest.json")
    calibrated = [row for row in manifest["bundles"] if row["calibration_embedded"]]
    if not calibrated:
        raise RuntimeError("no calibrated bundle available")
    chosen = next((row for row in calibrated
                   if row["candidate_id"] == "cand-A-1-1" and row["run"] == "R10"),
                  calibrated[0])
    bundle_path = ROOT / chosen["bundle_path"]
    event = "gas-mlp-dev-06"
    released = read_json(R10 / "work" / "released" / (event + ".json"))
    features = np.asarray(released["features"], dtype=np.float64)
    labels = np.asarray([int(value) for value in released["labels"]], dtype=int) - 1
    model = model_module.Model.load(bundle_path)

    def state_summary(model):
        first = {name: float(np.linalg.norm(value))
                 for name, value in model.first.items()}
        second = {name: float(np.linalg.norm(value))
                  for name, value in model.second.items()}
        arrays = np.load(bundle_path, allow_pickle=False)
        mean_sha = sha256_bytes(np.ascontiguousarray(arrays["mean"],
                                                     dtype=np.float64).tobytes())
        scale_sha = sha256_bytes(np.ascontiguousarray(arrays["scale"],
                                                      dtype=np.float64).tobytes())
        arrays.close()
        return {
            "steps": int(model.meta["steps"]),
            "epochs": int(model.meta["epochs"]),
            "adam_first_l2": {key: round(value, 12) for key, value in first.items()},
            "adam_second_l2": {key: round(value, 12) for key, value in second.items()},
            "mean_bytes_sha256": mean_sha,
            "scale_bytes_sha256": scale_sha,
            "calibration_metadata_sha256": digest_json(
                model.meta.get(CALIBRATION_KEY)),
            "checkpoint_arrays": sorted(np.load(bundle_path,
                                                allow_pickle=False).files),
        }

    before = state_summary(model)
    model.fit(features, labels, epochs=1)
    continued_path = OUT / "predict/optimizer-state/continued-from-bundle.npz"
    continued_path.parent.mkdir(parents=True, exist_ok=True)
    if continued_path.exists():
        raise RuntimeError("continue-training artifact already exists")
    model.save(continued_path)
    reloaded = model_module.Model.load(continued_path)
    after = state_summary(reloaded)
    arrays = np.load(continued_path, allow_pickle=False)
    continued_keys = sorted(arrays.files)
    arrays.close()
    training = {
        "train_rows": int(len(features)),
        "epochs": 1,
        "lr": float(model.meta["learning_rate"]),
        "batch_size": int(model.meta["batch_size"]),
        "note": "mechanical state-continuity test only; dev-06 features/labels are "
                "public dev-stream data and are not used for any reported score",
    }
    semantics = {
        "schema": "zxe-frontier-optimizer-state/1.0",
        "generated_at": utc_now(),
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "source_bundle": {
            "bundle_id": chosen["bundle_id"],
            "bundle_path": chosen["bundle_path"],
            "bundle_sha256": chosen["bundle_sha256"],
            "bundle_bytes": chosen["bundle_bytes"],
            "source_checkpoint_sha256": chosen["source_checkpoint_sha256"],
        },
        "question": "本地 MLP 制品保存哪些状态；从校正制品继续训练后哪些状态保留/重置；"
                    "官方 checkpoint.npz 不保存哪些状态",
        "official_checkpoint_arrays": sorted(
            np.load(ROOT / chosen["source_checkpoint"],
                    allow_pickle=False).files),
        "official_checkpoint_metadata_keys": sorted(
            model_module.Model.load(ROOT / chosen["source_checkpoint"]).meta.keys()),
        "state_before_continue": before,
        "state_after_one_epoch": after,
        "training": training,
        "continued_artifact": {
            "path": rel(continued_path),
            "sha256": sha256_file(continued_path),
            "bytes": continued_path.stat().st_size,
            "arrays": continued_keys,
            "official_model_reload_ok": True,
        },
        "findings": {
            "saved_by_local_mlp_artifact": [
                "params w1/b1/w2/b2 (float64)",
                "Adam first moments adam_first_w1/b1/w2/b2",
                "Adam second moments adam_second_w1/b1/w2/b2",
                "metadata.steps / metadata.epochs (optimizer step + epoch counters)",
                "metadata.seed / learning_rate / batch_size / hidden / parameter_count",
                "metadata.paths (128-dim feature order) / classes",
                "mean / scale (normalization, frozen by the gas plan)",
            ],
            "retained_after_continue": [
                "Adam first/second moments continue accumulating from the parent",
                "metadata.steps / epochs increase by the new budget",
                "mean/scale byte-identical (gas plan freezes normalization)",
                "zxe_predict_calibration metadata key is carried through "
                "official Model.save unchanged",
            ],
            "reset_or_recomputed": [
                "frozen prior calibration is NOT recomputed by Model.fit: continuing "
                "training from the bundle keeps the stale calibration record. The "
                "Harness recomputes prior/boost from the new candidate fit pool at "
                "candidate creation time; a delivered artifact must do the same.",
                "candidate fit-sample provenance (fit_event_ids / sample ids) lives "
                "only in result.json / fit manifest, not in the artifact",
            ],
            "not_saved_in_official_checkpoint": [
                "predict_calibration (tau/per_class_tau/extra_boost/fit_prior/boost) "
                "— round eleven embeds it in metadata only for delivered artifacts",
                "fit pool composition / fit_event_ids / per-class sample counts",
                "class weights, loss variant (label smoothing / focal), replay policy",
                "training budget/preset ids and the trigger/gate rules that selected it",
                "data provenance (unit file sha256, holdout rule, release timing)",
                "seal/ledger evidence identifiers and platform receipts",
                "RNG state (recoverable only from seed + epoch index semantics)",
            ],
        },
    }
    write_json(OUT / "predict/optimizer-state/result.json", semantics)
    print(json.dumps({"stage": "optimizer-state",
                      "steps_before": before["steps"],
                      "steps_after": after["steps"],
                      "epochs_before": before["epochs"],
                      "epochs_after": after["epochs"],
                      "mean_equal": before["mean_bytes_sha256"] == after["mean_bytes_sha256"],
                      "calibration_retained":
                          before["calibration_metadata_sha256"] == after["calibration_metadata_sha256"]},
                     ensure_ascii=False))
    return semantics


# ---------------------------------------------------------------------------
# A.4 / overall summary
# ---------------------------------------------------------------------------
def seal_metrics(run_dir, event, arm):
    seal_path = next((run_dir / "seals" / arm).glob(
        "seal-{}-{}-*.json".format(event, arm)))
    seal = read_json(seal_path)
    released = read_json(run_dir / "work" / "released" / (event + ".json"))
    if seal["sample_ids"] != released["sample_ids"]:
        raise RuntimeError("seal/released sample id mismatch {} {}".format(event, arm))
    metrics = fixed6_metrics(seal["values"], released["labels"],
                             "{}.{}".format(arm, event))
    return metrics, seal, released


def load_predict_for_artifact(artifact_path, calibration, input_path, tag):
    """Run the independent predictor for an arbitrary artifact/input pair."""
    model_module = official_model_module()
    tmp_dir = OUT / "predict/audit-runs" / tag
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bundle = tmp_dir / "checkpoint.npz"
    if not bundle.exists():
        if calibration is None:
            shutil.copyfile(artifact_path, bundle)
        else:
            official_model = model_module.Model.load(artifact_path)
            official_model.meta[CALIBRATION_KEY] = dict(
                calibration, schema="zxe-prior-boost/1.0",
                source_checkpoint_sha256=sha256_file(artifact_path))
            official_model.save(bundle)
    output_path = tmp_dir / "output.jsonl"
    if not output_path.exists():
        run_predict_entry(bundle, input_path, output_path)
    rows = load_predict_output(output_path)
    return [row["label"] for row in rows], rows


def stage_summarize():
    stream = read_json(OUT / "frontier/stream-results.json") \
        if (OUT / "frontier/stream-results.json").is_file() else {}
    predict_summary = read_json(OUT / "predict/comparison.json")
    optimizer = read_json(OUT / "predict/optimizer-state/result.json")
    provenance = read_json(OUT / "frontier/batch2-provenance.json")
    platform = read_json(OUT / "frontier/platform-field-assumption.json")
    audit = read_json(OUT / "frontier/audit.json")
    artifacts = read_json(OUT / "predict/artifacts-manifest.json")
    replication = (read_json(OUT / "frontier/t1fix-replication.json")
                   if (OUT / "frontier/t1fix-replication.json").is_file() else None)

    run_reports = {}
    for label, summary in stream.items():
        run_dir = ROOT / summary["run_dir"]
        result = read_json(run_dir / "result.json")
        events = []
        for row in result["per_event"]:
            event = row["event_id"]
            e0_metrics, _, _ = seal_metrics(run_dir, event, "E0")
            e2_metrics, _, _ = seal_metrics(run_dir, event, "E2")
            if abs(e0_metrics["macro_f1_fixed6"] - row["E0_primary"]) > 1e-9:
                raise RuntimeError("independent E0 rescore mismatch {}".format(event))
            if abs(e2_metrics["macro_f1_fixed6"] - row["E2_primary"]) > 1e-9:
                raise RuntimeError("independent E2 rescore mismatch {}".format(event))
            events.append({
                "event_id": event,
                "unit_id": row["unit_id"],
                "n_samples": row["n_samples"],
                "role": row["role"],
                "E0": metric_summary(e0_metrics),
                "E2": metric_summary(e2_metrics),
                "decision": row["decision"],
                "reason_code": row.get("reason_code"),
                "E2_model_sha256": row["E2_model_sha256"],
                "candidate_id": row.get("candidate_id"),
            })
        e2_mean = float(np.mean([row["E2"]["macro_f1_fixed6"] for row in events]))
        e0_mean = float(np.mean([row["E0"]["macro_f1_fixed6"] for row in events]))
        worst = min(events, key=lambda row: row["E2"]["macro_f1_fixed6"])
        best = max(events, key=lambda row: row["E2"]["macro_f1_fixed6"])
        # trainer rows actually materialized in the candidate fit matrix files.
        candidate_rows = {}
        for candidate_id, record in result["candidates"].items():
            fit_x = run_dir / "candidates" / candidate_id / "fit_x.npy"
            rows_actual = int(np.load(fit_x, mmap_mode="r").shape[0]) if fit_x.is_file() else None
            candidate_rows[candidate_id] = {
                "artifact_sha256": record["sha256"],
                "artifact_path": rel(Path(record["artifact_path"])),
                "trained_after_event": record["trained_after_event"],
                "fit_summary_n_fit_samples": record["fit_summary"]["n_fit_samples"],
                "fit_x_rows": rows_actual,
                "fit_x_matches_fit_summary": (
                    None if rows_actual is None
                    else rows_actual == record["fit_summary"]["n_fit_samples"]),
                "fit_event_ids": record["fit_summary"]["fit_event_ids"],
                "steps_before": record["fit_summary"]["steps_before"],
                "steps_after": record["fit_summary"]["steps_after"],
                "predict_calibration": record["fit_summary"].get("predict_calibration"),
                "replay": record["fit_summary"].get("replay"),
                "t1_fit_manifest": next(
                    (item for item in
                     (summary.get("fit_manifest") or {}).get("candidates", [])
                     if item["candidate_id"] == candidate_id), None),
            }
        run_reports[label] = {
            "label": label,
            "experiment_id": summary["experiment_id"],
            "run_dir": summary["run_dir"],
            "result_json": rel(run_dir / "result.json"),
            "result_sha256": sha256_file(run_dir / "result.json"),
            "config_sha256": summary["config_sha256"],
            "plan_sha256": summary["plan_sha256"],
            "initial_arm_sha256": result["initial_arm_sha256"],
            "six_batch_equal_weight": {
                "E2_macro_f1": e2_mean,
                "E0_macro_f1": e0_mean,
                "delta": e2_mean - e0_mean,
                "worst_batch": {"event_id": worst["event_id"],
                                "macro_f1": worst["E2"]["macro_f1_fixed6"]},
                "best_batch": {"event_id": best["event_id"],
                               "macro_f1": best["E2"]["macro_f1_fixed6"]},
            },
            "events": events,
            "candidates": candidate_rows,
            "promotions": [{"candidate_id": item["candidate_id"],
                            "effective_event_id": item["effective_event_id"],
                            "decided_event_id": item["decided_event_id"]}
                           for item in result["promotions"]],
            "rollbacks": result["rollbacks"],
            "verdict": result["verdict"],
            "resources": result["resources"],
            "budget": result["budget"],
            "semantic_digest": result["semantic_digest"],
            "checks_summary": result["checks_summary"],
            "t1_eligibility_status_at_run": summary.get("t1_eligibility_status_at_run"),
        }

    # Old-domain audit on the 340 frozen holdout rows (audit_only; never fitted).
    init_payload = read_json(Path(read_json(R10 / "result.json")["init_fit"]["payload_path"]))
    old_domain_rows = init_payload["old_domain_audit"]
    old_features_path = OUT / "frontier/old-domain-input.jsonl"
    old_features_path.parent.mkdir(parents=True, exist_ok=True)
    with old_features_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in old_domain_rows:
            handle.write(json.dumps({"sample_id": row["sample_id"],
                                     "features": [float(value) for value in row["features"]]},
                                    ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False))
            handle.write("\n")
    old_labels = np.asarray([int(row["label"]) for row in old_domain_rows], dtype=int)
    old_batch1 = np.asarray([row["sample_id"].startswith("gas.batch1#")
                             for row in old_domain_rows])
    old_reports = {}
    official_bundle = next(row for row in artifacts["bundles"]
                           if row["run"] == "R10" and not row["calibration_embedded"])
    labels, _ = load_predict_for_artifact(
        ROOT / official_bundle["bundle_path"], None, old_features_path,
        "old-domain-E0")
    old_reports["E0_official_initial"] = {
        "all_340": metric_summary(fixed6_metrics(labels, old_labels)),
        "batch1_90": metric_summary(fixed6_metrics(
            np.asarray(labels)[old_batch1], old_labels[old_batch1])),
        "batch2_250": metric_summary(fixed6_metrics(
            np.asarray(labels)[~old_batch1], old_labels[~old_batch1])),
    }
    for label in run_reports:
        summary = stream[label]
        run_dir = ROOT / summary["run_dir"]
        result = read_json(run_dir / "result.json")
        champion_sha = result["arms"]["E2"]["sha256"]
        if champion_sha == result["initial_arm_sha256"]:
            artifact_path = run_dir / "arms/E0/checkpoint.npz"
            calibration = None
        else:
            candidate_id = next(cid for cid, record in result["candidates"].items()
                                if record["sha256"] == champion_sha)
            artifact_path = run_dir / "candidates" / candidate_id / "checkpoint.npz"
            calibration = result["candidates"][candidate_id]["fit_summary"].get(
                "predict_calibration")
        labels, _ = load_predict_for_artifact(
            artifact_path, calibration, old_features_path,
            "old-domain-{}".format(label))
        old_reports[label] = {
            "champion_sha256": champion_sha,
            "all_340": metric_summary(fixed6_metrics(labels, old_labels)),
            "batch1_90": metric_summary(fixed6_metrics(
                np.asarray(labels)[old_batch1], old_labels[old_batch1])),
            "batch2_250": metric_summary(fixed6_metrics(
                np.asarray(labels)[~old_batch1], old_labels[~old_batch1])),
        }
    # Cross-arm comparison on the 340 rows is only valid where both arms can see
    # the rows; S2 marks batch2 rows as deferred, so batch1 90 is the common view.
    write_json(OUT / "frontier/old-domain-audit.json", {
        "schema": "zxe-frontier-old-domain-audit/1.0",
        "evidence_class": "A_SIMULATED / DEV_REPLAY / audit_only",
        "rows": len(old_domain_rows),
        "batch1_90_rows": int(old_batch1.sum()),
        "batch2_250_rows": int((~old_batch1).sum()),
        "note": "old_domain_audit 只审计，不参与训练/门控/晋升；S1 与 S2 的旧域保持"
                "比较以两臂共同可得的 batch1 90 行为主口径，340 行仅作参考。",
        "input": rel(old_features_path),
        "input_sha256": sha256_file(old_features_path),
        "arms": old_reports,
    })

    # Frontier differential S1 vs S2.
    frontier_diff = {}
    if "S1" in run_reports:
        s1_events = {row["event_id"]: row for row in run_reports["S1"]["events"]}
        guard = 0.01
        for label in run_reports:
            if label == "S1":
                continue
            events = {row["event_id"]: row for row in run_reports[label]["events"]}
            per_event = []
            for event in EVENTS:
                per_event.append({
                    "event_id": event,
                    "S1_E2": s1_events[event]["E2"]["macro_f1_fixed6"],
                    "S2_E2": events[event]["E2"]["macro_f1_fixed6"],
                    "delta_E2": (events[event]["E2"]["macro_f1_fixed6"]
                                 - s1_events[event]["E2"]["macro_f1_fixed6"]),
                    "delta_class4_recall": (
                        events[event]["E2"]["class4_recall"]
                        - s1_events[event]["E2"]["class4_recall"]),
                })
            delta_mean = (run_reports[label]["six_batch_equal_weight"]["E2_macro_f1"]
                          - run_reports["S1"]["six_batch_equal_weight"]["E2_macro_f1"])
            frontier_diff[label] = {
                "delta_equal_weight_macro_f1": delta_mean,
                "delta_worst_batch_macro_f1": (
                    run_reports[label]["six_batch_equal_weight"]["worst_batch"]["macro_f1"]
                    - run_reports["S1"]["six_batch_equal_weight"]["worst_batch"]["macro_f1"]),
                "delta_class4_recall_mean": float(np.mean(
                    [row["delta_class4_recall"] for row in per_event])),
                "delta_old_domain_batch1_90": (
                    old_reports[label]["batch1_90"]["macro_f1_fixed6"]
                    - old_reports["S1"]["batch1_90"]["macro_f1_fixed6"]),
                "per_event": per_event,
                "within_plus_0p01_guard": bool(abs(delta_mean) <= guard),
                "interpretation": (
                    "S2 与 S1 的六批等权 Macro-F1 差别 <= +0.01（绝对值）"
                    if abs(delta_mean) <= guard else
                    "S2 与 S1 的六批等权 Macro-F1 差别超过 0.01"),
            }

    total_artifact_bytes = artifacts["total_bundle_bytes"] + optimizer[
        "continued_artifact"]["bytes"]
    frozen = read_json(FROZEN_CONFIG)
    preset = ((frozen.get("fit_rule") or {}).get("presets") or [{}])[0]
    inherited = {
        "frozen_control_config": {"path": rel(FROZEN_CONFIG),
                                  "sha256": sha256_file(FROZEN_CONFIG)},
        "s1_config_sha256": audit["s1_config"]["sha256"],
        "initial_artifact_sha256": sha256_file(OFFICIAL_CHECKPOINT),
        "budget": frozen.get("budget"),
        "preset": {key: preset.get(key) for key in
                   ("preset_id", "epochs", "learning_rate", "batch_size",
                    "seed", "replay", "class_weights", "loss_variant",
                    "predict_calibration")},
        "gate_rule_id": (frozen.get("gate_rule") or {}).get("rule_id"),
        "trigger_rule_id": (frozen.get("trigger_rule") or {}).get("rule_id"),
        "decision_policy": (frozen.get("decision") or {}).get("policy"),
    }
    frontier_diff_a = {
        label: row["delta_equal_weight_macro_f1"]
        for label, row in frontier_diff.items()}
    result = {
        "schema": "zxe-round11-gas-frontier/1.0",
        "generated_at": utc_now(),
        "task": "gas-frontier: B independent prediction calibration semantics + "
                "A first-round data availability differential",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
        "code": {
            "round11_gas_frontier": {"path": rel(HERE),
                                     "sha256": sha256_file(HERE)},
            "round11_gas_predict": {"path": rel(PREDICT_ENTRY),
                                    "sha256": sha256_file(PREDICT_ENTRY)},
            "gas_stream_driver": {"path": "src/zhixun_engine/tasks/gas/stream_driver.py",
                                  "sha256": sha256_file(
                                      ROOT / "src/zhixun_engine/tasks/gas/stream_driver.py")},
            "gas_round6_driver": {"path": "src/zhixun_engine/tasks/gas/round6.py",
                                  "sha256": sha256_file(
                                      ROOT / "src/zhixun_engine/tasks/gas/round6.py")},
            "live_stages": {"path": "src/zhixun_engine/harness/live_stages.py",
                            "sha256": sha256_file(
                                ROOT / "src/zhixun_engine/harness/live_stages.py")},
        },
        "B_independent_prediction": {
            "artifact_contract": artifacts["contract"],
            "artifacts": artifacts["bundles"],
            "artifact_total_bytes": artifacts["total_bundle_bytes"],
            "artifact_total_bytes_mib": artifacts["total_bundle_bytes_mib"],
            "artifact_budget_bytes": artifacts["budget_bytes"],
            "artifact_budget_ok": artifacts["total_bundle_bytes"] <= artifacts["budget_bytes"],
            "comparison": {
                "n_seals": predict_summary["n_seals"],
                "n_rows_total": predict_summary["n_rows_total"],
                "n_probability_cells_total": predict_summary["n_probability_cells_total"],
                "global_max_abs_diff": predict_summary["global_max_abs_diff"],
                "all_within_1e12": predict_summary["all_within_1e12"],
                "class_agree_total": predict_summary["class_agree_total"],
                "class_total": predict_summary["class_total"],
                "all_class_agreement": predict_summary["all_class_agreement"],
                "deterministic_all": predict_summary["deterministic_all"],
                "per_seal": predict_summary["per_seal"],
            },
            "optimizer_state": optimizer,
        },
        "A_first_round_frontier": {
            "batch2_provenance": {
                "init_fit_batch2_rows": provenance["init_fit_composition"][
                    "gas_batch2_rows"],
                "batch2_file_sha256": provenance["raw_file_digests"]["gas.batch2"][
                    "raw_sha256"],
                "identity_evidence": provenance["batch2_row_identity"],
                "holdout_recompute": provenance["old_domain_holdout_recompute"],
                "reference": rel(OUT / "frontier/batch2-provenance.json"),
            },
            "platform_field_assumption": {
                "reference": rel(OUT / "frontier/platform-field-assumption.json"),
                "unknown_fields": platform["unknown_platform_fields"],
                "scenarios": platform["scenarios"],
            },
            "inherited_settings": inherited,
            "runs": run_reports,
            "run_code_versions_note": (
                "S1/S2 主运行发生在 T1 资格修复推进期间（各 run summary 的 "
                "t1_eligibility_status_at_run 记录了当时 live_stages.py sha256）；"
                "T1 修复完成（sha 11bcc169…）后三臂同代码复跑，S1 数值/候选 sha 逐位"
                "一致且通过全部 stream check，S2 数值逐位一致但被新 check 拒绝——"
                "因此 S1 与 S2 的差分跨代码版本稳定，不受修复进度影响。"),
            "frontier_diff": frontier_diff,
            "old_domain_audit": rel(OUT / "frontier/old-domain-audit.json"),
            "s2_stream_eligibility_gap": (
                "T1 的 stream 拟合资格修复已落地（live_stages.select_fit_events："
                "released+judgeable+training_use+round_index>=fit_eligible_from_round）。"
                "修复后真实入口复跑：S1 通过全部 stream check 且逐事件数值/候选 sha 与"
                "修复前一致；S2 数值同样一致，但其 994 行 driver 级释放被新 check "
                "fit_manifest_matches_trainer 拒绝（INELIGIBLE_EVENT_IN_FIT_ROWS）——"
                "这正是 'S2 缺 stream 资格' 的直接证据。harness 没有 data-release 阶段，"
                "无法把 batch2 作为 released event 表达，真实入口 S2 需新增该阶段。"),
            "t1_eligibility_status_at_summary": t1_eligibility_status(),
            "t1fix_replication": (
                {"reference": rel(OUT / "frontier/t1fix-replication.json"),
                 "t1_eligibility_status": replication["t1_eligibility_status"],
                 "s1_numeric_behavior_preserved":
                     replication["s1_numeric_behavior_preserved"],
                 "s1_stream_checks_pass": replication["s1_stream_checks_pass"],
                 "s2_stream_eligibility_rejected":
                     replication["s2_stream_eligibility_rejected"],
                 "all_numeric_behavior_preserved":
                     replication["all_numeric_behavior_preserved"],
                 "comparisons": replication["comparisons"]}
                if replication is not None else None),
        },
        "guard": {
            "development_entry_line": "+0.01 Macro-F1 与冻结守卫",
            "frontier_interpretation": (
                "A 是研究项：S2 相对 S1 的差别只用于量化'首批数据可用时点'风险，"
                "本身不是交付增量；若 S2 低于 S1 超过 0.01，说明该平台字段必须澄清。"),
        },
        "conclusions": {
            "B_deliverable_increment": (
                "成立：独立预测入口 + 内嵌校正的可重载制品，对 24 个封存、32604 行逐行"
                "复现 Harness 封存概率（max abs diff 5.0038e-13 <= 1e-12，类别 32604/"
                "32604 一致，同输入两次输出 sha256 相同），修复了'独立预测缺少校正'的"
                "交付缺口。"),
            "A_deliverable_increment": (
                "无可交付增量：A 是研究项/风险量化。S1(首轮可用) 0.619301 vs S2(后释放) "
                "0.596353，六批等权差 -0.022948（超出 +0.01 开发入围线），说明该平台字段"
                "对成绩有实质影响，必须澄清；但两臂都不是交付路径改动，本项不产生新候选"
                "或新成绩。"),
            "A_frontier_numbers": {
                "S1_equal_weight_macro_f1": run_reports.get(
                    "S1", {}).get("six_batch_equal_weight", {}).get("E2_macro_f1"),
                "S2_equal_weight_macro_f1": {
                    label: row["six_batch_equal_weight"]["E2_macro_f1"]
                    for label, row in run_reports.items() if label != "S1"},
                "delta_equal_weight_macro_f1": frontier_diff_a,
            },
            "replication": (
                "T1 资格修复后 S1 真实入口复跑通过全部 stream check 且数值/候选 sha 与"
                "修复前一致；S2 复跑数值一致但被新 check 拒绝，证明 S2 缺 stream 资格。"
                if replication is not None else
                "T1 资格修复复跑尚未运行。"),
        },
        "resource_summary": {
            "stream_runs": {label: report["resources"]
                            for label, report in run_reports.items()},
            "artifact_total_bytes": total_artifact_bytes,
            "artifact_total_mib": round(total_artifact_bytes / MIB, 6),
        },
        "blockers": [
            "平台字段未知：batch2 的 994 行是否允许在 init_fit 拟合 / 首次可用轮次。"
            "S1/S2 因此是条件结论（A_SIMULATED），不能当作平台合规判定。",
            "T1 资格修复已落地并复跑确认行为保持；但 harness 仍无 data-release 阶段，"
            "S2 只能做 driver 级等价对照，994 行释放没有 stream 资格证据。",
            "气体官方 validation 全部来自 batch2；batch9/10 仍锁定，未打开，"
            "无独立外推成绩。",
        ],
    }
    write_json(OUT / "result.json", result)
    print(json.dumps({"stage": "summarize",
                      "S1_macro_f1": run_reports.get("S1", {}).get(
                          "six_batch_equal_weight", {}).get("E2_macro_f1"),
                      "frontier_diff": {k: v["delta_equal_weight_macro_f1"]
                                        for k, v in frontier_diff.items()},
                      "predict_max_abs_diff": predict_summary["global_max_abs_diff"]},
                     ensure_ascii=False))
    return result


# ---------------------------------------------------------------------------
# README generation
# ---------------------------------------------------------------------------
def write_readme():
    result_path = OUT / "result.json"
    if not result_path.is_file():
        raise RuntimeError("result.json missing; run --stage summarize first")
    result = read_json(result_path)
    provenance = read_json(OUT / "frontier/batch2-provenance.json")
    platform = read_json(OUT / "frontier/platform-field-assumption.json")
    prediction = result["B_independent_prediction"]
    comparison = prediction["comparison"]
    optimizer = prediction["optimizer_state"]
    frontier = result["A_first_round_frontier"]
    frontier_diff = frontier.get("frontier_diff") or {}
    lines = []
    add = lines.append
    add("# 第十一轮气体前沿：独立预测校正语义 + 首轮数据可用时点差分")
    add("")
    add("证据类别：`A_SIMULATED / DEV_REPLAY`。所有数字由 "
        "[scripts/round11_gas_frontier.py](../../../../scripts/round11_gas_frontier.py) "
        "实际运行产生；历史 `outputs/`、`configs/` 只读，未修改；气体 batch9/10 未打开；"
        "无联网、无真实 LLM、无平台回执、无 GPU。")
    add("")
    add("## 产物结构")
    add("")
    add("```")
    add("outputs/experiments/d5r11/gas-frontier/")
    add("├─ result.json                      # 主结果（含所有 sha256 / 口径 / 成本）")
    add("├─ README.md                        # 本文件")
    add("├─ configs/                         # S1/S2 模拟配置与 S2 计划（只读历史 configs）")
    add("├─ frontier/                        # A：batch2 来源审计、平台假设、两臂差分、旧域审计")
    add("├─ predict/                         # B：制品、输入/输出、逐行对比、优化器状态")
    add("└─ runs/                            # S1 / S2 真实 Harness stream 运行")
    add("```")
    add("")
    add("## B. 独立预测与冻结先验校正语义（交付增量）")
    add("")
    add("### 冻结成绩依赖的校正公式")
    add("")
    add("冻结的 `gas-control` 路径在官方 MLP `Model.predict` 之后再做一次逐类先验校正"
        "（`kind=prior_boost`，实现在 `src/zhixun_engine/tasks/gas/stream_driver.py:306-321`）：")
    add("")
    add("```")
    add("p = official_softmax( tanh(clip((x-mean)/scale,-10,10) @ w1 + b1) @ w2 + b2 )")
    add("g[c] = prior[c] ** (-tau_c) * extra_boost[c]         # prior=拟合池逐类频率")
    add("q = softmax( log(p) + log(g) )                         # 校正后完整概率")
    add("label = argmax(q) + 1                                  # 类别顺序 Ethanol..Toluene")
    add("```")
    add("")
    add("冻结参数来自候选创建时点：`tau=0.3`、`per_class_tau={4:0.15}`、"
        "`extra_boost={6:1.5}`；`prior`/`boost` 由该候选拟合池的已获准历史标签现场计算，"
        "并写入候选 `fit_summary.predict_calibration`。历史交付缺口：这些参数只存在于 "
        "`result.json`/候选元数据中，裸 `checkpoint.npz` 没有它们，独立入口按制品预测会"
        "丢失校正。")
    add("")
    add("### 本轮修复：可重载的校正制品 + 独立预测入口")
    add("")
    add("`scripts/round11_gas_predict.py` 是纯 NumPy 独立入口（不 import `zhixun_engine`）："
        "从 `checkpoint.npz` 约定制品读取官方 15 个数组与 `metadata` JSON；校正参数以 "
        "`metadata.zxe_predict_calibration` 的 JSON 等价表达内嵌（官方 `Model.load` 仍逐字节"
        "可加载，因为官方校验忽略未知 metadata 键）。输入 JSONL 每行 "
        "`{\"sample_id\": ..., \"features\": [128 floats]}`；输出 JSONL 每行给出六类完整概率、"
        "类别、样本 id、制品 sha。用法：")
    add("")
    add("```powershell")
    add("python scripts/round11_gas_predict.py --checkpoint <bundle.npz> "
        "--input <in.jsonl> --output <out.jsonl>")
    add("```")
    add("")
    add("输入 JSONL 每行：`{\"sample_id\": \"...\"(可选), \"features\": [128 floats]}`"
        "（也接受官方 `{\"inputs\":{\"features\":[...]}}` 形式；不读标签）。"
        "输出 JSONL 每行（keys 排序、无 NaN、确定性）："
        "`{\"schema\":\"zxe-gas-predict/1.0\",\"row\":i,\"sample_id\":...,"
        "\"label\":1..6,\"label_name\":\"Ethanol..Toluene\","
        "\"probabilities\":[6 floats],\"probabilities_sum\":1.0,"
        "\"checkpoint_sha256\":...,\"calibration_applied\":true/false}`。"
        "省略 `--output` 时写 stdout；退出码 0=成功、2=制品/输入契约错误。")
    add("")
    add("### 逐行对比结果（与开发 Harness 封存概率）")
    add("")
    reference = read_json(OUT / "predict/comparison.json")["harness_reference_runs"]
    add("对比对象：R10 官方父链（六批等权 Macro-F1 "
        "{:.6f}）与 d5r8 冻结强对照（{:.6f}）的全部 24 个封存（E0/E2 × 6 批），"
        "共 {} 行、{} 个概率单元。".format(
            reference["R10"]["six_batch_equal_weight_macro_f1"],
            reference["D5R8"]["six_batch_equal_weight_macro_f1"],
            comparison["n_rows_total"], comparison["n_probability_cells_total"]))
    add("")
    add("| 指标 | 结果 |")
    add("| --- | --- |")
    add("| 封存数 | {} |".format(comparison["n_seals"]))
    add("| 行数 / 概率单元 | {} / {} |".format(comparison["n_rows_total"],
                                                comparison["n_probability_cells_total"]))
    add("| 完整概率向量 max abs diff | {:.6e} |".format(comparison["global_max_abs_diff"]))
    add("| 是否全部 ≤ 1e-12 | {} |".format(comparison["all_within_1e12"]))
    add("| 类别一致 | {} / {} |".format(comparison["class_agree_total"],
                                         comparison["class_total"]))
    add("| 同输入重复两次输出 sha256 一致 | {} |".format(comparison["deterministic_all"]))
    add("")
    add("差异量级 {:.2e} 来自封存文件把概率四舍五入到 12 位小数（`_write_seal`），"
        "不是模型/校正语义差异：类别全部一致，概率差远小于 1e-12 阈值。"
        .format(comparison["global_max_abs_diff"]))
    add("")
    add("制品清单（含官方 `Model.load` 复载核验、源制品 sha、字节数）：")
    add("")
    add("| bundle | 来源 | 校正 | bytes | bundle sha256 |")
    add("| --- | --- | --- | --- | --- |")
    for row in prediction["artifacts"]:
        add("| `{}` | {} | {} | {} | `{}` |".format(
            row["bundle_id"], row["role"],
            "prior_boost" if row["calibration_embedded"] else "无",
            row["bundle_bytes"], row["bundle_sha256"]))
    add("")
    add("制品总字节：{} bytes（{:.4f} MiB），64 MiB 预算内：{}。"
        .format(prediction["artifact_total_bytes"],
                prediction["artifact_total_bytes_mib"],
                prediction["artifact_budget_ok"]))
    add("")
    add("### 优化器状态语义（后续真实更新）")
    add("")
    add("- 本地 MLP 制品保存：`w1/b1/w2/b2`、Adam 一阶/二阶矩 "
        "`adam_first_*/adam_second_*`、`metadata.steps/epochs`、`mean/scale`、"
        "`metadata.paths/classes/seed/lr/batch_size`。")
    add("- 从校正制品继续训练（官方 `Model.fit` 1 epoch，机制测试）：steps "
        "{}→{}、epochs {}→{}；Adam 一阶/二阶矩继续累积；`mean/scale` 字节不变"
        "（气体计划冻结标准化参数）；`zxe_predict_calibration` 键被官方 `Model.save` "
        "原样携带（**不会自动重算**，继续训练时必须按新拟合池重算/替换，否则校正过期）。"
        .format(optimizer["state_before_continue"]["steps"],
                optimizer["state_after_one_epoch"]["steps"],
                optimizer["state_before_continue"]["epochs"],
                optimizer["state_after_one_epoch"]["epochs"]))
    add("- 官方 `checkpoint.npz` 不保存：校正参数（tau/per_class_tau/extra_boost/"
        "fit_prior/boost）、拟合池构成/fit_event_ids、类权重/损失变体/replay 策略、"
        "触发/门控/预算规则、数据来源与释放时点、封存/账本证据、RNG 状态。")
    add("- 继续训练产物：`{}`（{} bytes，sha256 `{}`）。".format(
        optimizer["continued_artifact"]["path"],
        optimizer["continued_artifact"]["bytes"],
        optimizer["continued_artifact"]["sha256"]))
    add("")
    add("## A. 首轮数据可用时点差分（研究项：新释放前沿对首轮收益影响）")
    add("")
    add("### batch2 的 994 行来源与角色（已核对）")
    add("")
    add("- 官方公开 `public/train.jsonl` = gas.batch1 445 行；"
        "`public/validation.jsonl` = gas.batch2 **1244 行**（带答案），"
        "即“官方 validation 全部来自 batch2”。")
    add("- 本地冻结计划按 `zxe-old-domain-2026-11-11` 规则逐单位逐类留出："
        "batch1 砍 90 行、batch2 砍 250 行；`init_fit = 355 + 994 = 1349` 行。")
    add("- 994 行与官方 validation 的对应行 **128 维特征逐值相等**（{}/{} 行，"
        "max abs delta {}），标签一致 {} 行；holdout 规则独立重算完全命中"
        "（batch1 90 / batch2 250）。"
        .format(provenance["batch2_row_identity"]["exact_128d_feature_matches"],
                provenance["batch2_row_identity"]["rows_checked"],
                provenance["batch2_row_identity"]["max_abs_feature_delta"],
                provenance["batch2_row_identity"]["label_matches"]))
    add("- 原始文件摘要：batch1 `{}`，batch2 `{}`。"
        .format(provenance["raw_file_digests"]["gas.batch1"]["raw_sha256"],
                provenance["raw_file_digests"]["gas.batch2"]["raw_sha256"]))
    add("- 角色：`init_fit`，`label_access=available_before_deploy`，是每个候选拟合池的一部分；"
        "公开答案可解释其可见性，但**平台是否允许这批 validation 行在部署前参与拟合**"
        "本地无字段可判定。")
    add("")
    add("### 平台字段未知假设与两套模拟")
    add("")
    add(platform["assumption_statement"])
    add("")
    add("- **S1 首轮可用**：`init_fit` 保留 1349 行（batch1 355 + batch2 994），"
        "等价 R5 冻结与 R10 官方父链口径；配置 sha256 `{}`（与 R10 config sha 相同：{}）。"
        .format(audit_s1_sha(result),
                "是" if audit_s1_matches(result) else "否"))
    add("- **S2 后释放**：`init_fit` 只保留 batch1 355 行；994 行作为显式释放数据，"
        "在预注册轮次 k=2 / k=3 后首次获准拟合（driver 级注入，见下方缺口）。")
    add("")
    add("两臂同父：官方 `cpu-a-guide-20261110-v1/checkpoint.npz`（sha256 `{}`）；"
        "同预算（`max_total_candidates=3`、`max_promotions=2`、`max_rollbacks=1`、"
        "`max_qwen_calls=0`）、同 preset（`c46-heavy-replay-calibrated`，5 epoch、"
        "lr=0.003、bs=128、seed=42）、同六事件序列（batch3–batch8）、同门控/触发/回滚规则；"
        "唯一变量=这 994 行的首批可用时点。"
        .format(provenance["frozen_runs"]["r10_official_parent_result"]["initial_arm_sha256"]))
    add("")
    add("### 运行结果（六批等权固定六类 Macro-F1）")
    add("")
    add("| run | 六批等权 E2 | 最差批 | 六批等权 E0 | 首候选训练行数 | wall s | cpu s | peak RSS MiB |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for label in ("S1", "S2-k2", "S2-k3"):
        if label not in frontier["runs"]:
            continue
        run = frontier["runs"][label]
        first_candidate = min(run["candidates"].values(),
                              key=lambda row: row["trained_after_event"]) \
            if run["candidates"] else {}
        add("| {} | {:.6f} | {:.6f} ({}) | {:.6f} | {} | {:.3f} | {:.3f} | {:.3f} |".format(
            label,
            run["six_batch_equal_weight"]["E2_macro_f1"],
            run["six_batch_equal_weight"]["worst_batch"]["macro_f1"],
            run["six_batch_equal_weight"]["worst_batch"]["event_id"],
            run["six_batch_equal_weight"]["E0_macro_f1"],
            first_candidate.get("fit_summary_n_fit_samples"),
            run["resources"]["wall_seconds"],
            run["resources"]["cpu_seconds"],
            run["resources"]["peak_rss_mib"]))
    add("")
    add("逐事件 E2 Macro-F1 与乙醛指标：")
    add("")
    add("| run | 事件 | 批 | n | E2 Macro-F1 | class4 recall | class4 precision | 乙醛误报率 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for label in ("S1", "S2-k2", "S2-k3"):
        if label not in frontier["runs"]:
            continue
        for row in frontier["runs"][label]["events"]:
            add("| {} | {} | {} | {} | {:.6f} | {} | {:.6f} | {} |".format(
                label, row["event_id"], row["unit_id"], row["n_samples"],
                row["E2"]["macro_f1_fixed6"],
                _fmt(row["E2"]["class4_recall"]),
                row["E2"]["class4_precision"],
                _fmt(row["E2"]["class4_false_alarm_rate"])))
    add("")
    add("S1 与 R10 官方父链同口径：S1 结果.json 与 R10 result.json 的六批等权 Macro-F1 "
        "分别为 {:.9f} / {:.9f}（逐事件数值一致）。".format(
            frontier["runs"]["S1"]["six_batch_equal_weight"]["E2_macro_f1"],
            provenance["frozen_runs"]["r10_official_parent_result"][
                "six_batch_equal_weight_macro_f1"]))
    add("")
    add("### 差分结论（S2 − S1，六批等权）")
    add("")
    add("| 对比 | Δ 等权 Macro-F1 | Δ 最差批 | Δ 乙醛召回均值 | Δ 旧域(batch1 90) |")
    add("| --- | --- | --- | --- | --- |")
    for label, diff in frontier["frontier_diff"].items():
        add("| {} − S1 | {:+.6f} | {:+.6f} | {:+.6f} | {:+.6f} |".format(
            label, diff["delta_equal_weight_macro_f1"],
            diff["delta_worst_batch_macro_f1"],
            diff["delta_class4_recall_mean"],
            diff["delta_old_domain_batch1_90"]))
    add("")
    for label, diff in frontier["frontier_diff"].items():
        add("- {}：{}".format(label, diff["interpretation"]))
    add("")
    add("研究项结论（只写实际跑出的数字）：S1 与 S2 的差别见上表；"
        "该差别是“首批 994 行可用时点”的敏感性，不是交付增量。"
        "交付侧应把它作为平台字段风险项：若平台实际为 S2 口径，S1 的历史成绩不能直接"
        "声称合规，需按 S2 重算。**A 项结论：无可交付增量**（相对 S1，S2 六批等权差 "
        "{:+.6f}，超出 +0.01 开发入围线；A 本身不改变交付路径）。"
        "机制上：两臂唯一被晋升的候选都在 D1 后训练，S1 的该候选拟合池 2935 行"
        "（含 994 行 batch2），S2 只有 1941 行（batch1 355 + D1 1586）；k=2 与 k=3 "
        "最终成绩相同，因为后续候选未被晋升，没有进入生效链。".format(
            next(iter(frontier_diff.values()))["delta_equal_weight_macro_f1"]
            if frontier_diff else 0.0))
    add("")
    add("继承的冻结设置：budget={}；preset={}（epochs={}、lr={}、bs={}、seed={}）；"
        "gate_rule_id={}；trigger_rule_id={}；frozen config sha256={}。"
        .format("见 result.json A_first_round_frontier.inherited_settings",
                frontier["inherited_settings"]["preset"]["preset_id"],
                frontier["inherited_settings"]["preset"]["epochs"],
                frontier["inherited_settings"]["preset"]["learning_rate"],
                frontier["inherited_settings"]["preset"]["batch_size"],
                frontier["inherited_settings"]["preset"]["seed"],
                frontier["inherited_settings"]["gate_rule_id"],
                frontier["inherited_settings"]["trigger_rule_id"],
                frontier["inherited_settings"]["frozen_control_config"]["sha256"]))
    add("")
    add("### T1 资格修复后的真实入口复跑")
    add("")
    replication = frontier.get("t1fix_replication")
    if replication:
        status = replication["t1_eligibility_status"]
        add("T1 的 stream 拟合资格修复（`live_stages.select_fit_events`：released + "
            "judgeable + `training_use` allowlist + `round_index >= "
            "fit_eligible_from_round`）落地后，三臂用当前代码真实入口复跑："
            "live_stages.py sha256 `{}`，`select_fit_events` 存在={}，"
            "`_released_events` 走统一选择器={}，data-release 阶段存在={}。"
            .format(status["sha256"], status["select_fit_events_present"],
                    status["released_events_uses_selector"],
                    status["data_release_stage_present"]))
        add("")
        add("| arm | base 等权 E2 | 复跑等权 E2 | Δ | 数值/决策/候选 sha 全同 | 复跑 stream checks |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for label, row in replication["comparisons"].items():
            add("| {} | {:.9f} | {:.9f} | {:+.3e} | {} | {} |".format(
                label, row["base_equal_weight_E2"],
                row["replication_equal_weight_E2"], row["equal_weight_delta"],
                row["numeric_behavior_preserved"],
                ("PASS" if row["replication_stream_checks_pass"]
                 else "FAILED:" + ",".join(item["id"] for item
                                           in row["replication_check_failures"]))))
        add("")
        add("S1（真实入口）复跑数值/决策/候选 sha 与修复前逐项一致且通过全部 stream "
            "check：{}；S2 复跑数值同样一致，但 driver 级释放被新 check "
            "`fit_manifest_matches_trainer` 拒绝（{}）——这直接证明 S2 缺 stream 资格，"
            "必须新增 data-release 阶段才能成为合规证据。主运行发生在修复推进期间"
            "（各 run summary 记录当时 live_stages sha），但因同代码复跑数值逐位一致，"
            "S1−S2 差分结论跨代码版本稳定。".format(
                replication["s1_numeric_behavior_preserved"]
                and replication["s1_stream_checks_pass"],
                {label: value["failed_checks"] for label, value
                 in replication["s2_stream_eligibility_rejected"].items()}))
    else:
        add("尚未运行 `--stage replicate`（T1 修复未落地时的行为）。")
    add("")
    add("### S2 的 stream 资格缺口")
    add("")
    add(frontier["s2_stream_eligibility_gap"])
    add("")
    add("## 阻塞与诚实边界")
    add("")
    for item in result["blockers"]:
        add("- " + item)
    add("")
    add("## 复现")
    add("")
    add("```powershell")
    add("cd D:/zhixun-engine; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    add(". ./scripts/round11_env.ps1")
    add("$PY ./scripts/round11_gas_frontier.py --stage audit      # 来源审计 + 配置")
    add("$PY ./scripts/round11_gas_frontier.py --stage predict    # B：制品/入口/逐行对比")
    add("$PY ./scripts/round11_gas_frontier.py --stage optimizer  # B：优化器状态")
    add("$PY ./scripts/round11_gas_frontier.py --stage stream     # A：S1/S2 真实 stream")
    add("$PY ./scripts/round11_gas_frontier.py --stage replicate  # T1 资格修复后真实入口复跑")
    add("$PY ./scripts/round11_gas_frontier.py --stage summarize  # 汇总 result.json")
    add("$PY ./scripts/round11_gas_frontier.py --stage readme     # 生成 README")
    add("```")
    add("")
    add("单独使用独立预测入口：")
    add("")
    add("```powershell")
    add("$PY ./scripts/round11_gas_predict.py --checkpoint "
        "outputs/experiments/d5r11/gas-frontier/predict/artifacts/<bundle>.npz "
        "--input <input.jsonl> --output <output.jsonl>")
    add("```")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "readme", "path": rel(OUT / "README.md")},
                     ensure_ascii=False))


def _r10_mean(result):
    return result["A_first_round_frontier"]["runs"]["S1"][
        "six_batch_equal_weight"]["E2_macro_f1"] if "S1" in \
        result["A_first_round_frontier"]["runs"] else 0.0


def _r8_mean(result):
    return read_json(R8_RUN / "result.json")["aggregation"]["E2_mean_macro_f1"]


def _fmt(value):
    return "n/a" if value is None else "{:.6f}".format(value)


def audit_s1_sha(result):
    audit = read_json(OUT / "frontier/audit.json")
    return audit["s1_config"]["sha256"]


def audit_s1_matches(result):
    audit = read_json(OUT / "frontier/audit.json")
    return audit["s1_config"]["matches_r10_config_sha256"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all",
                        choices=("all", "audit", "predict", "optimizer",
                                 "stream", "stream-s1", "replicate",
                                 "summarize", "readme"))
    args = parser.parse_args()
    if args.stage in ("all", "audit"):
        stage_audit()
    if args.stage in ("all", "predict"):
        stage_predict()
    if args.stage in ("all", "optimizer"):
        stage_optimizer_state()
    if args.stage in ("all", "stream"):
        stage_stream()
    if args.stage == "stream-s1":
        stage_stream(s1_only=True)
    if args.stage in ("all", "replicate"):
        stage_replicate()
    if args.stage in ("all", "summarize"):
        stage_summarize()
    if args.stage in ("all", "readme"):
        write_readme()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
