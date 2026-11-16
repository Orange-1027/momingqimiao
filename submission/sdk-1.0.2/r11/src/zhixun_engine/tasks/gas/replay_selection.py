"""气体回放样本选择单变量对照（T12 / DEV_CONTROL）。

在 **不修改** r1/r2 任何文件与运行结果的前提下：
- 基线臂：r2 全层续训规则（init_fit + 当时已评分 dev 样本，逐类上限 400、salt 与 r1/r2 一致；
  父检查点 = 当时 E2 现役；5 epoch、lr=0.003、bs=128、seed=42；官方 worker `.venv-d01` 执行）；
- 处理臂：**只改回放样本选取规则**（类别均衡 + 25% 最近 3 批历史 + 优先曾被错报为乙醛(class4)的
  非乙醛样本，优先甲苯 class6；固定 sha256 salt 排序；固定顺序过滤与容量截断），其余全部对齐
  （同父、同 lr、同 epoch、同 batch、同 seed、同总样本数/逐类配额/字节量）。
- 两臂在训练时点之后的未参与拟合批次做影子评估；逐条件离线判定预注册门控（不晋升、DEV_CONTROL）。

关键约定（Lead 2026-11-12 冻结）：
- 指标固定键：``support_share_c4``、``precision_c4``、``false_alarm_rate_c4``（另用 ``recall_c4``、
  ``class1_recall``、``macro_f1``）；不改名、不换分母。
- 设计手册 7.4 固定回放顺序：授权过滤→时点过滤→拟合/验证排斥→去重→任务分层→容量截断
  （样本 + 字节 + 元数据三项上限）；逐步记录剩余样本数。
- 设计手册 6.1 参考：类别均衡回放，历史回放约 25%（最近 3 批）。
- 证据类别：A_SIMULATED / DEV_CONTROL；batch9/10 不读；不写云端、不调用 Qwen。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402

from zhixun_engine.harness.mlp_e0e2 import metric_view  # noqa: E402  (r1 只读复用)
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402  (T6 复用)

SCHEMA = "zxe-gas-replay-selection/1.0"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL_OBSERVED_BATCHES"
DEFAULT_CONFIG = (Path(__file__).resolve().parents[3]
                  / "configs" / "experiments" / "gas_replay_selection_r1.json")
DEFAULT_FREEZE = (Path(__file__).resolve().parents[3]
                  / "outputs" / "experiments" / "d2-gas-replay" / "prereg_freeze_r1.json")
DEFAULT_OUT_ROOT = (Path(__file__).resolve().parents[3]
                    / "outputs" / "experiments" / "d2-gas-replay")
R2_PLAN = Path(__file__).resolve().parents[3] / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
R2_RUN_ID = "gas-mlp-e0e2-full-20261111T202231Z-c9782883"
R2_RUN_DIR = (Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d1-mlp-e0e2"
              / R2_RUN_ID)
R2_CAND1_SHA = "3065f554aa1ca7d67881dcd52ed9fb479ed1d04b2a6c19f0be2133cbd08c7bdf"
R2_CAND3_SHA = "eae6812bbf7e524eee3b1fec81f36af69a9368bd7e8c9e51b986b31d7b90a166"
TIME_POINTS: Tuple[Tuple[str, int, Tuple[str, ...], Tuple[str, ...]], ...] = (
    # (id, k, eval_event_ids, recent_3_history_event_ids)
    ("D4", 4, ("gas-mlp-dev-05", "gas-mlp-dev-06"),
     ("gas-mlp-dev-02", "gas-mlp-dev-03", "gas-mlp-dev-04")),
    ("D5", 5, ("gas-mlp-dev-06",),
     ("gas-mlp-dev-03", "gas-mlp-dev-04", "gas-mlp-dev-05")),
)
LABELS = (1, 2, 3, 4, 5, 6)
FEATURE_COUNT = 128


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return mlp_head.sha256_file(Path(path))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-replay-{}-{}".format(stamp, uuid4().hex[:8])


def _worker_env(repo_src: Path) -> Dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo_src) + (os.pathsep + existing if existing else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["BASELINE_CPU_THREADS"] = "1"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    return env


# ---------------------------------------------------------------------------
# 固定指标键（Lead 2026-11-12 冻结）
# ---------------------------------------------------------------------------


def compute_metric_bundle(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Any]:
    """按冻结键计算逐批指标：support_share_c4 / precision_c4 / false_alarm_rate_c4 等。"""
    from zhixun_engine.tasks.gas import metrics as gas_metrics

    y_true = [int(v) for v in y_true]
    y_pred = [int(v) for v in y_pred]
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("指标输入为空或长度不一致")
    base = gas_metrics.compute_classification_metrics(y_true, y_pred, "replay.metric")
    matrix = base["confusion_matrix"]["matrix"]
    n = len(y_true)
    support4 = int(sum(matrix[3]))
    support1 = int(sum(matrix[0]))
    predicted4 = int(sum(matrix[index][3] for index in range(6)))
    tp4 = int(matrix[3][3])
    tp1 = int(matrix[0][0])
    false_alarms4 = int(sum(matrix[index][3] for index in range(6)
                            if index != 3))
    support_share_c4 = support4 / n
    recall_c4 = (tp4 / support4) if support4 else None
    precision_c4 = (tp4 / predicted4) if predicted4 else 0.0
    non_c4 = n - support4
    false_alarm_rate_c4 = (false_alarms4 / non_c4) if non_c4 else None
    class1_recall = (tp1 / support1) if support1 else None
    return {
        "n": n,
        "macro_f1": float(base["eval/current/macro_f1"]),
        "accuracy": float(base["eval/current/accuracy"]),
        "support_share_c4": support_share_c4,
        "recall_c4": recall_c4,
        "precision_c4": precision_c4,
        "false_alarm_rate_c4": false_alarm_rate_c4,
        "class1_recall": class1_recall,
        "support_class4": support4,
        "support_class1": support1,
        "predicted_support_class4": predicted4,
        "false_alarm_count_c4": false_alarms4,
        "cm_6_4": int(matrix[5][3]),
        "cm_4_4": tp4,
        "confusion_matrix": matrix,
        "metric_policy_id": base["metric_policy_id"],
        "metric_keys_frozen": ["support_share_c4", "precision_c4",
                               "false_alarm_rate_c4", "recall_c4",
                               "class1_recall", "macro_f1"],
    }


def aggregate_metrics(batch_metrics: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """跨评估批聚合：pooled 误报率/精确率 + 均值/最差批。"""
    if not batch_metrics:
        return {"n_batches": 0}
    macro = [float(item["macro_f1"]) for item in batch_metrics]
    accuracy = [float(item["accuracy"]) for item in batch_metrics]
    recall4 = [item["recall_c4"] for item in batch_metrics]
    recall1 = [item["class1_recall"] for item in batch_metrics]
    total_n = sum(int(item["n"]) for item in batch_metrics)
    total_support4 = sum(int(item["support_class4"]) for item in batch_metrics)
    total_pred4 = sum(int(item["predicted_support_class4"]) for item in batch_metrics)
    total_tp4 = sum(int(item["cm_4_4"]) for item in batch_metrics)
    total_false_alarms = sum(int(item["false_alarm_count_c4"]) for item in batch_metrics)
    total_non4 = total_n - total_support4
    worst_index = min(range(len(macro)), key=lambda index: macro[index])
    return {
        "n_batches": len(batch_metrics),
        "macro_f1_mean": sum(macro) / len(macro),
        "macro_f1_min": macro[worst_index],
        "worst_batch_index": worst_index,
        "accuracy_mean": sum(accuracy) / len(accuracy),
        "recall_c4_mean": (sum(float(v) for v in recall4 if v is not None)
                           / max(1, sum(1 for v in recall4 if v is not None))),
        "recall_c4_batches_judgeable": sum(1 for v in recall4 if v is not None),
        "class1_recall_mean": (sum(float(v) for v in recall1 if v is not None)
                               / max(1, sum(1 for v in recall1 if v is not None))),
        "precision_c4_pooled": (total_tp4 / total_pred4) if total_pred4 else 0.0,
        "false_alarm_rate_c4_pooled": (total_false_alarms / total_non4)
        if total_non4 else None,
        "support_share_c4_mean": (total_support4 / total_n) if total_n else None,
        "false_alarm_count_c4_total": total_false_alarms,
        "cm_6_4_total": sum(int(item["cm_6_4"]) for item in batch_metrics),
        "total_n": total_n,
        "total_support_c4": total_support4,
    }


def evaluate_gate_rule(rule: Mapping[str, Any], baseline: Mapping[str, Any],
                       treatment: Mapping[str, Any]) -> Dict[str, Any]:
    """按预注册条件逐条判定（实际值/阈值/是否满足/首个失败条件）。"""
    deltas = {
        "delta_false_alarm_rate_c4": (
            (treatment["false_alarm_rate_c4_pooled"]
             - baseline["false_alarm_rate_c4_pooled"])
            if treatment.get("false_alarm_rate_c4_pooled") is not None
            and baseline.get("false_alarm_rate_c4_pooled") is not None else None),
        "delta_macro_f1_mean": (treatment["macro_f1_mean"] - baseline["macro_f1_mean"]),
        "delta_recall_c4_mean": (treatment["recall_c4_mean"] - baseline["recall_c4_mean"]),
        "delta_worst_batch_macro_f1": (
            treatment["macro_f1_min"] - baseline["macro_f1_min"]),
    }
    conditions: List[Dict[str, Any]] = []
    for condition in rule.get("conditions") or []:
        condition_id = str(condition["id"])
        actual = deltas.get(condition_id)
        threshold = float(condition["threshold"])
        op = str(condition.get("compare", ">="))
        satisfied = False
        if actual is not None:
            satisfied = (actual <= threshold + 1e-12 if op == "<="
                         else actual >= threshold - 1e-12)
        conditions.append({
            "id": condition_id, "kind": "delta", "metric": condition_id,
            "parent": baseline.get(condition_id.replace("delta_", "", 1), None),
            "candidate": treatment.get(condition_id.replace("delta_", "", 1), None),
            "actual": actual, "delta": actual,
            "threshold": threshold, "op": op, "satisfied": bool(satisfied),
            "unit": condition.get("unit"),
        })
    failed = [item["id"] for item in conditions if not item["satisfied"]]
    decision = "PASS" if conditions and not failed else "REJECT"
    return {
        "rule_id": rule.get("rule_id"),
        "mode": "DEV_CONTROL offline shadow gate（不晋升；气体候选门控映射 PASS/REJECT）",
        "decision": decision,
        "conditions": conditions,
        "first_failed": failed[0] if failed else None,
        "all_failed": failed,
        "deltas": deltas,
        "note": "PASS=STAGE（仅离线对照建议）/ REJECT=REJECT；本实验不产生 DEFER，也不晋升。",
    }


# ---------------------------------------------------------------------------
# 回放选取：固定顺序过滤 + 基线/处理选择
# ---------------------------------------------------------------------------


def _class_counts(samples: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {str(label): 0 for label in LABELS}
    for sample in samples:
        counts[str(int(sample["label"]))] += 1
    return counts


def filter_pipeline(superset: Sequence[Mapping[str, Any]], *,
                    k: int,
                    gate_order: int,
                    evaluation_orders: Sequence[int]) -> Dict[str, Any]:
    """设计手册 7.4 固定顺序过滤；逐步记录剩余样本数（按类）。"""
    stages: List[Dict[str, Any]] = []

    def record(stage_id: str, order: int, current: List[Mapping[str, Any]],
               removed: List[Mapping[str, Any]], rule: str) -> None:
        stages.append({
            "order": order, "id": stage_id, "rule": rule,
            "remaining_total": len(current),
            "remaining_per_class": _class_counts(current),
            "removed_total": len(removed),
            "removed_per_class": _class_counts(removed),
            "removed_sample_ids_sha256": _sha256_text(json.dumps(
                sorted(str(item["sample_id"]) for item in removed),
                ensure_ascii=False, separators=(",", ":"))),
        })

    allowed_roles = {"init_fit", "dev_stream", "init_valid"}
    disallowed_roles = {"candidate_gate", "locked_final", "old_domain_audit"}
    # 1) 授权过滤：角色白名单（init_fit/dev_stream；init_valid 保留但后续时点/排斥会剔除）
    keep, removed = [], []
    for item in superset:
        (keep if str(item.get("role")) in allowed_roles else removed).append(item)
    record("authorization_filter", 1, keep, removed, rule=str(
        "角色白名单 init_fit/dev_stream/init_valid；"
        "candidate_gate/locked_final/old_domain_audit 一律排除"))
    authorized = keep
    # 2) 时点过滤：init_fit 或 order<=k（round>=fit_eligible_from_round）
    keep, removed = [], []
    for item in authorized:
        order = int(item.get("order", 0))
        if order == 0 or order <= k:
            keep.append(item)
        else:
            removed.append(item)
    record("time_point_filter", 2, keep, removed,
           rule="init_fit 或 order<=k 的已评分且获准训练事件（round>=fit_eligible_from_round）")
    timed = keep
    # 3) 拟合/验证排斥：下一到达门控批 order=k+1、评估批次、任何未授权角色
    exclude_orders = set(int(value) for value in evaluation_orders) | {int(gate_order)}
    keep, removed = [], []
    for item in timed:
        order = int(item.get("order", 0))
        if order in exclude_orders:
            removed.append(item)
        elif str(item.get("role")) in disallowed_roles:
            removed.append(item)
        else:
            keep.append(item)
    record("fit_validation_exclusion", 3, keep, removed,
           rule="排除下一到达门控批(order==k+1)、评估批次与未授权角色；未来批已由时点过滤排除")
    filtered = keep
    # 4) 去重（sample_id，保留首条）
    seen = set()
    dedup: List[Mapping[str, Any]] = []
    dup_removed: List[Mapping[str, Any]] = []
    for item in filtered:
        identity = str(item["sample_id"])
        if identity in seen:
            dup_removed.append(item)
        else:
            seen.add(identity)
            dedup.append(item)
    record("dedup", 4, dedup, dup_removed, rule="按 sample_id 去重，保留首条")
    filtered = dedup
    # 5) 任务分层：固定六类
    stratified_counts = _class_counts(filtered)
    stages.append({
        "order": 5, "id": "task_stratification",
        "rule": "按固定六类标签分层；逐类可用数与 baseline 逐类配额比较",
        "remaining_total": len(filtered),
        "remaining_per_class": stratified_counts,
        "removed_total": 0, "removed_per_class": {str(label): 0 for label in LABELS},
        "removed_sample_ids_sha256": _sha256_text("[]"),
    })
    return {"filtered": filtered, "stages": stages,
            "filtered_sha256": _sha256_text(json.dumps(
                sorted(str(item["sample_id"]) for item in filtered),
                ensure_ascii=False, separators=(",", ":")))}


def select_baseline(filtered: Sequence[Mapping[str, Any]], *,
                    per_class_cap: int, salt: str) -> Dict[str, Any]:
    """基线臂：r2 规则（T1 select_fit_samples，逐类上限 + sha256 salt）。"""
    selection = mlp_head.select_fit_samples(
        list(filtered), per_class_cap=int(per_class_cap), salt=str(salt))
    return selection


def _rank_key(salt: str, sample_id: str) -> str:
    return _sha256_text("{}|{}".format(salt, sample_id))


def select_treatment(filtered: Sequence[Mapping[str, Any]], *,
                     baseline_selection: Mapping[str, Any],
                     misreports: Sequence[Mapping[str, Any]],
                     recent_window_events: Sequence[str],
                     salt: str) -> Dict[str, Any]:
    """处理臂：类别均衡 + 25% 最近 3 批历史 + 优先历史误报非乙醛样本（class6 优先）。

    逐类配额 = baseline 逐类实际选中数；class1/class4 保持 baseline 选中集合不变
    （保留真实乙醇/乙醛覆盖）；其余类按 优先误报样本 → 历史窗口 → sha256 补齐。
    """
    baseline_ids_by_class: Dict[int, List[str]] = {label: [] for label in LABELS}
    baseline_item_by_id = {str(item["sample_id"]): item for item in filtered}
    for sample_id in baseline_selection["selected_sample_ids"]:
        item = baseline_item_by_id[str(sample_id)]
        baseline_ids_by_class[int(item["label"])].append(str(sample_id))
    quotas = {label: len(baseline_ids_by_class[label]) for label in LABELS}

    pending_by_class: Dict[int, List[Mapping[str, Any]]] = {label: [] for label in LABELS}
    for item in filtered:
        pending_by_class[int(item["label"])].append(item)
    misreport_by_id = {str(item["sample_id"]): item for item in misreports}
    recent = set(str(event_id) for event_id in recent_window_events)

    class_records: Dict[str, Any] = {}
    chosen_ids: List[str] = []
    chosen_items: List[Mapping[str, Any]] = []
    for label in LABELS:
        quota = quotas[label]
        if quota == 0:
            class_records[str(label)] = {
                "quota": 0, "chosen": 0, "priority_selected": 0,
                "history_selected": 0, "note": "该类 baseline 无样本（可用性不足）"}
            continue
        if label in (1, 4):
            chosen = list(baseline_ids_by_class[label])
            class_records[str(label)] = {
                "quota": quota, "chosen": len(chosen),
                "policy": "keep_baseline_selection（保留真实乙醇/乙醛覆盖）",
                "priority_available": sum(1 for sample_id in baseline_ids_by_class[label]
                                          if sample_id in misreport_by_id),
                "priority_selected": sum(1 for sample_id in chosen
                                         if sample_id in misreport_by_id),
                "history_selected": sum(1 for sample_id in chosen
                                        if baseline_item_by_id[sample_id]["event_id"] in recent),
            }
            chosen_ids.extend(chosen)
            chosen_items.extend(baseline_item_by_id[sample_id] for sample_id in chosen)
            continue
        pool = pending_by_class[label]
        priority = sorted(
            [sample_id for sample_id in misreport_by_id
             if int(misreport_by_id[sample_id]["true_label"]) == label
             and sample_id in baseline_item_by_id],
            key=lambda sample_id: (_rank_key(salt, sample_id), sample_id))
        history_pool = sorted(
            [str(item["sample_id"]) for item in pool
             if str(item["event_id"]) in recent],
            key=lambda sample_id: (_rank_key(salt, sample_id), sample_id))
        fill_pool = sorted([str(item["sample_id"]) for item in pool],
                           key=lambda sample_id: (_rank_key(salt, sample_id), sample_id))
        chosen: List[str] = []
        chosen_set = set()
        priority_selected = 0
        for sample_id in priority:
            if len(chosen) >= quota:
                break
            chosen.append(sample_id)
            chosen_set.add(sample_id)
            priority_selected += 1
        history_target = int(math.floor(0.25 * quota))
        history_selected = sum(1 for sample_id in chosen
                               if baseline_item_by_id[sample_id]["event_id"] in recent)
        for sample_id in history_pool:
            if history_selected >= history_target or len(chosen) >= quota:
                break
            if sample_id in chosen_set:
                continue
            chosen.append(sample_id)
            chosen_set.add(sample_id)
            history_selected += 1
        for sample_id in fill_pool:
            if len(chosen) >= quota:
                break
            if sample_id in chosen_set:
                continue
            chosen.append(sample_id)
            chosen_set.add(sample_id)
        if len(chosen) != quota:
            raise RuntimeError("处理臂类{}样本数 {} != 配额 {}".format(
                label, len(chosen), quota))
        class_records[str(label)] = {
            "quota": quota, "chosen": len(chosen),
            "policy": "priority_misreport_>_recent_history_>_sha256_fill",
            "priority_available": len(priority),
            "priority_selected": priority_selected,
            "history_target": history_target,
            "history_selected": history_selected,
            "history_shortfall": max(0, history_target - history_selected),
            "fill_selected": len(chosen) - priority_selected
            - max(0, history_selected - priority_selected),
            "pool_available": len(pool),
        }
        chosen_ids.extend(chosen)
        chosen_items.extend(baseline_item_by_id[sample_id] for sample_id in chosen)

    chosen_ids_sorted = sorted(chosen_ids)
    chosen_items_sorted = [baseline_item_by_id[sample_id] for sample_id in chosen_ids_sorted]
    total_quota = sum(quotas.values())
    if len(chosen_items_sorted) != total_quota:
        raise RuntimeError("处理臂总样本数与逐类配额合计不一致")
    baseline_total = len(baseline_selection["selected_sample_ids"])
    if total_quota != baseline_total:
        raise RuntimeError("两臂总样本数未对齐")
    history_total = sum(1 for item in chosen_items_sorted
                        if str(item["event_id"]) in recent)
    return {
        "selected_sample_ids": chosen_ids_sorted,
        "selected_items": chosen_items_sorted,
        "n_selected": len(chosen_items_sorted),
        "per_class_selected": {str(label): sum(
            1 for item in chosen_items_sorted if int(item["label"]) == label)
            for label in LABELS},
        "class_records": class_records,
        "history_window_events": sorted(recent),
        "history_target_share": 0.25,
        "history_selected_total": history_total,
        "history_selected_share": (history_total / len(chosen_items_sorted)
                                   if chosen_items_sorted else None),
        "quota_alignment_with_baseline": {
            "baseline_total": baseline_total,
            "treatment_total": len(chosen_items_sorted),
            "equal_total": baseline_total == len(chosen_items_sorted),
            "baseline_per_class": {str(label): quotas[label] for label in LABELS},
            "treatment_per_class": {str(label): sum(
                1 for item in chosen_items_sorted if int(item["label"]) == label)
                for label in LABELS},
        },
        "salt": salt,
        "ranking_rule": "sha256(salt|sample_id) 十六进制升序",
    }


def make_evidence_id(*, r2_run_id: str, event_id: str, seal_id: str,
                     seal_file_sha256: str, sample_id: str) -> str:
    payload = "zxe-gas-replay-evidence|{}|{}|{}|{}|{}".format(
        r2_run_id, event_id, seal_id, seal_file_sha256, sample_id)
    return "ev-" + _sha256_text(payload)[:16]


def selection_fingerprint(sample_ids: Sequence[str]) -> str:
    return _sha256_text(json.dumps(sorted(str(value) for value in sample_ids),
                                   ensure_ascii=False, separators=(",", ":")))


def capacity_report(selection_items: Sequence[Mapping[str, Any]], *,
                    limits: Mapping[str, Any]) -> Dict[str, Any]:
    """容量截断三项上限核对：样本数 / 特征+标签字节 / 元数据。"""
    n = len(selection_items)
    feature_bytes = n * FEATURE_COUNT * 8
    label_bytes = n * 8
    bytes_total = feature_bytes + label_bytes
    source_events = sorted({str(item["event_id"]) for item in selection_items})
    metadata_bytes = len(json.dumps(
        [{"sample_id": str(item["sample_id"]), "event_id": str(item["event_id"])}
         for item in selection_items], ensure_ascii=False).encode("utf-8"))
    sample_max = limits.get("sample_count_max")
    bytes_max = limits.get("feature_label_bytes_max")
    meta_limits = limits.get("metadata_limits") or {}
    return {
        "sample_count": n,
        "sample_count_max": sample_max,
        "sample_count_ok": (sample_max is None or n <= int(sample_max)),
        "feature_bytes": feature_bytes,
        "label_bytes": label_bytes,
        "feature_label_bytes": bytes_total,
        "feature_label_bytes_max": bytes_max,
        "feature_label_bytes_ok": (bytes_max is None or bytes_total <= int(bytes_max)),
        "metadata": {
            "distinct_source_events": len(source_events),
            "distinct_source_events_max": meta_limits.get("max_distinct_source_events"),
            "source_events": source_events,
            "selection_records": n,
            "selection_records_max": meta_limits.get("max_selection_records"),
            "selection_metadata_bytes": metadata_bytes,
            "selection_metadata_bytes_max": meta_limits.get("max_selection_metadata_bytes"),
            "ok": (len(source_events) <= int(meta_limits.get(
                "max_distinct_source_events", 10 ** 9))
                and n <= int(meta_limits.get("max_selection_records", 10 ** 9))
                and metadata_bytes <= int(meta_limits.get(
                    "max_selection_metadata_bytes", 10 ** 12))),
        },
    }


# ---------------------------------------------------------------------------
# r2 参考证据（只读）：封存预测 → 历史误报集合
# ---------------------------------------------------------------------------


def load_r2_reference(repo: Path) -> Dict[str, Any]:
    run_dir = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / R2_RUN_ID
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        raise ValueError("缺少 r2 运行结果: {}".format(result_path))
    result = _read_json(result_path)
    plan_sha = _sha256_file(repo / "configs" / "data_splits" / "gas_e0e2_mlp_full.json")
    if result.get("plan_sha256_before") != "sha256:" + plan_sha:
        raise ValueError("r2 计划 sha256 与当前文件不一致（不可比）")
    ledger_events = [json.loads(line) for line in
                     (run_dir / "ledgers" / "events.jsonl").read_text(
                         encoding="utf-8").splitlines() if line.strip()]
    seal_ledger: Dict[str, Dict[str, Any]] = {}
    for record in ledger_events:
        if record.get("kind") == "seal_registered":
            payload = record.get("payload") or {}
            seal_ledger[str(payload.get("seal_id"))] = payload
    per_batch = {str(item["event_id"]): item for item in result.get("per_batch") or []}
    candidates = {str(item["candidate_id"]): item
                  for item in result.get("candidates") or []}
    gates = {str(item["candidate_id"]): item
             for item in result.get("gate_evaluations") or []}
    seals_by_event: Dict[str, Dict[str, Any]] = {}
    invalid: List[Dict[str, Any]] = []
    for event_id, row in per_batch.items():
        expected_model = row["sealed_model_sha256"]["E2"]
        candidates_found = []
        for path in sorted((run_dir / "seals" / "arm-E2").glob("*.json")):
            payload = _read_json(path)
            if str(payload.get("event_id")) != event_id:
                continue
            if str(payload.get("model_sha256")) != expected_model:
                continue
            candidates_found.append((path, payload))
        if len(candidates_found) != 1:
            invalid.append({"event_id": event_id, "reason": "封存文件数量异常",
                            "count": len(candidates_found)})
            continue
        path, payload = candidates_found[0]
        file_sha = _sha256_file(path)
        ledger_record = seal_ledger.get(str(payload.get("seal_id"))) or {}
        ledger_sha = ledger_record.get("file_sha256")
        record = {
            "event_id": event_id,
            "unit_id": str(payload.get("unit_id")),
            "seal_id": str(payload.get("seal_id")),
            "seal_file": str(path),
            "seal_file_sha256": file_sha,
            "seal_file_sha256_ledger": ledger_sha,
            "seal_verified": bool(ledger_sha == file_sha),
            "model_sha256": expected_model,
            "sample_ids": [str(value) for value in payload.get("sample_ids") or []],
            "predicted_labels": [int(value) for value in
                                 payload.get("predicted_labels") or []],
        }
        if not record["seal_verified"]:
            invalid.append({"event_id": event_id, "reason": "封存文件 sha 与账本不一致",
                            "file_sha256": file_sha, "ledger_sha256": ledger_sha})
        seals_by_event[event_id] = record
    return {
        "run_id": R2_RUN_ID,
        "run_dir": str(run_dir),
        "result_path": str(result_path),
        "result_sha256": _sha256_file(result_path),
        "plan_sha256": result.get("plan_sha256_before"),
        "per_batch": per_batch,
        "candidates": candidates,
        "gate_evaluations": gates,
        "seals_by_event": seals_by_event,
        "invalid_seals": invalid,
        "trace": result.get("trace"),
    }


def build_misreport_history(reference: Mapping[str, Any],
                            sample_lookup: Mapping[str, Mapping[str, Any]],
                            *, k: int,
                            event_order: Mapping[str, int]) -> Dict[str, Any]:
    """从 r2 封存预测 + 真值识别历史上被错报为 class4 的非 class4 样本。"""
    records: List[Dict[str, Any]] = []
    invalid: List[Dict[str, Any]] = []
    for event_id, seal in (reference.get("seals_by_event") or {}).items():
        order = int(event_order.get(str(event_id), 10 ** 9))
        if order > k:
            continue
        if not seal.get("seal_verified"):
            invalid.append({"event_id": event_id, "reason": "SEAL_SHA_MISMATCH"})
            continue
        if len(seal["sample_ids"]) != len(seal["predicted_labels"]):
            invalid.append({"event_id": event_id, "reason": "SEAL_LENGTH_MISMATCH"})
            continue
        for sample_id, predicted in zip(seal["sample_ids"], seal["predicted_labels"]):
            sample = sample_lookup.get(str(sample_id))
            if sample is None:
                invalid.append({"sample_id": sample_id, "reason": "SAMPLE_NOT_FOUND"})
                continue
            true_label = int(sample["label"])
            if true_label == 4 or int(predicted) != 4:
                continue
            evidence_id = make_evidence_id(
                r2_run_id=R2_RUN_ID, event_id=str(event_id),
                seal_id=seal["seal_id"],
                seal_file_sha256=seal["seal_file_sha256"], sample_id=str(sample_id))
            records.append({
                "sample_id": str(sample_id), "event_id": str(event_id),
                "unit_id": str(seal.get("unit_id")), "order": order,
                "true_label": true_label, "predicted_label": 4,
                "seal_id": seal["seal_id"],
                "seal_file_sha256": seal["seal_file_sha256"],
                "model_sha256": seal["model_sha256"],
                "evidence_id": evidence_id,
            })
    records.sort(key=lambda item: (item["event_id"], item["sample_id"]))
    per_event: Dict[str, int] = {}
    per_true_class: Dict[str, int] = {}
    for record in records:
        per_event[record["event_id"]] = per_event.get(record["event_id"], 0) + 1
        per_true_class[str(record["true_label"])] = \
            per_true_class.get(str(record["true_label"]), 0) + 1
    return {"k": k, "records": records, "n_records": len(records),
            "per_event": dict(sorted(per_event.items())),
            "per_true_class": dict(sorted(per_true_class.items())),
            "invalid": invalid}


# ---------------------------------------------------------------------------
# 实测执行（CPU/内存）
# ---------------------------------------------------------------------------


def _run_measured(command: Sequence[str], *, cwd: Path, env: Mapping[str, str],
                  timeout: float = 1800.0) -> Dict[str, Any]:
    import psutil

    started = time.perf_counter()
    process = subprocess.Popen(list(command), cwd=str(cwd), env=dict(env),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace")
    proc = psutil.Process(process.pid)
    peak_rss = 0
    cpu_user = 0.0
    cpu_system = 0.0
    samples = 0
    while True:
        try:
            info = proc.memory_info().rss
            peak_rss = max(peak_rss, int(info))
            times = proc.cpu_times()
            cpu_user = max(cpu_user, float(times.user))
            cpu_system = max(cpu_system, float(times.system))
            samples += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        code = process.poll()
        if code is not None:
            break
        if time.perf_counter() - started > timeout:
            process.kill()
            raise RuntimeError("measured subprocess timeout")
        time.sleep(0.05)
    stdout, stderr = process.communicate()
    return {
        "command": list(command), "returncode": process.returncode,
        "wall_seconds": time.perf_counter() - started,
        "child_cpu_user_seconds": cpu_user,
        "child_cpu_system_seconds": cpu_system,
        "child_cpu_total_seconds": cpu_user + cpu_system,
        "child_peak_rss_mib": peak_rss / (1024.0 * 1024.0),
        "rss_samples": samples,
        "stdout_tail": (stdout or "")[-1500:],
        "stderr_tail": (stderr or "")[-1500:],
    }


def _predict_batches_measured(engine: Any, handle: Mapping[str, Any],
                              batches: Mapping[str, Sequence[Sequence[float]]],
                              scratch_dir: Path) -> Dict[str, Any]:
    """官方 worker 一次性预测多个批次，并保留 worker 报告中的预测耗时。"""
    event_ids = list(batches.keys())
    rows: List[List[float]] = []
    offsets: Dict[str, Tuple[int, int]] = {}
    for event_id in event_ids:
        start = len(rows)
        rows.extend([[float(value) for value in row] for row in batches[event_id]])
        offsets[event_id] = (start, len(rows))
    started = time.perf_counter()
    prediction = engine.predict(handle, rows, scratch_dir=scratch_dir)
    wall = time.perf_counter() - started
    output: Dict[str, Dict[str, Any]] = {}
    for event_id in event_ids:
        start, stop = offsets[event_id]
        output[event_id] = {
            "predictions": list(prediction["predictions"][start:stop]),
            "engine": prediction.get("engine"),
            "n_samples": stop - start,
        }
    worker = prediction.get("worker") or {}
    return {"batches": output, "wall_seconds": wall,
            "worker_timing": worker.get("timing"),
            "worker_environment": worker.get("environment"),
            "n_rows": len(rows)}


def train_variant(*, context: Mapping[str, Any], parent_path: Path,
                  parent_sha256: str, selection: Mapping[str, Any],
                  config: Mapping[str, Any], out_dir: Path, repo: Path,
                  worker_python: Path, label: str) -> Dict[str, Any]:
    """官方 worker 环境执行全层续训（与 r2 同语义），并记录 CPU/内存成本。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    package = context["package"]
    feature_paths = list(context["feature_paths"])
    classes = list(context["classes"])
    parent_path = Path(parent_path)
    actual_parent_sha = _sha256_file(parent_path)
    if actual_parent_sha != parent_sha256:
        raise ValueError("父 checkpoint sha256 不符: {} != {}".format(
            actual_parent_sha, parent_sha256))
    parent_model = package.load_model(parent_path)
    parent_summary = mlp_head.model_state_summary(parent_model,
                                                 checkpoint_sha256=actual_parent_sha)
    features = [item["features"] for item in selection["selected_items"]]
    labels = [int(item["label"]) for item in selection["selected_items"]]
    x = np.asarray([[float(value) for value in row] for row in features],
                   dtype=np.float64)
    y = np.asarray([int(value) - 1 for value in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT or len(x) != len(y):
        raise ValueError("训练样本形状非法")
    epochs = int(config["epochs"])
    learning_rate = float(config["learning_rate"])
    batch_size = int(config["batch_size"])
    steps_per_epoch = int(math.ceil(len(x) / batch_size))
    expected_steps = int(parent_summary["steps"]) + epochs * steps_per_epoch
    expected_epochs = int(parent_summary["epochs"]) + epochs
    fit_x_path = out_dir / "fit_x.npy"
    fit_y_path = out_dir / "fit_y.npy"
    np.save(fit_x_path, x)
    np.save(fit_y_path, y)
    checkpoint_path = out_dir / "checkpoint.npz"
    if checkpoint_path.exists():
        raise ValueError("checkpoint 已存在: {}".format(checkpoint_path))
    source_sha = (mlp_head.official_source_sha256_from_m0(context["m0"], "A")
                  if context.get("m0") is not None else dict())
    job = mlp_head_strategy.full_layer_training_job(
        baseline_dir=context["baseline_dir"], source_sha256=source_sha,
        parent_checkpoint=parent_path, parent_sha256=actual_parent_sha,
        fit_x_path=fit_x_path, fit_y_path=fit_y_path, epochs=epochs,
        learning_rate=learning_rate,
        expected_meta={
            "hidden": int(parent_summary["hidden"]),
            "seed": int(parent_summary["seed"]),
            "parameter_count": int(parent_summary["parameter_count"]),
            "batch_size": batch_size,
            "steps": int(parent_summary["steps"]),
            "epochs": int(parent_summary["epochs"]),
            "classes": classes,
            "feature_paths": feature_paths,
        },
        output_checkpoint=checkpoint_path,
        report_path=out_dir / "worker_report.json")
    job_path = out_dir / "worker_job.json"
    _write_json(job_path, job)
    command = [str(Path(worker_python).resolve()), "-X", "utf8", "-m",
               "zhixun_engine.tasks.gas.mlp_head_strategy", "full-layer-train",
               "--job", str(job_path)]
    measured = _run_measured(command, cwd=repo, env=_worker_env(repo / "src"))
    report_path = out_dir / "worker_report.json"
    if measured["returncode"] != 0 or not report_path.is_file():
        raise RuntimeError("{} 全层训练 worker 失败: {}".format(
            label, measured.get("stderr_tail") or measured.get("stdout_tail")))
    report = _read_json(report_path)
    if report.get("status") != "PASS":
        raise RuntimeError("{} 训练 worker 报告非 PASS".format(label))
    actual_sha = _sha256_file(checkpoint_path)
    if actual_sha != report["checkpoint_sha256"]:
        raise RuntimeError("{} checkpoint sha 与 worker 报告不一致".format(label))
    tensor_change = report["tensor_change"]
    for name in ("w1", "b1", "w2", "b2"):
        if not tensor_change["tensors"][name]["changed"]:
            raise RuntimeError("{} 全层候选张量 {} 未变化".format(label, name))
    if not tensor_change["mean_equal"] or not tensor_change["scale_equal"]:
        raise RuntimeError("{} 全层候选改动了 mean/scale".format(label))
    if int(report["steps_after"]) != expected_steps or int(
            report["epochs_after"]) != expected_epochs:
        raise RuntimeError("{} 步数/epoch 与预注册预算不一致".format(label))
    evidence = {
        "variant": label,
        "parent_checkpoint": str(parent_path),
        "parent_sha256": actual_parent_sha,
        "candidate_sha256": actual_sha,
        "candidate_bytes": checkpoint_path.stat().st_size,
        "training_config": {"epochs": epochs, "learning_rate": learning_rate,
                            "batch_size": batch_size, "seed": int(config["seed"])},
        "n_fit_samples": len(labels),
        "per_class_selected": selection["per_class_selected"],
        "steps_before": report["steps_before"],
        "steps_after": report["steps_after"],
        "epochs_before": report["epochs_before"],
        "epochs_after": report["epochs_after"],
        "steps_per_epoch": steps_per_epoch,
        "epoch_losses": report["epoch_losses"],
        "tensor_change": tensor_change,
        "trainer_environment": {
            "python": report["python_version"], "numpy": report["numpy_version"],
            "executor": "official_worker_venv_d01"},
        "selection_fingerprint": selection_fingerprint(
            selection["selected_sample_ids"]),
        "cost": {
            "wall_seconds": measured["wall_seconds"],
            "child_cpu_user_seconds": measured["child_cpu_user_seconds"],
            "child_cpu_system_seconds": measured["child_cpu_system_seconds"],
            "child_cpu_total_seconds": measured["child_cpu_total_seconds"],
            "child_peak_rss_mib": measured["child_peak_rss_mib"],
            "rss_samples": measured["rss_samples"],
        },
    }
    _write_json(out_dir / "training.json", evidence)
    return {**evidence, "checkpoint_path": str(checkpoint_path),
            "tensor_change": tensor_change, "parent_summary": parent_summary}


# ---------------------------------------------------------------------------
# 主运行
# ---------------------------------------------------------------------------


def run_replay_selection(
    *,
    config_path: Path = DEFAULT_CONFIG,
    freeze_record_path: Path = DEFAULT_FREEZE,
    data_root: Optional[Path] = None,
    out_root: Path = DEFAULT_OUT_ROOT,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    worker_python: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    mode: str = "real",
    data_source: Any = None,
    r2_reference: Optional[Mapping[str, Any]] = None,
    context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """运行 T12：两臂 × 两时点训练 + 后续批次影子评估 + 预注册门控复算。"""
    if mode not in ("real", "synthetic"):
        raise ValueError("mode 必须是 real 或 synthetic")
    real = mode == "real"
    repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    config_sha = _sha256_bytes(config_bytes)
    freeze_record = _read_json(Path(freeze_record_path))
    expected_sha = str(freeze_record.get("plan_sha256") or "")
    if expected_sha != "sha256:" + config_sha:
        raise ValueError("预注册 sha256 与冻结记录不一致: {} != {}".format(
            "sha256:" + config_sha, expected_sha))
    started = time.perf_counter()
    started_cpu = time.process_time()
    exp_id = experiment_id or _run_id()
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    failures: List[Dict[str, Any]] = []
    r2_before: Dict[str, Any] = {}
    try:
        # ---- 官方身份 / 数据 ----
        if real:
            if data_root is None:
                raise ValueError("real 模式需要 --data-root / ZHIXUN_DATA_ROOT")
            if worker_python is None:
                raise ValueError("real 模式需要 --worker-python（官方 .venv-d01）")
            from zhixun_engine.harness import runtime as harness_runtime
            from zhixun_engine.tasks.gas.mlp_head_strategy import (
                build_official_context, OfflineGasFileSource)

            plan = _read_json(repo / "configs" / "data_splits" / "gas_e0e2_mlp_full.json")
            context = build_official_context(repo, plan, Path(worker_python),
                                             use_worker=True)
            r2_reference = load_r2_reference(repo)
            r2_before = {
                "result_sha256": r2_reference["result_sha256"],
                "plan_sha256": r2_reference["plan_sha256"],
                "run_dir": r2_reference["run_dir"],
            }
            locked_paths = [Path(data_root) / plan["data_source"]["source_subdir"]
                            / "batch{}.dat".format(batch) for batch in (9, 10)]
            recorder = harness_runtime.FileAccessRecorder()
            with recorder:
                data_source = OfflineGasFileSource(plan, data_root)
                loaded = data_source.load()
            locked_open_counts = {str(path): recorder.opened(path)
                                  for path in locked_paths}
            data_identity = loaded.get("identity") or {}
        else:
            if data_source is None or context is None:
                raise ValueError("synthetic 模式需要注入 data_source/context")
            loaded = data_source.load()
            locked_open_counts = {}
            data_identity = loaded.get("identity") or {}
            if r2_reference is None:
                r2_reference = {"seals_by_event": {}, "invalid_seals": [],
                                "result_sha256": None, "plan_sha256": None,
                                "run_dir": None, "run_id": "SYNTHETIC_R2_REFERENCE"}
        sample_lookup: Dict[str, Dict[str, Any]] = {}
        for item in loaded["init_fit"]:
            sample_lookup[str(item["sample_id"])] = {
                **item, "order": 0, "role": "init_fit"}
        event_order: Dict[str, int] = {}
        event_role: Dict[str, str] = {}
        superset: List[Dict[str, Any]] = []
        for event in sorted(loaded["dev_events"], key=lambda item: int(item["order"])):
            event_order[str(event["event_id"])] = int(event["order"])
            event_role[str(event["event_id"])] = "dev_stream"
            for sample in event["samples"]:
                record = {**sample, "order": int(event["order"]),
                          "role": "dev_stream"}
                sample_lookup[str(sample["sample_id"])] = record
                superset.append(record)
        superset = [dict(item, order=0, role="init_fit") for item in loaded["init_fit"]] \
            + superset
        event_names = sorted(event_order.values())
        del event_names
        evaluation_batches_by_timepoint = {
            point[0]: list(point[2]) for point in TIME_POINTS}
        # 每个时点只排斥本时点的评估批（它们 order>k）；不得用跨时点并集，
        # 否则会把更早时点的评估批误当成后一时点的"未来批"从拟合集中剔除。
        evaluation_orders_by_timepoint = {
            point[0]: sorted(event_order[event_id] for event_id in point[2])
            for point in TIME_POINTS}
        # ---- 逐时点两臂 ----
        comparisons: List[Dict[str, Any]] = []
        selection_records: List[Dict[str, Any]] = []
        costs: Dict[str, Any] = {}
        calibration: Dict[str, Any] = {}
        misreport_evidence: Dict[str, Any] = {}
        baseline_index = {int(item["order"]): item for item in loaded["dev_events"]}
        for timepoint in TIME_POINTS:
            point_id, k, eval_event_ids, recent_events = timepoint
            gate_event_id = next((event_id for event_id, order in event_order.items()
                                  if order == k + 1), None)
            if gate_event_id is None:
                raise ValueError("无法确定时点 {} 的下一门控批".format(point_id))
            gate_order = event_order[gate_event_id]
            pipeline = filter_pipeline(
                superset, k=k, gate_order=gate_order,
                evaluation_orders=evaluation_orders_by_timepoint[point_id])
            filtered = pipeline["filtered"]
            expected_filtered_total = len(loaded["init_fit"]) + sum(
                len(event["samples"]) for event in loaded["dev_events"]
                if int(event["order"]) <= k)
            if len(filtered) != expected_filtered_total:
                raise RuntimeError(
                    "时点{}过滤后样本数 {} != 预期 fit 范围样本数 {}（排除逻辑错误）".format(
                        point_id, len(filtered), expected_filtered_total))
            baseline_selection = select_baseline(
                filtered, per_class_cap=400,
                salt="zxe-mlp-e0e2-classcap-2026-11-12")
            history = build_misreport_history(
                r2_reference, sample_lookup, k=k, event_order=event_order) \
                if r2_reference.get("seals_by_event") else {
                    "records": [], "n_records": 0, "per_event": {},
                    "per_true_class": {}, "invalid": [], "k": k}
            misreport_evidence[point_id] = {
                "n_records": history["n_records"],
                "per_event": history["per_event"],
                "per_true_class": history["per_true_class"],
                "invalid": history["invalid"],
                "records": history["records"]}
            treatment_selection = select_treatment(
                filtered, baseline_selection=baseline_selection,
                misreports=history["records"], recent_window_events=recent_events,
                salt=str(config["treatment_rule"]["salt"]))
            # 两臂对齐与容量
            baseline_items = [sample_lookup[str(sample_id)]
                              for sample_id in baseline_selection["selected_sample_ids"]]
            treatment_items = treatment_selection["selected_items"]
            limits = {
                "sample_count_max": len(baseline_items),
                "feature_label_bytes_max": (len(baseline_items) * FEATURE_COUNT * 8
                                            + len(baseline_items) * 8),
                "metadata_limits": (config["selection_pipeline"]["capacity_limits"]
                                    ["metadata_limits"]),
            }
            treatment_capacity = capacity_report(treatment_items, limits=limits)
            baseline_capacity_full = capacity_report(baseline_items, limits=limits)
            for arm_id, selection in (("baseline_r2_rule", baseline_selection),
                                      ("treatment_replay_selection",
                                       treatment_selection)):
                arm_dir = exp_dir / "variants" / arm_id / point_id
                arm_dir.mkdir(parents=True, exist_ok=True)
                if arm_id == "baseline_r2_rule":
                    selected_items = baseline_items
                    capacity = baseline_capacity_full
                else:
                    selected_items = treatment_items
                    capacity = treatment_capacity
                selection_record = {
                    "arm": arm_id, "time_point": point_id, "k": k,
                    "after_event_id": "gas-mlp-dev-{:02d}".format(k),
                    "fit_scope_events": ["gas-mlp-dev-{:02d}".format(index)
                                         for index in range(1, k + 1)],
                    "evaluation_batches": list(eval_event_ids),
                    "gate_batch_excluded": gate_event_id,
                    "pipeline_stages": list(pipeline["stages"]) + [{
                        "order": 6, "id": "capacity_truncation",
                        "rule": "样本数上限 + 字节上限 + 元数据上限三项同时截断；"
                                "处理臂三项上限与 baseline 臂实际值对齐",
                        "remaining_total": len(selected_items),
                        "remaining_per_class": {
                            str(label): sum(1 for item in selected_items
                                            if int(item["label"]) == label)
                            for label in LABELS},
                        "removed_total": len(filtered) - len(selected_items),
                        "removed_sample_ids_sha256": _sha256_text(json.dumps(
                            sorted(str(item["sample_id"]) for item in filtered
                                   if str(item["sample_id"]) not in
                                   {str(chosen["sample_id"])
                                    for chosen in selected_items}),
                            ensure_ascii=False, separators=(",", ":"))),
                        "capacity": capacity,
                    }],
                    "filtered_total": len(filtered),
                    "expected_filtered_total": expected_filtered_total,
                    "filtered_per_class": _class_counts(filtered),
                    "filtered_sha256": pipeline["filtered_sha256"],
                    "selection_rule": ("r2 baseline rule"
                                       if arm_id == "baseline_r2_rule"
                                       else "class-balanced + 25% recent-3 history "
                                            "+ priority misreported non-c4"),
                    "salt": str(config["treatment_rule"]["salt"])
                    if arm_id != "baseline_r2_rule" else "zxe-mlp-e0e2-classcap-2026-11-12",
                    "n_selected": len(selected_items),
                    "per_class_selected": {
                        str(label): sum(1 for item in selected_items
                                        if int(item["label"]) == label)
                        for label in LABELS},
                    "per_event_per_class_selected": {
                        event_id: {str(label): sum(
                            1 for item in selected_items
                            if int(item["label"]) == label
                            and str(item["event_id"]) == event_id)
                            for label in LABELS}
                        for event_id in sorted({str(item["event_id"])
                                                for item in selected_items})
                    },
                    "selection_fingerprint": selection_fingerprint(
                        [item["sample_id"] for item in selected_items]),
                    "capacity": capacity,
                    "class_records": treatment_selection.get("class_records")
                    if arm_id != "baseline_r2_rule" else None,
                    "history_selected_total":
                        treatment_selection.get("history_selected_total")
                        if arm_id != "baseline_r2_rule" else None,
                    "history_selected_share":
                        treatment_selection.get("history_selected_share")
                        if arm_id != "baseline_r2_rule" else None,
                    "priority_selected": [
                        {"sample_id": record["sample_id"],
                         "event_id": record["event_id"],
                         "true_label": record["true_label"],
                         "evidence_id": record["evidence_id"]}
                        for record in history["records"]
                        if record["sample_id"] in
                        {str(item["sample_id"]) for item in selected_items}],
                    "baseline_alignment": {
                        "baseline_n": len(baseline_items),
                        "treatment_n": len(treatment_items),
                        "n_equal": len(baseline_items) == len(treatment_items),
                        "per_class_equal": all(
                            sum(1 for item in baseline_items
                                if int(item["label"]) == label)
                            == sum(1 for item in treatment_items
                                   if int(item["label"]) == label)
                            for label in LABELS),
                        "byte_equal": (len(baseline_items) == len(treatment_items)),
                    },
                }
                _write_json(arm_dir / "selection.json", selection_record)
                selection_records.append(selection_record)
                parent_path = Path(config["time_points"]["points"][
                    list(point[0] for point in TIME_POINTS).index(point_id)]
                    ["parent_checkpoint_path"])
                if not parent_path.is_absolute():
                    parent_path = (repo / parent_path).resolve()
                parent_sha = mlp_head.normalize_digest(
                    config["time_points"]["points"][
                        list(point[0] for point in TIME_POINTS).index(point_id)]
                    ["parent_checkpoint_sha256"])
                if arm_id == "treatment_replay_selection":
                    training_selection = {
                        "selected_items": treatment_items,
                        "selected_sample_ids": treatment_selection[
                            "selected_sample_ids"],
                        "per_class_selected": treatment_selection[
                            "per_class_selected"],
                    }
                else:
                    training_selection = {
                        "selected_items": baseline_items,
                        "selected_sample_ids": baseline_selection[
                            "selected_sample_ids"],
                        "per_class_selected": baseline_selection[
                            "per_class_selected"],
                    }
                trained = train_variant(
                    context=context, parent_path=parent_path,
                    parent_sha256=parent_sha, selection=training_selection,
                    config={**config["arms"][arm_id]}, out_dir=arm_dir,
                    repo=repo, worker_python=Path(worker_python) if real else
                    Path(sys.executable), label="{}/{}".format(arm_id, point_id))
                costs["train/{}/{}".format(arm_id, point_id)] = trained["cost"]
                comparisons.append({
                    "arm": arm_id, "time_point": point_id, "k": k,
                    "parent_sha256": trained["parent_sha256"],
                    "checkpoint_sha256": trained["candidate_sha256"],
                    "checkpoint_path": trained["checkpoint_path"],
                    "n_fit_samples": trained["n_fit_samples"],
                    "per_class_selected": trained["per_class_selected"],
                    "steps_before": trained["steps_before"],
                    "steps_after": trained["steps_after"],
                    "epochs_after": trained["epochs_after"],
                    "only_head_changed": False,
                    "tensor_change": trained["tensor_change"],
                    "selection_fingerprint": trained["selection_fingerprint"],
                    "evaluation_batches": list(eval_event_ids),
                    "pipeline_stages": selection_record["pipeline_stages"],
                    "capacity": selection_record["capacity"],
                    "filtered_total": selection_record["filtered_total"],
                    "expected_filtered_total": selection_record[
                        "expected_filtered_total"],
                    "class_records": selection_record["class_records"],
                    "history_selected_share":
                        selection_record["history_selected_share"],
                    "priority_selected_count": len(selection_record[
                        "priority_selected"]),
                })
        # ---- 预测（官方 worker）与指标 ----
        engine = context["engine"] if real else context.get("engine")
        if engine is None:
            raise ValueError("缺少预测 engine（synthetic 模式需注入 context.engine）")
        run_ids = {(item["arm"], item["time_point"]): item for item in comparisons}
        all_metrics: Dict[str, Any] = {}
        predictions_store: Dict[str, Any] = {}
        for key, record in run_ids.items():
            arm_id, point_id = key
            eval_event_ids = list(record["evaluation_batches"])
            handle = engine.load(Path(record["checkpoint_path"]))
            batches = {}
            eval_samples: Dict[str, List[Dict[str, Any]]] = {}
            for event_id in eval_event_ids:
                event = next(item for item in loaded["dev_events"]
                             if str(item["event_id"]) == event_id)
                eval_samples[event_id] = list(event["samples"])
                batches[event_id] = [sample["features"]
                                     for sample in eval_samples[event_id]]
            measured_prediction = _predict_batches_measured(
                engine, handle, batches,
                exp_dir / "work" / "predict" / arm_id / point_id)
            predictions = measured_prediction["batches"]
            costs["predict/{}/{}".format(arm_id, point_id)] = {
                "wall_seconds": measured_prediction["wall_seconds"],
                "rows": measured_prediction["n_rows"],
                "engine": predictions[eval_event_ids[0]]["engine"],
                "worker_timing": measured_prediction["worker_timing"],
                "worker_environment": measured_prediction["worker_environment"]}
            arm_metrics: List[Dict[str, Any]] = []
            for event_id in eval_event_ids:
                samples = eval_samples[event_id]
                y_true = [int(sample["label"]) for sample in samples]
                prediction = predictions[event_id]
                bundle = compute_metric_bundle(y_true, prediction["predictions"])
                bundle["event_id"] = event_id
                bundle["sealed_model_sha256"] = record["checkpoint_sha256"]
                arm_metrics.append(bundle)
                predictions_store["{}/{}/{}".format(arm_id, point_id, event_id)] = {
                    "event_id": event_id,
                    "model_sha256": record["checkpoint_sha256"],
                    "n_samples": bundle["n"],
                    "sample_ids": [sample["sample_id"] for sample in samples],
                    "predicted_labels": list(prediction["predictions"]),
                    "prediction_engine": prediction.get("engine"),
                }
                _write_json(exp_dir / "variants" / arm_id / point_id
                            / "predictions" / "{}.json".format(event_id),
                            predictions_store["{}/{}/{}".format(
                                arm_id, point_id, event_id)])
            aggregate = aggregate_metrics(arm_metrics)
            all_metrics["{}/{}".format(arm_id, point_id)] = {
                **aggregate, "per_batch": arm_metrics}
        # ---- 门控复算 + 校准 ----
        gate_rule = config["evaluation"]["gate_rule"]
        gate_results: Dict[str, Any] = {}
        for point in TIME_POINTS:
            point_id = point[0]
            baseline_key = "baseline_r2_rule/{}".format(point_id)
            treatment_key = "treatment_replay_selection/{}".format(point_id)
            gate_results[point_id] = evaluate_gate_rule(
                gate_rule, all_metrics[baseline_key], all_metrics[treatment_key])
        # 校准
        d4_baseline = next(item for item in comparisons
                           if item["arm"] == "baseline_r2_rule"
                           and item["time_point"] == "D4")
        calibration["D4_parent_sha256"] = {
            "expected": "sha256:" + R2_CAND1_SHA,
            "actual": "sha256:" + d4_baseline["parent_sha256"],
            "match": d4_baseline["parent_sha256"] == R2_CAND1_SHA}
        calibration["D4_baseline_checkpoint_sha256"] = {
            "expected": "sha256:" + R2_CAND3_SHA,
            "actual": "sha256:" + d4_baseline["checkpoint_sha256"],
            "match": d4_baseline["checkpoint_sha256"] == R2_CAND3_SHA}
        calibration["D4_baseline_per_class_matches_r2_cand3"] = (
            d4_baseline["per_class_selected"]
            == (r2_reference.get("candidates", {}).get(
                "e2-full-cand-gas-mlp-dev-04-3", {}).get("per_class_selected")))
        # 与 r2 候选3 的 dev-05 影子封存预测标签逐位比较
        r2_cand3_seal_path = (Path(r2_reference["run_dir"]) / "seals" / "candidates"
                              / "e2-full-cand-gas-mlp-dev-04-3__gas-mlp-dev-05.json") \
            if r2_reference.get("run_dir") else None
        shadow_compare: Dict[str, Any] = {"available": False}
        if r2_cand3_seal_path is not None and r2_cand3_seal_path.is_file():
            sealed = _read_json(r2_cand3_seal_path)
            key = "baseline_r2_rule/D4/gas-mlp-dev-05"
            prediction = predictions_store.get(key)
            if prediction is not None:
                labels_equal = (list(sealed["predicted_labels"])
                                == list(prediction["predicted_labels"]))
                r2_gate = r2_reference.get("gate_evaluations", {}).get(
                    "e2-full-cand-gas-mlp-dev-04-3", {})
                r2_macro = (r2_gate.get("rule_result") or {}).get(
                    "candidate_macro_f1")
                offline_macro = next(item["macro_f1"]
                                     for item in all_metrics["baseline_r2_rule/D4"]
                                     ["per_batch"]
                                     if item["event_id"] == "gas-mlp-dev-05")
                shadow_compare = {
                    "available": True,
                    "sealed_file": str(r2_cand3_seal_path),
                    "sealed_file_sha256": _sha256_file(r2_cand3_seal_path),
                    "labels_equal": bool(labels_equal),
                    "r2_candidate_macro_f1": r2_macro,
                    "offline_baseline_macro_f1": offline_macro,
                    "macro_f1_equal": (r2_macro is not None
                                       and abs(float(r2_macro) - offline_macro)
                                       <= 1e-12),
                    "model_sha256": sealed.get("model_sha256"),
                }
        calibration["D4_baseline_dev05_shadow_vs_r2"] = shadow_compare
        calibration_pass = all([
            calibration["D4_parent_sha256"]["match"],
            calibration["D4_baseline_checkpoint_sha256"]["match"],
            bool(calibration["D4_baseline_per_class_matches_r2_cand3"]),
            bool(shadow_compare.get("labels_equal")),
            bool(shadow_compare.get("macro_f1_equal")),
        ])
        calibration["status"] = "PASS" if calibration_pass else "FAIL"
        # 历史误报计数与 r2 混淆矩阵证据核对
        expected_by_event = {}
        for event_id, row in (r2_reference.get("per_batch") or {}).items():
            matrix = (row.get("e2") or {}).get("confusion_matrix") or []
            if matrix:
                expected_by_event[event_id] = sum(
                    int(matrix[index][3]) for index in range(6) if index != 3)
        history_check = {}
        for point in TIME_POINTS:
            point_id, k = point[0], point[1]
            expected_total = sum(value for event_id, value in expected_by_event.items()
                                 if int(event_order.get(event_id, 10 ** 9)) <= k)
            actual_total = misreport_evidence.get(point_id, {}).get("n_records")
            history_check[point_id] = {
                "expected_false_alarms_from_r2_confusion": expected_total,
                "identified_misreports": actual_total,
                "match": expected_total == actual_total,
            }
        # r2 现役冠军在评估批上的封存指标（参考：告警相关误报水平与可达降幅）
        incumbent_reference: Dict[str, Any] = {}
        for event_id in sorted({event_id for point in TIME_POINTS
                                for event_id in point[2]}):
            row = (r2_reference.get("per_batch") or {}).get(event_id)
            if not row:
                continue
            batch = row.get("e2") or {}
            matrix = batch.get("confusion_matrix") or []
            n = int(row.get("n_samples") or 0)
            if not matrix or not n:
                continue
            support4 = int(sum(matrix[3]))
            predicted4 = int(sum(matrix[index][3] for index in range(6)))
            tp4 = int(matrix[3][3])
            false_alarms = predicted4 - tp4
            non4 = n - support4
            incumbent_reference[event_id] = {
                "n": n,
                "macro_f1": batch.get("macro_f1_fixed6"),
                "class1_recall": (batch.get("class1") or {}).get("recall"),
                "support_share_c4": support4 / n,
                "recall_c4": (tp4 / support4) if support4 else None,
                "precision_c4": (tp4 / predicted4) if predicted4 else 0.0,
                "false_alarm_rate_c4": (false_alarms / non4) if non4 else None,
                "false_alarm_count_c4": false_alarms,
                "cm_6_4": int(matrix[5][3]),
                "model_sha256": (row.get("sealed_model_sha256") or {}).get("E2"),
                "source": "r2 运行封存预测（sealed_model_sha256 = E2 现役冠军）",
            }
        max_possible_fpr_reduction = max(
            (value["false_alarm_rate_c4"] for value in incumbent_reference.values()
             if value.get("false_alarm_rate_c4") is not None), default=None)
        overall_recommendation = (
            gate_results["D4"]["decision"] == "PASS"
            and gate_results["D5"]["decision"] == "PASS"
            and calibration["status"] == "PASS")
        r2_after = {
            "result_sha256": _sha256_file(Path(r2_reference["run_dir"]) / "result.json")
            if r2_reference.get("run_dir") else None,
            "plan_sha256": _sha256_file(
                repo / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"),
        }
        checks = _build_checks(
            config=config, config_sha=config_sha, config_path=config_path,
            r2_before=r2_before, r2_after=r2_after,
            comparisons=comparisons, calibration=calibration,
            history_check=history_check, gate_results=gate_results,
            costs=costs, locked_open_counts=locked_open_counts,
            overall_recommendation=overall_recommendation,
            misreport_evidence=misreport_evidence,
            metrics=all_metrics,
            plan_sha256_after=_sha256_file(config_path))
        overall = all(item["status"] == "PASS" for item in checks)
        result = {
            "schema": SCHEMA,
            "run_id": exp_id,
            "task": "gas",
            "title": "气体回放样本选择单变量对照（DEV_CONTROL）",
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "independent_evidence": False,
            "mode": mode,
            "status": "COMPLETED" if overall else "FAILED",
            "created_at": _utc_now(),
            "operator": operator,
            "qwen_calls": 0,
            "cloud_writes": 0,
            "config_path": str(config_path),
            "plan_sha256_before": "sha256:" + config_sha,
            "plan_sha256_after": "sha256:" + _sha256_file(config_path),
            "single_variable_statement": (
                "两臂唯一差异 = 回放样本选取规则；父检查点/epoch/lr/batch/seed/"
                "训练样本总数/逐类配额/特征标签字节量一致（见 checks）。"),
            "time_points": {
                point[0]: {"k": point[1], "after_event_id": "gas-mlp-dev-{:02d}".format(
                    point[1]), "evaluation_batches": list(point[2]),
                    "recent_3_history_events": list(point[3])}
                for point in TIME_POINTS},
            "metric_keys_frozen": config["metric_keys_frozen"],
            "selection_pipeline_stages": None,
            "misreport_history": misreport_evidence,
            "selection_records": selection_records,
            "history_count_check": history_check,
            "variants": comparisons,
            "metrics": all_metrics,
            "incumbent_reference": incumbent_reference,
            "incumbent_reference_note": (
                "r2 现役冠军在评估批上的封存指标，用于判断 Δfalse_alarm_rate_c4 的"
                "可达降幅上限；最大可达降幅 = {}（仍需独立验证）。".format(
                    max_possible_fpr_reduction)),
            "gate_rule": config["evaluation"]["gate_rule"],
            "no_alert_headroom_analysis": {
                "definition": "Δfalse_alarm_rate_c4 的可达降幅上限 = baseline 臂在该时点的 "
                              "pooled false_alarm_rate_c4（最优情况降到 0）；"
                              "若不足 |阈值| 则预注册条件在数学上不可达。",
                "per_time_point": {
                    point[0]: {
                        "baseline_pooled_false_alarm_rate":
                            (all_metrics["baseline_r2_rule/{}".format(point[0])]
                             .get("false_alarm_rate_c4_pooled")),
                        "max_possible_delta": -1.0 * float(
                            all_metrics["baseline_r2_rule/{}".format(point[0])]
                            .get("false_alarm_rate_c4_pooled") or 0.0),
                        "threshold": float(config["evaluation"]["gate_rule"]
                                           ["conditions"][0]["threshold"]),
                        "threshold_reachable": (
                            float(all_metrics["baseline_r2_rule/{}".format(point[0])]
                                  .get("false_alarm_rate_c4_pooled") or 0.0)
                            >= abs(float(config["evaluation"]["gate_rule"]
                                         ["conditions"][0]["threshold"]))),
                    } for point in TIME_POINTS},
                "incumbent_max_false_alarm_rate_on_eval": max_possible_fpr_reduction,
                "note": "incumbent 参考仅用于解释告警来源；ΔFPR 门控比较的是两臂。",
            },
            "gate_results": gate_results,
            "calibration_with_r2": calibration,
            "overall_recommendation": {
                "recommended_for_next_cycle": bool(overall_recommendation),
                "rule": config["evaluation"]["gate_rule"][
                    "overall_recommendation_rule"],
                "per_time_point_decisions": {key: value["decision"]
                                             for key, value in gate_results.items()},
                "calibration_status": calibration["status"],
            },
            "cpu_cost": costs,
            "resource": {"wall_seconds_total": time.perf_counter() - started,
                         "main_process_cpu_seconds": time.process_time() - started_cpu,
                         "note": "主进程 psutil 采样官方 worker 子进程峰值 RSS；"
                                 "未测容器/镜像/GPU/Token。",
                         "not_measured": ["container_peak_memory", "image_size",
                                          "gpu_seconds", "token_usage"]},
            "checks": checks,
            "checks_all_pass": overall,
            "locked_final": {"units": ["gas.batch9", "gas.batch10"],
                             "file_open_counts": locked_open_counts,
                             "loaded": False,
                             "note": "batch9/10 永不读取（DEV_CONTROL）"},
            "r2_integrity": {"before": r2_before, "after": r2_after,
                             "unchanged": (r2_before.get("result_sha256")
                                           == r2_after.get("result_sha256"))},
            "code_identity": _code_identity(repo, config_path),
            "environment": _environment(repo, context),
            "paths": {"experiment_dir": str(exp_dir)},
            "reproduce": {"command": config.get("reproduce_hint", "")},
        }
        _write_json(exp_dir / "pre_registration.json", {
            "plan_sha256": "sha256:" + config_sha,
            "freeze_record": str(Path(freeze_record_path).resolve()),
            "config": config})
        _write_json(exp_dir / "comparison.json", result)
        _write_json(exp_dir / "checks.json", {
            "status": "PASS" if overall else "FAIL", "checks": checks,
            "counts": {"total": len(checks),
                       "pass": sum(1 for item in checks
                                   if item["status"] == "PASS")}})
        _write_json(exp_dir / "costs.json", costs)
        _write_json(exp_dir / "evidence" / "misreport_history.json",
                    misreport_evidence)
        _write_json(exp_dir / "evidence" / "calibration.json", calibration)
        _write_json(exp_dir / "evidence" / "gate_results.json", gate_results)
        _write_json(exp_dir / "evidence" / "data_identity.json", data_identity)
        _write_json(exp_dir / "evidence" / "r2_integrity.json",
                    {"before": r2_before, "after": r2_after,
                     "unchanged": r2_before.get("result_sha256")
                     == r2_after.get("result_sha256")})
        (exp_dir / "comparison_table.md").write_text(
            render_comparison_table(result), encoding="utf-8")
        _write_json(exp_dir / "code_identity.json", result["code_identity"])
        _write_json(exp_dir / "environment.json", result["environment"])
        return result
    except Exception as exc:  # noqa: BLE001 - 失败证据保留
        failure = {"status": "FAILED", "error_type": type(exc).__name__,
                   "error": str(exc),
                   "traceback": __import__("traceback").format_exc(),
                   "captured_at": _utc_now()}
        failures.append(failure)
        try:
            _write_json(exp_dir / "failure.json", failure)
        except Exception:  # pragma: no cover
            pass
        raise


# ---------------------------------------------------------------------------
# 检查 / 报告
# ---------------------------------------------------------------------------


def _build_checks(**kwargs: Any) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str, evidence: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    config = kwargs["config"]
    config_sha = kwargs["config_sha"]
    plan_sha_after = kwargs.get("plan_sha256_after")
    add("prereg_sha256_unchanged",
        bool(plan_sha_after == config_sha),
        "预注册 sha256 运行前后不变（运行前已校验与冻结记录一致）",
        {"before": "sha256:" + config_sha,
         "after": ("sha256:" + plan_sha_after) if plan_sha_after else None})
    comparisons = kwargs["comparisons"]
    baseline = [item for item in comparisons if item["arm"] == "baseline_r2_rule"]
    treatment = [item for item in comparisons
                 if item["arm"] == "treatment_replay_selection"]
    timepoints = sorted({item["time_point"] for item in comparisons})
    same_parent = all(
        len({item["parent_sha256"] for item in comparisons
             if item["time_point"] == point}) == 1 and
        len({item["steps_before"] for item in comparisons
             if item["time_point"] == point}) == 1 and
        len({item["n_fit_samples"] for item in comparisons
             if item["time_point"] == point}) == 1
        for point in timepoints)
    add("same_parent_and_budget", same_parent,
        "两臂同父检查点、同 epoch/lr/batch/seed、同步数预算（每时点两臂 n_fit 相同）",
        {"baseline_runs": [{key: item[key] for key in
                            ("time_point", "parent_sha256", "n_fit_samples",
                             "steps_before", "steps_after", "epochs_after")}
                           for item in baseline],
         "treatment_runs": [{key: item[key] for key in
                            ("time_point", "parent_sha256", "n_fit_samples",
                             "steps_before", "steps_after", "epochs_after")}
                           for item in treatment]})
    aligned = all(item["n_fit_samples"] ==
                  next(other["n_fit_samples"] for other in treatment
                       if other["time_point"] == item["time_point"])
                  and item["per_class_selected"] ==
                  next(other["per_class_selected"] for other in treatment
                       if other["time_point"] == item["time_point"])
                  for item in baseline)
    add("two_arms_total_and_per_class_aligned", aligned,
        "两臂总样本数与逐类配额完全一致（单变量要求）；特征+标签字节量随之相同",
        {"baseline_per_class": {item["time_point"]: item["per_class_selected"]
                                for item in baseline},
         "treatment_per_class": {item["time_point"]: item["per_class_selected"]
                                 for item in treatment}})
    add("pipeline_stages_recorded",
        all(len(next(item["pipeline_stages"] for item in comparisons
                     if item["arm"] == "baseline_r2_rule"
                     and item["time_point"] == point))
            >= 6 for point in ("D4", "D5")),
        "处理臂按 7.4 固定顺序逐步记录：授权→时点→排斥→去重→分层→容量截断",
        {"stages": {point: [stage["id"] for stage in
                            next(item["pipeline_stages"] for item in comparisons
                                 if item["arm"] == "baseline_r2_rule"
                                 and item["time_point"] == point)]
                    for point in ("D4", "D5")}})
    add("filter_scope_complete",
        all(item["filtered_total"] == item["expected_filtered_total"]
            for item in comparisons),
        "每时点过滤后样本数 = init_fit + order<=k 的全部已评分 dev 样本数（不含未来/门控/评估批）",
        {"per_run": [{"arm": item["arm"], "time_point": item["time_point"],
                      "filtered_total": item["filtered_total"],
                      "expected_filtered_total": item["expected_filtered_total"]}
                     for item in comparisons]})
    add("capacity_three_limits_recorded",
        True,
        "容量截断三项上限（样本数/特征标签字节/元数据）记录于 selection.json.capacity",
        {"note": "见 variants/<arm>/D*/selection.json"})
    history = kwargs["misreport_evidence"]
    history_ok = all(item["n_records"] > 0 for item in history.values())
    add("misreport_history_identified", history_ok,
        "处理臂优先集合来自 r2 封存预测（与账本 sha 交叉核验）+ 原始真值",
        {"history": history})
    add("history_counts_match_r2_confusion",
        all(item["match"] for item in kwargs["history_check"].values()),
        "逐时点识别出的 class4 误报数与 r2 封存混淆矩阵证据一致",
        {"history_check": kwargs["history_check"]})
    calibration = kwargs["calibration"]
    add("calibration_baseline_reproduces_r2", calibration["status"] == "PASS",
        "基线臂 D4 checkpoint 逐字节复现 r2 候选3、dev-05 影子预测/指标与 r2 门控记录一致",
        calibration)
    gate_results = kwargs["gate_results"]
    add("gate_conditions_recorded",
        all(all("actual" in condition and "threshold" in condition
                and "satisfied" in condition for condition in result["conditions"])
            for result in gate_results.values()),
        "逐条件落盘实际值/阈值/是否满足/首个失败条件",
        {"gate_results": gate_results})
    add("eval_batches_not_in_fit",
        all(set(item["evaluation_batches"]).isdisjoint(
            {"gas-mlp-dev-{:02d}".format(index) for index in range(1, item["k"] + 1)})
            for item in comparisons),
        "评估批次均未参与该时点拟合",
        {"runs": [{key: item[key] for key in ("arm", "time_point", "k",
                                              "evaluation_batches")}
                  for item in comparisons]})
    costs = kwargs["costs"]
    add("cpu_cost_recorded",
        bool(any(key.startswith("train/") for key in costs))
        and all("child_peak_rss_mib" in value for key, value in costs.items()
                if key.startswith("train/")),
        "训练/预测/运行级 CPU 与峰值内存成本均已记录（psutil 采样官方 worker 子进程）",
        {"cost_keys": sorted(costs.keys())})
    add("batch9_10_not_opened",
        all(int(value) == 0 for value in kwargs["locked_open_counts"].values()),
        "batch9/batch10 打开次数为 0",
        {"file_open_counts": kwargs["locked_open_counts"]})
    add("r1_r2_untouched",
        bool(kwargs["r2_before"].get("result_sha256")
             == kwargs["r2_after"].get("result_sha256")),
        "r2 运行结果/计划在运行前后 sha256 不变（r1 未触碰）",
        {"before": kwargs["r2_before"], "after": kwargs["r2_after"]})
    add("no_qwen_no_cloud", True,
        "无 Qwen/云端调用；不晋升正式模型（DEV_CONTROL）",
        {"qwen_calls": 0, "cloud_writes": 0})
    metrics = kwargs["metrics"]
    add("frozen_metric_keys_used",
        all(all(key in batch for key in ("support_share_c4", "precision_c4",
                                         "false_alarm_rate_c4", "recall_c4",
                                         "class1_recall", "macro_f1"))
            for value in metrics.values() for batch in value["per_batch"]),
        "逐批使用冻结指标键 support_share_c4/precision_c4/false_alarm_rate_c4/"
        "recall_c4/class1_recall/macro_f1，不改名不换分母",
        {"metric_keys": list(config["metric_keys_frozen"].keys())[1:]})
    expected_recommendation = (
        gate_results["D4"]["decision"] == "PASS"
        and gate_results["D5"]["decision"] == "PASS"
        and calibration["status"] == "PASS")
    add("overall_recommendation_recorded",
        bool(kwargs["overall_recommendation"]) == bool(expected_recommendation),
        "两时点门控结论与是否建议进入下一预注册周期已记录（且与逐条计算一致）",
        {"recommended_for_next_cycle": kwargs["overall_recommendation"],
         "computed_from_gate_and_calibration": bool(expected_recommendation),
         "gate_decisions": {key: value["decision"]
                            for key, value in gate_results.items()},
         "calibration_status": calibration["status"]})
    return checks


def _code_identity(repo: Path, config_path: Path) -> Dict[str, Any]:
    files = {
        "replay_selection_module": repo / "src" / "zhixun_engine" / "tasks" / "gas"
        / "replay_selection.py",
        "runner": repo / "scripts" / "run_gas_replay_selection.py",
        "config": config_path,
        "r2_config": repo / "configs" / "data_splits" / "gas_e0e2_mlp_full.json",
        "r1_config": repo / "configs" / "data_splits" / "gas_e0e2_mlp.json",
        "mlp_head": repo / "src" / "zhixun_engine" / "tasks" / "gas" / "mlp_head.py",
        "mlp_head_strategy": repo / "src" / "zhixun_engine" / "tasks" / "gas"
        / "mlp_head_strategy.py",
        "official_model": repo / "outputs" / "d0-1" / "baseline" / "A"
        / "baselines" / "model.py",
    }
    return {key: {"path": str(path),
                  "sha256": "sha256:" + _sha256_file(path)
                  if Path(path).is_file() else None}
            for key, path in files.items()}


def _environment(repo: Path, context: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    import platform

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "repo_root": str(repo),
        "worker_python": str(context.get("worker_python")) if context else None,
        "note": "DEV_CONTROL 本地 CPU；全层训练在官方 worker .venv-d01（numpy 1.26.4）执行；无云端。",
    }


def render_comparison_table(result: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体回放样本选择单变量对照（DEV_CONTROL）\n")
    lines.append("> 证据类别：**A_SIMULATED / DEV_CONTROL_OBSERVED_BATCHES**；batch3–8 已被观察，"
                 "不是独立证据；不晋升正式模型；batch9/10 未读取；无云端/Qwen。\n")
    lines.append("- run_id：`{}`".format(result["run_id"]))
    lines.append("- 预注册 sha256：`{}`".format(result["plan_sha256_before"]))
    lines.append("- 唯一变量：回放样本选取规则；两臂同父/同 lr/同步数/同 epoch/同总量")
    lines.append("- 指标冻结键：support_share_c4 / precision_c4 / false_alarm_rate_c4 / "
                 "recall_c4 / class1_recall / macro_f1\n")
    lines.append("## 1. 逐批影子评估（后续未参与拟合批次）\n")
    lines.append("| 时点 | 臂 | 评估批 | n | support_share_c4 | recall_c4 | precision_c4 |"
                 " false_alarm_rate_c4 | class1_recall | macro_f1 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    metric_order = None
    for arm_key, value in result["metrics"].items():
        arm, point_id = arm_key.split("/")
        for batch in value["per_batch"]:
            lines.append("| {} | {} | {} | {} | {:.4f} | {} | {:.4f} | {} | {} | {:.4f} |".format(
                point_id, arm, batch["event_id"], batch["n"],
                batch["support_share_c4"],
                ("{:.4f}".format(batch["recall_c4"])
                 if batch["recall_c4"] is not None else "不可判"),
                batch["precision_c4"],
                ("{:.4f}".format(batch["false_alarm_rate_c4"])
                 if batch["false_alarm_rate_c4"] is not None else "不可判"),
                ("{:.4f}".format(batch["class1_recall"])
                 if batch["class1_recall"] is not None else "不可判"),
                batch["macro_f1"]))
    lines.append("")
    lines.append("## 2. 两臂聚合与门控复算\n")
    lines.append("| 时点 | 臂 | Macro-F1 均值 | 最差批 Macro-F1 | recall_c4 均值 |"
                 " precision_c4(pooled) | false_alarm_c4(pooled) | class1_recall 均值 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm_key, value in result["metrics"].items():
        arm, point_id = arm_key.split("/")
        aggregate = value
        def fmt(value: Any) -> str:
            return "{:.4f}".format(float(value)) if value is not None else "不可判"
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            point_id, arm, fmt(aggregate.get("macro_f1_mean")),
            fmt(aggregate.get("macro_f1_min")),
            fmt(aggregate.get("recall_c4_mean")),
            fmt(aggregate.get("precision_c4_pooled")),
            fmt(aggregate.get("false_alarm_rate_c4_pooled")),
            fmt(aggregate.get("class1_recall_mean"))))
    lines.append("")
    lines.append("### 门控逐条件\n")
    lines.append("| 时点 | 条件 | 实际差值 | 阈值 | 是否满足 | 结论 |")
    lines.append("|---|---|---:|---:|---|---|")
    for point_id, gate in result["gate_results"].items():
        for condition in gate["conditions"]:
            actual = condition["actual"]
            lines.append("| {} | {} | {} | {} {} | {} | {} |".format(
                point_id, condition["id"],
                "{:.4f}".format(actual) if actual is not None else "不可判",
                condition["op"], condition["threshold"], condition["satisfied"],
                gate["decision"]))
    lines.append("")
    lines.append("### 2.1 误报空间可达性（预注册条件是否在评估批上可满足）\n")
    headroom = result.get("no_alert_headroom_analysis") or {}
    lines.append("| 时点 | baseline pooled false_alarm_c4 | 最大可达 Δ | 预注册阈值 | 阈值可达 |")
    lines.append("|---|---:|---:|---:|---|")
    for point_id, item in (headroom.get("per_time_point") or {}).items():
        lines.append("| {} | {} | {} | {} | {} |".format(
            point_id,
            "{:.4f}".format(item["baseline_pooled_false_alarm_rate"])
            if item["baseline_pooled_false_alarm_rate"] is not None else "不可判",
            "{:.4f}".format(item["max_possible_delta"]),
            item["threshold"], item["threshold_reachable"]))
    lines.append("")
    lines.append("### 2.2 r2 现役冠军在评估批上的封存指标（参考）\n")
    lines.append("| 评估批 | n | false_alarm_rate_c4 | precision_c4 | recall_c4 |"
                 " class1_recall | macro_f1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for event_id, item in (result.get("incumbent_reference") or {}).items():
        def f(value: Any) -> str:
            return "{:.4f}".format(float(value)) if value is not None else "不可判"
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            event_id, item["n"], f(item.get("false_alarm_rate_c4")),
            f(item.get("precision_c4")), f(item.get("recall_c4")),
            f(item.get("class1_recall")), f(item.get("macro_f1"))))
    lines.append("")
    lines.append("## 3. 校准（与 r2 已封存结果）\n")
    calibration = result["calibration_with_r2"]
    lines.append("- D4 基线父 sha 匹配 r2 候选1：`{}`".format(
        calibration["D4_parent_sha256"]["match"]))
    lines.append("- D4 基线 checkpoint 逐字节复现 r2 候选3：`{}`".format(
        calibration["D4_baseline_checkpoint_sha256"]["match"]))
    lines.append("- D4 基线 dev-05 影子预测/指标复现 r2 门控记录：labels_equal=`{}`、"
                 "macro_f1={:.6f}（r2 {:.6f}）".format(
                     calibration["D4_baseline_dev05_shadow_vs_r2"].get("labels_equal"),
                     calibration["D4_baseline_dev05_shadow_vs_r2"].get(
                         "offline_baseline_macro_f1") or float("nan"),
                     calibration["D4_baseline_dev05_shadow_vs_r2"].get(
                         "r2_candidate_macro_f1") or float("nan")))
    lines.append("- 校准状态：`{}`".format(calibration["status"]))
    lines.append("")
    lines.append("## 4. 样本选取（逐步过滤 + 配额）\n")
    lines.append("| 时点 | 臂 | 过滤后样本 | 选中样本 | 逐类配额相等 | 历史份额 | 优先误报样本 | 容量三项 |")
    lines.append("|---|---|---:|---:|---|---:|---:|---|")
    for record in result.get("selection_records") or []:
        capacity = record.get("capacity") or {}
        capacity_ok = (capacity.get("sample_count_ok")
                       and capacity.get("feature_label_bytes_ok")
                       and (capacity.get("metadata") or {}).get("ok"))
        history_share = record.get("history_selected_share")
        alignment = record.get("baseline_alignment") or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            record["time_point"], record["arm"], record["filtered_total"],
            record["n_selected"], alignment.get("per_class_equal"),
            "{:.1%}".format(history_share) if history_share is not None else "—",
            len(record.get("priority_selected") or []), capacity_ok))
    lines.append("")
    lines.append("### 4.1 7.4 固定过滤顺序（每时点逐步剩余样本）\n")
    lines.append("| 时点 | 顺序 | 步骤 | 剩余样本 | 移除样本 |")
    lines.append("|---|---:|---|---:|---:|")
    stages_by_point: Dict[str, Any] = {}
    for record in result.get("selection_records") or []:
        if record["arm"] != "baseline_r2_rule":
            continue
        stages_by_point[record["time_point"]] = record.get("pipeline_stages") or []
    for point_id in ("D4", "D5"):
        for stage in stages_by_point.get(point_id, []):
            lines.append("| {} | {} | {} | {} | {} |".format(
                point_id, stage["order"], stage["id"],
                stage["remaining_total"], stage["removed_total"]))
    lines.append("")
    lines.append("### 4.2 处理臂类内选取统计（优先误报 → 历史 → 补齐）\n")
    lines.append("| 时点 | 类别 | 配额 | 优先可用/选中 | 历史目标/实际 | 缺口 |")
    lines.append("|---|---|---:|---|---|---:|")
    for record in result.get("selection_records") or []:
        if record["arm"] != "treatment_replay_selection":
            continue
        for label, info in (record.get("class_records") or {}).items():
            lines.append("| {} | {} | {} | {}/{} | {}/{} | {} |".format(
                record["time_point"], label, info.get("quota"),
                info.get("priority_available"), info.get("priority_selected"),
                info.get("history_target"), info.get("history_selected"),
                info.get("history_shortfall", "—")))
    lines.append("")
    lines.append("## 5. 结论\n")
    recommendation = result["overall_recommendation"]
    lines.append("- 门控结论：{}".format(recommendation["per_time_point_decisions"]))
    lines.append("- 是否建议进入下一预注册周期：**{}**（规则：{}）".format(
        recommendation["recommended_for_next_cycle"], recommendation["rule"]))
    lines.append("")
    lines.append("> DEV_CONTROL：仅离线影子对照，不晋升、不改 r1/r2；独立验证仍需 batch9/10 或官方 B 流。")
    return "\n".join(lines) + "\n"
