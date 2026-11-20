"""气体分类指标：固定六类主指标 + 出现类别辅助指标。

依据：
- configs/data_splits/gas.json label_model.metric_policy（metric_policy_id=gas-fixed6-r2）
- SwanLab 实验记录规范 §6.1：Macro-F1 的 labels/average/zero_division 必须预先登记并固定，
  不能按每批观测到的类别自动改变；缺类支持时逐类 Recall 记不可判，不按 0/1 补齐。

主指标键：eval/current/macro_f1（labels=1..6, average=macro, zero_division=0）
辅助指标键：eval/auxiliary/macro_f1_present_classes（仅用于辅助解释，不得与主指标混用）
另报：accuracy、balanced_accuracy、逐类 Recall/支持数、incomplete_classes、
      fixed_labels_zero_division 语义说明、混淆矩阵计数。
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
METRIC_POLICY_ID = "gas-fixed6-r2"


def _support(y_true: Sequence[int]) -> Dict[str, int]:
    counts = {label: 0 for label in LABELS}
    for label in y_true:
        if int(label) not in counts:
            raise ValueError("指标计算遇到非法标签: {!r}".format(label))
        counts[int(label)] += 1
    return {str(label): counts[label] for label in LABELS}


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    set_name: str,
) -> Dict[str, Any]:
    """按固定六类政策计算指标；缺类支持时逐类 Recall 记不可判。"""
    y_true = [int(v) for v in y_true]
    y_pred = [int(v) for v in y_pred]
    if len(y_true) != len(y_pred):
        raise ValueError("y_true/y_pred 长度不一致")
    if not y_true:
        raise ValueError("空集合无法计算指标")

    support = _support(y_true)
    present_labels = [label for label in LABELS if support[str(label)] > 0]
    incomplete_labels = [label for label in LABELS if support[str(label)] == 0]

    macro_f1_fixed6 = float(
        f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)
    )
    macro_f1_present = float(
        f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
    ) if present_labels else None
    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    for item in caught:
        balanced_warnings.append("{}: {}".format(type(item.message).__name__, str(item.message)))

    recall_values = recall_score(
        y_true, y_pred, labels=list(LABELS), average=None, zero_division=0
    )
    per_class: Dict[str, Any] = {}
    for label, recall in zip(LABELS, recall_values):
        class_support = support[str(label)]
        per_class["class/{}".format(label)] = {
            "support": class_support,
            "recall": float(recall) if class_support > 0 else None,
            "recall_status": "judgeable" if class_support > 0 else "unjudgeable",
            "recall_reason": None if class_support > 0 else "support=0：该类无真值样本，Recall 不可判",
            "zero_division_value": float(recall),
            "support_present": class_support > 0,
        }

    labels_in_matrix = list(LABELS)
    matrix = confusion_matrix(y_true, y_pred, labels=labels_in_matrix).tolist()
    return {
        "set_name": set_name,
        "metric_policy_id": METRIC_POLICY_ID,
        "n_samples": len(y_true),
        "labels_fixed": list(LABELS),
        "average": "macro",
        "zero_division": 0,
        "eval/current/macro_f1": macro_f1_fixed6,
        "eval/current/accuracy": accuracy,
        "eval/current/balanced_accuracy": balanced_accuracy,
        "balanced_accuracy_note": "sklearn balanced_accuracy_score；类集合取 y_true/y_pred 的并集；"
                                  "若 y_pred 含 y_true 中不存在的类会触发 UserWarning，告警已记录在 balanced_accuracy_warnings，不静默忽略。",
        "balanced_accuracy_warnings": balanced_warnings,
        "eval/auxiliary/macro_f1_present_classes": macro_f1_present,
        "auxiliary_present_labels": present_labels,
        "incomplete_classes": incomplete_labels,
        "class_support": support,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels_in_matrix,
            "matrix": matrix,
            "row_true_col_pred": True,
        },
        "semantics_note": (
            "主指标 eval/current/macro_f1 固定 labels=1..6、average=macro、zero_division=0，"
            "缺类时按既定 zero_division 计入 0，并同时登记 incomplete_classes；"
            "缺类逐类 Recall 另记不可判，不用同一键混分母。"
            "辅助指标 eval/auxiliary/macro_f1_present_classes 只在出现类别上计算，仅作解释。"
        ),
    }


def aggregate_batch_metrics(
    per_batch: Sequence[Dict[str, Any]],
    key: str = "eval/current/macro_f1",
) -> Dict[str, Any]:
    """按 SwanLab 规范：分类逐批主指标给“有效批次等权均值 + 最小值”，另列样本加权均值。"""
    values: List[float] = []
    weights: List[int] = []
    for item in per_batch:
        value = item.get(key)
        if value is None:
            continue
        values.append(float(value))
        weights.append(int(item.get("n_samples", 0)))
    if not values:
        return {"n_batches": 0, "mean_equal_weight": None, "min": None,
                "mean_sample_weighted": None}
    total_weight = sum(weights)
    weighted = sum(v * w for v, w in zip(values, weights)) / total_weight if total_weight else None
    return {
        "n_batches": len(values),
        "mean_equal_weight": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "mean_sample_weighted": weighted,
        "batch_values": values,
    }


def self_test() -> Dict[str, Any]:
    """指标实现自检：覆盖固定六类、缺类不可判与 zero_division 语义。"""
    problems: List[str] = []

    # 1) 六类齐全的理想预测：macro-F1=1.0
    y_true = [1, 2, 3, 4, 5, 6]
    perfect = compute_classification_metrics(y_true, y_true, "selftest_perfect")
    if abs(perfect["eval/current/macro_f1"] - 1.0) > 1e-12:
        problems.append("理想预测 macro_f1_fixed6 应为1.0")
    if perfect["incomplete_classes"]:
        problems.append("六类齐全时 incomplete_classes 应为空")

    # 2) 已知混淆例：标签集合固定6类、zero_division=0
    y_true2 = [1, 1, 2, 3]
    y_pred2 = [1, 2, 2, 4]
    m2 = compute_classification_metrics(y_true2, y_pred2, "selftest_confusion")
    # 逐类Recall：class1=0.5, class2=1.0, class3=0, class4..6 支持0→不可判
    if abs(m2["per_class"]["class/1"]["recall"] - 0.5) > 1e-12:
        problems.append("class1 recall 应为0.5")
    if abs(m2["per_class"]["class/2"]["recall"] - 1.0) > 1e-12:
        problems.append("class2 recall 应为1.0")
    if m2["per_class"]["class/3"]["recall"] != 0.0:
        problems.append("class3 recall 应为0（有真值支持但全部漏报）")
    for missing in (4, 5, 6):
        if m2["per_class"]["class/{}".format(missing)]["recall"] is not None:
            problems.append("class{} 无支持，Recall 应为不可判".format(missing))
    if m2["incomplete_classes"] != [4, 5, 6]:
        problems.append("incomplete_classes 应为[4,5,6]，实际{}".format(m2["incomplete_classes"]))
    # 固定六类 macro-F1（zero_division=0）：f1(class1)=f1(class2)=0.6667, 其余0 → 均值
    expected_fixed = (2 * (1.0 * 0.5) / 1.5 + 2 * (0.5 * 1.0) / 1.5) / 6.0
    if abs(m2["eval/current/macro_f1"] - expected_fixed) > 1e-9:
        problems.append("固定六类 macro_f1 计算不符：{} vs {}".format(
            m2["eval/current/macro_f1"], expected_fixed))
    # 出现类别 macro-F1 只覆盖 {1,2,3}：class3 f1=0，class1/2=0.6667 → 均值 = 4/3/3
    expected_present = (2 * (1.0 * 0.5) / 1.5 + 2 * (0.5 * 1.0) / 1.5 + 0.0) / 3.0
    if abs(m2["eval/auxiliary/macro_f1_present_classes"] - expected_present) > 1e-9:
        problems.append("出现类别 macro_f1 计算不符")

    # 3) 缺类批（无类别6）：主指标仍按六类口径且 incomplete_classes=[6]
    y_true3 = [1, 1, 2, 3, 4, 5]
    y_pred3 = [1, 2, 2, 3, 4, 5]
    m3 = compute_classification_metrics(y_true3, y_pred3, "selftest_missing6")
    if m3["incomplete_classes"] != [6]:
        problems.append("缺类别6时 incomplete_classes 应为[6]")
    if m3["per_class"]["class/6"]["recall"] is not None:
        problems.append("缺类别6时该类 Recall 应为不可判")
    if m3["eval/auxiliary/macro_f1_present_classes"] is None:
        problems.append("出现类别 macro_f1 不应为空")

    return {
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "cases": {
            "perfect": {"macro_f1_fixed6": perfect["eval/current/macro_f1"]},
            "confusion": {
                "macro_f1_fixed6": m2["eval/current/macro_f1"],
                "macro_f1_present": m2["eval/auxiliary/macro_f1_present_classes"],
                "incomplete_classes": m2["incomplete_classes"],
            },
            "missing_class_6": {"incomplete_classes": m3["incomplete_classes"]},
        },
    }
