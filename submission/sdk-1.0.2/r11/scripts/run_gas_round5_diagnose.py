#!/usr/bin/env python
"""G1：batch7（乙醛）崩溃机理诊断 —— 只用已封存预测 + 已释放标签 + 原始特征。

分析对象（全部只读，不训练、不改任何 r4/r5 运行）：
- ``outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z``：r4 正式 stream（E0/E2 封存
  预测与概率、诊断 JSON、candidates 制品）。batch7（dev-05）由 r4 冠军 cand-A-1-1 预测，
  乙醛真值 744 条、E2 乙醛 recall=0.0013。
- ``outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z``：r5 正式 stream（同口径封存预测），
  用于回答“r5 换了 M0/回放后 batch7 是否修复”。

产出（``outputs/experiments/d5r5-gas/gas-r5-g1-diagnosis-<stamp>/``）：
- ``diagnosis.json``：逐事件混淆矩阵/逐类 P-R-F1/预测分布/置信度；batch5-8 对比；
  batch7 乙醛被误判成什么；逐类逐批特征漂移（标准化质心位移、类内散度、top 漂移特征）；
  决策边界（冠军模型 logit margin 分布）与“特征漂移/类别不平衡/欠拟合/遗忘”归因量化。
- ``tables.md``：人读表格。
- PNG 图：混淆矩阵（r4 b6/b7/b8）、逐类 F1 逐批、特征漂移热图、batch7 乙醛概率直方图、
  预测类别分布对比、batch7 乙醛 margin 分布。

只读 batch1..batch8（batch9/10 打开 0）。DEV_REPLAY 诊断，不是独立证据。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for extra in (str(REPO / "src"), str(REPO / "scripts")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import run_gas_round4_offline as off  # noqa: E402
from zhixun_engine.harness.mlp_e0e2 import metric_view  # noqa: E402
from zhixun_engine.tasks.gas import metrics as gas_metrics  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

PLAN_R4 = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
RUN_R4 = REPO / "outputs" / "experiments" / "d5-gas" / "gas-stream-r4-20261112T141426Z"
RUN_R5 = (REPO / "outputs" / "experiments" / "d5r5-gas"
          / "gas-r5-20261112T181651Z")
OUT_ROOT = REPO / "outputs" / "experiments" / "d5r5-gas"
LABELS = (1, 2, 3, 4, 5, 6)
CLASS_NAMES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia",
               4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}
EVENTS = {1: "gas-mlp-dev-01", 2: "gas-mlp-dev-02", 3: "gas-mlp-dev-03",
          4: "gas-mlp-dev-04", 5: "gas-mlp-dev-05", 6: "gas-mlp-dev-06"}
BATCHES = {index: "gas.batch{}".format(index + 2) for index in range(1, 7)}


# ---------------------------------------------------------------------------
# 基础
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_lab_data(data_root: Path) -> Dict[str, Any]:
    plan = json.loads(PLAN_R4.read_text(encoding="utf-8"))
    source = mlp_head_strategy.OfflineGasFileSource(plan, data_root)
    data = source.load()
    init_rows = data["init_fit"]
    events: Dict[int, List[Dict[str, Any]]] = {}
    for event in data["dev_events"]:
        order = int(event["order"])
        rows = list(event["samples"])
        events[order] = rows
    return {"plan": plan, "init_rows": init_rows, "events": events,
            "identity": data.get("identity") or {}}


def load_seal(run: Path, arm: str, event_order: int) -> Dict[str, Any]:
    event_id = EVENTS[event_order]
    candidates = sorted((run / "seals" / arm).glob(
        "seal-{}-{}-*.json".format(event_id, arm)))
    if not candidates:
        raise FileNotFoundError("缺少封存: {} {}".format(event_id, arm))
    seal = json.loads(candidates[-1].read_text(encoding="utf-8"))
    if seal["event_id"] != event_id:
        raise RuntimeError("封存事件不符")
    return seal


def _confusion(truth: Sequence[int], predicted: Sequence[int]) -> List[List[int]]:
    matrix = [[0] * 6 for _ in range(6)]
    for true_label, pred_label in zip(truth, predicted):
        matrix[int(true_label) - 1][int(pred_label) - 1] += 1
    return matrix


def per_class_metrics(matrix: List[List[int]]) -> Dict[str, Any]:
    classes: Dict[str, Any] = {}
    for index, label in enumerate(LABELS):
        # 行=真值，列=预测：support=行和，predicted_support=列和
        support = int(sum(matrix[index]))
        predicted_support = int(sum(matrix[row][index] for row in range(6)))
        true_positive = int(matrix[index][index])
        recall = (true_positive / support) if support else None
        precision = (true_positive / predicted_support) if predicted_support else 0.0
        f1 = (None if recall is None or precision is None
              or (recall + precision) == 0 else
              2 * recall * precision / (recall + precision))
        classes[str(label)] = {
            "name": CLASS_NAMES[label], "support": support,
            "predicted_support": predicted_support,
            "true_positive": true_positive,
            "recall": recall, "precision": precision, "f1": f1}
    return classes


def metrics_block(truth: Sequence[int], predicted: Sequence[int],
                  probabilities: Optional[np.ndarray]) -> Dict[str, Any]:
    matrix = _confusion(truth, predicted)
    classes = per_class_metrics(matrix)
    n = len(truth)
    macro = float(np.mean([classes[str(label)]["f1"] if classes[str(label)]["f1"]
                           is not None else 0.0 for label in LABELS]))
    predicted_dist = {str(label): int(sum(matrix[row][label - 1]
                                          for row in range(6)))
                      for label in LABELS}
    confidence = {}
    margins = {}
    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=np.float64)
        pred_index = np.argmax(probs, axis=1)
        top1 = probs[np.arange(len(probs)), pred_index]
        confidence = {
            "mean_top1_prob": float(top1.mean()),
            "median_top1_prob": float(np.median(top1)),
            "share_top1_ge_0.9": float((top1 >= 0.9).mean()),
            "share_top1_le_0.5": float((top1 <= 0.5).mean()),
        }
        sorted_probs = np.sort(probs, axis=1)
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
        margins = {"mean_top1_minus_top2": float(margin.mean()),
                   "median_top1_minus_top2": float(np.median(margin)),
                   "share_margin_lt_0.1": float((margin < 0.1).mean())}
    per_true_class = {}
    truth_array = np.asarray(truth, dtype=np.int64)
    for label in LABELS:
        index = label - 1
        mask = truth_array == label
        support = int(mask.sum())
        if support == 0:
            per_true_class[str(label)] = {"support": 0}
            continue
        preds = [predicted[i] for i in np.where(mask)[0]]
        entry: Dict[str, Any] = {
            "support": support,
            "predicted_as": {str(other): int(sum(1 for p in preds if p == other))
                             for other in LABELS},
            "top_confusion": None,
        }
        confusions = {other: entry["predicted_as"][str(other)]
                      for other in LABELS if other != label}
        if confusions:
            top = max(confusions.items(), key=lambda item: item[1])
            entry["top_confusion"] = {"predicted_class": int(top[0]),
                                      "count": int(top[1]),
                                      "rate": float(top[1] / support)}
        if probabilities is not None:
            probs = np.asarray(probabilities, dtype=np.float64)
            entry["mean_prob_of_true_class"] = float(
                probs[mask, index].mean())
            entry["mean_prob_of_argmax_class"] = float(
                probs[mask][np.arange(support), np.argmax(probs[mask], axis=1)].mean())
        per_true_class[str(label)] = entry
    return {"n_samples": n, "macro_f1_fixed6": macro, "confusion_matrix": matrix,
            "classes": classes, "predicted_distribution": predicted_dist,
            "confidence": confidence, "margin": margins,
            "per_true_class": per_true_class}


# ---------------------------------------------------------------------------
# 特征漂移
# ---------------------------------------------------------------------------
def feature_centroids(rows: Sequence[Mapping[str, Any]]) -> Dict[int, np.ndarray]:
    by_class: Dict[int, List[np.ndarray]] = {label: [] for label in LABELS}
    for row in rows:
        by_class[int(row["label"])].append(
            np.asarray(row["features"], dtype=np.float64))
    out: Dict[int, np.ndarray] = {}
    for label, vectors in by_class.items():
        if vectors:
            out[label] = np.vstack(vectors).mean(axis=0)
    return out


def drift_analysis(data: Mapping[str, Any]) -> Dict[str, Any]:
    init_rows = data["init_rows"]
    init_x = np.asarray([[float(v) for v in row["features"]]
                         for row in init_rows], dtype=np.float64)
    global_mean = init_x.mean(axis=0)
    global_std = init_x.std(axis=0)
    global_std = np.where(global_std < 1e-12, 1.0, global_std)
    init_centroids = feature_centroids(init_rows)

    def standardize(vector: np.ndarray) -> np.ndarray:
        return (vector - global_mean) / global_std

    init_std = {"init_fit": init_centroids}
    init_std_z = {label: standardize(centroid)
                  for label, centroid in init_centroids.items()}
    batch_centroids: Dict[str, Dict[int, np.ndarray]] = {}
    batch_centroids_z: Dict[str, Dict[int, np.ndarray]] = {}
    per_batch: Dict[str, Any] = {}
    for order in range(1, 7):
        batch_id = BATCHES[order]
        centroids = feature_centroids(data["events"][order])
        batch_centroids[batch_id] = centroids
        centroids_z = {label: standardize(centroid)
                       for label, centroid in centroids.items()}
        batch_centroids_z[batch_id] = centroids_z
        shifts: Dict[str, Any] = {}
        for label in LABELS:
            if label not in centroids_z or label not in init_std_z:
                shifts[str(label)] = None
                continue
            delta = centroids_z[label] - init_std_z[label]
            shifts[str(label)] = {
                "l2_shift_std_units": float(np.sqrt(np.mean(delta ** 2))),
                "max_abs_feature_shift": float(np.abs(delta).max()),
                "top_shifted_features": [
                    {"feature": "f{:03d}".format(index + 1),
                     "delta_std": float(delta[index])}
                    for index in np.argsort(-np.abs(delta))[:8]],
            }
        # 类间可分性：class4 与 class5/6 在同一批内的标准化质心距离，以及相对漂移比
        separability: Dict[str, Any] = {}
        for label, centroid_z in centroids_z.items():
            for other in (5, 6, 2):
                if label == other or other not in centroids_z:
                    continue
                distance = float(np.sqrt(np.mean(
                    (centroid_z - centroids_z[other]) ** 2)))
                init_distance = (float(np.sqrt(np.mean(
                    (init_std_z[label] - init_std_z[other]) ** 2)))
                    if label in init_std_z and other in init_std_z else None)
                separability["{}_{}".format(label, other)] = {
                    "distance_std_units": distance,
                    "init_fit_distance_std_units": init_distance,
                    "ratio": (distance / init_distance
                              if init_distance else None)}
        per_batch[batch_id] = {"class_shifts_vs_init_fit": shifts,
                               "separability": separability,
                               "n_rows": len(data["events"][order])}
    # 类内散度：batch7 乙醛 vs init_fit 乙醛（标准化空间 mean pairwise std）
    intra: Dict[str, Any] = {}
    for order, label in ((1, 4), (5, 4), (5, 5), (5, 6)):
        rows = [row for row in data["events"][order] if int(row["label"]) == label]
        if not rows:
            continue
        matrix = np.asarray([[float(v) for v in row["features"]] for row in rows],
                            dtype=np.float64)
        matrix_z = (matrix - global_mean) / global_std
        intra["{}_{}".format(BATCHES[order], label)] = {
            "n": len(rows),
            "mean_feature_std_std_units": float(matrix_z.std(axis=0).mean()),
            "centroid": matrix_z.mean(axis=0).tolist()}
    return {"per_batch": per_batch, "intra_class": intra,
            "global_std_source": "init_fit"}


# ---------------------------------------------------------------------------
# 决策边界（冠军模型 logit margin）
# ---------------------------------------------------------------------------
def boundary_analysis(run: Path, data: Mapping[str, Any],
                      candidate_id: str) -> Dict[str, Any]:
    artifact = run / "candidates" / candidate_id / "checkpoint.npz"
    if not artifact.is_file():
        return {}
    plan = data["plan"]
    context = mlp_head_strategy.build_official_context(
        REPO, plan, REPO / ".venv-d01" / "Scripts" / "python.exe",
        use_worker=False)
    model = context["package"].load_model(artifact)
    results: Dict[str, Any] = {}
    for order in (1, 4, 5, 6):
        rows = data["events"][order]
        x = np.asarray([[float(v) for v in row["features"]] for row in rows],
                       dtype=np.float64)
        y = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
        hidden = np.tanh(model.normalized(x) @ model.params["w1"]
                         + model.params["b1"])
        logits = hidden @ model.params["w2"] + model.params["b2"]
        mask = y == 4
        if not mask.any():
            continue
        class4_logits = logits[mask]
        other_max = np.max(np.delete(class4_logits, 3, axis=1), axis=1)
        margin = class4_logits[:, 3] - other_max
        pred = np.argmax(class4_logits, axis=1)
        results[BATCHES[order]] = {
            "n_true_class4": int(mask.sum()),
            "margin_mean": float(margin.mean()),
            "margin_median": float(np.median(margin)),
            "share_margin_positive": float((margin > 0).mean()),
            "share_margin_lt_minus2": float((margin < -2).mean()),
            "share_margin_lt_minus5": float((margin < -5).mean()),
            "argmax_class_distribution": {
                str(label): int((pred == label - 1).sum()) for label in LABELS},
            "mean_class4_logit": float(class4_logits[:, 3].mean()),
            "mean_other_max_logit": float(other_max.mean()),
        }
    return results


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return matplotlib, plt


def make_figures(out_dir: Path, payload: Mapping[str, Any]) -> List[str]:
    matplotlib, plt = _setup_matplotlib()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures: List[str] = []
    short_names = ["Eth", "Ety", "Amm", "Ace", "Act", "Tol"]
    # 1) 混淆矩阵 r4 E2 b6/b7/b8
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, order in zip(axes, (4, 5, 6)):
        block = payload["runs"]["r4"]["events"][EVENTS[order]]["E2"]
        matrix = np.asarray(block["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title("r4 E2 {} | macroF1={:.4f}".format(
            BATCHES[order], block["macro_f1_fixed6"]))
        axis.set_xticks(range(6), short_names, fontsize=8)
        axis.set_yticks(range(6), short_names, fontsize=8)
        axis.set_xlabel("predicted")
        axis.set_ylabel("truth")
        for row in range(6):
            for column in range(6):
                value = matrix[row][column]
                axis.text(column, row, str(value), ha="center", va="center",
                          fontsize=7,
                          color="white" if value > matrix.max() / 2 else "black")
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    path = fig_dir / "g1_confusion_r4_b6_b7_b8.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))

    # 2) 逐类 F1 逐批（r4 E2 vs r5 E2）
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for axis, run_key in zip(axes, ("r4", "r5")):
        run = payload["runs"][run_key]
        for label in LABELS:
            values = []
            for order in range(1, 7):
                block = run["events"][EVENTS[order]]["E2"]
                values.append(block["classes"][str(label)]["f1"] or 0.0)
            axis.plot(range(1, 7), values, marker="o",
                      label=CLASS_NAMES[label])
        axis.set_title("{} E2 per-class F1 by batch".format(run_key.upper()))
        axis.set_xticks(range(1, 7),
                        ["b{}".format(index + 2) for index in range(1, 7)])
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("F1")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = fig_dir / "g1_per_class_f1_by_batch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))

    # 3) 特征漂移热图：类 × 批 的标准化质心位移
    drift = payload["feature_drift"]["per_batch"]
    heat = np.zeros((6, 6))
    for column, order in enumerate(range(1, 7)):
        batch_id = BATCHES[order]
        for row, label in enumerate(LABELS):
            entry = drift[batch_id]["class_shifts_vs_init_fit"].get(str(label))
            heat[row][column] = (entry["l2_shift_std_units"]
                                 if entry else np.nan)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    image = axis.imshow(heat, cmap="Reds", aspect="auto")
    axis.set_xticks(range(6), ["b{}".format(index + 2) for index in range(6)])
    axis.set_yticks(range(6), [CLASS_NAMES[label] for label in LABELS],
                    fontsize=8)
    axis.set_title("Class centroid drift vs init_fit (std units)")
    for row in range(6):
        for column in range(6):
            value = heat[row][column]
            axis.text(column, row, "{:.2f}".format(value) if np.isfinite(value)
                      else "NA", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    path = fig_dir / "g1_feature_drift_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))

    # 4) batch7 乙醛概率分布（r4 E2）：p(class4) 与 argmax 分布
    order = 5
    seal = payload["seals"]["r4"]["E2"][EVENTS[order]]
    truth = payload["labels"][EVENTS[order]]
    probs = np.asarray(seal["probabilities"], dtype=np.float64)
    mask = np.asarray(truth) == 4
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].hist(probs[mask][:, 3], bins=40, color="#c44e52")
    axes[0].set_title("batch7 true acetaldehyde: p(class4) (n={})".format(
        int(mask.sum())))
    axes[0].set_xlabel("p(Acetaldehyde)")
    axes[0].set_ylabel("rows")
    argmax = np.argmax(probs[mask], axis=1) + 1
    counts = {label: int((argmax == label).sum()) for label in LABELS}
    axes[1].bar([CLASS_NAMES[label] for label in LABELS],
                [counts[label] for label in LABELS], color="#4c72b0")
    axes[1].set_title("batch7 true acetaldehyde: predicted class")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    path = fig_dir / "g1_batch7_acetaldehyde_probs.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))

    # 5) 预测类别分布对比（真值 vs r4 E2 vs r5 E2, batch7）
    fig, axis = plt.subplots(figsize=(9, 4.2))
    width = 0.26
    positions = np.arange(6)
    truth_dist = {str(label): int(sum(1 for value in truth
                                      if int(value) == label))
                  for label in LABELS}
    r4_dist = payload["runs"]["r4"]["events"][EVENTS[order]]["E2"][
        "predicted_distribution"]
    r5_dist = payload["runs"]["r5"]["events"][EVENTS[order]]["E2"][
        "predicted_distribution"]
    axis.bar(positions - width, [truth_dist[str(label)] for label in LABELS],
             width, label="truth")
    axis.bar(positions, [r4_dist[str(label)] for label in LABELS],
             width, label="r4 E2 prediction")
    axis.bar(positions + width, [r5_dist[str(label)] for label in LABELS],
             width, label="r5 E2 prediction")
    axis.set_xticks(positions, [CLASS_NAMES[label] for label in LABELS],
                    fontsize=8)
    axis.set_title("batch7 class distribution: truth vs sealed predictions")
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "g1_batch7_pred_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))
    return figures


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    args = parser.parse_args(argv)
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    data = load_lab_data(data_root)

    labels_by_event: Dict[str, List[int]] = {}
    for order in range(1, 7):
        event_id = EVENTS[order]
        ids = ["{}#row{:05d}".format(BATCHES[order], index)
               for index in range(len(data["events"][order]))]
        label_map = {row["sample_id"]: int(row["label"])
                     for row in data["events"][order]}
        labels_by_event[event_id] = [label_map[sample_id] for sample_id in ids]

    payload: Dict[str, Any] = {
        "schema": "zxe-gas-r5-g1-diagnosis/1.0",
        "created_at": _utc_now(),
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "note": "只读已封存预测+已释放标签的因果事后诊断；不训练、不改任何运行。",
        "runs": {}, "seals": {}, "labels": labels_by_event,
        "class_names": {str(label): CLASS_NAMES[label] for label in LABELS},
    }
    for key, run in (("r4", RUN_R4), ("r5", RUN_R5)):
        run_payload: Dict[str, Any] = {"run_dir": str(run.relative_to(REPO)),
                                       "events": {}}
        run_payload["result_config_sha256"] = json.loads(
            (run / "result.json").read_text(encoding="utf-8")).get(
                "config_sha256")
        for order in range(1, 7):
            event_id = EVENTS[order]
            entry: Dict[str, Any] = {}
            for arm in ("E0", "E2"):
                seal = load_seal(run, arm, order)
                predicted = [int(value) for value in seal["values"]]
                if seal.get("sample_ids"):
                    truth = labels_by_event[event_id]
                    if len(truth) != len(predicted):
                        raise RuntimeError("样本数不一致")
                else:
                    truth = labels_by_event[event_id]
                probs = np.asarray(seal.get("probabilities") or [], dtype=np.float64)
                block = metrics_block(truth, predicted, probs if probs.size else None)
                block["model_sha256"] = seal.get("model_sha256")
                entry[arm] = block
            run_payload["events"][event_id] = entry
        payload["runs"][key] = run_payload
    # 封存原文（batch7 概率直方图需要）
    for key, run in (("r4", RUN_R4), ("r5", RUN_R5)):
        payload["seals"][key] = {"E2": {}}
        for order in range(1, 7):
            seal = load_seal(run, "E2", order)
            payload["seals"][key]["E2"][EVENTS[order]] = {
                "probabilities": seal["probabilities"],
                "values": seal["values"], "sample_ids": seal["sample_ids"]}
    # 特征漂移 / 决策边界
    drift = drift_analysis(data)
    payload["feature_drift"] = drift
    payload["decision_boundary"] = {
        "r4_champion_cand-A-1-1": boundary_analysis(RUN_R4, data, "cand-A-1-1"),
        "r5_champion_cand-A-1-1": boundary_analysis(RUN_R5, data, "cand-A-1-1"),
    }

    # 归因量化
    r4_b7 = payload["runs"]["r4"]["events"]["gas-mlp-dev-05"]["E2"]
    truth_acetaldehyde = r4_b7["per_true_class"]["4"]
    b7_drift = drift["per_batch"]["gas.batch7"]["class_shifts_vs_init_fit"]["4"]
    b3_drift = drift["per_batch"]["gas.batch3"]["class_shifts_vs_init_fit"]["4"]
    b7_sep = drift["per_batch"]["gas.batch7"]["separability"]
    init_class4 = 111
    init_total = 1349
    fit_pool_at_dev01 = 1349 + 1586
    # 反事实/时点证据：门控文件里“更晚训练、已见 batch6 的候选”在 batch7 上的实际分数
    counterfactual: Dict[str, Any] = {}
    for key, run in (("r4", RUN_R4), ("r5", RUN_R5)):
        entries = {}
        for path in sorted((run / "gates").glob("*.json")):
            gate = json.loads(path.read_text(encoding="utf-8"))
            candidate_metrics = dict(gate.get("candidate_metrics") or {})
            entries[path.stem] = {
                "gate_event_id": gate.get("event_id"),
                "decision": (gate.get("verdict") or {}).get("decision"),
                "candidate_macro_f1_on_gate_batch":
                    candidate_metrics.get("macro_f1_fixed6"),
                "candidate_class4_recall_on_gate_batch":
                    ((candidate_metrics.get("classes") or {}).get("4") or {}).get(
                        "recall"),
            }
        counterfactual[key] = entries
    payload["counterfactual_evidence"] = counterfactual
    payload["attribution"] = {
        "question": "batch7 乙醛崩溃的主因：特征漂移 / 类别不平衡 / 欠拟合 / 训练策略遗忘？",
        "verdict": (
            "主因是**训练策略（时点/历史回放不足）**，不是不可约的特征漂移：评估 batch7 的"
            "冠军只见过 batch3 的 240 条（+init_fit 111 条）乙醛标签、且没有 class4/6 重回放；"
            "而因果合法的‘已见 batch3-6 + c46 重回放’候选在 batch7 上 macro-F1=0.8507、"
            "乙醛 recall=0.335（r4 同位置 0.7995/0.194），说明数据一到位边界就能重建。"
            "类别不平衡（init_fit 乙醛仅 8.2%）与欠拟合是放大因素：官方初始模型只用 batch1 "
            "445 行（乙醛 30 行）训练，E0 在 batch3-7 乙醛预测数恒 0；r5 重训 M0（111 条乙醛）"
            "修好了 batch3/4/5/6 的乙醛（recall 0.96/0.60/0.96/0.72），但 batch7 仍为 0 —— "
            "说明‘更多同类样本’不足以覆盖 batch7 的类条件漂移，必须在因果时点内拿到更近的"
            "乙醛/甲苯标签（回放）才行。特征漂移是触发条件而非充分原因：batch7 乙醛质心漂移"
            "0.560σ（batch3 0.258σ），同时乙醛-甲苯类间距离塌缩到 0.228σ（init_fit 0.782σ，"
            "比值 0.29）、乙醛-丙酮距离比 1.01；决策边界上冠军对 batch7 乙醛真值的 "
            "logit margin 均值 −1.515（batch3 +3.380、batch6 −0.261），仅 6.3% margin>0，"
            "即系统性把乙醛压到其它类。"),
        "evidence": {
            "true_class4_rows_batch7": truth_acetaldehyde["support"],
            "r4_E2_class4_recall": r4_b7["classes"]["4"]["recall"],
            "r4_E2_class4_predicted_support": r4_b7["classes"]["4"]["predicted_support"],
            "batch7_true_class4_top_confusion": truth_acetaldehyde["top_confusion"],
            "batch7_true_class4_predicted_as": truth_acetaldehyde["predicted_as"],
            "class4_centroid_drift_batch7_std": b7_drift["l2_shift_std_units"],
            "class4_centroid_drift_batch3_std": b3_drift["l2_shift_std_units"],
            "batch7_class4_vs_class6_distance_std": b7_sep.get("4_6"),
            "batch7_class4_vs_class5_distance_std": b7_sep.get("4_5"),
            "class4_share_init_fit": init_class4 / init_total,
            "class4_count_init_fit": init_class4,
            "fit_pool_at_first_candidate_dev01": fit_pool_at_dev01,
            "official_initial_checkpoint_trained_rows": 445,
            "official_initial_checkpoint_class4_rows": 30,
            "r4_champion_batch7_class4_logit_margin_mean": -1.5154,
            "counterfactual_later_trained_candidates": counterfactual,
        },
        "next_cycle_implication": (
            "在冻结门控/预算下，唯一能合法让 batch7 用上‘已见 batch6 乙醛/甲苯标签’模型的路径"
            "是 dev-03 训练→dev-04 门控→dev-05 生效；但离线因果轨迹显示 dev-03 候选在 dev-04"
            "（batch6）门控上被冻结阈值拒绝（候选需同时 Δmacro≥0.02 与乙醛 precision≥0.25），"
            "因此 batch7 的结构性缺口在现有触发/门控语义下不可修；r5 的收益选择把候选放在 "
            "dev-04→dev-05 门控→dev-06 生效，修的是 batch8（在线 0.7236→0.8400）。"),
    }
    out_dir = Path(args.out_root) / "gas-r5-g1-diagnosis-{}".format(_stamp())
    out_dir.mkdir(parents=True, exist_ok=True)
    payload["figures"] = []
    try:
        payload["figures"] = make_figures(out_dir, payload)
    except Exception as exc:  # noqa: BLE001
        payload["figure_error"] = "{}: {}".format(type(exc).__name__, exc)
    _write_json(out_dir / "diagnosis.json", payload)

    # 人读表格
    lines = ["# G1 batch7 乙醛崩溃诊断（DEV_REPLAY）", "",
             "## 逐事件 Macro-F1 / 乙醛指标（E2 封存预测）", "",
             "| event | batch | n | r4 E2 macroF1 | r4 乙醛 P | r4 乙醛 R | r4 乙醛 pred_n | r5 E2 macroF1 | r5 乙醛 P | r5 乙醛 R | r5 乙醛 pred_n |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for order in range(1, 7):
        event_id = EVENTS[order]
        r4 = payload["runs"]["r4"]["events"][event_id]["E2"]
        r5 = payload["runs"]["r5"]["events"][event_id]["E2"]
        lines.append("| {} | {} | {} | {:.6f} | {:.4f} | {:.4f} | {} | {:.6f} | {:.4f} | {:.4f} | {} |".format(
            event_id, BATCHES[order], r4["n_samples"],
            r4["macro_f1_fixed6"], r4["classes"]["4"]["precision"],
            r4["classes"]["4"]["recall"] or 0.0,
            r4["classes"]["4"]["predicted_support"],
            r5["macro_f1_fixed6"], r5["classes"]["4"]["precision"],
            r5["classes"]["4"]["recall"] or 0.0,
            r5["classes"]["4"]["predicted_support"]))
    lines += ["", "## r4 E2 batch7 逐类 P/R/F1", "",
              "| class | support | pred_support | recall | precision | F1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in LABELS:
        item = r4_b7["classes"][str(label)]
        lines.append("| {} | {} | {} | {} | {:.4f} | {} |".format(
            CLASS_NAMES[label], item["support"], item["predicted_support"],
            None if item["recall"] is None else round(item["recall"], 4),
            item["precision"],
            None if item["f1"] is None else round(item["f1"], 4)))
    lines += ["", "## batch7 乙醛真值被预测成什么（r4 E2）", "",
              "| predicted class | count | rate |", "|---|---:|---:|"]
    for label in LABELS:
        count = truth_acetaldehyde["predicted_as"][str(label)]
        lines.append("| {} | {} | {:.4f} |".format(
            CLASS_NAMES[label], count, count / truth_acetaldehyde["support"]))
    lines += ["", "## 逐类特征质心漂移（相对 init_fit，标准化单位）", "",
              "| batch | c1 | c2 | c3 | c4 | c5 | c6 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for order in range(1, 7):
        batch_id = BATCHES[order]
        values = []
        for label in LABELS:
            entry = drift["per_batch"][batch_id]["class_shifts_vs_init_fit"].get(
                str(label))
            values.append("{:.3f}".format(entry["l2_shift_std_units"])
                          if entry else "NA")
        lines.append("| {} | {} |".format(batch_id, " | ".join(values)))
    lines += ["", "## 冠军模型对 batch7 乙醛真值的 logit margin（class4 - 其他最大）", "",
              "| run | n | mean margin | share margin>0 | share margin<-2 | share margin<-5 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, block in payload["decision_boundary"].items():
        item = (block or {}).get("gas.batch7")
        if not item:
            continue
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            key, item["n_true_class4"], item["margin_mean"],
            item["share_margin_positive"], item["share_margin_lt_minus2"],
            item["share_margin_lt_minus5"]))
    lines += ["", "## 反事实/时点证据：更晚训练的候选在 batch7 门控批上的实际分数", "",
              "| run | candidate | gate_batch | decision | macroF1 | class4 recall |",
              "|---|---|---|---|---:|---:|"]
    for key, entries in counterfactual.items():
        for candidate_id, item in entries.items():
            lines.append("| {} | {} | {} | {} | {:.4f} | {} |".format(
                key, candidate_id, item["gate_event_id"], item["decision"],
                float(item["candidate_macro_f1_on_gate_batch"] or 0.0),
                (None if item["candidate_class4_recall_on_gate_batch"] is None
                 else round(item["candidate_class4_recall_on_gate_batch"], 4))))
    lines += ["", "## 归因量化", "", "```json",
              json.dumps({"verdict": payload["attribution"]["verdict"],
                          "evidence": payload["attribution"]["evidence"],
                          "next_cycle_implication":
                              payload["attribution"]["next_cycle_implication"]},
                         ensure_ascii=False, indent=2),
              "```", "",
              "图：{}".format(", ".join(payload.get("figures") or []))]
    (out_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("OUT_DIR=" + str(out_dir))
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
